from __future__ import annotations
from typing import List, Callable, Any, Sequence
from contextlib import ExitStack

import operator
from pathlib import Path

import dask
import xarray as xr

import json

from ..core import IQ, moments, spectra
from .. import masks
from ..core.frxxData import _apply_mask, _json_metadata, _recipe_manifest, _restore_number
from ..utils import pathUtils as pu
from ..utils import stringUtils as su

supportedInputs = ["rk"]

def frxxDataFromFile(filename: str | Path, *, chunked: bool = True) -> IQ | moments | spectra:
	ds = xr.open_dataset(filename, decode_times=False, decode_timedelta=False, chunks={} if chunked else None)
	try:
		if "frxx_data_type" not in ds.attrs:
			raise AttributeError("Netcdf file not created by frxx.")
		data_type = ds.attrs["frxx_data_type"]
		constructors = {"IQ": IQ, "moments": moments, "spectra": spectra}
		if data_type not in constructors:
			raise ValueError(f"Unknown frxx_data_type: {data_type}")
		data = constructors[data_type](ds)
	except Exception:
		ds.close()
		raise
	data.ds.set_close(ds.close)
	return data


_DEPENDENCY_KEYS = {"frxx_data_type", "path", "field"}
_FILE_TYPES = {"IQ", "moments", "spectra"}


def _is_dependency(arg: Any) -> bool:
	return isinstance(arg, dict) and _DEPENDENCY_KEYS <= arg.keys() <= (_DEPENDENCY_KEYS | {"pol"})


def _map_path_json(value: Any, transform: Callable[[dict], Any]) -> Any:
	if isinstance(value, dict):
		if value.keys() == {"prefix", "dir", "name"}:
			return transform(value)
		return {key: _map_path_json(item, transform) for key, item in value.items()}
	if isinstance(value, (list, tuple)):
		return [_map_path_json(item, transform) for item in value]
	return value


class _Computation:
	def __init__(self, *, function: str, return_variables: List[str], kwargs: dict, scope: str = "ray"):
		if scope not in {"ray", "file"}:
			raise ValueError("Computation scope must be ray or file.")
		if not isinstance(function, str) or not function or "<locals>" in function or function.endswith(".<lambda>"):
			raise ValueError("A delayed computation needs an importable function.")
		if not return_variables or any(not isinstance(name, str) or not name for name in return_variables):
			raise ValueError("A delayed computation needs named return variables.")
		if len(return_variables) != len(set(return_variables)):
			raise ValueError("Return variables must be distinct.")
		if not isinstance(kwargs, dict):
			raise ValueError("Computation kwargs must be a dictionary.")
		self.function = function
		self.scope = scope
		self.retVars = list(return_variables)
		self.kwargs = dict(kwargs)

	def computeRay(self, resolve: Callable[[str, Any], Any]) -> dict:
		values = dask.compute(*(resolve(key, value) for key, value in self.kwargs.items()), scheduler="synchronous")
		return self.call(dict(zip(self.kwargs, values)))

	def call(self, kwargs: dict) -> dict:
		result = su.strToFunc(self.function)(**kwargs)
		if isinstance(result, (dict, xr.Dataset)):
			return {name: result[name] for name in self.retVars}
		if len(self.retVars) == 1:
			return {self.retVars[0]: result}
		if not isinstance(result, (tuple, list)) or len(result) != len(self.retVars):
			raise ValueError(f"{self.function} did not return {len(self.retVars)} outputs.")
		return dict(zip(self.retVars, result))


class DelayedCompute:
	"""An explicit set of computations stored as JSON in an frxx file header.

	Open metadata without executing it, and call computeRay only for trusted recipes.
	Relative dependencies are anchored to the directory of filePath.
	"""

	def __init__(self, delayedComputeJson: str | None = None, *, filePath: str | Path | None = None):
		self.filePath = Path(filePath).resolve() if filePath is not None else None
		self.computations: List[_Computation] = []
		self._ray_count: int | None = None
		if delayedComputeJson:
			self._readComputations(json.loads(delayedComputeJson, object_hook=_restore_number))

	def _readComputations(self, manifest: dict):
		for computation in manifest["computations"]:
			self._add(_Computation(**computation))

	@property
	def vars(self) -> List[str]:
		return [name for computation in self.computations for name in computation.retVars]

	def _add(self, computation: _Computation):
		duplicates = sorted(set(self.vars).intersection(computation.retVars))
		if duplicates:
			raise ValueError(f"Duplicate delayed outputs: {duplicates}")
		self.computations.append(computation)

	def addComputation(self, fn: Callable | str, returnVariables: List[str], kwargs: dict | None = None,
					   *, scope: str = "ray"):
		"""Register an importable function with ray or file scope."""
		self._add(_Computation(
			function=fn if isinstance(fn, str) else su.funcToStr(fn),
			return_variables=returnVariables, kwargs={} if kwargs is None else kwargs, scope=scope,
		))

	def dependency(self, path: str | Path | dict, dtype: str, field: str, *, pol: int | None = None) -> dict:
		"""Describe an input field, relative to the declaring file.

		An IQ dependency may select one polarization with pol=0 or pol=1.
		Prefix a field name with m_ to request its masked values.
		"""
		if dtype not in _FILE_TYPES:
			raise ValueError(f"Unknown dependency type: {dtype}")
		if not isinstance(field, str) or not field:
			raise ValueError("A ray dependency needs a named field.")
		ref = {"frxx_data_type": dtype, "path": dict(path) if isinstance(path, dict) else Path(path).as_posix(), "field": field}
		if pol is not None:
			if dtype != "IQ" or pol not in (0, 1):
				raise ValueError("pol must be 0 or 1 and can only be set for IQ dependencies.")
			ref["pol"] = pol
		return ref

	@classmethod
	def fromFile(cls, filename: str | Path) -> DelayedCompute:
		"""Read the recipe from a NetCDF header without opening its inputs."""
		with xr.open_dataset(filename, decode_times=False, decode_timedelta=False) as ds:
			recipe = cls(filePath=filename)
			recipe._readComputations(_recipe_manifest(ds))
			recipe._ray_count = ds.sizes.get("time")
		return recipe

	def _resolve_path(self, value: str | Path | dict) -> Path:
		path = pu.jsonToPath(value) if isinstance(value, dict) else Path(value)
		if not path.is_absolute() and self.filePath is None:
			raise ValueError("A declaring file path is required to resolve relative dependencies.")
		return pu.resolveFilePath(path, self.filePath)

	def _encode_argument(self, key, value, scope, target):
		if target is None:
			return value
		owner = self.filePath or target
		if _is_dependency(value):
			path = value["path"]
			if self.filePath is not None and self._resolve_path(path) == self.filePath:
				path = target
			encoded = pu.rebasePathJson(path, owner, target)
			relative = pu.jsonToPath(encoded)
			return {**value, "path": encoded if relative.is_absolute() else relative.as_posix()}
		if scope == "file" and key == "path" and isinstance(value, (str, Path)):
			return pu.rebaseFilePath(value, owner, target).as_posix()
		return _map_path_json(value, lambda path: pu.rebasePathJson(path, owner, target))

	def _resolve_argument(self, key, value, scope):
		if scope == "file" and key == "path" and isinstance(value, (str, Path)):
			return str(self._resolve_path(value))
		return _map_path_json(value, lambda path: (
			path if pu.jsonToPath(path).is_absolute()
			else pu.rebasePathJson(self._resolve_path(path), None, None)
		))

	def _manifest(self, target: Path | None) -> dict:
		return {"computations": [
			{
				"scope": computation.scope,
				"function": computation.function,
				"return_variables": computation.retVars,
				"kwargs": {name: self._encode_argument(name, arg, computation.scope, target)
						   for name, arg in computation.kwargs.items()},
			}
			for computation in self.computations
		]}

	def toJson(self, *, filePath: str | Path | None = None) -> str:
		"""Serialize dependency paths relative to the destination file."""
		target = Path(filePath).resolve() if filePath is not None else self.filePath
		return json.dumps(_json_metadata(self._manifest(target)), indent=2, allow_nan=False)

	@staticmethod
	def readRay(source: xr.Dataset, owner: xr.Dataset | None, arg: dict, index: int | None):
		dtype = arg["frxx_data_type"]
		if source.attrs["frxx_data_type"] != dtype:
			raise ValueError(f"Expected {dtype}, found {source.attrs['frxx_data_type']}.")
		field = arg["field"]
		if not isinstance(field, str) or not field:
			raise ValueError("A ray dependency needs a named field.")
		masked = field not in source and field.startswith("m_")
		name = field.removeprefix("m_") if masked else field
		pol = arg.get("pol")
		if dtype == "IQ":
			if index is None:
				if name == "mask":
					field = source[name] if pol is None else source[name].isel(pol=pol, missing_dims="ignore")
					return masks.read_flags(field, masks.IQ_INVALID)
				return IQ._getIQ(source, name, pol=pol, masked=masked, pulses=slice(None))
			if owner is None:
				raise ValueError("IQ ray dependencies require a declaring dataset.")
			if "pulse_boundaries" in owner:
				start, end = owner["pulse_boundaries"].isel(time=index).values
				start, stop = int(start), int(end) + 1
			elif owner.attrs.get("frxx_data_type") == "IQ":
				start = index if index >= 0 else owner.sizes["time"] + index
				stop = start + 1
			else:
				raise ValueError("IQ ray dependencies require pulse_boundaries on the declaring product.")
			if not 0 <= start < stop <= source.sizes["time"]:
				raise IndexError(f"IQ pulse bounds [{start}, {stop}) are outside the source file.")
			pulses = slice(start, stop)
			if name == "mask":
				field = source[name].isel(time=pulses)
				if pol is not None:
					field = field.isel(pol=pol, missing_dims="ignore")
				return masks.read_flags(field, masks.IQ_INVALID)
			return IQ._getIQ(source, name, pol=pol, masked=masked, pulses=pulses)
		if pol is not None:
			raise ValueError("pol can only be set for IQ dependencies.")
		if index is None:
			indexer = {}
		elif dtype == "spectra":
			start, end = source["spectra_boundaries"].isel(time=index).values
			indexer = {"velocity": slice(start, end + 1)}
		else:
			indexer = {"time": index}
		ray = source[name].isel(indexer).data
		if name == "mask":
			return masks.read_flags(source[name].isel(indexer), masks.LEGACY_INVALID)
		if masked:
			flags = masks.read_flags(source["mask"].isel(indexer), masks.LEGACY_INVALID)
			return _apply_mask(ray, flags)
		return ray

	def computeRay(self, index: int, fields: Sequence[str] | None = None) -> dict:
		"""Compute selected products for one ray using only its input data."""
		index = operator.index(index)
		if self._ray_count is not None and not -self._ray_count <= index < self._ray_count:
			raise IndexError("Ray index out of range for the declaring file.")
		ray_fields = {name for comp in self.computations if comp.scope == "ray" for name in comp.retVars}
		selected = ray_fields if fields is None else set(fields)
		unknown = selected.difference(ray_fields)
		if unknown:
			raise ValueError(f"Unknown delayed outputs: {sorted(unknown)}")
		with ExitStack() as stack:
			files = {}
			owner = None

			def resolve(key, arg):
				nonlocal owner
				if not _is_dependency(arg):
					return self._resolve_argument(key, arg, "ray")
				path = self._resolve_path(arg["path"])
				if path not in files:
					files[path] = frxxDataFromFile(path, chunked=False)
					stack.callback(files[path].ds.close)
				if owner is None and arg["frxx_data_type"] == "IQ":
					if self.filePath is None:
						raise ValueError("A declaring file path is required for IQ ray dependencies.")
					owner = stack.enter_context(xr.open_dataset(
						self.filePath, decode_times=False, decode_timedelta=False,
					))
				return self.readRay(files[path].ds, owner, arg, index)

			results = {}
			for computation in self.computations:
				if selected.intersection(computation.retVars):
					outputs = computation.computeRay(resolve)
					results.update((name, value) for name, value in outputs.items() if name in selected)
			return results

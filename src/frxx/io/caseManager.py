from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, List
import weakref

import numpy as np
import xarray as xr

from ..core.fdIQ import IQ
from ..core.fdMoments import moments
from ..core.fdSpectra import spectra
from ..core.frxxData import _apply_mask, _json_metadata, _recipe_manifest, _restore_number
from ..utils import pathUtils as pu
from ..utils import stringUtils as su

supportedInputs = ["rk"]


@dataclass
class _OpenFileEntry:
	ds: xr.Dataset
	close: Callable[[], None]
	refcount: int = 1


_OPEN_FILES: dict[tuple[Path, int, int], _OpenFileEntry] = {}
_OPEN_LOCK = threading.RLock()


def _open_shared_dataset(filename: str | Path) -> tuple[xr.Dataset, Callable[[], None]]:
	resolved = Path(filename).resolve()
	st = os.stat(resolved)
	key = (resolved, st.st_dev, st.st_ino)
	with _OPEN_LOCK:
		entry = _OPEN_FILES.get(key)
		if entry is None:
			raw_ds = xr.open_dataset(
				resolved, decode_times=False, decode_timedelta=False, chunks={}
			)
			entry = _OpenFileEntry(ds=raw_ds, close=raw_ds.close, refcount=1)
			_OPEN_FILES[key] = entry
		else:
			entry.refcount += 1
		view = entry.ds.copy(deep=False)

	closed = False

	def release():
		nonlocal closed
		with _OPEN_LOCK:
			if closed:
				return
			closed = True
			entry.refcount -= 1
			if entry.refcount == 0:
				if _OPEN_FILES.get(key) is entry:
					del _OPEN_FILES[key]
				entry.close()

	return view, release


def frxxDataFromFile(filename: str | Path) -> IQ | moments | spectra:
	ds, release = _open_shared_dataset(filename)
	try:
		if "frxx_data_type" not in ds.attrs:
			raise AttributeError("Netcdf file not created by frxx.")
		data_type = ds.attrs["frxx_data_type"]
		constructors = {"IQ": IQ, "moments": moments, "spectra": spectra}
		if data_type not in constructors:
			raise ValueError(f"Unknown frxx_data_type: {data_type}")
		data = constructors[data_type](ds)
	except Exception:
		for closer in ds.encoding.pop("_frxx_dep_closers", ()):
			closer()
		release()
		raise

	dep_closers = data.ds.encoding.pop("_frxx_dep_closers", ())

	def close_all():
		try:
			for closer in dep_closers:
				closer()
		finally:
			release()

	data.ds.set_close(close_all)
	weakref.finalize(data.ds, close_all)
	return data


_DEPENDENCY_KEYS = {"frxx_data_type", "path", "field"}
_OPTIONAL_DEPENDENCY_KEYS = {"pol", "shape", "dtype"}
_FILE_TYPES = {"IQ", "moments", "spectra"}


def _is_dependency(arg: Any) -> bool:
	return isinstance(arg, dict) and _DEPENDENCY_KEYS <= arg.keys() <= (_DEPENDENCY_KEYS | _OPTIONAL_DEPENDENCY_KEYS)


def _map_path_json(value: Any, transform: Callable[[dict], Any]) -> Any:
	if isinstance(value, dict):
		if value.keys() == {"prefix", "dir", "name"}:
			return transform(value)
		return {key: _map_path_json(item, transform) for key, item in value.items()}
	if isinstance(value, (list, tuple)):
		return [_map_path_json(item, transform) for item in value]
	return value


class _Computation:
	def __init__(self, *, function: str, return_variables: List[str], kwargs: dict, **_ignored):
		if not isinstance(function, str) or not function or "<locals>" in function or function.endswith(".<lambda>"):
			raise ValueError("A delayed computation needs an importable function.")
		if not return_variables or any(not isinstance(name, str) or not name for name in return_variables):
			raise ValueError("A delayed computation needs named return variables.")
		if len(return_variables) != len(set(return_variables)):
			raise ValueError("Return variables must be distinct.")
		if not isinstance(kwargs, dict):
			raise ValueError("Computation kwargs must be a dictionary.")
		self.function = function
		self.retVars = list(return_variables)
		self.kwargs = dict(kwargs)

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

	Constructs lazy Dask arrays on an opened Dataset; actual execution is
	controlled by the dataset (`load()`, `loadRay()`, or indexing).
	Relative dependencies are anchored to the directory of filePath.
	"""

	def __init__(self, delayedComputeJson: str | None = None, *, filePath: str | Path | None = None):
		self.filePath = Path(filePath).resolve() if filePath is not None else None
		self.computations: List[_Computation] = []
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

	def addComputation(self, fn: Callable | str, returnVariables: List[str], kwargs: dict | None = None):
		"""Register an importable function producing the named return variables."""
		self._add(_Computation(
			function=fn if isinstance(fn, str) else su.funcToStr(fn),
			return_variables=returnVariables,
			kwargs={} if kwargs is None else kwargs,
		))

	def dependency(
		self,
		path: str | Path | dict,
		dtype: str,
		field: str,
		*,
		pol: int | None = None,
		shape: tuple[int, ...] | None = None,
		array_dtype: Any = None,
	) -> dict:
		"""Describe an input field, relative to the declaring file.

		An IQ dependency may select one polarization with pol=0 or pol=1.
		Prefix a field name with m_ to request its masked values.
		"""
		if dtype not in _FILE_TYPES:
			raise ValueError(f"Unknown dependency type: {dtype}")
		if not isinstance(field, str) or not field:
			raise ValueError("A dependency needs a named field.")
		ref: dict[str, Any] = {
			"frxx_data_type": dtype,
			"path": dict(path) if isinstance(path, dict) else Path(path).as_posix(),
			"field": field,
		}
		if pol is not None:
			if dtype != "IQ" or pol not in (0, 1):
				raise ValueError("pol must be 0 or 1 and can only be set for IQ dependencies.")
			ref["pol"] = pol
		if shape is not None:
			ref["shape"] = [int(dim) for dim in shape]
		if array_dtype is not None:
			ref["dtype"] = np.dtype(array_dtype).str
		return ref

	@classmethod
	def fromFile(cls, filename: str | Path) -> DelayedCompute:
		"""Read the recipe from a NetCDF header without opening its inputs."""
		with xr.open_dataset(filename, decode_times=False, decode_timedelta=False) as ds:
			recipe = cls(filePath=filename)
			recipe._readComputations(_recipe_manifest(ds))
		return recipe

	def _resolve_path(self, value: str | Path | dict) -> Path:
		path = pu.jsonToPath(value) if isinstance(value, dict) else Path(value)
		if not path.is_absolute() and self.filePath is None:
			raise ValueError("A declaring file path is required to resolve relative dependencies.")
		return pu.resolveFilePath(path, self.filePath)

	def _encode_argument(self, key, value, target):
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
		if key == "path" and isinstance(value, (str, Path)):
			return pu.rebaseFilePath(value, owner, target).as_posix()
		return _map_path_json(value, lambda path: pu.rebasePathJson(path, owner, target))

	def _resolve_argument(self, key, value):
		if key == "path" and isinstance(value, (str, Path)):
			return str(self._resolve_path(value))
		return _map_path_json(value, lambda path: (
			path if pu.jsonToPath(path).is_absolute()
			else pu.rebasePathJson(self._resolve_path(path), None, None)
		))

	def _manifest(self, target: Path | None) -> dict:
		return {"computations": [
			{
				"function": computation.function,
				"return_variables": computation.retVars,
				"kwargs": {name: self._encode_argument(name, arg, target)
						   for name, arg in computation.kwargs.items()},
			}
			for computation in self.computations
		]}

	def toJson(self, *, filePath: str | Path | None = None) -> str:
		"""Serialize dependency paths relative to the destination file."""
		target = Path(filePath).resolve() if filePath is not None else self.filePath
		return json.dumps(_json_metadata(self._manifest(target)), indent=2, allow_nan=False)

	@staticmethod
	def readField(source: xr.Dataset, arg: dict):
		"""Extract the field described by *arg* from an opened xarray Dataset."""
		dtype = arg["frxx_data_type"]
		if source.attrs["frxx_data_type"] != dtype:
			raise ValueError(f"Expected {dtype}, found {source.attrs['frxx_data_type']}.")
		field = arg["field"]
		if not isinstance(field, str) or not field:
			raise ValueError("A dependency needs a named field.")
		masked = field not in source and field.startswith("m_")
		name = field.removeprefix("m_") if masked else field
		pol = arg.get("pol")
		if dtype == "IQ":
			if name == "mask":
				var = source[name] if pol is None else source[name].isel(pol=pol, missing_dims="ignore")
				return var.data
			return IQ._getIQ(source, name, pol=pol, masked=masked, pulses=slice(None))
		if pol is not None:
			raise ValueError("pol can only be set for IQ dependencies.")
		data = source[name].data
		if masked:
			return _apply_mask(data, source["mask"].data)
		return data

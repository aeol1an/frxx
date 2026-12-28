import numpy as np
import xarray as xr

from typing import Tuple, List, Union, Sequence, Annotated
from numpy.typing import NDArray

import dask as d
import dask.array as da
from dask.highlevelgraph import HighLevelGraph, MaterializedLayer

import json
import operator
from uuid import uuid4

from .frxxData import _FILL_VALUES, _apply_mask, frxxData
from .. import masks
from ..utils import stringUtils as su

AvgStrat = Annotated[Tuple[int, int] | None, "None if no averaging, or a Tuple of (K_r, K_az)"]
SpectralRay = NDArray | da.Array

SPECTRAL_DEALIAS_FIELD = "FRXXSDA"
SPECTRAL_DEALIAS_ATTRS = {
	"long_name": "spectral_dealiasing_fold_count",
	"units": "unitless",
}
SPECTRAL_DEALIAS_ENCODING = {"dtype": "int8", "_FillValue": np.int8(0)}


def _concatenate_rays(rays: List[SpectralRay], dtype=None) -> SpectralRay:
	if all(isinstance(ray, np.ndarray) for ray in rays):
		return np.concatenate(rays, axis=1, dtype=dtype, casting="unsafe")
	# Dask's conversion of a NumPy input makes a copy. Embed any resident
	# rays as blocks directly when the inputs also include delayed rays.
	blocks = [
		da.from_delayed(d.delayed(ray, pure=False), shape=ray.shape, dtype=ray.dtype)
		if isinstance(ray, np.ndarray) else ray
		for ray in rays
	]
	data = da.concatenate(blocks, axis=1)
	return data if dtype is None else data.astype(dtype, copy=False)


class _RayBlocks(MaterializedLayer):
	"""Dask backing layer with NumPy arrays and lazy slices of the field."""

	def __init__(self, blocks: dict, parts: List[SpectralRay], ranges: List[Tuple[int, int]]):
		super().__init__(blocks)
		self.parts = tuple(parts)
		self.positions = {extent: index for index, extent in enumerate(ranges)}

	@classmethod
	def from_parts(cls, parts: List[SpectralRay], ranges: List[Tuple[int, int]]) -> da.Array:
		name = f"spectra-rays-{uuid4().hex}"
		blocks = {}
		dependencies = []
		for index, part in enumerate(parts):
			key = (name, 0, index)
			if isinstance(part, np.ndarray):
				blocks[key] = part
			else:
				delayed_part = part.rechunk(part.shape).to_delayed(optimize_graph=False).item()
				blocks[key] = delayed_part.key
				dependencies.append(delayed_part)
		graph = HighLevelGraph.from_collections(name, cls(blocks, parts, ranges), dependencies=dependencies)
		chunks = ((parts[0].shape[0],), tuple(part.shape[1] for part in parts))
		return da.Array(graph, name, chunks, dtype=parts[0].dtype)

	@staticmethod
	def for_array(array: da.Array) -> "_RayBlocks | None":
		if isinstance(array.dask, HighLevelGraph):
			layer = array.dask.layers.get(array.name)
			if isinstance(layer, _RayBlocks):
				return layer
		return None


class _SpectralRays(Sequence[SpectralRay]):
	"""Index rays in the current dataset without retaining their data."""

	def __init__(self, owner: "spectra", name: str, masked: bool = False, mask_bits: int = masks.DATA_BITS):
		self.owner = owner
		self.name = name
		self.masked = masked
		self.mask_bits = mask_bits

	def __len__(self) -> int:
		return self.owner.ds.sizes["time"]

	def __getitem__(self, index):
		if isinstance(index, slice):
			return [self[i] for i in range(*index.indices(len(self)))]
		start, end = self.owner.sb[operator.index(index)]
		ray = self._read(self.name, start, end + 1)
		if self.masked:
			mask = self._read("mask", start, end + 1)
			return _apply_mask(ray, mask, self.mask_bits)
		return ray

	def _read(self, name: str, start: int, stop: int) -> SpectralRay:
		variable = self.owner.ds[name].variable
		if variable.chunks is not None:
			layer = _RayBlocks.for_array(variable.data)
			if layer is not None and (start, stop) in layer.positions:
				return layer.parts[layer.positions[start, stop]]
		return variable.isel(velocity=slice(start, stop)).data


class spectra(frxxData):
	def __init__(self, ds: xr.Dataset | None = None):
		super().__init__()

		self.nonDataVars += [
			   "ray_start_end", 
			   "pulse_boundaries",
			   "SNR_threshold",
			   "mask",
			   "velocity",
			   "vlen"
			]

		self.requiredBools["ray_start_end"] = False
		self.requiredBools["pulse_boundaries"] = False
		self.requiredBools["SNR_threshold"] = False
		self.requiredBools["mask"] = False
		self.requiredBools["beam_spec"] = False
		self.requiredBools["fourier_spec"] = False

		if ds is None:
			self.ds.attrs["frxx_data_type"] = "spectra"

			#add pulse bounds dim
			self.ds = self.ds.assign_coords(
				ray_start_end=np.arange(2)
			)
			self.ds["ray_start_end"].encoding = {
				"dtype": "int32",
				"_FillValue": _FILL_VALUES["int32"]
			}
			self.requiredBools["ray_start_end"] = True
		else:
			self._open_dataset(ds)
			self.checkRequiredFields()
			valid = self.validateSelf()
			if not valid:
				raise RuntimeError("Invalid format. See above.")
			self.dataVars = [name for name in json.loads(self.ds.attrs["data_vars"]) if name in self.ds]
			self.ds["spectra_boundaries"].load()

	def setBeamSpec(self, angleSpacingDeg: float, beamOverlapDeg: float):
		if angleSpacingDeg <= 0 or beamOverlapDeg < 0:
			raise ValueError("Angle Spacing should be greater than 0 and beamOverlap should be 0 or greater.")
		if not np.isclose(1/angleSpacingDeg, np.round(1/angleSpacingDeg)):
			raise ValueError("Angle spacing should fit cleanly into one degree.")
		self.ds.attrs["beam_spec"] = su.constructBeamSpec(angleSpacingDeg, beamOverlapDeg)
		self.requiredBools["beam_spec"] = True

	def setFourierSpec(
		self, 
		pulsesIn: int | None, nFFTOut: int | None, 
		avgStrat: AvgStrat = None, 
		bootstrap: int | None = None
	):
		if (pulsesIn is not None and pulsesIn < 2) or (nFFTOut is not None and nFFTOut < 2):
			raise ValueError("pulsesIn and nFFTOut should be None or 2 or greater.")
		if (avgStrat is not None):
			if (not (isinstance(avgStrat, tuple) and len(avgStrat) == 2)
				and (all(isinstance(x, int) for x in avgStrat))):
				raise TypeError("avgStrat must be a tuple of two ints")
			if avgStrat[0] < 1 or avgStrat[1] < 1:
				raise ValueError("Both values of avgStrat must be one or greater")
		if bootstrap is not None:
			bootstrap = operator.index(bootstrap)
			if bootstrap != 0 and bootstrap < 2:
				raise ValueError("Bootstrap must be None, 0, or an integer greater than or equal to 2.")
		
		self.ds.attrs["fourier_spec"] = su.constructFourierSpec(pulsesIn, nFFTOut, avgStrat, bootstrap)
		self.requiredBools["fourier_spec"] = True

	def setPulseBoundaries(self, boundaries: NDArray[np.int64]):
		if (boundaries.dtype != np.int64):
			raise TypeError("Expected array of np.int64")
		if not self.requiredBools["time"]:
			raise RuntimeError("Need to call setTime() before this function.")
		if boundaries.shape != (len(self.ds["time"]), len(self.ds["ray_start_end"])):
			raise RuntimeError("Number of start-end pairs need to match number of rays.")
		
		self.ds["pulse_boundaries"] = xr.DataArray(
			data = boundaries,
			dims = ["time", "ray_start_end"],
			attrs = {
				"long_name": "first_and_last_pulse_indices_in_ray",
				"comment": "First and last pulse index in a ray in corresponding frxxIQ file."
			}
		)
		self.ds["pulse_boundaries"].encoding = {
			"dtype": "int64",
			"_FillValue": _FILL_VALUES["int64"]
		}

		self.requiredBools["pulse_boundaries"] = True

	def setSNRThreshold(self, snrt_db: Union[NDArray[np.floating], Sequence[float]]):
		if not self.requiredBools["pol"]:
			raise RuntimeError("Number of polarizations not set yet.")
		if len(snrt_db) != len(self.ds["pol"]):
			raise ValueError(f"Number of thresholds passed does not match length of pol dimension.")
		
		self.ds["SNR_threshold"] = xr.DataArray(
			data = np.array(snrt_db),
			dims = ["pol"],
			attrs = {
				"long_name": "signal_to_noise_thresholds_for_spectral_masking",
				"comment": "First and last pulse index in a ray in corresponding frxxIQ file."
			}
		)
		self.ds["SNR_threshold"].encoding = {
			"dtype": "float32",
			"_FillValue": _FILL_VALUES["float32"]
		}

		self.requiredBools["SNR_threshold"] = True

	def setMask(self, mask: List[SpectralRay], comment: str):
		if not (isinstance(mask, List)):
			raise TypeError("Spectra can be jagged so the first dim should be a python list. " \
							"This functon handles filling with NaNs.")
		nRays = len(self.ds["time"])
		if len(mask) != nRays:
			raise ValueError("Number of rays passed does not equal length of time coordinate.")
		if self.requiredBools["mask"]:
			raise RuntimeError("Mask is already set! Use updateMask. (Notimplemented yet.)")
		
		lens = []
		s = []
		e = []
		curr = 0
		for i, ray in enumerate(mask):
			shape = ray.shape
			if len(shape) != 2:
				raise ValueError(f"Counted {len(shape)} dimensions in ray {i}. Need 2!")
			r, v = shape
			if len(self.ds["range"]) != r:
				raise ValueError(f"Range (1st) dim of ray (i={i}, length={r} "
					 			"must match range coordinate!")
			s.append(curr)
			lens.append(v)
			curr += v
			e.append(curr-1)

		lenSum = sum(lens)
		lens = np.array(lens, dtype=np.int32)
		s = np.array(s, dtype=np.int64).reshape(-1, 1)
		e = np.array(e, dtype=np.int64).reshape(-1, 1)
		spectraBoundaries = np.concatenate([s,e], axis=1)

		self.ds = self.ds.assign_coords(velocity=np.arange(lenSum))
		self.ds["velocity"].attrs = {
			"long_name": "doppler_velocity_spectral_components",
			"units": "integer spectral component indices concatenated along time axis."
		}
		self.ds["velocity"].encoding = {
			"dtype": "int64",
			"_FillValue": _FILL_VALUES["int64"],
		}
		self.ds["vlens"] = self._constructDataArray(
			data = lens,
			dims = ["time"],
			attrs = {
				"comment": f"Lenth of velocity axis for given ray."
			},
			encoding = {
				"dtype": "int32",
				"_FillValue": _FILL_VALUES["int32"]
			}
		)
		self.ds["spectra_boundaries"] = self._constructDataArray(
			data = spectraBoundaries,
			dims = ["time", "ray_start_end"],
			attrs = {
				"comment": f"Start and end indexes of spectra for a given ray."
			},
			encoding = {
				"dtype": "int64",
				"_FillValue": _FILL_VALUES["int64"]
			}
		)
		
		self.ds["mask"] = self._constructDataArray(
			data = _concatenate_rays([masks.as_flags(ray) for ray in mask]),
			dims = ["range", "velocity"],
			encoding = {
				**masks.MASK_ENCODING,
				"chunksizes": (len(self.ds["range"]), 3*int(np.median(self.ds["vlens"].data))),
				# "zlib": True,
				# "complevel": 4
			},
			attrs = masks.mask_attrs(comment),
		)

		self.requiredBools["mask"] = True


	def addDataField(self, name: str, data: List[SpectralRay], attrs, encoding):
		if not all(self.requiredBools.values()):
			raise ValueError("Set all spectra object variables.")
		if not (isinstance(data, List)):
			raise TypeError("Spectra can be jagged so the first dim should be a python list. " \
							"This functon handles filling with NaNs.")
		nRays = len(self.ds["time"])
		if len(data) != nRays:
			raise ValueError("Number of rays passed does not equal length of time coordinate.")
		fold_counts = name == SPECTRAL_DEALIAS_FIELD
		if fold_counts:
			attrs = SPECTRAL_DEALIAS_ATTRS
			encoding = SPECTRAL_DEALIAS_ENCODING
		
		lens = []
		for i, ray in enumerate(data):
			if fold_counts and ray.dtype != np.dtype(np.int8):
				raise TypeError(f"{SPECTRAL_DEALIAS_FIELD} ray {i} must have dtype int8")
			shape = ray.shape
			if len(shape) != 2:
				raise ValueError(f"Counted {len(shape)} dimensions in ray {i}. Need 2!")
			r, v = shape
			if len(self.ds["range"]) != r:
				raise ValueError(f"Range (1st) dim of ray (i={i}, length={r} "
					 			"must match range coordinate!")
			lens.append(v)
		
		lens = np.array(lens, dtype=np.int32)
		if not np.array_equal(lens, self.ds["vlens"].values):
			raise ValueError("All data variables must have the same shape.")

		self.ds[name] = self._constructDataArray(
			data = _concatenate_rays(data, dtype=np.int8 if fold_counts else np.float32),
			dims = ["range", "velocity"],
			attrs = attrs,
			encoding = encoding
		)
		self.ds[name].encoding["chunksizes"] = (len(self.ds["range"]), 3*int(np.median(self.ds["vlens"].data)))
		# self.ds[name].encoding["zlib"] = True
		# self.ds[name].encoding["complevel"] = 4
		self._addDataVarToList(name)

	def constructFilename(self) -> str:
		return super()._constructFilename("frxxS")
	
	def checkRequiredFields(self):
		super()._checkRequiredFields()

		#check ray_start_end
		vars = ["ray_start_end"]
		self.requiredBools["ray_start_end"] = self._checkVars(vars)

		#setSourceFile function
		vars = ["pulse_boundaries"]
		self.requiredBools["pulse_boundaries"] = self._checkVars(vars)

		#check SNR_threshold
		vars = ["SNR_threshold"]
		self.requiredBools["SNR_threshold"] = self._checkVars(vars, False)

		vars = ["mask"]
		self.requiredBools["mask"] = self._checkVars(vars)

		attrs = ["beam_spec"]
		self.requiredBools["beam_spec"] = self._checkAttrs(attrs)

		attrs = ["fourier_spec"]
		self.requiredBools["fourier_spec"] = self._checkAttrs(attrs)

	def load(self, vars: List[str] | None = None, dontLoadMask: bool = False):
		"""Load selected fields into NumPy arrays owned by the dataset."""
		if vars is None:
			vars = self.dataVars if dontLoadMask else self.dataVars + ["mask"]
		invalid = [name for name in vars if name not in self.dataVars + ["mask"]]
		if invalid:
			raise ValueError(f"Variables not in dataset: {invalid}")

		selected = self.ds[list(dict.fromkeys(vars))].copy(deep=False)
		chunked = {
			name: selected[name].data for name in selected.data_vars
			if selected[name].chunks is not None
		}
		if chunked:
			sources = list(chunked.values())
			scheduler = d.base.get_scheduler(collections=sources)
			# Only in-process schedulers can write to local NumPy buffers.
			# Other schedulers return their data through xarray's load below.
			if scheduler in (d.threaded.get, d.local.get_sync):
				buffers = [np.empty(source.shape, dtype=source.dtype) for source in sources]
				targets = [d.delayed(buffer, pure=False) for buffer in buffers]
				da.store(sources, targets, lock=False, scheduler=scheduler)
				for name, buffer in zip(chunked, buffers):
					selected[name].data = buffer
		self.ds.update(selected.load())

	def loadRay(self, index: int, vars: List[str] | None = None) -> None:
		"""Materialize one ray of the selected fields in the dataset.

		Access the resulting NumPy arrays through the usual field or mask
		attributes. Other rays remain lazy.
		"""
		if vars is None:
			vars = self.dataVars
		fields = list(dict.fromkeys(name.removeprefix("m_") for name in vars))
		invalid = [field for field in fields if field not in self.dataVars + ["mask"]]
		if invalid:
			raise ValueError(f"Variables not in dataset: {invalid}")
		if fields and "mask" not in fields:
			fields.append("mask")

		bounds = self.sb
		start, end = bounds[operator.index(index)]
		extent = (start, end + 1)

		pending = {}
		for field in fields:
			variable = self.ds[field].variable
			# Accessing .data on an unchunked file would read the entire field.
			if variable._in_memory:
				continue
			layer = _RayBlocks.for_array(variable.data) if variable.chunks is not None else None
			if layer is not None and extent in layer.positions:
				ranges = list(layer.positions)
				parts = list(layer.parts)
				position = layer.positions[extent]
			else:
				ranges = self._ray_ranges(bounds)
				if variable.chunks is None:
					variable = variable.chunk({"velocity": tuple(stop - start for start, stop in ranges)})
				array = variable.data
				parts = [array[:, start:stop] for start, stop in ranges]
				position = ranges.index(extent)
			if not isinstance(parts[position], np.ndarray):
				pending[field] = (ranges, parts, position)

		loaded = d.compute(*(parts[position] for _, parts, position in pending.values()))
		for (field, (ranges, parts, position)), ray in zip(pending.items(), loaded):
			parts[position] = ray
			self.ds[field].data = _RayBlocks.from_parts(parts, ranges)

	def _ray_ranges(self, bounds: NDArray) -> List[Tuple[int, int]]:
		# A sweep sliced along time can still contain bins outside its rays.
		ranges = []
		last = 0
		for start, stop in sorted({(int(start), int(end) + 1) for start, end in bounds}):
			if start < last:
				raise ValueError("Spectral ray boundaries overlap.")
			if start > last:
				ranges.append((last, start))
			ranges.append((start, stop))
			last = stop
		if last < self.ds.sizes["velocity"]:
			ranges.append((last, self.ds.sizes["velocity"]))
		return ranges

	def validateSelf(self) -> bool:
		base = super()._validateSelf()
		if not base:
			return False
		if not (self.ds.attrs["frxx_data_type"] == 'spectra'):
			return False
		return True
	
	@property
	def beamSpec(self) -> str:
		return self.ds.attrs["beam_spec"]
	
	@property
	def fourierSpec(self) -> str:
		return self.ds.attrs["fourier_spec"]

	@property
	def pb(self) -> NDArray:
		return np.ascontiguousarray(self.ds["pulse_boundaries"].data).astype(np.int64)
	
	@property
	def vlens(self) -> NDArray:
		self.ds["vlens"].data = np.ascontiguousarray(self.ds["vlens"].data)
		return self.ds["vlens"].data

	@property
	def sb(self) -> NDArray:
		return self.ds["spectra_boundaries"].to_numpy()
	
	@property
	def mask(self) -> Sequence[SpectralRay]:
		if "mask" not in self.ds:
			raise AttributeError("Mask has not been set.")
		return _SpectralRays(self, "mask")

	def __getattr__(self, name) -> Sequence[SpectralRay]:
		if name.startswith("_"):
			raise AttributeError(name)
		masked = name.startswith("m_")
		return self.getDataField(name[2:] if masked else name, masked=masked)

	def getDataField(self, name: str, *, masked: bool = False, mask_bits: int = masks.DATA_BITS) -> Sequence[SpectralRay]:
		"""Return a named spectral field indexed by ray."""
		if name not in self.dataVars or name not in self.ds:
			raise AttributeError(f"'{name}' not found in dataset.")
		return _SpectralRays(self, name, masked, mask_bits)

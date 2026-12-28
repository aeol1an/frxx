import numpy as np
import xarray as xr
import dask.array as da

from pathlib import Path
import json

from numpy.typing import NDArray
from typing import List, Tuple, Union, cast
from collections.abc import Sequence
import warnings

from datetime import datetime

from ..utils import pathUtils, SourceFile, cfUtils
from .. import masks
from .frxxData import _FILL_VALUES, _apply_mask, frxxData

_IQ_DIMS = ("pol", "range", "time", "iqdim")
_IQ_PULSE_CHUNK = 1000
_WAVEFORM_VARS = frozenset({
	"waveform_iq", "waveform_sample_count", "waveform_name", "pulse_waveform_index",
	"anchor_waveform_index", "anchor_name", "anchor_origin", "anchor_length",
	"anchor_input_origin", "anchor_output_origin", "anchor_max_data_length",
	"anchor_subcarrier_frequency", "anchor_sensitivity_gain", "anchor_filter_gain",
	"anchor_full_scale", "anchor_lower_bound_frequency", "anchor_upper_bound_frequency",
})


def _align_waveform_catalogs(left, right):
	"""Give both IQ inputs a common catalog and preserve their pulse assignments."""
	index_name = "pulse_waveform_index"
	catalogs = [
		ds[[name for name, var in ds.data_vars.items() if {"waveform", "anchor"}.intersection(var.dims)]]
		for ds in (left, right)
	]
	if catalogs[0].equals(catalogs[1]):
		return left, right

	waves, anchors, inputs = [], [], []
	offset = 0
	for ds, catalog in zip((left, right), catalogs):
		index = ds[index_name]
		inputs.append(ds.drop_dims(["waveform", "waveform_sample", "anchor"]).assign(
			{index_name: xr.where(index >= 0, index + offset, index)}
		))
		waves.append(catalog[[name for name in catalog if "waveform" in catalog[name].dims]])
		anchor = catalog[[name for name in catalog if "anchor" in catalog[name].dims]]
		anchors.append(anchor.assign(anchor_waveform_index=anchor["anchor_waveform_index"] + offset))
		offset += catalog.sizes["waveform"]

	depth = max(wave.sizes["waveform_sample"] for wave in waves)
	waves = [wave.pad(waveform_sample=(0, depth - wave.sizes["waveform_sample"])) for wave in waves]
	catalog = xr.merge([xr.concat(waves, dim="waveform"), xr.concat(anchors, dim="anchor")])
	return tuple(ds.assign(catalog.data_vars) for ds in inputs)


def readIQFragments(fragments, *, dtype: str):
	"""Read selected inclusive pulse ranges from other frxx IQ files."""
	from ..io import frxxDataFromFile

	def read(fragment):
		path = pathUtils.jsonToPath(fragment["input"]["path"])
		field = fragment["input"]["field"]
		first, last = fragment["pulses"]
		ds = frxxDataFromFile(path).ds
		try:
			if ds.attrs["frxx_data_type"] != "IQ" or field not in ds or ds[field].dims != _IQ_DIMS:
				raise ValueError(f"{path} does not contain IQ field {field!r}.")
			if not 0 <= first <= last < ds.sizes["time"]:
				raise IndexError(f"IQ pulse range [{first}, {last}] is outside {path}.")
			return ds[field].isel(time=slice(first, last + 1)).compute(scheduler="synchronous").values
		finally:
			ds.close()

	if not fragments:
		raise ValueError("An IQ field needs at least one source fragment.")
	first = read(fragments[0])
	if len(fragments) == 1:
		return first
	length = sum(last - start + 1 for start, last in (fragment["pulses"] for fragment in fragments))
	result = np.empty((*first.shape[:2], length, first.shape[3]), dtype=dtype)
	stop = first.shape[2]
	result[:, :, :stop, :] = first
	del first
	for fragment in fragments[1:]:
		pulses = read(fragment)
		end = stop + pulses.shape[2]
		result[:, :, stop:end, :] = pulses
		stop = end
	return result


class IQ(frxxData):
	def __init__(self, ds: xr.Dataset | None = None):
		super().__init__()
		
		self.nonDataVars += [
			"iqdim",
			"Zcal",
			"Dcal",
			"Pcal",
			"mask",
		]

		self.requiredBools["iqdim"] = False
		self.requiredBools["calibration"] = False
		self.requiredBools["source_file"] = False
		self.optionalBools["waveform_catalog"] = False

		if ds is None:
			#create new
			self.ds.attrs["frxx_data_type"] = "IQ"

			#add iq dimension
			self.ds = self.ds.assign_coords(
				iqdim=np.arange(2)
			)
			self.ds["iqdim"].attrs = {
				"long_name": "In-Phase/Quadrature",
				"indices": "index 0 real component, index 1 imaginary component"
			}
			self.ds["iqdim"].encoding = {
				"dtype": "int32",
				"_FillValue": _FILL_VALUES["int32"]
			}
			self.requiredBools["iqdim"] = True

		else:
			self._open_dataset(ds)
			self.checkRequiredFields()
			valid = self.validateSelf()
			if not valid:
				raise RuntimeError("Invalid frxxIQ format. See above.")
			self.dataVars = [
				name for name, field in self.ds.data_vars.items() if field.dims == _IQ_DIMS
			]
			self.ds.attrs["data_vars"] = json.dumps(self.dataVars)

	def setCal(self, Zcal_db: Union[NDArray[np.floating], Sequence[float]], Dcal_db: float | None = None, Pcal_deg: float | None = None):
		if not self.requiredBools["pol"]:
			raise RuntimeError("Number of polarizations not set yet.")
		nPol = len(self.ds["pol"])
		if len(Zcal_db) != nPol:
			raise RuntimeError("Zcal array length should equal number of polarizations.")
		if nPol == 2 and ((Dcal_db is None) or (Pcal_deg is None)):
			raise RuntimeError("Need Dcal and Pcal for dual pol. If not known, give 0.")
		
		self.ds["Zcal"] = xr.DataArray(
			data = np.array(Zcal_db),
			dims = ["pol"],
			attrs = {
				"units": "dB",
				"long_name": "reflectivity_calibration",
			}
		)
		self.ds["Zcal"].encoding = {
			"dtype": "float64",
			"_FillValue": _FILL_VALUES["float64"]
		}

		if nPol == 2:
			self.ds["Dcal"] = xr.DataArray(
				data = np.array(Dcal_db),
				dims = [],
				attrs = {
					"units": "dB",
					"long_name": "differential_reflectivity_calibration",
				}
			)
			self.ds["Dcal"].encoding = {
				"dtype": "float64",
				"_FillValue": _FILL_VALUES["float64"]
			}
			self.ds["Pcal"] = xr.DataArray(
				data = np.array(Pcal_deg),
				dims = [],
				attrs = {
					"units": "degrees",
					"long_name": "differential_phase_calibration",
				}
			)
			self.ds["Pcal"].encoding = {
				"dtype": "float64",
				"_FillValue": _FILL_VALUES["float64"]
			}

		self.requiredBools["calibration"] = True

	def setSourceFile(self, filename: str | Path):
		if not self.requiredBools["time"]:
			raise RuntimeError("Need to call setTime function so "
							   "that number of elements are known.")
		
		sfJson = {
			"files": [
				SourceFile.makeFromPathAndLength(
					filename, 
					len(self.ds["time"])
				).toJson()
			]
		}
		self.ds.attrs["source_files"] = json.dumps(sfJson, indent='\t')

		self.requiredBools["source_file"] = True

	def editPlatformPrefix(self, platform: str, prefix: str):
		if not self.requiredBools["source_file"]:
			raise RuntimeError("Source file needs to be set first!")
		
		sfJson = json.loads(self.ds.attrs["source_files"])
		for i in range(len(sfJson["files"])):
			sfJson["files"][i] = SourceFile.makeFromJson(sfJson["files"][i])\
				.editPlatformPrefix(platform, prefix).toJson()
		self.ds.attrs["source_files"] = json.dumps(sfJson, indent='\t')

	def addDataField(self, name: str, data: NDArray, attrs, encoding):
		if not all(self.requiredBools.values()):
			raise ValueError("Set all IQ object variables.")
		self._validate_output_names([name])

		field_encoding = dict(encoding)
		n_time = self.ds.sizes["time"]
		if n_time > 0:
			field_encoding.setdefault(
				"chunksizes",
				(self.ds.sizes["pol"], self.ds.sizes["range"], min(_IQ_PULSE_CHUNK, n_time), 2),
			)

		self.ds[name] = self._constructDataArray(
			data = data,
			dims = list(_IQ_DIMS),
			attrs = attrs,
			encoding = field_encoding
		)
		self._addDataVarToList(name)

	def setMask(self, mask: NDArray | da.Array, comment: str = ""):
		"""Set shared or per-polarization exclusion flags."""
		if mask.ndim not in (2, 3):
			raise ValueError("IQ mask must have shape (range, time) or (pol, range, time).")
		dims = ("range", "time") if mask.ndim == 2 else ("pol", "range", "time")
		if mask.shape != tuple(self.ds.sizes[dim] for dim in dims):
			raise ValueError("IQ mask must have shape (range, time) or (pol, range, time).")
		encoding = masks.MASK_ENCODING.copy()
		n_time = self.ds.sizes["time"]
		if n_time > 0:
			encoding["chunksizes"] = tuple(
				min(_IQ_PULSE_CHUNK, n_time) if dim == "time" else self.ds.sizes[dim]
				for dim in dims
			)
		self.ds["mask"] = self._constructDataArray(
			data=masks.as_flags(mask),
			dims=list(dims),
			attrs=masks.mask_attrs(comment),
			encoding=encoding,
		)

	def save(self, filename: str | Path, *, omit: Sequence[str] | str = (), engine: str | None = None,
			 overwrite: bool = True):
		n_time = self.ds.sizes.get("time", 0)
		if n_time > 0:
			for name in self.dataVars + (["mask"] if "mask" in self.ds else []):
				var = self.ds[name]
				if "time" in var.dims and not var.encoding.get("chunksizes"):
					var.encoding.pop("contiguous", None)
					var.encoding["chunksizes"] = tuple(
						min(_IQ_PULSE_CHUNK, n_time) if dim == "time" else self.ds.sizes[dim]
						for dim in var.dims
					)
		super().save(filename, omit=omit, engine=engine, overwrite=overwrite)

	def constructFilename(self) -> str:
		return super()._constructFilename("frxxIQ")
	
	def checkRequiredFields(self):
		super()._checkRequiredFields()

		#check iqdim
		vars = ["iqdim"]
		self.requiredBools["iqdim"] = self._checkVars(vars)

		#check calibration
		self.requiredBools["calibration"] = (
			self._checkVars(["Zcal"])
			and (self._checkVars(["Dcal", "Pcal"]) if len(self.ds["pol"]) == 2 else True)
		)

		#setSourceFile function
		attrs = ["source_files"]
		self.requiredBools["source_file"] = self._checkAttrs(attrs)

	def validateSelf(self) -> bool:
		base = super()._validateSelf()
		if not base:
			return False
		if not (self.ds.attrs["frxx_data_type"] == 'IQ'):
			return False
		present = _WAVEFORM_VARS.intersection(self.ds.variables)
		self.optionalBools["waveform_catalog"] = present == _WAVEFORM_VARS
		if present and not self.optionalBools["waveform_catalog"]:
			missing = ", ".join(sorted(_WAVEFORM_VARS - present))
			raise ValueError(f"Incomplete IQ waveform metadata. Missing variables: {missing}")
		return True
	
	def _concat_data(self, other: "IQ") -> xr.Dataset:
		datasets = (self.ds, other.ds)
		has_waveform = [iq.optionalBools["waveform_catalog"] for iq in (self, other)]
		if all(has_waveform):
			datasets = _align_waveform_catalogs(*datasets)
		elif any(has_waveform):
			index = has_waveform.index(True)
			known, unknown = datasets[index], datasets[1 - index]
			unknown = unknown.assign({
				name: known[name] for name in _WAVEFORM_VARS if name != "pulse_waveform_index"
			}).assign(pulse_waveform_index=("time", np.full(unknown.sizes["time"], -1, dtype=np.int32)))
			datasets = (known, unknown) if index == 0 else (unknown, known)
		fields = [ds["mask"] for ds in datasets if "mask" in ds]
		if not fields:
			return cfUtils.cfConcat(*datasets)
		per_pol = any("pol" in field.dims for field in fields)
		inputs = []
		for ds in datasets:
			field = ds.get("mask")
			if field is None:
				shape = (ds.sizes["range"], ds.sizes["time"])
				field = xr.DataArray(np.broadcast_to(np.uint64(0), shape), dims=("range", "time"),
									 attrs=fields[0].attrs)
				field.encoding = masks.MASK_ENCODING.copy()
			if per_pol and "pol" not in field.dims:
				field = field.expand_dims(pol=ds["pol"])
			inputs.append(ds.assign(mask=field))
		return cfUtils.cfConcat(*inputs)

	def concat(self, other: "IQ") -> "IQ":
		merged = self._concat_data(other)

		def absolute_sources(iq):
			sources = json.loads(iq.ds.attrs["source_files"])
			for record in sources["files"]:
				path = record["file"]
				if path != "hardware" and not pathUtils.jsonToPath(path).is_absolute():
					record["file"] = pathUtils.rebasePathJson(path, iq.ds.encoding.get("source"), None)
			return sources

		selfSfJson = absolute_sources(self)
		otherSfJson = absolute_sources(other)

		selfFiles = [SourceFile.makeFromJson(f) for f in selfSfJson["files"]]
		otherFiles = [SourceFile.makeFromJson(f) for f in otherSfJson["files"]]

		for fileToAdd in otherFiles:
			if fileToAdd.isHardware:
				if selfFiles[-1].isHardware:
					selfFiles[-1] += fileToAdd
				else:
					selfFiles.append(fileToAdd)
			else:
				fileToAdd.pathJson = cast(dict, fileToAdd.pathJson)
				lastFile = selfFiles[-1]
				if not lastFile.isHardware:
					lastFile.pathJson = cast(dict, lastFile.pathJson)
					if pathUtils.pathJsonEqual(fileToAdd.pathJson, lastFile.pathJson):
						selfFiles[-1] += fileToAdd
						continue
				for searchFile in selfFiles[:-1]:
					if not searchFile.isHardware:
						searchFile.pathJson = cast(dict, searchFile.pathJson)
						if pathUtils.pathJsonEqual(fileToAdd.pathJson, searchFile.pathJson):
							raise RuntimeError("Source file to add was found in the non-last position. "
												"Merge is for immediate concatenations!")
				selfFiles.append(fileToAdd)

		selfSfJson["files"] = [f.toJson() for f in selfFiles]
		merged.attrs["source_files"] = json.dumps(selfSfJson, indent='\t')

		ret = IQ(merged)
		return ret

	def __add__(self, other: "IQ") -> "IQ":
		return self.concat(other)
	def __radd__(self, other: "int | IQ") -> "IQ":
		if type(other) is int:
			if other != 0:
				raise ValueError("Cannot add with nonzero.")
			return self
		other = cast("IQ", other)
		if type(other) is not type(self):
			raise ValueError(f"LHS needs to be {type(self)}")
		return other.__add__(self)
	def __iadd__(self, other: "IQ") -> "IQ":
		merged = self.concat(other)
		self.ds, self.dataVars = merged.ds, merged.dataVars
		self.optionalBools["waveform_catalog"] = merged.optionalBools["waveform_catalog"]
		return self
	
	def breakAt(self, index: int, newVol: bool = False) -> Tuple["IQ", "IQ"]:
		ds1, ds2 = cfUtils.cfBreakAt(self.ds, index, newVol)
		if (ds1 is None) or (ds2 is None):
			raise ValueError("Index must be 1 to len(ds)-1.")
		
		sfJson = json.loads(self.ds.attrs["source_files"])
		files = [SourceFile.makeFromJson(f) for f in sfJson["files"]]

		ds1Files: List[SourceFile] = []
		ds2Files: List[SourceFile] = []
		accumulated = 0

		for f in files:
			nRays = f.nRays()

			if accumulated + nRays <= index:
				ds1Files.append(f)
			elif accumulated >= index:
				ds2Files.append(f)
			else:
				# Break falls within this file
				remaining = index - accumulated
				if f.isHardware:
					left, right = f.breakAt(remaining)
				else:
					count = 0
					originalIndex = None
					for start, end in f.indices:
						pairSize = end - start + 1
						if count + pairSize >= remaining:
							originalIndex = start + (remaining - count)
							break
						count += pairSize
					left, right = f.breakAt(originalIndex)
				ds1Files.append(left)
				ds2Files.append(right)

			accumulated += nRays

		# Validate ray counts match time dimension lengths
		ds1RayCount = sum(f.nRays() for f in ds1Files)
		ds2RayCount = sum(f.nRays() for f in ds2Files)
		if ds1RayCount != ds1.sizes["time"]:
			raise RuntimeError(f"ds1 source file ray count ({ds1RayCount}) "
							f"does not match time dimension ({ds1.sizes['time']}).")
		if ds2RayCount != ds2.sizes["time"]:
			raise RuntimeError(f"ds2 source file ray count ({ds2RayCount}) "
							f"does not match time dimension ({ds2.sizes['time']}).")

		ds1SfJson = {**sfJson, "files": [f.toJson() for f in ds1Files]}
		ds2SfJson = {**sfJson, "files": [f.toJson() for f in ds2Files]}

		ds1.attrs["source_files"] = json.dumps(ds1SfJson, indent='\t')
		ds2.attrs["source_files"] = json.dumps(ds2SfJson, indent='\t')
		if "source" in self.ds.encoding:
			ds1.encoding["source"] = ds2.encoding["source"] = self.ds.encoding["source"]

		IQ1 = IQ(ds1)
		IQ1.checkRequiredFields()
		if not IQ1.validateSelf():
			raise RuntimeError("Something went wrong breaking ds1.")
		
		IQ2 = IQ(ds2)
		IQ2.checkRequiredFields()
		if not IQ2.validateSelf():
			raise RuntimeError("Something went wrong breaking ds2.")
		
		return IQ1, IQ2
	
	@property
	def iq(self):
		return self.getIQ()
	
	@property
	def iqh(self):
		return self.getIQ(pol=0)
	
	@property
	def iqv(self):
		return self.getIQ(pol=1)

	@property
	def mask(self) -> NDArray | da.Array | None:
		"""The optional IQ exclusion flags."""
		if "mask" in self.ds:
			return self.ds["mask"].data
		return None

	def getIQ(self, name: str = "iq", *, pol: int | None = None, masked: bool = False,
			pulses: slice | None = None, mask_bits: int = masks.DATA_BITS):
		"""Read complex samples from a named field. Pulse slices retain their axes."""
		return self._getIQ(self.ds, name, pol=pol, masked=masked, pulses=pulses, mask_bits=mask_bits)

	@staticmethod
	def _getIQ(ds: xr.Dataset, name: str, *, pol: int | None, masked: bool, pulses: slice | None,
			   mask_bits: int = masks.DATA_BITS):
		if name not in ds.data_vars or ds[name].dims != _IQ_DIMS:
			raise ValueError(f"IQ field {name!r} is missing or does not have dimensions {_IQ_DIMS}.")
		data = ds[name]
		if pulses is not None:
			data = data.isel(time=pulses)
		if pol == 1 and data.sizes["pol"] != 2:
			raise ValueError("Vertical channel IQ is available only for dual-pol data.")
		if pol is None and data.sizes["pol"] == 1:
			pol = 0
		if pol is not None:
			data = data.isel(pol=pol)
		samples = data.data.astype(np.float32, copy=False)
		if (masked or pulses is not None) and isinstance(samples, da.Array):
			samples = samples.rechunk({samples.ndim - 1: 2})
		else:
			samples = np.ascontiguousarray(samples)
		complex_samples = samples.view(np.complex64).squeeze(axis=-1)
		field = ds.get("mask") if masked else None
		result = complex_samples
		if field is not None:
			if pulses is not None:
				field = field.isel(time=pulses)
			if pol is not None:
				field = field.isel(pol=pol, missing_dims="ignore")
			result = _apply_mask(result, field.data, mask_bits)
		return result if pulses is not None else result.squeeze()

	@property
	def m_iq(self):
		return self.getIQ(masked=True)

	@property
	def m_iqh(self):
		return self.getIQ(pol=0, masked=True)

	@property
	def m_iqv(self):
		return self.getIQ(pol=1, masked=True)

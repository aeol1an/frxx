from pathlib import Path
from typing import Tuple, TypeAlias

import dask as d
import dask.array as da
import numpy as np
from numpy.typing import NDArray

from ...core import IQ, moments
from ...core.frxxData import _FILL_VALUES
from ...io import DelayedCompute
from ...masks import SNRH_THRESHOLD, SNRV_THRESHOLD, flag_where
from ...utils import findPulseBoundaries
from .. import algs

Complex64Array: TypeAlias = NDArray[np.complex64]
Complex128Array: TypeAlias = NDArray[np.complex128]


def _processRays(
	iqh: Complex64Array,
	iqv: Complex64Array,
	pulseBoundaries: NDArray[np.int64],
	lags: NDArray[np.int32] | None = None,
) -> tuple[Complex128Array, Complex128Array, Complex128Array]:
	if iqh.shape != iqv.shape:
		raise ValueError("Two array shapes not equal.")
	if pulseBoundaries.ndim != 2 or pulseBoundaries.shape[1] < 2:
		raise ValueError("pulseBoundaries must have at least two columns")
	lag_values = [0, 1] if lags is None else [int(lag) for lag in np.asarray(lags, dtype=np.int32)]

	n_rays = pulseBoundaries.shape[0]
	n_range, n_time = iqh.shape

	def process_ray(first: int, last: int):
		if first < 0 or last < first or last > n_time:
			raise IndexError("pulse boundary is outside the IQ matrix")
		iqhs = np.ascontiguousarray(iqh[:, first:last], dtype=np.complex64)
		iqvs = np.ascontiguousarray(iqv[:, first:last], dtype=np.complex64)
		rv = algs.ACF.computeRay_M(iqvs, iqvs, 0)
		rx = algs.ACF.computeRay_M(iqhs, iqvs, 0)
		rh = [algs.ACF.computeRay_M(iqhs, iqhs, lag) for lag in lag_values]
		return rh, rv, rx

	tasks = [
		d.delayed(process_ray)(int(pulseBoundaries[t, 0]), int(pulseBoundaries[t, 1]))  # type: ignore
		for t in range(n_rays)
	]
	computed = d.compute(*tasks, scheduler="threads")

	RH = np.empty((len(lag_values), n_rays, n_range), dtype=np.complex128)
	RV = np.empty((n_rays, n_range), dtype=np.complex128)
	RX = np.empty((n_rays, n_range), dtype=np.complex128)
	for t, (rh, rv, rx) in enumerate(computed):
		RV[t] = rv
		RX[t] = rx
		for lag_index, rhl in enumerate(rh):
			RH[lag_index, t] = rhl
	return RH, RV, RX


def _compute_acf_fields(
	iqh,
	iqv,
	*,
	pulseBoundaries,
	rkm,
	va: float,
	zcalh: float,
	dcal: float,
	pcal: float,
	N0h: float,
	N0v: float,
	phaseReversed: bool,
	gstep: int,
	SNRthresholddB: Tuple[float, float],
	subtractNoiseEstimate: bool,
	iq_mask=None,
):
	iqh_arr = np.asarray(iqh, dtype=np.complex64)
	iqv_arr = np.asarray(iqv, dtype=np.complex64)
	pb = np.asarray(pulseBoundaries, dtype=np.int64)
	rkm_arr = np.asarray(rkm, dtype=np.float32)

	R = _processRays(iqh_arr, iqv_arr, pb, np.array([0, 1], dtype=np.int32))
	Rh, Rv, Rx = tuple(algs.res.averageAlongRange(r, gstep) for r in R)

	N0hLin = 10 ** (0.1 * N0h)
	N0vLin = 10 ** (0.1 * N0v)

	Sh = np.abs(Rh[0]) - (N0hLin if subtractNoiseEstimate else 0)
	Sv = np.abs(Rv) - (N0vLin if subtractNoiseEstimate else 0)

	Sh[Sh <= 0] = np.nan
	Sv[Sh <= 0] = np.nan

	DBZ = 10 * np.log10(Sh * (rkm_arr ** 2)) + zcalh
	s = -1 if phaseReversed else 1
	VEL = s * -va / np.pi * np.angle(Rh[1])
	WIDTH = np.sqrt(2) * va / np.pi * np.sqrt(np.abs((np.log(Sh / np.abs(Rh[1])))))
	ZDR = 10 * np.log10(Sh / Sv) + dcal

	PHIDP = np.angle(Rx) / np.pi * 180 + pcal
	PHIDP[PHIDP < -180] += 360
	PHIDP[PHIDP > 180] -= 360

	RHOHV = np.abs(Rx) / np.sqrt(Sh * Sv)
	SNRH = 10 * np.log10(Sh / N0hLin)
	SNRV = 10 * np.log10(Sv / N0vLin)

	mask = (flag_where(~(SNRH > SNRthresholddB[0]), SNRH_THRESHOLD)
			| flag_where(~(SNRV > SNRthresholddB[1]), SNRV_THRESHOLD))
	if iq_mask is not None:
		iq_mask_arr = np.asarray(iq_mask)
		group_starts = np.arange(0, iq_mask_arr.shape[-2], gstep)
		for ray, (start, stop) in enumerate(pb):
			# The native ACF uses the second boundary as an exclusive stop.
			flags = np.bitwise_or.reduce(iq_mask_arr[..., start:stop], axis=-1)
			if flags.ndim == 2:
				flags = np.bitwise_or.reduce(flags, axis=0)
			mask[ray] |= np.bitwise_or.reduceat(flags, group_starts)

	return (
		DBZ.astype(np.float32),
		VEL.astype(np.float32),
		WIDTH.astype(np.float32),
		ZDR.astype(np.float32),
		PHIDP.astype(np.float32),
		RHOHV.astype(np.float32),
		SNRH.astype(np.float32),
		SNRV.astype(np.float32),
		mask,
	)


def calculateDualPolPPIACF(
	iq: IQ,
	azSpacingDeg: float = 1.0,
	beamOverlapDeg: float = 0.0,
	gstep: int = 1,
	SNRthresholddB: Tuple[float, float] = (-np.inf, -np.inf),
	subtractNoiseEstimate: bool = True,
	delayed: bool = False,
	*,
	iq_iq: str = "iq",
	out_DBZ: str = "DBZ",
	out_VEL: str = "VEL",
	out_WIDTH: str = "WIDTH",
	out_ZDR: str = "ZDR",
	out_PHIDP: str = "PHIDP",
	out_RHOHV: str = "RHOHV",
	out_SNRH: str = "SNRH",
	out_SNRV: str = "SNRV",
) -> moments:
	"""Calculate dual-pol moments from a named IQ field."""
	if len(iq.ds["sweep"]) != 1:
		raise ValueError("IQ data should have one sweep per Dataset.")

	va = float(iq.va[0])

	iqh = iq.getIQ(iq_iq, pol=0, pulses=slice(None))
	iqv = iq.getIQ(iq_iq, pol=1, pulses=slice(None))
	az = iq.az
	el = iq.el

	time = iq.time
	range_gates = iq.rm
	if gstep > 1:
		range_gates = algs.res.averageAlongRange(range_gates[None, :], gstep)[0]
	rkm = range_gates * np.float32(0.001)

	zcalh, _zcalv = tuple(float(v) for v in iq.ds["Zcal"].values)
	zcalh = zcalh + 8
	dcal = float(iq.ds["Dcal"].values)
	pcal = float(iq.ds["Pcal"].values)

	N0h, N0v = tuple(float(v) for v in iq.ds["noise"].values)

	if (len(np.unique(np.rint(el))) > len(np.unique(np.rint(az))))\
		and (len(np.unique(np.rint(el))) > 5):
		raise ValueError("Elevation varies by more than 5 degrees. This might be an RHI")

	azSpacing = azSpacingDeg

	pulseBoundaries, azUnique = findPulseBoundaries(az, azSpacing, beamOverlapDeg)
	middlePulses = np.rint(pulseBoundaries.mean(axis=1)).astype(np.int32)

	mAz = azUnique
	mEl = el[middlePulses]
	mTime = time[middlePulses]

	compute_kwargs = {
		"pulseBoundaries": pulseBoundaries,
		"rkm": rkm,
		"va": va,
		"zcalh": zcalh,
		"dcal": dcal,
		"pcal": pcal,
		"N0h": N0h,
		"N0v": N0v,
		"phaseReversed": bool(iq.phaseReversed),
		"gstep": int(gstep),
		"SNRthresholddB": (float(SNRthresholddB[0]), float(SNRthresholddB[1])),
		"subtractNoiseEstimate": bool(subtractNoiseEstimate),
		"iq_mask": iq.mask,
	}

	if delayed:
		shape = (len(pulseBoundaries), len(range_gates))
		delayed_outputs = d.delayed(_compute_acf_fields, nout=9)(iqh, iqv, **compute_kwargs)  # type: ignore
		DBZ, VEL, WIDTH, ZDR, PHIDP, RHOHV, SNRH, SNRV = (
			da.from_delayed(delayed_outputs[i], shape=shape, dtype=np.float32)
			for i in range(8)
		)
		mask = da.from_delayed(delayed_outputs[8], shape=shape, dtype=np.uint64)
	else:
		DBZ, VEL, WIDTH, ZDR, PHIDP, RHOHV, SNRH, SNRV, mask = _compute_acf_fields(
			iqh, iqv, **compute_kwargs
		)

	m = moments()

	m.setInstrument(
		name=iq.ds.attrs["instrument_name"],
		institution=iq.ds.attrs["institution"],
		source="frxx",
	)
	m.setVolume(iq.vol)
	m._cpyTime(iq, mTime)
	m.setSweep(iq.sweep)
	m.setRange(range_gates, len(iq.rm) % gstep == 0)
	m.setPosition(*iq.pos.values())
	m.setScanningStrategy("ppi", iq.fixedAngle)
	m.setAzimuth(mAz)
	m.setElevation(mEl)
	m.setPulseWidthSeconds(iq.pw[middlePulses])
	m.setPrtSeconds(iq.prt[middlePulses])
	m.setWavelengthMeters(iq.wavelength[middlePulses])
	m.setPhaseDirection(iq.ds.attrs["phase_direction"])
	m.setPol(2)
	m.setNoisedB(iq.N0)
	m.setSNRThreshold(SNRthresholddB)
	m.setBeamSpec(azSpacingDeg, beamOverlapDeg)
	m.setPulseBoundaries(pulseBoundaries)
	m.setMask(mask, "Flags from contributing IQ samples and moment SNR thresholds.")

	encoding = {
		"dtype": "int16",
		"_FillValue": _FILL_VALUES["int16"],
		"scale_factor": np.float32(0.01),
		"add_offset": np.float32(0.0),
	}

	m._validate_output_names([out_DBZ, out_VEL, out_WIDTH, out_ZDR, out_PHIDP, out_RHOHV, out_SNRH, out_SNRV])
	m.addDataField(out_DBZ, DBZ, encoding=encoding,
		attrs={
			"long_name": "reflectivity",
			"standard_name": "equivalent_reflectivity_factor",
			"units": "dBZ",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_VEL, VEL, encoding=encoding,
		attrs={
			"long_name": "doppler_velocity",
			"standard_name": "radial_velocity_of_scatterers_away_from_instrument",
			"units": "m/s",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_WIDTH, WIDTH, encoding=encoding,
		attrs={
			"long_name": "spectrum_width",
			"standard_name": "doppler_spectrum_width",
			"units": "m/s",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_ZDR, ZDR, encoding=encoding,
		attrs={
			"long_name": "differential_reflectivity",
			"standard_name": "log_differential_reflectivity_hv",
			"units": "dB",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_PHIDP, PHIDP, encoding=encoding,
		attrs={
			"long_name": "differential_phase",
			"standard_name": "differential_phase_hv",
			"units": "degrees",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_RHOHV, RHOHV, encoding=encoding,
		attrs={
			"long_name": "cross_correlation_ratio",
			"standard_name": "cross_correlation_ratio_hv",
			"units": "unitless",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_SNRH, SNRH, encoding=encoding,
		attrs={
			"long_name": "horizontal_channel_signal_to_noise_ratio",
			"standard_name": "signal_to_noise_ratio_h",
			"units": "dB",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_SNRV, SNRV, encoding=encoding,
		attrs={
			"long_name": "vertical_channel_signal_to_noise_ratio",
			"standard_name": "signal_to_noise_ratio_v",
			"units": "dB",
			"grid_mapping": "grid_mapping",
		}
	)

	return m


def _acf_recipe_builder(
	result: moments,
	iq: IQ,
	azSpacingDeg: float = 1.0,
	beamOverlapDeg: float = 0.0,
	gstep: int = 1,
	SNRthresholddB: Tuple[float, float] = (-np.inf, -np.inf),
	subtractNoiseEstimate: bool = True,
	delayed: bool = True,
	*,
	iq_iq: str = "iq",
	out_DBZ: str = "DBZ",
	out_VEL: str = "VEL",
	out_WIDTH: str = "WIDTH",
	out_ZDR: str = "ZDR",
	out_PHIDP: str = "PHIDP",
	out_RHOHV: str = "RHOHV",
	out_SNRH: str = "SNRH",
	out_SNRV: str = "SNRV",
) -> list[str]:
	source = iq.ds.encoding.get("source")
	if not source:
		raise ValueError("Saving a lazy ACF moment recipe requires an IQ input file path.")
	iq_path = Path(source).resolve()

	zcalh, _zcalv = tuple(float(v) for v in iq.ds["Zcal"].values)
	N0h, N0v = tuple(float(v) for v in iq.ds["noise"].values)
	rkm = result.rm * np.float32(0.001)

	recipe = DelayedCompute()
	kwargs = {
		"iqh": recipe.dependency(iq_path, "IQ", iq_iq, pol=0),
		"iqv": recipe.dependency(iq_path, "IQ", iq_iq, pol=1),
		"pulseBoundaries": result.ds["pulse_boundaries"].values,
		"rkm": rkm,
		"va": float(iq.va[0]),
		"zcalh": zcalh + 8.0,
		"dcal": float(iq.ds["Dcal"].values),
		"pcal": float(iq.ds["Pcal"].values),
		"N0h": N0h,
		"N0v": N0v,
		"phaseReversed": bool(iq.phaseReversed),
		"gstep": int(gstep),
		"SNRthresholddB": [float(SNRthresholddB[0]), float(SNRthresholddB[1])],
		"subtractNoiseEstimate": bool(subtractNoiseEstimate),
	}
	if iq.mask is not None:
		kwargs["iq_mask"] = recipe.dependency(iq_path, "IQ", "mask")

	omitted = [out_DBZ, out_VEL, out_WIDTH, out_ZDR, out_PHIDP, out_RHOHV, out_SNRH, out_SNRV, "mask"]
	recipe.addComputation(_compute_acf_fields, omitted, kwargs, scope="file")
	result.setDelayedCompute(recipe)
	return omitted


# CLI
CLI_FUNCTIONS = {"calculateDualPolPPIACF": calculateDualPolPPIACF}
CLI_RECIPE_BUILDERS = {"calculateDualPolPPIACF": _acf_recipe_builder}

from ...core import IQ, moments
from ...core.frxxData import _FILL_VALUES
from ...masks import SNRH_THRESHOLD, SNRV_THRESHOLD, flag_where

from ...utils import findPulseBoundaries
from .. import algs

from typing import TYPE_CHECKING, Tuple, TypeAlias

import numpy as np

from numpy.typing import NDArray

Complex64Array: TypeAlias = NDArray[np.complex64]
Complex128Array: TypeAlias = NDArray[np.complex128]

if TYPE_CHECKING:
	def _processRays(
		iqh: Complex64Array,
		iqv: Complex64Array,
		pulseBoundaries: NDArray[np.int64],
		lags: NDArray[np.int32] = ...,
	) -> tuple[Complex128Array, Complex128Array, Complex128Array]: ...
else:
	from ._standard import _processRays

def calculateDualPolPPIACF(
		iq: IQ, 
		azSpacingDeg: float = 1.0, beamOverlapDeg: float = 0.0, gstep: int = 1,
		SNRthresholddB: Tuple[float,float] = (-np.inf, -np.inf), 
		subtractNoiseEstimate: bool = True,
	*, iq_iq: str = "iq",
	out_DBZ: str = "DBZ", out_VEL: str = "VEL", out_WIDTH: str = "WIDTH",
	out_ZDR: str = "ZDR", out_PHIDP: str = "PHIDP", out_RHOHV: str = "RHOHV",
	out_SNRH: str = "SNRH", out_SNRV: str = "SNRV",
) -> moments:
	"""Calculate dual-pol moments from a named IQ field."""
	if len(iq.ds["sweep"]) != 1:
		raise ValueError("IQ data should have one sweep per Dataset.")

	va = iq.va[0]

	iqh, iqv = iq.getIQ(iq_iq, pol=0), iq.getIQ(iq_iq, pol=1)
	az = iq.az
	el = iq.el

	time = iq.time
	range_gates = iq.rm
	if gstep > 1:
		range_gates = algs.res.averageAlongRange(range_gates[None, :], gstep)[0]
	rkm = range_gates * np.float32(0.001)

	zcalh, zcalv = tuple(iq.ds["Zcal"].values)
	zcalh = zcalh+8
	dcal = float(iq.ds["Dcal"].values)
	pcal = float(iq.ds["Pcal"].values)

	N0h, N0v = tuple(iq.ds["noise"].values)

	if (len(np.unique(np.rint(el))) > len(np.unique(np.rint(az))))\
		and (len(np.unique(np.rint(el))) > 5):
		
		raise ValueError("Elevation varies by more than 5 degrees. This might be an RHI")
	
	azSpacing = azSpacingDeg

	pulseBoundaries, azUnique = findPulseBoundaries(az, azSpacing, beamOverlapDeg)
	middlePulses = np.rint(pulseBoundaries.mean(axis=1)).astype(np.int32)

	mAz = azUnique
	mEl = el[middlePulses]
	mTime = time[middlePulses]

	R = _processRays(iqh, iqv, pulseBoundaries, np.array([0, 1], dtype=np.int32))

	Rh, Rv, Rx = tuple(algs.res.averageAlongRange(r, gstep) for r in R)


	N0hLin = 10**(0.1 * N0h)
	N0vLin = 10**(0.1 * N0v)

	Sh = np.abs(Rh[0]) - (N0hLin if subtractNoiseEstimate else 0)
	Sv = np.abs(Rv) - (N0vLin if subtractNoiseEstimate else 0)

	Sh[Sh <= 0] = np.nan
	Sv[Sh <= 0] = np.nan

	DBZ = 10*np.log10(Sh*(rkm**2)) + zcalh

	if iq.phaseReversed:
		s = -1
	else:
		s = 1
	VEL = s * -va / np.pi * np.angle(Rh[1])

	WIDTH = np.sqrt(2) * va / np.pi * np.sqrt(np.abs((np.log(Sh / np.abs(Rh[1])))))

	ZDR = 10*np.log10(Sh/Sv) + dcal

	PHIDP = np.angle(Rx)/np.pi*180 + pcal
	PHIDP[PHIDP < -180] += 360
	PHIDP[PHIDP > 180] -= 360

	RHOHV = np.abs(Rx) / np.sqrt(Sh*Sv)

	SNRH = 10*np.log10(Sh / N0hLin)
	SNRV = 10*np.log10(Sv / N0vLin)

	m = moments()

	m.setInstrument(
		name = iq.ds.attrs["instrument_name"],
		institution = iq.ds.attrs["institution"],
		source = "frxx"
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

	mask = (flag_where(~(SNRH > SNRthresholddB[0]), SNRH_THRESHOLD)
			| flag_where(~(SNRV > SNRthresholddB[1]), SNRV_THRESHOLD))
	iq_mask = iq.mask
	if iq_mask is not None:
		iq_mask = np.asarray(iq_mask)
		group_starts = np.arange(0, iq_mask.shape[-2], gstep)
		for ray, (start, stop) in enumerate(pulseBoundaries):
			# The native ACF uses the second boundary as an exclusive stop.
			flags = np.bitwise_or.reduce(iq_mask[..., start:stop], axis=-1)
			if flags.ndim == 2:
				flags = np.bitwise_or.reduce(flags, axis=0)
			mask[ray] |= np.bitwise_or.reduceat(flags, group_starts)

	m.setMask(mask, "Flags from contributing IQ samples and moment SNR thresholds.")

	encoding = {
		"dtype": "int16",
		"_FillValue": _FILL_VALUES["int16"],
		"scale_factor": np.float32(0.01),
		"add_offset": np.float32(0.0)
	}

	m._validate_output_names([out_DBZ, out_VEL, out_WIDTH, out_ZDR, out_PHIDP, out_RHOHV, out_SNRH, out_SNRV])
	m.addDataField(out_DBZ, DBZ.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "reflectivity",
			"standard_name": "equivalent_reflectivity_factor",
			"units": "dBZ",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_VEL, VEL.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "doppler_velocity",
			"standard_name": "radial_velocity_of_scatterers_away_from_instrument",
			"units": "m/s",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_WIDTH, WIDTH.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "spectrum_width",
			"standard_name": "doppler_spectrum_width",
			"units": "m/s",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_ZDR, ZDR.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "differential_reflectivity",
			"standard_name": "log_differential_reflectivity_hv",
			"units": "dB",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_PHIDP, PHIDP.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "differential_phase",
			"standard_name": "differential_phase_hv",
			"units": "degrees",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_RHOHV, RHOHV.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "cross_correlation_ratio",
			"standard_name": "cross_correlation_ratio_hv",
			"units": "unitless",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_SNRH, SNRH.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "horizontal_channel_signal_to_noise_ratio",
			"standard_name": "signal_to_noise_ratio_h",
			"units": "dB",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(out_SNRV, SNRV.astype(np.float32), encoding=encoding,
		attrs={
			"long_name": "vertical_channel_signal_to_noise_ratio",
			"standard_name": "signal_to_noise_ratio_v",
			"units": "dB",
			"grid_mapping": "grid_mapping",
		}
	)

	return m


# CLI
CLI_FUNCTIONS = {"calculateDualPolPPIACF": calculateDualPolPPIACF}

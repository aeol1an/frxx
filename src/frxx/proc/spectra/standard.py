from ...core import IQ, moments, spectra
from ...core.frxxData import _FILL_VALUES
from ...masks import SNRH_THRESHOLD, SNRV_THRESHOLD, flag_where

from ...utils import findPulseBoundaries
from ...utils import stringUtils as su
from .. import algs

from typing import Tuple, cast
from numpy.typing import NDArray

import numpy as np

import dask as d
import dask.array as da

import operator
import warnings

import threading

# Upper limit on concurrent CUDA SDFT rays. Actual concurrency starts at one
# and adapts to measured peak VRAM usage. FFT bootstrapping and MPS stay exclusive.
torch_sdft_semaphore_slots = 4

def _processRay(
	iqh, iqv, 
	pulseBoundaries, azIncreasing, 
	az, naz, iranges,
	window, 
	swathPulses, nBootstraps, 
	K, KOffset, avgStrat, NFT,
	noisehDB, noisevDB,
	SNRHThreshold, SNRVThreshold
):
	iqhs, _, _ = algs.res.subsetIQcpp(
		iqh, az, naz, azIncreasing, 
		pulseBoundaries, iranges, swathPulses, 
		K, KOffset, avgStrat, False
	)
	iqvs, _, _ = algs.res.subsetIQcpp(
		iqv, az, naz, azIncreasing, 
		pulseBoundaries, iranges, swathPulses, 
		K, KOffset, avgStrat, False
	)

	h, v, d, r = algs.bootstrapDPSD.processRay_S(iqhs, iqvs, window, nBootstraps, K, NFT)

	m = (flag_where(~((h - noisehDB) > SNRHThreshold), SNRH_THRESHOLD)
		 | flag_where(~((v - noisevDB) > SNRVThreshold), SNRV_THRESHOLD))
	return (np.ascontiguousarray(h), np.ascontiguousarray(v),
			np.ascontiguousarray(d), np.ascontiguousarray(r), np.ascontiguousarray(m))

def processRays(
	iqh, iqv,
	pulseBoundaries, azIncreasing,
	window,
	swathPulses=-1,
	nBootstraps=50,
	K=1, KOffset=0,
	avgStrat=1,
	NFT=-1,
	noisehDB = -np.inf, noisevDB = -np.inf,
	SNRHThreshold = -np.inf, SNRVThreshold = -np.inf
):
	naz = len(pulseBoundaries)
	nr = iqh.shape[0]
	iranges = np.array([0, nr - 1], dtype=np.int64)
	nf = [NFT] * naz if NFT > 1 else [
		algs.res.subsetIQcpp(
			iqh, az, naz, azIncreasing, 
			pulseBoundaries, iranges, swathPulses, 
			K, KOffset, avgStrat, shapeOnly=True
		)[2] for az in range(naz)
	]

	call_count = 0
	
	def _processRay_precompute(iqh, iqv, *args):
		nonlocal call_count
		call_count += 1
		print(f"[{threading.current_thread().name}] _processRay call #{call_count} on az {args[2]} \n", end="", flush=True)
		#iqh, iqv = d.compute(*iq, scheduler='synchronous') #type: ignore
		return _processRay(iqh, iqv, *args)

	rays = [
		d.delayed(_processRay_precompute)( #type: ignore
			iqh, iqv, pulseBoundaries, azIncreasing,
			az, naz, iranges, window,
			swathPulses, nBootstraps, K, KOffset, avgStrat, NFT,
			noisehDB, noisevDB, SNRHThreshold, SNRVThreshold
		)
		for az in range(naz)
	]

	results = []
	for product in range(5):
		dt = np.float32 if product != 4 else np.uint64
		chunks = [
			da.from_delayed(
				rays[az][product].astype(dt, copy=False, pure=True), #type: ignore
				shape=(nr, nf[az]),
				dtype=dt,
			)
			for az in range(naz)
		]
		results.append(chunks)

	return tuple(results)



def calculatePPIDPSD(
	iq: IQ, m: moments | None = None, 
	azSpacingDeg: float | None = None, beamOverlapDeg: float | None = None,
	SNRthresholddB: Tuple[float,float] = (-np.inf, -np.inf), 
	nBootstraps: int = 50, 
	swathPulses: int | None = None, NFT: int | None = None, window: str = "blackman",
	K: int = 1, KOffset: str | None = None, avgStrat: str | None = None,
	delayed = True,
	*, iq_iq: str = "iq",
	out_PSDH: str = "PSDH", out_PSDV: str = "PSDV",
	out_sZDR: str = "sZDR", out_sRHOHV: str = "sRHOHV",
) -> spectra:
	"""Calculate PPI spectra from a named IQ field.

	Use pulse grouping from moments, or set the azimuth spacing and beam
	overlap directly. Without moments, these default to 1 and 0 degrees.
	"""
	if m is None:
		if azSpacingDeg is None:
			azSpacingDeg = 1.0
		if beamOverlapDeg is None:
			beamOverlapDeg = 0.0
	else:
		if azSpacingDeg is not None:
			warnings.warn("Overriding azSpacingDeg: using pulse grouping from passed moments.")
		if beamOverlapDeg is not None:
			warnings.warn("Overriding beamOverlapDeg: using pulse grouping from passed moments.")

	nBootstraps = operator.index(nBootstraps)
	if nBootstraps != 0 and nBootstraps < 2:
		raise ValueError("nBootstraps must be 0 or an integer greater than or equal to 2")

	if swathPulses is not None and swathPulses < 2:
		raise ValueError("swathPulses must be greater than 2.")
	if swathPulses is None:
		swathPulses = -1
	
	if NFT is not None and NFT < 2:
		raise ValueError("NFT must be greater than 2.")
	if NFT is None:
		NFT = -1

	if window == "rectangular":
		w = 0
	elif window == "hanning":
		w = 1
	elif window == "hamming":
		w = 2
	elif window == "blackman":
		w = 3
	elif window == "blackman_nuttall":
		w = 4
	else:
		raise ValueError("Unsupported Window.")
	
	if K < 1:
		raise ValueError("K must be an int greater than one.")
	if K > 1:
		if avgStrat is None:
			raise ValueError("Need to pick an axis (r,TypedList az) to average along.")
		elif avgStrat not in ["r", "az"]:
			raise ValueError("avgStrat can only be 'r' or 'az'.")
	if K % 2 == 0:
		if KOffset is None:
			raise ValueError("If K is even, need to specify if \"high\"er or "
							"\"low\"er indices get grouped first.")
		elif KOffset not in ["high", "Low"]:
			raise ValueError("KOffset can only be 'high' or 'low'.")
	
	iqh, iqv = iq.getIQ(iq_iq, pol=0), iq.getIQ(iq_iq, pol=1)

	if m is not None:
		time = m.time
		az = m.az
		el = m.el
		pw = m.pw
		prt = m.prt
		wavelength = m.wavelength
		pulseBoundaries = m.pb
		bs = su.parseBeamSpec(m.beamSpec)
		if bs is None:
			raise ValueError("Invalid beamspec.")
	else:
		pulseBoundaries, azUnique = findPulseBoundaries(iq.az, azSpacingDeg, beamOverlapDeg)
		middlePulses = np.rint(pulseBoundaries.mean(axis=1)).astype(np.int32)
		time = iq.time[middlePulses]
		az = azUnique
		el = iq.el[middlePulses]
		pw = iq.pw[middlePulses]
		prt = iq.prt[middlePulses]
		wavelength = iq.wavelength[middlePulses]
		bs = (azSpacingDeg, beamOverlapDeg)
	bs = cast(Tuple[float, float], bs)
	azIncreasing = np.mean(np.sign(np.diff(az))) > 0
	k, a = algs.res._subsetIQStrToInt(KOffset, avgStrat)
	PSDH, PSDV, sZDR, sRHOHV, mask = processRays(
		iqh, iqv, pulseBoundaries, azIncreasing, w, swathPulses,
		nBootstraps,
		K, k,
		a, NFT,
		iq.N0H, iq.N0V, SNRHThreshold=SNRthresholddB[0], SNRVThreshold=SNRthresholddB[1]
	)

	s = spectra()

	s.setInstrument(
		name = iq.ds.attrs["instrument_name"],
		institution = iq.ds.attrs["institution"],
		source = "frxx"
	)
	s.setVolume(iq.vol)
	s._cpyTime(iq, time)
	s.setSweep(iq.sweep)
	s.setRange(iq.rm, True)
	s.setPosition(*iq.pos.values())
	s.setScanningStrategy("ppi", iq.fixedAngle)
	s.setAzimuth(az)
	s.setElevation(el)
	s.setPulseWidthSeconds(pw)
	s.setPrtSeconds(prt)
	s.setWavelengthMeters(wavelength)
	s.setPhaseDirection(iq.ds.attrs["phase_direction"])
	s.setPol(2)
	s.setNoisedB(iq.N0)
	s.setSNRThreshold(SNRthresholddB)
	s.setBeamSpec(*bs)
	s.setFourierSpec(swathPulses if swathPulses > 0 else None,
		NFT if NFT > 0 else None, None, nBootstraps)
	s.setPulseBoundaries(pulseBoundaries)

	s.setMask(mask, "Flag channels that do not pass their SNR threshold.")

	encoding = {
		"dtype": "int16",
		"_FillValue": _FILL_VALUES["int16"],
		"scale_factor": np.float32(0.01),
		"add_offset": np.float32(0.0)
	}

	s._validate_output_names([out_PSDH, out_PSDV, out_sZDR, out_sRHOHV])
	s.addDataField(out_PSDH, PSDH, encoding=encoding,
		attrs={
			"long_name": "horizontal_power_spectral_density",
			"units": "dB",
		}
	)
	s.addDataField(out_PSDV, PSDV, encoding=encoding,
		attrs={
			"long_name": "vertical_power_spectral_density",
			"units": "dB",
		}
	)
	s.addDataField(out_sZDR, sZDR, encoding=encoding,
		attrs={
			"long_name": "spectral_differential_reflectivity",
			"units": "dB",
		}
	)
	s.addDataField(out_sRHOHV, sRHOHV, encoding=encoding,
		attrs={
			"long_name": "spectral_correlation_coefficient",
			"units": "unitless",
		}
	)

	if not delayed:
		s.load()

	return s


# CLI
CLI_FUNCTIONS = {"calculatePPIDPSD": calculatePPIDPSD}
CLI_INPUT_ALTERNATIVES = {"calculatePPIDPSD": ("m", ("azSpacingDeg", "beamOverlapDeg"))}

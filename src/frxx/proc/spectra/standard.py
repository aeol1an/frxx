from pathlib import Path
from typing import Tuple, cast

import numpy as np

import dask as d
import dask.array as da

import operator
import warnings

import threading

from ...core import IQ, moments, spectra
from ...core.frxxData import _FILL_VALUES
from ...io import DelayedCompute
from ...masks import DATA_BITS, SNRH_THRESHOLD, SNRV_THRESHOLD, flag_where, hidden

from ...utils import findPulseBoundaries
from ...utils import stringUtils as su
from .. import algs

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
	SNRHThreshold, SNRVThreshold,
	iq_mask=None,
	moment_mask=None,
	includeMaskedIQ=False,
	dcal=0.0,
):
	nr = iqh.shape[0]
	gate_flags = np.zeros(nr, dtype=np.uint64)
	if iq_mask is not None:
		gate_flags = algs.res._subsetMask(
			iq_mask, az, naz, azIncreasing, pulseBoundaries, iranges,
			swathPulses, K, KOffset, avgStrat,
		)
	keep = np.ones(nr, dtype=bool) if includeMaskedIQ else ~hidden(gate_flags, DATA_BITS)
	if moment_mask is not None:
		moment_flags = moment_mask & np.uint64(DATA_BITS)
		keep &= moment_flags == 0
		gate_flags |= moment_flags

	shape = (nr, NFT)
	if not keep.any():
		products = tuple(np.full(shape, np.nan, dtype=np.float32) for _ in range(4))
		return (*products, np.broadcast_to(gate_flags[:, None], shape).copy())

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

	all_gates = keep.all()
	if not all_gates:
		# Keep the K looks for each gate together when packing the FFT input.
		pulse_count = iqhs.shape[1]
		iqhs = iqhs.reshape(nr, K, pulse_count)[keep].reshape(-1, pulse_count)
		iqvs = iqvs.reshape(nr, K, pulse_count)[keep].reshape(-1, pulse_count)

	products = algs.bootstrapDPSD.processRay_S(iqhs, iqvs, window, nBootstraps, K, NFT)
	h, v, szdr, srhohv = products
	snr_flags = (flag_where(~((h - noisehDB) > SNRHThreshold), SNRH_THRESHOLD)
				 | flag_where(~((v - noisevDB) > SNRVThreshold), SNRV_THRESHOLD))
	if dcal != 0.0:
		products = (h, v, szdr + dcal, srhohv)
	if all_gates:
		snr_flags |= gate_flags[:, None]
		return (*map(np.ascontiguousarray, products), np.ascontiguousarray(snr_flags))

	mask = np.broadcast_to(gate_flags[:, None], shape).copy()
	mask[keep] |= snr_flags
	full_products = []
	for product in products:
		full = np.full(shape, np.nan, dtype=np.float32)
		full[keep] = product
		full_products.append(full)
	return (*full_products, mask)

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
	SNRHThreshold = -np.inf, SNRVThreshold = -np.inf,
	*, iq_mask=None, moment_mask=None, includeMaskedIQ=False,
	dcal=0.0,
):
	pulseBoundaries = np.asarray(pulseBoundaries, dtype=np.int64)
	if iq_mask is not None and getattr(iq_mask, "ndim", 0) == 3:
		iq_mask = iq_mask[0] | iq_mask[1]
	naz = len(pulseBoundaries)
	nr = iqh.shape[0]
	iranges = np.array([0, nr - 1], dtype=np.int64)

	call_count = 0
	
	def _processRay_precompute(iqh, iqv, *args):
		nonlocal call_count
		call_count += 1
		print(f"[{threading.current_thread().name}] _processRay call #{call_count} on az {args[2]} \n", end="", flush=True)
		#iqh, iqv = d.compute(*iq, scheduler='synchronous') #type: ignore
		return _processRay(iqh, iqv, *args)

	nf = []
	rays = []
	for az in range(naz):
		_, ray_pulses, p_start, p_stop, az_min, az_max = algs.res.subsetIQcpp(
			iqh, az, naz, azIncreasing, pulseBoundaries, iranges,
			swathPulses, K, KOffset, avgStrat, shapeOnly=True,
		)
		ray_nf = NFT if NFT > 1 else ray_pulses
		nf.append(ray_nf)
		local_pb = np.ascontiguousarray(pulseBoundaries[az_min:az_max + 1] - p_start, dtype=np.int64)
		rays.append(
			d.delayed(_processRay_precompute)( #type: ignore
				iqh[:, p_start:p_stop], iqv[:, p_start:p_stop], local_pb, azIncreasing,
				az - az_min, az_max - az_min + 1, iranges, window,
				swathPulses, nBootstraps, K, KOffset, avgStrat, ray_nf,
				noisehDB, noisevDB, SNRHThreshold, SNRVThreshold,
				iq_mask[:, p_start:p_stop] if iq_mask is not None else None,
				moment_mask[az] if moment_mask is not None else None, includeMaskedIQ,
				float(dcal),
			)
		)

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


processRays._frxx_dask_graph = True  # type: ignore[attr-defined]



def calculatePPIDPSD(
	iq: IQ, m: moments | None = None, 
	azSpacingDeg: float | None = None, beamOverlapDeg: float | None = None,
	SNRthresholddB: Tuple[float,float] = (-np.inf, -np.inf), 
	nBootstraps: int = 0,
	swathPulses: int | None = None, NFT: int | None = None, window: str = "blackman_nuttall",
	K: int = 1, KOffset: str | None = None, avgStrat: str | None = None,
	delayed = True,
	*, includeMaskedMoments: bool = False, includeMaskedIQ: bool = False,
	in_iq_iq: str = "iq",
	out_PSDH: str = "PSDH", out_PSDV: str = "PSDV",
	out_sZDR: str = "sZDR", out_sRHOHV: str = "sRHOHV",
) -> spectra:
	"""Calculate PPI spectra from a named IQ field.

	Use pulse grouping from moments, or set the azimuth spacing and beam
	overlap directly. Without moments, these default to 1 and 0 degrees.

	By default, skip range gates flagged in the matching moments or in any
	contributing IQ sample. Skipped rows are NaN and retain their flags.
	Set includeMaskedMoments or includeMaskedIQ to bypass that input's check.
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
	
	moment_mask = None
	if m is not None:
		if not includeMaskedMoments and "mask" in m.ds:
			if not np.array_equal(m.rm, iq.rm):
				raise ValueError("The moments and IQ range coordinates must match to apply the moment mask. "
								 "Use includeMaskedMoments=True to skip the moment mask check.")
			moment_mask = m.mask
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
	pulses_slice = slice(None) if delayed else None
	iqh = iq.getIQ(in_iq_iq, pol=0, pulses=pulses_slice)
	iqv = iq.getIQ(in_iq_iq, pol=1, pulses=pulses_slice)
	iq_mask = iq.mask
	if iq_mask is not None and iq_mask.ndim == 3:
		iq_mask = iq_mask[0] | iq_mask[1]
	dcal = float(iq.ds["Dcal"].values)
	PSDH, PSDV, sZDR, sRHOHV, mask = processRays(
		iqh, iqv, pulseBoundaries, azIncreasing, w, swathPulses,
		nBootstraps,
		K, k,
		a, NFT,
		iq.N0H, iq.N0V, SNRHThreshold=SNRthresholddB[0], SNRVThreshold=SNRthresholddB[1],
		iq_mask=iq_mask, moment_mask=moment_mask, includeMaskedIQ=includeMaskedIQ,
		dcal=dcal,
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

	s.setMask(mask, "Flags from contributing IQ samples, skipped moment gates, and spectral SNR thresholds.")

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

	source = iq.ds.encoding.get("source")
	m_source = (
		m.ds.encoding.get("source")
		if (m is not None and not includeMaskedMoments and "mask" in m.ds)
		else None
	)
	if source and (moment_mask is None or m_source):
		iq_path = Path(source).resolve()
		recipe = DelayedCompute()
		recipe_kwargs = {
			"iqh": recipe.dependency(iq_path, "IQ", in_iq_iq, pol=0),
			"iqv": recipe.dependency(iq_path, "IQ", in_iq_iq, pol=1),
			"pulseBoundaries": pulseBoundaries,
			"azIncreasing": bool(azIncreasing),
			"window": int(w),
			"swathPulses": int(swathPulses),
			"nBootstraps": int(nBootstraps),
			"K": int(K),
			"KOffset": int(k),
			"avgStrat": int(a),
			"NFT": int(NFT),
			"noisehDB": float(iq.N0H),
			"noisevDB": float(iq.N0V),
			"SNRHThreshold": float(SNRthresholddB[0]),
			"SNRVThreshold": float(SNRthresholddB[1]),
			"includeMaskedIQ": bool(includeMaskedIQ),
			"dcal": dcal,
		}
		if iq.mask is not None:
			recipe_kwargs["iq_mask"] = recipe.dependency(iq_path, "IQ", "mask")
		if moment_mask is not None and m_source:
			recipe_kwargs["moment_mask"] = recipe.dependency(Path(m_source).resolve(), "moments", "mask")
		recipe.addComputation(processRays, [out_PSDH, out_PSDV, out_sZDR, out_sRHOHV, "mask"], recipe_kwargs)
		s.setDelayedCompute(recipe)

	if not delayed:
		s.load()

	return s


# CLI
CLI_FUNCTIONS = {"calculatePPIDPSD": calculatePPIDPSD}
CLI_INPUT_ALTERNATIVES = {"calculatePPIDPSD": ("m", ("azSpacingDeg", "beamOverlapDeg"))}

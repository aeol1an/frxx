from ...core import moments, spectra
from ...core.frxxData import _FILL_VALUES, _apply_mask

from ..algs import fuzzyDCA as DCA

from typing import Tuple, List
from numpy.typing import NDArray

import numpy as np

import dask as d
import dask.array as da

def _processRays(PSDHF, PSDH, mask, VEL, va, flipVel):
	naz = len(PSDHF)
	nr = len(VEL[0])

	def process_ray(PSDHF, PSDH, mask, VEL, va, flipVel):
		# The old stacked inputs shared one dtype. Preserve that promotion
		# for fields with different on-disk encodings.
		dtype = np.result_type(PSDHF.dtype, PSDH.dtype, np.nan)
		masked_psd = _apply_mask(PSDH.astype(dtype, copy=False), mask)
		return DCA.processRay_M(PSDHF.astype(dtype, copy=False), masked_psd, VEL, va, flipVel)

	rays = [
		d.delayed(process_ray, nout=2)( #type: ignore
			PSDHF[az], PSDH[az], mask[az], VEL[az], va, flipVel
		)
		for az in range(naz)
	]

	results = []
	for product in range(2):
		chunks = [
			da.from_delayed(
				rays[az][product].reshape(1, -1).astype(np.float32), #type: ignore
				shape=(1, nr),
				dtype=np.float32,
			)
			for az in range(naz)
		]
		results.append(np.concatenate(chunks, axis=0))

	return tuple(results)


def addFields(
	m: moments, s: spectra, delayed=False,
	*, in_moments_VEL: str = "VEL", in_spectra_PSDHF: str = "PSDHF", in_spectra_PSDH: str = "PSDH",
	out_DCAVEL: str = "DCAVEL", out_DCAVDIFF: str = "DCAVDIFF",
) -> None:
	"""Add fuzzy DCA moments using the selected velocity and spectral fields."""
	outputs = [out_DCAVEL, out_DCAVDIFF]
	m._validate_output_names(outputs)
	# The correction hypothesis test uses missing PSDH bins as evidence, so pass
	# the spectrum with its stored validity mask applied.
	DCAVEL, DCAVDIFF = _processRays(
		s.getDataField(in_spectra_PSDHF), s.getDataField(in_spectra_PSDH), s.mask,
		m.getDataField(in_moments_VEL, masked=True), m.va[0], m.phaseReversed
	)
	#DCAVEL, DCAVDIFF = _processRaysP(ListType(s.PSDHF), ListType(s.PSDH), m.VEL, m.va[0], m.phaseReversed)

	# print("DCAVDIFF NaNs match VEL mask?", np.array_equal(np.isnan(DCAVDIFF), m.mask))
	# print("Any DCAVDIFF NaN?", np.any(np.isnan(DCAVDIFF)))
	# print("_FILL_VALUES['int16'] =", _FILL_VALUES["int16"])


	encoding = {
		"dtype": "int16",
		"_FillValue": _FILL_VALUES["int16"],
		"scale_factor": np.float32(0.01),
		"add_offset": np.float32(0.0)
	}

	m.addDataField(
		out_DCAVEL, DCAVEL, encoding=encoding,
		attrs={
			"long_name": "DCA_filtered_doppler_velocity",
			"units": "m/s",
			"grid_mapping": "grid_mapping",
		}
	)
	m.addDataField(
		out_DCAVDIFF, DCAVDIFF, encoding=encoding,
		attrs={
			"long_name": "DCA_doppler_velocity_correction",
			"units": "m/s",
			"grid_mapping": "grid_mapping",
		}
	)

	if not delayed:
		m.load(outputs)


# CLI
CLI_FUNCTIONS = {"addFields": addFields}

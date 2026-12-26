from collections import Counter
from unittest import TestCase

import dask
import dask.array as da
import numpy as np

from frxx.core import IQ, moments, spectra
from frxx import masks


def make_spectra():
    sweep = spectra()
    sweep.ds = sweep.ds.assign_coords(time=np.arange(2), range=np.arange(3))
    sweep.setMask(
        [np.zeros((3, 3), dtype=np.uint64), np.full((3, 2), masks.SNRH_THRESHOLD, dtype=np.uint64)],
        "Test exclusion flags.",
    )
    sweep.requiredBools = dict.fromkeys(sweep.requiredBools, True)
    return sweep


class SpectraMemoryTest(TestCase):
    def test_loaded_rays_share_memory_with_current_dataset(self):
        sweep = make_spectra()
        sweep.addDataField("PSDH", [np.ones((3, 3)), np.ones((3, 2))], {}, {})
        rays = sweep.PSDH
        field = sweep.ds["PSDH"].data
        self.assertTrue(np.shares_memory(rays[-1], field))
        self.assertTrue(np.shares_memory(sweep.mask[0], sweep.ds["mask"].data))
        self.assertTrue(np.isnan(sweep.m_PSDH[1]).all())
        sweep.load()
        self.assertIs(sweep.ds["PSDH"].data, field)

        replacement = np.full_like(field, 2)
        sweep.ds["PSDH"].data = replacement
        self.assertTrue(np.shares_memory(rays[0], replacement))
        self.assertIsNone(sweep.loadRay(0))
        self.assertTrue(np.shares_memory(sweep.PSDH[0], replacement))
        np.testing.assert_array_equal(rays[0], 2)

    def test_load_ray_reads_only_intersecting_chunks(self):
        sweep = make_spectra()
        reads = Counter()

        @dask.delayed
        def read_block(index, width):
            reads[index] += 1
            return np.full((3, width), index, dtype=np.float32)

        source = da.concatenate([
            da.from_delayed(read_block(index, width), shape=(3, width), dtype=np.float32)
            for index, width in enumerate((1, 2, 2))
        ], axis=1)
        sweep.dataVars = ["PSDH"]
        sweep.ds["PSDH"] = (("range", "velocity"), source)
        self.assertIsInstance(sweep.PSDH[0], da.Array)
        self.assertFalse(reads)

        self.assertIsNone(sweep.loadRay(0, ["PSDH"]))
        ray = sweep.PSDH[0]
        self.assertIsInstance(ray, np.ndarray)
        np.testing.assert_array_equal(ray[0], [0, 1, 1])
        np.testing.assert_array_equal(sweep.m_PSDH[0], ray)
        self.assertIsInstance(sweep.PSDH[1], da.Array)
        self.assertEqual(reads, {0: 1, 1: 1})

        sweep.loadRay(0, ["PSDH"])
        self.assertIs(sweep.PSDH[0], ray)
        self.assertEqual(reads, {0: 1, 1: 1})
        ray[0, 0] = 12
        np.testing.assert_array_equal(sweep.ds["PSDH"].isel(velocity=slice(0, 3)).values, ray)
        self.assertEqual(reads, {0: 1, 1: 1})

        sweep.loadRay(-1, ["PSDH"])
        self.assertIs(sweep.PSDH[0], ray)
        self.assertIsInstance(sweep.PSDH[1], np.ndarray)
        self.assertEqual(reads, {0: 1, 1: 1, 2: 1})
        sweep.load()
        self.assertEqual(reads, {0: 1, 1: 1, 2: 1})
        self.assertTrue(np.shares_memory(sweep.PSDH[0], sweep.ds["PSDH"].data))
        np.testing.assert_array_equal(sweep.PSDH[0], ray)

    def test_load_materializes_shared_outputs_once_per_ray(self):
        sweep = make_spectra()
        calls = Counter()

        @dask.delayed
        def process_ray(index, width):
            calls[index] += 1
            array = np.full((3, width), index, dtype=np.float32)
            return array, array + 10

        widths = (3, 2)
        rays = [process_ray(index, width) for index, width in enumerate(widths)]
        for field, product in (("PSDH", 0), ("PSDV", 1)):
            sweep.addDataField(field, [
                da.from_delayed(ray[product], shape=(3, width), dtype=np.float32)
                for ray, width in zip(rays, widths)
            ], {}, {})

        sweep.loadRay(0, ["PSDH", "PSDV"])
        self.assertEqual(calls, {0: 1})
        self.assertIsInstance(sweep.PSDV[0], np.ndarray)

        sweep.load(["PSDH", "PSDV"])
        self.assertEqual(calls, {0: 1, 1: 1})
        np.testing.assert_array_equal(sweep.PSDV[1], 11)
        self.assertTrue(np.shares_memory(sweep.PSDH[1], sweep.ds["PSDH"].data))

    def test_load_ray_keeps_bins_outside_a_time_subset(self):
        sweep = make_spectra()
        expected = np.arange(15, dtype=np.float32).reshape(3, 5)
        sweep.ds["PSDH"] = (("range", "velocity"), da.from_array(expected, chunks=(3, 2)))
        sweep.dataVars = ["PSDH"]
        sweep.ds = sweep.ds.isel(time=slice(1, None))

        sweep.loadRay(0, ["PSDH"])
        np.testing.assert_array_equal(sweep.PSDH[0], expected[:, 3:5])
        sweep.load()
        np.testing.assert_array_equal(sweep.ds["PSDH"].data, expected)


class OnDemandMaskTest(TestCase):
    def test_iq_reads_named_fields_without_a_default_field(self):
        iq = IQ()
        samples = np.arange(24, dtype=np.float32).reshape(2, 2, 3, 2)
        iq.ds["iq_raw"] = (("pol", "range", "time", "iqdim"), samples)
        iq.ds["iq_compressed"] = (("pol", "range", "time", "iqdim"), samples + 1)
        expected = (samples + 1).view(np.complex64).squeeze(axis=-1)
        np.testing.assert_array_equal(iq.getIQ("iq_compressed", pol=1), expected[1])
        with self.assertRaisesRegex(ValueError, "IQ field 'iq'"):
            iq.getIQ()

    def test_moments_keep_masked_calculation_lazy(self):
        sweep = moments()
        data = da.ones((3, 2), dtype=np.float32, chunks=(1, 2))
        valid = da.from_array(np.array([[True, False], [True, True], [False, True]]), chunks=(2, 2))
        sweep.ds["VEL"] = (("time", "range"), data)
        flags = masks.flag_where(~valid, masks.SNRH_THRESHOLD)
        sweep.setMask(flags, "Test exclusion flags.")

        masked = sweep.m_VEL
        self.assertIsInstance(masked, da.Array)
        np.testing.assert_array_equal(masked.compute(), np.where(valid.compute(), 1, np.nan))
        self.assertIs(sweep.ds["VEL"].data, data)
        self.assertIsInstance(sweep.mask, da.Array)
        self.assertEqual(sweep.mask.dtype, np.dtype("uint64"))
        np.testing.assert_array_equal(sweep.mask.compute(), flags.compute())

    def test_iq_mask_is_optional_and_applied_lazily(self):
        iq = IQ()
        samples = np.arange(24, dtype=np.float32).reshape(2, 2, 3, 2)
        iq.ds["iq"] = (("pol", "range", "time", "iqdim"), samples)
        self.assertIsNone(iq.mask)
        np.testing.assert_array_equal(iq.m_iq, iq.iq)

        chunked = da.from_array(samples, chunks=(1, 2, 2, 1))
        iq.ds["iq"].data = chunked
        self.assertIsInstance(iq.m_iq, da.Array)
        valid = np.ones((2, 2, 3), dtype=bool)
        valid[0, 0, 1] = False
        valid[1, 1, 2] = False
        flags = masks.flag_where(~valid, masks.IQ_INVALID)
        iq.setMask(flags)
        expected = np.where(valid, samples.view(np.complex64).squeeze(axis=-1), np.nan)
        for masked, result in ((iq.m_iq, expected), (iq.m_iqh, expected[0]), (iq.m_iqv, expected[1])):
            self.assertIsInstance(masked, da.Array)
            np.testing.assert_array_equal(masked.compute(), result)
        self.assertIs(iq.ds["iq"].data, chunked)

        iq.setMask(flags[0])
        np.testing.assert_array_equal(iq.m_iqv.compute(), np.where(valid[0], iq.iqv, np.nan))

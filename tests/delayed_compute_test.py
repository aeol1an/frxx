from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dask.array as da
from netCDF4 import Dataset
import numpy as np
import xarray as xr

from frxx.core import IQ, moments
from frxx.cli import main
from frxx import masks
from frxx.io import DelayedCompute, frxxDataFromFile
from frxx.utils.pathUtils import jsonToPath, pathToJson, rebasePathJson, resolveFilePath


def _plus_and_minus(a, b, boundaries=((0, 0), (1, 2), (3, 3))):
    arr = np.asarray(a)
    if arr.ndim == 3:
        arr = arr[0]
    average = np.stack([arr[:, s:e + 1].real.mean(axis=-1) for s, e in boundaries], axis=0)
    return average + b, average - b


def _real_mean(a, boundaries=((0, 0), (1, 2), (3, 3))):
    arr = np.asarray(a)
    if arr.ndim == 3:
        arr = arr[0]
    return np.stack([arr[:, s:e + 1].real.mean(axis=-1) for s, e in boundaries], axis=0)


def _set_metadata(data, count):
    data.setInstrument("RaXPol", "OU", "Test")
    data.setVolume()
    data.setTime(np.arange(1.0, count + 1), 1.0, float(count))
    data.setSweep()
    data.setRange(np.array([15, 45], dtype=np.float32), True)
    data.setPosition(0, 0, 0)
    data.setScanningStrategy("ppi", 0)
    coordinates = np.ones(count, dtype=np.float32)
    data.setAzimuth(coordinates)
    data.setElevation(coordinates)
    data.setPulseWidthSeconds(coordinates)
    data.setPrtSeconds(coordinates)
    data.setWavelengthMeters(coordinates)
    data.setPhaseDirection()
    data.setPol(1)
    data.setNoisedB([1])


def _write_iq(path):
    iq = IQ()
    _set_metadata(iq, 4)
    iq.setCal([1])
    iq.setSourceFile(path.with_name("original.rkc"))
    samples = np.arange(16, dtype=np.int16).reshape(1, 2, 4, 2)
    iq.addDataField("iq_raw", samples, {}, {})
    iq.save(path)
    return samples.astype(np.float32).view(np.complex64).squeeze()


def _product(*fields):
    m = moments()
    _set_metadata(m, 3)
    m.setSNRThreshold([0])
    m.setBeamSpec(1, 0)
    m.setPulseBoundaries(np.array([[0, 0], [1, 2], [3, 3]], dtype=np.int64))
    m.setMask(np.zeros((3, 2), dtype=np.uint64), "All valid.")
    for name in fields:
        m.addDataField(name, np.zeros((3, 2), dtype=np.float32), {"units": "dB"}, {"_FillValue": np.float32(np.nan)})
    return m


class DelayedComputeTest(TestCase):
    def test_iq_rejects_non_uint64_mask_on_disk(self):
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "frxxIQ.legacy.nc"
            _write_iq(filename)
            validity = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=np.int8)
            with Dataset(filename, "r+") as disk:
                disk.createVariable("mask", "i1", ("range", "time"))[:] = validity
            with self.assertRaisesRegex(TypeError, "uint64"):
                frxxDataFromFile(filename)

    def test_iq_mask_flags_round_trip_without_losing_bit_63(self):
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "frxxIQ.flags.nc"
            iq = IQ()
            _set_metadata(iq, 4)
            iq.setCal([1])
            iq.setSourceFile("hardware")
            iq.addDataField("iq", np.ones((1, 2, 4, 2), dtype=np.float32), {}, {})
            flags = np.array([[0, masks.IQ_INVALID, 1 << 63, masks.ALL_BITS], [0, 0, 0, 0]], dtype=np.uint64)
            iq.setMask(flags)
            iq.save(filename)
            with xr.open_dataset(filename, decode_times=False, decode_timedelta=False) as disk:
                self.assertEqual(disk["mask"].dtype, np.dtype("uint64"))
                np.testing.assert_array_equal(disk["mask"].values, flags)
            reopened = frxxDataFromFile(filename)
            try:
                filtered = reopened.getIQ(masked=True, mask_bits=masks.IQ_INVALID).compute()
                np.testing.assert_array_equal(np.isnan(filtered), [[False, True, False, True],
                                                                    [False, False, False, False]])
            finally:
                reopened.ds.close()

    def test_cli_resolves_only_requested_fields_and_can_omit_them_again(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "source"
            source.mkdir()
            filename = source / "frxxIQ.scan.nc"
            dest = root / "resolved"
            iq = IQ()
            _set_metadata(iq, 4)
            iq.setCal([1])
            iq.setSourceFile(root / "scan.rkc")
            samples = np.arange(16, dtype=np.int16).reshape(1, 2, 4, 2)
            recipe = DelayedCompute(filePath=filename)
            for field in ("iq_raw", "other_iq"):
                iq.addDataField(field, samples, {}, {})
                recipe.addComputation(
                    "frxx.io.decoders.rk.readIQ.readIQBlock", [field],
                    {"path": str(root / f"{field}.rkc"), "ranges": [[0, 3]]},
                )
            iq.setDelayedCompute(recipe)
            iq.save(filename, omit=["iq_raw", "other_iq"])
            original = filename.read_bytes()

            stdout = StringIO()

            def read_selected(**kwargs):
                self.assertIn(f"Resolving iq_raw in {filename}", stdout.getvalue())
                return samples

            with patch("builtins.input") as confirm, patch(
                "frxx.io.decoders.rk.readIQ.readIQBlock", side_effect=read_selected,
            ) as read, redirect_stdout(stdout):
                self.assertEqual(main(["-v", "--resolvevars", "iq_raw", "--src", str(source), "--dest", str(dest)]), 0)
                confirm.assert_not_called()
                read.assert_called_once_with(path=str(root / "iq_raw.rkc"), ranges=[[0, 3]])
            self.assertEqual(filename.read_bytes(), original)
            with xr.open_dataset(dest / filename.name, decode_times=False, decode_timedelta=False) as disk:
                np.testing.assert_array_equal(disk.iq_raw.values, samples)
                self.assertNotIn("other_iq", disk)
                self.assertIn("frxx_delayed_compute", disk.attrs)

            with redirect_stdout(StringIO()) as skipped:
                self.assertEqual(main(["-v", "--resolvevars", "iq_raw", "--src", str(dest),
                                       "--dest", str(root / "unused")]), 0)
                self.assertIn(f"Skipping {dest / filename.name}", skipped.getvalue())

            stdout = StringIO()
            save = IQ.save

            def save_omitted(iq, *args, **kwargs):
                self.assertIn(f"Omitting iq_raw in {dest / filename.name}", stdout.getvalue())
                return save(iq, *args, **kwargs)

            with patch("builtins.input", return_value="y"), patch(
                "frxx.io.decoders.rk.readIQ.readIQBlock",
            ) as read, patch.object(IQ, "save", save_omitted), redirect_stdout(stdout):
                self.assertEqual(main(["--omitvars", "iq_raw", "--src", str(dest), "-v"]), 0)
                read.assert_not_called()
            with xr.open_dataset(dest / filename.name, decode_times=False, decode_timedelta=False) as disk:
                self.assertNotIn("iq_raw", disk)
                self.assertNotIn("other_iq", disk)
                self.assertIn("frxx_delayed_compute", disk.attrs)

    def test_recipe_links_use_shared_rebase_and_follow_save_as(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            owner = root / "moments" / "old.nc"
            target = root / "archive" / "new.nc"
            path = pathToJson(root / "iq" / "input.nc", isDir=False)
            recipe = DelayedCompute(filePath=owner)
            recipe.addComputation(_plus_and_minus, ["plus", "minus"], {
                "a": recipe.dependency(path, "IQ", "iq_raw"),
                "b": recipe.dependency("old.nc", "moments", "VEL"),
            })
            recipe.addComputation("frxx.io.decoders.rk.readIQ.readIQBlock", ["iq"], {
                "path": "../iq/input.nc", "ranges": [[0, 3]],
            })
            ray, file = json.loads(recipe.toJson(filePath=target))["computations"]
            relative = jsonToPath(rebasePathJson(path, owner, target)).as_posix()
            self.assertEqual(ray["kwargs"]["a"]["path"], relative)
            self.assertEqual(ray["kwargs"]["b"]["path"], "new.nc")
            self.assertEqual(file["kwargs"]["path"], relative)

    def test_iq_sources_and_file_recipe_move_with_the_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "original"
            (root / "iq").mkdir(parents=True)
            full = root / "iq" / "full.nc"
            _write_iq(full)
            iq = frxxDataFromFile(full)
            original = iq.ds["iq_raw"].values.copy()
            header = root / "iq" / "header.nc"
            raw = json.loads(iq.ds.attrs["source_files"])["files"][0]
            self.assertEqual(jsonToPath(raw["file"]), Path("original.rkc"))
            recipe = DelayedCompute(filePath=full)
            recipe.addComputation(
                "frxx.io.decoders.rk.readIQ.readIQBlock", ["iq_raw"],
                {"path": raw["file"], "ranges": raw["idx"]},
            )
            iq.setDelayedCompute(recipe)
            iq.save(header, omit=["iq_raw"])
            iq.ds.close()

            relocated = root.rename(root.with_name("relocated"))
            header = relocated / "iq" / "header.nc"
            opened = frxxDataFromFile(header)
            try:
                record = json.loads(opened.ds.attrs["source_files"])["files"][0]
                self.assertEqual(resolveFilePath(record["file"], header), relocated.resolve() / "iq" / "original.rkc")
                _, tail = opened.breakAt(2)
                split = json.loads(tail.ds.attrs["source_files"])["files"][0]
                self.assertEqual(split["idx"], [[2, 3]])
                self.assertEqual(resolveFilePath(split["file"], tail.ds.encoding["source"]),
                                 relocated.resolve() / "iq" / "original.rkc")

                with patch("frxx.io.decoders.rk.readIQ.readIQBlock", return_value=original) as read:
                    np.testing.assert_array_equal(opened.ds["iq_raw"].values, original)
                    path = read.call_args.kwargs["path"]
                    self.assertEqual(jsonToPath(path).resolve(), relocated.resolve() / "iq" / "original.rkc")

                target = relocated / "products" / "header.nc"
                target.parent.mkdir()
                opened.save(target, omit=["iq_raw"])
                with xr.open_dataset(target) as disk:
                    record = json.loads(disk.attrs["source_files"])["files"][0]
                    manifest = json.loads(disk.attrs["frxx_delayed_compute"])
                    recipe_path = manifest["computations"][0]["kwargs"]["path"]
                    self.assertEqual(jsonToPath(record["file"]), Path("../iq/original.rkc"))
                    self.assertEqual(jsonToPath(recipe_path), Path("../iq/original.rkc"))
            finally:
                opened.ds.close()

    def test_file_scope_iq_task_is_shared_across_product_rays(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            full = root / "full.nc"
            header = root / "header.nc"
            product = root / "product.nc"
            expected = _write_iq(full).real
            iq = frxxDataFromFile(full)
            original = iq.ds["iq_raw"].values.copy()
            recipe = DelayedCompute(filePath=header)
            recipe.addComputation(
                "frxx.io.decoders.rk.readIQ.readIQBlock", ["iq_raw"],
                {"path": str(root / "original.rkc"), "ranges": [[0, 3]], "verbose": False},
            )
            iq.setDelayedCompute(recipe)
            calls = []

            def read_source(path, *, ranges, **kwargs):
                calls.append((Path(path).name, ranges, kwargs))
                return original

            with patch("frxx.io.decoders.rk.readIQ.readIQBlock", side_effect=read_source):
                iq.save(header, omit=["iq_raw"])
                self.assertIsInstance(iq.ds["iq_raw"].data, da.Array)
                self.assertFalse(calls)
                with xr.open_dataset(header) as disk:
                    self.assertNotIn("iq_raw", disk)
                    manifest = json.loads(disk.attrs["frxx_delayed_compute"])
                    self.assertEqual(len(manifest["computations"]), 1)

                recipe = DelayedCompute(filePath=product)
                recipe.addComputation(_real_mean, ["mean"], {
                    "a": recipe.dependency(header, "IQ", "iq_raw", pol=0),
                })
                result = _product("mean")
                result.setDelayedCompute(recipe)
                result.save(product, omit=["mean"])
                self.assertFalse(calls)
                reopened = frxxDataFromFile(product)
                try:
                    values = reopened.ds["mean"].values
                finally:
                    reopened.ds.close()
                np.testing.assert_array_equal(values, [expected[:, 0], expected[:, 1:3].mean(axis=1), expected[:, 3]])
                self.assertEqual(calls, [("original.rkc", [[0, 3]], {"verbose": False})])
            iq.ds.close()

    def test_file_relative_dependency_survives_relocation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "original"
            source = root / "signals" / "sweep.nc"
            product = root / "products" / "product.nc"
            source.parent.mkdir(parents=True)
            product.parent.mkdir()
            expected = _write_iq(source).real

            recipe = DelayedCompute(filePath=product)
            recipe.addComputation(_plus_and_minus, ["plus", "minus"], {
                "a": recipe.dependency(pathToJson(source, isDir=False), "IQ", "iq_raw"), "b": 2,
            })
            m = _product("plus", "minus")
            m.setDelayedCompute(recipe)
            self.assertIn("frxx_delayed_compute", m.ds.attrs)
            m.save(product, omit=["plus"])
            self.assertIn("frxx_delayed_compute", m.ds.attrs)
            self.assertIsInstance(m.ds["plus"].data, da.Array)
            np.testing.assert_array_equal(m.ds["plus"][0].values, expected[:, 0] + 2)
            with xr.open_dataset(product) as disk:
                metadata = json.loads(disk.attrs["frxx_delayed_compute"])
                computation = metadata["computations"][0]
                self.assertEqual(computation["kwargs"]["a"]["path"], "../signals/sweep.nc")
                self.assertNotIn("plus", disk)
                self.assertIn("minus", disk)

            relocated_root = root.rename(root.with_name("relocated"))
            relocated_product = relocated_root / product.relative_to(root)
            reopened = frxxDataFromFile(relocated_product)
            try:
                self.assertIn("frxx_delayed_compute", reopened.ds.attrs)
                self.assertIsInstance(reopened.ds["plus"].data, da.Array)
                np.testing.assert_array_equal(reopened.ds["plus"][1].values, expected[:, 1:3].mean(axis=1) + 2)
                np.testing.assert_array_equal(reopened.ds["minus"].values, 0)
                full = relocated_root / "full" / "product.nc"
                full.parent.mkdir()
                reopened.load()
                reopened.save(full)
            finally:
                reopened.ds.close()

            full_product = frxxDataFromFile(full)
            try:
                manifest = json.loads(full_product.ds.attrs["frxx_delayed_compute"])
                self.assertIn("plus", full_product.ds)
                self.assertEqual(manifest["computations"][0]["kwargs"]["a"]["path"], "../signals/sweep.nc")
                omitted_again = full.with_name("omitted.nc")
                full_product.save(omitted_again, omit=["plus"])
                with xr.open_dataset(omitted_again) as disk:
                    self.assertNotIn("plus", disk)
                    self.assertIn("frxx_delayed_compute", disk.attrs)
            finally:
                full_product.ds.close()

    def test_omit_without_an_explicit_iq_recipe_warns_and_keeps_data(self):
        with TemporaryDirectory() as directory:
            full = Path(directory) / "full.nc"
            _write_iq(full)
            iq = frxxDataFromFile(full)
            try:
                iq.ds.attrs["source"] = "RadarKit/IQ"
                iq.ds["iq_raw"].attrs["long_name"] = "in-phase_quadrature_returns"
                output = full.with_name("re-saved.nc")
                with self.assertWarnsRegex(UserWarning, "Keeping fields with no saved recipe"):
                    iq.save(output, omit=["iq_raw"])
                with xr.open_dataset(output) as disk:
                    self.assertIn("iq_raw", disk)
                    self.assertNotIn("frxx_delayed_compute", disk.attrs)
            finally:
                iq.ds.close()

    def test_rebase_recipe_and_defer_opening_missing_dependency(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = DelayedCompute(filePath=root / "old" / "product.nc")
            recipe.addComputation(np.mean, ["mean"], {
                "a": recipe.dependency("../signals/missing.nc", "IQ", "iq_raw"), "axis": -1,
            })
            destination = root / "new" / "nested" / "product.nc"
            destination.parent.mkdir(parents=True)
            product = _product("mean")
            product.setDelayedCompute(recipe)
            product.save(destination, omit=["mean"])
            with xr.open_dataset(destination) as disk:
                metadata = json.loads(disk.attrs["frxx_delayed_compute"])
                arg = metadata["computations"][0]["kwargs"]["a"]
                self.assertEqual(arg["path"], "../../signals/missing.nc")
                self.assertNotIn("mean", disk)
            reopened = frxxDataFromFile(destination)
            try:
                self.assertIsInstance(reopened.ds["mean"].data, da.Array)
                with self.assertRaises(FileNotFoundError) as error:
                    reopened.ds["mean"][0].values
                self.assertEqual(Path(error.exception.filename), (root / "signals" / "missing.nc").resolve())
            finally:
                reopened.ds.close()

    def test_shared_file_registry_refcounts_and_dependency_cleanup(self):
        from frxx.io import caseManager

        with TemporaryDirectory() as directory:
            root = Path(directory)
            iq_path = root / "sweep.nc"
            product_path = root / "product.nc"
            _write_iq(iq_path)

            a = frxxDataFromFile(iq_path)
            b = frxxDataFromFile(iq_path)
            key = next(k for k in caseManager._OPEN_FILES if k[0] == iq_path.resolve())
            self.assertEqual(caseManager._OPEN_FILES[key].refcount, 2)

            a.close()
            a.close()  # idempotent
            self.assertEqual(caseManager._OPEN_FILES[key].refcount, 1)

            with frxxDataFromFile(iq_path) as c:
                self.assertEqual(caseManager._OPEN_FILES[key].refcount, 2)
            self.assertEqual(caseManager._OPEN_FILES[key].refcount, 1)

            recipe = DelayedCompute(filePath=product_path)
            recipe.addComputation(_real_mean, ["mean"], {
                "a": recipe.dependency(iq_path, "IQ", "iq_raw", pol=0),
            })
            prod = _product("mean")
            prod.setDelayedCompute(recipe)
            prod.save(product_path, omit=["mean"])
            prod.ds.close()

            reopened = frxxDataFromFile(product_path)
            self.assertEqual(caseManager._OPEN_FILES[key].refcount, 2)
            b.ds.close()
            self.assertEqual(caseManager._OPEN_FILES[key].refcount, 1)
            reopened.ds.close()
            self.assertNotIn(key, caseManager._OPEN_FILES)

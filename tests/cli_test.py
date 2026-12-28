from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import ModuleType
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from netCDF4 import Dataset

from frxx.cli import _RAW_DECODERS, main
from frxx.utils.pathUtils import globPath, normPath, pathToJson, resolveFilePath


class CLITest(TestCase):
    def test_glob_path_excludes_hidden_matches_and_supports_recursive_patterns(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "input [raw]"
            visible = root / "data"
            hidden = root / ".hidden"
            visible.mkdir(parents=True)
            hidden.mkdir()
            sample = visible / "frxxIQ.scan.nc"
            sample.touch()
            (visible / "._frxxIQ.scan.nc").touch()
            (hidden / "frxxIQ.hidden.nc").touch()
            self.assertEqual(globPath("**/*frxx*.nc", root_dir=root, recursive=True), [normPath(sample)])
            self.assertEqual(globPath("**/*frxx*.nc", root_dir=root, recursive=True, normalize=False), [sample])

    def test_variable_edit_confirms_same_resolved_directory(self):
        with TemporaryDirectory() as directory:
            source = Path(directory).resolve() / "source"
            source.mkdir()
            sample = source / "frxxIQ.scan.nc"
            sample.touch()
            (source / "._frxxIQ.scan.nc").write_bytes(b"AppleDouble sidecar")
            alias = source.with_name("alias")
            alias.symlink_to(source, target_is_directory=True)
            with patch("builtins.input", return_value="n") as confirm, patch("frxx.cli._edit_file_variables") as edit:
                self.assertEqual(main(["--omitvars", "iq", "--src", str(source), "--dest", str(alias)]), 0)
                confirm.assert_called_once()
                edit.assert_not_called()
            with patch("builtins.input", return_value="y") as confirm, patch(
                "frxx.cli._edit_file_variables", return_value=True,
            ) as edit:
                self.assertEqual(main(["--resolvevars", "iq", "--src", str(source)]), 0)
                confirm.assert_called_once()
                edit.assert_called_once_with(sample, sample, {"iq"}, materialize=True, overwrite=True, verbose=False)

    def test_qciq_accepts_a_destination_and_defaults_to_frxx_iq(self):
        viewer = ModuleType("frxxv.qciq")
        plan_json = json.dumps({
            "version": "1.0",
            "source_dir": "inputs",
            "files": [{"path": "frxxIQ.a.nc", "pulses": 4}],
            "sweeps": [{"volume": 0, "sweep": 0, "fragments": [{"file": 0, "pulses": [0, 3]}]}],
        }, indent="\t")
        viewer.run = Mock(return_value=plan_json)
        with patch.dict(sys.modules, {"frxxv.qciq": viewer}), \
             patch("frxx.io.qciq.write_qc_sweeps", return_value=1) as writer, \
             redirect_stdout(StringIO()):
            self.assertEqual(main(["--qciq", "inputs"]), 0)
            self.assertEqual(main(["--qciq", "inputs", "--dest", "selected"]), 0)
            self.assertEqual(main(["--qciq", "--src", "inputs", "--dest", "selected"]), 0)
        self.assertEqual(
            [(call.args, call.kwargs) for call in viewer.run.call_args_list],
            [((Path("inputs"),), {}), ((Path("inputs"),), {}), ((Path("inputs"),), {})],
        )
        self.assertEqual(
            [(call.args, call.kwargs) for call in writer.call_args_list],
            [
                ((plan_json, Path("iq")), {"overwrite": False}),
                ((plan_json, Path("selected")), {"overwrite": False}),
                ((plan_json, Path("selected")), {"overwrite": False}),
            ],
        )

    def test_qciq_rejects_both_positional_dir_and_source(self):
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            main(["--qciq", "inputs", "--src", "other"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("either --qciq DIR or --src DIR", stderr.getvalue())

    def test_qciq_cancel_skips_write(self):
        viewer = ModuleType("frxxv.qciq")
        viewer.run = Mock(return_value=None)
        with patch.dict(sys.modules, {"frxxv.qciq": viewer}), \
             patch("frxx.io.qciq.write_qc_sweeps") as writer, \
             redirect_stdout(StringIO()) as stdout:
            self.assertEqual(main(["--qciq", "inputs"]), 0)
        writer.assert_not_called()
        self.assertIn("No edits were saved.", stdout.getvalue())

    def test_qciq_saveqc_fromfile_and_editqc_end_to_end(self):
        import numpy as np
        from frxx.core import IQ
        from frxx.io import frxxDataFromFile

        def write_iq(path: Path, start_time: float, sample_offset: int):
            iq = IQ()
            iq.setInstrument("RaXPol", "OU", "Test")
            iq.setVolume()
            iq.setTime(np.arange(start_time, start_time + 4.0), start_time, start_time + 3.0)
            iq.setSweep()
            iq.setRange(np.array([15, 45], dtype=np.float32), True)
            iq.setPosition(0, 0, 0)
            iq.setScanningStrategy("ppi", 0)
            ones = np.ones(4, dtype=np.float32)
            iq.setAzimuth(ones)
            iq.setElevation(ones)
            iq.setPulseWidthSeconds(ones)
            iq.setPrtSeconds(ones)
            iq.setWavelengthMeters(ones)
            iq.setPhaseDirection()
            iq.setPol(1)
            iq.setNoisedB([1])
            iq.setCal([1])
            iq.setSourceFile(path.with_name("original.rkc"))
            samples = (np.arange(16, dtype=np.int16) + sample_offset).reshape(1, 2, 4, 2)
            iq.addDataField("iq_raw", samples, {}, {})
            iq.save(path)
            return samples

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            src = root / "raw_iq"
            src.mkdir()
            s1 = write_iq(src / "frxxIQ.001.nc", 10.0, 0)
            s2 = write_iq(src / "frxxIQ.002.nc", 20.0, 100)
            qc_dir = root / "qc_plans"
            dest1 = root / "out1"
            dest2 = root / "out2"

            plan1 = {
                "version": "1.0",
                "source_dir": pathToJson(src),
                "files": [
                    {"path": "frxxIQ.001.nc", "pulses": 4},
                    {"path": "frxxIQ.002.nc", "pulses": 4},
                ],
                "sweeps": [
                    {
                        "volume": 0,
                        "sweep": 0,
                        "fragments": [
                            {"file": 0, "pulses": [0, 0]},
                            {"file": 0, "pulses": [3, 3]},
                            {"file": 1, "pulses": [0, 1]},
                        ],
                    },
                ],
            }
            plan1_json = json.dumps(plan1, indent="\t")

            # 1) --qciq --saveqc saves case_qc.json and writes IQ files
            viewer = ModuleType("frxxv.qciq")
            viewer.run = Mock(return_value=plan1_json)
            with patch.dict(sys.modules, {"frxxv.qciq": viewer}), redirect_stdout(StringIO()):
                self.assertEqual(
                    main(["--qciq", str(src), "--saveqc", str(qc_dir), "--dest", str(dest1)]),
                    0,
                )
            saved_plan = qc_dir / "case_qc.json"
            self.assertEqual(saved_plan.read_text(encoding="utf-8"), plan1_json)
            outputs1 = sorted(dest1.glob("frxxIQ.*.nc"))
            self.assertEqual(len(outputs1), 1)
            reopened = frxxDataFromFile(outputs1[0])
            with reopened.ds:
                resolved = reopened.ds["iq_raw"].compute(scheduler="synchronous").values
            expected = np.concatenate([s1[:, :, 0:1, :], s1[:, :, 3:4, :], s2[:, :, 0:2, :]], axis=2)
            np.testing.assert_array_equal(resolved, expected)

            # 2) --fromfile skips frxx-view completely and writes to dest2
            with patch.dict(sys.modules, {"frxxv": None, "frxxv.qciq": None}), redirect_stdout(StringIO()):
                self.assertEqual(
                    main(["--qciq", "--fromfile", str(saved_plan), "--dest", str(dest2)]),
                    0,
                )
            self.assertEqual(len(list(dest2.glob("frxxIQ.*.nc"))), 1)
            # Refuses to overwrite existing output without --editqc
            with patch.dict(sys.modules, {"frxxv": None, "frxxv.qciq": None}), redirect_stderr(StringIO()) as stderr:
                self.assertEqual(
                    main(["--qciq", "--fromfile", str(saved_plan), "--dest", str(dest2)]),
                    1,
                )
            self.assertIn("Output already exists", stderr.getvalue())

            # 3) --editqc without --apply updates saved_plan only (leaves dest1 untouched)
            plan2 = {
                **plan1,
                "sweeps": [
                    {
                        "volume": 0,
                        "sweep": 0,
                        "fragments": [
                            {"file": 0, "pulses": [0, 2]},
                        ],
                    },
                ],
            }
            plan2_json = json.dumps(plan2, indent="\t")
            viewer.run = Mock(return_value=plan2_json)
            with patch.dict(sys.modules, {"frxxv.qciq": viewer}), redirect_stdout(StringIO()):
                self.assertEqual(
                    main(["--qciq", "--editqc", str(saved_plan), "--dest", str(dest1)]),
                    0,
                )
            viewer.run.assert_called_once_with(src, initial_qc=plan1_json)
            self.assertEqual(saved_plan.read_text(encoding="utf-8"), plan2_json)
            reopened_unchanged = frxxDataFromFile(outputs1[0])
            with reopened_unchanged.ds:
                resolved_unchanged = reopened_unchanged.ds["iq_raw"].compute(scheduler="synchronous").values
            np.testing.assert_array_equal(resolved_unchanged, expected)

            # 4) --editqc --apply updates saved_plan and overwrites dest1
            viewer.run = Mock(return_value=plan2_json)
            with patch.dict(sys.modules, {"frxxv.qciq": viewer}), redirect_stdout(StringIO()):
                self.assertEqual(
                    main(["--qciq", "--editqc", str(saved_plan), "--apply", "--dest", str(dest1)]),
                    0,
                )
            reopened2 = frxxDataFromFile(outputs1[0])
            with reopened2.ds:
                resolved2 = reopened2.ds["iq_raw"].compute(scheduler="synchronous").values
            np.testing.assert_array_equal(resolved2, s1[:, :, 0:3, :])

    def test_qciq_apply_requires_editqc(self):
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            main(["--qciq", "--apply"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--apply can only be used with --editqc.", stderr.getvalue())

    def test_completion_scripts_and_dynamic_candidates(self):
        for shell in ("bash", "zsh", "fish", "powershell", "clink"):
            with self.subTest(shell=shell), redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main(["--completion", shell]), 0)
            self.assertIn("--_complete", stdout.getvalue())

        with redirect_stdout(StringIO()) as stdout:
            self.assertEqual(main(["--completion"]), 0)
        self.assertIn('eval "$(frxx --completion bash)"', stdout.getvalue())

        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            main(["--completion", "tcsh"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("Unsupported shell", stderr.getvalue())

        cases = [
            (["--_complete", "2", "frxx", "-vp", "m"], ["moments"]),
            (["--_complete", "3", "frxx", "-vp", "moments", "s"], ["standard.calculateDualPolPPIACF"]),
            (["--_complete", "4", "frxx", "-vp", "moments", "standard.calculateDualPolPPIACF", "--az"], ["--azSpacingDeg"]),
            (["--_complete", "4", "frxx", "-vp", "moments", "standard.calculateDualPolPPIACF", "--SNR"], ["--SNRthresholddB"]),
            (["--_complete", "5", "frxx", "-vp", "moments", "standard.calculateDualPolPPIACF", "--iqsrc", ""], ["__files__"]),
            (["--_complete", "2", "frxx", "--fromraw", "r"], ["rk"]),
            (["--_complete", "2", "frxx", "--qciq", "--ed"], ["--editqc"]),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv), redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main(argv), 0)
            self.assertEqual(stdout.getvalue().splitlines(), expected)

    def test_qciq_rejects_conflicting_qc_mode_options(self):
        for extra in (
            ["--saveqc", "--fromfile"],
            ["--saveqc", "--editqc"],
            ["--fromfile", "--editqc"],
        ):
            with self.subTest(extra=extra), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    main(["--qciq", *extra])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("cannot be combined", stderr.getvalue())

    def test_qciq_requires_the_optional_viewer(self):
        with patch.dict(sys.modules, {"frxxv": None, "frxxv.qciq": None}):
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
                main(["--qciq"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--qciq requires a frxx-view installation", stderr.getvalue())

    def test_action_options_are_rejected_under_other_actions(self):
        cases = [
            (["--fromraw", "rk", "scan.rkc", "--iqsrc", "inputs"], "--iqsrc", "--rebase or --process"),
            (["--rebase", ".", "--copyiq"], "--copyiq", "--fromraw"),
            (["--dest", "out"], "--dest", "--fromraw or --qciq or --resolvevars or --omitvars or --process"),
            (["--fromraw", "rk", "scan.rkc", "--src", "inputs"], "--src", "--qciq or --resolvevars or --omitvars"),
        ]
        for args, option, owner in cases:
            with self.subTest(args=args), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    main(args)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(f"{option} can only be used with {owner}.", stderr.getvalue())

    def test_fromraw_accepts_globs_and_explicit_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("one.rkc", "two.rkc"):
                (root / name).touch()
            dest = root / "output"
            with patch("frxx.cli._convert_raw") as convert:
                self.assertEqual(main([
                    "--fromraw", "rk", str(root / "*.rkc"), str(root / "one.rkc"),
                    "--dest", str(dest), "--copyiq",
                ]), 0)
            self.assertTrue(dest.is_dir())
            self.assertEqual([call.args for call in convert.call_args_list], [
                (_RAW_DECODERS["rk"], root / "one.rkc", dest, True),
                (_RAW_DECODERS["rk"], root / "two.rkc", dest, True),
            ])
            self.assertEqual([call.kwargs for call in convert.call_args_list], [
                {"verbose": False, "reader_kwargs": {}},
                {"verbose": False, "reader_kwargs": {}},
            ])

    def test_fromraw_passes_verbose_flag_to_converter(self):
        with TemporaryDirectory() as directory:
            dest = Path(directory).resolve()
            source = dest / "sweep.rkc"
            source.touch()
            for flag in ("-v", "--verbose"):
                with self.subTest(flag=flag), patch("frxx.cli._convert_raw") as convert:
                    self.assertEqual(main(["--fromraw", "rk", str(source), flag, "--dest", str(dest)]), 0)
                    convert.assert_called_once_with(
                        _RAW_DECODERS["rk"], source, dest, False, verbose=True, reader_kwargs={},
                    )

    def test_fromraw_forwards_extra_options_to_read_iq(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "scan.rkc"
            source.touch()
            iq = Mock(dataVars=["iq"])
            iq.constructFilename.return_value = "frxxIQ.test.nc"
            iq.ds.attrs = {"source_files": json.dumps({
                "files": [{"file": pathToJson(source), "idx": [[0, 11]]}],
            })}
            with patch("frxx.io.decoders.rk.readIQ", return_value=iq) as read:
                self.assertEqual(main([
                    "--fromraw", "rk", "--correctedLat=34.51249", "--correctedLon", "-99.56151",
                    str(source), "--instrName", "Adjusted RaXPol", "--dest", str(root),
                    "--maxPulse", "12", "--posFilename", "position.txt",
                ]), 0)
            read.assert_called_once_with(
                source, copy=False, correctedLat=34.51249, correctedLon=-99.56151,
                instrName="Adjusted RaXPol", maxPulse=12, posFilename="position.txt",
            )
            recipe = iq.setDelayedCompute.call_args.args[0]
            computation, = json.loads(recipe.toJson())["computations"]
            self.assertEqual(computation["kwargs"], {
                "maxPulse": 12, "posFilename": "position.txt", "path": pathToJson(source.name), "ranges": [[0, 11]],
            })

    def test_rebase_rejects_decoder_options(self):
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            main(["--rebase", ".", "--iqsrc", ".", "--correctedLat", "34.5"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("unrecognized arguments: --correctedLat 34.5", stderr.getvalue())

    def test_fromraw_uses_registered_reader_and_its_reread_recipe(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "input.test"
            source.touch()
            iq = Mock(dataVars=["signal"])
            iq.constructFilename.return_value = "frxxIQ.test.nc"
            reader = Mock(return_value=(iq, "decoder.readSignal", {"source": str(source), "channels": [0, 1]}))
            with patch.dict(_RAW_DECODERS, test=reader):
                self.assertEqual(main(["--fromraw", "test", str(source), "--dest", str(root)]), 0)
            reader.assert_called_once_with(source, False)
            recipe = iq.setDelayedCompute.call_args.args[0]
            computation, = json.loads(recipe.toJson())["computations"]
            self.assertEqual(computation["function"], "decoder.readSignal")
            self.assertEqual(computation["kwargs"], {"source": str(source), "channels": [0, 1]})
            iq.save.assert_called_once_with(root / "frxxIQ.test.nc", omit=["signal"])

    def test_rebase_updates_selected_types_even_when_files_are_missing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            products = root / "products"
            products.mkdir()
            filename = products / "cfrad.frxxM.sweep.nc"
            sidecar = products / "._cfrad.frxxM.sweep.nc"
            sidecar.write_bytes(b"AppleDouble sidecar")
            raw = root / "raw"
            raw.mkdir()
            (raw / "first.rkc").touch()
            iq = root / "iq"
            iq.mkdir()
            (iq / "frxxIQ.first.nc").touch()
            spectra = root / "spectra"
            raw_record = {"file": pathToJson("../old/first.rkc"), "idx": [[0, 10]]}
            recipe = {"computations": [{
                "scope": "file", "function": "test.function", "return_variables": ["out"],
                "kwargs": {
                    "path": "../old/first.rkc",
                    "a": {"frxx_data_type": "IQ", "path": "../old/frxxIQ.first.nc", "field": "iq"},
                    "b": {"frxx_data_type": "spectra", "path": "../old/frxxSP.first.nc", "field": "PSDH"},
                    "c": {"frxx_data_type": "moments", "path": "../old/cfrad.frxxM.first.nc", "field": "VEL"},
                },
            }]}
            with Dataset(filename, "w") as nc:
                nc.setncattr("source_files", json.dumps({"files": [raw_record, {"file": "hardware", "count": 1}]}))
                nc.setncattr("frxx_delayed_compute", json.dumps(recipe))
                nc.createDimension("time", 2)
                nc.createVariable("data", "i4", ("time",))[:] = [1, 2]

            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(main([
                    "-r", str(products), "-sourcefilepath", str(raw), "--iqsrc", str(iq),
                    "--spectrasrc", str(spectra),
                ]), 0)
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(stderr.getvalue().splitlines(), [f"{filename}: missing {spectra / 'frxxSP.first.nc'}"])
            self.assertEqual(sidecar.read_bytes(), b"AppleDouble sidecar")
            with Dataset(filename) as nc:
                sources = json.loads(nc.getncattr("source_files"))["files"]
                args = json.loads(nc.getncattr("frxx_delayed_compute"))["computations"][0]["kwargs"]
                self.assertEqual(resolveFilePath(sources[0]["file"], filename), raw / "first.rkc")
                self.assertEqual(sources[1], {"file": "hardware", "count": 1})
                self.assertEqual(args["path"], "../raw/first.rkc")
                self.assertEqual(args["a"]["path"], "../iq/frxxIQ.first.nc")
                self.assertEqual(args["b"]["path"], "../spectra/frxxSP.first.nc")
                self.assertEqual(args["c"]["path"], "../old/cfrad.frxxM.first.nc")
                self.assertEqual(nc["data"][:].tolist(), [1, 2])

            moments = root / "moments"
            moments.mkdir()
            (moments / "cfrad.frxxM.first.nc").touch()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                previous_messages = stderr.getvalue()
                self.assertEqual(main(["-v", "--rebase", str(products), "--momentsrc", str(moments)]), 0)
                self.assertEqual(stderr.getvalue(), previous_messages)
            with Dataset(filename) as nc:
                args = json.loads(nc.getncattr("frxx_delayed_compute"))["computations"][0]["kwargs"]
                self.assertEqual(args["c"]["path"], "../moments/cfrad.frxxM.first.nc")

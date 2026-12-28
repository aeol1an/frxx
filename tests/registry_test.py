"""Exercise the CLI extension registry with a generated module."""

import json
import os
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest
import xarray as xr

from frxx import _registry, cli, masks
from frxx.config import ConfigManager
from frxx.io import frxxDataFromFile
from frxx.utils.pathUtils import jsonToPath
from process_cli_test import _write_iq


@pytest.fixture
def config(tmp_path, monkeypatch):
    config = ConfigManager(tmp_path / "settings" / "frxx.json")
    monkeypatch.setattr(cli, "USER_CONFIG", config)
    monkeypatch.setattr(_registry, "USER_CONFIG", config)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return config


def test_register_user_mask_slots(config):
    assert config.read()["masks"] == [None] * 16
    assert cli.main(["--addmask", "0", "FIRST_USER_FLAG"]) == 0
    assert cli.main(["--addmask", "15", "LAST_USER_FLAG"]) == 0
    flags = masks.user_flags(config.read()["masks"])
    assert flags == {"FIRST_USER_FLAG": 1 << 48, "LAST_USER_FLAG": 1 << 63}
    for slot, name in (("16", "OUT_OF_RANGE"), ("0", "DIFFERENT"), ("1", "IQ_INVALID")):
        with pytest.raises(SystemExit) as error:
            cli.main(["--addmask", slot, name])
        assert error.value.code == 2
    assert masks.user_flags(config.read()["masks"]) == flags


def test_custom_processor_and_decoder_round_trip(tmp_path, config, capsys):
    name = "fixture_radar_extension"
    modules = tmp_path / "extensions"
    modules.mkdir()
    (modules / f"{name}.py").write_text(dedent("""
        import numpy as np
        from frxx.core import IQ
        from frxx.io import frxxDataFromFile
        from frxx.utils.pathUtils import jsonToPath

        def addField(iq: IQ, *, scale: float = 2) -> None:
            array = iq.ds["iq_compressed"].data
            iq.addDataField("scaled", array * scale, {}, {})

        def readIQ(path, *, copy=False, scale=1):
            data = frxxDataFromFile(path)
            if copy:
                data.load(["iq_compressed"])
            data.setSourceFile(path)
            return data

        def readIQBlock(path, *, ranges, scale=1):
            if isinstance(path, dict):
                path = jsonToPath(path)
            data = frxxDataFromFile(path)
            with data.ds:
                values = data.ds["iq_compressed"].values
                return np.concatenate([values[..., a:b + 1, :] for a, b in ranges], axis=2) * scale
    """), encoding="utf-8")
    module_path = modules / f"{name}.py"
    try:
        assert cli.main(["--addpath", str(modules)]) == 0
        assert cli.main(["--addpath", str(modules)]) == 0
        assert [jsonToPath(path).resolve() for path in config.read()["python_paths"]] == [modules.resolve()]
        assert sys.path.count(str(modules.resolve())) == 1

        assert cli.main(["--registerproc", "iq", f"{name}.addField"]) == 0
        assert cli.main(["--registerdecoder", "fixture", name]) == 0
        assert str(module_path.resolve()) in capsys.readouterr().out
        assert cli.main(["-p", "iq"]) == 0
        assert f"{name}.addField" in capsys.readouterr().out
        for selection in (["--out", "iq", f"{name}.addField"], ["iq", f"{name}.addField"]):
            with pytest.raises(SystemExit) as error:
                cli.main(["-v", "--process", *selection, "-h"])
            assert error.value.code == 0
            assert "--scale" in capsys.readouterr().out

        source = _write_iq(tmp_path / "input")
        assert cli.main(["--process", "--out", "iq", f"{name}.addField",
                         "--iqsrc", str(source), "--scale", "3", "--dest", str(tmp_path / "processed")]) == 0
        processed = frxxDataFromFile(tmp_path / "processed" / source.name)
        with processed.ds:
            np.testing.assert_allclose(processed.ds["scaled"].values, processed.ds["iq_compressed"].values * 3)

        assert cli.main(["--fromraw", "fixture", str(source), "--dest", str(tmp_path / "headers"),
                         "--scale", "2"]) == 0
        header = tmp_path / "headers" / source.name
        with xr.open_dataset(header, decode_times=False) as disk:
            assert "iq_compressed" not in disk
            plan = json.loads(disk.attrs["frxx_delayed_compute"])
            assert plan["computations"][0]["function"] == f"{name}.readIQBlock"

        values = config.read()
        values["processors"].clear()
        values["decoders"].clear()
        config.write(values)
        # Older configs can still carry imports. Startup must ignore them.
        values["imports"] = [name]
        config.path.write_text(json.dumps(values), encoding="utf-8")
        assert "imports" not in config.read()
        subprocess.run(
            [sys.executable, "-c", dedent("""
                import sys
                import numpy as np
                import frxx
                from frxx.io import frxxDataFromFile

                source, header, extension = sys.argv[1:]
                assert extension not in sys.modules
                original = frxxDataFromFile(source)
                reopened = frxxDataFromFile(header)
                with original.ds, reopened.ds:
                    actual = reopened.ds["iq_compressed"].compute(scheduler="synchronous")
                    np.testing.assert_array_equal(actual.values, original.ds["iq_compressed"].values * 2)
                assert extension in sys.modules
            """), str(source), str(header), name],
            env={**os.environ, "FRXX_CONFIG": str(config.path)},
            check=True,
        )
    finally:
        sys.modules.pop(name, None)


def test_builtin_names_cannot_be_registered_again(config, capsys):
    for args in (
        ["--registerproc", "moments", "standard.calculateDualPolPPIACF"],
        ["--registerproc", "moments", "frxx.proc.moments.standard.calculateDualPolPPIACF"],
        ["--registerdecoder", "rk", "another_decoder"],
    ):
        with pytest.raises(SystemExit) as error:
            cli.main(args)
        assert error.value.code == 2
        assert "already registered" in capsys.readouterr().err
    assert not config.path.exists()


def test_decoder_requires_both_readers(config, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--registerdecoder", "incomplete", "json"])
    assert error.value.code == 2
    assert "must expose readIQ and readIQBlock" in capsys.readouterr().err
    assert not config.path.exists()

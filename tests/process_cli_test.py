import numpy as np
import pytest

from frxx import _registry
from frxx.cli import main
from frxx.config import ConfigManager
from frxx.core import IQ
from frxx.io import frxxDataFromFile


@pytest.fixture(autouse=True)
def isolate_processor_config(tmp_path, monkeypatch):
    monkeypatch.setattr(_registry, "USER_CONFIG", ConfigManager(tmp_path / "frxx.json"))


def _write_iq(directory):
    iq = IQ()
    pulses = 48
    gates = 8
    coordinates = np.ones(pulses, dtype=np.float32)
    iq.setInstrument("RaXPol", "OU", "Test")
    iq.setVolume()
    iq.setTime(np.arange(1.0, pulses + 1) / 1000, 1.0, 1 + pulses / 1000)
    iq.setSweep()
    iq.setRange(np.arange(1, gates + 1, dtype=np.float32) * 30, True)
    iq.setPosition(35, -97, 300)
    iq.setScanningStrategy("ppi", 1)
    iq.setAzimuth(np.linspace(0.1, 3.7, pulses, dtype=np.float32))
    iq.setElevation(coordinates)
    iq.setPulseWidthSeconds(coordinates * 1e-6)
    iq.setPrtSeconds(coordinates * 1e-3)
    iq.setWavelengthMeters(coordinates * 0.03)
    iq.setPhaseDirection()
    iq.setPol(2)
    iq.setNoisedB([1, 1])
    iq.setCal([1, 1], 0, 0)
    iq.setSourceFile("hardware")
    samples = np.random.default_rng(123).normal(0, 12, (2, gates, pulses, 2)).astype(np.float32)
    iq.addDataField("iq_compressed", samples, {}, {})
    directory.mkdir()
    path = directory / iq.constructFilename()
    iq.save(path)
    return path


@pytest.mark.parametrize(("kind", "function", "options"), [
    ("moments", "standard.calculateDualPolPPIACF", ("--iqpath", "--iq_iq", "--out_DBZ")),
    ("spectra", "standard.calculatePPIDPSD", ("--iqpath", "--momentpath", "--azSpacingDeg", "--nBootstraps")),
    ("spectra", "fuzzyDCA.addFields", ("--spectrapath", "--filterStrength", "--out_PSDHF")),
    ("moments", "fuzzyDCA.addFields", ("--momentpath", "--spectrapath", "--out_DCAVDIFF")),
])
def test_process_algorithm_help(kind, function, options, capsys):
    with pytest.raises(SystemExit) as error:
        main(["-p", "-o", kind, function, "--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert all(option in help_text for option in options)


@pytest.mark.parametrize(("args", "message"), [
    ([], "requires --out"),
    (["-o", "iq", "standard.unknown"], "No processing algorithms"),
    (["-o", "moments", "__init__.anything"], "Available functions"),
    (["-o", "moments", "standard.calculateDualPolPPIACF"], "required: --iqpath"),
    (["-o", "spectra", "standard.calculatePPIDPSD", "--iqpath", "iq",
      "--momentpath", "moments", "--azSpacingDeg", "1"], "cannot be used with --momentpath"),
    (["-o", "spectra", "fuzzyDCA.addFields", "--spectrapath", "spectra",
      "--filterStrength", "bad"], "invalid float value"),
    (["-o", "spectra", "fuzzyDCA.addFields", "--spectrapath", "spectra",
      "--lazy"], "does not provide a saved recipe"),
])
def test_process_validation(args, message, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--process", *args])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("answer", ["y", "n"])
def test_process_confirms_batch_before_processing(tmp_path, monkeypatch, answer):
    from frxx.proc import _cli

    source = _write_iq(tmp_path / "source")
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "frxxM"
    destination.mkdir()
    jobs = [{"iq": source}, {"iq": source.with_name("second.nc")}]
    monkeypatch.setattr(_cli, "_jobs", lambda *_: iter(jobs))
    monkeypatch.setattr(_cli, "_output_path", lambda kind, job, inputs, dest: dest / job["iq"].name)
    for job in jobs:
        (destination / job["iq"].name).touch()

    events = []

    def confirm(prompt):
        events.append("prompt")
        assert "2 existing output" in prompt
        return answer

    def process(function, kind, job, inputs, kwargs, output, verbose, overwrite, recipe_builder):
        assert overwrite
        events.append(output.name)

    monkeypatch.setattr("builtins.input", confirm)
    monkeypatch.setattr(_cli, "_process_file", process)
    assert main(["-p", "-o", "moments", "standard.calculateDualPolPPIACF",
                 "--iqpath", str(source)]) == 0
    assert events == (["prompt", source.name, "second.nc"] if answer == "y" else ["prompt"])


def test_process_moments_and_spectra_pipeline(tmp_path, capsys):
    iq_path = _write_iq(tmp_path / "iq")
    moments_dir = tmp_path / "moments"
    spectra_dir = tmp_path / "spectra"
    spectra_beam_dir = tmp_path / "spectra_beam"
    spectra_dca_dir = tmp_path / "spectra_dca"
    moments_dca_dir = tmp_path / "moments_dca"

    assert main(["-v", "-p", "-o", "moments", "standard.calculateDualPolPPIACF",
                 "--iqpath", str(iq_path), "--dest", str(moments_dir),
                 "--iq_iq", "iq_compressed", "--SNRthresholddB", "-10", "-12",
                 "--out_VEL", "MYVEL", "--subtractNoiseEstimate", "false"]) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == [
        "Opening", "Computing", "Saving",
    ]
    assert main(["-p", "-o", "spectra", "standard.calculatePPIDPSD",
                 "--iqpath", str(iq_path.parent), "--momentpath", str(moments_dir),
                 "--dest", str(spectra_dir), "--nBootstraps", "0",
                 "--iq_iq", "iq_compressed", "--out_PSDH", "MYPSD"]) == 0
    assert main(["-p", "-o", "spectra", "standard.calculatePPIDPSD",
                 "--iqpath", str(iq_path), "--azSpacingDeg", "1", "--beamOverlapDeg", "0",
                 "--dest", str(spectra_beam_dir), "--iq_iq", "iq_compressed", "--nBootstraps", "0"]) == 0
    assert main(["-p", "-o", "spectra", "fuzzyDCA.addFields",
                 "--spectrapath", str(spectra_dir / "frxxS.*.nc"),
                 "--dest", str(spectra_dca_dir), "--s_PSDH", "MYPSD",
                 "--out_PSDHF", "MYPSDHF", "--pts", "3"]) == 0
    assert main(["-p", "-o", "moments", "fuzzyDCA.addFields",
                 "--momentpath", str(moments_dir), "--spectrapath", str(spectra_dca_dir),
                 "--dest", str(moments_dca_dir), "--m_VEL", "MYVEL", "--s_PSDH", "MYPSD",
                 "--s_PSDHF", "MYPSDHF", "--out_DCAVDIFF", "MYDIFF"]) == 0

    suffix = iq_path.name.removeprefix("frxxIQ.")
    spectrum = frxxDataFromFile(spectra_dca_dir / f"frxxS.{suffix}")
    moment = frxxDataFromFile(moments_dca_dir / f"cfrad.frxxM.{suffix}")
    beam_spectrum = frxxDataFromFile(spectra_beam_dir / f"frxxS.{suffix}")
    with spectrum.ds, moment.ds, beam_spectrum.ds:
        assert {"MYPSD", "MYPSDHF"} <= set(spectrum.dataVars)
        assert {"MYVEL", "MYDIFF"} <= set(moment.dataVars)
        np.testing.assert_array_equal(moment.pb, spectrum.pb)
        np.testing.assert_array_equal(moment.pb, beam_spectrum.pb)
        np.testing.assert_array_equal(moment.ds["SNR_threshold"].values, [-10, -12])

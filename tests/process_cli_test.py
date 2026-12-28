import dask
import numpy as np
import pytest

from frxx import _registry, masks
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


def test_standard_processors_propagate_input_flags(tmp_path):
    from frxx.proc.moments.standard import calculateDualPolPPIACF
    from frxx.proc.spectra.standard import calculatePPIDPSD

    iq = frxxDataFromFile(_write_iq(tmp_path / "input"))
    with iq.ds:
        user_flag = 1 << 63
        flags = np.zeros((2, iq.ds.sizes["range"], iq.ds.sizes["time"]), dtype=np.uint64)
        flags[0, 2] = user_flag
        flags[1, 2] = masks.IQ_INVALID
        iq.setMask(flags)
        inherited = user_flag | masks.IQ_INVALID

        moments = calculateDualPolPPIACF(iq, gstep=2, in_iq_iq="iq_compressed")
        expected = np.zeros(moments.mask.shape, dtype=np.uint64)
        expected[:, 1] = inherited
        np.testing.assert_array_equal(moments.mask & np.uint64(inherited), expected)

        spectra = calculatePPIDPSD(
            iq, K=3, avgStrat="r", nBootstraps=0, in_iq_iq="iq_compressed",
        )
        actual = spectra.mask[0].compute() & np.uint64(inherited)
        expected = np.zeros_like(actual)
        expected[1:4] = inherited
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("include_moments", "include_iq"), [
    (False, False), (False, True), (True, False), (True, True),
])
def test_spectra_bootstrap_only_receives_enabled_gates(tmp_path, monkeypatch, include_moments, include_iq):
    from frxx.proc.moments.standard import calculateDualPolPPIACF
    from frxx.proc.spectra import standard

    iq = frxxDataFromFile(_write_iq(tmp_path / "input"))
    with iq.ds:
        moments = calculateDualPolPPIACF(iq, in_iq_iq="iq_compressed")
        moment_flags = np.zeros_like(moments.mask)
        moment_flags[0] = masks.SNRH_THRESHOLD
        moment_flags[1, 5] = masks.SNRV_THRESHOLD
        moment_flags[1, -1] = masks.OUTSIDE_BND
        moments.setMask(moment_flags, "")
        iq_flags = np.zeros((iq.ds.sizes["range"], iq.ds.sizes["time"]), dtype=np.uint64)
        user_flag = np.uint64(1 << 63)
        iq_flags[2, moments.pb[1, 0]] = user_flag
        iq.setMask(iq_flags)

        calls = []
        process_ray = standard.algs.bootstrapDPSD.processRay_S

        def track_bootstrap(iqh, iqv, window, nbootstraps, looks, nft):
            calls.append((iqh.shape[0], nbootstraps))
            return process_ray(iqh, iqv, window, nbootstraps, looks, nft)

        monkeypatch.setattr(standard.algs.bootstrapDPSD, "processRay_S", track_bootstrap)
        result = standard.calculatePPIDPSD(
            iq, moments, in_iq_iq="iq_compressed", nBootstraps=2, K=3, avgStrat="r",
            includeMaskedMoments=include_moments, includeMaskedIQ=include_iq,
        )
        fields = ("PSDH", "PSDV", "sZDR", "sRHOHV")
        for ray in (0, 1):
            skipped = np.zeros(iq_flags.shape[0], dtype=bool)
            if not include_iq:
                start, stop = moments.pb[ray]
                if start <= moments.pb[1, 0] <= stop:
                    skipped[1:4] = True
            if not include_moments:
                skipped |= masks.hidden(moment_flags[ray], masks.DATA_BITS)

            calls.clear()
            *rows, flags = dask.compute(
                *(result.getDataField(field)[ray] for field in fields),
                result.mask[ray],
                scheduler="synchronous",
            )
            kept = np.count_nonzero(~skipped)
            assert calls == ([(3 * kept, 2)] if kept else [])
            for product in rows:
                assert product.shape == (len(skipped), result.vlens[ray])
                assert np.isnan(product[skipped]).all()
            if kept:
                assert np.isfinite(rows[0][~skipped]).all()
            if ray == 1:
                assert np.all(flags[1:4] & user_flag)
                assert not np.any(flags[-1] & np.uint64(masks.OUTSIDE_BND))
                assert bool(np.all(flags[5] & np.uint64(masks.SNRV_THRESHOLD))) == (not include_moments)


def test_spectra_moment_mask_requires_matching_range(tmp_path):
    from frxx.proc.moments.standard import calculateDualPolPPIACF
    from frxx.proc.spectra.standard import calculatePPIDPSD

    iq = frxxDataFromFile(_write_iq(tmp_path / "input"))
    with iq.ds:
        moments = calculateDualPolPPIACF(iq, gstep=2, in_iq_iq="iq_compressed")
        with pytest.raises(ValueError, match="range coordinates must match"):
            calculatePPIDPSD(iq, moments, in_iq_iq="iq_compressed")
        result = calculatePPIDPSD(iq, moments, in_iq_iq="iq_compressed", includeMaskedMoments=True)
        np.testing.assert_array_equal(result.rm, iq.rm)


def test_spectra_applies_dcal_and_preserves_delayed_compute(tmp_path):
    from frxx.proc.spectra.standard import calculatePPIDPSD

    iq_path = _write_iq(tmp_path / "input")
    iq = frxxDataFromFile(iq_path)
    with iq.ds:
        iq.setCal([0.0, 0.0], 0.0, 0.0)
        uncal = calculatePPIDPSD(
            iq, nBootstraps=0, SNRthresholddB=(10.0, 10.0), in_iq_iq="iq_compressed", delayed=False,
        )

        dcal = -2.25
        iq.setCal([12.5, 9.0], dcal, 15.0)
        iq.save(iq_path)
        cal = calculatePPIDPSD(
            iq, nBootstraps=0, SNRthresholddB=(10.0, 10.0), in_iq_iq="iq_compressed", delayed=False,
        )

        for ray in range(len(cal.PSDH)):
            np.testing.assert_allclose(cal.PSDH[ray], uncal.PSDH[ray], rtol=0, atol=1e-5)
            np.testing.assert_allclose(cal.sZDR[ray], uncal.sZDR[ray] + dcal, rtol=0, atol=1e-4)
            np.testing.assert_allclose(cal.PSDV[ray], uncal.PSDV[ray], rtol=0, atol=1e-5)
            np.testing.assert_allclose(cal.sRHOHV[ray], uncal.sRHOHV[ray], rtol=0, atol=1e-5)
            np.testing.assert_array_equal(cal.mask[ray], uncal.mask[ray])

        header_path = tmp_path / "spectra_header.nc"
        cal.save(header_path, omit=["PSDH", "PSDV", "sZDR", "sRHOHV", "mask"])
        reopened = frxxDataFromFile(header_path)
        with reopened.ds:
            for ray in range(len(cal.PSDH)):
                np.testing.assert_allclose(reopened.PSDH[ray].compute(), cal.PSDH[ray], rtol=0, atol=1e-4)
                np.testing.assert_allclose(reopened.sZDR[ray].compute(), cal.sZDR[ray], rtol=0, atol=1e-4)
                np.testing.assert_allclose(reopened.PSDV[ray].compute(), cal.PSDV[ray], rtol=0, atol=1e-5)
                np.testing.assert_allclose(reopened.sRHOHV[ray].compute(), cal.sRHOHV[ray], rtol=0, atol=1e-5)
                np.testing.assert_array_equal(reopened.mask[ray].compute(), cal.mask[ray])


@pytest.mark.parametrize("argv", [
    ["-p", "moments"],
    ["-p", "-o", "moments"],
])
def test_process_lists_format_processors(argv, capsys):
    assert main(argv) == 0
    output = capsys.readouterr().out
    assert "standard.calculateDualPolPPIACF" in output


@pytest.mark.parametrize(("kind", "function", "options"), [
    ("moments", "standard.calculateDualPolPPIACF", ("--iqsrc", "--in_iq_iq", "--out_DBZ")),
    ("spectra", "standard.calculatePPIDPSD", (
        "--iqsrc", "--momentsrc", "--azSpacingDeg", "--nBootstraps",
        "--includeMaskedMoments", "--includeMaskedIQ",
    )),
    ("spectra", "fuzzyDCA.addFields", ("--spectrasrc", "--filterStrength", "--out_PSDHF")),
    ("moments", "fuzzyDCA.addFields", ("--momentsrc", "--spectrasrc", "--out_DCAVDIFF")),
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
    (["-o", "moments", "standard.calculateDualPolPPIACF"], "required: --iqsrc"),
    (["-o", "spectra", "standard.calculatePPIDPSD", "--iqsrc", "iq",
      "--momentsrc", "moments", "--azSpacingDeg", "1"], "cannot be used with --momentsrc"),
    (["-o", "spectra", "fuzzyDCA.addFields", "--spectrasrc", "spectra",
      "--filterStrength", "bad"], "invalid float value"),
    (["-o", "spectra", "standard.calculatePPIDPSD", "--iqsrc", "iq",
      "--includeMaskedIQ=true"], "ignored explicit argument"),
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
    destination = tmp_path / "moments"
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

    def process(function, kind, job, inputs, kwargs, output, verbose, overwrite, lazy):
        assert overwrite
        events.append(output.name)

    monkeypatch.setattr("builtins.input", confirm)
    monkeypatch.setattr(_cli, "_process_file", process)
    assert main(["-p", "-o", "moments", "standard.calculateDualPolPPIACF",
                 "--iqsrc", str(source)]) == 0
    assert events == (["prompt", source.name, "second.nc"] if answer == "y" else ["prompt"])


def test_process_moments_and_spectra_pipeline(tmp_path, capsys):
    iq_path = _write_iq(tmp_path / "iq")
    moments_dir = tmp_path / "moments"
    spectra_dir = tmp_path / "spectra"
    spectra_beam_dir = tmp_path / "spectra_beam"
    spectra_dca_dir = tmp_path / "spectra_dca"
    moments_dca_dir = tmp_path / "moments_dca"

    assert main(["-v", "-p", "-o", "moments", "standard.calculateDualPolPPIACF",
                 "--iqsrc", str(iq_path), "--dest", str(moments_dir),
                 "--in_iq_iq", "iq_compressed", "--SNRthresholddB", "-inf", "12",
                 "--out_VEL", "MYVEL", "--subtractNoiseEstimate", "false"]) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == [
        "Opening", "Computing", "Saving",
    ]
    assert main(["-p", "-o", "spectra", "standard.calculatePPIDPSD",
                 "--iqsrc", str(iq_path.parent), "--momentsrc", str(moments_dir),
                 "--dest", str(spectra_dir), "--nBootstraps", "0",
                 "--in_iq_iq", "iq_compressed", "--out_PSDH", "MYPSD",
                 "--includeMaskedMoments", "--includeMaskedIQ"]) == 0
    assert main(["-p", "-o", "spectra", "standard.calculatePPIDPSD",
                 "--iqsrc", str(iq_path), "--azSpacingDeg", "1", "--beamOverlapDeg", "0",
                 "--dest", str(spectra_beam_dir), "--in_iq_iq", "iq_compressed", "--nBootstraps", "0",
                 "--SNRthresholddB", "-12.5", "-inf"]) == 0
    assert main(["-p", "-o", "spectra", "fuzzyDCA.addFields",
                 "--spectrasrc", str(spectra_dir / "frxxS.*.nc"),
                 "--dest", str(spectra_dca_dir), "--in_spectra_PSDH", "MYPSD",
                 "--out_PSDHF", "MYPSDHF", "--pts", "3"]) == 0
    assert main(["-p", "-o", "moments", "fuzzyDCA.addFields",
                 "--momentsrc", str(moments_dir), "--spectrasrc", str(spectra_dca_dir),
                 "--dest", str(moments_dca_dir), "--in_moments_VEL", "MYVEL", "--in_spectra_PSDH", "MYPSD",
                 "--in_spectra_PSDHF", "MYPSDHF", "--out_DCAVDIFF", "MYDIFF"]) == 0

    suffix = iq_path.name.removeprefix("frxxIQ.")
    spectrum = frxxDataFromFile(spectra_dca_dir / f"frxxS.{suffix}")
    moment = frxxDataFromFile(moments_dca_dir / f"cfrad.frxxM.{suffix}")
    beam_spectrum = frxxDataFromFile(spectra_beam_dir / f"frxxS.{suffix}")
    with spectrum.ds, moment.ds, beam_spectrum.ds:
        assert {"MYPSD", "MYPSDHF"} <= set(spectrum.dataVars)
        assert {"MYVEL", "MYDIFF"} <= set(moment.dataVars)
        np.testing.assert_array_equal(moment.pb, spectrum.pb)
        np.testing.assert_array_equal(moment.pb, beam_spectrum.pb)
        np.testing.assert_array_equal(moment.ds["SNR_threshold"].values, [-np.inf, 12])
        np.testing.assert_array_equal(beam_spectrum.ds["SNR_threshold"].values, [-12.5, -np.inf])


def test_lazy_acf_moments_defers_fields_and_mask_in_memory_and_on_disk(tmp_path):
    import dask.array as da
    from netCDF4 import Dataset
    from frxx.proc.moments.standard import calculateDualPolPPIACF

    iq_path = _write_iq(tmp_path / "iq")
    eager_dir = tmp_path / "eager_moments"
    lazy_dir = tmp_path / "lazy_moments"

    # In-memory delayed=True keeps all 8 moment fields and mask as lazy Dask arrays
    iq = frxxDataFromFile(iq_path)
    try:
        eager_mem = calculateDualPolPPIACF(
            iq, azSpacingDeg=1, beamOverlapDeg=0, SNRthresholddB=(15.0, -np.inf), in_iq_iq="iq_compressed",
        )
        lazy_mem = calculateDualPolPPIACF(
            iq, azSpacingDeg=1, beamOverlapDeg=0, SNRthresholddB=(15.0, -np.inf), delayed=True, in_iq_iq="iq_compressed",
        )
        assert isinstance(lazy_mem.ds["DBZ"].data, da.Array)
        assert isinstance(lazy_mem.ds["mask"].data, da.Array)
        np.testing.assert_allclose(lazy_mem.ds["DBZ"].values, eager_mem.ds["DBZ"].values, equal_nan=True)
        np.testing.assert_array_equal(lazy_mem.ds["mask"].values, eager_mem.ds["mask"].values)
    finally:
        iq.ds.close()

    # On-disk --lazy omits fields + mask from disk and restores them identically via DelayedCompute
    assert main([
        "-p", "moments", "standard.calculateDualPolPPIACF",
        "--iqsrc", str(iq_path), "--dest", str(eager_dir),
        "--azSpacingDeg", "1", "--beamOverlapDeg", "0",
        "--SNRthresholddB", "15", "-inf", "--in_iq_iq", "iq_compressed",
    ]) == 0
    assert main([
        "--lazy", "-p", "moments", "standard.calculateDualPolPPIACF",
        "--iqsrc", str(iq_path), "--dest", str(lazy_dir),
        "--azSpacingDeg", "1", "--beamOverlapDeg", "0",
        "--SNRthresholddB", "15", "-inf", "--in_iq_iq", "iq_compressed",
    ]) == 0

    suffix = iq_path.name.removeprefix("frxxIQ.")
    eager_path = eager_dir / f"cfrad.frxxM.{suffix}"
    lazy_path = lazy_dir / f"cfrad.frxxM.{suffix}"
    with Dataset(lazy_path) as disk:
        for omitted in ("DBZ", "VEL", "WIDTH", "ZDR", "PHIDP", "RHOHV", "SNRH", "SNRV", "mask"):
            assert omitted not in disk.variables

    eager_disk = frxxDataFromFile(eager_path)
    lazy_disk = frxxDataFromFile(lazy_path)
    try:
        assert isinstance(lazy_disk.ds["DBZ"].data, da.Array)
        assert isinstance(lazy_disk.ds["mask"].data, da.Array)
        np.testing.assert_allclose(lazy_disk.ds["DBZ"].values, eager_disk.ds["DBZ"].values, atol=0.02, equal_nan=True)
        np.testing.assert_allclose(lazy_disk.ds["VEL"].values, eager_disk.ds["VEL"].values, atol=0.02, equal_nan=True)
        np.testing.assert_array_equal(lazy_disk.ds["mask"].values, eager_disk.ds["mask"].values)
    finally:
        eager_disk.ds.close()
        lazy_disk.ds.close()


def test_lazy_spectra_defers_fields_and_mask_and_chains_lazy_moments(tmp_path, monkeypatch):
    import dask.array as da
    from netCDF4 import Dataset
    import frxx.proc.spectra.standard as spectra_std

    iq_path = _write_iq(tmp_path / "iq")
    lazy_moments_dir = tmp_path / "lazy_moments"
    eager_spectra_dir = tmp_path / "eager_spectra"
    lazy_spectra_dir = tmp_path / "lazy_spectra"

    assert main([
        "--lazy", "-p", "moments", "standard.calculateDualPolPPIACF",
        "--iqsrc", str(iq_path), "--dest", str(lazy_moments_dir),
        "--azSpacingDeg", "1", "--beamOverlapDeg", "0",
        "--SNRthresholddB", "15", "-inf", "--in_iq_iq", "iq_compressed",
    ]) == 0

    common_args = [
        "--iqsrc", str(iq_path),
        "--momentsrc", str(lazy_moments_dir),
        "--nBootstraps", "0",
        "--NFT", "8",
        "--SNRthresholddB", "-inf", "-inf",
        "--in_iq_iq", "iq_compressed",
    ]
    assert main(["-p", "spectra", "standard.calculatePPIDPSD", *common_args, "--dest", str(eager_spectra_dir)]) == 0
    assert main(["--lazy", "-p", "spectra", "standard.calculatePPIDPSD", *common_args, "--dest", str(lazy_spectra_dir)]) == 0

    suffix = iq_path.name.removeprefix("frxxIQ.")
    eager_path = eager_spectra_dir / f"frxxS.{suffix}"
    lazy_path = lazy_spectra_dir / f"frxxS.{suffix}"
    with Dataset(eager_path) as disk:
        assert "frxx_delayed_compute" in disk.ncattrs()
    with Dataset(lazy_path) as disk:
        for omitted in ("PSDH", "PSDV", "sZDR", "sRHOHV", "mask"):
            assert omitted not in disk.variables

    # Processor without a saved recipe fails cleanly under --lazy
    assert main([
        "--lazy", "-p", "spectra", "fuzzyDCA.addFields",
        "--spectrasrc", str(eager_path), "--dest", str(tmp_path / "fuzzy_lazy"),
    ]) == 1

    # Reading a single radial must only compute that radial and receive only its sliced IQ window
    real_process_ray = spectra_std._processRay
    ray_calls = []

    def spy_process_ray(iqh, iqv, *args, **kwargs):
        ray_calls.append(iqh.shape[1])
        return real_process_ray(iqh, iqv, *args, **kwargs)

    monkeypatch.setattr(spectra_std, "_processRay", spy_process_ray)

    eager_s = frxxDataFromFile(eager_path)
    lazy_s = frxxDataFromFile(lazy_path)
    try:
        assert isinstance(lazy_s.ds["PSDH"].data, da.Array)
        assert isinstance(lazy_s.ds["mask"].data, da.Array)
        assert len(ray_calls) == 0
        assert len(lazy_s.ds["time"]) > 1

        one_ray = lazy_s.getDataField("PSDH")[0].compute()
        assert len(ray_calls) == 1
        assert ray_calls[0] < 48  # sliced to just radial 0's pulse window, not the full 48-pulse sweep
        np.testing.assert_allclose(one_ray, eager_s.getDataField("PSDH")[0], atol=0.02, equal_nan=True)

        np.testing.assert_allclose(lazy_s.ds["PSDH"].values, eager_s.ds["PSDH"].values, atol=0.02, equal_nan=True)
        np.testing.assert_allclose(lazy_s.ds["sZDR"].values, eager_s.ds["sZDR"].values, atol=0.02, equal_nan=True)
        np.testing.assert_array_equal(lazy_s.ds["mask"].values, eager_s.ds["mask"].values)
    finally:
        eager_s.ds.close()
        lazy_s.ds.close()

    # Eager output has a saved recipe, so --omitvars works in place
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["--omitvars", "PSDH", "--src", str(eager_spectra_dir)]) == 0
    with Dataset(eager_path) as disk:
        assert "PSDH" not in disk.variables
        assert "PSDV" in disk.variables

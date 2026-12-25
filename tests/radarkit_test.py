import struct

import numpy as np
import pytest

from frxx.core import IQ
from frxx.core.fdIQ import _WAVEFORM_VARS
from frxx.io.decoders.rk.readIQ import _waveform_variables, rkcfile
from frxx.io import frxxDataFromFile
from process_cli_test import _write_iq


def test_iq_waveform_metadata_is_optional_but_must_be_complete(tmp_path):
    iq = frxxDataFromFile(_write_iq(tmp_path / "iq"))
    assert iq.validateSelf()
    assert not iq.optionalBools["waveform_catalog"]
    with iq.ds:
        partial = iq.ds.assign(waveform_iq=(("waveform", "waveform_sample", "iqdim"),
                                           np.zeros((1, 4, 2), dtype=np.float32)))
        with pytest.raises(ValueError, match="Missing variables: .*pulse_waveform_index"):
            IQ(partial)
        with pytest.raises(ValueError, match="Missing variables: .*waveform_iq"):
            IQ(iq.ds.assign(pulse_waveform_index=("time", np.zeros(iq.ds.sizes["time"], dtype=np.int32))))


def test_reads_each_waveform_anchor_once(tmp_path):
    filename = tmp_path / "multiple_anchors.rkr"
    header = bytearray(4096 + 512)
    header[:11] = b"RadarKit/IQ"
    struct.pack_into("<IB", header, 128, 8, 1)
    struct.pack_into("<BII128sddBB", header, 4096, 2, 4, 9, b"test", 0, 50e6, 2, 1)

    pulse_header = bytearray(192)
    struct.pack_into("<Q", pulse_header, 0, 99)
    struct.pack_into("<III", pulse_header, 28, 4, 4, 4)
    iq = np.arange(16, dtype="<i2").reshape(2, 4, 2)

    expected_tones = []
    with filename.open("wb") as stream:
        stream.write(header)
        for names in ((10, 11), (20,)):
            for origin, name in enumerate(names):
                stream.write(struct.pack("<6I6f16x", name, origin, 2, 0, 0, 4, *([0.0] * 6)))
            samples = np.arange(8, dtype="<f4").reshape(4, 2) + names[0]
            integer_samples = samples.astype("<i2") * 10
            stream.write(samples.tobytes())
            stream.write(integer_samples.tobytes())
            expected_tones.append((
                samples[:, 0] + 1j * samples[:, 1],
                integer_samples[:, 0] + 1j * integer_samples[:, 1],
            ))
        pulse_offset = stream.tell()
        stream.write(pulse_header)
        stream.write(iq.tobytes())

    recording = rkcfile(filename, verbose=False)
    waveform = recording.header["waveform"]
    assert [anchor["name"] for anchor in waveform["filters"]] == [10, 11, 20]
    assert [anchor["origin"] for anchor in waveform["filters"]] == [0, 1, 0]
    for tone, (samples, integer_samples) in zip(waveform["tones"], expected_tones, strict=True):
        assert tone["samples"].dtype == tone["iSamples"].dtype == np.complex64
        np.testing.assert_array_equal(tone["samples"], samples)
        np.testing.assert_array_equal(tone["iSamples"], integer_samples)
    assert recording.pulses.offset == pulse_offset
    assert recording.pulses["i"].tolist() == [99]
    np.testing.assert_array_equal(recording.pulses["iq"][0], iq)
    variables = _waveform_variables(recording)
    samples = variables["waveform_iq"][1]
    assert samples.shape == (2, 4, 2)
    np.testing.assert_array_equal(variables["pulse_waveform_index"][1], [1])
    np.testing.assert_array_equal(variables["anchor_waveform_index"][1], [0, 0, 1])
    np.testing.assert_array_equal(variables["anchor_origin"][1], [0, 1, 0])
    np.testing.assert_array_equal(samples[..., 0] + 1j * samples[..., 1],
                                  np.stack([tone[0] for tone in expected_tones]))
    assert variables.keys() == _WAVEFORM_VARS

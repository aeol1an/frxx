"""Run with weather Python; GPU cases run when a device is available."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import frxx
from frxx.proc.algs import bootstrapDPSD as b
from frxx.utils import windows as w


def run():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    names = ("rectangular", "hanning", "hamming", "blackman", "blackman_nuttall")
    rng = np.random.default_rng(72)
    checks = 0
    for device in devices:
        for m in (2, 3, 7, 16, 31, 64):
            # Several phase-table wraps; include a gate containing only zeros.
            shape = (4, 5 * m + 3)
            h = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
            v = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
            h[0] = 0
            v[0] = 0
            xh, xv = (torch.tensor(x, device=device) for x in (h, v))
            r0h = xh[:, :m].abs().square().mean(dim=-1)
            r0v = xv[:, :m].abs().square().mean(dim=-1)
            for wid, name in enumerate(names):
                with patch.object(torch.fft, "fft", wraps=torch.fft.fft) as fft:
                    actual = b._accumulate_sdft_torch(xh, xv, r0h, r0v, wid, m)
                assert fft.call_count == 1
                # The only FFT is on the first block, not a bootstrap cube.
                assert fft.call_args.args[0].shape == (2, 4, m)
                win = torch.tensor(getattr(w, name)(m), dtype=torch.float32, device=device)
                spectra = []
                for x, r0 in ((xh, r0h), (xv, r0v)):
                    blocks = x.unfold(-1, m, 1)
                    power = blocks.abs().square().mean(dim=-1).clamp(min=1e-20)
                    scale = torch.sqrt(r0[:, None] / power)
                    spectra.append(torch.fft.fft(blocks * scale[..., None] * win, dim=-1))
                zh, zv = spectra
                expected = (
                    (zh.real.square() + zh.imag.square()).sum(dim=1),
                    (zv.real.square() + zv.imag.square()).sum(dim=1),
                    (zh * zv.conj()).sum(dim=1),
                )
                for x, y in zip(actual, expected):
                    np.testing.assert_allclose(
                        x.cpu().numpy(), y.cpu().numpy(), atol=3e-4, rtol=5e-5)
                    assert tuple(x.shape) == (4, m)
                checks += 1

    # Compare the complete ray pipeline against the saved pre-SDFT FFT version.
    reference_path = Path("/tmp/frxx-torch-before-sdft.py")
    if reference_path.exists():
        spec = importlib.util.spec_from_file_location(
            "frxx.proc.algs._fft_reference", reference_path)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        cpu = torch.device("cpu")
        with patch.object(frxx, "BACKEND", frxx.Backend.TORCH_MPS), \
                patch.object(torch, "device", return_value=cpu):
            for m in (8, 31, 64):
                shape = (4, m)
                h = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
                v = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
                for wid in range(5):
                    for count, nft in ((0, m), (0, m + 5), (0, m - 1), (3, m)):
                        for k in (1, 2):
                            torch.manual_seed(7)
                            actual = b.processRay_S_torch(h, v, wid, count, k, nft)
                            torch.manual_seed(7)
                            expected = reference.processRay_S_torch(h, v, wid, count, k, nft)
                            for x, y in zip(actual, expected):
                                if count or nft != m:
                                    np.testing.assert_array_equal(x, y)
                                else:
                                    np.testing.assert_allclose(
                                        x, y, atol=5e-4, rtol=5e-5, equal_nan=True)
                            checks += 1
    print(f"Passed {checks} Torch SDFT/FFT comparisons on {[str(d) for d in devices]}.")


if __name__ == "__main__":
    run()

"""Matplotlib Agg C++ rasterizer tests for frxx.viz.polar and frxx.viz.quadmesh."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from frxx.viz import quadmesh
from frxx.viz.polar import PolarSweepArtist, ppi_polar_coords, rhi_polar_coords


def test_polar_rasterizer_ppi_and_rhi_accuracy():
    ranges = np.linspace(1.0, 10.0, 10, dtype=np.float64)
    azimuths = np.arange(360, dtype=np.float64)
    r_c, r_e, t_c, t_e = ppi_polar_coords(ranges, azimuths, 0.0)
    data = np.ma.array(np.full((360, 10), 1.0, dtype=np.float32), mask=np.zeros((360, 10), dtype=bool))
    data.mask[:, 0] = True

    fig = Figure(figsize=(2, 2), dpi=100, facecolor="black")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    artist = PolarSweepArtist(r_c, r_e, t_c, t_e, data, cmap="Reds", vmin=0.0, vmax=1.0)
    artist.set_transform(ax.transData)
    artist.set_clip_box(ax.bbox)
    ax.add_artist(artist)
    ax.set_xlim(-12, 12)
    ax.set_ylim(-12, 12)
    ax.set_axis_off()
    canvas.draw()

    rgba = np.asarray(canvas.buffer_rgba())
    assert tuple(rgba[100, 100, :3]) == (0, 0, 0)
    px, py = ax.transData.transform((0.0, 5.0))
    assert rgba[rgba.shape[0] - 1 - int(py), int(px), 0] > 50
    assert artist.pick_gate(0.0, 5.0) == (0, 4)

    elevs = np.linspace(0.0, 90.0, 91, dtype=np.float64)
    r_c2, r_e2, t_c2, t_e2 = rhi_polar_coords(ranges, elevs)
    rhi_data = np.ones((91, 10), dtype=np.float32)
    fig2 = Figure(figsize=(2, 2), dpi=100, facecolor="black")
    canvas2 = FigureCanvasAgg(fig2)
    ax2 = fig2.add_axes((0, 0, 1, 1))
    rhi_artist = PolarSweepArtist(r_c2, r_e2, t_c2, t_e2, rhi_data, cmap="Blues", vmin=0.0, vmax=1.0)
    rhi_artist.set_transform(ax2.transData)
    rhi_artist.set_clip_box(ax2.bbox)
    ax2.add_artist(rhi_artist)
    ax2.set_xlim(-2, 12)
    ax2.set_ylim(-2, 12)
    ax2.set_axis_off()
    canvas2.draw()

    rgba2 = np.asarray(canvas2.buffer_rgba())
    px2, py2 = ax2.transData.transform((5.0, 5.0))
    assert rgba2[rgba2.shape[0] - 1 - int(py2), int(px2), 2] > 50
    px3, py3 = ax2.transData.transform((-1.0, 5.0))
    assert tuple(rgba2[rgba2.shape[0] - 1 - int(py3), int(px3), :3]) == (0, 0, 0)
    assert rhi_artist.pick_gate(5.0, 5.0) == (45, 6)


def test_quadmesh_scanlines_match_pixel_centers():
    quadmesh.install()
    try:
        fig = Figure(figsize=(1, 1), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1))
        corners = np.array([[-15, 4], [88, 82], [90, 85], [-13, 7]], dtype=float)
        grid = corners[[0, 3, 1, 2]].reshape(2, 2, 2)
        ax.pcolormesh(grid[..., 0], grid[..., 1], np.array([[[1.0, 0.0, 0.0, 1.0]]]),
                      antialiased=False)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_axis_off()
        canvas.draw()

        y, x = np.mgrid[99.5:0:-1, 0.5:100:1]
        cross = []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            cross.append((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]))
        expected = np.all(np.asarray(cross) >= -1e-12, axis=0)
        rgba = np.asarray(canvas.buffer_rgba())
        actual = (rgba[..., 0] == 255) & (rgba[..., 1] == 0) & (rgba[..., 2] == 0)
        np.testing.assert_array_equal(actual, expected)
    finally:
        quadmesh.uninstall()

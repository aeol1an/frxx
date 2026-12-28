from typing import Union, Tuple

import numpy as np
import numpy.typing as npt
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
import matplotlib.patheffects as pe
import matplotlib.text as mtext

from ..utils.coordConvert import beamHeightWithRadarHeight
from .plotMoments import _text_scale

Number = Union[int, float]

cacheKey = None
cachedHt = None


def setRangeDopplerXlim(ax, limits):
    """Set the velocity bounds and append room for the inset colorbar."""
    left, right = limits
    padded = left, right + 0.125 * (right - left)
    if ax.get_xlim() != padded:
        ax.set_xlim(padded)


def plotRangeDoppler(
    data: npt.NDArray,
    title: str, units: str,
    rangesKM: npt.NDArray,
    velMS: npt.NDArray,
    az: Number, el: Number, radarHt: Number, lat: Number, lon: Number,
    width: Number = 2,
    aspectRatioWH: float = np.sqrt(2),
    cmap: Union[str, Colormap] = 'Carbone42',
    clims: Tuple[Number, Number, int] | None = None,
    backend: bool = True,
    dpi: Number = 300,
    useTopo: bool = True,
    ylim: Tuple[Number, Number] | None = None,
    xlim: Tuple[Number, Number] | None = None,
):
    import cmweather  # noqa: F401 - registers radar colormaps
    if clims is not None:
        vmin, vmax, ticknum = clims
        ticks = np.linspace(vmin, vmax, ticknum)
        oom = np.log10(np.abs(ticks).max())
        rounding = 0 if oom >= 1 else -(round(oom) - 1)
        ticks = np.round(ticks, rounding)
    else:
        vmin = None
        vmax = None
        ticks = None

    if width < 2:
        raise ValueError("Minimum width of 2 needed for component space.")

    height = width / aspectRatioWH
    lm = _text_scale(width, height)

    if backend:
        from matplotlib import pyplot as plt
        fig = plt.figure(figsize=(width, height), dpi=dpi)
    else:
        fig = Figure(figsize=(width, height), dpi=dpi)

    axFrac = 0.75
    start = (1 - axFrac) / 2
    ax = fig.add_axes((start, start, axFrac, start + axFrac))

    dv = float(velMS[1] - velMS[0]) if len(velMS) > 1 else 1.0
    dr = float(rangesKM[1] - rangesKM[0]) if len(rangesKM) > 1 else 1.0
    extent = (
        float(velMS[0]) - dv / 2,
        float(velMS[-1]) + dv / 2,
        float(rangesKM[0]) - dr / 2,
        float(rangesKM[-1]) + dr / 2,
    )
    plot = ax.imshow(
        data,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.axvline(x=0, color='grey', linestyle=':')
    xlabel = ax.set_xlabel('Doppler velocity (m/s)', size=4 * lm, labelpad=1)
    xlabel._frxxBaseFontSize = 4
    ylabel = ax.set_ylabel('Range (km)', size=4 * lm, labelpad=0)
    ylabel._frxxBaseFontSize = 4
    ax.tick_params(axis='both', labelsize=4 * lm, length=2, direction='in', pad=1)

    setRangeDopplerXlim(ax, ax.get_xlim() if xlim is None else xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax2 = ax.twinx()
    ax2.tick_params(axis='both', labelsize=4 * lm, length=2, direction='in', pad=1)
    y2label = ax2.set_ylabel('Beam Height ARL (km)', size=4 * lm, labelpad=1)
    y2label._frxxBaseFontSize = 4

    def _sync_height_axis(use_topo: bool):
        global cacheKey, cachedHt
        y0, y1 = ax.get_ylim()
        allTicks = np.array(ax.get_yticks(), dtype=np.float64)
        lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
        visible = allTicks[(allTicks >= lo - 1e-9) & (allTicks <= hi + 1e-9)]
        rTicks = visible if visible.size else allTicks
        if rTicks.size == 0:
            ax2.set_ylim((y0, y1))
            return

        if use_topo:
            localCacheKey = (
                tuple(np.round(rTicks, 4)),
                round(az, 2),
                round(el, 2),
                round(radarHt, 1),
                round(lat, 3),
                round(lon, 3),
            )
            if localCacheKey == cacheKey:
                htTicks = cachedHt
            else:
                htTicks = beamHeightWithRadarHeight(
                    rTicks, az, el, radarHt,
                    lat, lon, useTopo=True,
                ) / 1000
                cacheKey = localCacheKey
                cachedHt = htTicks
        else:
            htTicks = beamHeightWithRadarHeight(
                rTicks, az, el, radarHt,
                lat, lon, useTopo=False,
            ) / 1000

        htDatum = "AGL" if use_topo else "ARL"
        if np.mean(htTicks) < 0.1:
            ax2.set_yticks(rTicks, np.round(htTicks * 1000, decimals=2))
            y2label.set_text(f'Beam Height {htDatum} (m)')
        else:
            ax2.set_yticks(rTicks, np.round(htTicks, decimals=2))
            y2label.set_text(f'Beam Height {htDatum} (km)')
        ax2.set_ylim((y0, y1))

    _sync_height_axis(useTopo)

    textBorderWidth = 0.75 * lm

    cbarAx = ax.inset_axes(bounds=(0.875, 0.075, 0.1, 0.85), zorder=100)
    cb = fig.colorbar(
        plot,
        cax=cbarAx,
        ticks=ticks,
        extend="both",
        orientation='vertical',
    )
    cbarAx.tick_params(labelsize=4 * lm, direction='in', length=2, pad=0)
    labels = [l for l in cbarAx.get_yticklabels() if l.get_text()]
    for i, label in enumerate(labels):
        label.set_color('white')
        label.set_path_effects([
            pe.withStroke(linewidth=textBorderWidth, foreground='black'),
            pe.Normal(),
        ])
        label._frxxBaseFontSize = 4

        _, y = label.get_position()
        label.set_position((0.8, y))
        label.set_ha('right')

        if i == 0:
            label.set_va('bottom')
        elif i == len(labels) - 1:
            label.set_va('top')

    unitsText = cbarAx.text(
        0.5, 1.06, units, transform=cbarAx.transAxes,
        va='bottom', ha='center', fontsize=5 * lm, color='white',
    )
    unitsText._frxxBaseFontSize = 5
    unitsText.set_zorder(100)
    unitsText.set_path_effects([
        pe.withStroke(linewidth=textBorderWidth * 1.5, foreground='black'),
        pe.Normal(),
    ])

    fieldTxt = ax.text(
        0.02, 0.98, title, transform=ax.transAxes,
        ha='left', va="top", fontsize=8 * lm, color='white',
    )
    fieldTxt._frxxBaseFontSize = 8
    fieldTxt.set_path_effects([
        pe.withStroke(linewidth=textBorderWidth * 2, foreground='black'),
        pe.Normal(),
    ])
    fieldTxt.set_zorder(100)

    if useTopo:
        ax.callbacks.connect("ylim_changed", lambda changed: ax2.set_ylim(changed.get_ylim()))
    else:
        ax.callbacks.connect("ylim_changed", lambda _changed: _sync_height_axis(False))
    return fig, ax, plot, cb


def updateRangeDopplerAxesText(fig, ax, plot, cb, width, height):
    lm = _text_scale(width, height)
    for axes in fig.axes:
        axes.tick_params(axis='both', labelsize=4 * lm)
    for text in fig.findobj(mtext.Text):
        if not hasattr(text, '_frxxBaseFontSize'):
            continue
        text.set_fontsize(text._frxxBaseFontSize * lm)
    fig.canvas.draw_idle()

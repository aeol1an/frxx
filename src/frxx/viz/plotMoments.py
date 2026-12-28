from typing import Union, Tuple, cast
Number = Union[int, float]

import numpy as np
import numpy.typing as npt

from matplotlib.figure import Figure
from matplotlib.colors import Colormap
import matplotlib.patheffects as pe
import matplotlib.text as mtext

from frxx.utils.angleSplitter import trimSurveillance
from frxx.viz.polar import PolarSweepArtist, ppi_polar_coords


def _text_scale(width: Number, height: Number) -> float:
	"""Scale text linearly from 1.0 at 2 in (+0.25 per extra inch of the longer side)."""
	return 0.5 + 0.25 * max(width, height)


def plotPPI(
	data: npt.NDArray,
	title: str, units: str,
	rangesKM: npt.NDArray,
	azimuths: npt.NDArray,
	elevation: Number,
	width: Number = 2,
	aspectRatioWH: float = np.sqrt(2),
	dpi: int = 300,
	xlim: Tuple[Number, Number] | None = None,
	yCenter: Number | None = None,
	cmap: Union[str, Colormap] = 'Carbone42',
	clims: Tuple[Number, Number, int] | None = None,
	backend: bool = True,
):
	"""Plot a PPI using the C++ (r, theta) polar sector rasterizer."""
	import cmweather  # noqa: F401 - registers radar colormaps

	stop = trimSurveillance(np.asarray(azimuths, dtype=np.float32))
	data = data[:stop]
	azimuths = azimuths[:stop]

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
	ax = fig.add_axes((0, 0, 1, 1))

	r_centers, r_edges, theta_centers, theta_edges = ppi_polar_coords(
		rangesKM, azimuths, float(elevation),
	)
	plot = PolarSweepArtist(
		r_centers,
		r_edges,
		theta_centers,
		theta_edges,
		data,
		cmap=cmap,
		vmin=vmin,
		vmax=vmax,
		zorder=0,
	)
	plot.set_transform(ax.transData)
	plot.set_clip_box(ax.bbox)
	ax.add_artist(plot)

	if (xlim is None) != (yCenter is None):
		raise ValueError("xlim and yCenter should be set together.")
	if xlim is None:
		xmin, xmax, ymin, ymax = plot.data_extent()
		xlim = (xmin, xmax)
		yCenter = 0.5 * (ymin + ymax)
	yCenter = cast(Number, yCenter)
	dx = xlim[1] - xlim[0]
	dy = dx / aspectRatioWH
	ylim = (yCenter - 0.5 * dy, yCenter + 0.5 * dy)

	ax.set_xlim(xlim)
	ax.set_ylim(ylim)
	ax.axis('off')

	textBorderWidth = 0.75 * lm

	cbarAx = ax.inset_axes(bounds=(0.9, 0.075, 0.075, 0.85), zorder=100)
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
		va='bottom', ha='center', fontsize=5 * lm, color='white'
	)
	unitsText._frxxBaseFontSize = 5
	unitsText.set_path_effects([
		pe.withStroke(linewidth=textBorderWidth * 1.5, foreground='black'),
		pe.Normal(),
	])
	unitsText.set_zorder(100)

	fieldTxt = ax.text(
		0.02, 0.98, title, transform=ax.transAxes,
		ha='left', va="top", fontsize=8 * lm, color='white'
	)
	fieldTxt._frxxBaseFontSize = 8
	fieldTxt.set_path_effects([
		pe.withStroke(linewidth=textBorderWidth * 2, foreground='black'),
		pe.Normal(),
	])
	fieldTxt.set_zorder(100)

	ax.set_aspect('equal')

	return fig, ax, plot, cb


def updatePPIAxesText(fig, ax, plot, cb, width, height):
	lm = _text_scale(width, height)
	for text in fig.findobj(mtext.Text):
		if not hasattr(text, '_frxxBaseFontSize'):
			continue
		text.set_fontsize(text._frxxBaseFontSize * lm)
	fig.canvas.draw_idle()

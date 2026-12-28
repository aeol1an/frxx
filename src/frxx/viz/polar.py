"""General (r, theta) polar sector artist backed by the C++ polar rasterizer.

Coordinates use standard mathematical polar convention:
    x = r * cos(theta),  y = r * sin(theta)

- PPI: theta = pi/2 - radians(azimuth), r = ground_arc(ranges, elevation)
- RHI: theta = radians(elevation),      r = ranges
"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from . import _polar


_EFFECTIVE_EARTH_RADIUS_M = 6371000.0 * 4.0 / 3.0


def range_edges(ranges: np.ndarray) -> np.ndarray:
    """Compute non-negative radial gate edges from 1D gate centers."""
    r = np.asarray(ranges, dtype=np.float64)
    if r.size == 0:
        return np.empty(0, dtype=np.float64)
    if r.size == 1:
        val = max(float(r[0]), 0.0)
        return np.array([val, val], dtype=np.float64)
    edges = np.empty(r.size + 1, dtype=np.float64)
    edges[0] = r[0] - 0.5 * (r[1] - r[0])
    edges[1:-1] = 0.5 * (r[:-1] + r[1:])
    edges[-1] = r[-1] + 0.5 * (r[-1] - r[-2])
    return np.maximum(edges, 0.0)


def ground_arc_distances(ranges: np.ndarray, elevation_degrees: float) -> np.ndarray:
    """Project slant range distances onto the 4/3-earth ground arc (matching frxx)."""
    r = np.asarray(ranges, dtype=np.float64)
    elev = math.radians(float(elevation_degrees))
    sin_e = math.sin(elev)
    cos_e = math.cos(elev)
    R = _EFFECTIVE_EARTH_RADIUS_M
    beam_r = np.sqrt(r * r + R * R + 2.0 * r * R * sin_e)
    return R * np.arcsin(r * cos_e / beam_r)


def sector_edges_from_centers(angles_rad: np.ndarray, max_gap_rad: float | None = None) -> np.ndarray:
    """Compute (n_rays, 2) [theta0, theta1] sector edges in radians from ray centers."""
    a = np.asarray(angles_rad, dtype=np.float64)
    n = a.size
    out = np.empty((n, 2), dtype=np.float64)
    if n == 0:
        return out
    if n == 1:
        half = math.radians(0.5)
        out[0, 0] = a[0] - half
        out[0, 1] = a[0] + half
        return out

    diffs = np.remainder(np.diff(a) + math.pi, 2.0 * math.pi) - math.pi
    before = np.empty(n, dtype=np.float64)
    after = np.empty(n, dtype=np.float64)
    before[1:] = diffs
    before[0] = diffs[0]
    after[:-1] = diffs
    after[-1] = diffs[-1]

    if max_gap_rad is not None:
        nominal = float(np.median(np.abs(diffs))) if diffs.size else math.radians(1.0)
        nominal = min(nominal, max_gap_rad)
        large_before = np.abs(before) > max_gap_rad
        large_after = np.abs(after) > max_gap_rad
        before = np.where(large_before, np.copysign(nominal, before), before)
        after = np.where(large_after, np.copysign(nominal, after), after)

    out[:, 0] = a - 0.5 * before
    out[:, 1] = a + 0.5 * after
    return out


def ppi_polar_coords(
    ranges: np.ndarray,
    azimuths_deg: np.ndarray,
    elevation_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (r_centers, r_edges, theta_centers, theta_edges) in standard (r, theta) for a PPI."""
    r_centers = ground_arc_distances(ranges, elevation_deg)
    r_ed = ground_arc_distances(range_edges(ranges), elevation_deg)
    theta_centers = 0.5 * math.pi - np.radians(np.asarray(azimuths_deg, dtype=np.float64))
    theta_ed = sector_edges_from_centers(theta_centers, max_gap_rad=math.radians(4.0))
    return r_centers, r_ed, theta_centers, theta_ed


def rhi_polar_coords(
    ranges: np.ndarray,
    elevations_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (r_centers, r_edges, theta_centers, theta_edges) in standard (r, theta) for an RHI."""
    r_centers = np.asarray(ranges, dtype=np.float64)
    r_ed = range_edges(ranges)
    theta_centers = np.radians(np.asarray(elevations_deg, dtype=np.float64))
    theta_ed = sector_edges_from_centers(theta_centers, max_gap_rad=math.radians(4.0))
    return r_centers, r_ed, theta_centers, theta_ed


class PolarSweepArtist(ScalarMappable, Artist):
    """Matplotlib artist that rasterizes a 2D (theta, r) sweep directly into Agg."""

    def __init__(
        self,
        r_centers: np.ndarray,
        r_edges: np.ndarray,
        theta_centers: np.ndarray,
        theta_edges: np.ndarray,
        data: np.ndarray,
        *,
        cmap=None,
        norm=None,
        vmin=None,
        vmax=None,
        zorder: float = 0,
    ):
        Artist.__init__(self)
        if norm is None:
            norm = Normalize(vmin=vmin, vmax=vmax)
        ScalarMappable.__init__(self, norm=norm, cmap=cmap)
        self.r_centers = np.ascontiguousarray(r_centers, dtype=np.float64)
        self.r_edges = np.ascontiguousarray(r_edges, dtype=np.float64)
        self.theta_centers = np.ascontiguousarray(theta_centers, dtype=np.float64)
        self.theta_edges = np.ascontiguousarray(theta_edges, dtype=np.float64)
        self._rgba_cache: np.ndarray | None = None
        self._cache_key = None
        self.set_zorder(zorder)
        self.set_array(data)

    def set_array(self, A):
        super().set_array(A)
        self._rgba_cache = None
        self.stale = True

    def changed(self):
        self._rgba_cache = None
        super().changed()

    def data_extent(self) -> tuple[float, float, float, float]:
        """Return (xmin, xmax, ymin, ymax) from the outer radial boundary."""
        r_max = float(self.r_edges[-1]) if self.r_edges.size else 0.0
        cos_t = np.cos(self.theta_centers)
        sin_t = np.sin(self.theta_centers)
        xs = np.concatenate(([0.0], r_max * cos_t))
        ys = np.concatenate(([0.0], r_max * sin_t))
        return float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())

    def pick_gate(self, x: float, y: float) -> tuple[int, int] | None:
        """Return (i_theta, i_r) for data coordinates (x, y), or None if outside."""
        return _polar.pick_polar(float(x), float(y), self.theta_edges, self.r_edges)

    def gate_center_xy(self, i_theta: int, i_r: int) -> tuple[float, float]:
        """Return (x, y) center of a single gate without allocating a full 2D grid."""
        r = float(self.r_centers[i_r])
        theta = float(self.theta_centers[i_theta])
        return r * math.cos(theta), r * math.sin(theta)

    def gate_centers_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute full (xx, yy) gate centers on demand (e.g. for boundary polygon masking)."""
        cos_t = np.cos(self.theta_centers)[:, None]
        sin_t = np.sin(self.theta_centers)[:, None]
        r = self.r_centers[None, :]
        return r * cos_t, r * sin_t

    def _ensure_rgba(self) -> np.ndarray | None:
        data = self.get_array()
        if data is None or data.ndim != 2:
            return None
        cmap = self.get_cmap()
        alpha = self.get_alpha()
        key = (
            id(data),
            id(self.norm),
            id(cmap),
            self.get_clim(),
            alpha,
            tuple(cmap.get_bad()),
            tuple(cmap.get_under()),
            tuple(cmap.get_over()),
        )
        if self._rgba_cache is None or self._cache_key != key:
            self.autoscale_None()
            rgba = self.to_rgba(data, alpha=alpha, bytes=True)
            self._rgba_cache = np.ascontiguousarray(rgba, dtype=np.uint8)
            self._cache_key = key
        return self._rgba_cache

    def draw(self, renderer):
        if not self.get_visible():
            return
        if not isinstance(renderer, RendererAgg):
            return
        rgba = self._ensure_rgba()
        if rgba is None:
            return
        clip_box = self.get_clip_box()
        if clip_box is None:
            return
        transform = self.get_transform()
        if not transform.is_affine:
            return
        matrix = np.ascontiguousarray(transform.get_affine().get_matrix(), dtype=np.float64)
        clip = np.ascontiguousarray(clip_box.extents, dtype=np.float64)
        _polar.rasterize_polar(
            renderer.buffer_rgba(),
            self.theta_edges,
            self.r_edges,
            rgba,
            matrix,
            clip,
        )
        self.stale = False

"""Native coordinate transforms used by radar plots."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    def ppi_geometry(
        ranges: ArrayLike,
        azimuths: ArrayLike,
        elevation: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

    def _cartesian_to_geographic_aeqd(
        x: NDArray,
        y: NDArray,
        lon_0: float,
        lat_0: float,
        R: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
else:
    from ._radarGeometry import ppi_geometry
    from ._radarGeometry import cartesian_to_geographic_aeqd as _cartesian_to_geographic_aeqd


def cartesian_to_geographic_aeqd(
    x: ArrayLike,
    y: ArrayLike,
    lon_0: float,
    lat_0: float,
    R: float = 6370997.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Invert a spherical azimuthal equidistant projection to longitude and latitude in degrees."""
    x_array, y_array = np.broadcast_arrays(np.atleast_1d(x), np.atleast_1d(y))
    return _cartesian_to_geographic_aeqd(x_array, y_array, lon_0, lat_0, R)

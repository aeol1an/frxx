import numpy as np

from frxx.utils.radarGeometry import cartesian_to_geographic_aeqd, ppi_geometry


def test_ppi_geometry_uses_wrapped_edges_and_existing_range_scale():
    ranges = np.array([1.0, 4.0, 10.0], dtype=np.float32)
    azimuths = np.array([359.0, 0.0, 1.0], dtype=np.float32)
    elevation = 12.0
    xx, yy, corners = ppi_geometry(ranges, azimuths, elevation)

    def expected(ranges, azimuths):
        radius = 6371000.0 * 4.0 / 3.0
        tilt = np.deg2rad(elevation)
        ground = radius * np.arcsin(ranges * np.cos(tilt) / np.sqrt(
            ranges**2 + radius**2 + 2 * ranges * radius * np.sin(tilt)
        ))
        angle = np.deg2rad(azimuths)[:, None]
        return np.stack((np.sin(angle) * ground, np.cos(angle) * ground), axis=-1)

    np.testing.assert_allclose(np.stack((xx, yy), axis=-1), expected(
        ranges.astype(float), azimuths.astype(float),
    ))
    np.testing.assert_allclose(corners, expected(
        np.array([0.0, 2.5, 7.0, 13.0]), np.array([358.5, 359.5, 0.5, 1.5]),
    ))
    assert all(array.flags.c_contiguous for array in (xx, yy, corners))


def test_ppi_geometry_has_four_corners_for_one_gate():
    xx, yy, corners = ppi_geometry([1.0], [90.0], 0.0)
    assert xx.shape == yy.shape == (1, 1)
    assert corners.shape == (2, 2, 2)
    np.testing.assert_array_equal(corners[..., 0], np.full((2, 2), xx.item()))
    np.testing.assert_array_equal(corners[..., 1], np.full((2, 2), yy.item()))


def test_aeqd_origin_dateline_and_broadcasting():
    radius = 6_370_997.0
    step = radius * np.deg2rad(2.0)
    longitude, latitude = cartesian_to_geographic_aeqd([[0.0, step]], 0.0, 179.0, 0.0, radius)
    np.testing.assert_allclose(longitude, [[179.0, -179.0]])
    np.testing.assert_array_equal(latitude, [[0.0, 0.0]])

    longitude, latitude = cartesian_to_geographic_aeqd(0.0, [-step, 0.0, step], -97.0, 35.0, radius)
    np.testing.assert_allclose(longitude, [-97.0, -97.0, -97.0])
    np.testing.assert_allclose(latitude, [33.0, 35.0, 37.0])

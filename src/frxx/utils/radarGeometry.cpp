#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <vector>

#include <frxx/utils/radarGeometry.hpp>

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::tuple ppi_geometry_py(const Array& ranges, const Array& azimuths, double elevation) {
    if (ranges.ndim() != 1 || azimuths.ndim() != 1) {
        throw py::value_error("PPI ranges and azimuths must be one-dimensional.");
    }
    const auto gates = ranges.shape(0);
    const auto rays = azimuths.shape(0);
    py::array_t<double> xx({rays, gates});
    py::array_t<double> yy({rays, gates});
    py::array_t<double> corners({rays + 1, gates + 1, py::ssize_t{2}});

    const auto* range_data = ranges.data();
    const auto* azimuth_data = azimuths.data();
    auto* x_data = xx.mutable_data();
    auto* y_data = yy.mutable_data();
    auto* corner_data = corners.mutable_data();
    {
        py::gil_scoped_release release;
        frxx::utils::ppi_geometry(
            range_data, gates, azimuth_data, rays, elevation, x_data, y_data, corner_data);
    }
    return py::make_tuple(xx, yy, corners);
}

py::tuple cartesian_to_geographic_aeqd_py(
    const Array& x, const Array& y, double lon_0, double lat_0, double radius
) {
    if (x.ndim() != y.ndim() || !std::equal(x.shape(), x.shape() + x.ndim(), y.shape())) {
        throw py::value_error("Cartesian x and y must have matching shapes.");
    }
    const std::vector<py::ssize_t> shape(x.shape(), x.shape() + x.ndim());
    py::array_t<double> longitude(shape);
    py::array_t<double> latitude(shape);
    const auto count = x.size();
    const auto* x_data = x.data();
    const auto* y_data = y.data();
    auto* lon_data = longitude.mutable_data();
    auto* lat_data = latitude.mutable_data();
    {
        py::gil_scoped_release release;
        frxx::utils::cartesian_to_geographic_aeqd(
            x_data, y_data, count, lon_0, lat_0, radius, lon_data, lat_data);
    }
    return py::make_tuple(longitude, latitude);
}

}  // namespace

PYBIND11_MODULE(_radarGeometry, module) {
    module.def("ppi_geometry", &ppi_geometry_py,
        py::arg("ranges"), py::arg("azimuths"), py::arg("elevation"));
    module.def("cartesian_to_geographic_aeqd", &cartesian_to_geographic_aeqd_py,
        py::arg("x"), py::arg("y"), py::arg("lon_0"), py::arg("lat_0"), py::arg("R"));
}

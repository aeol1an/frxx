#pragma once

#include <frxx/utils/integer.hpp>

namespace frxx::utils {

/// Fill row-major center coordinates and interleaved x/y corners for a PPI.
/// The range vector uses the same scale as the existing PPI axes.
void ppi_geometry(
    const double* ranges, i64 gate_count,
    const double* azimuths, i64 ray_count,
    double elevation_degrees,
    double* xx, double* yy, double* corners
);

/// Invert a spherical azimuthal equidistant projection. All arrays have count elements.
void cartesian_to_geographic_aeqd(
    const double* x, const double* y, i64 count,
    double origin_lon, double origin_lat, double radius,
    double* longitude, double* latitude
);

}  // namespace frxx::utils

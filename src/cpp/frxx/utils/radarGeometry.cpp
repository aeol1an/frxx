#include <frxx/utils/radarGeometry.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <frxx/utils/workerPool.hpp>

namespace frxx::utils {
namespace {

constexpr double degrees_to_radians = 0.017453292519943295769;
constexpr double effective_earth_radius = 6371000.0 * 4.0 / 3.0;

std::vector<double> range_edges(const double* ranges, i64 count) {
    if (count == 1) {
        const double range = std::max(ranges[0], 0.0);
        return {range, range};
    }

    std::vector<double> edges(count + 1);
    edges.front() = ranges[0] - 0.5 * (ranges[1] - ranges[0]);
    for (i64 gate = 1; gate < count; ++gate) {
        edges[gate] = 0.5 * (ranges[gate - 1] + ranges[gate]);
    }
    edges.back() = ranges[count - 1] + 0.5 * (ranges[count - 1] - ranges[count - 2]);
    for (double& edge : edges) {
        edge = std::max(edge, 0.0);
    }
    return edges;
}

std::vector<double> azimuth_edges(const double* azimuths, i64 count) {
    if (count == 1) {
        return {azimuths[0], azimuths[0]};
    }

    std::vector<double> edges(count + 1);
    // Follow the shorter arc across north and retain the existing endpoint convention.
    double half_step = 0.5 * std::remainder(azimuths[1] - azimuths[0], 360.0);
    edges.front() = azimuths[0] - std::abs(half_step);
    for (i64 ray = 1; ray < count; ++ray) {
        half_step = 0.5 * std::remainder(azimuths[ray] - azimuths[ray - 1], 360.0);
        edges[ray] = azimuths[ray - 1] + half_step;
    }
    edges.back() = azimuths[count - 1] + std::abs(half_step);
    return edges;
}

}  // namespace

void ppi_geometry(
    const double* ranges, i64 gate_count,
    const double* azimuths, i64 ray_count,
    double elevation_degrees,
    double* xx, double* yy, double* corners
) {
    if (gate_count < 1 || ray_count < 1) {
        throw std::invalid_argument("PPI geometry requires at least one gate and one ray.");
    }

    auto edge_distances = range_edges(ranges, gate_count);
    const auto edge_angles = azimuth_edges(azimuths, ray_count);
    const double elevation = elevation_degrees * degrees_to_radians;
    const double sin_elevation = std::sin(elevation);
    const double cos_elevation = std::cos(elevation);
    const auto ground_arc = [=](double range) {
        const double beam_radius = std::sqrt(
            range * range + effective_earth_radius * effective_earth_radius
            + 2.0 * range * effective_earth_radius * sin_elevation);
        return effective_earth_radius * std::asin(range * cos_elevation / beam_radius);
    };

    // A PPI uses one elevation, so each ground distance is shared by all rays.
    std::vector<double> center_distances(gate_count);
    std::transform(ranges, ranges + gate_count, center_distances.begin(), ground_arc);
    std::transform(edge_distances.begin(), edge_distances.end(), edge_distances.begin(), ground_arc);

    WorkerPool pool(std::min(
        static_cast<std::size_t>(ray_count + 1), WorkerPool::recommended_thread_count()));
    pool.pfor(0, ray_count + 1, [&](i64 ray) {
        if (ray < ray_count) {
            const double angle = azimuths[ray] * degrees_to_radians;
            const double sin_angle = std::sin(angle);
            const double cos_angle = std::cos(angle);
            double* x_row = xx + ray * gate_count;
            double* y_row = yy + ray * gate_count;
            for (i64 gate = 0; gate < gate_count; ++gate) {
                x_row[gate] = center_distances[gate] * sin_angle;
                y_row[gate] = center_distances[gate] * cos_angle;
            }
        }

        const double angle = edge_angles[ray] * degrees_to_radians;
        const double sin_angle = std::sin(angle);
        const double cos_angle = std::cos(angle);
        double* corner_row = corners + 2 * ray * (gate_count + 1);
        for (i64 gate = 0; gate <= gate_count; ++gate) {
            corner_row[2 * gate] = edge_distances[gate] * sin_angle;
            corner_row[2 * gate + 1] = edge_distances[gate] * cos_angle;
        }
    });
}

void cartesian_to_geographic_aeqd(
    const double* x, const double* y, i64 count,
    double origin_lon, double origin_lat, double radius,
    double* longitude, double* latitude
) {
    const double origin_lon_rad = origin_lon * degrees_to_radians;
    const double origin_lat_rad = origin_lat * degrees_to_radians;
    const double sin_origin_lat = std::sin(origin_lat_rad);
    const double cos_origin_lat = std::cos(origin_lat_rad);

    for (i64 index = 0; index < count; ++index) {
        const double rho = std::hypot(x[index], y[index]);
        double lon = origin_lon;
        double lat = origin_lat;
        if (rho != 0.0) {
            const double c = rho / radius;
            const double sin_c = std::sin(c);
            const double cos_c = std::cos(c);
            const double sin_lat = cos_c * sin_origin_lat + (y[index] / rho) * sin_c * cos_origin_lat;
            lat = std::asin(std::clamp(sin_lat, -1.0, 1.0)) / degrees_to_radians;
            lon = (origin_lon_rad + std::atan2(
                x[index] * sin_c, rho * cos_origin_lat * cos_c - y[index] * sin_origin_lat * sin_c
            )) / degrees_to_radians;
        }
        if (lon > 180.0) {
            lon -= 360.0;
        } else if (lon < -180.0) {
            lon += 360.0;
        }
        longitude[index] = lon;
        latitude[index] = lat;
    }
}

}  // namespace frxx::utils

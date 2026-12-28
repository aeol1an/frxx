#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <complex>
#include <utility>

#include <frxx/pybind/eigen.hpp>
#include <frxx/proc/algs/res.hpp>
#include <frxx/utils/integer.hpp>

namespace py = pybind11;

namespace {

namespace native = frxx::proc::algs::res;
using frxx::utils::i64;

template <typename Scalar>
struct MatrixTypes;

template <>
struct MatrixTypes<std::complex<float>> {
    using Matrix = native::Complex64Matrix;
    using Result = native::Complex64SubsetResult;
};

template <>
struct MatrixTypes<std::complex<double>> {
    using Matrix = native::Complex128Matrix;
    using Result = native::Complex128SubsetResult;
};

template <typename Function>
decltype(auto) dispatch_complex(py::array array, const char* name, Function&& function) {
    return frxx::pybind::dispatch_array<
        std::complex<float>, std::complex<double>, 2>(
            array, name, " must have dtype complex64 or complex128",
            std::forward<Function>(function));
}

template <typename Function>
decltype(auto) translate_native_errors(Function&& function) {
    try {
        return std::forward<Function>(function)();
    } catch (const native::BoundsError& error) {
        throw py::index_error(error.what());
    } catch (const native::ArgumentError& error) {
        throw py::value_error(error.what());
    }
}

template <typename Scalar>
auto map_const_matrix(const py::array_t<Scalar>& array) {
    using Matrix = typename MatrixTypes<Scalar>::Matrix;
    return frxx::pybind::map_const_matrix_as<Matrix>(array);
}

template <typename Scalar>
auto map_mutable_matrix(py::array_t<Scalar>& array) {
    using Matrix = typename MatrixTypes<Scalar>::Matrix;
    return frxx::pybind::map_mutable_matrix_as<Matrix>(array);
}

auto map_const_int_matrix(const py::array_t<i64>& array) {
    return frxx::pybind::map_const_matrix_as<native::Int64Matrix>(array);
}

auto map_const_int_vector(const py::array_t<i64>& array) {
    return frxx::pybind::map_const_vector_as<native::Int64Vector>(array);
}

void range_subset_py(
    py::array iq,
    py::array result,
    i64 K,
    i64 Koffset,
    i64 range_count,
    i64 start_range,
    i64 first_pulse,
    i64 last_pulse
) {
    frxx::pybind::require_writable(result, "result");
    dispatch_complex(iq, "iq", [&](auto typed_iq, auto tag) {
        using Scalar = typename decltype(tag)::type;
        auto typed_result = frxx::pybind::require_array<Scalar, 2>(result, "result");
        auto input = map_const_matrix(typed_iq);
        auto output = map_mutable_matrix(typed_result);
        translate_native_errors([&] {
            py::gil_scoped_release release;
            native::range_subset(
                input, output, K, Koffset, range_count,
                start_range, first_pulse, last_pulse);
        });
    });
}

void azimuth_subset_py(
    py::array iq,
    py::array result,
    i64 range_count,
    i64 start_range,
    py::array first_pulses,
    py::array last_pulses
) {
    frxx::pybind::require_writable(result, "result");
    auto typed_first = frxx::pybind::require_array<i64, 1>(first_pulses, "fps");
    auto typed_last = frxx::pybind::require_array<i64, 1>(last_pulses, "lps");
    auto first = map_const_int_vector(typed_first);
    auto last = map_const_int_vector(typed_last);
    dispatch_complex(iq, "iq", [&](auto typed_iq, auto tag) {
        using Scalar = typename decltype(tag)::type;
        auto typed_result = frxx::pybind::require_array<Scalar, 2>(result, "result");
        auto input = map_const_matrix(typed_iq);
        auto output = map_mutable_matrix(typed_result);
        translate_native_errors([&] {
            py::gil_scoped_release release;
            native::azimuth_subset(
                input, output, range_count, start_range, first, last);
        });
    });
}

py::tuple subset_iq_py(
    py::object iq,
    i64 azimuth_index,
    i64 azimuth_count,
    bool azimuth_increasing,
    py::array pulse_boundaries,
    py::array ranges,
    i64 swath_pulses,
    i64 K,
    i64 Koffset,
    i64 average_strategy,
    bool shape_only
) {
    auto typed_boundaries = frxx::pybind::require_array<i64, 2>(
        pulse_boundaries, "pulseBoundaries");
    auto typed_ranges = frxx::pybind::require_array<i64, 1>(ranges, "iranges");
    auto boundaries = map_const_int_matrix(typed_boundaries);
    auto range_indices = map_const_int_vector(typed_ranges);

    if (shape_only) {
        auto shape = iq.attr("shape").cast<py::tuple>();
        if (shape.size() != 2) {
            throw py::value_error("iq must be a 2-D array");
        }
        if (range_indices.size() < 2) {
            throw py::value_error("iranges must contain a start and end index");
        }
        const i64 range_count = range_indices(1) + 1 - range_indices(0);
        if (range_count < 0) {
            throw py::value_error("negative dimensions are not allowed");
        }
        const i64 n_pulses = shape[1].cast<i64>();
        auto window = translate_native_errors([&] {
            return native::subset_pulse_window(
                n_pulses, azimuth_index, azimuth_count, azimuth_increasing,
                boundaries, swath_pulses, K, Koffset, average_strategy);
        });
        return py::make_tuple(
            range_count, window.pulse_count,
            window.first_pulse, window.stop_pulse,
            window.first_azimuth, window.last_azimuth);
    }

    auto iq_array = iq.cast<py::array>();
    return dispatch_complex(iq_array, "iq", [&](auto typed_iq, auto tag) {
        using Scalar = typename decltype(tag)::type;
        using Result = typename MatrixTypes<Scalar>::Result;
        auto input = map_const_matrix(typed_iq);
        Result result;
        translate_native_errors([&] {
            py::gil_scoped_release release;
            result = native::subset_iq(
                input, azimuth_index, azimuth_count, azimuth_increasing,
                boundaries, range_indices, swath_pulses, K, Koffset,
                average_strategy, false);
        });
        return py::make_tuple(
            py::cast(std::move(result.values)),
            result.range_count,
            result.pulse_count);
    });
}

native::MaskVector subset_mask_py(
    py::array mask,
    i64 azimuth_index,
    i64 azimuth_count,
    bool azimuth_increasing,
    py::array pulse_boundaries,
    py::array ranges,
    i64 swath_pulses,
    i64 K,
    i64 Koffset,
    i64 average_strategy
) {
    auto typed_mask = frxx::pybind::require_array<std::uint64_t, 2>(mask, "mask");
    auto boundaries = frxx::pybind::require_array<i64, 2>(pulse_boundaries, "pulseBoundaries");
    auto range_indices = frxx::pybind::require_array<i64, 1>(ranges, "iranges");
    auto input = frxx::pybind::map_const_matrix_as<native::MaskMatrix>(typed_mask);
    auto pulse_indices = map_const_int_matrix(boundaries);
    auto range = map_const_int_vector(range_indices);
    return translate_native_errors([&] {
        py::gil_scoped_release release;
        return native::subset_mask(
            input, azimuth_index, azimuth_count, azimuth_increasing,
            pulse_indices, range,
            swath_pulses, K, Koffset, average_strategy);
    });
}

}  // namespace

PYBIND11_MODULE(_res, module) {
    module.doc() = "Python bindings for the native Eigen IQ subsetting API.";
    module.def(
        "_rangeSubsetIQ", &range_subset_py,
        py::arg("iq"), py::arg("result"), py::arg("K"), py::arg("Koffset"),
        py::arg("NR"), py::arg("startRange"), py::arg("fp"), py::arg("lp"));
    module.def(
        "_azSubsetIQ", &azimuth_subset_py,
        py::arg("iq"), py::arg("result"), py::arg("NR"), py::arg("startRange"),
        py::arg("fps"), py::arg("lps"));
    module.def(
        "subsetIQcpp", &subset_iq_py,
        py::arg("iq"), py::arg("iaz"), py::arg("naz"), py::arg("azIncreasing"),
        py::arg("pulseBoundaries"), py::arg("iranges"), py::arg("swathPulses") = -1,
        py::arg("K") = 1, py::arg("KOffset") = 0, py::arg("avgStrat") = 1,
        py::arg("shapeOnly") = false);
    module.def("_subsetMask", &subset_mask_py);
}

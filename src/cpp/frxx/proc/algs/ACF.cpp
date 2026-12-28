#include <frxx/proc/algs/ACF.hpp>

#include <complex>
#include <stdexcept>

namespace frxx::proc::algs::acf {

namespace {

using frxx::utils::i64;

void require_shapes(
    frxx::eigen::ConstArray2DRef<std::complex<float>> X1,
    frxx::eigen::ConstArray2DRef<std::complex<float>> X2,
    frxx::eigen::Array1DRef<std::complex<double>> result
) {
    if (X1.rows() != X2.rows() || X1.cols() != X2.cols()) {
        throw std::invalid_argument("Two array shapes not equal.");
    }
    if (result.size() != X1.rows()) {
        throw std::invalid_argument(
            "result length must equal the number of input ranges");
    }
    if (X1.cols() == 0) {
        throw std::invalid_argument("IQ matrices must contain at least one time sample");
    }
}

}  // namespace

void compute_ray_m(
    frxx::eigen::ConstArray2DRef<std::complex<float>> X1,
    frxx::eigen::ConstArray2DRef<std::complex<float>> X2,
    frxx::eigen::Array1DRef<std::complex<double>> result,
    i64 lag
) {
    require_shapes(X1, X2, result);
    const Eigen::Index nt = X1.cols();
    const Eigen::Index abs_lag = static_cast<Eigen::Index>(lag < 0 ? -lag : lag);
    if (abs_lag >= nt) {
        result.setZero();
        return;
    }

    const Eigen::Index count = nt - abs_lag;
    const Eigen::Index start1 = lag > 0 ? abs_lag : 0;
    const Eigen::Index start2 = lag < 0 ? abs_lag : 0;
    const auto a = X1.middleCols(start1, count).cast<std::complex<double>>();
    const auto b = X2.middleCols(start2, count).cast<std::complex<double>>();
    result = (a * b.conjugate()).rowwise().sum() / static_cast<double>(count);
}

frxx::eigen::Array1D<std::complex<double>> compute_ray_m(
    frxx::eigen::ConstArray2DRef<std::complex<float>> X1,
    frxx::eigen::ConstArray2DRef<std::complex<float>> X2,
    i64 lag
) {
    frxx::eigen::Array1D<std::complex<double>> result(X1.rows());
    compute_ray_m(X1, X2, result, lag);
    return result;
}

}  // namespace frxx::proc::algs::acf

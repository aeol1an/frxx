// Standalone check:
// c++ -std=c++17 -O2 -Isrc/include tests/cpp/test_sdft.cpp \
//     src/cpp/frxx/utils/windows.cpp -o /tmp/frxx-test-sdft
#define EIGEN_RUNTIME_NO_MALLOC
#include <frxx/utils/sdft.hpp>
#include <frxx/utils/windows.hpp>
#include <pocketfft/pocketfft.hpp>

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>

using frxx::utils::i64;
using frxx::utils::sdft::SDFT;
enum class Window { Boxcar, Hann, Hamming, Blackman, BlackmanNuttall };
using Complex = std::complex<double>;
template <typename T> using Vector = frxx::eigen::Array1D<T>;
template <typename T> using Matrix = frxx::eigen::Array2D<T>;

void require(bool condition) {
    if (!condition) throw std::runtime_error("SDFT check failed");
}

Vector<double> window_samples(Window window, i64 m) {
    switch (window) {
        case Window::Boxcar: return frxx::utils::rectangular(m);
        case Window::Hann: return frxx::utils::hanning(m);
        case Window::Hamming: return frxx::utils::hamming(m);
        case Window::Blackman: return frxx::utils::blackman(m);
        case Window::BlackmanNuttall: return frxx::utils::blackman_nuttall(m);
    }
    throw std::runtime_error("bad test window");
}

Vector<double> window_coefficients(Window window) {
    switch (window) {
        case Window::Boxcar: return frxx::utils::rectangular_sdft_coefficients();
        case Window::Hann: return frxx::utils::hanning_sdft_coefficients();
        case Window::Hamming: return frxx::utils::hamming_sdft_coefficients();
        case Window::Blackman: return frxx::utils::blackman_sdft_coefficients();
        case Window::BlackmanNuttall: return frxx::utils::blackman_nuttall_sdft_coefficients();
    }
    throw std::runtime_error("bad test window");
}

Vector<Complex> apply_window(const Vector<Complex>& rectangular, const Vector<double>& c) {
    const i64 m = rectangular.size();
    Vector<Complex> result = Vector<Complex>::Zero(m);
    for (i64 k = 0; k < m; ++k) {
        for (i64 j = 0; j < c.size(); ++j) {
            i64 bin = (k - (j - c.size() / 2)) % m;
            if (bin < 0) bin += m;
            result(k) += c(j) * rectangular(bin);
        }
    }
    return result;
}

Vector<Complex> reference(const Vector<Complex>& block, const Vector<double>& w) {
    Vector<Complex> output = block * w;
    pocketfft::shape_t shape{static_cast<std::size_t>(block.size())};
    pocketfft::stride_t stride{sizeof(Complex)};
    pocketfft::c2c(shape, stride, stride, {0}, true,
        output.data(), output.data(), 1.0, 1);
    return output;
}

int main() {
    std::mt19937 random(7);
    std::normal_distribution<float> normal;
    double worst = 0;
    for (Window window : {Window::Boxcar, Window::Hann, Window::Hamming,
                          Window::Blackman, Window::BlackmanNuttall}) {
        for (i64 m : {1, 2, 3, 7, 16, 31, 64}) {
            Vector<std::complex<float>> initial(m);
            for (i64 j = 0; j < m; ++j) initial(j) = {normal(random), normal(random)};
            const auto original = initial;
            SDFT<> plan(initial);
            require(plan.size() == m);
            require((initial == original).all());
            Vector<Complex> block = initial.cast<Complex>();
            const auto w = window_samples(window, m);
            const auto c = window_coefficients(window);
            auto first = plan.spectrum();
            require((first - reference(block, Vector<double>::Ones(m))).abs().maxCoeff() < 1e-12);
            require((apply_window(first, c) - reference(block, w)).abs().maxCoeff() < 1e-12);
            // Returned spectra are independent of the plan's internal state.
            first.setZero();
            require((plan.spectrum() - reference(block, Vector<double>::Ones(m))).abs().maxCoeff() < 1e-12);
            // Exercise many phase wraps, complex noise, DC, Nyquist,
            // and positive/negative-frequency bin-centered tones.
            for (i64 t = 0; t < 100000; ++t) {
                std::complex<float> sample;
                if (t < 20000) sample = {normal(random), normal(random)};
                else if (t < 40000) sample = {1.0F, -0.5F};
                else if (t < 60000) sample = {t % 2 ? -1.0F : 1.0F, 0.0F};
                else sample = static_cast<std::complex<float>>(std::polar(
                    1.0, (t < 80000 ? 1 : -1) * 2 * std::acos(-1.0) * (t % m) / m));
                for (i64 j = 1; j < m; ++j) block(j - 1) = block(j);
                block(m - 1) = static_cast<Complex>(sample);
                const auto rectangular = plan.slide(sample);
                if (t < 2 * m || t % 257 == 0 || t == 99999) {
                    require((rectangular - reference(block, Vector<double>::Ones(m))).abs().maxCoeff() < 1e-10);
                    const auto actual = apply_window(rectangular, c);
                    auto expected = reference(block, w);
                    const double error = (actual - expected).abs().maxCoeff();
                    worst = std::max(worst, error);
                    require(error < 2e-9 * std::max(1.0, expected.abs().maxCoeff()));
                }
            }
        }
    }

    // The bootstrap streaming API must reuse its buffer and never allocate.
    for (i64 m : {1, 7, 16, 31, 652}) {
        Vector<std::complex<float>> initial(m);
        for (i64 j = 0; j < m; ++j) initial(j) = {normal(random), normal(random)};
        SDFT<> streaming(initial), copying(initial);
        const auto& view = streaming.spectrum_view();
        const auto* buffer = view.data();
        for (int i = 0; i < 1000; ++i) {
            const std::complex<float> sample{normal(random), normal(random)};
            const auto expected = copying.slide(sample);
            Eigen::internal::set_is_malloc_allowed(false);
            streaming.advance(sample);
            const auto& current = streaming.spectrum_view();
            Eigen::internal::set_is_malloc_allowed(true);
            require(current.data() == buffer && view.data() == buffer);
            require((current == expected).all());
        }
    }

    // FFT initialization must accept strided input and own a copy of its samples.
    Matrix<std::complex<float>> storage(20, 2);
    for (i64 i = 0; i < storage.rows(); ++i) storage(i, 0) = {normal(random), normal(random)};
    auto samples = storage.col(0).head(7);
    Vector<std::complex<float>> contiguous = samples;
    SDFT<> strided(samples), sequential(contiguous);
    require((strided.spectrum() - sequential.spectrum()).abs().maxCoeff() == 0);
    storage.setZero();
    for (i64 i = 0; i < 20; ++i) {
        const std::complex<float> sample{normal(random), normal(random)};
        require((strided.slide(sample) - sequential.slide(sample)).abs().maxCoeff() == 0);
    }
    Vector<Complex> initial_double = Vector<Complex>::Zero(7);
    SDFT<double, double> double_plan(initial_double);
    initial_double(6) = {1, 2};
    require((double_plan.slide(Complex(1, 2)) - reference(
        initial_double, Vector<double>::Ones(7))).abs().maxCoeff() < 1e-12);
    Vector<std::complex<float>> empty(0);
    bool threw = false;
    try { SDFT<> invalid(empty); }
    catch (const std::invalid_argument&) { threw = true; }
    require(threw);
    std::cout << "SDFT checks passed; worst absolute FFT error: " << worst << '\n';
}

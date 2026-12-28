#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace py = pybind11;

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 2.0 * kPi;

class BandWorkerPool {
public:
	explicit BandWorkerPool(std::size_t thread_count) {
		workers_.reserve(thread_count);
		for (std::size_t i = 0; i < thread_count; ++i) {
			workers_.emplace_back([this] { run(); });
		}
	}

	~BandWorkerPool() {
		{
			std::lock_guard<std::mutex> lock(mutex_);
			stopping_ = true;
		}
		cv_.notify_all();
		for (auto& worker : workers_) {
			worker.join();
		}
	}

	BandWorkerPool(const BandWorkerPool&) = delete;
	BandWorkerPool& operator=(const BandWorkerPool&) = delete;

	std::size_t size() const noexcept { return workers_.size(); }

	template <class Fn>
	void parallel_for(std::size_t count, Fn&& fn) {
		if (count == 0) {
			return;
		}
		const std::size_t job_count = std::min(count, workers_.size());
		if (job_count <= 1) {
			for (std::size_t i = 0; i < count; ++i) {
				fn(i);
			}
			return;
		}
		struct Batch {
			std::mutex mutex;
			std::condition_variable done;
			std::size_t remaining;
		};
		auto batch = std::make_shared<Batch>();
		batch->remaining = job_count;

		for (std::size_t job = 0; job < job_count; ++job) {
			const std::size_t begin = count * job / job_count;
			const std::size_t end = count * (job + 1) / job_count;
			enqueue([begin, end, batch, &fn] {
				for (std::size_t i = begin; i < end; ++i) {
					fn(i);
				}
				{
					std::lock_guard<std::mutex> lock(batch->mutex);
					--batch->remaining;
				}
				batch->done.notify_one();
			});
		}
		std::unique_lock<std::mutex> lock(batch->mutex);
		batch->done.wait(lock, [&batch] { return batch->remaining == 0; });
	}

private:
	void enqueue(std::function<void()> task) {
		{
			std::lock_guard<std::mutex> lock(mutex_);
			tasks_.push(std::move(task));
		}
		cv_.notify_one();
	}

	void run() {
		while (true) {
			std::function<void()> task;
			{
				std::unique_lock<std::mutex> lock(mutex_);
				cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
				if (stopping_ && tasks_.empty()) {
					return;
				}
				task = std::move(tasks_.front());
				tasks_.pop();
			}
			task();
		}
	}

	std::vector<std::thread> workers_;
	std::queue<std::function<void()>> tasks_;
	std::mutex mutex_;
	std::condition_variable cv_;
	bool stopping_ = false;
};

BandWorkerPool& polar_worker_pool() {
	static BandWorkerPool pool(std::max(1u, std::thread::hardware_concurrency()));
	return pool;
}

struct RaySector {
	std::size_t ray_index;
	double cos_mid;
	double sin_mid;
	double slope0;  // cos/sin for row-major, sin/cos for col-major
	double slope1;
	bool row_major;  // true if |sin_mid| >= |cos_mid|
};

inline double wrap_angle_diff(double a, double b) {
	// Signed (b - a) in (-pi, pi]
	double d = std::remainder(b - a, kTwoPi);
	if (d <= -kPi) {
		d += kTwoPi;
	}
	return d;
}

// Narrow integer span [i0, i1] so that 0 <= floor(g0 + dg * i) < n_gates.
inline void clip_uniform_gate_span(double g0, double dg, int n_gates, int& i0, int& i1) {
	if (i0 > i1) {
		return;
	}
	if (dg != 0.0) {
		double a = -g0 / dg;
		double b = (static_cast<double>(n_gates) - g0) / dg;
		if (a > b) {
			std::swap(a, b);
		}
		if (a > static_cast<double>(i0)) {
			i0 = (a > static_cast<double>(i1)) ? (i1 + 1) : static_cast<int>(std::floor(a));
		}
		if (b < static_cast<double>(i1)) {
			i1 = (b < static_cast<double>(i0)) ? (i0 - 1) : static_cast<int>(std::ceil(b));
		}
	}
	auto valid = [&](int idx) {
		const double g = g0 + dg * static_cast<double>(idx);
		return g >= 0.0 && g < static_cast<double>(n_gates);
	};
	while (i0 <= i1 && !valid(i0)) {
		++i0;
	}
	while (i1 >= i0 && !valid(i1)) {
		--i1;
	}
}

inline void write_pixel_if_opaque(std::uint8_t* dst_pixel, const std::uint8_t* src_pixel) {
	const std::uint8_t alpha = src_pixel[3];
	if (alpha == 0) {
		return;
	}
	if (alpha == 255) {
		std::memcpy(dst_pixel, src_pixel, 4);
		return;
	}
	const int a = static_cast<int>(alpha);
	const int inv = 255 - a;
	dst_pixel[0] = static_cast<std::uint8_t>((static_cast<int>(src_pixel[0]) * a + static_cast<int>(dst_pixel[0]) * inv + 127) / 255);
	dst_pixel[1] = static_cast<std::uint8_t>((static_cast<int>(src_pixel[1]) * a + static_cast<int>(dst_pixel[1]) * inv + 127) / 255);
	dst_pixel[2] = static_cast<std::uint8_t>((static_cast<int>(src_pixel[2]) * a + static_cast<int>(dst_pixel[2]) * inv + 127) / 255);
	dst_pixel[3] = static_cast<std::uint8_t>(a + (static_cast<int>(dst_pixel[3]) * inv + 127) / 255);
}

// Rasterize a single span along a pixel row or column for non-uniform r_edges.
inline void fill_span_general(
	int i0,
	int i1,
	double r_at_zero,
	double dr_di,
	const double* r_edges,
	int n_gates,
	const std::uint8_t* ray_colors,
	std::uint8_t* dst_start,
	py::ssize_t dst_step
) {
	if (i0 > i1) {
		return;
	}
	const double r_min = r_edges[0];
	const double r_max = r_edges[n_gates];
	double r_start = r_at_zero + dr_di * static_cast<double>(i0);
	int gate = static_cast<int>(
		std::upper_bound(r_edges, r_edges + n_gates + 1, r_start) - r_edges) - 1;

	std::uint8_t* dst = dst_start;
	for (int i = i0; i <= i1; ++i, dst += dst_step) {
		const double r = r_at_zero + dr_di * static_cast<double>(i);
		if (r < r_min || r >= r_max) {
			continue;
		}
		while (gate < n_gates - 1 && r >= r_edges[gate + 1]) {
			++gate;
		}
		while (gate > 0 && r < r_edges[gate]) {
			--gate;
		}
		if (gate >= 0 && gate < n_gates) {
			write_pixel_if_opaque(dst, ray_colors + static_cast<std::size_t>(gate) * 4);
		}
	}
}

void rasterize_polar(
	py::buffer renderer_buffer,
	py::array_t<double, py::array::c_style | py::array::forcecast> theta_edges_arr,
	py::array_t<double, py::array::c_style | py::array::forcecast> r_edges_arr,
	py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> colors_arr,
	py::array_t<double, py::array::c_style | py::array::forcecast> affine_arr,
	py::array_t<double, py::array::c_style | py::array::forcecast> clip_arr
) {
	py::buffer_info buf = renderer_buffer.request(true);
	if (buf.ndim != 3 || buf.shape[2] != 4 || buf.itemsize != 1) {
		throw std::invalid_argument("renderer_buffer must be an (H, W, 4) uint8 buffer");
	}
	if (theta_edges_arr.ndim() != 2 || theta_edges_arr.shape(1) != 2) {
		throw std::invalid_argument("theta_edges must have shape (n_rays, 2)");
	}
	if (r_edges_arr.ndim() != 1 || r_edges_arr.shape(0) < 2) {
		throw std::invalid_argument("r_edges must be a 1D array with at least 2 elements");
	}
	const std::size_t n_rays = static_cast<std::size_t>(theta_edges_arr.shape(0));
	const int n_gates = static_cast<int>(r_edges_arr.shape(0) - 1);
	if (colors_arr.ndim() != 3 ||
		static_cast<std::size_t>(colors_arr.shape(0)) != n_rays ||
		static_cast<int>(colors_arr.shape(1)) != n_gates ||
		colors_arr.shape(2) != 4) {
		throw std::invalid_argument("colors must have shape (n_rays, n_gates, 4)");
	}
	if (affine_arr.ndim() != 2 || affine_arr.shape(0) != 3 || affine_arr.shape(1) != 3) {
		throw std::invalid_argument("affine must be a 3x3 matrix");
	}
	if (clip_arr.size() != 4) {
		throw std::invalid_argument("clip must have 4 elements [x0, y0, x1, y1]");
	}
	if (n_rays == 0 || n_gates == 0) {
		return;
	}

	const double* m = affine_arr.data();
	const double sx = m[0];
	const double tx = m[2];
	const double sy = m[4];
	const double ty = m[5];
	if (std::abs(m[1]) > 1e-12 || std::abs(m[3]) > 1e-12 ||
		!std::isfinite(sx) || !std::isfinite(sy) || sx == 0.0 || sy == 0.0) {
		throw std::invalid_argument("affine transform must be an axis-aligned scale and translation");
	}

	const int img_h = static_cast<int>(buf.shape[0]);
	const int img_w = static_cast<int>(buf.shape[1]);
	const double* clip = clip_arr.data();
	const int clip_x0 = std::max(0, static_cast<int>(std::floor(clip[0])));
	const int clip_y0 = std::max(0, static_cast<int>(std::floor(clip[1])));
	const int clip_x1 = std::min(img_w, static_cast<int>(std::ceil(clip[2])));
	const int clip_y1 = std::min(img_h, static_cast<int>(std::ceil(clip[3])));
	if (clip_x0 >= clip_x1 || clip_y0 >= clip_y1) {
		return;
	}

	const double* theta_edges = theta_edges_arr.data();
	const double* r_edges = r_edges_arr.data();
	const std::uint8_t* colors = colors_arr.data();
	auto* pixels = static_cast<std::uint8_t*>(buf.ptr);
	const py::ssize_t row_stride = buf.strides[0];
	const py::ssize_t px_stride = buf.strides[1];

	const double r_min = r_edges[0];
	const double r_max = r_edges[n_gates];
	if (!std::isfinite(r_min) || !std::isfinite(r_max) || r_max <= r_min) {
		return;
	}

	// Detect uniform gate spacing for O(1) direct indexing in the inner loop.
	bool uniform_r = true;
	const double dr = (r_max - r_min) / static_cast<double>(n_gates);
	const double inv_dr = 1.0 / dr;
	const double tol = 1e-5 * dr;
	for (int g = 0; g < n_gates; ++g) {
		if (std::abs((r_edges[g + 1] - r_edges[g]) - dr) > tol) {
			uniform_r = false;
			break;
		}
	}

	// Precompute ray sector descriptors in O(n_rays).
	std::vector<RaySector> sectors;
	sectors.reserve(n_rays);
	for (std::size_t k = 0; k < n_rays; ++k) {
		const double t0 = theta_edges[k * 2];
		const double t1 = theta_edges[k * 2 + 1];
		if (!std::isfinite(t0) || !std::isfinite(t1)) {
			continue;
		}
		const double dt = wrap_angle_diff(t0, t1);
		if (std::abs(dt) < 1e-12) {
			continue;
		}
		const double t_mid = t0 + 0.5 * dt;
		const double cm = std::cos(t_mid);
		const double sm = std::sin(t_mid);
		const double c0 = std::cos(t0);
		const double s0 = std::sin(t0);
		const double c1 = std::cos(t1);
		const double s1 = std::sin(t1);
		const bool row_major = std::abs(sm) >= std::abs(cm);
		if (row_major) {
			if (std::abs(s0) < 1e-9 || std::abs(s1) < 1e-9) {
				continue;
			}
			sectors.push_back(RaySector{k, cm, sm, c0 / s0, c1 / s1, true});
		} else {
			if (std::abs(c0) < 1e-9 || std::abs(c1) < 1e-9) {
				continue;
			}
			sectors.push_back(RaySector{k, cm, sm, s0 / c0, s1 / c1, false});
		}
	}

	const double inv_sx = 1.0 / sx;
	const double inv_sy = 1.0 / sy;
	const double r_max_sq = r_max * r_max;
	const double px_origin_x = tx;
	const double py_origin_y = ty;

	const int raster_height = clip_y1 - clip_y0;
	const std::size_t band_count = std::min<std::size_t>(
		static_cast<std::size_t>(std::max(1, raster_height / 32)),
		polar_worker_pool().size());

	{
		py::gil_scoped_release release;
		polar_worker_pool().parallel_for(band_count, [&](std::size_t band) {
			const int band_y0 = clip_y0 + raster_height * static_cast<int>(band) / static_cast<int>(band_count);
			const int band_y1 = clip_y0 + raster_height * static_cast<int>(band + 1) / static_cast<int>(band_count);
			if (band_y0 >= band_y1) {
				return;
			}

			for (const RaySector& sec : sectors) {
				const std::uint8_t* ray_colors = colors + sec.ray_index * static_cast<std::size_t>(n_gates) * 4;

				if (sec.row_major) {
					const double y_far_px = sy * (sec.sin_mid > 0.0 ? r_max : -r_max) + ty;
					const int iy_lo = std::max(band_y0, static_cast<int>(std::floor(std::min(py_origin_y, y_far_px))));
					const int iy_hi = std::min(band_y1, static_cast<int>(std::ceil(std::max(py_origin_y, y_far_px))) + 1);
					if (iy_lo >= iy_hi) {
						continue;
					}

					const double dr_di = sec.cos_mid * inv_sx;
					const double dg_di = dr_di * inv_dr;
					for (int iy = iy_lo; iy < iy_hi; ++iy) {
						const double y = (static_cast<double>(iy) + 0.5 - ty) * inv_sy;
						if (y * sec.sin_mid <= 0.0 || y * y > r_max_sq) {
							continue;
						}
						double x_lo = y * sec.slope0;
						double x_hi = y * sec.slope1;
						if (x_lo > x_hi) {
							std::swap(x_lo, x_hi);
						}
						double px0 = sx * x_lo + tx;
						double px1 = sx * x_hi + tx;
						if (px0 > px1) {
							std::swap(px0, px1);
						}
						if (px1 < static_cast<double>(clip_x0) || px0 >= static_cast<double>(clip_x1)) {
							continue;
						}
						int ix0 = std::max(clip_x0, static_cast<int>(std::floor(px0)));
						int ix1 = std::min(clip_x1 - 1, static_cast<int>(std::floor(px1)));
						if (ix0 > ix1) {
							continue;
						}

						const double r_at_zero = (0.5 - tx) * inv_sx * sec.cos_mid + y * sec.sin_mid;
						auto* row = pixels + static_cast<py::ssize_t>(img_h - 1 - iy) * row_stride;

						if (uniform_r) {
							const double g0 = (r_at_zero - r_min) * inv_dr;
							clip_uniform_gate_span(g0, dg_di, n_gates, ix0, ix1);
							for (int ix = ix0; ix <= ix1; ++ix) {
								const int gate = static_cast<int>(g0 + dg_di * static_cast<double>(ix));
								write_pixel_if_opaque(
									row + static_cast<py::ssize_t>(ix) * px_stride,
									ray_colors + static_cast<std::size_t>(gate) * 4);
							}
						} else {
							fill_span_general(
								ix0, ix1, r_at_zero, dr_di, r_edges, n_gates, ray_colors,
								row + static_cast<py::ssize_t>(ix0) * px_stride, px_stride);
						}
					}
				} else {
					const double x_far_px = sx * (sec.cos_mid > 0.0 ? r_max : -r_max) + tx;
					const int ix_lo = std::max(clip_x0, static_cast<int>(std::floor(std::min(px_origin_x, x_far_px))));
					const int ix_hi = std::min(clip_x1, static_cast<int>(std::ceil(std::max(px_origin_x, x_far_px))) + 1);
					if (ix_lo >= ix_hi) {
						continue;
					}

					const double dr_dj = sec.sin_mid * inv_sy;
					const double dg_dj = dr_dj * inv_dr;
					for (int ix = ix_lo; ix < ix_hi; ++ix) {
						const double x = (static_cast<double>(ix) + 0.5 - tx) * inv_sx;
						if (x * sec.cos_mid <= 0.0 || x * x > r_max_sq) {
							continue;
						}
						double y_lo = x * sec.slope0;
						double y_hi = x * sec.slope1;
						if (y_lo > y_hi) {
							std::swap(y_lo, y_hi);
						}
						double py0 = sy * y_lo + ty;
						double py1 = sy * y_hi + ty;
						if (py0 > py1) {
							std::swap(py0, py1);
						}
						if (py1 < static_cast<double>(band_y0) || py0 >= static_cast<double>(band_y1)) {
							continue;
						}
						int iy0 = std::max(band_y0, static_cast<int>(std::floor(py0)));
						int iy1 = std::min(band_y1 - 1, static_cast<int>(std::floor(py1)));
						if (iy0 > iy1) {
							continue;
						}

						const double r_at_zero = x * sec.cos_mid + (0.5 - ty) * inv_sy * sec.sin_mid;
						if (uniform_r) {
							const double g0 = (r_at_zero - r_min) * inv_dr;
							clip_uniform_gate_span(g0, dg_dj, n_gates, iy0, iy1);
							for (int iy = iy0; iy <= iy1; ++iy) {
								const int gate = static_cast<int>(g0 + dg_dj * static_cast<double>(iy));
								auto* dst = pixels + static_cast<py::ssize_t>(img_h - 1 - iy) * row_stride
									+ static_cast<py::ssize_t>(ix) * px_stride;
								write_pixel_if_opaque(dst, ray_colors + static_cast<std::size_t>(gate) * 4);
							}
						} else {
							auto* dst0 = pixels + static_cast<py::ssize_t>(img_h - 1 - iy0) * row_stride
								+ static_cast<py::ssize_t>(ix) * px_stride;
							fill_span_general(
								iy0, iy1, r_at_zero, dr_dj, r_edges, n_gates, ray_colors,
								dst0, -row_stride);
						}
					}
				}
			}
		});
	}
}

py::object pick_polar(
	double x,
	double y,
	py::array_t<double, py::array::c_style | py::array::forcecast> theta_edges_arr,
	py::array_t<double, py::array::c_style | py::array::forcecast> r_edges_arr
) {
	if (theta_edges_arr.ndim() != 2 || theta_edges_arr.shape(1) != 2 || r_edges_arr.ndim() != 1 || r_edges_arr.shape(0) < 2) {
		return py::none();
	}
	const std::size_t n_rays = static_cast<std::size_t>(theta_edges_arr.shape(0));
	const int n_gates = static_cast<int>(r_edges_arr.shape(0) - 1);
	const double* r_edges = r_edges_arr.data();
	const double r = std::hypot(x, y);
	if (r < r_edges[0] || r > r_edges[n_gates]) {
		return py::none();
	}
	int gate = static_cast<int>(
		std::upper_bound(r_edges, r_edges + n_gates + 1, r) - r_edges) - 1;
	gate = std::clamp(gate, 0, n_gates - 1);

	const double theta = std::atan2(y, x);
	const double* theta_edges = theta_edges_arr.data();
	// Last painted ray wins on overlaps.
	for (std::size_t k = n_rays; k-- > 0;) {
		const double t0 = theta_edges[k * 2];
		const double t1 = theta_edges[k * 2 + 1];
		const double width = wrap_angle_diff(t0, t1);
		const double offset = wrap_angle_diff(t0, theta);
		if (width >= 0.0 ? (offset >= 0.0 && offset <= width) : (offset <= 0.0 && offset >= width)) {
			return py::make_tuple(static_cast<py::ssize_t>(k), gate);
		}
	}
	return py::none();
}

}  // namespace

PYBIND11_MODULE(_polar, module) {
	module.doc() = "General (r, theta) polar sector rasterizer for PPI and RHI sweeps.";
	module.def("rasterize_polar", &rasterize_polar,
		py::arg("renderer_buffer"),
		py::arg("theta_edges"),
		py::arg("r_edges"),
		py::arg("colors"),
		py::arg("affine"),
		py::arg("clip"));
	module.def("pick_polar", &pick_polar,
		py::arg("x"),
		py::arg("y"),
		py::arg("theta_edges"),
		py::arg("r_edges"));
}

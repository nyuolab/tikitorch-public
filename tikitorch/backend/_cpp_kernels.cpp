// TikiTorch native C++17 CPU kernels for route-sufficient tropical autodiff.
//
// Zero external dependencies (standard C++17 + <thread> only), ABI-independent
// across PyTorch 2.x and Python 3.9-3.12 via flat C symbols loaded with ctypes.
//
// Invariants matched bit-for-bit against the PyTorch reference:
//   * Exact first-index tie rule (strictly better value replaces winner).
//   * IEEE NaN propagation (first NaN candidate wins and propagates NaN).
//   * Zero 3-D/4-D temporary candidate buffers: tiles remain in registers.
//   * Lock-free multi-threaded backward (parallelized over rows for grad_x,
//     over output features for grad_w, and over (b, c) for morph_conv1d).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

inline int effective_threads(int64_t work_items, int num_threads, int64_t min_per_thread) {
    if (num_threads <= 1 || work_items < 2 * min_per_thread) {
        return 1;
    }
    int max_by_work = static_cast<int>(work_items / min_per_thread);
    return std::max(1, std::min(num_threads, max_by_work));
}

template <typename Fn>
void parallel_range(int64_t n, int num_threads, int64_t min_grain, Fn&& fn) {
    int nt = effective_threads(n, num_threads, min_grain);
    if (nt == 1) {
        fn(int64_t{0}, n);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    int64_t chunk = (n + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int64_t lo = t * chunk;
        int64_t hi = std::min(n, lo + chunk);
        if (lo < hi) {
            workers.emplace_back([&, lo, hi]() { fn(lo, hi); });
        }
    }
    fn(int64_t{0}, std::min(n, chunk));
    for (auto& w : workers) {
        w.join();
    }
}

// Route dtype codes shared with tikitorch/backend/cpp_backend.py:
//   0 = uint8, 1 = int16, 2 = int32, 3 = int64
inline void store_route(void* dst, int dtype_code, int64_t offset, int64_t val) {
    switch (dtype_code) {
        case 0:
            static_cast<uint8_t*>(dst)[offset] = static_cast<uint8_t>(val);
            break;
        case 1:
            static_cast<int16_t*>(dst)[offset] = static_cast<int16_t>(val);
            break;
        case 2:
            static_cast<int32_t*>(dst)[offset] = static_cast<int32_t>(val);
            break;
        default:
            static_cast<int64_t*>(dst)[offset] = val;
            break;
    }
}

inline int64_t load_route(const void* src, int dtype_code, int64_t offset) {
    switch (dtype_code) {
        case 0:
            return static_cast<int64_t>(static_cast<const uint8_t*>(src)[offset]);
        case 1:
            return static_cast<int64_t>(static_cast<const int16_t*>(src)[offset]);
        case 2:
            return static_cast<int64_t>(static_cast<const int32_t*>(src)[offset]);
        default:
            return static_cast<const int64_t*>(src)[offset];
    }
}

// Stateless 10-round Philox-4x32 bijection (Salmon et al., SC 2011).
// Matches tikitorch.autodiff.route_mode.philox4x32_10 bit-for-bit.
inline void philox4x32_10(
    uint64_t seed,
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3,
    uint32_t out[4]
) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
        uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        if (r < 9) {
            k0 += W0;
            k1 += W1;
        }
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

template <typename T>
inline T u32_to_centered_gumbel(uint32_t r) {
    // 23-bit dyadic midpoint u = ((r >> 9) + 0.5) * 2^-23 in [2^-24, 1 - 2^-24],
    // exact in IEEE binary32 and binary64 (never 0 or 1).
    constexpr T inv_2p23 = static_cast<T>(1.0 / 8388608.0);
    constexpr T euler_mascheroni = static_cast<T>(0.5772156649015329);
    T u = (static_cast<T>(r >> 9) + static_cast<T>(0.5)) * inv_2p23;
    return -std::log(-std::log(u)) - euler_mascheroni;
}

template <typename T>
inline void eval_linear_row_col_gumbel(
    const T* xr,
    const T* wo,
    int64_t r,
    int64_t o,
    int64_t in_f,
    int largest,
    T signed_tau,
    uint64_t seed,
    T& out_best,
    int64_t& out_idx
) {
    uint32_t rnd[4];
    philox4x32_10(seed, static_cast<uint32_t>(r), static_cast<uint32_t>(o), 0u, 0u, rnd);
    T best = xr[0] + wo[0] + signed_tau * u32_to_centered_gumbel<T>(rnd[0]);
    int64_t best_idx = 0;
    if (!std::isnan(best)) {
        bool done = false;
        for (int lane = 1; lane < 4 && lane < in_f; ++lane) {
            T v = xr[lane] + wo[lane] + signed_tau * u32_to_centered_gumbel<T>(rnd[lane]);
            if (std::isnan(v)) {
                best = v;
                best_idx = lane;
                done = true;
                break;
            }
            if (largest ? (v > best) : (v < best)) {
                best = v;
                best_idx = lane;
            }
        }
        const int64_t n_quads = (in_f + 3) >> 2;
        for (int64_t q = 1; !done && q < n_quads; ++q) {
            philox4x32_10(
                seed,
                static_cast<uint32_t>(r),
                static_cast<uint32_t>(o),
                static_cast<uint32_t>(q),
                0u,
                rnd
            );
            int64_t base_i = q << 2;
            int max_lane = static_cast<int>(std::min<int64_t>(4, in_f - base_i));
            for (int lane = 0; lane < max_lane; ++lane) {
                int64_t i = base_i + lane;
                T v = xr[i] + wo[i] + signed_tau * u32_to_centered_gumbel<T>(rnd[lane]);
                if (std::isnan(v)) {
                    best = v;
                    best_idx = i;
                    done = true;
                    break;
                }
                if (largest ? (v > best) : (v < best)) {
                    best = v;
                    best_idx = i;
                }
            }
        }
    }
    out_best = best;
    out_idx = best_idx;
}

template <typename T>
void tropical_linear_fwd_impl(
    const T* x,
    const T* w,
    T* out,
    void* route,
    int route_dtype,
    int64_t rows,
    int64_t out_f,
    int64_t in_f,
    int largest,
    int num_threads,
    double gumbel_tau,
    uint64_t gumbel_seed,
    int gumbel_hard_value
) {
    if (rows == 0 || out_f == 0 || in_f == 0) {
        return;
    }
    const int64_t total_ops = rows * out_f;
    const int64_t min_rows = std::max<int64_t>(1, 32768 / std::max<int64_t>(1, out_f * in_f));
    if (gumbel_tau > 0.0) {
        const T signed_tau = largest ? static_cast<T>(gumbel_tau) : -static_cast<T>(gumbel_tau);
        if (rows >= 2 * min_rows) {
            parallel_range(rows, num_threads, min_rows, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    const T* xr = x + r * in_f;
                    T* out_r = out + r * out_f;
                    const int64_t base_r = r * out_f;
                    for (int64_t o = 0; o < out_f; ++o) {
                        const T* wo = w + o * in_f;
                        T best;
                        int64_t best_idx;
                        eval_linear_row_col_gumbel<T>(
                            xr, wo, r, o, in_f, largest, signed_tau, gumbel_seed, best, best_idx
                        );
                        out_r[o] = (gumbel_hard_value && !std::isnan(best)) ? (xr[best_idx] + wo[best_idx]) : best;
                        store_route(route, route_dtype, base_r + o, best_idx);
                    }
                }
            });
        } else {
            const int64_t min_pairs = std::max<int64_t>(1, 32768 / std::max<int64_t>(1, in_f));
            parallel_range(total_ops, num_threads, min_pairs, [&](int64_t p0, int64_t p1) {
                for (int64_t p = p0; p < p1; ++p) {
                    int64_t r = p / out_f;
                    int64_t o = p % out_f;
                    const T* xr = x + r * in_f;
                    const T* wo = w + o * in_f;
                    T best;
                    int64_t best_idx;
                    eval_linear_row_col_gumbel<T>(
                        xr, wo, r, o, in_f, largest, signed_tau, gumbel_seed, best, best_idx
                    );
                    out[p] = (gumbel_hard_value && !std::isnan(best)) ? (xr[best_idx] + wo[best_idx]) : best;
                    store_route(route, route_dtype, p, best_idx);
                }
            });
        }
        return;
    }
    if (rows >= 2 * min_rows) {
        parallel_range(rows, num_threads, min_rows, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const T* xr = x + r * in_f;
                T* out_r = out + r * out_f;
                const int64_t base_r = r * out_f;
                for (int64_t o = 0; o < out_f; ++o) {
                    const T* wo = w + o * in_f;
                    T best = xr[0] + wo[0];
                    int64_t best_idx = 0;
                    if (!std::isnan(best)) {
                        if (largest) {
                            for (int64_t i = 1; i < in_f; ++i) {
                                T v = xr[i] + wo[i];
                                if (std::isnan(v)) {
                                    best = v;
                                    best_idx = i;
                                    break;
                                }
                                if (v > best) {
                                    best = v;
                                    best_idx = i;
                                }
                            }
                        } else {
                            for (int64_t i = 1; i < in_f; ++i) {
                                T v = xr[i] + wo[i];
                                if (std::isnan(v)) {
                                    best = v;
                                    best_idx = i;
                                    break;
                                }
                                if (v < best) {
                                    best = v;
                                    best_idx = i;
                                }
                            }
                        }
                    }
                    out_r[o] = best;
                    store_route(route, route_dtype, base_r + o, best_idx);
                }
            }
        });
    } else {
        // Few rows (e.g. batch=1) -> parallelize across (r, o) flattened.
        const int64_t min_pairs = std::max<int64_t>(1, 32768 / std::max<int64_t>(1, in_f));
        parallel_range(total_ops, num_threads, min_pairs, [&](int64_t p0, int64_t p1) {
            for (int64_t p = p0; p < p1; ++p) {
                int64_t r = p / out_f;
                int64_t o = p % out_f;
                const T* xr = x + r * in_f;
                const T* wo = w + o * in_f;
                T best = xr[0] + wo[0];
                int64_t best_idx = 0;
                if (!std::isnan(best)) {
                    if (largest) {
                        for (int64_t i = 1; i < in_f; ++i) {
                            T v = xr[i] + wo[i];
                            if (std::isnan(v)) {
                                best = v;
                                best_idx = i;
                                break;
                            }
                            if (v > best) {
                                best = v;
                                best_idx = i;
                            }
                        }
                    } else {
                        for (int64_t i = 1; i < in_f; ++i) {
                            T v = xr[i] + wo[i];
                            if (std::isnan(v)) {
                                best = v;
                                best_idx = i;
                                break;
                            }
                            if (v < best) {
                                best = v;
                                best_idx = i;
                            }
                        }
                    }
                }
                out[p] = best;
                store_route(route, route_dtype, p, best_idx);
            }
        });
    }
}

template <typename T>
void tropical_linear_bwd_impl(
    const T* grad_out,
    const void* route,
    int route_dtype,
    T* grad_x,
    T* grad_w,
    int64_t rows,
    int64_t out_f,
    int64_t in_f,
    int need_x,
    int need_w,
    int num_threads
) {
    if (rows == 0 || out_f == 0 || in_f == 0) {
        return;
    }
    if (need_x && grad_x != nullptr) {
        const int64_t min_rows = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, out_f));
        parallel_range(rows, num_threads, min_rows, [&](int64_t r0, int64_t r1) {
            std::memset(grad_x + r0 * in_f, 0, static_cast<size_t>((r1 - r0) * in_f) * sizeof(T));
            for (int64_t r = r0; r < r1; ++r) {
                const T* gr = grad_out + r * out_f;
                T* gxr = grad_x + r * in_f;
                const int64_t base_r = r * out_f;
                for (int64_t o = 0; o < out_f; ++o) {
                    int64_t idx = load_route(route, route_dtype, base_r + o);
                    gxr[idx] += gr[o];
                }
            }
        });
    }
    if (need_w && grad_w != nullptr) {
        const int64_t min_outs = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, rows));
        parallel_range(out_f, num_threads, min_outs, [&](int64_t o0, int64_t o1) {
            std::memset(grad_w + o0 * in_f, 0, static_cast<size_t>((o1 - o0) * in_f) * sizeof(T));
            for (int64_t o = o0; o < o1; ++o) {
                T* gwo = grad_w + o * in_f;
                for (int64_t r = 0; r < rows; ++r) {
                    int64_t pos = r * out_f + o;
                    int64_t idx = load_route(route, route_dtype, pos);
                    gwo[idx] += grad_out[pos];
                }
            }
        });
    }
}

template <typename T>
void morph_conv1d_fwd_impl(
    const T* x,
    const T* w,
    const T* bias,
    T* out,
    void* route,
    int route_dtype,
    int64_t B,
    int64_t C,
    int64_t L,
    int64_t K,
    int64_t dilation,
    int largest,
    int num_threads,
    double gumbel_tau,
    uint64_t gumbel_seed,
    int gumbel_hard_value
) {
    if (B == 0 || C == 0 || L == 0 || K == 0) {
        return;
    }
    const int64_t BC = B * C;
    const int64_t min_bc = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, L * K));
    if (gumbel_tau > 0.0) {
        const T signed_tau = largest ? static_cast<T>(gumbel_tau) : -static_cast<T>(gumbel_tau);
        const int64_t n_quads = (K + 3) >> 2;
        parallel_range(BC, num_threads, min_bc, [&](int64_t bc0, int64_t bc1) {
            uint32_t rnd[4];
            for (int64_t bc = bc0; bc < bc1; ++bc) {
                const int64_t c = bc % C;
                const T* xbc = x + bc * L;
                const T* wc = w + c * K;
                const T bval = (bias != nullptr) ? bias[c] : T{0};
                T* obc = out + bc * L;
                const int64_t base_r = bc * L;
                for (int64_t t = 0; t < L; ++t) {
                    philox4x32_10(
                        gumbel_seed,
                        static_cast<uint32_t>(bc),
                        static_cast<uint32_t>(t),
                        0u,
                        1u,
                        rnd
                    );
                    T best = xbc[t] + wc[0] + signed_tau * u32_to_centered_gumbel<T>(rnd[0]);
                    int64_t best_j = 0;
                    if (!std::isnan(best)) {
                        bool done = false;
                        for (int lane = 1; lane < 4 && lane < K; ++lane) {
                            int64_t src_t = t - lane * dilation;
                            T xv = (src_t >= 0) ? xbc[src_t] : T{0};
                            T v = xv + wc[lane] + signed_tau * u32_to_centered_gumbel<T>(rnd[lane]);
                            if (std::isnan(v)) {
                                best = v;
                                best_j = lane;
                                done = true;
                                break;
                            }
                            if (largest ? (v > best) : (v < best)) {
                                best = v;
                                best_j = lane;
                            }
                        }
                        for (int64_t q = 1; !done && q < n_quads; ++q) {
                            philox4x32_10(
                                gumbel_seed,
                                static_cast<uint32_t>(bc),
                                static_cast<uint32_t>(t),
                                static_cast<uint32_t>(q),
                                1u,
                                rnd
                            );
                            int64_t base_j = q << 2;
                            int max_lane = static_cast<int>(std::min<int64_t>(4, K - base_j));
                            for (int lane = 0; lane < max_lane; ++lane) {
                                int64_t j = base_j + lane;
                                int64_t src_t = t - j * dilation;
                                T xv = (src_t >= 0) ? xbc[src_t] : T{0};
                                T v = xv + wc[j] + signed_tau * u32_to_centered_gumbel<T>(rnd[lane]);
                                if (std::isnan(v)) {
                                    best = v;
                                    best_j = j;
                                    done = true;
                                    break;
                                }
                                if (largest ? (v > best) : (v < best)) {
                                    best = v;
                                    best_j = j;
                                }
                            }
                        }
                    }
                    if (gumbel_hard_value && !std::isnan(best)) {
                        int64_t src_t = t - best_j * dilation;
                        T xv = (src_t >= 0) ? xbc[src_t] : T{0};
                        obc[t] = xv + wc[best_j] + bval;
                    } else {
                        obc[t] = best + bval;
                    }
                    store_route(route, route_dtype, base_r + t, best_j);
                }
            }
        });
        return;
    }
    parallel_range(BC, num_threads, min_bc, [&](int64_t bc0, int64_t bc1) {
        for (int64_t bc = bc0; bc < bc1; ++bc) {
            const int64_t c = bc % C;
            const T* xbc = x + bc * L;
            const T* wc = w + c * K;
            const T bval = (bias != nullptr) ? bias[c] : T{0};
            T* obc = out + bc * L;
            const int64_t base_r = bc * L;
            for (int64_t t = 0; t < L; ++t) {
                // Slot j reads x[t - j * dilation] (or 0 if t - j * dilation < 0).
                T x0 = xbc[t];
                T best = x0 + wc[0];
                int64_t best_j = 0;
                if (!std::isnan(best)) {
                    if (largest) {
                        for (int64_t j = 1; j < K; ++j) {
                            int64_t src_t = t - j * dilation;
                            T xv = (src_t >= 0) ? xbc[src_t] : T{0};
                            T v = xv + wc[j];
                            if (std::isnan(v)) {
                                best = v;
                                best_j = j;
                                break;
                            }
                            if (v > best) {
                                best = v;
                                best_j = j;
                            }
                        }
                    } else {
                        for (int64_t j = 1; j < K; ++j) {
                            int64_t src_t = t - j * dilation;
                            T xv = (src_t >= 0) ? xbc[src_t] : T{0};
                            T v = xv + wc[j];
                            if (std::isnan(v)) {
                                best = v;
                                best_j = j;
                                break;
                            }
                            if (v < best) {
                                best = v;
                                best_j = j;
                            }
                        }
                    }
                }
                obc[t] = best + bval;
                store_route(route, route_dtype, base_r + t, best_j);
            }
        }
    });
}

template <typename T>
void morph_conv1d_bwd_impl(
    const T* grad_out,
    const void* route,
    int route_dtype,
    T* grad_x,
    T* grad_w,
    int64_t B,
    int64_t C,
    int64_t L,
    int64_t K,
    int64_t dilation,
    int need_x,
    int need_w,
    int num_threads
) {
    if (B == 0 || C == 0 || L == 0 || K == 0) {
        return;
    }
    if (need_x && grad_x != nullptr) {
        const int64_t BC = B * C;
        const int64_t min_bc = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, L));
        parallel_range(BC, num_threads, min_bc, [&](int64_t bc0, int64_t bc1) {
            std::memset(grad_x + bc0 * L, 0, static_cast<size_t>((bc1 - bc0) * L) * sizeof(T));
            for (int64_t bc = bc0; bc < bc1; ++bc) {
                const T* gbc = grad_out + bc * L;
                T* gxbc = grad_x + bc * L;
                const int64_t base_r = bc * L;
                for (int64_t t = 0; t < L; ++t) {
                    int64_t j = load_route(route, route_dtype, base_r + t);
                    int64_t src_t = t - j * dilation;
                    if (src_t >= 0) {
                        gxbc[src_t] += gbc[t];
                    }
                }
            }
        });
    }
    if (need_w && grad_w != nullptr) {
        const int64_t min_c = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, B * L));
        parallel_range(C, num_threads, min_c, [&](int64_t c0, int64_t c1) {
            std::memset(grad_w + c0 * K, 0, static_cast<size_t>((c1 - c0) * K) * sizeof(T));
            for (int64_t c = c0; c < c1; ++c) {
                T* gwc = grad_w + c * K;
                for (int64_t b = 0; b < B; ++b) {
                    const int64_t bc = b * C + c;
                    const T* gbc = grad_out + bc * L;
                    const int64_t base_r = bc * L;
                    for (int64_t t = 0; t < L; ++t) {
                        int64_t j = load_route(route, route_dtype, base_r + t);
                        gwc[j] += gbc[t];
                    }
                }
            }
        });
    }
}

}  // namespace

extern "C" {

void tt_tropical_linear_fwd_f32(
    const float* x, const float* w, float* out, void* route, int route_dtype,
    int64_t rows, int64_t out_f, int64_t in_f, int largest, int num_threads,
    double gumbel_tau, uint64_t gumbel_seed, int gumbel_hard_value
) {
    tropical_linear_fwd_impl<float>(
        x, w, out, route, route_dtype, rows, out_f, in_f, largest, num_threads, gumbel_tau, gumbel_seed, gumbel_hard_value
    );
}

void tt_tropical_linear_fwd_f64(
    const double* x, const double* w, double* out, void* route, int route_dtype,
    int64_t rows, int64_t out_f, int64_t in_f, int largest, int num_threads,
    double gumbel_tau, uint64_t gumbel_seed, int gumbel_hard_value
) {
    tropical_linear_fwd_impl<double>(
        x, w, out, route, route_dtype, rows, out_f, in_f, largest, num_threads, gumbel_tau, gumbel_seed, gumbel_hard_value
    );
}

void tt_tropical_linear_bwd_f32(
    const float* grad_out, const void* route, int route_dtype,
    float* grad_x, float* grad_w,
    int64_t rows, int64_t out_f, int64_t in_f, int need_x, int need_w, int num_threads
) {
    tropical_linear_bwd_impl<float>(grad_out, route, route_dtype, grad_x, grad_w, rows, out_f, in_f, need_x, need_w, num_threads);
}

void tt_tropical_linear_bwd_f64(
    const double* grad_out, const void* route, int route_dtype,
    double* grad_x, double* grad_w,
    int64_t rows, int64_t out_f, int64_t in_f, int need_x, int need_w, int num_threads
) {
    tropical_linear_bwd_impl<double>(grad_out, route, route_dtype, grad_x, grad_w, rows, out_f, in_f, need_x, need_w, num_threads);
}

void tt_morph_conv1d_fwd_f32(
    const float* x, const float* w, const float* bias, float* out, void* route, int route_dtype,
    int64_t B, int64_t C, int64_t L, int64_t K, int64_t dilation, int largest, int num_threads,
    double gumbel_tau, uint64_t gumbel_seed, int gumbel_hard_value
) {
    morph_conv1d_fwd_impl<float>(
        x, w, bias, out, route, route_dtype, B, C, L, K, dilation, largest, num_threads, gumbel_tau, gumbel_seed, gumbel_hard_value
    );
}

void tt_morph_conv1d_fwd_f64(
    const double* x, const double* w, const double* bias, double* out, void* route, int route_dtype,
    int64_t B, int64_t C, int64_t L, int64_t K, int64_t dilation, int largest, int num_threads,
    double gumbel_tau, uint64_t gumbel_seed, int gumbel_hard_value
) {
    morph_conv1d_fwd_impl<double>(
        x, w, bias, out, route, route_dtype, B, C, L, K, dilation, largest, num_threads, gumbel_tau, gumbel_seed, gumbel_hard_value
    );
}

void tt_morph_conv1d_bwd_f32(
    const float* grad_out, const void* route, int route_dtype,
    float* grad_x, float* grad_w,
    int64_t B, int64_t C, int64_t L, int64_t K, int64_t dilation,
    int need_x, int need_w, int num_threads
) {
    morph_conv1d_bwd_impl<float>(grad_out, route, route_dtype, grad_x, grad_w, B, C, L, K, dilation, need_x, need_w, num_threads);
}

void tt_morph_conv1d_bwd_f64(
    const double* grad_out, const void* route, int route_dtype,
    double* grad_x, double* grad_w,
    int64_t B, int64_t C, int64_t L, int64_t K, int64_t dilation,
    int need_x, int need_w, int num_threads
) {
    morph_conv1d_bwd_impl<double>(grad_out, route, route_dtype, grad_x, grad_w, B, C, L, K, dilation, need_x, need_w, num_threads);
}

// LSB-first bit-packing matching tikitorch.autodiff.device_tape.pack_tensor exactly.
void tt_pack_routes_u8(
    const int64_t* src,
    uint8_t* dst,
    int64_t count,
    int width
) {
    if (count == 0 || width == 0) {
        return;
    }
    const int64_t nbytes = (count * width + 7) / 8;
    std::memset(dst, 0, static_cast<size_t>(nbytes));
    const uint64_t mask = (width == 64) ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
    uint64_t acc = 0;
    int bits = 0;
    int64_t out_pos = 0;
    for (int64_t i = 0; i < count; ++i) {
        uint64_t v = static_cast<uint64_t>(src[i]) & mask;
        if (bits + width <= 64) {
            acc |= (v << bits);
            bits += width;
            while (bits >= 8) {
                dst[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
                acc >>= 8;
                bits -= 8;
            }
        } else {
            // Split across 64-bit accumulator boundary (only possible for width > 56).
            int low = 64 - bits;
            acc |= (v << bits);
            for (int b = 0; b < 8; ++b) {
                dst[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
                acc >>= 8;
            }
            acc = v >> low;
            bits = width - low;
            while (bits >= 8) {
                dst[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
                acc >>= 8;
                bits -= 8;
            }
        }
    }
    if (bits > 0) {
        dst[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
    }
}

// LSB-first bit-unpacking matching tikitorch.autodiff.device_tape.unpack_tensor exactly.
void tt_unpack_routes_u8(
    const uint8_t* src,
    int64_t* dst,
    int64_t count,
    int width
) {
    if (count == 0) {
        return;
    }
    if (width == 0) {
        std::memset(dst, 0, static_cast<size_t>(count) * sizeof(int64_t));
        return;
    }
    const int64_t nbytes = (count * width + 7) / 8;
    const uint64_t mask = (width == 64) ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
    uint64_t acc = 0;
    int bits = 0;
    int64_t in_pos = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (width <= 56) {
            while (bits < width && in_pos < nbytes) {
                acc |= (static_cast<uint64_t>(src[in_pos++]) << bits);
                bits += 8;
            }
            dst[i] = static_cast<int64_t>(acc & mask);
            acc >>= width;
            bits -= width;
        } else {
            uint64_t val = 0;
            int out_shift = 0;
            int rem = width;
            while (rem > 0) {
                if (bits == 0) {
                    acc = static_cast<uint64_t>(src[in_pos++]);
                    bits = 8;
                }
                int take = std::min(rem, bits);
                uint64_t chunk_mask = (take == 64) ? ~uint64_t{0} : ((uint64_t{1} << take) - 1);
                val |= (acc & chunk_mask) << out_shift;
                acc >>= take;
                bits -= take;
                out_shift += take;
                rem -= take;
            }
            dst[i] = static_cast<int64_t>(val);
        }
    }
}

}  // extern "C"

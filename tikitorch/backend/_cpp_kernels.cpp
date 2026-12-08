// TikiTorch native C++17 CPU kernels for route-sufficient tropical autodiff.
//
// Zero external dependencies (standard C++17 + <thread> only), ABI-independent
// across PyTorch 2.x and Python 3.9-3.12 via flat C symbols loaded with ctypes.
//
// Invariants matched bit-for-bit against the PyTorch reference:
//   * Exact first-index tie rule (strictly better value replaces winner).
//   * IEEE NaN propagation (first NaN candidate wins and propagates NaN).
//   * Native FP32, FP64, BF16, and FP16 execution with exact IEEE rounding.
//   * Direct LSB-first bit-packed route decoding in backward (zero int64 unpack temp).
//   * Zero 3-D/4-D temporary candidate buffers: tiles remain in registers,
//     including SRAM/register-tiled FlashTropicalAttention (O(B*H*T*D) routes).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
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

// ---------------------------------------------------------------------------
// Portable IEEE-754 BF16 and FP16 conversions (round-to-nearest-even)
// ---------------------------------------------------------------------------

struct BF16 {
    uint16_t bits;
};

struct FP16 {
    uint16_t bits;
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = 0;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            ++e;
            mant &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
        if (mant != 0) {
            u |= 0x00400000u;
        }
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    if (abs_u >= 0x477FF000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x33000000u) {
        return sign;
    }
    if (abs_u < 0x38800000u) {
        int shift = 113 - static_cast<int>(abs_u >> 23);
        uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
        int rshift = 13 + shift;
        uint32_t half_way = 1u << (rshift - 1);
        uint32_t rem = mant & ((1u << rshift) - 1u);
        uint32_t res = mant >> rshift;
        if (rem > half_way || (rem == half_way && (res & 1u))) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t exp16 = (abs_u >> 23) - 112u;
    uint32_t mant32 = abs_u & 0x007FFFFFu;
    uint32_t lsb = (mant32 >> 13) & 1u;
    uint32_t rounded = mant32 + 0x00000FFFu + lsb;
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++exp16;
    }
    return static_cast<uint16_t>(sign | (exp16 << 10) | (rounded >> 13));
}

template <typename StorageT>
struct ScalarIO;

template <>
struct ScalarIO<float> {
    using storage_t = float;
    using compute_t = float;
    static inline float load(float v) { return v; }
    static inline float store(float v) { return v; }
    static inline float round_storage(float v) { return v; }
};

template <>
struct ScalarIO<double> {
    using storage_t = double;
    using compute_t = double;
    static inline double load(double v) { return v; }
    static inline double store(double v) { return v; }
    static inline double round_storage(double v) { return v; }
};

template <>
struct ScalarIO<BF16> {
    using storage_t = BF16;
    using compute_t = float;
    static inline float load(BF16 v) { return bf16_to_f32(v.bits); }
    static inline BF16 store(float v) { return BF16{f32_to_bf16(v)}; }
    static inline float round_storage(float v) { return bf16_to_f32(f32_to_bf16(v)); }
};

template <>
struct ScalarIO<FP16> {
    using storage_t = FP16;
    using compute_t = float;
    static inline float load(FP16 v) { return fp16_to_f32(v.bits); }
    static inline FP16 store(float v) { return FP16{f32_to_fp16(v)}; }
    static inline float round_storage(float v) { return fp16_to_f32(f32_to_fp16(v)); }
};

// ---------------------------------------------------------------------------
// Route dtype & direct bit-packed access helpers
// Route dtype codes shared with tikitorch/backend/cpp_backend.py:
//   0 = uint8, 1 = int16, 2 = int32, 3 = int64, 4 = LSB-first packed uint8
// ---------------------------------------------------------------------------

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

inline int64_t load_packed_bits(const uint8_t* bytes, int64_t nbytes, int64_t offset, int width) {
    if (width <= 0) {
        return 0;
    }
    const int64_t start_bit = offset * width;
    const int64_t byte_idx = start_bit >> 3;
    const int shift = static_cast<int>(start_bit & 7);
    uint64_t acc = 0;
    const int n_read = (shift + width + 7) >> 3;
    for (int b = 0; b < n_read && (byte_idx + b) < nbytes; ++b) {
        acc |= static_cast<uint64_t>(bytes[byte_idx + b]) << (b * 8);
    }
    const uint64_t mask = (width >= 64) ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
    return static_cast<int64_t>((acc >> shift) & mask);
}

inline int64_t load_route_ex(
    const void* src,
    int dtype_code,
    int64_t offset,
    int bit_width = 0,
    int64_t packed_nbytes = 0
) {
    switch (dtype_code) {
        case 0:
            return static_cast<int64_t>(static_cast<const uint8_t*>(src)[offset]);
        case 1:
            return static_cast<int64_t>(static_cast<const int16_t*>(src)[offset]);
        case 2:
            return static_cast<int64_t>(static_cast<const int32_t*>(src)[offset]);
        case 4:
            return load_packed_bits(static_cast<const uint8_t*>(src), packed_nbytes, offset, bit_width);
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
    constexpr T inv_2p23 = static_cast<T>(1.0 / 8388608.0);
    constexpr T euler_mascheroni = static_cast<T>(0.5772156649015329);
    T u = (static_cast<T>(r >> 9) + static_cast<T>(0.5)) * inv_2p23;
    return -std::log(-std::log(u)) - euler_mascheroni;
}

// ---------------------------------------------------------------------------
// Tropical Linear / Dilation Forward & Backward
// ---------------------------------------------------------------------------

template <typename StorageT>
inline void eval_linear_row_col_gumbel(
    const StorageT* xr,
    const StorageT* wo,
    int64_t r,
    int64_t o,
    int64_t in_f,
    int largest,
    typename ScalarIO<StorageT>::compute_t signed_tau,
    uint64_t seed,
    typename ScalarIO<StorageT>::compute_t& out_best,
    int64_t& out_idx
) {
    using IO = ScalarIO<StorageT>;
    using T = typename IO::compute_t;
    uint32_t rnd[4];
    philox4x32_10(seed, static_cast<uint32_t>(r), static_cast<uint32_t>(o), 0u, 0u, rnd);
    T raw0 = IO::round_storage(IO::load(xr[0]) + IO::load(wo[0]));
    T noise0 = IO::round_storage(u32_to_centered_gumbel<T>(rnd[0]));
    T best = IO::round_storage(raw0 + IO::round_storage(signed_tau * noise0));
    int64_t best_idx = 0;
    if (!std::isnan(best)) {
        bool done = false;
        for (int lane = 1; lane < 4 && lane < in_f; ++lane) {
            T raw_v = IO::round_storage(IO::load(xr[lane]) + IO::load(wo[lane]));
            T noise_v = IO::round_storage(u32_to_centered_gumbel<T>(rnd[lane]));
            T v = IO::round_storage(raw_v + IO::round_storage(signed_tau * noise_v));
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
                T raw_v = IO::round_storage(IO::load(xr[i]) + IO::load(wo[i]));
                T noise_v = IO::round_storage(u32_to_centered_gumbel<T>(rnd[lane]));
                T v = IO::round_storage(raw_v + IO::round_storage(signed_tau * noise_v));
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

template <typename StorageT>
void tropical_linear_fwd_impl(
    const StorageT* x,
    const StorageT* w,
    StorageT* out,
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
    using IO = ScalarIO<StorageT>;
    using T = typename IO::compute_t;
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
                    const StorageT* xr = x + r * in_f;
                    StorageT* out_r = out + r * out_f;
                    const int64_t base_r = r * out_f;
                    for (int64_t o = 0; o < out_f; ++o) {
                        const StorageT* wo = w + o * in_f;
                        T best;
                        int64_t best_idx;
                        eval_linear_row_col_gumbel<StorageT>(
                            xr, wo, r, o, in_f, largest, signed_tau, gumbel_seed, best, best_idx
                        );
                        T val = (gumbel_hard_value && !std::isnan(best))
                            ? IO::round_storage(IO::load(xr[best_idx]) + IO::load(wo[best_idx]))
                            : best;
                        out_r[o] = IO::store(val);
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
                    const StorageT* xr = x + r * in_f;
                    const StorageT* wo = w + o * in_f;
                    T best;
                    int64_t best_idx;
                    eval_linear_row_col_gumbel<StorageT>(
                        xr, wo, r, o, in_f, largest, signed_tau, gumbel_seed, best, best_idx
                    );
                    T val = (gumbel_hard_value && !std::isnan(best))
                        ? IO::round_storage(IO::load(xr[best_idx]) + IO::load(wo[best_idx]))
                        : best;
                    out[p] = IO::store(val);
                    store_route(route, route_dtype, p, best_idx);
                }
            });
        }
        return;
    }
    if (rows >= 2 * min_rows) {
        parallel_range(rows, num_threads, min_rows, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const StorageT* xr = x + r * in_f;
                StorageT* out_r = out + r * out_f;
                const int64_t base_r = r * out_f;
                for (int64_t o = 0; o < out_f; ++o) {
                    const StorageT* wo = w + o * in_f;
                    T best = IO::round_storage(IO::load(xr[0]) + IO::load(wo[0]));
                    int64_t best_idx = 0;
                    if (!std::isnan(best)) {
                        for (int64_t i = 1; i < in_f; ++i) {
                            T v = IO::round_storage(IO::load(xr[i]) + IO::load(wo[i]));
                            if (std::isnan(v)) {
                                best = v;
                                best_idx = i;
                                break;
                            }
                            if (largest ? (v > best) : (v < best)) {
                                best = v;
                                best_idx = i;
                            }
                        }
                    }
                    out_r[o] = IO::store(best);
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
                const StorageT* xr = x + r * in_f;
                const StorageT* wo = w + o * in_f;
                T best = IO::round_storage(IO::load(xr[0]) + IO::load(wo[0]));
                int64_t best_idx = 0;
                if (!std::isnan(best)) {
                    for (int64_t i = 1; i < in_f; ++i) {
                        T v = IO::round_storage(IO::load(xr[i]) + IO::load(wo[i]));
                        if (std::isnan(v)) {
                            best = v;
                            best_idx = i;
                            break;
                        }
                        if (largest ? (v > best) : (v < best)) {
                            best = v;
                            best_idx = i;
                        }
                    }
                }
                out[p] = IO::store(best);
                store_route(route, route_dtype, p, best_idx);
            }
        });
    }
}

template <typename StorageT>
void tropical_linear_bwd_impl(
    const StorageT* grad_out,
    const void* route,
    int route_dtype,
    int bit_width,
    StorageT* grad_x,
    StorageT* grad_w,
    int64_t rows,
    int64_t out_f,
    int64_t in_f,
    int need_x,
    int need_w,
    int num_threads
) {
    using IO = ScalarIO<StorageT>;
    using T = typename IO::compute_t;
    if (rows == 0 || out_f == 0 || in_f == 0) {
        return;
    }
    const int64_t packed_nbytes = (route_dtype == 4) ? ((rows * out_f * bit_width + 7) / 8) : 0;
    if (need_x && grad_x != nullptr) {
        const int64_t min_rows = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, out_f));
        parallel_range(rows, num_threads, min_rows, [&](int64_t r0, int64_t r1) {
            std::vector<T> row_buf(static_cast<size_t>(in_f), T{0});
            for (int64_t r = r0; r < r1; ++r) {
                std::fill(row_buf.begin(), row_buf.end(), T{0});
                const StorageT* gr = grad_out + r * out_f;
                StorageT* gxr = grad_x + r * in_f;
                const int64_t base_r = r * out_f;
                for (int64_t o = 0; o < out_f; ++o) {
                    int64_t idx = load_route_ex(route, route_dtype, base_r + o, bit_width, packed_nbytes);
                    row_buf[static_cast<size_t>(idx)] += IO::load(gr[o]);
                }
                for (int64_t i = 0; i < in_f; ++i) {
                    gxr[i] = IO::store(row_buf[static_cast<size_t>(i)]);
                }
            }
        });
    }
    if (need_w && grad_w != nullptr) {
        const int64_t min_outs = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, rows));
        parallel_range(out_f, num_threads, min_outs, [&](int64_t o0, int64_t o1) {
            std::vector<T> col_buf(static_cast<size_t>(in_f), T{0});
            for (int64_t o = o0; o < o1; ++o) {
                std::fill(col_buf.begin(), col_buf.end(), T{0});
                StorageT* gwo = grad_w + o * in_f;
                for (int64_t r = 0; r < rows; ++r) {
                    int64_t pos = r * out_f + o;
                    int64_t idx = load_route_ex(route, route_dtype, pos, bit_width, packed_nbytes);
                    col_buf[static_cast<size_t>(idx)] += IO::load(grad_out[pos]);
                }
                for (int64_t i = 0; i < in_f; ++i) {
                    gwo[i] = IO::store(col_buf[static_cast<size_t>(i)]);
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Causal 1D Morphological Convolution Forward & Backward
// ---------------------------------------------------------------------------

template <typename StorageT>
void morph_conv1d_fwd_impl(
    const StorageT* x,
    const StorageT* w,
    const StorageT* bias,
    StorageT* out,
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
    using IO = ScalarIO<StorageT>;
    using T = typename IO::compute_t;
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
                const StorageT* xbc = x + bc * L;
                const StorageT* wc = w + c * K;
                const T bval = (bias != nullptr) ? IO::load(bias[c]) : T{0};
                StorageT* obc = out + bc * L;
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
                    T raw0 = IO::round_storage(IO::load(xbc[t]) + IO::load(wc[0]));
                    T noise0 = IO::round_storage(u32_to_centered_gumbel<T>(rnd[0]));
                    T best = IO::round_storage(raw0 + IO::round_storage(signed_tau * noise0));
                    int64_t best_j = 0;
                    if (!std::isnan(best)) {
                        bool done = false;
                        for (int lane = 1; lane < 4 && lane < K; ++lane) {
                            int64_t src_t = t - lane * dilation;
                            T xv = (src_t >= 0) ? IO::load(xbc[src_t]) : T{0};
                            T raw_v = IO::round_storage(xv + IO::load(wc[lane]));
                            T noise_v = IO::round_storage(u32_to_centered_gumbel<T>(rnd[lane]));
                            T v = IO::round_storage(raw_v + IO::round_storage(signed_tau * noise_v));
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
                                T xv = (src_t >= 0) ? IO::load(xbc[src_t]) : T{0};
                                T raw_v = IO::round_storage(xv + IO::load(wc[j]));
                                T noise_v = IO::round_storage(u32_to_centered_gumbel<T>(rnd[lane]));
                                T v = IO::round_storage(raw_v + IO::round_storage(signed_tau * noise_v));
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
                    T val;
                    if (gumbel_hard_value && !std::isnan(best)) {
                        int64_t src_t = t - best_j * dilation;
                        T xv = (src_t >= 0) ? IO::load(xbc[src_t]) : T{0};
                        val = IO::round_storage(xv + IO::load(wc[best_j])) + bval;
                    } else {
                        val = best + bval;
                    }
                    obc[t] = IO::store(IO::round_storage(val));
                    store_route(route, route_dtype, base_r + t, best_j);
                }
            }
        });
        return;
    }
    parallel_range(BC, num_threads, min_bc, [&](int64_t bc0, int64_t bc1) {
        for (int64_t bc = bc0; bc < bc1; ++bc) {
            const int64_t c = bc % C;
            const StorageT* xbc = x + bc * L;
            const StorageT* wc = w + c * K;
            const T bval = (bias != nullptr) ? IO::load(bias[c]) : T{0};
            StorageT* obc = out + bc * L;
            const int64_t base_r = bc * L;
            for (int64_t t = 0; t < L; ++t) {
                T best = IO::round_storage(IO::load(xbc[t]) + IO::load(wc[0]));
                int64_t best_j = 0;
                if (!std::isnan(best)) {
                    for (int64_t j = 1; j < K; ++j) {
                        int64_t src_t = t - j * dilation;
                        T xv = (src_t >= 0) ? IO::load(xbc[src_t]) : T{0};
                        T v = IO::round_storage(xv + IO::load(wc[j]));
                        if (std::isnan(v)) {
                            best = v;
                            best_j = j;
                            break;
                        }
                        if (largest ? (v > best) : (v < best)) {
                            best = v;
                            best_j = j;
                        }
                    }
                }
                obc[t] = IO::store(IO::round_storage(best + bval));
                store_route(route, route_dtype, base_r + t, best_j);
            }
        }
    });
}

template <typename StorageT>
void morph_conv1d_bwd_impl(
    const StorageT* grad_out,
    const void* route,
    int route_dtype,
    int bit_width,
    StorageT* grad_x,
    StorageT* grad_w,
    int64_t B,
    int64_t C,
    int64_t L,
    int64_t K,
    int64_t dilation,
    int need_x,
    int need_w,
    int num_threads
) {
    using IO = ScalarIO<StorageT>;
    using T = typename IO::compute_t;
    if (B == 0 || C == 0 || L == 0 || K == 0) {
        return;
    }
    const int64_t packed_nbytes = (route_dtype == 4) ? ((B * C * L * bit_width + 7) / 8) : 0;
    if (need_x && grad_x != nullptr) {
        const int64_t BC = B * C;
        const int64_t min_bc = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, L));
        parallel_range(BC, num_threads, min_bc, [&](int64_t bc0, int64_t bc1) {
            std::vector<T> seq_buf(static_cast<size_t>(L), T{0});
            for (int64_t bc = bc0; bc < bc1; ++bc) {
                std::fill(seq_buf.begin(), seq_buf.end(), T{0});
                const StorageT* gbc = grad_out + bc * L;
                StorageT* gxbc = grad_x + bc * L;
                const int64_t base_r = bc * L;
                for (int64_t t = 0; t < L; ++t) {
                    int64_t j = load_route_ex(route, route_dtype, base_r + t, bit_width, packed_nbytes);
                    int64_t src_t = t - j * dilation;
                    if (src_t >= 0) {
                        seq_buf[static_cast<size_t>(src_t)] += IO::load(gbc[t]);
                    }
                }
                for (int64_t t = 0; t < L; ++t) {
                    gxbc[t] = IO::store(seq_buf[static_cast<size_t>(t)]);
                }
            }
        });
    }
    if (need_w && grad_w != nullptr) {
        const int64_t min_c = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, B * L));
        parallel_range(C, num_threads, min_c, [&](int64_t c0, int64_t c1) {
            std::vector<T> tap_buf(static_cast<size_t>(K), T{0});
            for (int64_t c = c0; c < c1; ++c) {
                std::fill(tap_buf.begin(), tap_buf.end(), T{0});
                StorageT* gwc = grad_w + c * K;
                for (int64_t b = 0; b < B; ++b) {
                    const int64_t bc = b * C + c;
                    const StorageT* gbc = grad_out + bc * L;
                    const int64_t base_r = bc * L;
                    for (int64_t t = 0; t < L; ++t) {
                        int64_t j = load_route_ex(route, route_dtype, base_r + t, bit_width, packed_nbytes);
                        tap_buf[static_cast<size_t>(j)] += IO::load(gbc[t]);
                    }
                }
                for (int64_t j = 0; j < K; ++j) {
                    gwc[j] = IO::store(tap_buf[static_cast<size_t>(j)]);
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Register-Tiled FlashTropicalAttention Forward & Linear-Time Backward
//
// score_code:
//   0 = hilbert:      score(i,j) = min_d(Q_i - K_j) - max_d(Q_i - K_j)
//                     routes: j*, dmax*, dmin*
//   1 = dot_product:  score(i,j) = max_d(Q_i + K_j)
//                     routes: j*, dmax*
//   2 = l_inf:        score(i,j) = -max_d |Q_i - K_j|
//                     routes: j*, dmax*, sign_code* = sign(Q_{i,dmax}-K_{j,dmax}) + 1
//
// agg_largest:
//   1 = argmax (max_j (V_{j,d} + score(i,j)))
//   0 = min    (min_j (V_{j,d} + score(i,j)))
//
// Memory: 0 B 4D (BH, Lq, Lk, D) and 0 B 2D (BH, Lq, Lk) score allocation!
// Saved routes scale strictly linearly in sequence length: O(BH * Lq * D).
// Backward runs in strictly linear time O(BH * Lq * D) with zero recomputation.
// ---------------------------------------------------------------------------

template <typename T>
inline T philox_attn_gumbel_elem(uint64_t seed, uint32_t row_id, uint32_t col_id, int64_t d, uint32_t op_tag) {
    uint32_t rnd[4];
    philox4x32_10(seed, row_id, col_id, static_cast<uint32_t>(d >> 2), op_tag, rnd);
    return u32_to_centered_gumbel<T>(rnd[d & 3]);
}

template <typename StorageT>
void flash_tropical_attn_fwd_impl(
    const StorageT* q_ptr,
    const StorageT* k_ptr,
    const StorageT* v_ptr,
    StorageT* out_ptr,
    void* route_j_ptr,
    int route_j_dtype,
    void* route_d1_ptr,
    int route_d1_dtype,
    void* route_d2_ptr,
    int route_d2_dtype,
    int64_t BH,
    int64_t Lq,
    int64_t Lk,
    int64_t D,
    int score_code,
    int agg_largest,
    int causal,
    int num_threads,
    double gumbel_tau,
    uint64_t seed_s1,
    uint64_t seed_s2,
    uint64_t seed_pull,
    int gumbel_hard_value
) {
    using IO = ScalarIO<StorageT>;
    using T = typename IO::compute_t;
    if (BH == 0 || Lq == 0 || Lk == 0 || D == 0) {
        return;
    }
    const int64_t total_q = BH * Lq;
    const int64_t min_q = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, Lk * D));
    const bool has_gumbel = gumbel_tau > 0.0;
    const T tau_t = static_cast<T>(gumbel_tau);
    const T pull_signed_tau = agg_largest ? tau_t : -tau_t;

    parallel_range(total_q, num_threads, min_q, [&](int64_t qi0, int64_t qi1) {
        std::vector<T> q_row(static_cast<size_t>(D));
        std::vector<T> best_val(static_cast<size_t>(D));
        std::vector<T> best_clean(static_cast<size_t>(D));
        std::vector<int64_t> best_j(static_cast<size_t>(D));
        std::vector<int64_t> best_d1(static_cast<size_t>(D));
        std::vector<int64_t> best_d2(static_cast<size_t>(D));
        std::vector<uint8_t> has_nan(static_cast<size_t>(D));

        for (int64_t qi = qi0; qi < qi1; ++qi) {
            const int64_t bh = qi / Lq;
            const int64_t i = qi % Lq;
            const StorageT* q_src = q_ptr + qi * D;
            for (int64_t d = 0; d < D; ++d) {
                q_row[static_cast<size_t>(d)] = IO::load(q_src[d]);
            }

            const T init_v = agg_largest
                ? -std::numeric_limits<T>::infinity()
                : std::numeric_limits<T>::infinity();
            std::fill(best_val.begin(), best_val.end(), init_v);
            std::fill(best_clean.begin(), best_clean.end(), init_v);
            std::fill(best_j.begin(), best_j.end(), int64_t{0});
            std::fill(best_d1.begin(), best_d1.end(), int64_t{0});
            std::fill(best_d2.begin(), best_d2.end(), int64_t{0});
            std::fill(has_nan.begin(), has_nan.end(), uint8_t{0});

            // Under causal masking, j > i receives -inf (argmax) or +inf (min).
            // Ensure at least j = 0 is evaluated when i == 0; if causal masks all keys
            // (not possible for i >= 0, Lk >= 1), j_limit >= 1.
            const int64_t j_limit = causal ? std::min<int64_t>(Lk, i + 1) : Lk;
            const StorageT* k_bh = k_ptr + bh * Lk * D;
            const StorageT* v_bh = v_ptr + bh * Lk * D;
            const uint32_t row_uid = static_cast<uint32_t>(qi);

            for (int64_t j = 0; j < j_limit; ++j) {
                const StorageT* kj = k_bh + j * D;
                const StorageT* vj = v_bh + j * D;
                const uint32_t col_uid = static_cast<uint32_t>(j);

                T s_val = T{0};
                T s_clean = T{0};
                int64_t d1 = 0;
                int64_t d2 = 0;

                if (score_code == 0) {
                    // Hilbert: min_d(Q - K) - max_d(Q - K)
                    T diff0 = IO::round_storage(q_row[0] - IO::load(kj[0]));
                    T cmax = has_gumbel
                        ? IO::round_storage(diff0 + IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s1, row_uid, col_uid, 0, 2u))))
                        : diff0;
                    T cmin = has_gumbel
                        ? IO::round_storage(diff0 - IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s2, row_uid, col_uid, 0, 3u))))
                        : diff0;
                    T max_v = cmax;
                    T min_v = cmin;
                    T max_clean = diff0;
                    T min_clean = diff0;
                    int64_t amax = 0;
                    int64_t amin = 0;
                    bool max_nan = std::isnan(cmax);
                    bool min_nan = std::isnan(cmin);

                    for (int64_t d = 1; d < D; ++d) {
                        T diff_d = IO::round_storage(q_row[static_cast<size_t>(d)] - IO::load(kj[d]));
                        if (!max_nan) {
                            T cm = has_gumbel
                                ? IO::round_storage(diff_d + IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s1, row_uid, col_uid, d, 2u))))
                                : diff_d;
                            if (std::isnan(cm)) {
                                max_v = cm;
                                max_clean = diff_d;
                                amax = d;
                                max_nan = true;
                            } else if (cm > max_v) {
                                max_v = cm;
                                max_clean = diff_d;
                                amax = d;
                            }
                        }
                        if (!min_nan) {
                            T cn = has_gumbel
                                ? IO::round_storage(diff_d - IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s2, row_uid, col_uid, d, 3u))))
                                : diff_d;
                            if (std::isnan(cn)) {
                                min_v = cn;
                                min_clean = diff_d;
                                amin = d;
                                min_nan = true;
                            } else if (cn < min_v) {
                                min_v = cn;
                                min_clean = diff_d;
                                amin = d;
                            }
                        }
                    }
                    s_clean = IO::round_storage(min_clean - max_clean);
                    s_val = (has_gumbel && gumbel_hard_value && !max_nan && !min_nan)
                        ? s_clean
                        : IO::round_storage(min_v - max_v);
                    d1 = amax;
                    d2 = amin;
                } else if (score_code == 1) {
                    // Dot product: max_d(Q + K)
                    T sum0 = IO::round_storage(q_row[0] + IO::load(kj[0]));
                    T best_s = has_gumbel
                        ? IO::round_storage(sum0 + IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s1, row_uid, col_uid, 0, 2u))))
                        : sum0;
                    T clean_s = sum0;
                    int64_t amax = 0;
                    if (!std::isnan(best_s)) {
                        for (int64_t d = 1; d < D; ++d) {
                            T sd = IO::round_storage(q_row[static_cast<size_t>(d)] + IO::load(kj[d]));
                            T cs = has_gumbel
                                ? IO::round_storage(sd + IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s1, row_uid, col_uid, d, 2u))))
                                : sd;
                            if (std::isnan(cs)) {
                                best_s = cs;
                                clean_s = sd;
                                amax = d;
                                break;
                            }
                            if (cs > best_s) {
                                best_s = cs;
                                clean_s = sd;
                                amax = d;
                            }
                        }
                    }
                    s_clean = clean_s;
                    s_val = (has_gumbel && gumbel_hard_value && !std::isnan(best_s)) ? clean_s : best_s;
                    d1 = amax;
                    d2 = 0;
                } else {
                    // L_inf: -max_d |Q - K|
                    T diff0 = IO::round_storage(q_row[0] - IO::load(kj[0]));
                    T abs0 = std::fabs(diff0);
                    T best_a = has_gumbel
                        ? IO::round_storage(abs0 + IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s1, row_uid, col_uid, 0, 2u))))
                        : abs0;
                    T clean_a = abs0;
                    T win_diff = diff0;
                    int64_t amax = 0;
                    if (!std::isnan(best_a)) {
                        for (int64_t d = 1; d < D; ++d) {
                            T diff_d = IO::round_storage(q_row[static_cast<size_t>(d)] - IO::load(kj[d]));
                            T ad = std::fabs(diff_d);
                            T ca = has_gumbel
                                ? IO::round_storage(ad + IO::round_storage(tau_t * IO::round_storage(philox_attn_gumbel_elem<T>(seed_s1, row_uid, col_uid, d, 2u))))
                                : ad;
                            if (std::isnan(ca)) {
                                best_a = ca;
                                clean_a = ad;
                                win_diff = diff_d;
                                amax = d;
                                break;
                            }
                            if (ca > best_a) {
                                best_a = ca;
                                clean_a = ad;
                                win_diff = diff_d;
                                amax = d;
                            }
                        }
                    }
                    int64_t sgn = (win_diff > T{0}) ? 2 : ((win_diff < T{0}) ? 0 : 1);
                    s_clean = -clean_a;
                    s_val = (has_gumbel && gumbel_hard_value && !std::isnan(best_a)) ? (-clean_a) : (-best_a);
                    d1 = amax;
                    d2 = sgn;
                }

                // Online value-pull reduction over keys j for all output dims d in [0, D)
                uint32_t rnd_pull[4];
                for (int64_t d = 0; d < D; ++d) {
                    const size_t du = static_cast<size_t>(d);
                    if (has_nan[du]) {
                        continue;
                    }
                    T vd = IO::load(vj[d]);
                    T raw_cand = IO::round_storage(vd + s_val);
                    T cand = raw_cand;
                    if (has_gumbel) {
                        if ((d & 3) == 0) {
                            philox4x32_10(
                                seed_pull,
                                row_uid,
                                col_uid,
                                static_cast<uint32_t>(d >> 2),
                                4u,
                                rnd_pull
                            );
                        }
                        T np = IO::round_storage(u32_to_centered_gumbel<T>(rnd_pull[d & 3]));
                        cand = IO::round_storage(raw_cand + IO::round_storage(pull_signed_tau * np));
                    }
                    bool is_nan = std::isnan(cand);
                    bool better = agg_largest ? (cand > best_val[du]) : (cand < best_val[du]);
                    if (j == 0 || is_nan || better) {
                        best_val[du] = cand;
                        best_clean[du] = raw_cand;
                        best_j[du] = j;
                        best_d1[du] = d1;
                        best_d2[du] = d2;
                        if (is_nan) {
                            has_nan[du] = 1;
                        }
                    }
                }
            }

            StorageT* o_dst = out_ptr + qi * D;
            const int64_t r_base = qi * D;
            for (int64_t d = 0; d < D; ++d) {
                const size_t du = static_cast<size_t>(d);
                T final_v = (has_gumbel && gumbel_hard_value && !has_nan[du]) ? best_clean[du] : best_val[du];
                o_dst[d] = IO::store(final_v);
                store_route(route_j_ptr, route_j_dtype, r_base + d, best_j[du]);
                store_route(route_d1_ptr, route_d1_dtype, r_base + d, best_d1[du]);
                if (route_d2_ptr != nullptr) {
                    store_route(route_d2_ptr, route_d2_dtype, r_base + d, best_d2[du]);
                }
            }
        }
    });
}

template <typename StorageT>
void flash_tropical_attn_bwd_impl(
    const StorageT* grad_out_ptr,
    const void* route_j_ptr,
    int route_j_dtype,
    int bit_width_j,
    const void* route_d1_ptr,
    int route_d1_dtype,
    int bit_width_d1,
    const void* route_d2_ptr,
    int route_d2_dtype,
    int bit_width_d2,
    StorageT* grad_q_ptr,
    StorageT* grad_k_ptr,
    StorageT* grad_v_ptr,
    int64_t BH,
    int64_t Lq,
    int64_t Lk,
    int64_t D,
    int score_code,
    int need_q,
    int need_k,
    int need_v,
    int num_threads
) {
    using IO = ScalarIO<StorageT>;
    using T = typename IO::compute_t;
    if (BH == 0 || Lq == 0 || Lk == 0 || D == 0) {
        return;
    }
    const int64_t total_elems = BH * Lq * D;
    const int64_t nbytes_j = (route_j_dtype == 4) ? ((total_elems * bit_width_j + 7) / 8) : 0;
    const int64_t nbytes_d1 = (route_d1_dtype == 4) ? ((total_elems * bit_width_d1 + 7) / 8) : 0;
    const int64_t nbytes_d2 = (route_d2_ptr != nullptr && route_d2_dtype == 4)
        ? ((total_elems * bit_width_d2 + 7) / 8)
        : 0;

    // Parallelize lock-free over independent attention heads bh in [0, BH).
    const int64_t min_bh = std::max<int64_t>(1, 8192 / std::max<int64_t>(1, Lq * D));
    parallel_range(BH, num_threads, min_bh, [&](int64_t bh0, int64_t bh1) {
        std::vector<T> gq_buf(need_q ? static_cast<size_t>(Lq * D) : 0);
        std::vector<T> gk_buf(need_k ? static_cast<size_t>(Lk * D) : 0);
        std::vector<T> gv_buf(need_v ? static_cast<size_t>(Lk * D) : 0);

        for (int64_t bh = bh0; bh < bh1; ++bh) {
            if (need_q) std::fill(gq_buf.begin(), gq_buf.end(), T{0});
            if (need_k) std::fill(gk_buf.begin(), gk_buf.end(), T{0});
            if (need_v) std::fill(gv_buf.begin(), gv_buf.end(), T{0});

            const StorageT* go_bh = grad_out_ptr + bh * Lq * D;
            const int64_t base_bh = bh * Lq * D;

            for (int64_t i = 0; i < Lq; ++i) {
                const int64_t row_off = i * D;
                for (int64_t d = 0; d < D; ++d) {
                    const int64_t pos = base_bh + row_off + d;
                    const T g = IO::load(go_bh[row_off + d]);
                    const int64_t j_win = load_route_ex(route_j_ptr, route_j_dtype, pos, bit_width_j, nbytes_j);
                    const int64_t d1 = load_route_ex(route_d1_ptr, route_d1_dtype, pos, bit_width_d1, nbytes_d1);

                    if (need_v) {
                        gv_buf[static_cast<size_t>(j_win * D + d)] += g;
                    }
                    if (need_q || need_k) {
                        if (score_code == 0) {
                            // Hilbert: +g at dmin, -g at dmax for Q; -g at dmin, +g at dmax for K
                            const int64_t d2 = load_route_ex(route_d2_ptr, route_d2_dtype, pos, bit_width_d2, nbytes_d2);
                            if (need_q) {
                                gq_buf[static_cast<size_t>(row_off + d2)] += g;
                                gq_buf[static_cast<size_t>(row_off + d1)] -= g;
                            }
                            if (need_k) {
                                gk_buf[static_cast<size_t>(j_win * D + d2)] -= g;
                                gk_buf[static_cast<size_t>(j_win * D + d1)] += g;
                            }
                        } else if (score_code == 1) {
                            // Dot product: +g at dmax for both Q and K
                            if (need_q) {
                                gq_buf[static_cast<size_t>(row_off + d1)] += g;
                            }
                            if (need_k) {
                                gk_buf[static_cast<size_t>(j_win * D + d1)] += g;
                            }
                        } else {
                            // L_inf: -g * sign at dmax for Q, +g * sign at dmax for K
                            const int64_t s_code = load_route_ex(route_d2_ptr, route_d2_dtype, pos, bit_width_d2, nbytes_d2);
                            const T sgn = static_cast<T>(s_code - 1);
                            const T gs = g * sgn;
                            if (need_q) {
                                gq_buf[static_cast<size_t>(row_off + d1)] -= gs;
                            }
                            if (need_k) {
                                gk_buf[static_cast<size_t>(j_win * D + d1)] += gs;
                            }
                        }
                    }
                }
            }

            if (need_q && grad_q_ptr != nullptr) {
                StorageT* gq_dst = grad_q_ptr + bh * Lq * D;
                for (int64_t idx = 0; idx < Lq * D; ++idx) {
                    gq_dst[idx] = IO::store(gq_buf[static_cast<size_t>(idx)]);
                }
            }
            if (need_k && grad_k_ptr != nullptr) {
                StorageT* gk_dst = grad_k_ptr + bh * Lk * D;
                for (int64_t idx = 0; idx < Lk * D; ++idx) {
                    gk_dst[idx] = IO::store(gk_buf[static_cast<size_t>(idx)]);
                }
            }
            if (need_v && grad_v_ptr != nullptr) {
                StorageT* gv_dst = grad_v_ptr + bh * Lk * D;
                for (int64_t idx = 0; idx < Lk * D; ++idx) {
                    gv_dst[idx] = IO::store(gv_buf[static_cast<size_t>(idx)]);
                }
            }
        }
    });
}

}  // namespace

#define EXPORT_TYPED_KERNELS(SUFFIX, CTYPE)                                                          \
    void tt_tropical_linear_fwd_##SUFFIX(                                                            \
        const CTYPE* x, const CTYPE* w, CTYPE* out, void* route, int route_dtype,                    \
        int64_t rows, int64_t out_f, int64_t in_f, int largest, int num_threads,                     \
        double gumbel_tau, uint64_t gumbel_seed, int gumbel_hard_value                               \
    ) {                                                                                              \
        tropical_linear_fwd_impl<CTYPE>(                                                             \
            x, w, out, route, route_dtype, rows, out_f, in_f, largest, num_threads,                  \
            gumbel_tau, gumbel_seed, gumbel_hard_value                                               \
        );                                                                                           \
    }                                                                                                \
    void tt_tropical_linear_bwd_##SUFFIX(                                                            \
        const CTYPE* grad_out, const void* route, int route_dtype, int bit_width,                    \
        CTYPE* grad_x, CTYPE* grad_w,                                                                \
        int64_t rows, int64_t out_f, int64_t in_f, int need_x, int need_w, int num_threads           \
    ) {                                                                                              \
        tropical_linear_bwd_impl<CTYPE>(                                                             \
            grad_out, route, route_dtype, bit_width, grad_x, grad_w,                                 \
            rows, out_f, in_f, need_x, need_w, num_threads                                           \
        );                                                                                           \
    }                                                                                                \
    void tt_morph_conv1d_fwd_##SUFFIX(                                                               \
        const CTYPE* x, const CTYPE* w, const CTYPE* bias, CTYPE* out, void* route, int route_dtype, \
        int64_t B, int64_t C, int64_t L, int64_t K, int64_t dilation, int largest, int num_threads,  \
        double gumbel_tau, uint64_t gumbel_seed, int gumbel_hard_value                               \
    ) {                                                                                              \
        morph_conv1d_fwd_impl<CTYPE>(                                                                \
            x, w, bias, out, route, route_dtype, B, C, L, K, dilation, largest, num_threads,         \
            gumbel_tau, gumbel_seed, gumbel_hard_value                                               \
        );                                                                                           \
    }                                                                                                \
    void tt_morph_conv1d_bwd_##SUFFIX(                                                               \
        const CTYPE* grad_out, const void* route, int route_dtype, int bit_width,                    \
        CTYPE* grad_x, CTYPE* grad_w,                                                                \
        int64_t B, int64_t C, int64_t L, int64_t K, int64_t dilation,                                \
        int need_x, int need_w, int num_threads                                                      \
    ) {                                                                                              \
        morph_conv1d_bwd_impl<CTYPE>(                                                                \
            grad_out, route, route_dtype, bit_width, grad_x, grad_w,                                 \
            B, C, L, K, dilation, need_x, need_w, num_threads                                        \
        );                                                                                           \
    }                                                                                                \
    void tt_flash_tropical_attn_fwd_##SUFFIX(                                                        \
        const CTYPE* q, const CTYPE* k, const CTYPE* v, CTYPE* out,                                  \
        void* rj, int rj_dt, void* rd1, int rd1_dt, void* rd2, int rd2_dt,                           \
        int64_t BH, int64_t Lq, int64_t Lk, int64_t D,                                               \
        int score_code, int agg_largest, int causal, int num_threads,                                \
        double gumbel_tau, uint64_t seed_s1, uint64_t seed_s2, uint64_t seed_pull,                   \
        int gumbel_hard_value                                                                        \
    ) {                                                                                              \
        flash_tropical_attn_fwd_impl<CTYPE>(                                                         \
            q, k, v, out, rj, rj_dt, rd1, rd1_dt, rd2, rd2_dt,                                       \
            BH, Lq, Lk, D, score_code, agg_largest, causal, num_threads,                             \
            gumbel_tau, seed_s1, seed_s2, seed_pull, gumbel_hard_value                               \
        );                                                                                           \
    }                                                                                                \
    void tt_flash_tropical_attn_bwd_##SUFFIX(                                                        \
        const CTYPE* go,                                                                             \
        const void* rj, int rj_dt, int bw_j,                                                         \
        const void* rd1, int rd1_dt, int bw_d1,                                                      \
        const void* rd2, int rd2_dt, int bw_d2,                                                      \
        CTYPE* gq, CTYPE* gk, CTYPE* gv,                                                             \
        int64_t BH, int64_t Lq, int64_t Lk, int64_t D,                                               \
        int score_code, int need_q, int need_k, int need_v, int num_threads                          \
    ) {                                                                                              \
        flash_tropical_attn_bwd_impl<CTYPE>(                                                         \
            go, rj, rj_dt, bw_j, rd1, rd1_dt, bw_d1, rd2, rd2_dt, bw_d2,                             \
            gq, gk, gv, BH, Lq, Lk, D, score_code, need_q, need_k, need_v, num_threads               \
        );                                                                                           \
    }

extern "C" {

EXPORT_TYPED_KERNELS(f32, float)
EXPORT_TYPED_KERNELS(f64, double)
EXPORT_TYPED_KERNELS(bf16, BF16)
EXPORT_TYPED_KERNELS(fp16, FP16)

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

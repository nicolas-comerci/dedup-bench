//
// Created by NicolasC on 18/7/2026.
//

#ifndef DEDUP_BENCH_COMPILER_COMPAT_H
#define DEDUP_BENCH_COMPILER_COMPAT_H

#include <cstdint>
#include <cstddef>
#include <type_traits>
#include <utility>

#if defined(_MSC_VER)
    #include <intrin.h>
#endif
#if defined(__BMI__)
    #include <immintrin.h>
#endif

#if defined(_MSC_VER)
    #define RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
    #define RESTRICT __restrict__
#else
    #define RESTRICT
#endif

// Inlines a hot-loop helper regardless of the compiler's size heuristics,
// which otherwise depend on how much other code ends up in the caller.
#if defined(_MSC_VER)
    #define ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
    #define ALWAYS_INLINE inline __attribute__((always_inline))
#else
    #define ALWAYS_INLINE inline
#endif

// Same for a lambda; goes after its parameter list.
#if defined(__GNUC__) || defined(__clang__)
    #define ALWAYS_INLINE_LAMBDA __attribute__((always_inline))
#else
    #define ALWAYS_INLINE_LAMBDA
#endif

// Keeps a function out of line, so the values it computes from its arguments
// stay local to each call instead of being hoisted into the caller's loop.
#if defined(_MSC_VER)
    #define NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    #define NOINLINE __attribute__((noinline))
#else
    #define NOINLINE
#endif

// 16-byte alignment for lookup tables consumed by vector loads.
#if defined(_MSC_VER)
    #define ALIGN16 __declspec(align(16))
#elif defined(__GNUC__) || defined(__clang__)
    #define ALIGN16 __attribute__((aligned(16)))
#else
    #define ALIGN16
#endif

// Branch hint marking a condition as unlikely, keeping the common path tight.
#if defined(__GNUC__) || defined(__clang__)
    #define UNLIKELY(cond) __builtin_expect(!!(cond), 0)
#else
    #define UNLIKELY(cond) (cond)
#endif

// Number of trailing zero bits of value, which must be nonzero. tzcnt needs
// BMI (-mbmi); without it, bsf-based alternatives give the same result for
// nonzero values.
inline uint32_t trailing_zeros_u32(uint32_t value) {
#if defined(__BMI__)
    return _tzcnt_u32(value);
#elif defined(_MSC_VER)
    unsigned long index;
    _BitScanForward(&index, value);
    return static_cast<uint32_t>(index);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctz(value));
#else
    uint32_t count = 0;
    while ((value & 1u) == 0) {
        value >>= 1;
        ++count;
    }
    return count;
#endif
}

// 64-bit variant of trailing_zeros_u32().
inline uint32_t trailing_zeros_u64(uint64_t value) {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long index;
    _BitScanForward64(&index, value);
    return static_cast<uint32_t>(index);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(value));
#else
    uint32_t count = 0;
    while ((value & 1ull) == 0) {
        value >>= 1;
        ++count;
    }
    return count;
#endif
}

// Number of leading zero bits of value, which must be nonzero.
inline uint32_t leading_zeros_u32(uint32_t value) {
#if defined(_MSC_VER)
    unsigned long index;
    _BitScanReverse(&index, value);
    return static_cast<uint32_t>(31 - index);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_clz(value));
#else
    uint32_t count = 0;
    while ((value & 0x80000000u) == 0) {
        value <<= 1;
        ++count;
    }
    return count;
#endif
}

namespace detail {
// Forces the step (and the caller's lambda body) to inline at every fold
// expansion; a plain lambda call is not reliably inlined by MSVC.
template <std::size_t K, typename F>
ALWAYS_INLINE bool unroll_call(F& f, std::integral_constant<std::size_t, K>) {
    return f(std::integral_constant<std::size_t, K>{});
}

template <std::size_t... K, typename F>
constexpr bool unroll_until_impl(F&& f, std::index_sequence<K...>) {
    return (unroll_call<K>(f, std::integral_constant<std::size_t, K>{}) || ...);
}
}  // namespace detail

// Expand f over the compile-time indices [0, N), in order, via a fold
// expression: the most reliable way to force an unroll on MSVC, which ignores
// #pragma GCC unroll. f takes a std::integral_constant<std::size_t, K> and
// returns true to stop; the || fold short-circuits at the first true, so
// early exits keep their serial-loop semantics. Caveat: the lambda's call
// operator is not always inlined at every expansion (measured ~5% slower on
// GCC for hot loops); for those, prefer an ALWAYS_INLINE function template
// per step expanded over std::index_sequence, as cdcz_chunking.cpp does.
template <std::size_t N, typename F>
constexpr bool unroll_until(F&& f) {
    return detail::unroll_until_impl(std::forward<F>(f),
                                     std::make_index_sequence<N>{});
}

#endif //DEDUP_BENCH_COMPILER_COMPAT_H

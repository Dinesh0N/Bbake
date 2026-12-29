#pragma once

#include "bbake/config.hpp"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <vector>

#if BBAKE_HAS_MIMALLOC
#include <mimalloc.h>
#endif

namespace bbake {

inline void* aligned_alloc_64(std::size_t bytes) {
    if (bytes == 0) return nullptr;
    const std::size_t padded = (bytes + kCacheLineBytes - 1) & ~(kCacheLineBytes - 1);
#if BBAKE_HAS_MIMALLOC
    void* p = mi_malloc_aligned(padded, kCacheLineBytes);
#elif defined(_MSC_VER)
    void* p = _aligned_malloc(padded, kCacheLineBytes);
#else
    void* p = std::aligned_alloc(kCacheLineBytes, padded);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

inline void aligned_free_64(void* ptr) noexcept {
    if (!ptr) return;
#if BBAKE_HAS_MIMALLOC
    mi_free(ptr);
#elif defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

template <typename T, std::size_t Alignment = kCacheLineBytes>
struct AlignedAllocator {
    using value_type = T;
    using is_always_equal = std::true_type;

    AlignedAllocator() noexcept = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        return static_cast<T*>(aligned_alloc_64(n * sizeof(T)));
    }

    void deallocate(T* p, std::size_t) noexcept {
        aligned_free_64(p);
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    template <typename U>
    constexpr bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
        return true;
    }
};

template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T, kCacheLineBytes>>;

} // namespace bbake

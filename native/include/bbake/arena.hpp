#pragma once

#include "bbake/memory.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace bbake {

// Per-thread linear bump allocator for zero heap allocations inside the hot raytracing loop.
class ThreadArena {
public:
    static constexpr std::size_t kDefaultCapacity = 1024 * 1024; // 1 MiB per worker thread

    explicit ThreadArena(std::size_t capacity = kDefaultCapacity)
        : capacity_(capacity)
        , buffer_(static_cast<std::byte*>(aligned_alloc_64(capacity)))
        , offset_(0) {}

    ~ThreadArena() {
        aligned_free_64(buffer_);
    }

    ThreadArena(const ThreadArena&) = delete;
    ThreadArena& operator=(const ThreadArena&) = delete;
    ThreadArena(ThreadArena&& o) noexcept
        : capacity_(o.capacity_), buffer_(o.buffer_), offset_(o.offset_) {
        o.buffer_ = nullptr;
        o.capacity_ = 0;
        o.offset_ = 0;
    }
    ThreadArena& operator=(ThreadArena&& o) noexcept {
        if (this != &o) {
            aligned_free_64(buffer_);
            capacity_ = o.capacity_;
            buffer_ = o.buffer_;
            offset_ = o.offset_;
            o.buffer_ = nullptr;
            o.capacity_ = 0;
            o.offset_ = 0;
        }
        return *this;
    }

    void reset() noexcept { offset_ = 0; }

    template <typename T>
    [[nodiscard]] T* alloc_array(std::size_t count, std::size_t alignment = kCacheLineBytes) noexcept {
        const std::size_t bytes = count * sizeof(T);
        const std::size_t aligned_off = (offset_ + alignment - 1) & ~(alignment - 1);
        if (aligned_off + bytes > capacity_) {
            return nullptr;
        }
        T* ptr = reinterpret_cast<T*>(buffer_ + aligned_off);
        offset_ = aligned_off + bytes;
        return ptr;
    }

    template <typename T>
    [[nodiscard]] std::span<T> alloc_span(std::size_t count, std::size_t alignment = kCacheLineBytes) noexcept {
        T* p = alloc_array<T>(count, alignment);
        return p ? std::span<T>(p, count) : std::span<T>{};
    }

    std::size_t used_bytes() const noexcept { return offset_; }
    std::size_t capacity_bytes() const noexcept { return capacity_; }

private:
    std::size_t capacity_ = 0;
    std::byte*  buffer_   = nullptr;
    std::size_t offset_   = 0;
};

} // namespace bbake

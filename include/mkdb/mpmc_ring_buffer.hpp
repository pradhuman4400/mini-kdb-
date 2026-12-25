#pragma once

// Bounded lock-free Multi-Producer Multi-Consumer (MPMC) ring buffer adapted from
// https://github.com/pradhuman4400/Lock-free-ring-buffer (include/mpmc_ring_buffer.hpp)
// Dmitry Vyukov's per-slot sequence-number algorithm:
//   - Strict acquire / release / relaxed memory ordering (zero seq_cst).
//   - 64-byte cache-line-isolated cells to prevent false sharing.
//   - C++17 compatible (uses placement new + explicit destructor).

#include "mkdb/platform.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <immintrin.h>
  #define MKDB_CPU_PAUSE() _mm_pause()
#else
  #define MKDB_CPU_PAUSE() do {} while (0)
#endif

namespace mkdb {

template <typename T, std::size_t Capacity, std::size_t AlignBytes = 64>
class MpmcRingBuffer {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "MpmcRingBuffer Capacity must be a power of two >= 2");
    static_assert(AlignBytes >= 64 && (AlignBytes & (AlignBytes - 1)) == 0,
                  "AlignBytes must be a power of two >= 64");
    static_assert(std::is_nothrow_destructible<T>::value,
                  "T must be nothrow destructible");

    struct alignas(AlignBytes) Cell {
        std::atomic<std::size_t> sequence{0};
        alignas(T) unsigned char storage[sizeof(T)];

        T* ptr() noexcept {
            return reinterpret_cast<T*>(storage);
        }
    };

    struct alignas(AlignBytes) PaddedAtomic {
        std::atomic<std::size_t> value{0};
    };

    static constexpr std::size_t kMask = Capacity - 1;

public:
    MpmcRingBuffer() {
        cells_ = static_cast<Cell*>(aligned_alloc_bytes(Capacity * sizeof(Cell), AlignBytes));
        for (std::size_t i = 0; i < Capacity; ++i) {
            new (&cells_[i]) Cell();
            cells_[i].sequence.store(i, std::memory_order_relaxed);
        }
    }

    ~MpmcRingBuffer() {
        if (!std::is_trivially_destructible<T>::value) {
            std::size_t pos = dequeue_pos_.value.load(std::memory_order_relaxed);
            const std::size_t end = enqueue_pos_.value.load(std::memory_order_relaxed);
            while (static_cast<std::ptrdiff_t>(end - pos) > 0) {
                Cell& cell = cells_[pos & kMask];
                const std::size_t seq = cell.sequence.load(std::memory_order_relaxed);
                if (static_cast<std::ptrdiff_t>(seq - (pos + 1)) == 0) {
                    cell.ptr()->~T();
                }
                ++pos;
            }
        }
        for (std::size_t i = 0; i < Capacity; ++i) {
            cells_[i].~Cell();
        }
        AlignedDeleter{}(cells_);
    }

    MpmcRingBuffer(const MpmcRingBuffer&) = delete;
    MpmcRingBuffer& operator=(const MpmcRingBuffer&) = delete;

    static constexpr std::size_t capacity() noexcept { return Capacity; }

    bool try_push(const T& item) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        std::size_t pos = enqueue_pos_.value.load(std::memory_order_relaxed);
        for (;;) {
            Cell& cell = cells_[pos & kMask];
            const std::size_t seq = cell.sequence.load(std::memory_order_acquire);
            const std::ptrdiff_t dif = static_cast<std::ptrdiff_t>(seq - pos);
            if (dif == 0) {
                if (enqueue_pos_.value.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    new (cell.ptr()) T(item);
                    cell.sequence.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if (dif < 0) {
                return false; // full
            } else {
                pos = enqueue_pos_.value.load(std::memory_order_relaxed);
            }
        }
    }

    bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable<T>::value) {
        std::size_t pos = dequeue_pos_.value.load(std::memory_order_relaxed);
        for (;;) {
            Cell& cell = cells_[pos & kMask];
            const std::size_t seq = cell.sequence.load(std::memory_order_acquire);
            const std::ptrdiff_t dif = static_cast<std::ptrdiff_t>(seq - (pos + 1));
            if (dif == 0) {
                if (dequeue_pos_.value.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    out = std::move(*cell.ptr());
                    if (!std::is_trivially_destructible<T>::value) {
                        cell.ptr()->~T();
                    }
                    cell.sequence.store(pos + Capacity, std::memory_order_release);
                    return true;
                }
            } else if (dif < 0) {
                return false; // empty
            } else {
                pos = dequeue_pos_.value.load(std::memory_order_relaxed);
            }
        }
    }

    void push_spin(const T& item) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        while (!try_push(item)) {
            MKDB_CPU_PAUSE();
        }
    }

    std::size_t size_approx() const noexcept {
        const std::size_t enq = enqueue_pos_.value.load(std::memory_order_relaxed);
        const std::size_t deq = dequeue_pos_.value.load(std::memory_order_relaxed);
        const std::ptrdiff_t diff = static_cast<std::ptrdiff_t>(enq - deq);
        return diff > 0 ? static_cast<std::size_t>(diff) : 0;
    }

private:
    Cell*        cells_ = nullptr;
    PaddedAtomic enqueue_pos_{};
    PaddedAtomic dequeue_pos_{};
};

} // namespace mkdb

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace mkdb {

enum class MapMode {
    ReadOnly,
    ReadWrite,
};

// Zero-copy cross-platform memory-mapped file (MapViewOfFile on Windows, mmap on POSIX).
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    static MappedFile open_readonly(const std::string& path, bool sequential_hint = true);
    static MappedFile create_readwrite(const std::string& path, uint64_t size_bytes);

    void close() noexcept;
    void flush() const;
    void prefetch(size_t offset = 0, size_t length = 0) const;

    const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(ptr_); }
    uint8_t*       mutable_data() noexcept { return static_cast<uint8_t*>(ptr_); }
    size_t         size() const noexcept { return size_; }
    bool           is_open() const noexcept { return ptr_ != nullptr; }
    const std::string& path() const noexcept { return path_; }

private:
    void*       ptr_      = nullptr;
    size_t      size_     = 0;
    MapMode     mode_     = MapMode::ReadOnly;
    std::string path_;

#ifdef _WIN32
    void* file_handle_ = nullptr; // HANDLE
    void* map_handle_  = nullptr; // HANDLE
#else
    int fd_ = -1;
#endif
};

// Aligned buffer allocator (64-byte cache-line aligned)
struct AlignedDeleter {
    void operator()(void* p) const noexcept;
};

template <typename T>
using AlignedPtr = std::unique_ptr<T[], AlignedDeleter>;

void* aligned_alloc_bytes(size_t bytes, size_t alignment = 64);

template <typename T>
AlignedPtr<T> make_aligned(size_t count, size_t alignment = 64) {
    if (count == 0) return AlignedPtr<T>(nullptr);
    void* p = aligned_alloc_bytes(count * sizeof(T), alignment);
    return AlignedPtr<T>(static_cast<T*>(p));
}

// High-resolution monotonic timer in nanoseconds
uint64_t now_ns() noexcept;
inline double ns_to_ms(uint64_t ns) noexcept { return static_cast<double>(ns) * 1e-6; }
inline double ns_to_s(uint64_t ns) noexcept { return static_cast<double>(ns) * 1e-9; }

// Ensure directory exists (recursive)
void ensure_directory(const std::string& path);
bool file_exists(const std::string& path);
uint64_t get_file_size(const std::string& path);
void remove_file_if_exists(const std::string& path);

} // namespace mkdb

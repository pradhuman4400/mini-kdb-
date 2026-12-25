#include "mkdb/platform.hpp"
#include <stdexcept>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <chrono>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <malloc.h>
#else
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <fcntl.h>
  #include <unistd.h>
#endif

namespace mkdb {

MappedFile::~MappedFile() {
    close();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_), mode_(other.mode_), path_(std::move(other.path_))
#ifdef _WIN32
    , file_handle_(other.file_handle_), map_handle_(other.map_handle_)
#else
    , fd_(other.fd_)
#endif
{
    other.ptr_ = nullptr;
    other.size_ = 0;
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        ptr_ = other.ptr_;
        size_ = other.size_;
        mode_ = other.mode_;
        path_ = std::move(other.path_);
        other.ptr_ = nullptr;
        other.size_ = 0;
#ifdef _WIN32
        file_handle_ = other.file_handle_;
        map_handle_ = other.map_handle_;
        other.file_handle_ = nullptr;
        other.map_handle_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
    }
    return *this;
}

MappedFile MappedFile::open_readonly(const std::string& path, bool sequential_hint) {
    MappedFile mf;
    mf.path_ = path;
    mf.mode_ = MapMode::ReadOnly;

#ifdef _WIN32
    DWORD flags = FILE_ATTRIBUTE_NORMAL;
    if (sequential_hint) flags |= FILE_FLAG_SEQUENTIAL_SCAN;
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                               nullptr, OPEN_EXISTING, flags, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("CreateFileA failed for read: " + path);
    }
    LARGE_INTEGER li;
    if (!GetFileSizeEx(hFile, &li)) {
        CloseHandle(hFile);
        throw std::runtime_error("GetFileSizeEx failed: " + path);
    }
    mf.size_ = static_cast<size_t>(li.QuadPart);
    if (mf.size_ == 0) {
        CloseHandle(hFile);
        throw std::runtime_error("Cannot mmap empty file: " + path);
    }
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        throw std::runtime_error("CreateFileMappingA failed: " + path);
    }
    void* p = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!p) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("MapViewOfFile failed: " + path);
    }
    mf.file_handle_ = hFile;
    mf.map_handle_ = hMap;
    mf.ptr_ = p;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open failed: " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat failed: " + path); }
    mf.size_ = static_cast<size_t>(st.st_size);
    if (mf.size_ == 0) { ::close(fd); throw std::runtime_error("Cannot mmap empty file: " + path); }
    void* p = ::mmap(nullptr, mf.size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); throw std::runtime_error("mmap failed: " + path); }
    if (sequential_hint) ::madvise(p, mf.size_, MADV_SEQUENTIAL);
    mf.fd_ = fd;
    mf.ptr_ = p;
#endif
    return mf;
}

MappedFile MappedFile::create_readwrite(const std::string& path, uint64_t size_bytes) {
    MappedFile mf;
    mf.path_ = path;
    mf.mode_ = MapMode::ReadWrite;
    mf.size_ = static_cast<size_t>(size_bytes);
    if (size_bytes == 0) throw std::runtime_error("Cannot create 0-byte mmap: " + path);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0,
                               nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("CreateFileA failed for write: " + path);
    }
    LARGE_INTEGER li;
    li.QuadPart = static_cast<LONGLONG>(size_bytes);
    if (!SetFilePointerEx(hFile, li, nullptr, FILE_BEGIN) || !SetEndOfFile(hFile)) {
        CloseHandle(hFile);
        throw std::runtime_error("Failed to resize file: " + path);
    }
    DWORD hi = static_cast<DWORD>(size_bytes >> 32);
    DWORD lo = static_cast<DWORD>(size_bytes & 0xFFFFFFFFULL);
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READWRITE, hi, lo, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        throw std::runtime_error("CreateFileMappingA RW failed: " + path);
    }
    void* p = MapViewOfFile(hMap, FILE_MAP_WRITE, 0, 0, 0);
    if (!p) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("MapViewOfFile RW failed: " + path);
    }
    mf.file_handle_ = hFile;
    mf.map_handle_ = hMap;
    mf.ptr_ = p;
#else
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("open RW failed: " + path);
    if (::ftruncate(fd, static_cast<off_t>(size_bytes)) != 0) {
        ::close(fd);
        throw std::runtime_error("ftruncate failed: " + path);
    }
    void* p = ::mmap(nullptr, mf.size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); throw std::runtime_error("mmap RW failed: " + path); }
    mf.fd_ = fd;
    mf.ptr_ = p;
#endif
    return mf;
}

void MappedFile::close() noexcept {
#ifdef _WIN32
    if (ptr_) { UnmapViewOfFile(ptr_); ptr_ = nullptr; }
    if (map_handle_) { CloseHandle(static_cast<HANDLE>(map_handle_)); map_handle_ = nullptr; }
    if (file_handle_) { CloseHandle(static_cast<HANDLE>(file_handle_)); file_handle_ = nullptr; }
#else
    if (ptr_) { ::munmap(ptr_, size_); ptr_ = nullptr; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    size_ = 0;
}

void MappedFile::flush() const {
    if (!ptr_ || mode_ != MapMode::ReadWrite) return;
#ifdef _WIN32
    FlushViewOfFile(ptr_, size_);
#else
    ::msync(ptr_, size_, MS_SYNC);
#endif
}

void MappedFile::prefetch(size_t offset, size_t length) const {
    if (!ptr_ || offset >= size_) return;
    size_t len = (length == 0 || offset + length > size_) ? (size_ - offset) : length;
#ifdef _WIN32
    // Dynamically resolve PrefetchVirtualMemory if available (Win8+)
    using PfnPrefetch = BOOL (WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static PfnPrefetch pfn = reinterpret_cast<PfnPrefetch>(
        GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
    if (pfn) {
        WIN32_MEMORY_RANGE_ENTRY entry;
        entry.VirtualAddress = static_cast<uint8_t*>(ptr_) + offset;
        entry.NumberOfBytes = len;
        pfn(GetCurrentProcess(), 1, &entry, 0);
    }
#else
    ::madvise(static_cast<uint8_t*>(ptr_) + offset, len, MADV_WILLNEED);
#endif
}

void AlignedDeleter::operator()(void* p) const noexcept {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void* aligned_alloc_bytes(size_t bytes, size_t alignment) {
    if (bytes == 0) return nullptr;
    size_t sz = (bytes + alignment - 1) & ~(alignment - 1);
#ifdef _WIN32
    void* p = _aligned_malloc(sz, alignment);
#else
    void* p = std::aligned_alloc(alignment, sz);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

uint64_t now_ns() noexcept {
#ifdef _WIN32
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    // Avoid overflow when multiplying cnt * 1e9
    const int64_t q = cnt.QuadPart / freq.QuadPart;
    const int64_t r = cnt.QuadPart % freq.QuadPart;
    return static_cast<uint64_t>(q) * 1000000000ULL +
           static_cast<uint64_t>((r * 1000000000LL) / freq.QuadPart);
#else
    auto tp = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(tp).count());
#endif
}

void ensure_directory(const std::string& path) {
    std::filesystem::create_directories(path);
}

bool file_exists(const std::string& path) {
    return std::filesystem::exists(path);
}

uint64_t get_file_size(const std::string& path) {
    return static_cast<uint64_t>(std::filesystem::file_size(path));
}

void remove_file_if_exists(const std::string& path) {
    if (std::filesystem::exists(path)) std::filesystem::remove(path);
}

} // namespace mkdb

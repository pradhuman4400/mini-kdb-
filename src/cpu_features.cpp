#include "mkdb/cpu_features.hpp"
#include <cstring>
#include <sstream>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
  #if defined(__GNUC__) || defined(__clang__)
    #include <cpuid.h>
    static void do_cpuid(int regs[4], int leaf, int subleaf = 0) {
        __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
    }
    static uint64_t do_xgetbv(uint32_t idx) {
        uint32_t lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(idx));
        return (static_cast<uint64_t>(hi) << 32) | lo;
    }
  #elif defined(_MSC_VER)
    #include <intrin.h>
    static void do_cpuid(int regs[4], int leaf, int subleaf = 0) {
        __cpuidex(regs, leaf, subleaf);
    }
    static uint64_t do_xgetbv(uint32_t idx) {
        return _xgetbv(idx);
    }
  #endif
#endif

namespace mkdb {

const CpuFeatures& detect_cpu_features() {
    static CpuFeatures f = []() {
        CpuFeatures out;
        out.logical_cores = static_cast<int>(std::thread::hardware_concurrency());
        if (out.logical_cores < 1) out.logical_cores = 1;
#if defined(__x86_64__) || defined(_M_X64)
        int r[4] = {};
        do_cpuid(r, 0);
        int max_leaf = r[0];

        if (max_leaf >= 1) {
            do_cpuid(r, 1);
            out.sse42 = (r[2] & (1 << 20)) != 0;
            bool osxsave = (r[2] & (1 << 27)) != 0;
            bool avx_hw  = (r[2] & (1 << 28)) != 0;
            bool fma_hw  = (r[2] & (1 << 12)) != 0;

            uint64_t xcr0 = osxsave ? do_xgetbv(0) : 0;
            bool os_avx = (xcr0 & 0x6) == 0x6;
            bool os_avx512 = os_avx && ((xcr0 & 0xE0) == 0xE0);

            out.avx = avx_hw && os_avx;
            out.fma = fma_hw && os_avx;

            if (max_leaf >= 7) {
                do_cpuid(r, 7, 0);
                out.bmi1 = (r[1] & (1 << 3)) != 0;
                out.bmi2 = (r[1] & (1 << 8)) != 0;
                out.avx2 = out.avx && ((r[1] & (1 << 5)) != 0);
                out.avx512f  = os_avx512 && ((r[1] & (1 << 16)) != 0);
                out.avx512dq = os_avx512 && ((r[1] & (1 << 17)) != 0);
                out.avx512bw = os_avx512 && ((r[1] & (1 << 30)) != 0);
                out.avx512vl = os_avx512 && ((r[1] & (1u << 31)) != 0);
            }
        }

        // Brand string
        do_cpuid(r, static_cast<int>(0x80000000));
        if (static_cast<uint32_t>(r[0]) >= 0x80000004U) {
            char brand[49] = {};
            for (int i = 0; i < 3; ++i) {
                do_cpuid(r, static_cast<int>(0x80000002U + i));
                std::memcpy(brand + i * 16, r, 16);
            }
            std::string s(brand);
            size_t first = s.find_first_not_of(' ');
            size_t last  = s.find_last_not_of(' ');
            out.brand = (first == std::string::npos) ? s : s.substr(first, last - first + 1);
        }
#else
        out.brand = "non-x86_64";
#endif
        return out;
    }();
    return f;
}

std::string format_cpu_features(const CpuFeatures& f) {
    std::ostringstream oss;
    oss << f.brand << " (" << f.logical_cores << " threads) [";
    bool first = true;
    auto add = [&](const char* name, bool on) {
        if (!on) return;
        if (!first) oss << ' ';
        oss << name;
        first = false;
    };
    add("SSE4.2", f.sse42);
    add("AVX", f.avx);
    add("AVX2", f.avx2);
    add("FMA", f.fma);
    add("BMI1", f.bmi1);
    add("BMI2", f.bmi2);
    add("AVX512F", f.avx512f);
    add("AVX512DQ", f.avx512dq);
    add("AVX512BW", f.avx512bw);
    add("AVX512VL", f.avx512vl);
    oss << "]";
    return oss.str();
}

} // namespace mkdb

#pragma once

#include <cstdint>
#include <string>

namespace mkdb {

struct CpuFeatures {
    std::string brand;
    bool sse42     = false;
    bool avx       = false;
    bool avx2      = false;
    bool fma       = false;
    bool bmi1      = false;
    bool bmi2      = false;
    bool avx512f   = false;
    bool avx512dq  = false;
    bool avx512bw  = false;
    bool avx512vl  = false;
    int  logical_cores = 1;

    bool supports_avx2_path() const { return avx2 && fma && bmi1 && bmi2; }
    bool supports_avx512_path() const { return avx512f && avx512dq && avx512bw && avx512vl; }
};

const CpuFeatures& detect_cpu_features();
std::string format_cpu_features(const CpuFeatures& f);

} // namespace mkdb

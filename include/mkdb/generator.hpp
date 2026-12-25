#pragma once

#include "mkdb/types.hpp"
#include <cstdint>
#include <string>

namespace mkdb {

struct GenConfig {
    std::string data_dir    = "data";
    uint64_t    trade_rows  = 100000000ULL;
    uint64_t    quote_rows  = 20000000ULL;
    uint32_t    num_syms    = 100;
    uint64_t    seed        = 20261225ULL;
    Encoding    ts_encoding = Encoding::DeltaForBp;
    Encoding    vol_encoding = Encoding::ForBp;
    bool        uncompressed = false; // if true, writes RAW ts and RAW volume
    bool        build_parted = false;
    bool        scaled_price = false; // if true, also writes trades_dec with Decimal64 price_cents (FOR_BP)
};

void generate_market_data(const GenConfig& cfg, bool verbose = true);

} // namespace mkdb

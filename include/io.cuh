// Host side of the fixtures written by oracle/make_fixtures.py.
// The loader knows nothing about packing: it reads bytes and checks their sizes.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <string>
#include <vector>

struct Fixture {
    int K = 0, N = 0, M = 0;
    int group_size = 0;
    std::vector<half>    A;          // [M, K] fp16, row major
    std::vector<uint8_t> W;          // packed 4-bit weights, K*N/2 bytes, layout from docs/CONTRACT.md
    std::vector<half>    scales;     // [K/group_size, N] fp16, row major
    std::vector<float>   expected;   // [M, N] float32
};

// root = "fixtures", case_name = "4096x1024_1" (the weights folder comes from the weights= line of meta.txt)
Fixture load_fixture(const std::string& root, const std::string& case_name);

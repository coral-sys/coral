// Build shim (this project's, not torch's): the one torch name the FlashAttention-3 headers use, STD_TORCH_CHECK
// (hopper/static_switch.h includes this header for it). Only host code calls it; it never reaches a cubin.
#pragma once
#include <cstdlib>
#define STD_TORCH_CHECK(cond, ...) do { if (!(cond)) { std::abort(); } } while (0)

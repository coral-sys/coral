// Build shim (see torch_utils.h): the dispatch macro of the host wrapper, never expanded into device code.
#pragma once
#define VLLM_STABLE_DISPATCH_HALF_TYPES(T, NAME, ...)

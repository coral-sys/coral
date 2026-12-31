// Build shim (see torch_utils.h): the op registration of the host wrapper becomes an unused function.
#pragma once
struct CoralUnusedLibrary {
  template <typename F> void impl(const char*, F) {}
};
#define STABLE_TORCH_LIBRARY_IMPL(ns, k, m) [[maybe_unused]] static void coral_hadacore_unused_registration(CoralUnusedLibrary& m)
#define TORCH_BOX(f) (f)

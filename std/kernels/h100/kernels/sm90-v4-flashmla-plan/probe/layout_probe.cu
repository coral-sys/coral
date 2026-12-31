// The by-value struct of FlashMLA's planner for its sparse attention, from the pinned compiler. A host program, never shipped or loaded: tools/kbuild/cuda_rebuild.py builds it in the nvcc image
// that toolchains.json pins, with the entries' flags and include trees, runs it, and writes structs/<entry>.fields from what it prints: each field's path, kind, offset and size, as nvcc lays out
// FlashMLA's csrc/params.h. The two entries take the same struct. Every member has a line: ALL_OF binds a struct's members by name, and the compiler refuses the probe when one is left out.
#include "cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"
#include <cstddef>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

struct Leaf {
    std::string path, kind;
    size_t offset, size;
    std::string param;
};

// EACH(M, a, b, n1, n2, ..) is M(a, b, n1) M(a, b, n2) .., for up to 256 names.
#define PARENS ()
#define X1(...) X2(X2(X2(X2(__VA_ARGS__))))
#define X2(...) X3(X3(X3(X3(__VA_ARGS__))))
#define X3(...) X4(X4(X4(X4(__VA_ARGS__))))
#define X4(...) X5(X5(X5(X5(__VA_ARGS__))))
#define X5(...) __VA_ARGS__
#define EACH(M, a, b, ...) X1(EACH_1(M, a, b, __VA_ARGS__))
#define EACH_1(M, a, b, n, ...) M(a, b, n) __VA_OPT__(EACH_2 PARENS(M, a, b, __VA_ARGS__))
#define EACH_2() EACH_1
// ALL_OF(struct, names..): the structured binding compiles only with exactly one name a member, each name once.
#define ALL_OF(object, ...) { [[maybe_unused]] auto const& [__VA_ARGS__] = object; }

// A pointer is a `ptr`; elements_probe.cu, which takes this file in whole, says what it is to.
#ifndef POINTER_KIND
#define POINTER_KIND(T, member) "ptr"
#endif

template <class T>
std::string kind_of([[maybe_unused]] char const* member) {
    if constexpr (std::is_same_v<T, bool>) return "bool";
    else if constexpr (std::is_same_v<T, float>) return "f32";
    // Not is_pointer: a `T* __restrict__` is none to it.
    else if constexpr (std::is_convertible_v<T, void const*> && !std::is_array_v<T>) return POINTER_KIND(T, member);
    else {
        static_assert(std::is_integral_v<T> && std::is_signed_v<T>, "a member of a kind the probe does not know: add it");
        return "int";
    }
}

#define FIELD(S, unused, f) ls.push_back({"params." #f, kind_of<std::remove_cv_t<decltype(S::f)>>(#f), offsetof(S, f), sizeof(S::f), "params"});
// Every member of struct S, in order: the names give the fields, and ALL_OF refuses a list that is not the whole struct.
#define MEMBERS(S, ...) [[maybe_unused]] auto whole = [](S const& s) ALL_OF(s, __VA_ARGS__); EACH(FIELD, S, , __VA_ARGS__)

bool first = true;

// `sizes`: each struct parameter's bytes, given only because every member of each is in `ls` (fields_text of
// cuda_rebuild.py writes the bytes no leaf has as padding).
void emit(char const* entry, std::vector<std::pair<char const*, size_t>> const& sizes, size_t align, char const* what,
          std::vector<Leaf> const& ls) {
    std::printf("%s\n  {\"entry\": \"%s\", \"size\": %zu, \"align\": %zu, \"what\": \"%s\", \"sizes\": {",
                first ? "" : ",", entry, sizes[0].second, align, what);
    for (size_t i = 0; i < sizes.size(); ++i)
        std::printf("%s\"%s\": %zu", i ? ", " : "", sizes[i].first, sizes[i].second);
    std::printf("}, \"leaves\": [");
    first = false;
    for (size_t i = 0; i < ls.size(); ++i)
        std::printf("%s\n    [\"%s\", \"%s\", %zu, %zu, \"%s\"]", i ? "," : "", ls[i].path.c_str(), ls[i].kind.c_str(),
                    ls[i].offset, ls[i].size, ls[i].param.c_str());
    std::printf("]}");
}

}  // namespace

int main() {
    std::printf("[");
    using G = GetDecodeSchedMetaParams;
    std::vector<Leaf> ls;
    MEMBERS(G, b, s_q, block_size_topk, fixed_overhead_num_blocks, num_sm_parts, topk, extra_topk, topk_length,
            extra_topk_length, seqlens_k_ptr, tile_scheduler_metadata_ptr, num_splits_ptr, stream)
    for (char const* entry : {"flashmla_v4_sched_both", "flashmla_v4_sched_window"})
        emit(entry, {{"params", sizeof(G)}}, alignof(G), "GetDecodeSchedMetaParams struct", ls);
    std::printf("\n]\n");
    return 0;
}

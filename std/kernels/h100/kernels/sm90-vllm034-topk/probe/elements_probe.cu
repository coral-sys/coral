// What each pointer in the by-value struct of the three cooperative kernels is to, from the pinned compiler. A host program, never shipped or loaded, built and run as layout_probe.cu is
// (tools/kbuild/cuda_rebuild.py), which it takes in whole: that one holds the list of members to the struct. Here a pointer's kind is `ptr <word>`, and the builder writes the words into
// structs/<entry>.elements. A member to another type stops the build.
#define main layout_main
#include "layout_probe.cu"
#undef main
#undef LEAF
#include <type_traits>

template <class T>
constexpr bool a_pointer_to_a_type_without_a_word = false;

template <class T>
constexpr char const* word_of() {
    if constexpr (std::is_convertible_v<T, float const*>) return "f32";
    else if constexpr (std::is_convertible_v<T, int const*>) return "i32";
    else if constexpr (std::is_convertible_v<T, vllm::topk_histogram_4096::Tie const*>) {
        // A pair of 32 bits each, an entry's place and its score, in room that the kernel writes before it reads and nobody else reads. It has no one format, and is given as words.
        static_assert(sizeof(vllm::topk_histogram_4096::Tie) == 8 && alignof(vllm::topk_histogram_4096::Tie) == 8, "a pair of 32 bits each");
        return "i32";
    } else static_assert(a_pointer_to_a_type_without_a_word<T>, "a pointer to a type without a word: add it");
}

int main() {
    std::printf("[");
    char const* first = "";
    for (char const* e : {"topk_cs8_k512_f32", "topk_cs4_k512_f32", "topk_cs2_k512_f32"}) {
        std::printf("%s\n  {\"entry\": \"%s\", \"size\": %zu, \"align\": %zu, \"what\": \"CooperativeTopKParams struct\", \"sizes\": {\"params\": %zu}, \"leaves\": [", first, e, sizeof(P), alignof(P), sizeof(P));
#define POINTER(f) std::printf("\n    [\"params." #f "\", \"ptr %s\", %zu, %zu],", word_of<decltype(P::f)>(), offsetof(P, f), sizeof(P::f));
#define NUMBER(f, end) std::printf("\n    [\"params." #f "\", \"uint\", %zu, %zu]" end, offsetof(P, f), sizeof(P::f));
        POINTER(input) POINTER(output) POINTER(lengths) POINTER(tie_ws) NUMBER(num_rows, ",") NUMBER(stride, "")
        std::printf("]}");
        first = ",";
    }
    std::printf("\n]\n");
    return 0;
}

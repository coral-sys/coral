// What each pointer in the by-value structs of FlashMLA's entries is to, from the pinned compiler. A host program, never shipped or loaded, built and run as layout_probe.cu is
// (tools/kbuild/cuda_rebuild.py), which it takes in whole: that one's list of members is held to each struct by the compiler, and asks here for the kind of each that is a
// pointer. So a pointer's kind is `ptr <word>`, and the builder writes the words into structs/<entry>.elements. A member to a type without a word stops the build, and the
// compiler names the type. sm90-v4-flashmla has this file by link, beside a layout_probe.cu of its own.
#include <string>
namespace {
template <class T>
std::string pointer_word(char const* member);
}  // namespace
#define POINTER_KIND(T, member) pointer_word<T>(member)
#include "layout_probe.cu"

namespace {

template <class T>
constexpr bool a_pointer_to_a_type_without_a_word = false;

template <class T>
constexpr bool is_int = std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>, int>;


template <class T>
std::string pointer_word([[maybe_unused]] char const* member) {
    if constexpr (std::is_same_v<T, stream_t>) {
        // The stream that the host code launches on. No instruction reads it, and no buffer goes there.
        return "ptr null";
    } else if constexpr (std::is_convertible_v<T, bf16 const*>) {
        return "ptr bf16";
    } else if constexpr (std::is_convertible_v<T, float const*>) {
        return "ptr f32";
    } else if constexpr (std::is_convertible_v<T, int const*>) {
        return "ptr i32";
    } else if constexpr (std::is_convertible_v<T, DecodingSchedMeta const*>) {
        // Eight whole numbers and nothing else: its members are bound by name, each an int.
        [[maybe_unused]] auto whole = [](DecodingSchedMeta const& m) {
            auto const& [a, b, c, d, e, f, g, pad] = m;
            static_assert(is_int<decltype(a)> && is_int<decltype(b)> && is_int<decltype(c)> && is_int<decltype(d)> && is_int<decltype(e)> && is_int<decltype(f)> &&
                              is_int<decltype(g)> && is_int<decltype(pad[0])>,
                          "a part of the schedule is no int");
        };
        return "ptr i32";
    } else if constexpr (std::is_same_v<T, void*__restrict__>) {
        // The rows that a kernel for any element casts to the type of its template: q_ptr, k_ptr and o_ptr of DenseAttnDecodeParams, out of CombineParams. The entries here
        // with such a member are built for bf16 and say so in their symbols.
        return "ptr bf16";
    } else {
        static_assert(a_pointer_to_a_type_without_a_word<T>, "a pointer to a type without a word: add it");
    }
}

}  // namespace

// What each pointer in the by-value Params of the sm90-fa3 entries is to, from the pinned compiler. A host program, never shipped or
// loaded, built and run as layout_probe.cu is (tools/kbuild/cuda_rebuild.py), which it takes in whole: its walk binds every member of each
// struct. The walk calls the function below for a pointer, since it fits one better than the walk's own, so a leaf's kind is
// `ptr <word>` here. The builder writes the words into structs/<entry>.elements. A member to a type without a word stops the build,
// and the compiler names the type.
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>
#include <cute/numeric/numeric_types.hpp>
namespace {
struct Leaf;
template <class T>
void walk(std::vector<Leaf>& out, std::string const& path, unsigned char const* base, T* const& x);
void walk(std::vector<Leaf>& out, std::string const& path, unsigned char const* base, std::nullptr_t const& x);
}  // namespace

#include "layout_probe.cu"

namespace {

template <class T>
constexpr bool a_pointer_to_a_type_without_a_word = false;

// The table's word for values of type T.
template <class T>
constexpr char const* word() {
    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        return "bf16";
    } else if constexpr (std::is_same_v<T, cutlass::half_t>) {
        return "f16";
    } else if constexpr (std::is_same_v<T, float>) {
        return "f32";
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return "i32";
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        return "u32";
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return "i64";
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        return "u64";
    } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, char>) {
        return "i8";
    } else if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, bool>) {
        return "u8";
    } else if constexpr (std::is_void_v<T>) {
        return "none";
    } else {
        static_assert(a_pointer_to_a_type_without_a_word<T>, "a pointer to a type without a word: add it");
    }
}

template <class T>
void walk(std::vector<Leaf>& out, std::string const& path, unsigned char const* base, T* const& x) {
    size_t const off = size_t(reinterpret_cast<unsigned char const*>(&x) - base);
    out.push_back({path, std::string("ptr ") + word<std::remove_cv_t<T>>(), off, sizeof(x)});
}

// A member whose type is nullptr's own: the entry leaves this pointer out, and no buffer goes there. A `void*` is a live one (`none`).
void walk(std::vector<Leaf>& out, std::string const& path, unsigned char const* base, std::nullptr_t const& x) {
    size_t const off = size_t(reinterpret_cast<unsigned char const*>(&x) - base);
    out.push_back({path, "ptr null", off, sizeof(x)});
}

}  // namespace

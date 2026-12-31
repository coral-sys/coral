//! **The keywords of a kernel's lines**: those of a struct's table (`layout::lines`) and of a
//! manifest's tensor maps (`layout::maps`). The readers state that a keyword stands at a place
//! ([`word_is`]). Which bytes spell it is visible in this module alone, so that a reader's proof
//! does not carry the spelling of every keyword.
use coral_kernel_manifest::eq_bytes;
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::tok_eq;
use vstd::prelude::*;

verus! {

/// The bytes of `b` from `f.0` to before `f.1` spell `k`.
pub(crate) closed spec fn word_is(b: Seq<u8>, f: (int, int), k: Word) -> bool {
    tok_eq(b, f.0, f.1, spell(k))
}

/// A keyword of a struct's table or of a manifest's lines on tensor maps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Word {
    /// `field`.
    Field,
    /// `pad`.
    Pad,
    /// `ptr`.
    Ptr,
    /// `i64`.
    I64,
    /// `u64`.
    U64,
    /// `f64`.
    F64,
    /// `i32`.
    I32,
    /// `u32`.
    U32,
    /// `f32`.
    F32,
    /// `bool`.
    Bool,
    /// `tmap`.
    Tmap,
    /// `tmap_unread`.
    TmapUnread,
    /// `owned`.
    Owned,
    /// `table`.
    Table,
    /// `buffer`.
    Buffer,
    /// `multicast`.
    Multicast,
    /// `flags`.
    Flags,
    /// `index64`.
    Index64,
    /// `range32`.
    Range32,
    /// `carry`.
    Carry,
    /// `in`.
    In,
    /// `dims`.
    Dims,
    /// `strides`.
    Strides,
    /// `packed`.
    Packed,
    /// `box`.
    Box,
    /// `swizzle`.
    Swizzle,
    /// `l2`.
    L2,
    /// `oob`.
    Oob,
    /// `zero`.
    Zero,
    /// `nan`.
    Nan,
    /// `read`.
    Read,
    /// `write`.
    Write,
    /// `none`.
    Nothing,
    /// `32b`.
    B32,
    /// `64b`.
    B64,
    /// `128b`.
    B128,
    /// `256b`.
    B256,
    /// `u8`.
    U8,
    /// `f16`.
    F16,
    /// `bf16`.
    Bf16,
    /// `tf32`.
    Tf32,
    /// `mul(`.
    Mul,
    /// `min(`.
    Min,
    /// `ceil(`.
    Ceil,
}

/// The bytes of keyword `k`.
pub(crate) closed spec fn spell(k: Word) -> Seq<u8> {
    match k {
        Word::Field => seq![102u8, 105, 101, 108, 100],
        Word::Pad => seq![112u8, 97, 100],
        Word::Ptr => seq![112u8, 116, 114],
        Word::I64 => seq![105u8, 54, 52],
        Word::U64 => seq![117u8, 54, 52],
        Word::F64 => seq![102u8, 54, 52],
        Word::I32 => seq![105u8, 51, 50],
        Word::U32 => seq![117u8, 51, 50],
        Word::F32 => seq![102u8, 51, 50],
        Word::Bool => seq![98u8, 111, 111, 108],
        Word::Tmap => seq![116u8, 109, 97, 112],
        Word::TmapUnread => seq![116u8, 109, 97, 112, 95, 117, 110, 114, 101, 97, 100],
        Word::Owned => seq![111u8, 119, 110, 101, 100],
        Word::Table => seq![116u8, 97, 98, 108, 101],
        Word::Buffer => seq![98u8, 117, 102, 102, 101, 114],
        Word::Multicast => seq![109u8, 117, 108, 116, 105, 99, 97, 115, 116],
        Word::Flags => seq![102u8, 108, 97, 103, 115],
        Word::Index64 => seq![105u8, 110, 100, 101, 120, 54, 52],
        Word::Range32 => seq![114u8, 97, 110, 103, 101, 51, 50],
        Word::Carry => seq![99u8, 97, 114, 114, 121],
        Word::In => seq![105u8, 110],
        Word::Dims => seq![100u8, 105, 109, 115],
        Word::Strides => seq![115u8, 116, 114, 105, 100, 101, 115],
        Word::Packed => seq![112u8, 97, 99, 107, 101, 100],
        Word::Box => seq![98u8, 111, 120],
        Word::Swizzle => seq![115u8, 119, 105, 122, 122, 108, 101],
        Word::L2 => seq![108u8, 50],
        Word::Oob => seq![111u8, 111, 98],
        Word::Zero => seq![122u8, 101, 114, 111],
        Word::Nan => seq![110u8, 97, 110],
        Word::Read => seq![114u8, 101, 97, 100],
        Word::Write => seq![119u8, 114, 105, 116, 101],
        Word::Nothing => seq![110u8, 111, 110, 101],
        Word::B32 => seq![51u8, 50, 98],
        Word::B64 => seq![54u8, 52, 98],
        Word::B128 => seq![49u8, 50, 56, 98],
        Word::B256 => seq![50u8, 53, 54, 98],
        Word::U8 => seq![117u8, 56],
        Word::F16 => seq![102u8, 49, 54],
        Word::Bf16 => seq![98u8, 102, 49, 54],
        Word::Tf32 => seq![116u8, 102, 51, 50],
        Word::Mul => seq![109u8, 117, 108, 40],
        Word::Min => seq![109u8, 105, 110, 40],
        Word::Ceil => seq![99u8, 101, 105, 108, 40],
    }
}

/// Whether the bytes of `b` from `f.0` to before `f.1` spell `k`: exactly `word_is`.
pub(crate) fn is_word(b: &[u8], f: (usize, usize), k: Word) -> (r: bool)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r == word_is(b@, (f.0 as int, f.1 as int), k),
{
    match k {
        Word::Field => {
            let w = [102u8, 105, 101, 108, 100];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Pad => {
            let w = [112u8, 97, 100];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Ptr => {
            let w = [112u8, 116, 114];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::I64 => {
            let w = [105u8, 54, 52];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::U64 => {
            let w = [117u8, 54, 52];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::F64 => {
            let w = [102u8, 54, 52];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::I32 => {
            let w = [105u8, 51, 50];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::U32 => {
            let w = [117u8, 51, 50];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::F32 => {
            let w = [102u8, 51, 50];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Bool => {
            let w = [98u8, 111, 111, 108];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Tmap => {
            let w = [116u8, 109, 97, 112];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::TmapUnread => {
            let w = [116u8, 109, 97, 112, 95, 117, 110, 114, 101, 97, 100];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Owned => {
            let w = [111u8, 119, 110, 101, 100];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Table => {
            let w = [116u8, 97, 98, 108, 101];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Buffer => {
            let w = [98u8, 117, 102, 102, 101, 114];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Multicast => {
            let w = [109u8, 117, 108, 116, 105, 99, 97, 115, 116];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Flags => {
            let w = [102u8, 108, 97, 103, 115];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Index64 => {
            let w = [105u8, 110, 100, 101, 120, 54, 52];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Range32 => {
            let w = [114u8, 97, 110, 103, 101, 51, 50];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Carry => {
            let w = [99u8, 97, 114, 114, 121];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::In => {
            let w = [105u8, 110];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Dims => {
            let w = [100u8, 105, 109, 115];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Strides => {
            let w = [115u8, 116, 114, 105, 100, 101, 115];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Packed => {
            let w = [112u8, 97, 99, 107, 101, 100];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Box => {
            let w = [98u8, 111, 120];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Swizzle => {
            let w = [115u8, 119, 105, 122, 122, 108, 101];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::L2 => {
            let w = [108u8, 50];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Oob => {
            let w = [111u8, 111, 98];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Zero => {
            let w = [122u8, 101, 114, 111];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Nan => {
            let w = [110u8, 97, 110];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Read => {
            let w = [114u8, 101, 97, 100];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Write => {
            let w = [119u8, 114, 105, 116, 101];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Nothing => {
            let w = [110u8, 111, 110, 101];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::B32 => {
            let w = [51u8, 50, 98];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::B64 => {
            let w = [54u8, 52, 98];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::B128 => {
            let w = [49u8, 50, 56, 98];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::B256 => {
            let w = [50u8, 53, 54, 98];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::U8 => {
            let w = [117u8, 56];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::F16 => {
            let w = [102u8, 49, 54];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Bf16 => {
            let w = [98u8, 102, 49, 54];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Tf32 => {
            let w = [116u8, 102, 51, 50];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Mul => {
            let w = [109u8, 117, 108, 40];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Min => {
            let w = [109u8, 105, 110, 40];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
        Word::Ceil => {
            let w = [99u8, 101, 105, 108, 40];
            assert(w@ =~= spell(k));
            eq_bytes(b, f.0, f.1, w.as_slice())
        },
    }
}

} // verus!

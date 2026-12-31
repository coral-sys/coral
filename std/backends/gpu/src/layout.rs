//! **How a kernel takes a launch's arguments when some of its parameters are structs or tensor
//! maps.** The plan gives a launch one flat list of arguments: pointers, numbers and nulls. Most
//! kernels take each as one parameter and need no layout. A struct passed by value takes
//! consecutive arguments, one for each field that the kernel reads. A tensor map takes one, the
//! pointer that it is made from.
//!
//! - [`StructBytes`]: every byte of the struct in order, as its build's field table lists them: a
//!   field, padding, or bytes that the kernel never reads. `struct_ok` requires that the runs
//!   follow each other from byte 0 to the last, so each byte is in exactly one run
//!   (`lemma_each_byte_once`).
//! - [`pack_struct`]: the struct's bytes. It is proved that each field's bytes are the ones given
//!   for it, and that every other byte is 0. Every struct of every launch is packed by this
//!   function.
//! - [`SizeExpr`]: the sizes of the tensor maps, computed from the launch's own arguments
//!   ([`sizes_of`]).
//! - [`check_map`]: what the driver's encoder may be asked, the conditions of trust assumption
//!   `cuda-tensormap-encode`.
//! - [`fields`]: which argument of the launch fills which run of the struct.
//! - [`ByValue`]: one parameter passed by value, a struct or a tensor map alone. A kernel's list of
//!   them is empty when each argument is a parameter. [`check_layout`] checks the list against the
//!   parameter sizes that the compiled kernel records.
//!
//! **A launch whose tensor map changes size between steps is not in a captured graph.** The sizes
//! come from the launch's arguments, and a graph holds only launches whose arguments depend on no
//! parameter of the step (`coral_plan_devices::capture`). Such a launch is submitted by itself.
//!
//! Nothing here shows that a layout is the kernel's. That the offsets are the compiler's rests on
//! the field table. That the kernel, launched with the packed bytes, does what its contract says is
//! trusted (assumption `kernel-declarations`); the launch digest covers the layout. The 128 bytes
//! of a tensor map come from the driver.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
#![allow(
    clippy::manual_is_multiple_of,
    clippy::len_zero,
    clippy::manual_range_contains,
    reason = "Verus has no specification for the method"
)]
#[cfg(verus_keep_ghost)]
pub use coral_plan_devices::boxes::steps::{entry, step_at, steps_at};
pub use coral_plan_devices::boxes::steps::{entry_of, sizes_of, SizeExpr};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

pub mod args;
pub mod fields;
pub mod lines;
pub mod maps;
pub(crate) mod words;

verus! {

// ---------------------------------------------------------------- A struct
/// What an address stands for that the backend, not the plan, passes to a fused collective. The
/// launch key numbers the roles in this order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OwnedRole {
    /// The table of every rank's buffer.
    Table,
    /// This rank's own buffer.
    Buffer,
    /// The multicast buffer: a write to it reaches every rank.
    Multicast,
    /// The flags with which the ranks wait for each other.
    Flags,
}

/// What a run of a struct's bytes holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Holds {
    /// A number: the next argument of the launch. A field of 1 or 2 bytes takes a 4-byte argument
    /// whose value fits.
    Number,
    /// A pointer or NULL: the next argument, of 8 bytes.
    Pointer {
        /// The kernel computes offsets from it in 32 bits, so it reaches at most 2 GiB.
        near: bool,
        /// The address is a multiple of this.
        multiple: u64,
    },
    /// A flag, one byte: the next argument, a number of 4 bytes that is 0 or 1.
    Flag,
    /// A tensor map, made from the next argument, a pointer. A tensor map that is a parameter of
    /// its own is treated as a struct with this one run.
    Map,
    /// An address of 8 bytes that the backend supplies: an argument of the packing, but not one of
    /// the plan's.
    Owned {
        /// What it stands for.
        role: OwnedRole,
    },
    /// Bytes that a `pad` line of the field table covers: padding between two fields or after the
    /// last one, or a member that the kernel does not read. Packed as zeros; they take no argument.
    Pad,
    /// Fields that the kernel never reads, as its build's field table marks them. Packed as zeros;
    /// they take no argument.
    Unread,
}

/// The run takes an argument: one of the plan's, or an address that the backend supplies.
pub closed spec fn takes(r: Holds) -> bool {
    r is Number || r is Pointer || r is Flag || r is Map || r is Owned
}

/// Executable form of `takes`.
pub(crate) fn takes_one(r: Holds) -> (t: bool)
    ensures
        t == takes(r),
{
    matches!(r, Holds::Number | Holds::Pointer { .. } | Holds::Flag | Holds::Map | Holds::Owned { .. })
}

/// A run of `bytes` consecutive bytes of a struct, starting at byte `at`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ByteRun {
    /// Its first byte.
    pub at: u32,
    /// Its length in bytes.
    pub bytes: u32,
    /// What it holds.
    pub run: Holds,
}

/// A struct passed by value: all its bytes, run after run.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StructBytes {
    /// Its size, as the compiled kernel's own parameter record gives it.
    pub bytes: u32,
    /// Its runs, in the order of their bytes.
    pub spans: Vec<ByteRun>,
}

/// The first byte after span `s`.
pub closed spec fn end_of(s: ByteRun) -> int {
    s.at + s.bytes
}

/// Byte `x` lies in span `s`.
pub closed spec fn in_span(s: ByteRun, x: int) -> bool {
    s.at <= x < end_of(s)
}

/// Span `i` starts where the one before it ends.
pub closed spec fn follows(spans: Seq<ByteRun>, i: int) -> bool {
    spans[i].at == end_of(spans[i - 1])
}

/// The first `n` spans are not empty and follow each other without a gap from byte 0 on.
pub closed spec fn in_a_row(spans: Seq<ByteRun>, n: int) -> bool {
    &&& forall|i: int| 0 <= i < n ==> (#[trigger] spans[i]).bytes > 0
    &&& n > 0 ==> spans[0].at == 0
    &&& forall|i: int| 0 < i < n ==> #[trigger] follows(spans, i)
}

/// The width of a span is one that its content may have: 1, 2, 4 or 8 bytes for a number, 8 for an
/// address, 1 for a flag, 128 for a tensor map, any for bytes that take no argument.
pub closed spec fn width_ok(s: ByteRun) -> bool {
    match s.run {
        Holds::Number => s.bytes == 1 || s.bytes == 2 || s.bytes == 4 || s.bytes == 8,
        Holds::Pointer { .. } | Holds::Owned { .. } => s.bytes == 8,
        Holds::Flag => s.bytes == 1,
        Holds::Map => s.bytes == 128,
        Holds::Pad | Holds::Unread => true,
    }
}

/// A span that holds an argument is aligned as the compiler aligns it: to its own width, or to 64
/// bytes for a tensor map.
pub closed spec fn aligned(s: ByteRun) -> bool {
    match s.run {
        Holds::Number => s.bytes > 0 && s.at as int % s.bytes as int == 0,
        Holds::Pointer { .. } | Holds::Owned { .. } => s.at as int % 8 == 0,
        Holds::Flag => true,
        Holds::Map => s.at as int % 64 == 0,
        Holds::Pad | Holds::Unread => true,
    }
}

/// **The spans cover the struct's bytes, each once**: they follow each other from byte 0 to the
/// last, and each span that holds an argument has a width and an alignment that such an argument
/// has.
pub closed spec fn struct_ok(s: StructBytes) -> bool {
    &&& s.spans@.len() > 0
    &&& in_a_row(s.spans@, s.spans@.len() as int)
    &&& end_of(s.spans@.last()) == s.bytes
    &&& forall|i: int|
        0 <= i < s.spans@.len() ==> width_ok(#[trigger] s.spans@[i]) && aligned(s.spans@[i])
}

/// A later span starts at or after the end of an earlier one.
proof fn lemma_in_order(spans: Seq<ByteRun>, n: int, i: int, j: int)
    requires
        in_a_row(spans, n),
        0 <= i < j < n,
    ensures
        end_of(spans[i]) <= spans[j].at,
    decreases j - i,
{
    if i < j - 1 {
        lemma_in_order(spans, n, i, j - 1);
        assert(spans[j - 1].bytes > 0);
    }
    assert(follows(spans, j));
}

/// A byte below the end of span `n - 1` lies in one of the first `n`.
proof fn lemma_covered(spans: Seq<ByteRun>, n: int, x: int) -> (i: int)
    requires
        in_a_row(spans, n),
        0 < n <= spans.len(),
        0 <= x < end_of(spans[n - 1]),
    ensures
        0 <= i < n && in_span(spans[i], x),
    decreases n,
{
    if x >= spans[n - 1].at {
        n - 1
    } else {
        assert(n > 1);
        assert(follows(spans, n - 1));
        lemma_covered(spans, n - 1, x)
    }
}

/// **Every byte of a struct is in exactly one span.**
pub proof fn lemma_each_byte_once(s: StructBytes, x: int) -> (i: int)
    requires
        struct_ok(s),
        0 <= x < s.bytes,
    ensures
        0 <= i < s.spans@.len() && in_span(s.spans@[i], x),
        forall|j: int| 0 <= j < s.spans@.len() && in_span(#[trigger] s.spans@[j], x) ==> j == i,
{
    let spans = s.spans@;
    let i = lemma_covered(spans, spans.len() as int, x);
    assert forall|j: int| 0 <= j < spans.len() && in_span(#[trigger] spans[j], x) implies j
        == i by {
        if j < i {
            lemma_in_order(spans, spans.len() as int, j, i);
        } else if i < j {
            lemma_in_order(spans, spans.len() as int, i, j);
        }
    }
    i
}

/// Whether span `s` is not empty and has a width and an alignment that its content may have.
fn span_fits(s: &ByteRun) -> (r: bool)
    ensures
        r == (s.bytes > 0 && width_ok(*s) && aligned(*s)),
{
    match s.run {
        Holds::Number => (s.bytes == 1 || s.bytes == 2 || s.bytes == 4 || s.bytes == 8) && s.at
            % s.bytes == 0,
        Holds::Pointer { .. } | Holds::Owned { .. } => s.bytes == 8 && s.at % 8 == 0,
        Holds::Flag => s.bytes == 1,
        Holds::Map => s.bytes == 128 && s.at % 64 == 0,
        Holds::Pad | Holds::Unread => s.bytes > 0,
    }
}

/// **The check of a struct's table**: exactly `struct_ok`.
pub fn check_struct(s: &StructBytes) -> (r: bool)
    ensures
        r == struct_ok(*s),
{
    let mut at: u32 = 0;
    let mut i: usize = 0;
    while i < s.spans.len()
        invariant
            i <= s.spans@.len(),
            in_a_row(s.spans@, i as int),
            at == if i == 0 {
                0
            } else {
                end_of(s.spans@[i - 1])
            },
            forall|k: int| 0 <= k < i ==> width_ok(#[trigger] s.spans@[k]) && aligned(s.spans@[k]),
        decreases s.spans@.len() - i,
    {
        let x = s.spans[i];
        let follows = x.at == at;
        if !follows || !span_fits(&x) || x.bytes > s.bytes || x.at > s.bytes - x.bytes {
            proof {
                lemma_refused(*s, i as int, at);
            }
            return false;
        }
        at = x.at + x.bytes;
        i += 1;
    }
    s.spans.len() > 0 && at == s.bytes
}

/// If span `i` does not follow the one before it, has a wrong width or alignment, or reaches past
/// the struct's end, the table is not `struct_ok`.
proof fn lemma_refused(s: StructBytes, i: int, at: u32)
    requires
        0 <= i < s.spans@.len(),
        at == if i == 0 {
            0
        } else {
            end_of(s.spans@[i - 1])
        },
        s.spans@[i].at != at || !(s.spans@[i].bytes > 0 && width_ok(s.spans@[i]) && aligned(
            s.spans@[i],
        )) || end_of(s.spans@[i]) > s.bytes,
    ensures
        !struct_ok(s),
{
    if struct_ok(s) {
        let n = s.spans@.len() as int;
        assert(i > 0 ==> follows(s.spans@, i));
        if i < n - 1 {
            lemma_in_order(s.spans@, n, i, n - 1);
        }
    }
}

// ---------------------------------------------------------------- The packing
/// The total length of the runs that take an argument, among the first `n`.
pub closed spec fn taken(spans: Seq<ByteRun>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        taken(spans, n - 1) + if takes(spans[n - 1].run) {
            spans[n - 1].bytes as int
        } else {
            0
        }
    }
}

/// Byte `x` of the packed struct, which lies in run `i`: the run's own byte of `args`, or 0.
spec fn byte_at(spans: Seq<ByteRun>, args: Seq<u8>, i: int, x: int) -> u8 {
    if takes(spans[i].run) {
        args[taken(spans, i) + x - spans[i].at]
    } else {
        0u8
    }
}

/// **`out` is the packed struct**: it has the struct's size, each field has its own bytes of
/// `args`, which holds them in the order of the fields, and every other byte is 0.
pub closed spec fn packed(s: StructBytes, args: Seq<u8>, out: Seq<u8>) -> bool {
    &&& args.len() == taken(s.spans@, s.spans@.len() as int)
    &&& packed_to(s.spans@, args, s.spans@.len() as int, out)
    &&& out.len() == s.bytes
}

/// The byte after the first `n` runs.
spec fn end_at(spans: Seq<ByteRun>, n: int) -> int {
    if n <= 0 {
        0
    } else {
        end_of(spans[n - 1])
    }
}

/// `out` is the first `n` runs, packed.
#[verifier::opaque]
spec fn packed_to(spans: Seq<ByteRun>, args: Seq<u8>, n: int, out: Seq<u8>) -> bool {
    &&& out.len() == end_at(spans, n)
    &&& forall|i: int, x: int|
        #![trigger spans[i], out[x]]
        0 <= i < n && in_span(spans[i], x) ==> out[x] == byte_at(spans, args, i, x)
}

/// **What [`pack_struct`] promises, byte by byte**: byte `x` of the struct lies in one run `i`, and
/// is that run's byte of `args`, or 0 if the run takes no argument.
pub proof fn lemma_packed(s: StructBytes, args: Seq<u8>, out: Seq<u8>, x: int) -> (i: int)
    requires
        struct_ok(s),
        packed(s, args, out),
        0 <= x < s.bytes,
    ensures
        0 <= i < s.spans@.len() && s.spans@[i].at <= x < s.spans@[i].at + s.spans@[i].bytes,
        out[x] == if s.spans@[i].run is Number || s.spans@[i].run is Pointer
            || s.spans@[i].run is Flag || s.spans@[i].run is Map || s.spans@[i].run is Owned {
            args[taken(s.spans@, i) + x - s.spans@[i].at]
        } else {
            0u8
        },
{
    reveal(packed_to);
    lemma_each_byte_once(s, x)
}

/// Appending `more`, the bytes of run `i`, packs one more run.
proof fn lemma_pack_step(spans: Seq<ByteRun>, args: Seq<u8>, i: int, out: Seq<u8>, more: Seq<u8>)
    requires
        in_a_row(spans, spans.len() as int),
        0 <= i < spans.len(),
        packed_to(spans, args, i, out),
        more.len() == spans[i].bytes,
        takes(spans[i].run) ==> 0 <= taken(spans, i) && taken(spans, i + 1) <= args.len() && more
            == args.subrange(taken(spans, i), taken(spans, i + 1)),
        !takes(spans[i].run) ==> more == Seq::new(spans[i].bytes as nat, |k: int| 0u8),
    ensures
        packed_to(spans, args, i + 1, out + more),
{
    reveal(packed_to);
    let all = out + more;
    assert(i > 0 ==> follows(spans, i));
    assert(out.len() == spans[i].at);
    assert forall|k: int, x: int|
        #![trigger spans[k], all[x]]
        0 <= k < i + 1 && in_span(spans[k], x) implies all[x] == byte_at(spans, args, k, x) by {
        if k < i {
            lemma_in_order(spans, spans.len() as int, k, i);
            assert(all[x] == out[x]);
        } else {
            assert(all[x] == more[x - spans[i].at]);
        }
    }
}

/// The empty sequence is the first 0 runs, packed.
proof fn lemma_none_packed(spans: Seq<ByteRun>, args: Seq<u8>)
    ensures
        packed_to(spans, args, 0, Seq::empty()),
{
    reveal(packed_to);
}

/// `taken` does not decrease when more runs are counted.
proof fn lemma_taken_grows(spans: Seq<ByteRun>, i: int, n: int)
    requires
        0 <= i <= n,
    ensures
        0 <= taken(spans, i) <= taken(spans, n),
    decreases n,
{
    if i < n {
        lemma_taken_grows(spans, i, n - 1);
    } else if n > 0 {
        lemma_taken_grows(spans, n - 1, n - 1);
    }
}

/// **The bytes of struct `s`**, from `args`, which holds the bytes of its fields one after another:
/// a pointer or a number with its least significant byte first, a tensor map as its 128 bytes.
/// `None` when [`check_struct`] refuses the struct's table or `args` has another number of bytes
/// than its fields.
pub fn pack_struct(s: &StructBytes, args: &[u8]) -> (r: Option<Vec<u8>>)
    ensures
        r is Some <==> struct_ok(*s) && args@.len() == taken(s.spans@, s.spans@.len() as int),
        r matches Some(out) ==> packed(*s, args@, out@),
{
    hide(in_a_row);
    if !check_struct(s) {
        return None;
    }
    let ghost spans = s.spans@;
    let mut out: Vec<u8> = Vec::new();
    let mut next: usize = 0;
    let mut i: usize = 0;
    proof {
        assert(out@ =~= Seq::<u8>::empty());
        lemma_none_packed(spans, args@);
    }
    while i < s.spans.len()
        invariant
            spans == s.spans@ && struct_ok(*s),
            i <= spans.len() && next == taken(spans, i as int) && next <= args@.len(),
            packed_to(spans, args@, i as int, out@),
        decreases spans.len() - i,
    {
        let x = s.spans[i];
        let ghost before = out@;
        let ghost mut more: Seq<u8> = Seq::empty();
        proof {
            lemma_taken_grows(spans, i + 1, spans.len() as int);
        }
        if matches!(x.run, Holds::Pad | Holds::Unread) {
            zeros(&mut out, x.bytes);
            proof {
                more = Seq::new(x.bytes as nat, |k: int| 0u8);
            }
        } else {
            if args.len() - next < x.bytes as usize {
                return None;
            }
            let to = next + x.bytes as usize;
            append(&mut out, args, next, to);
            next = to;
            proof {
                more = args@.subrange(taken(spans, i as int), next as int);
            }
        }
        proof {
            lemma_pack_step(spans, args@, i as int, before, more);
        }
        i += 1;
    }
    proof {
        reveal(packed_to);
    }
    if next != args.len() {
        return None;
    }
    Some(out)
}

/// Appends `count` zero bytes to `out`.
fn zeros(out: &mut Vec<u8>, count: u32)
    ensures
        final(out)@ == old(out)@ + Seq::new(count as nat, |i: int| 0u8),
{
    let ghost start = out@;
    let mut k: u32 = 0;
    while k < count
        invariant
            k <= count,
            out@ == start + Seq::new(k as nat, |i: int| 0u8),
        decreases count - k,
    {
        out.push(0);
        k += 1;
        assert(out@ =~= start + Seq::new(k as nat, |i: int| 0u8));
    }
}

/// Appends the bytes `at .. to` of `from` to `out`.
fn append(out: &mut Vec<u8>, from: &[u8], at: usize, to: usize)
    requires
        at <= to <= from@.len(),
    ensures
        final(out)@ == old(out)@ + from@.subrange(at as int, to as int),
{
    let ghost start = out@;
    let mut k: usize = at;
    assert(out@ =~= start + from@.subrange(at as int, k as int));
    while k < to
        invariant
            at <= k <= to <= from@.len(),
            out@ == start + from@.subrange(at as int, k as int),
        decreases to - k,
    {
        out.push(from[k]);
        k += 1;
        assert(out@ =~= start + from@.subrange(at as int, k as int));
    }
}

// ---------------------------------------------------------------- A number's bytes
/// The `width` low bytes of `value`, least significant first.
pub closed spec fn low_bytes(value: u64, width: int) -> Seq<u8> {
    Seq::new(width as nat, |i: int| (value >> ((8 * i) as u64)) as u8)
}

/// `value` fits in `width` bytes.
pub closed spec fn fits(value: u64, width: int) -> bool {
    width == 8 || (0 <= width < 8 && value >> ((8 * width) as u64) == 0)
}

/// The bytes of a number or a pointer as a kernel takes them, least significant first. `None`,
/// never a truncated value, when `value` does not fit in `width` bytes or `width` is above 8.
pub fn number_bytes(value: u64, width: u32) -> (r: Option<Vec<u8>>)
    ensures
        r is Some <==> fits(value, width as int),
        r matches Some(b) ==> b@ == low_bytes(value, width as int),
{
    let too_large = width > 8 || (width < 8 && value >> (8 * width as u64) != 0);
    if too_large {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: u32 = 0;
    while i < width
        invariant
            i <= width <= 8,
            out@ == low_bytes(value, i as int),
        decreases width - i,
    {
        let shift: u64 = 8 * i as u64;
        #[allow(clippy::cast_possible_truncation, reason = "the low byte is meant")]
        out.push((value >> shift) as u8);
        i += 1;
        assert(out@ =~= low_bytes(value, i as int));
    }
    Some(out)
}

// ---------------------------------------------------------------- What the driver may be asked to
// encode
/// **A tensor map**, as its kernel's manifest states it. Each of its sizes is the index of a step
/// in [`ByValue::steps`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Map {
    /// The element type, the driver's code.
    pub elem: u32,
    /// The size of each dimension, innermost first.
    pub dims: Vec<u32>,
    /// The byte strides of dimension 1 and up.
    pub strides: Vec<u32>,
    /// The number of elements that one transfer moves along each dimension.
    pub tile: Vec<u32>,
    /// The swizzle, the driver's code (`CUtensorMapSwizzle`): 0 none, 1 over 32 bytes, 2 over 64, 3
    /// to 6 over 128.
    pub swizzle: u32,
    /// The L2 promotion, the driver's code (`CUtensorMapL2promotion`): 0 none, 1 to 64 bytes, 2 to
    /// 128, 3 to 256.
    pub l2: u32,
    /// What a load gives for elements outside the tensor, the driver's code
    /// (`CUtensorMapFloatOOBfill`): 0 zeros, 1 NaN, which only a floating-point element type
    /// allows.
    pub fill: u32,
    /// The kernel writes through it; otherwise it only reads.
    pub written: bool,
}

/// A tensor map at one launch: its sizes as numbers, and the address it starts at.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MapAt {
    /// The address of element 0.
    pub addr: u64,
    /// [`Map::elem`].
    pub elem: u32,
    /// The size of each dimension, innermost first.
    pub dims: Vec<u64>,
    /// The byte strides of dimension 1 and up.
    pub strides: Vec<u64>,
    /// The number of elements that one transfer moves along each dimension.
    pub tile: Vec<u64>,
    /// [`Map::swizzle`].
    pub swizzle: u32,
    /// [`Map::l2`].
    pub l2: u32,
    /// [`Map::fill`].
    pub fill: u32,
}

/// The bytes of element type `code` (`CUtensorMapDataType`): 0 is `u8`, 6 `f16`, 7 `f32`, 9 `bf16`,
/// 11 `tf32`, whose 4 bytes are those of an f32 number that a load rounds. `None` for any other
/// type, which is never encoded.
pub closed spec fn elem_bytes(code: u32) -> Option<u64> {
    if code == 0 {
        Some(1)
    } else if code == 6 || code == 9 {
        Some(2)
    } else if code == 7 || code == 11 {
        Some(4)
    } else {
        None
    }
}

/// Executable form of `elem_bytes`.
pub(crate) fn elem_bytes_of(code: u32) -> (r: Option<u64>)
    ensures
        r == elem_bytes(code),
{
    match code {
        0 => Some(1),
        6 | 9 => Some(2),
        7 | 11 => Some(4),
        _ => None,
    }
}

/// The most bytes that the innermost row of a transfer may have under swizzle `code`: 32 for 1, 64
/// for 2, 128 for 3 and for 4 to 6 (three more patterns over 128 bytes). Code 0, no swizzle, sets
/// no limit.
pub closed spec fn swizzle_bytes(code: u32) -> Option<u64> {
    if code == 0 {
        None
    } else if code == 1 {
        Some(32)
    } else if code == 2 {
        Some(64)
    } else {
        Some(128)
    }
}

/// The bytes from one element to the next along dimension `i`: the element's size for the innermost
/// dimension, else the dimension's stride.
pub closed spec fn step_bytes(m: MapAt, i: int) -> int {
    if i == 0 {
        match elem_bytes(m.elem) {
            Some(b) => b as int,
            None => 0,
        }
    } else {
        m.strides@[i - 1] as int
    }
}

/// Dimension `i` has a step above 0 if it has more than one element, and the address one step past
/// its last element fits in 64 bits.
pub closed spec fn dim_ends(m: MapAt, i: int) -> bool {
    &&& m.dims@[i] > 1 ==> step_bytes(m, i) > 0
    &&& m.addr + step_bytes(m, i) * m.dims@[i] <= u64::MAX
}

/// Of dimensions `i` and `j`, one lies entirely inside one step of the other. A dimension of one
/// element is apart from any other.
pub closed spec fn dims_apart(m: MapAt, i: int, j: int) -> bool {
    m.dims@[i] > 1 && m.dims@[j] > 1 ==> step_bytes(m, i) * m.dims@[i] <= step_bytes(m, j)
        || step_bytes(m, j) * m.dims@[j] <= step_bytes(m, i)
}

/// **No two elements share a byte**: of every two dimensions, one lies inside one step of the
/// other. The vendor header's text gives strides for dimensions in rising order. This requires the
/// same in any order, since a map may list a row before the heads inside it.
pub closed spec fn strides_ok(m: MapAt) -> bool {
    &&& forall|i: int| 0 <= i < m.dims@.len() ==> #[trigger] dim_ends(m, i)
    &&& forall|i: int, j: int| 0 <= i < j < m.dims@.len() ==> #[trigger] dims_apart(m, i, j)
}

/// The bytes from a map's address to the end of its last element, counting its first `n`
/// dimensions.
pub closed spec fn reach_bytes(m: MapAt, n: int) -> int
    decreases n,
{
    if n <= 0 {
        step_bytes(m, 0)
    } else {
        reach_bytes(m, n - 1) + (m.dims@[n - 1] - 1) * step_bytes(m, n - 1)
    }
}

/// **The end of a map's last element fits in 64 bits**: the map's address plus all the bytes that
/// it reaches, so no address inside it wraps.
pub closed spec fn ends_ok(m: MapAt) -> bool {
    m.addr + reach_bytes(m, m.dims@.len() as int) <= u64::MAX
}

/// **The driver may be asked to encode `m`**: the conditions of trust assumption
/// `cuda-tensormap-encode` and of the text above `cuTensorMapEncodeTiled` in the vendor's header
/// (cuda.h, CUDA 12.9; the codes are those of its enums), with no interleave and every element
/// stride 1. That header lets a dimension have 2^32 elements; the vendor's newer text says 2^31,
/// and so does this (the trust assumption names both).
pub closed spec fn encodable(m: MapAt) -> bool {
    &&& 1 <= m.dims@.len() <= 5 && m.tile@.len() == m.dims@.len() && m.strides@.len()
        == m.dims@.len() - 1
    &&& m.addr % 16 == 0
    &&& forall|i: int| 0 <= i < m.dims@.len() ==> 1 <= #[trigger] m.dims@[i] <= 0x8000_0000
    &&& forall|i: int|
        0 <= i < m.strides@.len() ==> #[trigger] m.strides@[i] % 16 == 0 && m.strides@[i]
            < 0x100_0000_0000
    &&& forall|i: int| 0 <= i < m.tile@.len() ==> 1 <= #[trigger] m.tile@[i] <= 256
    &&& m.swizzle <= 6 && m.l2 <= 3 && (m.fill == 0 || m.fill == 1 && m.elem != 0)
    &&& elem_bytes(m.elem) matches Some(b) && (m.tile@[0] * b) % 16 == 0 && (swizzle_bytes(
        m.swizzle,
    ) matches Some(most) ==> m.tile@[0] * b <= most)
    &&& strides_ok(m)
    &&& ends_ok(m)
}

/// The facts about an encodable map that the code writing the driver's request needs: how long its
/// lists are, and that each transfer size is 1 to 256.
pub proof fn lemma_encodable(m: MapAt)
    requires
        encodable(m),
    ensures
        1 <= m.dims@.len() <= 5 && m.tile@.len() == m.dims@.len() && m.strides@.len()
            == m.dims@.len() - 1,
        forall|i: int| 0 <= i < m.tile@.len() ==> 1 <= #[trigger] m.tile@[i] <= 256,
{
}

/// Whether every entry of `xs` is at least `lo`, at most `hi` and a multiple of `of`.
fn all_in(xs: &[u64], lo: u64, hi: u64, of: u64) -> (r: bool)
    requires
        of > 0,
    ensures
        r == forall|i: int|
            0 <= i < xs@.len() ==> lo <= #[trigger] xs@[i] <= hi && xs@[i] % of == 0,
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            of > 0,
            forall|k: int| 0 <= k < i ==> lo <= #[trigger] xs@[k] <= hi && xs@[k] % of == 0,
        decreases xs@.len() - i,
    {
        if xs[i] < lo || xs[i] > hi || xs[i] % of != 0 {
            assert(!(lo <= xs@[i as int] <= hi && xs@[i as int] % of == 0));
            return false;
        }
        i += 1;
    }
    true
}

/// `step_bytes`, where an element has `bytes` bytes.
fn step_of_dim(m: &MapAt, bytes: u64, i: usize) -> (r: u64)
    requires
        elem_bytes(m.elem) == Some(bytes),
        i < m.dims@.len() && m.strides@.len() == m.dims@.len() - 1,
    ensures
        r == step_bytes(*m, i as int),
{
    if i == 0 {
        bytes
    } else {
        m.strides[i - 1]
    }
}

/// Whether no two elements of `m` share a byte: exactly `strides_ok`, where an element has `bytes`
/// bytes.
fn check_strides(m: &MapAt, bytes: u64) -> (r: bool)
    requires
        elem_bytes(m.elem) == Some(bytes),
        m.dims@.len() > 0 && m.strides@.len() == m.dims@.len() - 1,
    ensures
        r == strides_ok(*m),
{
    let mut i: usize = 0;
    while i < m.dims.len()
        invariant
            i <= m.dims@.len() && m.strides@.len() == m.dims@.len() - 1 && elem_bytes(m.elem)
                == Some(bytes),
            forall|k: int| 0 <= k < i ==> #[trigger] dim_ends(*m, k),
            forall|k: int, l: int| 0 <= k < l < i ==> #[trigger] dims_apart(*m, k, l),
        decreases m.dims@.len() - i,
    {
        let (step, size) = (step_of_dim(m, bytes, i), m.dims[i]);
        let whole = match step.checked_mul(size) {
            Some(x) => x,
            None => {
                assert(!dim_ends(*m, i as int));
                return false;
            },
        };
        if (size > 1 && step == 0) || whole > u64::MAX - m.addr {
            assert(!dim_ends(*m, i as int));
            return false;
        }
        assert(dim_ends(*m, i as int));
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < m.dims@.len() && m.strides@.len() == m.dims@.len() - 1 && elem_bytes(
                    m.elem,
                ) == Some(bytes),
                step == step_bytes(*m, i as int) && size == m.dims@[i as int] && whole == step
                    * size,
                forall|k: int| 0 <= k < i ==> #[trigger] dim_ends(*m, k),
                forall|k: int| 0 <= k < j ==> #[trigger] dims_apart(*m, k, i as int),
            decreases i - j,
        {
            let (other, count) = (step_of_dim(m, bytes, j), m.dims[j]);
            assert(dim_ends(*m, j as int));
            let meet = size > 1 && count > 1 && whole > other && other * count > step;
            if meet {
                assert(!dims_apart(*m, j as int, i as int));
                return false;
            }
            assert(dims_apart(*m, j as int, i as int));
            j += 1;
        }
        i += 1;
    }
    true
}

/// Whether the end of `m` fits in 64 bits: exactly `ends_ok`, where an element has `bytes` bytes.
fn check_end(m: &MapAt, bytes: u64) -> (r: bool)
    requires
        elem_bytes(m.elem) == Some(bytes),
        m.dims@.len() > 0 && m.strides@.len() == m.dims@.len() - 1,
        forall|i: int| 0 <= i < m.dims@.len() ==> 1 <= #[trigger] m.dims@[i],
    ensures
        r == ends_ok(*m),
{
    let Some(first) = m.addr.checked_add(bytes) else {
        proof {
            lemma_reach_grows(*m, 0, m.dims@.len() as int);
        }
        return false;
    };
    let mut end = first;
    let mut i: usize = 0;
    while i < m.dims.len()
        invariant
            i <= m.dims@.len() && m.strides@.len() == m.dims@.len() - 1 && elem_bytes(m.elem)
                == Some(bytes),
            forall|k: int| 0 <= k < m.dims@.len() ==> 1 <= #[trigger] m.dims@[k],
            end == m.addr + reach_bytes(*m, i as int),
        decreases m.dims@.len() - i,
    {
        let (more, step) = (m.dims[i] - 1, step_of_dim(m, bytes, i));
        proof {
            lemma_reach_grows(*m, i + 1, m.dims@.len() as int);
            vstd::arithmetic::mul::lemma_mul_nonnegative(more as int, step as int);
        }
        let Some(bytes_more) = more.checked_mul(step) else {
            return false;
        };
        let Some(next) = end.checked_add(bytes_more) else {
            return false;
        };
        end = next;
        i += 1;
    }
    true
}

/// `reach_bytes` does not decrease when more dimensions are counted.
proof fn lemma_reach_grows(m: MapAt, i: int, n: int)
    requires
        0 <= i <= n <= m.dims@.len() && m.strides@.len() == m.dims@.len() - 1 && elem_bytes(
            m.elem,
        ) is Some,
        forall|k: int| 0 <= k < m.dims@.len() ==> 1 <= #[trigger] m.dims@[k],
    ensures
        reach_bytes(m, i) <= reach_bytes(m, n),
    decreases n - i,
{
    if i < n {
        lemma_reach_grows(m, i, n - 1);
        vstd::arithmetic::mul::lemma_mul_nonnegative(m.dims@[n - 1] - 1, step_bytes(m, n - 1));
    }
}

/// **The check before the driver's encoder**: exactly `encodable`.
pub fn check_map(m: &MapAt) -> (r: bool)
    ensures
        r == encodable(*m),
{
    let rank = m.dims.len();
    if rank < 1 || rank > 5 || m.tile.len() != rank || m.strides.len() != rank - 1 {
        return false;
    }
    let bytes: u64 = match m.elem {
        0 => 1,
        6 | 9 => 2,
        7 | 11 => 4,
        _ => return false,
    };
    let span: u64 = match m.swizzle {
        // No limit in effect: a row has at most 256 elements of 4 bytes.
        0 => 1024,
        1 => 32,
        2 => 64,
        _ => 128,
    };
    let step: u64 = 16;
    let sizes = all_in(m.dims.as_slice(), 1, 0x8000_0000, 1) && all_in(
        m.tile.as_slice(),
        1,
        256,
        1,
    );
    if !sizes || !all_in(m.strides.as_slice(), 0, 0xff_ffff_ffff, step) {
        proof {
            assert(encodable(*m) ==> forall|i: int|
                0 <= i < m.dims@.len() ==> #[trigger] m.dims@[i] % 1 == 0);
        }
        return false;
    }
    assert(1 <= m.tile@[0] <= 256);
    let row = m.tile[0] * bytes;
    m.addr % 16 == 0 && row % 16 == 0 && row <= span && m.swizzle <= 6 && m.l2 <= 3 && (m.fill == 0
        || m.fill == 1 && m.elem != 0) && check_strides(m, bytes) && check_end(m, bytes)
}

/// `xs` are the sizes that the indices `at` name: entry `i` is size `at[i]` of `sizes`.
pub closed spec fn named(xs: Seq<u64>, at: Seq<u32>, sizes: Seq<u64>) -> bool {
    xs.len() == at.len() && forall|i: int|
        0 <= i < at.len() ==> Some(#[trigger] xs[i]) == entry(sizes, at[i])
}

/// The sizes that the indices `at` name; `None` when one of them is out of range.
fn named_of(at: &[u32], sizes: &[u64]) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(x) ==> named(x@, at@, sizes@),
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len() && out@.len() == i,
            forall|k: int| 0 <= k < i ==> Some(#[trigger] out@[k]) == entry(sizes@, at@[k]),
        decreases at@.len() - i,
    {
        match entry_of(sizes, at[i]) {
            Some(x) => out.push(x),
            None => return None,
        }
        i += 1;
    }
    Some(out)
}

/// **Map `m` at one launch**: made from address `addr`, with the launch's `sizes` ([`sizes_of`]).
/// `None` when it names a size that is not there, or when the driver may not be asked to encode it.
pub fn map_at(m: &Map, sizes: &[u64], addr: u64) -> (r: Option<MapAt>)
    ensures
        r matches Some(x) ==> {
            &&& encodable(x) && x.addr == addr
            &&& named(x.dims@, m.dims@, sizes@) && named(x.strides@, m.strides@, sizes@) && named(
                x.tile@,
                m.tile@,
                sizes@,
            )
            &&& x.elem == m.elem && x.swizzle == m.swizzle && x.l2 == m.l2 && x.fill == m.fill
        },
{
    let dims = named_of(m.dims.as_slice(), sizes)?;
    let strides = named_of(m.strides.as_slice(), sizes)?;
    let tile = named_of(m.tile.as_slice(), sizes)?;
    let x = MapAt {
        addr,
        elem: m.elem,
        dims,
        strides,
        tile,
        swizzle: m.swizzle,
        l2: m.l2,
        fill: m.fill,
    };
    if check_map(&x) {
        Some(x)
    } else {
        None
    }
}

// ---------------------------------------------------------------- The parameters of a kernel that
// are passed by value
/// **One parameter passed by value**: a struct, or a tensor map alone.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ByValue {
    /// Its index among the kernel's parameters.
    pub param: u32,
    /// Its bytes.
    pub fields: StructBytes,
    /// The steps that compute the sizes of its tensor maps.
    pub steps: Vec<SizeExpr>,
    /// Its tensor maps, one for each [`Holds::Map`], in the order of their bytes.
    pub maps: Vec<Map>,
}

/// The contents of a [`Map`], with its lists as sequences, for specifications.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by specifications only"))]
pub struct MapView {
    /// [`Map::elem`], [`Map::swizzle`], [`Map::l2`] and [`Map::fill`].
    pub codes: (u32, u32, u32, u32),
    /// [`Map::dims`], [`Map::strides`] and [`Map::tile`].
    pub sizes: (Seq<u32>, Seq<u32>, Seq<u32>),
    /// [`Map::written`].
    pub written: bool,
}

/// The contents of a [`ByValue`], with its lists as sequences, for specifications.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by specifications only"))]
pub struct ByValueView {
    /// [`ByValue::param`].
    pub param: u32,
    /// [`StructBytes::bytes`].
    pub bytes: u32,
    /// [`StructBytes::spans`].
    pub spans: Seq<ByteRun>,
    /// [`ByValue::steps`].
    pub steps: Seq<SizeExpr>,
    /// [`ByValue::maps`].
    pub maps: Seq<MapView>,
}

/// The contents of `m`.
pub closed spec fn map_view(m: Map) -> MapView {
    MapView {
        codes: (m.elem, m.swizzle, m.l2, m.fill),
        sizes: (m.dims@, m.strides@, m.tile@),
        written: m.written,
    }
}

/// The contents of `b`.
pub closed spec fn by_value_view(b: ByValue) -> ByValueView {
    ByValueView {
        param: b.param,
        bytes: b.fields.bytes,
        spans: b.fields.spans@,
        steps: b.steps@,
        maps: b.maps@.map_values(|m: Map| map_view(m)),
    }
}

/// The contents of each of the parameters `l`.
pub closed spec fn layout_view(l: Seq<ByValue>) -> Seq<ByValueView> {
    l.map_values(|b: ByValue| by_value_view(b))
}

/// `layout_view` keeps the number of parameters, and each parameter's runs and number of maps.
pub proof fn lemma_view_of(l: Seq<ByValue>)
    ensures
        layout_view(l).len() == l.len(),
        forall|i: int|
            0 <= i < l.len() ==> (#[trigger] layout_view(l)[i]).spans == l[i].fields.spans@
                && layout_view(l)[i].maps.len() == l[i].maps@.len(),
{
}

/// Pushing a parameter without tensor maps pushes its contents onto the view.
pub proof fn lemma_layout_view_push(l: Seq<ByValue>, b: ByValue)
    requires
        b.steps@.len() == 0 && b.maps@.len() == 0,
    ensures
        layout_view(l.push(b)) == layout_view(l).push(
            ByValueView {
                param: b.param,
                bytes: b.fields.bytes,
                spans: b.fields.spans@,
                steps: Seq::empty(),
                maps: Seq::empty(),
            },
        ),
{
    assert(b.steps@ =~= Seq::empty());
    assert(b.maps@.map_values(|m: Map| map_view(m)) =~= Seq::empty());
    assert(layout_view(l.push(b)) =~= layout_view(l).push(by_value_view(b)));
}

/// The view of an empty list is empty.
pub proof fn lemma_layout_view_empty()
    ensures
        layout_view(Seq::empty()) == Seq::<ByValueView>::empty(),
{
    assert(layout_view(Seq::empty()) =~= Seq::<ByValueView>::empty());
}

/// A copy of the maps, with the same contents.
fn copy_maps(ms: &[Map]) -> (r: Vec<Map>)
    ensures
        r@.map_values(|m: Map| map_view(m)) == ms@.map_values(|m: Map| map_view(m)),
{
    let mut out: Vec<Map> = Vec::new();
    let mut i: usize = 0;
    while i < ms.len()
        invariant
            i <= ms@.len() && out@.len() == i,
            forall|k: int| 0 <= k < i ==> map_view(#[trigger] out@[k]) == map_view(ms@[k]),
        decreases ms@.len() - i,
    {
        let m = &ms[i];
        out.push(
            Map {
                elem: m.elem,
                dims: slice_to_vec(m.dims.as_slice()),
                strides: slice_to_vec(m.strides.as_slice()),
                tile: slice_to_vec(m.tile.as_slice()),
                swizzle: m.swizzle,
                l2: m.l2,
                fill: m.fill,
                written: m.written,
            },
        );
        i += 1;
    }
    assert(out@.map_values(|m: Map| map_view(m)) =~= ms@.map_values(|m: Map| map_view(m)));
    out
}

/// A copy of the parameters, with the same contents: each device, and each call, has its own.
pub fn copy_layout(l: &[ByValue]) -> (r: Vec<ByValue>)
    ensures
        layout_view(r@) == layout_view(l@),
{
    let mut out: Vec<ByValue> = Vec::new();
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && out@.len() == i,
            forall|k: int| 0 <= k < i ==> by_value_view(#[trigger] out@[k]) == by_value_view(l@[k]),
        decreases l@.len() - i,
    {
        let b = &l[i];
        let fields = StructBytes {
            bytes: b.fields.bytes,
            spans: slice_to_vec(b.fields.spans.as_slice()),
        };
        out.push(
            ByValue {
                param: b.param,
                fields,
                steps: slice_to_vec(b.steps.as_slice()),
                maps: copy_maps(b.maps.as_slice()),
            },
        );
        i += 1;
    }
    assert(layout_view(out@) =~= layout_view(l@));
    out
}

/// How many of the first `n` spans hold a tensor map.
pub closed spec fn maps_in(spans: Seq<ByteRun>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        maps_in(spans, n - 1) + if spans[n - 1].run is Map {
            1nat
        } else {
            0nat
        }
    }
}

/// Parameter `b` is complete: its spans cover its bytes (`struct_ok`), and it describes as many
/// maps as its spans hold.
pub closed spec fn by_value_ok(b: ByValue) -> bool {
    struct_ok(b.fields) && b.maps@.len() == maps_in(b.fields.spans@, b.fields.spans@.len() as int)
}

/// **The parameters passed by value fit the kernel**: `sizes` are the bytes of all its parameters,
/// as the compiled kernel records them. Each entry is complete and has its parameter's size, and
/// the entries are in the order of the parameters, each parameter at most once.
pub closed spec fn layout_ok(l: Seq<ByValue>, sizes: Seq<usize>) -> bool {
    &&& forall|i: int|
        0 <= i < l.len() ==> by_value_ok(#[trigger] l[i]) && l[i].param < sizes.len()
            && sizes[l[i].param as int] == l[i].fields.bytes
    &&& forall|i: int| 0 < i < l.len() ==> #[trigger] param_before(l, i)
}

/// The entry before entry `i` is for an earlier parameter.
pub closed spec fn param_before(l: Seq<ByValue>, i: int) -> bool {
    l[i - 1].param < l[i].param
}

/// How many spans hold a tensor map.
fn count_maps(spans: &[ByteRun]) -> (r: usize)
    ensures
        r == maps_in(spans@, spans@.len() as int),
{
    let mut n: usize = 0;
    let mut i: usize = 0;
    while i < spans.len()
        invariant
            i <= spans@.len() && n <= i && n == maps_in(spans@, i as int),
        decreases spans@.len() - i,
    {
        if matches!(spans[i].run, Holds::Map) {
            n += 1;
        }
        i += 1;
    }
    n
}

/// Whether parameter `b` is complete: exactly `by_value_ok`.
pub fn check_by_value(b: &ByValue) -> (r: bool)
    ensures
        r == by_value_ok(*b),
{
    check_struct(&b.fields) && b.maps.len() == count_maps(b.fields.spans.as_slice())
}

/// **The check at device initialization**: exactly `layout_ok`.
pub fn check_layout(l: &[ByValue], sizes: &[usize]) -> (r: bool)
    ensures
        r == layout_ok(l@, sizes@),
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|k: int|
                0 <= k < i ==> by_value_ok(#[trigger] l@[k]) && l@[k].param < sizes@.len()
                    && sizes@[l@[k].param as int] == l@[k].fields.bytes,
            forall|k: int| 0 < k < i ==> #[trigger] param_before(l@, k),
        decreases l@.len() - i,
    {
        let b = &l[i];
        let whole = (b.param as usize) < sizes.len() && sizes[b.param as usize]
            == b.fields.bytes as usize;
        if !whole || !check_by_value(b) {
            return false;
        }
        if i > 0 && l[i - 1].param >= b.param {
            assert(!param_before(l@, i as int));
            return false;
        }
        i += 1;
    }
    true
}

/// What the contents of a tensor map are, field by field.
pub(crate) proof fn lemma_map_said(m: Map)
    ensures
        map_view(m).codes == (m.elem, m.swizzle, m.l2, m.fill),
        map_view(m).sizes == (m.dims@, m.strides@, m.tile@),
        map_view(m).written == m.written,
{
}

/// What the contents of parameter `i` of `l` are, field by field.
pub(crate) proof fn lemma_layout_said(l: Seq<ByValue>, i: int)
    requires
        0 <= i < l.len(),
    ensures
        layout_view(l)[i] == by_value_view(l[i]),
        by_value_view(l[i]).param == l[i].param && by_value_view(l[i]).bytes == l[i].fields.bytes,
        by_value_view(l[i]).spans == l[i].fields.spans@ && by_value_view(l[i]).steps == l[i].steps@,
        by_value_view(l[i]).maps.len() == l[i].maps@.len(),
        forall|j: int|
            0 <= j < l[i].maps@.len() ==> #[trigger] by_value_view(l[i]).maps[j] == map_view(
                l[i].maps@[j],
            ),
{
}

} // verus!

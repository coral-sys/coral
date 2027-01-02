//! **The definitions: how each buffer of one logical device lies on the chips.** From one cell to
//! a whole target:
//!
//! - [`StretchLayout`]: a cell's number in digits. One digit says which chips have it, each other
//!   one is a dimension of a chip's array.
//! - `part`: the bytes of a chip's array; `agree`: the chips have what the one device has.
//! - [`BufferLayout`]: a buffer, as equal blocks of one or more stretches, each with its layout.
//! - [`Layout`]: all buffers of a target that last, each with its kind; [`BlockLayout`]: where the
//!   tables of a step stand in its block.
//!
//! **A matrix cut by its rows** has the digits `[8, 1792, 4096]`, and the first is the chips'; by
//! its columns `[4096, 8, 1792]`; pages dealt out by their numbers `[2560, 8, 256, 576]`, for page
//! `8 p + c` is page `p` of chip `c`. These three are one form.
//!
//! **The chips' digit has the range 1, 2, 4 or 8.** With 8 each chip has a part of its own; with 1
//! each has the whole; with 2 or 4 each part is on 4 or 2 chips in a row, for a buffer with fewer
//! parts than there are chips. The digit stands in the number of cells, so nothing is ever cut
//! that its range does not divide.
//!
//! **Nobody says where a stretch begins:** it begins where the one before it ends. So two that
//! share a byte, or a byte in no stretch, cannot be written down; what can be wrong is a length,
//! and then the whole is not as long as its buffer.
//!
//! The bodies of these definitions are visible only in this module and the modules in it: other
//! crates use the lemmas.
pub mod across;
pub mod apart;
pub mod buffer;
pub mod cell;
pub mod each_byte;
pub mod even;
mod kind;
pub mod length;
pub mod part;
pub mod places;
pub mod plain;
mod products;
pub mod running;
mod running_lemmas;
pub mod same;
pub mod same_place;
pub mod steps;
pub mod target;
pub mod whole;

pub use coral_tpu_words::shapes::Element;
pub use kind::BufferKind;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, volume, width};
use vstd::prelude::*;

verus! {

// ---- Places
/// No dimension is empty.
pub closed spec fn all_some(s: Seq<u64>) -> bool {
    forall|d: int| 0 <= d < s.len() ==> 0 < #[trigger] s[d]
}

/// By how much the number grows with one more in dimension `k`.
pub closed spec fn weight(s: Seq<u64>, k: int) -> int
    decreases s.len(),
{
    if s.len() == 0 || k >= s.len() - 1 {
        1
    } else {
        weight(s.drop_last(), k) * s.last()
    }
}

// ---- Where a cell lies
/// How many chips there are. This crate supports this number alone.
pub const CHIPS: usize = 8;

/// **How one stretch of a buffer lies on the chips**, most often the whole of it.
///
/// Where the definitions below say buffer, they mean this stretch of it ([`BufferLayout`]).
#[derive(Clone, PartialEq, Eq)]
pub struct StretchLayout {
    /// What its cells are, as the program's text has them: whole numbers where they are only moved.
    pub element: Element,
    /// The ranges of the digits of a cell's number, in the buffer's own order, the slowest first.
    pub digits: Vec<u64>,
    /// The chips' digit: which part of the buffer a chip has. Of range 1: each has the whole.
    pub chip: usize,
    /// The dimensions of a chip's array: each is one digit, or has length 1.
    pub array: Vec<Option<usize>>,
}

/// Digit `i` is dimension `g` of the array.
pub closed spec fn stands(l: StretchLayout, g: int, i: int) -> bool {
    0 <= g < l.array@.len() && l.array@[g] == Some(i as usize) && 0 <= i <= usize::MAX
}

/// Digit `i` is the chips'.
pub closed spec fn is_chip(l: StretchLayout, i: int) -> bool {
    l.chip == i
}

/// Digit `i` is the chips', or some dimension of the array.
pub closed spec fn placed(l: StretchLayout, i: int) -> bool {
    is_chip(l, i) || exists|g: int| stands(l, g, i)
}

/// **The layout is a right one**: no digit is empty, the chips' has a range that divides their
/// number, and each other digit is just one dimension of the array.
#[verifier::opaque]
pub closed spec fn fits(l: StretchLayout) -> bool {
    &&& all_some(l.digits@)
    &&& l.chip < l.digits@.len() && CHIPS as int % l.digits@[l.chip as int] as int == 0
    &&& forall|g: int, i: int| #[trigger] stands(l, g, i) ==> i < l.digits@.len() && !is_chip(l, i)
    &&& forall|g: int, h: int, i: int| #[trigger]
        stands(l, g, i) && #[trigger] stands(l, h, i) ==> g == h
    &&& forall|i: int| 0 <= i < l.digits@.len() ==> #[trigger] placed(l, i)
}

/// The lengths of a chip's array.
pub closed spec fn shape(l: StretchLayout) -> Seq<u64> {
    Seq::new(
        l.array@.len(),
        |g: int|
            match l.array@[g] {
                Some(i) => l.digits@[i as int],
                None => 1,
            },
    )
}

/// **Which part chip `c` has.** As many chips in a row have the same as the parts are fewer than
/// the chips.
pub closed spec fn share(l: StretchLayout, c: int) -> int {
    c / (CHIPS as int / l.digits@[l.chip as int] as int)
}

/// The cells of the buffer.
pub closed spec fn cells(l: StretchLayout) -> int {
    volume(l.digits@)
}

/// **The part that has cell `n`.** Who has the part has the cell.
#[verifier::opaque]
pub closed spec fn part_with(l: StretchLayout, n: int) -> int {
    unflat(l.digits@, n)[l.chip as int]
}

/// **Chip `c` has cell `n`.**
pub closed spec fn has(l: StretchLayout, c: int, n: int) -> bool {
    0 <= c < CHIPS && 0 <= n < cells(l) && share(l, c) == part_with(l, n)
}

/// **Where cell `n` lies in the array of a chip that has it.**
#[verifier::opaque]
pub closed spec fn place_in_array(l: StretchLayout, n: int) -> Seq<int> {
    Seq::new(
        l.array@.len(),
        |g: int|
            match l.array@[g] {
                Some(i) => unflat(l.digits@, n)[i as int],
                None => 0,
            },
    )
}

/// The dimension that digit `i` is: the last one that says so, and 0 if none does.
pub closed spec fn dimension_of(array: Seq<Option<usize>>, i: int) -> int
    decreases array.len(),
{
    if array.len() == 0 {
        0
    } else if array.last() == Some(i as usize) {
        array.len() - 1
    } else {
        dimension_of(array.drop_last(), i)
    }
}

/// The digits of the cell that chip `c` has at place `y`.
pub closed spec fn digits_at(l: StretchLayout, c: int, y: Seq<int>) -> Seq<int> {
    Seq::new(
        l.digits@.len(),
        |i: int|
            if is_chip(l, i) {
                share(l, c)
            } else {
                y[dimension_of(l.array@, i)]
            },
    )
}

/// **The cell that chip `c` has at place `y`.**
#[verifier::opaque]
pub closed spec fn cell_at(l: StretchLayout, c: int, y: Seq<int>) -> int {
    flat(l.digits@, digits_at(l, c, y))
}

// ---- The bytes of a part
/// The array that one chip has.
pub ghost struct ChipArray {
    /// Its bytes.
    pub bytes: Seq<u8>,
}

/// The arrays of one stretch.
pub ghost struct StretchArrays {
    /// One for each chip, in the chips' order.
    pub chips: Seq<ChipArray>,
}

/// The bytes of one element.
pub closed spec fn wide(l: StretchLayout) -> int {
    width(l.element) as int
}

/// The bytes of the buffer.
pub closed spec fn buffer_bytes(l: StretchLayout) -> int {
    wide(l) * cells(l)
}

/// The bytes of a chip's array.
pub closed spec fn array_bytes(l: StretchLayout) -> int {
    wide(l) * volume(shape(l))
}

/// Byte `b` of chip `c`'s array is this byte of the buffer.
pub closed spec fn byte_at(l: StretchLayout, c: int, b: int) -> int {
    wide(l) * cell_at(l, c, unflat(shape(l), b / wide(l))) + b % wide(l)
}

/// **The array that chip `c` has of a buffer with these bytes.**
#[verifier::opaque]
pub closed spec fn part(l: StretchLayout, c: int, bytes: Seq<u8>) -> Seq<u8> {
    Seq::new(array_bytes(l) as nat, |b: int| bytes[byte_at(l, c, b)])
}

/// **The chips have what the one device has** in this buffer.
#[verifier::opaque]
pub closed spec fn agree(l: StretchLayout, bytes: Seq<u8>, chips: Seq<ChipArray>) -> bool {
    &&& chips.len() == CHIPS
    &&& forall|c: int| 0 <= c < CHIPS ==> (#[trigger] chips[c]).bytes == part(l, c, bytes)
}

/// Element `n` of an array of elements of `w` bytes.
pub closed spec fn element(bytes: Seq<u8>, w: int, n: int) -> Seq<u8> {
    bytes.subrange(w * n, w * n + w)
}

/// Chip `c` has at place `y` the element that the buffer has at that cell.
pub closed spec fn same_element(
    l: StretchLayout,
    bytes: Seq<u8>,
    chips: Seq<ChipArray>,
    c: int,
    y: Seq<int>,
) -> bool {
    element(chips[c].bytes, wide(l), flat(shape(l), y)) == element(bytes, wide(l), cell_at(l, c, y))
}

/// **Each chip has the right element at each place.**
pub closed spec fn by_element(l: StretchLayout, bytes: Seq<u8>, chips: Seq<ChipArray>) -> bool {
    &&& chips.len() == CHIPS
    &&& forall|c: int| 0 <= c < CHIPS ==> (#[trigger] chips[c]).bytes.len() == array_bytes(l)
    &&& forall|c: int, y: Seq<int>|
        0 <= c < CHIPS && inside(shape(l), y) ==> #[trigger] same_element(l, bytes, chips, c, y)
}

/// As many zeros.
pub closed spec fn zeros(n: int) -> Seq<u8> {
    Seq::new(n as nat, |b: int| 0u8)
}

// ---- A whole buffer
/// **How a whole buffer lies on the chips.**
#[derive(Clone, PartialEq, Eq)]
pub struct BufferLayout {
    /// How many equal blocks it has.
    pub blocks: u64,
    /// The stretches of a block, in their order. What one says, it says of all blocks together.
    pub stretches: Vec<StretchLayout>,
}

/// The bytes that a stretch has in each block.
pub closed spec fn bytes_each(l: StretchLayout, blocks: int) -> int {
    wide(l) * (cells(l) / blocks)
}

/// The byte of a block where stretch `k` begins. The last one ends where the next would begin.
pub closed spec fn begins(b: BufferLayout, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        begins(b, k - 1) + bytes_each(b.stretches@[k - 1], b.blocks as int)
    }
}

/// The bytes of a block.
pub closed spec fn block_bytes(b: BufferLayout) -> int {
    begins(b, b.stretches@.len() as int)
}

/// The bytes of the buffer.
pub closed spec fn all_bytes(b: BufferLayout) -> int {
    b.blocks * block_bytes(b)
}

/// There is a stretch; the layout of each fits, and it has the same number of whole cells in each
/// block. Alone this does not say that the buffer is covered: see `as_long_as`.
#[verifier::opaque]
pub closed spec fn all_fit(b: BufferLayout) -> bool {
    &&& 0 < b.blocks
    &&& 0 < b.stretches@.len()
    &&& forall|k: int|
        0 <= k < b.stretches@.len() ==> fits(#[trigger] b.stretches@[k]) && cells(b.stretches@[k])
            % (b.blocks as int) == 0
}

/// **It is right for a buffer of so many bytes**: as long as the buffer, so each byte of it lies
/// somewhere.
pub closed spec fn as_long_as(b: BufferLayout, bytes: int) -> bool {
    all_fit(b) && all_bytes(b) == bytes
}

/// Stretch `k` has a byte `m`, counted over all blocks.
pub closed spec fn has_byte(b: BufferLayout, k: int, m: int) -> bool {
    0 <= k < b.stretches@.len() && 0 <= m < buffer_bytes(b.stretches@[k])
}

/// Byte `n` of the buffer is a byte of some stretch.
pub closed spec fn is_in_some_stretch(b: BufferLayout, n: int) -> bool {
    exists|k: int, m: int| #[trigger] has_byte(b, k, m) && byte_in(b, k, m) == n
}

/// **Where byte `m` of stretch `k` stands in the buffer**: in which block, and where there.
#[verifier::opaque]
pub closed spec fn byte_in(b: BufferLayout, k: int, m: int) -> int {
    let each = bytes_each(b.stretches@[k], b.blocks as int);
    (m / each) * block_bytes(b) + begins(b, k) + m % each
}

/// The bytes of stretch `k`, block behind block.
#[verifier::opaque]
pub closed spec fn stretch(b: BufferLayout, k: int, bytes: Seq<u8>) -> Seq<u8> {
    Seq::new(buffer_bytes(b.stretches@[k]) as nat, |m: int| bytes[byte_in(b, k, m)])
}

/// **The array that chip `c` has of stretch `k`.**
pub closed spec fn part_in(b: BufferLayout, k: int, c: int, bytes: Seq<u8>) -> Seq<u8> {
    part(b.stretches@[k], c, stretch(b, k, bytes))
}

/// **The chips have what the one device has** in the whole buffer: `arrays[k].chips[c]` is chip
/// `c`'s of stretch `k`.
#[verifier::opaque]
pub closed spec fn all_agree(b: BufferLayout, bytes: Seq<u8>, arrays: Seq<StretchArrays>) -> bool {
    &&& bytes.len() == all_bytes(b)
    &&& arrays.len() == b.stretches@.len()
    &&& forall|k: int|
        0 <= k < b.stretches@.len() ==> agree(
            b.stretches@[k],
            stretch(b, k, bytes),
            (#[trigger] arrays[k]).chips,
        )
}

// ---- A place as a sum of steps
/// The bytes from one value of digit `i` to the next.
pub closed spec fn step_of(l: StretchLayout, i: int) -> int {
    wide(l) * weight(l.digits@, i)
}

/// The bytes from one part's element to the next part's.
pub closed spec fn chip_step(l: StretchLayout) -> int {
    step_of(l, l.chip as int)
}

/// The bytes from one index of dimension `g` to the next.
pub closed spec fn steps(l: StretchLayout) -> Seq<int> {
    Seq::new(
        l.array@.len(),
        |g: int|
            match l.array@[g] {
                Some(i) => step_of(l, i as int),
                None => 0,
            },
    )
}

/// `y[0] s[0] + y[1] s[1] + ..`, of the first `n`.
pub closed spec fn stepped(s: Seq<int>, y: Seq<int>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        stepped(s, y, n - 1) + y[n - 1] * s[n - 1]
    }
}

// ---- All buffers of a target
/// A buffer of the plan that lasts from program to program.
#[derive(Clone, PartialEq, Eq)]
pub struct Lasting {
    /// Its name in the target. Its number in a plan may be another one in each plan.
    pub name: u64,
    /// How it lies, stretch by stretch. An argument of a program names the buffer and the stretch.
    pub buffer_layout: BufferLayout,
    /// What becomes of its arrays.
    pub kind: BufferKind,
}

/// **The one layout of a target**, for all its programs.
#[derive(Clone, PartialEq, Eq)]
pub struct Layout {
    /// Each buffer that lasts, once.
    pub lasting: Vec<Lasting>,
}

/// Entry `k` has the name `b`.
pub closed spec fn is_entry(t: Layout, k: int, b: int) -> bool {
    0 <= k < t.lasting@.len() && t.lasting@[k].name == b
}

/// Each buffer stands once, and lies somewhere.
#[verifier::opaque]
pub closed spec fn layout_right(t: Layout) -> bool {
    &&& forall|k: int|
        0 <= k < t.lasting@.len() ==> all_fit((#[trigger] t.lasting@[k]).buffer_layout)
    &&& forall|j: int, k: int, b: int| #[trigger]
        is_entry(t, j, b) && #[trigger] is_entry(t, k, b) ==> j == k
}

/// **Nothing that is read from outside a program is nowhere**, and none of it is a weight.
#[verifier::opaque]
pub closed spec fn read_outside_is_there(t: Layout, outside: Set<int>) -> bool {
    forall|b: int| #[trigger]
        outside.contains(b) ==> exists|k: int| #[trigger]
            is_entry(t, k, b) && !(t.lasting@[k].kind is Weight)
}

/// A table of a step: a copy of bytes of the plan into the block. It is whole and alike on each
/// chip. Every place in it is counted in BYTES. A 64-bit whole number is two of 32 bits, the low
/// one first, as its bytes stand on the host: how a program reads them is not said here.
#[derive(Clone, PartialEq, Eq)]
pub struct BlockTableLayout {
    /// Its buffer in the plan: most often one for all tables of a step.
    pub buffer: u64,
    /// Its first byte in that buffer.
    pub from: u64,
    /// How many bytes it has.
    pub bytes: u64,
    /// Its first byte in the block.
    pub at: u64,
    /// Its elements, as the plan has them.
    pub element: Element,
    /// Its lengths, as many rows as this program reads.
    pub shape: Vec<u64>,
    /// It is a page table: its rows stay from step to step, and the host uploads the changed ones
    /// alone. Any other table is the step's own, and is written whole before each step.
    pub kept: bool,
}

/// A parameter of the plan that stands in no table, such as the place of stored image features: one
/// machine word of 32 bits, out of the launch's own parameters.
#[derive(Clone, PartialEq, Eq)]
pub struct BlockWord {
    /// The parameter's number in the plan.
    pub parameter: u64,
    /// Its first byte in the block.
    pub at: u64,
}

/// **What stands where in a program's block.** One for each program.
#[derive(Clone, PartialEq, Eq)]
pub struct BlockLayout {
    /// The bytes of the block.
    pub bytes: u64,
    /// The tables, in the order of the program's text.
    pub tables: Vec<BlockTableLayout>,
    /// The parameters, in that order too.
    pub words: Vec<BlockWord>,
}

/// The first byte of piece `k` of the block, and how many bytes it has: the tables, then the words.
pub closed spec fn piece_of(b: BlockLayout, k: int) -> (int, int) {
    if k < b.tables@.len() {
        (b.tables@[k].at as int, b.tables@[k].bytes as int)
    } else {
        (b.words@[k - b.tables@.len()].at as int, 4)
    }
}

/// How many pieces a block has.
pub closed spec fn pieces(b: BlockLayout) -> int {
    b.tables@.len() as int + b.words@.len() as int
}

/// A table has the bytes of its elements.
pub closed spec fn has_its_bytes(t: BlockTableLayout) -> bool {
    t.bytes == width(t.element) * volume(t.shape@)
}

/// Two pieces share no byte.
pub closed spec fn apart(p: (int, int), q: (int, int)) -> bool {
    p.0 + p.1 <= q.0 || q.0 + q.1 <= p.0
}

/// **Each piece lies inside the block, no two share a byte, and each table has the bytes of its
/// elements.**
#[verifier::opaque]
pub closed spec fn block_right(b: BlockLayout) -> bool {
    &&& forall|k: int| 0 <= k < b.tables@.len() ==> has_its_bytes(#[trigger] b.tables@[k])
    &&& forall|k: int|
        0 <= k < pieces(b) ==> (#[trigger] piece_of(b, k)).0 + piece_of(b, k).1 <= b.bytes
    &&& forall|j: int, k: int|
        0 <= j < k < pieces(b) ==> apart(#[trigger] piece_of(b, j), #[trigger] piece_of(b, k))
}

// ---- Runs
/// The same numbers, as the lemmas have a place.
pub closed spec fn ints(v: Seq<u64>) -> Seq<int> {
    Seq::new(v.len(), |d: int| v[d] as int)
}

/// The array's last dimension is the buffer's last digit: neighbours there are neighbours here.
pub closed spec fn runs_on(l: StretchLayout) -> bool {
    0 < l.array@.len() && 0 < l.digits@.len() && stands(l, l.array@.len() - 1, l.digits@.len() - 1)
}

// ---- Two layouts are one
/// Two layouts of a stretch are equal: every field is.
pub closed spec fn same_stretch_layout(a: StretchLayout, b: StretchLayout) -> bool {
    &&& a.element == b.element
    &&& a.digits@ == b.digits@
    &&& a.chip == b.chip
    &&& a.array@ == b.array@
}

/// Two lasting buffers are one: name, kind and stretches.
pub closed spec fn same_lasting(a: Lasting, b: Lasting) -> bool {
    &&& a.name == b.name
    &&& a.kind == b.kind
    &&& a.buffer_layout.blocks == b.buffer_layout.blocks
    &&& a.buffer_layout.stretches@.len() == b.buffer_layout.stretches@.len()
    &&& forall|k: int|
        0 <= k < a.buffer_layout.stretches@.len() ==> same_stretch_layout(
            #[trigger] a.buffer_layout.stretches@[k],
            #[trigger] b.buffer_layout.stretches@[k],
        )
}

/// **Two layouts are one**, buffer by buffer, in one order.
pub closed spec fn same(a: Layout, b: Layout) -> bool {
    &&& a.lasting@.len() == b.lasting@.len()
    &&& forall|k: int|
        0 <= k < a.lasting@.len() ==> same_lasting(
            #[trigger] a.lasting@[k],
            #[trigger] b.lasting@[k],
        )
}

} // verus!

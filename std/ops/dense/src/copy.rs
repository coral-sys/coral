//! Operators that only move elements: `lookup`, `slice`, `repeat-slice` and `concat`. Only the
//! exact result is acceptable.
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, row};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- lookup
/// `coral/lookup`. Words: places, rows, width. Inputs: `places` row numbers; a table of `rows` rows
/// of `width`. The result has the named row at each place, and a row of zeros for a number outside
/// the table (a negative one stands for "no choice"). If any row number is not whole, the operator
/// has no value.
pub struct Lookup;

/// `x` is the whole number `n`.
// verus-lint: allow(no-new-open-spec): a whole number held as a real
pub open spec fn is_whole(x: real, n: int) -> bool {
    x == n as real
}

/// A whole number is its own floor.
pub proof fn lemma_whole(x: real, a: int)
    requires
        x == a as real,
    ensures
        x.floor() == a,
        is_whole(x, x.floor()),
{
}

/// Row `x` of `table`, or a row of zeros where `x` is outside the table.
// verus-lint: allow(no-new-open-spec): the meaning of `lookup` at one place
pub open spec fn table_row(table: Tensor, rows: nat, width: nat, x: real) -> Tensor {
    let n = x.floor();
    if 0 <= n < rows {
        row(table, width, n as nat)
    } else {
        zero_tensor(width)
    }
}

/// The value of `lookup`.
#[verifier::opaque]
pub open spec fn lookup_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (places, rows, width) = (w[0], w[1], w[2]);
    if single(ins, 2) && ins[0][0].len() == places && ins[1][0].len() == rows * width && (forall|
        p: int,
    |
        0 <= p < places ==> is_whole(#[trigger] ins[0][0][p], ins[0][0][p].floor())) {
        Some(by_row(places, width, |p: nat| table_row(ins[1][0], rows, width, ins[0][0][p as int])))
    } else {
        None
    }
}

impl Named for Lookup {
    open spec fn id() -> Seq<char> {
        "coral/lookup"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/lookup"
    }
}

impl OpSpec for Lookup {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x36,
            0x66,
            0xa6,
            0xe3,
            0x85,
            0x4a,
            0x75,
            0xa1,
            0x2a,
            0x84,
            0x8e,
            0xba,
            0x6d,
            0xc0,
            0xfe,
            0xd2,
            0xdb,
            0xa6,
            0xca,
            0xaa,
            0x20,
            0xd2,
            0x4f,
            0x8f,
            0xf4,
            0x9e,
            0xf6,
            0xe8,
            0xae,
            0x6a,
            0xd4,
            0xdb,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[2] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        lookup_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(lookup_exact);
            lemma_by_row_lens();
        }
        if w.len() != 3 {
            return None;
        }
        let want = [Some(w[0]), product(w[1], w[2])];
        if lens_are(lens, &want) {
            proof {
                assert(0real.floor() == 0);
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(want@[1] == Some(lens@[1]));
                assert(lookup_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[0], w[2])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[2] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- slice
/// `coral/slice`. Words: rows, columns, first, count. Input: `rows` rows of `columns`. The result
/// is columns `first .. first + count` of each row. With `rows` 1 it is a run of a vector, or of
/// whole rows of a weight.
pub struct Slice;

/// Columns `first .. first + count` of one row.
// verus-lint: allow(no-new-open-spec): the meaning of `slice` at one row
pub open spec fn columns_of(t: Tensor, first: nat, count: nat) -> Tensor {
    t.subrange(first as int, (first + count) as int)
}

/// The value of `slice`.
// verus-lint: allow(no-new-open-spec): the meaning of `slice`
pub open spec fn slice_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (rows, cols, first, count) = (w[0], w[1], w[2], w[3]);
    if single(ins, 1) && ins[0][0].len() == rows * cols {
        Some(by_row(rows, count, |r: nat| columns_of(row(ins[0][0], cols, r), first, count)))
    } else {
        None
    }
}

impl Named for Slice {
    open spec fn id() -> Seq<char> {
        "coral/slice"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/slice"
    }
}

impl OpSpec for Slice {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xba,
            0x28,
            0x7c,
            0x4f,
            0x3b,
            0xea,
            0x8e,
            0x51,
            0x82,
            0x47,
            0x14,
            0xfd,
            0x66,
            0x4c,
            0x6e,
            0x66,
            0x7e,
            0x79,
            0xd7,
            0x68,
            0x55,
            0x75,
            0xc4,
            0x41,
            0xe7,
            0xb4,
            0x89,
            0x95,
            0xa6,
            0xc4,
            0x22,
            0xa3,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[3] >= 1 && w[2] + w[3] <= w[1]
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        slice_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        if w.len() != 4 {
            return None;
        }
        let want = [product(w[0], w[1])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(slice_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[0], w[3])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[3] >= 1 && w[3] <= w[1] && w[2] <= w[1] - w[3] {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- repeat-slice
/// `coral/repeat-slice`. Words: width, start, length, times. Input: `width` elements. The result is
/// the run of `length` elements from `start` on, repeated `times` times.
pub struct RepeatSlice;

/// The value of `repeat-slice`.
// verus-lint: allow(no-new-open-spec): the meaning of `repeat-slice`
pub open spec fn repeat_slice_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 1) && ins[0][0].len() == w[0] {
        Some(by_row(w[3], w[2], |r: nat| columns_of(ins[0][0], w[1], w[2])))
    } else {
        None
    }
}

/// **Element `k` is element `start + k mod length` of the input.**
pub proof fn lemma_repeat_slice(w: Seq<nat>, ins: Seq<Seq<Tensor>>, k: nat)
    requires
        RepeatSlice::wf(w),
        repeat_slice_exact(w, ins) is Some,
        k < w[2] * w[3],
    ensures
        repeat_slice_exact(w, ins)->Some_0.len() == w[2] * w[3],
        repeat_slice_exact(w, ins)->Some_0[k as int] == ins[0][0][w[1] + k as int % w[2] as int],
{
    let f = |r: nat| columns_of(ins[0][0], w[1], w[2]);
    lemma_by_row_len(w[3], w[2], f);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w[2] as int, w[3] as int);
    lemma_index_digits(k, w[3], w[2]);
    lemma_by_row_at(
        w[3],
        w[2],
        f,
        (k as int / w[2] as int) as nat,
        (k as int % w[2] as int) as nat,
    );
}

impl Named for RepeatSlice {
    open spec fn id() -> Seq<char> {
        "coral/repeat-slice"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/repeat-slice"
    }
}

impl OpSpec for RepeatSlice {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xe8,
            0xea,
            0xf4,
            0x5d,
            0xeb,
            0xa8,
            0xde,
            0xe2,
            0x64,
            0x27,
            0x32,
            0xd1,
            0x28,
            0xc5,
            0x5b,
            0x13,
            0x58,
            0x51,
            0xcf,
            0x80,
            0xa2,
            0x78,
            0xd7,
            0xdb,
            0x3b,
            0x03,
            0xea,
            0x07,
            0xff,
            0x34,
            0x23,
            0x90,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[2] >= 1 && w[3] >= 1 && w[1] + w[2] <= w[0]
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        repeat_slice_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        if w.len() != 4 {
            return None;
        }
        let want = [Some(w[0])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(repeat_slice_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[3], w[2])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[2] >= 1 && w[3] >= 1 && w[2] <= w[0] && w[1] <= w[0] - w[2] {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- concat
/// `coral/concat`. Words: places, then one width for each input. Input `k`: `places` rows of width
/// `k`. Each row of the result is the inputs' rows at that place, in input order.
pub struct Concat;

/// The sum of the widths of the first `k` inputs.
// verus-lint: allow(no-new-open-spec): a recursive sum, five lines
pub open spec fn width_upto(w: Seq<nat>, k: nat) -> nat
    decreases k,
{
    if k == 0 {
        0
    } else {
        width_upto(w, (k - 1) as nat) + w[k as int]
    }
}

/// The rows at place `p`, one from each input.
// verus-lint: allow(no-new-open-spec): the meaning of `concat` at one place
pub open spec fn pieces_at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, p: nat) -> Seq<Tensor> {
    Seq::new((w.len() - 1) as nat, |k: int| row(ins[k][0], w[k + 1], p))
}

/// The value of `concat`.
#[verifier::opaque]
pub open spec fn concat_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let n = (w.len() - 1) as nat;
    if single(ins, n) && (forall|k: int|
        0 <= k < n ==> (#[trigger] ins[k])[0].len() == w[0] * w[k + 1]) {
        Some(by_row(w[0], width_upto(w, n), |p: nat| pieces_at(w, ins, p).flatten()))
    } else {
        None
    }
}

impl Named for Concat {
    open spec fn id() -> Seq<char> {
        "coral/concat"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/concat"
    }
}

impl OpSpec for Concat {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x76,
            0x19,
            0x36,
            0xca,
            0x19,
            0x1a,
            0x87,
            0xf6,
            0xdc,
            0xfb,
            0x69,
            0x1a,
            0x6c,
            0x1c,
            0xa0,
            0x6f,
            0xa5,
            0xd7,
            0xdc,
            0x05,
            0x97,
            0x13,
            0xfc,
            0x76,
            0x3f,
            0xc9,
            0xa9,
            0xcf,
            0x23,
            0xbf,
            0xce,
            0x3f,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() >= 2 && w[0] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        concat_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(concat_exact);
            lemma_by_row_lens();
        }
        let n = w.len();
        if n == 0 || lens.len() != n - 1 {
            return None;
        }
        let (mut width, mut k): (u64, usize) = (0, 1);
        while k < n
            invariant
                n == w@.len() == lens@.len() + 1,
                1 <= k <= n,
                forall|i: int| 0 <= i < k - 1 ==> #[trigger] lens@[i] == w@[0] * w@[i + 1],
                width == width_upto(attr_words(w@), (k - 1) as nat),
            decreases n - k,
        {
            let own = product(w[0], w[k])?;
            if own != lens[k - 1] {
                return None;
            }
            width = width.checked_add(w[k])?;
            k += 1;
        }
        proof {
            lemma_inputs(lens@, 0real);
            assert(concat_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
        }
        product(w[0], width)
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() >= 2 && w[0] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!

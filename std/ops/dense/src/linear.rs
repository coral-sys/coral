//! The matrix product and the sum.
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xmv;
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum_range;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- matmul
/// `coral/matmul`. Words: places, out, in, format. Inputs: `places` rows of `in`; a weight of `out`
/// rows of `in`, as checkpoints store it. Element `r` of a result row is the dot product of weight
/// row `r` and the input row. The operator has no bias: a bias is a separate `add`, so that a
/// product split over `in` adds it only once.
pub struct Matmul;

/// The value of `matmul`.
// verus-lint: allow(no-new-open-spec): the meaning of `matmul`
pub open spec fn matmul_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (places, out, inner) = (w[0], w[1], w[2]);
    if single(ins, 2) && ins[0][0].len() == places * inner && ins[1][0].len() == out * inner {
        Some(by_row(places, out, |p: nat| xmv(ins[1][0], out, inner, row(ins[0][0], inner, p))))
    } else {
        None
    }
}

impl Named for Matmul {
    open spec fn id() -> Seq<char> {
        "coral/matmul"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/matmul"
    }
}

impl OpSpec for Matmul {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xfe,
            0x3a,
            0xfe,
            0xcf,
            0xc3,
            0x7a,
            0x44,
            0x6f,
            0x5b,
            0xf6,
            0x16,
            0x1e,
            0x64,
            0xde,
            0x87,
            0xed,
            0xb8,
            0x1d,
            0x27,
            0x4c,
            0x86,
            0xdf,
            0x2a,
            0x57,
            0xa2,
            0xe3,
            0x3e,
            0x95,
            0xd7,
            0x64,
            0x50,
            0xba,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && (w[3] == 0 || w[3] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        matmul_exact(w, ins)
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
        let want = [product(w[0], w[2]), product(w[1], w[2])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(want@[1] == Some(lens@[1]));
                assert(matmul_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[0], w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && check_number_format(w[3]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- add
/// `coral/add`. Words: length, count, format. Inputs: `count` tensors of `length`. The result is
/// their sum. It adds a residual, a bias, or the partial results of a split matrix product.
pub struct Add;

/// Element `i` of the sum.
// verus-lint: allow(no-new-open-spec): the meaning of `add` at one element
pub open spec fn added(ins: Seq<Seq<Tensor>>, count: nat, i: int) -> real {
    sum_range(|k: int| ins[k][0][i], 0, count as int)
}

/// The value of `add`.
#[verifier::opaque]
pub open spec fn add_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, w[1]) && (forall|k: int|
        0 <= k < w[1] ==> (#[trigger] ins[k])[0].len() == w[0]) {
        Some(Seq::new(w[0], |i: int| added(ins, w[1], i)))
    } else {
        None
    }
}

impl Named for Add {
    open spec fn id() -> Seq<char> {
        "coral/add"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/add"
    }
}

impl OpSpec for Add {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    /// A sum of one addend is that addend, so its kernel may pass the input on unchanged.
    fn may_hand_on(w: &[u64]) -> (r: bool) {
        !(w.len() == 3 && w[1] > 1)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x82,
            0x02,
            0x28,
            0xf0,
            0xf4,
            0x09,
            0x75,
            0xef,
            0x4a,
            0xe6,
            0xf0,
            0x20,
            0x2a,
            0xe5,
            0xf8,
            0xe6,
            0x66,
            0xaf,
            0xe2,
            0x7b,
            0x13,
            0x92,
            0x11,
            0xd8,
            0x66,
            0xd7,
            0x38,
            0x78,
            0x64,
            0x9a,
            0x13,
            0xc5,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && (w[2] == 0 || w[2] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        add_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(add_exact);
            lemma_by_row_lens();
        }
        if w.len() != 3 || lens.len() as u64 != w[1] {
            return None;
        }
        let mut k: usize = 0;
        while k < lens.len()
            invariant
                k <= lens@.len(),
                w@.len() == 3,
                forall|i: int| 0 <= i < k ==> #[trigger] lens@[i] == w@[0],
            decreases lens@.len() - k,
        {
            if lens[k] != w[0] {
                return None;
            }
            k += 1;
        }
        proof {
            lemma_inputs(lens@, 0real);
            assert(add_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
        }
        Some(w[0])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 && check_number_format(w[2]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!

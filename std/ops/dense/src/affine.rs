//! `coral/affine`: multiply by one constant, subtract another, divide by a third. It turns the
//! bytes of a picture into the numbers that the image encoder reads.
use crate::places::{check_number_format, lens_are};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/affine`. Words: length, factor, less, over, format. Input: a tensor of `length`. Each
/// element `x` becomes `(factor x - less) / over`. For a picture's byte `x`, the usual
/// `(x / 255 - 1/2) / (1/2)` is `(2 x - 255) / 255`. `less` 0 is refused, since that is
/// `coral/scale`.
pub struct AffineMap;

/// One element.
// verus-lint: allow(no-new-open-spec): the meaning of `affine` at one element
pub open spec fn moved(w: Seq<nat>, x: real) -> real {
    (w[1] as real * x - w[2] as real) / w[3] as real
}

/// The value of `affine`.
// verus-lint: allow(no-new-open-spec): the meaning of `affine`
pub open spec fn affine_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 1) && ins[0][0].len() == w[0] {
        Some(Seq::new(w[0], |i: int| moved(w, ins[0][0][i])))
    } else {
        None
    }
}

impl Named for AffineMap {
    open spec fn id() -> Seq<char> {
        "coral/affine"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/affine"
    }
}

impl OpSpec for AffineMap {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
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
            0xcd,
            0xf2,
            0x52,
            0x4a,
            0x28,
            0x1a,
            0x95,
            0x94,
            0xc9,
            0xe2,
            0x49,
            0x30,
            0xc0,
            0x7f,
            0x79,
            0x55,
            0x7a,
            0x51,
            0xd7,
            0xc1,
            0x9d,
            0xca,
            0x7a,
            0xb4,
            0x7c,
            0x59,
            0x3c,
            0xa2,
            0xc2,
            0x95,
            0x92,
            0xf0,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && (w[4] == 0 || w[4] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        affine_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 5 {
            return None;
        }
        let want = [Some(w[0])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(affine_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            Some(w[0])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && check_number_format(
            w[4],
        ) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **The darkest and the brightest byte of a picture**: 0 and 255 become -1 and 1.
pub proof fn example_affine()
    ensures
        AffineMap::exact(seq![2, 2, 255, 255, 0], seq![seq![seq![0real, 255real]]]) == Some(
            seq![-1real, 1real],
        ),
{
    reveal(single);
    let (w, ins) = (seq![2nat, 2nat, 255nat, 255nat, 0nat], seq![seq![seq![0real, 255real]]]);
    assert((2real * 0real - 255real) / 255real == -1real) by (compute);
    assert((2real * 255real - 255real) / 255real == 1real) by (compute);
    assert(Seq::new(2, |i: int| moved(w, ins[0][0][i])) =~= seq![-1real, 1real]);
}

} // verus!

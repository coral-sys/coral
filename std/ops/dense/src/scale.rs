//! A tensor times a fixed number, as a model scales its embedding.
use crate::places::{check_number_format, lens_are};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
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

/// `coral/scale`. Words: length, numerator, denominator, format. Input: a tensor of `length`. The
/// result is each element times the fraction `numerator / denominator`. A model that scales its
/// embedding by a root rounds the root to its own number format first: the words give that rounded
/// number, and whoever builds the graph computes them. A fraction whose two words are equal scales
/// nothing and is refused.
pub struct Scale;

/// The value of `scale`.
// verus-lint: allow(no-new-open-spec): the meaning of `scale`
pub open spec fn scale_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 1) && ins[0][0].len() == w[0] {
        Some(Seq::new(w[0], |i: int| ins[0][0][i] * (w[1] as real / w[2] as real)))
    } else {
        None
    }
}

impl Named for Scale {
    open spec fn id() -> Seq<char> {
        "coral/scale"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/scale"
    }
}

impl OpSpec for Scale {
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
            0x76,
            0x29,
            0x82,
            0xaf,
            0x0c,
            0x66,
            0x9c,
            0x2a,
            0xcd,
            0x10,
            0xa1,
            0xc1,
            0x5d,
            0xa4,
            0xfe,
            0xdf,
            0x28,
            0xf8,
            0xd3,
            0xc5,
            0xf9,
            0xfc,
            0x00,
            0x99,
            0x9b,
            0x7f,
            0x2e,
            0x66,
            0xcc,
            0xde,
            0x05,
            0x83,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[1] != w[2] && (w[3] == 0 || w[3]
            == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        scale_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 4 {
            return None;
        }
        let want = [Some(w[0])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(scale_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            Some(w[0])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[1] != w[2]
            && check_number_format(w[3]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **Two elements times 147/2**: 2 and 4 become 147 and 294.
pub proof fn example_scale()
    ensures
        Scale::exact(seq![2, 147, 2, 0], seq![seq![seq![2real, 4real]]]) == Some(
            seq![147real, 294real],
        ),
{
    reveal(single);
    let ins = seq![seq![seq![2real, 4real]]];
    let c = 147nat as real / 2nat as real;
    assert(2real * (147real / 2real) == 147real && 4real * (147real / 2real) == 294real)
        by (compute);
    assert(Seq::new(2, |i: int| ins[0][0][i] * c) =~= seq![147real, 294real]);
}

} // verus!

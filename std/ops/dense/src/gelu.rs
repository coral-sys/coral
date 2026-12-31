//! The Gaussian error linear unit in its `tanh` form, without a gate.
#[cfg(verus_keep_ghost)]
use crate::gated::{gelu_inner, gelu_tanh};
use crate::places::{check_number_format, lens_are};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::vector::lemma_quotient_zero;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/gelu-tanh`. Words: length, format. Input: a tensor of `length`. The result is the
/// activation `gelu_tanh` of each element, the one that `coral/gated-gelu-tanh` applies to its
/// gate. The form with the error function is a different activation.
pub struct GeluTanh;

/// The value of `gelu-tanh`.
// verus-lint: allow(no-new-open-spec): the meaning of `gelu-tanh`
pub open spec fn gelu_tanh_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 1) && ins[0][0].len() == w[0] {
        Some(Seq::new(w[0], |i: int| gelu_tanh(ins[0][0][i])))
    } else {
        None
    }
}

impl Named for GeluTanh {
    open spec fn id() -> Seq<char> {
        "coral/gelu-tanh"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/gelu-tanh"
    }
}

impl OpSpec for GeluTanh {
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
            0x60,
            0x0a,
            0x05,
            0x96,
            0x56,
            0x95,
            0x32,
            0x68,
            0x14,
            0xd2,
            0x8c,
            0xfa,
            0x06,
            0xb7,
            0x3c,
            0x26,
            0x04,
            0x0e,
            0x30,
            0xd9,
            0x64,
            0xb4,
            0x07,
            0xda,
            0x20,
            0x3f,
            0xb3,
            0xbc,
            0x4f,
            0xb5,
            0x72,
            0x03,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && (w[1] == 0 || w[1] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        gelu_tanh_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 2 {
            return None;
        }
        let want = [Some(w[0])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(gelu_tanh_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            Some(w[0])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 2 && w[0] >= 1 && check_number_format(w[1]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// The activation of 0 is 0. Without its factor `x` it would be `(1 + tanh z) / 2`, one half there.
pub proof fn example_gelu_tanh()
    ensures
        GeluTanh::exact(seq![1, 0], seq![seq![seq![0real]]]) == Some(seq![0real]),
{
    reveal(single);
    let (ins, e) = (seq![seq![seq![0real]]], -(2real * gelu_inner(0real)));
    axiom_exp_pos(e);
    lemma_quotient_zero(0real, 1real + exp(e));
    assert(gelu_tanh(0real) == 0real);
    assert(Seq::new(1, |i: int| gelu_tanh(ins[0][0][i])) =~= seq![0real]);
}

} // verus!

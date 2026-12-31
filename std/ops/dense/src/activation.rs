//! The gated activation.
use crate::places::{check_number_format, lens_are};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::vector::silu;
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

/// `coral/gated-silu`. Words: length, format. Inputs: a gate and a value, each of `length`. The
/// result is the value times the SiLU of its gate, element by element.
pub struct GatedSilu;

/// One element.
// verus-lint: allow(no-new-open-spec): the meaning of `gated-silu` at one element
pub open spec fn gated(gate: real, up: real) -> real {
    silu(gate) * up
}

/// The value of `gated-silu`.
// verus-lint: allow(no-new-open-spec): the meaning of `gated-silu`
pub open spec fn gated_silu_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[0] {
        Some(Seq::new(w[0], |i: int| gated(ins[0][0][i], ins[1][0][i])))
    } else {
        None
    }
}

impl Named for GatedSilu {
    open spec fn id() -> Seq<char> {
        "coral/gated-silu"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/gated-silu"
    }
}

impl OpSpec for GatedSilu {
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
            0x3f,
            0x9f,
            0xe6,
            0x18,
            0x0e,
            0x94,
            0x69,
            0x55,
            0x26,
            0x12,
            0xe1,
            0x53,
            0xdb,
            0x31,
            0xec,
            0xc1,
            0x3c,
            0xe6,
            0xdf,
            0x54,
            0x4a,
            0x92,
            0x19,
            0x5d,
            0x64,
            0xa5,
            0xa2,
            0x3b,
            0x78,
            0xd0,
            0x7d,
            0x5d,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && (w[1] == 0 || w[1] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        gated_silu_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        if w.len() != 2 {
            return None;
        }
        let want = [Some(w[0]), Some(w[0])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(want@[1] == Some(lens@[1]));
                assert(gated_silu_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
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

} // verus!

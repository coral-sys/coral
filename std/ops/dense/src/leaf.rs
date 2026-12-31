//! The two leaves of a model's graph: a value that the client's request supplies, and a tensor of
//! the checkpoint. A leaf computes nothing, so it has no exact value and no acceptable result of
//! its own: its value comes from the request or the checkpoint.
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/input`. Words: slot. The client leaf in this slot. The operator does not say what the
/// leaf holds: the step rule does.
pub struct ClientWord;

/// `coral/weight`. Words: index, elements. The checkpoint tensor in row `index` of the deployment's
/// weight list, where its name and digest are.
pub struct Weight;

impl Named for ClientWord {
    open spec fn id() -> Seq<char> {
        "coral/input"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/input"
    }
}

impl OpSpec for ClientWord {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x84,
            0x17,
            0x67,
            0xe4,
            0x31,
            0xb0,
            0x6c,
            0x4d,
            0x31,
            0xce,
            0x29,
            0x63,
            0xa4,
            0x56,
            0x49,
            0x43,
            0x89,
            0xfb,
            0x56,
            0x0f,
            0x18,
            0x84,
            0x8e,
            0x10,
            0xad,
            0x4a,
            0x03,
            0x24,
            0xc2,
            0x7f,
            0xd1,
            0xf4,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::ClientInput
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        None
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        None
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 1 {
            Some(OpKind::ClientInput)
        } else {
            None
        }
    }
}

impl Named for Weight {
    open spec fn id() -> Seq<char> {
        "coral/weight"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/weight"
    }
}

impl OpSpec for Weight {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x37,
            0x17,
            0xc4,
            0x81,
            0xb6,
            0xc7,
            0x95,
            0x58,
            0xb2,
            0xee,
            0x9d,
            0xd9,
            0x6f,
            0xe1,
            0xf1,
            0x6e,
            0xd2,
            0x45,
            0x3d,
            0x64,
            0x26,
            0xc7,
            0xc5,
            0xca,
            0x8c,
            0x43,
            0x9b,
            0xdc,
            0x24,
            0x55,
            0x82,
            0xf3,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && w[1] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Weight
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        None
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        None
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 2 && w[1] >= 1 {
            Some(OpKind::Weight)
        } else {
            None
        }
    }
}

} // verus!

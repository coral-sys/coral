//! The sigmoid gate.
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::single;
#[cfg(verus_keep_ghost)]
use crate::recurrent::delta::sigmoid;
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

/// `coral/gated-sigmoid`. Words: gates, each, format. Inputs: `gates` gates; `gates` rows of `each`
/// values. The result is every value times the sigmoid of its row's gate. With `each` 1 every value
/// has a gate of its own; with `gates` 1 one gate scales the whole tensor.
pub struct GatedSigmoid;

/// The value of `gated-sigmoid`.
// verus-lint: allow(no-new-open-spec): the meaning of `gated-sigmoid`
pub open spec fn gated_sigmoid_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[0] * w[1] {
        Some(Seq::new(w[0] * w[1], |i: int| sigmoid(ins[0][0][i / w[1] as int]) * ins[1][0][i]))
    } else {
        None
    }
}

impl Named for GatedSigmoid {
    open spec fn id() -> Seq<char> {
        "coral/gated-sigmoid"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/gated-sigmoid"
    }
}

impl OpSpec for GatedSigmoid {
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
            0x6c,
            0xc5,
            0x42,
            0x52,
            0x0a,
            0xec,
            0xcf,
            0xf0,
            0xe4,
            0xe3,
            0x3e,
            0xfa,
            0x89,
            0xa5,
            0x11,
            0x7f,
            0xf2,
            0x4c,
            0xf8,
            0x64,
            0x73,
            0x70,
            0xf6,
            0xb7,
            0xc8,
            0x82,
            0x05,
            0x36,
            0xab,
            0xe4,
            0x2e,
            0x2c,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && (w[2] == 0 || w[2] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        gated_sigmoid_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 3 {
            return None;
        }
        let want = [Some(w[0]), product(w[0], w[1])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(want@[1] == Some(lens@[1]));
                assert(gated_sigmoid_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[0], w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 && check_number_format(w[2]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **Every row has its own gate**: two gates, each for two values.
pub proof fn example_gated_sigmoid(a: real, b: real)
    ensures
        GatedSigmoid::exact(
            seq![2, 2, 0],
            seq![seq![seq![a, b]], seq![seq![1real, 2real, 3real, 4real]]],
        ) == Some(
            seq![sigmoid(a) * 1real, sigmoid(a) * 2real, sigmoid(b) * 3real, sigmoid(b) * 4real],
        ),
{
    reveal(single);
    let (w, ins): (Seq<nat>, Seq<Seq<Tensor>>) = (
        seq![2, 2, 0],
        seq![seq![seq![a, b]], seq![seq![1real, 2real, 3real, 4real]]],
    );
    lemma_size(w[0], w[1], 2, 2);
    lemma_row_of(0, w[1] as int, 2);
    lemma_row_of(1, w[1] as int, 2);
    lemma_row_of(2, w[1] as int, 2);
    lemma_row_of(3, w[1] as int, 2);
    assert(GatedSigmoid::exact(w, ins) is Some);
    assert(GatedSigmoid::exact(w, ins)->Some_0 =~= seq![
        sigmoid(a) * 1real,
        sigmoid(a) * 2real,
        sigmoid(b) * 3real,
        sigmoid(b) * 4real,
    ]);
}

/// Rewrites a product of sizes with their known values, for the solver.
proof fn lemma_size(a: nat, b: nat, p: nat, q: nat)
    requires
        a == p && b == q,
    ensures
        a * b == p * q,
{
}

/// Rewrites the row index of element `i` with the known width, for the solver.
proof fn lemma_row_of(i: int, width: int, q: int)
    requires
        width == q,
    ensures
        i / width == i / q,
{
}

} // verus!

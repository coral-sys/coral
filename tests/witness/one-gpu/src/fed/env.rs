//! **What the deployment's ops and number formats mean** (`one_env`, `one_semantics`), and that
//! they are the ones the plan verifier reads the plan data's rows with.
//!
//! | Op | Meaning |
//! |---|---|
//! | 0, 1, 2, 3 | a leaf: it computes nothing |
//! | 4 | `coral/lookup`: the token's row of a table with two rows of two numbers |
//! | 5 | `coral/sample` over two tokens |
//! | 6 | `coral/feed-word` over two tokens: the step's own word, or the output of the step before where the row takes it on the GPU |
//!
//! `formats` has the number formats.
#[cfg(verus_keep_ghost)]
use {
    coral_graph_ir::plugin::{law::*, list::*, op::*},
    super::deploy::*,
};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::env::lemma_ids;
use super::data::*;
use super::linked::*;
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::sample::Sample;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
pub use super::meaning::*;
use vstd::prelude::*;

verus! {

/// `out` is an acceptable result of op `op` on `ins`.
pub open spec fn one_rel(op: nat, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    if op == 4 {
        acceptable::<Lookup>(seq![1, 2, 2], ins, out)
    } else if op == 5 {
        acceptable::<Sample>(seq![2], ins, out)
    } else if op == 6 {
        acceptable::<FeedToken>(seq![2], ins, out)
    } else {
        false
    }
}

/// The exact result of op `op` on `ins`, if it has one.
pub open spec fn one_exact(op: nat, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if op == 4 {
        Lookup::exact(seq![1, 2, 2], ins)
    } else if op == 5 {
        Sample::exact(seq![2], ins)
    } else if op == 6 {
        FeedToken::exact(seq![2], ins)
    } else {
        None
    }
}

/// What the ops compute.
pub open spec fn one_policy() -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| one_rel(op.0, ins, out),
        exact: |op: OpId, ins: Seq<Seq<Tensor>>| one_exact(op.0, ins),
    }
}

/// The policy that the op rows give is `one_policy`.
pub(crate) proof fn lemma_policy(d: DeploymentData)
    requires
        rows_right(d.policy),
    ensures
        operator_semantics_of::<OneOps>(d.policy.ops@) == one_policy(),
{
    reveal(operator_semantics_of);
    lemma_ids();
    let ops = d.policy.ops@;
    let (a, b) = (operator_semantics_of::<OneOps>(ops), one_policy());
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| #[trigger]
        (a.rel)(op, ins, out) == (b.rel)(op, ins, out) by {
        if op.0 < 7 {
            assert(row_is(ops[op.0 as int], one_op(op.0)));
        }
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| #[trigger]
        (a.exact)(op, ins) == (b.exact)(op, ins) by {
        if op.0 < 7 {
            assert(row_is(ops[op.0 as int], one_op(op.0)));
        }
    }
    assert(a.rel =~= b.rel);
    assert(a.exact =~= b.exact);
}

} // verus!

//! **What the deployment's ops and number formats mean** (`one_env`, `one_semantics`), and that
//! they are the ones the plan verifier reads the plan data's rows with.
//!
//! | Op | Meaning |
//! |---|---|
//! | 0, 1, 2, 3 | a leaf: it computes nothing |
//! | 4 | `coral/lookup`: the token's row of a table with two rows of two numbers |
//! | 5 | `coral/sample` over two tokens |
//!
//! `formats` has the number formats.
#[cfg(verus_keep_ghost)]
use {
    coral_op_dense::sample::lemma_sample_id,
    coral_graph_ir::plugin::{law::*, list::*, op::*},
    super::deploy::*,
};
use super::data::*;
use super::linked::*;
use coral_op_dense::copy::Lookup;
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

/// The five op families have five ids.
pub(crate) proof fn lemma_ids()
    ensures
        OneOps::index_of("coral/sample"@) == 0,
        OneOps::index_of("coral/input"@) == 1,
        OneOps::index_of("coral/weight"@) == 2,
        OneOps::index_of("coral/lookup"@) == 3,
        OneOps::index_of("coral/feed-word"@) == 4,
{
    lemma_sample_id();
    reveal_strlit("coral/sample");
    reveal_strlit("coral/input");
    reveal_strlit("coral/weight");
    reveal_strlit("coral/lookup");
    reveal_strlit("coral/feed-word");
    assert("coral/sample"@[6] == 's' && "coral/input"@[6] == 'i' && "coral/weight"@[6] == 'w'
        && "coral/lookup"@[6] == 'l');
    assert("coral/feed-word"@[6] == 'f');
}

/// The policy that the op rows give is `one_policy`, whatever the formats and the step rule are.
pub(crate) proof fn lemma_policy(d: DeploymentData)
    requires
        d.policy.ops@.len() == 6,
        forall|i: int| 0 <= i < 6 ==> row_is(#[trigger] d.policy.ops@[i], one_op(i as nat)),
    ensures
        operator_semantics_of::<OneOps>(d.policy.ops@) == one_policy(),
{
    reveal(operator_semantics_of);
    lemma_ids();
    let ops = d.policy.ops@;
    let (a, b) = (operator_semantics_of::<OneOps>(ops), one_policy());
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| #[trigger]
        (a.rel)(op, ins, out) == (b.rel)(op, ins, out) by {
        if op.0 < 6 {
            assert(row_is(ops[op.0 as int], one_op(op.0)));
        }
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| #[trigger]
        (a.exact)(op, ins) == (b.exact)(op, ins) by {
        if op.0 < 6 {
            assert(row_is(ops[op.0 as int], one_op(op.0)));
        }
    }
    assert(a.rel =~= b.rel);
    assert(a.exact =~= b.exact);
}

} // verus!

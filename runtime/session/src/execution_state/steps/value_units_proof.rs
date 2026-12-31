//! **Which step's value each unit holds, after a record that computes one** (`lemma_values_units`).
//! The records (`values_before`) and the lineage's own list (`step_in_unit`) say the same. The new
//! step is in its unit in both, and every other unit holds what it held.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::clauses::values_right;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::value_sent::lemma_value_sent;
use super::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use super::value::{row_of_value, values_judged, values_listed, values_out};
use super::value::ValuesSent;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    value_at, is_value_record,
    values_before::{lemma_values_same, values_before, values_left, values_named},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// One more record, of kind `more`: the older ones find the units as they did, and after it the
/// units have what it leaves.
proof fn lemma_one_value_more(kinds: Seq<SubmittedAs>, more: SubmittedAs)
    requires
        values_named(kinds) && more is Values,
    ensures
        values_named(kinds.push(more)),
        values_before(kinds.push(more), kinds.len() as int + 1) == values_before(
            kinds,
            kinds.len() as int,
        ).union_prefer_right(values_left(more)),
{
    let (n, all) = (kinds.len() as int, kinds.push(more));
    assert forall|q: int| 0 <= q <= n implies #[trigger] values_before(all, q) == values_before(
        kinds,
        q,
    ) by {
        lemma_values_same(all, kinds, q);
    }
    assert(all[n] == more);
    assert(values_before(all, n + 1) == values_before(all, n).union_prefer_right(
        values_left(all[n]),
    )) by {
        reveal_with_fuel(values_before, 2);
    }
    assert(values_before(all, n) == values_before(kinds, n));
    reveal(values_named);
    assert forall|q: int| 0 <= q < all.len() implies ((
    #[trigger] all[q]) matches SubmittedAs::Tokens(b) ==> b.held@ == values_before(all, q)) by {
        if q < n {
            assert(all[q] == kinds[q]);
            assert(values_before(all, q) == values_before(kinds, q));
        }
    }
}

/// `lemma_values_units`.
pub(super) proof fn lemma_values_units_noted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        values_right(t.new.handle.steps(), t.new.kinds@, t.new.fault is Some),
{
    let (a, b, k0, bt) = (t.old.handle.steps(), t.new.handle.steps(), t.old.kinds@, s.batch);
    let (n0, unit) = (StepId(a.step_graph().steps.len()), (s.value.kind, s.unit));
    lemma_value_sent(t, s);
    reveal(values_out);
    reveal(values_right);
    assert(values_right(a, k0, false)) by {
        reveal(ExecutionState::state_holds);
    }
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    if values_listed(t) {
        lemma_one_value_more(k0, s.kind());
        assert(bt.held@ == Map::<(nat, nat), StepId>::empty().insert(unit, n0)) by {
            reveal(values_judged);
            reveal(row_of_value);
            reveal(is_value_record);
        }
        assert(a.step_in_unit().union_prefer_right(bt.held@) =~= a.step_in_unit().insert(unit, n0));
    }
}

} // verus!

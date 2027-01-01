//! **The engine after a record that computes a value** ([`lemma_value_engine`]): it has one more
//! step, which the record runs. The pages, the outputs and the policy are what they were, and no
//! block table was sent an update.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::value::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{
    value_sent::{lemma_value_alone, lemma_value_sent},
    whole_groups::{lemma_whole_now, lemma_whole_stays},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_submit_vouched;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_vouched;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
use vstd::prelude::*;

verus! {

/// `lemma_values_engine`.
pub(in crate::execution_state) proof fn lemma_value_engine<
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
        engine_right(
            t.new.handle,
            t.new.policy,
            t.new.path.startup().step_rule(),
            t.new.path.startup().opened_from().row_shape,
            t.new.ran(),
        ),
        watermark_right(t.new.handle, t.new.reads.collected(), t.new.fault is Some),
        t.new.fault is None ==> caught_up(t.new.handle, t.new.ran(), t.new.path.view().next),
        stores_right(
            t.new.handle,
            t.new.path.view().stores,
            t.new.path.view().opened.0.spec_plans(),
        ) && tables_vouched(t.new.path.table(), t.new.handle.issuer()),
{
    let (h0, h1, o) = (t.old.handle, t.new.handle, t.old.path.startup());
    let (p0, p1, id) = (t.old.path.view(), t.new.path.view(), h0.issuer());
    lemma_value_sent(t, s);
    lemma_value_alone(t, s);
    reveal(values_out);
    assert(engine_right(h0, t.old.policy, o.step_rule(), o.opened_from().row_shape, t.old.ran())
        && watermark_right(h0, t.old.reads.collected(), false) && stores_right(
        h0,
        p0.stores,
        p0.opened.0.spec_plans(),
    ) && tables_vouched(t.old.path.table(), id)) by {
        t.old.lemma_engine_right();
        t.old.lemma_watermark_right();
        t.old.lemma_stores_right();
        t.old.lemma_tables_vouched();
    }
    Lineage::lemma_value_linked(h1.steps(), h0.steps(), s.value, s.unit);
    lemma_whole_now(h0.steps());
    lemma_whole_now(h1.steps());
    lemma_whole_stays(h0.steps(), h1.steps(), h0.steps().step_graph().steps.len());
    assert(engine_right(h1, t.new.policy, o.step_rule(), o.opened_from().row_shape, t.new.ran()))
        by {
        reveal(engine_right);
    }
    assert(watermark_right(h1, t.new.reads.collected(), t.new.fault is Some)) by {
        reveal(watermark_right);
    }
    if t.new.fault is None {
        reveal(caught_up);
    }
    assert(stores_right(h1, p1.stores, p1.opened.0.spec_plans())) by {
        reveal(stores_right);
    }
    assert(all_vouched(s.c.record().made().pages, id)) by {
        reveal(all_vouched);
    }
    reveal(tables_vouched);
    lemma_submit_vouched((p0, p1), s.tables, s.c, s.at(), s.r, id);
}

} // verus!

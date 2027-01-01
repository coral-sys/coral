//! **The buffer parts, the kept outputs and the library's own stores, after a record that computes
//! a value** (`lemma_values_stores`): the record uses no buffer part, its plan keeps no output on
//! the GPU, and it touches none of the stores. So each clause has one more record in its list, of
//! which it asks nothing.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::last_picks::lemma_kept_after;
use super::super::steps::run::*;
use super::super::steps::value::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{
    request_buffers::{lemma_lines_grow, lemma_record_follows},
    value_sent::lemma_value_sent,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    opened_ok::{opened_ok, plan_ok},
    path::groups::lemma_state,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    states::states_below, states_stamped::lemma_stamped_silent,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{reqs_later, Lineage};
#[cfg(verus_keep_ghost)]
use super::told_linked::lemma_told_stays;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::told::grows;
use vstd::prelude::*;

verus! {

/// Verified startup accepts no plan that both computes a value and keeps outputs.
proof fn lemma_value_keeps_none<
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
        !t.new.path.view().opened.0.spec_plans()[s.plan as int].spec_writes_kept_outputs(),
{
    let p0 = t.old.path.view();
    lemma_value_sent(t, s);
    reveal(values_out);
    reveal(values_judged);
    lemma_state(p0, t.old.path.startup().served().d());
    reveal(opened_ok);
    assert(plan_ok::<B, K>(
        p0.opened.0.spec_plans()[s.plan as int],
        p0.opened.1,
        p0.host.0,
        p0.opened.0.spec_hosts(),
        s.plan as int,
    ));
    reveal(plan_ok);
}

/// The buffer parts and the outputs that the GPU keeps.
proof fn lemma_value_request_buffers<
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
        request_buffers_right(t.new.request_buffers, t.new.kinds@, t.new.handle.steps().requests()),
        kept_right(
            t.new.last_picks,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    let (a, b, k0, k1) = (t.old.handle.steps(), t.new.handle.steps(), t.old.kinds@, t.new.kinds@);
    let (l0, l1, opened) = (
        t.old.path.view().lists.2,
        t.new.path.view().lists.2,
        t.new.path.view().opened.0.spec_plans(),
    );
    lemma_value_sent(t, s);
    lemma_value_keeps_none(t, s);
    reveal(values_out);
    assert(request_buffers_right(t.old.request_buffers, k0, a.requests()) && kept_right(
        t.old.last_picks,
        k0,
        l0,
        opened,
    )) by {
        t.old.lemma_request_buffers_right();
        t.old.lemma_kept_right();
    }
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    assert(reqs_later(a.requests(), b.requests())) by {
        reveal(reqs_later);
    }
    lemma_lines_grow(t.old.request_buffers, k0, a.requests(), b.requests());
    if values_listed(t) {
        assert(t.old.request_buffers.inv()) by {
            reveal(request_buffers_right);
        }
        lemma_record_follows(
            (t.old.request_buffers, t.old.request_buffers),
            k0,
            s.kind(),
            b.requests(),
        );
        assert(k0 =~= k1.subrange(0, k0.len() as int));
        lemma_kept_after(
            (t.old.last_picks, t.new.last_picks),
            (k0, k1),
            (l0, l1),
            opened,
            0,
            s.kind(),
        );
    } else {
        assert(l0 =~= l1);
    }
}

/// The library's own stores have one more entry, which is empty.
proof fn lemma_value_own<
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
        own_right(
            t.new.own,
            t.new.path.view().next as nat,
            t.new.reads.collected() as nat,
            t.new.fault is Some,
        ) && own_stores_match_records(
            t.new.own,
            t.new.kinds@,
            t.new.path.view().lists.2,
            telling(t.new.handle.steps()),
        ),
        own_followed(
            t.new.own,
            t.new.recurrent_states,
            t.new.handle.states_name(),
            t.new.handle.steps().step_graph().steps.len(),
        ),
{
    let (k0, k1, l0, l1) = (
        t.old.kinds@,
        t.new.kinds@,
        t.old.path.view().lists.2,
        t.new.path.view().lists.2,
    );
    lemma_value_sent(t, s);
    reveal(values_out);
    assert(own_right(
        t.old.own,
        t.old.path.view().next as nat,
        t.old.reads.collected() as nat,
        false,
    ) && own_stores_match_records(t.old.own, k0, l0, telling(t.old.handle.steps())) && own_followed(
        t.old.own,
        t.old.recurrent_states,
        t.old.handle.states_name(),
        t.old.handle.steps().step_graph().steps.len(),
    )) by {
        t.old.lemma_own_right();
        t.old.lemma_own_stores_match_records();
        t.old.lemma_own_followed();
    }
    assert(grows(t.old.handle.steps().step_graph(), t.new.handle.steps().step_graph())
        && t.new.handle.steps().schema() == t.old.handle.steps().schema()) by {
        reveal(grows);
        Lineage::lemma_value_linked(t.new.handle.steps(), t.old.handle.steps(), s.value, s.unit);
    }
    assert(own_stores_match_records(t.new.own, k1, l1, telling(t.new.handle.steps()))) by {
        reveal(own_stores_match_records);
        assert forall|j: int| 0 <= j < k1.len() implies said_as(
            t.new.own,
            j,
            #[trigger] k1[j],
            l1[j].plan as int,
            telling(t.new.handle.steps()),
        ) by {
            if j < k0.len() {
                assert(said_as(
                    t.old.own,
                    j,
                    k0[j],
                    l0[j].plan as int,
                    telling(t.old.handle.steps()),
                ));
                if t.old.own.recorded_actions()[j] is Some && (k0[j] is Tokens
                    || k0[j] is OneRequest) {
                    lemma_told_stays(
                        telling(t.old.handle.steps()),
                        telling(t.new.handle.steps()),
                        store_batch(k0[j]),
                        t.old.own.keeps(l0[j].plan as int),
                    );
                }
                assert(t.new.own.recorded_actions()[j] == t.old.own.recorded_actions()[j] && l1[j]
                    == l0[j] && k1[j] == k0[j]);
            } else {
                assert(t.new.own.recorded_actions()[j] == t.new.own.recorded_actions().last());
            }
        }
    }
    reveal(states_below);
    if let Some(u) = t.old.recurrent_states.seen() {
        lemma_stamped_silent::<DriverListOf<L>>(
            t.old.own.recorded_actions(),
            t.new.own.recorded_actions(),
            u,
        );
    }
}

/// `lemma_values_stores`.
pub(in crate::execution_state) proof fn lemma_value_stores<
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
        request_buffers_right(t.new.request_buffers, t.new.kinds@, t.new.handle.steps().requests())
            && kept_right(
            t.new.last_picks,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
        own_right(
            t.new.own,
            t.new.path.view().next as nat,
            t.new.reads.collected() as nat,
            t.new.fault is Some,
        ) && own_stores_match_records(
            t.new.own,
            t.new.kinds@,
            t.new.path.view().lists.2,
            telling(t.new.handle.steps()),
        ),
        own_followed(
            t.new.own,
            t.new.recurrent_states,
            t.new.handle.states_name(),
            t.new.handle.steps().step_graph().steps.len(),
        ),
{
    lemma_value_request_buffers(t, s);
    lemma_value_own(t, s);
}

} // verus!

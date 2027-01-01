//! **A call that did nothing that a reader could see keeps every clause** (`lemma_still_all`). What
//! such a call did is `steps::still::still`.
//!
//! The readouts, the engine and the lists are unchanged, so the clauses about them hold as before.
//! The path may have longer logs, which only `emitted_right` reads (`lemma_emitted_later`), and the
//! emitter is another value that answers every question as the old one did.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
use super::super::steps::still::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::handed::{lemma_delivery_later, lemma_own_before, lemma_reqs_same};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_hosts_later, lemma_later_parts};
#[cfg(verus_keep_ghost)]
use super::stitched::{lemma_history_later, lemma_outputs_same, lemma_same_stitched};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::lemma_emitted_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends};
use vstd::prelude::*;

verus! {

/// Such a call submits nothing and takes nothing back.
proof fn lemma_still_quiet<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        still(t),
    ensures
        quiet(t),
        t.new.grew(&t.old),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, steps) = (t.old, t.old.handle.steps().step_graph().steps);
    reveal(still);
    assert(old.handle.inv() && old.policy.inv(old.handle.name())) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    lemma_reqs_same(old.handle);
    lemma_history_later(old.delivery.history());
    super::learned_kept::lemma_learned_same(t.old, t.new.handle.steps(), t.w);
    assert(quiet(t)) by {
        reveal(quiet);
        reveal(quiet_beside);
    }
    assert(steps.is_prefix_of(steps));
    assert(old.kinds@.is_prefix_of(old.kinds@));
    assert(old.reads.emitted().is_prefix_of(old.reads.emitted()));
    assert(old.delivery.history().is_prefix_of(old.delivery.history()));
    assert(requests_kept(old.table@, old.table@)) by {
        reveal(requests_kept);
    }
    assert(took_later(old.took@, old.took@, old.ran())) by {
        reveal(took_later);
    }
}

/// The clauses without a run: the numbers that they read of the path and of the emitter have not
/// changed.
proof fn lemma_still_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        still(t),
    ensures
        own_state(t.new),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, p0, p1) = (t.old, t.new, t.old.path.view(), t.new.path.view());
    let (e1, stopped) = (new.delivery.emitter(), new.fault is Some);
    lemma_own_before(old);
    reveal(still);
    lemma_later_parts(p0, p1);
    assert(new.ran() == old.ran());
    assert(numbers_right(new.reads, p1, stopped)) by {
        reveal(numbers_right);
    }
    assert(ends_right(new.ends@, e1, new.reads.waits())) by {
        reveal(ends_right);
    }
    assert(begun_right(new.begun@, new.table@, e1, stopped)) by {
        reveal(begun_right);
    }
    assert(queue_right(new.intake, e1, new.handle, new.path.startup().spec_rule_index())) by {
        reveal(queue_right);
    }
    assert(places_right(e1, new.reads.waits(), stopped)) by {
        reveal(places_right);
    }
    assert(requests_admitted(e1, new.handle, new.later())) by {
        reveal(requests_admitted);
    }
}

/// **The outputs of a run of the state after the call**: what was recorded as emitted came from
/// host reads whose logs only grew, and the outputs that are owed and those that are back belong to
/// the same steps.
proof fn lemma_still_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, w2: Served)
    requires
        t.before(),
        still(t),
        same_steps_run(t.w, w2),
        run_later(t.w, w2),
    ensures
        emitted_right(t.new.session(), w2, t.new.reads.collected()),
        outputs_right(
            t.new.reads,
            SeenOutputs {
                served: t.new.stitched(w2),
                links: t.new.links(),
                schema: t.new.handle.steps().schema(),
            },
        ),
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(w2)),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, w, c) = (t.old, t.new, t.w, t.old.reads.collected());
    let v = SeenOutputs {
        served: old.stitched(w),
        links: old.links(),
        schema: old.handle.steps().schema(),
    };
    assert(old.run_holds(w));
    assert(emitted_right(old.session(), w, c) && outputs_right(old.reads, v)) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(still);
    assert(w2.d == w.d && w2.sem == w.sem && w2.m == w.m && w2.r.step_graph == w.r.step_graph
        && w2.r.invocations.len() == w.r.invocations.len()) by {
        reveal(same_steps_run);
    }
    assert(run_extends(w.r, w2.r) && requests_kept(w.m, w2.m)) by {
        reveal(run_later);
    }
    assert(records_extend(w.r.invocations, w2.r.invocations)) by {
        reveal(run_extends);
    }
    lemma_later_parts(old.path.view(), new.path.view());
    lemma_hosts_later(old.path.view(), new.path.view());
    assert(emitted_right(new.session(), w2, c)) by {
        reveal(records_extend);
        assert(old.kinds@.is_prefix_of(old.kinds@));
        assert(old.path.view().lists.1.is_prefix_of(new.path.view().lists.1));
        lemma_emitted_later(old.session(), new.session(), w, w2, c, c);
    }
    lemma_same_stitched::<P, L, R, F, B, K, W>(t, w2);
    lemma_outputs_same(old.reads, v, new.stitched(w2));
    assert(delivery_right(new.delivery, new.handle, old.stitched(w))) by {
        reveal(delivery_right);
    }
    lemma_delivery_later::<L::Ops, R, W>(
        new.delivery,
        new.handle,
        old.stitched(w),
        new.stitched(w2),
    );
}

/// **A call that did nothing that a reader could see keeps every clause.**
pub(in crate::execution_state) proof fn lemma_still_all<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        still(t),
    ensures
        quiet(t) && t.new.grew(&t.old),
        own_state(t.new) && own_runs(t),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    lemma_still_quiet(t);
    lemma_still_state(t);
    assert forall|w2: Served| #[trigger]
        t.new.is_run(w2) && same_steps_run(t.w, w2) && run_later(t.w, w2) implies {
        &&& emitted_right(t.new.session(), w2, t.new.reads.collected())
        &&& outputs_right(
            t.new.reads,
            SeenOutputs {
                served: t.new.stitched(w2),
                links: t.new.links(),
                schema: t.new.handle.steps().schema(),
            },
        )
        &&& delivery_right(t.new.delivery, t.new.handle, t.new.stitched(w2))
    } by {
        lemma_still_run(t, w2);
    }
}

} // verus!

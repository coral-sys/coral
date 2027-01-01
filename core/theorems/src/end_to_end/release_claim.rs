//! **From an engine's own facts to the release claim.** No engine is named: an engine shows `shown`
//! of every run that its trace can be, by whatever notion of a run it has, and gets
//! `release_claim`. The standard session does it through its own `is_run`; another executor does it
//! its own way.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::calls_ran::lemma_calls_ran;
#[cfg(verus_keep_ghost)]
use crate::execution::run::{theorem_physical_safety, theorem_serve};
use coral_spec::execution::plan_verifier::SemanticsEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{env_matches, policy_env_ok, seal_data, seal_physical};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{rewrites_preserve_exact_reference, session_trace_consistent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::handles_cover_collectives;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    execution_assumptions, kernel_assumption, device_handles_distinct, run_of,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{one_word_place, read_run, word_place};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::join_right;
#[cfg(verus_keep_ghost)]
use crate::serving::seen_rule::{lemma_serve_read};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{feed_facts};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves, shown};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::contracts_declared;
#[cfg(verus_keep_ghost)]
use crate::execution::joined::lemma_calls_joined;
use vstd::prelude::*;

verus! {

/// **The bridge.** A sealed deployment, some run, `shown` of every run, and what the trace says of
/// its own steps, items and outputs give the claim. Where steps take their token on the device it
/// asks three things besides: that all rules take it at one place (`one_word_place`), that it gives
/// there what the same token from the host gives (`join_right`), and what the plans and the run say
/// of such steps (`feed_facts`). The session proves all three (`theorem_claim`).
pub proof fn theorem_release(t: SessionTrace, pe: SemanticsEnv)
    requires
        seal_data(t.opened.d, pe) && policy_env_ok(pe) && env_matches(pe, t.opened.sem)
            && seal_physical(t.opened.d),
        exists|w: Served| #[trigger] run_of(t, w),
        forall|w: Served| #[trigger] run_of(t, w) ==> shown(t, w),
        forall|w: Served| #[trigger]
            run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
                ==> feed_facts(t.opened.sem, t.opened.d, read_run(t, w).r, word_place(t.opened)),
        one_word_place(t.opened) && join_right(t.opened.sem, t.opened.d, word_place(t.opened)),
        session_trace_consistent(t),
        handles_cover_collectives(t.opened.d, t.world.device_handles, t.world.joins),
        device_handles_distinct(t.world.device_handles),
        rewrites_preserve_exact_reference(
            t.opened.sem.policy,
            t.opened.d.reference_graph,
            t.opened.d.cert,
        ),
        contracts_declared(t.opened.d, t.opened.declared),
    ensures
        release_claim(t),
{
    assert forall|w: Served| #[trigger] run_of(t, w) implies run_serves(t, w) by {
        lemma_run_serves(t, pe, w);
    }
    lemma_calls_joined(t);
    reveal(release_claim);
}

/// One run of it: the core's two theorems, and nothing else.
proof fn lemma_run_serves(t: SessionTrace, pe: SemanticsEnv, w: Served)
    requires
        seal_data(t.opened.d, pe) && policy_env_ok(pe) && env_matches(pe, t.opened.sem)
            && seal_physical(t.opened.d),
        shown(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> feed_facts(
            t.opened.sem,
            t.opened.d,
            read_run(t, w).r,
            word_place(t.opened),
        ),
        contracts_declared(t.opened.d, t.opened.declared),
    ensures
        run_serves(t, w),
{
    let (d, c) = (t.opened.d, read_run(t, w));
    reveal(shown);
    reveal(run_serves);
    if execution_assumptions(t, w.r) {
        theorem_physical_safety(d, t.opened.declared, c.r);
        if kernel_assumption(t, w.r) {
            theorem_serve(pe, t.opened.sem, d, t.opened.declared, c.r);
            lemma_calls_ran(pe, t.opened.sem, d, c.r);
            lemma_serve_read(pe, t.opened.sem, d, c.r, word_place(t.opened));
        }
    }
}

} // verus!

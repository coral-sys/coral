//! **The claim's own assumptions, all of one run** (`lemma_one_run`). The release claim assumes of
//! a session: that a run is one of its runs (`is_run`), what the devices and the host did with what
//! it submitted (`ran_physical`, nine rows), and that each unit kept to its contract's bytes and
//! copied exactly (`device_ok`). That no result in the run was wrong or not finite stands beside
//! them (`run_taint` is empty). What three of the rows promise hangs on conditions, and those hold
//! as well (`conditions_met`). Here every session state that served the example's request
//! (`parts_hold`) has a run of which all of them hold; and that run is no empty one: a load and two
//! steps of one request, with two tokens that the host read (`serves_here`).
//!
//! | Part | Shown by |
//! |---|---|
//! | the run is one of the session's | `is_run::lemma_session_run` |
//! | the session's logs, and what its host rows did, fit the example | `ran::lemma_session_fits` |
//! | the nine rows, of every run whose logs fit | `lemma_rows` |
//! | each unit met its contract, so `device_ok` holds and nothing faulted or missed | `units::lemma_units_met`, at what the ops and formats mean (`lemma_meaning`) |
//! | the conditions that the rows ask first | `conditions::lemma_conditions`, by the engine's own lemma |
//! | it serves two tokens | `serves::lemma_real` |
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_execution::session::opened_ok::OpenCtx,
    coral_runtime_execution::session::opened_ok::opened_ok,
    coral_runtime_execution::session::path::groups::path_state,
    coral_runtime_execution::session::producer::ran_physical,
    coral_runtime_execution::session::session_run::SessionParts,
    coral_kernel_host::fill::FillKernel,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_runtime_plugin::plugin::checkpoint::CheckpointFormat,
    coral_plan_devices::declared::lemma_contracts_declared,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::model::graph::{StepId, ValueId},
    coral_spec::execution::run::*,
    super::checked::lemma_lines_of_session,
    super::conditions::{conditions_met, lemma_conditions, opened_by},
    super::deploy::*,
    super::env::*,
    super::fit::{lemma_path_facts, path_facts},
    super::fits::*,
    super::host::*,
    super::is_run::*,
    super::like::*,
    super::linked::*,
    super::opens::Opens,
    super::path_run::run_subs,
    super::plans::*,
    super::ran::{lemma_session_fits, logs_values},
    super::rules::*,
    super::run::*,
    super::units::lemma_units_met,
    super::world::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
pub use super::serves::*;
use vstd::prelude::*;

verus! {

/// The claim's nine rows about what ran, of `r` and the session `h`.
pub open spec fn rows_hold<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    let more = true;
    &&& ran_physical(h, d, r)
    &&& more
}

/// **The nine rows about what ran**, of every run like the example's, for a session whose host rows
/// did the run's work.
pub proof fn lemma_rows<B: Backend, K: HostKernel<B>>(h: SessionParts<'static, B, K>, r: Run)
    requires
        run_like(r) && ran_fits(r, h.sides.ran()),
    ensures
        rows_hold(h, one_d(), r),
{
    hide(one_d);
    let d = one_d();
    lemma_runs_on();
    lemma_back_to_back(d, r);
    lemma_device_orders(d, r);
    lemma_known_true(d, r);
    lemma_ops_ran(d, r);
    lemma_device_safe(d, r);
    lemma_thread_logged(d, r, h.sides.ran());
    lemma_memory_truthful(d, r, h.sides.ran());
    lemma_slots_truthful(d, r, h.sides.ran());
    reveal(ran_physical);
}

// ---------------------------------------------------------------- One run, all of it
/// **`x` is a session that served the example's request**, opened by `o`. The first line is of the
/// engine's own invariant, which it keeps for every session: the path's part, and that of its
/// steps. Each other line is a value: what an ensures of the session's calls gives, or what a check
/// in running code can compare. No line says how long a log is, how its entries are numbered, or
/// which completions a call held.
pub open spec fn parts_hold<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    o: Opens<'a, F, B>,
) -> bool {
    &&& path_state(x.path, one_d())
        && x.engine_right()
    // Verified startup is one of this deployment.
    &&& opened_by(x, o)
    &&& c.deployment == one_d() && opened_ok::<B, FillKernel>(
        x.path.opened.0,
        c,
        x.path.host.0,
    )
    // It submitted the run's records, on the example's rows, and the host read the bytes of each
    // output.
    &&& x.path.lists.2 == run_subs() && logs_values(
        x,
    )
    // It wrote the outputs down.
    &&& outputs_here(x.own.ghost_readouts().emitted)
}

/// **`w` is a run of the state `x` of which everything holds that the claim assumes**, and it
/// serves.
pub open spec fn all_of_one<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
) -> bool {
    let more = true;
    &&& x.is_run(w) && w.d == one_d() && w.sem == one_semantics()
    &&& rows_hold(x.producer_session_parts(), w.d, w.r) && device_ok(w.sem, w.d, w.r)
    &&& conditions_met(w.d, w.r, x.path.sides.ran())
        && more
    // The trusted rows are asked under this one: without it they would hold and say nothing.
    &&& contracts_declared(
        w.d,
        x.startup.declared.0,
    )
    // No value faulted or missed: so the claim speaks of the words. The ten rows alone do not say
    // it.
    &&& run_taint(w.sem, w.d, w.r) == ISet::<ValueId>::empty()
    &&& serves_here(w.d, w.r)
}

/// Every contract that the session's plans run is declared, or is the host's own work: verified
/// startup has checked it.
proof fn lemma_declared<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    o: Opens<'a, F, B>,
)
    requires
        opened_by(x, o),
    ensures
        contracts_declared(one_d(), x.startup.declared.0),
{
    hide(one_d);
    lemma_contracts_declared::<OneLinked>(o.served().raw());
}

/// What a run like the example's says of the words: no unit missed its contract, no value faulted,
/// and it serves the request.
proof fn lemma_run_serves(r: Run)
    requires
        run_like(r) && outputs_here(r.emitted),
    ensures
        device_ok(one_semantics(), one_d(), r) && run_taint(one_semantics(), one_d(), r) == ISet::<
            ValueId,
        >::empty(),
        serves_here(one_d(), r),
{
    hide(one_d);
    lemma_runs_on();
    lemma_meaning();
    lemma_units_met(one_semantics(), r, last_record());
    lemma_real(r);
}

/// **Every session that served the example's request has a run of which all the claim's assumptions
/// hold**, and in it one request got two tokens.
pub proof fn lemma_one_run<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    o: Opens<'a, F, B>,
) -> (w: Served)
    requires
        parts_hold(x, c, o),
    ensures
        all_of_one(x, w) && w == session_served(x),
{
    hide(one_d);
    let r = session_run(x);
    let s = x.path.sides;
    lemma_runs_on();
    lemma_path_facts(x.path, r);
    assert(s.inv()) by {
        reveal(path_facts);
    }
    lemma_session_fits(x);
    lemma_session_run(x, c);
    x.lemma_producer_session_parts();
    lemma_rows(x.producer_session_parts(), r);
    lemma_run_serves(r);
    lemma_lines_of_session(x);
    lemma_conditions(x, o, session_served(x));
    lemma_declared(x, o);
    session_served(x)
}

} // verus!

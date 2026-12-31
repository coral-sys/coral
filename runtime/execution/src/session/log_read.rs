//! **The logs of the session's run can be read as memory** (`lemma_session_log_readable`, which
//! gives `log_there::log_readable`). This follows from the session's rules, the trusted statements
//! about what ran, and the conditions of those statements. It uses nothing that depends on the
//! absence of races, so the proof that no two calls race may use it.
#[cfg(verus_keep_ghost)]
use {
    super::{
        host_meets::planned::lemma_built_one_launch,
        host_rows::{lemma_host_ops_on_host, lemma_device_trace_ops_wf_logged},
        staging_order_facts::staging_order_facts,
        session_record_facts::record_physical_facts,
        host_work_facts::host_work_physical_facts,
        producer::{
            lemma_duties_met, lemma_session_off_staged, lemma_steps_shape, open_rules,
            plans_accepted, ran_physical, steps_written,
        },
        session_run::{lemma_session_runs, session_runs, SessionParts},
        slot_order::slot_order_ctx,
        upload_fit::{
            cut::lemma_stores_ctx,
            log_there::{lemma_log_readable, log_readable},
        },
    },
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_theorems::execution::run::*,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// The session's logs can be read as memory, by its rules, the trusted statements about what ran,
/// and the facts about the host's own work (`host_work_physical_facts`).
pub proof fn lemma_session_log_readable<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe) && k < r.invocations.len(),
        session_runs(h, pe, d, r) && open_rules(h, d, r) && host_work_physical_facts(h, d, r),
        ran_physical(h, d, r) && engine_duties(d, r),
    ensures
        log_readable(d, r, h.sides.ran(), h.uses),
{
    lemma_duties_met(h, pe, d, r, k);
    lemma_session_off_staged(h, pe, d, r);
    lemma_session_runs(h, pe, d, r);
    reveal(plans_accepted);
    reveal(ran_physical);
    reveal(open_rules);
    reveal(staging_order_facts);
    reveal(record_physical_facts);
    reveal(host_work_physical_facts);
    lemma_submission_prefix_rules(d, r);
    lemma_device_trace_ops_wf_logged(d, r);
    lemma_host_ops_on_host(d, r);
    lemma_built_one_launch(d, r);
    assert(slot_order_ctx(d, r, h.uses.0, h.uses.1)) by {
        reveal(slot_order_ctx);
    }
    lemma_stores_ctx(d, r, h.sides.ran());
    lemma_log_readable(d, r, h.sides.ran(), h.uses);
}

} // verus!

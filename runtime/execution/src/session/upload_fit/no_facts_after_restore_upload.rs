//! **A copy out of a host cache slot has no fact to meet** (`restore_upload_states_no_fact`): its
//! event states none after it.
//!
//! The entry of such an op is an upload out of a kept source, so its item is a `RestoreCopy`
//! (`lemma_kept_item`). Only a record whose plan was opened as one that copies has such an item
//! (`lemma_planned_alone`), and such a plan states no fact about a word (`lemma_copy_says_none`).
//! So nothing here depends on what the GPU did or on which bytes were sent.
#[cfg(verus_keep_ghost)]
use super::{is_restore_upload, restore_upload_states_no_fact};
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{lemma_planned_alone, lemma_planned_copies};
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::op_event;
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{lemma_copy_says_none, lemma_opened_outputs};
#[cfg(verus_keep_ghost)]
use crate::session::producer::lemma_holds_run;
#[cfg(verus_keep_ghost)]
use crate::session::rules::kept_waits::event_at;
#[cfg(verus_keep_ghost)]
use crate::session::rules::uploads_staged::{lemma_kept_item, no_kept_source};
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{lemma_session_runs, session_runs, SessionParts};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::contract_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    lemma_item_parts, listed::owners::lemma_listed_number, occurrence,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::kept_source;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::submit::kept::kept_upload;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The log entry of a staged op that copies out of a host cache slot is an upload out of a kept
/// source.
proof fn lemma_restore_upload_entry(d: Deployment, r: Run, i: int) -> (u: (DeviceId, int))
    requires
        engine_duties(d, r),
        device_ran_logged_calls(d, r),
        device_trace_ops_wf(d, r.trace),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].staged is Some,
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        is_restore_upload(d, r, i),
    ensures
        kept_upload(d, r, u.0, u.1, op_ref(r.trace.ops[i])),
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    lemma_ops_name_events(d, r);
    assert(op_in_plan(d, o));
    let c = contract_of(d, o.plan, o.unit as int);
    let ev = c.events[o.local as int];
    assert(ev.launches.len() > 0) by {
        let q = o.plan as int;
        assert(contract_of(d, q as nat, o.unit as int).events[o.local as int] == ev);
    }
    let dev = ev.launches[0].device;
    assert(is_event(d, r, e) && event_of(d, r, e) == ev);
    assert(launched_on(ev, dev));
    assert(parts(d, r, e).contains(dev));
    assert(!is_host(d.devices, dev)) by {
        if is_host(d.devices, dev) {
            super::cut::lemma_launched_host(d, o, dev);
        }
    }
    let n = choose|n: int| #[trigger]
        logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, dev, n, r.trace.ops[i]);
    assert(logged(r.logs, dev, n, e) && entry_ran(d, r, dev, n, o));
    reveal(entry_ran);
    assert(is_upload(d, r, e)) by {
        lemma_submission_prefix_rules(d, r);
        reveal(uploads_staged);
        assert(r.logs[dev][n] == r.logs[dev][n]);
    }
    assert(kept_upload(d, r, dev, n, e)) by {
        reveal(kept_upload);
        reveal(no_kept_source);
        let q = r.invocations[e.step as int].plan;
        let b = choose|b: BufferId| #[trigger]
            kept_source(d, q, b) && event_touches(
                contract_of(d, q, e.unit as int).events[e.local as int],
                b,
            );
        assert(kept_source(d, q, b) && event_touches(event_of(d, r, e), b));
    }
    (dev, n)
}

/// **A copy out of a host cache slot states no fact after it**, in the session's run.
pub(crate) proof fn lemma_restore_upload_states_no_fact<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        engine_duties(d, r),
        device_ran_logged_calls(d, r),
        device_trace_ops_wf(d, r.trace),
    ensures
        restore_upload_states_no_fact(d, r),
{
    let (o, c, l) = (h.opened.0, h.opened.1, h.lists);
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_submission_prefix_rules(d, r);
    lemma_planned_copies(d, r, h.sides, h.host, o, l);
    lemma_listed_number(h.host, h.sides, l, d);
    lemma_opened_outputs::<B, K>(o, c, h.host.0);
    reveal(restore_upload_states_no_fact);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) && is_restore_upload(d, r, i) implies op_event(d, r, i).int_post.len() == 0 by {
        let x = r.trace.ops[i];
        let e = op_ref(x);
        let u = lemma_restore_upload_entry(d, r, i);
        let qi = lemma_kept_item(h.sides, d, r, h.host, l, (u.0, u.1, e));
        let w = l.0[qi.0].ws[qi.1];
        lemma_item_parts(h.sides, l.0[qi.0].k, w);
        assert(event_at(l.0, qi) == occurrence(l.0[qi.0].k, w) && l.0[qi.0].k == qi.0);
        assert(e.step == qi.0);
        lemma_planned_alone(d, h.sides, h.host, o, (l.0, l.2), qi.0, qi.1);
        lemma_ops_name_events(d, r);
        assert(op_in_plan(d, x));
        let p = x.plan as int;
        assert(r.invocations[qi.0].plan == l.2[qi.0].plan);
        assert(o.spec_plans()[p].spec_plan_invocation_kind() is Copies);
        let (raw, un, j) = (c.raw, x.unit as int, x.local as int);
        assert(d.plans[p] == raw.plans@[p].den() && raw.plans@.len() == d.plans.len());
        lemma_plan_den(raw.plans@[p]);
        let k = contract_at(raw, p, un);
        assert(raw.plans@[p].units@[un].contract.0 < raw.contracts@.len()) by {
            assert(d.contracts.contains_key(plan_unit(d, p as nat, un).contract));
            assert(d.plans[p].units[un] == raw.plans@[p].units@[un].den());
        }
        lemma_unit_contract(raw, p, un);
        lemma_contract_den(k);
        assert(op_event(d, r, i) == k.events@[j].den());
        lemma_copy_says_none::<B, K>(o, c, h.host.0, p, (un, j));
        lemma_event_den(k.events@[j]);
    }
}

} // verus!

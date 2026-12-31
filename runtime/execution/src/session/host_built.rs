//! **Every op that the engine built stays inside its contract event** (`lemma_session_host_built`).
//! This file joins the parts (`host_physical`, `host_rows`, `host_sources`, `staged_writes`) for
//! the lemma about the whole session.
//!
//! What the session or verified startup must still show is in the `requires`:
//!
//! `host_units_unmixed`, a fact of the plans: a unit with a launch on a host runs on that
//! device alone. Verified startup shows it from the host units that it opened.
//!
//! `copies_checked`, a fact of the plans: the plan verifier's copy check passed.
//!
//! `host_works_fit`: the work that each host entry ran fits its event. The session shows it from
//! the unit of the host kernel.
//!
//! `names_honest`, `sources_apart`: the names given to the sources of the host units. The session
//! chooses these names.
//!
//! `sources_kept`: every source lies in bytes that no event writes. It follows from the record
//! builder and the checks at startup.
//!
//! `slot_cover`, `staged_reads`, `one_entry`: what `side`, the runner's record of which part used
//! which slot and outbox, says about the logs. The session shows it from its list.
//!
//! `uploads_filled`: each finished upload from a staging slot has its fill, and copies what the
//! fill left. The session shows it from its list.
//!
//! `entries_checked`: the record check passed for every logged entry. The session submits only
//! checked records.
//!
//! The file uses trusted statements about the GPUs and both of those about host work, so it is not
//! in `rules/`. It does not assume any part of its conclusion: it asks for neither
//! `unordered_invocations_disjoint` nor `host_built_physical_ok`, and both follow from it
//! (`lemma_ownership_live`).
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::TransferSlots;
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::*;
#[cfg(verus_keep_ghost)]
use crate::session::host_rows::{
    host_units_unmixed, lemma_host_ops_on_host, lemma_device_trace_ops_wf_logged,
};
#[cfg(verus_keep_ghost)]
use crate::session::host_sources::lemma_sources_ready;
#[cfg(verus_keep_ghost)]
use crate::session::host_work_facts::{host_works_fit, lemma_kept_sources, sources_kept};
#[cfg(verus_keep_ghost)]
use crate::session::rules::slots_kept::{one_entry, slot_cover, staged_reads};
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::slot_order_ctx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    copy_peers_host, host_buffers_have_one_use, host_bytes_in_buffers,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::host_static::built_launch_once;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::writes_fixed::host_writes_fixed;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::uses::one_writer::host_buffer_one_writer;
#[cfg(verus_keep_ghost)]
use crate::session::staged_writes::lemma_staged_writes_fit;
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::entries_checked;
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::{
    copy_stream_uploads_restore, restore_upload_states_no_fact, uploads_filled,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_memory_truthful, host_thread_logged, names_honest, sources_apart,
    HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Deployment `d` is the meaning of plan data that passed the plan verifier's copy check
/// (`copies_ok`).
#[verifier::opaque]
pub closed spec fn copies_checked(d: Deployment) -> bool {
    exists|data: DeploymentData| d == #[trigger] data.den() && copies_ok(data)
}

/// `copies_checked` follows from the plan verifier's copy check.
pub proof fn lemma_copies_checked(data: DeploymentData)
    requires
        copies_ok(data),
    ensures
        copies_checked(data.den()),
{
    reveal(copies_checked);
}

/// The plan data of which `copies_checked` says that it exists.
pub proof fn lemma_checked_copies(d: Deployment) -> (data: DeploymentData)
    requires
        copies_checked(d),
    ensures
        d == data.den(),
        copies_ok(data),
{
    reveal(copies_checked);
    choose|data: DeploymentData| d == #[trigger] data.den() && copies_ok(data)
}

/// **Every op that the engine built stays inside its contract event** on its own past, if the ops
/// before a later op met their integer preconditions (`host_built_given`).
pub proof fn lemma_session_host_built(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
)
    requires
// The trusted statements about what ran.

        host_thread_logged(d, r, ran),
        host_memory_truthful(d, r, ran),
        device_ran_logged_calls(d, r),
        device_safe(d, r),
        device_trace_logged(d, r),
        completion_reports_truthful(d, r),
        device_respects_waits(d, r),
        // What these statements ask of the engine: the submission rules, the records' arguments,
        // the seal, the kernels' own declarations and no data race.
        engine_duties(d, r),
        host_entries_own(d, r),
        // What the facts of an upload read besides its slot: the words that earlier uploads in the
        // log of its GPU left there.
        parts_ordered(d, r),
        copies_off_staged(d, r) && copy_stream_uploads_restore(d, r),
        copy_peers_host(d),
        unfinished_in_parts(d, r),
        // The plans.
        built_launch_once(d, r),
        host_buffers_have_one_use(d),
        host_units_unmixed(d),
        copies_checked(d),
        host_bytes_in_buffers(d) && host_writes_fixed(d) && host_buffer_one_writer(d),
        // The session's host work.
        host_works_fit(d, r, ran),
        names_honest(ran),
        sources_apart(ran),
        sources_kept(d, r, ran),
        slot_cover(d, r, side.0),
        staged_reads(d, r, side.0),
        one_entry(r.logs, side.0, side.1),
        uploads_filled(d, r, ran),
        restore_upload_states_no_fact(d, r),
        entries_checked(d, r),
    ensures
        host_built_given(d, r),
        sources_ready(d, r, ran),
        host_ops_on_host(d, r),
{
    lemma_submission_prefix_rules(d, r);
    lemma_device_trace_ops_wf_logged(d, r);
    lemma_host_ops_on_host(d, r);
    assert(sources_ready(d, r, ran)) by {
        let src = lemma_kept_sources(d, r, ran);
        lemma_sources_ready(d, r, ran, src);
    }
    assert(staged_writes_fit(d, r)) by {
        reveal(copies_checked);
        let data = choose|data: DeploymentData| d == #[trigger] data.den() && copies_ok(data);
        lemma_staged_writes_fit(data, r);
    }
    assert(slot_order_ctx(d, r, side.0, side.1)) by {
        reveal(slot_order_ctx);
    }
    lemma_host_built_given(d, r, ran, side);
}

} // verus!

//! `reachable` on the miniature's two concrete runs (`run_with::b1_run_with(clean)`: `clean =
//! false` is the overflow run, where request 0 overflows in the attention chain; `clean = true` is
//! the clean run), at the policy of tolerance `eps` (`seal_t1::b1_sem`). This file only composes;
//! it proves nothing about the runs itself:
//! - `run_wf`: `run_with_wf::lemma_b1_rw_run_wf`;
//! - `invocations_args_ok`: `run_with_wf::lemma_b1_rw_invocations_args_ok`;
//! - `unordered_invocations_disjoint`: `ownership::lemma_b1_run_ownership_ok`;
//! - `kernel_units_ok`, `ops_in_events`, `host_built_ok`: `device::lemma_b1_w_device_ok` (needs
//!   `eps >= 0`), `device::lemma_b1_w_in_events`, `host::lemma_b1_w_host_built_ok`;
//! - every entry fact sourced: `carry::lemma_b1_run_entry_sourced`;
//! - `invocations_names_ok`: `run_names::lemma_b1_rw_invocations_names_ok`;
//! - `emission_backed` for every emission (with the host readback):
//!   `emit::lemma_b1_rw_emission_backed`;
//! - `ingress_ok` (both halves) and `startup_ints_ok`: `run_ingress::lemma_b1_rw_ingress_ok`,
//!   `run_ingress::lemma_b1_rw_startup_ints_ok`.
//!
//! - `device_trace_ok`, the submission log's rules and the device's orders:
//!   `log_calls::lemma_b1_device_trace_ok`.
//!
//! Nothing is assumed: `reachable` holds of both runs at every tolerance `eps >= 0`.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::run::*;
use crate::deployment::*;
use crate::carry::*;
use crate::device::*;
use crate::emit::*;
use crate::host::*;
use crate::model::*;
use crate::log_calls::*;
use crate::ownership::*;
use crate::run_names::*;
use crate::run_ingress::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

/// **The concrete run is reachable** at any tolerance `eps >= 0`.
pub proof fn lemma_b1_reachable(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        reachable(b1_sem(eps), b1_deployment(), b1_run_with(clean)),
{
    reveal(reachable);
    lemma_b1_device_trace_ok(clean);
    lemma_b1_rw_run_wf(clean);
    lemma_b1_rw_invocations_args_ok(clean);
    lemma_b1_run_ownership_ok(clean);
    lemma_b1_w_device_ok(eps, clean);
    lemma_b1_w_in_events(clean);
    lemma_b1_w_host_built_ok(eps, clean);
    lemma_b1_run_entry_sourced(clean);
    lemma_b1_rw_invocations_names_ok(clean);
    lemma_b1_rw_emission_backed(clean);
    lemma_b1_rw_ingress_ok(clean);
    lemma_b1_rw_startup_ints_ok(clean);
}

} // verus!

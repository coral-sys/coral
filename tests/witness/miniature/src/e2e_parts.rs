//! The core's part of `theorem_e2e`'s premise sets on the miniature's overflow run, conjunct by
//! conjunct. `together` has the sets themselves, and the claim's, on the clean run:
//! - `e2e_physical`: `seal_physical`, `run_wf`, `device_safe`, `host_built_physical_ok`,
//!   `invocations_args_ok`, `unordered_invocations_disjoint`, `startup_ints_ok`, `device_trace_ok`,
//!   and `int_carry_ok` (proved here: the prefix's page word, in every later step);
//! - `e2e_serving`: `witness_t1`'s four premises of `theorem_serve`;
//! - `e2e_reference`: `seal_data` and `policy_env_ok`.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_finished_run_safe;
use coral_spec::execution::run::*;
use crate::deployment::*;
use crate::device::*;
use crate::host::*;
use crate::model::*;
use crate::ownership::*;
use crate::reach_run::*;
use crate::run_ingress::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use crate::seal_t1::*;
use crate::t1_witness::*;
use vstd::prelude::*;

verus! {

/// **Every integer entry fact of a later step is carried** (`int_carry_ok`): each later record has
/// one, the prefix's page word, and it comes from the load step's exit.
pub proof fn lemma_b1_int_carry_ok(clean: bool)
    ensures
        int_carry_ok(b1_deployment(), b1_run_with(clean)),
        forall|k: int|
            0 < k < 4 ==> !((#[trigger] entry_of(
                b1_deployment(),
                b1_run_with(clean),
                k,
            ))[crate::carry::b1_prefix_slot(k as nat) as int] is Stores),
{
    lemma_b1_run_with(clean);
    let d = b1_deployment();
    let r = b1_run_with(clean);
    assert forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) implies exists|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x) by {
        crate::carry::lemma_b1_int_entries(clean, k as nat, x);
        crate::carry::lemma_b1_run_carried_prefix(clean, k as nat);
        assert(carried(d, r, 0, 7, k, x));
    }
    assert forall|k: int| 0 < k < 4 implies !((#[trigger] entry_of(
        d,
        r,
        k,
    ))[crate::carry::b1_prefix_slot(k as nat) as int] is Stores) by {
        crate::carry::lemma_b1_prefix_in(clean, k as nat);
        crate::carry::lemma_b1_int_entries(
            clean,
            k as nat,
            crate::carry::b1_prefix_slot(k as nat) as int,
        );
    }
}

/// **`theorem_e2e`'s premises on the miniature's overflow run**, every conjunct of `e2e_physical`,
/// `e2e_serving` and `e2e_reference`, at tolerance `eps >= 0`.
pub proof fn witness_e2e_parts(eps: real)
    requires
        eps >= 0real,
    ensures
// e2e_physical

        seal_physical(b1_deployment()),
        run_wf(b1_deployment(), b1_run()),
        device_trace_ok(b1_deployment(), b1_run()),
        device_safe(b1_deployment(), b1_run()),
        ops_in_events(b1_deployment(), b1_run()),
        host_built_physical_ok(b1_deployment(), b1_run()),
        startup_ints_ok(b1_deployment(), b1_run()),
        invocations_args_ok(b1_deployment(), b1_run()),
        int_carry_ok(b1_deployment(), b1_run()),
        unordered_invocations_disjoint(b1_deployment(), b1_run()),
        // e2e_serving (and e2e_reference's two)
        seal_data(b1_deployment(), b1_pe(eps)),
        policy_env_ok(b1_pe(eps)),
        env_matches(b1_pe(eps), b1_sem(eps)),
        reachable(b1_sem(eps), b1_deployment(), b1_run()),
{
    witness_t1(eps);
    crate::log_calls::lemma_b1_device_trace_ok(false);
    lemma_b1_rw_run_wf(false);
    lemma_b1_w_in_events(false);
    lemma_b1_w_host_built_ok(eps, false);
    lemma_b1_rw_invocations_args_ok(false);
    lemma_b1_int_carry_ok(false);
    lemma_b1_run_ownership_ok(false);
    lemma_b1_rw_startup_ints_ok(false);
    lemma_finished_run_safe(b1_deployment(), b1_run());
}

} // verus!

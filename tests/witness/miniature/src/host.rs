//! `host_built_ok` holds: only the host's read of the token is host-built. Every launch of every
//! other contract runs on device 0 or 1, which the device table lists as GPUs. No op has staged
//! bytes. Every unit met its contract (`device`), so the host's unit did, and its op stayed in its
//! event.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::run::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::log_rules::lemma_b1_op_event;
use crate::deployment::*;
use crate::device::*;
use crate::devices::*;
use crate::seal_t1::*;
use crate::plans::*;
use crate::run::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use vstd::prelude::*;

verus! {

/// The one unit whose bytes are the host's computes nothing: it is the read of the token (contract
/// 16). No op was staged, and each other contract runs on a GPU.
proof fn lemma_b1_host_unit_empty(clean: bool, k: int, u: int)
    requires
        0 <= k < b1_run_with(clean).invocations.len() && 0 <= u < b1_run_with(
            clean,
        ).invocations[k].units.len(),
        unit_engine_built(b1_deployment(), b1_run_with(clean), k, u),
    ensures
        contract_of(b1_deployment(), b1_run_with(clean).invocations[k].plan, u).body.len() == 0,
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_with(clean);
    lemma_b1_unit_contract(k as nat, u as nat);
    lemma_b1_deployment();
    assert(!unit_staged(r, k, u)) by {
        reveal(unit_staged);
        assert forall|i: int| 0 <= i < r.trace.ops.len() implies (
        #[trigger] r.trace.ops[i]).staged is None by {
            lemma_b1_op_event(clean, i as nat);
        }
    }
    let n = if k == 0 {
        0
    } else if k == 1 {
        b1_prefill_contract(u as nat).0
    } else {
        b1_decode_contract(u as nat).0
    };
    let c = contract_of(d, r.invocations[k].plan, u);
    assert(r.invocations[k] == b1_run_record(clean, k as nat));
    assert(c == b1_unit_contract(k as nat, u as nat));
    assert(c == b1_contract_of(n));
    assert(host_built(c, d.devices));
    if n < 16 {
        let (e, l) = choose|e: int, l: int|
            0 <= e < c.events.len() && 0 <= l < c.events[e].launches.len() && is_host(
                d.devices,
                (#[trigger] c.events[e].launches[l]).device,
            );
        lemma_b1_contract_on_gpus(n);
        reveal(b1_contract_on_gpus);
        assert(b1_launch_on_gpu(b1_contract_of(n).events[e].launches[l]));
        assert(!is_host(d.devices, c.events[e].launches[l].device));
        assert(false);
    }
    assert(n == 16);
    assert(c == b1_k_host_read()) by {
        reveal(b1_contract_of);
    }
    lemma_b1_k_host_read();
}

/// **`host_built_ok` holds on the concrete run, clean or overflowing**: every unit met its contract
/// and every op stayed in its event, whoever built it.
pub proof fn lemma_b1_w_host_built_ok(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        host_built_ok(b1_sem(eps), b1_deployment(), b1_run_with(clean)),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_with(clean);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && op_engine_built(d, r.trace.ops[i]) implies op_event_ok(
        d,
        r,
        i,
    ) by {
        lemma_b1_w_op_ok(clean, i as nat);
    }
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies meets(
        contract_of(d, r.invocations[k].plan, u),
        b1_sem(eps),
        #[trigger] r.invocations[k].units[u],
    ) by {
        assert(r.invocations[k] == b1_run_record(clean, k as nat));
        lemma_b1_w_unit_meets(eps, clean, k as nat, u as nat);
    }
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && unit_engine_built(
            d,
            r,
            k,
            u,
        ) implies numbers_stay(
        b1_sem(eps),
        contract_of(d, r.invocations[k].plan, u),
        #[trigger] r.invocations[k].units[u],
    ) by {
        lemma_b1_host_unit_empty(clean, k, u);
        reveal(numbers_stay);
    }
}

} // verus!

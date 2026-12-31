//! The device table is consistent with the plans (`devices_ok`, a seal clause): four distinct
//! devices in machine 0 (the two GPUs and the host's two threads), a host there, and every launch
//! device, copy peer and allocation device is listed.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use crate::layout::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::chains::*;
use crate::deployment::*;
use vstd::prelude::*;

verus! {

/// Launch `l` runs on a GPU, and names an entry of the table (a GPU, or the host for the readback)
/// as its peer if it names one.
pub open spec fn b1_launch_on_gpu(l: Launch) -> bool {
    &&& l.device.0 < 2
    &&& l.peer matches Some(p) ==> p.0 < 4
}

/// Every launch of contract `n` is on a GPU of the table, its peer in the table.
#[verifier::opaque]
pub open spec fn b1_contract_on_gpus(n: nat) -> bool {
    forall|j: int, l: int|
        0 <= j < b1_contract_of(n).events.len() && 0 <= l < b1_contract_of(
            n,
        ).events[j].launches.len() ==> b1_launch_on_gpu(
            #[trigger] b1_contract_of(n).events[j].launches[l],
        )
}

/// Contracts 0 to 3.
proof fn lemma_b1_on_gpus_contracts_0_to_3(n: nat)
    requires
        0 <= n <= 3,
    ensures
        b1_contract_on_gpus(n),
{
    reveal(b1_launch);
    reveal(b1_contract_of);
    reveal(b1_contract_on_gpus);
    reveal(b1_k_table);
    reveal(b1_k_norm);
    reveal(b1_k_kv);
}

/// Contracts 4 to 7.
proof fn lemma_b1_on_gpus_contracts_4_to_7(n: nat)
    requires
        4 <= n <= 7,
    ensures
        b1_contract_on_gpus(n),
{
    reveal(b1_copy_launch);
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_launch);
    reveal(b1_contract_on_gpus);
    reveal(b1_k_q);
    reveal(b1_k_copy_q);
    reveal(b1_k_attn);
    reveal(b1_k_fused);
}

/// Contracts 8 to 11.
proof fn lemma_b1_on_gpus_contracts_8_to_11(n: nat)
    requires
        8 <= n <= 11,
    ensures
        b1_contract_on_gpus(n),
{
    reveal(b1_copy_launch);
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_launch);
    reveal(b1_contract_on_gpus);
    reveal(b1_k_copy_act);
    reveal(b1_k_mlp_part);
    reveal(b1_k_allreduce);
}

/// Contracts 12 to 15.
proof fn lemma_b1_on_gpus_contracts_12_to_15(n: nat)
    requires
        12 <= n <= 15,
    ensures
        b1_contract_on_gpus(n),
{
    reveal(b1_contract_of);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_contract_on_gpus);
    reveal(b1_k_logits);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
}

/// Every contract but the host's read of the token (contract 16).
pub proof fn lemma_b1_contract_on_gpus(n: nat)
    requires
        n < 16,
    ensures
        b1_contract_on_gpus(n),
{
    if n < 4 {
        lemma_b1_on_gpus_contracts_0_to_3(n);
    } else if n < 8 {
        lemma_b1_on_gpus_contracts_4_to_7(n);
    } else if n < 12 {
        lemma_b1_on_gpus_contracts_8_to_11(n);
    } else {
        lemma_b1_on_gpus_contracts_12_to_15(n);
    }
}

/// Every allocation of the frame is on a device of the table.
pub proof fn lemma_b1_frame_on_gpus()
    ensures
        forall|a: AllocId| #[trigger]
            b1_frame().allocs.contains_key(a) ==> b1_frame().allocs[a].device.0 < 4,
{
}

/// The table's entries: two GPUs and two threads of the host, in one machine.
proof fn lemma_b1_entries()
    ensures
        b1_devices().len() == 4,
        !(b1_devices()[0].kind is Host) && !(b1_devices()[1].kind is Host)
            && b1_devices()[2].kind is Host && b1_devices()[3].kind is Host,
        b1_devices()[2].ordinal != b1_devices()[3].ordinal,
        b1_devices()[3].node == b1_devices()[2].node,
        b1_devices()[0].ordinal != b1_devices()[1].ordinal,
        b1_devices()[0].node == b1_devices()[2].node && b1_devices()[1].node
            == b1_devices()[2].node,
{
}

/// The table's entries differ.
proof fn lemma_b1_table_ok()
    ensures
        forall|i: int, j: int|
            0 <= i < j < b1_devices().len() ==> #[trigger] b1_devices()[i]
                != #[trigger] b1_devices()[j],
{
    lemma_b1_entries();
    let ds = b1_devices();
    assert forall|i: int, j: int| 0 <= i < j < ds.len() implies #[trigger] ds[i]
        != #[trigger] ds[j] by {
        assert(i == 0 || i == 1 || i == 2);
        assert(j == 1 || j == 2 || j == 3);
    }
}

/// Every entry's machine has a host: entry 2. The core's clause says that some entry is one. As an
/// assumption that `exists` makes the solver loop, since each host that it finds is an entry again,
/// so this states it of entry 2.
proof fn lemma_b1_hosts()
    ensures
        forall|i: int|
            0 <= i < b1_devices().len() ==> b1_devices()[2].kind is Host && b1_devices()[2].node
                == (#[trigger] b1_devices()[i]).node,
{
    lemma_b1_entries();
    assert forall|i: int| 0 <= i < b1_devices().len() implies b1_devices()[2].kind is Host
        && b1_devices()[2].node == (#[trigger] b1_devices()[i]).node by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
}

/// One launch of one unit names devices of the table.
proof fn lemma_b1_launch_listed(q: int, u: int, j: int, l: int)
    requires
        0 <= q < b1_deployment().plans.len(),
        0 <= u < b1_deployment().plans[q].units.len(),
        0 <= j < contract_of(b1_deployment(), q as nat, u).events.len(),
        0 <= l < contract_of(b1_deployment(), q as nat, u).events[j].launches.len(),
    ensures
        ({
            let launch = contract_of(b1_deployment(), q as nat, u).events[j].launches[l];
            launch.device.0 < 4 && (launch.peer matches Some(p) ==> p.0 < 4)
        }),
{
    reveal(b1_host_read_launch);
    reveal(b1_contract_of);
    let d = b1_deployment();
    let c = d.plans[q].units[u].contract;
    assert(d.contracts.contains_key(c) && c.0 < b1_n_contracts() && d.contracts[c]
        == b1_contract_of(c.0)) by {
        lemma_b1_deployment();
        lemma_b1_plans_have_contracts();
    }
    if c.0 == 16 {
        lemma_b1_k_host_read();
    } else {
        lemma_b1_contract_on_gpus(c.0);
        reveal(b1_contract_on_gpus);
        assert(b1_launch_on_gpu(b1_contract_of(c.0).events[j].launches[l]));
    }
}

/// Every plan has the miniature's frame, and the table is the miniature's.
proof fn lemma_b1_frames()
    ensures
        b1_deployment().devices == b1_devices(),
        forall|q: int|
            0 <= q < b1_deployment().plans.len() ==> (#[trigger] b1_deployment().plans[q]).frame
                == b1_frame(),
{
    lemma_b1_deployment();
}

/// Every launch of every unit names devices of the table, and so does every allocation.
proof fn lemma_b1_listed()
    ensures
        ({
            let d = b1_deployment();
            &&& forall|q: int, u: int, j: int, l: int|
                0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
                    d,
                    q as nat,
                    u,
                ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len()
                    ==> {
                    let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
                    launch.device.0 < 4 && (launch.peer matches Some(p) ==> p.0 < 4)
                }
            &&& forall|q: int, a: AllocId|
                0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(a)
                    ==> d.plans[q].frame.allocs[a].device.0 < 4
        }),
{
    hide(contract_of);
    lemma_b1_frames();
    lemma_b1_frame_on_gpus();
    let d = b1_deployment();
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < 4 && (launch.peer matches Some(p) ==> p.0 < 4)
    } by {
        lemma_b1_launch_listed(q, u, j, l);
    }
}

pub proof fn lemma_b1_devices_ok()
    ensures
        devices_ok(b1_deployment()),
{
    reveal(devices_ok);
    assert(b1_devices().len() == 4) by {
        lemma_b1_entries();
    }
    assert(b1_deployment().devices == b1_devices()) by {
        lemma_b1_frames();
    }
    lemma_b1_listed();
    lemma_b1_table_ok();
    lemma_b1_hosts();
}

} // verus!

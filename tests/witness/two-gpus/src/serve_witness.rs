//! **The run is reachable on the two-GPU deployment**: `serve_run`'s run, at `wit_d(g1, p)`, meets
//! `reachable`'s conjuncts. This file joins the pieces: every unit meets its contract
//! (`serve_meets_body`, `serve_meets_head_run`, `serve_meets_ingress`), so the run's events are
//! physically safe; the records partition the step graph and replay the trace; two ops that no
//! chain of waits orders share no byte that one of them stores (`lemma_witness_ops_apart`); the
//! arguments fit the frames (`serve_args`); ingress and the entry facts' sources are
//! `serve_entry`'s.
//!
//! `lemma_witness_reachable` takes one premise, `wit_pending` (`submissions_ok`): the submission
//! half of `device_trace_ok`, which reads the per-device logs.
//! `submissions::lemma_witness_submissions` proves it.
use crate::copy::*;
use crate::deploy::*;
use crate::full::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::local::*;
#[cfg(verus_keep_ghost)]
use crate::log_order::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::one_item::no_item_faulted;
use crate::ranks::*;
use crate::sampler::*;
use crate::serve_args::*;
use crate::serve_emit::*;
use crate::serve_entry::*;
use crate::serve_meets_body::*;
#[cfg(verus_keep_ghost)]
use crate::serve_meets_head::lemma_local_event_shape;
use crate::serve_meets_head_run::*;
use crate::serve_meets_ingress::*;
#[cfg(verus_keep_ghost)]
use crate::serve_meets_sampler::lemma_witness_sampler_meets;
use crate::serve_run::*;
use crate::serve_trace::*;
#[cfg(verus_keep_ghost)]
use crate::submissions::{lemma_sub_complete, lemma_sub_host_back_to_back};
use crate::record_names::*;
#[cfg(verus_keep_ghost)]
use crate::launches::{lemma_local_event, lemma_split_launches};
#[cfg(verus_keep_ghost)]
use crate::startup_conflicts::{lemma_split_writes_apart, touch_buf, writes_buf};
#[cfg(verus_keep_ghost)]
use crate::startup_bind::{
    lemma_one_item_load_names, lemma_one_item_serve_names, lemma_serve_plan_units,
};
use crate::units::*;
use crate::uploads::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_lone_recorded, lemma_lone_wf, steps_lone};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The contract id of load unit `u`.
pub open spec fn load_contract_id(u: nat) -> ContractId {
    if u < 2 {
        c_upload(u)
    } else if u < 4 {
        c_wcopy((u - 2) as nat)
    } else if u < 6 {
        c_hupload((u - 4) as nat)
    } else {
        c_hcopy((u - 6) as nat)
    }
}

/// The deployment's contract at that id.
proof fn lemma_load_contract(u: nat)
    requires
        u < 8,
    ensures
        split_contracts(wit_codec())[load_contract_id(u)] == (if u < 2 {
            local_contract(shard_local(w_shard(u), wit_codec()))
        } else if u < 4 {
            copy_contract(shard_copy(w_shard((u - 2) as nat), wit_codec()))
        } else if u < 6 {
            local_contract(shard_local(hw_shard((u - 4) as nat), wit_codec()))
        } else {
            copy_contract(shard_copy(hw_shard((u - 6) as nat), wit_codec()))
        }),
{
    lemma_split_contract_at(load_contract_id(u));
}

/// The load plan names that id at unit `u`.
proof fn lemma_load_contract_id(u: nat)
    requires
        u < 8,
    ensures
        load_plan(wit_codec()).units[u as int].contract == load_contract_id(u),
{
    lemma_load_plan(wit_codec());
}

// ---------------------------------------------------------------- Which contract each unit runs
/// The contract of each load unit: of each weight, the host's two cuts and then their copies.
pub proof fn lemma_witness_contract_load(g1: OperatorGraph, p: WeightCuts, u: nat)
    requires
        u < 8,
    ensures
        contract_of(wit_d(g1, p), 0, u as int) == (if u < 2 {
            local_contract(shard_local(w_shard(u), wit_codec()))
        } else if u < 4 {
            copy_contract(shard_copy(w_shard((u - 2) as nat), wit_codec()))
        } else if u < 6 {
            local_contract(shard_local(hw_shard((u - 4) as nat), wit_codec()))
        } else {
            copy_contract(shard_copy(hw_shard((u - 6) as nat), wit_codec()))
        }),
{
    lemma_witness_contract_of(g1, p, 0, u);
    lemma_load_contract_id(u);
    lemma_load_contract(u);
}

/// The same, by the slice that the unit moves.
pub proof fn lemma_witness_load_shard(g1: OperatorGraph, p: WeightCuts, u: int)
    requires
        0 <= u < 8,
    ensures
        contract_of(wit_d(g1, p), 0, u) == ({
            let s = crate::load_table::up_shard(lane(u));
            if host_place(u) {
                local_contract(shard_local(s, wit_codec()))
            } else {
                copy_contract(shard_copy(s, wit_codec()))
            }
        }),
{
    lemma_witness_contract_of(g1, p, 0, u as nat);
    crate::load_table::lemma_load_unit(wit_codec(), u);
}

/// One contract of the deployment, by its id (the load plan's eight).
pub proof fn lemma_split_contract_at(id: ContractId)
    requires
        id.0 < 2 || (7 <= id.0 < 9) || (17 <= id.0 < 21),
    ensures
        split_contracts(wit_codec())[id] == (if id.0 < 2 {
            local_contract(shard_local(w_shard(id.0), wit_codec()))
        } else if id.0 < 9 {
            local_contract(shard_local(hw_shard((id.0 - 7) as nat), wit_codec()))
        } else if id.0 < 19 {
            copy_contract(shard_copy(w_shard((id.0 - 17) as nat), wit_codec()))
        } else {
            copy_contract(shard_copy(hw_shard((id.0 - 19) as nat), wit_codec()))
        }),
{
    lemma_split_contracts(wit_codec());
    if id.0 < 2 {
        assert(id == c_upload(id.0));
    } else if id.0 < 9 {
        assert(id == c_hupload((id.0 - 7) as nat));
    } else if id.0 < 19 {
        assert(id == c_wcopy((id.0 - 17) as nat));
    } else {
        assert(id == c_hcopy((id.0 - 19) as nat));
    }
}

/// The contract of each client-input copy of a serving record (units 0 to 11).
pub proof fn lemma_witness_contract_copy(g1: OperatorGraph, p: WeightCuts, u: nat)
    requires
        u < 12,
    ensures
        contract_of(wit_d(g1, p), 1, u as int) == (if host_place(u as int) {
            inbox_contract(client_of(u / 4), u % 2, 0, run_codecs())
        } else {
            stage_contract(client_of(u / 4), u % 2, 0, run_codecs())
        }),
{
    let c = wit_codec();
    lemma_serve_plan_units(c);
    lemma_witness_contract_of(g1, p, 1, u);
    let (v, r) = (u / 4, u % 2);
    if host_place(u as int) {
        assert(u == 4 * v + r);
        lemma_split_ingress_contracts(c, v, r);
    } else {
        assert(u == 4 * v + 2 + r);
        lemma_split_ingress_contracts(c, v, r);
    }
}

/// The contract id of serving unit `u`, for the twelve kernels before the sampler.
pub open spec fn body_id(u: nat) -> ContractId {
    if u < 14 {
        c_norm((u - 12) as nat)
    } else if u < 16 {
        c_part((u - 14) as nat)
    } else if u == 16 {
        c_reduce()
    } else if u < 19 {
        c_fnorm((u - 17) as nat)
    } else if u < 21 {
        c_share((u - 19) as nat)
    } else if u == 21 {
        c_gather()
    } else {
        c_permute((u - 22) as nat)
    }
}

/// The serving plan names that id at unit `u`.
proof fn lemma_body_id(u: nat)
    requires
        12 <= u < 24,
    ensures
        serve_plan(wit_codec()).units[u as int].contract == body_id(u),
{
    lemma_serve_units(wit_codec());
    assert(serving_unit_index((u - 12) as nat) == u);
}

/// The deployment's contract at that id.
proof fn lemma_body_contract(u: nat)
    requires
        12 <= u < 24,
    ensures
        split_contracts(wit_codec())[body_id(u)] == (if u < 14 {
            local_contract(norm_local((u - 12) as nat, wit_codec()))
        } else if u < 16 {
            local_contract(part_local((u - 14) as nat, wit_codec()))
        } else if u == 16 {
            reduce_contract(wit_codec())
        } else if u < 19 {
            local_contract(fnorm_local((u - 17) as nat, wit_codec()))
        } else if u < 21 {
            local_contract(share_local((u - 19) as nat, wit_codec()))
        } else if u == 21 {
            gather_contract(wit_codec())
        } else {
            permute_contract((u - 22) as nat, wit_codec())
        }),
{
    lemma_split_contracts(wit_codec());
}

/// The contract of each body and head unit of a serving record (units 12 to 23).
pub proof fn lemma_witness_contract_body(g1: OperatorGraph, p: WeightCuts, u: nat)
    requires
        12 <= u < 24,
    ensures
        contract_of(wit_d(g1, p), 1, u as int) == (if u < 14 {
            local_contract(norm_local((u - 12) as nat, wit_codec()))
        } else if u < 16 {
            local_contract(part_local((u - 14) as nat, wit_codec()))
        } else if u == 16 {
            reduce_contract(wit_codec())
        } else if u < 19 {
            local_contract(fnorm_local((u - 17) as nat, wit_codec()))
        } else if u < 21 {
            local_contract(share_local((u - 19) as nat, wit_codec()))
        } else if u == 21 {
            gather_contract(wit_codec())
        } else {
            permute_contract((u - 22) as nat, wit_codec())
        }),
{
    lemma_witness_contract_of(g1, p, 1, u);
    lemma_body_id(u);
    lemma_body_contract(u);
}

// ---------------------------------------------------------------- Every unit meets its contract
/// The load record's units meet their contracts.
pub proof fn lemma_witness_meets_load(g1: OperatorGraph, p: WeightCuts, u: nat)
    requires
        u < 8,
    ensures
        meets(contract_of(wit_d(g1, p), 0, u as int), wit_sem(), wit_unit(0, u)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 0, u as int), wit_unit(0, u)),
{
    lemma_witness_contract_load(g1, p, u);
    if u < 2 {
        lemma_meets_wcut(u);
    } else if u < 4 {
        lemma_meets_wcopy((u - 2) as nat);
        assert(wit_unit(0, (2 + (u - 2) as nat) as nat) == wit_unit(0, u));
    } else if u < 6 {
        lemma_meets_hcut((u - 4) as nat);
        assert(wit_unit(0, (4 + (u - 4) as nat) as nat) == wit_unit(0, u));
    } else {
        lemma_meets_hcopy((u - 6) as nat);
        assert(wit_unit(0, (6 + (u - 6) as nat) as nat) == wit_unit(0, u));
    }
}

/// A serving record's client-input copies meet their contracts.
pub proof fn lemma_witness_meets_copy(g1: OperatorGraph, p: WeightCuts, s: nat, u: nat)
    requires
        s == 1 || s == 2,
        u < 12,
    ensures
        meets(contract_of(wit_d(g1, p), 1, u as int), wit_sem(), wit_unit(s, u)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 1, u as int), wit_unit(s, u)),
{
    lemma_witness_contract_copy(g1, p, u);
    let (v, r) = (u / 4, u % 2);
    if host_place(u as int) {
        assert(u == 4 * v + r);
        lemma_witness_inbox_meets(s, v, r);
    } else {
        assert(u == 4 * v + 2 + r);
        lemma_witness_stage_meets(s, v, r);
    }
}

/// `lemma_witness_meets_body` for the norms, the parts and the all-reduce.
proof fn lemma_witness_meets_norms_parts_sum(g1: OperatorGraph, p: WeightCuts, s: nat, u: nat)
    requires
        s == 1 || s == 2,
        12 <= u < 17,
    ensures
        meets(contract_of(wit_d(g1, p), 1, u as int), wit_sem(), wit_unit(s, u)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 1, u as int), wit_unit(s, u)),
{
    lemma_witness_contract_body(g1, p, u);
    if u < 14 {
        lemma_meets_norm(s, (u - 12) as nat);
        assert(wit_unit(s, 12 + (u - 12) as nat) == wit_unit(s, u));
    } else if u < 16 {
        lemma_meets_part(s, (u - 14) as nat);
        assert(wit_unit(s, 14 + (u - 14) as nat) == wit_unit(s, u));
    } else {
        lemma_meets_reduce(s);
    }
}

/// `lemma_witness_meets_body` for the final norms, the shares, the gather and the permutes.
proof fn lemma_witness_meets_head(g1: OperatorGraph, p: WeightCuts, s: nat, u: nat)
    requires
        s == 1 || s == 2,
        17 <= u < 24,
    ensures
        meets(contract_of(wit_d(g1, p), 1, u as int), wit_sem(), wit_unit(s, u)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 1, u as int), wit_unit(s, u)),
{
    lemma_witness_contract_body(g1, p, u);
    if u < 19 {
        lemma_meets_fnorm(s, (u - 17) as nat);
        assert(wit_unit(s, (17 + (u - 17) as nat) as nat) == wit_unit(s, u));
    } else if u < 21 {
        lemma_meets_share(s, (u - 19) as nat);
        assert(wit_unit(s, (19 + (u - 19) as nat) as nat) == wit_unit(s, u));
    } else if u == 21 {
        lemma_meets_gather(s);
    } else {
        lemma_meets_permute(s, (u - 22) as nat);
        assert(wit_unit(s, (22 + (u - 22) as nat) as nat) == wit_unit(s, u));
    }
}

/// A serving record's body and head units (12 to 23) meet their contracts.
pub proof fn lemma_witness_meets_body(g1: OperatorGraph, p: WeightCuts, s: nat, u: nat)
    requires
        s == 1 || s == 2,
        12 <= u < 24,
    ensures
        meets(contract_of(wit_d(g1, p), 1, u as int), wit_sem(), wit_unit(s, u)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 1, u as int), wit_unit(s, u)),
{
    if u < 17 {
        lemma_witness_meets_norms_parts_sum(g1, p, s, u);
    } else {
        lemma_witness_meets_head(g1, p, s, u);
    }
}

/// The sampler meets its contract on both serving records.
pub proof fn lemma_witness_deployment_sampler_meets(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        meets(contract_of(wit_d(g1, p), 1, 24), wit_sem(), wit_unit(s, 24)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 1, 24), wit_unit(s, 24)),
{
    let c = wit_codec();
    lemma_serve_units(c);
    lemma_split_contracts(c);
    lemma_witness_contract_of(g1, p, 1, 24);
    assert(serving_unit_index(12) == 24);
    lemma_witness_sampler_meets(s);
}

/// The token readback meets its contract on both serving records.
pub proof fn lemma_witness_deployment_readback_meets(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        meets(contract_of(wit_d(g1, p), 1, 25), wit_sem(), wit_unit(s, 25)),
        no_item_faulted(wit_codecs(), contract_of(wit_d(g1, p), 1, 25), wit_unit(s, 25)),
{
    let c = wit_codec();
    lemma_serve_units(c);
    lemma_split_contracts(c);
    lemma_witness_contract_of(g1, p, 1, 25);
    assert(serving_unit_index(13) == 25);
    lemma_witness_readback_meets(s);
}

/// Every unit of every record meets its contract, and none of its items faulted.
pub open spec fn wit_all_meet(g1: OperatorGraph, p: WeightCuts) -> bool {
    forall|k: int, u: int|
        #![trigger wit_run().invocations[k].units[u]]
        0 <= k < wit_run().invocations.len() && 0 <= u < wit_run().invocations[k].units.len() ==> {
            let (kc, ev) = (
                contract_of(wit_d(g1, p), wit_run().invocations[k].plan, u),
                wit_run().invocations[k].units[u],
            );
            meets(kc, wit_sem(), ev) && no_item_faulted(wit_codecs(), kc, ev)
        }
}

/// **Every unit of the run meets its contract, and no item faulted.**
pub proof fn lemma_witness_all_meet(g1: OperatorGraph, p: WeightCuts)
    ensures
        wit_all_meet(g1, p),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|k: int, u: int|
        #![trigger r.invocations[k].units[u]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies {
        let (kc, ev) = (contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]);
        meets(kc, wit_sem(), ev) && no_item_faulted(wit_codecs(), kc, ev)
    } by {
        assert(k == 0 || k == 1 || k == 2);
        assert(r.invocations[k] == wit_invocation(k as nat));
        lemma_witness_record(k as nat, u as nat, 0);
        if k == 0 {
            lemma_witness_meets_load(g1, p, u as nat);
        } else if u < 12 {
            lemma_witness_meets_copy(g1, p, k as nat, u as nat);
        } else if u < 24 {
            lemma_witness_meets_body(g1, p, k as nat, u as nat);
        } else if u == 24 {
            lemma_witness_deployment_sampler_meets(g1, p, k as nat);
        } else if u == 25 {
            lemma_witness_deployment_readback_meets(g1, p, k as nat);
        } else {
            lemma_witness_deployment_read_meets(g1, p, k as nat);
        }
    }
}

// ---------------------------------------------------------------- Safe events: device_ok,
// device_safe, host_built_ok
/// Trace op `i` stayed inside its contract event, at the arguments it ran with.
pub proof fn lemma_witness_op_safe(g1: OperatorGraph, p: WeightCuts, i: int)
    requires
        wit_all_meet(g1, p),
        0 <= i < wit_run().trace.ops.len(),
    ensures
        event_ok(
            contract_of(
                wit_d(g1, p),
                wit_run().trace.ops[i].plan,
                wit_run().trace.ops[i].unit as int,
            ).events[wit_run().trace.ops[i].local as int],
            wit_run().invocations[wit_run().trace.ops[i].step as int].args,
            wit_run().trace.ops[i].event,
        ),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    let o = r.trace.ops[i];
    lemma_witness_op_event(i as nat);
    lemma_op_pos(i as nat);
    let st = r.invocations[o.step as int];
    lemma_witness_record(op_record(i as nat), op_unit(i as nat), op_local(i as nat));
    assert(meets(contract_of(d, st.plan, o.unit as int), wit_sem(), st.units[o.unit as int]));
    assert(st.units[o.unit as int].events[o.local as int] == o.event);
    assert(st.units[o.unit as int].args == st.args);
}

/// The host's cuts are host-built: each has its one launch on the submitting host thread.
proof fn lemma_cut_on_host(s: Shard)
    requires
        s.on_host.device == host_dev(),
    ensures
        host_built(local_contract(shard_local(s, wit_codec())), split_devices()),
{
    let k = local_contract(shard_local(s, wit_codec()));
    lemma_local_event(shard_local(s, wit_codec()));
    lemma_local_event_shape(shard_local(s, wit_codec()));
    assert(is_host(split_devices(), k.events[0].launches[0].device));
}

/// Numbers stay numbers in every unit of the run: none of its items faulted.
pub proof fn lemma_witness_numbers(g1: OperatorGraph, p: WeightCuts, k: int, u: int)
    requires
        wit_all_meet(g1, p),
        0 <= k < wit_run().invocations.len() && 0 <= u < wit_run().invocations[k].units.len(),
    ensures
        numbers_stay(
            wit_sem(),
            contract_of(wit_d(g1, p), wit_run().invocations[k].plan, u),
            wit_run().invocations[k].units[u],
        ),
{
    let (kc, ev) = (
        contract_of(wit_d(g1, p), wit_run().invocations[k].plan, u),
        wit_run().invocations[k].units[u],
    );
    assert(no_item_faulted(wit_codecs(), kc, ev));
    reveal(no_item_faulted);
    coral_theorems::execution::run::run_miss::lemma_unfaulted_numbers(wit_sem(), kc, ev);
}

/// **The run's units meet their contracts and its ops stay in their events** (`kernel_units_ok` and
/// so `device_ok`, `ops_in_events`, `host_built_ok`).
pub proof fn lemma_witness_device(g1: OperatorGraph, p: WeightCuts)
    requires
        wit_all_meet(g1, p),
    ensures
        kernel_units_ok(wit_sem(), wit_d(g1, p), wit_run()),
        device_ok(wit_sem(), wit_d(g1, p), wit_run()),
        ops_in_events(wit_d(g1, p), wit_run()),
        host_built_ok(wit_sem(), wit_d(g1, p), wit_run()),
{
    reveal(ops_in_events);
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    coral_theorems::execution::run::run_miss::lemma_all_meet_units(wit_sem(), d, r);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_event_ok(d, r, i) by {
        lemma_witness_op_safe(g1, p, i);
        assert(r.trace.ops[i] == wit_op(i as nat));
        assert(finished(r.trace.ops[i]));
    }
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies numbers_stay(
        wit_sem(),
        contract_of(d, r.invocations[k].plan, u),
        #[trigger] r.invocations[k].units[u],
    ) by {
        lemma_witness_numbers(g1, p, k, u);
    }
}

// ---------------------------------------------------------------- The records partition the step
// graph (run_wf)
/// Record `k` runs exactly step `k`.
pub proof fn lemma_wit_in_record(k: int, s: StepId)
    ensures
        in_invocation(wit_run(), k, s) <==> (0 <= k < 3 && s == StepId(k as nat)),
{
    lemma_wit_run();
    if 0 <= k < 3 {
        let ss = wit_run().invocations[k].steps;
        assert(ss == seq![StepId(k as nat)]);
        assert(ss[0] == StepId(k as nat));
        if ss.contains(s) {
            let i = choose|i: int| 0 <= i < ss.len() && ss[i] == s;
            assert(i == 0);
        }
    }
}

/// Each record has its plan's unit count, runs its units back to back, with the record's arguments.
pub proof fn lemma_witness_shape(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        k < 3,
    ensures
        invocation_shape_ok(wit_d(g1, p), wit_invocation(k)),
{
    lemma_witness_plan_lens();
    lemma_witness_contract_of(
        g1,
        p,
        if k == 0 {
            0nat
        } else {
            1nat
        },
        0,
    );
    lemma_witness_records_chain(k);
}

/// How many units each plan has.
proof fn lemma_witness_plan_lens()
    ensures
        load_plan(wit_codec()).units.len() == 8,
        serve_plan(wit_codec()).units.len() == 27,
{
    lemma_load_plan_len(wit_codec());
    lemma_serve_units(wit_codec());
}

/// Each step of the run is computed alone.
pub proof fn lemma_witness_lone()
    ensures
        steps_lone(wit_run().step_graph),
{
    reveal(steps_lone);
    lemma_wit_run();
    lemma_run_step_graph();
    let d = wit_run().step_graph;
    assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d.steps[i]).last == StepId(
        i as nat,
    ) by {
        assert(i == 0 || i == 1 || i == 2);
    }
}

/// The step graph's parents come first, and it holds no padding step.
proof fn lemma_witness_step_graph(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        step_graph_wf(wit_run().step_graph),
        step_graph_pads_ok(optimized_graph(wit_d(g1, p)), wit_run().step_graph),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_run_step_graph();
    lemma_we_optimized_graph(g1, p);
    assert(step_graph_wf(r.step_graph)) by {
        assert forall|i: int, e: EdgeId|
            0 <= i < r.step_graph.steps.len()
                && #[trigger] r.step_graph.steps[i].parents.contains_key(
                e,
            ) implies r.step_graph.steps[i].parents[e].0 < i by {
            assert(i == 1 || i == 2);
        }
        lemma_witness_lone();
        lemma_lone_wf(r.step_graph);
    }
    assert(step_graph_pads_ok(optimized_graph(d), r.step_graph)) by {
        assert forall|s: StepId, e: EdgeId|
            #![trigger parent(r.step_graph, s, e)]
            s.0 < r.step_graph.steps.len() implies step_pads_ok(
            optimized_graph(d),
            r.step_graph,
            s,
            e,
        ) by {
            assert(!is_pad(optimized_graph(d), r.step_graph, s));
            assert(!optimized_graph(d).padding.padded.contains_key(e));
            if let Some(q) = parent(r.step_graph, s, e) {
                assert(!is_pad(optimized_graph(d), r.step_graph, q));
            }
        }
    }
}

/// Each step is run by one record.
proof fn lemma_witness_partition(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        forall|s: StepId|
            s.0 < wit_run().step_graph.steps.len() && !is_pad(
                optimized_graph(wit_d(g1, p)),
                wit_run().step_graph,
                s,
            ) ==> #[trigger] step_has_invocation(wit_run(), s),
        forall|k: int, k2: int, s: StepId| #[trigger]
            in_invocation(wit_run(), k, s) && #[trigger] in_invocation(wit_run(), k2, s) ==> k
                == k2,
        forall|k: int, k2: int, s: StepId, s2: StepId| #[trigger]
            in_invocation(wit_run(), k, s) && #[trigger] in_invocation(wit_run(), k2, s2) && k < k2
                ==> s.0 < s2.0,
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_run_step_graph();
    assert forall|s: StepId|
        s.0 < r.step_graph.steps.len() && !is_pad(
            optimized_graph(d),
            r.step_graph,
            s,
        ) implies #[trigger] step_has_invocation(r, s) by {
        lemma_wit_in_record(s.0 as int, s);
    }
    assert forall|k: int, k2: int, s: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s) implies k == k2 by {
        lemma_wit_in_record(k, s);
        lemma_wit_in_record(k2, s);
    }
    assert forall|k: int, k2: int, s: StepId, s2: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s2) && k < k2 implies s.0
        < s2.0 by {
        lemma_wit_in_record(k, s);
        lemma_wit_in_record(k2, s2);
    }
}

/// A step's parents are run by its record or an earlier one.
proof fn lemma_witness_parents()
    ensures
        forall|k: int, s: StepId| #[trigger]
            in_invocation(wit_run(), k, s) ==> s.0 < wit_run().step_graph.steps.len()
                && parents_not_later(wit_run(), k, s),
{
    let r = wit_run();
    lemma_wit_run();
    lemma_run_step_graph();
    assert forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) implies s.0
        < r.step_graph.steps.len() && parents_not_later(r, k, s) by {
        lemma_wit_in_record(k, s);
        assert forall|e: EdgeId|
            #![trigger parent(r.step_graph, s, e)]
            match parent(r.step_graph, s, e) {
                Some(q) => forall|k2: int| #[trigger] in_invocation(r, k2, q) ==> k2 <= k,
                None => true,
            } by {
            if let Some(q) = parent(r.step_graph, s, e) {
                assert(q.0 < s.0);
                assert forall|k2: int| #[trigger] in_invocation(r, k2, q) implies k2 <= k by {
                    lemma_wit_in_record(k2, q);
                }
            }
        }
    }
}

/// Each record has its plan's shape, and starts from the memory the one before it left.
proof fn lemma_witness_chain(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        forall|k: int|
            0 <= k < wit_run().invocations.len() ==> invocation_shape_ok(
                wit_d(g1, p),
                #[trigger] wit_run().invocations[k],
            ),
        forall|k: int|
            0 <= k < wit_run().invocations.len() - 1 ==> invocation_exit(
                #[trigger] wit_run().invocations[k],
            ) == invocation_entry(wit_run().invocations[k + 1]),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_shape_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        lemma_witness_shape(g1, p, k as nat);
    }
    lemma_witness_records_chain(0);
    lemma_witness_records_chain(1);
    lemma_witness_records_chain(2);
    assert forall|k: int| 0 <= k < r.invocations.len() - 1 implies invocation_exit(
        #[trigger] r.invocations[k],
    ) == invocation_entry(r.invocations[k + 1]) by {
        assert(k == 0 || k == 1);
    }
}

/// A record names only the load step, step 1 and its own step, so every name is below every later
/// record's step.
proof fn lemma_witness_names_below()
    ensures
        names_below_later(wit_run()),
{
    let r = wit_run();
    lemma_wit_run();
    assert forall|k: int, k2: int, key: ItemKey, s2: StepId|
        0 <= k < k2 && #[trigger] r.invocations[k].names.contains_key(key)
            && #[trigger] in_invocation(r, k2, s2) implies r.invocations[k].names[key].0 < s2.0 by {
        lemma_wit_in_record(k2, s2);
        assert(k == 0 || k == 1);
        assert(r.invocations[k] == wit_invocation(k as nat));
    }
    reveal(names_below_later);
}

proof fn lemma_witness_names_steps(g: OperatorGraph)
    ensures
        forall|k: int, key: ItemKey|
            0 <= k < wit_run().invocations.len()
                && #[trigger] wit_run().invocations[k].names.contains_key(key) ==> is_pad(
                g,
                wit_run().step_graph,
                wit_run().invocations[k].names[key],
            ) || exists|k2: int|
                k2 <= k && #[trigger] in_invocation(
                    wit_run(),
                    k2,
                    wit_run().invocations[k].names[key],
                ),
{
    let r = wit_run();
    lemma_wit_run();
    assert forall|k: int, key: ItemKey|
        0 <= k < r.invocations.len() && #[trigger] r.invocations[k].names.contains_key(
            key,
        ) implies is_pad(g, r.step_graph, r.invocations[k].names[key]) || exists|k2: int|
        k2 <= k && #[trigger] in_invocation(r, k2, r.invocations[k].names[key]) by {
        let s = r.invocations[k].names[key];
        assert(s == StepId(0) || (s == StepId(1) && k >= 1) || s == StepId(k as nat));
        lemma_wit_in_record(s.0 as int, s);
    }
}

/// **The records partition the step graph's steps in order and run back to back** (`run_wf`).
pub proof fn lemma_witness_run_wf(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        run_wf(wit_d(g1, p), wit_run()),
{
    lemma_witness_step_graph(g1, p);
    lemma_witness_partition(g1, p);
    lemma_witness_parents();
    lemma_witness_lone();
    lemma_lone_recorded(optimized_graph(wit_d(g1, p)), wit_run());
    lemma_witness_chain(g1, p);
    lemma_witness_names_steps(optimized_graph(wit_d(g1, p)));
    lemma_witness_names_below();
    lemma_we_optimized_graph(g1, p);
    lemma_witness_fences_forward();
    lemma_witness_records_replay(wit_d(g1, p));
}

// ---------------------------------------------------------------- Ownership: unordered ops share
// no stored byte
/// Event `j` has a part on the device of its first launch.
pub proof fn lemma_witness_has_part(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        op_launches(j).len() > 0,
        on_dev(j, op_launches(j)[0].device),
{
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    let (u, l) = (op_unit(j), op_local(j));
    let d = wit_d(g1, p);
    lemma_split_launches(g1, p, run_shape(), wit_codec());
    lemma_op_pos(j);
    lemma_witness_contract_of(g1, p, q, u);
    lemma_witness_unit_in(g1, p, j);
    lemma_witness_contract_events(g1, p, j);
    assert(0 <= (q as int) < d.plans.len() && 0 <= (u as int) < d.plans[q as int].units.len());
    assert(0 <= (l as int) < contract_of(d, q, u as int).events.len());
    let qi = q as int;
    assert(contract_of(d, qi as nat, u as int) == contract_of(d, q, u as int));
    assert(contract_of(d, qi as nat, u as int).events[l as int].launches.len() > 0);
    assert(op_launches(j) == contract_of(d, q, u as int).events[l as int].launches);
    lemma_witness_launch_listed(g1, p, j, 0);
}

/// What `devices_ok` says of one launch, for any deployment: its device is in the deployment's
/// list.
proof fn lemma_launch_listed(d: Deployment, q: int, u: int, l: int, x: int)
    requires
        devices_ok(d),
        0 <= q < d.plans.len(),
        0 <= u < d.plans[q].units.len(),
        0 <= l < contract_of(d, q as nat, u).events.len(),
        0 <= x < contract_of(d, q as nat, u).events[l].launches.len(),
    ensures
        contract_of(d, q as nat, u).events[l].launches[x].device.0 < d.devices.len(),
{
    reveal(devices_ok);
    let launch = contract_of(d, q as nat, u).events[l].launches[x];
}

/// Every launch of the run is on one of the deployment's four devices (`devices_ok`).
pub proof fn lemma_witness_launch_listed(g1: OperatorGraph, p: WeightCuts, j: nat, x: int)
    requires
        j < 64,
        0 <= x < op_launches(j).len(),
    ensures
        op_launches(j)[x].device.0 < 4,
{
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    let (u, l) = (op_unit(j), op_local(j));
    let d = wit_d(g1, p);
    lemma_split_launches(g1, p, run_shape(), wit_codec());
    lemma_op_pos(j);
    lemma_witness_contract_of(g1, p, q, u);
    lemma_witness_unit_in(g1, p, j);
    lemma_witness_contract_events(g1, p, j);
    lemma_split_devices_ok(g1, p, run_shape(), wit_codec());
    assert(d.devices.len() == 4);
    assert(op_launches(j) == contract_of(d, q, u as int).events[l as int].launches);
    lemma_launch_listed(d, q as int, u as int, l as int, x);
}

/// Event `j`'s unit is a unit of its record's plan.
pub proof fn lemma_witness_unit_in(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        (if j < 8 {
            0int
        } else {
            1int
        }) < wit_d(g1, p).plans.len(),
        op_unit(j) < wit_d(g1, p).plans[if j < 8 {
            0int
        } else {
            1int
        }].units.len(),
{
    let q: int = if j < 8 {
        0
    } else {
        1
    };
    let d = wit_d(g1, p);
    lemma_split_launches(g1, p, run_shape(), wit_codec());
    lemma_op_pos(j);
    lemma_load_plan(wit_codec());
    lemma_serve_units(wit_codec());
    assert(d.plans[q].units.len() == wit_n_units(op_record(j)));
}

/// The contract of event `j`'s unit has the event.
pub proof fn lemma_witness_contract_events(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        op_local(j) < wit_contract(
            if j < 8 {
                0
            } else {
                1
            },
            op_unit(j),
        ).events.len(),
{
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    lemma_witness_all_meet(g1, p);
    lemma_wit_run();
    lemma_op_pos(j);
    let k = op_record(j);
    assert(wit_run().invocations[k as int] == wit_invocation(k));
    lemma_witness_record(k, op_unit(j), op_local(j));
    lemma_witness_contract_of(g1, p, q, op_unit(j));
    assert(meets(
        contract_of(wit_d(g1, p), wit_run().invocations[k as int].plan, op_unit(j) as int),
        wit_sem(),
        wit_run().invocations[k as int].units[op_unit(j) as int],
    ));
}

/// **No op stores a byte that an op unordered with it consults**, whatever records the two are of:
/// they would share a slot that one of them writes, and the log orders such events
/// (`log_order::lemma_slot_hb`).
pub proof fn lemma_witness_ops_apart(g1: OperatorGraph, p: WeightCuts, i: nat, i2: nat)
    requires
        i < 64,
        i2 < 64,
        i != i2,
        !hb(wit_d(g1, p), run_fences(wit_run()), wit_run().trace, i as int, i2 as int),
        !hb(wit_d(g1, p), run_fences(wit_run()), wit_run().trace, i2 as int, i as int),
    ensures
        op_writes(wit_d(g1, p), wit_run(), i as int).disjoint(
            op_consults(wit_d(g1, p), wit_run(), i2 as int),
        ),
        contract_writes(wit_d(g1, p), wit_run(), i as int).disjoint(
            contract_consults(wit_d(g1, p), wit_run(), i2 as int),
        ),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_witness_op_event(i);
    lemma_witness_op_event(i2);
    lemma_op_event(g1, p, i);
    lemma_op_event(g1, p, i2);
    lemma_op_pos(i);
    lemma_op_pos(i2);
    assert(r.invocations[op_record(i) as int] == wit_invocation(op_record(i))
        && r.invocations[op_record(i2) as int] == wit_invocation(op_record(i2)));
    assert forall|a: Addr| #[trigger] op_writes(d, r, i as int).contains(a) implies !op_consults(
        d,
        r,
        i2 as int,
    ).contains(a) by {
        if op_consults(d, r, i2 as int).contains(a) {
            let b = lemma_stores_slot(i, a);
            let b2 = lemma_op_consults_slot(g1, p, i2, a);
            lemma_slot_hb(g1, p, i, i2, b, b2);
        }
    }
    assert forall|a: Addr| #[trigger]
        contract_writes(d, r, i as int).contains(a) implies !contract_consults(
        d,
        r,
        i2 as int,
    ).contains(a) by {
        if contract_consults(d, r, i2 as int).contains(a) {
            let b = lemma_writes_slot(g1, p, i, wit_mem(i), a);
            let b2 = lemma_contract_consults_slot(g1, p, i2, a);
            lemma_slot_hb(g1, p, i, i2, b, b2);
        }
    }
}

/// A byte that event `j` stores lies in the slot of a buffer that the table says it writes.
pub proof fn lemma_stores_slot(j: nat, a: Addr) -> (b: nat)
    requires
        j < 64,
        wit_stores(j).contains(a),
    ensures
        b < 87,
        writes_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        in_slot(a, rec_slot(op_record(j), b)),
{
    let b = choose|k: nat| writes_at(j, k) && #[trigger] in_buf(a, k);
    lemma_op_pos(j);
    lemma_written_slot(op_record(j), b);
    b
}

/// A byte that event `j` loads lies in the slot of a buffer that the table says it touches.
proof fn lemma_loads_slot(j: nat, a: Addr) -> (b: nat)
    requires
        j < 64,
        wit_loads(j).contains(a),
    ensures
        b < 87,
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        in_slot(a, rec_slot(op_record(j), b)),
{
    let k = choose|k: nat| reads_at(j, k) && #[trigger] in_buf(a, k);
    let b = named(k);
    lemma_op_pos(j);
    b
}

/// A byte that op `j` consults lies in the slot of a buffer that the table says it touches.
proof fn lemma_op_consults_slot(g1: OperatorGraph, p: WeightCuts, j: nat, a: Addr) -> (b: nat)
    requires
        j < 64,
        op_consults(wit_d(g1, p), wit_run(), j as int).contains(a),
    ensures
        b < 87,
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        in_slot(a, rec_slot(op_record(j), b)),
{
    lemma_wit_run();
    lemma_witness_op_event(j);
    lemma_op_event(g1, p, j);
    lemma_op_pos(j);
    assert(wit_run().invocations[op_record(j) as int] == wit_invocation(op_record(j)));
    let (e, args) = (op_event(j), run_args(op_record(j)));
    if wit_loads(j).contains(a) {
        lemma_loads_slot(j, a)
    } else if wit_stores(j).contains(a) {
        lemma_stores_slot(j, a)
    } else if asserts_footprint(wit_mem(j + 1), args, e.int_post).contains(a) {
        lemma_touches_slot(g1, p, j, wit_mem(j + 1), a)
    } else {
        lemma_touches_slot(g1, p, j, wit_mem(j), a)
    }
}

/// A byte that op `j`'s contract consults lies in the slot of a buffer that the table says it
/// touches.
proof fn lemma_contract_consults_slot(g1: OperatorGraph, p: WeightCuts, j: nat, a: Addr) -> (b: nat)
    requires
        j < 64,
        contract_consults(wit_d(g1, p), wit_run(), j as int).contains(a),
    ensures
        b < 87,
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        in_slot(a, rec_slot(op_record(j), b)),
{
    lemma_wit_run();
    lemma_witness_op_event(j);
    lemma_op_event(g1, p, j);
    lemma_op_pos(j);
    assert(wit_run().invocations[op_record(j) as int] == wit_invocation(op_record(j)));
    if asserts_footprint(wit_mem(j + 1), run_args(op_record(j)), op_event(j).int_post).contains(a) {
        lemma_touches_slot(g1, p, j, wit_mem(j + 1), a)
    } else {
        lemma_touches_slot(g1, p, j, wit_mem(j), a)
    }
}

/// **Ownership**: two unordered ops of different records share no byte that one of them stores.
pub proof fn lemma_witness_ownership(g1: OperatorGraph, p: WeightCuts)
    ensures
        unordered_invocations_disjoint(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] unordered(
            d,
            r,
            i,
            i2,
        ) implies op_writes(d, r, i).disjoint(op_consults(d, r, i2)) by {
        lemma_witness_ops_apart(g1, p, i as nat, i2 as nat);
    }
}

/// **No data race** (`contracts_apart`): what an op's contract lets it write misses what an
/// unordered op's contract consults, in one record or in two.
pub proof fn lemma_witness_apart(g1: OperatorGraph, p: WeightCuts)
    ensures
        contracts_apart(wit_d(g1, p), wit_run()),
{
    reveal(contracts_apart);
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] ops_unordered(
            d,
            r,
            i,
            i2,
        ) implies contract_writes(d, r, i).disjoint(contract_consults(d, r, i2)) by {
        lemma_witness_ops_apart(g1, p, i as nat, i2 as nat);
    }
}

// ---------------------------------------------------------------- Arguments and startup integer
// facts
/// Record `k`'s plan: the load plan for record 0, the serving plan for the others.
pub open spec fn plan_of(k: nat) -> nat {
    if k == 0 {
        0
    } else {
        1
    }
}

/// The frames' write disjointness on every record (`lemma_split_writes_apart`, from the arguments'
/// fit).
pub proof fn lemma_witness_writes_apart(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        k < 3,
    ensures
        writes_apart(wit_d(g1, p), plan_of(k), run_args(k)),
{
    lemma_run_frames(g1, p, k);
    lemma_split_writes_apart(g1, p, run_shape(), wit_codec(), plan_of(k), run_args(k));
}

/// **Every record's arguments fit its plan's frame, and each unit has its contract's events**
/// (`invocations_args_ok`).
pub proof fn lemma_witness_steps_args(g1: OperatorGraph, p: WeightCuts)
    requires
        wit_all_meet(g1, p),
    ensures
        invocations_args_ok(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        assert(k == 0 || k == 1 || k == 2);
        assert(r.invocations[k] == wit_invocation(k as nat));
        lemma_run_frames(g1, p, k as nat);
        lemma_witness_writes_apart(g1, p, k as nat);
    }
    lemma_run_addresses(g1, p);
    lemma_run_buffers_given(g1, p);
}

/// The load plan's entry facts are all `Stores` (the weights), so no startup integer fact is owed.
pub proof fn lemma_witness_startup_ints(g1: OperatorGraph, p: WeightCuts)
    ensures
        startup_ints_ok(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_we_rec(g1, p, 0);
    lemma_we_entries();
    assert forall|x: int| 0 <= x < entry_of(d, r, 0).len() implies (#[trigger] entry_of(
        d,
        r,
        0,
    )[x]) is Stores by {
        assert(x == 0 || x == 1);
    }
}

// ---------------------------------------------------------------- The records' names
/// The world `invocations_names_ok` reads: the optimized graph, the run's step graph and leaves.
pub open spec fn names_world(g1: OperatorGraph, p: WeightCuts) -> EvaluationContext {
    EvaluationContext {
        operator_graph: optimized_graph(wit_d(g1, p)),
        step_graph: wit_run().step_graph,
        policy: arbitrary(),
        codecs: wit_codecs(),
        ingress: wit_run().ingress,
        weights: wit_run().weights,
    }
}

/// Record `k` fits its plan: all its units, with its arguments, which fit the frame.
pub proof fn lemma_witness_fits(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        k < 3,
    ensures
        record_fits(wit_d(g1, p), wit_invocation(k)),
{
    lemma_witness_shape(g1, p, k);
    lemma_run_frames(g1, p, k);
}

/// **Every record's names are valid** (`invocations_names_ok`), by `startup_bind`'s record lemmas
/// on the run's one-item names.
pub proof fn lemma_witness_names(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
    ensures
        invocations_names_ok(wit_codecs(), wit_d(g1, p), wit_run()),
{
    let (d, r, w) = (wit_d(g1, p), wit_run(), names_world(g1, p));
    let z = run_shape();
    lemma_wit_run();
    lemma_run_step_graph();
    lemma_we_optimized_graph(g1, p);
    assert(shape_ok(z));
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_names_ok(
        EvaluationContext {
            operator_graph: optimized_graph(d),
            step_graph: r.step_graph,
            policy: arbitrary(),
            codecs: wit_codecs(),
            ingress: r.ingress,
            weights: r.weights,
        },
        d,
        #[trigger] r.invocations[k],
    ) by {
        assert(k == 0 || k == 1 || k == 2);
        let st = wit_invocation(k as nat);
        assert(r.invocations[k] == st);
        lemma_witness_fits(g1, p, k as nat);
        assert(st.steps == seq![StepId(k as nat)]);
        assert(st.steps[0] == StepId(k as nat));
        assert(keys_in_record(st)) by {
            if k > 0 {
                assert forall|i: int| #[trigger]
                    st.names.contains_key(
                        ItemKey { group: -2, index: i },
                    ) implies st.steps.contains(st.names[ItemKey { group: -2, index: i }]) by {
                    assert(i == 0);
                }
            }
        }
        assert(steps_staged(w, st)) by {
            assert forall|s: StepId| #[trigger]
                st.steps.contains(s) && s.0 < w.step_graph.steps.len()
                    && w.step_graph.steps[s.0 as int].stage == split_stage() implies match parent(
                w.step_graph,
                s,
                load_edge(),
            ) {
                Some(q) => w.step_graph.steps[q.0 as int].stage == load_stage(),
                None => true,
            } by {
                let i = choose|i: int| 0 <= i < st.steps.len() && st.steps[i] == s;
                assert(i == 0);
            }
        }
        if k == 0 {
            lemma_one_item_load_names(w, st.names, z);
            lemma_load_record_names(w, g1, p, z, wit_codec(), st);
        } else {
            lemma_run_ints(k as nat);
            assert(parent(w.step_graph, StepId(k as nat), load_edge()) == Some(StepId(0)));
            lemma_one_item_serve_names(w, st.names, z);
            lemma_serve_record_names(w, g1, p, z, wit_codec(), st);
        }
    }
}

// ---------------------------------------------------------------- The device trace
/// The submission half of `device_trace_ok`: every op ran what its log entry handed over, the
/// devices honoured the logs' order, the tokens are true, and the submitter's rules. Each reads the
/// logs (`submissions`).
pub open spec fn submissions_ok(d: Deployment, r: Run) -> bool {
    &&& device_ran_logged_calls(d, r)
    &&& staged_ops_ok(d, r)
    &&& device_respects_waits(d, r)
    &&& completion_reports_truthful(d, r)
    &&& submission_prefix_rules(d, r)
}

/// No op of the run is unfinished, so its unfinished devices are its parts.
proof fn lemma_witness_unfinished_parts(g1: OperatorGraph, p: WeightCuts)
    ensures
        forall|i: int|
            0 <= i < wit_run().trace.ops.len() ==> (
            #[trigger] wit_run().trace.ops[i]).unfinished.subset_of(
                parts(wit_d(g1, p), wit_run(), op_ref(wit_run().trace.ops[i])),
            ),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).unfinished.subset_of(parts(d, r, op_ref(r.trace.ops[i]))) by {
        assert(r.trace.ops[i] == wit_op(i as nat));
    }
}

/// **The device trace is well formed** (`device_trace_ok`), given its submission half.
pub proof fn lemma_witness_device_trace(g1: OperatorGraph, p: WeightCuts)
    requires
        wit_all_meet(g1, p),
        submissions_ok(wit_d(g1, p), wit_run()),
    ensures
        device_trace_ok(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_witness_device_trace_wf();
    lemma_witness_trace_matches();
    assert(back_to_back(d, r)) by {
        reveal(back_to_back);
    }
    assert(unfinished_in_parts(d, r)) by {
        reveal(unfinished_in_parts);
        lemma_witness_unfinished_parts(g1, p);
    }
    lemma_witness_apart(g1, p);
    assert(device_trace_wf_ok(d, r));
    lemma_sub_host_back_to_back(g1, p);
    assert(device_ran_logged_calls(d, r));
    assert(device_respects_waits(d, r));
    assert(completion_reports_truthful(d, r));
    assert(submission_prefix_rules(d, r));
    lemma_sub_complete(g1, p);
    lemma_wit_run();
    assert(r.invocations.len() - 1 == 2);
    assert(device_trace_submits_ok(d, r));
}

// ---------------------------------------------------------------- reachable
/// The premise of `lemma_witness_reachable`: the submission half of the device trace, which reads
/// the per-device logs.
pub open spec fn wit_pending(g1: OperatorGraph, p: WeightCuts) -> bool {
    submissions_ok(wit_d(g1, p), wit_run())
}

/// Every emission is backed.
pub proof fn lemma_witness_emissions(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
    ensures
        forall|e: int|
            0 <= e < wit_run().emitted.len() ==> emission_backed(
                wit_codecs(),
                wit_d(g1, p),
                wit_run(),
                #[trigger] wit_run().emitted[e],
            ),
{
    hide(emission_backed);
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_witness_emission(g1, p, 1);
    lemma_witness_emission(g1, p, 2);
    assert forall|e: int| 0 <= e < r.emitted.len() implies emission_backed(
        wit_codecs(),
        d,
        r,
        #[trigger] r.emitted[e],
    ) by {
        assert(e == 0 || e == 1);
    }
}

/// The entry facts' sources, the startup integer facts and the emissions.
pub proof fn lemma_witness_runtime_entry_facts(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
    ensures
        forall|k: int, x: int|
            0 <= k < wit_run().invocations.len() && 0 <= x < entry_of(
                wit_d(g1, p),
                wit_run(),
                k,
            ).len() ==> #[trigger] entry_sourced(wit_d(g1, p), wit_run(), k, x),
        startup_ints_ok(wit_d(g1, p), wit_run()),
        forall|e: int|
            0 <= e < wit_run().emitted.len() ==> emission_backed(
                wit_codecs(),
                wit_d(g1, p),
                wit_run(),
                #[trigger] wit_run().emitted[e],
            ),
{
    lemma_witness_entry_sourced(g1, p);
    lemma_witness_startup_ints(g1, p);
    lemma_witness_emissions(g1, p);
}

/// Ownership, the records' arguments and their names.
pub proof fn lemma_witness_runtime_ownership(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
        wit_all_meet(g1, p),
    ensures
        unordered_invocations_disjoint(wit_d(g1, p), wit_run()),
        invocations_args_ok(wit_d(g1, p), wit_run()),
        invocations_names_ok(wit_codecs(), wit_d(g1, p), wit_run()),
{
    lemma_witness_ownership(g1, p);
    lemma_witness_steps_args(g1, p);
    lemma_witness_names(g1, p);
}

/// **The runtime protocol holds on the run** (`runtime_ok`): the two halves joined.
pub proof fn lemma_witness_runtime_ok(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
        wit_all_meet(g1, p),
    ensures
        runtime_ok(wit_codecs(), wit_d(g1, p), wit_run()),
{
    lemma_witness_runtime_entry_facts(g1, p);
    lemma_witness_runtime_ownership(g1, p);
}

/// **The run is reachable** on the two-GPU deployment, given the optimized graph's lengths at the
/// run's shape and `wit_pending`.
pub proof fn lemma_witness_reachable(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
        wit_pending(g1, p),
    ensures
        reachable(wit_sem(), wit_d(g1, p), wit_run()),
{
    let d = wit_d(g1, p);
    lemma_witness_all_meet(g1, p);
    lemma_witness_device(g1, p);
    lemma_witness_ingress(g1, p);
    lemma_witness_run_wf(g1, p);
    lemma_witness_runtime_ok(g1, p);
    lemma_witness_device_trace(g1, p);
    assert(wit_sem().codecs == wit_codecs());
    reveal(reachable);
}

} // verus!

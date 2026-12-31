//! The trusted statements about logs and host work hold together on the miniature's run
//! (`lemma_b1_joint`), all of one run `b1_run_with(clean)`:
//! - every op of the trace is named by a log entry (`device_trace_logged`): op `i` is entry
//!   `5 i + 4` of each device it runs on;
//! - the host rows' work is as assumption `run-host-truthful` says (`host_thread_logged`,
//!   `host_memory_truthful`), with `b1_ran` as the map of each host entry to its work: the run's
//!   only host ops are the host reads of steps 2 and 3, each a read of the host token buffer. The
//!   second asks seven facts, and this run meets them: the submission rules, right arguments
//!   (`invocations_args_ok`), each host entry its own row's event, no data race, host work that
//!   keeps to its event's views (`host_works_in_views`), and of the plans the seal and one use a
//!   host buffer (`host_buffers_have_one_use`);
//! - every part an op waits on through the device ran before it (`device_waits_ran`);
//! - no op staged anything, so the staged clause for an op still running holds
//!   (`staged_partial_ok`);
//! - and the record meets every device row (`device_trace_ok`).
//!
//! The host reads' ranges are the ones `lemma_b1_joint` returns: on device 3, the host token's two
//! bytes in each step's stripe (`lemma_b1_host_read_ranges`, through `DevRange::lemma_dev_range`).
//! Every other host entry is a `Saw`.
//!
//! What this does not try: the run has no host unit and no staged upload, so `names_honest`,
//! `source_unwritten` and the staged clause hold with nothing to check, and a fill, its upload, the
//! staging slot between them and an inbox block as a unit's source are not exercised. It shows that
//! `device_trace_logged`, the host read clauses of `host_memory_truthful`, `device_waits_ran` and
//! `device_trace_ok` can hold together on one run; it is not a check of the fill and upload
//! premises.
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    holds_at, host_entries_own, host_memory_truthful, host_thread_logged, host_work_did,
    host_works_in_views, kept_slots_truthful, names_honest, sources_apart, work_in_views,
};
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::source_unwritten;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use crate::chains::*;
use crate::conflicts::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::host_past::lemma_host_row_from_device_trace;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::on_past::did_in_device_trace;
use crate::layout::*;
use crate::log::*;
use crate::log_calls::*;
use crate::log_rows::*;
use crate::log_rules::*;
use crate::ownership::*;
use crate::plans::*;
use crate::run::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The host rows' work
/// The host read of step `k` reads `src`: the host token's two bytes in step `k`'s stripe of the
/// host token buffer, on the reading host thread.
pub open spec fn b1_src_at(src: DevRange, k: nat) -> bool {
    &&& src.device() == b1_host_dev()
    &&& src.base() as int == b1_base(b1_b_next_host(), k).offset
    &&& src.len() == 2
}

/// `srcs[k]` is what the host read of step `k` reads, for steps 0 to 3.
#[verifier::opaque]
pub open spec fn b1_host_srcs(srcs: Seq<DevRange>) -> bool {
    &&& srcs.len() == 4
    &&& b1_src_at(srcs[0], 0)
    &&& b1_src_at(srcs[1], 1)
    &&& b1_src_at(srcs[2], 2)
    &&& b1_src_at(srcs[3], 3)
}

/// The host reads' ranges, from `DevRange::lemma_dev_range`: device 3, step `k`'s stripe of the
/// host token buffer, two bytes.
pub proof fn lemma_b1_host_read_ranges() -> (srcs: Seq<DevRange>)
    ensures
        b1_host_srcs(srcs),
{
    let s0 = DevRange::lemma_dev_range(3, 462848, 2);
    let s1 = DevRange::lemma_dev_range(3, 463104, 2);
    let s2 = DevRange::lemma_dev_range(3, 463360, 2);
    let s3 = DevRange::lemma_dev_range(3, 463616, 2);
    let srcs = seq![s0, s1, s2, s3];
    reveal(b1_host_srcs);
    assert(b1_src_at(srcs[0], 0));
    assert(b1_src_at(srcs[1], 1));
    assert(b1_src_at(srcs[2], 2));
    assert(b1_src_at(srcs[3], 3));
    srcs
}

/// The bytes memory `m` holds at range `src`.
// verus-lint: allow(bytes): the bytes a host read returned, as `HostWorkEntry::Read` holds them
pub open spec fn b1_bytes_at(m: Mem, src: DevRange) -> Seq<u8> {
    Seq::new(src.len(), |t: int| m.bytes[Addr { device: src.device(), offset: src.base() + t }])
}

/// What each host entry's work was, as `Sides` keeps it: entry `5 i + 4` of host row `h`'s log,
/// when trace op `i` runs on `h`, is the host read of op `i`'s step, which returned what memory
/// held there before op `i`; every other entry is a `Saw` (the log has one there too).
pub open spec fn b1_ran(clean: bool, srcs: Seq<DevRange>) -> IMap<(DeviceId, int), HostWorkEntry> {
    IMap::new(
        |k: (DeviceId, int)| true,
        |k: (DeviceId, int)|
            if k.1 % 5 == 4 && b1_on((k.1 / 5) as nat, k.0) {
                HostWorkEntry::Read {
                    src: srcs[b1_ref((k.1 / 5) as nat).step as int]@,
                    bytes: b1_bytes_at(
                        b1_mem_at(clean, (k.1 / 5) as nat),
                        srcs[b1_ref((k.1 / 5) as nat).step as int],
                    ),
                }
            } else {
                HostWorkEntry::Saw
            },
    )
}

/// `lemma_b1_launch_rows` for contracts 0 to 5.
proof fn lemma_b1_launch_rows_contracts_0_to_5(n: nat, j: int, l: int)
    requires
        n <= 5,
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
        0 <= l < b1_contract_of(n).events[j].launches.len(),
    ensures
        b1_contract_of(n).events[j].launches[l].device.0 < 4,
        is_host(b1_devices(), b1_contract_of(n).events[j].launches[l].device) ==> n == 16,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(b1_host_read_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_k_table);
    reveal(b1_k_norm);
    reveal(b1_k_kv);
    reveal(b1_k_q);
    reveal(b1_k_copy_q);
}

/// `lemma_b1_launch_rows` for contracts 6 to 10.
proof fn lemma_b1_launch_rows_contracts_6_to_10(n: nat, j: int, l: int)
    requires
        6 <= n <= 10,
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
        0 <= l < b1_contract_of(n).events[j].launches.len(),
    ensures
        b1_contract_of(n).events[j].launches[l].device.0 < 4,
        is_host(b1_devices(), b1_contract_of(n).events[j].launches[l].device) ==> n == 16,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(b1_host_read_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_k_attn);
    reveal(b1_k_fused);
    reveal(b1_k_copy_act);
    reveal(b1_k_mlp_part);
}

/// `lemma_b1_launch_rows` for contracts 11 to 13.
proof fn lemma_b1_launch_rows_contracts_11_to_13(n: nat, j: int, l: int)
    requires
        11 <= n <= 13,
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
        0 <= l < b1_contract_of(n).events[j].launches.len(),
    ensures
        b1_contract_of(n).events[j].launches[l].device.0 < 4,
        is_host(b1_devices(), b1_contract_of(n).events[j].launches[l].device) ==> n == 16,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(b1_host_read_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_k_allreduce);
    reveal(b1_k_logits);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
    reveal(b1_k_host_read);
}

/// `lemma_b1_launch_rows` for contracts 14 to 16.
proof fn lemma_b1_launch_rows_contracts_14_to_16(n: nat, j: int, l: int)
    requires
        14 <= n,
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
        0 <= l < b1_contract_of(n).events[j].launches.len(),
    ensures
        b1_contract_of(n).events[j].launches[l].device.0 < 4,
        is_host(b1_devices(), b1_contract_of(n).events[j].launches[l].device) ==> n == 16,
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(b1_host_read_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_k_allreduce);
    reveal(b1_k_logits);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
    reveal(b1_k_host_read);
}

/// Every launch of the miniature's contracts is on one of its four devices, and only the host read
/// (contract 16) launches on a host row.
pub proof fn lemma_b1_launch_rows(n: nat, j: int, l: int)
    requires
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
        0 <= l < b1_contract_of(n).events[j].launches.len(),
    ensures
        b1_contract_of(n).events[j].launches[l].device.0 < 4,
        is_host(b1_devices(), b1_contract_of(n).events[j].launches[l].device) ==> n == 16,
{
    if n <= 5 {
        lemma_b1_launch_rows_contracts_0_to_5(n, j, l);
    } else if n <= 10 {
        lemma_b1_launch_rows_contracts_6_to_10(n, j, l);
    } else if n <= 13 {
        lemma_b1_launch_rows_contracts_11_to_13(n, j, l);
    } else {
        lemma_b1_launch_rows_contracts_14_to_16(n, j, l);
    }
}

/// Trace op `i`'s launches are on the miniature's devices; one on a host row makes it a host read
/// of step 2 or 3, reading the host token buffer and writing nothing.
proof fn lemma_b1_op_rows(i: nat, l: int)
    requires
        i < b1_n_device_trace(),
        0 <= l < b1_ev_of(i).launches.len(),
    ensures
        b1_ev_of(i).launches[l].device.0 < 4,
        is_host(b1_devices(), b1_ev_of(i).launches[l].device) ==> 2 <= b1_ref(i).step < 4
            && b1_ev_of(i).reads == seq![b1_v_next_host()] && b1_ev_of(i).writes == Seq::<
            coral_spec::execution::memory::View,
        >::empty() && b1_ev_of(i).launches == seq![b1_host_read_launch()],
{
    lemma_b1_sidx_inv(i);
    let e = b1_ref(i);
    lemma_b1_ev_at_index(e.step, b1_st(i));
    lemma_b1_events_len(e.step, e.unit);
    lemma_b1_unit_contract(e.step, e.unit);
    let c = if e.step == 0 {
        0
    } else if e.step == 1 {
        b1_prefill_contract(e.unit).0
    } else {
        b1_decode_contract(e.unit).0
    };
    lemma_b1_launch_rows(c, e.local as int, l);
    if is_host(b1_devices(), b1_ev_of(i).launches[l].device) {
        assert(c == 16);
        reveal(b1_contract_of);
        lemma_b1_k_host_read();
    }
}

/// `5 i + 4` is entry `4` of block `i`.
proof fn lemma_b1_entry_of(i: int)
    requires
        0 <= i,
    ensures
        (5 * i + 4) / 5 == i,
        (5 * i + 4) % 5 == 4,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(5 * i + 4, 5);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(5 * i + 4, 5);
}

/// A device trace op `i` runs on logs it at entry `5 i + 4`.
proof fn lemma_b1_op_logged(clean: bool, i: nat, x: DeviceId)
    requires
        i < b1_n_device_trace(),
        x.0 < 4,
        b1_on(i, x),
    ensures
        logged(b1_logs(clean), x, 5 * i as int + 4, b1_ref(i)),
{
    lemma_b1_entry_of(i as int);
    lemma_b1_logged(clean, x, 5 * i as int + 4, b1_ref(i));
}

/// The device of trace op `i`'s first launch.
pub open spec fn b1_dev_of(i: nat) -> DeviceId {
    b1_ev_of(i).launches[0].device
}

/// Op `i` of the trace is entry `5 i + 4` of the device of its first launch (no existential, so the
/// fact can be used at any op the goal names).
proof fn lemma_b1_ops_logged(clean: bool)
    ensures
        forall|i: int|
            0 <= i < b1_run_with(clean).trace.ops.len() ==> logged(
                b1_run_with(clean).logs,
                b1_dev_of(i as nat),
                5 * i + 4,
                #[trigger] op_ref(b1_run_with(clean).trace.ops[i]),
            ),
{
    let r = b1_run_with(clean);
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies logged(
        r.logs,
        b1_dev_of(i as nat),
        5 * i + 4,
        #[trigger] op_ref(r.trace.ops[i]),
    ) by {
        lemma_b1_op_event(clean, i as nat);
        lemma_b1_op_calls(i as nat);
        lemma_b1_op_rows(i as nat, 0);
        let x = b1_dev_of(i as nat);
        assert(b1_ev_of(i as nat).launches[0].device == x);
        assert(b1_on(i as nat, x));
        lemma_b1_op_logged(clean, i as nat, x);
    }
}

/// **Every op of the trace is named by a log entry** (`device_trace_logged`): op `i` is entry
/// `5 i + 4` of the device of its first launch, its plan is its record's, and no two ops name one
/// occurrence.
pub proof fn lemma_b1_device_trace_logged(clean: bool)
    ensures
        device_trace_logged(b1_deployment(), b1_run_with(clean)),
{
    reveal(device_trace_logged);
    let r = b1_run_with(clean);
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    lemma_b1_ops_logged(clean);
    reveal(op_logged);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_logged(r, i) by {
        assert(logged(r.logs, b1_dev_of(i as nat), 5 * i + 4, op_ref(r.trace.ops[i])));
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step
            < r.invocations.len() implies r.trace.ops[i].plan
        == r.invocations[r.trace.ops[i].step as int].plan by {
        lemma_b1_op_event(clean, i as nat);
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        lemma_b1_op_event(clean, i as nat);
        lemma_b1_op_event(clean, i2 as nat);
        lemma_b1_ref_inj(i as nat, i2 as nat);
    }
}

/// An earlier entry of a host log whose later entry's op is in the trace ran before it, finished
/// (`host_waits_ran`): the host is serial, entry `5 i + 4` running op `i`.
pub proof fn lemma_b1_host_waits_ran(clean: bool)
    ensures
        host_waits_ran(b1_deployment(), b1_run_with(clean)),
{
    reveal(host_waits_ran);
    let d = b1_deployment();
    let r = b1_run_with(clean);
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    assert forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
        is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            e,
        ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(h) by {
        lemma_b1_entries_order(clean, h, n, n2, e, op_ref(r.trace.ops[i2]));
        lemma_b1_op_entry(clean, h, n, e);
        lemma_b1_op_entry(clean, h, n2, op_ref(r.trace.ops[i2]));
        lemma_b1_idx(clean, i2, (n2 / 5) as nat);
        let i = n / 5;
        lemma_b1_op_event(clean, i as nat);
        assert(op_ref(r.trace.ops[i]) == e);
    }
}

/// The host read of step `k` loads exactly the host token's two bytes in step `k`'s stripe.
proof fn lemma_b1_next_host_fp(m: Mem, k: nat)
    ensures
        views_footprint(m, b1_args(k), seq![b1_v_next_host()]) == byte_range(
            b1_base(b1_b_next_host(), k),
            2,
        ),
{
    reveal(b1_args);
    reveal(b1_v_vec);
    let args = b1_args(k);
    let v = b1_v_next_host();
    let nh = b1_b_next_host();
    let a = b1_base(nh, k);
    assert(args.base.contains_key(nh) && args.base[nh] == a);
    assert forall|x: Addr| views_footprint(m, args, seq![v]).contains(x) implies byte_range(
        a,
        2,
    ).contains(x) by {
        let w = choose|w: int|
            0 <= w < 1 && #[trigger] view_footprint(m, args, seq![v][w]).contains(x);
        assert(view_footprint(m, args, v).contains(x));
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                args,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
                m,
                args,
                pt,
                v.cells,
            ).contains(x)));
        lemma_b1_vec_box(m, args, nh, 1, pt);
        lemma_b1_vec_at(m, args, nh, pt);
        assert(!cells_reads(args, pt, v.cells).contains(x));
        assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
    }
    assert forall|x: Addr| byte_range(a, 2).contains(x) implies views_footprint(
        m,
        args,
        seq![v],
    ).contains(x) by {
        let pt = seq![0int, 0int, 0int];
        lemma_b1_vec_point(m, args, nh, 1, pt);
        lemma_b1_vec_at(m, args, nh, pt);
        assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
        assert(cells_bytes(m, args, pt, v.cells).contains(x));
        assert(in_box(args, pt, v.rank, v.bounds));
        assert(view_footprint(m, args, v).contains(x));
        assert(view_footprint(m, args, seq![v][0]).contains(x));
    }
    assert(views_footprint(m, args, seq![v]) =~= byte_range(a, 2));
}

/// The host op of trace position `i`: it is the op of entry `n`, a host read of step 2 or 3, whose
/// loads are the host token buffer's footprint, which stores nothing, and starts in memory
/// `b1_mem_at(clean, i)`.
proof fn lemma_b1_host_op(clean: bool, h: DeviceId, n: int, i: int)
    requires
        is_host(b1_devices(), h),
        0 <= i < b1_n_device_trace(),
        logged(b1_logs(clean), h, n, op_ref(b1_run_with(clean).trace.ops[i])),
    ensures
        i == n / 5,
        2 <= b1_ref(i as nat).step < 4,
        b1_run_with(clean).trace.ops[i].event.loads == views_footprint(
            b1_mem_at(clean, i as nat),
            b1_args(b1_ref(i as nat).step),
            seq![b1_v_next_host()],
        ),
        b1_run_with(clean).trace.ops[i].event.stores == ISet::<Addr>::empty(),
        b1_run_with(clean).trace.ops[i].event.m0 == b1_mem_at(clean, i as nat),
        finished(b1_run_with(clean).trace.ops[i]),
{
    reveal(b1_run_trace_op);
    let r = b1_run_with(clean);
    lemma_b1_op_event(clean, i as nat);
    lemma_b1_rw_op(clean, i as nat);
    lemma_b1_op_entry(clean, h, n, op_ref(r.trace.ops[i]));
    lemma_b1_idx(clean, i, (n / 5) as nat);
    let ev = b1_ev_of(i as nat);
    let l = choose|l: int| 0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == h;
    lemma_b1_op_rows(i as nat, l);
    assert(r.trace.ops[i].event.stores =~= ISet::<Addr>::empty());
}

/// An op that stores nothing leaves memory as it was (`device_trace_wf`).
proof fn lemma_b1_no_store_same(clean: bool, i: int)
    requires
        0 <= i < b1_n_device_trace(),
        b1_run_with(clean).trace.ops[i].event.stores == ISet::<Addr>::empty(),
    ensures
        b1_run_with(clean).trace.ops[i].event.m1 == b1_run_with(clean).trace.ops[i].event.m0,
{
    let o = b1_run_with(clean).trace.ops[i];
    lemma_b1_run_with(clean);
    lemma_b1_rw_device_trace_wf(clean);
    assert(same_outside(o.event.m0, o.event.m1, o.event.stores));
    assert forall|x: Addr| #[trigger]
        o.event.m1.bytes.contains_key(x) == o.event.m0.bytes.contains_key(x) by {
        assert(o.event.stores.complement().contains(x));
    }
    assert(o.event.m1.bytes =~= o.event.m0.bytes) by {
        assert forall|x: Addr| o.event.m1.bytes.contains_key(x) implies o.event.m1.bytes[x]
            == o.event.m0.bytes[x] by {
            assert(o.event.stores.complement().contains(x));
        }
    }
}

/// The memory before every trace position holds every byte, so `src` holds what it holds.
proof fn lemma_b1_holds(clean: bool, i: nat, src: DevRange)
    ensures
        holds_at(b1_mem_at(clean, i), src@, b1_bytes_at(b1_mem_at(clean, i), src)),
{
    let m0 = b1_mem_at(clean, i);
    assert forall|x: Addr| #[trigger] m0.bytes.contains_key(x) by {
        lemma_b1_img(clean, i >= 17, i >= 34, x);
    }
    reveal(holds_at);
    assert forall|t: int| 0 <= t < src.len() implies m0.bytes.contains_key(
        Addr { device: src.device(), offset: src.base() + t },
    ) && #[trigger] m0.bytes[Addr { device: src.device(), offset: src.base() + t }] == b1_bytes_at(
        m0,
        src,
    )[t] by {
        lemma_b1_img(
            clean,
            i >= 17,
            i >= 34,
            Addr { device: src.device(), offset: src.base() + t },
        );
    }
}

/// A host op of the trace did what assumption `run-host-truthful` says of its entry's work
/// (`host_work_did`): it is the host read of its step, loading exactly that step's two token bytes,
/// storing nothing and leaving memory as it was.
proof fn lemma_b1_host_work(
    clean: bool,
    srcs: Seq<DevRange>,
    h: DeviceId,
    n: int,
    i: int,
    named: bool,
)
    requires
        b1_host_srcs(srcs),
        is_host(b1_devices(), h),
        0 <= i < b1_n_device_trace(),
        logged(b1_logs(clean), h, n, op_ref(b1_run_with(clean).trace.ops[i])),
    ensures
        host_work_did(b1_ran(clean, srcs)[(h, n)], b1_run_with(clean).trace.ops[i], named),
{
    reveal(host_work_did);
    reveal(b1_host_srcs);
    let o = b1_run_with(clean).trace.ops[i];
    lemma_b1_host_op(clean, h, n, i);
    lemma_b1_op_entry(clean, h, n, op_ref(o));
    lemma_b1_no_store_same(clean, i);
    let k = b1_ref(i as nat).step;
    let src = srcs[k as int];
    let m0 = b1_mem_at(clean, i as nat);
    lemma_b1_holds(clean, i as nat, src);
    lemma_b1_next_host_fp(m0, k);
    if k == 2 {
        assert(b1_src_at(srcs[2], 2));
    } else {
        assert(b1_src_at(srcs[3], 3));
    }
    assert(src.addr() == b1_base(b1_b_next_host(), k));
    assert(o.event.loads == src.addrs());
}

/// The host read's one launch is on the reading host thread, device 3.
proof fn lemma_b1_host_read_dev()
    ensures
        b1_host_read_launch().device == b1_host_dev(),
{
    reveal(b1_host_read_launch);
}

/// **Each host entry names an event of the run whose only part is that host row**
/// (`host_entries_own`): the host reads launch on device 3 alone.
pub proof fn lemma_b1_host_entries_own(clean: bool)
    ensures
        host_entries_own(b1_deployment(), b1_run_with(clean)),
{
    reveal(host_entries_own);
    let d = b1_deployment();
    let r = b1_run_with(clean);
    lemma_b1_run_submission_fields(clean);
    lemma_b1_deployment();
    assert forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) implies is_event(d, r, e)
        && forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) <==> y == h by {
        lemma_b1_op_entry(clean, h, n, e);
        let i = (n / 5) as nat;
        lemma_b1_op_event(clean, i);
        let ev = b1_ev_of(i);
        let l = choose|l: int|
            0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == h;
        lemma_b1_op_rows(i, l);
        lemma_b1_host_read_dev();
        assert(ev.launches == seq![b1_host_read_launch()]);
        assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) <==> y == h by {
            if parts(d, r, e).contains(y) {
                let l2 = choose|l2: int|
                    0 <= l2 < ev.launches.len() && (#[trigger] ev.launches[l2]).device == y;
            }
            if y == h {
                assert(ev.launches[l].device == y);
            }
        }
    }
}

/// The part of trace op `i` on host row `h` is entry `5 i + 4` of its log, which `b1_ran` names.
proof fn lemma_b1_host_part_in_ran(clean: bool, srcs: Seq<DevRange>, h: DeviceId, i: int)
    requires
        is_host(b1_deployment().devices, h),
        0 <= i < b1_n_device_trace(),
        parts(
            b1_deployment(),
            b1_run_with(clean),
            op_ref(b1_run_with(clean).trace.ops[i]),
        ).contains(h),
    ensures
        logged(b1_logs(clean), h, 5 * i + 4, op_ref(b1_run_with(clean).trace.ops[i])),
        b1_ran(clean, srcs).contains_key((h, 5 * i + 4)),
{
    lemma_b1_deployment();
    lemma_b1_op_event(clean, i as nat);
    assert(b1_on(i as nat, h));
    lemma_b1_op_logged(clean, i as nat, h);
}

/// Two trace ops have two names.
proof fn lemma_b1_op_names_differ(clean: bool, i: int, i2: int)
    requires
        0 <= i < i2 < b1_n_device_trace(),
    ensures
        op_ref(b1_run_with(clean).trace.ops[i]) != op_ref(b1_run_with(clean).trace.ops[i2]),
{
    lemma_b1_op_event(clean, i2 as nat);
    if op_ref(b1_run_with(clean).trace.ops[i]) == op_ref(b1_run_with(clean).trace.ops[i2]) {
        lemma_b1_idx(clean, i, i2 as nat);
    }
}

/// **The host rows' order and logs are as assumption `run-host-truthful` says**
/// (`host_thread_logged`), with `b1_ran` as the map of each host entry to its work.
pub proof fn lemma_b1_host_thread_logged(clean: bool, srcs: Seq<DevRange>)
    requires
        b1_host_srcs(srcs),
    ensures
        host_thread_logged(b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs)),
{
    let d = b1_deployment();
    let r = b1_run_with(clean);
    let ran = b1_ran(clean, srcs);
    lemma_b1_run_submission_fields(clean);
    lemma_b1_op_event(clean, 0);
    lemma_b1_host_order_ok(clean);
    lemma_b1_host_waits_ran(clean);
    assert forall|h: DeviceId, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(h) implies exists|n: int| #[trigger]
        logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n)) by {
        lemma_b1_host_part_in_ran(clean, srcs, h, i);
    }
    assert forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() && host_named(d, r, i) implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        lemma_b1_op_names_differ(clean, i, i2);
    }
    reveal(host_thread_logged);
}

/// The run's trace keeps happens-before.
proof fn lemma_b1_run_linearizes(clean: bool)
    ensures
        device_trace_linearizes_hb(b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_device_trace_ok(clean);
    lemma_b1_rw_ops_ok(clean);
    lemma_b1_rw_invocations_args_ok(clean);
    crate::seal_t1::lemma_b1_seal_physical();
    lemma_device_trace_linearizes_hb(b1_deployment(), b1_run_with(clean));
}

/// **The host rows' work did to memory what assumption `run-host-truthful` says**
/// (`host_memory_truthful`), with `b1_ran` as the map of each host entry to its work.
pub proof fn lemma_b1_host_memory_truthful(clean: bool, srcs: Seq<DevRange>)
    requires
        b1_host_srcs(srcs),
    ensures
        host_memory_truthful(b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs)),
{
    let (d, r, ran) = (b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_op_event(clean, 0);
    lemma_b1_deployment();
    lemma_b1_rw_device_trace_wf(clean);
    lemma_b1_host_back_to_back(clean);
    lemma_b1_run_linearizes(clean);
    crate::device::lemma_b1_w_in_events(clean);
    assert forall|h: DeviceId, e: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            e,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, e)) implies did_in_device_trace(r, ran, (h, e), i) by {
        lemma_b1_host_work(
            clean,
            srcs,
            h,
            e,
            i,
            names_honest(ran) && source_unwritten(r, ran[(h, e)], i) && sources_apart(ran),
        );
    }
    lemma_host_row_from_device_trace(d, r, ran);
}

/// The event and the work of a host entry `n` whose op is trace op `i`: the event reads the host
/// token buffer's view, at the arguments of step 2 or 3, and the work is a read of that step's
/// range.
proof fn lemma_b1_host_event(clean: bool, srcs: Seq<DevRange>, h: DeviceId, n: int, i: int)
    requires
        is_host(b1_devices(), h),
        0 <= i < b1_n_device_trace(),
        logged(b1_logs(clean), h, n, op_ref(b1_run_with(clean).trace.ops[i])),
    ensures
        ({
            let (d, r, k) = (b1_deployment(), b1_run_with(clean), b1_ref(i as nat).step);
            let o = r.trace.ops[i];
            &&& 2 <= k < 4
            &&& contract_of(d, o.plan, o.unit as int).events[o.local as int].reads == seq![
                b1_v_next_host(),
            ]
            &&& r.invocations[o.step as int].args == b1_args(k)
            &&& b1_ran(clean, srcs)[(h, n)] matches HostWorkEntry::Read { src, .. } && src
                == srcs[k as int]@
        }),
{
    let o = b1_run_with(clean).trace.ops[i];
    lemma_b1_op_event(clean, i as nat);
    lemma_b1_op_entry(clean, h, n, op_ref(o));
    lemma_b1_idx(clean, i, (n / 5) as nat);
    let ev = b1_ev_of(i as nat);
    let l = choose|l: int| 0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == h;
    lemma_b1_op_rows(i as nat, l);
}

/// A read of step `k`'s range keeps to an event that reads the host token buffer's view, at every
/// memory.
proof fn lemma_b1_read_in_views(
    srcs: Seq<DevRange>,
    k: nat,
    w: HostWorkEntry,
    e: AtomicEvent,
    m: Mem,
)
    requires
        b1_host_srcs(srcs),
        2 <= k < 4,
        w matches HostWorkEntry::Read { src, .. } && src == srcs[k as int]@,
        e.reads == seq![b1_v_next_host()],
    ensures
        work_in_views(w, e, b1_args(k), m),
{
    reveal(b1_host_srcs);
    reveal(work_in_views);
    let src = srcs[k as int];
    assert(b1_src_at(src, k)) by {
        assert(k == 2 || k == 3);
    }
    lemma_b1_next_host_fp(m, k);
    assert(src.addr() == b1_base(b1_b_next_host(), k));
    assert(src.addrs() == views_footprint(m, b1_args(k), e.reads));
}

/// The work of host entry `n` keeps to the views of the event of its op, trace op `i`.
proof fn lemma_b1_entry_in_views(
    clean: bool,
    srcs: Seq<DevRange>,
    h: DeviceId,
    n: int,
    i: int,
    m: Mem,
)
    requires
        b1_host_srcs(srcs),
        is_host(b1_deployment().devices, h),
        0 <= i < b1_n_device_trace(),
        logged(b1_logs(clean), h, n, op_ref(b1_run_with(clean).trace.ops[i])),
    ensures
        ({
            let (d, r) = (b1_deployment(), b1_run_with(clean));
            let o = r.trace.ops[i];
            work_in_views(
                b1_ran(clean, srcs)[(h, n)],
                contract_of(d, o.plan, o.unit as int).events[o.local as int],
                r.invocations[o.step as int].args,
                m,
            )
        }),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    let o = r.trace.ops[i];
    assert(d.devices == b1_devices()) by {
        lemma_b1_deployment();
    }
    lemma_b1_host_event(clean, srcs, h, n, i);
    lemma_b1_read_in_views(
        srcs,
        b1_ref(i as nat).step,
        b1_ran(clean, srcs)[(h, n)],
        contract_of(d, o.plan, o.unit as int).events[o.local as int],
        m,
    );
}

/// **Each host read keeps to its event's views** (`host_works_in_views`): at every memory the
/// event's one read view is the two bytes that the read's range names.
pub proof fn lemma_b1_host_works_in_views(clean: bool, srcs: Seq<DevRange>)
    requires
        b1_host_srcs(srcs),
    ensures
        host_works_in_views(b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs)),
{
    let d = b1_deployment();
    let r = b1_run_with(clean);
    let ran = b1_ran(clean, srcs);
    lemma_b1_run_submission_fields(clean);
    assert(r.trace.ops.len() == b1_n_device_trace()) by {
        lemma_b1_op_event(clean, 0);
    }
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) implies forall|m: Mem| #[trigger]
        work_in_views(
            ran[(h, n)],
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            m,
        ) by {
        let o = r.trace.ops[i];
        let e = contract_of(d, o.plan, o.unit as int).events[o.local as int];
        assert forall|m: Mem| #[trigger]
            work_in_views(ran[(h, n)], e, r.invocations[o.step as int].args, m) by {
            lemma_b1_entry_in_views(clean, srcs, h, n, i, m);
        }
    }
    reveal(host_works_in_views);
}

// ---------------------------------------------------------------- Together
/// **The trusted statements about logs and host work hold together on one run**:
/// `device_trace_logged`, the two host rows `host_thread_logged` and `host_memory_truthful` (the
/// host reads' work in `b1_ran`) together with every fact that their gates ask
/// (`submission_prefix_rules`, with `submissions_at_most_once` and `submitted_launches_ok` in it,
/// `host_entries_own`, `contracts_apart`, `host_works_in_views`, `invocations_args_ok`,
/// `seal_physical` and `host_buffers_have_one_use`), `device_waits_ran`, the staged clause for
/// every op (nothing was staged), and every device row. `kept_slots_truthful` holds too, for
/// nothing: no slot goes back.
pub proof fn lemma_b1_joint(clean: bool) -> (srcs: Seq<DevRange>)
    ensures
        b1_host_srcs(srcs),
        device_trace_logged(b1_deployment(), b1_run_with(clean)),
        host_thread_logged(b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs)),
        host_memory_truthful(b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs)),
        kept_slots_truthful(b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs)),
        submissions_at_most_once(b1_run_with(clean)),
        submitted_launches_ok(b1_deployment(), b1_run_with(clean)),
        submission_prefix_rules(b1_deployment(), b1_run_with(clean)),
        invocations_args_ok(b1_deployment(), b1_run_with(clean)),
        seal_physical(b1_deployment()),
        host_buffers_have_one_use(b1_deployment()),
        host_entries_own(b1_deployment(), b1_run_with(clean)),
        contracts_apart(b1_deployment(), b1_run_with(clean)),
        host_works_in_views(b1_deployment(), b1_run_with(clean), b1_ran(clean, srcs)),
        device_waits_ran(b1_deployment(), b1_run_with(clean)),
        forall|i: int|
            0 <= i < b1_run_with(clean).trace.ops.len() ==> staged_partial_ok(
                #[trigger] b1_run_with(clean).trace.ops[i],
            ),
        device_trace_ok(b1_deployment(), b1_run_with(clean)),
{
    reveal(staged_partial_ok);
    lemma_b1_device_trace_logged(clean);
    let srcs = lemma_b1_host_read_ranges();
    lemma_b1_host_thread_logged(clean, srcs);
    lemma_b1_host_memory_truthful(clean, srcs);
    lemma_b1_kept(clean);
    coral_theorems::execution::run::past_run::lemma_none_sent_back(
        b1_deployment(),
        b1_run_with(clean),
        b1_ran(clean, srcs),
    );
    lemma_b1_submissions_once(clean);
    lemma_b1_host_entries_own(clean);
    lemma_b1_device_waits_ran(clean);
    lemma_b1_device_trace_ok(clean);
    lemma_b1_run_apart(clean);
    lemma_b1_submission_prefix_rules(clean);
    lemma_b1_submitted_launches_ok(clean);
    lemma_b1_rw_invocations_args_ok(clean);
    crate::seal_t1::lemma_b1_seal_physical();
    crate::host_use::lemma_b1_host_buffers_have_one_use();
    lemma_b1_host_works_in_views(clean, srcs);
    let r = b1_run_with(clean);
    lemma_b1_run_with(clean);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies staged_partial_ok(
        #[trigger] r.trace.ops[i],
    ) by {
        lemma_b1_op_event(clean, i as nat);
    }
    srcs
}

} // verus!

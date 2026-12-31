//! **What the host did, asked of the run**: the two trusted rows about host work
//! (`host_thread_logged`, `host_memory_truthful`) and the conditions under which they say
//! something, all of `wit_ran`.
//!
//! A fill reads its source whole and leaves its slot whole; a read returns the outbox. No event
//! writes a source, so every fill of a source was given the same bytes, those of the first memory.
#[cfg(verus_keep_ghost)]
use crate::block::*;
#[cfg(verus_keep_ghost)]
use crate::buffers::{lemma_inside_writes, lemma_tile_inside};
#[cfg(verus_keep_ghost)]
use crate::copy::copy_contract;
#[cfg(verus_keep_ghost)]
use crate::deploy::*;
#[cfg(verus_keep_ghost)]
use crate::full::WeightCuts;
#[cfg(verus_keep_ghost)]
use crate::head_units::*;
#[cfg(verus_keep_ghost)]
use crate::ingress_copy::*;
#[cfg(verus_keep_ghost)]
use crate::local::lemma_local_contract;
#[cfg(verus_keep_ghost)]
use crate::log_entries::{lemma_buf_range, lemma_witness_tail_contracts};
#[cfg(verus_keep_ghost)]
use crate::log_order::*;
#[cfg(verus_keep_ghost)]
use crate::host_past::lemma_host_row_from_device_trace;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::on_past::did_in_device_trace;
#[cfg(verus_keep_ghost)]
use crate::path_premises_host_work::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::writes_miss_any;
#[cfg(verus_keep_ghost)]
use crate::serve_meets_body::lemma_body_tiles_load;
#[cfg(verus_keep_ghost)]
use crate::serve_meets_ingress::{lemma_way_block, on_way, slot};
#[cfg(verus_keep_ghost)]
use crate::serve_meets_run::*;
#[cfg(verus_keep_ghost)]
use crate::serve_run::*;
#[cfg(verus_keep_ghost)]
use crate::serve_trace::*;
#[cfg(verus_keep_ghost)]
use crate::serve_witness::{lemma_witness_contract_copy, lemma_witness_contract_load};
#[cfg(verus_keep_ghost)]
use crate::startup_conflicts::writes_buf;
#[cfg(verus_keep_ghost)]
use crate::submissions::*;
#[cfg(verus_keep_ghost)]
use crate::uploads::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    block_stays::part_given,
    host_physical::{op_args, work_fits},
    host_sources::all_sources_in,
    host_work_facts::{host_works_fit, lemma_sources_kept, sources_kept},
    pinned_ingress::{fact_given, facts_given, lemma_fact_given, lemma_facts_given},
    rules::slots_kept::staged_reads,
    slot_order::{fill_of, upload_entry},
    upload_fit::{upload_copies, uploads_filled},
};
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    holds_at, host_memory_truthful, host_thread_logged, host_work_did, host_works_in_views,
    names_honest, source_byte, sources_apart, unit_sized, work_in_views,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::source_unwritten;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::OperatorGraph;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Slots, sources and entries
/// Slot `k` holds what a fill reads: a weight as record 0 names it, or a value of a request's
/// inbox.
pub open spec fn is_source(k: nat) -> bool {
    k == 114 || k == 115 || (135 <= k && k < 138) || (147 <= k && k < 150)
}

/// The bytes of all sources.
pub open spec fn source_bytes() -> ISet<Addr> {
    ISet::new(|x: Addr| exists|k: nat| is_source(k) && #[trigger] in_buf(x, k))
}

/// A fill's source and slot: what the run's tables say that its event reads and writes.
proof fn lemma_fill_slots(j: nat)
    requires
        j < 64,
        is_fill(j),
    ensures
        slot_used(j) is Some,
        70 <= slot_used(j)->0 < 80,
        is_witness_buffer(slot_used(j)->0),
        is_source(source_of(j)) && is_witness_buffer(source_of(j)),
        forall|b: nat| #[trigger] reads_at(j, b) <==> b == source_of(j),
        forall|b: nat| #[trigger] writes_at(j, b) <==> b == slot_used(j)->0,
{
}

/// A host row's entry that names an event: which event, and what the host did there.
proof fn lemma_host_entry(
    rs: Seq<DevRange>,
    g1: OperatorGraph,
    p: WeightCuts,
    h: DeviceId,
    n: int,
    e: EventRef,
)
    requires
        ranges_ok(rs),
        is_host_row(h),
        logged(wit_run().logs, h, n, e),
    ensures
        0 <= n < 64,
        on_dev(n as nat, h),
        e == op_ref(wit_op(n as nat)),
        wit_ran(rs).contains_key((h, n)),
        wit_ran(rs)[(h, n)] == did_at(rs, h, n as nat),
        h.0 == 2 ==> is_fill(n as nat),
        h.0 == 3 ==> n == 35 || n == 63,
{
    lemma_wit_run();
    lemma_logged_at(h, n, e);
    lemma_host_events(g1, p, n as nat);
}

/// The same, of the trace's event `i`: it is the entry's own.
proof fn lemma_host_op(
    rs: Seq<DevRange>,
    g1: OperatorGraph,
    p: WeightCuts,
    h: DeviceId,
    n: int,
    i: int,
)
    requires
        ranges_ok(rs),
        is_host_row(h),
        0 <= i < 64,
        logged(wit_run().logs, h, n, op_ref(wit_run().trace.ops[i])),
    ensures
        n == i,
        wit_run().trace.ops[i] == wit_op(i as nat),
        wit_ran(rs).contains_key((h, n)),
        wit_ran(rs)[(h, n)] == did_at(rs, h, i as nat),
        h.0 == 2 ==> is_fill(i as nat),
        h.0 == 3 ==> i == 35 || i == 63,
{
    lemma_wit_run();
    lemma_host_entry(rs, g1, p, h, n, op_ref(wit_run().trace.ops[i]));
    lemma_submission_ref_injective(i as nat, n as nat);
}

/// A slot's range is its buffer's bytes.
pub proof fn lemma_range_bytes(rs: Seq<DevRange>, k: nat)
    requires
        ranges_ok(rs),
        is_witness_buffer(k),
    ensures
        rs[k as int].addrs() == buf_bytes(k),
        rs[k as int].addr() == run_addr(k),
{
    lemma_slot_range(rs, k);
    assert forall|x: Addr| #[trigger]
        rs[k as int].addrs().contains(x) <==> buf_bytes(k).contains(x) by {
        lemma_buf_range(k, x);
    }
    assert(rs[k as int].addrs() =~= buf_bytes(k));
}

/// `holds_at`, byte by byte.
proof fn lemma_holds_bytes(m: Mem, r: DevRange, b: Seq<u8>)
    requires
        b.len() == r.len(),
        forall|x: Addr| #[trigger]
            r.addrs().contains(x) ==> m.bytes.contains_key(x) && m.bytes[x] == b[x.offset
                - r.base()],
    ensures
        holds_at(m, r@, b),
{
    reveal(holds_at);
    assert(r.device() == r@.device() && r.base() == r@.base());
    assert forall|o: int| 0 <= o < b.len() implies #[trigger] m.bytes.contains_key(
        Addr { device: r.device(), offset: r.base() + o },
    ) by {
        assert(r.addrs().contains(Addr { device: r.device(), offset: r.base() + o }));
    }
    assert forall|o: int| 0 <= o < b.len() implies m.bytes[Addr {
        device: r.device(),
        offset: r.base() + o,
    }] == #[trigger] b[o] by {
        assert(r.addrs().contains(Addr { device: r.device(), offset: r.base() + o }));
    }
}

/// Memory `i` holds a slot's bytes.
proof fn lemma_range_held(rs: Seq<DevRange>, i: nat, k: nat)
    requires
        ranges_ok(rs),
        is_witness_buffer(k),
    ensures
        holds_at(wit_mem(i), (rs[k as int])@, slot_bytes(i, k)),
{
    let (m, r, b) = (wit_mem(i), rs[k as int], slot_bytes(i, k));
    lemma_slot_range(rs, k);
    assert(run_size(k) >= 0 && b.len() == run_size(k));
    assert forall|x: Addr| #[trigger] r.addrs().contains(x) implies m.bytes.contains_key(x)
        && m.bytes[x] == b[x.offset - r.base()] by {
        let o = x.offset - r.base();
        lemma_witness_mem(i, x);
        assert(0 <= o < run_size(k));
        assert(x == (Addr { device: run_device(k), offset: 256 * k + o }));
        assert(b[o] == wit_byte(i, Addr { device: run_device(k), offset: 256 * k + o }));
    }
    lemma_holds_bytes(m, r, b);
}

/// A source holds the same bytes all through the run.
pub proof fn lemma_source_same(i: nat, i2: nat, k: nat)
    requires
        is_source(k),
    ensures
        slot_bytes(i, k) == slot_bytes(i2, k),
{
    assert forall|o: int| 0 <= o < run_size(k) implies slot_bytes(i, k)[o] == slot_bytes(
        i2,
        k,
    )[o] by {
        let x = Addr { device: run_device(k), offset: 256 * k + o };
        assert((x.offset / 256) as nat == k);
        assert(wit_byte(i, x) == wit_byte(i2, x));
    }
    assert(slot_bytes(i, k) =~= slot_bytes(i2, k));
}

// ---------------------------------------------------------------- The thread's row
/// **The order and the log of host work.**
pub proof fn lemma_thread_logged(rs: Seq<DevRange>, g1: OperatorGraph, p: WeightCuts)
    requires
        ranges_ok(rs),
    ensures
        host_thread_logged(wit_d(g1, p), wit_run(), wit_ran(rs)),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_sub_host_order(g1, p);
    assert(host_waits_ran(d, r)) by {
        assert forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
            is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
                r.logs,
                h,
                n,
                e,
            ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(h) by {
            lemma_sub_host(g1, p, h);
            lemma_host_entry(rs, g1, p, h, n, e);
            lemma_host_op(rs, g1, p, h, n2, i2);
            assert(r.trace.ops[n] == wit_op(n as nat));
            assert(op_ref(r.trace.ops[n]) == e);
        }
        reveal(host_waits_ran);
    }
    assert forall|h: DeviceId, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(h) implies exists|n: int| #[trigger]
        logged(r.logs, h, n, op_ref(r.trace.ops[i])) && wit_ran(rs).contains_key((h, n)) by {
        lemma_sub_host(g1, p, h);
        lemma_sub_event(g1, p, i as nat);
        lemma_op_pos(i as nat);
        lemma_sub_part(op_ref(wit_op(i as nat)), h);
        assert(logged(r.logs, h, i, op_ref(r.trace.ops[i])));
    }
    assert forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() && host_named(d, r, i) implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        lemma_witness_ops_distinct(i as nat, i2 as nat);
    }
    reveal(host_thread_logged);
}

// ---------------------------------------------------------------- The memory's row
/// A fill did what its entry says.
proof fn lemma_fill_did(rs: Seq<DevRange>, j: nat, named: bool)
    requires
        ranges_ok(rs),
        j < 64,
        is_fill(j),
    ensures
        host_work_did(did_at(rs, DeviceId(2), j), wit_op(j), named),
{
    let (s, k) = (source_of(j), slot_used(j)->0);
    lemma_fill_slots(j);
    lemma_range_bytes(rs, s);
    lemma_range_bytes(rs, k);
    lemma_range_held(rs, j, s);
    lemma_range_held(rs, j + 1, k);
    lemma_witness_mem_step(j);
    assert(wit_loads(j) =~= buf_bytes(s)) by {
        assert forall|x: Addr| #[trigger]
            wit_loads(j).contains(x) <==> buf_bytes(s).contains(x) by {
            assert(reads_at(j, s));
        }
    }
    assert(wit_stores(j) =~= buf_bytes(k)) by {
        assert forall|x: Addr| #[trigger]
            wit_stores(j).contains(x) <==> buf_bytes(k).contains(x) by {
            assert(writes_at(j, k));
        }
    }
    reveal(host_work_did);
}

/// A read did what its entry says: it stored nothing, so memory is as it was.
proof fn lemma_read_did(rs: Seq<DevRange>, j: nat, named: bool)
    requires
        ranges_ok(rs),
        j == 35 || j == 63,
    ensures
        host_work_did(did_at(rs, DeviceId(3), j), wit_op(j), named),
{
    lemma_range_bytes(rs, 86);
    lemma_range_held(rs, j, 86);
    lemma_witness_mem_step(j);
    assert(wit_loads(j) =~= buf_bytes(86)) by {
        assert forall|x: Addr| #[trigger]
            wit_loads(j).contains(x) <==> buf_bytes(86).contains(x) by {
            assert(reads_at(j, 86));
        }
    }
    assert(wit_stores(j) =~= ISet::<Addr>::empty()) by {
        assert forall|x: Addr| !#[trigger] wit_stores(j).contains(x) by {}
    }
    let (m0, m1) = (wit_mem(j), wit_mem(j + 1));
    assert forall|x: Addr|
        m0.bytes.contains_key(x) && m1.bytes.contains_key(x) && #[trigger] m0.bytes[x]
            == #[trigger] m1.bytes[x] by {
        lemma_witness_mem(j, x);
        lemma_witness_mem(j + 1, x);
        assert(wit_stores(j).complement().contains(x));
    }
    assert(m0.bytes =~= m1.bytes);
    assert(m0 == m1);
    reveal(host_work_did);
}

/// **What host work did to memory.** Its conclusion is shown, so none of the row's conditions is
/// used.
pub proof fn lemma_memory_truthful(rs: Seq<DevRange>, g1: OperatorGraph, p: WeightCuts)
    requires
        ranges_ok(rs),
        device_trace_wf(wit_run().trace),
        device_trace_linearizes_hb(wit_d(g1, p), wit_run()),
        ops_in_events(wit_d(g1, p), wit_run()),
    ensures
        host_memory_truthful(wit_d(g1, p), wit_run(), wit_ran(rs)),
{
    let (d, r, ran) = (wit_d(g1, p), wit_run(), wit_ran(rs));
    lemma_wit_run();
    lemma_sub_host_back_to_back(g1, p);
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) implies did_in_device_trace(r, ran, (h, n), i) by {
        let named = names_honest(ran) && source_unwritten(r, ran[(h, n)], i) && sources_apart(ran);
        lemma_sub_host(g1, p, h);
        lemma_host_op(rs, g1, p, h, n, i);
        if h.0 == 2 {
            assert(h == DeviceId(2));
            lemma_fill_did(rs, i as nat, named);
        } else {
            assert(h == DeviceId(3));
            lemma_read_did(rs, i as nat, named);
        }
    }
    lemma_host_row_from_device_trace(d, r, ran);
}

// ---------------------------------------------------------------- The names of the sources
/// The byte that the entry's work was given at `a`: only a fill was given one, and `a` lies in its
/// source.
proof fn lemma_given_byte(rs: Seq<DevRange>, k: (DeviceId, int), a: Addr)
    requires
        ranges_ok(rs),
        wit_ran(rs).contains_key(k),
        source_byte(wit_ran(rs)[k], a) is Some,
    ensures
        is_fill(k.1 as nat),
        is_source(source_of(k.1 as nat)),
        in_buf(a, source_of(k.1 as nat)),
        source_byte(wit_ran(rs)[k], a) == Some(
            slot_bytes(0, source_of(k.1 as nat))[a.offset - 256 * source_of(k.1 as nat)],
        ),
{
    let j = k.1 as nat;
    assert(wit_ran(rs)[k] == did_at(rs, k.0, j));
    lemma_fill_slots(j);
    lemma_range_bytes(rs, source_of(j));
    lemma_slot_range(rs, source_of(j));
    lemma_source_same(j, 0, source_of(j));
    assert(buf_bytes(source_of(j)).contains(a));
}

/// The work of one entry has the size of its unit.
proof fn lemma_did_sized(rs: Seq<DevRange>, k: (DeviceId, int))
    requires
        ranges_ok(rs),
        wit_ran(rs).contains_key(k),
    ensures
        unit_sized(wit_ran(rs)[k]),
{
    let j = k.1 as nat;
    assert(wit_ran(rs)[k] == did_at(rs, k.0, j));
    if k.0.0 == 2 && is_fill(j) {
        lemma_fill_slots(j);
        lemma_slot_range(rs, source_of(j));
    }
}

/// An address lies in one source only: the sources are 256 bytes apart, and none is longer.
proof fn lemma_one_source(a: Addr, s: nat, t: nat)
    requires
        is_source(s),
        is_source(t),
        in_buf(a, s),
        in_buf(a, t),
    ensures
        s == t,
{
    assert(run_size(s) <= 256 && run_size(t) <= 256);
}

/// Two entries that were given a byte at `a` were given the same one: `a` lies in one source only.
proof fn lemma_given_same(rs: Seq<DevRange>, k1: (DeviceId, int), k2: (DeviceId, int), a: Addr)
    requires
        ranges_ok(rs),
        wit_ran(rs).contains_key(k1),
        wit_ran(rs).contains_key(k2),
        source_byte(wit_ran(rs)[k1], a) is Some,
        source_byte(wit_ran(rs)[k2], a) is Some,
    ensures
        source_byte(wit_ran(rs)[k1], a) == source_byte(wit_ran(rs)[k2], a),
{
    lemma_given_byte(rs, k1, a);
    lemma_given_byte(rs, k2, a);
    lemma_one_source(a, source_of(k1.1 as nat), source_of(k2.1 as nat));
}

/// **The names are honest**: two fills of one source were given the same bytes.
pub proof fn lemma_names_honest(rs: Seq<DevRange>)
    requires
        ranges_ok(rs),
    ensures
        names_honest(wit_ran(rs)),
{
    let ran = wit_ran(rs);
    assert forall|k: (DeviceId, int)| #[trigger] ran.contains_key(k) implies unit_sized(ran[k]) by {
        lemma_did_sized(rs, k);
    }
    assert forall|k1: (DeviceId, int), k2: (DeviceId, int), a: Addr|
        ran.contains_key(k1) && ran.contains_key(k2) && #[trigger] source_byte(ran[k1], a) is Some
            && #[trigger] source_byte(ran[k2], a) is Some implies source_byte(ran[k1], a)
        == source_byte(ran[k2], a) by {
        lemma_given_same(rs, k1, k2, a);
    }
    reveal(names_honest);
}

/// **No source shares a byte with a slot.**
pub proof fn lemma_sources_apart(rs: Seq<DevRange>)
    requires
        ranges_ok(rs),
    ensures
        sources_apart(wit_ran(rs)),
{
    let ran = wit_ran(rs);
    assert forall|k1: (DeviceId, int), k2: (DeviceId, int), a: Addr|
        ran.contains_key(k1) && ran.contains_key(k2) && #[trigger] source_byte(
            ran[k1],
            a,
        ) is Some implies !#[trigger] coral_spec::execution::host::in_slot(ran[k2], a) by {
        lemma_given_byte(rs, k1, a);
        let j = k2.1 as nat;
        assert(ran[k2] == did_at(rs, k2.0, j));
        if k2.0.0 == 2 && is_fill(j) {
            lemma_fill_slots(j);
            lemma_range_bytes(rs, slot_used(j)->0);
        } else {
            lemma_range_bytes(rs, 86);
        }
    }
    reveal(sources_apart);
}

/// No event of a record writes a source.
proof fn lemma_event_misses(g1: OperatorGraph, p: WeightCuts, j: nat, m: Mem, x: Addr)
    requires
        j < 64,
        views_write_bytes(m, run_args(op_record(j)), op_event(j).writes).contains(x),
    ensures
        !source_bytes().contains(x),
{
    let b = lemma_writes_slot(g1, p, j, m, x);
    lemma_op_pos(j);
    lemma_op_tab(g1, p, j);
    if source_bytes().contains(x) {
        let k = choose|k: nat| is_source(k) && #[trigger] in_buf(x, k);
        assert(run_size(k) <= 256);
        assert(rec_slot(op_record(j), b) == k);
        assert(writes_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b));
        lemma_written_slot_free(g1, p, j, b);
    }
}

/// A buffer that an event writes is at no source's slot.
proof fn lemma_written_slot_free(g1: OperatorGraph, p: WeightCuts, j: nat, b: nat)
    requires
        j < 64,
        b < 87,
        writes_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
    ensures
        !is_source(rec_slot(op_record(j), b)),
{
    lemma_toucher(g1, p, j, b);
}

/// **Every byte that a fill reads lies in a set that no event writes**: the sources.
pub proof fn lemma_kept(rs: Seq<DevRange>, g1: OperatorGraph, p: WeightCuts)
    requires
        ranges_ok(rs),
    ensures
        sources_kept(wit_d(g1, p), wit_run(), wit_ran(rs)),
{
    let (d, r, ran, src) = (wit_d(g1, p), wit_run(), wit_ran(rs), source_bytes());
    lemma_wit_run();
    assert(all_sources_in(d, ran, src)) by {
        assert forall|x: (DeviceId, int), a: Addr|
            ran.contains_key(x) && #[trigger] source_byte(ran[x], a) is Some implies src.contains(a)
            && is_host(d.devices, a.device) by {
            lemma_given_byte(rs, x, a);
            lemma_sub_host(g1, p, a.device);
        }
        reveal(all_sources_in);
    }
    assert(writes_miss_any(d, r, src)) by {
        reveal(writes_miss_any);
        assert forall|k: int, u: int, l: int, m: Mem|
            0 <= k < r.invocations.len() && plan_event(d, r.invocations[k].plan, u, l) implies (
        #[trigger] views_write_bytes(
            m,
            r.invocations[k].args,
            contract_of(d, r.invocations[k].plan, u).events[l].writes,
        )).disjoint(src) by {
            let j = lemma_plan_event(g1, p, k as nat, u, l);
            let wb = views_write_bytes(
                m,
                r.invocations[k].args,
                contract_of(d, r.invocations[k].plan, u).events[l].writes,
            );
            assert forall|x: Addr| wb.contains(x) implies !src.contains(x) by {
                lemma_event_misses(g1, p, j, m, x);
            }
        }
    }
    lemma_sources_kept(d, r, ran, src);
}

/// An event of a record's plan is one of the run's 64.
proof fn lemma_plan_event(g1: OperatorGraph, p: WeightCuts, k: nat, u: int, l: int) -> (j: nat)
    requires
        k < 3,
        plan_event(wit_d(g1, p), wit_run().invocations[k as int].plan, u, l),
    ensures
        j < 64,
        op_record(j) == k,
        wit_run().invocations[k as int].args == run_args(k),
        contract_of(wit_d(g1, p), wit_run().invocations[k as int].plan, u).events[l] == op_event(j),
{
    let d = wit_d(g1, p);
    lemma_wit_run();
    assert(wit_run().invocations[k as int] == wit_invocation(k));
    let q: nat = if k == 0 {
        0
    } else {
        1
    };
    crate::serve_witness::lemma_witness_all_meet(g1, p);
    crate::deploy::lemma_load_plan(wit_codec());
    crate::deploy::lemma_serve_units(wit_codec());
    lemma_witness_contract_of(g1, p, q, u as nat);
    assert(d.plans[q as int].units.len() == wit_n_units(k)) by {
        lemma_witness_has_unit(g1, p, k);
    }
    lemma_witness_record(k, u as nat, 0);
    lemma_witness_unit(k, u as nat);
    assert(meets(contract_of(d, q, u), wit_sem(), wit_run().invocations[k as int].units[u]));
    assert(l < wit_n_events(k, u as nat));
    lemma_op_index(k, u as nat, l as nat);
    op_index(k, u as nat, l as nat)
}

/// A record has a unit for each of its plan's.
proof fn lemma_witness_has_unit(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        k < 3,
    ensures
        wit_d(g1, p).plans[if k == 0 {
            0int
        } else {
            1int
        }].units.len() == wit_n_units(k),
{
    crate::deploy::lemma_load_plan_len(wit_codec());
    crate::deploy::lemma_serve_units(wit_codec());
}

// ---------------------------------------------------------------- Host work in its contract's
// views
/// A cut's event covers its weight and writes exactly its slot.
proof fn lemma_cut_views(g1: OperatorGraph, p: WeightCuts, j: nat, m: Mem)
    requires
        j < 8,
        is_fill(j),
    ensures
        buf_bytes(source_of(j)).subset_of(views_footprint(m, run_args(0), op_event(j).reads)),
        views_write_bytes(m, run_args(0), op_event(j).writes) == buf_bytes(slot_used(j)->0),
{
    let (v, r) = (j / 4, j % 2);
    let s = if v == 0 {
        w_shard(r)
    } else {
        hw_shard(r)
    };
    assert(j == 4 * v + r && v < 2 && r < 2);
    lemma_cut_event(g1, p, v, r);
    lemma_shard_views(op_event(j), s, r, m);
    assert(s.src.buffer.0 == (if v == 0 {
        26nat
    } else {
        32nat
    }) && s.cut.buffer.0 == 70 + 2 * v + r);
    assert(source_of(j) == 114 + v && slot_used(j)->0 == 70 + 2 * v + r);
}

/// The event of the load's cut of weight `v` for rank `r`.
proof fn lemma_cut_event(g1: OperatorGraph, p: WeightCuts, v: nat, r: nat)
    requires
        v < 2,
        r < 2,
    ensures
        ({
            let (e, s) = (
                op_event((4 * v + r) as nat),
                if v == 0 {
                    w_shard(r)
                } else {
                    hw_shard(r)
                },
            );
            e.reads == seq![crate::tile::tile_view(s.src, wit_codec())] && e.writes == seq![
                crate::tile::tile_view(s.cut, wit_codec()),
            ]
        }),
{
    let j = (4 * v + r) as nat;
    let s = if v == 0 {
        w_shard(r)
    } else {
        hw_shard(r)
    };
    lemma_witness_contract_load(g1, p, j);
    lemma_witness_contract_of(g1, p, 0, j);
    lemma_local_contract(shard_local(s, wit_codec()));
    let e = op_event(j);
    assert(e.reads =~= seq![crate::tile::tile_view(s.src, wit_codec())] && e.writes =~= seq![
        crate::tile::tile_view(s.cut, wit_codec()),
    ]);
}

/// An event over a shard's two host tiles covers the weight and writes exactly the slot.
proof fn lemma_shard_views(e: AtomicEvent, s: Shard, r: nat, m: Mem)
    requires
        r < 2,
        s == w_shard(r) || s == hw_shard(r),
        e.reads == seq![crate::tile::tile_view(s.src, wit_codec())],
        e.writes == seq![crate::tile::tile_view(s.cut, wit_codec())],
    ensures
        buf_bytes(rec_slot(0, s.src.buffer.0)).subset_of(views_footprint(m, run_args(0), e.reads)),
        views_write_bytes(m, run_args(0), e.writes) == buf_bytes(s.cut.buffer.0),
{
    let (c, args, k) = (wit_codec(), run_args(0), s.cut.buffer.0);
    lemma_body_tiles_load(r);
    lemma_run_ints(0);
    lemma_run_base(0);
    lemma_serving_state_reads_tile(0, e, m, 0, s.src, c);
    lemma_serving_state_writes_tile(0, e, m, 0, s.cut, c);
    lemma_tile_inside(args, s.cut, c, 1, 1, 2);
    lemma_inside_writes(m, args, e.writes[0], crate::buffers::tile_range(args, s.cut, 2));
    assert(args.base[s.cut.buffer] == run_addr(k));
    reveal(sr_reads);
    assert forall|x: Addr| #[trigger]
        view_write_bytes(m, args, e.writes[0]).contains(x) <==> in_buf(x, k) by {
        lemma_buf_range(k, x);
        if in_buf(x, k) {
            reveal(sr_writes);
            assert(views_write_bytes(m, args, e.writes).contains(x));
        }
    }
    lemma_one_write(m, args, e.writes, k);
}

/// The value that serving copy or fill `j` brings in, and for which GPU, by the slot it uses.
pub open spec fn way_of(j: nat) -> (nat, nat) {
    (((slot_used(j)->0 - 74) / 2) as nat, slot_used(j)->0 % 2)
}

/// The two blocks that serving fill `j` moves: its value's inbox and its slot, whole.
pub open spec fn fill_blocks(j: nat) -> (Block, Block) {
    let c = client_of(way_of(j).0);
    (whole_of(b_inbox(c), feed_bytes(c)), whole_of(b_stage(c, way_of(j).1), feed_bytes(c)))
}

/// A serving fill's event moves them, and promises nothing.
proof fn lemma_inbox_event(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        is_fill(j),
    ensures
        op_event(j).int_post.len() == 0,
        op_event(j).reads == seq![block_read(fill_blocks(j).0)],
        op_event(j).writes == seq![block_write(fill_blocks(j).1)],
{
    let u = op_unit(j);
    let (v, r) = way_of(j);
    lemma_op_pos(j);
    lemma_witness_contract_copy(g1, p, u);
    lemma_witness_contract_of(g1, p, 1, u);
    assert(v == u / 4 && r == u % 2);
    reveal(copy_contract);
}

/// They are the slots of the fill's source and of the buffer that it fills.
proof fn lemma_fill_blocks(j: nat)
    requires
        8 <= j < 64,
        is_fill(j),
    ensures
        ({
            let (v, rec, b) = (way_of(j).0, op_record(j), fill_blocks(j));
            &&& v < 3 && way_of(j).1 < 2 && 1 <= rec < 3
            &&& on_way(v, b.0.buffer) && slot(rec, b.0.buffer) == source_of(j)
            &&& on_way(v, b.1.buffer) && slot(rec, b.1.buffer) == slot_used(j)->0
        }),
{
    let v = way_of(j).0;
    lemma_op_pos(j);
    assert(v == 0 || v == 1 || v == 2);
}

/// A serving fill's event covers the inbox's value and writes exactly its slot, and it promises
/// nothing.
proof fn lemma_inbox_views(g1: OperatorGraph, p: WeightCuts, j: nat, m: Mem)
    requires
        8 <= j < 64,
        is_fill(j),
    ensures
        op_event(j).int_post.len() == 0,
        buf_bytes(source_of(j)).subset_of(
            views_footprint(m, run_args(op_record(j)), op_event(j).reads),
        ),
        views_write_bytes(m, run_args(op_record(j)), op_event(j).writes) == buf_bytes(
            slot_used(j)->0,
        ),
{
    let (rec, v, b, e) = (op_record(j), way_of(j).0, fill_blocks(j), op_event(j));
    let args = run_args(rec);
    lemma_inbox_event(g1, p, j);
    lemma_fill_blocks(j);
    lemma_way_block(rec, v, b.0.buffer);
    lemma_way_block(rec, v, b.1.buffer);
    lemma_run_block(rec, m, b.0, source_of(j));
    lemma_run_block(rec, m, b.1, slot_used(j)->0);
    assert forall|x: Addr| #[trigger] buf_bytes(source_of(j)).contains(x) implies views_footprint(
        m,
        args,
        e.reads,
    ).contains(x) by {
        assert(view_footprint(m, args, e.reads[0]).contains(x));
    }
    lemma_one_write(m, args, e.writes, slot_used(j)->0);
}

/// The writes of an event with one view are that view's.
proof fn lemma_one_write(m: Mem, args: Args, ws: Seq<View>, k: nat)
    requires
        ws.len() == 1,
        forall|x: Addr| #[trigger] view_write_bytes(m, args, ws[0]).contains(x) <==> in_buf(x, k),
    ensures
        views_write_bytes(m, args, ws) == buf_bytes(k),
{
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, ws).contains(x) <==> buf_bytes(k).contains(x) by {
        if in_buf(x, k) {
            assert(view_write_bytes(m, args, ws[0]).contains(x));
        }
    }
    assert(views_write_bytes(m, args, ws) =~= buf_bytes(k));
}

/// A fill's work fits its event, at any memory.
proof fn lemma_fill_fits(rs: Seq<DevRange>, g1: OperatorGraph, p: WeightCuts, j: nat, m: Mem)
    requires
        ranges_ok(rs),
        j < 64,
        is_fill(j),
    ensures
        work_fits(did_at(rs, DeviceId(2), j), op_event(j), run_args(op_record(j)), m),
{
    let (s, k, e, args) = (source_of(j), slot_used(j)->0, op_event(j), run_args(op_record(j)));
    lemma_fill_slots(j);
    lemma_range_bytes(rs, s);
    lemma_range_bytes(rs, k);
    if j < 8 {
        lemma_cut_views(g1, p, j, m);
        lemma_load_moves(g1, p, j);
    } else {
        lemma_inbox_views(g1, p, j, m);
    }
    assert(buf_bytes(s).disjoint(buf_bytes(k)));
    assert(work_in_views(did_at(rs, DeviceId(2), j), e, args, m)) by {
        reveal(work_in_views);
    }
    reveal(work_fits);
}

/// A read's work fits its event, at any memory.
proof fn lemma_read_fits(rs: Seq<DevRange>, g1: OperatorGraph, p: WeightCuts, j: nat, m: Mem)
    requires
        ranges_ok(rs),
        j == 35 || j == 63,
    ensures
        work_fits(did_at(rs, DeviceId(3), j), op_event(j), run_args(op_record(j)), m),
{
    let (e, rec) = (op_event(j), op_record(j));
    lemma_op_pos(j);
    lemma_witness_tail_contracts();
    lemma_range_bytes(rs, 86);
    assert(e == read_contract(wit_codec()).events[0]);
    lemma_run_args(rec, b_readback());
    lemma_block_word(run_args(rec), b_readback());
    lemma_run_block(rec, m, word_of(b_readback()), 86);
    assert forall|x: Addr| #[trigger] buf_bytes(86).contains(x) implies views_footprint(
        m,
        run_args(rec),
        e.reads,
    ).contains(x) by {
        assert(view_footprint(m, run_args(rec), e.reads[0]).contains(x));
    }
    assert(work_in_views(did_at(rs, DeviceId(3), j), e, run_args(rec), m)) by {
        reveal(work_in_views);
    }
    reveal(work_fits);
}

/// **All host work fits its events.**
pub proof fn lemma_works_fit(rs: Seq<DevRange>, g1: OperatorGraph, p: WeightCuts)
    requires
        ranges_ok(rs),
    ensures
        host_works_fit(wit_d(g1, p), wit_run(), wit_ran(rs)),
{
    let (d, r, ran) = (wit_d(g1, p), wit_run(), wit_ran(rs));
    lemma_wit_run();
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) implies forall|m: Mem| #[trigger]
        work_fits(
            ran[(h, n)],
            coral_runtime_execution::session::host_physical::op_event(d, r, i),
            op_args(r, i),
            m,
        ) by {
        let j = i as nat;
        lemma_sub_host(g1, p, h);
        lemma_host_op(rs, g1, p, h, n, i);
        lemma_op_event(g1, p, j);
        lemma_op_pos(j);
        assert(r.invocations[op_record(j) as int] == wit_invocation(op_record(j)));
        assert(op_args(r, i) == run_args(op_record(j)));
        assert(coral_runtime_execution::session::host_physical::op_event(d, r, i) == op_event(j));
        assert forall|m: Mem| #[trigger]
            work_fits(ran[(h, n)], op_event(j), run_args(op_record(j)), m) by {
            if h.0 == 2 {
                assert(h == DeviceId(2));
                lemma_fill_fits(rs, g1, p, j, m);
            } else {
                assert(h == DeviceId(3));
                lemma_read_fits(rs, g1, p, j, m);
            }
        }
    }
    reveal(host_works_fit);
}

/// The host's works keep to their events' views, the condition that the memory's row asks of them.
pub proof fn lemma_works_in_views(rs: Seq<DevRange>, g1: OperatorGraph, p: WeightCuts)
    requires
        ranges_ok(rs),
    ensures
        host_works_in_views(wit_d(g1, p), wit_run(), wit_ran(rs)),
{
    let (d, r, ran) = (wit_d(g1, p), wit_run(), wit_ran(rs));
    lemma_works_fit(rs, g1, p);
    reveal(host_works_fit);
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
        let (e, a) = (
            coral_runtime_execution::session::host_physical::op_event(d, r, i),
            op_args(r, i),
        );
        assert forall|m: Mem| #[trigger] work_in_views(ran[(h, n)], e, a, m) by {
            assert(work_fits(ran[(h, n)], e, a, m));
            reveal(work_fits);
        }
    }
    reveal(host_works_in_views);
}

// ---------------------------------------------------------------- The uploads and their fills
// ---------------------------------------------------------------- The weights
} // verus!

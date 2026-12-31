//! **What the two host rows did**: a fill copies its source into its staging slot, a read returns
//! the outbox, and at a note nothing ran. Row 0 has the three fills, row 2 the two reads with a
//! note after each. From that: the two rows about the host's work, of every run like the example's.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::backend::DevRange, coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*, coral_spec::execution::memory::*,
    coral_spec::execution::run::*, super::host_past::lemma_host_row_from_device_trace,
    coral_runtime_plugin::plugin::host::on_past::did_in_device_trace, super::like::*,
    super::plans::*, super::rules::*, super::run::*, super::world::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    holds_at, HostWorkEntry, host_memory_truthful, host_thread_logged, host_work_did,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Ranges and bytes
/// Slot `k` as a range.
pub open spec fn range_of(k: nat) -> DevRange {
    DevRange::at(slot_row(k).0 as u64, slot_first(k) as u64, slot_size(k) as u64)
}

/// `range_of(k)` is slot `k`, whole.
pub proof fn lemma_range(k: nat)
    requires
        is_slot(k),
    ensures
        range_of(k).device() == slot_row(k) && range_of(k).base() == slot_first(k) && range_of(
            k,
        ).len() == slot_size(k),
        range_of(k).addr() == slot_addr(k),
        range_of(k).addrs() == slot_bytes(k),
{
    let x = DevRange::lemma_dev_range(
        slot_row(k).0 as u64,
        slot_first(k) as u64,
        slot_size(k) as u64,
    );
    assert(x.device() == slot_row(k) && x.base() == slot_first(k) && x.len() == slot_size(k));
    let y = range_of(k);
    assert(y.addrs() =~= slot_bytes(k));
}

/// The bytes of slot `k` before event `i`.
// verus-lint: allow(bytes): the host's bytes, as `HostWorkEntry` holds them
pub open spec fn bytes_in(i: nat, k: nat) -> Seq<u8> {
    Seq::new(slot_size(k), |o: int| held_byte(i, k, o as nat))
}

/// The run's memory before event `i` holds those bytes in slot `k`.
pub proof fn lemma_bytes_in(i: nat, k: nat)
    requires
        is_slot(k),
    ensures
        holds_at(run_mem(i), range_of(k)@, bytes_in(i, k)),
{
    lemma_range(k);
    let r = range_of(k);
    let b = bytes_in(i, k);
    let m = run_mem(i);
    assert(r.addr() == slot_addr(k) && b.len() == r.len());
    assert(r.device() == r@.device() && r.base() == r@.base());
    assert forall|o: int| 0 <= o < b.len() implies #[trigger] m.bytes.contains_key(
        Addr { device: r.device(), offset: r.base() + o },
    ) by {
        lemma_slot_byte(i, k, o as nat);
        assert(addr_plus(slot_addr(k), o) == (Addr { device: r.device(), offset: r.base() + o }));
    }
    assert forall|o: int| 0 <= o < b.len() implies #[trigger] m.bytes[Addr {
        device: r.device(),
        offset: r.base() + o,
    }] == b[o] by {
        lemma_slot_byte(i, k, o as nat);
        assert(addr_plus(slot_addr(k), o) == (Addr { device: r.device(), offset: r.base() + o }));
        assert(b[o] == held_byte(i, k, o as nat));
    }
    reveal(holds_at);
}

// ---------------------------------------------------------------- What the host did
/// What a fill, event `j`, did: it read its record's name and left the bytes in the staging slot.
pub open spec fn fill_did(j: nat) -> HostWorkEntry {
    let (src, dst) = (name_slot(record_of(j)), writes_slot(j)->0);
    HostWorkEntry::Unit {
        src: range_of(src)@,
        from: bytes_in(j, src),
        dst: range_of(dst)@,
        after: bytes_in(j + 1, dst),
    }
}

/// What a read, event `j`, did.
pub open spec fn read_did(j: nat) -> HostWorkEntry {
    HostWorkEntry::Read {
        src: range_of(outbox_of(record_of(j)))@,
        bytes: bytes_in(j, outbox_of(record_of(j))),
    }
}

/// What event `j` of a host row did.
pub open spec fn work_of(j: nat) -> HostWorkEntry {
    if is_fill_at(j) {
        fill_did(j)
    } else {
        read_did(j)
    }
}

/// Event `j` runs on a host row.
pub open spec fn on_host(j: nat) -> bool {
    is_fill_at(j) || is_read_at(j)
}

/// The source and the slot of a fill are two slots, and its slot was written whole.
pub proof fn lemma_fill_slots(j: nat)
    requires
        j < n_events(),
        is_fill_at(j),
    ensures
        is_slot(name_slot(record_of(j))) && is_slot(writes_slot(j)->0) && writes_slot(j) is Some,
        writes_slot(j) == Some(slot_for(j, staging_buffer())) && slot_for(
            j,
            source_buffer(record_of(j)),
        ) == name_slot(record_of(j)),
        slot_size(name_slot(record_of(j))) == slot_size(writes_slot(j)->0),
        loads_of(j) == slot_bytes(name_slot(record_of(j))),
{
    assert(loads_of(j) =~= slot_bytes(name_slot(record_of(j))));
}

// ---------------------------------------------------------------- The two rows about the host
/// **The host rows ran what they logged, in order.**
pub proof fn lemma_thread_logged(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        runs_on(d) && run_like(r) && ran_fits(r, ran),
    ensures
        host_thread_logged(d, r, ran),
{
    lemma_host_order(d, r);
    lemma_ops_ran(d, r);
    reveal(host_thread_logged);
    assert forall|x: DeviceId, i: int|
        is_host(d.devices, x) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && ran.contains_key((x, n)) by {
        lemma_op_done(i);
        lemma_event_in(d, r, i as nat);
        let n = lemma_like_logged(r, i as nat);
        reveal(ran_fits);
        assert(logged(r.logs, x, n, op_ref(r.trace.ops[i])) && ran.contains_key((x, n)));
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        lemma_op_done(i);
        lemma_op_done(i2);
        lemma_ref_order(i as nat, i2 as nat);
    }
}

/// What event `j` of a host row did to memory is what the row says of it.
proof fn lemma_work_did(j: nat)
    requires
        j < n_events(),
        on_host(j),
    ensures
        host_work_did(work_of(j), run_op(j), true),
{
    lemma_mem_step(j);
    reveal(host_work_did);
    if is_fill_at(j) {
        let (src, dst) = (name_slot(record_of(j)), writes_slot(j)->0);
        lemma_fill_slots(j);
        lemma_range(src);
        lemma_range(dst);
        lemma_bytes_in(j, src);
        lemma_bytes_in(j + 1, dst);
    } else {
        let k = outbox_of(record_of(j));
        lemma_range(k);
        lemma_bytes_in(j, k);
        assert(loads_of(j) =~= slot_bytes(k));
        assert(run_mem(j + 1).bytes =~= run_mem(j).bytes) by {
            assert forall|x: Addr| #[trigger]
                run_mem(j + 1).bytes.contains_key(x) == run_mem(j).bytes.contains_key(x) && run_mem(
                    j + 1,
                ).bytes[x] == run_mem(j).bytes[x] by {
                lemma_run_mem(j, x);
                lemma_run_mem(j + 1, x);
                assert(!stores_of(j).contains(x));
            }
        }
    }
}

/// The op of an entry of a host row did the entry's work, in the trace's memory.
proof fn lemma_did_there(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    x: DeviceId,
    n: int,
    i: int,
)
    requires
        runs_on(d) && run_like(r) && ran_fits(r, ran),
        is_host(d.devices, x) && 0 <= i < r.trace.ops.len() && logged(
            r.logs,
            x,
            n,
            op_ref(r.trace.ops[i]),
        ),
    ensures
        did_in_device_trace(r, ran, (x, n), i),
{
    let j = i as nat;
    lemma_op_done(i);
    lemma_op_event(j);
    lemma_event_at(j);
    lemma_like_entry(r, x, n, ref_of(j));
    assert(ran[(x, n)] == work_of(j)) by {
        reveal(ran_fits);
    }
    lemma_work_did(j);
    reveal(host_work_did);
}

/// **The host's work did to memory what the rows say**, also read on its own past.
pub proof fn lemma_memory_truthful(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        runs_on(d) && run_like(r) && ran_fits(r, ran),
    ensures
        host_memory_truthful(d, r, ran),
{
    if engine_duties(d, r) {
        lemma_back_to_back(d, r);
        lemma_in_order(d, r);
        lemma_in_events(d, r);
        assert forall|x: DeviceId, n: int, i: int|
            is_host(d.devices, x) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
                r.logs,
                x,
                n,
                op_ref(r.trace.ops[i]),
            ) && ran.contains_key((x, n)) implies did_in_device_trace(r, ran, (x, n), i) by {
            lemma_did_there(d, r, ran, x, n, i);
        }
        lemma_host_row_from_device_trace(d, r, ran);
    } else {
        reveal(host_memory_truthful);
    }
}

} // verus!

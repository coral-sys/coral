//! **The engine kept its duties in the run** (`lemma_duties`), and what the assumptions ask besides
//! holds too: every unit's facts, no race, one use of each host buffer, and the host's notes keep
//! to their events. All of it whether the weight lay there or not.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::plan::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::rules::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::run::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Arguments
/// The step's buffers.
proof fn lemma_places(b: BufferId)
    requires
        b.0 < 4,
    ensures
        buffer_bytes(args_here(), frame(), b) == byte_range(place(b.0), 4),
        buffer_bytes(args_here(), frame(), b) == range_of(b.0).addrs(),
        buffer_span(args_here(), frame(), frame().buffers[b]) == Some((0int, 4int)),
{
    assert(b == BufferId(b.0));
    lemma_buffer(args_here(), b.0);
}

/// The arguments fit the plan's frame.
pub(crate) proof fn lemma_args_fit()
    ensures
        args_ok(hosted_plan(), 0, args_here()),
        writes_apart(hosted_plan(), 0, args_here()),
{
    reveal(event_writes_buffer);
    let (f, args) = (frame(), args_here());
    assert(hosted_plan().plans[0].frame == f);
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies buffer_span(
        args,
        f,
        f.buffers[b],
    ) == Some((0int, 4int)) && buffer_bytes(args, f, b) == byte_range(place(b.0), 4) by {
        lemma_places(b);
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && b1
            != b2 implies buffer_bytes(args, f, b1).disjoint(buffer_bytes(args, f, b2)) by {
        assert(b1.0 != b2.0);
    }
    assert(writes_apart(hosted_plan(), 0, args)) by {
        reveal(writes_apart);
        reveal(unit_touches);
        assert forall|u: int, b1: BufferId, b2: BufferId|
            #![trigger events_write(contract_of(hosted_plan(), 0, u), b1), unit_touches(contract_of(hosted_plan(), 0, u), b2)]
            0 <= u < 4 && b1 != b2 && events_write(contract_of(hosted_plan(), 0, u), b1)
                && unit_touches(contract_of(hosted_plan(), 0, u), b2) implies buffer_bytes(
            args,
            f,
            b1,
        ).disjoint(buffer_bytes(args, f, b2)) by {
            lemma_units(u);
            assert(event_writes_buffer(event_at(u as nat), b1)) by {
                let r = choose|j: int, r: int|
                    0 <= j < 1 && 0 <= r < contract_of(hosted_plan(), 0, u).events[j].writes.len()
                        && cells_in(
                        #[trigger] contract_of(hosted_plan(), 0, u).events[j].writes[r].write_units,
                        b1,
                    );
                assert(cells_in(event_at(u as nat).writes[r.1].write_units, b1));
            }
            lemma_uses(u as nat, b1);
            lemma_uses(u as nat, b2);
            assert(f.buffers.contains_key(b1) && f.buffers.contains_key(b2));
        }
    }
}

/// Every byte of a buffer is where `place` says.
proof fn lemma_buffer_byte(b: BufferId, x: Addr)
    requires
        buffer_bytes(args_here(), frame(), b).contains(x),
    ensures
        b.0 < 4,
        byte_range(place(b.0), 4).contains(x),
{
    if b.0 < 4 {
        lemma_places(b);
    } else {
        assert(!args_here().base.contains_key(b));
    }
}

/// So the arguments of the step are right.
pub(crate) proof fn lemma_args(given: bool)
    ensures
        invocations_args_ok(hosted_plan(), run(given)),
{
    let (d, r, f) = (hosted_plan(), run(given), frame());
    assert(d.plans[0].frame == f);
    lemma_names(given);
    assert(addresses_apart(d, r)) by {
        reveal(addresses_apart);
        assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
            0 <= k < 1 && 0 <= k2 < 1 && #[trigger] buffer_bytes(
                r.invocations[k].args,
                d.plans[r.invocations[k].plan as int].frame,
                b,
            ).contains(x) && #[trigger] buffer_bytes(
                r.invocations[k2].args,
                d.plans[r.invocations[k2].plan as int].frame,
                b2,
            ).contains(y) && x.device != y.device implies x.offset != y.offset by {
            lemma_buffer_byte(b, x);
            lemma_buffer_byte(b2, y);
        }
    }
    assert(buffers_aligned_in_allocations(d, r)) by {
        reveal(buffers_aligned_in_allocations);
        reveal(bases_aligned);
        reveal(in_one_allocation);
        assert forall|k: int, b: BufferId|
            0 <= k < 1 && #[trigger] is_placed_device_buffer(d, r, k, b) implies in_one_allocation(
            r,
            args_here().base[b].device,
            args_here().base[b].offset,
            args_here().base[b].offset + 4,
        ) && buffer_span(args_here(), f, f.buffers[b]) == Some((0int, 4int)) by {
            lemma_places(b);
            assert(b.0 == 2);
            assert(r.given[0].0 == chip());
        }
    }
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        lemma_args_fit();
        assert forall|u: int| 0 <= u < 4 implies (#[trigger] r.invocations[k].units[u]).events.len()
            == contract_of(d, 0, u).events.len() by {
            lemma_units(u);
        }
    }
}

// ---------------------------------------------------------------- Slots
/// The bytes on the host that the upload uses are the slot.
proof fn lemma_slot(given: bool)
    ensures
        host_bytes(hosted_plan(), run(given), at(1)) == range_of(1).addrs(),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    assert(is_event(d, r, at(1)));
    lemma_units(1);
    reveal(host_bytes);
    lemma_uses(1, BufferId(1));
    lemma_places(BufferId(1));
    lemma_places(BufferId(2));
    assert forall|x: Addr|
        host_bytes(d, r, at(1)).contains(x) <==> range_of(1).addrs().contains(x) by {
        if host_bytes(d, r, at(1)).contains(x) {
            let b = choose|b: BufferId| #[trigger]
                event_touches(event_of(d, r, at(1)), b) && buffer_bytes(
                    args_here(),
                    frame(),
                    b,
                ).contains(x);
            lemma_uses(1, b);
            assert(b == BufferId(1) || b == BufferId(2));
        }
        if range_of(1).addrs().contains(x) {
            assert(event_touches(event_of(d, r, at(1)), BufferId(1)) && buffer_bytes(
                args_here(),
                frame(),
                BufferId(1),
            ).contains(x));
        }
    }
    assert(host_bytes(d, r, at(1)) =~= range_of(1).addrs());
}

/// The upload's entry knew that the fill had ended.
proof fn lemma_fill_known(given: bool)
    ensures
        knew_or_later(hosted_plan(), run(given), chip(), 0, at(0), host()),
{
    lemma_knows(given, chip(), 0, Know::Done(0, 0, at(0), host()));
    assert(knew_done(run(given), chip(), 0, at(0), host()));
    reveal(knew_or_later);
}

/// The slot was written before the upload alone, by the fill, whose end the upload's entry knew.
proof fn lemma_slots(given: bool)
    ensures
        slots_kept(hosted_plan(), run(given)),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    lemma_slot(given);
    assert forall|x: DeviceId, n: int| (x == host() || x == chip()) && 0 <= n < 2 implies (
    #[trigger] staged_at(r, x, n) <==> x == chip() && n == 0) by {
        assert(r.logs[x][n] == entry_at(stands_at(x, n)));
    }
    assert forall|e: EventRef| #[trigger]
        is_event(d, r, e) && e.unit != 0 implies event_write_bytes(d, r, e).disjoint(
        host_bytes(d, r, at(1)),
    ) by {
        lemma_written(given, e.unit as int);
        assert(e == at(e.unit as int));
    }
    lemma_fill_known(given);
    assert forall|y: DeviceId| #[trigger] parts(d, r, at(0)).contains(y) implies y == host() by {
        assert(is_event(d, r, at(0)));
    }
    assert forall|i: int| 0 <= i < 4 implies is_event(d, r, #[trigger] at(i)) && (is_upload(
        d,
        r,
        at(i),
    ) <==> i == 1) by {
        lemma_uploads(given, i);
    }
    assert(event_of(d, r, at(0)).launches.len() == 1) by {
        lemma_units(0);
    }
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) && ref_lt(e, at(1)) implies e == at(
        0,
    ) by {}
    reveal(slots_kept);
}

/// No upload sends back what a read-back left on the host.
pub(crate) proof fn lemma_none_kept(given: bool)
    ensures
        kept_uploads_ok(hosted_plan(), run(given)),
        forall|x: DeviceId, n: int, e: EventRef|
            !#[trigger] kept_upload(hosted_plan(), run(given), x, n, e),
{
    let (d, r) = (hosted_plan(), run(given));
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        reveal(kept_upload);
        if kept_upload(d, r, x, n, e) {
            let q = r.invocations[e.step as int].plan;
            let b = choose|b: BufferId| #[trigger]
                kept_source(d, q, b) && event_touches(event_of(d, r, e), b);
            lemma_no_kept_source(q, b);
        }
    }
    reveal(kept_uploads_ok);
}

// ---------------------------------------------------------------- Together
/// The host's log ran in order, and what an entry knew had ended.
proof fn lemma_host_order(given: bool)
    ensures
        ({
            let (d, r) = (hosted_plan(), run(given));
            host_order_ok(d, r) && host_waits_ran(d, r) && host_parts_logged(d, r)
        }),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    assert forall|i: int| 0 <= i < 4 implies (#[trigger] r.trace.ops[i]).unfinished == ISet::<
        DeviceId,
    >::empty() by {
        assert(moved_on(given).acts[i] == call(given, i));
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies (x == host() || x == chip()) && 0 <= n < 2 && e == at(
        e.unit as int,
    ) && e.unit < stands_at(x, n) && y == runs_on(e.unit) by {
        lemma_knows(given, x, n, Know::Done(0, 0, e, y));
    }
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
            knew_done(r, x, n, e, y) && is_host(d.devices, y) implies exists|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(y) by {
            assert(op_ref(r.trace.ops[e.unit as int]) == e);
        }
    }
    assert(host_waits_ran(d, r)) by {
        reveal(host_waits_ran);
        assert forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
            is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
                r.logs,
                h,
                n,
                e,
            ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(h) by {
            assert(e == at(0) && op_ref(r.trace.ops[0]) == e);
        }
    }
    reveal(host_parts_logged);
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            && is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) by {
        assert(op_ref(r.trace.ops[i]) == at(i) && is_event(d, r, at(i)));
        lemma_stands(given, i);
        assert(logged(r.logs, x, place_in_log(i), at(i)));
    }
}

/// Every op has its name, and every entry its op.
proof fn lemma_ops_named(given: bool)
    ensures
        ops_name_events(run(given)),
        early_parts_apart(hosted_plan(), run(given)),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
        assert forall|i: int| 0 <= i < 4 implies (#[trigger] r.trace.ops[i]).step == 0
            && r.trace.ops[i].unit == i && r.trace.ops[i].local == 0 by {
            assert(op_ref(r.trace.ops[i]) == at(i));
        }
    }
    reveal(early_parts_apart);
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(r.logs, (e, x)) implies op_present(r, e) by {
        reveal(part_logged);
        reveal(op_present);
        let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
        assert(op_ref(r.trace.ops[stands_at(x, n)]) == e);
    }
}

/// **The engine kept its duties in this run.**
pub(crate) proof fn lemma_duties(given: bool)
    ensures
        engine_duties(hosted_plan(), run(given)),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_sealed();
    lemma_args(given);
    lemma_entries(given);
    lemma_waits(given);
    lemma_orders(given);
    lemma_slots(given);
    lemma_none_kept(given);
    lemma_host_order(given);
    lemma_ops_named(given);
    assert(submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
    }
    lemma_param_facts(d, r);
    lemma_names(given);
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && !is_host(d.devices, x) && 0 <= n < r.logs[x].len() && !(
        r.logs[x][n] is Saw) implies entry_stream(#[trigger] r.logs[x][n]) == Some(0nat) by {
        assert(r.logs[x][n] == entry_at(stands_at(x, n)));
    }
    lemma_one_stream(d, r, 0);
}

/// Each unit asked no fact, and no two are without an order: so the assumptions speak of all four.
pub(crate) proof fn lemma_asked_of_all(given: bool)
    ensures
        entry_facts_hold_below(hosted_plan(), past_run(hosted_plan(), run(given)), 4),
        unordered_ops_apart_before(hosted_plan(), past_run(hosted_plan(), run(given)), 4),
{
    let (d, r) = (hosted_plan(), run(given));
    let p = past_run(d, r);
    lemma_names(given);
    assert forall|i: int| 0 <= i < 4 implies #[trigger] op_entry_facts_hold(d, p, i) by {
        assert(p.trace.ops[i] == past_op(d, r, i));
        assert(op_ref(r.trace.ops[i]) == at(i));
        lemma_units(i);
    }
    reveal(entry_facts_hold_below);
    assert forall|i: int, i2: int| 0 <= i < 4 && 0 <= i2 < 4 implies !#[trigger] ops_unordered(
        d,
        p,
        i,
        i2,
    ) by {
        lemma_order(given, i, i2);
        lemma_order(given, i2, i);
        lemma_past_hb(d, r, i, i2);
        lemma_past_hb(d, r, i2, i);
    }
    reveal(unordered_ops_apart_before);
}

/// The host's entries name its own events, and its notes keep to their views.
pub(crate) proof fn lemma_host_notes(given: bool)
    ensures
        host_entries_own(hosted_plan(), run(given)),
        host_works_in_views(hosted_plan(), run(given), host_ran()),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    reveal(host_entries_own);
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && host_ran().contains_key((h, n)) implies forall|m: Mem| #[trigger]
        work_in_views(
            host_ran()[(h, n)],
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            m,
        ) by {
        assert(op_ref(r.trace.ops[i]) == at(i) && i == 3 * n);
        lemma_units(i);
        assert forall|m: Mem| #[trigger]
            work_in_views(host_ran()[(h, n)], event_at(i as nat), args_here(), m) by {
            lemma_moves_here(m, i as nat);
            reveal(work_in_views);
        }
    }
    reveal(host_works_in_views);
}

/// The names of the sources are honest: one unit was given one source, which shares no byte with a
/// slot and which nothing writes.
pub(crate) proof fn lemma_source(given: bool)
    ensures
        names_honest(host_ran()) && sources_apart(host_ran()),
        source_contract_unwritten(hosted_plan(), run(given), fill_note(), 0),
{
    let (d, r) = (hosted_plan(), run(given));
    let p = past_run(d, r);
    lemma_names(given);
    reveal(names_honest);
    reveal(sources_apart);
    assert forall|j: int, a: Addr|
        0 <= j < r.trace.ops.len() && j != 0 && !hb(d, run_fences(r), r.trace, 0, j)
            && #[trigger] source_byte(fill_note(), a) is Some implies !(#[trigger] contract_writes(
        d,
        p,
        j,
    ).contains(a)) by {
        lemma_order(given, 0, j);
    }
    reveal(source_contract_unwritten);
}

} // verus!

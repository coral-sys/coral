//! The arguments, the slots and the rest of the duties, and all of it together (`example_run`).
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use crate::example::rules::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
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
/// Step `k`'s buffers.
proof fn lemma_places(k: int, b: BufferId)
    requires
        k == 0 || k == 1,
        b.0 < 5,
    ensures
        buffer_bytes(args_of(k), frame(), b) == byte_range(place(k, b.0), len_of(b.0)),
        buffer_span(args_of(k), frame(), frame().buffers[b]) == Some((0int, len_of(b.0) as int)),
{
    assert(b == BufferId(b.0));
    lemma_buffer(args_of(k), b.0);
}

/// The arguments of a step fit the plan's frame.
proof fn lemma_args_fit(k: int)
    requires
        k == 0 || k == 1,
    ensures
        args_ok(sealed_plan(), 0, args_of(k)),
        writes_apart(sealed_plan(), 0, args_of(k)),
{
    reveal(event_writes_buffer);
    let (f, args) = (frame(), args_of(k));
    assert(sealed_plan().plans[0].frame == f);
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies buffer_span(
        args,
        f,
        f.buffers[b],
    ) == Some((0int, len_of(b.0) as int)) && buffer_bytes(args, f, b) == byte_range(
        place(k, b.0),
        len_of(b.0),
    ) by {
        lemma_places(k, b);
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && b1
            != b2 implies buffer_bytes(args, f, b1).disjoint(buffer_bytes(args, f, b2)) by {
        assert(b1.0 != b2.0);
    }
    assert(writes_apart(sealed_plan(), 0, args)) by {
        reveal(writes_apart);
        reveal(unit_touches);
        assert forall|u: int, b1: BufferId, b2: BufferId|
            #![trigger events_write(contract_of(sealed_plan(), 0, u), b1), unit_touches(contract_of(sealed_plan(), 0, u), b2)]
            0 <= u < 3 && b1 != b2 && events_write(contract_of(sealed_plan(), 0, u), b1)
                && unit_touches(contract_of(sealed_plan(), 0, u), b2) implies buffer_bytes(
            args,
            f,
            b1,
        ).disjoint(buffer_bytes(args, f, b2)) by {
            lemma_units(u);
            assert(event_writes_buffer(event_at(u as nat), b1)) by {
                let r = choose|j: int, r: int|
                    0 <= j < 1 && 0 <= r < contract_of(sealed_plan(), 0, u).events[j].writes.len()
                        && cells_in(
                        #[trigger] contract_of(sealed_plan(), 0, u).events[j].writes[r].write_units,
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

/// Every byte of a buffer of a step is where `place` says.
proof fn lemma_buffer_byte(k: int, b: BufferId, x: Addr)
    requires
        k == 0 || k == 1,
        buffer_bytes(args_of(k), frame(), b).contains(x),
    ensures
        b.0 < 5,
        byte_range(place(k, b.0), len_of(b.0)).contains(x),
{
    if b.0 < 5 {
        lemma_places(k, b);
    } else {
        assert(!args_of(k).base.contains_key(b));
    }
}

/// No address number is used on two devices.
proof fn lemma_numbers()
    ensures
        addresses_apart(sealed_plan(), run()),
{
    let (d, r) = (sealed_plan(), run());
    assert(d.plans[0].frame == frame());
    reveal(addresses_apart);
    assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k < 2 && 0 <= k2 < 2 && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            r.invocations[k2].args,
            d.plans[r.invocations[k2].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device implies x.offset != y.offset by {
        assert(r.invocations[k] == step_at(k) && r.invocations[k2] == step_at(k2));
        lemma_buffer_byte(k, b, x);
        lemma_buffer_byte(k2, b2, y);
    }
}

/// The buffers on the device lie in what it gave, aligned.
proof fn lemma_given()
    ensures
        buffers_aligned_in_allocations(sealed_plan(), run()),
{
    let (d, r, f) = (sealed_plan(), run(), frame());
    assert(d.plans[0].frame == f);
    assert forall|k: int| 0 <= k < 2 implies #[trigger] r.invocations[k] == step_at(k) by {}
    reveal(buffers_aligned_in_allocations);
    reveal(bases_aligned);
    reveal(in_one_allocation);
    assert forall|k: int, b: BufferId|
        0 <= k < 2 && #[trigger] is_placed_device_buffer(d, r, k, b) implies in_one_allocation(
        r,
        args_of(k).base[b].device,
        args_of(k).base[b].offset,
        args_of(k).base[b].offset + len_of(b.0),
    ) && buffer_span(args_of(k), f, f.buffers[b]) == Some((0int, len_of(b.0) as int)) by {
        lemma_places(k, b);
        assert(b.0 < 3);
        assert(r.given[b.0 as int].0 == chip());
    }
}

/// So the arguments of both steps are right.
pub(crate) proof fn lemma_args()
    ensures
        invocations_args_ok(sealed_plan(), run()),
{
    let (d, r) = (sealed_plan(), run());
    lemma_numbers();
    lemma_given();
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        assert(r.invocations[k] == step_at(k));
        lemma_args_fit(k);
        assert forall|u: int| 0 <= u < 3 implies (#[trigger] r.invocations[k].units[u]).events.len()
            == contract_of(d, 0, u).events.len() by {
            lemma_units(u);
        }
    }
}

// ---------------------------------------------------------------- Slots
/// The bytes on the host that an upload uses are its step's slot.
proof fn lemma_slot(i: int, x: Addr)
    requires
        i == 0 || i == 3,
    ensures
        host_bytes(sealed_plan(), run(), at(i)).contains(x) <==> byte_range(
            place(i / 3, 3),
            8,
        ).contains(x),
{
    let (d, r) = (sealed_plan(), run());
    lemma_names();
    assert(is_event(d, r, at(i)));
    assert(r.invocations[i / 3] == step_at(i / 3));
    lemma_units(0);
    reveal(host_bytes);
    lemma_uses(0, BufferId(3));
    lemma_places(i / 3, BufferId(3));
    lemma_places(i / 3, BufferId(2));
    if host_bytes(d, r, at(i)).contains(x) {
        let b = choose|b: BufferId| #[trigger]
            event_touches(event_of(d, r, at(i)), b) && buffer_bytes(
                args_of(i / 3),
                frame(),
                b,
            ).contains(x);
        lemma_uses(0, b);
        assert(b == BufferId(2) || b == BufferId(3));
    }
    if byte_range(place(i / 3, 3), 8).contains(x) {
        assert(event_touches(event_of(d, r, at(i)), BufferId(3)) && buffer_bytes(
            args_of(i / 3),
            frame(),
            BufferId(3),
        ).contains(x));
    }
}

/// No call writes a slot.
proof fn lemma_slot_unwritten(i: int, i2: int)
    requires
        i == 0 || i == 3,
        0 <= i2 < 6,
    ensures
        event_write_bytes(sealed_plan(), run(), at(i2)).disjoint(
            host_bytes(sealed_plan(), run(), at(i)),
        ),
{
    let (d, r) = (sealed_plan(), run());
    lemma_written(i2);
    lemma_writes_at(r.invocations[i2 / 3].units[i2 % 3].events[0].m0, i2 / 3, (i2 % 3) as nat);
    assert forall|x: Addr| event_write_bytes(d, r, at(i2)).contains(x) implies !host_bytes(
        d,
        r,
        at(i),
    ).contains(x) by {
        lemma_slot(i, x);
    }
}

/// Each upload has a slot of its own.
proof fn lemma_two_slots()
    ensures
        host_bytes(sealed_plan(), run(), at(0)).disjoint(host_bytes(sealed_plan(), run(), at(3))),
{
    let (d, r) = (sealed_plan(), run());
    assert forall|x: Addr| host_bytes(d, r, at(0)).contains(x) implies !host_bytes(
        d,
        r,
        at(3),
    ).contains(x) by {
        lemma_slot(0, x);
        lemma_slot(3, x);
    }
}

/// So no slot is used again before its upload has ended.
proof fn lemma_slots()
    ensures
        slots_kept(sealed_plan(), run()),
{
    let (d, r) = (sealed_plan(), run());
    lemma_names();
    assert forall|n: int| 0 <= n < 6 implies (#[trigger] staged_at(r, chip(), n) <==> n == 0 || n
        == 3) by {
        assert(r.logs[chip()][n] == entry_at(n));
    }
    assert forall|i: int, i2: int| (i == 0 || i == 3) && 0 <= i2 < 6 implies (
    #[trigger] event_write_bytes(d, r, at(i2))).disjoint(#[trigger] host_bytes(d, r, at(i))) by {
        lemma_slot_unwritten(i, i2);
    }
    lemma_two_slots();
    assert forall|i: int| 0 <= i < 6 implies (is_upload(d, r, #[trigger] at(i)) <==> i == 0 || i
        == 3) by {
        lemma_uploads(i);
    }
    assert(!ref_lt(at(0), at(0)) && !ref_lt(at(3), at(3)) && !ref_lt(at(3), at(0)));
    reveal(slots_kept);
}

/// No upload sends back what a read left on the host: the one buffer that a read fills there has
/// another size than the slot.
proof fn lemma_none_kept()
    ensures
        kept_uploads_ok(sealed_plan(), run()),
{
    let (d, r, f) = (sealed_plan(), run(), frame());
    lemma_names();
    lemma_args_fit(0);
    reveal(kept_uploads_ok);
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        reveal(kept_upload);
        if kept_upload(d, r, x, n, e) {
            assert(r.invocations[e.step as int] == step_at(e.step as int));
            let b = choose|b: BufferId| #[trigger]
                kept_source(d, 0, b) && event_touches(event_of(d, r, e), b);
            reveal(kept_source);
            let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, 0, b, s);
            reveal(copies_fit);
            lemma_host_buffer(b, s.dev, false);
            assert(s.q == 0);
            lemma_host_buffer(s.b, s.dev, true);
            reveal(same_size);
            let a = args_of(0);
            assert(args_ok(d, 0, a) && args_ok(d, s.q, a));
            lemma_places(0, BufferId(3));
            lemma_places(0, BufferId(4));
        }
    }
}

/// Of the buffers on the host the read alone fills one, the outbox.
proof fn lemma_host_buffer(b: BufferId, dev: DeviceId, out: bool)
    requires
        copies_only(sealed_plan(), 0, b, dev, out),
    ensures
        b == if out {
            BufferId(4)
        } else {
            BufferId(3)
        },
{
    reveal(copies_only);
    let d = sealed_plan();
    let (u, j) = choose|u: int, j: int| #[trigger] names_host_buffer(d, 0, u, j, b);
    assert(names_host_buffer(d, 0, u, j, b));
    reveal(names_host_buffer);
    lemma_units(u);
    lemma_uses(u as nat, b);
    assert(b.0 < 5 && buffer_device(frame(), b) == home(b.0));
    assert(b == BufferId(b.0));
}

// ---------------------------------------------------------------- Together
/// The rules about names and about host work, of which there is none.
proof fn lemma_rest()
    ensures
        ({
            let (d, r) = (sealed_plan(), run());
            host_order_ok(d, r) && host_waits_ran(d, r) && host_parts_logged(d, r)
                && ops_name_events(r) && early_parts_apart(d, r)
        }),
{
    let (d, r) = (sealed_plan(), run());
    lemma_names();
    assert forall|k: int| 0 <= k < 2 implies #[trigger] r.invocations[k] == step_at(k) by {}
    reveal(knew_done);
    reveal(host_order_ok);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
        assert forall|i: int| 0 <= i < 6 implies (#[trigger] r.trace.ops[i]).step == i / 3
            && r.trace.ops[i].unit == i % 3 && r.trace.ops[i].local == 0 by {
            assert(op_ref(r.trace.ops[i]) == at(i));
        }
    }
    assert(early_parts_apart(d, r)) by {
        reveal(early_parts_apart);
        assert forall|e: EventRef, x: DeviceId| #[trigger]
            part_logged(r.logs, (e, x)) implies op_present(r, e) by {
            reveal(part_logged);
            reveal(op_present);
            let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
            assert(op_ref(r.trace.ops[n]) == e);
        }
    }
}

/// **The engine kept its duties in this run.**
pub(crate) proof fn lemma_duties()
    ensures
        engine_duties(sealed_plan(), run()),
{
    let (d, r) = (sealed_plan(), run());
    lemma_sealed();
    lemma_args();
    lemma_entries();
    lemma_orders();
    lemma_slots();
    lemma_none_kept();
    lemma_rest();
    assert(submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
    }
    lemma_param_facts(d, r);
    lemma_names();
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && !is_host(d.devices, x) && 0 <= n < r.logs[x].len() && !(
        r.logs[x][n] is Saw) implies entry_stream(#[trigger] r.logs[x][n]) == Some(0nat) by {
        assert(r.logs[x][n] == entry_at(n));
    }
    lemma_one_stream(d, r, 0);
}

/// Each call's facts about whole numbers held, and no two calls are without an order: so
/// `device_safe` speaks of all six.
proof fn lemma_asked_of_all()
    ensures
        entry_facts_hold_below(sealed_plan(), past_run(sealed_plan(), run()), 6),
        unordered_ops_apart_before(sealed_plan(), past_run(sealed_plan(), run()), 6),
{
    let (d, r) = (sealed_plan(), run());
    let p = past_run(d, r);
    lemma_names();
    assert forall|i: int| 0 <= i < 6 implies #[trigger] op_entry_facts_hold(d, p, i) by {
        assert(p.trace.ops[i] == past_op(d, r, i));
        assert(op_ref(r.trace.ops[i]) == at(i));
        lemma_units(i % 3);
    }
    reveal(entry_facts_hold_below);
    assert forall|i: int, i2: int| 0 <= i < 6 && 0 <= i2 < 6 implies !#[trigger] ops_unordered(
        d,
        p,
        i,
        i2,
    ) by {
        lemma_order(i, i2);
        lemma_order(i2, i);
        lemma_past_hb(d, r, i, i2);
        lemma_past_hb(d, r, i2, i);
    }
    reveal(unordered_ops_apart_before);
}

/// **The six assumptions about the device are met by a run at which they are asked.** The engine
/// kept its duties, the history is right, every call's facts held and no two calls race; and the
/// assumptions follow from the history by `theorem_device_assumptions`. So they can be true of a
/// run together with what they presuppose.
pub(crate) proof fn example_run()
    ensures
        engine_duties(sealed_plan(), run()),
        history_right(sealed_plan(), run(), two_steps(), chip(), |x: DeviceId, n: int| n),
        entry_facts_hold_below(sealed_plan(), past_run(sealed_plan(), run()), 6),
        unordered_ops_apart_before(sealed_plan(), past_run(sealed_plan(), run()), 6),
        knew_done(run(), chip(), 3, at(0), chip()),
        device_trace_wf_ok(sealed_plan(), run()),
        device_ran_logged_calls(sealed_plan(), run()),
        device_respects_waits(sealed_plan(), run()),
        completion_reports_truthful(sealed_plan(), run()),
        device_safe(sealed_plan(), run()),
        device_trace_logged(sealed_plan(), run()),
{
    lemma_names();
    assert(knew(run(), chip(), 3, Know::Done(run().sid, 0, at(0), chip())));
    assert(knew_done(run(), chip(), 3, at(0), chip())) by {
        reveal(knew_done);
    }
    lemma_duties();
    lemma_history_right();
    lemma_asked_of_all();
    theorem_device_assumptions(sealed_plan(), run(), two_steps(), chip(), |x: DeviceId, n: int| n);
}

} // verus!

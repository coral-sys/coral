//! **What the devices and the host did, asked of this run**: the conditions that the assumptions
//! ask first, each of them true here (`lemma_device_duties`, `lemma_host_conditions`), and then
//! what each of the ten says (`lemma_execution`, `lemma_kernels`).
use crate::{data::*, events::*, order::*, run::*, seal::*, units::*, views::*};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::host::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::{
    log_rules,
    rows::{dones_ran, in_ref_order, op_stayed, order_facts, past_work_asked, received, stayed_in},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::on_past::did_in_device_trace;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lemma_device_trace_wf;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Arguments
/// **The arguments fit every plan**: each buffer has its place, on its own row, and no two share a
/// byte.
proof fn lemma_args_fit(q: nat)
    requires
        q < n_plans(),
    ensures
        args_ok(deployment(), q, args()) && writes_apart(deployment(), q, args()),
        forall|b: BufferId|
            b.0 < n_buffers() ==> #[trigger] buffer_bytes(args(), frame(), b) == byte_range(
                start(b.0),
                size(b.0),
            ),
{
    let (d, f, a) = (deployment(), frame(), args());
    assert forall|b: BufferId| b.0 < n_buffers() implies #[trigger] buffer_bytes(a, f, b)
        == byte_range(start(b.0), size(b.0)) && buffer_span(a, f, f.buffers[b]) == Some(
        (0int, size(b.0) as int),
    ) by {
        lemma_span(a, b.0);
    }
    assert forall|b1: BufferId, b2: BufferId|
        b1.0 < n_buffers() && b2.0 < n_buffers() && b1 != b2 implies (#[trigger] buffer_bytes(
        a,
        f,
        b1,
    )).disjoint(#[trigger] buffer_bytes(a, f, b2)) by {}
    reveal(writes_apart);
    assert forall|u: int, b1: BufferId, b2: BufferId|
        #![trigger events_write(contract_of(d, q, u), b1), unit_touches(contract_of(d, q, u), b2)]
        0 <= u < d.plans[q as int].units.len() && b1 != b2 && events_write(contract_of(d, q, u), b1)
            && unit_touches(contract_of(d, q, u), b2) implies buffer_bytes(a, f, b1).disjoint(
        buffer_bytes(a, f, b2),
    ) by {
        lemma_unit(q, u);
        let c = call_no(q, u as nat);
        lemma_touches(c, b1);
        lemma_touches(c, b2);
        reveal(unit_touches);
        lemma_uses(c, b1.0);
        lemma_uses(c, b2.0);
    }
}

/// **The arguments of the records are right**, one byte has one name, and the GPU's buffers lie in
/// the memory that it gave.
pub proof fn lemma_arguments()
    ensures
        invocations_args_ok(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_ops();
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        lemma_args_fit(k as nat);
        assert forall|u: int| 0 <= u < r.invocations[k].units.len() implies (
        #[trigger] r.invocations[k].units[u]).events.len() == contract_of(
            d,
            r.invocations[k].plan,
            u,
        ).events.len() by {
            lemma_unit(k as nat, u);
        }
    }
    lemma_addresses();
    lemma_given();
}

/// One byte has one name: the GPU's buffers and the host's have no address number in common.
proof fn lemma_addresses()
    ensures
        addresses_apart(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    assert(addresses_apart(d, r)) by {
        reveal(addresses_apart);
        assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
            0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len()
                && #[trigger] buffer_bytes(
                r.invocations[k].args,
                d.plans[r.invocations[k].plan as int].frame,
                b,
            ).contains(x) && #[trigger] buffer_bytes(
                r.invocations[k2].args,
                d.plans[r.invocations[k2].plan as int].frame,
                b2,
            ).contains(y) && x.device != y.device implies x.offset != y.offset by {
            lemma_in_frame(b, x);
            lemma_in_frame(b2, y);
        }
    }
}

/// The GPU's buffers lie in the memory that it gave.
proof fn lemma_given()
    ensures
        buffers_aligned_in_allocations(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    assert(buffers_aligned_in_allocations(d, r)) by {
        reveal(buffers_aligned_in_allocations);
        reveal(bases_aligned);
        reveal(in_one_allocation);
        assert forall|k: int, b: BufferId|
            0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) implies {
            let f = d.plans[r.invocations[k].plan as int].frame;
            let a = r.invocations[k].args;
            let (lo, hi) = buffer_span(a, f, f.buffers[b])->Some_0;
            in_one_allocation(r, a.base[b].device, a.base[b].offset, a.base[b].offset + (hi - lo))
        } by {
            lemma_span(args(), b.0);
            assert(BufferId(b.0) == b);
            assert(b.0 != 8);
            assert(r.given[0].0 == gpu());
        }
    }
}

/// A byte of a buffer of the frame.
proof fn lemma_in_frame(b: BufferId, x: Addr)
    requires
        buffer_bytes(args(), frame(), b).contains(x),
    ensures
        b.0 < n_buffers() && in_buffer(x, b.0),
{
    lemma_span(args(), b.0);
}

// ---------------------------------------------------------------- Conditions
/// **What every assumption about bytes asks of us holds.**
pub proof fn lemma_device_duties()
    ensures
        engine_duties(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_rules();
    lemma_arguments();
    lemma_sealed();
    lemma_op(0);
    assert(collective_facts_hold(d, r)) by {
        reveal(collective_facts_hold);
        assert forall|k: int, u: int, j: int|
            0 <= k < r.invocations.len() && #[trigger] plan_event(
                d,
                r.invocations[k].plan,
                u,
                j,
            ) implies contract_of(d, r.invocations[k].plan, u).events[j].launches.len() == 1 by {
            lemma_plan_event(k as nat, u, j);
        }
    }
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && !is_host(d.devices, x) && 0 <= n
            < r.logs[x].len() implies entry_stream(#[trigger] r.logs[x][n]) == Some(0nat) by {
        lemma_logs();
    }
    coral_theorems::execution::run::past_run::lemma_one_stream(d, r, 0);
}

/// The memory that the operations before `n` left, all of which happen before it, is the trace's.
proof fn lemma_past_mem(n: int, k: int)
    requires
        0 <= k <= n < n_calls(),
    ensures
        past_mem_of_ops_below(deployment(), run(), n, k) == mem(k as nat),
    decreases k,
{
    if k > 0 {
        lemma_past_mem(n, k - 1);
        lemma_before(k - 1, n);
        lemma_op((k - 1) as nat);
        lemma_event((k - 1) as nat);
    }
}

/// **Each operation read on its own past is the operation as the trace has it**, since nothing
/// overlaps.
pub proof fn lemma_past()
    ensures
        past_run(deployment(), run()) == run(),
{
    let (d, r) = (deployment(), run());
    lemma_op(0);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] past_op(d, r, i)
        == r.trace.ops[i] by {
        lemma_op(i as nat);
        lemma_past_mem(i, i);
        lemma_event(i as nat);
    }
    assert(past_run(d, r).trace.ops =~= r.trace.ops);
}

/// **No call has a false integer fact, and no two calls race**: any two are ordered.
pub proof fn lemma_apart()
    ensures
        forall|n: int| #[trigger] entry_facts_hold_below(deployment(), run(), n) || n > n_calls(),
        forall|n: int| #[trigger] unordered_ops_apart_before(deployment(), run(), n),
{
    let (d, r) = (deployment(), run());
    lemma_op(0);
    reveal(entry_facts_hold_below);
    reveal(unordered_ops_apart_before);
    assert forall|i: int| 0 <= i < n_calls() implies #[trigger] op_entry_facts_hold(d, r, i) by {
        lemma_op(i as nat);
        lemma_no_facts(i as nat, mem(i as nat), args());
    }
    assert forall|i: int, i2: int|
        0 <= i < n_calls() && 0 <= i2 < n_calls() implies !#[trigger] ops_unordered(
        d,
        r,
        i,
        i2,
    ) by {
        if i < i2 {
            lemma_before(i, i2);
        } else if i2 < i {
            lemma_before(i2, i);
        }
    }
}

/// The host's one piece of work is its read, of the last operation.
proof fn lemma_host_work(x: DeviceId, n: int)
    requires
        host_ran().contains_key((x, n)),
    ensures
        x == host() && n == 0 && host_ran()[(x, n)] == read_token(),
        read_token()->Read_src.addrs() == byte_range(start(8), 1),
{
}

/// No work of the host names a source, and each has the size of a unit.
proof fn lemma_host_names()
    ensures
        names_honest(host_ran()) && sources_apart(host_ran()),
{
    reveal(names_honest);
    reveal(sources_apart);
    assert forall|k: (DeviceId, int), a: Addr|
        host_ran().contains_key(k) implies #[trigger] source_byte(host_ran()[k], a) is None
        && unit_sized(host_ran()[k]) by {
        lemma_host_work(k.0, k.1);
    }
    assert forall|k: (DeviceId, int)| #[trigger] host_ran().contains_key(k) implies unit_sized(
        host_ran()[k],
    ) by {
        lemma_host_work(k.0, k.1);
    }
}

/// The read keeps to the bytes that its event names, whatever the memory.
proof fn lemma_host_read_in_views(m: Mem)
    ensures
        work_in_views(read_token(), call(6), args(), m),
{
    reveal(work_in_views);
    assert(placed(args()));
    lemma_op(6);
    lemma_event_bytes(6, m, args());
    assert(read_token()->Read_src.addrs() == byte_range(start(8), 1));
    assert(read_at(6, 0).buf == 8 && args().base[BufferId(8)] == start(8));
    assert(bytes_of(args(), read_at(6, 0).buf) == byte_range(start(8), 1));
}

/// Each entry of the host's log is its own event.
proof fn lemma_host_entries()
    ensures
        host_entries_own(deployment(), run()),
{
    lemma_op(6);
    lemma_ops();
    lemma_logs();
    reveal(host_entries_own);
    assert(op_of(ref_of(6)) == 6);
}

/// The host's work keeps to the bytes that its events name.
proof fn lemma_host_works()
    ensures
        host_works_in_views(deployment(), run(), host_ran()),
{
    let (d, r) = (deployment(), run());
    lemma_op(6);
    lemma_ops();
    lemma_logs();
    assert(op_of(ref_of(6)) == 6);
    reveal(host_works_in_views);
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
        assert(i == 6);
        lemma_host_work(h, n);
        assert forall|m: Mem| #[trigger] work_in_views(read_token(), call(6), args(), m) by {
            lemma_host_read_in_views(m);
        }
    }
}

/// **What the assumptions ask of the host's work holds**: each entry of the host's log is its own
/// event, and the work kept to the bytes that the event names. No work names a source.
pub proof fn lemma_host_conditions()
    ensures
        host_entries_own(deployment(), run()) && host_works_in_views(
            deployment(),
            run(),
            host_ran(),
        ),
        names_honest(host_ran()) && sources_apart(host_ran()),
{
    lemma_host_entries();
    lemma_host_works();
    lemma_host_names();
}

// ---------------------------------------------------------------- What the ten say
/// The trace runs back to back, and each operation changed its own bytes alone.
proof fn lemma_device_trace()
    ensures
        device_trace_wf_ok(deployment(), run()) && back_to_back(deployment(), run())
            && host_back_to_back(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_ops();
    assert forall|i: nat| i < n_calls() implies same_outside(
        mem(i),
        mem(i + 1),
        (#[trigger] event(i)).stores,
    ) by {
        lemma_event(i);
    }
    reveal(back_to_back);
    reveal(host_back_to_back);
    reveal(unfinished_in_parts);
}

/// Each operation is what the log of its row says, and no upload is there.
proof fn lemma_logged_ops()
    ensures
        device_ran_logged_calls(deployment(), run()) && device_trace_logged(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_ops();
    lemma_parts_logged();
    assert forall|i: int, x: DeviceId|
        0 <= i < n_calls() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
            x,
        ) implies entry_ran(d, r, x, entry_no(i as nat), r.trace.ops[i]) by {
        let j = i as nat;
        lemma_op(j);
        lemma_sent(j);
        lemma_one_launch(j);
        reveal(entry_ran);
        reveal(calls_match_launches);
        reveal(calls_received);
    }
    assert forall|i: int| 0 <= i < n_calls() implies staged_op_ok(#[trigger] r.trace.ops[i]) by {
        reveal(staged_partial_ok);
        reveal(staged_ok);
    }
    reveal(device_trace_logged);
    reveal(op_logged);
    assert forall|i: int| 0 <= i < n_calls() implies #[trigger] op_logged(r, i) by {
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(row_of(i as nat)));
    }
}

/// Operation `i` has one launch and kept to its event.
proof fn lemma_op_safe(i: int)
    requires
        0 <= i < n_calls(),
    ensures
        ev_of(deployment(), run(), i).launches.len() == 1 && op_event_ok(deployment(), run(), i)
            && collective_on_participants(deployment(), run(), i),
{
    let c = i as nat;
    lemma_op(c);
    lemma_launch(c);
    lemma_event(c);
    lemma_no_facts(c, mem(c), args());
    lemma_no_facts(c, mem(c + 1), args());
    reveal(collective_on_participants);
}

/// An operation of one launch has one part, all of it.
proof fn lemma_one_part(i: int, x: DeviceId)
    requires
        0 <= i < n_calls(),
    ensures
        part_run(deployment(), run(), i, x) == run(),
{
    lemma_op_safe(i);
    let ops = run().trace.ops;
    lemma_op(i as nat);
    assert(ops.update(i, ops[i]) =~= ops);
}

/// **Each call kept to the bytes of its contract.**
proof fn lemma_safe()
    ensures
        device_safe(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_past();
    lemma_op(0);
    reveal(device_safe);
    assert forall|i: int, x: DeviceId| 0 <= i < n_calls() implies #[trigger] part_run(d, r, i, x)
        == r && op_event_ok(d, r, i) by {
        lemma_one_part(i, x);
        lemma_op_safe(i);
    }
    assert forall|i: int| 0 <= i < n_calls() implies #[trigger] collective_on_participants(
        d,
        r,
        i,
    ) by {
        lemma_op_safe(i);
    }
}

/// The host's one piece of work, the read of the token, did to memory what the last operation did.
proof fn lemma_read_did(named: bool)
    ensures
        host_work_did(read_token(), op(6), named),
{
    lemma_host_work(host(), 0);
    lemma_event(6);
    lemma_byte(6, 8, 0);
    reveal(host_work_did);
    reveal(holds_at);
}

/// **The host's row ran what its log says, in order.**
proof fn lemma_host_thread()
    ensures
        host_thread_logged(deployment(), run(), host_ran()),
{
    lemma_plans();
    lemma_host_rules();
    lemma_ops();
    lemma_parts_logged();
    reveal(host_thread_logged);
    assert forall|h: DeviceId, i: int|
        is_host(deployment().devices, h) && 0 <= i < n_calls() && #[trigger] parts(
            deployment(),
            run(),
            op_ref(run().trace.ops[i]),
        ).contains(h) implies logged(run().logs, h, 0, op_ref(run().trace.ops[i]))
        && host_ran().contains_key((h, 0int)) by {}
}

/// **The host's read returned what the copy had left.**
proof fn lemma_host_memory()
    ensures
        host_memory_truthful(deployment(), run(), host_ran()),
{
    lemma_plans();
    let (d, r) = (deployment(), run());
    lemma_past();
    lemma_device_trace();
    lemma_ops();
    lemma_logs();
    reveal(host_memory_truthful);
    assert forall|h: DeviceId, e: int, i: int, n: int|
        is_host(d.devices, h) && #[trigger] part_before(d, r, i, h, n) && #[trigger] logged(
            r.logs,
            h,
            e,
            op_ref(r.trace.ops[i]),
        ) && host_ran().contains_key((h, e)) implies host_work_did(
        host_ran()[(h, e)],
        past_run(d, r).trace.ops[i],
        names_honest(host_ran()) && source_contract_unwritten(d, r, host_ran()[(h, e)], i)
            && sources_apart(host_ran()),
    ) by {
        assert(i == 6 && e == 0);
        lemma_read_did(
            names_honest(host_ran()) && source_contract_unwritten(d, r, host_ran()[(h, e)], i)
                && sources_apart(host_ran()),
        );
    }
}

/// The host's log has the read, as its first entry.
proof fn lemma_read_logged()
    ensures
        logged(run().logs, host(), 0, op_ref(run().trace.ops[6])),
        host_ran().contains_key((host(), 0int)),
        part_before(deployment(), run(), 6, host(), 7),
{
    lemma_op(6);
    lemma_ops();
    lemma_parts_logged();
    assert(row_of(6) == host() && entry_no(6) == 0);
    assert(parts(deployment(), run(), op_ref(run().trace.ops[6])).contains(host()));
}

/// The trace is well formed.
proof fn lemma_trace_wf()
    ensures
        device_trace_wf(run().trace),
{
    lemma_device_trace();
    lemma_device_trace_wf(deployment(), run());
}

/// The rules of the logs, as the session names them.
proof fn lemma_log_rules()
    ensures
        log_rules(deployment(), run()) && tokens_ok(run()) && ops_name_events(run()),
{
    lemma_rules();
    reveal(submission_prefix_rules);
}

/// The operation that a name of the run names is in the trace.
proof fn lemma_present(e: EventRef)
    requires
        op_of(e) < n_calls() && e == ref_of(op_of(e)),
    ensures
        op_present(run(), e),
{
    lemma_ops();
    reveal(op_present);
    let j = op_of(e) as int;
    assert(op_ref(run().trace.ops[j]) == ref_of(j as nat));
}

/// The operations stand in the order of their names, and each ended.
proof fn lemma_in_ref_order()
    ensures
        in_ref_order(run()),
{
    lemma_ops();
    reveal(in_ref_order);
}

/// What the host saw done, and what it logged, ran.
proof fn lemma_dones_ran()
    ensures
        dones_ran(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_logs();
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies op_present(r, e) by {
        lemma_present(e);
    }
    assert forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) implies op_present(r, e) by {
        lemma_present(e);
    }
    reveal(dones_ran);
}

/// Which operation of the trace has the name `e`.
proof fn lemma_op_of_name(e: EventRef) -> (j: int)
    requires
        op_present(run(), e),
    ensures
        0 <= j < n_calls() && run().trace.ops.len() == n_calls() && op_ref(run().trace.ops[j]) == e,
{
    let r = run();
    reveal(op_present);
    let j = choose|j: int| 0 <= j < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[j]) == e;
    assert(r.trace.ops.len() == n_calls()) by {
        lemma_ops();
    }
    j
}

/// Each part of an operation of the trace is in the log of its row.
proof fn lemma_part_logged(e: EventRef, w: DeviceId)
    requires
        op_present(run(), e) && parts(deployment(), run(), e).contains(w),
    ensures
        part_logged(run().logs, (e, w)),
{
    let j = lemma_op_of_name(e);
    lemma_parts_logged();
    let p: Part = (e, w);
    reveal(part_logged);
    assert(logged(run().logs, p.1, entry_no(j as nat), p.0));
    assert(part_logged(run().logs, p));
}

/// The logs and the order are as the session's serial run has them.
proof fn lemma_order_is_right()
    ensures
        order_facts(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_log_rules();
    lemma_execution();
    lemma_trace_wf();
    lemma_in_ref_order();
    lemma_dones_ran();
    assert forall|e: EventRef, w: DeviceId|
        op_present(r, e) && #[trigger] parts(d, r, e).contains(w) implies part_logged(
        r.logs,
        (e, w),
    ) by {
        lemma_part_logged(e, w);
    }
    reveal(order_facts);
}

/// Each operation ran its entry of the log, and nothing was staged.
proof fn lemma_received()
    ensures
        received(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_logged_ops();
    lemma_rules();
    lemma_arguments();
    lemma_sealed();
    lemma_ops();
    assert forall|i: int| 0 <= i < n_calls() implies staged_op_ok(#[trigger] r.trace.ops[i]) by {
        reveal(staged_partial_ok);
        reveal(staged_ok);
    }
    reveal(received);
}

/// Each operation kept to its event.
proof fn lemma_stayed()
    ensures
        stayed_in(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_ops();
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_stayed(d, r, i) by {
        lemma_op_safe(i);
    }
    reveal(stayed_in);
}

/// The read did its work in the trace's memory, whatever is said of its source, since it names
/// none.
proof fn lemma_read_did_there()
    ensures
        did_in_device_trace(run(), host_ran(), (host(), 0int), 6),
{
    lemma_ops();
    lemma_read_logged();
    lemma_host_work(host(), 0);
    lemma_read_did(true);
    lemma_read_did(false);
}

/// The past of each operation is the trace's memory, no call has a false fact, and no two race.
proof fn lemma_cut_is_whole()
    ensures
        entry_facts_hold_below(deployment(), past_run(deployment(), run()), 7),
        unordered_ops_apart_before(deployment(), past_run(deployment(), run()), 7),
{
    lemma_past();
    lemma_apart();
}

/// **The host's read is a host op as the session's serial run has them** (`past_work_asked`), at
/// the end of the trace. So what the session's lemma on host work asks holds together, which is
/// more than the solver finds alone.
proof fn lemma_read_is_asked()
    ensures
        past_work_asked(deployment(), run(), host_ran(), (host(), 0int), 6, 7),
{
    lemma_order_is_right();
    lemma_received();
    lemma_stayed();
    lemma_device_duties();
    lemma_host_works();
    lemma_read_logged();
    lemma_cut_is_whole();
    lemma_read_did_there();
    assert(is_host(deployment().devices, host())) by {
        lemma_plans();
    }
    reveal(past_work_asked);
}

/// **`kept_slots_truthful` asks nothing here**: no operation uploads anything.
proof fn lemma_no_slot()
    ensures
        kept_slots_truthful(deployment(), run(), host_ran()),
{
    let (d, r) = (deployment(), run());
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        reveal(kept_upload);
        if kept_upload(d, r, x, n, e) {
            lemma_no_upload(e);
        }
    }
    reveal(kept_slots_truthful);
}

/// **The nine assumptions of how the devices and the host ran hold of the run.**
pub proof fn lemma_execution()
    ensures
        device_trace_wf_ok(deployment(), run()) && device_ran_logged_calls(deployment(), run())
            && device_respects_waits(deployment(), run()),
        completion_reports_truthful(deployment(), run()) && device_safe(deployment(), run())
            && device_trace_logged(deployment(), run()),
        host_thread_logged(deployment(), run(), host_ran()) && host_memory_truthful(
            deployment(),
            run(),
            host_ran(),
        ),
        kept_slots_truthful(deployment(), run(), host_ran()),
{
    lemma_device_trace();
    lemma_logged_ops();
    lemma_true_order();
    lemma_device_order();
    lemma_safe();
    lemma_host_thread();
    lemma_host_memory();
    lemma_no_slot();
}

/// **And the kernels' assumption holds**: every unit kept to its bytes and copied exactly.
pub proof fn lemma_kernels()
    ensures
        device_ok(sem(), deployment(), run()) && kernel_units_ok(sem(), deployment(), run()),
{
    lemma_plans();
    let (d, r) = (deployment(), run());
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies meets(
        contract_of(d, r.invocations[k].plan, u),
        sem(),
        #[trigger] r.invocations[k].units[u],
    ) by {
        lemma_units_met(k, u);
    }
    coral_theorems::execution::run::run_miss::lemma_all_meet_units(sem(), d, r);
}

} // verus!

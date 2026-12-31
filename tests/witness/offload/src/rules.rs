//! The duties of the engine, all of them (`engine_duties`): the rules over the log, the records'
//! arguments, the sealed plans, and what may stand on the queue of the copies.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::order::*;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::sealed::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_param_facts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The event's one launch is on the card.
pub proof fn lemma_one_launch(q: int)
    requires
        0 <= q < 6,
    ensures
        launches_on(event_at(q).launches, card()) == seq![0int],
{
    let ls = event_at(q).launches;
    lemma_plan(q);
    let s = Seq::new(ls.len(), |i: int| i);
    let on = |i: int| ls[i].device == card();
    reveal_with_fuel(Seq::filter, 2);
    assert(s.drop_last() =~= Seq::<int>::empty());
    assert(s.last() == 0 && on(0));
    assert(s.filter(on) =~= seq![0int]);
}

/// What launch `k` receives are the words of its call, and they fit.
proof fn lemma_call_words(k: int)
    requires
        0 <= k < 6,
    ensures
        received(event_at(k).launches[0], args(), did(k).m0) == call_of(k).words,
        slot_words_valid(call_of(k).words),
{
    let (l, m, ws) = (event_at(k).launches[0], did(k).m0, call_of(k).words);
    lemma_plan(k);
    lemma_const_linear(m, args(), Seq::empty(), 0);
    lemma_const_linear(m, args(), Seq::empty(), 1);
    assert(received(l, args(), m) =~= ws) by {
        reveal(received);
    }
    assert(slot_words_valid(ws)) by {
        reveal(slot_words_valid);
        reveal(slot_word_valid);
        assert(slot_word_valid(ws[0]) && slot_word_valid(ws[1]) && slot_word_valid(ws[2]));
    }
}

/// Its grid and its block are those of the call.
proof fn lemma_call_dims(k: int)
    requires
        0 <= k < 6,
    ensures
        dims_eval(did(k).m0, args(), event_at(k).launches[0].grid, call_of(k).grid),
        dims_eval(did(k).m0, args(), event_at(k).launches[0].block, call_of(k).block),
{
    lemma_plan(k);
    lemma_const_linear(did(k).m0, args(), Seq::empty(), 1);
}

/// So the call is the one that the launch asks for.
proof fn lemma_call_matches(k: int)
    requires
        0 <= k < 6,
    ensures
        sent_matches(offload(), page_run(), ref_of(k), 0, call_of(k)),
{
    lemma_ref(k);
    lemma_plan(k);
    lemma_shape(k);
    lemma_one_launch(k);
    lemma_call_words(k);
    lemma_call_dims(k);
    assert(event_of(offload(), page_run(), ref_of(k)).launches[0] == event_at(k).launches[0]);
    reveal(sent_matches);
}

/// **Each call is the one that its plan's launch says.**
proof fn lemma_sents(k: int)
    requires
        0 <= k < 6,
    ensures
        calls_match_launches(offload(), page_run(), ref_of(k), card(), seq![call_of(k)]),
{
    lemma_ref(k);
    lemma_plan(k);
    lemma_shape(k);
    lemma_one_launch(k);
    lemma_call_matches(k);
    reveal(calls_match_launches);
}

/// The rules over each entry by itself.
proof fn lemma_entries()
    ensures
        submitted_launches_ok(offload(), page_run()),
        uploads_staged(offload(), page_run()),
        replays_match(offload(), page_run()),
        submissions_at_most_once(page_run()),
        logs_ordered(page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    assert forall|x: DeviceId, k: int|
        #![trigger r.logs[x][k]]
        r.logs.contains_key(x) && 0 <= k < r.logs[x].len() implies r.logs[x][k] == entry_at(k) && x
        == card() && is_event(d, r, ref_of(k)) && parts(d, r, ref_of(k)).contains(x)
        && d.contracts.contains_key(plan_unit(d, r.invocations[k].plan, 0).contract)
        && calls_match_launches(d, r, ref_of(k), x, seq![call_of(k)]) && (is_upload(d, r, ref_of(k))
        <==> k == 3) && (k == 3 ==> staged_byte().bytes.dom() == event_write_bytes(
        d,
        r,
        ref_of(k),
    )) by {
        lemma_ref(k);
        lemma_sents(k);
        lemma_up(k);
        lemma_bytes(k);
        lemma_plan(k);
        lemma_shape(k);
        assert(staged_byte().bytes.dom() =~= byte(2));
    }
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
    }
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(logs_ordered(r)) by {
        reveal(logs_ordered);
    }
}

/// The rules over waits and tokens.
proof fn lemma_tokens()
    ensures
        waits_named(offload(), page_run()),
        waits_backed_by_tokens(offload(), page_run()),
        tokens_ok(page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    lemma_places();
    lemma_ref(0);
    lemma_ref(3);
    assert(logged(r.logs, card(), 0, ref_of(0)) && logged(r.logs, card(), 3, ref_of(3)));
    assert(waits_named(d, r)) by {
        reveal(waits_named);
    }
    assert(waits_backed_by_tokens(d, r)) by {
        reveal(waits_backed_by_tokens);
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId|
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
                r.logs[x][n],
            ).contains(Wait::Device(e, y)) implies exists|num: nat| #[trigger]
            knew(r, x, n, Know::Submitted(r.sid, num, e, y)) by {
            assert(r.logs[x][n] == entry_at(n));
            let num = waited(n)->0 as nat;
            assert(waits_of(n).contains(Wait::Device(e, y)));
            assert(known_of(n).contains(Know::Submitted(0, num, e, y)));
            assert(knew(r, x, n, Know::Submitted(r.sid, num, e, y)));
        }
    }
    assert(tokens_ok(r)) by {
        reveal(tokens_ok);
        assert forall|k: int| 0 <= k < 6 implies entry_num(#[trigger] r.logs[card()][k]) == k by {
            assert(r.logs[card()][k] == entry_at(k));
        }
        assert forall|x: DeviceId, k: int, t: Know| #[trigger] knew(r, x, k, t) implies match t {
            Know::Submitted(s, num, e, y) => s == 0 && y == card() && num < k && e == ref_of(
                num as int,
            ) && logged(r.logs, y, num as int, e),
            Know::Done(s, num, e, y) => s == 0 && y == card() && num < k && e == ref_of(num as int)
                && logged(r.logs, y, num as int, e),
        } by {}
    }
}

/// No row of a host has an entry, no launch is part of a collective, and each entry's event is in
/// the trace.
proof fn lemma_quiet_rules()
    ensures
        comm_ordered(offload(), page_run()),
        host_order_ok(offload(), page_run()),
        host_waits_ran(offload(), page_run()),
        host_parts_logged(offload(), page_run()),
        ops_name_events(page_run()),
        early_parts_apart(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    lemma_places();
    lemma_shape(0);
    assert forall|k: int| 0 <= k < 6 implies #[trigger] r.trace.ops[k] == op_at(k) && op_ref(
        op_at(k),
    ) == ref_of(k) && r.invocations[k] == invocation_at(k) by {}
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
        assert forall|e: EventRef| is_event(d, r, e) implies #[trigger] comm_of(
            d,
            r,
            e,
        ) is None by {
            lemma_only_refs(e);
            lemma_ref(e.step as int);
            lemma_plan(e.step as int);
        }
    }
    assert forall|x: DeviceId, k: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, k, e, y) implies y == card() by {
        reveal(knew_done);
    }
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
    }
    assert(host_waits_ran(d, r)) by {
        reveal(host_waits_ran);
    }
    assert(host_parts_logged(d, r)) by {
        reveal(host_parts_logged);
        assert forall|i: int, x: DeviceId|
            0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
                x,
            ) implies x == card() by {
            lemma_ref(i);
        }
    }
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
    }
    assert(early_parts_apart(d, r)) by {
        reveal(early_parts_apart);
        assert forall|e: EventRef, x: DeviceId| #[trigger]
            part_logged(r.logs, (e, x)) implies op_present(r, e) by {
            reveal(part_logged);
            reveal(op_present);
            let k = choose|k: int| #[trigger] logged(r.logs, x, k, e);
            assert(op_ref(r.trace.ops[k]) == e);
        }
    }
}

/// **The two queues**: 0 has the steps, 1 the driver's copies alone.
proof fn lemma_two_queues()
    ensures
        at_most_two_streams(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    lemma_places();
    reveal(at_most_two_streams);
    assert(two_streams(d, r, card(), 0, 1)) by {
        reveal(two_streams);
        assert forall|n: int| 0 <= n < r.logs[card()].len() implies entry_stream(
            #[trigger] r.logs[card()][n],
        ) == Some(queue_of(n)) && (is_copy(n) ==> may_use_copy_stream(
            d,
            r,
            card(),
            r.logs[card()][n],
        )) by {
            assert(r.logs[card()][n] == entry_at(n));
            lemma_ref(n);
            lemma_plan(n);
            lemma_shape(n);
            lemma_event_views(did(n).m0, args(), n);
        }
    }
}

proof fn lemma_step_args(q: nat)
    requires
        q < 6,
    ensures
        args_ok(offload(), q, args()) && writes_apart(offload(), q, args()) && bases_aligned(
            args(),
            frame(),
            offload().devices,
        ),
{
    let (d, k, a) = (offload(), contract_at(q as int), args());
    lemma_plan(q as int);
    lemma_args_fit(q);
    lemma_places();
    assert(writes_apart(d, q, a)) by {
        reveal(writes_apart);
        assert forall|b: BufferId| #[trigger] unit_touches(k, b) implies b.0 < 4 by {
            reveal(unit_touches);
            lemma_names(q as int, b);
        }
        assert forall|b: BufferId| #[trigger] events_write(k, b) implies b.0 < 4 by {
            let (j, w) = choose|j: int, w: int|
                0 <= j < k.events.len() && 0 <= w < k.events[j].writes.len() && cells_in(
                    #[trigger] k.events[j].writes[w].write_units,
                    b,
                );
            assert(j == 0 && w == 0 && k.events[0].writes[0] == byte_view(to_of(q as int)));
        }
        assert forall|b1: BufferId, b2: BufferId|
            b1.0 < 4 && b2.0 < 4 && b1 != b2 implies #[trigger] buffer_bytes(
            a,
            frame(),
            b1,
        ).disjoint(#[trigger] buffer_bytes(a, frame(), b2)) by {
            lemma_span(a, b1);
            lemma_span(a, b2);
            assert(place(b1.0 as int) != place(b2.0 as int));
            assert forall|x: Addr|
                !(buffer_bytes(a, frame(), b1).contains(x) && buffer_bytes(a, frame(), b2).contains(
                    x,
                )) by {
                assert(buffer_bytes(a, frame(), b1) == byte(b1.0 as int) && buffer_bytes(
                    a,
                    frame(),
                    b2,
                ) == byte(b2.0 as int));
            }
        }
    }
    assert(bases_aligned(a, frame(), d.devices)) by {
        reveal(bases_aligned);
    }
}

/// The records' arguments fit, no byte has two names, and the card's buffers lie in the memory that
/// it gave.
proof fn lemma_steps_args()
    ensures
        invocations_args_ok(offload(), page_run()),
{
    let (d, r, a) = (offload(), page_run(), args());
    lemma_places();
    lemma_shape(0);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) && r.invocations[k].args == a && d.plans[r.invocations[k].plan as int].frame == frame()
        && bases_aligned(a, frame(), d.devices) by {
        lemma_shape(k);
        lemma_plan(k);
        lemma_step_args(k as nat);
    }
    assert forall|b: BufferId, x: Addr| #[trigger]
        buffer_bytes(a, frame(), b).contains(x) implies b.0 < 4 && x == place(b.0 as int) by {
        assert(a.base.contains_key(b));
        lemma_span(a, b);
        assert(buffer_bytes(a, frame(), b) == byte(b.0 as int));
    }
    assert(addresses_apart(d, r)) by {
        reveal(addresses_apart);
    }
    assert(buffers_aligned_in_allocations(d, r)) by {
        reveal(buffers_aligned_in_allocations);
        assert forall|k: int, b: BufferId|
            0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) implies (
        {
            let f = d.plans[r.invocations[k].plan as int].frame;
            let (s, e) = buffer_span(r.invocations[k].args, f, f.buffers[b])->Some_0;
            in_one_allocation(
                r,
                r.invocations[k].args.base[b].device,
                r.invocations[k].args.base[b].offset,
                r.invocations[k].args.base[b].offset + (e - s),
            )
        }) by {
            assert(invocation_args_ok(d, r.invocations[k]));
            lemma_span(a, b);
            assert(frame().allocs[AllocId(1)].device == DeviceId(0));
            assert(a.base[b] == place(b.0 as int) && b.0 != 1);
            reveal(in_one_allocation);
            assert(r.given[0].0 == card());
        }
    }
}

/// **The engine's duties, all of them.**
pub proof fn lemma_device_duties()
    ensures
        engine_duties(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    assert(submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
        lemma_entries();
        lemma_tokens();
        lemma_quiet_rules();
        lemma_waited();
        lemma_kept_rule();
        lemma_slots();
    }
    lemma_steps_args();
    lemma_sealed();
    lemma_param_facts(d, r);
    lemma_two_queues();
}

} // verus!

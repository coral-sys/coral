//! The names in the run, and the rules about its log: each entry is right, none waits, and the one
//! queue gives every order that is asked.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::history::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::*;
#[cfg(verus_keep_ghost)]
use crate::queue::lemma_one_launch;
#[cfg(verus_keep_ghost)]
use crate::small::lemma_one_array;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::{lemma_calls_part_path, lemma_stream_calls};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The names: six events on the device alone, an entry for each in one log, one piece of evidence,
/// and an op for each in the same order.
pub(crate) proof fn lemma_names()
    ensures
        ({
            let (d, r) = (sealed_plan(), run());
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) <==> e.step < 2 && e.unit < 3 && e.local == 0
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) ==> event_of(d, r, e) == event_at(e.unit) && e == at(
                    3 * e.step as int + e.unit as int,
                )
            &&& forall|e: EventRef, x: DeviceId|
                is_event(d, r, e) ==> (#[trigger] parts(d, r, e).contains(x) <==> x == chip())
            &&& forall|i: int| 0 <= i < 6 ==> is_event(d, r, #[trigger] at(i))
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> x == chip() && 0 <= n < 6 && e == at(n)
            &&& forall|x: DeviceId, n: int, k: Know| #[trigger]
                knew(r, x, n, k) <==> x == chip() && n == 3 && k == Know::Done(0, 0, at(0), chip())
            &&& r.trace.ops.len() == 6
            &&& forall|i: int|
                0 <= i < 6 ==> op_ref(#[trigger] r.trace.ops[i]) == at(i) && r.trace.ops[i].plan
                    == 0
            &&& !is_host(d.devices, chip())
        }),
{
    reveal(entry_has);
    let (d, r) = (sealed_plan(), run());
    lemma_units(0);
    lemma_units(1);
    lemma_units(2);
    assert(r.invocations[0] == step_at(0) && r.invocations[1] == step_at(1));
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies event_of(d, r, e) == event_at(
        e.unit,
    ) && e == at(3 * e.step as int + e.unit as int) by {
        lemma_units(e.unit as int);
    }
    assert forall|e: EventRef, x: DeviceId| is_event(d, r, e) implies (#[trigger] parts(
        d,
        r,
        e,
    ).contains(x) <==> x == chip()) by {
        assert(event_of(d, r, e) == event_at(e.unit));
        assert(event_at(e.unit).launches[0].device == chip());
    }
    assert(r.logs[chip()].len() == 6);
    assert forall|n: int| 0 <= n < 6 implies #[trigger] r.logs[chip()][n] == entry_at(n) by {}
    assert forall|i: int| 0 <= i < 6 implies op_ref(#[trigger] r.trace.ops[i]) == at(i)
        && r.trace.ops[i].plan == 0 by {
        assert(two_steps().acts[i] == call(i));
    }
}

/// Which calls are uploads.
pub(crate) proof fn lemma_uploads(i: int)
    requires
        0 <= i < 6,
    ensures
        is_upload(sealed_plan(), run(), at(i)) <==> i % 3 == 0,
{
    reveal(event_writes_buffer);
    lemma_names();
    let (d, r, u) = (sealed_plan(), run(), (i % 3) as nat);
    let e = event_of(d, r, at(i));
    lemma_units(u as int);
    assert(is_event(d, r, at(i)));
    assert(e == event_at(u));
    reveal(is_upload);
    assert forall|b: BufferId| b.0 < 5 implies #[trigger] buffer_device(frame(), b) == home(
        b.0,
    ) by {}
    if u == 0 {
        lemma_uses(0, BufferId(2));
        let w = choose|w: int|
            0 <= w < e.writes.len() && cells_in(#[trigger] e.writes[w].write_units, BufferId(2));
        assert(cells_in(e.writes[w].write_units, BufferId(2)));
        assert(!is_host(d.devices, buffer_device(frame(), BufferId(2))));
    }
    if u == 2 {
        assert forall|w: int, b: BufferId|
            0 <= w < e.writes.len() && #[trigger] cells_in(
                e.writes[w].write_units,
                b,
            ) implies is_host(d.devices, buffer_device(frame(), b)) by {
            assert(event_writes_buffer(e, b));
            lemma_uses(2, b);
            assert(b == BufferId(4));
        }
    }
}

/// What the words of unit `u`'s call at step `k` are, one by one: the starts of its buffers, and of
/// a copy the length behind them.
proof fn lemma_each_word(k: int, u: nat)
    requires
        u < 3,
        k == 0 || k == 1,
    ensures
        sent_of(3 * k + u).words.len() == call_of(u).slots.len(),
        call_of(u).slots.len() == handed(u).len() + length(u).len(),
        forall|s: int|
            0 <= s < handed(u).len() ==> handed(u)[s] < 5 && call_of(u).slots[s] == pointer(
                #[trigger] handed(u)[s],
            ) && sent_of(3 * k + u).words[s] == SlotWord::Ptr(Some(place(k, handed(u)[s]))),
        u != 1 ==> handed(u).len() == 2 && call_of(u).slots[2] == length(u)[0] && sent_of(
            3 * k + u,
        ).words[2] == SlotWord::Scalar(Some(len_of(handed(u)[1]) as int), 8),
{
    assert((3 * k + u) / 3 == k && (3 * k + u) % 3 == u);
}

/// Each of these words is defined and fits.
proof fn lemma_words_fit(k: int, u: nat)
    requires
        u < 3,
        k == 0 || k == 1,
    ensures
        slot_words_valid(sent_of(3 * k + u).words),
{
    let ws = sent_of(3 * k + u).words;
    lemma_each_word(k, u);
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    assert forall|s: int| 0 <= s < ws.len() implies slot_word_valid(#[trigger] ws[s]) by {
        if s < handed(u).len() {
            let b = handed(u)[s];
            assert(ws[s] == SlotWord::Ptr(Some(place(k, b))) && 0 <= place(k, b).offset < 65536);
        }
    }
}

/// The words of unit `u`'s call at step `k`, in any memory, are those that its launch gives.
pub(crate) proof fn lemma_words(m: Mem, k: int, u: nat)
    requires
        u < 3,
        k == 0 || k == 1,
    ensures
        received(call_of(u), args_of(k), m) == sent_of(3 * k + u).words,
        slot_words_valid(sent_of(3 * k + u).words),
{
    let (l, a, ws) = (call_of(u), args_of(k), sent_of(3 * k + u).words);
    lemma_words_fit(k, u);
    lemma_each_word(k, u);
    lemma_constant(m, a, Seq::empty(), 0);
    lemma_constant(m, a, Seq::empty(), len_of(handed(u)[1]) as int);
    reveal(received);
    let got = received(l, a, m);
    assert forall|s: int| 0 <= s < got.len() implies got[s] == ws[s] by {
        if s < handed(u).len() {
            assert(l.slots[s] == pointer(handed(u)[s]));
            assert(a.base.contains_key(BufferId(handed(u)[s])));
        }
    }
    assert(got =~= ws);
}

/// Entry `i` is right: its one call received what its launch expects.
proof fn lemma_entry(i: int)
    requires
        0 <= i < 6,
    ensures
        calls_match_launches(sealed_plan(), run(), at(i), chip(), seq![sent_of(i)]),
{
    lemma_names();
    let (d, r, u, k) = (sealed_plan(), run(), (i % 3) as nat, i / 3);
    let s = sent_of(i);
    assert(is_event(d, r, at(i)));
    assert(event_of(d, r, at(i)) == event_at(u));
    lemma_one_launch(event_at(u));
    let l = event_at(u).launches[0];
    let m = r.invocations[k].units[u as int].events[0].m0;
    assert(l == call_of(u));
    assert(r.invocations[k].args == args_of(k)) by {
        assert(r.invocations[k] == step_at(k));
    }
    lemma_words(m, k, u);
    assert(s.code == l.digest && s.comm == comm_at(event_at(u).launches, 0));
    assert(sent_matches(d, r, at(i), 0, s)) by {
        reveal(sent_matches);
    }
    reveal(calls_match_launches);
}

/// The one token is of this session and names the first entry, which stands before the one that
/// holds it.
proof fn lemma_token()
    ensures
        tokens_ok(run()),
{
    let r = run();
    lemma_names();
    assert forall|n: int| 0 <= n < 6 implies #[trigger] r.logs[chip()][n] == entry_at(n)
        && entry_num(r.logs[chip()][n]) == n by {}
    assert(logged(r.logs, chip(), 0, at(0)));
    assert forall|n: int| 3 <= n < 6 implies ref_lt(at(0), #[trigger] at(n)) by {}
    let logs = r.logs;
    let seen = Know::Done(0, 0, at(0), chip());
    assert forall|x: DeviceId, n: int, n2: int|
        logs.contains_key(x) && 0 <= n < n2 < logs[x].len() implies entry_num(#[trigger] logs[x][n])
        < entry_num(#[trigger] logs[x][n2]) by {
        assert(x == chip());
    }
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies k == seen && x
        == chip() && n == 3 && entry_num(logs[x][n]) == 3 by {}
    assert(entry_num(logs[chip()][0]) == 0);
    assert forall|n0: int, e2: EventRef| #[trigger]
        logged(logs, chip(), n0, e2) && entry_num(logs[chip()][n0]) == 0 implies e2 == at(0) by {
        assert(logs[chip()][n0] == entry_at(n0));
        assert(n0 == 0);
    }
    assert forall|n2: int, e2: EventRef|
        3 <= n2 && #[trigger] logged(logs, chip(), n2, e2) implies ref_lt(at(0), e2) by {
        assert(e2 == at(n2));
    }
    assert(knew(r, chip(), 3, seen));
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies match k {
        Know::Submitted(s, num, e, y) => s == r.sid && num < entry_num(logs[x][n]) && exists|
            n0: int,
        | #[trigger]
            logged(logs, y, n0, e) && entry_num(logs[y][n0]) == num,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(logs[x][n]) && exists|n0: int|
         #[trigger]
            logged(logs, y, n0, e) && entry_num(logs[y][n0]) == num,
    } by {
        assert(k == seen && entry_num(logs[x][n]) == 3);
        assert(r.sid == 0);
        if let Know::Done(s, num, e, y) = k {
            assert(s == 0 && num == 0 && e == at(0) && y == chip());
            assert(logged(logs, y, 0, e) && entry_num(logs[y][0]) == num);
        }
    }
    assert forall|
        x: DeviceId,
        n: int,
        n2: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        e2: EventRef,
    | #[trigger]
        knew(r, x, n, Know::Done(s, num, e, y)) && n <= n2 && #[trigger] logged(
            logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {
        assert(Know::Done(s, num, e, y) == seen);
        assert(e == at(0) && x == chip() && 3 <= n2);
    }
    assert forall|
        x: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r, x, n, Know::Done(s, num, e, y)) && #[trigger] logged(logs, y, n0, e2) && entry_num(
            logs[y][n0],
        ) == num implies knew(r, x, n, Know::Done(s, num, e2, y)) by {
        assert(Know::Done(s, num, e, y) == seen);
        assert(y == chip() && num == 0 && e == at(0));
        assert(e2 == at(0));
    }
    assert forall|x: DeviceId, n: int, s: SessionId, num: nat, e: EventRef, y: DeviceId|
        !#[trigger] knew(r, x, n, Know::Submitted(s, num, e, y)) by {
        if knew(r, x, n, Know::Submitted(s, num, e, y)) {
            assert(Know::Submitted(s, num, e, y) == seen);
        }
    }
    reveal(tokens_ok);
}

/// What call `i` writes, as the rules about slots say it.
pub(crate) proof fn lemma_written(i: int)
    requires
        0 <= i < 6,
    ensures
        event_write_bytes(sealed_plan(), run(), at(i)) == views_write_bytes(
            run().invocations[i / 3].units[i % 3].events[0].m0,
            args_of(i / 3),
            event_at((i % 3) as nat).writes,
        ),
{
    lemma_names();
    assert(is_event(sealed_plan(), run(), at(i)));
    assert(run().invocations[i / 3] == step_at(i / 3));
    reveal(event_write_bytes);
    assert(event_write_bytes(sealed_plan(), run(), at(i)) =~= views_write_bytes(
        run().invocations[i / 3].units[i % 3].events[0].m0,
        args_of(i / 3),
        event_at((i % 3) as nat).writes,
    ));
}

/// The rules about entries: each is right, in order and once; none waits, and the one token names
/// an earlier entry.
pub(crate) proof fn lemma_entries()
    ensures
        ({
            let (d, r) = (sealed_plan(), run());
            &&& submitted_launches_ok(d, r) && submissions_at_most_once(r) && logs_ordered(r)
                && waits_named(d, r) && replays_match(d, r)
            &&& comm_ordered(d, r) && uploads_staged(d, r) && tokens_ok(r)
                && waits_backed_by_tokens(d, r)
        }),
{
    let (d, r) = (sealed_plan(), run());
    lemma_names();
    assert forall|x: DeviceId, n: int| r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies x
        == chip() && n < 6 && #[trigger] r.logs[x][n] == entry_at(n) by {}
    assert(submitted_launches_ok(d, r)) by {
        assert forall|n: int| 0 <= n < 6 implies calls_match_launches(
            d,
            r,
            at(n),
            chip(),
            seq![sent_of(n)],
        ) && is_event(d, r, #[trigger] at(n)) && (n % 3 == 0 ==> is_upload(d, r, at(n))) && parts(
            d,
            r,
            at(n),
        ).contains(chip()) by {
            lemma_entry(n);
            lemma_uploads(n);
        }
        assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies d.contracts.contains_key(
            plan_unit(d, r.invocations[e.step as int].plan, e.unit as int).contract,
        ) by {
            assert(r.invocations[e.step as int] == step_at(e.step as int));
        }
    }
    reveal(submissions_at_most_once);
    reveal(logs_ordered);
    reveal(waits_named);
    reveal(replays_match);
    reveal(replay_ok);
    lemma_token();
    reveal(waits_backed_by_tokens);
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
        assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies comm_of(
            d,
            r,
            e,
        ) is None by {
            lemma_units(e.unit as int);
        }
    }
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
        assert forall|n: int| 0 <= n < 6 implies is_event(d, r, #[trigger] at(n)) && (is_upload(
            d,
            r,
            at(n),
        ) <==> n % 3 == 0) && (n % 3 == 0 ==> mem_of(seq![array_at(laid_until(n))]).bytes.dom()
            == event_write_bytes(d, r, at(n))) by {
            lemma_uploads(n);
            if n % 3 == 0 {
                lemma_staged_whole(n);
            }
        }
    }
}

/// The staged bytes are those that the upload writes.
proof fn lemma_staged_whole(n: int)
    requires
        n == 0 || n == 3,
    ensures
        mem_of(seq![array_at(laid_until(n))]).bytes.dom() == event_write_bytes(
            sealed_plan(),
            run(),
            at(n),
        ),
{
    let t = array_at(laid_until(n));
    lemma_written(n);
    lemma_writes_at(run().invocations[n / 3].units[n % 3].events[0].m0, n / 3, 0);
    assert forall|x: Addr|
        mem_of(seq![t]).bytes.dom().contains(x) <==> byte_range(place(n / 3, 2), 8).contains(x) by {
        lemma_one_array(t, x);
    }
    assert(mem_of(seq![t]).bytes.dom() =~= byte_range(place(n / 3, 2), 8));
}

// ---------------------------------------------------------------- Order
/// The queue orders each entry behind each earlier one: a wait, a path of waits and a fence.
proof fn lemma_queue_orders(i: int, i2: int)
    requires
        0 <= i < i2 < 6,
    ensures
        part_path(run().logs, (at(i), chip()), (at(i2), chip())),
        run_fences(run()).contains((at(i), at(i2))),
{
    lemma_names();
    let logs = run().logs;
    let (a, b) = ((at(i), chip()), (at(i2), chip()));
    assert(stream_wait(logs, a, b)) by {
        reveal(stream_wait);
        assert(logs[a.1][i] == entry_at(i) && logs[b.1][i2] == entry_at(i2));
        assert(logged(logs, a.1, i, a.0) && logged(logs, b.1, i2, b.0) && entry_stream(logs[a.1][i])
            == entry_stream(logs[b.1][i2]));
    }
    lemma_stream_calls(logs, a, b);
    lemma_calls_part_path(logs, a, b);
    reveal(waits_for);
    reveal(wait_kind);
    assert(waits_for(logs, a, b));
    reveal(run_fences);
    reveal(submitted_waits);
    let f = (at(i), at(i2));
    assert(waits_for(logs, (f.0, chip()), (f.1, chip())));
}

/// No fence is of another kind.
proof fn lemma_fence_is_queue(e: EventRef, e2: EventRef)
    requires
        run_fences(run()).contains((e, e2)),
    ensures
        exists|i: int, i2: int| 0 <= i < i2 < 6 && e == #[trigger] at(i) && e2 == #[trigger] at(i2),
{
    lemma_names();
    let logs = run().logs;
    reveal(run_fences);
    reveal(submitted_waits);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(logs, (e, x), (e2, y));
    let (a, b) = ((e, x), (e2, y));
    assert forall|n: int| 0 <= n < 6 implies #[trigger] logs[chip()][n] == entry_at(n) by {}
    assert(stream_wait(logs, a, b)) by {
        reveal(waits_for);
        reveal(wait_kind);
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
    }
    reveal(stream_wait);
    let (n1, n2) = choose|n1: int, n2: int|
        n1 < n2 && #[trigger] logged(logs, a.1, n1, a.0) && #[trigger] logged(logs, b.1, n2, b.0)
            && entry_stream(logs[a.1][n1]) == entry_stream(logs[b.1][n2]);
    assert(e == at(n1) && e2 == at(n2));
}

/// Two numbers with one occurrence are one.
proof fn lemma_at(i: int, i2: int)
    requires
        0 <= i < 6,
        0 <= i2 < 6,
    ensures
        at(i) == at(i2) ==> i == i2,
        i < i2 <==> ref_lt(at(i), at(i2)),
{
}

/// One step of an order runs forward in the trace, and so does each path of them.
proof fn lemma_path_forward(path: Seq<int>, k: int)
    requires
        0 < k < path.len(),
        forall|n: int| 0 <= n < path.len() ==> 0 <= #[trigger] path[n] < 6,
        forall|n: int|
            #![trigger path[n]]
            0 <= n < path.len() - 1 ==> hb_edge(
                sealed_plan(),
                run_fences(run()),
                run().trace.ops[path[n]],
                run().trace.ops[path[n + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    let (d, r) = (sealed_plan(), run());
    let (i, i2) = (path[k - 1], path[k]);
    lemma_names();
    let (a, b) = (r.trace.ops[i], r.trace.ops[i2]);
    assert(hb_edge(d, run_fences(r), a, b));
    assert(op_ref(a) == at(i) && op_ref(b) == at(i2));
    lemma_units(b.unit as int);
    lemma_at(i, i2);
    if run_fences(r).contains((op_ref(a), op_ref(b))) {
        lemma_fence_is_queue(at(i), at(i2));
        let (n, n2) = choose|n: int, n2: int|
            0 <= n < n2 < 6 && at(i) == #[trigger] at(n) && at(i2) == #[trigger] at(n2);
        lemma_at(i, n);
        lemma_at(i2, n2);
    } else {
        assert(d.plans[0].sync.contains((a.unit, b.unit)));
    }
    if k > 1 {
        lemma_path_forward(path, k - 1);
    }
}

/// One edge is an order, in any trace.
proof fn lemma_edge_orders(d: Deployment, fences: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        0 <= i < t.ops.len() && 0 <= i2 < t.ops.len(),
        hb_edge(d, fences, t.ops[i], t.ops[i2]),
    ensures
        hb(d, fences, t, i, i2),
{
    let path = seq![i, i2];
    assert(path.len() == 2 && path[0] == i && path[1] == i2 && path.last() == i2);
    assert(hb_edge(d, fences, t.ops[path[0]], t.ops[path[1]]));
}

/// The queue gives an edge from each call to each later one.
proof fn lemma_queue_edge(i: int, i2: int)
    requires
        0 <= i < i2 < 6,
    ensures
        hb_edge(sealed_plan(), run_fences(run()), run().trace.ops[i], run().trace.ops[i2]),
{
    lemma_names();
    lemma_queue_orders(i, i2);
    assert(op_ref(run().trace.ops[i]) == at(i) && op_ref(run().trace.ops[i2]) == at(i2));
}

/// An order leads to a later call.
proof fn lemma_order_rises(i: int, i2: int)
    requires
        run().trace.ops.len() == 6,
        hb(sealed_plan(), run_fences(run()), run().trace, i, i2),
    ensures
        i < i2,
{
    let (d, fences, t) = (sealed_plan(), run_fences(run()), run().trace);
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, fences, t.ops[path[k]], t.ops[path[k + 1]]));
    lemma_path_forward(path, path.len() - 1);
}

/// **The order of the calls is that of the queue.**
pub(crate) proof fn lemma_order(i: int, i2: int)
    requires
        0 <= i < 6,
        0 <= i2 < 6,
    ensures
        hb(sealed_plan(), run_fences(run()), run().trace, i, i2) <==> i < i2,
{
    let (d, r) = (sealed_plan(), run());
    assert(r.trace.ops.len() == 6);
    if i < i2 {
        lemma_queue_edge(i, i2);
        lemma_edge_orders(d, run_fences(r), r.trace, i, i2);
    }
    if hb(d, run_fences(r), r.trace, i, i2) {
        lemma_order_rises(i, i2);
    }
}

/// Every edge of the plan has its waits.
proof fn lemma_edges()
    ensures
        plan_edges_logged(sealed_plan(), run()),
{
    let (d, r) = (sealed_plan(), run());
    reveal(plan_edges_logged);
    reveal(fence_chain);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
        run_fences(r),
        e1,
        e2,
    ) by {
        lemma_names();
        let (i, i2) = (3 * e1.step as int + e1.unit as int, 3 * e2.step as int + e2.unit as int);
        assert(event_of(d, r, e2).preds.len() == 0);
        assert(r.invocations[e2.step as int] == step_at(e2.step as int));
        assert(e1.unit < e2.unit);
        lemma_queue_orders(i, i2);
        let p = seq![e1, e2];
        assert(p.len() == 2 && p[0] == e1 && p.last() == e2);
        assert(run_fences(r).contains((p[0], p[1])));
    }
}

/// Every order that two parts need has its waits.
proof fn lemma_parts_wait()
    ensures
        ordered_parts_have_waits(sealed_plan(), run()),
{
    let (d, r) = (sealed_plan(), run());
    lemma_names();
    assert(run_fences(r) == submitted_waits(r.logs)) by {
        reveal(run_fences);
    }
    assert forall|i: int, i2: int|
        0 <= i < 6 && 0 <= i2 < 6 && #[trigger] hb(
            d,
            submitted_waits(r.logs),
            r.trace,
            i,
            i2,
        ) implies part_path(r.logs, (at(i), chip()), (at(i2), chip())) by {
        lemma_order(i, i2);
        lemma_queue_orders(i, i2);
    }
    reveal(ordered_parts_have_waits);
}

/// The rules about order: every edge of the plan and every order that two parts need has its waits,
/// and no wait points back.
pub(crate) proof fn lemma_orders()
    ensures
        waits_cover_hb(sealed_plan(), run()),
        fences_forward(run()),
{
    lemma_edges();
    lemma_parts_wait();
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(run()).contains((e, e2)) implies ref_lt(e, e2) by {
        lemma_fence_is_queue(e, e2);
    }
}

} // verus!

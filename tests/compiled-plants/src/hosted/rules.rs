//! The rules about the logs of the run: each entry is right, and each holds the ends of all before
//! it, so every order is a wait of its own.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::plan::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::run::*;
#[cfg(verus_keep_ghost)]
use crate::small::lemma_one_array;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Only the second unit is an upload.
pub(crate) proof fn lemma_uploads(given: bool, i: int)
    requires
        0 <= i < 4,
    ensures
        is_upload(hosted_plan(), run(given), at(i)) <==> i == 1,
{
    reveal(event_writes_buffer);
    lemma_names(given);
    let (d, r, u) = (hosted_plan(), run(given), i as nat);
    let e = event_of(d, r, at(i));
    lemma_units(i);
    assert(is_event(d, r, at(i)));
    assert(e == event_at(u));
    reveal(is_upload);
    assert forall|b: BufferId| b.0 < 4 implies #[trigger] buffer_device(frame(), b) == home(
        b.0,
    ) by {}
    if u == 1 {
        lemma_uses(1, BufferId(2));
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
            assert(b == BufferId(3));
        }
    }
}

/// Each word of unit `i`'s call is one that a launch can receive.
proof fn lemma_words_valid(i: int)
    requires
        0 <= i < 4,
    ensures
        slot_words_valid(sent_of(i).words),
{
    let ws = sent_of(i).words;
    reveal(slot_words_valid);
    assert forall|k: int| 0 <= k < ws.len() implies slot_word_valid(#[trigger] ws[k]) by {
        reveal(slot_word_valid);
        assert(k == 0 || k == 1 || k == 2);
    }
}

/// A launch receives a word for each of its slots.
proof fn lemma_word_count(l: Launch, m: Mem)
    ensures
        received(l, args_here(), m).len() == l.slots.len(),
{
    reveal(received);
}

/// A slot that points to buffer `b` receives where the buffer starts.
proof fn lemma_pointer_word(l: Launch, m: Mem, s: int, b: nat)
    requires
        0 <= s < l.slots.len() && b < 4,
        l.slots[s] == crate::example::plan::pointer(b),
    ensures
        received(l, args_here(), m)[s] == SlotWord::Ptr(Some(place(b))),
{
    let a = args_here();
    lemma_constant(m, a, Seq::empty(), 0);
    assert(a.base.contains_key(BufferId(b)) && a.base[BufferId(b)] == place(b));
    reveal(received);
}

/// The slot of the length receives it.
proof fn lemma_length_word(l: Launch, m: Mem, s: int)
    requires
        0 <= s < l.slots.len(),
        l.slots[s] == (ArgSlot::Scalar { value: constant(4), width: 8 }),
    ensures
        received(l, args_here(), m)[s] == SlotWord::Scalar(Some(4), 8),
{
    lemma_constant(m, args_here(), Seq::empty(), 4);
    reveal(received);
}

/// The words of unit `i`'s call, in any memory, are those that its launch gives.
pub(crate) proof fn lemma_words(m: Mem, i: int)
    requires
        0 <= i < 4,
    ensures
        received(call_of(i as nat), args_here(), m) == sent_of(i).words,
        slot_words_valid(sent_of(i).words),
{
    lemma_words_valid(i);
    let (l, u) = (call_of(i as nat), i as nat);
    lemma_word_count(l, m);
    if i == 1 || i == 2 {
        assert(l.slots.len() == 3);
        lemma_pointer_word(l, m, 0, u);
        lemma_pointer_word(l, m, 1, u + 1);
        lemma_length_word(l, m, 2);
    }
    assert(received(l, args_here(), m) =~= sent_of(i).words);
}

/// Entry `i` is right: its one call received what its launch expects.
proof fn lemma_entry(given: bool, i: int)
    requires
        0 <= i < 4,
    ensures
        calls_match_launches(hosted_plan(), run(given), at(i), runs_on(i as nat), seq![sent_of(i)]),
{
    lemma_names(given);
    let (d, r, u) = (hosted_plan(), run(given), i as nat);
    let s = sent_of(i);
    assert(is_event(d, r, at(i)));
    assert(event_of(d, r, at(i)) == event_at(u));
    lemma_ix(u);
    let l = event_at(u).launches[0];
    let m = r.invocations[0].units[i].events[0].m0;
    lemma_words(m, i);
    assert(s.code == l.digest && s.comm == comm_at(event_at(u).launches, 0));
    assert(sent_matches(d, r, at(i), 0, s)) by {
        reveal(sent_matches);
    }
    reveal(calls_match_launches);
}

/// The one launch of unit `u` is the one on its row.
pub(crate) proof fn lemma_ix(u: nat)
    requires
        u < 4,
    ensures
        launches_on(event_at(u).launches, runs_on(u)) == seq![0int],
{
    let ls = event_at(u).launches;
    assert(ls.len() == 1 && ls[0].device == runs_on(u));
    reveal_with_fuel(Seq::filter, 2);
    let all = Seq::new(ls.len(), |i: int| i);
    assert(all =~= seq![0int]);
    assert(all.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, runs_on(u)) =~= seq![0int]);
}

/// The tokens are of this session, and each names an entry with a smaller number.
proof fn lemma_token(given: bool)
    ensures
        tokens_ok(run(given)),
{
    let r = run(given);
    let logs = r.logs;
    lemma_names(given);
    assert forall|x: DeviceId, n: int| logs.contains_key(x) && 0 <= n < logs[x].len() implies (x
        == host() || x == chip()) && n < 2 && #[trigger] logs[x][n] == entry_at(stands_at(x, n))
        && entry_num(logs[x][n]) == stands_at(x, n) by {}
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies k is Done && k
        == Know::Done(0, k->Done_1, at(k->Done_1 as int), runs_on(k->Done_1)) && k->Done_1
        < stands_at(x, n) && (x == host() || x == chip()) && 0 <= n < 2 by {
        lemma_knows(given, x, n, k);
        let j = choose|j: int|
            0 <= j < stands_at(x, n) && k == Know::Done(
                0,
                j as nat,
                #[trigger] at(j),
                runs_on(j as nat),
            );
        assert(k == Know::Done(0, j as nat, at(j), runs_on(j as nat)));
    }
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies match k {
        Know::Submitted(s, num, e, y) => s == r.sid && num < entry_num(logs[x][n]) && exists|
            n0: int,
        | #[trigger]
            logged(logs, y, n0, e) && entry_num(logs[y][n0]) == num,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(logs[x][n]) && exists|n0: int|
         #[trigger]
            logged(logs, y, n0, e) && entry_num(logs[y][n0]) == num,
    } by {
        let j = k->Done_1 as int;
        lemma_stands(given, j);
        let place = place_in_log(j);
        assert(logged(logs, runs_on(j as nat), place, at(j)) && entry_num(
            logs[runs_on(j as nat)][place],
        ) == j);
        if let Know::Done(s, num, e, y) = k {
            assert(s == 0 && num == j && e == at(j) && y == runs_on(j as nat));
            assert(logged(logs, y, place, e) && entry_num(logs[y][place]) == num);
        }
    }
    reveal(tokens_ok);
}

/// What unit `i` writes, as the rules about slots say it.
pub(crate) proof fn lemma_written(given: bool, i: int)
    requires
        0 <= i < 4,
    ensures
        event_write_bytes(hosted_plan(), run(given), at(i)) == if i < 3 {
            range_of((i + 1) as nat).addrs()
        } else {
            ISet::empty()
        },
{
    lemma_names(given);
    let m = run(given).invocations[0].units[i].events[0].m0;
    assert(is_event(hosted_plan(), run(given), at(i)));
    lemma_moves_here(m, i as nat);
    reveal(event_write_bytes);
    assert(event_write_bytes(hosted_plan(), run(given), at(i)) =~= views_write_bytes(
        m,
        args_here(),
        event_at(i as nat).writes,
    ));
}

/// The staged bytes are those that the upload writes.
proof fn lemma_staged_whole(given: bool)
    ensures
        mem_of(seq![copy_in(2)]).bytes.dom() == event_write_bytes(hosted_plan(), run(given), at(1)),
{
    lemma_written(given, 1);
    assert forall|x: Addr|
        mem_of(seq![copy_in(2)]).bytes.dom().contains(x) <==> range_of(2).addrs().contains(x) by {
        lemma_one_array(copy_in(2), x);
    }
    assert(mem_of(seq![copy_in(2)]).bytes.dom() =~= range_of(2).addrs());
}

/// The rules about entries.
pub(crate) proof fn lemma_entries(given: bool)
    ensures
        ({
            let (d, r) = (hosted_plan(), run(given));
            &&& submitted_launches_ok(d, r) && submissions_at_most_once(r) && logs_ordered(r)
                && replays_match(d, r)
            &&& comm_ordered(d, r) && uploads_staged(d, r) && tokens_ok(r)
        }),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    assert forall|x: DeviceId, n: int| r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies (x
        == host() || x == chip()) && n < 2 && #[trigger] r.logs[x][n] == entry_at(stands_at(x, n))
        && 0 <= stands_at(x, n) < 4 && x == runs_on(stands_at(x, n) as nat) by {}
    assert(submitted_launches_ok(d, r)) by {
        assert forall|i: int| 0 <= i < 4 implies calls_match_launches(
            d,
            r,
            at(i),
            runs_on(i as nat),
            seq![sent_of(i)],
        ) && is_event(d, r, #[trigger] at(i)) && (i == 1 ==> is_upload(d, r, at(i))) && parts(
            d,
            r,
            at(i),
        ).contains(runs_on(i as nat)) by {
            lemma_entry(given, i);
            lemma_uploads(given, i);
        }
        assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies d.contracts.contains_key(
            plan_unit(d, r.invocations[e.step as int].plan, e.unit as int).contract,
        ) by {}
        reveal(submitted_launches_ok);
    }
    reveal(submissions_at_most_once);
    reveal(logs_ordered);
    reveal(replays_match);
    reveal(replay_ok);
    lemma_token(given);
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
        lemma_staged_whole(given);
        assert forall|i: int| 0 <= i < 4 implies (is_upload(d, r, #[trigger] at(i)) <==> i
            == 1) by {
            lemma_uploads(given, i);
        }
    }
}

/// Each wait of an entry is for the end of an earlier unit, which the entry knew.
pub(crate) proof fn lemma_waits(given: bool)
    ensures
        waits_named(hosted_plan(), run(given)),
        waits_backed_by_tokens(hosted_plan(), run(given)),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    assert forall|x: DeviceId, n: int, w: Wait|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(w) implies w is HostObserved && ({
        let j = wait_ref(w).unit as int;
        &&& w == Wait::HostObserved(at(j), runs_on(j as nat)) && 0 <= j < 4
        &&& is_event(d, r, wait_ref(w)) && parts(d, r, wait_ref(w)).contains(wait_dev(w))
        &&& logged(r.logs, wait_dev(w), place_in_log(j), wait_ref(w))
        &&& logged(r.logs, runs_on(j as nat), place_in_log(j), at(j))
        &&& complete(d, r, r.sid, done_at(r, x, n), at(j)) && knew_done(
            r,
            x,
            n,
            at(j),
            runs_on(j as nat),
        )
    }) by {
        assert(r.logs[x][n] == entry_at(stands_at(x, n)));
        let j = choose|j: int|
            0 <= j < stands_at(x, n) && w == Wait::HostObserved(
                #[trigger] at(j),
                runs_on(j as nat),
            );
        assert(w == Wait::HostObserved(at(j), runs_on(j as nat)));
        lemma_stands(given, j);
        lemma_knows(given, x, n, Know::Done(0, j as nat, at(j), runs_on(j as nat)));
        assert(knew_done(r, x, n, at(j), runs_on(j as nat)));
        assert(is_event(d, r, at(j)));
        reveal(complete);
        assert forall|y: DeviceId| #[trigger] parts(d, r, at(j)).contains(y) implies done_at(
            r,
            x,
            n,
        ).contains((r.sid, at(j), y)) by {}
    }
    reveal(waits_named);
    reveal(waits_backed_by_tokens);
}

// ---------------------------------------------------------------- Order
/// Each unit waits for each earlier one: a wait, a path of one wait, and a fence.
pub(crate) proof fn lemma_waited(given: bool, i: int, i2: int)
    requires
        0 <= i < i2 < 4,
    ensures
        part_path(run(given).logs, (at(i), runs_on(i as nat)), (at(i2), runs_on(i2 as nat))),
        run_fences(run(given)).contains((at(i), at(i2))),
{
    let logs = run(given).logs;
    let (a, b) = ((at(i), runs_on(i as nat)), (at(i2), runs_on(i2 as nat)));
    lemma_stands(given, i2);
    let n = place_in_log(i2);
    assert(entry_waits(logs[b.1][n]).contains(Wait::HostObserved(a.0, a.1)));
    assert(host_seen_wait(logs, a, b)) by {
        reveal(host_seen_wait);
        assert(logged(logs, b.1, n, b.0));
    }
    assert(waits_for(logs, a, b)) by {
        reveal(waits_for);
        reveal(wait_kind);
    }
    let path = seq![a, b];
    assert(path.len() == 2 && path[0] == a && path[1] == b && path.last() == b);
    assert(part_link(logs, path, 0));
    assert(part_path(logs, a, b)) by {
        reveal(part_path);
    }
    reveal(run_fences);
    reveal(submitted_waits);
    let f = (at(i), at(i2));
    assert(waits_for(logs, (f.0, a.1), (f.1, b.1)));
}

/// No fence points back.
pub(crate) proof fn lemma_fence_rises(given: bool, e: EventRef, e2: EventRef)
    requires
        run_fences(run(given)).contains((e, e2)),
    ensures
        e.step == 0 && e2.step == 0 && e.local == 0 && e2.local == 0 && e.unit < e2.unit < 4,
{
    lemma_names(given);
    let logs = run(given).logs;
    reveal(run_fences);
    reveal(submitted_waits);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(logs, (e, x), (e2, y));
    let (a, b) = ((e, x), (e2, y));
    assert forall|z: DeviceId, n: int| (z == host() || z == chip()) && 0 <= n < 2 implies (
    #[trigger] logs[z][n]) == entry_at(stands_at(z, n)) by {}
    reveal(waits_for);
    reveal(wait_kind);
    if stream_wait(logs, a, b) {
        reveal(stream_wait);
    } else {
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
        assert(host_seen_wait(logs, a, b));
        let n = choose|n: int| #[trigger]
            logged(logs, b.1, n, b.0) && (entry_waits(logs[b.1][n]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[b.1][n0]).contains(a.0));
        assert(logged(logs, b.1, n, b.0));
        assert(entry_waits(logs[b.1][n]).contains(Wait::HostObserved(a.0, a.1)));
        let j = choose|j: int|
            0 <= j < stands_at(b.1, n) && Wait::HostObserved(a.0, a.1) == Wait::HostObserved(
                #[trigger] at(j),
                runs_on(j as nat),
            );
        assert(a.0 == at(j));
    }
}

/// One step of an order runs forward in the trace, and so does each path of them.
proof fn lemma_path_forward(given: bool, path: Seq<int>, k: int)
    requires
        0 < k < path.len(),
        forall|n: int| 0 <= n < path.len() ==> 0 <= #[trigger] path[n] < 4,
        forall|n: int|
            #![trigger path[n]]
            0 <= n < path.len() - 1 ==> hb_edge(
                hosted_plan(),
                run_fences(run(given)),
                run(given).trace.ops[path[n]],
                run(given).trace.ops[path[n + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    let (d, r) = (hosted_plan(), run(given));
    let (i, i2) = (path[k - 1], path[k]);
    lemma_names(given);
    let (a, b) = (r.trace.ops[i], r.trace.ops[i2]);
    assert(hb_edge(d, run_fences(r), a, b));
    assert(op_ref(a) == at(i) && op_ref(b) == at(i2));
    lemma_units(i2);
    if run_fences(r).contains((op_ref(a), op_ref(b))) {
        lemma_fence_rises(given, at(i), at(i2));
    } else {
        assert(d.plans[0].sync.contains((a.unit, b.unit)));
    }
    if k > 1 {
        lemma_path_forward(given, path, k - 1);
    }
}

/// **The order of the ops is that of the units.**
pub(crate) proof fn lemma_order(given: bool, i: int, i2: int)
    requires
        0 <= i < 4,
        0 <= i2 < 4,
    ensures
        hb(hosted_plan(), run_fences(run(given)), run(given).trace, i, i2) <==> i < i2,
{
    let (d, r) = (hosted_plan(), run(given));
    let (f, t) = (run_fences(r), r.trace);
    lemma_names(given);
    if i < i2 {
        lemma_waited(given, i, i2);
        assert(op_ref(t.ops[i]) == at(i) && op_ref(t.ops[i2]) == at(i2));
        assert(hb_edge(d, f, t.ops[i], t.ops[i2]));
        let path = seq![i, i2];
        assert(path.len() == 2 && path[0] == i && path[1] == i2 && path.last() == i2);
        assert(hb_edge(d, f, t.ops[path[0]], t.ops[path[1]]));
    }
    if hb(d, f, t, i, i2) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
        lemma_path_forward(given, path, path.len() - 1);
    }
}

/// The rules about order: every edge of the plan and every order that two parts need has its waits,
/// and no wait points back.
pub(crate) proof fn lemma_orders(given: bool)
    ensures
        waits_cover_hb(hosted_plan(), run(given)),
        fences_forward(run(given)),
{
    let (d, r) = (hosted_plan(), run(given));
    lemma_names(given);
    assert(plan_edges_logged(d, r)) by {
        reveal(plan_edges_logged);
        reveal(fence_chain);
        assert forall|e1: EventRef, e2: EventRef| #[trigger]
            plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
            run_fences(r),
            e1,
            e2,
        ) by {
            let (i, i2) = (e1.unit as int, e2.unit as int);
            assert(event_of(d, r, e2).preds.len() == 0);
            assert(e1.unit < e2.unit);
            lemma_waited(given, i, i2);
            let p = seq![e1, e2];
            assert(p.len() == 2 && p[0] == e1 && p.last() == e2);
            assert(run_fences(r).contains((p[0], p[1])));
        }
    }
    assert(ordered_parts_have_waits(d, r)) by {
        assert(run_fences(r) == submitted_waits(r.logs)) by {
            reveal(run_fences);
        }
        assert forall|i: int, i2: int|
            0 <= i < 4 && 0 <= i2 < 4 && #[trigger] hb(
                d,
                submitted_waits(r.logs),
                r.trace,
                i,
                i2,
            ) implies part_path(
            r.logs,
            (at(i), runs_on(i as nat)),
            (at(i2), runs_on(i2 as nat)),
        ) by {
            lemma_order(given, i, i2);
            lemma_waited(given, i, i2);
        }
        reveal(ordered_parts_have_waits);
    }
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(r).contains((e, e2)) implies ref_lt(e, e2) by {
        lemma_fence_rises(given, e, e2);
    }
}

} // verus!

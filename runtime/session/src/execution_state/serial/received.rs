//! **Each GPU's part of an operation ran an entry of that GPU's log** (`rows::received`, from which
//! the premise `device_ran_logged_calls` follows).
//!
//! An event's calls are logged once per GPU: the launches of the event on one GPU are in one entry
//! of that GPU's log (`logs_ordered`). So what each launch received can be read off the logs,
//! launch by launch (`call_of`), and no two logs speak of one launch. An entry of its own holds the
//! calls; for a replay, the graph's nodes hold them. Staged bytes are in one entry, of an event
//! with one launch (`is_upload`).
use super::build::*;
use super::rows::{self, *};
use super::scene::*;
use super::*;
use coral_spec::execution::run::*;

verus! {

/// What these proofs need of the logs.
pub closed spec fn logs_right(c: SerialRunInputs) -> bool {
    log_rules(c.d, c.r) && replays_match(c.d, c.r)
}

// ---------------------------------------------------------------- One entry an event, on one row
/// No device's log holds an event in two entries.
proof fn lemma_one_entry(r: Run, x: DeviceId, n: int, n2: int, e: EventRef)
    requires
        logs_ordered(r) && logged(r.logs, x, n, e) && logged(r.logs, x, n2, e),
    ensures
        n == n2,
{
    reveal(logs_ordered);
    if n < n2 {
        assert(ref_lt(e, e));
    } else if n2 < n {
        assert(ref_lt(e, e));
    }
}

/// An entry with staged bytes is the only entry of its event, on any device.
pub proof fn lemma_staged_alone(
    c: SerialRunInputs,
    e: EventRef,
    at: (DeviceId, int),
    x: DeviceId,
    n: int,
)
    requires
        log_rules(c.d, c.r) && is_staged_entry_of(c, e, at) && logged(c.r.logs, x, n, e),
    ensures
        at == (x, n) && !is_host(c.d.devices, x),
{
    lemma_logged_part(c.d, c.r, at.0, at.1, e);
    lemma_logged_part(c.d, c.r, x, n, e);
    assert(is_upload(c.d, c.r, e)) by {
        reveal(entry_has);
        assert(c.r.logs[at.0][at.1] is Op);
    }
    reveal(is_upload);
    let ls = event_of(c.d, c.r, e).launches;
    let (a, b) = (
        choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == at.0,
        choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == x,
    );
    assert(a == 0 && b == 0);
    lemma_one_entry(c.r, x, at.1, n, e);
}

/// The staged bytes that an entry holds. A replay holds none.
pub closed spec fn staged_in(s: Submission) -> Option<Mem> {
    match s {
        Submission::Op { staged, .. } => staged,
        _ => None,
    }
}

/// **The event's staged bytes are those of its entry on any device.**
pub proof fn lemma_staged_for(c: SerialRunInputs, e: EventRef, x: DeviceId, n: int)
    requires
        log_rules(c.d, c.r) && logged(c.r.logs, x, n, e),
    ensures
        staged_for(c, e) == staged_in(c.r.logs[x][n]),
{
    reveal(staged_for);
    assert forall|at: (DeviceId, int)| #[trigger] is_staged_entry_of(c, e, at) implies at == (
        x,
        n,
    ) by {
        lemma_staged_alone(c, e, at, x, n);
    }
    if staged_in(c.r.logs[x][n]) is Some {
        assert(is_staged_entry_of(c, e, (x, n)));
    }
}

// ---------------------------------------------------------------- The launches of an event on one
// row
/// A filter of a rising list rises, and its elements are from the list.
proof fn lemma_filter_rises(s: Seq<int>, p: spec_fn(int) -> bool)
    requires
        forall|i: int, j: int| 0 <= i < j < s.len() ==> #[trigger] s[i] < #[trigger] s[j],
    ensures
        forall|i: int, j: int|
            0 <= i < j < s.filter(p).len() ==> #[trigger] s.filter(p)[i] < #[trigger] s.filter(
                p,
            )[j],
        forall|i: int|
            0 <= i < s.filter(p).len() ==> p(#[trigger] s.filter(p)[i]) && s.contains(
                s.filter(p)[i],
            ),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let (t, f) = (s.drop_last(), s.drop_last().filter(p));
        lemma_filter_rises(t, p);
        assert forall|i: int| 0 <= i < f.len() implies #[trigger] f[i] < s.last() && s.contains(
            f[i],
        ) by {
            assert(t.contains(f[i]));
            let k = t.index_of(f[i]);
            assert(s[k] == f[i] && s[s.len() - 1] == s.last());
        }
        assert(s.contains(s.last())) by {
            assert(s[s.len() - 1] == s.last());
        }
        assert(s.filter(p) == if p(s.last()) {
            f.push(s.last())
        } else {
            f
        });
    }
}

/// Each launch is listed for its own device, once.
proof fn lemma_launches_once(ls: Seq<Launch>, x: DeviceId)
    ensures
        forall|t: int|
            0 <= t < launches_on(ls, x).len() ==> 0 <= #[trigger] launches_on(ls, x)[t] < ls.len()
                && ls[launches_on(ls, x)[t]].device == x,
        forall|t: int, t2: int|
            0 <= t < launches_on(ls, x).len() && 0 <= t2 < launches_on(ls, x).len()
                && #[trigger] launches_on(ls, x)[t] == #[trigger] launches_on(ls, x)[t2] ==> t
                == t2,
{
    let (all, p) = (Seq::new(ls.len(), |i: int| i), |i: int| ls[i].device == x);
    lemma_filter_rises(all, p);
    assert(launches_on(ls, x) == all.filter(p));
}

// ---------------------------------------------------------------- What each launch received
/// The entry of `e` in `x`'s log.
pub closed spec fn entry_on(c: SerialRunInputs, e: EventRef, x: DeviceId) -> int {
    choose|n: int| #[trigger] logged(c.r.logs, x, n, e)
}

/// The place of launch `l` among the launches of `e` on device `x`.
pub closed spec fn place_on(c: SerialRunInputs, e: EventRef, x: DeviceId, l: int) -> int {
    launches_on(event_of(c.d, c.r, e).launches, x).index_of(l)
}

/// The place of launch `l` of `e` in a replay.
pub closed spec fn place_in(at: Seq<(EventRef, nat)>, e: EventRef, l: nat) -> int {
    at.index_of((e, l))
}

/// **What launch `l` of `e` received**, as its device's log holds it.
pub closed spec fn call_of(c: SerialRunInputs, e: EventRef, l: nat) -> Sent {
    let x = event_of(c.d, c.r, e).launches[l as int].device;
    match c.r.logs[x][entry_on(c, e, x)] {
        Submission::Op { sent, .. } => sent[place_on(c, e, x, l as int)],
        Submission::Replay { launches: at, graph, node_of, .. } => c.r.captured[(
            x,
            graph,
        )].nodes[node_of[place_in(at, e, l)] as int],
        Submission::Saw { .. } => arbitrary(),
    }
}

/// What each launch of `e` received.
pub closed spec fn calls_of(c: SerialRunInputs, e: EventRef) -> IMap<nat, Sent> {
    IMap::new(|l: nat| l < event_of(c.d, c.r, e).launches.len(), |l: nat| call_of(c, e, l))
}

/// For an entry of its own, the calls are those of the event's launches on its device.
proof fn lemma_own_entry(c: SerialRunInputs, e: EventRef, x: DeviceId)
    requires
        logs_right(c) && logged(c.r.logs, x, entry_on(c, e, x), e) && c.r.logs[x][entry_on(
            c,
            e,
            x,
        )] is Op,
    ensures
        entry_ran(c.d, c.r, x, entry_on(c, e, x), bare_op(c, e, calls_of(c, e), staged_for(c, e))),
{
    let n = entry_on(c, e, x);
    let o = bare_op(c, e, calls_of(c, e), staged_for(c, e));
    let (ls, sent) = (event_of(c.d, c.r, e).launches, c.r.logs[x][n]->Op_sent);
    let idx = launches_on(ls, x);
    lemma_staged_for(c, e, x, n);
    lemma_launches_once(ls, x);
    assert(c.r.logs[x][n]->Op_at == e) by {
        reveal(entry_has);
    }
    assert(sent.len() == idx.len()) by {
        reveal(calls_match_launches);
    }
    assert(calls_received(o, sent, idx)) by {
        reveal(calls_received);
        assert forall|t: int| 0 <= t < sent.len() implies #[trigger] sent[t]
            == o.sent[idx[t] as nat] && o.sent.contains_key(idx[t] as nat) by {
            assert(0 <= idx[t] < ls.len() && ls[idx[t]].device == x);
            let l = idx[t] as nat;
            assert(place_on(c, e, x, l as int) == t) by {
                assert(idx[t] == l as int);
            }
            assert(o.sent[l] == call_of(c, e, l));
        }
    }
    reveal(entry_ran);
}

/// What a replay on device `x` says of event `e`: each launch that it lists for `e` is one of `e`'s
/// on that device, listed once, and has its node.
#[verifier::opaque]
spec fn lists_right(c: SerialRunInputs, e: EventRef, x: DeviceId, s: Submission) -> bool {
    s matches Submission::Replay { launches: at, graph, node_of, .. } ==> {
        let ls = event_of(c.d, c.r, e).launches;
        &&& c.r.captured.contains_key((x, graph)) && node_of.len() == at.len()
        &&& forall|j: int|
            0 <= j < at.len() ==> #[trigger] node_of[j] < c.r.captured[(x, graph)].nodes.len()
        &&& forall|j: int|
            0 <= j < at.len() && (#[trigger] at[j]).0 == e ==> at[j].1 < ls.len()
                && ls[at[j].1 as int].device == x
        &&& forall|j: int, j2: int|
            0 <= j < at.len() && 0 <= j2 < at.len() && #[trigger] at[j] == #[trigger] at[j2] ==> j
                == j2
    }
}

proof fn lemma_lists_right(c: SerialRunInputs, e: EventRef, x: DeviceId, n: int)
    requires
        logs_right(c) && logged(c.r.logs, x, n, e),
    ensures
        lists_right(c, e, x, c.r.logs[x][n]),
{
    reveal(lists_right);
    if let Submission::Replay { launches: at, graph, node_of, .. } = c.r.logs[x][n] {
        assert(replay_ok(c.d, c.r, x, c.r.logs[x][n])) by {
            reveal(replays_match);
        }
        reveal(replay_ok);
        assert forall|j: int, j2: int|
            0 <= j < at.len() && 0 <= j2 < at.len() && #[trigger] at[j]
                == #[trigger] at[j2] implies j == j2 by {
            if j < j2 {
                assert(ref_lt(at[j].0, at[j2].0) || at[j].1 < at[j2].1);
            } else if j2 < j {
                assert(ref_lt(at[j2].0, at[j].0) || at[j2].1 < at[j].1);
            }
        }
    }
}

/// For a replay, the nodes are the calls of the launches that it lists.
proof fn lemma_replay_entry(c: SerialRunInputs, e: EventRef, x: DeviceId)
    requires
        lists_right(c, e, x, c.r.logs[x][entry_on(c, e, x)]) && c.r.logs[x][entry_on(
            c,
            e,
            x,
        )] is Replay,
        staged_for(c, e) is None,
    ensures
        entry_ran(c.d, c.r, x, entry_on(c, e, x), bare_op(c, e, calls_of(c, e), staged_for(c, e))),
{
    let n = entry_on(c, e, x);
    let o = bare_op(c, e, calls_of(c, e), staged_for(c, e));
    reveal(lists_right);
    if let Submission::Replay { launches: at, graph, node_of, .. } = c.r.logs[x][n] {
        let g = c.r.captured[(x, graph)];
        assert(replay_received(c.r, x, graph, node_of, at, o)) by {
            reveal(replay_received);
            assert forall|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == op_ref(o) implies j
                < node_of.len() && node_of[j] < g.nodes.len() && o.sent.contains_key(at[j].1)
                && o.sent[at[j].1] == g.nodes[node_of[j] as int] by {
                let l = at[j].1;
                assert(at[j] == (e, l));
                let k = place_in(at, e, l);
                assert(0 <= k < at.len() && at[k] == (e, l));
                assert(at[k] == at[j]);
                assert(o.sent[l] == call_of(c, e, l));
            }
        }
        reveal(entry_ran);
    }
}

/// **What the launches of an event received fits every log that has a part of it.**
pub proof fn lemma_sent_fits(c: SerialRunInputs, e: EventRef)
    requires
        logs_right(c),
    ensures
        sent_fits(c, e, sent_for(c, e), staged_for(c, e)),
{
    reveal(sent_fits);
    let sent = calls_of(c, e);
    assert forall|x: DeviceId| #[trigger]
        parts(c.d, c.r, e).contains(x) && !is_host(c.d.devices, x) && part_logged(
            c.r.logs,
            (e, x),
        ) implies exists|n: int| #[trigger]
        logged(c.r.logs, x, n, e) && entry_ran(
            c.d,
            c.r,
            x,
            n,
            bare_op(c, e, sent, staged_for(c, e)),
        ) by {
        let n = entry_on(c, e, x);
        assert(logged(c.r.logs, x, n, e)) by {
            reveal(part_logged);
        }
        assert(c.r.logs[x][n] is Op || c.r.logs[x][n] is Replay) by {
            reveal(entry_has);
        }
        if c.r.logs[x][n] is Op {
            lemma_own_entry(c, e, x);
        } else {
            lemma_staged_for(c, e, x, n);
            lemma_lists_right(c, e, x, n);
            lemma_replay_entry(c, e, x);
        }
    }
    assert(sent_fits(c, e, sent, staged_for(c, e)));
}

// ---------------------------------------------------------------- What a staged copy left
/// An event with staged bytes has no host work.
pub proof fn lemma_staged_no_work(c: SerialRunInputs, e: EventRef)
    requires
        log_rules(c.d, c.r) && staged_for(c, e) is Some,
    ensures
        work_for(c, e) is None,
{
    reveal(staged_for);
    reveal(work_for);
    let at = choose|at: (DeviceId, int)| is_staged_entry_of(c, e, at);
    assert(is_staged_entry_of(c, e, at));
    assert forall|h: (DeviceId, int)| !#[trigger] host_entry(c, e, h) by {
        if host_entry(c, e, h) {
            lemma_staged_alone(c, e, at, h.0, h.1);
        }
    }
}

/// A staged copy's effect: it reads nothing and leaves its staged bytes.
pub proof fn lemma_staged_effect(c: SerialRunInputs, e: EventRef)
    requires
        log_rules(c.d, c.r) && staged_for(c, e) is Some,
    ensures
        effect(c, e) == (EventExecution {
            m1: staged_for(c, e)->0,
            stores: (staged_for(c, e)->0).bytes.dom(),
            ..nothing()
        }),
{
    reveal(effect);
    reveal(event_if_complete);
    lemma_staged_no_work(c, e);
    let b = staged_for(c, e)->0;
    let x = EventExecution { m1: b, stores: b.bytes.dom(), ..nothing() };
    assert(event_if_complete(x) == x);
}

/// **A staged copy stored its staged bytes and read nothing**; of any other op there is nothing to
/// show.
proof fn lemma_staged_op(c: SerialRunInputs, e: EventRef, m: Mem)
    requires
        log_rules(c.d, c.r),
    ensures
        staged_op_ok(does(c)(e, m)),
{
    let o = does(c)(e, m);
    reveal(staged_partial_ok);
    reveal(staged_ok);
    if let Some(b) = staged_for(c, e) {
        lemma_staged_effect(c, e);
        let x = effect(c, e);
        assert(o.staged == Some(b) && o.event == moved(x, m));
        assert forall|a: Addr| #[trigger]
            b.bytes.contains_key(a) implies o.event.m1.bytes.contains_key(a) && o.event.m1.bytes[a]
            == b.bytes[a] by {
            assert(x.stores.contains(a));
        }
    }
}

// ---------------------------------------------------------------- The row
/// Runs with the same logs, graphs and plans have the same entries for an op.
proof fn lemma_entry_same(
    d: Deployment,
    r: Run,
    s: Run,
    x: DeviceId,
    n: int,
    o: DeviceOp,
    o2: DeviceOp,
)
    requires
        s.logs == r.logs && s.captured == r.captured,
        s.invocations[o.step as int].plan == r.invocations[o.step as int].plan,
        op_ref(o2) == op_ref(o) && o2.sent == o.sent && o2.staged == o.staged,
        entry_ran(d, r, x, n, o),
    ensures
        entry_ran(d, s, x, n, o2),
{
    reveal(entry_ran);
    reveal(calls_received);
    reveal(replay_received);
    assert(event_of(d, s, op_ref(o2)) == event_of(d, r, op_ref(o)));
}

/// **Each GPU's part of each op ran an entry of that GPU's log, and what was staged is there**: for
/// any run with the serial trace, over the session's logs, graphs and plans. `pick`: only events
/// whose parts were all submitted ran.
pub proof fn lemma_received_by(
    c: SerialRunInputs,
    s: Run,
    pick: spec_fn(EventRef) -> bool,
    mem0: Mem,
)
    requires
        logs_right(c),
        forall|e: EventRef| #[trigger] pick(e) ==> all_parts(c.d, c.r, e),
        s.logs == c.r.logs && s.captured == c.r.captured && s.invocations.len()
            == c.r.invocations.len(),
        forall|k: int|
            0 <= k < s.invocations.len() ==> (#[trigger] s.invocations[k]).plan
                == c.r.invocations[k].plan,
        s.trace == serial_device_trace(c.r, pick, does(c), mem0),
    ensures
        rows::received(c.d, s),
{
    reveal(sent_fits);
    let act = does(c);
    lemma_does_whole(c);
    assert forall|i: int| 0 <= i < s.trace.ops.len() implies staged_op_ok(
        #[trigger] s.trace.ops[i],
    ) by {
        lemma_op(c.r, pick, act, mem0, i);
        let e = ran(c.r, pick)[i];
        lemma_staged_op(c, e, mem_after(act, ran(c.r, pick), mem0, i as nat));
    }
    assert forall|i: int, x: DeviceId|
        0 <= i < s.trace.ops.len() && #[trigger] parts(c.d, s, op_ref(s.trace.ops[i])).contains(x)
            && !is_host(c.d.devices, x) implies exists|n: int| #[trigger]
        logged(s.logs, x, n, op_ref(s.trace.ops[i])) && entry_ran(c.d, s, x, n, s.trace.ops[i]) by {
        lemma_op(c.r, pick, act, mem0, i);
        let (e, o) = (ran(c.r, pick)[i], s.trace.ops[i]);
        assert(o == act(e, mem_after(act, ran(c.r, pick), mem0, i as nat)));
        assert(event_of(c.d, s, e) == event_of(c.d, c.r, e));
        assert(parts(c.d, c.r, e).contains(x));
        assert(all_parts(c.d, c.r, e));
        lemma_sent_fits(c, e);
        let b = bare_op(c, e, sent_for(c, e), staged_for(c, e));
        let n = choose|n: int| #[trigger] logged(c.r.logs, x, n, e) && entry_ran(c.d, c.r, x, n, b);
        lemma_entry_same(c.d, c.r, s, x, n, b, o);
        assert(logged(s.logs, x, n, op_ref(s.trace.ops[i])));
    }
    reveal(rows::received);
}

/// The same for a run as in `scene`: `can_run` holds an event only if all its parts were submitted.
pub proof fn lemma_received(c: SerialRunInputs, w: Run, mem0: Mem)
    requires
        over(c, w, mem0) && replays_match(c.d, c.r),
    ensures
        rows::received(c.d, w),
{
    reveal(over);
    let pick = can_run(c.d, c.r);
    assert forall|e: EventRef| #[trigger] pick(e) implies all_parts(c.d, c.r, e) by {
        let s = choose|s: ISet<EventRef>| #[trigger]
            s.contains(e) && event_set_complete(c.d, c.r, s);
        assert(s.contains(e));
    }
    lemma_received_by(c, w, pick, mem0);
}

} // verus!

//! Lemmas about log entries for calls that submit one op at a time: when an entry, a log or held
//! tokens are before an occurrence, that one more entry keeps a log in order, what the entry that a
//! call appends says, and what held evidence gives.
use super::*;

verus! {

/// An `Op` of an occurrence before `e` holds only occurrences before `e`.
pub proof fn lemma_op_before(s: Submission, e: EventRef)
    requires
        s is Op,
        ref_lt(s->Op_at, e),
    ensures
        entry_before(s, e),
{
    reveal(entry_has);
}

/// An entry that holds only occurrences before `e` is before `e`, whether it is one launch or a
/// replay of several: only a `Saw` lists more than it holds.
pub proof fn lemma_entry_before(s: Submission, e: EventRef)
    requires
        !(s is Saw),
        forall|o: EventRef| #[trigger] entry_has(s, o) ==> ref_lt(o, e),
    ensures
        entry_before(s, e),
{
}

/// A `Saw` that names no occurrence is before every occurrence.
pub proof fn lemma_saw_before(s: Submission, e: EventRef)
    requires
        s is Saw,
        coral_spec::execution::run::entry_saw(s) == ISet::<EventRef>::empty(),
    ensures
        entry_before(s, e),
{
    reveal(entry_has);
}

/// A log before `e1` is before every later `e2`.
pub proof fn lemma_before_later(log: SubmitLog, e1: EventRef, e2: EventRef)
    requires
        before_log(log, e1),
        e1 == e2 || ref_lt(e1, e2),
    ensures
        before_log(log, e2),
{
    assert forall|n: int| 0 <= n < log.len() implies entry_before(#[trigger] log[n], e2) by {
        assert(entry_before(log[n], e1));
    }
}

/// One more `Op` before `e` keeps a log before `e`.
pub proof fn lemma_before_push(log: SubmitLog, x: Submission, e: EventRef)
    requires
        before_log(log, e),
        entry_before(x, e),
    ensures
        before_log(log.push(x), e),
{
    assert forall|n: int| 0 <= n < log.push(x).len() implies entry_before(
        #[trigger] log.push(x)[n],
        e,
    ) by {
        if n < log.len() {
            assert(log.push(x)[n] == log[n]);
        }
    }
}

/// Evidence before `e1` is before every later `e2`.
pub proof fn lemma_known_before_later(ds: Seq<ISet<Know>>, e1: EventRef, e2: EventRef)
    requires
        tokens_before_event(ds, e1),
        e1 == e2 || ref_lt(e1, e2),
    ensures
        tokens_before_event(ds, e2),
{
}

/// An empty list of evidence is before every occurrence.
pub proof fn lemma_known_before_empty(e: EventRef)
    ensures
        tokens_before_event(Seq::empty(), e),
{
}

/// Evidence before `e` joined with evidence before `e` is before `e`.
pub proof fn lemma_known_before_add(a: Seq<ISet<Know>>, b: Seq<ISet<Know>>, e: EventRef)
    requires
        tokens_before_event(a, e),
        tokens_before_event(b, e),
    ensures
        tokens_before_event(a + b, e),
{
    assert forall|i: int, k: Know|
        0 <= i < (a + b).len() && #[trigger] (a + b)[i].contains(k) implies match k {
        Know::Done(_, _, o, _) => ref_lt(o, e),
        Know::Submitted(_, _, o, _) => ref_lt(o, e),
    } by {
        if i < a.len() {
            assert((a + b)[i] == a[i]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
        }
    }
}

/// Every token held from tickets and evidence that are before `e` names an occurrence before `e`.
pub proof fn lemma_named_before_of(ts: Seq<ISet<Know>>, ds: Seq<ISet<Know>>, e: EventRef)
    requires
        tokens_before_event(ts, e),
        tokens_before_event(ds, e),
    ensures
        named_before(known_of(ts, ds), e),
{
    reveal(named_before);
    reveal(known_of);
    assert forall|t: Know| #[trigger] known_of(ts, ds).contains(t) implies ref_lt(
        tok_ref(t),
        e,
    ) by {
        if exists|i: int| 0 <= i < ts.len() && #[trigger] ts[i].contains(t) {
            let i = choose|i: int| 0 <= i < ts.len() && #[trigger] ts[i].contains(t);
            assert(ts[i].contains(t));
        } else {
            let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].contains(t);
            assert(ds[i].contains(t));
        }
    }
}

/// A log that is before `e` in the form of `before_log` is before it in the form of `log_before`.
pub proof fn lemma_log_before(log: SubmitLog, e: EventRef)
    requires
        before_log(log, e),
    ensures
        log_before(log, e),
{
    reveal(log_before);
    assert forall|n: int, f: EventRef|
        0 <= n < log.len() && (entry_has(log[n], f) || entry_saw(log[n]).contains(
            f,
        )) implies ref_lt(f, e) by {
        assert(entry_before(log[n], e));
    }
}

/// An entry built from tickets `ts` and evidence `ds`, all before `at`, satisfies `appended_ok`.
pub proof fn lemma_appended_of(
    logs0: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    ids: ISet<DeviceId>,
    l0: SubmitLog,
    new: Submission,
    at: EventRef,
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        entry_known(new) == known_of(held.0, held.1),
        entry_waits(new) == waits_of(sid, held.0, held.1),
        num_after(l0, entry_known(new), entry_num(new)),
        tokens_before_event(held.0, at),
        tokens_before_event(held.1, at),
        known_named(logs0, sid, known_of(held.0, held.1)),
        tickets_in(known_of(held.0, held.1), ids),
    ensures
        appended_ok(logs0, sid, ids, l0, new, at),
{
    reveal(appended_ok);
    lemma_named_before_of(held.0, held.1, at);
    lemma_waits_held_of(new, sid, held.0, held.1);
}

/// The `Done` tokens of an `Op` entry of occurrence `o` name only `o`, so they are before every
/// later `e`.
pub proof fn lemma_entry_known_before(sid: SessionId, dev: DeviceId, s: Submission, e: EventRef)
    requires
        s is Op,
        ref_lt(s->Op_at, e),
    ensures
        tokens_before_event(seq![entry_dones(sid, dev, s)], e),
{
    reveal(entry_dones);
    reveal(coral_spec::execution::run::entry_has);
    assert forall|i: int, k: Know|
        0 <= i < 1 && #[trigger] seq![entry_dones(sid, dev, s)][i].contains(k) implies match k {
        Know::Done(_, _, o, _) => ref_lt(o, e),
        Know::Submitted(_, _, o, _) => ref_lt(o, e),
    } by {
        assert(seq![entry_dones(sid, dev, s)][i] == entry_dones(sid, dev, s));
    }
}

/// A fresh log is in order.
pub(crate) proof fn lemma_empty_ordered(gpu: bool)
    ensures
        ordered(Seq::empty(), gpu),
{
    reveal(ordered);
    reveal(log_on_queues);
    reveal(entries_wf);
}

/// One more `Op`, on one of the log's queues and of an occurrence after all others, keeps a log in
/// order.
pub(crate) proof fn lemma_push_ordered(log: SubmitLog, gpu: bool, s: Submission)
    requires
        ordered(log, gpu),
        before_log(log, s->Op_at),
        s is Op,
        s->Op_stream == STEPS || (gpu && s->Op_stream == COPY_QUEUE),
    ensures
        ordered(log.push(s), gpu),
{
    reveal(ordered);
    reveal(log_on_queues);
    reveal(entry_has);
    let l2 = log.push(s);
    assert forall|n: int| 0 <= n < l2.len() implies on_queues(#[trigger] l2[n], gpu) by {
        if n < log.len() {
            assert(l2[n] == log[n]);
        }
    }
    assert forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_has(l2[n1], o1), entry_has(l2[n2], o2)]
        0 <= n1 < n2 < l2.len() && entry_has(l2[n1], o1) && entry_has(l2[n2], o2) implies ref_lt(
        o1,
        o2,
    ) by {
        assert(l2[n1] == log[n1]);
        if n2 < log.len() {
            assert(l2[n2] == log[n2]);
        } else {
            assert(entry_before(log[n1], s->Op_at));
        }
    }
    assert forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_saw(l2[n1]).contains(o1), entry_has(l2[n2], o2)]
        0 <= n1 < n2 < l2.len() && entry_saw(l2[n1]).contains(o1) && entry_has(
            l2[n2],
            o2,
        ) implies ref_lt(o1, o2) by {
        assert(l2[n1] == log[n1]);
        if n2 < log.len() {
            assert(l2[n2] == log[n2]);
        } else {
            assert(entry_before(log[n1], s->Op_at));
        }
    }
    reveal(entries_wf);
    assert forall|n: int, e1: EventRef, e2: EventRef|
        0 <= n < l2.len() && #[trigger] entry_edges(l2[n]).contains((e1, e2)) implies ref_lt(e1, e2)
        && entry_has(l2[n], e1) && entry_has(l2[n], e2) by {
        if n < log.len() {
            assert(l2[n] == log[n]);
        }
    }
}

/// One more `Saw` that lists nothing keeps a log in order: it holds no occurrence and is on no
/// stream.
pub(crate) proof fn lemma_push_saw_ordered(log: SubmitLog, gpu: bool, s: Submission)
    requires
        ordered(log, gpu),
        s is Saw,
        entry_saw(s) == ISet::<EventRef>::empty(),
    ensures
        ordered(log.push(s), gpu),
{
    reveal(ordered);
    reveal(log_on_queues);
    reveal(entry_has);
    reveal(entries_wf);
    let l2 = log.push(s);
    assert forall|n: int| 0 <= n < l2.len() implies on_queues(#[trigger] l2[n], gpu) by {
        if n < log.len() {
            assert(l2[n] == log[n]);
        }
    }
    assert forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_has(l2[n1], o1), entry_has(l2[n2], o2)]
        0 <= n1 < n2 < l2.len() && entry_has(l2[n1], o1) && entry_has(l2[n2], o2) implies ref_lt(
        o1,
        o2,
    ) by {
        assert(l2[n1] == log[n1]);
        assert(l2[n2] == log[n2]);
    }
    assert forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_saw(l2[n1]).contains(o1), entry_has(l2[n2], o2)]
        0 <= n1 < n2 < l2.len() && entry_saw(l2[n1]).contains(o1) && entry_has(
            l2[n2],
            o2,
        ) implies ref_lt(o1, o2) by {
        assert(l2[n1] == log[n1]);
        assert(l2[n2] == log[n2]);
    }
    assert forall|n: int, e1: EventRef, e2: EventRef|
        0 <= n < l2.len() && #[trigger] entry_edges(l2[n]).contains((e1, e2)) implies ref_lt(e1, e2)
        && entry_has(l2[n], e1) && entry_has(l2[n], e2) by {
        if n < log.len() {
            assert(l2[n] == log[n]);
        }
    }
}

/// Evidence for exactly the ticket tokens of an entry holds exactly that entry's `Done` tokens.
pub proof fn lemma_dones_of_entry(sid: SessionId, dev: DeviceId, entry: Submission, ds: ISet<Know>)
    requires
        dones_of(entry_tokens(sid, dev, entry), ds),
    ensures
        ds == entry_dones(sid, dev, entry),
{
    reveal(dones_of);
    reveal(entry_tokens);
    reveal(entry_dones);
    assert forall|k: Know| #[trigger]
        ds.contains(k) <==> entry_dones(sid, dev, entry).contains(k) by {
        if ds.contains(k) {
            match k {
                Know::Done(s, n, e, x) => {
                    assert(entry_tokens(sid, dev, entry).contains(Know::Submitted(s, n, e, x)));
                },
                _ => {},
            }
        }
        if entry_dones(sid, dev, entry).contains(k) {
            let e = choose|e: EventRef| #[trigger]
                coral_spec::execution::run::entry_has(entry, e) && k == Know::Done(
                    sid,
                    entry_num(entry),
                    e,
                    dev,
                );
            assert(entry_tokens(sid, dev, entry).contains(
                Know::Submitted(sid, entry_num(entry), e, dev),
            ));
        }
    }
    assert(ds =~= entry_dones(sid, dev, entry));
}

/// Each `Done` of evidence that satisfies `dones_of_session` is of that session.
pub proof fn lemma_held_of_elim(held: Seq<&Done>, sid: SessionId, j: int)
    requires
        dones_of_session(held, sid),
        0 <= j < held.len(),
    ensures
        held[j].sid() == sid,
{
}

/// `dones_of_session` from its definition, for callers outside this module.
pub proof fn lemma_held_of(held: Seq<&Done>, sid: SessionId)
    requires
        forall|i: int| 0 <= i < held.len() ==> (#[trigger] held[i]).sid() == sid,
    ensures
        dones_of_session(held, sid),
{
}

/// A `Done` whose tokens are an `Op` entry's is of that entry's session.
pub(crate) proof fn lemma_done_sid(d: Done, sid: SessionId, dev: DeviceId, s: Submission)
    requires
        s is Op,
        d.tokens() == entry_dones(sid, dev, s),
    ensures
        d.sid() == sid,
{
    reveal(Done::tokens);
    reveal(entry_dones);
    reveal(coral_spec::execution::run::entry_has);
    let k0 = Know::Done(sid, entry_num(s), s->Op_at, dev);
    assert(coral_spec::execution::run::entry_has(s, s->Op_at));
    assert(entry_dones(sid, dev, s).contains(k0));
    assert(d.tokens().contains(k0));
}

/// Evidence that holds the `Done` of occurrence `e` on device `dev` justifies the host-observed
/// wait on it, in both forms in which the calls state their waits.
pub proof fn lemma_held_has_wait(held: Seq<&Done>, sid: SessionId, dev: DeviceId, e: EventRef)
    requires
        dones_of_session(held, sid),
        dones_back_wait(held, sid, dev, e),
    ensures
        held_waits(Seq::empty(), held).contains(Wait::HostObserved(e, dev)),
        waits_of(sid, Seq::<ISet<Know>>::empty(), done_sets(held)).contains(
            Wait::HostObserved(e, dev),
        ),
{
    assert forall|i: int| 0 <= i < held.len() implies (#[trigger] held[i]).tokens() == done_sets(
        held,
    )[i] && held[i].sid() == sid by {}
    let t: Seq<&Submitted> = Seq::empty();
    lemma_held(t, held, sid, Seq::<ISet<Know>>::empty(), done_sets(held));
}

/// An empty log is before every occurrence.
pub proof fn lemma_before_empty(log: SubmitLog, e: EventRef)
    requires
        log.len() == 0,
    ensures
        before_log(log, e),
{
}

/// The `Done` tokens of an entry of a log before `e` name only occurrences before `e`.
pub proof fn lemma_logged_known_before(
    sid: SessionId,
    dev: DeviceId,
    log: SubmitLog,
    n: int,
    e: EventRef,
)
    requires
        before_log(log, e),
        0 <= n < log.len(),
    ensures
        tokens_before_event(seq![entry_dones(sid, dev, log[n])], e),
{
    reveal(entry_dones);
    let ts = seq![entry_dones(sid, dev, log[n])];
    assert(entry_before(log[n], e));
    assert forall|i: int, k: Know|
        0 <= i < ts.len() && #[trigger] ts[i].contains(k) implies match k {
        Know::Done(_, _, o, _) => ref_lt(o, e),
        Know::Submitted(_, _, o, _) => ref_lt(o, e),
    } by {
        assert(ts[i] == entry_dones(sid, dev, log[n]));
    }
}

/// If one `Done` of the evidence is of occurrence `e` on device `dev`, the evidence justifies the
/// host-observed wait on it (`dones_back_wait`).
pub proof fn lemma_held_has(
    held: Seq<&Done>,
    sid: SessionId,
    dev: DeviceId,
    e: EventRef,
    i: int,
    num: nat,
)
    requires
        0 <= i < held.len(),
        held[i].tokens().contains(Know::Done(sid, num, e, dev)),
    ensures
        dones_back_wait(held, sid, dev, e),
{
    reveal(waits_of);
    let ds = done_sets(held);
    assert(ds.len() == held.len() && ds[i] == held[i].tokens());
    assert(ds[i].contains(Know::Done(sid, num, e, dev)));
    let x = Wait::HostObserved(e, dev);
    assert(exists|i2: int, n: nat|
        0 <= i2 < ds.len() && #[trigger] ds[i2].contains(Know::Done(sid, n, e, dev)));
    let ts = Seq::<ISet<Know>>::empty();
    assert(waits_of(sid, ts, ds).contains(x) <==> match x {
        Wait::Device(e, dev) => exists|i: int, n: nat|
            0 <= i < ts.len() && #[trigger] ts[i].contains(Know::Submitted(sid, n, e, dev)),
        Wait::HostObserved(e, dev) => exists|i: int, n: nat|
            0 <= i < ds.len() && #[trigger] ds[i].contains(Know::Done(sid, n, e, dev)),
    });
}

} // verus!

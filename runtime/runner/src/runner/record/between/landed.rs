//! **A readback that landed**: its slot with the proof that it finished (`FinishedReadback`), what
//! lets the host read that slot (`landed_ok`, `lemma_may_read`), what the host read leaves
//! (`lemma_read_done`), and the name of that read in the session's list (`lemma_read_named`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

// ---------------------------------------------------------------- A readback that landed
/// A slot whose readback has finished, with the proof.
pub struct FinishedReadback<B: Backend> {
    /// The device it was read back from.
    pub dev: usize,
    /// The slot.
    pub slot: B::Slot,
    /// The readback's completion.
    pub done: Tracked<B::Completed>,
}

/// `x` is the slot of the readback `at`, which looks like `v`, and its evidence is good: the host
/// may read it, at any later occurrence.
#[verifier::opaque]
pub closed spec fn landed_ok<B: Backend>(
    s: Sides<B>,
    x: FinishedReadback<B>,
    at: EventRef,
    v: SlotView,
) -> bool {
    let e = x.done@.done();
    &&& (x.dev as int) < s.devices().len() && B::slot(&x.slot) == v
    &&& slot_fits_device(s, x.dev as int, v, false) && v.holds == Some(at)
    &&& e.sid() == s.sid() && sets_named(s, seq![e.tokens()]) && done_has(s, x.dev as int, e, at)
    &&& forall|b: EventRef| ref_lt(at, b) ==> #[trigger] tokens_before_event(seq![e.tokens()], b)
    &&& exists|n: int| #[trigger] readback_entry_finished(s, x.dev as int, at, n, e)
}

/// Entry `n` of device `d`'s run log is the readback `at`'s, an `Op` of it, and `e` is exactly its
/// `Done`.
pub closed spec fn readback_entry_finished<B: Backend>(
    s: Sides<B>,
    d: int,
    at: EventRef,
    n: int,
    e: Done,
) -> bool {
    let log = run_log(s.devices()[d].view());
    &&& 0 <= n < log.len() && op_at(log[n], at)
    &&& e.tokens() == entry_dones(s.sid(), s.devices()[d].view().device, log[n])
}

/// The slot that a finished readback gave back has landed (`landed_ok`).
pub proof fn lemma_finished_readback<B: Backend>(
    s: Sides<B>,
    seen: Option<SeenEnd>,
    k: nat,
    t: (usize, B::Ticket),
    at: EventRef,
    range: DevRange,
    x: FinishedReadback<B>,
)
    requires
        ready_for_record(s, seen, k),
        is_readback_ticket(s, t, at, range),
        x.dev == t.0,
        dones_of(tokens(&t.1), dones(&x.done@)),
        B::ticket_slot(&t.1) == Some(B::slot(&x.slot)),
    ensures
        landed_ok(s, x, at, B::slot(&x.slot)),
        B::slot(&x.slot).range == range,
{
    reveal(is_readback_ticket);
    lemma_ticket_done(s, seen, k, t, at, true, x.done@);
    lemma_ticket_here(s, t, at, true);
    reveal(landed_ok);
    reveal(sets_ok);
    assert(last_sets::<B>(Some(x.done@)) =~= seq![x.done@.done().tokens()]);
    reveal(ticket_in);
    let n = choose|n: int| #[trigger] is_entry(s, t, at, true, n);
    let v = s.devices()[t.0 as int].view();
    lemma_dones_of_entry(s.sid(), v.device, run_log(v)[n], dones(&x.done@));
    assert(readback_entry_finished(s, x.dev as int, at, n, x.done@.done()));
}

/// A landed slot stays one as the logs grow.
pub proof fn lemma_finished_readback_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    x: FinishedReadback<B>,
    at: EventRef,
    v: SlotView,
)
    requires
        landed_ok(s0, x, at, v),
        grew(s0, s1),
    ensures
        landed_ok(s1, x, at, v),
{
    reveal(landed_ok);
    lemma_grew_facts(s0, s1);
    lemma_slot_grew(s0, s1, x.dev as int, v, false);
    let ts = seq![x.done@.done().tokens()];
    assert forall|i: int| 0 <= i < ts.len() implies known_named(
        s1.logs(),
        s1.sid(),
        #[trigger] ts[i],
    ) by {
        lemma_known_named_grows(s0.logs(), s1.logs(), s0.sid(), ts[i]);
    }
    reveal(done_has);
    reveal(same_handle);
    assert(same_handle(s0.devices()[x.dev as int].view(), s1.devices()[x.dev as int].view()));
    let n = choose|n: int| #[trigger]
        readback_entry_finished(s0, x.dev as int, at, n, x.done@.done());
    reveal(grew);
    let (l0, l1) = (
        run_log(s0.devices()[x.dev as int].view()),
        run_log(s1.devices()[x.dev as int].view()),
    );
    assert(l0.is_prefix_of(l1));
    assert(l1.subrange(0, l0.len() as int)[n] == l1[n]);
    assert(readback_entry_finished(s1, x.dev as int, at, n, x.done@.done()));
}

/// What `Sides::host_read` asks, with `held` the readback's evidence alone.
pub proof fn lemma_may_read<B: Backend>(
    s: Sides<B>,
    x: FinishedReadback<B>,
    at: EventRef,
    v: SlotView,
    e: EventRef,
    held: Seq<&Done>,
)
    requires
        s.inv(),
        landed_ok(s, x, at, v),
        ref_lt(at, e),
        held.len() == 1 && *held[0] == x.done@.done(),
    ensures
        dones_of_session(held, s.sid()),
        tokens_before_event(done_sets(held), e),
        known_named(s.logs(), s.sid(), held_known(Seq::empty(), held)),
        B::slot(&x.slot).holds == Some(at),
        dones_back_wait(held, s.sid(), s.devices()[x.dev as int].view().device, at),
        (x.dev as int) < s.devices().len(),
        s.devices()[x.dev as int].view().hosts.contains(v.range.device()),
        v.on == (
            s.sid(),
            s.devices()[x.dev as int].view().device,
            s.devices()[x.dev as int].view().number,
        ),
{
    reveal(landed_ok);
    reveal(slot_fits_device);
    assert(done_sets(held) =~= seq![x.done@.done().tokens()]);
    assert(tokens_before_event(seq![x.done@.done().tokens()], e));
    lemma_held_of(held, s.sid());
    event_lemmas::lemma_waits_ok::<B>(s, Seq::empty(), held, e);
    reveal(done_has);
    let dev = s.devices()[x.dev as int].view().device;
    let num = choose|num: nat| #[trigger]
        x.done@.done().tokens().contains(Know::Done(s.sid(), num, at, dev));
    lemma_held_has(held, s.sid(), dev, at, 0, num);
}

/// **After the host read slot `x`** as occurrence `e` of an earlier record than `k`, on host `j`:
/// the logs grew by that entry, the next record may still come, and the slot is an outbox again.
pub proof fn lemma_read_done<B: Backend>(
    s: (Sides<B>, Sides<B>),
    seen: Option<SeenEnd>,
    k: nat,
    j: int,
    e: EventRef,
    x: (FinishedReadback<B>, EventRef),
    after: Outbox<B>,
)
    requires
        ready_for_record(s.0, seen, k),
        landed_ok(s.0, x.0, x.1, B::slot(&x.0.slot)),
        0 <= j < s.0.hosts().len(),
        e.step < k,
        s.1.inv() && s.1.live() && s.1.sid() == s.0.sid() && s.1.arena() == s.0.arena()
            && s.1.devices() == s.0.devices() && s.1.hosts().len() == s.0.hosts().len(),
        forall|i: int|
            0 <= i < s.0.hosts().len() && i != j ==> #[trigger] s.1.hosts()[i] == s.0.hosts()[i],
        s.1.hosts()[j].host() == s.0.hosts()[j].host(),
        s.1.hosts()[j].log() == s.0.hosts()[j].log().push(s.1.hosts()[j].log().last()),
        op_at(s.1.hosts()[j].log().last(), e),
        after.last@ matches Some(d) && d.tokens() == entry_dones(
            s.0.sid(),
            s.0.hosts()[j].host(),
            s.1.hosts()[j].log().last(),
        ),
        B::slot(&after.slot) == B::slot(&x.0.slot),
    ensures
        grew(s.0, s.1),
        ready_for_record(s.1, seen, k),
        box_ok(s.1, x.0.dev as int, after, k),
        (x.0.dev as int) < s.1.devices().len(),
        forall|b: EventRef|
            ref_lt(e, b) && s.0.next_on_host(j, e) ==> #[trigger] s.1.next_on_host(j, b),
{
    let (s0, s1) = s;
    let (l0, l1) = (s0.hosts()[j].log(), s1.hosts()[j].log());
    let n = l0.len() as int;
    assert(grew(s0, s1)) by {
        reveal(ready_for_record);
        reveal(grew);
        reveal(same_handle);
        assert forall|i: int| 0 <= i < s0.hosts().len() implies (
        #[trigger] s0.hosts()[i]).log().is_prefix_of(s1.hosts()[i].log()) by {
            if i == j {
                assert(l1.subrange(0, n) =~= l0);
            }
        }
    }
    let first = record_start(k);
    lemma_start(k, e);
    assert(ready_for_record(s1, seen, k)) by {
        reveal(ready_for_record);
        assert forall|d: int| 0 <= d < s1.devices().len() implies s1.next_on_device(d, first) by {
            assert(s0.next_on_device(d, first));
        }
        assert forall|i: int| 0 <= i < s1.hosts().len() implies s1.next_on_host(i, first) by {
            assert(s0.next_on_host(i, first));
            if i == j {
                lemma_op_before(l1.last(), first);
                lemma_before_push(l0, l1.last(), first);
            }
        }
        lemma_sets_grew(s0, s1, seen_sets(seen), k, k);
    }
    let d = after.last@->0;
    let host = s1.hosts()[j].host();
    s1.lemma_logs_are_logs(s1.logs());
    assert(s1.logs().contains_key(host) && s1.logs()[host] == l1) by {
        reveal(Sides::logs_are);
    }
    assert(s1.next_on_host(j, first)) by {
        reveal(ready_for_record);
    }
    assert(entry_has(l1[n], e)) by {
        reveal(entry_has);
    }
    assert(l1[n] == l1.last());
    lemma_entry_done(s1, host, l1, n, d, e, k);
    assert(box_ok(s1, x.0.dev as int, after, k)) by {
        reveal(landed_ok);
        reveal(box_ok);
        lemma_slot_grew(s0, s1, x.0.dev as int, B::slot(&after.slot), false);
        assert(box_sets(after.last@) =~= seq![d.tokens()]);
    }
    assert((x.0.dev as int) < s1.devices().len()) by {
        reveal(landed_ok);
    }
    assert forall|b: EventRef|
        ref_lt(e, b) && s0.next_on_host(j, e) implies #[trigger] s1.next_on_host(j, b) by {
        lemma_before_later(l0, e, b);
        lemma_op_before(l1.last(), b);
        lemma_before_push(l0, l1.last(), b);
    }
}

/// **The host read is named** (`read_listed`): it held exactly the `Done` of its readback, a placed
/// readback of a listed record (`rb`) whose entry is the one the landed slot's evidence is of.
pub proof fn lemma_read_named<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    x: (FinishedReadback<B>, EventRef),
    rb: (int, int),
    y: LoggedHostRead,
    held: Seq<&Done>,
)
    requires
        s.0.inv(),
        landed_ok(s.0, x.0, x.1, B::slot(&x.0.slot)),
        submissions_logged(s.0, recs),
        submissions_numbered(recs),
        0 <= rb.0 < recs.len() && 0 <= rb.1 < recs[rb.0].placed.len() && recs[rb.0].placed.len()
            == recs[rb.0].ws.len(),
        recs[rb.0].ws[rb.1].work is Read && recs[rb.0].ws[rb.1].work->Read_dst == y.src,
        recs[rb.0].ws[rb.1].owner == LogOwner::Device(x.0.dev) && occurrence(
            recs[rb.0].k,
            recs[rb.0].ws[rb.1],
        ) == x.1,
        y.rb == (x.1, s.0.devices()[x.0.dev as int].view().device) && y.at.step == x.1.step,
        y.j < s.1.hosts().len() && y.n < s.1.hosts()[y.j as int].log().len(),
        s.1.devices() == s.0.devices() && s.1.sid() == s.0.sid() && s.1.uses_copy_stream()
            == s.0.uses_copy_stream(),
        dones_of_session(held, s.0.sid()) && held.len() == 1 && *held[0] == x.0.done@.done(),
        dones_back_wait(held, s.0.sid(), s.0.devices()[x.0.dev as int].view().device, x.1),
        s.1.hosts()[y.j as int].log()[y.n as int]->Op_waits == held_waits(Seq::empty(), held),
        s.1.hosts()[y.j as int].log()[y.n as int]->Op_known == held_known(Seq::empty(), held),
        s.1.hosts()[y.j as int].log()[y.n as int] is Op,
    ensures
        read_listed(s.1, recs, y),
{
    let (s0, s1) = s;
    let (p, i) = rb;
    let d = x.0.dev as int;
    let dev = s0.devices()[d].view().device;
    let e = x.0.done@.done();
    let log = run_log(s0.devices()[d].view());
    reveal(landed_ok);
    let n = choose|n: int| #[trigger] readback_entry_finished(s0, d, x.1, n, e);
    // The readback's placed entry is that entry: one log holds one occurrence once.
    lemma_submission_logged(s0, recs, p, i);
    lemma_log_of_owners(s0);
    lemma_log_of_owners(s1);
    let m = recs[p].placed[i].1 as int;
    assert(log_of(s0, LogOwner::Device(x.0.dev)) == log);
    assert(entry_has(log[m], x.1));
    reveal(entry_has);
    assert(entry_has(log[n], x.1));
    if n != m {
        s0.lemma_logs_are_logs(s0.logs());
        s0.lemma_logs_ops(s0.logs());
        reveal(Sides::logs_are);
        assert(s0.logs().contains_key(dev) && s0.logs()[dev] == log);
        if n < m {
            assert(ref_lt(x.1, x.1));
        } else {
            assert(ref_lt(x.1, x.1));
        }
    }
    // What the read held: that Done alone.

    lemma_held_has_wait(held, s0.sid(), dev, x.1);
    let t: Seq<&coral_runtime_submission::tokens::Submitted> = Seq::empty();
    coral_runtime_plugin::plugin::held::lemma_held(
        t,
        held,
        s0.sid(),
        Seq::<ISet<Know>>::empty(),
        done_sets(held),
    );
    reveal(known_of);
    assert(done_sets(held) =~= seq![e.tokens()]);
    assert forall|kn: Know|
        known_of(Seq::<ISet<Know>>::empty(), seq![e.tokens()]).contains(kn)
            <==> e.tokens().contains(kn) by {
        if e.tokens().contains(kn) {
            assert(seq![e.tokens()][0].contains(kn));
        }
    }
    assert(known_of(Seq::<ISet<Know>>::empty(), seq![e.tokens()]) =~= e.tokens());
    assert(recs[p].k == p) by {
        reveal(submissions_numbered);
    }
    lemma_readback_intro(s1, recs[p], i, y);
    lemma_read_listed_intro(s1, recs, y, p, i);
}

/// What `landed_ok` says of the slot: how it looks, and that its device is one of the sides'.
pub proof fn lemma_finished_readback_view<B: Backend>(
    s: Sides<B>,
    x: FinishedReadback<B>,
    at: EventRef,
    v: SlotView,
)
    requires
        landed_ok(s, x, at, v),
    ensures
        B::slot(&x.slot) == v && (x.dev as int) < s.devices().len(),
{
    reveal(landed_ok);
}

/// **An outbox that landed lies on a host**, one of those that its handle serves.
pub proof fn lemma_finished_outbox_on_host<B: Backend>(
    s: Sides<B>,
    d: Deployment,
    x: FinishedReadback<B>,
    at: EventRef,
    v: SlotView,
)
    requires
        runs_on(s, d),
        handles_match_deployment(s.devices()),
        landed_ok(s, x, at, v),
    ensures
        coral_spec::execution::plan_verifier::is_host(d.devices, v.range.device()),
{
    reveal(landed_ok);
    reveal(slot_fits_device);
    lemma_serves_hosts(s, d, x.dev as int, v.range.device());
}

} // verus!

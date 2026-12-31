//! **A finished record**: each of its tickets is observed (`observe_record`), noted as seen
//! (`note_record`) and returned (`release_record_slots`). Every function states what it left with
//! `stands::stands`.
use crate::session::path::view::PathView;
use coral_runtime_runner::runner::record::between::DeviceTickets;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::{Backend, Device, Fault, HostKernel};
use coral_runtime_plugin::plugin::held::SeenEnd;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::SharesCompletion;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use {
    super::stands::*,
    crate::session::path::groups::*,
    coral_runtime_runner::runner::record::between::{
        all_tickets_seen, flying_ok, grew, lemma_record_tickets, lemma_grew_trans, lemma_may_note,
        lemma_noted_ticket, lemma_of_record, lemma_of_record_grew, lemma_ticket_has_entry,
        lemma_ticket_here, lemma_ticket_noted, lemma_ticket_seen_grew, lemma_is_upload_ticket,
        of_record, ticket_seen,
    },
    coral_runtime_runner::runner::record::LogOwner,
    coral_runtime_plugin::plugin::backend::{completes, dones_of},
    coral_runtime_plugin::plugin::held::{dones, tokens, HoldsDone, HoldsSubmitted},
};
use vstd::prelude::*;

verus! {

/// The path that a call works on, the deployment, and the record.
pub(super) type For<B, K> = Ghost<(PathView<B, K>, Deployment, nat)>;

/// The completions of a list of tickets, one for each ticket.
type Ends<B> = Vec<Tracked<<B as Device>::Completed>>;

/// `c` is the completion of ticket `t`.
pub(in crate::session::path) open spec fn ended<B: Backend>(
    t: (usize, B::Ticket),
    c: B::Completed,
) -> bool {
    dones_of(tokens(&t.1), dones(&c)) && completes(t.1.submitted(), c.done())
}

/// The completions of one invocation's tickets: of its uploads, its last launches, its readbacks
/// and its copies to and from host cache slots.
pub(in crate::session::path) struct InvocationCompletions<B: Backend> {
    /// Those of its uploads.
    pub uploads: Vec<Tracked<B::Completed>>,
    /// Those of its last launches.
    pub lasts: Vec<Tracked<B::Completed>>,
    /// Those of its readbacks.
    pub reads: Vec<Tracked<B::Completed>>,
    /// Those of its copies into host cache slots and out of them.
    pub copies: Vec<Tracked<B::Completed>>,
}

/// `o` has the completions of the tickets `f`, one for each ticket.
#[verifier::opaque]
pub(in crate::session::path) open spec fn completions_match_tickets<B: Backend>(
    f: DeviceTickets<B>,
    o: InvocationCompletions<B>,
) -> bool {
    &&& o.uploads@.len() == f.uploads@.len() && o.lasts@.len() == f.lasts@.len() && o.reads@.len()
        == f.reads@.len() && o.copies@.len() == f.kept@.len()
    &&& forall|j: int|
        0 <= j < f.uploads@.len() ==> ended::<B>(#[trigger] f.uploads@[j], o.uploads@[j]@)
    &&& forall|j: int| 0 <= j < f.lasts@.len() ==> ended::<B>(#[trigger] f.lasts@[j], o.lasts@[j]@)
    &&& forall|j: int| 0 <= j < f.reads@.len() ==> ended::<B>(#[trigger] f.reads@[j], o.reads@[j]@)
    &&& forall|j: int| 0 <= j < f.kept@.len() ==> ended::<B>(#[trigger] f.kept@[j], o.copies@[j]@)
}

/// Every ticket of `f` belongs to record `k`.
#[verifier::opaque]
pub(super) open spec fn all_of<B: Backend>(s: Sides<B>, k: nat, f: DeviceTickets<B>) -> bool {
    &&& forall|j: int| 0 <= j < f.uploads@.len() ==> of_record(s, k, #[trigger] f.uploads@[j])
    &&& forall|j: int| 0 <= j < f.lasts@.len() ==> of_record(s, k, #[trigger] f.lasts@[j])
    &&& forall|j: int| 0 <= j < f.reads@.len() ==> of_record(s, k, #[trigger] f.reads@[j])
    &&& forall|j: int| 0 <= j < f.kept@.len() ==> of_record(s, k, #[trigger] f.kept@[j])
}

/// `all_of` follows from what the path says about the record's tickets.
pub(super) proof fn lemma_all_of<B: Backend>(
    s: Sides<B>,
    recs: Seq<coral_runtime_runner::runner::record::kept::InvocationSubmission>,
    k: int,
    f: DeviceTickets<B>,
)
    requires
        record_tickets_current(s, recs, k, f),
        0 <= k,
    ensures
        all_of(s, k as nat, f),
{
    reveal(record_tickets_current);
    let ws = recs[k].ws;
    lemma_record_tickets(s, k as nat, ws, f);
    assert forall|j: int| 0 <= j < f.uploads@.len() implies of_record(
        s,
        k as nat,
        #[trigger] f.uploads@[j],
    ) by {
        lemma_is_upload_ticket(s, k as nat, f.uploads@[j]);
    }
    assert forall|j: int| 0 <= j < f.reads@.len() implies of_record(
        s,
        k as nat,
        #[trigger] f.reads@[j],
    ) by {
        coral_runtime_runner::runner::record::between::lemma_read_of_record(s, k as nat, ws, f, j);
    }
    reveal(all_of);
}

/// `all_of` still holds in longer logs.
pub(super) proof fn lemma_all_of_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    f: DeviceTickets<B>,
)
    requires
        all_of(s0, k, f),
        grew(s0, s1),
    ensures
        all_of(s1, k, f),
{
    reveal(all_of);
    assert forall|j: int| 0 <= j < f.uploads@.len() implies of_record(
        s1,
        k,
        #[trigger] f.uploads@[j],
    ) by {
        lemma_of_record_grew(s0, s1, k, f.uploads@[j]);
    }
    assert forall|j: int| 0 <= j < f.lasts@.len() implies of_record(
        s1,
        k,
        #[trigger] f.lasts@[j],
    ) by {
        lemma_of_record_grew(s0, s1, k, f.lasts@[j]);
    }
    assert forall|j: int| 0 <= j < f.reads@.len() implies of_record(
        s1,
        k,
        #[trigger] f.reads@[j],
    ) by {
        lemma_of_record_grew(s0, s1, k, f.reads@[j]);
    }
    assert forall|j: int| 0 <= j < f.kept@.len() implies of_record(
        s1,
        k,
        #[trigger] f.kept@[j],
    ) by {
        lemma_of_record_grew(s0, s1, k, f.kept@[j]);
    }
}

// ---------------------------------------------------------------- Observed
/// Whether the work of ticket `t` has finished. `wait`: waits until it has.
fn observe_ticket<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    t: &(usize, B::Ticket),
    wait: bool,
    g: For<B, K>,
) -> (r: Result<Option<Tracked<B::Completed>>, (usize, Fault)>)
    requires
        stands(g@.0, g@.1, *old(sides), g@.0.free),
        old(sides).inv() && of_record(*old(sides), g@.2, *t),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        final(sides).live() == (r is Ok) && (wait && r is Ok ==> r->Ok_0 is Some),
        r is Ok ==> stands(g@.0, g@.1, *final(sides), g@.0.free),
        r matches Ok(Some(c)) ==> ended::<B>(*t, c@),
{
    let ghost s0 = *sides;
    proof {
        let at = lemma_of_record(s0, g@.2, *t);
        lemma_ticket_here(s0, *t, at, false);
        reveal(stands);
    }
    let r = sides.observe(t.0, &t.1, wait);
    proof {
        lemma_quiet_call(g@.0, g@.1, s0, *sides, g@.0.free, t.0, r is Ok);
    }
    match r {
        Ok(c) => Ok(c),
        Err(fault) => Err((t.0, fault)),
    }
}

/// Whether the work of all tickets `ts` has finished. `wait`: waits until it has. `Ok(None)`: some
/// of it has not.
fn observe_tickets<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    ts: &[(usize, B::Ticket)],
    wait: bool,
    g: For<B, K>,
) -> (r: Result<Option<Ends<B>>, (usize, Fault)>)
    requires
        stands(g@.0, g@.1, *old(sides), g@.0.free),
        old(sides).inv() && forall|j: int|
            0 <= j < ts@.len() ==> of_record(*old(sides), g@.2, #[trigger] ts@[j]),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        final(sides).live() == (r is Ok) && (wait && r is Ok ==> r->Ok_0 is Some),
        r is Ok ==> stands(g@.0, g@.1, *final(sides), g@.0.free),
        r matches Ok(Some(cs)) ==> cs@.len() == ts@.len() && forall|j: int|
            0 <= j < ts@.len() ==> ended::<B>(#[trigger] ts@[j], cs@[j]@),
{
    let ghost s0 = *sides;
    let mut out: Vec<Tracked<B::Completed>> = Vec::with_capacity(ts.len());
    let mut i: usize = 0;
    proof {
        lemma_quiet_same(s0);
        reveal(stands);
    }
    while i < ts.len()
        invariant
            i <= ts@.len() && out@.len() == i && s0 == *old(sides),
            quiet(s0, *sides) && sides.inv() && sides.live(),
            stands(g@.0, g@.1, *sides, g@.0.free),
            forall|j: int| 0 <= j < ts@.len() ==> of_record(s0, g@.2, #[trigger] ts@[j]),
            forall|j: int| 0 <= j < i ==> ended::<B>(#[trigger] ts@[j], out@[j]@),
        decreases ts@.len() - i,
    {
        let ghost s1 = *sides;
        proof {
            reveal(quiet);
            lemma_of_record_grew(s0, s1, g@.2, ts@[i as int]);
        }
        let r = observe_ticket::<B, K>(sides, &ts[i], wait, g);
        proof {
            lemma_quiet_trans(s0, s1, *sides);
            assert(s0 == *old(sides));
        }
        match r {
            Ok(Some(c)) => out.push(c),
            Ok(None) => return Ok(None),
            Err(e) => return Err(e),
        }
        i += 1;
    }
    Ok(Some(out))
}

/// **Whether all work of one record has finished on every GPU.** The readbacks are queried last,
/// since they come after the rest of the record on their streams. Each query is a call of the
/// driver, and a call after the end of the step keeps the GPU idle. An upload is over soon after it
/// was submitted, so a caller that waits queries it while the step still runs. If several parts
/// failed, the fault of the one that is queried first is returned; each of them ends the session.
pub(super) fn observe_record<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    f: &DeviceTickets<B>,
    wait: bool,
    g: For<B, K>,
) -> (r: Result<Option<InvocationCompletions<B>>, (usize, Fault)>)
    requires
        stands(g@.0, g@.1, *old(sides), g@.0.free),
        old(sides).inv() && all_of(*old(sides), g@.2, *f),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        final(sides).live() == (r is Ok) && (wait && r is Ok ==> r->Ok_0 is Some),
        r is Ok ==> stands(g@.0, g@.1, *final(sides), g@.0.free),
        r matches Ok(Some(o)) ==> completions_match_tickets(*f, o),
{
    let ghost s0 = *sides;
    proof {
        reveal(all_of);
    }
    let uploads = match observe_tickets::<B, K>(sides, f.uploads.as_slice(), wait, g)? {
        Some(x) => x,
        None => return Ok(None),
    };
    let ghost s1 = *sides;
    proof {
        reveal(quiet);
        lemma_all_of_grew(s0, s1, g@.2, *f);
    }
    let lasts = observe_tickets::<B, K>(sides, f.lasts.as_slice(), wait, g);
    let ghost s2 = *sides;
    proof {
        lemma_quiet_trans(s0, s1, s2);
        lemma_all_of_grew(s0, s2, g@.2, *f);
    }
    let lasts = match lasts? {
        Some(x) => x,
        None => return Ok(None),
    };
    let reads = observe_tickets::<B, K>(sides, f.reads.as_slice(), wait, g);
    let ghost s3 = *sides;
    proof {
        lemma_quiet_trans(s0, s2, s3);
        lemma_all_of_grew(s0, s3, g@.2, *f);
    }
    let reads = match reads? {
        Some(x) => x,
        None => return Ok(None),
    };
    let kept = observe_tickets::<B, K>(sides, f.kept.as_slice(), wait, g);
    proof {
        lemma_quiet_trans(s0, s3, *sides);
    }
    let kept = match kept? {
        Some(x) => x,
        None => return Ok(None),
    };
    proof {
        reveal(completions_match_tickets);
    }
    Ok(Some(InvocationCompletions { uploads, lasts, reads, copies: kept }))
}

// ---------------------------------------------------------------- The ends
/// `all` has the end of each completion of `o`: those of the uploads, the last launches, the
/// readbacks and the host cache copies, in this order.
pub(in crate::session::path) open spec fn ends_in<B: Backend>(
    o: InvocationCompletions<B>,
    all: Seq<SeenEnd>,
) -> bool {
    let (a, b, c) = (o.uploads@.len() as int, o.lasts@.len() as int, o.reads@.len() as int);
    &&& all.len() == a + b + c + o.copies@.len()
    &&& forall|j: int| 0 <= j < a ==> (#[trigger] o.uploads@[j])@.done() == all[j].done()
    &&& forall|j: int| 0 <= j < b ==> (#[trigger] o.lasts@[j])@.done() == all[a + j].done()
    &&& forall|j: int| 0 <= j < c ==> (#[trigger] o.reads@[j])@.done() == all[a + b + j].done()
    &&& forall|j: int|
        0 <= j < o.copies@.len() ==> (#[trigger] o.copies@[j])@.done() == all[a + b + c + j].done()
}

/// The ends of one more list, after those of `all`. The completions stay with their slots.
fn more_ends<B: Backend>(cs: &[Tracked<B::Completed>], all: Tracked<Seq<SeenEnd>>) -> (r: Tracked<
    Seq<SeenEnd>,
>)
    ensures
        r@.len() == all@.len() + cs@.len(),
        forall|j: int| 0 <= j < all@.len() ==> #[trigger] r@[j] == all@[j],
        forall|j: int|
            0 <= j < cs@.len() ==> (#[trigger] cs@[j])@.done() == r@[all@.len() + j].done(),
{
    let ghost n = all@.len();
    let ghost was = all@;
    let tracked mut out = all.get();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len() && out.len() == n + i && n == was.len(),
            forall|j: int| 0 <= j < n ==> #[trigger] out[j] == was[j],
            forall|j: int| 0 <= j < i ==> (#[trigger] cs@[j])@.done() == out[n + j].done(),
        decreases cs@.len() - i,
    {
        let c: &Tracked<B::Completed> = &cs[i];
        proof {
            let tracked e = c.borrow().end();
            out.tracked_push(e);
        }
        i += 1;
    }
    Tracked(out)
}

/// The ends of all completions of a record.
pub(super) fn record_ends<B: Backend>(o: &InvocationCompletions<B>) -> (r: Tracked<Seq<SeenEnd>>)
    ensures
        ends_in(*o, r@),
{
    let none = Tracked(Seq::tracked_empty());
    let a = more_ends::<B>(o.uploads.as_slice(), none);
    let ghost a0 = a@;
    let b = more_ends::<B>(o.lasts.as_slice(), a);
    let ghost b0 = b@;
    let c = more_ends::<B>(o.reads.as_slice(), b);
    let ghost c0 = c@;
    let r = more_ends::<B>(o.copies.as_slice(), c);
    proof {
        let (x, y, z) = (o.uploads@.len() as int, o.lasts@.len() as int, o.reads@.len() as int);
        assert forall|j: int| 0 <= j < x implies (#[trigger] o.uploads@[j])@.done()
            == r@[j].done() by {
            assert(a0[0 + j] == b0[j] && b0[j] == c0[j] && c0[j] == r@[j]);
        }
        assert forall|j: int| 0 <= j < y implies (#[trigger] o.lasts@[j])@.done() == r@[x
            + j].done() by {
            assert(b0[x + j] == c0[x + j] && c0[x + j] == r@[x + j]);
        }
        assert forall|j: int| 0 <= j < z implies (#[trigger] o.reads@[j])@.done() == r@[x + y
            + j].done() by {
            assert(c0[x + y + j] == r@[x + y + j]);
        }
    }
    r
}

// ---------------------------------------------------------------- Written down as seen
/// One piece of evidence as a sequence, the form in which a call takes it.
pub(super) proof fn one_of<'t, C>(tracked c: &'t C) -> (tracked r: Seq<&'t C>)
    ensures
        r.len() == 1 && *r[0] == *c && r == seq![c],
{
    let tracked mut r = Seq::tracked_empty();
    r.tracked_push(c);
    assert(r =~= seq![c]);
    r
}

/// What a `Saw` left of the sides: longer logs, the same hosts, and a live session.
#[verifier::opaque]
pub(in crate::session::path) open spec fn noted_more<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, Deployment, nat),
    s0: Sides<B>,
    s1: Sides<B>,
) -> bool {
    grew(s0, s1) && s1.hosts() == s0.hosts() && s1.inv() && s1.live() && stands(
        g.0,
        g.1,
        s1,
        g.0.free,
    )
}

/// Notes on the GPU's log that ticket `t` finished.
fn note<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    t: &(usize, B::Ticket),
    c: &Tracked<B::Completed>,
    g: For<B, K>,
)
    requires
        old(sides).inv() && old(sides).live() && stands(g@.0, g@.1, *old(sides), g@.0.free),
        of_record(*old(sides), g@.2, *t) && ended::<B>(*t, c@),
    ensures
        noted_more(g@, *old(sides), *final(sides)),
        ticket_seen(*final(sides), *t),
{
    let ghost s0 = *sides;
    let ghost at = lemma_of_record(s0, g@.2, *t);
    let tracked held = one_of(c.borrow());
    proof {
        reveal(stands);
        lemma_may_note::<B>(s0, None, g@.0.next, *t, at, held);
    }
    sides.saw(t.0, Tracked(held));
    proof {
        let n = lemma_noted_ticket(s0, *sides, *t, at, c@);
        lemma_ticket_has_entry(s0, *t, at, n);
        lemma_ticket_noted(
            g@.0.host,
            (s0, *sides),
            g@.0.lists,
            g@.1,
            (None, g@.0.next),
            *t,
            (at, n),
        );
        lemma_stands_noted(g@.0, g@.1, s0, *sides, g@.0.free, (LogOwner::Device(t.0), n));
        reveal(noted_more);
    }
}

/// Notes that all tickets of a list finished.
fn note_list<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    ts: &[(usize, B::Ticket)],
    cs: &[Tracked<B::Completed>],
    g: For<B, K>,
)
    requires
        noted_more(g@, *old(sides), *old(sides)),
        cs@.len() == ts@.len(),
        forall|j: int|
            0 <= j < ts@.len() ==> of_record(*old(sides), g@.2, #[trigger] ts@[j]) && ended::<B>(
                ts@[j],
                cs@[j]@,
            ),
    ensures
        noted_more(g@, *old(sides), *final(sides)),
        forall|j: int| 0 <= j < ts@.len() ==> ticket_seen(*final(sides), #[trigger] ts@[j]),
{
    let ghost s0 = *sides;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len() == cs@.len(),
            noted_more(g@, s0, *sides),
            forall|j: int|
                0 <= j < ts@.len() ==> of_record(s0, g@.2, #[trigger] ts@[j]) && ended::<B>(
                    ts@[j],
                    cs@[j]@,
                ),
            forall|j: int| 0 <= j < i ==> ticket_seen(*sides, #[trigger] ts@[j]),
        decreases ts@.len() - i,
    {
        let ghost s1 = *sides;
        proof {
            reveal(noted_more);
            lemma_of_record_grew(s0, s1, g@.2, ts@[i as int]);
        }
        note::<B, K>(sides, &ts[i], &cs[i], g);
        proof {
            lemma_grew_trans(s0, s1, *sides);
            assert forall|j: int| 0 <= j < i implies ticket_seen(*sides, #[trigger] ts@[j]) by {
                lemma_ticket_seen_grew(s1, *sides, ts@[j]);
            }
        }
        i += 1;
    }
}

/// **Notes that the record was seen to finish**: one entry on the GPU's log for each of its
/// tickets.
pub(super) fn note_record<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    f: &DeviceTickets<B>,
    o: &InvocationCompletions<B>,
    g: For<B, K>,
)
    requires
        noted_more(g@, *old(sides), *old(sides)),
        all_of(*old(sides), g@.2, *f) && completions_match_tickets(*f, *o),
    ensures
        noted_more(g@, *old(sides), *final(sides)),
        all_tickets_seen(*final(sides), *f),
{
    let ghost s0 = *sides;
    proof {
        reveal(all_of);
        reveal(completions_match_tickets);
    }
    note_list::<B, K>(sides, f.uploads.as_slice(), o.uploads.as_slice(), g);
    let ghost s1 = *sides;
    proof {
        lemma_noted_here(g@, s0, s1);
        lemma_all_of_grew(s0, s1, g@.2, *f);
    }
    note_list::<B, K>(sides, f.lasts.as_slice(), o.lasts.as_slice(), g);
    let ghost s2 = *sides;
    proof {
        lemma_noted_here(g@, s1, s2);
        lemma_all_of_grew(s1, s2, g@.2, *f);
    }
    note_list::<B, K>(sides, f.reads.as_slice(), o.reads.as_slice(), g);
    let ghost s3 = *sides;
    proof {
        lemma_noted_here(g@, s2, s3);
        lemma_all_of_grew(s2, s3, g@.2, *f);
    }
    note_list::<B, K>(sides, f.kept.as_slice(), o.copies.as_slice(), g);
    proof {
        let s4 = *sides;
        lemma_noted_here(g@, s3, s4);
        reveal(noted_more);
        lemma_grew_trans(s2, s3, s4);
        lemma_grew_trans(s1, s2, s4);
        lemma_grew_trans(s0, s1, s4);
        assert forall|j: int| 0 <= j < f.uploads@.len() implies ticket_seen(
            s4,
            #[trigger] f.uploads@[j],
        ) by {
            lemma_ticket_seen_grew(s1, s4, f.uploads@[j]);
        }
        assert forall|j: int| 0 <= j < f.lasts@.len() implies ticket_seen(
            s4,
            #[trigger] f.lasts@[j],
        ) by {
            lemma_ticket_seen_grew(s2, s4, f.lasts@[j]);
        }
        assert forall|j: int| 0 <= j < f.reads@.len() implies ticket_seen(
            s4,
            #[trigger] f.reads@[j],
        ) by {
            lemma_ticket_seen_grew(s3, s4, f.reads@[j]);
        }
        reveal(all_tickets_seen);
    }
}

/// `noted_more` holds from the new sides on, so more tickets can be noted.
pub(super) proof fn lemma_noted_here<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, Deployment, nat),
    s0: Sides<B>,
    s1: Sides<B>,
)
    requires
        noted_more(g, s0, s1),
    ensures
        grew(s0, s1),
        noted_more(g, s1, s1),
{
    reveal(noted_more);
    coral_runtime_runner::runner::record::between::lemma_grew_same(s1);
}

} // verus!

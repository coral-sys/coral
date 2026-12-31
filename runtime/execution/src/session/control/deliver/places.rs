//! **One place for each output that a request waits for.** Before a session submits a record, it
//! reserves a place in a client's queue for each output of the record, and it gives the place back
//! when it delivers the output. So a delivery always finds a place, and a queue that its client
//! empties always gets free places again.
//!
//! The outputs that requests wait for are counted as a multiset of requests: one entry for each
//! output that a record in flight owes or that waits in the readout table (`Readouts::waits`).
//! `each_placed` says that the emitter holds exactly these places.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use coral_runtime_session_tables::ids::InvocationId;
use coral_runtime_output_streams::emit::Emitter;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use super::candidates::same_request_and_record;
use super::candidates::{Readout, StepNote};
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

/// Each request that `m` counts was admitted, and each live request holds as many places as `m`
/// counts for it. This says nothing about the places of a request that is over: its late outputs
/// are dropped.
#[verifier::opaque]
pub closed spec fn each_placed<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>) -> bool {
    &&& forall|q: ReqId| #[trigger] m.count(q) > 0 ==> e.admitted().contains_key(q)
    &&& forall|q: ReqId| #[trigger] e.request_is_served(q) ==> e.reserved_places(q) == m.count(q)
}

/// Each request that `m` counts was admitted, and each live request holds at least the places that
/// `m` counts for it. Unlike `each_placed`, this also holds after a failed call, where a record
/// that was not submitted may have left places reserved. So an output that came back before the
/// failure still finds its place.
#[verifier::opaque]
pub closed spec fn places_cover<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>) -> bool {
    &&& forall|q: ReqId| #[trigger] m.count(q) > 0 ==> e.admitted().contains_key(q)
    &&& forall|q: ReqId| #[trigger] e.request_is_served(q) ==> e.reserved_places(q) >= m.count(q)
}

/// If two emitters serve the same requests, each with as many places, then the two statements hold
/// of both or of neither.
pub proof fn lemma_same_places<S, W>(a: Emitter<S, W>, b: Emitter<S, W>)
    requires
        b.admitted() == a.admitted(),
        forall|q: ReqId| #[trigger] b.request_is_served(q) == a.request_is_served(q),
        forall|q: ReqId| #[trigger] b.reserved_places(q) == a.reserved_places(q),
    ensures
        forall|m: Multiset<ReqId>| #[trigger] each_placed(b, m) == each_placed(a, m),
        forall|m: Multiset<ReqId>| #[trigger] places_cover(b, m) == places_cover(a, m),
{
    reveal(each_placed);
    reveal(places_cover);
    assert forall|m: Multiset<ReqId>| #[trigger] each_placed(b, m) == each_placed(a, m) by {
        assert forall|q: ReqId| #[trigger] a.request_is_served(q) implies b.request_is_served(q)
            && b.reserved_places(q) == a.reserved_places(q) by {
            assert(b.request_is_served(q) == a.request_is_served(q));
        }
    }
    assert forall|m: Multiset<ReqId>| #[trigger] places_cover(b, m) == places_cover(a, m) by {
        assert forall|q: ReqId| #[trigger] a.request_is_served(q) implies b.request_is_served(q)
            && b.reserved_places(q) == a.reserved_places(q) by {
            assert(b.request_is_served(q) == a.request_is_served(q));
        }
    }
}

/// Holding exactly the places implies holding at least the places.
pub proof fn lemma_placed_cover<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>)
    requires
        each_placed(e, m),
    ensures
        places_cover(e, m),
{
    reveal(each_placed);
    reveal(places_cover);
}

/// Enough places for `m` are enough for a part of `m`.
pub proof fn lemma_cover_less<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>, less: Multiset<ReqId>)
    requires
        places_cover(e, m),
        less.subset_of(m),
    ensures
        places_cover(e, less),
{
    reveal(places_cover);
    assert forall|q: ReqId| #[trigger] less.count(q) > 0 implies e.admitted().contains_key(q) by {
        assert(less.count(q) <= m.count(q));
    }
    assert forall|q: ReqId| #[trigger] e.request_is_served(q) implies e.reserved_places(q)
        >= less.count(q) by {
        assert(less.count(q) <= m.count(q));
    }
}

/// Places for `m` are places for `less`, if `less` counts the same for each live request and no
/// more than `m` for any request. This is what remains after the outputs of requests that are over
/// were dropped.
pub proof fn lemma_placed_less<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>, less: Multiset<ReqId>)
    requires
        forall|q: ReqId| #[trigger] less.count(q) <= m.count(q),
        forall|q: ReqId| #[trigger] e.request_is_served(q) ==> less.count(q) == m.count(q),
    ensures
        each_placed(e, m) ==> each_placed(e, less),
        places_cover(e, m) ==> places_cover(e, less),
{
    reveal(each_placed);
    reveal(places_cover);
    assert forall|q: ReqId|
        (each_placed(e, m) || places_cover(e, m)) && #[trigger] less.count(q)
            > 0 implies e.admitted().contains_key(q) by {
        assert(m.count(q) > 0);
    }
}

/// Each live request holds at least the places that `m` counts for it.
#[verifier::opaque]
pub closed spec fn placed_for<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>) -> bool {
    forall|q: ReqId| #[trigger] e.request_is_served(q) ==> e.reserved_places(q) >= m.count(q)
}

/// From `e0` to `e1`, request `q` gave back `n` places or ended, and no other request changed.
#[verifier::opaque]
pub closed spec fn output_places_returned<S, W>(
    e0: Emitter<S, W>,
    e1: Emitter<S, W>,
    q: ReqId,
    n: nat,
) -> bool {
    &&& e1.admitted() == e0.admitted()
    &&& forall|p: ReqId| p != q ==> #[trigger] e1.request_is_served(p) == e0.request_is_served(p)
    &&& forall|p: ReqId| p != q ==> #[trigger] e1.reserved_places(p) == e0.reserved_places(p)
    &&& e1.request_is_served(q) ==> e0.request_is_served(q) && e1.reserved_places(q) + n
        == e0.reserved_places(q)
}

/// The requests of the noted steps `notes`.
pub closed spec fn note_reqs(notes: Seq<(StepNote, u32)>) -> Multiset<ReqId> {
    Seq::new(notes.len(), |i: int| notes[i].0.req).to_multiset()
}

/// The requests of the outputs `outs`.
pub closed spec fn out_reqs(outs: Seq<Readout>) -> Multiset<ReqId> {
    Seq::new(outs.len(), |i: int| outs[i].note.req).to_multiset()
}

/// Without noted steps there are no requests.
pub proof fn lemma_no_notes(notes: Seq<(StepNote, u32)>)
    requires
        notes.len() == 0,
    ensures
        note_reqs(notes) == Multiset::<ReqId>::empty(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let s = Seq::new(notes.len(), |i: int| notes[i].0.req);
    assert(s.to_multiset().len() == 0);
    assert(s.to_multiset() =~= Multiset::<ReqId>::empty());
}

/// One more noted step adds its request.
pub proof fn lemma_note_more(notes: Seq<(StepNote, u32)>, x: (StepNote, u32))
    ensures
        note_reqs(notes.push(x)) == note_reqs(notes).insert(x.0.req),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let more = notes.push(x);
    assert(Seq::new(more.len(), |i: int| more[i].0.req) =~= Seq::new(
        notes.len(),
        |i: int| notes[i].0.req,
    ).push(x.0.req));
    assert(note_reqs(more) =~= note_reqs(notes).insert(x.0.req));
}

/// The request of each noted step is counted.
pub proof fn lemma_note_counts(notes: Seq<(StepNote, u32)>, i: int)
    requires
        0 <= i < notes.len(),
    ensures
        note_reqs(notes).count(notes[i].0.req) > 0,
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let s = Seq::new(notes.len(), |i: int| notes[i].0.req);
    assert(s[i] == notes[i].0.req);
    assert(s.contains(notes[i].0.req));
}

/// There are as many requests, counted with repetition, as noted steps.
pub proof fn lemma_note_len(notes: Seq<(StepNote, u32)>)
    ensures
        note_reqs(notes).len() == notes.len(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

}

/// Without outputs there are no requests.
pub proof fn lemma_no_outs(outs: Seq<Readout>)
    requires
        outs.len() == 0,
    ensures
        out_reqs(outs) == Multiset::<ReqId>::empty(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let s = Seq::new(outs.len(), |i: int| outs[i].note.req);
    assert(s.to_multiset().len() == 0);
    assert(s.to_multiset() =~= Multiset::<ReqId>::empty());
}

/// One more output adds its request.
pub proof fn lemma_out_more(outs: Seq<Readout>, x: Readout)
    ensures
        out_reqs(outs.push(x)) == out_reqs(outs).insert(x.note.req),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let more = outs.push(x);
    assert(Seq::new(more.len(), |i: int| more[i].note.req) =~= Seq::new(
        outs.len(),
        |i: int| outs[i].note.req,
    ).push(x.note.req));
    assert(out_reqs(more) =~= out_reqs(outs).insert(x.note.req));
}

/// The outputs of one request count for that request alone.
proof fn lemma_one_req(outs: Seq<Readout>, q: ReqId, invocation: InvocationId)
    requires
        same_request_and_record(outs, q, invocation),
    ensures
        forall|p: ReqId| #[trigger]
            out_reqs(outs).count(p) == if p == q {
                outs.len()
            } else {
                0
            },
    decreases outs.len(),
{
    if outs.len() == 0 {
        lemma_no_outs(outs);
    } else {
        let less = outs.drop_last();
        assert(same_request_and_record(less, q, invocation)) by {
            assert forall|j: int| 0 <= j < less.len() implies (#[trigger] less[j]).note.req == q
                && less[j].invocation == invocation by {
                assert(less[j] == outs[j]);
            }
        }
        lemma_one_req(less, q, invocation);
        lemma_out_more(less, outs.last());
        assert(less.push(outs.last()) =~= outs);
    }
}

/// If the request of `outs` is live, it holds a place for each of them.
pub(crate) proof fn lemma_placed_group<S, W>(
    e: Emitter<S, W>,
    outs: Seq<Readout>,
    q: ReqId,
    invocation: InvocationId,
)
    requires
        placed_for(e, out_reqs(outs)),
        same_request_and_record(outs, q, invocation),
    ensures
        e.request_is_served(q) ==> e.reserved_places(q) >= outs.len(),
{
    reveal(placed_for);
    lemma_one_req(outs, q, invocation);
}

/// Places for all outputs are enough for a part of them.
pub proof fn lemma_placed_part<S, W>(e: Emitter<S, W>, rest: Multiset<ReqId>, part: Multiset<ReqId>)
    requires
        places_cover(e, rest.add(part)),
    ensures
        placed_for(e, part),
{
    reveal(places_cover);
    reveal(placed_for);
}

/// If no request is live, the emitter holds exactly the places of no output.
pub proof fn lemma_none_placed<S, W>(e: Emitter<S, W>)
    requires
        forall|q: ReqId| !#[trigger] e.request_is_served(q),
    ensures
        each_placed(e, Multiset::<ReqId>::empty()),
{
    reveal(each_placed);
}

/// Request `q` reserves one more place.
pub(crate) proof fn lemma_one_placed<S, W>(e0: Emitter<S, W>, e1: Emitter<S, W>, q: ReqId)
    requires
        e1.admitted() == e0.admitted() && e0.admitted().contains_key(q),
        forall|p: ReqId| #[trigger] e1.request_is_served(p) == e0.request_is_served(p),
        forall|p: ReqId| p != q ==> #[trigger] e1.reserved_places(p) == e0.reserved_places(p),
        e1.reserved_places(q) == e0.reserved_places(q) + 1,
    ensures
        forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) ==> each_placed(e1, m.insert(q)),
        forall|m: Multiset<ReqId>| #[trigger]
            places_cover(e0, m) ==> places_cover(e1, m.insert(q)) && places_cover(e1, m),
{
    reveal(each_placed);
    reveal(places_cover);
    assert forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m) implies places_cover(
        e1,
        m.insert(q),
    ) && places_cover(e1, m) by {
        let m1 = m.insert(q);
        assert forall|p: ReqId| #[trigger] m1.count(p) > 0 implies e1.admitted().contains_key(
            p,
        ) by {
            assert(p == q || m.count(p) > 0);
        }
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            >= m1.count(p) && e1.reserved_places(p) >= m.count(p) by {
            assert(e0.request_is_served(p));
        }
    }
    assert forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) implies each_placed(
        e1,
        m.insert(q),
    ) by {
        let m1 = m.insert(q);
        assert forall|p: ReqId| #[trigger] m1.count(p) > 0 implies e1.admitted().contains_key(
            p,
        ) by {
            assert(p == q || m.count(p) > 0);
        }
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            == m1.count(p) by {
            assert(e0.request_is_served(p));
        }
    }
}

/// Whatever requests were newly admitted, each holds no place yet, and the requests that were live
/// before keep theirs.
pub(crate) proof fn lemma_new_placed<S, W>(e0: Emitter<S, W>, e1: Emitter<S, W>)
    requires
        forall|p: ReqId| #[trigger] e0.admitted().contains_key(p) ==> e1.admitted().contains_key(p),
        forall|p: ReqId| #[trigger]
            e1.request_is_served(p) ==> (e0.request_is_served(p) && e1.reserved_places(p)
                == e0.reserved_places(p)) || (!e0.admitted().contains_key(p) && e1.reserved_places(
                p,
            ) == 0),
    ensures
        forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) ==> each_placed(e1, m),
        forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m) ==> places_cover(e1, m),
{
    reveal(each_placed);
    reveal(places_cover);
    assert forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) implies each_placed(e1, m) by {
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            == m.count(p) by {
            if !e0.request_is_served(p) {
                assert(!(m.count(p) > 0));
            }
        }
    }
    assert forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m) implies places_cover(
        e1,
        m,
    ) by {
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            >= m.count(p) by {
            if !e0.request_is_served(p) {
                assert(!(m.count(p) > 0));
            }
        }
    }
}

/// `output_places_returned`, from its clauses.
pub(crate) proof fn lemma_gave<S, W>(e0: Emitter<S, W>, e1: Emitter<S, W>, q: ReqId, n: nat)
    requires
        e1.admitted() == e0.admitted(),
        forall|p: ReqId| p != q ==> #[trigger] e1.request_is_served(p) == e0.request_is_served(p),
        forall|p: ReqId| p != q ==> #[trigger] e1.reserved_places(p) == e0.reserved_places(p),
        e1.request_is_served(q) ==> e0.request_is_served(q) && e1.reserved_places(q) + n
            == e0.reserved_places(q),
    ensures
        output_places_returned(e0, e1, q, n),
{
    reveal(output_places_returned);
}

/// Two such steps in a row: `q` gave back `n` places, then `k` more.
pub(crate) proof fn lemma_gave_more<S, W>(
    e0: Emitter<S, W>,
    e1: Emitter<S, W>,
    e2: Emitter<S, W>,
    q: ReqId,
    n: nat,
    k: nat,
)
    requires
        output_places_returned(e0, e1, q, n),
        output_places_returned(e1, e2, q, k),
    ensures
        output_places_returned(e0, e2, q, n + k),
{
    reveal(output_places_returned);
    assert forall|p: ReqId| p != q implies #[trigger] e2.request_is_served(p)
        == e0.request_is_served(p) by {
        assert(e1.request_is_served(p) == e0.request_is_served(p));
    }
    assert forall|p: ReqId| p != q implies #[trigger] e2.reserved_places(p) == e0.reserved_places(
        p,
    ) by {
        assert(e1.reserved_places(p) == e0.reserved_places(p));
    }
}

/// If request `q` is still live after it gave back `n` places, it was live before and holds `n`
/// fewer.
pub(crate) proof fn lemma_gave_left<S, W>(e0: Emitter<S, W>, e1: Emitter<S, W>, q: ReqId, n: nat)
    requires
        output_places_returned(e0, e1, q, n),
    ensures
        e1.request_is_served(q) ==> e0.request_is_served(q) && e1.reserved_places(q) + n
            == e0.reserved_places(q),
{
    reveal(output_places_returned);
}

/// If one request gives back places or ends, the same requests stay admitted, and the others stay
/// live or over.
pub(crate) proof fn lemma_gave_others<S, W>(e0: Emitter<S, W>, e1: Emitter<S, W>, q: ReqId, n: nat)
    requires
        output_places_returned(e0, e1, q, n),
    ensures
        e1.admitted() == e0.admitted(),
        forall|p: ReqId| p != q ==> #[trigger] e1.request_is_served(p) == e0.request_is_served(p),
{
    reveal(output_places_returned);
}

/// Request `q` gave back the places of its outputs `outs`: the places that remain are those of the
/// outputs still to come.
pub(crate) proof fn lemma_outs_given<S, W>(
    e0: Emitter<S, W>,
    e1: Emitter<S, W>,
    outs: Seq<Readout>,
    q: ReqId,
    invocation: InvocationId,
)
    requires
        same_request_and_record(outs, q, invocation),
        output_places_returned(e0, e1, q, outs.len()),
    ensures
        forall|m: Multiset<ReqId>| #[trigger]
            each_placed(e0, m.add(out_reqs(outs))) ==> each_placed(e1, m),
        forall|m: Multiset<ReqId>| #[trigger]
            places_cover(e0, m.add(out_reqs(outs))) ==> places_cover(e1, m),
{
    reveal(each_placed);
    reveal(places_cover);
    reveal(output_places_returned);
    lemma_one_req(outs, q, invocation);
    let o = out_reqs(outs);
    assert forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m.add(o)) implies each_placed(
        e1,
        m,
    ) by {
        let m0 = m.add(o);
        assert forall|p: ReqId| #[trigger] m.count(p) > 0 implies e1.admitted().contains_key(p) by {
            assert(m0.count(p) == m.count(p) + o.count(p));
        }
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            == m.count(p) by {
            assert(e0.request_is_served(p));
            assert(m0.count(p) == m.count(p) + o.count(p));
        }
    }
    assert forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m.add(o)) implies places_cover(
        e1,
        m,
    ) by {
        let m0 = m.add(o);
        assert forall|p: ReqId| #[trigger] m.count(p) > 0 implies e1.admitted().contains_key(p) by {
            assert(m0.count(p) == m.count(p) + o.count(p));
        }
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            >= m.count(p) by {
            assert(e0.request_is_served(p));
            assert(m0.count(p) == m.count(p) + o.count(p));
        }
    }
}

/// A place given back because its record was refused.
pub proof fn lemma_one_given<S, W>(e0: Emitter<S, W>, e1: Emitter<S, W>, q: ReqId)
    requires
        e1.admitted() == e0.admitted(),
        forall|p: ReqId| #[trigger] e1.request_is_served(p) == e0.request_is_served(p),
        forall|p: ReqId| p != q ==> #[trigger] e1.reserved_places(p) == e0.reserved_places(p),
        e1.reserved_places(q) == if e0.reserved_places(q) > 0 {
            (e0.reserved_places(q) - 1) as nat
        } else {
            0nat
        },
    ensures
        (e0.request_is_served(q) ==> e0.reserved_places(q) > 0) ==> output_places_returned(
            e0,
            e1,
            q,
            1,
        ),
        forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m.insert(q)) ==> each_placed(e1, m),
        forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m.insert(q)) ==> places_cover(e1, m),
{
    reveal(output_places_returned);
    reveal(each_placed);
    reveal(places_cover);
    assert forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m.insert(q)) implies places_cover(
        e1,
        m,
    ) by {
        let m0 = m.insert(q);
        assert forall|p: ReqId| #[trigger] m.count(p) > 0 implies e1.admitted().contains_key(p) by {
            assert(m0.count(p) > 0);
        }
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            >= m.count(p) by {
            assert(e0.request_is_served(p));
            assert(m0.count(p) == m.count(p) + if p == q {
                1nat
            } else {
                0nat
            });
        }
    }
    assert forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m.insert(q)) implies each_placed(
        e1,
        m,
    ) by {
        let m0 = m.insert(q);
        assert forall|p: ReqId| #[trigger] m.count(p) > 0 implies e1.admitted().contains_key(p) by {
            assert(m0.count(p) > 0);
        }
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            == m.count(p) by {
            assert(e0.request_is_served(p));
            assert(m0.count(p) == m.count(p) + if p == q {
                1nat
            } else {
                0nat
            });
        }
    }
}

/// Request `q` ended, and its places with its queue.
pub(crate) proof fn lemma_end_placed<S, W>(e0: Emitter<S, W>, e1: Emitter<S, W>, q: ReqId)
    requires
        e1.admitted() == e0.admitted(),
        !e1.request_is_served(q),
        forall|p: ReqId| p != q ==> #[trigger] e1.request_is_served(p) == e0.request_is_served(p),
        forall|p: ReqId| p != q ==> #[trigger] e1.reserved_places(p) == e0.reserved_places(p),
    ensures
        forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) ==> each_placed(e1, m),
        forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m) ==> places_cover(e1, m),
{
    reveal(each_placed);
    reveal(places_cover);
    assert forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) implies each_placed(e1, m) by {
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            == m.count(p) by {
            assert(e0.request_is_served(p));
        }
    }
    assert forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m) implies places_cover(
        e1,
        m,
    ) by {
        assert forall|p: ReqId| #[trigger] e1.request_is_served(p) implies e1.reserved_places(p)
            >= m.count(p) by {
            assert(e0.request_is_served(p));
        }
    }
}

/// **`each_placed`, from its clauses.**
pub(crate) proof fn lemma_each_placed_of<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>)
    requires
        forall|q: ReqId| #[trigger] m.count(q) > 0 ==> e.admitted().contains_key(q),
        forall|q: ReqId| #[trigger] e.request_is_served(q) ==> e.reserved_places(q) == m.count(q),
    ensures
        each_placed(e, m),
{
    reveal(each_placed);
}

/// **`places_cover`, from its clauses.**
pub(crate) proof fn lemma_places_cover_of<S, W>(e: Emitter<S, W>, m: Multiset<ReqId>)
    requires
        forall|q: ReqId| #[trigger] m.count(q) > 0 ==> e.admitted().contains_key(q),
        forall|q: ReqId| #[trigger] e.request_is_served(q) ==> e.reserved_places(q) >= m.count(q),
    ensures
        places_cover(e, m),
{
    reveal(places_cover);
}

} // verus!

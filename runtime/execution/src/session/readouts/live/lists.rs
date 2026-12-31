//! Lemmas about the lists of the readouts: how the counts, the names and the notes change when an
//! output is added or removed.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, reason = "proofs only"))]
#[cfg(verus_keep_ghost)]
use super::super::collect::{notes_read, all_distinct};
use super::super::notes::{InFlight, OwedRead};
#[cfg(verus_keep_ghost)]
use super::super::notes::{lemma_flight_noted, lemma_owed_steps_apart};
use super::super::*;
use crate::session::control::deliver::StepNote;

verus! {

// ---------------------------------------------------------------- Counts
/// The first output owed counts once for its request.
pub(crate) proof fn lemma_owed_first(owed: Seq<OwedRead>)
    requires
        owed.len() > 0,
    ensures
        owed_reqs(owed) == owed_reqs(owed.skip(1)).insert(owed[0].note.req),
{
    broadcast use vstd::multiset::group_multiset_axioms;

    let s = Seq::new(owed.len(), |i: int| owed[i].note.req);
    assert(Seq::new(owed.skip(1).len(), |i: int| owed.skip(1)[i].note.req) =~= s.remove(0));
    vstd::seq_lib::to_multiset_remove(s, 0);
    s.to_multiset_ensures();
    assert(s.contains(s[0]));
    assert(owed_reqs(owed) =~= owed_reqs(owed.skip(1)).insert(owed[0].note.req));
}

/// One more waiting output adds one for its request.
pub(crate) proof fn lemma_ready_push(ready: Seq<Readout>, x: Readout)
    ensures
        ready_reqs(ready.push(x)) == ready_reqs(ready).insert(x.note.req),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    assert(Seq::new(ready.push(x).len(), |i: int| ready.push(x)[i].note.req) =~= Seq::new(
        ready.len(),
        |i: int| ready[i].note.req,
    ).push(x.note.req));
}

/// Removing an output, with the last one put in its place, takes one from its request.
pub(crate) proof fn lemma_ready_taken(ready: Seq<Readout>, i: int)
    requires
        0 <= i < ready.len(),
    ensures
        ready_reqs(ready) == ready_reqs(ready.update(i, ready.last()).drop_last()).insert(
            ready[i].note.req,
        ),
{
    broadcast use vstd::multiset::group_multiset_axioms;

    let s = Seq::new(ready.len(), |j: int| ready[j].note.req);
    let left = ready.update(i, ready.last()).drop_last();
    let u = s.update(i, s.last());
    let n = s.len() - 1;
    assert(Seq::new(left.len(), |j: int| left[j].note.req) =~= u.remove(n));
    vstd::seq_lib::to_multiset_update(s, i, s.last());
    vstd::seq_lib::to_multiset_remove(u, n);
    s.to_multiset_ensures();
    assert(u[n] == s.last());
    assert(s.contains(s[i]));
    assert(ready_reqs(ready) =~= ready_reqs(left).insert(s[i]));
}

/// A request without outputs in the list has the count 0.
pub(crate) proof fn lemma_no_ready(ready: Seq<Readout>, q: ReqId)
    requires
        forall|j: int| 0 <= j < ready.len() ==> (#[trigger] ready[j]).note.req != q,
    ensures
        ready_reqs(ready).count(q) == 0,
{
    let s = Seq::new(ready.len(), |j: int| ready[j].note.req);
    s.to_multiset_ensures();
    if s.contains(q) {
        let j = choose|j: int| 0 <= j < s.len() && s[j] == q;
        assert(ready[j].note.req == q);
    }
}

/// An empty list of outputs adds nothing.
pub(crate) proof fn lemma_none_ready(ready: Seq<Readout>, m: Multiset<ReqId>)
    requires
        ready.len() == 0,
    ensures
        m.add(ready_reqs(ready)) == m,
{
    broadcast use vstd::multiset::group_multiset_axioms;

    Seq::new(ready.len(), |i: int| ready[i].note.req).to_multiset_ensures();
    assert(ready_reqs(ready) =~= Multiset::<ReqId>::empty());
    assert(m.add(ready_reqs(ready)) =~= m);
}

// ---------------------------------------------------------------- Names
/// What is left of a name when only the outputs in `places` wait.
pub(crate) open spec fn kept(name: Option<u64>, places: Map<u64, usize>) -> Option<u64> {
    match name {
        Some(n) if places.contains_key(n) => Some(n),
        _ => None,
    }
}

/// The names after one more record at the end of the list.
pub(crate) proof fn lemma_number_push(
    pending: Seq<CollectedOutputNumbers>,
    b: CollectedOutputNumbers,
    record: u64,
    place: nat,
)
    ensures
        number_in(pending.push(b), record, place) == if b.record != record {
            number_in(pending, record, place)
        } else if place < b.numbers@.len() {
            b.numbers@[place as int]
        } else {
            None
        },
{
    assert(pending.push(b).drop_last() =~= pending);
}

/// A record that is not in the list has no name.
pub(crate) proof fn lemma_no_name(pending: Seq<CollectedOutputNumbers>, record: u64, place: nat)
    requires
        forall|i: int| 0 <= i < pending.len() ==> (#[trigger] pending[i]).record != record,
    ensures
        number_in(pending, record, place) is None,
{
    if number_in(pending, record, place) is Some {
        let i = lemma_number_found(pending, record, place);
    }
}

/// **The names stay right** if each output whose number nobody has been given still waits as it
/// was.
pub(crate) proof fn lemma_pending_kept(
    pending: Seq<CollectedOutputNumbers>,
    a: (Seq<ReadyReadout>, Map<u64, usize>),
    b: (Seq<ReadyReadout>, Map<u64, usize>),
    next: u64,
    collected: u64,
)
    requires
        pending_right(pending, a.0, a.1, collected),
        numbers_fit(b.0, b.1, next, collected),
        forall|x: u64| #[trigger]
            a.1.contains_key(x) && !a.0[a.1[x] as int].given ==> b.1.contains_key(x)
                && b.0[b.1[x] as int] == a.0[a.1[x] as int],
    ensures
        pending_right(pending, b.0, b.1, collected),
{
    reveal(pending_right);
    reveal(numbers_fit);
}

/// Adds a record at the end, with those names of `b` whose outputs still wait.
pub(crate) proof fn lemma_pending_push(
    left: Seq<CollectedOutputNumbers>,
    b: CollectedOutputNumbers,
    old: (Seq<CollectedOutputNumbers>, int),
    a: (Seq<ReadyReadout>, Map<u64, usize>),
    now: (Seq<ReadyReadout>, Map<u64, usize>),
    next: u64,
    collected: u64,
)
    requires
        pending_right(left, now.0, now.1, collected),
        pending_right(old.0, a.0, a.1, collected),
        numbers_fit(now.0, now.1, next, collected),
        0 <= old.1 < old.0.len(),
        b.record == old.0[old.1].record && b.numbers@.len() == old.0[old.1].numbers@.len(),
        forall|k: int|
            0 <= k < b.numbers@.len() ==> #[trigger] b.numbers@[k] == kept(
                old.0[old.1].numbers@[k],
                now.1,
            ),
        forall|i: int| 0 <= i < left.len() ==> (#[trigger] left[i]).record < b.record,
        forall|x: u64| #[trigger]
            now.1.contains_key(x) ==> a.1.contains_key(x) && now.0[now.1[x] as int]
                == a.0[a.1[x] as int],
    ensures
        pending_right(left.push(b), now.0, now.1, collected),
{
    reveal(pending_right);
    reveal(numbers_fit);
    let (q, o) = (left.push(b), old.0[old.1]);
    assert forall|i: int, k: int| 0 <= i < q.len() && 0 <= k < q[i].numbers@.len() implies (
    #[trigger] q[i].numbers@[k] matches Some(n) ==> now.1.contains_key(n) && now.1[n] < now.0.len()
        && now.0[now.1[n] as int].out.invocation.0 == q[i].record
        && !now.0[now.1[n] as int].given) by {
        if i < left.len() {
            assert(q[i] == left[i]);
        } else {
            assert(q[i].numbers@[k] == kept(o.numbers@[k], now.1));
        }
    }
    assert forall|i: int, x: int, y: int|
        0 <= i < q.len() && 0 <= x < y < q[i].numbers@.len() && (
        #[trigger] q[i].numbers@[x]) is Some implies q[i].numbers@[x] != (
    #[trigger] q[i].numbers@[y]) by {
        if i < left.len() {
            assert(q[i] == left[i]);
        } else {
            assert(q[i].numbers@[x] == kept(o.numbers@[x], now.1) && q[i].numbers@[y] == kept(
                o.numbers@[y],
                now.1,
            ));
            assert(o.numbers@[x] != o.numbers@[y]);
        }
    }
}

/// A name that was used up is gone, and every other name stays.
pub(crate) proof fn lemma_name_gone(
    p: Seq<CollectedOutputNumbers>,
    q: Seq<CollectedOutputNumbers>,
    i: int,
    k: int,
    record: u64,
    place: nat,
)
    requires
        0 <= i < p.len() && q.len() == p.len() && 0 <= k < p[i].numbers@.len(),
        forall|a: int, b: int|
            0 <= a < b < p.len() ==> (#[trigger] p[a]).record < (#[trigger] p[b]).record,
        forall|j: int| 0 <= j < p.len() && j != i ==> #[trigger] q[j] == p[j],
        q[i].record == p[i].record && q[i].numbers@ == p[i].numbers@.update(k, None),
    ensures
        number_in(q, record, place) == if record == p[i].record && place == k {
            None
        } else {
            number_in(p, record, place)
        },
    decreases p.len(),
{
    let (p1, q1) = (p.drop_last(), q.drop_last());
    if i == p.len() - 1 {
        assert(q1 =~= p1);
    } else {
        assert(q.last() == p.last());
        assert(p[i].record < p[p.len() - 1].record);
        assert forall|a: int, b: int| 0 <= a < b < p1.len() implies (#[trigger] p1[a]).record < (
        #[trigger] p1[b]).record by {
            assert(p1[a] == p[a] && p1[b] == p[b]);
        }
        assert forall|j: int| 0 <= j < p1.len() && j != i implies #[trigger] q1[j] == p1[j] by {
            assert(q[j] == p[j]);
        }
        lemma_name_gone(p1, q1, i, k, record, place);
    }
}

/// Removing a record without names loses no name.
pub(crate) proof fn lemma_empty_gone(
    p: Seq<CollectedOutputNumbers>,
    i: int,
    record: u64,
    place: nat,
)
    requires
        0 <= i < p.len(),
        forall|a: int, b: int|
            0 <= a < b < p.len() ==> (#[trigger] p[a]).record < (#[trigger] p[b]).record,
        forall|k: int| 0 <= k < p[i].numbers@.len() ==> #[trigger] p[i].numbers@[k] is None,
    ensures
        number_in(p.remove(i), record, place) == number_in(p, record, place),
    decreases p.len(),
{
    let p1 = p.drop_last();
    assert forall|a: int, b: int| 0 <= a < b < p1.len() implies (#[trigger] p1[a]).record < (
    #[trigger] p1[b]).record by {
        assert(p1[a] == p[a] && p1[b] == p[b]);
    }
    if i == p.len() - 1 {
        assert(p.remove(i) =~= p1);
        if record == p[i].record {
            assert forall|j: int| 0 <= j < p1.len() implies (#[trigger] p1[j]).record != record by {
                assert(p[j].record < p[i].record);
            }
            lemma_no_name(p1, record, place);
        }
    } else {
        assert(p.remove(i).drop_last() =~= p1.remove(i));
        assert(p.remove(i).last() == p.last());
        lemma_empty_gone(p1, i, record, place);
    }
}

/// The names of the other records stay right when a record is removed.
pub(crate) proof fn lemma_pending_less(
    p: Seq<CollectedOutputNumbers>,
    i: int,
    ready: Seq<ReadyReadout>,
    places: Map<u64, usize>,
    collected: u64,
)
    requires
        0 <= i < p.len(),
        pending_right(p, ready, places, collected),
    ensures
        pending_right(p.remove(i), ready, places, collected),
{
    reveal(pending_right);
    let q = p.remove(i);
    assert forall|j: int| 0 <= j < q.len() implies #[trigger] q[j] == p[if j < i {
        j
    } else {
        j + 1
    }] by {}
    assert forall|a: int, b: int| 0 <= a < b < q.len() implies (#[trigger] q[a]).record < (
    #[trigger] q[b]).record by {}
}

/// `q` is `p` with the name of output `k` of record `p[i]` used up.
pub(crate) open spec fn name_used(
    p: Seq<CollectedOutputNumbers>,
    q: Seq<CollectedOutputNumbers>,
    i: int,
    k: int,
) -> bool {
    &&& q.len() == p.len() && q[i].numbers@ == p[i].numbers@.update(k, None)
    &&& forall|j: int| 0 <= j < p.len() ==> (#[trigger] q[j]).record == p[j].record
    &&& forall|j: int| 0 <= j < p.len() && j != i ==> (#[trigger] q[j]).numbers@ == p[j].numbers@
}

/// In a list without duplicates, a number is not among those before it.
pub(crate) proof fn lemma_not_before(ids: Seq<u64>, i: int)
    requires
        all_distinct(ids),
        0 <= i < ids.len(),
    ensures
        !ids.take(i).contains(ids[i]),
{
    if ids.take(i).contains(ids[i]) {
        let j = choose|j: int| 0 <= j < i && ids.take(i)[j] == ids[i];
        assert(ids[j] == ids[i]);
    }
}

/// The first `i + 1` numbers are the first `i` and `ids[i]`.
pub(crate) proof fn lemma_take_more(ids: Seq<u64>, i: int, x: u64)
    requires
        0 <= i < ids.len(),
    ensures
        ids.take(i + 1).contains(x) == (ids.take(i).contains(x) || x == ids[i]),
{
    let (a, b) = (ids.take(i), ids.take(i + 1));
    assert(b =~= a.push(ids[i]));
    if a.contains(x) {
        let j = choose|j: int| 0 <= j < a.len() && a[j] == x;
        assert(b[j] == x);
    }
    if x == ids[i] {
        assert(b[i] == x);
    }
    if b.contains(x) {
        let j = choose|j: int| 0 <= j < b.len() && b[j] == x;
        if j < i {
            assert(a[j] == x);
        }
    }
}

/// Adding an output under a new number keeps each number naming one output.
pub(crate) proof fn lemma_put_fits(
    ready: Seq<ReadyReadout>,
    places: Map<u64, usize>,
    next: u64,
    collected: u64,
    x: ReadyReadout,
    at: usize,
)
    requires
        numbers_fit(ready, places, next, collected),
        !places.contains_key(x.number) && x.number < next && x.out.invocation.0 < collected && at
            == ready.len(),
    ensures
        numbers_fit(ready.push(x), places.insert(x.number, at), next, collected),
{
    reveal(numbers_fit);
    let (s, m) = (ready.push(x), places.insert(x.number, at));
    assert forall|i: int| 0 <= i < s.len() implies m.contains_key((#[trigger] s[i]).number)
        && m[s[i].number] == i && s[i].number < next && s[i].out.invocation.0 < collected by {
        if i < ready.len() {
            assert(s[i] == ready[i]);
        }
    }
    assert forall|n: u64| #[trigger] m.contains_key(n) implies m[n] < s.len()
        && s[m[n] as int].number == n by {
        if n != x.number {
            assert(places.contains_key(n));
        }
    }
}

// ---------------------------------------------------------------- Notes
/// The notes together with those of the outputs `new`, which are owed and not yet read.
pub(crate) open spec fn noted_more(notes: Map<nat, OutNote>, new: Seq<OwedRead>) -> Map<
    nat,
    OutNote,
>
    decreases new.len(),
{
    if new.len() == 0 {
        notes
    } else {
        let x = new.last();
        noted_more(notes, new.drop_last()).insert(
            x.note.step as nat,
            OutNote { record: x.record as nat, req: x.note.req, place: x.place as nat, read: None },
        )
    }
}

/// The older notes stay, and each new output has one.
pub(crate) proof fn lemma_noted_more(notes: Map<nat, OutNote>, new: Seq<OwedRead>)
    requires
        forall|i: int|
            0 <= i < new.len() ==> !notes.contains_key((#[trigger] new[i]).note.step as nat),
        forall|i: int, j: int|
            0 <= i < j < new.len() ==> (#[trigger] new[i]).note.step != (
            #[trigger] new[j]).note.step,
    ensures
        forall|s: nat| #[trigger]
            noted_more(notes, new).contains_key(s) == (notes.contains_key(s) || exists|i: int|
                0 <= i < new.len() && (#[trigger] new[i]).note.step == s),
        forall|s: nat| notes.contains_key(s) ==> #[trigger] noted_more(notes, new)[s] == notes[s],
        forall|i: int|
            0 <= i < new.len() ==> noted_more(notes, new)[(#[trigger] new[i]).note.step as nat] == (
            OutNote {
                record: new[i].record as nat,
                req: new[i].note.req,
                place: new[i].place as nat,
                read: None,
            }),
    decreases new.len(),
{
    if new.len() > 0 {
        let less = new.drop_last();
        assert forall|i: int| 0 <= i < less.len() implies #[trigger] less[i] == new[i] by {}
        lemma_noted_more(notes, less);
        let (m, n) = (noted_more(notes, less), noted_more(notes, new));
        let t = new.last().note.step as nat;
        assert(new.last() == new[new.len() - 1]);
        assert forall|s: nat| #[trigger]
            n.contains_key(s) == (notes.contains_key(s) || exists|i: int|
                0 <= i < new.len() && (#[trigger] new[i]).note.step == s) by {
            if m.contains_key(s) && !notes.contains_key(s) {
                let i = choose|i: int| 0 <= i < less.len() && (#[trigger] less[i]).note.step == s;
                assert(new[i].note.step == s);
            }
            if exists|i: int| 0 <= i < new.len() && (#[trigger] new[i]).note.step == s {
                let i = choose|i: int| 0 <= i < new.len() && (#[trigger] new[i]).note.step == s;
                if i < less.len() {
                    assert(less[i].note.step == s);
                }
            }
        }
        assert forall|i: int| 0 <= i < new.len() implies n[(#[trigger] new[i]).note.step as nat]
            == (OutNote {
            record: new[i].record as nat,
            req: new[i].note.req,
            place: new[i].place as nat,
            read: None,
        }) by {
            if i < less.len() {
                assert(less[i] == new[i]);
                assert(new[i].note.step != new[new.len() - 1].note.step);
            }
        }
    }
}

/// The notes stay right after the new outputs are noted.
pub(crate) proof fn lemma_notes_more(
    notes: Map<nat, OutNote>,
    owed: Seq<OwedRead>,
    emitted: Seq<Emission>,
    new: Seq<OwedRead>,
)
    requires
        notes_right(notes, owed, emitted),
        forall|i: int|
            0 <= i < new.len() ==> !notes.contains_key((#[trigger] new[i]).note.step as nat),
        forall|i: int, j: int|
            0 <= i < j < new.len() ==> (#[trigger] new[i]).note.step != (
            #[trigger] new[j]).note.step,
    ensures
        notes_right(noted_more(notes, new), owed + new, emitted),
{
    reveal(notes_right);
    lemma_noted_more(notes, new);
    let (n, all) = (noted_more(notes, new), owed + new);
    assert forall|k: int| 0 <= k < all.len() implies ({
        let x = #[trigger] all[k];
        let s = x.note.step as nat;
        &&& n.contains_key(s)
        &&& n[s] == (OutNote {
            record: x.record as nat,
            req: x.note.req,
            place: x.place as nat,
            read: None,
        })
    }) by {
        if k < owed.len() {
            assert(all[k] == owed[k]);
        } else {
            assert(all[k] == new[k - owed.len()]);
        }
    }
}

/// The notes after the outputs `back` were read: read `read` in the path's list brought them, and
/// they are emitted from index `e0` on.
pub(crate) open spec fn notes_back(
    notes: Map<nat, OutNote>,
    back: Seq<OwedRead>,
    read: nat,
    e0: nat,
) -> Map<nat, OutNote>
    decreases back.len(),
{
    if back.len() == 0 {
        notes
    } else {
        let s = back.last().note.step as nat;
        notes_back(notes, back.drop_last(), read, e0).insert(
            s,
            OutNote { read: Some((read, (e0 + back.len() - 1) as nat)), ..notes[s] },
        )
    }
}

/// Only the notes of those outputs change, and only in which read brought them.
pub(crate) proof fn lemma_notes_back(
    notes: Map<nat, OutNote>,
    back: Seq<OwedRead>,
    read: nat,
    e0: nat,
)
    requires
        forall|i: int|
            0 <= i < back.len() ==> notes.contains_key((#[trigger] back[i]).note.step as nat),
        forall|i: int, j: int|
            0 <= i < j < back.len() ==> (#[trigger] back[i]).note.step != (
            #[trigger] back[j]).note.step,
    ensures
        forall|s: nat| #[trigger]
            notes_back(notes, back, read, e0).contains_key(s) == notes.contains_key(s),
        forall|i: int|
            0 <= i < back.len() ==> notes_back(notes, back, read, e0)[(
            #[trigger] back[i]).note.step as nat] == (OutNote {
                read: Some((read, (e0 + i) as nat)),
                ..notes[back[i].note.step as nat]
            }),
        forall|s: nat|
            (forall|i: int| 0 <= i < back.len() ==> (#[trigger] back[i]).note.step != s)
                ==> #[trigger] notes_back(notes, back, read, e0)[s] == notes[s],
    decreases back.len(),
{
    if back.len() > 0 {
        let less = back.drop_last();
        assert forall|i: int| 0 <= i < less.len() implies #[trigger] less[i] == back[i] by {}
        lemma_notes_back(notes, less, read, e0);
        let n = notes_back(notes, back, read, e0);
        assert(back.last() == back[back.len() - 1]);
        assert forall|i: int| 0 <= i < back.len() implies n[(#[trigger] back[i]).note.step as nat]
            == (OutNote {
            read: Some((read, (e0 + i) as nat)),
            ..notes[back[i].note.step as nat]
        }) by {
            if i < less.len() {
                assert(less[i] == back[i]);
                assert(back[i].note.step != back[back.len() - 1].note.step);
            }
        }
        assert forall|s: nat|
            (forall|i: int|
                0 <= i < back.len() ==> (#[trigger] back[i]).note.step != s) implies #[trigger] n[s]
            == notes[s] by {
            assert(back[back.len() - 1].note.step != s);
            assert forall|i: int| 0 <= i < less.len() implies (#[trigger] less[i]).note.step
                != s by {
                assert(less[i] == back[i]);
            }
        }
    }
}

/// The outputs owed belong to different steps, and none of them was read.
proof fn lemma_owed_apart(x: Readouts)
    requires
        readouts_holds(x),
    ensures
        notes_right(x.notes@, x.owed@, x.emitted@),
        apart(x.notes@, x.owed@),
{
    reveal(readouts_holds);
    assert forall|i: int, j: int| 0 <= i < j < x.owed@.len() implies (
    #[trigger] x.owed@[i]).note.step != (#[trigger] x.owed@[j]).note.step by {
        lemma_owed_steps_apart(x.notes@, x.flights@, x.owed@, x.emitted@, x.collected as nat, i, j);
    }
    reveal(notes_right);
}

/// Each output in `owed` has a step of its own, noted as not read.
pub(crate) open spec fn apart(notes: Map<nat, OutNote>, owed: Seq<OwedRead>) -> bool {
    &&& forall|i: int|
        0 <= i < owed.len() ==> notes.contains_key((#[trigger] owed[i]).note.step as nat)
            && notes[owed[i].note.step as nat].read is None
    &&& forall|i: int, j: int|
        0 <= i < j < owed.len() ==> (#[trigger] owed[i]).note.step != (#[trigger] owed[j]).note.step
}

/// Reading outputs changes their notes only by adding which read brought them.
proof fn lemma_back_read(notes: Map<nat, OutNote>, back: Seq<OwedRead>, read: nat, e0: nat)
    requires
        apart(notes, back),
    ensures
        notes_read(notes, notes_back(notes, back, read, e0)),
{
    lemma_notes_back(notes, back, read, e0);
    let m = notes_back(notes, back, read, e0);
    assert forall|s: nat| notes.contains_key(s) implies ({
        &&& (#[trigger] m[s]).record == notes[s].record && m[s].req == notes[s].req && m[s].place
            == notes[s].place
        &&& notes[s].read is Some ==> m[s] == notes[s]
    }) by {
        if exists|i: int| 0 <= i < back.len() && (#[trigger] back[i]).note.step == s {
            let i = choose|i: int| 0 <= i < back.len() && (#[trigger] back[i]).note.step == s;
            assert(notes[back[i].note.step as nat].read is None);
        }
    }
}

/// The notes are right for the outputs that are still owed, and for the emitted ones including the
/// new.
proof fn lemma_back_right(
    notes: Map<nat, OutNote>,
    back: Seq<OwedRead>,
    rest: Seq<OwedRead>,
    emitted: Seq<Emission>,
    new: Seq<Emission>,
    read: nat,
)
    requires
        notes_right(notes, back + rest, emitted),
        apart(notes, back + rest) && apart(notes, back),
        new.len() == back.len(),
        forall|i: int|
            0 <= i < back.len() ==> (#[trigger] new[i]).value.step.0 == back[i].note.step
                && new[i].invocation == back[i].record,
    ensures
        notes_right(notes_back(notes, back, read, emitted.len()), rest, emitted + new),
{
    lemma_notes_back(notes, back, read, emitted.len());
    reveal(notes_right);
    let (m, owed, all, n) = (
        notes_back(notes, back, read, emitted.len()),
        back + rest,
        emitted + new,
        back.len(),
    );
    assert forall|i: int| 0 <= i < n implies #[trigger] owed[i] == back[i] by {}
    assert forall|k: int| 0 <= k < rest.len() implies ({
        let y = #[trigger] rest[k];
        let s = y.note.step as nat;
        &&& m.contains_key(s)
        &&& m[s] == (OutNote {
            record: y.record as nat,
            req: y.note.req,
            place: y.place as nat,
            read: None,
        })
    }) by {
        assert(owed[k + n] == rest[k]);
        assert forall|i: int| 0 <= i < n implies (#[trigger] back[i]).note.step
            != rest[k].note.step by {
            assert(owed[i] == back[i]);
        }
    }
    assert forall|e: int| 0 <= e < all.len() implies ({
        let s = (#[trigger] all[e]).value.step.0;
        &&& m.contains_key(s) && m[s].record == all[e].invocation
        &&& m[s].read matches Some(r) && r.1 == e
    }) by {
        if e < emitted.len() {
            assert(all[e] == emitted[e]);
            assert(notes[emitted[e].value.step.0].read is Some);
        } else {
            let i = e - emitted.len();
            assert(all[e] == new[i]);
            assert(owed[i] == back[i]);
        }
    }
}

/// **The notes stay right when a record's outputs are emitted.**
pub(crate) proof fn lemma_notes_collected(x: Readouts, n: int, new: Seq<Emission>, read: nat)
    requires
        readouts_holds(x),
        0 <= n <= x.owed@.len() && new.len() == n,
        forall|i: int|
            0 <= i < n ==> (#[trigger] new[i]).value.step.0 == x.owed@[i].note.step
                && new[i].invocation == x.owed@[i].record,
    ensures
        ({
            let m = notes_back(x.notes@, x.owed@.take(n), read, x.emitted@.len());
            &&& notes_right(m, x.owed@.skip(n), x.emitted@ + new) && notes_read(x.notes@, m)
            &&& forall|i: int|
                0 <= i < n ==> m[(#[trigger] x.owed@[i]).note.step as nat].read == Some(
                    (read, x.emitted@.len() + i as nat),
                )
        }),
{
    let (owed, back, rest) = (x.owed@, x.owed@.take(n), x.owed@.skip(n));
    lemma_owed_apart(x);
    assert(back + rest =~= owed);
    assert forall|i: int| 0 <= i < n implies #[trigger] back[i] == owed[i] by {}
    lemma_back_read(x.notes@, back, read, x.emitted@.len());
    lemma_back_right(x.notes@, back, rest, x.emitted@, new, read);
    lemma_notes_back(x.notes@, back, read, x.emitted@.len());
    let m = notes_back(x.notes@, back, read, x.emitted@.len());
    assert forall|i: int| 0 <= i < n implies m[(#[trigger] owed[i]).note.step as nat].read == Some(
        (read, x.emitted@.len() + i as nat),
    ) by {
        assert(back[i] == owed[i]);
    }
}

/// The outputs that invocation `invocation` owes for the steps `all`, each with its row.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn owed_new(record: u64, all: Seq<(StepNote, u32)>) -> Seq<OwedRead> {
    Seq::new(
        all.len(),
        |i: int| OwedRead { record, place: i as usize, batch_index: all[i].1, note: all[i].0 },
    )
}

/// **What `note` guarantees**: the readouts' invariant holds, and only what the new record owes was
/// added.
pub(crate) proof fn lemma_noted(a: Readouts, b: Readouts, all: Seq<(StepNote, u32)>, f: InFlight)
    requires
        readouts_holds(a),
        a.next_record() < u64::MAX,
        f.output_count == all.len(),
        forall|i: int|
            0 <= i < all.len() ==> !a.notes().contains_key((#[trigger] all[i]).0.step as nat),
        forall|i: int, j: int|
            0 <= i < j < all.len() ==> (#[trigger] all[i]).0.step != (#[trigger] all[j]).0.step,
        b == (Readouts { flights: b.flights, owed: b.owed, waits: b.waits, notes: b.notes, ..a }),
        b.flights@ == a.flights@.push(f),
        b.owed@ == a.owed@ + owed_new((a.collected + a.flights@.len()) as u64, all),
        owed_counts_right(b.waits@, b.owed@),
        b.notes@ == noted_more(a.notes@, owed_new((a.collected + a.flights@.len()) as u64, all)),
    ensures
        readouts_holds(b),
        b.owed().skip(a.owed().len() as int) == owed_new(a.next_record() as u64, all),
        a.owed().is_prefix_of(b.owed()),
        b.waits() == a.waits().add(owed_reqs(owed_new(a.next_record() as u64, all))),
        forall|s: nat| #[trigger]
            b.notes().contains_key(s) == (a.notes().contains_key(s) || exists|i: int|
                0 <= i < all.len() && (#[trigger] all[i]).0.step == s),
        forall|s: nat| a.notes().contains_key(s) ==> #[trigger] b.notes()[s] == a.notes()[s],
{
    let new = owed_new((a.collected + a.flights@.len()) as u64, all);
    assert forall|i: int| 0 <= i < new.len() implies !a.notes@.contains_key(
        (#[trigger] new[i]).note.step as nat,
    ) by {
        assert(all[i].0 == new[i].note);
    }
    assert forall|i: int, j: int| 0 <= i < j < new.len() implies (#[trigger] new[i]).note.step != (
    #[trigger] new[j]).note.step by {
        assert(all[i].0.step != all[j].0.step);
    }
    reveal(readouts_holds);
    lemma_noted_more(a.notes@, new);
    lemma_notes_more(a.notes@, a.owed@, a.emitted@, new);
    lemma_flight_noted(a.flights@, a.owed@, a.collected as nat, f, new);
    assert(b.owed@.skip(a.owed@.len() as int) =~= new);
    assert(a.owed@ =~= b.owed@.subrange(0, a.owed@.len() as int));
    assert forall|s: nat| #[trigger]
        b.notes().contains_key(s) == (a.notes().contains_key(s) || exists|i: int|
            0 <= i < all.len() && (#[trigger] all[i]).0.step == s) by {
        if exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).0.step == s {
            let i = choose|i: int| 0 <= i < all.len() && (#[trigger] all[i]).0.step == s;
            assert(new[i].note.step == s);
        }
        if exists|i: int| 0 <= i < new.len() && (#[trigger] new[i]).note.step == s {
            let i = choose|i: int| 0 <= i < new.len() && (#[trigger] new[i]).note.step == s;
            assert(all[i].0.step == s);
        }
    }
    let (x, y) = (
        Seq::new(a.owed@.len(), |i: int| a.owed@[i].note.req),
        Seq::new(new.len(), |i: int| new[i].note.req),
    );
    assert(Seq::new(b.owed@.len(), |i: int| b.owed@[i].note.req) =~= x + y);
    vstd::seq_lib::lemma_multiset_commutative(x, y);
    assert(b.ready() =~= a.ready());
    assert(b.waits() =~= a.waits().add(owed_reqs(new))) by {
        broadcast use vstd::multiset::group_multiset_axioms;

    }
}

/// **What `put_back` guarantees**: every output that `take` removed waits again, and nothing else
/// changed.
pub(crate) proof fn lemma_put_back(
    o: Readouts,
    b: Readouts,
    was: Readouts,
    ids: Seq<u64>,
    outs: Seq<Readout>,
)
    requires
        readouts_holds(o) && readouts_holds(was),
        ids.len() == outs.len(),
        b == (Readouts { ready: b.ready, places: b.places, ..o }),
        numbers_fit(b.ready@, b.places@, b.next_number, b.collected),
        forall|i: int|
            0 <= i < ids.len() ==> was.given(#[trigger] ids[i]) && was.output(ids[i]) == Some(
                outs[i],
            ),
        forall|i: int|
            0 <= i < ids.len() ==> b.given(#[trigger] ids[i]) && b.output(ids[i]) == Some(outs[i]),
        forall|x: u64| #[trigger] o.given(x) == (was.given(x) && !ids.contains(x)),
        forall|x: u64| #[trigger]
            o.output(x) == if ids.contains(x) {
                None
            } else {
                was.output(x)
            },
        forall|x: u64| #[trigger]
            b.places@.contains_key(x) == (o.places@.contains_key(x) || ids.contains(x)),
        forall|x: u64| #[trigger]
            o.places@.contains_key(x) ==> b.ready@[b.places@[x] as int]
                == o.ready@[o.places@[x] as int],
        ready_reqs(b.ready()) == ready_reqs(o.ready()).add(ready_reqs(outs)),
        was.waits() == o.waits().add(ready_reqs(outs)),
    ensures
        readouts_holds(b),
        forall|x: u64| #[trigger] b.output(x) == was.output(x),
        forall|x: u64| #[trigger] b.given(x) == was.given(x),
        b.waits() == was.waits(),
{
    assert(readouts_holds(b)) by {
        reveal(readouts_holds);
        lemma_pending_kept(
            o.pending@,
            (o.ready@, o.places@),
            (b.ready@, b.places@),
            o.next_number,
            o.collected,
        );
    }
    assert forall|x: u64| b.output(x) == was.output(x) && b.given(x) == was.given(x) by {
        assert(o.output(x) == if ids.contains(x) {
            None
        } else {
            was.output(x)
        });
        assert(o.given(x) == (was.given(x) && !ids.contains(x)));
        assert(b.places@.contains_key(x) == (o.places@.contains_key(x) || ids.contains(x)));
        if ids.contains(x) {
            let j = choose|j: int| 0 <= j < ids.len() && ids[j] == x;
            assert(b.given(ids[j]) && was.given(ids[j]));
        }
    }
    assert(b.waits() =~= was.waits()) by {
        broadcast use vstd::multiset::group_multiset_axioms;

    }
}

} // verus!

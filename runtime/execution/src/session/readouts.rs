//! **Which output belongs to which record** ([`Readouts`]): the records in flight, the outputs that
//! they owe, the outputs that were collected and wait for delivery, and the log of all outputs.
//!
//! It holds no device and no client. The session reports each submitted record (`note`), hands over
//! the outputs of the oldest record once that has finished (`collect`), and takes out what it
//! delivers. So a step's output is logged once, under the record that ran it.
//!
//! `readouts_holds` is its invariant, which does not mention a run. What its lists say about the
//! run is in [`emit`]: `emitted_right` (each logged output was returned by a host read) and
//! `outputs_right` (each output that is owed was noted correctly, and each that waits was returned
//! from its own step).
use crate::session::control::deliver::Readout;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use coral_spec::execution::run::Emission;
use std::collections::VecDeque;
use coral_collections::by_number::NumberMap;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

pub mod collect;
pub mod counted;
pub mod early;
pub mod emit;
pub mod late;
pub mod live;
pub mod notes;

use notes::{InFlight, OutNote, OwedRead};
#[cfg(verus_keep_ghost)]
use notes::{
    in_turn, lemma_emitted_once, lemma_flight_collected, notes_right, owed_by_flight,
    owed_counts_right, owed_reqs, ready_reqs,
};

verus! {

/// An output that was collected but not delivered yet, under the number to which its
/// `HostOutputName` refers.
pub(crate) struct ReadyReadout {
    /// The number. No number is given twice.
    pub(crate) number: u64,
    /// Whether `readback` gave the number out. Until then no caller knows it, and a call that names
    /// it is refused.
    pub(crate) given: bool,
    /// The output.
    pub(crate) out: Readout,
}

/// The names of a collected record's outputs that nobody asked for yet (`ReadbackId`: the record,
/// and the output's index in it).
pub(crate) struct CollectedOutputNumbers {
    /// The record.
    pub(crate) record: u64,
    /// For each of its outputs, the number under which it waits. `None`: `readback` gave the number
    /// out, or the output was dropped.
    pub(crate) numbers: Vec<Option<u64>>,
}

/// The records in flight, and the outputs of all records.
pub struct Readouts {
    /// The records in flight, the oldest first. The oldest is record `collected`, and their numbers
    /// are consecutive.
    pub(crate) flights: VecDeque<InFlight>,
    /// The outputs that they owe, in the order in which they are collected.
    pub(crate) owed: VecDeque<OwedRead>,
    /// The collected records with an output that nobody asked for yet, the oldest first.
    pub(crate) pending: VecDeque<CollectedOutputNumbers>,
    /// The outputs that wait for delivery, in no particular order.
    pub(crate) ready: Vec<ReadyReadout>,
    /// The index in `ready` of each number.
    pub(crate) places: NumberMap<usize>,
    /// For each request to which a record in flight owes an output, how many are owed. The number
    /// of requests is not bounded.
    pub(crate) waits: NumberMap<u64>,
    /// How many records were collected, including the load. This is the number of the first record
    /// that was not collected.
    pub(crate) collected: u64,
    /// The number that the next collected output gets.
    pub(crate) next_number: u64,
    /// The log of outputs, in order.
    pub(crate) emitted: Ghost<Seq<Emission>>,
    /// What is known of each step that gives an output, by the step's number.
    pub(crate) notes: Ghost<Map<nat, OutNote>>,
}

impl Readouts {
    /// The records in flight, the oldest first.
    pub closed spec fn flights(&self) -> Seq<InFlight> {
        self.flights@
    }

    /// The outputs that they owe, in the order in which they are collected.
    pub closed spec fn owed(&self) -> Seq<OwedRead> {
        self.owed@
    }

    /// The outputs that wait for delivery. Their order means nothing.
    pub closed spec fn ready(&self) -> Seq<Readout> {
        Seq::new(self.ready@.len(), |i: int| self.ready@[i].out)
    }

    /// The output that waits under number `n`.
    pub closed spec fn output(&self, n: u64) -> Option<Readout> {
        if self.places@.contains_key(n) {
            Some(self.ready@[self.places@[n] as int].out)
        } else {
            None
        }
    }

    /// The output with number `n` waits, and `readback` gave the number out. Only such an output
    /// can be delivered, so a refused delivery has used up no name.
    pub closed spec fn given(&self, n: u64) -> bool {
        self.places@.contains_key(n) && self.ready@[self.places@[n] as int].given
    }

    /// The number of output `place` of the collected invocation `invocation`, as long as nobody
    /// asked for it.
    pub closed spec fn number_at_place(&self, record: u64, place: nat) -> Option<u64> {
        number_in(self.pending@, record, place)
    }

    /// How many records were collected. This is the number of the first record that was not
    /// collected.
    pub closed spec fn collected(&self) -> nat {
        self.collected as nat
    }

    /// The number of the next record that is noted.
    pub closed spec fn next_record(&self) -> nat {
        self.collected as nat + self.flights@.len()
    }

    /// The number that the next output gets.
    pub closed spec fn next_number(&self) -> u64 {
        self.next_number
    }

    /// For each output that waits, in the order of `ready`: its number, and whether `readback` gave
    /// the number out.
    pub closed spec fn numbers(&self) -> Seq<(u64, bool)> {
        Seq::new(self.ready@.len(), |i: int| (self.ready@[i].number, self.ready@[i].given))
    }

    /// The index in `ready` of the output with each number.
    pub closed spec fn places(&self) -> Map<u64, usize> {
        self.places@
    }

    /// The collected records with an output that nobody asked for yet, the oldest first: the
    /// record, and for each of its outputs the number under which it waits. `None`: that name was
    /// used up.
    pub closed spec fn names(&self) -> Seq<(u64, Seq<Option<u64>>)> {
        Seq::new(self.pending@.len(), |i: int| (self.pending@[i].record, self.pending@[i].numbers@))
    }

    /// For each request to which a record in flight owes an output, how many are owed (`owes`).
    pub closed spec fn counts(&self) -> Map<u64, u64> {
        self.waits@
    }

    /// The log of outputs, in order.
    pub closed spec fn emitted(&self) -> Seq<Emission> {
        self.emitted@
    }

    /// What is known of each step that gives an output.
    pub closed spec fn notes(&self) -> Map<nat, OutNote> {
        self.notes@
    }

    /// How many outputs the records in flight owe request `q`.
    pub closed spec fn owes(&self, q: ReqId) -> nat {
        owed_reqs(self.owed@).count(q)
    }

    /// **What the requests wait for**: one entry for each output that a record in flight owes, and
    /// one for each that was collected but not delivered. For each of them the session reserves one
    /// place in a client's queue.
    pub closed spec fn waits(&self) -> Multiset<ReqId> {
        owed_reqs(self.owed@).add(ready_reqs(self.ready()))
    }
}

/// The number that `pending` keeps for output `place` of invocation `invocation`. `None`: there is
/// no such record or output, or its name was used up.
pub(crate) open spec fn number_in(
    pending: Seq<CollectedOutputNumbers>,
    record: u64,
    place: nat,
) -> Option<u64>
    decreases pending.len(),
{
    if pending.len() == 0 {
        None
    } else if pending.last().record != record {
        number_in(pending.drop_last(), record, place)
    } else if place < pending.last().numbers@.len() {
        pending.last().numbers@[place as int]
    } else {
        None
    }
}

/// If the records of `pending` are in increasing order, `number_in` finds each record's own entry.
pub(crate) proof fn lemma_number_in(pending: Seq<CollectedOutputNumbers>, i: int, place: nat)
    requires
        forall|a: int, b: int|
            0 <= a < b < pending.len() ==> (#[trigger] pending[a]).record < (
            #[trigger] pending[b]).record,
        0 <= i < pending.len() && place < pending[i].numbers@.len(),
    ensures
        number_in(pending, pending[i].record, place) == pending[i].numbers@[place as int],
    decreases pending.len(),
{
    if i < pending.len() - 1 {
        let less = pending.drop_last();
        assert(less[i] == pending[i]);
        assert forall|a: int, b: int| 0 <= a < b < less.len() implies (#[trigger] less[a]).record
            < (#[trigger] less[b]).record by {
            assert(less[a] == pending[a] && less[b] == pending[b]);
        }
        lemma_number_in(less, i, place);
    }
}

/// Each number names one output, the next number is new, and `places` has the index of each. Each
/// output that waits belongs to a collected record.
#[verifier::opaque]
pub(crate) open spec fn numbers_fit(
    ready: Seq<ReadyReadout>,
    places: Map<u64, usize>,
    next: u64,
    collected: u64,
) -> bool {
    &&& forall|i: int|
        0 <= i < ready.len() ==> places.contains_key((#[trigger] ready[i]).number)
            && places[ready[i].number] == i && ready[i].number < next && ready[i].out.invocation.0
            < collected
    &&& forall|n: u64| #[trigger]
        places.contains_key(n) ==> places[n] < ready.len() && ready[places[n] as int].number == n
}

/// The records of `pending` were collected and are in increasing order. Each name that is left
/// belongs to an output of that record that waits and whose number nobody has. Two names of one
/// record belong to different outputs, so giving one number out does not give out another. For two
/// records this holds since each output names its record.
#[verifier::opaque]
pub(crate) open spec fn pending_right(
    pending: Seq<CollectedOutputNumbers>,
    ready: Seq<ReadyReadout>,
    places: Map<u64, usize>,
    collected: u64,
) -> bool {
    &&& forall|i: int| 0 <= i < pending.len() ==> (#[trigger] pending[i]).record < collected
    &&& forall|i: int, j: int|
        0 <= i < j < pending.len() ==> (#[trigger] pending[i]).record < (
        #[trigger] pending[j]).record
    &&& forall|i: int, k: int|
        0 <= i < pending.len() && 0 <= k < pending[i].numbers@.len() ==> (
        #[trigger] pending[i].numbers@[k] matches Some(n) ==> places.contains_key(n) && places[n]
            < ready.len() && ready[places[n] as int].out.invocation.0 == pending[i].record
            && !ready[places[n] as int].given)
    &&& forall|i: int, a: int, b: int|
        0 <= i < pending.len() && 0 <= a < b < pending[i].numbers@.len() && (
        #[trigger] pending[i].numbers@[a]) is Some ==> pending[i].numbers@[a] != (
        #[trigger] pending[i].numbers@[b])
}

/// **The invariant of the readouts**, which does not mention a run.
#[verifier::opaque]
pub closed spec fn readouts_holds(x: Readouts) -> bool {
    &&& x.collected + x.flights@.len() <= u64::MAX
    &&& numbers_fit(x.ready@, x.places@, x.next_number, x.collected)
    &&& pending_right(x.pending@, x.ready@, x.places@, x.collected)
    &&& owed_by_flight(x.flights@, x.owed@, x.collected as nat)
    &&& owed_counts_right(x.waits@, x.owed@)
    &&& notes_right(x.notes@, x.owed@, x.emitted@)
    &&& in_turn(x.emitted@, x.collected as nat)
}

/// Each output that waits belongs to a collected record, and its number names it.
pub proof fn lemma_ready_collected(x: Readouts, i: int)
    requires
        readouts_holds(x),
        0 <= i < x.ready().len(),
    ensures
        x.ready()[i].invocation.0 < x.collected(),
        x.output(x.numbers()[i].0) == Some(x.ready()[i]),
        x.numbers()[i].0 < x.next_number(),
{
    reveal(readouts_holds);
    reveal(numbers_fit);
    assert(x.ready@[i].out == x.ready()[i]);
}

/// A number that `number_in` finds is in an entry of that record.
proof fn lemma_number_found(pending: Seq<CollectedOutputNumbers>, record: u64, place: nat) -> (i:
    int)
    requires
        number_in(pending, record, place) is Some,
    ensures
        0 <= i < pending.len() && pending[i].record == record && place < pending[i].numbers@.len(),
        pending[i].numbers@[place as int] == number_in(pending, record, place),
    decreases pending.len(),
{
    if pending.last().record != record {
        let i = lemma_number_found(pending.drop_last(), record, place);
        assert(pending.drop_last()[i] == pending[i]);
        i
    } else {
        pending.len() - 1
    }
}

/// A number that was given out names an output that waits.
pub proof fn lemma_given_waits(x: Readouts, n: u64)
    requires
        x.given(n),
    ensures
        x.output(n) is Some,
{
}

/// **A number that names an output is below the next number**, so the next one is new, and the
/// output's record was collected.
pub proof fn lemma_output_numbered(x: Readouts, n: u64)
    requires
        readouts_holds(x),
        x.output(n) is Some,
    ensures
        n < x.next_number(),
        x.output(n)->0.invocation.0 < x.collected(),
{
    reveal(readouts_holds);
    reveal(numbers_fit);
    assert(x.ready@[x.places@[n] as int].number == n);
}

/// **A name that was not used up belongs to an output of that record that waits**, and nobody has
/// its number.
pub proof fn lemma_name_waits(x: Readouts, record: u64, place: nat)
    requires
        readouts_holds(x),
        x.number_at_place(record, place) is Some,
    ensures
        ({
            let n = x.number_at_place(record, place)->0;
            x.output(n) is Some && x.output(n)->0.invocation.0 == record && !x.given(n) && record
                < x.collected()
        }),
{
    reveal(readouts_holds);
    reveal(pending_right);
    let i = lemma_number_found(x.pending@, record, place);
    assert(x.pending@[i].numbers@[place as int] is Some);
}

/// The next record is the one after those in flight.
pub proof fn lemma_next_record(x: Readouts)
    ensures
        x.next_record() == x.collected() + x.flights().len(),
{
}

/// An output that a number names is among those that wait, at the number's index.
pub proof fn lemma_output_waits(x: Readouts, n: u64)
    requires
        readouts_holds(x),
        x.output(n) is Some,
    ensures
        x.places()[n] < x.ready().len() && x.ready()[x.places()[n] as int] == x.output(n)->0,
        x.ready().contains(x.output(n)->0),
{
    reveal(readouts_holds);
    reveal(numbers_fit);
    assert(x.ready()[x.places@[n] as int] == x.output(n)->0);
}

/// What the records in flight owe a request is part of what it waits for.
pub proof fn lemma_owed_outputs_awaited(x: Readouts, q: ReqId)
    ensures
        x.owes(q) <= x.waits().count(q),
{
}

/// **No output is logged twice**: the log has one entry for each value.
pub proof fn lemma_written_once(x: Readouts)
    requires
        readouts_holds(x),
    ensures
        forall|i: int, j: int|
            0 <= i < x.emitted().len() && 0 <= j < x.emitted().len() && (
            #[trigger] x.emitted()[i]).value == (#[trigger] x.emitted()[j]).value ==> i == j,
{
    reveal(readouts_holds);
    lemma_emitted_once(x.notes@, x.owed@, x.emitted@);
}

/// **The log of outputs is in the order of their records.**
pub proof fn lemma_written_in_turn(x: Readouts)
    requires
        readouts_holds(x),
    ensures
        forall|i: int, j: int|
            0 <= i < j < x.emitted().len() ==> (#[trigger] x.emitted()[i]).invocation <= (
            #[trigger] x.emitted()[j]).invocation,
{
    reveal(readouts_holds);
    reveal(in_turn);
}

/// **Giving a number out keeps the names right.** Name `at` (an index in `pending`, and an output
/// of that record) is used up, and its output is marked as given.
pub(crate) proof fn lemma_name_used(
    pending: (Seq<CollectedOutputNumbers>, Seq<CollectedOutputNumbers>),
    ready: (Seq<ReadyReadout>, Seq<ReadyReadout>),
    places: Map<u64, usize>,
    next: u64,
    collected: u64,
    at: (int, int),
)
    requires
        numbers_fit(ready.0, places, next, collected),
        pending_right(pending.0, ready.0, places, collected),
        0 <= at.0 < pending.0.len() && 0 <= at.1 < pending.0[at.0].numbers@.len(),
        pending.0[at.0].numbers@[at.1] is Some,
        pending.1.len() == pending.0.len() && ready.1.len() == ready.0.len(),
        forall|i: int|
            0 <= i < pending.0.len() ==> (#[trigger] pending.1[i]).record == pending.0[i].record,
        forall|i: int|
            0 <= i < pending.0.len() && i != at.0 ==> (#[trigger] pending.1[i]).numbers@
                == pending.0[i].numbers@,
        pending.1[at.0].numbers@ == pending.0[at.0].numbers@.update(at.1, None),
        forall|j: int|
            0 <= j < ready.0.len() ==> (#[trigger] ready.1[j]).number == ready.0[j].number
                && ready.1[j].out == ready.0[j].out,
        forall|j: int|
            0 <= j < ready.0.len() ==> (#[trigger] ready.1[j]).given == (ready.0[j].given || j
                == places[pending.0[at.0].numbers@[at.1]->0]),
    ensures
        numbers_fit(ready.1, places, next, collected),
        pending_right(pending.1, ready.1, places, collected),
{
    reveal(numbers_fit);
    reveal(pending_right);
    let (p, q, r, s) = (pending.0, pending.1, ready.0, ready.1);
    let n = p[at.0].numbers@[at.1]->0;
    assert forall|i: int, k: int| 0 <= i < q.len() && 0 <= k < q[i].numbers@.len() implies (
    #[trigger] q[i].numbers@[k] matches Some(m) ==> places.contains_key(m) && places[m] < s.len()
        && s[places[m] as int].out.invocation.0 == q[i].record && !s[places[m] as int].given) by {
        if let Some(m) = q[i].numbers@[k] {
            assert(p[i].numbers@[k] == Some(m) && (i, k) != at);
            assert(q[i].record == p[i].record);
            // The same index would mean the same number, and so the same record and, in it, the
            // same output.
            if places[m] == places[n] {
                assert(r[places[m] as int].number == m && r[places[n] as int].number == n);
                if i < at.0 {
                    assert(p[i].record < p[at.0].record);
                } else if at.0 < i {
                    assert(p[at.0].record < p[i].record);
                }
            }
        }
    }
    assert forall|i: int, a: int, b: int|
        0 <= i < q.len() && 0 <= a < b < q[i].numbers@.len() && (
        #[trigger] q[i].numbers@[a]) is Some implies q[i].numbers@[a] != (
    #[trigger] q[i].numbers@[b]) by {
        assert(p[i].numbers@[a] == q[i].numbers@[a]);
        assert(p[i].numbers@[a] != p[i].numbers@[b]);
    }
    assert forall|i: int, j: int| 0 <= i < j < q.len() implies (#[trigger] q[i]).record < (
    #[trigger] q[j]).record by {
        assert(p[i].record < p[j].record);
    }
}

/// **Collecting a record keeps the names right.** Its outputs `back` get the numbers from `next`
/// on, in their order, and `b` has their names.
pub(crate) proof fn lemma_names_added(
    pending: Seq<CollectedOutputNumbers>,
    b: CollectedOutputNumbers,
    ready: Seq<ReadyReadout>,
    back: Seq<ReadyReadout>,
    places: (Map<u64, usize>, Map<u64, usize>),
    next: u64,
    collected: u64,
)
    requires
        numbers_fit(ready, places.0, next, collected),
        pending_right(pending, ready, places.0, collected),
        collected < u64::MAX && next + back.len() <= u64::MAX,
        b.record == collected && b.numbers@.len() == back.len(),
        forall|k: int| 0 <= k < back.len() ==> #[trigger] b.numbers@[k] == Some((next + k) as u64),
        forall|k: int|
            0 <= k < back.len() ==> (#[trigger] back[k]).number == next + k && !back[k].given
                && back[k].out.invocation.0 == collected,
        forall|x: u64| #[trigger]
            places.1.contains_key(x) == (places.0.contains_key(x) || next <= x < next + back.len()),
        forall|x: u64| #[trigger] places.0.contains_key(x) ==> places.1[x] == places.0[x],
        forall|x: u64|
            next <= x < next + back.len() ==> #[trigger] places.1[x] == ready.len() + (x - next),
    ensures
        numbers_fit(ready + back, places.1, (next + back.len()) as u64, (collected + 1) as u64),
        pending_right(pending.push(b), ready + back, places.1, (collected + 1) as u64),
{
    reveal(numbers_fit);
    reveal(pending_right);
    let (q, s, m1) = (pending.push(b), ready + back, places.1);
    assert forall|x: u64| #[trigger] places.0.contains_key(x) implies x < next by {
        assert(ready[places.0[x] as int].number == x);
    }
    assert forall|i: int| 0 <= i < s.len() implies m1.contains_key((#[trigger] s[i]).number)
        && m1[s[i].number] == i && s[i].number < next + back.len() && s[i].out.invocation.0
        < collected + 1 by {
        if i < ready.len() {
            assert(s[i] == ready[i]);
            assert(places.0.contains_key(ready[i].number));
        } else {
            assert(s[i] == back[i - ready.len()]);
        }
    }
    assert forall|x: u64| #[trigger] m1.contains_key(x) implies m1[x] < s.len()
        && s[m1[x] as int].number == x by {
        if places.0.contains_key(x) {
            assert(s[m1[x] as int] == ready[places.0[x] as int]);
        } else {
            assert(s[m1[x] as int] == back[x - next]);
        }
    }
    assert forall|i: int, k: int| 0 <= i < q.len() && 0 <= k < q[i].numbers@.len() implies (
    #[trigger] q[i].numbers@[k] matches Some(n) ==> m1.contains_key(n) && m1[n] < s.len()
        && s[m1[n] as int].out.invocation.0 == q[i].record && !s[m1[n] as int].given) by {
        if let Some(n) = q[i].numbers@[k] {
            if i < pending.len() {
                assert(q[i] == pending[i] && pending[i].numbers@[k] == Some(n));
                assert(places.0.contains_key(n));
                assert(s[m1[n] as int] == ready[places.0[n] as int]);
            } else {
                assert(b.numbers@[k] == Some((next + k) as u64));
                assert(s[m1[n] as int] == back[k]);
            }
        }
    }
    assert forall|i: int, a: int, c: int|
        0 <= i < q.len() && 0 <= a < c < q[i].numbers@.len() && (
        #[trigger] q[i].numbers@[a]) is Some implies q[i].numbers@[a] != (
    #[trigger] q[i].numbers@[c]) by {
        if i < pending.len() {
            assert(q[i] == pending[i]);
        } else {
            assert(b.numbers@[a] == Some((next + a) as u64) && b.numbers@[c] == Some(
                (next + c) as u64,
            ));
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < q.len() implies (#[trigger] q[i]).record < (
    #[trigger] q[j]).record by {
        assert(q[i] == pending[i]);
        if j < pending.len() {
            assert(q[j] == pending[j]);
        }
    }
}

/// Control: two names of one record for one output are refused.
proof fn lemma_two_names_refused(x: Readouts, i: int, a: int, b: int)
    requires
        0 <= i < x.pending@.len() && 0 <= a < b < x.pending@[i].numbers@.len(),
        x.pending@[i].numbers@[a] is Some && x.pending@[i].numbers@[a] == x.pending@[i].numbers@[b],
    ensures
        !readouts_holds(x),
{
    reveal(readouts_holds);
    reveal(pending_right);
}

/// Control: two outputs under one number are refused.
proof fn lemma_number_twice_refused(x: Readouts, i: int, j: int)
    requires
        0 <= i < j < x.ready@.len() && x.ready@[i].number == x.ready@[j].number,
    ensures
        !readouts_holds(x),
{
    reveal(readouts_holds);
    reveal(numbers_fit);
}

/// Control: a number that was given out but can still be asked for is refused.
proof fn lemma_given_again_refused(x: Readouts, i: int, k: int)
    requires
        0 <= i < x.pending@.len() && 0 <= k < x.pending@[i].numbers@.len(),
        x.pending@[i].numbers@[k] matches Some(n) && x.given(n),
    ensures
        !readouts_holds(x),
{
    reveal(readouts_holds);
    reveal(pending_right);
}

/// Control: an output that waits although its record was not collected is refused.
proof fn lemma_early_ready_refused(x: Readouts, i: int)
    requires
        0 <= i < x.ready@.len() && x.ready@[i].out.invocation.0 >= x.collected,
    ensures
        !readouts_holds(x),
{
    reveal(readouts_holds);
    reveal(numbers_fit);
}

/// **The oldest record's outputs are the first ones owed**, each at its own index and noted under
/// its step.
pub proof fn lemma_oldest_owed(a: Readouts, n: nat)
    requires
        readouts_holds(a),
        a.flights().len() > 0 && a.flights()[0].output_count == n,
    ensures
        n <= a.owed().len(),
        forall|i: int|
            0 <= i < a.owed().len() ==> ((#[trigger] a.owed()[i]).record < a.collected() + 1 <==> i
                < n),
        forall|i: int|
            0 <= i < n ==> (#[trigger] a.owed()[i]).record == a.collected() && a.owed()[i].place
                == i,
        forall|i: int|
            0 <= i < n ==> a.notes().contains_key((#[trigger] a.owed()[i]).note.step as nat)
                && a.notes()[a.owed()[i].note.step as nat].place == a.owed()[i].place,
{
    assert(notes_right(a.notes@, a.owed@, a.emitted@) && owed_by_flight(
        a.flights@,
        a.owed@,
        a.collected as nat,
    )) by {
        reveal(readouts_holds);
    }
    lemma_flight_collected(a.flights@, a.owed@, a.collected as nat);
    let (first, rest) = (a.owed@.take(n as int), a.owed@.skip(n as int));
    assert forall|i: int| 0 <= i < n implies (#[trigger] a.owed()[i]).record == a.collected()
        && a.owed()[i].place == i by {
        assert(first[i] == a.owed()[i]);
    }
    assert forall|i: int| 0 <= i < a.owed().len() implies ((#[trigger] a.owed()[i]).record
        < a.collected() + 1 <==> i < n) by {
        if i >= n {
            reveal(owed_by_flight);
            assert(rest[i - n] == a.owed()[i]);
        }
    }
    reveal(notes_right);
}

/// How the views are related, for a proof that does not see the lists.
pub proof fn lemma_seen(x: Readouts)
    ensures
        x.next_record() == x.collected() + x.flights().len() && x.collected() <= u64::MAX,
        x.numbers().len() == x.ready().len(),
        x.waits() == owed_reqs(x.owed()).add(ready_reqs(x.ready())),
        forall|n: u64| (#[trigger] x.output(n)) is None <==> !x.places().contains_key(n),
        forall|q: ReqId| #[trigger] x.owes(q) == owed_reqs(x.owed()).count(q),
{
}

/// What each view is, for a proof that sees the lists.
pub(crate) proof fn lemma_views(x: Readouts)
    ensures
        x.flights() == x.flights@ && x.owed() == x.owed@ && x.emitted() == x.emitted@ && x.notes()
            == x.notes@,
        x.ready() == Seq::new(x.ready@.len(), |i: int| x.ready@[i].out),
        x.collected() == x.collected && x.next_record() == x.collected + x.flights@.len()
            && x.next_number() == x.next_number,
        x.waits() == owed_reqs(x.owed@).add(ready_reqs(x.ready())),
        forall|n: u64| #[trigger]
            x.output(n) == if x.places@.contains_key(n) {
                Some(x.ready@[x.places@[n] as int].out)
            } else {
                None
            },
        forall|k: u64, place: nat| #[trigger]
            x.number_at_place(k, place) == number_in(x.pending@, k, place),
        forall|q: ReqId| #[trigger] x.owes(q) == owed_reqs(x.owed@).count(q),
{
}

} // verus!

//! What is noted of a record's outputs when the record is submitted ([`OwedRead`]), and how the
//! notes tie each output to one record and one step: `owed_by_flight` (which output is of which
//! record), `owed_counts_right` (how many outputs each request waits for), `notes_right` (a step
//! gives one output, so nothing is logged twice) and `in_turn` (the outputs are logged record after
//! record).
#[cfg(verus_keep_ghost)]
use crate::session::control::deliver::Readout;
use crate::session::control::deliver::StepNote;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Emission;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

/// A record in flight.
pub struct InFlight {
    /// How many outputs it owes. 0: it updates the block table, none of its batched requests emits,
    /// or its plan hands no output to the host.
    pub output_count: usize,
    /// Its plan. `None`: it only updates the block table.
    pub plan: Option<usize>,
    /// How many steps the run has, this record's included.
    pub steps_through: u64,
}

/// An output that a record in flight owes.
pub struct OwedRead {
    /// The record.
    pub record: u64,
    /// Which of the record's outputs it is, in the order of the batched requests and of the steps
    /// of each.
    pub place: usize,
    /// The batch index of its batched request.
    pub batch_index: u32,
    /// Its step, as noted when the record was submitted.
    pub note: StepNote,
}

/// What is known of a step that gives an output.
pub ghost struct OutNote {
    /// The record that runs it.
    pub record: nat,
    /// Its request.
    pub req: ReqId,
    /// Which of the record's outputs it gives.
    pub place: nat,
    /// Once the output is collected: the index of the host read that brought it in the path's list,
    /// and the output's index in the log.
    pub read: Option<(nat, nat)>,
}

// ---------------------------------------------------------------- Which output is of which record
/// How many outputs the first `j` records in flight owe.
pub(crate) open spec fn owed_count_before(flights: Seq<InFlight>, j: int) -> nat
    decreases j,
{
    if j <= 0 {
        0
    } else {
        owed_count_before(flights, j - 1) + flights[j - 1].output_count as nat
    }
}

/// **The outputs owed are those of the records in flight**, record after record, and within a
/// record in its own order. The first record in flight has number `collected`.
#[verifier::opaque]
pub(crate) open spec fn owed_by_flight(
    flights: Seq<InFlight>,
    owed: Seq<OwedRead>,
    collected: nat,
) -> bool {
    &&& owed.len() == owed_count_before(flights, flights.len() as int)
    &&& forall|k: int|
        0 <= k < owed.len() ==> {
            let x = #[trigger] owed[k];
            let j = x.record - collected;
            &&& 0 <= j < flights.len() && x.place < flights[j].output_count
            &&& k == owed_count_before(flights, j) + x.place
        }
}

/// More records owe at least as many outputs.
proof fn lemma_reads_before(flights: Seq<InFlight>, i: int, j: int)
    requires
        0 <= i <= j <= flights.len(),
    ensures
        owed_count_before(flights, i) <= owed_count_before(flights, j),
    decreases j - i,
{
    if i < j {
        lemma_reads_before(flights, i, j - 1);
    }
}

/// How many outputs the first `j` records owe does not depend on the later ones.
proof fn lemma_reads_prefix(a: Seq<InFlight>, b: Seq<InFlight>, j: int)
    requires
        0 <= j <= a.len() <= b.len(),
        forall|i: int| 0 <= i < a.len() ==> #[trigger] b[i] == a[i],
    ensures
        owed_count_before(b, j) == owed_count_before(a, j),
    decreases j,
{
    if j > 0 {
        lemma_reads_prefix(a, b, j - 1);
        assert(b[j - 1] == a[j - 1]);
    }
}

/// The first `j` records owe what the first one owes plus what the other `j - 1` owe.
proof fn lemma_reads_skip(a: Seq<InFlight>, j: int)
    requires
        1 <= j <= a.len(),
    ensures
        owed_count_before(a, j) == a[0].output_count + owed_count_before(a.skip(1), j - 1),
    decreases j,
{
    if j == 1 {
        assert(owed_count_before(a, 0) == 0);
    } else {
        lemma_reads_skip(a, j - 1);
        assert(a.skip(1)[j - 2] == a[j - 1]);
    }
}

/// The outputs `new` are those of record `record`, all of them, in order.
pub(crate) open spec fn of_record(new: Seq<OwedRead>, record: nat) -> bool {
    forall|i: int| 0 <= i < new.len() ==> (#[trigger] new[i]).record == record && new[i].place == i
}

/// Noting a record adds its outputs at the end.
pub(crate) proof fn lemma_flight_noted(
    flights: Seq<InFlight>,
    owed: Seq<OwedRead>,
    collected: nat,
    f: InFlight,
    new: Seq<OwedRead>,
)
    requires
        owed_by_flight(flights, owed, collected),
        new.len() == f.output_count,
        of_record(new, collected + flights.len()),
    ensures
        owed_by_flight(flights.push(f), owed + new, collected),
{
    reveal(owed_by_flight);
    let (g, all) = (flights.push(f), owed + new);
    let n = flights.len() as int;
    lemma_reads_prefix(flights, g, n);
    assert(owed_count_before(g, n + 1) == owed_count_before(g, n) + g[n].output_count);
    assert forall|k: int| 0 <= k < all.len() implies ({
        let x = #[trigger] all[k];
        let j = x.record - collected;
        &&& 0 <= j < g.len() && x.place < g[j].output_count
        &&& k == owed_count_before(g, j) + x.place
    }) by {
        if k < owed.len() {
            assert(all[k] == owed[k]);
            lemma_reads_prefix(flights, g, owed[k].record - collected);
        } else {
            assert(all[k] == new[k - owed.len()]);
        }
    }
}

/// Collecting the oldest record removes its outputs, which are the first ones owed.
pub(crate) proof fn lemma_flight_collected(
    flights: Seq<InFlight>,
    owed: Seq<OwedRead>,
    collected: nat,
)
    requires
        owed_by_flight(flights, owed, collected),
        flights.len() > 0,
    ensures
        flights[0].output_count <= owed.len(),
        of_record(owed.take(flights[0].output_count as int), collected),
        owed_by_flight(flights.skip(1), owed.skip(flights[0].output_count as int), collected + 1),
{
    reveal(owed_by_flight);
    let (n, len) = (flights[0].output_count as int, flights.len() as int);
    let (g, rest) = (flights.skip(1), owed.skip(n));
    lemma_reads_skip(flights, len);
    assert(owed_count_before(flights, 0) == 0);
    assert(owed_count_before(flights, 1) == owed_count_before(flights, 0)
        + flights[0].output_count);
    assert forall|i: int| 0 <= i < n implies (#[trigger] owed.take(n)[i]).record == collected
        && owed.take(n)[i].place == i by {
        let x = owed[i];
        if x.record - collected >= 1 {
            lemma_reads_before(flights, 1, x.record - collected);
        }
    }
    assert forall|k: int| 0 <= k < rest.len() implies ({
        let x = #[trigger] rest[k];
        let j = x.record - (collected + 1);
        &&& 0 <= j < g.len() && x.place < g[j].output_count
        &&& k == owed_count_before(g, j) + x.place
    }) by {
        let x = owed[k + n];
        assert(rest[k] == x);
        if x.record == collected {
            assert(k + n == x.place);
        }
        lemma_reads_skip(flights, x.record - collected);
        assert(g[x.record - collected - 1] == flights[x.record - collected]);
    }
}

// ---------------------------------------------------------------- How many each request waits for
/// The requests of the outputs owed, one entry per output.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn owed_reqs(owed: Seq<OwedRead>) -> Multiset<ReqId> {
    Seq::new(owed.len(), |i: int| owed[i].note.req).to_multiset()
}

/// The requests of the outputs that wait for delivery, one entry per output.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn ready_reqs(ready: Seq<Readout>) -> Multiset<ReqId> {
    Seq::new(ready.len(), |i: int| ready[i].note.req).to_multiset()
}

/// **`waits` counts what is owed**: for each request to which an output is owed, how many, and no
/// entry for any other request. There is no upper limit: a request may have as many records in
/// flight as its client's queue has places.
#[verifier::opaque]
pub(crate) open spec fn owed_counts_right(waits: Map<u64, u64>, owed: Seq<OwedRead>) -> bool {
    forall|q: u64|
        #![trigger waits.contains_key(q)]
        #![trigger owed_reqs(owed).count(ReqId(q))]
        {
            &&& waits.contains_key(q) == (owed_reqs(owed).count(ReqId(q)) > 0)
            &&& waits.contains_key(q) ==> waits[q] == owed_reqs(owed).count(ReqId(q))
        }
}

/// The requests of two lists joined are those of the one plus those of the other.
proof fn lemma_owed_add(a: Seq<OwedRead>, b: Seq<OwedRead>)
    ensures
        owed_reqs(a + b) == owed_reqs(a).add(owed_reqs(b)),
{
    let (x, y) = (
        Seq::new(a.len(), |i: int| a[i].note.req),
        Seq::new(b.len(), |i: int| b[i].note.req),
    );
    assert(Seq::new((a + b).len(), |i: int| (a + b)[i].note.req) =~= x + y);
    vstd::seq_lib::lemma_multiset_commutative(x, y);
}

/// One more output owed adds one to the count of its request and changes no other.
pub(crate) proof fn lemma_owed_push(owed: Seq<OwedRead>, x: OwedRead)
    ensures
        owed_reqs(owed.push(x)) == owed_reqs(owed).insert(x.note.req),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    assert(Seq::new(owed.push(x).len(), |i: int| owed.push(x)[i].note.req) =~= Seq::new(
        owed.len(),
        |i: int| owed[i].note.req,
    ).push(x.note.req));
}

/// **Collecting outputs changes no count**: the first `n` outputs owed leave the list, and as many
/// outputs of the same requests, in the same order, wait for delivery.
pub(crate) proof fn lemma_waits_collected(
    owed: Seq<OwedRead>,
    n: int,
    ready: Seq<Readout>,
    back: Seq<Readout>,
)
    requires
        0 <= n <= owed.len(),
        back.len() == n,
        forall|i: int| 0 <= i < n ==> (#[trigger] back[i]).note.req == owed[i].note.req,
    ensures
        owed_reqs(owed.skip(n)).add(ready_reqs(ready + back)) == owed_reqs(owed).add(
            ready_reqs(ready),
        ),
{
    let (r, b) = (
        Seq::new(ready.len(), |i: int| ready[i].note.req),
        Seq::new(back.len(), |i: int| back[i].note.req),
    );
    assert(Seq::new((ready + back).len(), |i: int| (ready + back)[i].note.req) =~= r + b);
    vstd::seq_lib::lemma_multiset_commutative(r, b);
    assert(owed =~= owed.take(n) + owed.skip(n));
    lemma_owed_add(owed.take(n), owed.skip(n));
    assert(b =~= Seq::new(owed.take(n).len(), |i: int| owed.take(n)[i].note.req));
    assert(owed_reqs(owed.skip(n)).add(ready_reqs(ready + back)) =~= owed_reqs(owed).add(
        ready_reqs(ready),
    ));
}

/// Control: a count that is one too low is refused.
proof fn lemma_low_count_refused(waits: Map<u64, u64>, owed: Seq<OwedRead>, q: u64)
    requires
        waits.contains_key(q),
        waits[q] + 1 == owed_reqs(owed).count(ReqId(q)),
    ensures
        !owed_counts_right(waits, owed),
{
    reveal(owed_counts_right);
}

// ---------------------------------------------------------------- One output a step
/// **Each step that gives an output has a note, and gives one output**: an output owed is noted as
/// not read yet, and a logged one is noted with its own index in the log.
#[verifier::opaque]
pub(crate) open spec fn notes_right(
    notes: Map<nat, OutNote>,
    owed: Seq<OwedRead>,
    emitted: Seq<Emission>,
) -> bool {
    &&& forall|k: int|
        0 <= k < owed.len() ==> {
            let x = #[trigger] owed[k];
            let s = x.note.step as nat;
            &&& notes.contains_key(s)
            &&& notes[s] == (OutNote {
                record: x.record as nat,
                req: x.note.req,
                place: x.place as nat,
                read: None,
            })
        }
    &&& forall|e: int|
        0 <= e < emitted.len() ==> {
            let s = (#[trigger] emitted[e]).value.step.0;
            &&& notes.contains_key(s) && notes[s].record == emitted[e].invocation
            &&& notes[s].read matches Some(r) && r.1 == e
        }
}

/// **No output is logged twice**: two entries of one step would both have to be at the index that
/// the step's note names.
pub(crate) proof fn lemma_emitted_once(
    notes: Map<nat, OutNote>,
    owed: Seq<OwedRead>,
    emitted: Seq<Emission>,
)
    requires
        notes_right(notes, owed, emitted),
    ensures
        forall|i: int, j: int|
            0 <= i < emitted.len() && 0 <= j < emitted.len() && (#[trigger] emitted[i]).value == (
            #[trigger] emitted[j]).value ==> i == j,
{
    reveal(notes_right);
}

/// Two outputs owed are of different steps.
pub(crate) proof fn lemma_owed_steps_apart(
    notes: Map<nat, OutNote>,
    flights: Seq<InFlight>,
    owed: Seq<OwedRead>,
    emitted: Seq<Emission>,
    collected: nat,
    i: int,
    j: int,
)
    requires
        notes_right(notes, owed, emitted),
        owed_by_flight(flights, owed, collected),
        0 <= i < j < owed.len(),
    ensures
        owed[i].note.step != owed[j].note.step,
{
    reveal(notes_right);
    reveal(owed_by_flight);
    if owed[i].note.step == owed[j].note.step {
        assert(owed[i].record == owed[j].record && owed[i].place == owed[j].place);
    }
}

/// An owed output is logged: its step's note says where, and the notes stay right without it in the
/// list.
pub(crate) proof fn lemma_note_read(
    notes: Map<nat, OutNote>,
    flights: Seq<InFlight>,
    owed: Seq<OwedRead>,
    emitted: Seq<Emission>,
    collected: nat,
    e: Emission,
    read: nat,
)
    requires
        notes_right(notes, owed, emitted),
        owed_by_flight(flights, owed, collected),
        owed.len() > 0,
        e.value.step.0 == owed[0].note.step && e.invocation == owed[0].record,
    ensures
        notes_right(
            notes.insert(
                e.value.step.0,
                OutNote { read: Some((read, emitted.len())), ..notes[e.value.step.0] },
            ),
            owed.skip(1),
            emitted.push(e),
        ),
{
    let s = e.value.step.0;
    let n2 = notes.insert(s, OutNote { read: Some((read, emitted.len())), ..notes[s] });
    let (rest, all) = (owed.skip(1), emitted.push(e));
    assert forall|k: int| 0 < k < owed.len() implies (#[trigger] owed[k]).note.step != s by {
        lemma_owed_steps_apart(notes, flights, owed, emitted, collected, 0, k);
    }
    reveal(notes_right);
    assert(notes[s].read is None) by {
        assert(notes.contains_key(owed[0].note.step as nat));
    }
    assert forall|k: int| 0 <= k < rest.len() implies ({
        let x = #[trigger] rest[k];
        let t = x.note.step as nat;
        &&& n2.contains_key(t)
        &&& n2[t] == (OutNote {
            record: x.record as nat,
            req: x.note.req,
            place: x.place as nat,
            read: None,
        })
    }) by {
        assert(rest[k] == owed[k + 1]);
    }
    assert forall|i: int| 0 <= i < all.len() implies ({
        let t = (#[trigger] all[i]).value.step.0;
        &&& n2.contains_key(t) && n2[t].record == all[i].invocation
        &&& n2[t].read matches Some(r) && r.1 == i
    }) by {
        if i < emitted.len() {
            assert(all[i] == emitted[i]);
            assert(emitted[i].value.step.0 != s);
        }
    }
}

// ---------------------------------------------------------------- Record after record
/// **The outputs were logged record after record**, each of a collected record: none of a later
/// record stands before one of an earlier record.
#[verifier::opaque]
pub(crate) open spec fn in_turn(emitted: Seq<Emission>, collected: nat) -> bool {
    &&& forall|i: int| 0 <= i < emitted.len() ==> (#[trigger] emitted[i]).invocation < collected
    &&& forall|i: int, j: int|
        0 <= i < j < emitted.len() ==> (#[trigger] emitted[i]).invocation <= (
        #[trigger] emitted[j]).invocation
}

/// `in_turn` still holds when the outputs `new` of record `collected` are logged after the others.
pub(crate) proof fn lemma_turn_taken(emitted: Seq<Emission>, new: Seq<Emission>, collected: nat)
    requires
        in_turn(emitted, collected),
        forall|i: int| 0 <= i < new.len() ==> (#[trigger] new[i]).invocation == collected,
    ensures
        in_turn(emitted + new, collected + 1),
{
    reveal(in_turn);
    let all = emitted + new;
    assert forall|i: int| 0 <= i < all.len() implies #[trigger] all[i] == if i < emitted.len() {
        emitted[i]
    } else {
        new[i - emitted.len()]
    } by {}
}

/// Control: an output of record 2 before one of record 1 is refused.
proof fn lemma_out_of_turn_refused(emitted: Seq<Emission>, collected: nat)
    requires
        emitted.len() == 2 && emitted[0].invocation == 2 && emitted[1].invocation == 1,
    ensures
        !in_turn(emitted, collected),
{
    reveal(in_turn);
}

/// Control: a step whose output was logged and is owed again is refused.
proof fn lemma_owed_again_refused(
    notes: Map<nat, OutNote>,
    owed: Seq<OwedRead>,
    emitted: Seq<Emission>,
    k: int,
    e: int,
)
    requires
        0 <= k < owed.len() && 0 <= e < emitted.len(),
        emitted[e].value.step.0 == owed[k].note.step,
    ensures
        !notes_right(notes, owed, emitted),
{
    reveal(notes_right);
}

} // verus!

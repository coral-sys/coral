//! A record's outputs, from the bytes of its host read to what a reader of the readouts finds:
//! `rows_there` (the rows lie in the bytes) and `came_in` (each row waits as the output that was
//! owed for it).
#[cfg(verus_keep_ghost)]
use super::super::collect::{collected_more, comes_as, notes_read, read_rows, rows_there, written_for};
#[cfg(verus_keep_ghost)]
use super::super::notes::{lemma_flight_collected, lemma_turn_taken, lemma_waits_collected, OwedRead};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::lists::*;
use coral_spec::model::value::WordKindData;
use coral_plan_verifier::output_fact::OutputFact;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{numel, TensorCodec, TensorDataV};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::HostReadBytes;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_multiples_vanish;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use coral_plan_ir::data::kind_width;

verus! {

// ---------------------------------------------------------------- The rows of a host read
/// The length of a row in bytes. `None`: there are too few bytes for `n` rows, a row has no words,
/// or the plan's words have another width than their kind.
pub(crate) fn rows_fit(b: &[u8], f: &OutputFact, w: WordKindData, n: usize) -> (r: Option<usize>)
    requires
        n > 0,
    ensures
        match r {
            Some(len) => rows_there(b@, *f, w, n as nat, len as nat),
            None => !rows_there(b@, *f, w, n as nat, (f.n * f.width) as nat),
        },
{
    proof {
        // No product below overflows a `u64` if the rows lie in the bytes: a row is no longer than
        // all of them.
        let len = f.n * f.width;
        assert(b.len() == b@.len());
        lemma_mul_nonnegative(f.n as int, f.width as int);
        lemma_mul_inequality(1, n as int, len);
        lemma_mul_basics(len);
        lemma_mul_is_commutative(len, n as int);
    }
    if f.width != kind_width(&w) || f.n == 0 {
        return None;
    }
    let len = f.n.checked_mul(f.width)?;
    let all = len.checked_mul(n as u64)?;
    let end = f.at.checked_add(all)?;
    if end > b.len() as u64 {
        return None;
    }
    Some(len as usize)
}

/// **Row `i` of the outputs is the `i`-th stretch of `len` bytes**, and its words have a meaning.
pub(crate) proof fn lemma_row(
    b: Seq<u8>,
    f: OutputFact,
    w: WordKindData,
    n: nat,
    len: nat,
    i: int,
    cx: CodecEnv,
)
    requires
        rows_there(b, f, w, n, len),
        0 <= i < n,
    ensures
        ({
            let r = read_rows(b, f, w, n).row(i);
            &&& r.codec == TensorCodec::Int(w) && r.shape == seq![f.n as nat] && r.bytes
                == b.subrange(f.at + i * len, f.at + i * len + len)
            &&& r.wf() && r.meaning(cx) is Some && r.meaning(cx)->0.len() > 0
        }),
        0 <= i * len && (i + 1) * len == i * len + len && f.at + i * len + len <= b.len(),
{
    let (t, m) = (read_rows(b, f, w, n), f.n as nat);
    lemma_mul_is_associative(n as int, f.n as int, f.width as int);
    lemma_mul_nonnegative(i, len as int);
    lemma_mul_inequality(i + 1, n as int, len as int);
    lemma_mul_is_distributive_add_other_way(len as int, i, 1);
    lemma_mul_basics(len as int);
    lemma_mul_nonnegative(n as int, len as int);
    assert(t.bytes.len() == n * len);
    lemma_div_multiples_vanish(len as int, n as int);
    assert(t.rows() == n);
    let r = t.row(i);
    assert(r.shape =~= seq![m]);
    assert(r.bytes =~= b.subrange(f.at + i * len, f.at + i * len + len));
    assert(numel(seq![m]) == m) by {
        assert(seq![m].drop_last() =~= Seq::<nat>::empty());
        assert(numel(Seq::<nat>::empty()) == 1);
        assert(numel(seq![m]) == numel(seq![m].drop_last()) * m);
        lemma_mul_basics(m as int);
    }
}

// ---------------------------------------------------------------- A record that came back
/// `x` is the output that `o` owes, with the number `number` and the row `t`, and nobody was given
/// the number.
pub(crate) open spec fn is_back(x: ReadyReadout, o: OwedRead, number: int, t: TensorDataV) -> bool {
    x.number == number && !x.given && x.out.note == o.note && x.out.invocation.0 == o.record
        && x.out.batch_index == o.batch_index && x.out.out@ == t
}

/// `ready` and `places` are those of `a` with the first `i` rows of `t` added at the end.
pub(crate) open spec fn outputs_appended(
    a: Readouts,
    ready: Seq<ReadyReadout>,
    places: Map<u64, usize>,
    t: TensorDataV,
    i: nat,
) -> bool {
    let r = a.ready@.len();
    &&& ready.len() == r + i && a.ready@ == ready.take(r as int)
    &&& forall|j: int|
        r <= j < r + i ==> is_back(
            #[trigger] ready[j],
            a.owed@[j - r],
            a.next_number + (j - r),
            t.row(j - r),
        )
    &&& forall|x: u64| #[trigger]
        places.contains_key(x) == (a.places@.contains_key(x) || a.next_number <= x < a.next_number
            + i)
    &&& forall|x: u64| #[trigger] a.places@.contains_key(x) ==> places[x] == a.places@[x]
    &&& forall|x: u64|
        a.next_number <= x < a.next_number + i ==> #[trigger] places[x] == r + (x - a.next_number)
}

/// The names `next..next + i`, in order.
pub(crate) open spec fn numbered(numbers: Seq<Option<u64>>, next: u64, i: nat) -> bool {
    numbers.len() == i && forall|k: int|
        0 <= k < i ==> #[trigger] numbers[k] == Some((next + k) as u64)
}

/// **The oldest record's `n` outputs were collected**, with the rows of `t`: `b` is `a` after that,
/// except for the log entries.
#[verifier::opaque]
pub(crate) open spec fn came_in(a: Readouts, b: Readouts, t: TensorDataV, n: nat) -> bool {
    &&& b.flights@ == a.flights@.skip(1) && b.owed@ == a.owed@.skip(n as int)
    &&& b.collected == a.collected + 1 && b.next_number == a.next_number + n
    &&& b.emitted == a.emitted && b.notes == a.notes
    &&& outputs_appended(a, b.ready@, b.places@, t, n)
    &&& b.pending@.len() == a.pending@.len() + 1 && b.pending@.drop_last() == a.pending@
    &&& b.pending@.last().record == a.collected && numbered(
        b.pending@.last().numbers@,
        a.next_number,
        n,
    )
    &&& owed_counts_right(b.waits@, b.owed@)
}

/// One more output is added after the others.
pub(crate) proof fn lemma_put_one(
    a: Readouts,
    ready: Seq<ReadyReadout>,
    places: Map<u64, usize>,
    t: TensorDataV,
    i: nat,
    x: ReadyReadout,
    at: usize,
)
    requires
        outputs_appended(a, ready, places, t, i),
        numbers_fit(a.ready@, a.places@, a.next_number, a.collected),
        a.next_number + i < u64::MAX,
        at == ready.len(),
        is_back(x, a.owed@[i as int], a.next_number + i, t.row(i as int)),
    ensures
        outputs_appended(a, ready.push(x), places.insert(x.number, at), t, i + 1),
{
    reveal(numbers_fit);
    let (r, s, m) = (a.ready@.len(), ready.push(x), places.insert(x.number, at));
    assert(s.take(r as int) =~= ready.take(r as int));
    assert forall|j: int| r <= j < r + i + 1 implies is_back(
        #[trigger] s[j],
        a.owed@[j - r],
        a.next_number + (j - r),
        t.row(j - r),
    ) by {
        if j < r + i {
            assert(s[j] == ready[j]);
        }
    }
    assert forall|y: u64| #[trigger] a.places@.contains_key(y) implies m[y] == a.places@[y] by {
        assert(a.ready@[a.places@[y] as int].number == y);
    }
}

/// The log entries of the collected outputs: row `i` of `t`, at the step of the `i`-th output owed.
pub(crate) open spec fn written(
    a: Readouts,
    t: TensorDataV,
    n: nat,
    back: (EventRef, OutputFact),
    node: GraphNodeId,
    cx: CodecEnv,
) -> Seq<Emission> {
    Seq::new(
        n,
        |i: int|
            Emission {
                value: ValueId { step: StepId(a.owed@[i].note.step as nat), node },
                out: t.row(i).meaning(cx)->0,
                invocation: a.owed@[i].record as nat,
                via: back.1.exit as nat,
                read: back.0,
            },
    )
}

/// **`readouts_holds` still holds after a record is taken in**, and each request waits for as many
/// outputs as before.
pub(crate) proof fn lemma_came_in_holds(
    a: Readouts,
    b: Readouts,
    t: TensorDataV,
    n: nat,
    new: Seq<Emission>,
    read: nat,
)
    requires
        readouts_holds(a),
        a.flights@.len() > 0 && a.flights@[0].output_count == n,
        a.next_number + n <= u64::MAX,
        came_in(a, Readouts { emitted: a.emitted, notes: a.notes, ..b }, t, n),
        new.len() == n,
        forall|i: int|
            0 <= i < n ==> (#[trigger] new[i]).value.step.0 == a.owed@[i].note.step
                && new[i].invocation == a.owed@[i].record,
        b.emitted@ == a.emitted@ + new,
        b.notes@ == notes_back(a.notes@, a.owed@.take(n as int), read, a.emitted@.len()),
    ensures
        readouts_holds(b),
        b.waits() == a.waits(),
{
    lemma_flight_collected_here(a);
    lemma_notes_collected(a, n as int, new, read);
    reveal(came_in);
    reveal(readouts_holds);
    assert forall|i: int| 0 <= i < new.len() implies (#[trigger] new[i]).invocation
        == a.collected by {
        assert(a.owed@.take(n as int)[i] == a.owed@[i]);
    }
    lemma_turn_taken(a.emitted@, new, a.collected as nat);
    let (r, back) = (a.ready@.len(), b.ready@.skip(a.ready@.len() as int));
    assert(a.ready@ + back =~= b.ready@);
    let last = b.pending@.last();
    assert(b.pending@ =~= a.pending@.push(last));
    assert forall|k: int| 0 <= k < back.len() implies (#[trigger] back[k]).number == a.next_number
        + k && !back[k].given && back[k].out.invocation.0 == a.collected by {
        assert(back[k] == b.ready@[r + k]);
        assert(a.owed@.take(n as int)[k] == a.owed@[k]);
    }
    lemma_names_added(
        a.pending@,
        last,
        a.ready@,
        back,
        (a.places@, b.places@),
        a.next_number,
        a.collected,
    );
    let outs = Seq::new(n, |k: int| back[k].out);
    assert(b.ready() =~= a.ready() + outs);
    assert forall|i: int| 0 <= i < n implies (#[trigger] outs[i]).note.req
        == a.owed@[i].note.req by {
        assert(back[i] == b.ready@[r + i]);
    }
    lemma_waits_collected(a.owed@, n as int, a.ready(), outs);
}

/// The oldest record's outputs are the first ones owed.
pub(crate) proof fn lemma_flight_collected_here(a: Readouts)
    requires
        readouts_holds(a),
        a.flights@.len() > 0,
    ensures
        a.flights@[0].output_count <= a.owed@.len(),
        a.collected < u64::MAX,
        super::notes::of_record(
            a.owed@.take(a.flights@[0].output_count as int),
            a.collected as nat,
        ),
        owed_by_flight(
            a.flights@.skip(1),
            a.owed@.skip(a.flights@[0].output_count as int),
            a.collected as nat + 1,
        ),
        owed_counts_right(a.waits@, a.owed@),
        numbers_fit(a.ready@, a.places@, a.next_number, a.collected),
{
    reveal(readouts_holds);
    lemma_flight_collected(a.flights@, a.owed@, a.collected as nat);
}

/// **What a reader finds after a record was taken in**: the older outputs unchanged, and the new
/// ones by their numbers and names.
pub(crate) proof fn lemma_came_in_seen(a: Readouts, b: Readouts, t: TensorDataV, n: nat)
    requires
        readouts_holds(a),
        a.next_number + n <= u64::MAX,
        came_in(a, Readouts { emitted: a.emitted, notes: a.notes, ..b }, t, n),
    ensures
        forall|x: u64|
            #![trigger b.output(x)]
            #![trigger a.output(x)]
            a.output(x) is Some ==> b.output(x) == a.output(x),
        forall|x: u64| a.output(x) is Some ==> #[trigger] b.given(x) == a.given(x),
        forall|x: u64|
            x < a.next_number() && a.output(x) is None ==> #[trigger] b.output(x) is None,
        a.ready().is_prefix_of(b.ready()) && b.ready().len() == a.ready().len() + n,
        forall|i: int|
            0 <= i < n ==> b.output((a.next_number() + i) as u64) == Some(
                #[trigger] b.ready()[a.ready().len() + i],
            ),
        forall|r: u64, p: nat|
            r != a.collected() ==> #[trigger] b.number_at_place(r, p) == a.number_at_place(r, p),
        forall|p: nat| p >= n ==> #[trigger] b.number_at_place(a.collected() as u64, p) is None,
{
    reveal(readouts_holds);
    reveal(numbers_fit);
    reveal(came_in);
    let r = a.ready@.len();
    assert forall|j: int| 0 <= j < r implies #[trigger] b.ready@[j] == a.ready@[j] by {
        assert(b.ready@.take(r as int)[j] == b.ready@[j]);
    }
    assert forall|x: u64| #[trigger] a.places@.contains_key(x) implies b.places@.contains_key(x)
        && b.ready@[b.places@[x] as int] == a.ready@[a.places@[x] as int] by {}
    assert(a.ready() =~= b.ready().subrange(0, r as int));
    lemma_came_in_names(a, b, t, n);
    assert forall|i: int| 0 <= i < n implies b.output((a.next_number() + i) as u64) == Some(
        #[trigger] b.ready()[a.ready().len() + i],
    ) by {
        let x = (a.next_number() + i) as u64;
        assert(b.places@.contains_key(x) && b.places@[x] == r + i);
        assert(b.ready@[r + i].out == b.ready()[r + i]);
    }
}

/// The names after a record was taken in: the older ones, and one for each new output.
proof fn lemma_came_in_names(a: Readouts, b: Readouts, t: TensorDataV, n: nat)
    requires
        came_in(a, Readouts { emitted: a.emitted, notes: a.notes, ..b }, t, n),
    ensures
        forall|k: u64, p: nat| #[trigger]
            b.number_at_place(k, p) == if a.collected != k {
                a.number_at_place(k, p)
            } else if p < n {
                Some((a.next_number + p) as u64)
            } else {
                None
            },
{
    reveal(came_in);
    let last = b.pending@.last();
    assert(b.pending@ =~= a.pending@.push(last));
    assert forall|k: u64, p: nat| #[trigger]
        b.number_at_place(k, p) == if a.collected != k {
            a.number_at_place(k, p)
        } else if p < n {
            Some((a.next_number + p) as u64)
        } else {
            None
        } by {
        lemma_number_push(a.pending@, last, k, p);
        if p < n {
            assert(last.numbers@[p as int] == Some((a.next_number + p) as u64));
        }
    }
}

/// Each new output waits under its number and has its name, and nobody was given the number.
proof fn lemma_came_in_rows(a: Readouts, b: Readouts, t: TensorDataV, n: nat, i: int)
    requires
        a.next_number + n <= u64::MAX,
        came_in(a, Readouts { emitted: a.emitted, notes: a.notes, ..b }, t, n),
        0 <= i < n,
    ensures
        b.output((a.next_number + i) as u64) matches Some(r) && comes_as(a.owed@[i], t.row(i), r)
            || !t.row(i).wf(),
        !b.given((a.next_number + i) as u64),
        b.number_at_place(a.collected, i as nat) == Some((a.next_number + i) as u64),
{
    lemma_came_in_names(a, b, t, n);
    reveal(came_in);
    let x = (a.next_number + i) as u64;
    assert(b.places@.contains_key(x) && b.places@[x] == a.ready@.len() + i);
    assert(is_back(b.ready@[a.ready@.len() + i], a.owed@[i], a.next_number + i, t.row(i)));
}

/// `b` is `a` after its oldest record's `n` outputs were taken in and logged: they are the rows of
/// `len` bytes that the plan puts at `x.1` in the bytes read. `at`: the rule's output node, what
/// the words mean, and the read's index in the path's list.
pub(crate) open spec fn wrote_down(
    a: Readouts,
    b: Readouts,
    n: nat,
    len: nat,
    x: (HostReadBytes, OutputFact, WordKindData),
    at: (GraphNodeId, CodecEnv, nat),
) -> bool {
    &&& readouts_holds(a) && a.flights@.len() > 0 && a.flights@[0].output_count == n
        && a.next_number + n <= u64::MAX
    &&& rows_there(x.0@, x.1, x.2, n, len)
    &&& came_in(
        a,
        Readouts { emitted: a.emitted, notes: a.notes, ..b },
        read_rows(x.0@, x.1, x.2, n),
        n,
    )
    &&& b.emitted@ == a.emitted@ + written(
        a,
        read_rows(x.0@, x.1, x.2, n),
        n,
        (x.0.of().at, x.1),
        at.0,
        at.1,
    )
    &&& b.notes@ == notes_back(a.notes@, a.owed@.take(n as int), at.2, a.emitted@.len())
}

/// **What `collect` says of output `i` of those that it logged**: it is the row that was owed for
/// its step, found by its number and its name.
pub(crate) proof fn lemma_wrote_row(
    a: Readouts,
    b: Readouts,
    n: nat,
    len: nat,
    x: (HostReadBytes, OutputFact, WordKindData),
    at: (GraphNodeId, CodecEnv, nat),
    i: int,
)
    requires
        wrote_down(a, b, n, len, x, at),
        0 <= i < n,
    ensures
        ({
            let (e, t) = (
                b.emitted().skip(a.emitted().len() as int)[i],
                read_rows(x.0@, x.1, x.2, n),
            );
            &&& written_for(a.owed()[i], e, x, at.0) && t.row(i).meaning(at.1) == Some(e.out)
            &&& b.output((a.next_number() + i) as u64) matches Some(r) && comes_as(
                a.owed()[i],
                t.row(i),
                r,
            )
            &&& b.number_at_place(a.collected() as u64, i as nat) == Some(
                (a.next_number() + i) as u64,
            )
            &&& !b.given((a.next_number() + i) as u64)
            &&& b.notes()[a.owed()[i].note.step as nat].read == Some(
                (at.2, a.emitted().len() + i as nat),
            )
        }),
{
    let t = read_rows(x.0@, x.1, x.2, n);
    let new = written(a, t, n, (x.0.of().at, x.1), at.0, at.1);
    lemma_flight_collected_here(a);
    lemma_notes_collected(a, n as int, new, at.2);
    lemma_row(x.0@, x.1, x.2, n, len, i, at.1);
    lemma_came_in_rows(a, b, t, n, i);
    assert(b.emitted().skip(a.emitted().len() as int)[i] == new[i]);
    assert(a.owed()[i] == a.owed@[i]);
}

/// **What `collect` leaves**: `readouts_holds` still holds, records were collected and nothing else
/// happened, and each new output has one log entry.
pub(crate) proof fn lemma_wrote_down(
    a: Readouts,
    b: Readouts,
    n: nat,
    len: nat,
    x: (HostReadBytes, OutputFact, WordKindData),
    at: (GraphNodeId, CodecEnv, nat),
)
    requires
        wrote_down(a, b, n, len, x, at),
    ensures
        readouts_holds(b),
        collected_more(a, b),
        b.collected() == a.collected() + 1 && b.owed() == a.owed().skip(n as int) && b.next_number()
            == a.next_number() + n,
        b.emitted().skip(a.emitted().len() as int).len() == n,
{
    let t = read_rows(x.0@, x.1, x.2, n);
    let new = written(a, t, n, (x.0.of().at, x.1), at.0, at.1);
    lemma_flight_collected_here(a);
    lemma_came_in_holds(a, b, t, n, new, at.2);
    lemma_came_in_seen(a, b, t, n);
    lemma_notes_collected(a, n as int, new, at.2);
    assert(a.emitted() =~= b.emitted().subrange(0, a.emitted().len() as int));
    assert(b.flights@ == a.flights@.skip(1) && b.owed@ == a.owed@.skip(n as int) && b.collected
        == a.collected + 1 && b.next_number == a.next_number + n) by {
        reveal(came_in);
    }
}

/// Taking in a record that owes nothing changes nothing else.
pub(crate) proof fn lemma_none_came(a: Readouts, b: Readouts)
    requires
        readouts_holds(a),
        a.flights@.len() > 0 && a.flights@[0].output_count == 0,
        b == (Readouts { flights: b.flights, collected: (a.collected + 1) as u64, ..a }),
        b.flights@ == a.flights@.skip(1),
    ensures
        readouts_holds(b),
        collected_more(a, b),
        b.owed() == a.owed().skip(0) && b.ready() == a.ready() && b.emitted().skip(
            a.emitted().len() as int,
        ).len() == 0,
        forall|p: nat| #[trigger] b.number_at_place(a.collected, p) is None,
{
    lemma_flight_collected_here(a);
    reveal(readouts_holds);
    assert(a.owed@.skip(0) =~= a.owed@);
    assert(b.ready() =~= a.ready());
    assert(a.emitted() =~= b.emitted().subrange(0, a.emitted().len() as int));
    assert(numbers_fit(b.ready@, b.places@, b.next_number, b.collected)) by {
        reveal(numbers_fit);
    }
    reveal(pending_right);
    assert(in_turn(b.emitted@, b.collected as nat)) by {
        reveal(in_turn);
    }
    assert forall|p: nat| #[trigger] b.number_at_place(a.collected, p) is None by {
        lemma_no_name(a.pending@, a.collected, p);
    }
}

} // verus!

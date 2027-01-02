//! **Who wrote what a launch finds**: the words in which the scratch rule of a kernel's contract is
//! said, by buffers. What an event finds are the cells that it reads, the index words that its
//! views go by, and the words of the facts that it asks and leaves.
//!
//! The rule itself has two halves. Of a declaration by itself `own_reads` of `coral-plan-devices`
//! asks, by bytes, that each cell read was written by an earlier launch, or shown or asked for from
//! outside, or named. Of a plan `filled_first` of `coral-plan-dataflow` asks that what comes from
//! outside is there. Who makes a contract with the builder asks `cells_written` with what the
//! text says of each buffer.
//!
//! An event stores where its write units lie. A write view's own cells do not count: no byte moves
//! through them.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "the statements speak of a list by the place of each entry"
)]
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What it holds a contract to
/// View `v` has a cell of buffer `b`, or a write unit there.
pub closed spec fn view_shows(v: ViewData, b: u64) -> bool {
    ||| exists|c: int| 0 <= c < v.cells@.len() && (#[trigger] v.cells@[c]).buffer.0 == b
    ||| exists|c: int| 0 <= c < v.write_units@.len() && (#[trigger] v.write_units@[c]).buffer.0 == b
}

/// What `view_shows` says, for a caller that goes over the cells itself.
pub proof fn lemma_view_shows(v: ViewData)
    ensures
        forall|b: u64| #[trigger]
            view_shows(v, b) <==> (exists|c: int|
                0 <= c < v.cells@.len() && (#[trigger] v.cells@[c]).buffer.0 == b) || (exists|
                c: int,
            |
                0 <= c < v.write_units@.len() && (#[trigger] v.write_units@[c]).buffer.0 == b),
{
}

/// A view of `all` has a cell of buffer `b`.
pub closed spec fn shown(all: Seq<ViewData>, b: u64) -> bool {
    exists|i: int| 0 <= i < all.len() && view_shows(#[trigger] all[i], b)
}

/// The view that has it.
pub proof fn lemma_shown(all: Seq<ViewData>, b: u64) -> (i: int)
    requires
        shown(all, b),
    ensures
        0 <= i < all.len() && view_shows(all[i], b),
{
    choose|i: int| 0 <= i < all.len() && view_shows(#[trigger] all[i], b)
}

/// Event `e` waits for event `m`.
pub closed spec fn waited(e: EventData, m: int) -> bool {
    exists|i: int| 0 <= i < e.preds@.len() && #[trigger] e.preds@[i] == m
}

/// The buffers whose words `a` reads.
pub closed spec fn words_of(a: AffineData) -> Seq<u64> {
    a.words@.map_values(|w: (i64, WordData)| w.1.buffer.0)
}

/// Those of all of `all`.
pub closed spec fn words_of_all(all: Seq<AffineData>) -> Seq<u64>
    decreases all.len(),
{
    if all.len() == 0 {
        Seq::empty()
    } else {
        words_of_all(all.drop_last()) + words_of(all.last())
    }
}

/// The buffers that fact `f` speaks of.
pub closed spec fn spoken_of(f: AssertData) -> Seq<u64> {
    match f {
        AssertData::Stores { .. } => Seq::empty(),
        AssertData::AllHold { rank: _, bounds: _, guards, conclusion: last }
        | AssertData::Distinct { rank: _, bounds: _, guards, value: last } => words_of_all(guards@)
            + words_of(last),
        AssertData::Apart { left, right } => words_of_all(left.guards@) + words_of(left.value)
            + words_of_all(right.guards@) + words_of(right.value),
    }
}

/// Nothing stands in buffer `b` before a launch wrote it. Of a buffer that `held` does not know
/// nothing is known, so nothing stands there.
pub closed spec fn is_dry(held: Seq<HeldBefore>, b: u64) -> bool {
    b >= held.len() || held[b as int] is Nothing
}

// ---------------------------------------------------------------- The check
/// Whether view `v` has a cell of buffer `b`.
pub fn shows_one(v: &ViewData, b: u64) -> (r: bool)
    ensures
        r == view_shows(*v, b),
{
    for c in 0..v.cells.len()
        invariant
            forall|x: int| 0 <= x < c ==> (#[trigger] v.cells@[x]).buffer.0 != b,
    {
        if v.cells[c].buffer.0 == b {
            assert(v.cells@[c as int].buffer.0 == b);
            return true;
        }
    }
    for c in 0..v.write_units.len()
        invariant
            forall|x: int| 0 <= x < v.cells@.len() ==> (#[trigger] v.cells@[x]).buffer.0 != b,
            forall|x: int| 0 <= x < c ==> (#[trigger] v.write_units@[x]).buffer.0 != b,
    {
        if v.write_units[c].buffer.0 == b {
            assert(v.write_units@[c as int].buffer.0 == b);
            return true;
        }
    }
    false
}

/// Whether a view of `all` has a cell of buffer `b`.
pub fn shows(all: &Vec<ViewData>, b: u64) -> (r: bool)
    ensures
        r == shown(all@, b),
{
    for i in 0..all.len()
        invariant
            forall|x: int| 0 <= x < i ==> !view_shows(#[trigger] all@[x], b),
    {
        if shows_one(&all[i], b) {
            assert(view_shows(all@[i as int], b));
            return true;
        }
    }
    false
}

/// Whether `e` waits for event `m`.
pub fn waits(e: &EventData, m: usize) -> (r: bool)
    ensures
        r == waited(*e, m as int),
{
    for i in 0..e.preds.len()
        invariant
            forall|x: int| 0 <= x < i ==> #[trigger] e.preds@[x] != m,
    {
        if e.preds[i] == m as u64 {
            assert(e.preds@[i as int] == m);
            return true;
        }
    }
    false
}

/// Adds the buffers whose words `a` reads.
pub fn add_words(a: &AffineData, out: &mut Vec<u64>)
    ensures
        final(out)@ == old(out)@ + words_of(*a),
{
    let ghost had = out@;
    for i in 0..a.words.len()
        invariant
            out@ == had + words_of(*a).take(i as int),
    {
        out.push(a.words[i].1.buffer.0);
        assert(words_of(*a).take(i + 1) =~= words_of(*a).take(i as int).push(
            words_of(*a)[i as int],
        ));
        assert(out@ =~= had + words_of(*a).take(i + 1));
    }
    assert(words_of(*a).take(a.words@.len() as int) =~= words_of(*a));
}

proof fn lemma_add(a: Seq<u64>, b: Seq<u64>, c: Seq<u64>)
    ensures
        a + b + c == a + (b + c),
{
    assert(a + b + c =~= a + (b + c));
}

/// Adds the buffers whose words `all` read.
fn add_all(all: &Vec<AffineData>, out: &mut Vec<u64>)
    ensures
        final(out)@ == old(out)@ + words_of_all(all@),
{
    let ghost had = out@;
    assert(out@ =~= had + words_of_all(all@.take(0)));
    for i in 0..all.len()
        invariant
            out@ == had + words_of_all(all@.take(i as int)),
    {
        let ghost before = words_of_all(all@.take(i as int));
        add_words(&all[i], out);
        proof {
            assert(words_of_all(all@.take(i + 1)) == before + words_of(all@[i as int])) by {
                assert(all@.take(i + 1).drop_last() =~= all@.take(i as int));
            }
            lemma_add(had, before, words_of(all@[i as int]));
        }
    }
    assert(all@.take(all@.len() as int) =~= all@);
}

/// The buffers that fact `f` speaks of; none for a fact that is not over words, which no launch
/// asks or leaves.
pub fn buffers_of(f: &AssertData) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(of) ==> of@ == spoken_of(*f),
        r is None ==> spoken_of(*f).len() == 0,
{
    let mut out: Vec<u64> = Vec::new();
    match f {
        AssertData::Stores { .. } => return None,
        AssertData::AllHold { rank: _, bounds: _, guards, conclusion: last }
        | AssertData::Distinct { rank: _, bounds: _, guards, value: last } => {
            add_all(guards, &mut out);
            add_words(last, &mut out);
        },
        AssertData::Apart { left, right } => {
            add_all(&left.guards, &mut out);
            add_words(&left.value, &mut out);
            add_all(&right.guards, &mut out);
            add_words(&right.value, &mut out);
        },
    }
    assert(out@ =~= spoken_of(*f));
    Some(out)
}

/// What a buffer holds when the first launch starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeldBefore {
    /// What the plan put there; or nothing that anybody asks for, as in what a GPU sends that has
    /// nothing to send.
    Given,
    /// Nothing: a launch writes it before another one reads it.
    Nothing,
    /// It has no byte at the captured sizes, so there is no word to speak of and no launch is given
    /// it.
    Empty,
}

/// Whether nothing stands in buffer `b` before a launch wrote it.
pub fn dry(held: &Vec<HeldBefore>, b: u64) -> (r: bool)
    ensures
        r == is_dry(held@, b),
{
    b >= held.len() as u64 || matches!(held[b as usize], HeldBefore::Nothing)
}

// ---------------------------------------------------------------- What an event finds
/// View `v` goes by a word of buffer `b`: a guard's, or one of the offset of a cell or write unit.
pub closed spec fn goes_by(v: ViewData, b: u64) -> bool {
    ||| words_of_all(v.guards@).contains(b)
    ||| exists|c: int|
        0 <= c < v.cells@.len() && words_of((#[trigger] v.cells@[c]).offset).contains(b)
    ||| exists|c: int|
        0 <= c < v.write_units@.len() && words_of((#[trigger] v.write_units@[c]).offset).contains(b)
}

/// View `v` has a cell in buffer `b`.
pub closed spec fn has_cell(v: ViewData, b: u64) -> bool {
    exists|c: int| 0 <= c < v.cells@.len() && (#[trigger] v.cells@[c]).buffer.0 == b
}

/// Event `e` reads a cell of buffer `b`.
pub closed spec fn reads_cell(e: EventData, b: u64) -> bool {
    exists|i: int| 0 <= i < e.reads@.len() && has_cell(#[trigger] e.reads@[i], b)
}

/// **Event `e` starts with a word of buffer `b`**: a view of it goes by one, or a fact that it asks
/// speaks of one.
pub closed spec fn starts_with(e: EventData, b: u64) -> bool {
    ||| exists|i: int| 0 <= i < e.reads@.len() && goes_by(#[trigger] e.reads@[i], b)
    ||| exists|i: int| 0 <= i < e.writes@.len() && goes_by(#[trigger] e.writes@[i], b)
    ||| exists|i: int| 0 <= i < e.int_pre@.len() && spoken_of(#[trigger] e.int_pre@[i]).contains(b)
}

/// Event `e` leaves a fact that speaks of a word of buffer `b`.
pub closed spec fn leaves_word(e: EventData, b: u64) -> bool {
    exists|i: int| 0 <= i < e.int_post@.len() && spoken_of(#[trigger] e.int_post@[i]).contains(b)
}

/// View `v` has a write unit in buffer `b`.
pub closed spec fn has_unit(v: ViewData, b: u64) -> bool {
    exists|c: int| 0 <= c < v.write_units@.len() && (#[trigger] v.write_units@[c]).buffer.0 == b
}

/// Event `e` stores into buffer `b`.
pub closed spec fn stores_into(e: EventData, b: u64) -> bool {
    exists|i: int| 0 <= i < e.writes@.len() && has_unit(#[trigger] e.writes@[i], b)
}

/// Event `n` waits for each earlier event that writes buffer `b`.
pub closed spec fn waits_for(es: Seq<EventData>, n: int, b: u64) -> bool {
    forall|m: int| 0 <= m < n && shown((#[trigger] es[m]).writes@, b) ==> waited(es[n], m)
}

/// An event before `end` stores into buffer `b`.
pub closed spec fn stored_till(es: Seq<EventData>, end: int, b: u64) -> bool {
    exists|m: int| 0 <= m < end && stores_into(#[trigger] es[m], b)
}

/// **Event `n` finds something in buffer `b`**: it waits for each earlier event that writes it, and
/// a buffer that held nothing before the first launch is stored into by an event before `end`.
pub closed spec fn read_written(
    es: Seq<EventData>,
    n: int,
    held: Seq<HeldBefore>,
    b: u64,
    end: int,
) -> bool {
    waits_for(es, n, b) && (is_dry(held, b) ==> stored_till(es, end, b))
}

/// **The words with which event `n` starts, and those of which it leaves a fact, were written**
/// (`read_written`). Its own store comes too late for what it starts with, and counts for a fact
/// that it leaves.
pub closed spec fn words_written(es: Seq<EventData>, n: int, held: Seq<HeldBefore>) -> bool {
    &&& forall|b: u64| #[trigger] starts_with(es[n], b) ==> read_written(es, n, held, b, n)
    &&& forall|b: u64| #[trigger] leaves_word(es[n], b) ==> read_written(es, n, held, b, n + 1)
}

/// **Each buffer of which event `n` reads a cell was written** (`read_written`), by buffers: a
/// store of its own counts here.
pub closed spec fn cells_written(es: Seq<EventData>, n: int, held: Seq<HeldBefore>) -> bool {
    forall|b: u64| #[trigger] reads_cell(es[n], b) ==> read_written(es, n, held, b, n + 1)
}

// ---------------------------------------------------------------- What comes from outside
/// An input of contract `k` has a cell in buffer `b`.
pub closed spec fn is_input(k: ContractData, b: u64) -> bool {
    exists|i: int| 0 <= i < k.inputs@.len() && has_cell((#[trigger] k.inputs@[i]).view, b)
}

/// Event `e` asks a fact that speaks of a word of buffer `b`.
pub closed spec fn asks_word(e: EventData, b: u64) -> bool {
    exists|i: int| 0 <= i < e.int_pre@.len() && spoken_of(#[trigger] e.int_pre@[i]).contains(b)
}

/// **A fact about a word of buffer `b` comes from outside**: an event asks one, and no event before
/// it leaves one.
pub closed spec fn asked_outside(es: Seq<EventData>, b: u64) -> bool {
    exists|n: int|
        0 <= n < es.len() && #[trigger] asks_word(es[n], b) && forall|m: int|
            0 <= m < n ==> !#[trigger] leaves_word(es[m], b)
}

/// **Who runs contract `k` has to put something into buffer `b`**: an input shows a cell of it, or
/// a fact about a word of it comes from outside.
pub closed spec fn is_named(k: ContractData, b: u64) -> bool {
    is_input(k, b) || asked_outside(k.events@, b)
}

/// Event `e` starts on several devices, and each launch names a communicator.
pub closed spec fn is_collective(e: EventData) -> bool {
    e.launches@.len() > 1 && forall|l: int|
        0 <= l < e.launches@.len() ==> (#[trigger] e.launches@[l]).comm is Some
}

/// Event `e` goes by no word of buffer `b`, and asks and leaves no fact of one.
pub closed spec fn cells_alone(e: EventData, b: u64) -> bool {
    !starts_with(e, b) && !leaves_word(e, b)
}

/// One of the first `n` views of `all` has a write unit in buffer `b`.
pub closed spec fn stores_among(all: Seq<ViewData>, n: int, b: u64) -> bool {
    exists|i: int| 0 <= i < n && has_unit(#[trigger] all[i], b)
}

/// The first `n + 1` views store where the first `n` do, and where view `n` has a write unit.
pub proof fn lemma_stores_among(all: Seq<ViewData>, n: int)
    requires
        0 <= n < all.len(),
    ensures
        forall|b: u64| #[trigger]
            stores_among(all, n + 1, b) <==> stores_among(all, n, b) || exists|c: int|
                0 <= c < all[n].write_units@.len() && (#[trigger] all[n].write_units@[c]).buffer.0
                    == b,
{
    assert forall|b: u64| #[trigger]
        stores_among(all, n + 1, b) <==> stores_among(all, n, b) || has_unit(all[n], b) by {}
}

/// What `has_cell` says, for a caller that goes over the cells itself.
pub proof fn lemma_has_cell(v: ViewData)
    ensures
        forall|b: u64| #[trigger]
            has_cell(v, b) <==> exists|c: int|
                0 <= c < v.cells@.len() && (#[trigger] v.cells@[c]).buffer.0 == b,
{
}

/// An event stores where its views do.
pub proof fn lemma_stores_all(e: EventData)
    ensures
        forall|b: u64| #[trigger]
            stores_among(e.writes@, e.writes@.len() as int, b) <==> stores_into(e, b),
        forall|b: u64| !#[trigger] stores_among(e.writes@, 0, b),
{
}

// ---------------------------------------------------------------- The check
/// What `is_dry` says, for a caller with a list of its own.
pub proof fn lemma_dry(held: Seq<HeldBefore>, b: u64)
    ensures
        is_dry(held, b) <==> b >= held.len() || held[b as int] is Nothing,
{
}

/// **What passes with less filled passes with more.**
pub proof fn lemma_more_held(
    es: Seq<EventData>,
    n: int,
    held: Seq<HeldBefore>,
    more: Seq<HeldBefore>,
)
    requires
        held.len() == more.len(),
        forall|b: int|
            0 <= b < held.len() && !(held[b] is Nothing) ==> !(#[trigger] more[b] is Nothing),
    ensures
        words_written(es, n, held) ==> words_written(es, n, more),
{
    if words_written(es, n, held) {
        assert forall|b: u64, end: int| #[trigger]
            read_written(es, n, held, b, end) implies read_written(es, n, more, b, end) by {
            if is_dry(more, b) {
                assert(is_dry(held, b));
            }
        }
    }
}

/// Whether view `v` has a cell in buffer `b`.
pub fn check_has_cell(v: &ViewData, b: u64) -> (r: bool)
    ensures
        r == has_cell(*v, b),
{
    for c in 0..v.cells.len()
        invariant
            forall|x: int| 0 <= x < c ==> (#[trigger] v.cells@[x]).buffer.0 != b,
    {
        if v.cells[c].buffer.0 == b {
            assert(v.cells@[c as int].buffer.0 == b);
            return true;
        }
    }
    false
}

/// Whether event `e` stores into buffer `b`.
pub fn stores(e: &EventData, b: u64) -> (r: bool)
    ensures
        r == stores_into(*e, b),
{
    for i in 0..e.writes.len()
        invariant
            forall|x: int| 0 <= x < i ==> !has_unit(#[trigger] e.writes@[x], b),
    {
        let v = &e.writes[i];
        for c in 0..v.write_units.len()
            invariant
                i < e.writes@.len() && *v == e.writes@[i as int],
                forall|x: int| 0 <= x < c ==> (#[trigger] v.write_units@[x]).buffer.0 != b,
        {
            if v.write_units[c].buffer.0 == b {
                assert(v.write_units@[c as int].buffer.0 == b);
                assert(has_unit(e.writes@[i as int], b));
                return true;
            }
        }
    }
    false
}

/// What `more` adds to a list.
pub proof fn lemma_more(had: Seq<u64>, more: Seq<u64>)
    ensures
        forall|b: u64| #[trigger] (had + more).contains(b) <==> had.contains(b) || more.contains(b),
{
    assert forall|b: u64| #[trigger]
        (had + more).contains(b) <==> had.contains(b) || more.contains(b) by {
        if had.contains(b) {
            let i = choose|i: int| 0 <= i < had.len() && had[i] == b;
            assert((had + more)[i] == b);
        }
        if more.contains(b) {
            let i = choose|i: int| 0 <= i < more.len() && more[i] == b;
            assert((had + more)[had.len() + i] == b);
        }
    }
}

/// Adds the buffers of the words that the offsets of `cells` read.
fn add_offsets(cells: &Vec<CellData>, out: &mut Vec<u64>)
    ensures
        forall|b: u64| #[trigger]
            final(out)@.contains(b) <==> old(out)@.contains(b) || exists|c: int|
                0 <= c < cells@.len() && words_of((#[trigger] cells@[c]).offset).contains(b),
{
    let ghost had = out@;
    for i in 0..cells.len()
        invariant
            had == old(out)@,
            forall|b: u64| #[trigger]
                out@.contains(b) <==> had.contains(b) || exists|c: int|
                    0 <= c < i && words_of((#[trigger] cells@[c]).offset).contains(b),
    {
        proof {
            lemma_more(out@, words_of(cells@[i as int].offset));
        }
        add_words(&cells[i].offset, out);
    }
}

/// Adds the buffers by whose words `v` goes.
fn add_view(v: &ViewData, out: &mut Vec<u64>)
    ensures
        forall|b: u64| #[trigger]
            final(out)@.contains(b) <==> old(out)@.contains(b) || goes_by(*v, b),
{
    proof {
        lemma_more(out@, words_of_all(v.guards@));
    }
    add_all(&v.guards, out);
    add_offsets(&v.cells, out);
    add_offsets(&v.write_units, out);
}

/// Adds the buffers by whose words the views `all` go.
fn add_views(all: &Vec<ViewData>, out: &mut Vec<u64>)
    ensures
        forall|b: u64| #[trigger]
            final(out)@.contains(b) <==> old(out)@.contains(b) || exists|i: int|
                0 <= i < all@.len() && goes_by(#[trigger] all@[i], b),
{
    let ghost had = out@;
    for i in 0..all.len()
        invariant
            had == old(out)@,
            forall|b: u64| #[trigger]
                out@.contains(b) <==> had.contains(b) || exists|x: int|
                    0 <= x < i && goes_by(#[trigger] all@[x], b),
    {
        add_view(&all[i], out);
    }
}

/// What one more entry adds to a list.
proof fn lemma_one_more(had: Seq<u64>, x: u64)
    ensures
        forall|b: u64| #[trigger] had.push(x).contains(b) <==> had.contains(b) || b == x,
{
    let one = seq![x];
    lemma_more(had, one);
    assert(had.push(x) =~= had + one);
    assert forall|b: u64| #[trigger] one.contains(b) <==> b == x by {
        if b == x {
            assert(one[0] == b);
        }
    }
}

/// Adds the buffers in which the views `all` have a cell.
fn add_cells(all: &Vec<ViewData>, out: &mut Vec<u64>)
    ensures
        forall|b: u64| #[trigger]
            final(out)@.contains(b) <==> old(out)@.contains(b) || exists|i: int|
                0 <= i < all@.len() && has_cell(#[trigger] all@[i], b),
{
    let ghost had = out@;
    for i in 0..all.len()
        invariant
            had == old(out)@,
            forall|b: u64| #[trigger]
                out@.contains(b) <==> had.contains(b) || exists|x: int|
                    0 <= x < i && has_cell(#[trigger] all@[x], b),
    {
        let v = &all[i];
        let ghost before = out@;
        for c in 0..v.cells.len()
            invariant
                i < all@.len() && *v == all@[i as int],
                forall|b: u64| #[trigger]
                    out@.contains(b) <==> before.contains(b) || exists|x: int|
                        0 <= x < c && (#[trigger] v.cells@[x]).buffer.0 == b,
        {
            proof {
                lemma_one_more(out@, v.cells@[c as int].buffer.0);
            }
            out.push(v.cells[c].buffer.0);
        }
    }
}

/// Adds the buffers of which the facts `all` speak.
fn add_facts(all: &Vec<AssertData>, out: &mut Vec<u64>)
    ensures
        forall|b: u64| #[trigger]
            final(out)@.contains(b) <==> old(out)@.contains(b) || exists|i: int|
                0 <= i < all@.len() && spoken_of(#[trigger] all@[i]).contains(b),
{
    let ghost had = out@;
    for i in 0..all.len()
        invariant
            had == old(out)@,
            forall|b: u64| #[trigger]
                out@.contains(b) <==> had.contains(b) || exists|x: int|
                    0 <= x < i && spoken_of(#[trigger] all@[x]).contains(b),
    {
        if let Some(of) = buffers_of(&all[i]) {
            let mut of = of;
            proof {
                lemma_more(out@, of@);
            }
            out.append(&mut of);
        }
    }
}

/// The buffers with whose words event `e` starts; one can stand there more than once.
pub fn started_with(e: &EventData) -> (r: Vec<u64>)
    ensures
        forall|b: u64| #[trigger] r@.contains(b) <==> starts_with(*e, b),
{
    let mut out: Vec<u64> = Vec::new();
    add_views(&e.reads, &mut out);
    add_views(&e.writes, &mut out);
    add_facts(&e.int_pre, &mut out);
    out
}

/// The buffers of whose words event `e` leaves a fact; one can stand there more than once.
pub fn left_words(e: &EventData) -> (r: Vec<u64>)
    ensures
        forall|b: u64| #[trigger] r@.contains(b) <==> leaves_word(*e, b),
{
    let mut out: Vec<u64> = Vec::new();
    add_facts(&e.int_post, &mut out);
    out
}

/// Computes `goes_by`.
pub fn check_goes_by(v: &ViewData, b: u64) -> (r: bool)
    ensures
        r == goes_by(*v, b),
{
    let mut of: Vec<u64> = Vec::new();
    add_view(v, &mut of);
    lists(&of, b)
}

/// The buffers of which event `e` reads a cell; one can stand there more than once.
pub fn read_cells(e: &EventData) -> (r: Vec<u64>)
    ensures
        forall|b: u64| #[trigger] r@.contains(b) <==> reads_cell(*e, b),
{
    let mut out: Vec<u64> = Vec::new();
    add_cells(&e.reads, &mut out);
    out
}

/// The buffers of whose words event `e` asks a fact; one can stand there more than once.
fn asked_words(e: &EventData) -> (r: Vec<u64>)
    ensures
        forall|b: u64| #[trigger] r@.contains(b) <==> asks_word(*e, b),
{
    let mut out: Vec<u64> = Vec::new();
    add_facts(&e.int_pre, &mut out);
    out
}

/// Whether `all` has `b`.
pub fn lists(all: &Vec<u64>, b: u64) -> (r: bool)
    ensures
        r == all@.contains(b),
{
    for i in 0..all.len()
        invariant
            forall|x: int| 0 <= x < i ==> #[trigger] all@[x] != b,
    {
        if all[i] == b {
            assert(all@[i as int] == b);
            return true;
        }
    }
    false
}

/// Computes `is_input`.
pub fn check_is_input(k: &ContractData, b: u64) -> (r: bool)
    ensures
        r == is_input(*k, b),
{
    for i in 0..k.inputs.len()
        invariant
            forall|x: int| 0 <= x < i ==> !has_cell((#[trigger] k.inputs@[x]).view, b),
    {
        if check_has_cell(&k.inputs[i].view, b) {
            assert(has_cell(k.inputs@[i as int].view, b));
            return true;
        }
    }
    false
}

/// Computes `is_named`.
pub fn check_is_named(k: &ContractData, b: u64) -> (r: bool)
    ensures
        r == is_named(*k, b),
{
    if check_is_input(k, b) {
        return true;
    }
    for n in 0..k.events.len()
        invariant
            !is_input(*k, b),
            forall|m: int| 0 <= m < n ==> !#[trigger] asks_word(k.events@[m], b),
            forall|m: int| 0 <= m < n ==> !#[trigger] leaves_word(k.events@[m], b),
    {
        if lists(&asked_words(&k.events[n]), b) {
            assert(asks_word(k.events@[n as int], b));
            return true;
        }
        if lists(&left_words(&k.events[n]), b) {
            assert(leaves_word(k.events@[n as int], b));
            return false;
        }
    }
    false
}

/// Computes `is_collective`.
pub fn check_is_collective(e: &EventData) -> (r: bool)
    ensures
        r == is_collective(*e),
{
    for l in 0..e.launches.len()
        invariant
            forall|x: int| 0 <= x < l ==> (#[trigger] e.launches@[x]).comm is Some,
    {
        if e.launches[l].comm.is_none() {
            assert(!(e.launches@[l as int].comm is Some));
            return false;
        }
    }
    e.launches.len() > 1
}

/// Computes `cells_alone`.
pub fn check_cells_alone(e: &EventData, b: u64) -> (r: bool)
    ensures
        r == cells_alone(*e, b),
{
    !lists(&started_with(e), b) && !lists(&left_words(e), b)
}

/// Computes `stored_till`.
pub fn check_stored_till(es: &Vec<EventData>, end: usize, b: u64) -> (r: bool)
    requires
        end <= es@.len(),
    ensures
        r == stored_till(es@, end as int, b),
{
    for m in 0..end
        invariant
            end <= es@.len(),
            forall|x: int| 0 <= x < m ==> !stores_into(#[trigger] es@[x], b),
    {
        if stores(&es[m], b) {
            assert(stores_into(es@[m as int], b));
            return true;
        }
    }
    false
}

/// The first event before `n` that writes buffer `b` and for which `n` does not wait.
pub fn check_waits_for(es: &Vec<EventData>, n: usize, b: u64) -> (r: Option<usize>)
    requires
        n < es@.len(),
    ensures
        r is None ==> waits_for(es@, n as int, b),
{
    let mut m: usize = 0;
    while m < n
        invariant
            m <= n < es@.len(),
            forall|x: int|
                0 <= x < m && shown((#[trigger] es@[x]).writes@, b) ==> waited(es@[n as int], x),
        decreases n - m,
    {
        if shows(&es[m].writes, b) && !waits(&es[n], m) {
            return Some(m);
        }
        m += 1;
    }
    None
}

/// A buffer in which an event finds something that nobody put there, or for which it does not wait.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NotWritten {
    /// The buffer.
    pub buffer: u64,
    /// The earlier event that writes it and is not waited for. `None`: nothing writes it.
    pub not_waited: Option<usize>,
}

/// Holds buffer `b`, in which event `n` finds something, against the events before it; `own`: its
/// own store counts.
fn read_one(events: &Vec<EventData>, n: usize, held: &Vec<HeldBefore>, b: u64, own: bool) -> (r:
    Result<(), NotWritten>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> read_written(
            events@,
            n as int,
            held@,
            b,
            if own {
                n + 1
            } else {
                n as int
            },
        ),
{
    assert(events@.len() == events.len());
    let not_waited = check_waits_for(events, n, b);
    if not_waited.is_some() {
        return Err(NotWritten { buffer: b, not_waited });
    }
    let end = if own {
        n + 1
    } else {
        n
    };
    if dry(held, b) && !check_stored_till(events, end, b) {
        return Err(NotWritten { buffer: b, not_waited: None });
    }
    Ok(())
}

/// `read_one` of each of `of`.
fn read_each(
    events: &Vec<EventData>,
    n: usize,
    held: &Vec<HeldBefore>,
    of: &Vec<u64>,
    own: bool,
) -> (r: Result<(), NotWritten>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> forall|b: u64| #[trigger]
            of@.contains(b) ==> read_written(
                events@,
                n as int,
                held@,
                b,
                if own {
                    n + 1
                } else {
                    n as int
                },
            ),
{
    for i in 0..of.len()
        invariant
            n < events@.len(),
            forall|x: int|
                0 <= x < i ==> read_written(
                    events@,
                    n as int,
                    held@,
                    #[trigger] of@[x],
                    if own {
                        n + 1
                    } else {
                        n as int
                    },
                ),
    {
        read_one(events, n, held, of[i], own)?;
    }
    Ok(())
}

/// The lists `first` and `later` of an event's words make up what `words_written` asks.
proof fn lemma_words(
    es: Seq<EventData>,
    n: int,
    held: Seq<HeldBefore>,
    first: Seq<u64>,
    later: Seq<u64>,
)
    requires
        forall|b: u64| #[trigger] first.contains(b) <==> starts_with(es[n], b),
        forall|b: u64| #[trigger] later.contains(b) <==> leaves_word(es[n], b),
        forall|b: u64| #[trigger] first.contains(b) ==> read_written(es, n, held, b, n),
        forall|b: u64| #[trigger] later.contains(b) ==> read_written(es, n, held, b, n + 1),
    ensures
        words_written(es, n, held),
{
    assert forall|b: u64| #[trigger] starts_with(es[n], b) implies read_written(
        es,
        n,
        held,
        b,
        n,
    ) by {
        assert(first.contains(b));
    }
    assert forall|b: u64| #[trigger] leaves_word(es[n], b) implies read_written(
        es,
        n,
        held,
        b,
        n + 1,
    ) by {
        assert(later.contains(b));
    }
}

/// The list `of` of the buffers that an event reads makes up what `cells_written` asks.
proof fn lemma_cells(es: Seq<EventData>, n: int, held: Seq<HeldBefore>, of: Seq<u64>)
    requires
        forall|b: u64| #[trigger] of.contains(b) <==> reads_cell(es[n], b),
        forall|b: u64| #[trigger] of.contains(b) ==> read_written(es, n, held, b, n + 1),
    ensures
        cells_written(es, n, held),
{
    assert forall|b: u64| #[trigger] reads_cell(es[n], b) implies read_written(
        es,
        n,
        held,
        b,
        n + 1,
    ) by {
        assert(of.contains(b));
    }
}

/// **Holds the words of event `n` against the events before it** (`words_written`).
pub fn check_words(events: &Vec<EventData>, n: usize, held: &Vec<HeldBefore>) -> (r: Result<
    (),
    NotWritten,
>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> words_written(events@, n as int, held@),
{
    let (first, later) = (started_with(&events[n]), left_words(&events[n]));
    read_each(events, n, held, &first, false)?;
    read_each(events, n, held, &later, true)?;
    proof {
        lemma_words(events@, n as int, held@, first@, later@);
    }
    Ok(())
}

/// **Holds the cells that event `n` reads against the events before it** (`cells_written`).
pub fn check_cells(events: &Vec<EventData>, n: usize, held: &Vec<HeldBefore>) -> (r: Result<
    (),
    NotWritten,
>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> cells_written(events@, n as int, held@),
{
    let of = read_cells(&events[n]);
    read_each(events, n, held, &of, true)?;
    proof {
        lemma_cells(events@, n as int, held@, of@);
    }
    Ok(())
}

} // verus!

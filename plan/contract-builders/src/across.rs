//! What the facts and the scratch of a contract of several launches have to be, one launch against
//! the others.
//!
//! The text says at which launch each fact stands. This refuses a text whose launches do not fit
//! together: a fact that an earlier launch may have made false, a fact left by a launch that has
//! nothing to do with it, scratch that is read before a launch wrote it. A refusal costs a contract
//! and never makes one wrong, so nothing here is a meaning that a reader has to believe.
#![allow(
    clippy::needless_range_loop,
    reason = "the statements speak of a list by the place of each entry"
)]
use crate::buffer::Usage;
use crate::contract::BufferSaid;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linears_eq};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What it holds a contract to
/// View `v` has a cell of buffer `b`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn view_shows(v: ViewData, b: u64) -> bool {
    ||| exists|c: int| 0 <= c < v.cells@.len() && (#[trigger] v.cells@[c]).buffer.0 == b
    ||| exists|c: int| 0 <= c < v.write_units@.len() && (#[trigger] v.write_units@[c]).buffer.0 == b
}

/// A view of `all` has a cell of buffer `b`.
pub closed spec fn shown(all: Seq<ViewData>, b: u64) -> bool {
    exists|i: int| 0 <= i < all.len() && view_shows(#[trigger] all[i], b)
}

/// The view that has it.
pub(crate) proof fn lemma_shown(all: Seq<ViewData>, b: u64) -> (i: int)
    requires
        shown(all, b),
    ensures
        0 <= i < all.len() && view_shows(all[i], b),
{
    choose|i: int| 0 <= i < all.len() && view_shows(#[trigger] all[i], b)
}

/// A launch of `e` is given buffer `b`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn given_to(e: EventData, b: u64) -> bool {
    exists|i: int, a: int|
        0 <= i < e.launches@.len() && 0 <= a < e.launches@[i].args@.len() && points_to(
            #[trigger] e.launches@[i].args@[a],
            b,
        )
}

/// The argument is a pointer to buffer `b`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn points_to(a: ArgData, b: u64) -> bool {
    a matches ArgData::Ptr { buffer, offset: _ } && buffer.0 == b
}

/// Event `e` waits for event `m`.
pub closed spec fn waited(e: EventData, m: int) -> bool {
    exists|i: int| 0 <= i < e.preds@.len() && #[trigger] e.preds@[i] == m
}

/// The buffers whose words `a` reads.
spec fn words_of(a: AffineData) -> Seq<u64> {
    a.words@.map_values(|w: (i64, WordData)| w.1.buffer.0)
}

/// Those of all of `all`.
spec fn words_of_all(all: Seq<AffineData>) -> Seq<u64>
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

/// `all` has a fact that says what `f` says.
pub closed spec fn has_fact(all: Seq<AssertData>, f: AssertData) -> bool {
    exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).den() == f.den()
}

/// Event `e` writes one of the buffers `of`.
pub closed spec fn writes_any(e: EventData, of: Seq<u64>) -> bool {
    exists|i: int| 0 <= i < of.len() && shown(e.writes@, #[trigger] of[i])
}

/// Nothing stands in buffer `b` before a launch wrote it.
pub closed spec fn is_dry(held: Seq<HeldBefore>, b: u64) -> bool {
    b < held.len() && held[b as int] is Nothing
}

/// One of `of` has no byte.
spec fn has_empty(held: Seq<HeldBefore>, of: Seq<u64>) -> bool {
    exists|i: int|
        0 <= i < of.len() && (#[trigger] of[i]) < held.len() && held[of[i] as int] is Empty
}

/// One of the facts `all` speaks of buffer `b` and of one that event `e` is given.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub(crate) open spec fn tied_by(all: Seq<AssertData>, e: EventData, b: u64) -> bool {
    exists|i: int|
        0 <= i < all.len() && spoken_of(#[trigger] all[i]).contains(b) && exists|k: int|
            0 <= k < spoken_of(all[i]).len() && given_to(e, #[trigger] spoken_of(all[i])[k])
}

/// **What event `n` reads is written before**: it waits for each earlier event that writes a buffer
/// that it reads, and scratch is written by itself or by one of these.
pub closed spec fn reads_written(es: Seq<EventData>, n: int, held: Seq<HeldBefore>) -> bool {
    forall|i: int, c: int|
        0 <= i < es[n].reads@.len() && 0 <= c < es[n].reads@[i].cells@.len() ==> read_written(
            es,
            n,
            held,
            (#[trigger] es[n].reads@[i].cells@[c]).buffer.0,
        )
}

/// The same of one buffer.
spec fn read_written(es: Seq<EventData>, n: int, held: Seq<HeldBefore>, b: u64) -> bool {
    &&& forall|m: int| 0 <= m < n && shown((#[trigger] es[m]).writes@, b) ==> waited(es[n], m)
    &&& is_dry(held, b) ==> shown(es[n].writes@, b) || exists|m: int|
        0 <= m < n && shown((#[trigger] es[m]).writes@, b)
}

/// **The fact `f` holds where event `n` asks for it**: `n` waits for each earlier event that writes
/// a buffer of `f`, the last of these leaves `f`, and without one `f` speaks of no scratch.
pub closed spec fn asked_fits(
    es: Seq<EventData>,
    n: int,
    f: AssertData,
    held: Seq<HeldBefore>,
) -> bool {
    let of = spoken_of(f);
    &&& forall|m: int| 0 <= m < n && writes_any(#[trigger] es[m], of) ==> waited(es[n], m)
    &&& forall|m: int|
        0 <= m < n && writes_any(#[trigger] es[m], of) && (forall|k: int|
            m < k < n ==> !writes_any(#[trigger] es[k], of)) ==> has_fact(es[m].int_post@, f)
    &&& (forall|m: int| 0 <= m < n ==> !writes_any(#[trigger] es[m], of)) ==> forall|i: int|
        0 <= i < of.len() ==> !is_dry(held, #[trigger] of[i])
}

/// **The fact `f` is event `n`'s to leave**: `n` writes a buffer of it, is given each or asks for a
/// fact that ties it to one that it is given, and waits for each earlier event that writes one. The
/// next event that writes one asks for `f`; not so of a fact that is said for the whole `step`
/// (`once!`): whoever writes over it leaves it as it was. A fact about a buffer without a byte says
/// nothing.
pub closed spec fn left_fits(
    es: Seq<EventData>,
    n: int,
    f: AssertData,
    held: Seq<HeldBefore>,
    step: bool,
) -> bool {
    let of = spoken_of(f);
    has_empty(held, of) || {
        &&& writes_any(es[n], of)
        &&& forall|i: int|
            0 <= i < of.len() ==> given_to(es[n], #[trigger] of[i]) || tied_by(
                es[n].int_pre@,
                es[n],
                of[i],
            )
        &&& forall|m: int| 0 <= m < n && writes_any(#[trigger] es[m], of) ==> waited(es[n], m)
        &&& step || forall|m: int|
            n < m < es.len() && writes_any(#[trigger] es[m], of) ==> asked_before(es, n, m, f)
    }
}

/// Event `e` reads or writes buffer `b`.
pub closed spec fn touched(e: EventData, b: u64) -> bool {
    shown(e.reads@, b) || shown(e.writes@, b)
}

/// Event `e` reads or writes each of `of`, or asks for a fact that names it beside a buffer that
/// `e` reads or writes.
pub closed spec fn named_or_tied(e: EventData, of: Seq<u64>) -> bool {
    forall|i: int|
        0 <= i < of.len() ==> touched(e, #[trigger] of[i]) || exists|k: int|
            0 <= k < e.int_pre@.len() && ties(e, #[trigger] e.int_pre@[k], of[i])
}

/// The fact `f` names `b` beside a buffer that `e` reads or writes.
spec fn ties(e: EventData, f: AssertData, b: u64) -> bool {
    spoken_of(f).contains(b) && exists|x: int|
        0 <= x < spoken_of(f).len() && touched(e, #[trigger] spoken_of(f)[x])
}

/// The first event behind `n`, up to `m`, that writes a buffer of `f` asks for `f`.
spec fn asked_before(es: Seq<EventData>, n: int, m: int, f: AssertData) -> bool {
    exists|k: int|
        n < k <= m && writes_any(#[trigger] es[k], spoken_of(f)) && has_fact(es[k].int_pre@, f)
}

/// **The launches fit together**: `held` says of each buffer what it holds before the first, and
/// `step` names the facts that are said for the whole step, each by its event and its place there.
pub closed spec fn launches_fit(
    es: Seq<EventData>,
    held: Seq<HeldBefore>,
    step: Seq<(usize, usize)>,
) -> bool {
    forall|n: int| 0 <= n < es.len() ==> #[trigger] event_fits_in(es, n, held, step)
}

/// Fact `i` that event `n` leaves is one of `step`.
spec fn for_step(step: Seq<(usize, usize)>, n: int, i: int) -> bool {
    exists|x: int| 0 <= x < step.len() && (#[trigger] step[x]).0 == n && step[x].1 == i
}

/// Event `n` fits to the others.
spec fn event_fits_in(
    es: Seq<EventData>,
    n: int,
    held: Seq<HeldBefore>,
    step: Seq<(usize, usize)>,
) -> bool {
    &&& reads_written(es, n, held)
    &&& forall|i: int|
        0 <= i < es[n].int_pre@.len() ==> asked_fits(es, n, #[trigger] es[n].int_pre@[i], held)
    &&& forall|i: int|
        0 <= i < es[n].int_post@.len() ==> left_fits(
            es,
            n,
            #[trigger] es[n].int_post@[i],
            held,
            for_step(step, n, i),
        )
}

// ---------------------------------------------------------------- The check
/// Whether view `v` has a cell of buffer `b`.
pub(crate) fn shows_one(v: &ViewData, b: u64) -> (r: bool)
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
pub(crate) fn shows(all: &Vec<ViewData>, b: u64) -> (r: bool)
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

/// Whether a launch of `e` is given buffer `b`.
pub(crate) fn gives(e: &EventData, b: u64) -> (r: bool)
    ensures
        r == given_to(*e, b),
{
    for i in 0..e.launches.len()
        invariant
            forall|x: int, a: int|
                0 <= x < i && 0 <= a < e.launches@[x].args@.len() ==> !points_to(
                    #[trigger] e.launches@[x].args@[a],
                    b,
                ),
    {
        let l = &e.launches[i];
        for a in 0..l.args.len()
            invariant
                i < e.launches@.len() && *l == e.launches@[i as int],
                forall|x: int, a: int|
                    0 <= x < i && 0 <= a < e.launches@[x].args@.len() ==> !points_to(
                        #[trigger] e.launches@[x].args@[a],
                        b,
                    ),
                forall|x: int| 0 <= x < a ==> !points_to(#[trigger] l.args@[x], b),
        {
            if let ArgData::Ptr { buffer, offset: _ } = &l.args[a] {
                if buffer.0 == b {
                    assert(points_to(e.launches@[i as int].args@[a as int], b));
                    return true;
                }
            }
        }
    }
    false
}

/// Whether `e` waits for event `m`.
fn waits(e: &EventData, m: usize) -> (r: bool)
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
fn add_words(a: &AffineData, out: &mut Vec<u64>)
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
pub(crate) fn buffers_of(f: &AssertData) -> (r: Option<Vec<u64>>)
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

/// Whether both families are written alike.
fn family_eq(a: &FamilyData, b: &FamilyData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.rank == b.rank && linears_eq(&a.bounds, &b.bounds) && affines_eq(&a.guards, &b.guards)
        && affine_eq(&a.value, &b.value)
}

/// Whether both facts are written alike.
fn fact_eq(a: &AssertData, b: &AssertData) -> (same: bool)
    ensures
        same ==> a.den() == b.den(),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => match b {
            AssertData::AllHold { rank: r, bounds: bs, guards: gs, conclusion: c } => {
                let same = *rank == *r && linears_eq(bounds, bs) && affines_eq(guards, gs)
                    && affine_eq(conclusion, c);
                assert(same ==> a.den() == b.den());
                same
            },
            _ => false,
        },
        AssertData::Distinct { rank, bounds, guards, value } => match b {
            AssertData::Distinct { rank: r, bounds: bs, guards: gs, value: v } => {
                let same = *rank == *r && linears_eq(bounds, bs) && affines_eq(guards, gs)
                    && affine_eq(value, v);
                assert(same ==> a.den() == b.den());
                same
            },
            _ => false,
        },
        AssertData::Apart { left, right } => match b {
            AssertData::Apart { left: l, right: r } => {
                let same = family_eq(left, l) && family_eq(right, r);
                assert(same ==> a.den() == b.den());
                same
            },
            _ => false,
        },
        AssertData::Stores { .. } => false,
    }
}

/// Whether `all` has the fact `f`.
pub(crate) fn lists(all: &Vec<AssertData>, f: &AssertData) -> (r: bool)
    ensures
        r ==> has_fact(all@, *f),
{
    for i in 0..all.len() {
        if fact_eq(&all[i], f) {
            assert(all@[i as int].den() == f.den());
            return true;
        }
    }
    false
}

/// Whether `e` writes one of `of`.
pub(crate) fn writes_one(e: &EventData, of: &Vec<u64>) -> (r: bool)
    ensures
        r == writes_any(*e, of@),
{
    for i in 0..of.len()
        invariant
            forall|x: int| 0 <= x < i ==> !shown(e.writes@, #[trigger] of@[x]),
    {
        if shows(&e.writes, of[i]) {
            assert(shown(e.writes@, of@[i as int]));
            return true;
        }
    }
    false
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
fn dry(held: &Vec<HeldBefore>, b: u64) -> (r: bool)
    ensures
        r == is_dry(held@, b),
{
    b < held.len() as u64 && matches!(held[b as usize], HeldBefore::Nothing)
}

/// Whether one of `of` has no byte: a fact about it speaks of no word.
fn no_words(held: &Vec<HeldBefore>, of: &Vec<u64>) -> (r: bool)
    ensures
        r ==> has_empty(held@, of@),
{
    for i in 0..of.len() {
        if of[i] < held.len() as u64 && matches!(held[of[i] as usize], HeldBefore::Empty) {
            assert(of@[i as int] < held@.len() && held@[of@[i as int] as int] is Empty);
            return true;
        }
    }
    false
}

/// Whether event `n` waits for each event before it that writes one of `of`.
fn waits_for_writers(events: &Vec<EventData>, n: usize, of: &Vec<u64>) -> (r: bool)
    requires
        n < events@.len(),
    ensures
        r ==> forall|x: int|
            0 <= x < n && writes_any(#[trigger] events@[x], of@) ==> waited(events@[n as int], x),
{
    let e = &events[n];
    for m in 0..n
        invariant
            n < events@.len(),
            e == events@[n as int],
            forall|x: int| 0 <= x < m && writes_any(#[trigger] events@[x], of@) ==> waited(*e, x),
    {
        if writes_one(&events[m], of) && !waits(e, m) {
            return false;
        }
    }
    true
}

/// Whether every other event that writes one of `of` stands before `n`, and `n` waits for it.
pub(crate) fn waits_for_writers_but(events: &Vec<EventData>, n: usize, of: &Vec<u64>) -> (r: bool)
    requires
        n < events@.len(),
    ensures
        r ==> forall|x: int|
            0 <= x < events@.len() && x != n && writes_any(#[trigger] events@[x], of@) ==> x < n
                && waited(events@[n as int], x),
{
    waits_for_writers(events, n, of) && next_writer(events, n, of).is_none()
}

/// The last event before `n` that writes one of `of`.
fn last_writer(events: &Vec<EventData>, n: usize, of: &Vec<u64>) -> (r: Option<usize>)
    requires
        n < events@.len(),
    ensures
        r is None ==> forall|x: int| 0 <= x < n ==> !writes_any(#[trigger] events@[x], of@),
        r matches Some(m) ==> m < n && writes_any(events@[m as int], of@) && forall|x: int|
            m < x < n ==> !writes_any(#[trigger] events@[x], of@),
{
    let mut m = n;
    while m > 0
        invariant
            m <= n < events@.len(),
            forall|x: int| m <= x < n ==> !writes_any(#[trigger] events@[x], of@),
        decreases m,
    {
        m -= 1;
        if writes_one(&events[m], of) {
            return Some(m);
        }
    }
    None
}

/// Whether nothing stands in one of `of` before a launch wrote it.
fn one_dry(held: &Vec<HeldBefore>, of: &Vec<u64>) -> (r: bool)
    ensures
        !r ==> forall|x: int| 0 <= x < of@.len() ==> !is_dry(held@, #[trigger] of@[x]),
{
    for i in 0..of.len()
        invariant
            forall|x: int| 0 <= x < i ==> !is_dry(held@, #[trigger] of@[x]),
    {
        if dry(held, of[i]) {
            return true;
        }
    }
    false
}

/// Holds the fact `f`, asked at event `n`, against the events before it: each that writes a buffer
/// of it is waited for, and the last of them leaves `f`. Without one, `f` speaks of no scratch.
fn asked(events: &Vec<EventData>, n: usize, f: &AssertData, held: &Vec<HeldBefore>) -> (r: Result<
    (),
    &'static str,
>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> asked_fits(events@, n as int, *f, held@),
{
    let Some(of) = buffers_of(f) else {
        return Err("a launch asks for a fact that is not over words");
    };
    if !waits_for_writers(events, n, &of) {
        return Err(
            "a launch writes a buffer of a fact, and the launch that asks for the fact does not wait for it",
        );
    }
    let Some(m) = last_writer(events, n, &of) else {
        if one_dry(held, &of) {
            return Err("a launch asks for a fact about scratch that no launch before it wrote");
        }
        return Ok(());
    };
    if !lists(&events[m].int_post, f) {
        return Err(
            "a launch writes a buffer of a fact that a later one asks for, and does not leave the fact",
        );
    }
    proof {
        assert(writes_any(events@[m as int], of@));
        assert forall|x: int|
            0 <= x < n && writes_any(#[trigger] events@[x], of@) && (forall|k: int|
                x < k < n ==> !writes_any(#[trigger] events@[k], of@)) implies has_fact(
            events@[x].int_post@,
            *f,
        ) by {
            assert(x == m);
        }
    }
    Ok(())
}

/// A fact that names `b` and a buffer that `e` is given ties the two.
proof fn lemma_tied(all: Seq<AssertData>, e: EventData, b: u64, i: int, of: Seq<u64>)
    requires
        0 <= i < all.len(),
        of == spoken_of(all[i]),
        of.contains(b),
        exists|x: int| 0 <= x < of.len() && given_to(e, #[trigger] of[x]),
    ensures
        tied_by(all, e, b),
{
    let x = choose|x: int| 0 <= x < of.len() && given_to(e, #[trigger] of[x]);
    assert(given_to(e, spoken_of(all[i])[x]));
}

/// Whether one of the facts `all` names buffer `b` beside one that `e` is given.
pub(crate) fn tied(all: &Vec<AssertData>, e: &EventData, b: u64) -> (r: bool)
    ensures
        r ==> tied_by(all@, *e, b),
{
    for i in 0..all.len() {
        if let Some(of) = buffers_of(&all[i]) {
            let (mut names, mut given) = (false, false);
            for k in 0..of.len()
                invariant
                    names ==> of@.contains(b),
                    given ==> exists|x: int| 0 <= x < of@.len() && given_to(*e, #[trigger] of@[x]),
            {
                if of[k] == b {
                    assert(of@[k as int] == b);
                    names = true;
                }
                if gives(e, of[k]) {
                    assert(given_to(*e, of@[k as int]));
                    given = true;
                }
            }
            if names && given {
                proof {
                    lemma_tied(all@, *e, b, i as int, of@);
                }
                return true;
            }
        }
    }
    false
}

/// Whether the fact `f` names `b` beside a buffer that `e` reads or writes.
fn is_tie(e: &EventData, f: &AssertData, b: u64) -> (r: bool)
    ensures
        r ==> ties(*e, *f, b),
{
    let Some(of) = buffers_of(f) else {
        return false;
    };
    let (mut names, mut touches) = (false, false);
    for k in 0..of.len()
        invariant
            of@ == spoken_of(*f),
            names ==> of@.contains(b),
            touches ==> exists|x: int| 0 <= x < of@.len() && touched(*e, #[trigger] of@[x]),
    {
        if of[k] == b {
            assert(of@[k as int] == b);
            names = true;
        }
        if shows(&e.reads, of[k]) || shows(&e.writes, of[k]) {
            assert(touched(*e, of@[k as int]));
            touches = true;
        }
    }
    names && touches
}

/// Whether `e` reads or writes each of `of`, or asks for a fact that ties it to one that it does.
pub(crate) fn given_or_shown(e: &EventData, of: &Vec<u64>) -> (r: bool)
    ensures
        r ==> named_or_tied(*e, of@),
{
    for i in 0..of.len()
        invariant
            forall|x: int|
                0 <= x < i ==> touched(*e, #[trigger] of@[x]) || exists|k: int|
                    0 <= k < e.int_pre@.len() && ties(*e, #[trigger] e.int_pre@[k], of@[x]),
    {
        let mut found = shows(&e.reads, of[i]) || shows(&e.writes, of[i]);
        for k in 0..e.int_pre.len()
            invariant
                i < of@.len(),
                found ==> touched(*e, of@[i as int]) || exists|k: int|
                    0 <= k < e.int_pre@.len() && ties(*e, #[trigger] e.int_pre@[k], of@[i as int]),
        {
            if !found && is_tie(e, &e.int_pre[k], of[i]) {
                assert(ties(*e, e.int_pre@[k as int], of@[i as int]));
                found = true;
            }
        }
        if !found {
            return false;
        }
    }
    true
}

/// The first event behind `n` that writes one of `of`.
fn next_writer(events: &Vec<EventData>, n: usize, of: &Vec<u64>) -> (r: Option<usize>)
    requires
        n < events@.len(),
    ensures
        r is None ==> forall|x: int|
            n < x < events@.len() ==> !writes_any(#[trigger] events@[x], of@),
        r matches Some(m) ==> n < m < events@.len() && writes_any(events@[m as int], of@) && forall|
            x: int,
        |
            n < x < m ==> !writes_any(#[trigger] events@[x], of@),
{
    proof {
        assert(events@.len() == events.len());
    }
    let all = events.len();
    let mut m = n + 1;
    while m < all
        invariant
            n < m <= all && all == events@.len(),
            forall|x: int| n < x < m ==> !writes_any(#[trigger] events@[x], of@),
        decreases events@.len() - m,
    {
        if writes_one(&events[m], of) {
            return Some(m);
        }
        m += 1;
    }
    None
}

/// An event from `m` on and before `n` writes buffer `b`.
pub closed spec fn written_between(es: Seq<EventData>, m: int, n: int, b: u64) -> bool {
    exists|k: int| m <= k < n && 0 <= k < es.len() && shown((#[trigger] es[k]).writes@, b)
}

/// The event that writes it.
pub(crate) proof fn lemma_written(es: Seq<EventData>, m: int, n: int, b: u64) -> (k: int)
    requires
        written_between(es, m, n, b),
    ensures
        m <= k < n && 0 <= k < es.len() && shown(es[k].writes@, b),
{
    choose|k: int| m <= k < n && 0 <= k < es.len() && shown((#[trigger] es[k]).writes@, b)
}

/// Whether an event from `m` on and before `n` writes buffer `b`: what `m` asks for of `b` speaks
/// then of other words than `n` reads.
pub(crate) fn check_written_between(events: &Vec<EventData>, m: usize, n: usize, b: u64) -> (r:
    bool)
    ensures
        r == written_between(events@, m as int, n as int, b),
{
    let mut k = m;
    while k < n && k < events.len()
        invariant
            m <= k,
            forall|x: int|
                m <= x < k && x < events@.len() ==> !shown((#[trigger] events@[x]).writes@, b),
        decreases n - k,
    {
        if shows(&events[k].writes, b) {
            assert(shown(events@[k as int].writes@, b));
            return true;
        }
        k += 1;
    }
    false
}

/// Whether `e` is given each of `of`, or asks for a fact that ties it to a buffer that it is given.
fn given_or_tied(e: &EventData, of: &Vec<u64>) -> (r: bool)
    ensures
        r ==> forall|x: int|
            0 <= x < of@.len() ==> given_to(*e, #[trigger] of@[x]) || tied_by(
                e.int_pre@,
                *e,
                of@[x],
            ),
{
    for i in 0..of.len()
        invariant
            forall|x: int|
                0 <= x < i ==> given_to(*e, #[trigger] of@[x]) || tied_by(e.int_pre@, *e, of@[x]),
    {
        if !gives(e, of[i]) && !tied(&e.int_pre, e, of[i]) {
            return false;
        }
    }
    true
}

/// Holds the fact `f`, left by event `n`, against the others: `n` writes a buffer of it, is given
/// each or asks for a fact that ties it to one it is given, and waits for each earlier one that
/// writes one. A later event writes none, unless it asks for `f` or `f` is said for the whole
/// `step`.
fn left(
    events: &Vec<EventData>,
    n: usize,
    f: &AssertData,
    held: &Vec<HeldBefore>,
    step: bool,
) -> (r: Result<(), &'static str>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> left_fits(events@, n as int, *f, held@, step),
{
    let Some(of) = buffers_of(f) else {
        return Err("a launch leaves a fact that is not over words");
    };
    if no_words(held, &of) {
        return Ok(());
    }
    let e = &events[n];
    if !writes_one(e, &of) {
        return Err("a launch leaves a fact, and writes no buffer of it");
    }
    if !given_or_tied(e, &of) {
        return Err(
            "a launch leaves a fact about a buffer that it is not given, and asks for no fact that ties it to one that it is given",
        );
    }
    if !waits_for_writers(events, n, &of) {
        return Err(
            "a launch writes a buffer of a fact, and the launch that leaves the fact does not wait for it",
        );
    }
    if step {
        return Ok(());
    }
    let Some(m) = next_writer(events, n, &of) else {
        return Ok(());
    };
    if !lists(&events[m].int_pre, f) {
        return Err("a launch writes a buffer of a fact that an earlier one leaves");
    }
    proof {
        assert forall|x: int|
            n < x < events@.len() && writes_any(#[trigger] events@[x], of@) implies asked_before(
            events@,
            n as int,
            x,
            *f,
        ) by {
            assert(m <= x);
            assert(writes_any(events@[m as int], spoken_of(*f)));
        }
    }
    Ok(())
}

/// Holds buffer `b`, which event `n` reads, against the events before it.
fn read_one(events: &Vec<EventData>, n: usize, held: &Vec<HeldBefore>, b: u64) -> (r: Result<
    (),
    &'static str,
>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> read_written(events@, n as int, held@, b),
{
    let mut found = false;
    for m in 0..n
        invariant
            n < events@.len(),
            forall|x: int|
                0 <= x < m && shown((#[trigger] events@[x]).writes@, b) ==> waited(
                    events@[n as int],
                    x,
                ),
            found ==> exists|x: int| 0 <= x < m && shown((#[trigger] events@[x]).writes@, b),
    {
        if shows(&events[m].writes, b) {
            if !waits(&events[n], m) {
                return Err(
                    "a launch reads a buffer that an earlier one writes, and does not wait for it",
                );
            }
            assert(shown(events@[m as int].writes@, b));
            found = true;
        }
    }
    if !found && dry(held, b) && !shows(&events[n].writes, b) {
        return Err("a launch reads scratch that neither it nor a launch before it writes");
    }
    Ok(())
}

/// Holds each buffer that the view `v`, which event `n` reads, has a cell of against the events
/// before it.
fn cells_after_written(
    events: &Vec<EventData>,
    n: usize,
    held: &Vec<HeldBefore>,
    v: &ViewData,
) -> (r: Result<(), &'static str>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> forall|c: int|
            0 <= c < v.cells@.len() ==> read_written(
                events@,
                n as int,
                held@,
                (#[trigger] v.cells@[c]).buffer.0,
            ),
{
    for c in 0..v.cells.len()
        invariant
            n < events@.len(),
            forall|x: int|
                0 <= x < c ==> read_written(
                    events@,
                    n as int,
                    held@,
                    (#[trigger] v.cells@[x]).buffer.0,
                ),
    {
        read_one(events, n, held, v.cells[c].buffer.0)?;
    }
    Ok(())
}

/// Holds what event `n` reads against the events before it: `n` waits for each that writes a buffer
/// of it, and of scratch that `n` does not write itself there is one.
fn read_after_written(events: &Vec<EventData>, n: usize, held: &Vec<HeldBefore>) -> (r: Result<
    (),
    &'static str,
>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> reads_written(events@, n as int, held@),
{
    let e = &events[n];
    for i in 0..e.reads.len()
        invariant
            n < events@.len(),
            e == events@[n as int],
            forall|x: int, c: int|
                0 <= x < i && 0 <= c < e.reads@[x].cells@.len() ==> read_written(
                    events@,
                    n as int,
                    held@,
                    (#[trigger] e.reads@[x].cells@[c]).buffer.0,
                ),
    {
        cells_after_written(events, n, held, &e.reads[i])?;
    }
    Ok(())
}

/// Computes `for_step`.
fn is_for_step(step: &Vec<(usize, usize)>, n: usize, i: usize) -> (r: bool)
    ensures
        r == for_step(step@, n as int, i as int),
{
    for x in 0..step.len()
        invariant
            forall|y: int| 0 <= y < x ==> !((#[trigger] step@[y]).0 == n && step@[y].1 == i),
    {
        if step[x].0 == n && step[x].1 == i {
            assert(step@[x as int].0 == n && step@[x as int].1 == i);
            return true;
        }
    }
    false
}

/// Holds each fact that event `n` asks for against the events before it.
fn all_asked(events: &Vec<EventData>, n: usize, held: &Vec<HeldBefore>) -> (r: Result<
    (),
    &'static str,
>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> forall|x: int|
            0 <= x < events@[n as int].int_pre@.len() ==> asked_fits(
                events@,
                n as int,
                #[trigger] events@[n as int].int_pre@[x],
                held@,
            ),
{
    let of = &events[n].int_pre;
    for i in 0..of.len()
        invariant
            n < events@.len(),
            of == events@[n as int].int_pre,
            forall|x: int| 0 <= x < i ==> asked_fits(events@, n as int, #[trigger] of@[x], held@),
    {
        asked(events, n, &of[i], held)?;
    }
    Ok(())
}

/// Holds each fact that event `n` leaves against the others.
fn all_left(
    events: &Vec<EventData>,
    n: usize,
    held: &Vec<HeldBefore>,
    step: &Vec<(usize, usize)>,
) -> (r: Result<(), &'static str>)
    requires
        n < events@.len(),
    ensures
        r is Ok ==> forall|x: int|
            0 <= x < events@[n as int].int_post@.len() ==> left_fits(
                events@,
                n as int,
                #[trigger] events@[n as int].int_post@[x],
                held@,
                for_step(step@, n as int, x),
            ),
{
    let of = &events[n].int_post;
    for i in 0..of.len()
        invariant
            n < events@.len(),
            of == events@[n as int].int_post,
            forall|x: int|
                0 <= x < i ==> left_fits(
                    events@,
                    n as int,
                    #[trigger] of@[x],
                    held@,
                    for_step(step@, n as int, x),
                ),
    {
        left(events, n, &of[i], held, is_for_step(step, n, i))?;
    }
    Ok(())
}

/// Refuses events that do not fit together. `held` says of each buffer what it holds before the
/// first launch, and `step` which facts are said for the whole step.
pub fn check_across(
    events: &Vec<EventData>,
    held: &Vec<HeldBefore>,
    step: &Vec<(usize, usize)>,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> launches_fit(events@, held@, step@),
{
    for n in 0..events.len()
        invariant
            forall|x: int| 0 <= x < n ==> #[trigger] event_fits_in(events@, x, held@, step@),
    {
        read_after_written(events, n, held)?;
        all_asked(events, n, held)?;
        all_left(events, n, held, step)?;
        assert(event_fits_in(events@, n as int, held@, step@));
    }
    Ok(())
}

/// What buffer `b` of GPU `q`, said as the `p`th, holds before the first launch.
spec fn holds_before(b: BufferSaid, p: int, q: int, idle: Seq<(u64, u64)>) -> HeldBefore {
    if b.bytes == Some(0u64) {
        HeldBefore::Empty
    } else if b.buffer.usage is Scratch && !(exists|i: int|
        0 <= i < idle.len() && (#[trigger] idle[i]).0 == p && idle[i].1 == q) {
        HeldBefore::Nothing
    } else {
        HeldBefore::Given
    }
}

/// What each buffer holds before the first launch: `of` GPUs have each one of `buffers`, side by
/// side, and `idle` names those that hold nobody's value, by buffer and GPU. Scratch holds nothing,
/// a buffer of no byte is empty, and any other holds what the plan put there.
pub closed spec fn held_by(buffers: Seq<BufferSaid>, of: int, idle: Seq<(u64, u64)>) -> Seq<
    HeldBefore,
>
    decreases buffers.len(),
{
    if buffers.len() == 0 {
        Seq::empty()
    } else {
        held_by(buffers.drop_last(), of, idle) + Seq::new(
            of as nat,
            |q: int| holds_before(buffers.last(), buffers.len() - 1, q, idle),
        )
    }
}

/// Computes `holds_before`.
fn one_before(b: &BufferSaid, p: usize, q: u64, idle: &Vec<(u64, u64)>) -> (r: HeldBefore)
    ensures
        r == holds_before(*b, p as int, q as int, idle@),
{
    let mut nobodys = false;
    for i in 0..idle.len()
        invariant
            nobodys == exists|x: int| 0 <= x < i && (#[trigger] idle@[x]).0 == p && idle@[x].1 == q,
    {
        if idle[i].0 == p as u64 && idle[i].1 == q {
            assert(idle@[i as int].0 == p && idle@[i as int].1 == q);
            nobodys = true;
        }
    }
    if matches!(b.bytes, Some(0)) {
        HeldBefore::Empty
    } else if matches!(b.buffer.usage, Usage::Scratch) && !nobodys {
        HeldBefore::Nothing
    } else {
        HeldBefore::Given
    }
}

/// Adds what buffer `b`, said as the `p`th, holds at each of `of` GPUs.
fn add_before(b: &BufferSaid, p: usize, of: u64, idle: &Vec<(u64, u64)>, all: &mut Vec<HeldBefore>)
    ensures
        final(all)@ == old(all)@ + Seq::new(
            of as nat,
            |q: int| holds_before(*b, p as int, q, idle@),
        ),
{
    let ghost had = all@;
    let ghost of_p = Seq::new(of as nat, |q: int| holds_before(*b, p as int, q, idle@));
    for q in 0..of
        invariant
            of_p == Seq::new(of as nat, |q: int| holds_before(*b, p as int, q, idle@)),
            all@ =~= had + of_p.take(q as int),
    {
        all.push(one_before(b, p, q, idle));
        assert(of_p.take(q + 1) =~= of_p.take(q as int).push(of_p[q as int]));
    }
    assert(of_p.take(of as int) =~= of_p);
}

/// What the first `p + 1` buffers hold is what the first `p` hold, and buffer `p` behind them.
proof fn lemma_next_held(buffers: Seq<BufferSaid>, p: int, of: int, idle: Seq<(u64, u64)>)
    requires
        0 <= p < buffers.len(),
    ensures
        held_by(buffers.take(p + 1), of, idle) == held_by(buffers.take(p), of, idle) + Seq::new(
            of as nat,
            |q: int| holds_before(buffers[p], p, q, idle),
        ),
{
    let next = buffers.take(p + 1);
    assert(next.drop_last() =~= buffers.take(p));
    assert(held_by(next, of, idle) =~= held_by(buffers.take(p), of, idle) + Seq::new(
        of as nat,
        |q: int| holds_before(buffers[p], p, q, idle),
    ));
}

/// Computes `held_by`.
pub(crate) fn held_before(buffers: &Vec<BufferSaid>, of: u64, idle: &Vec<(u64, u64)>) -> (r: Vec<
    HeldBefore,
>)
    ensures
        r@ == held_by(buffers@, of as int, idle@),
{
    let mut all: Vec<HeldBefore> = Vec::new();
    assert(all@ =~= held_by(buffers@.take(0), of as int, idle@));
    for p in 0..buffers.len()
        invariant
            all@ == held_by(buffers@.take(p as int), of as int, idle@),
    {
        add_before(&buffers[p], p, of, idle, &mut all);
        proof {
            lemma_next_held(buffers@, p as int, of as int, idle@);
        }
    }
    assert(buffers@.take(buffers@.len() as int) =~= buffers@);
    all
}

} // verus!

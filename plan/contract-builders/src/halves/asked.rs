//! **No condition of a contract is lost where it is cut in two** ([`all_asked`]). `text` has the
//! facts of each event of the whole contract, `first` are its events that run once a step, and
//! `rest` the others.
//!
//! Between the two halves other launches run, so what the first ones made is no longer certain
//! where the rest begins: the rest has to ask for it. What was left there is measured by the text,
//! not by the half that a cut proposes: a cut that keeps a fact to itself would else hide that
//! nobody asks for it.
use super::EventFacts;
use crate::across::*;
use coral_plan_ir::data::*;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What it holds the halves to
/// Event `e` has to do with buffer `b`: a launch of it is given `b`, or it reads or writes `b`.
spec fn has_buffer(e: EventData, b: u64) -> bool {
    given_to(e, b) || shown(e.reads@, b) || shown(e.writes@, b)
}

/// One of `es` has to do with buffer `b`.
spec fn some_has(es: Seq<EventData>, b: u64) -> bool {
    exists|k: int| 0 <= k < es.len() && has_buffer(#[trigger] es[k], b)
}

/// No event from `m` on and before `n` writes one of `of`.
spec fn untouched(es: Seq<EventData>, m: int, n: int, of: Seq<u64>) -> bool {
    forall|k: int| m <= k < n ==> !writes_any(#[trigger] es[k], of)
}

/// **`rest` asks `f` of what stands there when it begins**: at an event before which none of it
/// writes a buffer of `f`.
pub closed spec fn asked_at_start(rest: Seq<EventData>, f: AssertData) -> bool {
    exists|k: int|
        0 <= k < rest.len() && has_fact((#[trigger] rest[k]).int_pre@, f) && untouched(
            rest,
            0,
            k,
            spoken_of(f),
        )
}

/// `f` speaks of buffers, and none of `es` has to do with one of them.
spec fn none_of_theirs(es: Seq<EventData>, f: AssertData) -> bool {
    &&& spoken_of(f).len() > 0
    &&& forall|x: int| 0 <= x < spoken_of(f).len() ==> !some_has(es, #[trigger] spoken_of(f)[x])
}

/// The fact `f`, which the text asks at the event `i` that runs once: the same event asks it,
/// unless none of the first events has to do with a buffer of it; and where none of them writes
/// one, the rest asks it too.
spec fn once_asked(first: Seq<EventData>, rest: Seq<EventData>, i: int, f: AssertData) -> bool {
    &&& has_fact(first[i].int_pre@, f) || none_of_theirs(first, f)
    &&& untouched(first, 0, first.len() as int, spoken_of(f)) ==> asked_at_start(rest, f)
}

/// Fact `i` that the text leaves at event `m` speaks of buffer `b` and still holds behind the first
/// events: none of them after `m` writes a buffer of it.
spec fn left_there(text: Seq<EventFacts>, first: Seq<EventData>, m: int, i: int, b: u64) -> bool {
    let of = spoken_of(text[m].int_post@[i]);
    of.contains(b) && untouched(first, m + 1, first.len() as int, of)
}

/// One of `of` is written by a first event, and no event of `rest` has to do with it.
spec fn has_own(first: Seq<EventData>, rest: Seq<EventData>, of: Seq<u64>) -> bool {
    exists|x: int|
        0 <= x < of.len() && written_between(first, 0, first.len() as int, #[trigger] of[x])
            && !some_has(rest, of[x])
}

/// **`f` is between the first events alone**: the text has one of them ask it, and it speaks of a
/// buffer that one of them writes and that no later event has to do with.
spec fn theirs_alone(
    text: Seq<EventFacts>,
    first: Seq<EventData>,
    rest: Seq<EventData>,
    f: AssertData,
) -> bool {
    &&& exists|i: int| 0 <= i < first.len() && has_fact((#[trigger] text[i]).int_pre@, f)
    &&& has_own(first, rest, spoken_of(f))
}

/// Of the facts that the text leaves at event `m` about buffer `b`, the rest asks each that is not
/// between the first events alone.
spec fn left_told(
    text: Seq<EventFacts>,
    first: Seq<EventData>,
    rest: Seq<EventData>,
    m: int,
    b: u64,
) -> bool {
    forall|i: int|
        0 <= i < text[m].int_post@.len() && #[trigger] left_there(text, first, m, i, b)
            ==> asked_at_start(rest, text[m].int_post@[i]) || theirs_alone(
            text,
            first,
            rest,
            text[m].int_post@[i],
        )
}

/// The rest asks a fact that the text leaves at event `m` about buffer `b`.
spec fn one_told(
    text: Seq<EventFacts>,
    first: Seq<EventData>,
    rest: Seq<EventData>,
    m: int,
    b: u64,
) -> bool {
    exists|i: int|
        0 <= i < text[m].int_post@.len() && #[trigger] left_there(text, first, m, i, b)
            && asked_at_start(rest, text[m].int_post@[i])
}

/// The buffer `b`, which one of the first events writes: the rest asks a fact that is left of it,
/// and each that is not between the first events alone.
spec fn made_told(
    text: Seq<EventFacts>,
    first: Seq<EventData>,
    rest: Seq<EventData>,
    b: u64,
) -> bool {
    &&& exists|m: int| 0 <= m < first.len() && #[trigger] one_told(text, first, rest, m, b)
    &&& forall|m: int| 0 <= m < first.len() ==> #[trigger] left_told(text, first, rest, m, b)
}

/// **No condition is lost.**
/// - What the text asks at an event that runs once, that event asks, unless it is about buffers
///   that none of the first events has to do with; and the rest asks it too, unless one of the
///   first events writes a buffer of it.
/// - What the text asks at a later event, that event asks.
/// - Of each buffer that a first event writes and a later one has to do with, the rest asks a fact
///   that the text leaves; and each other one that is left of it too, unless it is between the
///   first events alone: one of them asks it, and it speaks of a buffer that no later event is
///   given, so none could ask it of its own.
pub closed spec fn all_asked(
    text: Seq<EventFacts>,
    first: Seq<EventData>,
    rest: Seq<EventData>,
) -> bool {
    let n = first.len() as int;
    &&& text.len() == n + rest.len()
    &&& forall|i: int, x: int|
        0 <= i < n && 0 <= x < text[i].int_pre@.len() ==> once_asked(
            first,
            rest,
            i,
            #[trigger] text[i].int_pre@[x],
        )
    &&& forall|j: int, x: int|
        n <= j < text.len() && 0 <= x < text[j].int_pre@.len() ==> has_fact(
            rest[j - n].int_pre@,
            #[trigger] text[j].int_pre@[x],
        )
    &&& forall|b: u64|
        written_between(first, 0, n, b) && #[trigger] some_has(rest, b) ==> made_told(
            text,
            first,
            rest,
            b,
        )
}

// ---------------------------------------------------------------- The check
/// Computes `some_has`.
fn one_has(events: &Vec<EventData>, b: u64) -> (r: bool)
    ensures
        r == some_has(events@, b),
{
    for k in 0..events.len()
        invariant
            forall|x: int| 0 <= x < k ==> !has_buffer(#[trigger] events@[x], b),
    {
        let e = &events[k];
        if gives(e, b) || shows(&e.reads, b) || shows(&e.writes, b) {
            assert(has_buffer(events@[k as int], b));
            return true;
        }
    }
    false
}

/// Whether no event from `m` on and before `n` writes one of `of`.
fn stays(events: &Vec<EventData>, m: usize, n: usize, of: &Vec<u64>) -> (r: bool)
    requires
        n <= events@.len(),
    ensures
        r == untouched(events@, m as int, n as int, of@),
{
    let mut k = m;
    while k < n
        invariant
            m <= k,
            n <= events@.len(),
            untouched(events@, m as int, k as int, of@),
        decreases n - k,
    {
        if writes_one(&events[k], of) {
            assert(writes_any(events@[k as int], of@));
            return false;
        }
        k += 1;
    }
    true
}

/// Whether `rest` asks `f`, which speaks of `of`, before one of its events writes a buffer of it.
fn asks_at_start(rest: &Vec<EventData>, f: &AssertData, of: &Vec<u64>) -> (r: bool)
    requires
        of@ == spoken_of(*f),
    ensures
        r ==> asked_at_start(rest@, *f),
{
    for k in 0..rest.len()
        invariant
            of@ == spoken_of(*f),
            untouched(rest@, 0, k as int, of@),
    {
        if lists(&rest[k].int_pre, f) {
            assert(has_fact(rest@[k as int].int_pre@, *f));
            return true;
        }
        if writes_one(&rest[k], of) {
            return false;
        }
    }
    false
}

/// Whether none of `first` has to do with one of the buffers `of` of the fact `f`, and there is
/// one.
fn not_theirs(first: &Vec<EventData>, Ghost(f): Ghost<AssertData>, of: &Vec<u64>) -> (r: bool)
    requires
        of@ == spoken_of(f),
    ensures
        r ==> none_of_theirs(first@, f),
{
    for x in 0..of.len()
        invariant
            forall|y: int| 0 <= y < x ==> !some_has(first@, #[trigger] of@[y]),
    {
        if one_has(first, of[x]) {
            return false;
        }
    }
    of.len() > 0
}

/// Whether the halves ask what the text asks, `all`, at the event `i`, which runs once.
fn once_ok(all: &Vec<AssertData>, first: &Vec<EventData>, rest: &Vec<EventData>, i: usize) -> (r:
    bool)
    requires
        i < first@.len(),
    ensures
        r ==> forall|x: int|
            0 <= x < all@.len() ==> once_asked(first@, rest@, i as int, #[trigger] all@[x]),
{
    for x in 0..all.len()
        invariant
            i < first@.len(),
            forall|y: int| 0 <= y < x ==> once_asked(first@, rest@, i as int, #[trigger] all@[y]),
    {
        let f = &all[x];
        let Some(of) = buffers_of(f) else {
            return false;
        };
        let here = lists(&first[i].int_pre, f) || not_theirs(first, Ghost(*f), &of);
        let behind = !stays(first, 0, first.len(), &of) || asks_at_start(rest, f, &of);
        if !here || !behind {
            return false;
        }
    }
    true
}

/// Whether each fact of `all` is one of `of`.
fn lists_all(of: &Vec<AssertData>, all: &Vec<AssertData>) -> (r: bool)
    ensures
        r ==> forall|x: int| 0 <= x < all@.len() ==> has_fact(of@, #[trigger] all@[x]),
{
    for x in 0..all.len()
        invariant
            forall|y: int| 0 <= y < x ==> has_fact(of@, #[trigger] all@[y]),
    {
        if !lists(of, &all[x]) {
            return false;
        }
    }
    true
}

/// Whether `of` has `b`.
fn names(of: &Vec<u64>, b: u64) -> (r: bool)
    ensures
        r == of@.contains(b),
{
    for x in 0..of.len()
        invariant
            forall|y: int| 0 <= y < x ==> of@[y] != b,
    {
        if of[x] == b {
            assert(of@[x as int] == b);
            return true;
        }
    }
    false
}

/// Whether a first event writes one of `of` and no event of `rest` has to do with it.
fn own(first: &Vec<EventData>, rest: &Vec<EventData>, of: &Vec<u64>) -> (r: bool)
    ensures
        r ==> has_own(first@, rest@, of@),
{
    for x in 0..of.len() {
        if check_written_between(first, 0, first.len(), of[x]) && !one_has(rest, of[x]) {
            assert(written_between(first@, 0, first@.len() as int, of@[x as int]));
            return true;
        }
    }
    false
}

/// Whether the text asks `f` at one of its first `n` events.
fn first_asks(text: &Vec<EventFacts>, n: usize, f: &AssertData) -> (r: bool)
    requires
        n <= text@.len(),
    ensures
        r ==> exists|i: int| 0 <= i < n && has_fact((#[trigger] text@[i]).int_pre@, *f),
{
    for i in 0..n
        invariant
            n <= text@.len(),
    {
        if lists(&text[i].int_pre, f) {
            assert(has_fact(text@[i as int].int_pre@, *f));
            return true;
        }
    }
    false
}

/// Whether the rest asks a fact that the text leaves at event `m` about buffer `b`. None: it does
/// not ask one that is not between the first events alone.
fn check_left(
    text: &Vec<EventFacts>,
    first: &Vec<EventData>,
    rest: &Vec<EventData>,
    m: usize,
    b: u64,
) -> (r: Option<bool>)
    requires
        m < first@.len() <= text@.len(),
    ensures
        r == Some(true) ==> one_told(text@, first@, rest@, m as int, b),
        r is Some ==> left_told(text@, first@, rest@, m as int, b),
{
    let all = &text[m].int_post;
    let mut found = false;
    for x in 0..all.len()
        invariant
            m < first@.len() <= text@.len(),
            all == text@[m as int].int_post,
            found ==> one_told(text@, first@, rest@, m as int, b),
            forall|i: int|
                0 <= i < x && #[trigger] left_there(text@, first@, m as int, i, b)
                    ==> asked_at_start(rest@, all@[i]) || theirs_alone(
                    text@,
                    first@,
                    rest@,
                    all@[i],
                ),
    {
        let f = &all[x];
        let Some(of) = buffers_of(f) else {
            return None;
        };
        assert(first.len() == first@.len());
        if names(&of, b) && stays(first, m + 1, first.len(), &of) {
            assert(left_there(text@, first@, m as int, x as int, b));
            if asks_at_start(rest, f, &of) {
                found = true;
            } else if !first_asks(text, first.len(), f) || !own(first, rest, &of) {
                return None;
            }
        }
    }
    Some(found)
}

/// Whether the rest asks what is left of buffer `b`, which a first event writes.
fn made_ok(text: &Vec<EventFacts>, first: &Vec<EventData>, rest: &Vec<EventData>, b: u64) -> (r:
    bool)
    requires
        first@.len() <= text@.len(),
    ensures
        r ==> made_told(text@, first@, rest@, b),
{
    let mut found = false;
    for m in 0..first.len()
        invariant
            first@.len() <= text@.len(),
            found ==> exists|k: int|
                0 <= k < first@.len() && #[trigger] one_told(text@, first@, rest@, k, b),
            forall|k: int| 0 <= k < m ==> #[trigger] left_told(text@, first@, rest@, k, b),
    {
        match check_left(text, first, rest, m, b) {
            None => return false,
            Some(one) => found = found || one,
        }
    }
    found
}

/// Whether the rest asks what is left of each buffer that one of `cells` lies in, if an event of it
/// has to do with that buffer.
fn cells_ok(
    text: &Vec<EventFacts>,
    first: &Vec<EventData>,
    rest: &Vec<EventData>,
    cells: &Vec<CellData>,
) -> (r: bool)
    requires
        first@.len() <= text@.len(),
    ensures
        r ==> forall|c: int|
            0 <= c < cells@.len() && some_has(rest@, (#[trigger] cells@[c]).buffer.0) ==> made_told(
                text@,
                first@,
                rest@,
                cells@[c].buffer.0,
            ),
{
    for c in 0..cells.len()
        invariant
            first@.len() <= text@.len(),
            forall|d: int|
                0 <= d < c && some_has(rest@, (#[trigger] cells@[d]).buffer.0) ==> made_told(
                    text@,
                    first@,
                    rest@,
                    cells@[d].buffer.0,
                ),
    {
        let b = cells[c].buffer.0;
        if one_has(rest, b) && !made_ok(text, first, rest, b) {
            return false;
        }
    }
    true
}

/// The same of each buffer that the event `m` of the first ones writes.
fn writes_ok(text: &Vec<EventFacts>, first: &Vec<EventData>, rest: &Vec<EventData>, m: usize) -> (r:
    bool)
    requires
        m < first@.len() <= text@.len(),
    ensures
        r ==> forall|b: u64|
            shown(first@[m as int].writes@, b) && #[trigger] some_has(rest@, b) ==> made_told(
                text@,
                first@,
                rest@,
                b,
            ),
{
    let all = &first[m].writes;
    for v in 0..all.len()
        invariant
            first@.len() <= text@.len(),
            forall|w: int, b: u64|
                0 <= w < v && #[trigger] view_shows(all@[w], b) && some_has(rest@, b) ==> made_told(
                    text@,
                    first@,
                    rest@,
                    b,
                ),
    {
        if !cells_ok(text, first, rest, &all[v].cells) || !cells_ok(
            text,
            first,
            rest,
            &all[v].write_units,
        ) {
            return false;
        }
        proof {
            lemma_view_shows(all@[v as int]);
        }
    }
    proof {
        assert forall|b: u64| shown(all@, b) && #[trigger] some_has(rest@, b) implies made_told(
            text@,
            first@,
            rest@,
            b,
        ) by {
            let w = lemma_shown(all@, b);
        }
    }
    true
}

/// Whether each event of `rest` asks what the text asks at it, behind its first `n` events.
fn later_ok(text: &Vec<EventFacts>, n: usize, rest: &Vec<EventData>) -> (r: bool)
    requires
        text@.len() == n + rest@.len(),
    ensures
        r ==> forall|k: int, x: int|
            n <= k < text@.len() && 0 <= x < text@[k].int_pre@.len() ==> has_fact(
                rest@[k - n].int_pre@,
                #[trigger] text@[k].int_pre@[x],
            ),
{
    for j in 0..rest.len()
        invariant
            text@.len() == n + rest@.len(),
            forall|k: int, x: int|
                n <= k < n + j && 0 <= x < text@[k].int_pre@.len() ==> has_fact(
                    rest@[k - n].int_pre@,
                    #[trigger] text@[k].int_pre@[x],
                ),
    {
        assert(text.len() == text@.len());
        if !lists_all(&rest[j].int_pre, &text[n + j].int_pre) {
            return false;
        }
    }
    true
}

/// Whether both halves ask all that the text asks (`all_asked`).
pub fn asked_ok(text: &Vec<EventFacts>, first: &Vec<EventData>, rest: &Vec<EventData>) -> (r: bool)
    ensures
        r ==> all_asked(text@, first@, rest@),
{
    let n = first.len();
    if n > text.len() || text.len() - n != rest.len() {
        return false;
    }
    for i in 0..n
        invariant
            n == first@.len(),
            text@.len() == n + rest@.len(),
            forall|k: int, x: int|
                0 <= k < i && 0 <= x < text@[k].int_pre@.len() ==> once_asked(
                    first@,
                    rest@,
                    k,
                    #[trigger] text@[k].int_pre@[x],
                ),
            forall|k: int, b: u64|
                0 <= k < i && #[trigger] shown(first@[k].writes@, b) && some_has(rest@, b)
                    ==> made_told(text@, first@, rest@, b),
    {
        if !once_ok(&text[i].int_pre, first, rest, i) || !writes_ok(text, first, rest, i) {
            return false;
        }
    }
    if !later_ok(text, n, rest) {
        return false;
    }
    proof {
        assert forall|b: u64|
            written_between(first@, 0, n as int, b) && #[trigger] some_has(
                rest@,
                b,
            ) implies made_told(text@, first@, rest@, b) by {
            let k = lemma_written(first@, 0, n as int, b);
        }
    }
    true
}

} // verus!

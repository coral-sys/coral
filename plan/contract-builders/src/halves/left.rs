//! **What the halves of a contract leave** ([`left_ok`]): a contract whose first launches run once
//! a step is cut into those and the rest, and no half leaves a fact of its own making.
use crate::across::{buffers_of, given_or_shown, lists, waits_for_writers_but, writes_one};
#[cfg(verus_keep_ghost)]
use crate::across::{has_fact, named_or_tied, spoken_of, waited, writes_any};
use super::EventFacts;
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Event `n` of `es` stands behind every other one that writes a buffer of the fact `f`, and waits
/// for it.
pub closed spec fn behind_writers(es: Seq<EventData>, n: int, f: AssertData) -> bool {
    forall|k: int|
        0 <= k < es.len() && k != n && writes_any(#[trigger] es[k], spoken_of(f)) ==> k < n
            && waited(es[n], k)
}

/// **The fact `f`, which event `n` leaves, it asked for, and it still holds**: neither it nor any
/// launch beside or behind it writes a buffer of `f`.
pub closed spec fn still_holds(es: Seq<EventData>, n: int, f: AssertData) -> bool {
    has_fact(es[n].int_pre@, f) && !writes_any(es[n], spoken_of(f)) && behind_writers(es, n, f)
}

/// **A first launch leaves the fact `f` with the text's word for it.** It no longer asks what the
/// text asks of buffers that it is not given, so `f` is of those alone that it reads or writes, or
/// that a fact which it still asks ties to one of these.
pub closed spec fn left_first(whole: EventFacts, half: EventData, f: AssertData) -> bool {
    has_fact(whole.int_post@, f) && named_or_tied(half, spoken_of(f))
}

/// **Event `j` of `rest` says the fact `f` again, which `end` left for the whole step**: `j` writes
/// a buffer of `f`, and waits for every other event that writes one. A text that says `once!` of a
/// fact says by that word that whoever writes over it leaves it as it was.
pub closed spec fn said_again(end: EventData, rest: Seq<EventData>, j: int, f: AssertData) -> bool {
    has_fact(end.int_post@, f) && writes_any(rest[j], spoken_of(f)) && behind_writers(rest, j, f)
}

/// **No half of `text` leaves a fact of its own making**: `first` are its first events, which run
/// once a step, and `rest` those behind them.
///
/// Whatever an event leaves, the text left there. A first launch may leave besides what it asked
/// for and what still holds (`still_holds`): so the last one hands on what those before it left.
/// And in the rest the last launch that writes over what the first ones left says it again
/// (`said_again`).
pub closed spec fn leaves_as_said(
    text: Seq<EventFacts>,
    first: Seq<EventData>,
    rest: Seq<EventData>,
) -> bool {
    &&& 0 < first.len() && text.len() == first.len() + rest.len()
    &&& forall|i: int, x: int|
        0 <= i < first.len() && 0 <= x < first[i].int_post@.len() ==> {
            let f = #[trigger] first[i].int_post@[x];
            left_first(text[i], first[i], f) || still_holds(first, i, f)
        }
    &&& forall|j: int, x: int|
        0 <= j < rest.len() && 0 <= x < rest[j].int_post@.len() ==> {
            let f = #[trigger] rest[j].int_post@[x];
            has_fact(text[first.len() + j].int_post@, f) || said_again(first.last(), rest, j, f)
        }
}

/// Whether event `n` asks for the fact `f` of the buffers `of`, and it still holds behind it.
fn is_held(es: &Vec<EventData>, n: usize, f: &AssertData, of: &Vec<u64>) -> (r: bool)
    requires
        n < es@.len() && of@ == spoken_of(*f),
    ensures
        r ==> still_holds(es@, n as int, *f),
{
    lists(&es[n].int_pre, f) && !writes_one(&es[n], of) && waits_for_writers_but(es, n, of)
}

/// Whether event `j` of `rest` says `f` again, which `end` left.
fn is_said_again(
    end: &EventData,
    rest: &Vec<EventData>,
    j: usize,
    f: &AssertData,
    of: &Vec<u64>,
) -> (r: bool)
    requires
        j < rest@.len() && of@ == spoken_of(*f),
    ensures
        r ==> said_again(*end, rest@, j as int, *f),
{
    lists(&end.int_post, f) && writes_one(&rest[j], of) && waits_for_writers_but(rest, j, of)
}

/// Holds what event `i` of `first` leaves against the text.
fn first_leaves(text: &Vec<EventFacts>, first: &Vec<EventData>, i: usize) -> (r: bool)
    requires
        i < first@.len() <= text@.len(),
    ensures
        r ==> forall|x: int|
            0 <= x < first@[i as int].int_post@.len() ==> {
                let f = #[trigger] first@[i as int].int_post@[x];
                left_first(text@[i as int], first@[i as int], f) || still_holds(first@, i as int, f)
            },
{
    let e = &first[i];
    for x in 0..e.int_post.len()
        invariant
            i < first@.len() <= text@.len() && e == first@[i as int],
            forall|y: int|
                0 <= y < x ==> {
                    let f = #[trigger] e.int_post@[y];
                    left_first(text@[i as int], *e, f) || still_holds(first@, i as int, f)
                },
    {
        let f = &e.int_post[x];
        let Some(of) = buffers_of(f) else {
            return false;
        };
        if !(lists(&text[i].int_post, f) && given_or_shown(e, &of)) && !is_held(first, i, f, &of) {
            return false;
        }
    }
    true
}

/// Holds what event `j` of `rest` leaves against the text and against what `end` left.
fn rest_leaves(whole: &EventFacts, end: &EventData, rest: &Vec<EventData>, j: usize) -> (r: bool)
    requires
        j < rest@.len(),
    ensures
        r ==> forall|x: int|
            0 <= x < rest@[j as int].int_post@.len() ==> {
                let f = #[trigger] rest@[j as int].int_post@[x];
                has_fact(whole.int_post@, f) || said_again(*end, rest@, j as int, f)
            },
{
    let e = &rest[j];
    for x in 0..e.int_post.len()
        invariant
            j < rest@.len() && e == rest@[j as int],
            forall|y: int|
                0 <= y < x ==> {
                    let f = #[trigger] e.int_post@[y];
                    has_fact(whole.int_post@, f) || said_again(*end, rest@, j as int, f)
                },
    {
        let f = &e.int_post[x];
        let Some(of) = buffers_of(f) else {
            return false;
        };
        if !lists(&whole.int_post, f) && !is_said_again(end, rest, j, f, &of) {
            return false;
        }
    }
    true
}

/// **Whether the halves `first` and `rest` of `text` leave no fact of their own making**
/// (`leaves_as_said`).
pub fn left_ok(text: &Vec<EventFacts>, first: &Vec<EventData>, rest: &Vec<EventData>) -> (r: bool)
    ensures
        r ==> leaves_as_said(text@, first@, rest@),
{
    let (n, all, behind) = (first.len(), text.len(), rest.len());
    if n == 0 || n > all || all - n != behind {
        return false;
    }
    for i in 0..n
        invariant
            n == first@.len() <= text@.len(),
            forall|a: int, x: int|
                0 <= a < i && 0 <= x < first@[a].int_post@.len() ==> {
                    let f = #[trigger] first@[a].int_post@[x];
                    left_first(text@[a], first@[a], f) || still_holds(first@, a, f)
                },
    {
        if !first_leaves(text, first, i) {
            return false;
        }
    }
    for j in 0..behind
        invariant
            all == n + behind && all == text@.len() && behind == rest@.len(),
            0 < n == first@.len() && text@.len() == n + rest@.len(),
            forall|b: int, x: int|
                0 <= b < j && 0 <= x < rest@[b].int_post@.len() ==> {
                    let f = #[trigger] rest@[b].int_post@[x];
                    has_fact(text@[n + b].int_post@, f) || said_again(first@.last(), rest@, b, f)
                },
    {
        if !rest_leaves(&text[n + j], &first[n - 1], rest, j) {
            return false;
        }
    }
    true
}

} // verus!
#[cfg(test)]
#[path = "left_tests.rs"]
mod tests;

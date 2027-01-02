//! **What each buffer is for in a half of a contract** ([`roles_of`]). A buffer that a first launch
//! writes holds something from one unit to the next: it is scratch no more, or a plan could lay
//! another value over it between the two. And a first launch writes nothing else than scratch of
//! its contract, so no value of the graph.
#[cfg(verus_keep_ghost)]
use crate::across::{lemma_shown, lemma_view_shows, shown, view_shows};
use crate::across::{shows, shows_one};
use coral_plan_ir::data::*;
use coral_plan_schema::binary::BinaryUse;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

/// Some event of `es` writes the buffer `b`.
pub closed spec fn writes_it(es: Seq<EventData>, b: u64) -> bool {
    exists|i: int| 0 <= i < es.len() && shown((#[trigger] es[i]).writes@, b)
}

/// A port or an output of the contract has a cell in the buffer `b`.
pub closed spec fn has_value(c: ContractData, b: u64) -> bool {
    ||| exists|i: int| 0 <= i < c.inputs@.len() && view_shows((#[trigger] c.inputs@[i]).view, b)
    ||| exists|i: int| 0 <= i < c.outputs@.len() && view_shows((#[trigger] c.outputs@[i]).view, b)
}

/// What a buffer is for in a half that a first launch writes: in the first one it is written. The
/// rest reads it, or writes it over as well.
pub closed spec fn shared_use(rest: Seq<EventData>, alone: bool, b: u64) -> BinaryUse {
    if alone {
        BinaryUse::Write
    } else if writes_it(rest, b) {
        BinaryUse::Both
    } else {
        BinaryUse::Read
    }
}

/// `after` is what the buffer number `b` is for in the half, of which the text says `before`.
pub closed spec fn role_right(
    first: ContractData,
    rest: ContractData,
    alone: bool,
    b: u64,
    before: BinaryUse,
    after: BinaryUse,
) -> bool {
    if writes_it(first.events@, b) {
        before == BinaryUse::Scratch && after == shared_use(rest.events@, alone, b) && !has_value(
            rest,
            b,
        )
    } else {
        after == before
    }
}

/// **`own` is what the buffers of a half are for**, of which the text says `text` (`role_right`):
/// one that a first launch writes was scratch and is so no more, and no value of the graph lies in
/// it; every other is what it was. And a first launch writes none that the text does not name. The
/// rest has all ports and outputs of the text (`same::halved`).
pub closed spec fn roles_right(
    first: ContractData,
    rest: ContractData,
    text: Seq<BinaryUse>,
    alone: bool,
    own: Seq<BinaryUse>,
) -> bool {
    &&& own.len() == text.len()
    &&& forall|b: int|
        0 <= b < own.len() ==> role_right(first, rest, alone, b as u64, text[b], #[trigger] own[b])
    &&& forall|b: u64| #[trigger] writes_it(first.events@, b) ==> b < text.len()
}

/// `writes_it`.
fn check_writes(es: &Vec<EventData>, b: u64) -> (r: bool)
    ensures
        r == writes_it(es@, b),
{
    let mut i: usize = 0;
    while i < es.len()
        invariant
            i <= es@.len() && forall|x: int| 0 <= x < i ==> !shown((#[trigger] es@[x]).writes@, b),
        decreases es@.len() - i,
    {
        if shows(&es[i].writes, b) {
            return true;
        }
        i += 1;
    }
    false
}

/// `has_value`.
fn check_has_value(c: &ContractData, b: u64) -> (r: bool)
    ensures
        r == has_value(*c, b),
{
    let mut i: usize = 0;
    while i < c.inputs.len()
        invariant
            i <= c.inputs@.len(),
            forall|x: int| 0 <= x < i ==> !view_shows((#[trigger] c.inputs@[x]).view, b),
        decreases c.inputs@.len() - i,
    {
        if shows_one(&c.inputs[i].view, b) {
            assert(view_shows(c.inputs@[i as int].view, b));
            return true;
        }
        i += 1;
    }
    let mut o: usize = 0;
    while o < c.outputs.len()
        invariant
            o <= c.outputs@.len(),
            forall|x: int|
                0 <= x < c.inputs@.len() ==> !view_shows((#[trigger] c.inputs@[x]).view, b),
            forall|x: int| 0 <= x < o ==> !view_shows((#[trigger] c.outputs@[x]).view, b),
        decreases c.outputs@.len() - o,
    {
        if shows_one(&c.outputs[o].view, b) {
            assert(view_shows(c.outputs@[o as int].view, b));
            return true;
        }
        o += 1;
    }
    false
}

/// Whether each cell is of one of the first `n` buffers.
fn check_below(cells: &Vec<CellData>, n: usize) -> (r: bool)
    ensures
        r ==> forall|c: int| 0 <= c < cells@.len() ==> (#[trigger] cells@[c]).buffer.0 < n,
{
    let mut c: usize = 0;
    while c < cells.len()
        invariant
            c <= cells@.len(),
            forall|x: int| 0 <= x < c ==> (#[trigger] cells@[x]).buffer.0 < n,
        decreases cells@.len() - c,
    {
        if cells[c].buffer.0 >= n as u64 {
            return false;
        }
        c += 1;
    }
    true
}

/// Each view of `all` has cells of the first `n` buffers alone.
spec fn views_below(all: Seq<ViewData>, n: int) -> bool {
    forall|b: u64| #[trigger] shown(all, b) ==> b < n
}

/// `views_below`.
fn check_views_below(all: &Vec<ViewData>, n: usize) -> (r: bool)
    ensures
        r ==> views_below(all@, n as int),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|x: int, b: u64| 0 <= x < i && #[trigger] view_shows(all@[x], b) ==> b < n,
        decreases all@.len() - i,
    {
        if !check_below(&all[i].cells, n) || !check_below(&all[i].write_units, n) {
            return false;
        }
        proof {
            lemma_view_shows(all@[i as int]);
        }
        i += 1;
    }
    proof {
        assert forall|b: u64| #[trigger] shown(all@, b) implies b < n by {
            let i = lemma_shown(all@, b);
            assert(view_shows(all@[i], b));
        }
    }
    true
}

/// Whether the events write the first `n` buffers alone.
fn check_named(es: &Vec<EventData>, n: usize) -> (r: bool)
    ensures
        r ==> forall|b: u64| #[trigger] writes_it(es@, b) ==> b < n,
{
    let mut i: usize = 0;
    while i < es.len()
        invariant
            i <= es@.len(),
            forall|x: int| 0 <= x < i ==> views_below((#[trigger] es@[x]).writes@, n as int),
        decreases es@.len() - i,
    {
        if !check_views_below(&es[i].writes, n) {
            return false;
        }
        i += 1;
    }
    true
}

/// **What the buffers of the half that is asked are for** (`roles_right`), of which the text says
/// `text`. None where a first launch writes something else than scratch of its contract, or where a
/// value of the graph lies.
pub fn roles_of(first: &ContractData, rest: &ContractData, text: Vec<BinaryUse>, alone: bool) -> (r:
    Option<Vec<BinaryUse>>)
    ensures
        r matches Some(own) ==> roles_right(*first, *rest, text@, alone, own@),
{
    if !check_named(&first.events, text.len()) {
        return None;
    }
    let mut own: Vec<BinaryUse> = Vec::new();
    let mut i: usize = 0;
    while i < text.len()
        invariant
            i <= text@.len() && own@.len() == i,
            forall|b: int|
                0 <= b < i ==> role_right(
                    *first,
                    *rest,
                    alone,
                    b as u64,
                    text@[b],
                    #[trigger] own@[b],
                ),
        decreases text@.len() - i,
    {
        let b = i as u64;
        let mut now = text[i];
        if check_writes(&first.events, b) {
            match now {
                BinaryUse::Scratch => {},
                _ => return None,
            }
            if check_has_value(rest, b) {
                return None;
            }
            now =
            if alone {
                BinaryUse::Write
            } else if check_writes(&rest.events, b) {
                BinaryUse::Both
            } else {
                BinaryUse::Read
            };
        }
        own.push(now);
        i += 1;
    }
    Some(own)
}

} // verus!

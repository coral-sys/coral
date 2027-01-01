//! What the launches of a contract are given, against what they use; and that no port shows a
//! buffer behind the value that is put into it.
//!
//! As in `across`, a refusal costs a contract and never makes one wrong.
#![allow(
    clippy::needless_range_loop,
    reason = "the statements speak of a list by the place of each entry"
)]
use crate::across::{
    buffers_of, check_written_between, gives, held_before, shows, shows_one, tied, HeldBefore,
};
#[cfg(verus_keep_ghost)]
use crate::across::{
    given_to, held_by, launches_fit, lemma_shown, points_to, shown, spoken_of, tied_by, view_shows,
    written_between,
};
use crate::buffer::Usage;
use crate::contract::BufferSaid;
use crate::num::WhyNot;
#[cfg(verus_keep_ghost)]
use crate::twice::{lemma_any_numbers, param_known};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::ParamIx;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::outputs::by_rule;
use coral_plan_devices::outputs::check_outputs_written;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Args;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Buffer `b` has no byte at the captured sizes.
spec fn is_empty(held: Seq<HeldBefore>, b: u64) -> bool {
    b < held.len() && held[b as int] is Empty
}

/// Event `e` uses buffer `b`: a view of what it reads or writes shows it.
spec fn uses(e: EventData, b: u64) -> bool {
    shown(e.reads@, b) || shown(e.writes@, b)
}

/// **Every launch uses what it is given**: a view of its event shows each buffer that it has a
/// pointer to, or that buffer has no byte.
pub closed spec fn all_used(es: Seq<EventData>, held: Seq<HeldBefore>) -> bool {
    forall|n: int, b: u64|
        0 <= n < es.len() && #[trigger] given_to(es[n], b) ==> uses(es[n], b) || is_empty(held, b)
}

/// Whether the arguments of `l` that are pointers go to buffers that `e` uses.
fn check_launch(e: &EventData, l: &LaunchData, held: &Vec<HeldBefore>) -> (r: bool)
    ensures
        r ==> forall|a: int, b: u64|
            0 <= a < l.args@.len() && points_to(#[trigger] l.args@[a], b) ==> #[trigger] uses(*e, b)
                || is_empty(held@, b),
{
    for a in 0..l.args.len()
        invariant
            forall|x: int, b: u64|
                0 <= x < a && points_to(#[trigger] l.args@[x], b) ==> #[trigger] uses(*e, b)
                    || is_empty(held@, b),
    {
        if let ArgData::Ptr { buffer, offset: _ } = &l.args[a] {
            let b = buffer.0;
            let empty = b < held.len() as u64 && matches!(held[b as usize], HeldBefore::Empty);
            if !empty && !shows(&e.reads, b) && !shows(&e.writes, b) {
                return false;
            }
        }
    }
    true
}

/// Computes `all_used`.
pub fn check_used(events: &Vec<EventData>, held: &Vec<HeldBefore>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> all_used(events@, held@),
{
    for n in 0..events.len()
        invariant
            forall|x: int, b: u64|
                0 <= x < n && #[trigger] given_to(events@[x], b) ==> uses(events@[x], b)
                    || is_empty(held@, b),
    {
        let e = &events[n];
        for i in 0..e.launches.len()
            invariant
                forall|x: int, a: int, b: u64|
                    0 <= x < i && 0 <= a < e.launches@[x].args@.len() && points_to(
                        #[trigger] e.launches@[x].args@[a],
                        b,
                    ) ==> #[trigger] uses(*e, b) || is_empty(held@, b),
        {
            if !check_launch(e, &e.launches[i], held) {
                return Err(
                    "a launch is given a buffer, and no view says what it reads or writes there",
                );
            }
        }
    }
    Ok(())
}

/// **Every launch is given what it is said to read and write**: each buffer of which a view of an
/// event has a cell goes to a launch of that event, or has no byte. One that is only read may be
/// tied to a buffer that the launch is given, by a fact that this event or one before it asks for,
/// or that one before it leaves: a launch that finds its rows by a list reads the tables that the
/// list was made of. That the fact still holds is `launches_fit`'s.
pub closed spec fn all_shown(es: Seq<EventData>, held: Seq<HeldBefore>) -> bool {
    forall|n: int, b: u64|
        #![trigger shown(es[n].writes@, b)]
        #![trigger shown(es[n].reads@, b)]
        0 <= n < es.len() ==> (shown(es[n].writes@, b) ==> reached(es, n, held, b, false)) && (
        shown(es[n].reads@, b) ==> reached(es, n, held, b, true))
}

/// Event `n` is given buffer `b`, or that has no byte, or, where `by_fact` allows it, a fact that
/// it or an event before it asks for, or that one before it leaves, ties it to one that `n` is
/// given.
spec fn reached(es: Seq<EventData>, n: int, held: Seq<HeldBefore>, b: u64, by_fact: bool) -> bool {
    given_to(es[n], b) || is_empty(held, b) || by_fact && exists|m: int|
        0 <= m <= n && (tied_by((#[trigger] es[m]).int_pre@, es[n], b) || m < n && tied_by(
            es[m].int_post@,
            es[n],
            b,
        ))
}

/// Computes `reached` for the buffer of cell `c`.
fn check_cell(
    events: &Vec<EventData>,
    n: usize,
    c: &CellData,
    held: &Vec<HeldBefore>,
    by_fact: bool,
) -> (r: bool)
    requires
        n < events@.len(),
    ensures
        r ==> reached(events@, n as int, held@, c.buffer.0, by_fact),
{
    let b = c.buffer.0;
    let empty = b < held.len() as u64 && matches!(held[b as usize], HeldBefore::Empty);
    if empty || gives(&events[n], b) {
        return true;
    }
    if by_fact {
        let all = events.len();
        let mut m = 0;
        while m <= n
            invariant
                all == events@.len() && n < all && m <= n + 1 && by_fact && b == c.buffer.0,
            decreases n + 1 - m,
        {
            if tied(&events[m].int_pre, &events[n], b) {
                assert(tied_by(events@[m as int].int_pre@, events@[n as int], b));
                return true;
            }
            if m < n && tied(&events[m].int_post, &events[n], b) {
                assert(tied_by(events@[m as int].int_post@, events@[n as int], b));
                return true;
            }
            m += 1;
        }
    }
    false
}

/// Whether the buffer of each of `cells` is `reached`.
fn check_cells(
    events: &Vec<EventData>,
    n: usize,
    cells: &Vec<CellData>,
    held: &Vec<HeldBefore>,
    by_fact: bool,
) -> (r: bool)
    requires
        n < events@.len(),
    ensures
        r ==> forall|x: int|
            0 <= x < cells@.len() ==> reached(
                events@,
                n as int,
                held@,
                (#[trigger] cells@[x]).buffer.0,
                by_fact,
            ),
{
    for c in 0..cells.len()
        invariant
            n < events@.len(),
            forall|x: int|
                0 <= x < c ==> reached(
                    events@,
                    n as int,
                    held@,
                    (#[trigger] cells@[x]).buffer.0,
                    by_fact,
                ),
    {
        if !check_cell(events, n, &cells[c], held, by_fact) {
            return false;
        }
    }
    true
}

/// Whether each buffer that the views `all` have a cell of is `reached`.
fn check_views(
    events: &Vec<EventData>,
    n: usize,
    all: &Vec<ViewData>,
    held: &Vec<HeldBefore>,
    by_fact: bool,
) -> (r: bool)
    requires
        n < events@.len(),
    ensures
        r ==> forall|b: u64| #[trigger]
            shown(all@, b) ==> reached(events@, n as int, held@, b, by_fact),
{
    for i in 0..all.len()
        invariant
            n < events@.len(),
            forall|x: int, b: u64|
                0 <= x < i && #[trigger] view_shows(all@[x], b) ==> reached(
                    events@,
                    n as int,
                    held@,
                    b,
                    by_fact,
                ),
    {
        let v = &all[i];
        if !check_cells(events, n, &v.cells, held, by_fact) || !check_cells(
            events,
            n,
            &v.write_units,
            held,
            by_fact,
        ) {
            return false;
        }
        assert forall|b: u64| #[trigger] view_shows(all@[i as int], b) implies reached(
            events@,
            n as int,
            held@,
            b,
            by_fact,
        ) by {}
    }
    proof {
        assert forall|b: u64| #[trigger] shown(all@, b) implies reached(
            events@,
            n as int,
            held@,
            b,
            by_fact,
        ) by {
            let x = lemma_shown(all@, b);
            assert(view_shows(all@[x], b));
        }
    }
    true
}

/// Computes `all_shown`.
pub fn check_shown(events: &Vec<EventData>, held: &Vec<HeldBefore>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> all_shown(events@, held@),
{
    for n in 0..events.len()
        invariant
            forall|x: int, b: u64|
                #![trigger shown(events@[x].writes@, b)]
                #![trigger shown(events@[x].reads@, b)]
                0 <= x < n ==> (shown(events@[x].writes@, b) ==> reached(
                    events@,
                    x,
                    held@,
                    b,
                    false,
                )) && (shown(events@[x].reads@, b) ==> reached(events@, x, held@, b, true)),
    {
        let e = &events[n];
        if !check_views(events, n, &e.writes, held, false) {
            return Err("a launch writes a view of a buffer that it is not given");
        }
        if !check_views(events, n, &e.reads, held, true) {
            return Err("a launch reads a view of a buffer that it is not given");
        }
    }
    Ok(())
}

/// Buffer `b`, the `p`th of GPU `q`, is there for a launch: it is not one that facts and views
/// alone name, it has bytes, and it is not said that GPU `q` has no value in it. A contract that is
/// made for `only` one of several GPUs, each of which has one alike, speaks of that GPU's buffers.
spec fn wanted(b: BufferSaid, p: int, q: int, idle: Seq<(u64, u64)>, only: Option<u64>) -> bool {
    &&& only matches Some(g) ==> q == g
    &&& !(b.buffer.usage is Fact) && b.bytes != Some(0u64)
    &&& !exists|i: int| 0 <= i < idle.len() && (#[trigger] idle[i]).0 == p && idle[i].1 == q
}

/// A fact of `all` speaks of buffer `b`.
spec fn is_told(all: Seq<AssertData>, b: u64) -> bool {
    exists|i: int| 0 <= i < all.len() && spoken_of(#[trigger] all[i]).contains(b)
}

/// Event `e` has to do with buffer `b`: a launch of it is given it, or a fact that it asks or
/// leaves speaks of it.
spec fn knows(e: EventData, b: u64) -> bool {
    given_to(e, b) || is_told(e.int_pre@, b) || is_told(e.int_post@, b)
}

/// Some event has to do with buffer `b`.
pub closed spec fn reaches(es: Seq<EventData>, b: u64) -> bool {
    exists|n: int| 0 <= n < es.len() && knows(#[trigger] es[n], b)
}

/// **Every buffer is given to a launch, or a fact speaks of it**, but those that no launch needs
/// (`wanted`). A launch that finds its rows by a list is not given the table that the list was made
/// of: facts tie the two. `of` GPUs have each one of `buffers`, side by side.
pub closed spec fn all_given(
    es: Seq<EventData>,
    buffers: Seq<BufferSaid>,
    of: int,
    idle: Seq<(u64, u64)>,
    only: Option<u64>,
) -> bool {
    forall|p: int, q: int|
        #![trigger wanted(buffers[p], p, q, idle, only)]
        0 <= p < buffers.len() && 0 <= q < of && wanted(buffers[p], p, q, idle, only) ==> reaches(
            es,
            (p * of + q) as u64,
        )
}

/// Whether a fact of `all` speaks of buffer `b`.
fn tells(all: &Vec<AssertData>, b: u64) -> (r: bool)
    ensures
        r ==> is_told(all@, b),
{
    for i in 0..all.len() {
        if let Some(of) = buffers_of(&all[i]) {
            for k in 0..of.len()
                invariant
                    i < all@.len() && of@ == spoken_of(all@[i as int]),
            {
                if of[k] == b {
                    assert(of@[k as int] == b);
                    assert(spoken_of(all@[i as int]).contains(b));
                    return true;
                }
            }
        }
    }
    false
}

/// Whether some event has to do with buffer `b`.
pub fn check_reaches(events: &Vec<EventData>, b: u64) -> (r: bool)
    ensures
        r ==> reaches(events@, b),
{
    for n in 0..events.len() {
        let e = &events[n];
        if gives(e, b) || tells(&e.int_pre, b) || tells(&e.int_post, b) {
            assert(knows(events@[n as int], b));
            return true;
        }
    }
    false
}

/// Computes `wanted`.
fn is_wanted(b: &BufferSaid, p: usize, q: u64, idle: &Vec<(u64, u64)>, only: Option<u64>) -> (r:
    bool)
    ensures
        r == wanted(*b, p as int, q as int, idle@, only),
{
    if let Some(g) = only {
        if q != g {
            return false;
        }
    }
    let empty = match b.bytes {
        Some(n) => n == 0,
        None => false,
    };
    if empty || matches!(b.buffer.usage, Usage::Fact) {
        return false;
    }
    for i in 0..idle.len()
        invariant
            forall|x: int| 0 <= x < i ==> !((#[trigger] idle@[x]).0 == p && idle@[x].1 == q),
    {
        if idle[i].0 == p as u64 && idle[i].1 == q {
            assert(idle@[i as int].0 == p && idle@[i as int].1 == q);
            return false;
        }
    }
    true
}

/// Whether each buffer that `b`, said as the `p`th, has on one of `of` GPUs is reached if it is
/// wanted; `at` is the first of them.
fn check_reached(
    events: &Vec<EventData>,
    b: &BufferSaid,
    p: usize,
    at: u64,
    of: u64,
    idle: &Vec<(u64, u64)>,
    only: Option<u64>,
) -> (r: bool)
    requires
        at + of <= u64::MAX,
    ensures
        r ==> forall|q: int|
            #![trigger wanted(*b, p as int, q, idle@, only)]
            0 <= q < of && wanted(*b, p as int, q, idle@, only) ==> reaches(
                events@,
                (at + q) as u64,
            ),
{
    for q in 0..of
        invariant
            at + of <= u64::MAX,
            forall|x: int|
                #![trigger wanted(*b, p as int, x, idle@, only)]
                0 <= x < q && wanted(*b, p as int, x, idle@, only) ==> reaches(
                    events@,
                    (at + x) as u64,
                ),
    {
        if is_wanted(b, p, q, idle, only) && !check_reaches(events, at + q) {
            return false;
        }
    }
    true
}

/// Computes `all_given`.
pub(crate) fn check_given(
    events: &Vec<EventData>,
    buffers: &Vec<BufferSaid>,
    of: u64,
    idle: &Vec<(u64, u64)>,
    only: Option<u64>,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> all_given(events@, buffers@, of as int, idle@, only),
{
    let mut at: u64 = 0;
    for p in 0..buffers.len()
        invariant
            at == p * of,
            forall|x: int, q: int|
                #![trigger wanted(buffers@[x], x, q, idle@, only)]
                0 <= x < p && 0 <= q < of && wanted(buffers@[x], x, q, idle@, only) ==> reaches(
                    events@,
                    (x * of + q) as u64,
                ),
    {
        let next = match at.checked_add(of) {
            Some(n) => n,
            None => return Err("the contract has more buffers than numbers"),
        };
        if !check_reached(events, &buffers[p], p, at, of, idle, only) {
            return Err("no launch is given a buffer, and no fact speaks of it");
        }
        proof {
            lemma_mul_is_distributive_add_other_way(of as int, p as int, 1);
        }
        at = next;
    }
    Ok(())
}

/// **An output already puts a value into buffer `b`.** A port says what a buffer holds before the
/// launches, so it stands above that output; what stands in the buffer afterwards is the output's
/// value.
pub closed spec fn is_renewed(outputs: Seq<OutputData>, b: u64) -> bool {
    exists|i: int| 0 <= i < outputs.len() && view_shows((#[trigger] outputs[i]).view, b)
}

/// Computes `is_renewed`.
pub(crate) fn renewed(outputs: &Vec<OutputData>, b: u64) -> (r: bool)
    ensures
        r == is_renewed(outputs@, b),
{
    for i in 0..outputs.len()
        invariant
            forall|x: int| 0 <= x < i ==> !view_shows((#[trigger] outputs@[x]).view, b),
    {
        if shows_one(&outputs[i].view, b) {
            assert(view_shows(outputs@[i as int].view, b));
            return true;
        }
    }
    false
}

/// **No launch writes what the contract only reads**: a buffer that is an input, or one of facts.
pub closed spec fn none_spoiled(es: Seq<EventData>, buffers: Seq<BufferSaid>, of: int) -> bool {
    forall|p: int, q: int|
        #![trigger is_read_only(buffers[p], q)]
        0 <= p < buffers.len() && 0 <= q < of && is_read_only(buffers[p], q) ==> !written_between(
            es,
            0,
            es.len() as int,
            (p * of + q) as u64,
        )
}

/// The text says of the buffer, GPU `q`'s as any other's, that it is only read.
spec fn is_read_only(b: BufferSaid, q: int) -> bool {
    b.buffer.usage is Read || b.buffer.usage is Fact || b.buffer.usage is Idle
}

/// Computes `none_spoiled`.
pub(crate) fn check_spoiled(events: &Vec<EventData>, buffers: &Vec<BufferSaid>, of: u64) -> (r:
    Result<(), &'static str>)
    ensures
        r is Ok ==> none_spoiled(events@, buffers@, of as int),
{
    let mut at: u64 = 0;
    for p in 0..buffers.len()
        invariant
            at == p * of,
            forall|x: int, q: int|
                #![trigger is_read_only(buffers@[x], q)]
                0 <= x < p && 0 <= q < of && is_read_only(buffers@[x], q) ==> !written_between(
                    events@,
                    0,
                    events@.len() as int,
                    (x * of + q) as u64,
                ),
    {
        let next = match at.checked_add(of) {
            Some(n) => n,
            None => return Err("the contract has more buffers than numbers"),
        };
        let read_only = matches!(buffers[p].buffer.usage, Usage::Read | Usage::Fact | Usage::Idle);
        for q in 0..of
            invariant
                p < buffers@.len() && at == p * of && at + of <= u64::MAX,
                read_only == is_read_only(buffers@[p as int], 0),
                forall|x: int|
                    #![trigger is_read_only(buffers@[p as int], x)]
                    0 <= x < q && is_read_only(buffers@[p as int], x) ==> !written_between(
                        events@,
                        0,
                        events@.len() as int,
                        (p * of + x) as u64,
                    ),
        {
            if read_only && check_written_between(events, 0, events.len(), at + q) {
                return Err("a launch writes a buffer that the contract only reads");
            }
        }
        proof {
            lemma_mul_is_distributive_add_other_way(of as int, p as int, 1);
        }
        at = next;
    }
    Ok(())
}

/// The numbers of the parameters are those of a declaration, which count from 0. A plan's proposal
/// asks a contract with numbers of its own, from 2^40 on (`own_param`,
/// `plan/schema/src/plan_numbers.rs`), and a start holds what comes of it, whole, against the
/// declaration, so the declaration alone is asked here.
pub closed spec fn as_declared(params: Seq<ParamIx>) -> bool {
    forall|i: int| 0 <= i < params.len() ==> (#[trigger] params[i]).0 < 65_536
}

/// A launch reads buffer `b`.
spec fn is_read(es: Seq<EventData>, b: u64) -> bool {
    exists|n: int| 0 <= n < es.len() && shown((#[trigger] es[n]).reads@, b)
}

/// **What a launch writes and an input shows, a launch reads too**: the old value of a buffer that
/// is written in place reaches the results by a launch that reads it.
pub closed spec fn all_read(es: Seq<EventData>, inputs: Seq<PortData>) -> bool {
    forall|i: int, b: u64|
        0 <= i < inputs.len() && #[trigger] view_shows(inputs[i].view, b) && written_between(
            es,
            0,
            es.len() as int,
            b,
        ) ==> is_read(es, b)
}

/// Whether each buffer of `cells` that a launch writes is read by one.
fn check_cells_read(events: &Vec<EventData>, cells: &Vec<CellData>) -> (r: bool)
    ensures
        r ==> forall|c: int|
            0 <= c < cells@.len() && written_between(
                events@,
                0,
                events@.len() as int,
                (#[trigger] cells@[c]).buffer.0,
            ) ==> is_read(events@, cells@[c].buffer.0),
{
    for c in 0..cells.len()
        invariant
            forall|x: int|
                0 <= x < c && written_between(
                    events@,
                    0,
                    events@.len() as int,
                    (#[trigger] cells@[x]).buffer.0,
                ) ==> is_read(events@, cells@[x].buffer.0),
    {
        let b = cells[c].buffer.0;
        if check_written_between(events, 0, events.len(), b) && !reads_it(events, b) {
            return false;
        }
    }
    true
}

/// Whether a launch reads buffer `b`.
fn reads_it(events: &Vec<EventData>, b: u64) -> (r: bool)
    ensures
        r == is_read(events@, b),
{
    for n in 0..events.len()
        invariant
            forall|x: int| 0 <= x < n ==> !shown((#[trigger] events@[x]).reads@, b),
    {
        if shows(&events[n].reads, b) {
            assert(shown(events@[n as int].reads@, b));
            return true;
        }
    }
    false
}

/// Computes `all_read`. It is asked behind `used`, so that an output without a value is named as
/// that.
pub fn check_read(events: &Vec<EventData>, inputs: &Vec<PortData>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> all_read(events@, inputs@),
{
    for i in 0..inputs.len()
        invariant
            forall|x: int, b: u64|
                0 <= x < i && #[trigger] view_shows(inputs@[x].view, b) && written_between(
                    events@,
                    0,
                    events@.len() as int,
                    b,
                ) ==> is_read(events@, b),
    {
        let v = &inputs[i].view;
        if !check_cells_read(events, &v.cells) || !check_cells_read(events, &v.write_units) {
            return Err(
                "a launch writes a buffer whose old value is an input, and does not read it",
            );
        }
    }
    Ok(())
}

/// The launches read buffer `b` as its use says: one that nobody reads is read by none (`unread`),
/// and scratch, and one that a launch takes for nothing, by one at least.
#[verifier::opaque]
pub closed spec fn is_read_as(es: Seq<EventData>, b: u64, usage: Usage, unread: bool) -> bool {
    if unread {
        usage is Unread ==> !is_read(es, b)
    } else {
        usage is Scratch || usage is Idle ==> is_read(es, b)
    }
}

/// Every buffer is read as the text says of it (`is_read_as`), but those that no launch needs
/// (`wanted`).
spec fn are_read_as(
    es: Seq<EventData>,
    buffers: Seq<BufferSaid>,
    of: int,
    idle: Seq<(u64, u64)>,
    only: Option<u64>,
    unread: bool,
) -> bool {
    forall|p: int, q: int|
        #![trigger wanted(buffers[p], p, q, idle, only)]
        0 <= p < buffers.len() && 0 <= q < of && wanted(buffers[p], p, q, idle, only)
            ==> is_read_as(es, (p * of + q) as u64, buffers[p].buffer.usage, unread)
}

/// **A buffer that nobody reads, by the text, is read by no launch, and scratch, and one that is
/// taken for nothing, by one at least.**
pub closed spec fn all_read_as(
    es: Seq<EventData>,
    buffers: Seq<BufferSaid>,
    of: int,
    idle: Seq<(u64, u64)>,
    only: Option<u64>,
) -> bool {
    are_read_as(es, buffers, of, idle, only, true) && are_read_as(
        es,
        buffers,
        of,
        idle,
        only,
        false,
    )
}

/// Computes `is_read_as`.
pub fn check_use(events: &Vec<EventData>, b: u64, usage: Usage, unread: bool) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> is_read_as(events@, b, usage, unread),
{
    proof {
        reveal(is_read_as);
    }
    if unread && matches!(usage, Usage::Unread) && reads_it(events, b) {
        return Err("a launch reads a buffer that nobody reads, by the text: `Unread!`");
    }
    if !unread && matches!(usage, Usage::Scratch) && !reads_it(events, b) {
        return Err("no launch reads a buffer that is scratch");
    }
    if !unread && matches!(usage, Usage::Idle) && !reads_it(events, b) {
        return Err("no launch takes a buffer that is said to be taken for nothing: `Idle!`");
    }
    Ok(())
}

/// `are_read_as` of buffer `p` alone.
spec fn one_read_as(
    es: Seq<EventData>,
    said: BufferSaid,
    p: int,
    of: int,
    idle: Seq<(u64, u64)>,
    only: Option<u64>,
    unread: bool,
) -> bool {
    forall|q: int|
        #![trigger wanted(said, p, q, idle, only)]
        0 <= q < of && wanted(said, p, q, idle, only) ==> is_read_as(
            es,
            (p * of + q) as u64,
            said.buffer.usage,
            unread,
        )
}

/// Computes `one_read_as`.
fn check_use_of(
    events: &Vec<EventData>,
    said: &BufferSaid,
    p: usize,
    of: u64,
    idle: &Vec<(u64, u64)>,
    only: Option<u64>,
    unread: bool,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> one_read_as(events@, *said, p as int, of as int, idle@, only, unread),
{
    let at = match (p as u64).checked_mul(of) {
        Some(at) if at <= u64::MAX - of => at,
        _ => return Err("the contract has more buffers than numbers"),
    };
    for q in 0..of
        invariant
            at == p * of && at + of <= u64::MAX,
            forall|x: int|
                #![trigger wanted(*said, p as int, x, idle@, only)]
                0 <= x < q && wanted(*said, p as int, x, idle@, only) ==> is_read_as(
                    events@,
                    (p * of + x) as u64,
                    said.buffer.usage,
                    unread,
                ),
    {
        if is_wanted(said, p, q, idle, only) {
            check_use(events, at + q, said.buffer.usage, unread)?;
        }
    }
    Ok(())
}

/// Computes `are_read_as`.
fn check_uses_as(
    events: &Vec<EventData>,
    buffers: &Vec<BufferSaid>,
    of: u64,
    idle: &Vec<(u64, u64)>,
    only: Option<u64>,
    unread: bool,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> are_read_as(events@, buffers@, of as int, idle@, only, unread),
{
    for p in 0..buffers.len()
        invariant
            forall|x: int|
                0 <= x < p ==> one_read_as(
                    events@,
                    #[trigger] buffers@[x],
                    x,
                    of as int,
                    idle@,
                    only,
                    unread,
                ),
    {
        check_use_of(events, &buffers[p], p, of, idle, only, unread)?;
    }
    Ok(())
}

/// Computes `all_read_as`: first what must not be read, for that is the worse of the two. It is
/// asked behind the others, so that each keeps its own reason.
pub(crate) fn check_uses(
    events: &Vec<EventData>,
    buffers: &Vec<BufferSaid>,
    of: u64,
    idle: &Vec<(u64, u64)>,
    only: Option<u64>,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> all_read_as(events@, buffers@, of as int, idle@, only),
{
    check_uses_as(events, buffers, of, idle, only, true)?;
    check_uses_as(events, buffers, of, idle, only, false)
}

/// A launch reads buffer `b`, and one writes it.
#[verifier::opaque]
pub closed spec fn goes_both_ways(es: Seq<EventData>, b: u64) -> bool {
    is_read(es, b) && written_between(es, 0, es.len() as int, b)
}

/// Buffer `p` goes both ways on each of `of` GPUs, but where no launch needs it (`wanted`).
spec fn one_goes_both_ways(
    es: Seq<EventData>,
    said: BufferSaid,
    p: int,
    of: int,
    idle: Seq<(u64, u64)>,
    only: Option<u64>,
) -> bool {
    forall|q: int|
        #![trigger wanted(said, p, q, idle, only)]
        0 <= q < of && wanted(said, p, q, idle, only) ==> goes_both_ways(es, (p * of + q) as u64)
}

/// **Every flag is read by a launch and written by one**, but those that no launch needs: a kernel
/// may set the word that it looks at.
pub closed spec fn flags_go_both_ways(
    es: Seq<EventData>,
    buffers: Seq<BufferSaid>,
    of: int,
    idle: Seq<(u64, u64)>,
    only: Option<u64>,
) -> bool {
    forall|p: int|
        0 <= p < buffers.len() && (#[trigger] buffers[p]).buffer.usage is Flag
            ==> one_goes_both_ways(es, buffers[p], p, of, idle, only)
}

/// Computes `one_goes_both_ways`.
fn check_flag(
    events: &Vec<EventData>,
    said: &BufferSaid,
    p: usize,
    of: u64,
    idle: &Vec<(u64, u64)>,
    only: Option<u64>,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> one_goes_both_ways(events@, *said, p as int, of as int, idle@, only),
{
    let at = match (p as u64).checked_mul(of) {
        Some(at) if at <= u64::MAX - of => at,
        _ => return Err("the contract has more buffers than numbers"),
    };
    for q in 0..of
        invariant
            at == p * of && at + of <= u64::MAX,
            forall|x: int|
                #![trigger wanted(*said, p as int, x, idle@, only)]
                0 <= x < q && wanted(*said, p as int, x, idle@, only) ==> goes_both_ways(
                    events@,
                    (p * of + x) as u64,
                ),
    {
        if is_wanted(said, p, q, idle, only) {
            if !(reads_it(events, at + q) && check_written_between(
                events,
                0,
                events.len(),
                at + q,
            )) {
                return Err("a flag is a word that a launch reads and one writes: `both(..)`");
            }
            proof {
                reveal(goes_both_ways);
            }
        }
    }
    Ok(())
}

/// Computes `flags_go_both_ways`.
pub(crate) fn check_flags(
    events: &Vec<EventData>,
    buffers: &Vec<BufferSaid>,
    of: u64,
    idle: &Vec<(u64, u64)>,
    only: Option<u64>,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> flags_go_both_ways(events@, buffers@, of as int, idle@, only),
{
    for p in 0..buffers.len()
        invariant
            forall|x: int|
                0 <= x < p && (#[trigger] buffers@[x]).buffer.usage is Flag ==> one_goes_both_ways(
                    events@,
                    buffers@[x],
                    x,
                    of as int,
                    idle@,
                    only,
                ),
    {
        if matches!(buffers[p].buffer.usage, Usage::Flag) {
            check_flag(events, &buffers[p], p, of, idle, only)?;
        }
    }
    Ok(())
}

/// A range for each parameter up to the largest of `params`: any number. What the facts of a
/// contract say of one narrows it where it is asked (`check_outputs_written`).
pub(crate) fn any_numbers(params: &Vec<ParamIx>) -> (r: Option<Vec<(i64, i64)>>)
    ensures
        r is None ==> !as_declared(params@),
        r matches Some(all) ==> forall|p: int|
            0 <= p < all@.len() ==> (#[trigger] all@[p]).0 <= all@[p].1,
        r matches Some(all) ==> forall|args: Args| #[trigger]
            param_known(params@, args) ==> params_in(args, all@),
{
    let mut all: Vec<(i64, i64)> = Vec::new();
    for i in 0..params.len()
        invariant
            forall|p: int| 0 <= p < all@.len() ==> #[trigger] all@[p] == (i64::MIN, i64::MAX),
            all@.len() > 0 ==> exists|k: int|
                0 <= k < params@.len() && all@.len() <= (#[trigger] params@[k]).0 + 1,
    {
        let last = params[i].0;
        if last >= 65_536 {
            assert(params@[i as int].0 >= 65_536);
            return None;
        }
        while all.len() as u64 <= last
            invariant
                last < 65_536 && i < params@.len() && last == params@[i as int].0,
                forall|p: int| 0 <= p < all@.len() ==> #[trigger] all@[p] == (i64::MIN, i64::MAX),
                all@.len() > 0 ==> exists|k: int|
                    0 <= k < params@.len() && all@.len() <= (#[trigger] params@[k]).0 + 1,
            decreases last + 1 - all.len(),
        {
            all.push((i64::MIN, i64::MAX));
            assert(all@.len() <= params@[i as int].0 + 1);
        }
    }
    proof {
        lemma_any_numbers(params@, all@);
    }
    Some(all)
}

/// **Some launch may write each byte of each output** (`coral_plan_devices::outputs::by_rule`,
/// which a start asks too), whatever numbers the parameters are.
pub closed spec fn all_written(c: ContractData) -> bool {
    exists|ps: Seq<(i64, i64)>| #[trigger] by_rule(ps, c)
}

/// Computes `all_written`.
pub fn check_written(c: &ContractData, params: &Vec<ParamIx>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok && as_declared(params@) ==> all_written(*c),
{
    let Some(all) = any_numbers(params) else {
        return Ok(());
    };
    let mut steps: u64 = 0;
    match check_outputs_written(&all, c, &mut steps) {
        Ok(()) => {
            assert(by_rule(all@, *c));
            Ok(())
        },
        Err(_) => Err(
            "no launch writes the cells of an output, or nothing says that a live count is at most its captured size: `in_ranges![]`",
        ),
    }
}

/// `of`: how many GPUs have a buffer each; `only`: the one that the contract is for, if it is not
/// for all of them.
///
/// Why the launches of `c` do not fit together, or are given what they do not use, or not given
/// what stands there.
pub(crate) fn refuses(
    c: &ContractData,
    buffers: &Vec<BufferSaid>,
    (of, only): (u64, Option<u64>),
    idle: &Vec<(u64, u64)>,
    step: &Vec<(usize, usize)>,
    params: &Vec<ParamIx>,
) -> (r: Option<WhyNot>)
    ensures
        r is None ==> {
            let held = held_by(buffers@, of as int, idle@);
            &&& launches_fit(c.events@, held, step@)
            &&& all_shown(c.events@, held)
            &&& all_used(c.events@, held)
            &&& all_given(c.events@, buffers@, of as int, idle@, only)
            &&& none_spoiled(c.events@, buffers@, of as int)
            &&& as_declared(params@) ==> all_written(*c)
        },
{
    let held = held_before(buffers, of, idle);
    if let Err(why) = crate::across::check_across(&c.events, &held, step) {
        return Some(why);
    }
    if let Err(why) = check_shown(&c.events, &held) {
        return Some(why);
    }
    if let Err(why) = check_used(&c.events, &held) {
        return Some(why);
    }
    if let Err(why) = check_given(&c.events, buffers, of, idle, only) {
        return Some(why);
    }
    if let Err(why) = check_spoiled(&c.events, buffers, of) {
        return Some(why);
    }
    if let Err(why) = check_written(c, params) {
        return Some(why);
    }
    None
}

} // verus!

//! **A launch finds in its kernel's own buffers only what was written there** (`reads_named`): the
//! scratch rule of a declaration, asked by bytes and of the declaration alone.
//!
//! Each cell that an event reads is one of four:
//!
//! - **from outside** (`is_named`): an input shows a cell of the buffer, or a fact about its words
//!   comes from outside. What lies there is the plan's to fill, and the plan is asked for it
//!   (`filled_first` of `coral-plan-dataflow`);
//! - **written earlier**: events for which this one waits are stated to write the very bytes, under
//!   no condition and at a place that no index word moves. One write may hold them all
//!   (`written_earlier`): that takes rows by a parameter, in the shape in which they are written.
//!   Or several hold them together, each byte one (`written_together`): that takes any shape, of
//!   writes whose bounds are plain numbers;
//! - **of a GPU that sends nothing** (`sends_nothing`);
//! - **named** (`own_reads`): the declaration says that the launch reads there what it wrote itself
//!   in this call, or that whatever stands there changes no result.
//!
//! And each word that an event goes by, and each fact that it leaves, is about a buffer from
//! outside or one that was written (`words_told`, `left_told`), by buffers.
//!
//! A launch's own write is no reason by itself: a contract does not say what a launch does first,
//! and one that adds to its scratch reads what another request left there. A name says it, and is
//! held to what can be held: the same launch is stated to write the bytes, no value and no fact
//! rests on them, and the read would be refused without it.
//!
//! **What it does not show.** "Stated to write" is the most that a launch writes, and not that each
//! byte was written. A name is believed with the rest of the declaration. And of a buffer that
//! comes from outside (an input shows it, or a launch asks a fact about its words that no earlier
//! launch left) nothing is asked here, whichever of its bytes the launch reads.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "the statements speak of a list by the place of each entry"
)]
use super::own_ranges::check_written_together;
#[cfg(verus_keep_ghost)]
use super::own_ranges::written_together;
use super::read::check_lies_in;
#[cfg(verus_keep_ghost)]
use super::read::lies_in;
use super::DeclaredKernel;
use coral_plan_analysis::copies::{copy_affine, copy_affines, copy_linears};
use coral_plan_analysis::ranges::Ivl;
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_analysis::written_first::{
    check_cells_alone, check_goes_by, check_has_cell, check_is_collective, check_is_input,
    check_is_named, check_stored_till, check_waits_for, left_words, lists, started_with, stores,
    waits,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::written_first::{
    cells_alone, goes_by, has_cell, is_collective, is_input, is_named, leaves_word, starts_with,
    stored_till, waited, waits_for,
};
use coral_plan_ir::data::{CellData, ContractData, EventData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::cells_den;
use coral_plan_ir::plugin::kernels::{OwnRead, OwnReadWhy};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- What is claimed
/// The view `v` with the one cell `c`.
spec fn at_cell(v: ViewData, c: CellData) -> View {
    View { cells: seq![c.den()], write_units: Seq::empty(), ..v.den() }
}

/// The write unit `at.2` of write `at.1` of event `at.0` lies there under no condition and at a
/// place that no index word moves, and it has the bytes of `r`.
spec fn unit_covers(ps: Seq<Ivl>, es: Seq<EventData>, r: View, at: (int, int, int)) -> bool {
    let w = es[at.0].writes@[at.1];
    &&& 0 <= at.1 < es[at.0].writes@.len() && 0 <= at.2 < w.write_units@.len()
    &&& w.guards@.len() == 0 && w.write_units@[at.2].offset.words@.len() == 0
    &&& lies_in(ps, r, at_cell(w, w.write_units@[at.2]))
}

/// **An event before `n`, for which `n` waits, is stated to write the bytes of `r`**, whatever the
/// arguments and the memory are.
spec fn written_earlier(ps: Seq<Ivl>, es: Seq<EventData>, n: int, r: View) -> bool {
    exists|at: (int, int, int)|
        0 <= at.0 < n && waited(es[n], at.0) && #[trigger] unit_covers(ps, es, r, at)
}

/// Event `e` is stated to write the bytes of `r` itself.
spec fn written_here(ps: Seq<Ivl>, e: EventData, r: View) -> bool {
    exists|w: int, c: int|
        0 <= w < e.writes@.len() && 0 <= c < e.writes@[w].write_units@.len() && lies_in(
            ps,
            r,
            at_cell(e.writes@[w], #[trigger] e.writes@[w].write_units@[c]),
        )
}

/// Event `e` reads a cell of a buffer that an input of `k` shows.
spec fn reads_input(k: ContractData, e: EventData) -> bool {
    exists|i: int, c: int|
        0 <= i < e.reads@.len() && 0 <= c < e.reads@[i].cells@.len() && is_input(
            k,
            (#[trigger] e.reads@[i].cells@[c]).buffer.0,
        )
}

/// **Buffer `b` is of a GPU that has nothing to send in event `n`**: the event is a call of a
/// collective that starts on several, it goes by no word of the buffer and says no fact of one, no
/// input shows the buffer, and it reads another that an input shows.
spec fn sends_nothing(k: ContractData, n: int, b: u64) -> bool {
    let e = k.events@[n];
    is_collective(e) && !is_input(k, b) && cells_alone(e, b) && reads_input(k, e)
}

/// Entry `o` names the bytes of the read `r` of event `n`.
spec fn names(ps: Seq<Ivl>, o: OwnRead, n: int, r: View) -> bool {
    o.event == n && lies_in(ps, r, o.view.den())
}

/// Cell `c` of read `v` of event `n` is told: from outside, of a GPU that sends nothing, written
/// earlier by one write or by several together, or named.
spec fn read_told(
    ps: Seq<Ivl>,
    k: ContractData,
    own: Seq<OwnRead>,
    n: int,
    v: ViewData,
    c: int,
) -> bool {
    let (b, r) = (v.cells@[c].buffer.0, at_cell(v, v.cells@[c]));
    ||| is_named(k, b) || sends_nothing(k, n, b)
    ||| written_earlier(ps, k.events@, n, r) || written_together(ps, k.events@, n, r)
    ||| exists|i: int| 0 <= i < own.len() && names(ps, #[trigger] own[i], n, r)
}

/// Each of the reads of event `n` is.
spec fn event_told(ps: Seq<Ivl>, k: ContractData, own: Seq<OwnRead>, n: int) -> bool {
    forall|i: int, c: int|
        0 <= i < k.events@[n].reads@.len() && 0 <= c < k.events@[n].reads@[i].cells@.len()
            ==> #[trigger] read_told(ps, k, own, n, k.events@[n].reads@[i], c)
}

/// **A fact that event `n` leaves speaks of words that were written**: of a buffer that this event
/// or one before it is stated to store into, or of one from outside.
spec fn left_told(k: ContractData, n: int) -> bool {
    forall|b: u64| #[trigger]
        leaves_word(k.events@[n], b) ==> is_named(k, b) || stored_till(k.events@, n + 1, b)
}

/// **Event `n` goes by the words of its own buffers only once they are written**: a word by which a
/// view goes, or of which the event asks a fact, is from outside, or the event waits for each
/// launch that writes its buffer, and there is one before it.
spec fn words_told(k: ContractData, n: int) -> bool {
    forall|b: u64| #[trigger]
        starts_with(k.events@[n], b) ==> is_named(k, b) || (waits_for(k.events@, n, b)
            && stored_till(k.events@, n, b))
}

/// No value of `k` is in buffer `b`, no fact about it is asked, and nothing goes by a word of it.
spec fn rests_on_none(k: ContractData, b: u64) -> bool {
    &&& forall|i: int|
        0 <= i < k.inputs@.len() ==> !has_cell((#[trigger] k.inputs@[i]).view, b) && !goes_by(
            k.inputs@[i].view,
            b,
        )
    &&& forall|i: int|
        0 <= i < k.outputs@.len() ==> !has_cell((#[trigger] k.outputs@[i]).view, b) && !goes_by(
            k.outputs@[i].view,
            b,
        )
    &&& forall|n: int| 0 <= n < k.events@.len() ==> !starts_with(#[trigger] k.events@[n], b)
}

/// No event of `k` leaves a fact about a word of buffer `b`.
spec fn leaves_none(k: ContractData, b: u64) -> bool {
    forall|n: int| 0 <= n < k.events@.len() ==> !leaves_word(#[trigger] k.events@[n], b)
}

/// Entry `o` names a read of its event, in a buffer that is neither from outside nor of a GPU that
/// sends nothing.
spec fn names_one(ps: Seq<Ivl>, k: ContractData, o: OwnRead, b: u64) -> bool {
    let n = o.event as int;
    &&& !is_named(k, b) && !sends_nothing(k, n, b)
    &&& exists|i: int, c: int|
        0 <= i < k.events@[n].reads@.len() && 0 <= c < k.events@[n].reads@[i].cells@.len()
            && lies_in(
            ps,
            at_cell(k.events@[n].reads@[i], #[trigger] k.events@[n].reads@[i].cells@[c]),
            o.view.den(),
        )
}

/// **Entry `o` names one cell that its event is stated to read and to write itself**, in a buffer
/// of the kernel's own on which no value, no asked fact and no place rests; where it
/// [changes nothing](OwnReadWhy::ChangesNothing), no fact is left about it either.
spec fn entry_right(ps: Seq<Ivl>, k: ContractData, o: OwnRead) -> bool {
    &&& o.event < k.events@.len() && o.view.cells@.len() == 1
    &&& {
        let b = o.view.cells@[0].buffer.0;
        &&& written_here(ps, k.events@[o.event as int], o.view.den())
        &&& rests_on_none(k, b) && names_one(ps, k, o, b)
        &&& o.why is ChangesNothing ==> leaves_none(k, b)
    }
}

/// **The contract `k`, whose parameters lie in `ps`, with the named reads `own`**: each cell that
/// an event reads is told, each word that one goes by and each fact that one leaves is about what
/// was written, and each name is right.
pub closed spec fn reads_told(ps: Seq<Ivl>, k: ContractData, own: Seq<OwnRead>) -> bool {
    &&& forall|n: int| 0 <= n < k.events@.len() ==> #[trigger] event_told(ps, k, own, n)
    &&& forall|n: int| 0 <= n < k.events@.len() ==> #[trigger] words_told(k, n)
    &&& forall|n: int| 0 <= n < k.events@.len() ==> #[trigger] left_told(k, n)
    &&& forall|i: int| 0 <= i < own.len() ==> entry_right(ps, k, #[trigger] own[i])
}

/// **The declaration `x` has no read of its own buffers that nobody wrote and nobody named.**
pub closed spec fn reads_named(x: DeclaredKernel) -> bool {
    reads_told(x.params@, x.contract, x.own_reads@)
}

// ---------------------------------------------------------------- Causes
/// Where a declaration reads, or names, what it must not (`reads_told`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OldRead {
    /// The event of the contract.
    pub event: u64,
    /// The buffer, by its number in the contract.
    pub buffer: u64,
    /// The cause, one of those below.
    pub cause: &'static str,
}

/// The event reads bytes that no earlier one is stated to write.
pub fn read_untold() -> &'static str {
    "a launch reads a buffer of its kernel where no launch before it, for which it waits, is stated to write, so it can find what another request left there: let a launch write these bytes first; or, if the kernel's source shows that no result hangs on them, name the read in the contract with `written_inside![..]` or `changes_nothing![..]` (`own_reads` of `DeclaredKernel`)"
}

/// Events before it, for which it waits, are stated to write into the buffer, and their writes are
/// not shown to hold all that the event reads.
pub fn read_not_held() -> &'static str {
    "a launch reads a buffer of its kernel into which a launch before it, for which it waits, is stated to write, and no writes there, under no condition and at a fixed place, are shown to hold together all that it reads, so it can find in the rest what another request left: state the read in the same blocks as the writes, one view for each, or let a launch write the rest first; or, if the kernel's source shows that no result hangs on the rest, name the read in the contract with `written_inside![..]` or `changes_nothing![..]` (`own_reads` of `DeclaredKernel`)"
}

/// The event goes by, or asks a fact about, words that no event before it is stated to write.
pub fn word_untold() -> &'static str {
    "a launch goes by words of a buffer of its kernel, and no launch before it, for which it waits, is stated to write there: let an earlier launch write them, or ask a fact of them at the first launch, so that the plan has to fill them"
}

/// The event leaves a fact about words that no event up to it is stated to write.
pub fn fact_untold() -> &'static str {
    "a launch leaves a fact about the words of a buffer that no launch up to it is stated to write: state the write, or ask the fact of who runs the kernel"
}

/// The entry is no one cell of an event of the contract.
pub fn name_of_no_read() -> &'static str {
    "a contract names a read of its own scratch that is not one cell of one of its launches"
}

/// The event of the entry is not stated to write these bytes itself.
pub fn named_not_written() -> &'static str {
    "a contract names a read of its own scratch where the same launch is not stated to write: a name is for what one launch both writes and reads"
}

/// An input, an output, an asked fact or a place rests on the buffer of the entry.
pub fn named_rested_on() -> &'static str {
    "a contract names a read of a buffer on which a value, a fact that a launch asks, or the place of a view rests: only a buffer that is the kernel's own alone has such a name"
}

/// A fact is left about a buffer whose bytes change nothing.
pub fn named_and_left() -> &'static str {
    "a contract says with `changes_nothing![..]` that the bytes of a buffer change no result, and leaves a fact about them"
}

/// The entry names a read that needs no name.
pub fn name_not_needed() -> &'static str {
    "a contract names a read of its own scratch that needs no name: no launch is stated to read there, or an earlier one is stated to write it; take the name away"
}

// ---------------------------------------------------------------- The check
/// The view `v` with the one cell `c`, for `check_lies_in`.
fn one_cell(v: &ViewData, c: &CellData) -> (r: ViewData)
    ensures
        r.den() == at_cell(*v, *c),
{
    let mut cells: Vec<CellData> = Vec::with_capacity(1);
    let one = CellData { buffer: c.buffer, offset: copy_affine(&c.offset), width: c.width };
    cells.push(one);
    let r = ViewData {
        rank: v.rank,
        bounds: copy_linears(&v.bounds),
        guards: copy_affines(&v.guards),
        cells,
        write_units: Vec::new(),
        codec: v.codec,
        lane: copy_linear(&v.lane),
    };
    proof {
        reveal(ViewData::den);
        assert(cells_den(r.cells@) =~= seq![c.den()]);
        assert(cells_den(r.write_units@) =~= Seq::empty());
    }
    r
}

/// Whether an event before `n`, for which `n` waits, is shown to write the bytes of `r`, a view of
/// one cell.
fn check_written_earlier(ps: &Vec<Ivl>, es: &Vec<EventData>, n: usize, r: &ViewData) -> (yes: bool)
    requires
        n < es@.len() && r.cells@.len() == 1,
    ensures
        yes ==> written_earlier(ps@, es@, n as int, r.den()),
{
    for m in 0..n
        invariant
            n < es@.len() && r.cells@.len() == 1,
    {
        if !waits(&es[n], m) {
            continue;
        }
        let writes = &es[m].writes;
        for i in 0..writes.len()
            invariant
                m < n < es@.len() && r.cells@.len() == 1,
                waited(es@[n as int], m as int),
                *writes == es@[m as int].writes,
        {
            let w = &writes[i];
            if !w.guards.is_empty() {
                continue;
            }
            for c in 0..w.write_units.len()
                invariant
                    m < n < es@.len() && r.cells@.len() == 1,
                    waited(es@[n as int], m as int),
                    *writes == es@[m as int].writes && i < writes@.len() && *w == writes@[i as int],
                    w.guards@.len() == 0,
            {
                let unit = &w.write_units[c];
                if unit.buffer.0 == r.cells[0].buffer.0 && unit.offset.words.is_empty()
                    && check_lies_in(ps, r, &one_cell(w, unit)) {
                    assert(unit_covers(ps@, es@, r.den(), (m as int, i as int, c as int)));
                    return true;
                }
            }
        }
    }
    false
}

/// Whether the events before `n`, for which `n` waits, are shown to write the bytes of `r`, a view
/// of one cell: one of their writes, or several together.
fn check_written_before(ps: &Vec<Ivl>, es: &Vec<EventData>, n: usize, r: &ViewData) -> (yes: bool)
    requires
        n < es@.len() && r.cells@.len() == 1,
    ensures
        yes ==> written_earlier(ps@, es@, n as int, r.den()) || written_together(
            ps@,
            es@,
            n as int,
            r.den(),
        ),
{
    check_written_earlier(ps, es, n, r) || check_written_together(ps, es, n, r)
}

/// Why a read of event `n` in buffer `b` is not told.
fn why_untold(es: &Vec<EventData>, n: usize, b: u64) -> (why: &'static str)
    requires
        n < es@.len(),
{
    for m in 0..n
        invariant
            n < es@.len(),
    {
        if waits(&es[n], m) && stores(&es[m], b) {
            return read_not_held();
        }
    }
    read_untold()
}

/// Whether event `e` is shown to write the bytes of `r` itself, a view of one cell.
fn check_written_here(ps: &Vec<Ivl>, e: &EventData, r: &ViewData) -> (yes: bool)
    requires
        r.cells@.len() == 1,
    ensures
        yes ==> written_here(ps@, *e, r.den()),
{
    for i in 0..e.writes.len()
        invariant
            r.cells@.len() == 1,
    {
        let w = &e.writes[i];
        for c in 0..w.write_units.len()
            invariant
                r.cells@.len() == 1 && i < e.writes@.len() && *w == e.writes@[i as int],
        {
            let unit = &w.write_units[c];
            if unit.buffer.0 == r.cells[0].buffer.0 && check_lies_in(ps, r, &one_cell(w, unit)) {
                assert(e.writes@[i as int].write_units@[c as int] == *unit);
                return true;
            }
        }
    }
    false
}

/// Computes `reads_input`.
fn check_reads_input(k: &ContractData, e: &EventData) -> (r: bool)
    ensures
        r == reads_input(*k, *e),
{
    for i in 0..e.reads.len()
        invariant
            forall|x: int, c: int|
                0 <= x < i && 0 <= c < e.reads@[x].cells@.len() ==> !is_input(
                    *k,
                    (#[trigger] e.reads@[x].cells@[c]).buffer.0,
                ),
    {
        let v = &e.reads[i];
        for c in 0..v.cells.len()
            invariant
                i < e.reads@.len() && *v == e.reads@[i as int],
                forall|x: int, c: int|
                    0 <= x < i && 0 <= c < e.reads@[x].cells@.len() ==> !is_input(
                        *k,
                        (#[trigger] e.reads@[x].cells@[c]).buffer.0,
                    ),
                forall|x: int| 0 <= x < c ==> !is_input(*k, (#[trigger] v.cells@[x]).buffer.0),
        {
            if check_is_input(k, v.cells[c].buffer.0) {
                assert(is_input(*k, e.reads@[i as int].cells@[c as int].buffer.0));
                return true;
            }
        }
    }
    false
}

/// Computes `sends_nothing`.
fn check_sends_nothing(k: &ContractData, n: usize, b: u64) -> (r: bool)
    requires
        n < k.events@.len(),
    ensures
        r == sends_nothing(*k, n as int, b),
{
    let e = &k.events[n];
    check_is_collective(e) && !check_is_input(k, b) && check_cells_alone(e, b) && check_reads_input(
        k,
        e,
    )
}

/// Whether cell `c` of the read `v` of event `n` is told.
fn check_read_told(
    ps: &Vec<Ivl>,
    k: &ContractData,
    own: &Vec<OwnRead>,
    n: usize,
    v: &ViewData,
    c: usize,
) -> (yes: bool)
    requires
        n < k.events@.len() && c < v.cells@.len(),
    ensures
        yes ==> read_told(ps@, *k, own@, n as int, *v, c as int),
{
    let b = v.cells[c].buffer.0;
    if check_is_named(k, b) || check_sends_nothing(k, n, b) {
        return true;
    }
    let r = one_cell(v, &v.cells[c]);
    proof {
        lemma_one(r, *v, v.cells@[c as int]);
    }
    if check_written_before(ps, &k.events, n, &r) {
        return true;
    }
    for i in 0..own.len()
        invariant
            n < k.events@.len() && c < v.cells@.len(),
            r.den() == at_cell(*v, v.cells@[c as int]),
    {
        if own[i].event == n as u64 && check_lies_in(ps, &r, &own[i].view) {
            assert(names(ps@, own@[i as int], n as int, r.den()));
            return true;
        }
    }
    false
}

/// A view that means one cell has one.
proof fn lemma_one(r: ViewData, v: ViewData, c: CellData)
    requires
        r.den() == at_cell(v, c),
    ensures
        r.cells@.len() == 1,
{
    reveal(ViewData::den);
    assert(r.den().cells.len() == r.cells@.len());
}

/// The lists `goes` and `left` of an event's words make up what `words_told` and `left_told` ask.
proof fn lemma_lists_told(k: ContractData, n: int, goes: Seq<u64>, left: Seq<u64>)
    requires
        forall|b: u64| #[trigger] goes.contains(b) <==> starts_with(k.events@[n], b),
        forall|b: u64| #[trigger] left.contains(b) <==> leaves_word(k.events@[n], b),
        forall|x: int|
            0 <= x < goes.len() ==> is_named(k, #[trigger] goes[x]) || (waits_for(
                k.events@,
                n,
                goes[x],
            ) && stored_till(k.events@, n, goes[x])),
        forall|x: int|
            0 <= x < left.len() ==> is_named(k, #[trigger] left[x]) || stored_till(
                k.events@,
                n + 1,
                left[x],
            ),
    ensures
        words_told(k, n) && left_told(k, n),
{
    assert forall|b: u64| #[trigger] starts_with(k.events@[n], b) implies is_named(k, b) || (
    waits_for(k.events@, n, b) && stored_till(k.events@, n, b)) by {
        assert(goes.contains(b));
    }
    assert forall|b: u64| #[trigger] leaves_word(k.events@[n], b) implies is_named(k, b)
        || stored_till(k.events@, n + 1, b) by {
        assert(left.contains(b));
    }
}

/// Holds the reads of event `n`.
fn check_event_reads(ps: &Vec<Ivl>, k: &ContractData, own: &Vec<OwnRead>, n: usize) -> (r: Result<
    (),
    OldRead,
>)
    requires
        n < k.events@.len(),
    ensures
        r is Ok ==> event_told(ps@, *k, own@, n as int),
{
    let e = &k.events[n];
    for i in 0..e.reads.len()
        invariant
            n < k.events@.len() && *e == k.events@[n as int],
            forall|x: int, c: int|
                0 <= x < i && 0 <= c < e.reads@[x].cells@.len() ==> #[trigger] read_told(
                    ps@,
                    *k,
                    own@,
                    n as int,
                    e.reads@[x],
                    c,
                ),
    {
        let v = &e.reads[i];
        for c in 0..v.cells.len()
            invariant
                n < k.events@.len() && *e == k.events@[n as int],
                i < e.reads@.len() && *v == e.reads@[i as int],
                forall|x: int| 0 <= x < c ==> #[trigger] read_told(ps@, *k, own@, n as int, *v, x),
        {
            if !check_read_told(ps, k, own, n, v, c) {
                let buffer = v.cells[c].buffer.0;
                let cause = why_untold(&k.events, n, buffer);
                return Err(OldRead { event: n as u64, buffer, cause });
            }
        }
    }
    Ok(())
}

/// Holds the words that event `n` goes by, and those of which it leaves a fact.
fn check_event_words(k: &ContractData, n: usize) -> (r: Result<(), OldRead>)
    requires
        n < k.events@.len(),
    ensures
        r is Ok ==> left_told(*k, n as int) && words_told(*k, n as int),
{
    let e = &k.events[n];
    let goes = started_with(e);
    for i in 0..goes.len()
        invariant
            n < k.events@.len() && *e == k.events@[n as int],
            forall|x: int|
                0 <= x < i ==> is_named(*k, #[trigger] goes@[x]) || (waits_for(
                    k.events@,
                    n as int,
                    goes@[x],
                ) && stored_till(k.events@, n as int, goes@[x])),
    {
        let b = goes[i];
        if !check_is_named(k, b) && !(check_waits_for(&k.events, n, b).is_none()
            && check_stored_till(&k.events, n, b)) {
            return Err(OldRead { event: n as u64, buffer: b, cause: word_untold() });
        }
    }
    assert(k.events@.len() == k.events.len());
    let left = left_words(e);
    for i in 0..left.len()
        invariant
            n < k.events@.len() == k.events.len() && *e == k.events@[n as int],
            forall|x: int|
                0 <= x < i ==> is_named(*k, #[trigger] left@[x]) || stored_till(
                    k.events@,
                    n + 1,
                    left@[x],
                ),
    {
        let b = left[i];
        if !check_is_named(k, b) && !check_stored_till(&k.events, n + 1, b) {
            return Err(OldRead { event: n as u64, buffer: b, cause: fact_untold() });
        }
    }
    proof {
        lemma_lists_told(*k, n as int, goes@, left@);
    }
    Ok(())
}

/// Whether a view has a cell in buffer `b`, or goes by a word of it.
fn check_touches(v: &ViewData, b: u64) -> (r: bool)
    ensures
        r == (has_cell(*v, b) || goes_by(*v, b)),
{
    check_has_cell(v, b) || check_goes_by(v, b)
}

/// Whether nothing of `k` rests on buffer `b`.
fn check_rests_on_none(k: &ContractData, b: u64) -> (r: bool)
    ensures
        r ==> rests_on_none(*k, b),
{
    for i in 0..k.inputs.len()
        invariant
            forall|x: int|
                0 <= x < i ==> !has_cell((#[trigger] k.inputs@[x]).view, b) && !goes_by(
                    k.inputs@[x].view,
                    b,
                ),
    {
        if check_touches(&k.inputs[i].view, b) {
            return false;
        }
    }
    for i in 0..k.outputs.len()
        invariant
            forall|x: int|
                0 <= x < i ==> !has_cell((#[trigger] k.outputs@[x]).view, b) && !goes_by(
                    k.outputs@[x].view,
                    b,
                ),
    {
        if check_touches(&k.outputs[i].view, b) {
            return false;
        }
    }
    for n in 0..k.events.len()
        invariant
            forall|x: int| 0 <= x < n ==> !starts_with(#[trigger] k.events@[x], b),
    {
        if lists(&started_with(&k.events[n]), b) {
            return false;
        }
    }
    true
}

/// Whether no event of `k` leaves a fact about a word of buffer `b`.
fn check_leaves_none(k: &ContractData, b: u64) -> (r: bool)
    ensures
        r ==> leaves_none(*k, b),
{
    for n in 0..k.events.len()
        invariant
            forall|x: int| 0 <= x < n ==> !leaves_word(#[trigger] k.events@[x], b),
    {
        if lists(&left_words(&k.events[n]), b) {
            return false;
        }
    }
    true
}

/// Whether entry `o`, of buffer `b`, names a read that is refused without it.
fn check_names_one(ps: &Vec<Ivl>, k: &ContractData, o: &OwnRead, b: u64) -> (r: bool)
    requires
        o.event < k.events@.len() && o.view.cells@.len() == 1,
    ensures
        r ==> names_one(ps@, *k, *o, b),
{
    assert(k.events@.len() == k.events.len());
    let n = o.event as usize;
    if check_is_named(k, b) || check_sends_nothing(k, n, b) {
        return false;
    }
    let reads = &k.events[n].reads;
    for i in 0..reads.len()
        invariant
            n == o.event && n < k.events@.len() && *reads == k.events@[n as int].reads,
            !is_named(*k, b) && !sends_nothing(*k, n as int, b),
    {
        let v = &reads[i];
        for c in 0..v.cells.len()
            invariant
                n == o.event && n < k.events@.len() && *reads == k.events@[n as int].reads,
                !is_named(*k, b) && !sends_nothing(*k, n as int, b),
                i < reads@.len() && *v == reads@[i as int],
        {
            if v.cells[c].buffer.0 != b {
                continue;
            }
            let r = one_cell(v, &v.cells[c]);
            proof {
                lemma_one(r, *v, v.cells@[c as int]);
            }
            if check_lies_in(ps, &r, &o.view) && !check_written_before(ps, &k.events, n, &r) {
                assert(k.events@[n as int].reads@[i as int].cells@[c as int] == v.cells@[c as int]);
                return true;
            }
        }
    }
    false
}

/// Holds one entry: why it is wrong.
fn check_entry(ps: &Vec<Ivl>, k: &ContractData, o: &OwnRead) -> (r: Result<(), OldRead>)
    ensures
        r is Ok ==> entry_right(ps@, *k, *o),
{
    let (event, events) = (o.event, k.events.len());
    if event >= events as u64 || o.view.cells.len() != 1 {
        return Err(OldRead { event, buffer: 0, cause: name_of_no_read() });
    }
    let buffer = o.view.cells[0].buffer.0;
    if !check_rests_on_none(k, buffer) {
        return Err(OldRead { event, buffer, cause: named_rested_on() });
    }
    if !check_written_here(ps, &k.events[event as usize], &o.view) {
        return Err(OldRead { event, buffer, cause: named_not_written() });
    }
    if matches!(o.why, OwnReadWhy::ChangesNothing) && !check_leaves_none(k, buffer) {
        return Err(OldRead { event, buffer, cause: named_and_left() });
    }
    if !check_names_one(ps, k, o, buffer) {
        return Err(OldRead { event, buffer, cause: name_not_needed() });
    }
    Ok(())
}

/// **Holds the contract `k`, whose parameters lie in `ps`, to what it reads of its own buffers**
/// (`reads_told`), with the reads `own` that it names.
///
/// # Errors
/// The first name that is wrong, or else the first read or left fact that nobody told.
pub fn check_reads_told(ps: &Vec<Ivl>, k: &ContractData, own: &Vec<OwnRead>) -> (r: Result<
    (),
    OldRead,
>)
    ensures
        r is Ok ==> reads_told(ps@, *k, own@),
{
    for i in 0..own.len()
        invariant
            forall|x: int| 0 <= x < i ==> entry_right(ps@, *k, #[trigger] own@[x]),
    {
        check_entry(ps, k, &own[i])?;
    }
    for n in 0..k.events.len()
        invariant
            forall|x: int| 0 <= x < n ==> #[trigger] event_told(ps@, *k, own@, x),
            forall|x: int| 0 <= x < n ==> #[trigger] words_told(*k, x),
            forall|x: int| 0 <= x < n ==> #[trigger] left_told(*k, x),
    {
        check_event_reads(ps, k, own, n)?;
        check_event_words(k, n)?;
    }
    Ok(())
}

/// Holds the declaration `x` to it (`reads_named`).
///
/// # Errors
/// As [`check_reads_told`].
pub fn check_reads_named(x: &DeclaredKernel) -> (r: Result<(), OldRead>)
    ensures
        r is Ok ==> reads_named(*x),
{
    check_reads_told(&x.params, &x.contract, &x.own_reads)
}

} // verus!

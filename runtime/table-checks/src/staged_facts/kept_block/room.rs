//! **Whether the batched requests have room in the plan's tables**, asked once for each step of a
//! few numbers ([`has_room`]): how many batched requests, tokens and outputs there are, how long
//! the longest request is, and how large the stores are.
//!
//! No page and no unit is looked at. Their owners promise that each lies in its store
//! (`owned_rows`), so it is enough to compare the size of a store with the words of a table. Two
//! things still need a look at each batched request: a list of blocks, whose length depends on each
//! request's own tokens, and the units of requests that leave a state after each token, which
//! nobody promises.
use super::block::{BlockColumn, ColumnContent};
use super::entries::{count_all, EntryList};
use super::step_words::StepWord;
#[cfg(verus_keep_ghost)]
use super::{
    block::room_in,
    cells::{request_room, step_room},
    tables_written::all_room,
    units::{holds, word_of_read, reads_fit, units_fit},
    windows::listed_room,
};
use super::aux_inputs::aux_inputs_have_room;
use super::beside::beside_has_room;
use super::feed::feed_has_room;
use super::lists::list_has_room;
use super::rows::{check_word_fits, BatchSource};
use super::whole::whole_has_room;
use super::units::{one_cell, reads_have_room, units_have_room, ReadWord};
use super::super::owned_rows::{OwnedPages, OwnedStores};
use super::super::rows_most::BatchNumbers;
#[cfg(verus_keep_ghost)]
use super::super::{
    owned_rows::{
        no_ways, pages_owned, request_cells_owned, store_owned, units_owned, way_own, ways_owned,
    },
    record_cells::{lemma_next_tokens, lemma_no_more_tokens, tokens_before, BatchPages},
    record_states::{unit_at, state_read_at, SpecUnitWords},
    rows_most::most_of,
    written::{
        cell_laws::{cells_own, page_of, runs},
        cells::lemma_starts_rise,
        ways::way_cut,
    },
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_ir::terms::kind_eq;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::word::fits;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_u32_product;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// **What is known of the batched requests before their tables are asked**: their numbers, and what
/// the owners of the pages and units promise.
#[verifier::opaque]
pub open spec fn batch_known<R: BatchSource>(batch: &R, m: BatchNumbers, o: OwnedStores) -> bool {
    &&& batch.wf() && most_of(m, batch.batch()) && o.pages@.len() == batch.stores()
    &&& forall|e: int|
        0 <= e < batch.stores() ==> pages_owned(
            #[trigger] batch.pages(e),
            batch.batch(),
            o.pages@[e],
        )
    &&& o.units > 0 ==> forall|g: int|
        0 <= g < batch.unit_stores() && (#[trigger] batch.said(g)).reads.len() > 0 ==> store_owned(
            batch.said(g),
            batch.batch(),
            o.units as int,
        )
}

/// The numbers of the cells of a batched request's new tokens fit the column's words if those of
/// the whole pool do.
proof fn lemma_cells_room(u: BatchPages, batch: Batch, o: OwnedPages, s: int, kind: WordKindData)
    requires
        pages_owned(u, batch, o) && 0 <= s < batch.requests@.len(),
        o.pages * o.cells <= i64::MAX && fits(kind, o.pages * o.cells) && (kind == WordKindData::I32
            || kind == WordKindData::I64),
    ensures
        request_room(u, batch, s, o.cells as int, kind),
{
    reveal(pages_owned);
    let c = o.cells as int;
    assert(request_cells_owned(u, batch, o, s));
    assert forall|i: int| 0 <= i < batch.requests@[s].count implies #[trigger] step_room(
        u,
        batch,
        s,
        c,
        kind,
        i,
    ) by {
        assert(runs(batch, s, i));
        let unit = u.page_at(s, page_of(batch, c, s, i));
        assert(0 <= unit < o.pages) by {
            reveal(cells_own);
        }
        lemma_mul_inequality(unit + 1, o.pages as int, c);
        lemma_mul_is_distributive_add_other_way(c, unit, 1);
        lemma_mul_nonnegative(unit, c);
    }
    reveal(request_room);
}

/// The number of the first page that a batched request lists is at most the request's length before
/// the record.
proof fn lemma_first_room(u: BatchPages, batch: Batch, o: OwnedPages, s: int)
    requires
        pages_owned(u, batch, o) && 0 <= s < batch.requests@.len(),
    ensures
        o.cells * u.first_of(s) <= batch.requests@[s].old && 0 <= u.first_of(s)
            <= batch.requests@[s].old,
{
    reveal(pages_owned);
    assert(request_cells_owned(u, batch, o, s));
    lemma_mul_inequality(1, o.cells as int, u.first_of(s));
    lemma_mul_basics(u.first_of(s));
    lemma_mul_is_commutative(o.cells as int, u.first_of(s));
}

/// Whether the number of every cell in the pool, `pages` pages of `cells` cells, fits a word of
/// kind `kind`.
fn pool_fits(o: &OwnedPages, kind: WordKindData) -> (r: bool)
    ensures
        r ==> o.pages * o.cells <= i64::MAX && fits(kind, o.pages * o.cells) && (kind
            == WordKindData::I32 || kind == WordKindData::I64),
{
    proof {
        lemma_u32_product(o.pages, o.cells);
    }
    let all = o.pages as u64 * o.cells as u64;
    matches!(kind, WordKindData::I32 | WordKindData::I64) && all <= i64::MAX as u64
        && check_word_fits(kind, all as i64)
}

/// Whether the units that the batched requests read and write in store `g`, one written by each,
/// fit words of kind `kind`. They do if the store's last unit does.
fn units_fit_all<R: BatchSource>(
    batch: &R,
    g: usize,
    units: usize,
    kind: WordKindData,
    Ghost(w): Ghost<ReadWord>,
) -> (r: bool)
    requires
        g < batch.unit_stores() && units > 0 && units_owned(
            batch.said(g as int),
            batch.batch(),
            units as int,
        ),
    ensures
        r ==> reads_fit(batch.said(g as int).reads, w, kind) && units_fit(
            batch.said(g as int).writes,
            kind,
        ),
        batch.said(g as int).reads.len() == batch.batch().requests@.len() == batch.said(
            g as int,
        ).writes.len(),
        forall|s: int| (#[trigger] state_read_at(batch.said(g as int).reads, s)).1 == 0,
{
    let fits_all = units <= i64::MAX as usize && check_word_fits(kind, units as i64);
    proof {
        reveal(units_owned);
        reveal(reads_fit);
        reveal(units_fit);
        let said = batch.said(g as int);
        assert forall|s: int| (#[trigger] state_read_at(said.reads, s)).1 == 0 by {
            if 0 <= s < said.reads.len() {
                assert(said.reads[s].cell == 0);
            }
        }
        if fits_all {
            assert forall|r: int| 0 <= r < said.reads.len() implies holds(
                kind,
                word_of_read(#[trigger] state_read_at(said.reads, r), w),
            ) by {
                assert(1 <= said.reads[r].from < units && said.reads[r].cell == 0);
            }
            assert forall|i: int| 0 <= i < said.writes.len() implies holds(
                kind,
                #[trigger] unit_at(said.writes, i),
            ) by {
                assert(1 <= said.writes[i] < units);
            }
        }
    }
    fits_all
}

/// The same for a store in which each batched request writes two units, with 0 where it leaves no
/// mid-prompt state.
fn ways_fit_all<R: BatchSource>(
    source: &R,
    g: usize,
    units: usize,
    kind: WordKindData,
    Ghost(w): Ghost<ReadWord>,
) -> (r: bool)
    requires
        g < source.unit_stores() && units > 0 && ways_owned(
            source.said(g as int),
            source.batch(),
            units as int,
        ),
    ensures
        r ==> reads_fit(source.said(g as int).reads, w, kind) && units_fit(
            source.said(g as int).writes,
            kind,
        ),
        source.said(g as int).reads.len() == source.batch().requests@.len() && source.said(
            g as int,
        ).writes.len() == source.batch().requests@.len() * 2,
        forall|s: int| (#[trigger] state_read_at(source.said(g as int).reads, s)).1 == 0,
        forall|s: int|
            0 <= s < source.batch().requests@.len() ==> (
            #[trigger] source.batch().requests@[s]).way is Some,
{
    let fits_all = units <= i64::MAX as usize && check_word_fits(kind, units as i64);
    proof {
        reveal(ways_owned);
        reveal(reads_fit);
        reveal(units_fit);
        let (said, batch) = (source.said(g as int), source.batch());
        assert forall|s: int| (#[trigger] state_read_at(said.reads, s)).1 == 0 by {
            if 0 <= s < said.reads.len() {
                assert(said.reads[s].cell == 0);
            }
        }
        assert forall|s: int| 0 <= s < batch.requests@.len() implies (
        #[trigger] batch.requests@[s]).way is Some by {
            assert(way_own(said, batch, units as int, s));
        }
        if fits_all {
            assert forall|r: int| 0 <= r < said.reads.len() implies holds(
                kind,
                word_of_read(#[trigger] state_read_at(said.reads, r), w),
            ) by {
                assert(1 <= said.reads[r].from < units && said.reads[r].cell == 0);
            }
            assert forall|i: int| 0 <= i < said.writes.len() implies holds(
                kind,
                #[trigger] unit_at(said.writes, i),
            ) by {
                let b = i / 2;
                assert(i == b * 2 || i == b * 2 + 1);
                assert(way_own(said, batch, units as int, b));
            }
        }
    }
    fits_all
}

/// No word of the table of cuts is larger than the number of tokens in the record.
proof fn lemma_cuts_room(said: SpecUnitWords, batch: Batch, units: int, kind: WordKindData)
    requires
        ways_owned(said, batch, units) && tokens_before(batch, batch.requests@.len() as int)
            <= i32::MAX && fits(kind, i32::MAX as int),
    ensures
        units_fit(said.cuts, kind),
{
    reveal(units_fit);
    reveal(ways_owned);
    let n = batch.requests@.len() as int;
    assert forall|i: int| 0 <= i < said.cuts.len() implies holds(
        kind,
        #[trigger] unit_at(said.cuts, i),
    ) by {
        lemma_starts_rise(batch, 0, n);
        if i > 0 {
            assert(way_cut(said, batch, i - 1));
            if i - 1 < n {
                assert(way_own(said, batch, units, i - 1));
                lemma_next_tokens(batch, i - 1);
                lemma_starts_rise(batch, 0, i - 1);
                lemma_starts_rise(batch, i, n);
            } else {
                lemma_no_more_tokens(batch, i - 1);
            }
        }
        assert(0 <= said.cuts[i] <= i32::MAX);
    }
}

/// Whether the batched requests have room in a table of what they read in a store of units, or of
/// the units that they write there.
fn units_have_place<R: BatchSource>(
    source: &R,
    t: &BlockColumn,
    m: &BatchNumbers,
    o: &OwnedStores<'_>,
) -> (r: bool)
    requires
        batch_known(source, *m, *o) && m.steps <= i32::MAX,
    ensures
        r ==> room_in(*t, source),
{
    let n = m.requests;
    proof {
        reveal(batch_known);
        reveal(most_of);
        reveal(room_in);
    }
    match t.what {
        ColumnContent::Read(g, w) => {
            if g >= source.unit_store_count() || n > t.at.n {
                return false;
            }
            let reads = source.reads_of(g);
            if o.units > 0 && n > 0 && reads.len() == n {
                return if source.request_cuts(g).is_empty() {
                    units_fit_all(source, g, o.units, t.at.kind, Ghost(w))
                } else {
                    ways_fit_all(source, g, o.units, t.at.kind, Ghost(w))
                };
            }
            // Batched requests that leave a state after each token: nobody promises their units.

            reads.len() == n && reads_have_room(reads, w, t.at.kind)
        },
        ColumnContent::Unit(g, x) => {
            if g >= source.unit_store_count() || (x.one_step && n > 0 && (m.count > 1 || m.least
                < 1)) {
                return false;
            }
            let (reads, units) = (source.reads_of(g), source.units_written_in(g));
            if o.units > 0 && n > 0 && reads.len() == n {
                if x.keeps != 1 || !source.request_cuts(g).is_empty() || n > t.at.n {
                    return false;
                }
                proof {
                    let (said, batch) = (source.said(g as int), source.batch());
                    assert(store_owned(said, batch, o.units as int) && said.cuts.len() == 0);
                    assert forall|s: int| 0 <= s < n implies (
                    #[trigger] batch.requests@[s]).way is None by {
                        reveal(no_ways);
                    }
                    lemma_mul_basics(n as int);
                }
                return units_fit_all(source, g, o.units, t.at.kind, Ghost(ReadWord::From));
            }
            let Some(places) = n.checked_mul(x.keeps as usize) else { return false };
            reads.len() == n && units.len() == places && places <= t.at.n && units_have_room(
                units,
                t.at.kind,
            ) && (!x.one_cell || one_cell(reads)) && no_mid_prompt_state(source)
        },
        _ => false,
    }
}

/// The same for a table that only a store of mid-prompt states has: one part of the written units,
/// or the cuts.
fn ways_have_place<R: BatchSource>(
    batch: &R,
    t: &BlockColumn,
    m: &BatchNumbers,
    o: &OwnedStores<'_>,
) -> (r: bool)
    requires
        batch_known(batch, *m, *o) && m.steps <= i32::MAX,
    ensures
        r ==> room_in(*t, batch),
{
    let n = m.requests;
    proof {
        reveal(batch_known);
        reveal(most_of);
        reveal(room_in);
    }
    match t.what {
        ColumnContent::Part(g, x, j) => {
            // The owner of the units gives them, or the plan has no such batched requests.
            g < batch.unit_store_count() && o.units > 0 && !batch.reads_of(g).is_empty()
                && !batch.request_cuts(g).is_empty() && n <= t.at.n && x.keeps == 2 && j < 2 && !(
            x.one_step && n > 0 && (m.count > 1 || m.least < 1)) && ways_fit_all(
                batch,
                g,
                o.units,
                t.at.kind,
                Ghost(ReadWord::From),
            )
        },
        ColumnContent::Cut(g, words) => {
            let there = g < batch.unit_store_count() && o.units > 0 && !batch.reads_of(g).is_empty()
                && words > 0 && batch.request_cuts(g).len() == words && words == t.at.n
                && check_word_fits(t.at.kind, i32::MAX as i64);
            proof {
                if there {
                    lemma_cuts_room(batch.said(g as int), batch.batch(), o.units as int, t.at.kind);
                }
            }
            there
        },
        _ => false,
    }
}

/// Whether words of `kind` may be below 0.
fn is_signed(kind: &WordKindData) -> (r: bool)
    ensures
        r == (kind is I32 || kind is I64),
{
    matches!(kind, WordKindData::I32 | WordKindData::I64)
}

/// `table_has_room`, of a table that goes by the numbers of the batch alone.
fn numbers_have_room<R: BatchSource>(
    batch: &R,
    t: &BlockColumn,
    m: &BatchNumbers,
    o: &OwnedStores<'_>,
) -> (r: bool)
    requires
        batch_known(batch, *m, *o) && m.steps <= i32::MAX && m.end <= i32::MAX,
        t.what is ByStep || t.what is Entries,
    ensures
        r ==> room_in(*t, batch),
{
    let total = m.steps;
    proof {
        reveal(batch_known);
        reveal(most_of);
        reveal(room_in);
    }
    match t.what {
        ColumnContent::ByStep(w) => total <= t.at.n && match w {
            StepWord::Low(_) | StepWord::Had(_) => true,
            StepWord::Closed(block) => block > 0,
            StepWord::Nth(block) => block > 0 && is_signed(&t.at.kind),
            StepWord::Front(rows, _) => rows > 0 && is_signed(&t.at.kind),
            StepWord::Seat(rows, small, groups) => rows > 0 && small > 0 && is_signed(&t.at.kind)
                && groups as u64 + total as u64 <= i32::MAX as u64,
        },
        ColumnContent::Entries(l, words) => {
            let cut = match l {
                EntryList::Closing(k) => k > 0,
                EntryList::Groups(k, small) => k > 0 && small > 0,
                EntryList::Small(_) => true,
            };
            cut && is_signed(&t.at.kind) && words == t.at.n && count_all(l, batch) <= t.at.n
        },
        _ => false,
    }
}

/// Whether the batched requests have room in table `t`.
fn table_has_room<R: BatchSource>(
    batch: &R,
    t: &BlockColumn,
    m: &BatchNumbers,
    o: &OwnedStores<'_>,
) -> (r: bool)
    requires
        batch_known(batch, *m, *o) && m.steps <= i32::MAX && m.end <= i32::MAX,
    ensures
        r ==> room_in(*t, batch),
{
    let (n, total, outputs) = (m.requests, m.steps, m.outputs);
    proof {
        reveal(batch_known);
        reveal(most_of);
        reveal(room_in);
    }
    match t.what {
        ColumnContent::Starts => n < t.at.n,
        ColumnContent::Lens => n <= t.at.n,
        ColumnContent::ClosedBefore(block) => block > 0 && n <= t.at.n,
        ColumnContent::Firsts(e) => {
            let there = e < o.pages.len() && n <= t.at.n;
            proof {
                if there {
                    assert forall|s: int| 0 <= s < n implies #[trigger] batch.pages(
                        e as int,
                    ).first_of(s) <= i32::MAX by {
                        lemma_first_room(
                            batch.pages(e as int),
                            batch.batch(),
                            o.pages@[e as int],
                            s,
                        );
                    }
                }
            }
            there
        },
        ColumnContent::Slots(e, cells) => {
            if e >= o.pages.len() || total > t.at.n || o.pages[e].cells != cells || !pool_fits(
                &o.pages[e],
                t.at.kind,
            ) {
                return false;
            }
            proof {
                assert(cells > 0) by {
                    reveal(pages_owned);
                    assert(pages_owned(batch.pages(e as int), batch.batch(), o.pages@[e as int]));
                }
                assert forall|s: int| 0 <= s < n implies #[trigger] request_room(
                    batch.pages(e as int),
                    batch.batch(),
                    s,
                    cells as int,
                    t.at.kind,
                ) by {
                    lemma_cells_room(
                        batch.pages(e as int),
                        batch.batch(),
                        o.pages@[e as int],
                        s,
                        t.at.kind,
                    );
                }
            }
            true
        },
        ColumnContent::Picks => outputs <= t.at.n,
        ColumnContent::List(x, l) => list_has_room(&t.at, &x, &l, batch),
        ColumnContent::Whole(x, k) => whole_has_room(&t.at, batch, x, k, m),
        ColumnContent::Beside(x) => beside_has_room(&t.at, &x, batch, total),
        ColumnContent::Leaf(x, picked, j) => {
            batch.gives_input(x, picked, j, t.at.kind) && (if picked {
                outputs
            } else {
                total
            }) <= t.at.n
        },
        ColumnContent::Read(_, _) | ColumnContent::Unit(_, _) => units_have_place(batch, t, m, o),
        ColumnContent::Part(_, _, _) | ColumnContent::Cut(_, _) => ways_have_place(batch, t, m, o),
        ColumnContent::Listed(e, cells) => {
            let there = e < o.pages.len() && n <= t.at.n && o.pages[e].cells == cells;
            proof {
                if there {
                    assert forall|s: int| 0 <= s < n implies #[trigger] listed_room(
                        batch.batch(),
                        batch.pages(e as int),
                        cells as int,
                        s,
                    ) by {
                        lemma_first_room(
                            batch.pages(e as int),
                            batch.batch(),
                            o.pages@[e as int],
                            s,
                        );
                    }
                }
            }
            there
        },
        ColumnContent::ByStep(_) | ColumnContent::Entries(_, _) => numbers_have_room(
            batch,
            t,
            m,
            o,
        ),
        ColumnContent::Feed(_) => kind_eq(&t.at.kind, &WordKindData::I32) && feed_has_room(
            &batch.feed(),
            total,
            t.at.n,
        ),
        ColumnContent::AuxiliaryInput(w) => kind_eq(&t.at.kind, &WordKindData::I32)
            && aux_inputs_have_room(batch.token_aux_inputs_exec(), w, total, t.at.n),
        ColumnContent::Groups(_, words) => kind_eq(&t.at.kind, &WordKindData::I32) && words
            == t.at.n && total > 0,
        ColumnContent::Word(_) => true,
    }
}

/// Whether no batched request leaves a mid-prompt state.
fn no_mid_prompt_state<R: BatchSource>(batch: &R) -> (r: bool)
    requires
        batch.wf(),
    ensures
        r ==> forall|s: int|
            0 <= s < batch.batch().requests@.len() ==> (
            #[trigger] batch.batch().requests@[s]).way is None,
{
    let n = batch.request_count();
    let mut s: usize = 0;
    while s < n
        invariant
            batch.wf() && n == batch.batch().requests@.len() && s <= n && forall|k: int|
                0 <= k < s ==> (#[trigger] batch.batch().requests@[k]).way is None,
        decreases n - s,
    {
        if batch.way(s).is_some() {
            return false;
        }
        s += 1;
    }
    true
}

/// The places of the first list of rows that has too few for the step, to name why it has no room.
pub fn list_without_room<R: BatchSource>(
    batch: &R,
    ts: &[BlockColumn],
    m: &BatchNumbers,
    o: &OwnedStores<'_>,
) -> (r: Option<usize>)
    requires
        batch_known(batch, *m, *o),
{
    if m.steps > i32::MAX as usize || m.end > i32::MAX as u64 {
        return None;
    }
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            batch_known(batch, *m, *o) && m.steps <= i32::MAX && m.end <= i32::MAX,
        decreases ts@.len() - i,
    {
        if let ColumnContent::Entries(_, places) = ts[i].what {
            if !numbers_have_room(batch, &ts[i], m, o) {
                return Some(places);
            }
        }
        i += 1;
    }
    None
}

/// **Whether every table has room for the batched requests**, except the one that is written late,
/// `late`. `m`: their numbers; `o`: the numbers that go with the owners' promise. No page and no
/// unit is looked at.
pub fn has_room<R: BatchSource>(
    batch: &R,
    ts: &[BlockColumn],
    late: usize,
    m: &BatchNumbers,
    o: &OwnedStores<'_>,
) -> (r: bool)
    requires
        batch_known(batch, *m, *o),
    ensures
        r ==> all_room(ts@, batch, late as int) && tokens_before(
            batch.batch(),
            batch.batch().requests@.len() as int,
        ) <= i32::MAX,
{
    proof {
        reveal(all_room);
        reveal(batch_known);
        reveal(most_of);
    }
    if m.steps > i32::MAX as usize || m.end > i32::MAX as u64 {
        return false;
    }
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            batch_known(batch, *m, *o) && m.steps <= i32::MAX && m.end <= i32::MAX && i
                <= ts@.len(),
            forall|k: int| 0 <= k < i && k != late ==> room_in(#[trigger] ts@[k], batch),
        decreases ts@.len() - i,
    {
        if i != late && !table_has_room(batch, &ts[i], m, o) {
            return false;
        }
        i += 1;
    }
    true
}

} // verus!

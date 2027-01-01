//! **Whether a step's batch fits its plan and meets its asks**, by the batch's own numbers
//! ([`step_checks`]). No word of a block is looked at.
//!
//! That no two steps write one cell, and that each batched request has a unit of its own, is the
//! promise of the owners of the pages and units (`owned_rows::batch_owned`). What is asked here are
//! numbers: how many batched requests and steps there are, how long the longest text is, and that
//! the plan was made for stores of the owner's size. Only in a store that keeps a unit after each
//! step are the units compared with one another (`many_give`), since no owner promises anything of
//! those.
use super::super::record_aux_inputs::{token_aux_inputs_supported, TokenAuxiliaryInput};
use super::super::owned_rows::{OwnedPages, OwnedStores};
use super::super::record_cells::{CellTables, BatchPages};
use super::super::rows_most::BatchNumbers;
use super::super::record_check::{find_request_without_output, InvocationPlaces};
use super::super::record_feed::TokenFeed;
use super::super::record_writer::PlanBlockWriter;
use super::cell_laws::CellPlan;
use super::lows::token_aux_inputs_match_batch_x;
use super::many::ManyPlan;
use super::plan::StepGives;
use super::plan_laws::PlanAsks;
use super::ways::IntermediateStatePlan;
use super::state_laws::StatePlan;
use super::window_laws::window_gives;
use super::super::record_states::{RequestStateRead, UnitWordsByStore};
#[cfg(verus_keep_ghost)]
use super::super::{
    owned_rows::{
        lemma_more_pages, pages_owned, request_cells_owned, batch_owned, store_owned, units_owned,
        way_own, ways_owned,
    },
    record_cells::{request_fits, tokens_before},
    rows_most::most_of,
    record_picks::output_count_before,
};
#[cfg(verus_keep_ghost)]
use super::{
    block::kept_of,
    cell_laws::{cells_given, counted},
    cells::cells_fit,
    plan::{batch_fits, store_fits},
    many::{is_short, many_given, request_asked, short_first, word_kept},
    plan_laws::{
        asks_fit, asks_ready, many_met, store_met, unit_met, way_asked, way_met, window_met,
    },
    state_laws::units_given,
    start_laws::{requests_run, requests_short},
    window_laws::window_given,
    ways::{way_given, way_ok, way_request},
};
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_page_entry;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_is_ordered, lemma_div_nonincreasing, lemma_fundamental_div_mod, lemma_mod_bound,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_upper_bound,
};
use vstd::prelude::*;

mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::super::record_uploads::UploadFault;
    use vstd::prelude::*;

    verus! {

/// Why a step is not written: the check that failed. A `row` is a batched request, a `store` a
/// store of the plan, a `leaf` a client leaf of its writer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepFault {
    /// The record is not one of batch tokens, or no batched request runs a step.
    NoStep,
    /// The plan was not opened for writing without a look at the block. No start lets such a
    /// plan through.
    Unopened,
    /// A fed token is the output of this step, which the host has not read, and the plan takes
    /// no token on the GPU.
    FromStep(usize),
    /// There are no parameters for the batch, or some of them do not count it.
    Params,
    /// This parameter is outside the plan's range for it.
    Range(usize),
    /// There are more batched requests, steps, outputs or stores than the plan has room for.
    Room,
    /// The step picks out more rows, groups or requests than the plan has places for in one of its
    /// lists (`EntryList`), which has so many. Who makes the batch keeps to the same number.
    Entries { places: usize },
    /// A record that has not given it back still has the plan's one block.
    Out,
    /// The plan takes tokens on the GPU, and the step does not say which, or keeps too many
    /// outputs for the plan.
    Feed,
    /// This batched request runs no step, and the plan needs one of each.
    Idle { batch_index: usize },
    /// This batched request runs more steps than the plan has places for units.
    Long { batch_index: usize },
    /// This batched request has a step without an output, and the plan needs an output from
    /// each step.
    NoOutput { batch_index: usize },
    /// A batch token reads an auxiliary input of a request, or is computed together with
    /// others, and the plan has no table that says which unit holds the input or where the
    /// group ends.
    NoAuxTables,
    /// The session tells of the batch tokens at other positions than the batch has them, or a
    /// group begins before the window of its last token.
    AuxPositions,
    /// This batched request is longer, or runs more steps, than the plan's facts allow for this
    /// store.
    Pages { store: usize, batch_index: usize },
    /// The unit that this batched request reads or writes is not one of the store's, or another
    /// one writes it, or units are missing where the plan keeps one after each step.
    Unit { store: usize, batch_index: usize },
    /// This batched request let a page go that it still reads, or its numbers are outside what
    /// the plan allows for a store that is read through a window.
    Window { store: usize, batch_index: usize },
    /// A value of this leaf is missing (no `row`), or this batched request's value is outside
    /// the range that the plan asks.
    Value { leaf: usize, batch_index: Option<usize> },
    /// This fact of an upload, which no law of the plan's tables gives, does not hold of the
    /// finished block.
    Fact(UploadFault),
}

} // verus!
}

pub use fault::StepFault;

impl StepFault {
    /// The batched request that is the reason; `None` if the step as a whole is.
    #[must_use]
    pub fn batch_index(self) -> Option<usize> {
        match self {
            StepFault::Idle { batch_index }
            | StepFault::Long { batch_index }
            | StepFault::NoOutput { batch_index }
            | StepFault::Pages { batch_index, .. }
            | StepFault::Unit { batch_index, .. }
            | StepFault::Window { batch_index, .. } => Some(batch_index),
            StepFault::Value { batch_index, .. } => batch_index,
            StepFault::NoStep
            | StepFault::Unopened
            | StepFault::FromStep(_)
            | StepFault::Params
            | StepFault::Range(_)
            | StepFault::Room
            | StepFault::Entries { .. }
            | StepFault::Out
            | StepFault::Feed
            | StepFault::NoAuxTables
            | StepFault::AuxPositions
            | StepFault::Fact(_) => None,
        }
    }
}

verus! {

/// One mark for each unit of a store. A unit is taken if its mark is the number of this round. The
/// marks stay from step to step, so no step has to clear them.
pub struct PageMarks {
    marks: Vec<u32>,
    round: u32,
}

impl PageMarks {
    /// Unit `u` is taken in this round.
    pub closed spec fn taken(self, u: int) -> bool {
        0 <= u < self.marks@.len() && self.marks@[u] == self.round
    }

    /// No mark is of a later round.
    pub closed spec fn ok(self) -> bool {
        forall|i: int| 0 <= i < self.marks@.len() ==> #[trigger] self.marks@[i] <= self.round
    }

    /// How many units have a mark.
    pub closed spec fn pages(self) -> int {
        self.marks@.len() as int
    }

    /// Marks for no unit.
    #[allow(clippy::new_without_default, reason = "made once a plan, at startup")]
    pub fn new() -> (r: PageMarks)
        ensures
            r.ok(),
    {
        PageMarks { marks: Vec::new(), round: 0 }
    }

    /// Begins a round for `pool` units, in which none is taken yet.
    fn begin(&mut self, pool: usize)
        requires
            old(self).ok(),
        ensures
            final(self).ok(),
            final(self).pages() >= pool,
            forall|u: int| !final(self).taken(u),
    {
        if self.round == u32::MAX || self.marks.len() < pool {
            let n = if self.marks.len() < pool {
                pool
            } else {
                self.marks.len()
            };
            self.marks = vec![0u32; n];
            self.round = 0;
        }
        self.round += 1;
    }

    /// Takes unit `u`; `false` if it is already taken.
    fn take(&mut self, u: usize) -> (r: bool)
        requires
            old(self).ok() && u < old(self).pages(),
        ensures
            final(self).ok() && final(self).pages() == old(self).pages(),
            r ==> !old(self).taken(u as int) && forall|x: int| #[trigger]
                final(self).taken(x) <==> old(self).taken(x) || x == u,
    {
        if self.marks[u] == self.round {
            return false;
        }
        let now = self.round;
        self.marks[u] = now;
        true
    }

    /// Whether unit `u` is taken.
    fn is_taken(&self, u: usize) -> (r: bool)
        requires
            u < self.pages(),
        ensures
            r == self.taken(u as int),
    {
        self.marks[u] == self.round
    }
}

/// The first batched request that has nothing to read, if the plan asks that each has (`asks.0`),
/// or that writes another unit than it reads, if the plan asks that they are one (`asks.1`).
fn not_in_place(reads: &[RequestStateRead], writes: &[usize], asks: (bool, bool)) -> (r: Option<
    usize,
>)
    requires
        reads@.len() == writes@.len(),
    ensures
        r is None ==> (asks.0 ==> forall|x: int|
            0 <= x < reads@.len() ==> (#[trigger] reads@[x]).has) && (asks.1 ==> forall|x: int|
            0 <= x < reads@.len() ==> #[trigger] writes@[x] == reads@[x].from),
{
    if !asks.0 && !asks.1 {
        return None;
    }
    let mut d: usize = 0;
    while d < reads.len()
        invariant
            reads@.len() == writes@.len() && d <= reads@.len(),
            asks.0 ==> forall|x: int| 0 <= x < d ==> (#[trigger] reads@[x]).has,
            asks.1 ==> forall|x: int| 0 <= x < d ==> #[trigger] writes@[x] == reads@[x].from,
        decreases reads@.len() - d,
    {
        if asks.0 && !reads[d].has {
            return Some(d);
        }
        if asks.1 && writes[d] != reads[d].from {
            return Some(d);
        }
        d += 1;
    }
    None
}

/// The first batched request that runs no step.
fn idle_request(batch: &Batch) -> (r: Option<usize>)
    ensures
        r is None ==> requests_run(*batch),
{
    let mut s: usize = 0;
    while s < batch.requests.len()
        invariant
            forall|x: int| 0 <= x < s ==> (#[trigger] batch.requests@[x]).count >= 1,
        decreases batch.requests@.len() - s,
    {
        if batch.requests[s].count == 0 {
            return Some(s);
        }
        s += 1;
    }
    proof {
        reveal(requests_run);
    }
    None
}

/// The first batched request that runs more than `most` steps.
fn long_request(batch: &Batch, most: u32) -> (r: Option<usize>)
    ensures
        r is None ==> requests_short(*batch, most),
{
    let mut s: usize = 0;
    while s < batch.requests.len()
        invariant
            forall|x: int| 0 <= x < s ==> (#[trigger] batch.requests@[x]).count <= most,
        decreases batch.requests@.len() - s,
    {
        if batch.requests[s].count > most as usize {
            return Some(s);
        }
        s += 1;
    }
    proof {
        reveal(requests_short);
    }
    None
}

/// Whether the batch fits the tables of one store of pages and is within what the plan's facts
/// allow, for a plan made for the store's own numbers. That each step has a cell of its own is the
/// owner's promise (`pages_owned`).
fn store_gives(
    k: &CellPlan,
    t: &CellTables,
    u: &BatchPages<'_>,
    o: &OwnedPages,
    params: &[i64],
    m: &BatchNumbers,
    Ghost(batch): Ghost<Batch>,
) -> (r: bool)
    requires
        most_of(*m, batch) && params@.len() == k.params && counted(params@, k.names, batch)
            && pages_owned(*u, batch, *o),
    ensures
        r ==> cells_fit(*t, *u, batch) && cells_given(*k, params@, *u, batch),
{
    let tables = m.requests <= t.requests as usize && t.requests as usize <= u.units.lists()
        && t.cells == o.cells && m.steps <= t.tokens as usize && k.w.cells == o.cells && m.requests
        <= k.w.requests as usize && m.steps <= k.w.tokens as usize;
    let sizes = m.count <= k.most_steps as usize && m.end <= k.most_len as u64 && (!k.one_step || (
    m.count <= 1 && m.least >= 1));
    let leaves = match &t.window {
        Some(x) => m.end <= x.most as u64,
        None => !o.pages_may_leave,
    };
    let pool = k.pool >= params.len() as u64 || params[k.pool as usize] >= o.pages as i64;
    proof {
        reveal(most_of);
        reveal(pages_owned);
        reveal(cells_fit);
        reveal(cells_given);
        if k.pool < params@.len() && pool {
            lemma_more_pages(
                *u,
                batch,
                o.cells as int,
                o.pages as int,
                params@[k.pool as int] as int,
            );
        }
        assert forall|s: int|
            0 <= s < batch.requests@.len() && tables && leaves implies request_fits(
            *u,
            s,
            #[trigger] batch.requests@[s],
            *t,
        ) by {
            assert(request_cells_owned(*u, batch, *o, s));
            reveal(request_fits);
        }
    }
    tables && sizes && leaves && pool
}

/// The first batched request that is longer or runs more steps than the plan's facts allow. Only a
/// refusal needs it.
fn far_request(batch: &Batch, k: &CellPlan) -> (r: Option<usize>) {
    let mut s: usize = 0;
    while s < batch.requests.len()
        decreases batch.requests@.len() - s,
    {
        let request = &batch.requests[s];
        if request.count > k.most_steps as usize || request.old > k.most_len as usize
            || request.count > k.most_len as usize - request.old {
            return Some(s);
        }
        s += 1;
    }
    None
}

/// Whether what a store of units said of `n` batched requests is what the plan's facts ask, for a
/// plan with room for the store's units. That each has a unit of its own is the owner's promise
/// (`units_owned`).
fn units_give(
    k: &StatePlan,
    words: &UnitWordsByStore,
    units: usize,
    params: &[i64],
    n: usize,
    Ghost(batch): Ghost<Batch>,
) -> (r: Result<(), Option<usize>>)
    requires
        n == batch.requests@.len(),
        units > 0 ==> forall|g: int|
            0 <= g < words.den().len() && (#[trigger] words.den()[g]).reads.len() > 0
                ==> store_owned(words.den()[g], batch, units as int),
    ensures
        r is Ok ==> k.w.store < words.den().len() && units_given(
            *k,
            params@,
            words.den()[k.w.store as int],
            n as int,
        ),
{
    if params.len() != k.params || k.live >= k.params as u64 || n > k.w.requests as usize
        || k.w.keeps != 1 || k.w.cut_at.is_some() || k.w.store >= words.count() {
        return Err(None);
    }
    let live = params[k.live as usize];
    let (reads, writes) = (words.reads.row(k.w.store), words.writes.row(k.w.store));
    if live < 0 || live as u64 != n as u64 || units == 0 || units - 1 > k.most as usize || n == 0
        || reads.len() != n || !words.cuts_table(k.w.store).is_empty() {
        return Err(None);
    }
    let ghost said = words.den()[k.w.store as int];
    assert(said.reads == reads@ && said.writes == writes@);
    proof {
        assert(store_owned(said, batch, units as int));
        reveal(units_owned);
    }
    if let Some(d) = not_in_place(reads, writes, (k.had, k.still)) {
        return Err(Some(d));
    }
    proof {
        reveal(units_given);
    }
    Ok(())
}

/// Each of the first `i` words is a unit of the store or 0, the empty one. Every unit among them is
/// taken, and no two are the same.
#[verifier::opaque]
spec fn taken_to(ws: Seq<usize>, i: int, most: int, m: PageMarks) -> bool {
    &&& forall|x: int|
        0 <= x < i ==> #[trigger] ws[x] <= most && (ws[x] >= 1 ==> m.taken(ws[x] as int))
    &&& forall|x: int, y: int|
        0 <= x < i && 0 <= y < i && x != y && ws[x] >= 1 ==> #[trigger] ws[x] != #[trigger] ws[y]
}

/// Whether the `at.2` words from word `at.0` on are a new unit for each of `at.1` steps, and 0
/// after them. Takes the units.
fn units_kept(ws: &[usize], at: (usize, usize, usize), most: usize, m: &mut PageMarks) -> (r: bool)
    requires
        old(m).ok() && most < old(m).pages() && at.0 + at.2 <= ws@.len() && taken_to(
            ws@,
            at.0 as int,
            most as int,
            *old(m),
        ),
    ensures
        final(m).ok() && final(m).pages() == old(m).pages(),
        r ==> taken_to(ws@, at.0 + at.2, most as int, *final(m)) && forall|j: int|
            0 <= j < at.2 ==> (1 <= #[trigger] ws@[at.0 + j]) == (j < at.1),
{
    if at.2 > ws.len() - at.0 {
        return false;
    }
    let mut j: usize = 0;
    while j < at.2
        invariant
            m.ok() && most < m.pages() == old(m).pages() && at.0 + at.2 <= ws@.len() <= usize::MAX
                && j <= at.2,
            taken_to(ws@, at.0 + j, most as int, *m),
            forall|x: int| 0 <= x < j ==> (1 <= #[trigger] ws@[at.0 + x]) == (x < at.1),
        decreases at.2 - j,
    {
        let w = ws[at.0 + j];
        let ghost was = *m;
        if (w >= 1) != (j < at.1) || w > most || (w >= 1 && !m.take(w)) {
            return false;
        }
        proof {
            reveal(taken_to);
        }
        j += 1;
    }
    true
}

/// Whether the `at.1` words of a piece are 0 in all places but the last, which has a new unit.
/// Takes the unit.
fn piece_kept(ws: &[usize], at: (usize, usize), most: usize, m: &mut PageMarks) -> (r: bool)
    requires
        old(m).ok() && most < old(m).pages() && at.0 + at.1 <= ws@.len() && taken_to(
            ws@,
            at.0 as int,
            most as int,
            *old(m),
        ),
    ensures
        final(m).ok() && final(m).pages() == old(m).pages(),
        r ==> taken_to(ws@, at.0 + at.1, most as int, *final(m)) && forall|j: int|
            0 <= j < at.1 ==> (1 <= #[trigger] ws@[at.0 + j]) == (j == at.1 - 1),
{
    if at.1 > ws.len() - at.0 {
        return false;
    }
    let mut j: usize = 0;
    while j < at.1
        invariant
            m.ok() && most < m.pages() == old(m).pages() && at.0 + at.1 <= ws@.len() <= usize::MAX
                && j <= at.1,
            taken_to(ws@, at.0 + j, most as int, *m),
            forall|x: int| 0 <= x < j ==> (1 <= #[trigger] ws@[at.0 + x]) == (x == at.1 - 1),
        decreases at.1 - j,
    {
        let w = ws[at.0 + j];
        let ghost was = *m;
        if (w >= 1) != (j == at.1 - 1) || w > most || (w >= 1 && !m.take(w)) {
            return false;
        }
        proof {
            reveal(taken_to);
        }
        j += 1;
    }
    true
}

/// Whether what a store that keeps a unit after each step said of `batch` is what the plan's facts
/// ask (`many_given`).
fn many_give(
    k: &ManyPlan,
    words: &UnitWordsByStore,
    params: &[i64],
    batch: &Batch,
    m: &mut PageMarks,
) -> (r: Result<(), Option<usize>>)
    requires
        old(m).ok(),
    ensures
        final(m).ok(),
        r is Ok ==> k.of.w.store < words.den().len() && many_given(
            *k,
            params@,
            words.den()[k.of.w.store as int],
            *batch,
        ),
{
    let (s, n) = (&k.of, batch.requests.len());
    if params.len() != s.params || s.live >= s.params as u64 || n > s.w.requests as usize
        || s.w.keeps == 0 || s.most == u32::MAX || s.still || k.starts.requests != s.w.requests {
        return Err(None);
    }
    let live = params[s.live as usize];
    if live < 0 || live as u64 != n as u64 || s.w.cut_at.is_some() || s.w.store >= words.count() {
        return Err(None);
    }
    let (reads, writes) = (words.reads.row(s.w.store), words.writes.row(s.w.store));
    let (keeps, most) = (s.w.keeps as usize, s.most as usize);
    if reads.len() != n || n.checked_mul(keeps) != Some(writes.len()) {
        return Err(None);
    }
    let ghost said = words.den()[s.w.store as int];
    m.begin(most + 1);
    let (mut r, mut at): (usize, usize) = (0, 0);
    // The batched request before this one is short, or there is none.
    let mut front = true;
    proof {
        reveal(taken_to);
        lemma_mul_basics(keeps as int);
    }
    while r < n
        invariant
            m.ok() && most < m.pages() && reads@.len() == n == batch.requests@.len()
                && writes@.len() == n * keeps <= usize::MAX && r <= n && at == r * keeps,
            keeps == k.of.w.keeps && most == k.of.most && said.reads == reads@ && said.writes
                == writes@,
            taken_to(writes@, at as int, most as int, *m),
            front == (r == 0 || is_short(*k, said, *batch, r - 1)) && keeps >= 1 && *s == k.of,
            forall|x: int| 0 <= x < r ==> #[trigger] request_asked(*k, said, *batch, x),
            forall|x: int| 0 < x < r ==> #[trigger] short_first(*k, said, *batch, x),
            forall|x: int, j: int|
                0 <= x < r && 0 <= j < keeps ==> #[trigger] word_kept(*k, said, *batch, x, j),
        decreases n - r,
    {
        let count = batch.requests[r].count;
        proof {
            lemma_mul_inequality(r + 1, n as int, keeps as int);
            lemma_mul_is_distributive_add_other_way(keeps as int, r as int, 1);
            lemma_mul_basics(keeps as int);
        }
        let short = reads[r].has && count <= keeps;
        // A plan without pieces takes none, and in one with pieces the short batched requests come
        // first.
        if count < 1 || reads[r].from < 1 || reads[r].from > most || (!reads[r].has && (s.had
            || !k.pieces)) || (count > keeps && !k.pieces) || (k.pieces && short && !front) {
            return Err(Some(r));
        }
        let kept = if short {
            units_kept(writes, (at, count, keeps), most, m)
        } else {
            piece_kept(writes, (at, keeps), most, m)
        };
        if !kept {
            return Err(Some(r));
        }
        proof {
            assert(request_asked(*k, said, *batch, r as int));
            assert(r > 0 ==> short_first(*k, said, *batch, r as int));
            assert forall|j: int| 0 <= j < keeps implies #[trigger] word_kept(
                *k,
                said,
                *batch,
                r as int,
                j,
            ) by {
                assert((1 <= writes@[at + j]) == if short {
                    j < count
                } else {
                    j == keeps - 1
                });
            }
        }
        front = short;
        at += keeps;
        r += 1;
    }
    let mut d: usize = 0;
    while d < n
        invariant
            m.ok() && most < m.pages() && reads@.len() == n && d <= n && said.reads == reads@
                && most == k.of.most,
            forall|x: int| 0 <= x < n ==> #[trigger] request_asked(*k, said, *batch, x),
            forall|x: int| 0 <= x < d ==> !m.taken((#[trigger] reads@[x]).from as int),
        decreases n - d,
    {
        let from = reads[d].from;
        assert(request_asked(*k, said, *batch, d as int));
        if m.is_taken(from) {
            return Err(Some(d));
        }
        d += 1;
    }
    proof {
        reveal(many_given);
        reveal(taken_to);
        assert forall|i: int, x: int|
            0 <= i < n * keeps && 0 <= x < n && writes@[i] >= 1 implies #[trigger] said.writes[i]
            != (#[trigger] said.reads[x]).from by {
            assert(m.taken(writes@[i] as int) && !m.taken(reads@[x].from as int));
        }
    }
    Ok(())
}

/// Whether what a store with mid-prompt states said of `at.0` batched requests, which run `at.1`
/// steps together, is what the plan's facts ask (`way_given`). That each unit is free or the
/// batched request's own is the owner's promise (`ways_owned`).
pub(super) fn way_give(
    k: &IntermediateStatePlan,
    words: &UnitWordsByStore,
    units: usize,
    params: &[i64],
    at: (usize, usize),
    Ghost(batch): Ghost<Batch>,
) -> (r: bool)
    requires
        way_ok(*k) && at.0 == batch.requests@.len() && at.1 == tokens_before(
            batch,
            batch.requests@.len() as int,
        ),
        units > 0 ==> forall|g: int|
            0 <= g < words.den().len() && (#[trigger] words.den()[g]).reads.len() > 0
                ==> store_owned(words.den()[g], batch, units as int),
    ensures
        r ==> k.of.w.store < words.den().len() && way_given(
            *k,
            params@,
            words.den()[k.of.w.store as int],
            batch,
        ),
{
    let (s, (n, total)) = (&k.of, at);
    if params.len() != s.params || n > s.w.requests as usize || s.w.store >= words.count() {
        return false;
    }
    let (live, steps) = (params[s.live as usize], params[k.steps as usize]);
    let (reads, cuts) = (words.reads.row(s.w.store).len(), words.cuts_table(s.w.store).len());
    let ghost said = words.den()[s.w.store as int];
    if live < 0 || live as u64 != n as u64 || steps < 0 || steps as u64 != total as u64 || units
        == 0 || units - 1 > s.most as usize || reads == 0 || cuts != s.w.requests as usize + 1 {
        return false;
    }
    proof {
        assert(store_owned(said, batch, units as int));
        assert forall|b: int| 0 <= b < n implies #[trigger] way_request(*k, said, batch, b) by {
            reveal(ways_owned);
            assert(way_own(said, batch, units as int, b));
            assert(1 <= said.reads[b].from < units);
        }
        reveal(ways_owned);
        reveal(way_given);
    }
    true
}

// ---------------------------------------------------------------- The whole step
/// What a step hands to [`step_checks`] in addition to its batch.
pub struct StepCheckInputs<'a> {
    /// The pages of each batched request, by store.
    pub pages: &'a [BatchPages<'a>],
    /// Which batch tokens the GPU feeds, and the steps of the kept outputs.
    pub feed: Option<TokenFeed<'a>>,
    /// What each store that keeps a value for a request said of the batch.
    pub words: &'a UnitWordsByStore,
    /// What the session says of the auxiliary inputs and the groups of the batch tokens.
    pub aux_inputs: &'a [TokenAuxiliaryInput],
    /// The record's parameters, which count the batch.
    pub params: &'a [i64],
    /// What the owners of the pages and units promise of the batch.
    pub owned: OwnedStores<'a>,
}

/// **Whether the step's batch fits the plan and meets what its facts ask**, except for the values,
/// which `asks_met` asks in addition: whoever writes a value compares it with its range. `Err`: why
/// the step is not written.
#[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
pub fn step_checks(
    k: &PlanAsks,
    t: &InvocationPlaces,
    batch: &Batch,
    x: &StepCheckInputs<'_>,
    most: &BatchNumbers,
    m: &mut PageMarks,
    wr: Ghost<(PlanBlockWriter, StepGives)>,
) -> (r: Result<(), StepFault>)
    requires
        batch.wf() && counted(x.params@, k.names, *batch) && asks_fit(*k, wr@.0) && old(m).ok()
            && most_of(*most, *batch) && batch_owned(*batch, x.pages@, x.words.den(), x.owned),
        wr@.1.batch == *batch && wr@.1.pages == x.pages@ && wr@.1.words == x.words.den(),
        wr@.1.fed == match x.feed {
            Some(f) => Some(f.given()),
            None => None,
        },
        k.names.prev < x.params@.len() ==> x.params@[k.names.prev as int] == kept_of(x.feed),
        wr@.1.token_aux_inputs == x.aux_inputs@,
    ensures
        final(m).ok(),
        r is Ok ==> batch_fits(*t, wr@.1),
        r is Ok && (wr@.0.feed_plan matches Some(f) ==> (t.feed matches Some(g) && f.tokens
            == g.tokens)) ==> asks_ready(*k, wr@.0, x.params@, wr@.1),
{
    let n = most.steps;
    proof {
        reveal(most_of);
    }
    if n == 0 {
        return Err(StepFault::NoStep);
    }
    if x.params.len() != k.params {
        return Err(StepFault::Params);
    }
    if k.cells.len() != t.cells.len() || t.cells.len() > x.pages.len() || x.pages.len()
        != x.owned.pages.len() {
        return Err(StepFault::Room);
    }
    if k.all_run && most.least == 0 {
        if let Some(batch_index) = idle_request(batch) {
            return Err(StepFault::Idle { batch_index });
        }
    }
    if let Some(short) = k.short {
        if most.count > short as usize {
            if let Some(batch_index) = long_request(batch, short) {
                return Err(StepFault::Long { batch_index });
            }
        }
    }
    proof {
        reveal(requests_run);
        reveal(requests_short);
    }
    // If a batch token reads a value or is computed together with others, the plan must have tables
    // that say so.
    let supported = match &t.aux_inputs {
        Some(b) => x.aux_inputs.len() <= b.tokens as usize && token_aux_inputs_supported(
            x.aux_inputs,
            match &b.values {
                Some(v) => Some(v.kind),
                None => None,
            },
            b.groups.is_some(),
        ),
        None => token_aux_inputs_supported(x.aux_inputs, None, false),
    };
    if !supported {
        return Err(StepFault::NoAuxTables);
    }
    let groups = match &t.aux_inputs {
        Some(b) => b.groups,
        None => None,
    };
    if let Some(g) = &groups {
        if !token_aux_inputs_match_batch_x(batch, x.aux_inputs, g) {
            return Err(StepFault::AuxPositions);
        };
    }
    if let Some(p) = &t.picks {
        if most.outputs > p.entries as usize {
            return Err(StepFault::Room);
        }
    }
    if t.every_step {
        if let Some(batch_index) = find_request_without_output(batch) {
            return Err(StepFault::NoOutput { batch_index });
        }
    }
    if let Some(f) = &t.feed {
        if n > f.tokens as usize {
            return Err(StepFault::Room);
        }
    }
    if let Some(f) = &k.feed {
        let Some(fed) = &x.feed else { return Err(StepFault::Feed) };
        if fed.prev.len() > f.kept as usize {
            return Err(StepFault::Feed);
        }
    }
    let mut e: usize = 0;
    while e < t.cells.len()
        invariant
            batch.wf() && counted(x.params@, k.names, *batch) && x.params@.len() == k.params
                && m.ok() && most_of(*most, *batch) && n == most.steps,
            batch_owned(*batch, x.pages@, x.words.den(), x.owned) && x.pages@.len()
                == x.owned.pages@.len(),
            wr@.1.batch == *batch && wr@.1.pages == x.pages@,
            e <= t.cells@.len() == k.cells@.len() && t.cells@.len() <= x.pages@.len(),
            forall|i: int| 0 <= i < e ==> #[trigger] store_fits(*t, wr@.1, i),
            forall|i: int| 0 <= i < e ==> #[trigger] store_met(*k, x.params@, wr@.1, i),
        decreases t.cells@.len() - e,
    {
        let c = &k.cells[e];
        let same = c.params == k.params && c.names.steps == k.names.steps
            && c.names.batched_requests == k.names.batched_requests && c.names.picks
            == k.names.picks && c.names.per_gpu_counts.0 == k.names.per_gpu_counts.0
            && c.names.per_gpu_counts.1 == k.names.per_gpu_counts.1 && c.names.each == k.names.each;
        if !same {
            return Err(StepFault::Params);
        }
        proof {
            assert(counted(x.params@, c.names, *batch)) by {
                reveal(counted);
            }
        }
        proof {
            reveal(batch_owned);
            assert(pages_owned(x.pages@[e as int], *batch, x.owned.pages@[e as int]));
        }
        if !store_gives(
            c,
            &t.cells[e].at,
            &x.pages[e],
            &x.owned.pages[e],
            x.params,
            most,
            Ghost(*batch),
        ) {
            return Err(
                match far_request(batch, c) {
                    Some(batch_index) => StepFault::Pages { store: e, batch_index },
                    None => StepFault::Room,
                },
            );
        }
        e += 1;
    }
    let mut i: usize = 0;
    while i < k.units.len()
        invariant
            m.ok() && wr@.1.batch == *batch && wr@.1.words == x.words.den() && batch_owned(
                *batch,
                x.pages@,
                x.words.den(),
                x.owned,
            ),
            i <= k.units@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] unit_met(*k, x.params@, wr@.1, j),
        decreases k.units@.len() - i,
    {
        let of = &k.units[i].of;
        proof {
            reveal(batch_owned);
        }
        match units_give(
            of,
            x.words,
            x.owned.units,
            x.params,
            batch.requests.len(),
            Ghost(*batch),
        ) {
            Ok(()) => {},
            Err(Some(batch_index)) => return Err(
                StepFault::Unit { store: of.w.store, batch_index },
            ),
            Err(None) => return Err(StepFault::Room),
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < k.many.len()
        invariant
            m.ok() && wr@.1.batch == *batch && wr@.1.words == x.words.den(),
            i <= k.many@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] many_met(*k, x.params@, wr@.1, j),
        decreases k.many@.len() - i,
    {
        let of = &k.many[i].of;
        match many_give(of, x.words, x.params, batch, m) {
            Ok(()) => {},
            Err(Some(batch_index)) => return Err(
                StepFault::Unit { store: of.of.w.store, batch_index },
            ),
            Err(None) => return Err(StepFault::Room),
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < k.ways.len()
        invariant
            m.ok() && wr@.1.batch == *batch && wr@.1.words == x.words.den() && batch_owned(
                *batch,
                x.pages@,
                x.words.den(),
                x.owned,
            ) && n == tokens_before(*batch, batch.requests@.len() as int),
            i <= k.ways@.len() && asks_fit(*k, wr@.0),
            forall|j: int| 0 <= j < i ==> #[trigger] way_met(*k, x.params@, wr@.1, j),
        decreases k.ways@.len() - i,
    {
        let of = &k.ways[i].of;
        proof {
            reveal(asks_fit);
            assert(way_asked(wr@.0, k.ways@[i as int]));
            reveal(batch_owned);
        }
        if !way_give(
            of,
            x.words,
            x.owned.units,
            x.params,
            (batch.requests.len(), n),
            Ghost(*batch),
        ) {
            return Err(StepFault::Room);
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < k.windows.len()
        invariant
            m.ok() && wr@.1.batch == *batch && wr@.1.pages == x.pages@,
            i <= k.windows@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] window_met(*k, wr@.1, j),
        decreases k.windows@.len() - i,
    {
        let p = &k.windows[i].of;
        if p.w.store >= x.pages.len() {
            return Err(StepFault::Room);
        }
        match window_gives(p, &x.pages[p.w.store], batch) {
            Ok(()) => {},
            Err(Some(batch_index)) => return Err(
                StepFault::Window { store: p.w.store, batch_index },
            ),
            Err(None) => return Err(StepFault::Room),
        }
        i += 1;
    }
    proof {
        reveal(batch_fits);
        reveal(asks_ready);
    }
    Ok(())
}

} // verus!

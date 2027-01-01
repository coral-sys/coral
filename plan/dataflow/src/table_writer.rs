//! **Tables of a step that a plugin writes and proves** ([`TableWriter`]), for a kernel that wants
//! to be told in a form of its own where the rows leave their states. The interface is provisional:
//! a writer with another packing may change it.
//!
//! The owner of the units chooses after which step of a row a state stays, and in which unit. The
//! engine writes that down once, in tables of its own ([`OwnTables`]). A kernel may want the same
//! choice packed otherwise, such as a list that it looks through block by block. Such tables are
//! written here, by the plugin that has the kernel, and they add nothing to the choice.
//!
//! **What a writer sees is a loan** ([`BatchOfUnits`]): the engine's rows, by number. The plain
//! sequences beside them ([`WriterBatchCounts`]) are for proofs alone; no step makes one, and none
//! goes through the rows to see whether the loan is right.
//!
//! **No writer says of itself that it is right.** What its words mean is its own (`written`); what
//! has to follow from them is not: that nothing but its columns changed, and that the laws which it
//! names are true of the block's words ([`GuardedLaw`]). A law speaks of numbers and of words of
//! the block, and of no memory, no copy and no fact. The engine holds the facts that the plan's
//! contracts state against such laws, as it does for its own tables, asks that each fact has
//! somebody who gives it, and brings the words to the launch. One thing is the writer's word alone:
//! that a unit's launches read these tables as it means them (`TableWriter::binds`).
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of, words_of};
use coral_plan_input_tables::column::Column;
use coral_plan_ir::data::EventData;
use coral_plan_ir::ids::BufferIx;
use crate::guarded_words::GuardedLaw;
#[cfg(verus_keep_ghost)]
use crate::guarded_words::guarded_holds;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The rows
/// **A step's rows as a writer's proof speaks of them**: a number for each row that runs, one a
/// batched request.
pub ghost struct WriterBatchCounts {
    /// Where each row's steps start, and after the last row how many steps all run: a number more
    /// than rows.
    pub starts: Seq<int>,
    /// How many of a row's steps stand in front of the state that stays; 0: none does.
    pub ways: Seq<int>,
    /// The unit for that state; 0, nobody's, where none stays.
    pub kept: Seq<int>,
    /// The unit for the row's last state.
    pub last: Seq<int>,
    /// The unit that it goes on from.
    pub from: Seq<int>,
}

/// Where the steps of row `r` start; past the last row, how many steps all run.
// verus-lint: allow(no-new-open-spec): a lookup that ends where the rows do
pub open spec fn start_of(v: WriterBatchCounts, r: int) -> int {
    if r < v.ways.len() {
        v.starts[r]
    } else {
        v.starts[v.ways.len() as int]
    }
}

/// Number `r` of a sequence; 0 for a row that is not there.
// verus-lint: allow(no-new-open-spec): a lookup that ends where the rows do
pub open spec fn of_row(s: Seq<int>, r: int) -> int {
    if 0 <= r < s.len() {
        s[r]
    } else {
        0
    }
}

/// **What the owner of the units gives**, for a plan with pages of `steps` steps, units up to
/// `most`: each row runs a step after the state that stays, which ends one of its pages and has a
/// unit just where there is one. The units for the states that stay and for the last states are all
/// different, and none is one that a row starts from, but that a row's last state may go into the
/// unit that the row itself started from. It names no table and no kernel.
#[verifier::opaque]
pub open spec fn owner_gives(v: WriterBatchCounts, steps: int, most: int) -> bool {
    let n = v.ways.len();
    &&& v.starts.len() == n + 1 && v.kept.len() == n && v.last.len() == n && v.from.len() == n && 0
        < steps
    &&& forall|r: int|
        0 <= r < n ==> 0 <= #[trigger] v.ways[r] < v.starts[r + 1] - v.starts[r] && v.ways[r]
            % steps == 0 && (0 < v.kept[r]) == (0 < v.ways[r])
    &&& forall|r: int| 0 <= r < n ==> 0 <= #[trigger] v.kept[r] <= most
    &&& forall|r: int| 0 <= r < n ==> 1 <= #[trigger] v.last[r] <= most
    &&& forall|r: int| 0 <= r < n ==> 1 <= #[trigger] v.from[r] <= most
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && r != x && 0 < v.kept[r] ==> #[trigger] v.kept[r]
            != #[trigger] v.kept[x]
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && r != x ==> #[trigger] v.last[r] != #[trigger] v.last[x]
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n ==> #[trigger] v.kept[r]
            != #[trigger] v.last[x]
    // Nobody writes a unit that a row starts from, but the row itself its last state.
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && 0 < v.kept[r] ==> #[trigger] v.kept[r] != #[trigger] v.from[x]
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && v.last[x] != v.from[x] ==> #[trigger] v.last[r]
            != #[trigger] v.from[x]
}

/// **The rows, on loan for one call.** The engine implements it over its own rows; a writer reads
/// numbers off it and keeps nothing.
pub trait BatchOfUnits {
    /// What they are, for a proof.
    spec fn seen(&self) -> WriterBatchCounts;

    /// The loan is right. The engine shows it by proof, never at a step.
    spec fn wf(&self) -> bool;

    /// How many rows run.
    fn rows(&self) -> (n: usize)
        requires
            self.wf(),
        ensures
            n == self.seen().ways.len(),
    ;

    /// How many steps of row `r` stand in front of the state that stays; 0: none does.
    fn way(&self, r: usize) -> (w: usize)
        requires
            self.wf() && r < self.seen().ways.len(),
        ensures
            w == self.seen().ways[r as int],
    ;

    /// The units: for each row that for the state that stays, and after it that for its last one.
    fn units(&self) -> (u: &[usize])
        requires
            self.wf(),
        ensures
            u@.len() == self.seen().ways.len() * 2,
            forall|r: int|
                0 <= r < self.seen().ways.len() ==> #[trigger] self.seen().kept[r] == u@[r * 2]
                    && self.seen().last[r] == u@[r * 2 + 1],
    ;
}

// ---------------------------------------------------------------- What stands beside in the block
/// Where a table of the block begins, and what its words are; they lie one after the other.
pub type TableOf = (usize, WordKindData);

/// **The engine's own tables of the store**, for a class of `rows` rows.
#[derive(Clone, Copy)]
pub struct OwnTables {
    /// Where the rows start, and after the last one their steps: a word more than rows.
    pub starts: TableOf,
    /// A word of 0, and then where each row's state that stays ends; where none does, where the row
    /// starts.
    pub cuts: TableOf,
    /// The units: first those for the states that stay, a word a row, then those for the last
    /// states.
    pub kept: TableOf,
    /// Where those for the last states begin in it.
    pub last: TableOf,
    /// The rows of the class, live or not.
    pub rows: u32,
    /// The parameter that counts the rows that run.
    pub live: u64,
    /// The one that counts their steps.
    pub steps: u64,
}

/// **The words of the engine's own tables, as numbers.**
pub ghost struct OwnWords {
    /// Where the rows start, a word more than rows.
    pub starts: Seq<int>,
    /// The ends of the states that stay, after a word of 0: a word more than rows.
    pub cuts: Seq<int>,
    /// The units, two words a row: first those for the states that stay, then for the last states.
    pub units: Seq<int>,
}

/// The words of the engine's own tables `t` in the block `b`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills; three columns
pub open spec fn own_words(b: Seq<u8>, t: OwnTables) -> OwnWords {
    let n = t.rows as int;
    OwnWords {
        starts: words_of(b, column_at(t.starts.0, t.starts.1, n + 1)),
        cuts: words_of(b, column_at(t.cuts.0, t.cuts.1, n + 1)),
        units: words_of(b, column_at(t.kept.0, t.kept.1, n * 2)),
    }
}

/// **The words `w` of the engine's own tables say what the rows `v` are**, for a class of `n`
/// rows: where each row starts, where its state that stays ends, and its units.
#[verifier::opaque]
pub open spec fn own_words_say(w: OwnWords, n: int, v: WriterBatchCounts) -> bool {
    &&& w.starts.len() == n + 1 && w.cuts.len() == n + 1 && w.units.len() == n * 2
    &&& forall|r: int| 0 <= r <= n ==> #[trigger] w.starts[r] == start_of(v, r)
    &&& w.cuts[0] == 0 && forall|r: int|
        0 <= r < n ==> #[trigger] w.cuts[r + 1] == start_of(v, r) + of_row(v.ways, r)
    &&& forall|r: int|
        0 <= r < n ==> #[trigger] w.units[r] == of_row(v.kept, r) && w.units[n + r] == of_row(
            v.last,
            r,
        )
}

/// The record's parameters count them.
#[verifier::opaque]
pub open spec fn rows_counted(params: Seq<i64>, t: OwnTables, v: WriterBatchCounts) -> bool {
    &&& t.live < params.len() && params[t.live as int] == v.ways.len() <= t.rows
    &&& t.steps < params.len() && params[t.steps as int] == start_of(v, v.ways.len() as int)
}

// ---------------------------------------------------------------- The writer
/// **Of one code object: which argument of a launch is which**, by its place among the kernel's
/// arguments. The kernel's build says it beside its contract. It is a hint: no proof goes by it.
/// Everything else of a launch, the contract says itself.
pub struct KernelHint<S: 'static> {
    /// The code object's digest, as a launch names it.
    pub digest: [u8; 32],
    /// The places of its arguments, in the words of the writer that knows the kernel.
    pub slots: S,
}

/// **Where some arguments of one code object stand**, each by its name, as the kernels' crate says
/// it: what a [`KernelHint`] is made of ([`TableWriter::slots`]).
pub struct NamedArguments {
    /// The code object's digest, as a launch names it.
    pub digest: [u8; 32],
    /// Each argument's name and place.
    pub places: &'static [(&'static str, usize)],
}

/// The part of the block that the plan's upload copies: byte `start` of the block is byte 0 of the
/// GPU's buffer `dev`.
#[derive(Clone, Copy)]
pub struct CopiedPart {
    /// The buffer that the kernels read.
    pub dev: BufferIx,
    /// The part's first byte in the block.
    pub start: usize,
    /// The byte after its last one.
    pub end: usize,
}

/// What verified startup hands a writer of the chosen plan.
#[derive(Clone, Copy)]
pub struct ChosenPlan<'a> {
    /// The engine's own tables.
    pub own: OwnTables,
    /// The steps of a page.
    pub page: u32,
    /// The most steps that a record of the plan runs.
    pub most: u32,
    /// The store's last unit.
    pub units: u32,
    /// The bytes of the block.
    pub len: usize,
    /// The plan's events with launches after the upload.
    pub events: &'a [&'a EventData],
    /// Where the upload leaves the block.
    pub copy: CopiedPart,
}

/// Only words of the columns `cs` changed.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn only_columns(old: Seq<u8>, new: Seq<u8>, cs: Seq<Column>) -> bool {
    new.len() == old.len() && forall|j: int|
        0 <= j < old.len() && (forall|k: int, i: int|
            0 <= k < cs.len() ==> !#[trigger] cs[k].has(i, j)) ==> #[trigger] new[j] == old[j]
}

/// **A writer of some tables of a plan, with its proof.** A plugin. Verified startup finds it for
/// the chosen plan ([`TableWriter::find`]) and keeps it; a step calls [`TableWriter::write`] alone.
pub trait TableWriter: Sized {
    /// Which argument is which, of a launch of its kernels.
    type Slots: 'static;

    /// It is the one of this plan.
    spec fn of(&self, p: ChosenPlan<'_>) -> bool;

    /// The columns that it writes.
    spec fn columns(&self) -> Seq<Column>;

    /// **What its words are** for these rows: its own packing.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    spec fn written(&self, b: Seq<u8>, v: WriterBatchCounts) -> bool;

    /// What the block that is kept from step to step has in its columns after the first `n` rows:
    /// that nobody is there.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    spec fn stands(&self, b: Seq<u8>, n: int) -> bool;

    /// The places of a kernel's arguments as this writer takes them, from their names and places as
    /// the kernel's crate says them. None: the names are not those of a kernel that it knows. A
    /// hint, so nothing is promised.
    fn slots(named: &[(&'static str, usize)]) -> (r: Option<Self::Slots>);

    /// The launches of one unit, whose contract has the events `es`, read this writer's tables and
    /// the engine's, and store into `pool` alone what the step's rows leave. **It is the writer's
    /// own word and promises the engine nothing**: what a kernel's tables mean the engine cannot
    /// say, so a writer that says yes to all is a broken plugin. What the engine holds by itself
    /// are the laws, the columns and the words; and that a launch is handed no buffer which its own
    /// event does not speak of, another layer's pool among them, the plan's check asks without a
    /// word of the writer's.
    spec fn binds(
        &self,
        p: ChosenPlan<'_>,
        es: Seq<EventData>,
        hints: Seq<KernelHint<Self::Slots>>,
        pool: BufferIx,
    ) -> bool;

    /// **Finds its tables**, once, at verified startup, where the first launch reads them whose
    /// code object one of the `hints` names. `Ok(None)`: the plan has no such launch. `Err`: it
    /// has, and something does not fit, in words.
    fn find(p: &ChosenPlan<'_>, hints: &[KernelHint<Self::Slots>]) -> (r: Result<
        Option<Self>,
        &'static str,
    >)
        ensures
            r matches Ok(Some(w)) ==> w.of(*p) && forall|k: int|
                0 <= k < w.columns().len() ==> (#[trigger] w.columns()[k]).wf(p.len as int),
    ;

    /// `binds`, decided, once at verified startup for each unit with a launch that a hint names.
    /// `Err` says what does not fit.
    fn is_bound(
        &self,
        p: &ChosenPlan<'_>,
        es: &[EventData],
        hints: &[KernelHint<Self::Slots>],
        pool: BufferIx,
    ) -> (r: Result<(), &'static str>)
        requires
            self.of(*p),
        ensures
            r is Ok ==> self.binds(*p, es@, hints@, pool),
    ;

    /// The columns, for the engine to ask that they share no byte with another.
    fn list_columns(&self) -> (cs: Vec<Column>)
        ensures
            cs@ == self.columns(),
    ;

    /// A block that no step has written.
    fn open(&self, b: &mut [u8], p: Ghost<ChosenPlan<'_>>)
        requires
            self.of(p@) && old(b)@.len() == p@.len,
        ensures
            self.stands(final(b)@, 0) && only_columns(old(b)@, final(b)@, self.columns()),
    ;

    /// **One step**, into the block of the step before, in which `was` rows ran.
    fn write<R: BatchOfUnits>(&self, b: &mut [u8], rows: &R, was: usize, p: Ghost<ChosenPlan<'_>>)
        requires
            self.of(p@) && old(b)@.len() == p@.len && self.stands(old(b)@, was as int) && was
                <= p@.own.rows,
            rows.wf() && rows.seen().ways.len() <= p@.own.rows && owner_gives(
                rows.seen(),
                p@.page as int,
                p@.units as int,
            ),
            start_of(rows.seen(), rows.seen().ways.len() as int) <= p@.most,
        ensures
            self.written(final(b)@, rows.seen()) && self.stands(
                final(b)@,
                rows.seen().ways.len() as int,
            ) && only_columns(old(b)@, final(b)@, self.columns()),
    ;

    /// Its words are those of its columns alone, so another table that is written leaves them.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    proof fn lemma_stays(&self, old: Seq<u8>, new: Seq<u8>, v: WriterBatchCounts, p: ChosenPlan<'_>)
        requires
            self.of(p) && old.len() == new.len() == p.len && self.written(old, v),
            forall|k: int, i: int|
                0 <= k < self.columns().len() && 0 <= i < self.columns()[k].n
                    ==> #[trigger] word_of(new, self.columns()[k], i) == word_of(
                    old,
                    self.columns()[k],
                    i,
                ),
        ensures
            self.written(new, v),
    ;

    /// The same of what stands after its rows: the engine writes its own tables before and after
    /// it, and the late words when they are there.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    proof fn lemma_stands_stays(&self, old: Seq<u8>, new: Seq<u8>, n: int, p: ChosenPlan<'_>)
        requires
            self.of(p) && old.len() == new.len() == p.len && 0 <= n && self.stands(old, n),
            forall|k: int, i: int|
                0 <= k < self.columns().len() && 0 <= i < self.columns()[k].n
                    ==> #[trigger] word_of(new, self.columns()[k], i) == word_of(
                    old,
                    self.columns()[k],
                    i,
                ),
        ensures
            self.stands(new, n),
    ;

    /// **The laws that its words meet**, asked once, at verified startup; a promise about every
    /// step: of a block with its words and the engine's, for rows that the owner of the units
    /// gives, each of them is true.
    fn laws(&self, p: &ChosenPlan<'_>) -> (ls: Vec<GuardedLaw>)
        requires
            self.of(*p),
        ensures
            forall|i: int, b: Seq<u8>, params: Seq<i64>, v: WriterBatchCounts|
                0 <= i < ls@.len() && b.len() == p.len && self.written(b, v) && own_words_say(
                    own_words(b, p.own),
                    p.own.rows as int,
                    v,
                ) && rows_counted(params, p.own, v) && #[trigger] owner_gives(
                    v,
                    p.page as int,
                    p.units as int,
                ) && start_of(v, v.ways.len() as int) <= p.most ==> #[trigger] guarded_holds(
                    b,
                    params,
                    ls@[i],
                ),
    ;
}

} // verus!

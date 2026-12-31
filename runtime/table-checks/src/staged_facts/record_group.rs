//! **All that a step sends, held by one value** (`with_tables`, [`CheckedStepInvocations`]): the
//! records that bring the block table on the GPUs up to date, a run of rows each, and the token
//! record that reads the table. The block of the token record is a `CheckedBlock` of this batch and
//! its pages. The table's words are written here from the same pages, so the builder has no part in
//! them. The value holds the bytes themselves, so nobody is asked for them again.
//!
//! A step has three calls. `with_tables` only looks at the session's [`TableState`] (`ahead` has
//! its half about the tables). `TableState::send_checked` uses the state up together with the
//! checked value, and gives the bytes and a [`TablesInFlight`]. `TablesInFlight::settle` is told
//! how the submission went, and gives a state back only if every record was submitted. **So any
//! error ends the session by its type**: after it there is no state that a step could be checked
//! against or sent from, and there is none either if nobody calls `settle`. A step that is refused
//! or dropped loses nothing: the next one is compared with what was submitted, and sends what
//! changed since.
//!
//! **What a GPU holds is said of finished records only.** `settle` knows that records were
//! submitted, not that they ran. That the table on each GPU has the step's words while a finished
//! token record runs is proved of the running session, from its logs: `lemma_table_held`
//! (`execution_state/needs_proof/table_held.rs` in coral-runtime-session). There a step's update
//! records ran on the GPU in order and before its token record, and no other work wrote the table
//! (`device_table::table_words_unchanged`). The first step needs nothing of the kind, since it
//! sends the whole table.
//!
//! Some things are not judged here and are taken from the builder: which batch tokens give an
//! output (`emits` in the batch), the client's values (`LeafInputs::values`), the request's buffer
//! part, the base addresses of the buffers, and the slots of the copies. For the records of an
//! update they are also their plan, its parameters for a run's first word and end, and the host
//! buffer that the run goes to.
use super::block_table::BlockTable;
#[cfg(verus_keep_ghost)]
use super::block_table::{
    changes_ok, counts_of, other_table_rows_unchanged, pages_there, patched, slots_fit,
};
use super::record_aux_inputs::TokenAuxiliaryInput;
#[cfg(verus_keep_ghost)]
use super::record_aux_inputs::no_value_read;
#[cfg(verus_keep_ghost)]
use super::record_cells::{same_voucher, LentLists};
use super::record_cells::{MovedList, ListVoucher, BatchPages};
use super::device_table::{TableUpdate, TableRun};
#[cfg(verus_keep_ghost)]
use super::device_table::{of_table, update_of};
use super::kept_block::kept::ColumnEnds;
use super::record_check::{CheckedBlock, InvocationPlaces};
use super::record_feed::TokenFeed;
use super::record_states::UnitWordsByStore;
#[cfg(verus_keep_ghost)]
use super::record_feed::FeedGiven;
use super::record_keys::InvocationKeys;
use super::owned_rows::OwnedStores;
#[cfg(verus_keep_ghost)]
use super::owned_rows::batch_owned;
#[cfg(verus_keep_ghost)]
use super::rows_most::most_of;
use super::rows_most::BatchNumbers;
use super::record_leaves::LeafInputs;
#[cfg(verus_keep_ghost)]
use super::record_params::counts_ok;
use super::record_params::InvocationParams;
use super::record_uploads::BlockUploads;
#[cfg(verus_keep_ghost)]
use super::record_uploads::uploads_hold;
use coral_runtime_session_tables::lineage::FedToken;
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use {
    super::leaves::{values_env, LeafCheckInputs},
    coral_spec::model::eval::Outcome,
    super::record_cells::CellTables,
    super::record_check::{block_checked, InvocationCheckInputs},
    coral_plan_analysis::args::ints_den,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

pub mod ahead;
pub mod built_of;

use ahead::TablesAhead;

pub use fault::StepInvocationsFault;

mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::record_check::InvocationFault;
    use super::super::record_params::ParamFault;
    use super::super::record_uploads::UploadFault;
    use super::super::record_writer::WriteFault;
    use super::super::written::rows_give::StepFault;
    use vstd::prelude::*;

    verus! {

/// Why a step's invocations are not sent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepInvocationsFault {
    /// A fed token is the output of this step, which the host has not read, and the plan has no
    /// feed table to take it on the GPU.
    FromStep(usize),
    /// The batched requests give the plan no parameters.
    Params(ParamFault),
    /// This parameter is outside the plan's range for it.
    Range(usize),
    /// The token record's block was not written.
    Write(WriteFault),
    /// The record check refuses the token record's block.
    Block(InvocationFault),
    /// A fact that an upload states of the token record's block does not hold of it
    /// (`check_uploads`).
    Upload(UploadFault),
    /// The plan reads its requests' pages from the block table on the GPU, and there is no
    /// table.
    NoTable,
    /// The numbers of the step do not fit its plan, so no block was written for it: which
    /// question refused it, and the batched request that is the reason, if one is.
    Unmet(StepFault),
    /// The pages of this batched request do not fit the table: there are more batched requests
    /// or pages than it has room for, or a page lies outside the pool.
    Pages(usize),
}

} // verus!
}

verus! {

/// What a step's records are checked against: the plan as it was opened, and the step's batched
/// requests as the engine has them.
pub struct CheckedStep<'a> {
    /// Where the block's parts and tables lie, from the plan.
    pub places: &'a InvocationPlaces,
    /// The plan's parameters.
    pub params: &'a InvocationParams,
    /// The range of each, from the plan's frame.
    pub ranges: &'a [(i64, i64)],
    /// The plan's client facts, and the values that the batched requests give.
    pub leaves: &'a LeafInputs<'a>,
    /// The plan's uploads of the block, and the facts that they state of it.
    pub uploads: BlockUploads<'a>,
    /// The fed tokens of all the step's links, in order (`LinkInputs::Fed`).
    pub fed: &'a [FedToken<'a>],
    /// The fed tokens as the links have them. `fed` and the values are compared with them
    /// (`fed_given`).
    pub links: Ghost<Seq<FedTokenInput<'a>>>,
    /// The steps from which the batch tokens take their word on the GPU, and the steps of the kept
    /// outputs, for a plan with a feed table.
    pub feed: Option<TokenFeed<'a>>,
    /// The batched requests, or the one request, of the record.
    pub keys: &'a InvocationKeys<'a>,
    /// The buffer part of the record's request, on a plan with a parameter for it.
    pub buffer_part: u32,
    /// For each store of pages, by the number of its block table, the pages of each batched
    /// request, in order.
    pub pages: &'a [BatchPages<'a>],
    /// What each store that keeps a value for a request said of the batched requests.
    pub words: &'a UnitWordsByStore,
    /// The values and the groups of the batch tokens. Empty in a session without a kind of value.
    pub aux_inputs: &'a [TokenAuxiliaryInput],
    /// What the owners of these pages and units promise of the batched requests
    /// (`CheckedStep::owned_right`).
    pub owned: OwnedStores<'a>,
    /// The totals of the batch, from the code that made the batch (`CheckedStep::owned_right`). A
    /// record of one request has none, and nothing reads them there.
    pub most: BatchNumbers,
}

impl CheckedStep<'_> {
    /// The owners' promise holds of the batched requests (`batch_owned`), and the totals are theirs
    /// (`most_of`). The code that makes the step shows both, from the owners' invariants and from
    /// how the batch is made.
    #[verifier::opaque]
    pub open spec fn owned_right(self) -> bool {
        *self.keys matches InvocationKeys::Tokens(batch) ==> batch_owned(
            *batch,
            self.pages@,
            self.words.den(),
            self.owned,
        ) && most_of(self.most, *batch)
    }
}

/// A fed token of the step, as its link has it.
pub ghost struct FedTokenInput<'a> {
    /// The word, or the step whose output it is.
    pub token_id: FedToken<'a>,
    /// The leaf that takes it in, at the token's step.
    pub leaf: ValueId,
    /// What the leaf's bytes mean there: the word, if the host has it, otherwise the graph's
    /// filler, which is a number like any other and no word of the vocabulary.
    pub means: Tensor,
}

/// **A premise that the session gives, since it has the step's links**: `fed` holds the fed token
/// of every link of the step, in order; and the leaf's value is that word where the host has it,
/// otherwise the filler. So the leaves check compares the staged bytes of every fed token, and a
/// layout that puts a word beside a feed on the GPU is refused. Where the caller gives the parents
/// that are fed on the GPU, they are those of the links (`fed_steps_match_links`). A list that
/// leaves a fed token out does not meet this.
#[verifier::opaque]
pub open spec fn fed_given(g: CheckedStep) -> bool {
    let whole = g.fed@.len() == g.links@.len();
    &&& whole
    &&& forall|i: int| 0 <= i < g.fed@.len() ==> #[trigger] g.fed@[i] == g.links@[i].token_id
    &&& forall|i: int|
        0 <= i < g.links@.len() ==> g.leaves.env@.contains_pair(
            (#[trigger] g.links@[i]).leaf,
            Outcome::Ok(g.links@[i].means),
        )
    &&& g.feed matches Some(f) ==> fed_steps_match_links(g.links@, g.keys.steps(), f.ups@)
}

/// What the links say of the batch token that runs step `s`: `up` is the step whose output it takes
/// in on the GPU, if it takes one.
#[verifier::opaque]
pub open spec fn fed_step_matches_links(
    links: Seq<FedTokenInput>,
    s: StepId,
    up: Option<usize>,
) -> bool {
    match up {
        Some(p) => exists|i: int|
            0 <= i < links.len() && (#[trigger] links[i]).leaf.step == s && links[i].token_id
                == FedToken::FromStep(p),
        None => forall|i: int|
            0 <= i < links.len() && (#[trigger] links[i]).leaf.step == s
                ==> links[i].token_id is Known,
    }
}

/// **`ups` is the links' list of the tokens fed on the GPU**: one entry for each batch token, whose
/// steps are `steps`, and every fed token of the links is a batch token of the record.
#[verifier::opaque]
pub open spec fn fed_steps_match_links(
    links: Seq<FedTokenInput>,
    steps: Seq<StepId>,
    ups: Seq<Option<usize>>,
) -> bool {
    &&& ups.len() == steps.len()
    &&& forall|t: int|
        0 <= t < ups.len() ==> fed_step_matches_links(links, steps[t], #[trigger] ups[t])
    &&& forall|i: int| 0 <= i < links.len() ==> steps.contains((#[trigger] links[i]).leaf.step)
}

/// The host has read the word of every fed token of the step's links.
#[verifier::opaque]
pub open spec fn links_known(links: Seq<FedTokenInput>) -> bool {
    forall|i: int| 0 <= i < links.len() ==> (#[trigger] links[i]).token_id is Known
}

/// If every word of the list `fed` is known, so is the word of every link.
pub(super) proof fn lemma_links_known(g: CheckedStep)
    requires
        fed_given(g),
        all_fed_tokens_read(g.fed@),
    ensures
        links_known(g.links@),
{
    reveal(fed_given);
    reveal(all_fed_tokens_read);
    reveal(links_known);
    assert forall|i: int| 0 <= i < g.links@.len() implies (
    #[trigger] g.links@[i]).token_id is Known by {
        assert(g.fed@[i] == g.links@[i].token_id);
    }
}

/// The host has read every fed token.
#[verifier::opaque]
pub open spec fn all_fed_tokens_read(fed: Seq<FedToken>) -> bool {
    forall|i: int| 0 <= i < fed.len() ==> #[trigger] fed[i] is Known
}

/// The step of the first fed token that the host has not read, if there is one.
pub(super) fn find_unread_fed_token(fed: &[FedToken<'_>]) -> (r: Option<usize>)
    ensures
        r is None ==> all_fed_tokens_read(fed@),
{
    let mut i: usize = 0;
    while i < fed.len()
        invariant
            i <= fed@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] fed@[k] is Known,
        decreases fed@.len() - i,
    {
        if let FedToken::FromStep(s) = fed[i] {
            return Some(s);
        }
        i += 1;
    }
    proof {
        reveal(all_fed_tokens_read);
    }
    None
}

/// Each parameter lies in the plan's range for it.
#[verifier::opaque]
pub open spec fn in_ranges(v: Seq<i64>, ranges: Seq<(i64, i64)>) -> bool {
    v.len() == ranges.len() && forall|p: int|
        0 <= p < v.len() ==> ranges[p].0 <= #[trigger] v[p] <= ranges[p].1
}

/// Block `c` was judged for the batched requests of `g`, at the plan's places and under the
/// parameters that they give.
///
/// A fed token that only the GPU has passes only on a plan with a feed table, whose words were
/// compared with `g.feed`.
///
/// Each field of `InvocationCheckInputs` is fixed by an equation here, except these: `params` is
/// bound by the plan's ranges and the counts of the batch, and `leaf_bufs`, `leaf_facts` and
/// `carried` by `block_checked`, which says of each entry what it is. A record of a batch carries
/// nothing. Every fact that the plan's uploads state of the block holds of it, except those that
/// read the page table (`uploads_hold`).
#[verifier::opaque]
pub open spec fn judged_for(c: CheckedBlock, g: CheckedStep) -> bool {
    let m = c.made();
    &&& m.parts == g.places.parts@ && m.cells == g.places.cells@ && m.picks == g.places.picks
        && m.every_step == g.places.every_step
    &&& m.requests_param == g.places.requests_param && m.picks_param == g.places.picks_param
    &&& m.pages == g.pages@
    &&& m.batch == match *g.keys {
        InvocationKeys::Tokens(b) => Some(*b),
        InvocationKeys::Last(_) => None,
    }
    &&& m.leaves == (LeafCheckInputs {
        facts: g.leaves.facts@,
        cx: g.leaves.cx@,
        names: g.keys.names(),
        steps: g.keys.steps(),
        values: g.leaves.env@,
        batch: g.keys.den(),
        load: g.keys.load(),
        graph: g.leaves.opened.graph(),
    })
    &&& m.feed == g.places.feed && m.fed == match g.feed {
        Some(f) => Some(f.given()),
        None => None::<FeedGiven>,
    }
    &&& m.recurrent_states == g.places.recurrent_states@ && m.words
        == g.words.den()
    // A record of one request names no unit, so nothing in it reads a value.
    &&& m.aux_inputs == g.places.aux_inputs && m.token_aux_inputs == g.aux_inputs@ && (
    *g.keys is Last ==> no_value_read(m.token_aux_inputs))
    &&& g.places.feed is None ==> links_known(g.links@)
    &&& in_ranges(m.params, g.ranges@)
    &&& counts_ok(g.params.names, ints_den(m.params), *g.keys, g.buffer_part)
    &&& m.carried.len() > 0 ==> !(*g.keys is Tokens)
    &&& uploads_hold(c.block(), m.params, g.uploads.contracts@, g.uploads.list@)
}

/// What a step does to one block table.
pub ghost struct StepTableUpdate {
    /// The words before and after, and the runs that are sent.
    pub update: TableUpdate,
    /// How many rows the table has.
    pub rows: int,
}

/// The words of one block table that a step changes, each with its place; `None`: the step's plan
/// does not read that table.
pub struct TableChanges {
    /// The words.
    pub words: Option<Vec<(usize, u32)>>,
    /// How many pages each batched request of the step has; empty where the plan does not read that
    /// table.
    pub used: Vec<usize>,
    /// The rows of the table that have another list from this step on, each with that list's number
    /// and length.
    pub marks: Vec<MovedList>,
    /// The proof of who gave the numbers of the lists, and of what they stand for.
    pub voucher: Tracked<Option<ListVoucher>>,
    /// The place in each batched request's list from which on its pages are its own alone.
    pub own: Vec<usize>,
    /// How many pages each batched request's list leaves out in front.
    pub gone: Vec<u32>,
    /// The step's lists of pages for this table.
    pub pages: Ghost<BatchPages<'static>>,
}

/// What the rows of table `i` have to hold: a list of words for each batched request, as the block
/// was judged with them. For a store of pages the words are the pages of the batched request.
// verus-lint: allow(no-new-open-spec): the one place that says which words are a table's
pub open spec fn record_page_lists(m: InvocationCheckInputs, i: int) -> LentLists<'static, u32> {
    m.pages[i].units
}

/// Where the starts, the lengths and the slots of the store of table `i` lie in the record's block;
/// `None`: the plan does not read that table.
// verus-lint: allow(no-new-open-spec): the one place that says which cells are a table's
pub open spec fn table_cells(m: InvocationCheckInputs, i: int) -> Option<CellTables> {
    if 0 <= i < m.cells.len() {
        Some(m.cells[i].at)
    } else {
        None
    }
}

/// The record's plan reads table `i`.
// verus-lint: allow(no-new-open-spec): the one place that says which tables a plan reads
pub open spec fn plan_reads_block_table(m: InvocationCheckInputs, i: int) -> bool {
    table_cells(m, i) is Some
}

/// **What the check concludes of table `i`**: if the plan reads it, the runs `sent` bring the GPUs'
/// copies to words that have, for each batched request, the very words that the block was judged
/// with. If not, nothing is sent.
#[verifier::opaque]
pub open spec fn table_checked(
    m: InvocationCheckInputs,
    i: int,
    sent: Seq<TableRun>,
    t: Option<StepTableUpdate>,
) -> bool {
    &&& t is Some <==> plan_reads_block_table(m, i)
    &&& match t {
        Some(t) => t.update.sent == sent && of_table(sent, i) && update_of(t.update) && slots_fit(
            sent,
            t.rows,
        ) && pages_there(t.update.after, t.update.width, record_page_lists(m, i)),
        None => sent.len() == 0,
    }
}

/// **What the check concludes of a step's records**, for all the session's tables: the block is the
/// one judged, every table that its plan reads is there, and each table has its runs. These go out
/// in the tables' order, before the token record.
#[verifier::opaque]
pub open spec fn step_checked(
    c: CheckedBlock,
    sent: Ragged<TableRun>,
    tables: Seq<Option<StepTableUpdate>>,
) -> bool {
    &&& block_checked(c.block(), c.made())
    &&& forall|i: int| #[trigger] plan_reads_block_table(c.made(), i) ==> 0 <= i < tables.len()
    &&& sent@.len() == tables.len() && forall|i: int|
        0 <= i < tables.len() ==> table_checked(c.made(), i, #[trigger] sent@[i], tables[i])
}

/// The runs of the first `m` tables, in the order of their records: those of table 0, then those of
/// table 1, and so on.
#[verifier::opaque]
pub open spec fn runs_of_tables_below(lists: Ragged<TableRun>, m: int) -> Seq<TableRun>
    decreases m,
{
    if m <= 0 {
        Seq::empty()
    } else {
        runs_of_tables_below(lists, m - 1) + lists@[m - 1]
    }
}

/// All runs of a submission, those of table 0 first.
// verus-lint: allow(no-new-open-spec): the runs up to the last table
pub open spec fn all_runs(lists: Ragged<TableRun>) -> Seq<TableRun> {
    runs_of_tables_below(lists, lists@.len() as int)
}

/// The first `j` tables have at least as many runs as the first `i`, for `i` up to `j`.
proof fn lemma_runs_grow(lists: Ragged<TableRun>, i: int, j: int)
    requires
        i <= j,
    ensures
        runs_of_tables_below(lists, i).len() <= runs_of_tables_below(lists, j).len(),
    decreases j - i,
{
    if i < j {
        lemma_runs_grow(lists, i, j - 1);
        reveal(runs_of_tables_below);
    }
}

/// **The invocations of one step, checked**: the only value that carries their bytes. `with_tables`
/// alone makes one, for `build_written_record` and for `build_one_request_record`.
pub struct CheckedStepInvocations {
    /// The words of each table of the state that the step changes, in the state's order.
    changes: Vec<TableChanges>,
    /// The runs that bring the GPUs' copies of the tables up to date, one list for each table.
    sent: Ragged<TableRun>,
    record: CheckedBlock,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: what the updates do to the tables"))]
    tables: Ghost<Seq<Option<StepTableUpdate>>>,
}

/// The bytes of a step's invocations, as they go out: first the runs of each table, one table after
/// the other and an invocation for each run, then the token invocation. Nothing changes them.
pub struct StepInvocationBytes {
    updates: Ragged<TableRun>,
    record: CheckedBlock,
}

impl StepInvocationBytes {
    /// The runs of each block table, one list for each.
    pub closed spec fn spec_updates(self) -> Ragged<TableRun> {
        self.updates
    }

    /// The token record's block.
    pub closed spec fn spec_token_record(self) -> CheckedBlock {
        self.record
    }

    /// The runs of each block table, one list for each. Each run is a record of its own, of a
    /// length that a staging slot may have. A table of which no row changed has none.
    pub fn updates(&self) -> (r: &Ragged<TableRun>)
        ensures
            *r == self.spec_updates(),
    {
        &self.updates
    }

    /// The token record's block, and what it was checked for.
    pub fn record(&self) -> (r: &CheckedBlock)
        ensures
            *r == self.spec_token_record(),
    {
        &self.record
    }

    /// Gives back the memory of the token record's block for the next step, and whose block it is.
    /// The bytes are as they were, which says nothing of what a GPU has. The group is used up.
    pub fn into_block(self) -> (r: (Vec<u8>, Option<(usize, ColumnEnds)>))
        ensures
            r.0@ == self.spec_token_record().block() && r.1 == self.spec_token_record().lent(),
    {
        self.record.into_bytes()
    }
}

impl CheckedStepInvocations {
    /// How many records go out before the token record: one for each run of every block table.
    /// `None`: more than a `u64` counts.
    pub fn runs(&self) -> (n: Option<u64>)
        ensures
            n matches Some(n) ==> n == all_runs(self.updates()).len(),
            n is None ==> all_runs(self.updates()).len() > u64::MAX,
    {
        let mut n: u64 = 0;
        let mut i: usize = 0;
        proof {
            reveal(runs_of_tables_below);
        }
        while i < self.sent.rows()
            invariant
                i <= self.sent@.len() && n == runs_of_tables_below(self.sent, i as int).len(),
            decreases self.sent@.len() - i,
        {
            let more = self.sent.row(i).len() as u64;
            proof {
                reveal(runs_of_tables_below);
                assert(runs_of_tables_below(self.sent, i + 1).len() == n + more);
                lemma_runs_grow(self.sent, i + 1, self.sent@.len() as int);
            }
            n = n.checked_add(more)?;
            i += 1;
        }
        Some(n)
    }

    /// The runs of each table, one list for each.
    pub closed spec fn updates(self) -> Ragged<TableRun> {
        self.sent
    }

    /// What the updates do to each table; `None`: the record's plan does not read that one.
    pub closed spec fn tables(self) -> Seq<Option<StepTableUpdate>> {
        self.tables@
    }

    /// The token record's block.
    pub closed spec fn record(self) -> CheckedBlock {
        self.record
    }

    /// Gives back the memory of the token record's block, and whose block it is, for a step that is
    /// not submitted after all.
    pub fn into_block(self) -> (r: (Vec<u8>, Option<(usize, ColumnEnds)>))
        ensures
            r.0@ == self.record().block() && r.1 == self.record().lent(),
    {
        self.record.into_bytes()
    }

    /// The step was checked against the tables as `s` has them.
    pub closed spec fn checked_against_tables(self, s: TableState) -> bool {
        made_of(self.changes@, self.tables(), s.tables()) && counts_made(
            self.changes@,
            self.record.made(),
        )
    }

    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        self.changes@.len() == self.tables().len() && step_checked(
            self.record,
            self.updates(),
            self.tables(),
        )
    }
}

/// The part `t` is what the changes `x` do to the table `b`, and they leave alone the rows after
/// the step's batched requests.
spec fn part_matches_changes(x: TableChanges, t: Option<StepTableUpdate>, b: BlockTable) -> bool {
    match (t, x.words) {
        (Some(t), Some(c)) => {
            &&& b.numbers_right(x.marks@, x.pages@)
            &&& x.pages@.units@.len() <= b.rows() && other_table_rows_unchanged(
                b.words(),
                patched(b.words(), c@),
                b.width(),
                x.pages@.units,
            )
            &&& t.rows == b.rows() && changes_ok(c@, b.words().len() as int, b.pool())
            &&& t.update == (TableUpdate {
                before: b.words(),
                after: patched(b.words(), c@),
                width: b.width(),
                held: b.held(),
                sent: t.update.sent,
            })
        },
        (None, None) => true,
        _ => false,
    }
}

/// The parts are what the changes do to the tables, one for one.
#[verifier::opaque]
spec fn made_of(
    c: Seq<TableChanges>,
    parts: Seq<Option<StepTableUpdate>>,
    tables: Seq<BlockTable>,
) -> bool {
    c.len() == tables.len() && parts.len() == tables.len() && forall|i: int|
        0 <= i < tables.len() ==> part_matches_changes(c[i], #[trigger] parts[i], tables[i])
}

/// For each table that the plan of the step `m` reads, the changes `c` carry how many pages each
/// batched request has there. They change no other table.
#[verifier::opaque]
spec fn counts_made(c: Seq<TableChanges>, m: InvocationCheckInputs) -> bool {
    forall|i: int|
        0 <= i < c.len() ==> ((#[trigger] c[i]).words is Some <==> plan_reads_block_table(m, i))
            && (plan_reads_block_table(m, i) ==> c[i].pages@ == m.pages[i] && c[i].used@
            == counts_of(record_page_lists(m, i)) && same_voucher(
            c[i].voucher@,
            m.pages[i].voucher@,
        ) && c[i].own@ == m.pages[i].owns() && c[i].gone@ == m.pages[i].firsts()
            && m.pages[i].lone())
}

/// **`TableState::used` of table `i` once the step `m` was submitted**; `was`: before it. A table
/// that the step's plan does not read keeps its counts.
// verus-lint: allow(no-new-open-spec): one choice, which the session's bound on a pass reads
pub open spec fn used_after(m: InvocationCheckInputs, i: int, was: Seq<usize>) -> Seq<usize> {
    if plan_reads_block_table(m, i) {
        counts_of(record_page_lists(m, i))
    } else {
        was
    }
}

/// **The block tables of a session that goes on**, one for each store whose units the GPU looks up.
/// No step's records are being submitted, and none failed. There is one state for all GPUs: every
/// record of an update writes its run on each of them, and one that did not reach them all ends the
/// session.
pub struct TableState {
    tables: Vec<BlockTable>,
}

/// **A session's block tables while a step's records are being submitted.** All that can be done
/// with them is to say how that went.
pub struct TablesInFlight {
    tables: Vec<BlockTable>,
    /// The words of each table that the records change.
    changes: Vec<TableChanges>,
}

impl TableState {
    /// The tables, one for each store whose units the GPU looks up.
    pub closed spec fn tables(self) -> Seq<BlockTable> {
        self.tables@
    }

    /// For each table the words of the last step that changed it and whose records were all
    /// submitted: what each GPU holds once they ran there. `None`: no step has sent the table.
    pub closed spec fn submitted(self) -> Seq<Option<Seq<u32>>> {
        self.tables@.map_values(|t: BlockTable| words_at(t))
    }

    /// How many pages each batched request has in table `i`, in the last submitted step whose plan
    /// reads that table.
    pub closed spec fn used(self, i: int) -> Seq<usize> {
        self.tables@[i].used()
    }

    /// **The issuer `id` gave the number of each list that stands in table `i`**, whichever step
    /// brought it.
    pub closed spec fn table_vouched(self, i: int, id: Loc) -> bool {
        self.tables@[i].vouched(id)
    }

    /// **From the tables `was`, the step `m` was sent, with each table that its plan reads**. An
    /// issuer that gave the numbers in a table before, and those of the step for it, has given the
    /// numbers in it.
    #[verifier::opaque]
    pub open spec fn tables_sent_for_step(self, was: TableState, m: InvocationCheckInputs) -> bool {
        self.tables().len() == was.tables().len() && forall|i: int, id: Loc|
            0 <= i < self.tables().len() && was.table_vouched(i, id) && (plan_reads_block_table(
                m,
                i,
            ) ==> m.pages[i].vouched(id)) ==> #[trigger] self.table_vouched(i, id)
    }

    /// **The issuer `id` gave the numbers of the lists that stand in the tables.**
    #[verifier::opaque]
    pub open spec fn vouched(self, id: Loc) -> bool {
        forall|i: int| 0 <= i < self.tables().len() ==> #[trigger] self.table_vouched(i, id)
    }

    /// **One issuer gave the numbers in the tables and those of the step `pages`**, so that a
    /// number stands for one list. This is asked before the tables are compared.
    #[verifier::opaque]
    pub open spec fn agrees(self, pages: Seq<BatchPages>) -> bool {
        exists|id: Loc| #[trigger] self.vouched(id) && all_vouched(pages, id)
    }

    /// `agrees` follows if the issuer `id` gave both.
    pub proof fn lemma_agrees(self, pages: Seq<BatchPages>, id: Loc)
        requires
            self.vouched(id) && all_vouched(pages, id),
        ensures
            self.agrees(pages),
    {
        reveal(TableState::agrees);
    }

    /// If `agrees` holds, table `i` goes with the pages of its store (`goes_with`).
    proof fn lemma_goes(self, pages: Seq<BatchPages>, i: int)
        requires
            self.agrees(pages) && 0 <= i < self.tables().len() && i < pages.len(),
        ensures
            self.tables()[i].goes_with(pages[i]),
    {
        reveal(TableState::agrees);
        reveal(TableState::vouched);
        reveal(all_vouched);
        reveal(BlockTable::goes_with);
        let id = choose|id: Loc| #[trigger] self.vouched(id) && all_vouched(pages, id);
        assert(self.table_vouched(i, id) && pages[i].vouched(id));
        assert(pages[i].lone()) by {
            reveal(BatchPages::vouched);
        }
    }

    /// How many rows each table has, and how many entries a row. No step changes them.
    pub closed spec fn shapes(self) -> Seq<(int, int)> {
        shapes_of(self.tables@)
    }

    /// For each table how many units its store has, which its words name. No step changes it.
    pub closed spec fn pools(self) -> Seq<int> {
        pools_of(self.tables@)
    }

    /// The numbers of `shapes`, read off the tables.
    pub fn sizes(&self) -> (r: Vec<(usize, usize)>)
        requires
            self.wf(),
        ensures
            r@.len() == self.shapes().len(),
            forall|i: int|
                0 <= i < r@.len() ==> self.shapes()[i] == (
                    (#[trigger] r@[i]).0 as int,
                    r@[i].1 as int,
                ),
    {
        let mut r: Vec<(usize, usize)> = Vec::new();
        let mut i: usize = 0;
        while i < self.tables.len()
            invariant
                self.wf() && i <= self.tables@.len() && r@.len() == i,
                forall|j: int|
                    0 <= j < i ==> self.shapes()[j] == (
                        (#[trigger] r@[j]).0 as int,
                        r@[j].1 as int,
                    ),
            decreases self.tables@.len() - i,
        {
            r.push(self.tables[i].size());
            i += 1;
        }
        r
    }

    /// Table `i`, if some step sent it: the engine's own copy of what each GPU holds once the
    /// records that carry it ran there.
    pub fn sent_table(&self, i: usize) -> (r: Option<&BlockTable>)
        requires
            self.wf(),
        ensures
            r matches Some(t) ==> {
                &&& i < self.tables().len() && *t == self.tables()[i as int] && t.wf() && t.stands()
                    && t.held()
                &&& self.submitted()[i as int] == Some(t.words()) && self.shapes()[i as int] == (
                    t.rows(),
                    t.width(),
                ) && self.pools()[i as int] == t.pool()
            },
            r is None ==> i >= self.tables().len() || !self.tables()[i as int].held(),
    {
        if i < self.tables.len() && self.tables[i].is_sent() {
            assert(self.tables@[i as int].wf() && self.tables@[i as int].stands());
            Some(&self.tables[i])
        } else {
            None
        }
    }

    /// The invariant of the state.
    pub closed spec fn wf(self) -> bool {
        tables_wf(self.tables@)
    }

    /// The state at verified startup of a session with these tables, one for each store whose units
    /// the GPU looks up.
    pub fn open(tables: Vec<BlockTable>) -> (s: TableState)
        requires
            forall|i: int|
                0 <= i < tables@.len() ==> (#[trigger] tables@[i]).wf() && !tables@[i].held(),
        ensures
            s.wf() && s.tables() == tables@,
            forall|i: int| 0 <= i < s.submitted().len() ==> #[trigger] s.submitted()[i] is None,
    {
        proof {
            assert forall|i: int| 0 <= i < tables@.len() implies (#[trigger] tables@[i]).wf()
                && tables@[i].stands() by {
                tables@[i].lemma_unsent();
            }
        }
        TableState { tables }
    }

    /// **The bytes of a checked step, to be submitted**: the runs of the tables in order, then the
    /// token record. The state is used up, and [`TablesInFlight::settle`] gives it back.
    ///
    /// Only the session's submission may call this and `settle`: lint `table-send-callsite`.
    pub fn send_checked(self, c: CheckedStepInvocations) -> (r: (
        StepInvocationBytes,
        TablesInFlight,
    ))
        requires
            self.wf() && c.checked_against_tables(self),
        ensures
            r.1.wf(),
            r.0.spec_updates() == c.updates() && step_checked(c.record(), c.updates(), c.tables()),
            c.tables().len() == self.tables().len() && r.1.submitted_words_after().len()
                == self.tables().len(),
            forall|i: int|
                0 <= i < c.tables().len() ==> match #[trigger] c.tables()[i] {
                    Some(t) => {
                        &&& r.1.submitted_words_after()[i] == Some(t.update.after)
                        &&& t.update.held <==> self.submitted()[i] is Some
                        &&& self.submitted()[i] matches Some(w) ==> t.update.before == w
                    },
                    None => r.1.submitted_words_after()[i] == self.submitted()[i],
                },
            r.1.shapes() == self.shapes() && r.1.pools() == self.pools(),
            r.0.spec_token_record() == c.record(),
            forall|i: int|
                0 <= i < self.tables().len() ==> #[trigger] r.1.used_left(i) == used_after(
                    c.record().made(),
                    i,
                    self.used(i),
                ),
            forall|i: int, id: Loc|
                0 <= i < self.tables().len() && self.table_vouched(i, id) && (
                plan_reads_block_table(c.record().made(), i) ==> c.record().made().pages[i].vouched(
                    id,
                )) ==> #[trigger] r.1.vouched_left(i, id),
    {
        proof {
            use_type_invariant(&c);
        }
        proof {
            reveal(made_of);
            assert forall|i: int| 0 <= i < self.tables@.len() implies change_fits(
                #[trigger] c.changes@[i],
                self.tables@[i],
            ) && part_matches_changes(c.changes@[i], c.tables()[i], self.tables@[i]) by {
                assert(part_matches_changes(c.changes@[i], c.tables@[i], self.tables@[i]));
                assert(table_checked(c.record.made(), i, c.sent@[i], c.tables@[i])) by {
                    reveal(step_checked);
                }
                reveal(table_checked);
                reveal(counts_made);
            }
        }
        let out = TablesInFlight { tables: self.tables, changes: c.changes };
        proof {
            assert forall|i: int| 0 <= i < self.tables@.len() implies #[trigger] out.used_left(i)
                == used_after(c.record.made(), i, self.used(i)) by {
                reveal(counts_made);
                assert(out.changes@[i] == c.changes@[i]);
            }
            assert forall|i: int, id: Loc|
                0 <= i < self.tables@.len() && self.table_vouched(i, id) && (plan_reads_block_table(
                    c.record.made(),
                    i,
                ) ==> c.record.made().pages[i].vouched(id)) implies #[trigger] out.vouched_left(
                i,
                id,
            ) by {
                reveal(counts_made);
                assert(out.changes@[i] == c.changes@[i]);
            }
        }
        (StepInvocationBytes { updates: c.sent, record: c.record }, out)
    }
}

/// Every table meets its invariant.
spec fn tables_wf(ts: Seq<BlockTable>) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> (#[trigger] ts[i]).wf() && ts[i].stands()
}

/// **After the step `c` the issuer `id` has given the numbers in the tables**, if it gave those
/// before the step and those of the step.
pub proof fn lemma_vouched_after(
    was: TableState,
    now: TableState,
    c: CheckedStepInvocations,
    id: Loc,
)
    requires
        now.tables_sent_for_step(was, c.record().made()) && step_checked(
            c.record(),
            c.updates(),
            c.tables(),
        ),
        was.vouched(id) && all_vouched(c.record().made().pages, id),
    ensures
        now.vouched(id),
{
    let m = c.record().made();
    reveal(step_checked);
    reveal(block_checked);
    reveal(all_vouched);
    reveal(TableState::tables_sent_for_step);
    reveal(TableState::vouched);
    assert forall|i: int| 0 <= i < now.tables().len() implies #[trigger] now.table_vouched(
        i,
        id,
    ) by {
        assert(was.table_vouched(i, id));
        if plan_reads_block_table(m, i) {
            assert(m.pages[i].vouched(id));
        }
    }
}

/// In tables that were never sent there are no numbers, so any issuer may be said to have given
/// them.
pub proof fn lemma_unsent_vouched(s: TableState, id: Loc)
    requires
        forall|i: int| 0 <= i < s.tables().len() ==> #[trigger] s.submitted()[i] is None,
    ensures
        s.vouched(id),
{
    reveal(TableState::vouched);
    assert forall|i: int| 0 <= i < s.tables().len() implies #[trigger] s.table_vouched(i, id) by {
        assert(s.submitted()[i] is None);
        s.tables()[i].lemma_unsent_vouched(id);
    }
}

/// The issuer `id` gave the numbers of the lists of each store.
#[verifier::opaque]
pub open spec fn all_vouched(pages: Seq<BatchPages>, id: Loc) -> bool {
    forall|i: int| 0 <= i < pages.len() ==> (#[trigger] pages[i]).vouched(id)
}

/// The changes, if there are any, are to words that the table has, and they leave the pages of the
/// step's batched requests there.
spec fn change_fits(c: TableChanges, t: BlockTable) -> bool {
    c.words matches Some(w) ==> changes_ok(w@, t.words().len() as int, t.pool()) && pages_there(
        patched(t.words(), w@),
        t.width(),
        c.pages@.units,
    ) && c.used@ == counts_of(c.pages@.units) && t.numbers_right(c.marks@, c.pages@)
        && same_voucher(c.voucher@, c.pages@.voucher@) && c.own@ == c.pages@.owns() && c.gone@
        == c.pages@.firsts() && c.pages@.lone() && c.pages@.units@.len() <= t.rows()
        && other_table_rows_unchanged(t.words(), patched(t.words(), w@), t.width(), c.pages@.units)
}

/// The issuer `id` gave the numbers in `t` and, if the changes `c` are of this table, those of
/// their step.
spec fn vouched_at(t: BlockTable, c: TableChanges, id: Loc) -> bool {
    t.vouched(id) && (c.words is Some ==> c.pages@.vouched(id))
}

/// The words that the last submitted update of `t` left, if one went out.
spec fn words_at(t: BlockTable) -> Option<Seq<u32>> {
    if t.held() {
        Some(t.words())
    } else {
        None
    }
}

/// What `words_at` is once the changes `c` were submitted.
spec fn words_after_changes(t: BlockTable, c: Option<Vec<(usize, u32)>>) -> Option<Seq<u32>> {
    match c {
        Some(c) => Some(patched(t.words(), c@)),
        None => words_at(t),
    }
}

/// How many pages each batched request has in table `t` once a step with the changes `c` was
/// submitted: the step's own counts, or the earlier ones if the step's plan does not read the
/// table.
spec fn used_at(t: BlockTable, c: TableChanges) -> Seq<usize> {
    if c.words is Some {
        c.used@
    } else {
        t.used()
    }
}

/// How many rows each table has, and how many entries a row.
spec fn shapes_of(ts: Seq<BlockTable>) -> Seq<(int, int)> {
    ts.map_values(|t: BlockTable| (t.rows(), t.width()))
}

/// How many units the store of each table has.
spec fn pools_of(ts: Seq<BlockTable>) -> Seq<int> {
    ts.map_values(|t: BlockTable| t.pool())
}

impl TablesInFlight {
    /// What `submitted` is once the step's records were all submitted.
    pub closed spec fn submitted_words_after(self) -> Seq<Option<Seq<u32>>> {
        Seq::new(
            self.tables@.len(),
            |i: int| words_after_changes(self.tables@[i], self.changes@[i].words),
        )
    }

    /// What `TableState::used` of table `i` is once the step's records were all submitted.
    pub closed spec fn used_left(self, i: int) -> Seq<usize> {
        used_at(self.tables@[i], self.changes@[i])
    }

    /// The issuer `id` gave the numbers that are in table `i` once the step's records were all
    /// submitted.
    pub closed spec fn vouched_left(self, i: int, id: Loc) -> bool {
        vouched_at(self.tables@[i], self.changes@[i], id)
    }

    /// The same as `TableState::shapes`.
    pub closed spec fn shapes(self) -> Seq<(int, int)> {
        shapes_of(self.tables@)
    }

    /// The same as `TableState::pools`.
    pub closed spec fn pools(self) -> Seq<int> {
        pools_of(self.tables@)
    }

    /// The invariant: the changes fit the tables.
    pub closed spec fn wf(self) -> bool {
        &&& self.changes@.len() == self.tables@.len() && tables_wf(self.tables@)
        &&& forall|i: int|
            0 <= i < self.tables@.len() ==> change_fits(
                #[trigger] self.changes@[i],
                self.tables@[i],
            )
    }

    /// **Says how the submission of the step went.** `all` is `Ok` if every record of it was
    /// submitted, those of the update and the token record. Only then is there a state for the next
    /// step, which is compared with these words. **After any error there is none**, whatever the
    /// error says was queued. `all` is what the submission itself returned: only the call that
    /// submits the group may give it.
    pub fn settle<E>(self, all: &Result<(), E>) -> (r: Option<TableState>)
        requires
            self.wf(),
        ensures
            *all is Err <==> r is None,
            r matches Some(s) ==> s.wf() && s.submitted() == self.submitted_words_after()
                && s.shapes() == self.shapes() && s.pools() == self.pools(),
            r matches Some(s) ==> forall|i: int|
                0 <= i < s.tables().len() ==> #[trigger] s.used(i) == self.used_left(i),
            r matches Some(s) ==> forall|i: int, id: Loc|
                0 <= i < s.tables().len() && self.vouched_left(i, id)
                    ==> #[trigger] s.table_vouched(i, id),
    {
        if all.is_err() {
            return None;
        }
        let ghost (was, had) = (self.tables@, self.changes@);
        // From the last table to the first: what a table keeps of the step is moved into it, not
        // copied.
        let (mut tables, mut changes) = (self.tables, self.changes);
        while let Some(c) = changes.pop()
            invariant
                changes@.len() <= tables@.len() == was.len() == had.len() && changes@ == had.take(
                    changes@.len() as int,
                ),
                tables_wf(tables@),
                forall|j: int| 0 <= j < was.len() ==> change_fits(#[trigger] had[j], was[j]),
                forall|j: int|
                    changes@.len() <= j < was.len() ==> words_at(#[trigger] tables@[j])
                        == words_after_changes(was[j], had[j].words),
                forall|j: int|
                    changes@.len() <= j < was.len() ==> (#[trigger] tables@[j]).used() == used_at(
                        was[j],
                        had[j],
                    ),
                forall|j: int, id: Loc|
                    changes@.len() <= j < was.len() && vouched_at(was[j], had[j], id)
                        ==> #[trigger] tables@[j].vouched(id),
                forall|j: int| 0 <= j < changes@.len() ==> #[trigger] tables@[j] == was[j],
                shapes_of(tables@) == shapes_of(was) && pools_of(tables@) == pools_of(was),
            ensures
                changes@.len() == 0,
            decreases changes@.len(),
        {
            let i = changes.len();
            let ghost before = tables@;
            proof {
                assert(c == had[i as int]);
                assert(changes@ =~= had.take(i as int));
                assert(change_fits(had[i as int], was[i as int]));
                assert(before[i as int] == was[i as int]);
                assert(before[i as int].wf() && before[i as int].stands());
            }
            if let Some(words) = c.words {
                let t = &mut tables[i];
                t.submitted(
                    words.as_slice(),
                    (c.used, c.own, c.gone, c.marks.as_slice()),
                    c.voucher,
                    c.pages,
                );
            }
            proof {
                assert(forall|j: int|
                    0 <= j < was.len() && j != i ==> #[trigger] tables@[j] == before[j]);
                assert(shapes_of(tables@) =~= shapes_of(before));
                assert(pools_of(tables@) =~= pools_of(before));
            }
        }
        let s = TableState { tables };
        proof {
            assert(s.submitted() =~= self.submitted_words_after());
            assert forall|j: int| 0 <= j < s.tables().len() implies #[trigger] s.used(j)
                == self.used_left(j) by {
                assert(tables@[j].used() == used_at(was[j], had[j]));
            }
            assert forall|j: int, id: Loc|
                0 <= j < s.tables().len() && self.vouched_left(
                    j,
                    id,
                ) implies #[trigger] s.table_vouched(j, id) by {
                assert(tables@[j].vouched(id));
            }
        }
        Some(s)
    }
}

/// The lists of the state have one entry for each table, read off that table.
pub proof fn lemma_tables_of(s: TableState)
    ensures
        s.shapes().len() == s.tables().len() && s.pools().len() == s.tables().len()
            && s.submitted().len() == s.tables().len(),
        forall|i: int|
            0 <= i < s.tables().len() ==> {
                let t = #[trigger] s.tables()[i];
                &&& s.shapes()[i] == (t.rows(), t.width()) && s.pools()[i] == t.pool() && s.used(i)
                    == t.used()
                &&& s.submitted()[i] == if t.held() {
                    Some(t.words())
                } else {
                    None
                }
            },
{
}

/// A step has one part for each table of the state that it was made on.
pub proof fn lemma_parts_len(c: CheckedStepInvocations, s: TableState)
    requires
        c.checked_against_tables(s),
    ensures
        c.tables().len() == s.tables().len(),
{
    reveal(made_of);
}

/// **What a step notes of table `i` fits the session's**: its shape, and its words, which fill the
/// rows and name only units of the store. The step starts from what the GPUs were last sent.
pub proof fn lemma_part_noted(c: CheckedStepInvocations, s: TableState, i: int)
    requires
        s.wf(),
        c.checked_against_tables(s),
        0 <= i < s.tables().len(),
    ensures
        c.tables().len() == s.tables().len(),
        c.tables()[i] matches Some(t) ==> {
            &&& s.shapes()[i] == (t.rows, t.update.width) && t.update.after.len() == t.update.width
                * t.rows
            &&& 0 < t.rows && 0 < t.update.width && super::block_table::words_below(
                t.update.after,
                s.pools()[i],
            )
            &&& t.update.held <==> s.submitted()[i] is Some
            &&& s.submitted()[i] matches Some(w) ==> t.update.before == w
        },
{
    reveal(made_of);
    let b = s.tables@[i];
    assert(part_matches_changes(c.changes@[i], c.tables@[i], b) && b.wf());
    if let (Some(t), Some(n)) = (c.tables@[i], c.changes@[i].words) {
        super::block_table::lemma_patched_fills(b, n@);
    }
}

/// The first parameter outside its range.
pub(super) fn outside(v: &[i64], ranges: &[(i64, i64)]) -> (r: Option<usize>)
    ensures
        r is None ==> in_ranges(v@, ranges@),
{
    if v.len() != ranges.len() {
        return Some(ranges.len());
    }
    let mut p: usize = 0;
    while p < v.len()
        invariant
            p <= v@.len() == ranges@.len(),
            forall|k: int| 0 <= k < p ==> ranges@[k].0 <= #[trigger] v@[k] <= ranges@[k].1,
        decreases v@.len() - p,
    {
        if v[p] < ranges[p].0 || v[p] > ranges[p].1 {
            return Some(p);
        }
        p += 1;
    }
    proof {
        reveal(in_ranges);
    }
    None
}

/// **Joins a checked block with what its step does to the block tables**: the words that change
/// there and the runs that go to the GPUs. A step whose pages a table does not take is refused, and
/// the block's bytes come back.
pub(super) fn with_tables(
    g: &CheckedStep<'_>,
    record: CheckedBlock,
    table_state: &TableState,
) -> (r: Result<CheckedStepInvocations, (StepInvocationsFault, Vec<u8>)>)
    requires
        judged_for(record, *g) && block_checked(record.block(), record.made()),
        table_state.wf() && table_state.agrees(g.pages@),
    ensures
        r matches Ok(c) ==> {
            &&& c.record() == record && judged_for(c.record(), *g)
            &&& step_checked(c.record(), c.updates(), c.tables())
            &&& c.checked_against_tables(*table_state)
        },
        r matches Err(e) ==> e.1@ == record.block(),
{
    match TablesAhead::of(g.places.cells.as_slice(), g.pages, table_state) {
        Ok(t) => Ok(t.with(record, Ghost(*g), Ghost(*table_state))),
        Err(e) => Err((e, record.into_bytes().0)),
    }
}

} // verus!

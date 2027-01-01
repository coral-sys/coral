//! **One step's block for a plan that the writer covers** ([`BlockBuilder`]). The numbers of the
//! batch say whether the step meets the plan. The block is then written in place, and a proof makes
//! it a checked block. The plan's one block goes out with the record and comes back after it
//! ([`BlockBuilder::return_block`]). None of its words is read back, except for the facts that no
//! law gives (`ask_facts`). The tokens that a step goes on from may come last: `open_block` runs
//! before the wait for them, and `close_block` after it. A step that does not meet the plan is
//! refused, and the block stays with the plan.
use super::super::opened::OpenedPlan;
use super::super::record_check::{CheckedBlock, InvocationPlaces};
use super::super::record_group::{find_unread_fed_token, CheckedStep};
#[cfg(verus_keep_ghost)]
use super::super::record_group::{fed_given, judged_for, lemma_links_known, links_known};
use super::super::record_states::UnitWordsByStore;
use super::super::record_keys::InvocationKeys;
#[cfg(verus_keep_ghost)]
use super::super::record_check::block_checked;
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use super::super::record_leaves::leaf_reads_at;
use super::super::record_params::ParamNames;
use super::super::record_uploads::{BlockUpload, BlockUploads, UploadFault};
use super::super::FactCause;
use super::super::record_writer::PlanBlockWriter;
#[cfg(verus_keep_ghost)]
use super::super::record_write_states::one_table;
use super::super::written::block::{from_written, open_written, ready, BlockProofFault, PlanBlockProof};
#[cfg(verus_keep_ghost)]
use super::super::written::{
    block::{
        env_grows, feed_said, lemma_none_came, lemma_ready_came, lemma_step_given, plan_shown,
        gives_of, step_given, step_ready, values_met, tokens_came,
    },
    cells::cells_fit,
    plan::{block_written, batch_fits, store_fits, ClientLeavesOfPlan},
    cell_laws::runs as runs_step,
    own_laws::{laws_promised, lemma_batch_owned, way_fits_own, writer_fits, own_wrote},
    place_laws::{place_at, places_in},
    plan_laws::{
        asks_fit, asks_ready, lemma_stays, place_asked, place_in_map, place_met, value_met,
    },
};
use super::super::written::plan_laws::PlanAsks;
use super::super::written::rows_give::{PageMarks, StepFault};
use super::super::written::uploads::ask_facts;
use super::super::owned_rows::OwnedStores;
use super::super::rows_most::BatchNumbers;
#[cfg(verus_keep_ghost)]
use super::super::{
    owned_rows::{pages_owned, batch_owned, store_owned},
    rows_most::most_of,
};
#[cfg(verus_keep_ghost)]
use super::room::batch_known;
use super::block::{BlockColumn, ColumnContent};
use super::kept::{BlockColumns, ColumnEnds, ReusedBlock};
use super::listed::ListedBatch;
use super::room::has_room;
use super::rows::{RequestInputWords, BatchSource};
use super::plugin_table::PluginBlockTable;
#[cfg(verus_keep_ghost)]
use super::plugin_table::{
    claims_of, lemma_claims_beside, lemma_held_stays, lemma_held_stays_one, table_held,
};
use super::writer::{OwnTablesWriter, PluginTableWriter};
#[cfg(verus_keep_ghost)]
use super::{
    block::{
        input_alike, lemma_input_says, lemma_others_stay, lemma_says_alike, room_in, batches_alike,
        says,
    },
    kept::{late_of, of_input},
    listed::{
        is_late, lemma_runs_grow, lemma_late_tokens_alone, lemma_tokens_came,
        lemma_late_tokens_one_input, number_right, input_run_at, run_right, input_runs_right,
        late_tokens_right,
    },
    tables::tables_right,
    tables_written::{
        all_room, tables_match_batch, between, lemma_between_alike, lemma_columns_give_block,
        lemma_value_met, lemma_values_grow, batch_matches_step, values_are,
    },
    writer::{
        lemma_wrote_came, lemma_wrote_same, batch_for, says_of, writer_right, writer_wrote,
        wrote_stays,
    },
};
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use super::super::record_writer::LeafWriteSpec;
use coral_plan_ir::data::{AssertData, ContractData};
use coral_graph_ir::ids::NodeIx;
use coral_runtime_session_tables::lineage::FedToken;
use coral_plan_dataflow::block_table::BlockTable;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::only_columns;
use coral_plan_dataflow::table_writer::TableWriter;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::only;
use vstd::prelude::*;

pub use fault::BlockBuilderFault;

mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::BlockProofFault;
    use vstd::prelude::*;

    verus! {

/// Why the blocks of a plan cannot be written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockBuilderFault {
    /// A table of the block has no column, two tables share a byte, or one leaves the block.
    Columns,
    /// The plan has a fact that does not follow from a block that is written right.
    UnprovedFact(BlockProofFault),
}

} // verus!
}

verus! {

/// What is kept for a plan from verified startup on: what verified startup showed of it, its
/// columns, and the block of its last record.
pub struct BlockBuilder<W, T> {
    plan: PlanBlockProof,
    columns: BlockColumns,
    /// The plugin's writer of the tables that a kernel of the plan wants in a form of its own.
    writer: Option<PluginTableWriter<W>>,
    /// The plugin's own table of the block, read by a kernel of the plan. What the kernels state of
    /// its words is judged on each finished block.
    table: Option<PluginBlockTable<T>>,
    /// The block. `None`: it is out with a record.
    kept: Option<ReusedBlock>,
}

/// The value that ask `i` names lies in its range at each token.
spec fn ask_met<R: BatchSource>(k: PlanAsks, w: PlanBlockWriter, batch: &R, i: int) -> bool {
    let v = k.values@[i];
    v.leaf < w.leaves_plan@.len() && v.at.elem < w.leaves_plan@[v.leaf as int].elem_count
        && between(
        batch,
        (v.leaf as int, w.leaves_plan@[v.leaf as int].picked_only, v.at.elem as int),
        (v.at.lo as int, v.at.hi as int),
        v.fed && w.feed_plan is Some,
    )
}

/// Whether each value lies where the plan asks, except those of input `late`. `Err`: one does not.
fn values_fit<R: BatchSource>(
    k: &PlanAsks,
    w: &PlanBlockWriter,
    batch: &R,
    late: Option<usize>,
) -> (r: Result<(), StepFault>)
    requires
        batch.wf(),
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < k.values@.len() && !is_late(late, k.values@[i].leaf as int)
                ==> #[trigger] ask_met(*k, *w, batch, i),
{
    let mut i: usize = 0;
    while i < k.values.len()
        invariant
            i <= k.values@.len() && batch.wf(),
            forall|j: int|
                0 <= j < i && !is_late(late, k.values@[j].leaf as int) ==> #[trigger] ask_met(
                    *k,
                    *w,
                    batch,
                    j,
                ),
        decreases k.values@.len() - i,
    {
        let v = &k.values[i];
        let skip = match late {
            Some(x) => x == v.leaf,
            None => false,
        };
        if skip {
            i += 1;
            continue;
        }
        if v.leaf >= w.leaves_plan.len() || v.at.elem >= w.leaves_plan[v.leaf].elem_count {
            return Err(StepFault::Value { leaf: v.leaf, batch_index: None });
        }
        if let Err(batch_index) = batch.values_between(
            v.leaf,
            w.leaves_plan[v.leaf].picked_only,
            v.at.elem,
            (v.at.lo, v.at.hi),
            v.fed && w.feed_plan.is_some(),
        ) {
            return Err(StepFault::Value { leaf: v.leaf, batch_index });
        }
        assert(ask_met(*k, *w, batch, i as int)) by {
            reveal(between);
        }
        i += 1;
    }
    Ok(())
}

/// Whether each late token lies where the plan asks of input `x`, which is the one input of `rows`.
/// `Err`: one does not.
fn late_tokens_fit<R: BatchSource>(k: &PlanAsks, x: usize, batch: &R) -> (r: Result<(), StepFault>)
    requires
        batch.wf(),
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < k.values@.len() && k.values@[i].leaf == x ==> #[trigger] late_token_in(
                *k,
                batch,
                i,
            ),
{
    let mut i: usize = 0;
    while i < k.values.len()
        invariant
            i <= k.values@.len() && batch.wf(),
            forall|j: int|
                0 <= j < i && k.values@[j].leaf == x ==> #[trigger] late_token_in(*k, batch, j),
        decreases k.values@.len() - i,
    {
        let v = &k.values[i];
        if v.leaf == x {
            if v.at.elem != 0 {
                return Err(StepFault::Value { leaf: x, batch_index: None });
            }
            if let Err(batch_index) = batch.values_between(0, false, 0, (v.at.lo, v.at.hi), false) {
                return Err(StepFault::Value { leaf: x, batch_index });
            }
            assert(late_token_in(*k, batch, i as int)) by {
                reveal(between);
            }
        }
        i += 1;
    }
    Ok(())
}

/// Each value of the one input of `rows` lies where ask `i` says.
// verus-lint: allow(no-new-open-spec): the term that `late_tokens_fit` is matched on
spec fn late_token_in<R: BatchSource>(k: PlanAsks, batch: &R, i: int) -> bool {
    k.values@[i].at.elem == 0 && between(
        batch,
        (0, false, 0),
        (k.values@[i].at.lo as int, k.values@[i].at.hi as int),
        false,
    )
}

/// `rows` say what the step `g` gives, except for the values of the late input.
#[verifier::opaque]
spec fn batch_is_given(
    listed: ListedBatch,
    w: PlanBlockWriter,
    g: CheckedStep,
    batch: Batch,
    late: Option<usize>,
) -> bool {
    &&& listed.wf() && listed.batch() == batch && listed.stores() == g.pages@.len()
        && listed.late_input() == late && listed.input_list() == w.leaves_plan@
    &&& forall|e: int| 0 <= e < g.pages@.len() ==> #[trigger] listed.pages(e) == g.pages@[e]
    &&& listed.fed() == feed_said(g.feed) && listed.token_aux_inputs() == g.aux_inputs@
        && listed.unit_stores() == g.words.den().len()
    &&& forall|i: int|
        0 <= i < g.words.den().len() ==> #[trigger] listed.said(i) == g.words.den()[i]
    &&& forall|x: int|
        0 <= x < w.leaves_plan@.len() && !is_late(late, x) ==> #[trigger] values_are(
            &listed,
            x,
            w.leaves_plan@[x],
            g.leaves.env@,
        )
}

/// **What the caller shows of the numbers of `g`** before a block is opened, for the side `s` whose
/// plan `w` writes: the runs of each batched request say what the leaves hold, except for the late
/// tokens. No step checks it at run time.
#[verifier::opaque]
pub open spec fn input_runs_shown(s: BlockBuilderPlan, w: PlanBlockWriter, g: CheckedStep) -> bool {
    *g.keys matches InvocationKeys::Tokens(b) ==> {
        &&& input_runs_right(
            *b,
            w.leaves_plan@,
            late_of(s.columns.late),
            g.leaves.env@,
            g.leaves.runs@,
        )
        &&& place_values_match_batch(s.plan.asks, w, late_of(s.columns.late), *b, g.leaves.env@)
    }
}

/// **Each leaf that the plan's facts tie to a store holds the position of each token**, except the
/// late tokens' input. This follows from the rule, which said that such a leaf holds positions
/// (`StepRule::is_place`). Nobody compares a number.
#[verifier::opaque]
pub open spec fn place_values_match_batch(
    k: PlanAsks,
    w: PlanBlockWriter,
    late: Option<usize>,
    b: Batch,
    env: Env,
) -> bool {
    forall|i: int|
        0 <= i < k.places@.len() && !is_late(late, k.places@[i].leaf as int)
            ==> #[trigger] place_in_map(k, w, b, env, i)
}

/// **A plan whose facts tie no leaf to a store is asked nothing here**: any map of values will do.
pub proof fn lemma_no_places(
    k: PlanAsks,
    w: PlanBlockWriter,
    late: Option<usize>,
    b: Batch,
    env: Env,
)
    requires
        k.places@.len() == 0,
    ensures
        place_values_match_batch(k, w, late, b, env),
{
    reveal(place_values_match_batch);
}

/// `place_values_match_batch` also holds of a map with more values: the runs show that the smaller
/// one already has the value of every token.
pub proof fn lemma_places_grow(
    k: PlanAsks,
    w: PlanBlockWriter,
    late: Option<usize>,
    b: Batch,
    envs: (Env, Env),
    runs: Seq<RequestInputWords<'_>>,
)
    requires
        asks_fit(k, w) && input_runs_right(b, w.leaves_plan@, late, envs.0, runs) && env_grows(
            envs.0,
            envs.1,
        ),
        place_values_match_batch(k, w, late, b, envs.0),
    ensures
        place_values_match_batch(k, w, late, b, envs.1),
{
    reveal(place_values_match_batch);
    assert forall|i: int|
        0 <= i < k.places@.len() && !is_late(
            late,
            k.places@[i].leaf as int,
        ) implies #[trigger] place_in_map(k, w, b, envs.1, i) by {
        assert(place_in_map(k, w, b, envs.0, i));
        assert(place_asked(k, w, i)) by {
            reveal(asks_fit);
        }
        lemma_place_grows((w.leaves_plan@, late), k.places@[i].leaf as int, b, envs, runs);
    }
}

/// The same for one leaf, input `x` of `inputs.0`.
pub proof fn lemma_place_grows(
    inputs: (Seq<LeafWriteSpec>, Option<usize>),
    x: int,
    b: Batch,
    envs: (Env, Env),
    runs: Seq<RequestInputWords<'_>>,
)
    requires
        input_runs_right(b, inputs.0, inputs.1, envs.0, runs) && env_grows(envs.0, envs.1),
        0 <= x < inputs.0.len() && !is_late(inputs.1, x) && !inputs.0[x].picked_only && places_in(
            inputs.0[x].node.den(),
            b,
            envs.0,
        ),
    ensures
        places_in(inputs.0[x].node.den(), b, envs.1),
{
    reveal(places_in);
    reveal(env_grows);
    let (s, n) = (inputs.0[x], inputs.0.len() as int);
    assert forall|r: int, i: int| #[trigger] runs_step(b, r, i) implies place_at(
        envs.1,
        ValueId { step: StepId((b.requests@[r].first + i) as nat), node: s.node.den() },
        b.requests@[r].old + i,
    ) by {
        reveal(input_runs_right);
        reveal(run_right);
        reveal(number_right);
        let id = ValueId { step: StepId((b.requests@[r].first + i) as nat), node: s.node.den() };
        assert(run_right(b, s, envs.0, input_run_at(runs, n, x, r), r));
        assert(number_right(b, s, envs.0, input_run_at(runs, n, x, r), r, i));
        assert(place_at(envs.0, id, b.requests@[r].old + i));
        assert(envs.0.contains_key(id) && envs.1[id] == envs.0[id]);
    }
}

/// `input_runs_shown` also holds of the step together with its late tokens.
pub proof fn lemma_runs_came(
    s: BlockBuilderPlan,
    w: PlanBlockWriter,
    a: CheckedStep,
    b: CheckedStep,
)
    requires
        input_runs_shown(s, w, a) && tokens_came(a, b) && a.leaves.runs@ == b.leaves.runs@
            && asks_fit(s.plan.asks, w),
    ensures
        input_runs_shown(s, w, b),
{
    reveal(input_runs_shown);
    reveal(tokens_came);
    if let InvocationKeys::Tokens(batch) = *a.keys {
        lemma_runs_grow(
            *batch,
            w.leaves_plan@,
            late_of(s.columns.late),
            (a.leaves.env@, b.leaves.env@),
            a.leaves.runs@,
        );
        lemma_places_grow(
            s.plan.asks,
            w,
            late_of(s.columns.late),
            *batch,
            (a.leaves.env@, b.leaves.env@),
            a.leaves.runs@,
        );
    }
}

/// What the caller shows of the late tokens, once they are there: they are what the leaves hold.
#[verifier::opaque]
pub open spec fn late_tokens_given(
    s: BlockBuilderPlan,
    w: PlanBlockWriter,
    g: CheckedStep,
) -> bool {
    *g.keys matches InvocationKeys::Tokens(b) ==> (s.columns.late matches Some(l)
        ==> late_tokens_right(*b, w.leaves_plan@[l.0 as int], g.leaves.env@, g.leaves.late@))
}

/// The late input is one that the plan's writer writes, with one element for each token, and the
/// GPU feeds no token of the plan.
// verus-lint: allow(no-new-open-spec): four comparisons
pub open spec fn late_right(late: Option<(usize, usize)>, w: PlanBlockWriter) -> bool {
    late matches Some(l) ==> l.0 < w.leaves_plan@.len() && !w.leaves_plan@[l.0 as int].picked_only
        && w.leaves_plan@[l.0 as int].elem_count == 1 && w.feed_plan is None
}

/// No fact ties the late input to a store: its values are not positions.
pub closed spec fn late_apart(late: Option<(usize, usize)>, k: PlanAsks) -> bool {
    late matches Some(l) ==> forall|i: int|
        0 <= i < k.places@.len() ==> (#[trigger] k.places@[i]).leaf != l.0
}

/// Whether a fact ties input `x` to a store.
fn ties_input(k: &PlanAsks, x: usize) -> (r: bool)
    ensures
        !r ==> forall|i: int| 0 <= i < k.places@.len() ==> (#[trigger] k.places@[i]).leaf != x,
{
    let mut i: usize = 0;
    while i < k.places.len()
        invariant
            i <= k.places@.len() && forall|j: int|
                0 <= j < i ==> (#[trigger] k.places@[j]).leaf != x,
        decreases k.places@.len() - i,
    {
        if k.places[i].leaf == x {
            return true;
        }
        i += 1;
    }
    false
}

/// What the side of a plan is `right` for: the plan's places, its opened facts, its parameters, and
/// its uploads with the contracts that state their facts.
pub type OpenedAs = (
    InvocationPlaces,
    OpenedPlan,
    ParamNames,
    (Seq<ContractData>, Seq<BlockUpload>),
);

/// What is kept for a plan that no step changes. An open block depends on nothing else of its side.
pub ghost struct BlockBuilderPlan {
    /// What verified startup showed of the plan.
    pub plan: PlanBlockProof,
    /// Its columns, and which of them is the late one.
    pub columns: BlockColumns,
}

/// **A block that has everything but its late tokens**, for a step whose tokens are still in
/// flight. It is the plan's one block. From here it goes into the checked record, or back to its
/// side.
pub struct OpenBlock {
    block: ReusedBlock,
    params: Vec<i64>,
    /// The numbers of its batch.
    most: BatchNumbers,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: the rows that it was opened for"))]
    batch: Ghost<ListedBatch<'static>>,
}

/// What came after the wait, for [`BlockBuilder::close_block`]. No list of pages or units is asked
/// again.
pub struct CloseBlockInputs<'a> {
    /// The plan's places.
    pub places: &'a InvocationPlaces,
    /// The record's batch, the one that the block was opened for.
    pub batch: &'a Batch,
    /// The late tokens, a run for each batched request. Empty for a plan that has none.
    pub token_ids: &'a [RequestInputWords<'a>],
    /// The fed tokens of the step's links.
    pub fed: &'a [FedToken<'a>],
    /// The plan's uploads. Those of their facts that no law gives are asked of the finished block.
    pub uploads: BlockUploads<'a>,
}

/// The input of the writer `w` that takes in a request's last token, `word`, for a plan whose
/// records can be opened before that token is there. Where the batched requests keep states, the
/// opening also gives what their stores say, and the record goes only if they say the same at the
/// closing. `take_late` says no to a plan that takes tokens on the GPU. A plan with a table that
/// counts through the kept values has no such input, since that table holds each request's token
/// too.
pub fn late_input(w: &PlanBlockWriter, word: Option<NodeIx>) -> (x: Option<usize>) {
    let word = word?;
    // A second table holds the token too (`ValueTables::at`), and it is written with the others.
    if let Some(b) = &w.aux_inputs_plan {
        if let Some(v) = &b.values {
            if v.at_at.is_some() {
                return None;
            }
        }
    }
    let mut x: usize = 0;
    while x < w.leaves_plan.len()
        decreases w.leaves_plan@.len() - x,
    {
        if w.leaves_plan[x].node.base.0 == word.0 {
            return Some(x);
        }
        x += 1;
    }
    None
}

impl OpenBlock {
    /// It is the block of the step `g`, except for its late tokens, on the side `s` whose plan `w`
    /// writes.
    pub closed spec fn open_for(
        self,
        s: BlockBuilderPlan,
        w: PlanBlockWriter,
        g: CheckedStep,
    ) -> bool {
        let (ts, k) = (s.columns.tables@, s.columns.late_at());
        *g.keys matches InvocationKeys::Tokens(batch) && {
            &&& step_ready(self.params@, s.plan, w, g) && batch_is_given(
                self.batch@,
                w,
                g,
                *batch,
                late_of(s.columns.late),
            ) && batch.wf() && most_of(self.most, *batch)
            &&& input_runs_shown(s, w, g)
            &&& self.block_of(s) && self.block.block().len() == w.block_len
                && self.block.counts_match(&self.batch@)
            &&& tables_match_batch(self.block.block(), ts, &self.batch@, k) && all_room(
                ts,
                &self.batch@,
                k,
            ) && writer_wrote(s.columns.own@, self.block.block(), g)
            &&& table_held(s.columns.plugin@, self.block.block(), *batch)
            &&& forall|i: int|
                0 <= i < s.plan.asks.values@.len() && !is_late(
                    late_of(s.columns.late),
                    s.plan.asks.values@[i].leaf as int,
                ) ==> #[trigger] ask_met(s.plan.asks, w, &self.batch@, i)
        }
    }

    /// Its block belongs to the side `s`.
    pub closed spec fn block_of(self, s: BlockBuilderPlan) -> bool {
        self.block.inv(s.columns)
    }

    /// An open block belongs to the side that it was opened on.
    pub proof fn lemma_block_of(self, s: BlockBuilderPlan, w: PlanBlockWriter, g: CheckedStep)
        requires
            self.open_for(s, w, g),
        ensures
            self.block_of(s),
    {
    }
}

impl BlockBuilderPlan {
    /// The leaves of which the rule said that they hold positions.
    // verus-lint: allow(no-new-open-spec): one field
    pub open spec fn tied(self) -> Seq<NodeIx> {
        self.plan.asks.tied@
    }

    /// `b`, which ends at `ends`, is a block of this side.
    // verus-lint: allow(bytes): the block's bytes, which the writer fills
    pub closed spec fn block_of(self, b: Seq<u8>, ends: ColumnEnds) -> bool {
        ends.ends(b, self.columns)
    }
}

/// The checked block `c` was lent by the side `s`, whose plan has the place `home`.
// verus-lint: allow(no-new-open-spec): one case, which the path matches on
pub open spec fn lent_by(c: CheckedBlock, s: BlockBuilderPlan, home: usize) -> bool {
    c.lent() matches Some(x) && x.0 == home && s.block_of(c.block(), x.1)
}

/// **The checked block `c` finds its way back**: the side at its place in `sides` is the one that
/// lent it. A block that no side lent is asked nothing.
// verus-lint: allow(no-new-open-spec): one case, which the path matches on
pub open spec fn block_belongs_to_side(
    c: CheckedBlock,
    sides: Seq<Option<BlockBuilderPlan>>,
) -> bool {
    c.lent() matches Some(x) ==> x.0 < sides.len() && (sides[x.0 as int] matches Some(s)
        && s.block_of(c.block(), x.1))
}

impl<W: TableWriter, T: BlockTable> BlockBuilder<W, T> {
    /// The part of the side that no step changes.
    pub closed spec fn fixed(&self) -> BlockBuilderPlan {
        BlockBuilderPlan { plan: self.plan, columns: self.columns }
    }

    /// It is the side of the plan that `w` writes. `t`, `o`, `names` and `u` are that plan's
    /// places, its opened facts, its parameters, and its uploads with the contracts that state
    /// their facts.
    pub closed spec fn right(
        &self,
        w: PlanBlockWriter,
        t: InvocationPlaces,
        o: OpenedPlan,
        names: ParamNames,
        u: (Seq<ContractData>, Seq<BlockUpload>),
    ) -> bool {
        &&& exists|x: BlockUploads|
            x.contracts@ == u.0 && x.list@ == u.1 && #[trigger] plan_shown(
                self.plan,
                ClientLeavesOfPlan { w, opens: self.plan.opens@, t, o, names },
                x,
            )
        &&& self.plan.asks.names == names
        &&& self.columns.wf() && self.columns.len == w.block_len && tables_right(
            self.columns.tables@,
            w,
        ) && (self.kept matches Some(k) ==> k.inv(self.columns))
        &&& late_right(self.columns.late, w) && late_apart(self.columns.late, self.plan.asks)
        &&& writer_right(self.writer) && self.columns.own@ == says_of(self.writer) && self.plan.own@
            == self.columns.own@ && (self.columns.own@ matches Some(s) ==> writer_fits(
            s,
            self.plan.asks,
        ))
        &&& self.table matches Some(t) ==> t.beside(self.columns.tables@, self.columns.len as int)
            && self.columns.own@ is None
        &&& self.columns.plugin@ == claims_of(self.table)
    }

    /// **What the plan asks fits the plan that `w` writes**, for a caller that carries the runs of
    /// a step over the wait (`lemma_runs_came`).
    pub proof fn lemma_asks_fit(&self, w: PlanBlockWriter, x: OpenedAs)
        requires
            self.right(w, x.0, x.1, x.2, x.3),
        ensures
            asks_fit(self.fixed().plan.asks, w),
    {
        reveal(plan_shown);
    }

    /// **Opens the side of a plan**, once for each plan, at verified startup. It refuses a plan
    /// with a table that has no column, and one that the writer's theorem does not fit. Without a
    /// plugin's writer, a fact of an upload that no law gives is asked of each block.
    ///
    /// `names`: which parameter is which count, how many parameters the plan has, and the leaves of
    /// which the rule said that they hold positions. `of`: the plan's uploads, and the plugin's
    /// writer of the tables that a kernel of the plan wants in a form of its own. That writer is
    /// refused where no law gives some fact of the plan, where one of its columns shares a byte
    /// with another or leaves the block, and where it was found for other tables, pages or batch
    /// tokens than the plan's.
    pub fn open(
        w: &PlanBlockWriter,
        t: &InvocationPlaces,
        o: &OpenedPlan,
        facts: &[AssertData],
        names: (&ParamNames, usize, &[NodeIx]),
        at: &[(u64, usize)],
        of: (&BlockUploads<'_>, Option<OwnTablesWriter<W>>, Option<PluginBlockTable<T>>),
    ) -> (r: Result<BlockBuilder<W, T>, BlockBuilderFault>)
        requires
            o.wf() && o.facts() == facts@ && w.for_plan(*t, facts@) && of.0.wf(),
            forall|i: int|
                0 <= i < at@.len() ==> #[trigger] leaf_reads_at(
                    facts@,
                    o.kinds(),
                    at@[i].1 as int,
                    at@[i].0,
                ),
            of.1 matches Some(x) ==> x.writer.right() && laws_promised(x.writer.says(), x.laws@)
                && x.writer.says().plan.len == w.block_len,
            of.2 matches Some(t) ==> t.fits(w.block_len as int),
        ensures
            r matches Ok(s) ==> s.right(*w, *t, *o, *names.0, (of.0.contracts@, of.0.list@))
                && s.fixed().tied() == names.2@,
            r matches Ok(s) ==> s.fixed().columns.own@ == match of.1 {
                Some(x) => Some(x.writer.says()),
                None => None,
            },
            r matches Ok(s) ==> s.fixed().columns.plugin@ == claims_of(of.2),
    {
        let (u, own, table) = of;
        let Some(mut columns) = BlockColumns::open(w) else { return Err(BlockBuilderFault::Columns)
        };
        let (writer, plan) = match own {
            Some(x) => {
                if !columns.take_writer(&x.writer) {
                    return Err(BlockBuilderFault::Columns);
                }
                let plan = open_written(w, t, o, facts, names, at, (u, Some((&x.writer, x.laws))));
                (Some(x.writer), plan)
            },
            None => (None, open_written::<W>(w, t, o, facts, names, at, (u, None))),
        };
        let plan = match plan {
            Ok(p) => p,
            Err(e) => return Err(BlockBuilderFault::UnprovedFact(e)),
        };
        // With a plugin's writer, the laws of the engine and of the plugin must give every fact
        // that the plan states, or the plan does not open: no step reads such a list back.
        if writer.is_some() && !plan.asked.is_empty() {
            let (x, fact) = plan.asked[0];
            let unit = if x < u.list.len() {
                u.list[x].unit
            } else {
                x
            };
            return Err(
                BlockBuilderFault::UnprovedFact(
                    BlockProofFault::Upload(
                        UploadFault { unit, fact, cause: FactCause::NotProved },
                    ),
                ),
            );
        }
        // A plugin's table lies beside the engine's tables, in a plan without a writer of a
        // kernel's own tables.

        let apart = match &table {
            Some(t) => writer.is_none() && t.is_beside(columns.tables.as_slice(), columns.len),
            None => true,
        };
        if !apart {
            return Err(BlockBuilderFault::Columns);
        }
        columns.plugin = Ghost(claims_of(table));
        assert(columns.wf()) by {
            reveal(BlockColumns::wf);
        }
        let kept = ReusedBlock::of(&columns, &writer);
        Ok(BlockBuilder { plan, columns, writer, table, kept: Some(kept) })
    }

    /// The facts of the plan's uploads that no law gives, each as its upload's place in the list
    /// and its own place there. Every block pays for their evaluation.
    pub fn asked(&self) -> &[(usize, usize)] {
        self.plan.asked.as_slice()
    }

    /// **Makes `x` the input whose tokens come late**, once, at verified startup: a step may then
    /// be opened before they are there (`open_block`). `false`: this plan has no table for them
    /// alone, takes tokens on the GPU, or has a fact that ties the input to a store. Then nothing
    /// changes.
    pub fn take_late(&mut self, w: &PlanBlockWriter, x: usize, Ghost(o): Ghost<OpenedAs>) -> (r:
        bool)
        requires
            old(self).right(*w, o.0, o.1, o.2, o.3),
        ensures
            final(self).right(*w, o.0, o.1, o.2, o.3) && final(self).fixed().tied() == old(
                self,
            ).fixed().tied() && final(self).fixed().columns.own == old(self).fixed().columns.own,
            final(self).fixed().columns.plugin == old(self).fixed().columns.plugin,
    {
        if x >= w.leaves_plan.len() || w.leaves_plan[x].picked_only || w.leaves_plan[x].elem_count
            != 1 || w.feed_plan.is_some() || ties_input(&self.plan.asks, x) {
            return false;
        }
        if !self.columns.take_late(x) {
            return false;
        }
        self.kept = Some(ReusedBlock::of(&self.columns, &self.writer));
        true
    }

    /// The input whose tokens come late, by its place in the writer's list.
    pub fn late_input(&self) -> (x: Option<usize>)
        ensures
            x == late_of(self.fixed().columns.late),
    {
        self.columns.late_input()
    }

    /// Whether a block may be opened before its tokens are there: `take_late` said yes.
    pub fn takes_late(&self) -> bool {
        self.columns.late.is_some()
    }

    /// **Writes the block of the step `g`, except for its late tokens.** Everything that is asked
    /// of the step is asked here, except about those tokens. The block goes out with the open
    /// record. `Err`: why the step does not meet the plan by its numbers. No word is written then,
    /// and the block stays.
    pub fn open_block(
        &mut self,
        w: &PlanBlockWriter,
        g: &CheckedStep<'_>,
        marks: &mut PageMarks,
    ) -> (r: Result<OpenBlock, StepFault>)
        requires
            old(self).right(
                *w,
                *g.places,
                *g.leaves.opened,
                g.params.names,
                (g.uploads.contracts@, g.uploads.list@),
            ) && old(marks).ok(),
            g.keys.wf() && g.leaves.wf() && g.owned_right() && input_runs_shown(
                old(self).fixed(),
                *w,
                *g,
            ),
        ensures
            final(self).right(
                *w,
                *g.places,
                *g.leaves.opened,
                g.params.names,
                (g.uploads.contracts@, g.uploads.list@),
            ) && final(marks).ok(),
            final(self).fixed() == old(self).fixed(),
            r matches Ok(o) ==> o.open_for(final(self).fixed(), *w, *g),
            r is Err ==> final(self).has_block() == old(self).has_block(),
    {
        proof {
            self.lemma_shown(*w, *g);
            reveal(input_runs_shown);
            reveal(CheckedStep::owned_right);
        }
        let InvocationKeys::Tokens(batch) = g.keys else { return Err(StepFault::NoStep) };
        let kept = match g.feed {
            Some(f) => f.prev.len(),
            None => 0,
        };
        let Ok(params) = g.params.of(g.keys, &g.most, g.buffer_part, kept) else {
            return Err(StepFault::Params)
        };
        ready(&self.plan, w, g, params.as_slice(), marks)?;
        let late = self.columns.late_input();
        let listed = ListedBatch::of(
            batch,
            g.pages,
            g.words,
            (g.feed, g.aux_inputs),
            w.leaves_plan.as_slice(),
            (g.leaves.runs, late),
            g.leaves.env,
        );
        proof {
            reveal(batch_known);
            reveal(batch_owned);
            assert forall|e: int| 0 <= e < listed.stores() implies pages_owned(
                #[trigger] listed.pages(e),
                listed.batch(),
                g.owned.pages@[e],
            ) by {
                assert(listed.pages(e) == g.pages@[e]);
            }
            if g.owned.units > 0 {
                assert forall|i: int|
                    0 <= i < listed.unit_stores() && (#[trigger] listed.said(i)).reads.len()
                        > 0 implies store_owned(
                    listed.said(i),
                    listed.batch(),
                    g.owned.units as int,
                ) by {
                    assert(listed.said(i) == g.words.den()[i]);
                }
            }
        }
        if !has_room(
            &listed,
            self.columns.tables.as_slice(),
            self.columns.late_table(),
            &g.most,
            &g.owned,
        ) {
            return Err(StepFault::Room);
        }
        values_fit(&self.plan.asks, w, &listed, late)?;
        proof {
            assert forall|s: int|
                0 <= s
                    < batch.requests@.len() implies #[trigger] batch.requests@[s].outputs_inside() by {
                batch.lemma_batched_request_fits(s);
            }
            assert(batch_is_given(listed, *w, *g, **batch, late)) by {
                reveal(batch_is_given);
            }
        }
        let ghost said = listed;
        // The plan has one block and no second way to write: a record that has the block gives it
        // back before the next one is made.
        let Some(mut block) = self.kept.take() else { return Err(StepFault::Out) };
        proof {
            self.lemma_batch_given(*w, *g, **batch, &listed, params@);
        }
        if let Some(t) = &self.table {
            block.write_table(&self.columns, t, &listed);
        }
        let ghost table = block.block();
        block.write_record(&self.columns, &self.writer, &listed);
        proof {
            reveal(own_wrote);
            lemma_claims_beside(self.table, self.columns.tables@, self.columns.len as int);
            if self.table is Some {
                assert(table.len() == self.columns.len) by {
                    reveal(only_columns);
                }
                lemma_held_stays(
                    self.columns.plugin@,
                    self.columns.tables@,
                    (table, block.block()),
                    **batch,
                );
            }
        }
        Ok(OpenBlock { block, params, most: g.most, batch: Ghost(said) })
    }

    /// **Closes the open block with its late tokens and makes it a checked one, by proof.** `g0`:
    /// the step that it was opened for; `g`: the same step with the tokens that came. `home`: the
    /// plan's place in the path, by which the block finds its way back after the submission
    /// (`return_block`). `Err`: a token is not there or outside its range, or a fact that is asked
    /// of the block does not hold. The block is this side's again then.
    pub fn close_block(
        &mut self,
        w: &PlanBlockWriter,
        o: OpenBlock,
        x: &CloseBlockInputs<'_>,
        home: usize,
        Ghost(g0): Ghost<CheckedStep<'_>>,
        Ghost(g): Ghost<CheckedStep<'_>>,
    ) -> (r: Result<CheckedBlock, StepFault>)
        requires
            old(self).right(
                *w,
                *g.places,
                *g.leaves.opened,
                g.params.names,
                (g.uploads.contracts@, g.uploads.list@),
            ) && o.open_for(old(self).fixed(), *w, g0) && tokens_came(g0, g),
            *g.places == *x.places && *g.keys == InvocationKeys::Tokens(x.batch) && g.leaves.late@
                == x.token_ids@ && g.fed@ == x.fed@ && late_tokens_given(old(self).fixed(), *w, g),
            g.uploads.contracts@ == x.uploads.contracts@ && g.uploads.list@ == x.uploads.list@,
            g.leaves.wf() && fed_given(g),
        ensures
            final(self).right(
                *w,
                *g.places,
                *g.leaves.opened,
                g.params.names,
                (g.uploads.contracts@, g.uploads.list@),
            ) && final(self).fixed() == old(self).fixed(),
            r matches Ok(c) ==> judged_for(c, g) && block_checked(c.block(), c.made()) && lent_by(
                c,
                old(self).fixed(),
                home,
            ),
            r matches Ok(c) ==> table_held(old(self).fixed().columns.plugin@, c.block(), *x.batch),
            r is Err ==> final(self).has_block(),
    {
        let ghost was = o.batch@;
        let (mut block, params, most) = (o.block, o.params, o.most);
        proof {
            self.lemma_shown(*w, g);
            reveal(late_tokens_given);
        }
        if x.places.feed.is_none() {
            if let Some(s) = find_unread_fed_token(x.fed) {
                return Err(self.keeps(block, StepFault::FromStep(s)));
            }
            proof {
                lemma_links_known(g);
            }
        }
        proof {
            lemma_wrote_same(self.columns.own@, block.block());
        }
        let ghost (env0, env, open) = (g0.leaves.env@, g.leaves.env@, block.block());
        let ghost mut batch = was;
        proof {
            assert(*g0.keys == *g.keys && env_grows(env0, env)) by {
                reveal(tokens_came);
            }
            lemma_ready_came(params@, self.plan, *w, g0, g);
            reveal(batch_is_given);
        }
        if let Some(at) = self.columns.late {
            if let Err(e) = self.write_late_tokens(&mut block, w, &most, x, at, Ghost((was, env))) {
                return Err(self.keeps(block, e));
            }
            proof {
                batch = was.with_tokens(x.token_ids);
                lemma_claims_beside(self.table, self.columns.tables@, self.columns.len as int);
                lemma_held_stays_one(
                    self.columns.plugin@,
                    self.columns.tables@,
                    at.1 as int,
                    (open, block.block()),
                    *x.batch,
                );
            }
        }
        proof {
            lemma_wrote_came(self.columns.own@, (open, block.block()), g0, g);
            self.lemma_places_came(*w, (g0, g), *x.batch);
            self.lemma_closed_given(*w, (g0, g), *x.batch, (&was, &batch), block.block(), params@);
            reveal(plan_shown);
        }
        if let Err(e) = ask_facts(
            block.bytes(),
            params.as_slice(),
            &x.uploads,
            self.plan.asked.as_slice(),
        ) {
            return Err(self.keeps(block, StepFault::Fact(e)));
        }
        let (bytes, ends) = block.lend();
        Ok(from_written(&self.plan, w, x.places, Ghost(g), (bytes, (home, ends)), params))
    }

    /// The batched requests of the step meet what the plan's own writer asks, by what `ready` found
    /// of them.
    proof fn lemma_batch_given(
        &self,
        w: PlanBlockWriter,
        g: CheckedStep,
        batch: Batch,
        listed: &ListedBatch,
        params: Seq<i64>,
    )
        requires
            self.columns.own@ matches Some(s) ==> writer_fits(s, self.plan.asks),
            step_ready(params, self.plan, w, g) && *g.keys == InvocationKeys::Tokens(&batch),
            listed.batch() == batch && listed.unit_stores() == g.words.den().len() && forall|i: int|

                0 <= i < g.words.den().len() ==> #[trigger] listed.said(i) == g.words.den()[i],
        ensures
            batch_for(self.columns.own@, listed),
            self.columns.own@ matches Some(s) ==> listed.said(s.store as int)
                == g.words.den()[s.store as int],
    {
        reveal(batch_for);
        if let Some(s) = self.columns.own@ {
            let k = self.plan.asks;
            let i = choose|i: int| 0 <= i < k.ways@.len() && #[trigger] way_fits_own(s, k, i);
            assert(0 <= i < k.ways@.len() && way_fits_own(s, k, i)) by {
                reveal(writer_fits);
            }
            assert(asks_ready(k, w, params, gives_of(g, batch))) by {
                reveal(step_ready);
            }
            lemma_batch_owned(s, k, w, params, gives_of(g, batch), i);
            assert(listed.said(s.store as int) == g.words.den()[s.store as int]);
        }
    }

    /// Takes the block back, for a step that is refused for `why`.
    fn keeps(&mut self, block: ReusedBlock, why: StepFault) -> (e: StepFault)
        requires
            block.inv(old(self).columns),
        ensures
            *final(self) == (BlockBuilder { kept: Some(block), ..*old(self) }) && e == why,
    {
        self.kept = Some(block);
        why
    }

    /// **Takes the block back**: `bytes`, which end at `ends`, from a record that went out or was
    /// not made after all. The next record writes over it.
    pub fn return_block(&mut self, bytes: Vec<u8>, ends: ColumnEnds)
        requires
            old(self).fixed().block_of(bytes@, ends),
        ensures
            old(self).back_at(final(self)),
    {
        self.kept = Some(ReusedBlock::back(bytes, ends));
    }

    /// Takes the block back from a record that never got its late tokens.
    pub fn return_open_block(&mut self, o: OpenBlock)
        requires
            o.block_of(old(self).fixed()),
        ensures
            old(self).back_at(final(self)),
    {
        self.kept = Some(o.block);
    }

    /// `has_block`, for running code.
    pub fn is_home(&self) -> (b: bool)
        ensures
            b == self.has_block(),
    {
        self.kept.is_some()
    }

    /// The side has its block: it is not out with a record.
    pub closed spec fn has_block(&self) -> bool {
        self.kept is Some
    }

    /// `now` is this side with its block at home, and nothing else of it changed.
    pub closed spec fn back_at(&self, now: &Self) -> bool {
        &&& now.has_block() && now.fixed() == self.fixed()
        &&& forall|w: PlanBlockWriter, x: OpenedAs| #[trigger]
            self.right(w, x.0, x.1, x.2, x.3) ==> now.right(w, x.0, x.1, x.2, x.3)
    }

    /// What `back_at` says of a side that is right for a plan.
    pub proof fn lemma_back(&self, now: &Self, w: PlanBlockWriter, x: OpenedAs)
        requires
            self.back_at(now) && self.right(w, x.0, x.1, x.2, x.3),
        ensures
            now.right(w, x.0, x.1, x.2, x.3) && now.has_block() && now.fixed() == self.fixed(),
    {
    }

    /// With the late tokens written, every table says what the batched requests with their tokens
    /// say.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    proof fn lemma_closed(
        &self,
        w: PlanBlockWriter,
        b: (Seq<u8>, Seq<u8>),
        listed: (&ListedBatch, &ListedBatch, &ListedBatch),
        at: (usize, usize),
    )
        requires
            self.columns.wf() && self.columns.late == Some(at) && self.columns.len == b.0.len(),
            tables_match_batch(b.0, self.columns.tables@, listed.0, at.1 as int) && all_room(
                self.columns.tables@,
                listed.0,
                at.1 as int,
            ),
            only(b.0, b.1, self.columns.tables@[at.1 as int].at),
            says(
                b.1,
                BlockColumn {
                    at: self.columns.tables@[at.1 as int].at,
                    what: ColumnContent::Leaf(0, false, 0),
                },
                listed.2,
            ),
            room_in(
                BlockColumn {
                    at: self.columns.tables@[at.1 as int].at,
                    what: ColumnContent::Leaf(0, false, 0),
                },
                listed.2,
            ),
            batches_alike(listed.0, listed.1, at.0 as int) && input_alike(
                listed.2,
                listed.1,
                (0, at.0 as int),
            ),
        ensures
            tables_match_batch(
                b.1,
                self.columns.tables@,
                listed.1,
                self.columns.tables@.len() as int,
            ) && all_room(self.columns.tables@, listed.1, self.columns.tables@.len() as int),
    {
        let (ts, k) = (self.columns.tables@, at.1 as int);
        reveal(BlockColumns::wf);
        reveal(tables_match_batch);
        reveal(all_room);
        assert forall|i: int| 0 <= i < ts.len() implies says(b.1, #[trigger] ts[i], listed.1)
            && room_in(ts[i], listed.1) by {
            if i == k {
                lemma_input_says(b.1, ts[k].at, (listed.2, listed.1), (0, at.0), (false, 0));
            } else {
                assert(!of_input(ts[i], at.0));
                lemma_others_stay(b.0, b.1, ts, listed.0, k, i);
                lemma_says_alike(b.1, ts[i], listed.0, listed.1, at.0 as int);
            }
        }
    }

    /// With the late tokens, every value lies where the plan asks.
    proof fn lemma_asks_closed(
        &self,
        w: PlanBlockWriter,
        listed: (&ListedBatch, &ListedBatch, &ListedBatch),
        late: usize,
    )
        requires
            late_right(Some((late, 0)), w) && batches_alike(listed.0, listed.1, late as int)
                && input_alike(listed.2, listed.1, (0, late as int)),
            forall|i: int|
                0 <= i < self.plan.asks.values@.len() && self.plan.asks.values@[i].leaf != late
                    ==> #[trigger] ask_met(self.plan.asks, w, listed.0, i),
            forall|i: int|
                0 <= i < self.plan.asks.values@.len() && self.plan.asks.values@[i].leaf == late
                    ==> #[trigger] late_token_in(self.plan.asks, listed.2, i),
        ensures
            forall|i: int|
                0 <= i < self.plan.asks.values@.len() ==> #[trigger] ask_met(
                    self.plan.asks,
                    w,
                    listed.1,
                    i,
                ),
    {
        let k = self.plan.asks;
        assert forall|i: int| 0 <= i < k.values@.len() implies #[trigger] ask_met(
            k,
            w,
            listed.1,
            i,
        ) by {
            let v = k.values@[i];
            let range = (v.at.lo as int, v.at.hi as int);
            if v.leaf == late {
                assert(late_token_in(k, listed.2, i));
                lemma_between_alike(listed.2, listed.1, (0, late as int), (false, 0), range);
            } else {
                assert(ask_met(k, w, listed.0, i));
                assert(input_alike(listed.0, listed.1, (v.leaf as int, v.leaf as int))) by {
                    reveal(batches_alike);
                }
                lemma_between_alike(
                    listed.0,
                    listed.1,
                    (v.leaf as int, v.leaf as int),
                    (w.leaves_plan@[v.leaf as int].picked_only, v.at.elem as int),
                    range,
                );
            }
        }
    }

    /// **Writes the late tokens into the open block**, once they are known to fit. The block then
    /// says what its batched requests with their tokens say. `at`: the late input and its table;
    /// `of`: the batch that it was opened for, and the values with those that came. `Err`: they do
    /// not fit, and nothing was written.
    fn write_late_tokens(
        &self,
        block: &mut ReusedBlock,
        w: &PlanBlockWriter,
        most: &BatchNumbers,
        x: &CloseBlockInputs<'_>,
        at: (usize, usize),
        Ghost(of): Ghost<(ListedBatch<'_>, Env)>,
    ) -> (r: Result<(), StepFault>)
        requires
            self.columns.wf() && self.columns.late == Some(at) && late_right(self.columns.late, *w)
                && self.columns.len == old(block).block().len(),
            old(block).inv(self.columns) && old(block).counts_match(&of.0) && x.batch.wf()
                && most_of(*most, *x.batch),
            of.0.wf() && of.0.batch() == *x.batch && of.0.late_input() == Some(at.0)
                && of.0.input_list() == w.leaves_plan@,
            late_tokens_right(*x.batch, w.leaves_plan@[at.0 as int], of.1, x.token_ids@),
            tables_match_batch(old(block).block(), self.columns.tables@, &of.0, at.1 as int)
                && all_room(self.columns.tables@, &of.0, at.1 as int),
            forall|i: int|
                0 <= i < self.plan.asks.values@.len() && self.plan.asks.values@[i].leaf != at.0
                    ==> #[trigger] ask_met(self.plan.asks, *w, &of.0, i),
        ensures
            final(block).inv(self.columns) && final(block).block().len() == old(block).block().len()
                && wrote_stays(self.columns.own@, old(block).block(), final(block).block()),
            r is Ok ==> only(
                old(block).block(),
                final(block).block(),
                self.columns.tables@[at.1 as int].at,
            ) && at.1 < self.columns.tables@.len(),
            r is Ok ==> ({
                let now = of.0.with_tokens(x.token_ids);
                &&& now.wf() && batches_alike(&of.0, &now, at.0 as int) && values_are(
                    &now,
                    at.0 as int,
                    w.leaves_plan@[at.0 as int],
                    of.1,
                )
                &&& tables_match_batch(
                    final(block).block(),
                    self.columns.tables@,
                    &now,
                    self.columns.tables@.len() as int,
                ) && all_room(self.columns.tables@, &now, self.columns.tables@.len() as int)
                &&& forall|i: int|
                    0 <= i < self.plan.asks.values@.len() ==> #[trigger] ask_met(
                        self.plan.asks,
                        *w,
                        &now,
                        i,
                    )
            }),
    {
        let (late, k) = at;
        let ghost ((was, env), open) = (of, block.block());
        proof {
            lemma_wrote_same(self.columns.own@, open);
            assert(k < self.columns.tables@.len()) by {
                reveal(BlockColumns::wf);
            }
        }
        assert(late < w.leaves_plan.len());
        let input = vstd::slice::slice_subrange(w.leaves_plan.as_slice(), late, late + 1);
        assert(input@ =~= seq![w.leaves_plan@[late as int]]);
        proof {
            lemma_late_tokens_one_input(*x.batch, input@, env, x.token_ids@);
        }
        let none = UnitWordsByStore::new();
        let alone = ListedBatch::of(
            x.batch,
            &[],
            &none,
            (None, &[]),
            input,
            (x.token_ids, None),
            Ghost(env),
        );
        let one = [
            BlockColumn { at: self.columns.tables[k].at, what: ColumnContent::Leaf(0, false, 0) },
        ];
        assert(batch_known(&alone, *most, OwnedStores { pages: &[], units: 0 })) by {
            reveal(batch_known);
        }
        if !has_room(&alone, &one, 1, most, &OwnedStores { pages: &[], units: 0 }) {
            return Err(StepFault::Room);
        }
        late_tokens_fit(&self.plan.asks, late, &alone)?;
        proof {
            x.batch.lemma_batch();
            assert forall|s: int|
                0 <= s
                    < x.batch.requests@.len() implies #[trigger] x.batch.requests@[s].outputs_inside() by {
                x.batch.lemma_batched_request_fits(s);
            }
            assert(room_in(one@[0], &alone)) by {
                reveal(all_room);
            }
            block.lemma_used_same(&was, &alone);
        }
        block.write_late_tokens(&self.columns, k, &alone);
        proof {
            let now = was.with_tokens(x.token_ids);
            lemma_tokens_came(was, late, x.token_ids, env);
            lemma_late_tokens_alone(alone, was, late, x.token_ids);
            self.lemma_closed(*w, (open, block.block()), (&was, &now, &alone), at);
            self.lemma_asks_closed(*w, (&was, &now, &alone), late);
        }
        Ok(())
    }

    /// After the late tokens came, each leaf that a fact ties to a store still holds the position
    /// of each token: values were only added, and the late input is none of those leaves.
    proof fn lemma_places_came(
        &self,
        w: PlanBlockWriter,
        g: (CheckedStep, CheckedStep),
        batch: Batch,
    )
        requires
            self.right(
                w,
                *g.1.places,
                *g.1.leaves.opened,
                g.1.params.names,
                (g.1.uploads.contracts@, g.1.uploads.list@),
            ),
            input_runs_shown(self.fixed(), w, g.0) && tokens_came(g.0, g.1) && *g.0.keys
                == InvocationKeys::Tokens(&batch),
        ensures
            place_values_match_batch(self.plan.asks, w, None, batch, g.1.leaves.env@),
    {
        self.lemma_shown(w, g.1);
        reveal(input_runs_shown);
        reveal(tokens_came);
        reveal(plan_shown);
        lemma_places_grow(
            self.plan.asks,
            w,
            late_of(self.columns.late),
            batch,
            (g.0.leaves.env@, g.1.leaves.env@),
            g.0.leaves.runs@,
        );
        reveal(place_values_match_batch);
    }

    /// What the closed block gives the theorem. `rows.0` is the batch that it was opened for,
    /// `rows.1` the same with the late tokens, and the step `g.1` is `g.0` with the tokens that
    /// came.
    proof fn lemma_closed_given(
        &self,
        w: PlanBlockWriter,
        g: (CheckedStep, CheckedStep),
        batch: Batch,
        listed: (&ListedBatch, &ListedBatch),
        b: Seq<u8>,
        params: Seq<i64>,
    )
        requires
            self.right(
                w,
                *g.1.places,
                *g.1.leaves.opened,
                g.1.params.names,
                (g.1.uploads.contracts@, g.1.uploads.list@),
            ) && step_ready(params, self.plan, w, g.1) && *g.1.keys == InvocationKeys::Tokens(
                &batch,
            ),
            tokens_came(g.0, g.1) && batch_is_given(
                *listed.0,
                w,
                g.0,
                batch,
                late_of(self.columns.late),
            ) && listed.1.wf(),
            match self.columns.late {
                Some(l) => batches_alike(listed.0, listed.1, l.0 as int) && (l.0
                    < w.leaves_plan@.len() ==> values_are(
                    listed.1,
                    l.0 as int,
                    w.leaves_plan@[l.0 as int],
                    g.1.leaves.env@,
                )),
                None => *listed.1 == *listed.0,
            },
            forall|i: int|
                0 <= i < self.plan.asks.values@.len() ==> #[trigger] ask_met(
                    self.plan.asks,
                    w,
                    listed.1,
                    i,
                ),
            g.1.places.feed is None ==> links_known(g.1.links@),
            place_values_match_batch(self.plan.asks, w, None, batch, g.1.leaves.env@),
            own_wrote(self.columns.own@, b, gives_of(g.1, batch)),
            b.len() == w.block_len && tables_match_batch(
                b,
                self.columns.tables@,
                listed.1,
                self.columns.tables@.len() as int,
            ) && all_room(self.columns.tables@, listed.1, self.columns.tables@.len() as int),
        ensures
            step_given(b, params, self.plan, w, g.1),
    {
        let ((was, now), (g0, g)) = (listed, g);
        let (env0, env) = (g0.leaves.env@, g.leaves.env@);
        reveal(batch_is_given);
        reveal(batches_alike);
        reveal(tokens_came);
        assert forall|y: int| 0 <= y < w.leaves_plan@.len() implies #[trigger] values_are(
            now,
            y,
            w.leaves_plan@[y],
            env,
        ) by {
            if !is_late(late_of(self.columns.late), y) {
                assert(values_are(was, y, w.leaves_plan@[y], env0));
                assert(input_alike(was, now, (y, y))) by {
                    reveal(input_alike);
                }
                lemma_values_grow((was, now), y, w.leaves_plan@[y], (env0, env));
            }
        }
        assert forall|e: int| 0 <= e < g.pages@.len() implies #[trigger] now.pages(e)
            == g.pages@[e] by {
            assert(was.pages(e) == g0.pages@[e]);
        }
        assert forall|i: int| 0 <= i < g.words.den().len() implies #[trigger] now.said(i)
            == g.words.den()[i] by {
            assert(was.said(i) == g0.words.den()[i]);
        }
        self.lemma_given(w, g, batch, now, b, params);
    }

    /// What verified startup showed for its own two lists of uploads also holds for the step's.
    proof fn lemma_shown(&self, w: PlanBlockWriter, g: CheckedStep)
        requires
            self.right(
                w,
                *g.places,
                *g.leaves.opened,
                g.params.names,
                (g.uploads.contracts@, g.uploads.list@),
            ),
        ensures
            plan_shown(
                self.plan,
                ClientLeavesOfPlan {
                    w,
                    opens: self.plan.opens@,
                    t: *g.places,
                    o: *g.leaves.opened,
                    names: g.params.names,
                },
                g.uploads,
            ),
    {
        reveal(plan_shown);
    }

    /// What the step gives the theorem: its tables say what the batched requests say, these fit the
    /// plan, and their values lie in their ranges.
    proof fn lemma_given(
        &self,
        w: PlanBlockWriter,
        g: CheckedStep,
        batch: Batch,
        listed: &ListedBatch,
        b: Seq<u8>,
        params: Seq<i64>,
    )
        requires
            self.right(
                w,
                *g.places,
                *g.leaves.opened,
                g.params.names,
                (g.uploads.contracts@, g.uploads.list@),
            ) && step_ready(params, self.plan, w, g) && *g.keys == InvocationKeys::Tokens(&batch),
            listed.wf() && listed.batch() == batch && listed.stores() == g.pages@.len(),
            forall|e: int| 0 <= e < g.pages@.len() ==> #[trigger] listed.pages(e) == g.pages@[e],
            listed.fed() == feed_said(g.feed) && listed.token_aux_inputs() == g.aux_inputs@
                && listed.unit_stores() == g.words.den().len() && forall|i: int|
                0 <= i < g.words.den().len() ==> #[trigger] listed.said(i) == g.words.den()[i],
            forall|x: int|
                0 <= x < w.leaves_plan@.len() ==> #[trigger] values_are(
                    listed,
                    x,
                    w.leaves_plan@[x],
                    g.leaves.env@,
                ),
            forall|i: int|
                0 <= i < self.plan.asks.values@.len() ==> #[trigger] ask_met(
                    self.plan.asks,
                    w,
                    listed,
                    i,
                ),
            g.places.feed is None ==> links_known(g.links@),
            place_values_match_batch(self.plan.asks, w, None, batch, g.leaves.env@),
            own_wrote(self.columns.own@, b, gives_of(g, batch)),
            b.len() == w.block_len && tables_match_batch(
                b,
                self.columns.tables@,
                listed,
                self.columns.tables@.len() as int,
            ) && all_room(self.columns.tables@, listed, self.columns.tables@.len() as int),
        ensures
            step_given(b, params, self.plan, w, g),
    {
        let (r, t, k) = (gives_of(g, batch), *g.places, self.plan.asks);
        self.lemma_shown(w, g);
        reveal(plan_shown);
        reveal(step_ready);
        reveal(batch_fits);
        w.lemma_places(t, g.leaves.opened.facts());
        assert(batch_matches_step(listed, w, r)) by {
            reveal(batch_matches_step);
            assert forall|e: int, s: int|
                0 <= e < w.cells_plans@.len() && batch.requests@.len() <= s
                    < w.cells_plans@[e].requests implies #[trigger] r.pages[e].first_of(s) == 0 by {
                assert(store_fits(t, r, e));
                reveal(cells_fit);
            }
            assert forall|e: int| 0 <= e < w.cells_plans@.len() implies #[trigger] r.pages[e]
                == listed.pages(e) by {}
        }
        assert forall|i: int|
            0 <= i < w.states_plan@.len() && one_table(
                #[trigger] w.states_plan@[i],
            ) implies r.words[w.states_plan@[i].store as int].stays() by {
            lemma_stays(k, w, params, r, i);
        }
        lemma_columns_give_block(b, w, self.columns.tables@, listed, r);
        assert(values_met(k, w, r)) by {
            reveal(values_met);
            reveal(place_values_match_batch);
            assert forall|i: int| 0 <= i < k.places@.len() implies #[trigger] place_met(
                k,
                w,
                r,
                i,
            ) by {
                assert(place_in_map(k, w, batch, g.leaves.env@, i));
            }
            assert forall|i: int| 0 <= i < k.values@.len() implies #[trigger] value_met(
                k,
                w,
                r,
                i,
            ) by {
                assert(ask_met(k, w, listed, i));
                lemma_value_met(listed, k, w, r, i);
            }
        }
        lemma_step_given(b, params, self.plan, w, g, batch);
    }
}

} // verus!

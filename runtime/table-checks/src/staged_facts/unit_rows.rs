//! **The engine's batch on loan to a plugin's writer** ([`BatchOnLoan`], a `BatchOfUnits` of
//! coral-plan-dataflow): a pointer to the batch and the number of a store, and nothing else. A step
//! builds nothing for it and looks nothing up.
//!
//! The writer's proof sees numbers (`seen_of`): the ones that the owner of the units gave
//! (`way_given`), which the engine's own tables also hold. That the owner gives them is proved
//! (`lemma_given_by_owner`); no batched request is looked at.
use super::kept_block::rows::BatchSource;
#[cfg(verus_keep_ghost)]
use super::{
    owned_rows::ways_whole,
    record_cells::{lemma_next_tokens, lemma_no_more_tokens, tokens_before},
    record_states::{starts_say, SpecUnitWords},
    written::{
        list_laws::starts_words,
        states::{lemma_cut_at, lemma_part_at, rows_said},
        ways::{
            kept_of, last_state_unit, steps_before_intermediate_state, way_cut, way_given,
            way_known, way_ok, way_request,
        },
    },
};
use super::written::ways::IntermediateStatePlan;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_ir::data::kind_width;
use coral_plan_dataflow::table_writer::{OwnTables, BatchOfUnits};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::{
    of_row, own_words, own_words_say, owner_gives, rows_counted, start_of, WriterBatchCounts,
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use vstd::prelude::*;

verus! {

/// The numbers that a writer sees of `batch`, with what the store said of it (`said`).
// verus-lint: allow(no-new-open-spec): the same rows by number
pub open spec fn seen_of(said: SpecUnitWords, batch: Batch) -> WriterBatchCounts {
    let n = batch.requests@.len();
    WriterBatchCounts {
        starts: Seq::new(n + 1, |r: int| tokens_before(batch, r)),
        ways: Seq::new(n, |r: int| steps_before_intermediate_state(batch, r)),
        kept: Seq::new(n, |r: int| kept_of(said, r)),
        last: Seq::new(n, |r: int| last_state_unit(said, r)),
        from: Seq::new(n, |r: int| said.reads[r].from as int),
    }
}

/// **A record's batch, lent for one store.**
pub struct BatchOnLoan<'a, R: BatchSource> {
    /// The batch.
    pub batch: &'a R,
    /// The store, by its place in the list of stores.
    pub store: usize,
}

impl<R: BatchSource> BatchOfUnits for BatchOnLoan<'_, R> {
    open spec fn seen(&self) -> WriterBatchCounts {
        seen_of(self.batch.said(self.store as int), self.batch.batch())
    }

    open spec fn wf(&self) -> bool {
        self.batch.wf() && self.store < self.batch.unit_stores() && self.batch.said(
            self.store as int,
        ).writes.len() == self.batch.batch().requests@.len() * 2
    }

    fn rows(&self) -> (n: usize) {
        self.batch.request_count()
    }

    fn way(&self, r: usize) -> (w: usize) {
        #[allow(clippy::manual_unwrap_or, clippy::manual_unwrap_or_default, reason = "the match is the form Verus reads")]
        match self.batch.way(r) {
            Some(w) => w,
            None => 0,
        }
    }

    fn units(&self) -> (u: &[usize]) {
        self.batch.units_written_in(self.store)
    }
}

/// **`t` are the engine's own tables of the store `k`**, by their places and kinds. The units of
/// the last states lie after those of the mid-prompt states.
// verus-lint: allow(no-new-open-spec): four tables, side by side
pub open spec fn are_own_tables(k: IntermediateStatePlan, t: OwnTables) -> bool {
    &&& t.starts == (k.starts.at, k.starts.kind) && t.cuts == k.cut && t.kept == (
        k.of.w.to_at,
        k.of.w.kind,
    ) && t.last.0 == k.of.w.to_at + k.of.w.requests * word_width(k.of.w.kind.den()) && t.last.1
        == k.of.w.kind
    &&& t.rows == k.of.w.requests && t.live == k.of.live && t.steps == k.steps
}

/// **The engine's own tables of the store `k`**, as a writer is told of them, once at verified
/// startup. `None`: the address of the last table does not fit a `usize`.
pub fn own_tables(k: &IntermediateStatePlan) -> (r: Option<OwnTables>)
    ensures
        r matches Some(t) ==> are_own_tables(*k, t),
{
    let last = (k.of.w.requests as usize).checked_mul(
        kind_width(&k.of.w.kind) as usize,
    )?.checked_add(k.of.w.to_at)?;
    Some(
        OwnTables {
            starts: (k.starts.at, k.starts.kind),
            cuts: k.cut,
            kept: (k.of.w.to_at, k.of.w.kind),
            last: (last, k.of.w.kind),
            rows: k.of.w.requests,
            live: k.of.live,
            steps: k.steps,
        },
    )
}

/// **The owner of the units gives what a writer asks of it**, for pages of `steps` steps. For the
/// units this follows from the step's check (`way_given`). That a mid-prompt state lies after whole
/// pages is the owner's promise (`ways_whole`).
pub proof fn lemma_given_by_owner(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    steps: int,
)
    requires
        way_given(k, params, said, batch) && 0 < steps && ways_whole(batch, steps),
    ensures
        ({
            let (v, n) = (seen_of(said, batch), batch.requests@.len() as int);
            &&& owner_gives(v, steps, k.of.most as int) && v.ways.len() == n <= k.of.w.requests
                && said.writes.len() == n * 2
            &&& start_of(v, n) == tokens_before(batch, n)
        }),
{
    let (v, n) = (seen_of(said, batch), batch.requests@.len() as int);
    assert(said.writes.len() == n * 2 && n <= k.of.w.requests) by {
        reveal(way_given);
    }
    assert forall|r: int|
        #![trigger v.kept[r]]
        #![trigger v.last[r]]
        #![trigger v.from[r]]
        #![trigger v.ways[r]]
        0 <= r < n implies 0 <= v.ways[r] < v.starts[r + 1] - v.starts[r] && v.ways[r] % steps == 0
        && (0 < v.kept[r]) == (0 < v.ways[r]) && 0 <= v.kept[r] <= k.of.most && 1 <= v.last[r]
        <= k.of.most && 1 <= v.from[r] <= k.of.most by {
        reveal(way_given);
        reveal(ways_whole);
        lemma_next_tokens(batch, r);
        assert(way_request(k, said, batch, r));
        assert(steps_before_intermediate_state(batch, r) % steps == 0);
    }
    assert(owner_gives(v, steps, k.of.most as int)) by {
        reveal(owner_gives);
        reveal(way_given);
    }
}

/// The engine's table of starts says where the writer's rows start: its words are the starts'
/// (`starts_words`), and what they say is `starts_say`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_own_starts(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    said: SpecUnitWords,
    batch: Batch,
    t: OwnTables,
)
    requires
        starts_say(starts_words(b, k.starts), batch.den(), k.starts.requests as int)
            && are_own_tables(k, t) && way_ok(k),
    ensures
        ({
            let (w, n) = (own_words(b, t).starts, k.of.w.requests as int);
            w.len() == n + 1 && forall|r: int|
                0 <= r <= n ==> #[trigger] w[r] == start_of(seen_of(said, batch), r)
        }),
{
    let (w, n, v) = (own_words(b, t).starts, k.of.w.requests as int, seen_of(said, batch));
    assert(w == starts_words(b, k.starts));
    reveal(starts_say);
    batch.lemma_batch();
    assert forall|r: int| 0 <= r <= n implies #[trigger] w[r] == start_of(v, r) by {
        if r >= batch.requests@.len() {
            lemma_no_more_tokens(batch, r);
        }
    }
}

/// The engine's table of cuts has the store's cuts.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_own_cuts(k: IntermediateStatePlan, b: Seq<u8>, said: SpecUnitWords, t: OwnTables)
    requires
        rows_said(b, k.of.w, said) && are_own_tables(k, t) && way_ok(k),
    ensures
        ({
            let (w, n) = (own_words(b, t).cuts, k.of.w.requests as int);
            w.len() == n + 1 && forall|r: int| 0 <= r <= n ==> #[trigger] w[r] == said.cuts[r]
        }),
{
    let (w, n) = (own_words(b, t).cuts, k.of.w.requests as int);
    lemma_words_of(b, column_at(k.cut.0, k.cut.1, n + 1));
    assert forall|r: int| 0 <= r <= n implies #[trigger] w[r] == said.cuts[r] by {
        lemma_cut_at(b, k.of.w, said, r);
    }
}

/// The engine's table of units has the store's units, those for the states that stay first.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_own_units(k: IntermediateStatePlan, b: Seq<u8>, said: SpecUnitWords, t: OwnTables)
    requires
        rows_said(b, k.of.w, said) && are_own_tables(k, t) && way_ok(k),
    ensures
        ({
            let (w, n) = (own_words(b, t).units, k.of.w.requests as int);
            w.len() == n * 2 && forall|r: int|
                0 <= r < n ==> #[trigger] w[r] == kept_of(said, r) && w[n + r] == last_state_unit(
                    said,
                    r,
                )
        }),
{
    let (w, n) = (own_words(b, t).units, k.of.w.requests as int);
    lemma_words_of(b, column_at(k.of.w.to_at, k.of.w.kind, n * 2));
    assert(n * k.of.w.keeps == n * 2);
    assert forall|r: int| 0 <= r < n implies #[trigger] w[r] == kept_of(said, r) && w[n + r]
        == last_state_unit(said, r) by {
        vstd::arithmetic::mul::lemma_mul_basics(n);
        assert(r * k.of.w.keeps == r * 2);
        lemma_part_at(b, k.of.w, said, r, 0);
        lemma_part_at(b, k.of.w, said, r, 1);
    }
}

/// **The engine's own tables say the writer's numbers** in a block that has the store's words:
/// they are the store's words (`store_words_of`), and the record's parameters count them. The laws
/// of a writer rest on this and on the writer's own words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_own_words(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    t: OwnTables,
)
    requires
        way_known(k, b, params, said, batch) && are_own_tables(k, t),
    ensures
        own_words_say(own_words(b, t), t.rows as int, seen_of(said, batch)) && rows_counted(
            params,
            t,
            seen_of(said, batch),
        ),
{
    let (v, n, requests) = (
        seen_of(said, batch),
        batch.requests@.len() as int,
        k.of.w.requests as int,
    );
    let w = own_words(b, t);
    reveal(way_known);
    assert(way_ok(k) && said.writes.len() == n * 2 && n <= requests && said.cuts[0] == 0) by {
        reveal(way_given);
    }
    assert(rows_counted(params, t, v)) by {
        reveal(way_given);
        reveal(rows_counted);
    }
    lemma_own_starts(k, b, said, batch, t);
    lemma_own_cuts(k, b, said, t);
    lemma_own_units(k, b, said, t);
    assert forall|r: int| 0 <= r < requests implies #[trigger] w.cuts[r + 1] == start_of(v, r)
        + of_row(v.ways, r) by {
        assert(w.cuts[r + 1] == said.cuts[r + 1]);
        assert(way_cut(said, batch, r)) by {
            reveal(way_given);
        }
    }
    assert(w.cuts[0] == said.cuts[0]);
    assert forall|r: int| 0 <= r < requests implies #[trigger] w.units[r] == of_row(v.kept, r)
        && w.units[requests + r] == of_row(v.last, r) by {
        assert(w.units[r] == kept_of(said, r));
    }
    reveal(own_words_say);
}

} // verus!

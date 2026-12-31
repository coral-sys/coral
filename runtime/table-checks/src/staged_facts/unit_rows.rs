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
    record_states::{unit_at, SpecUnitWords},
    written::{
        list_laws::starts_are,
        states::{cuts_written, part_written, units_written},
        ways::{
            kept_of, last_state_unit, steps_before_intermediate_state, way_cut, way_given,
            way_known, way_ok, way_request,
        },
        word_at,
    },
};
use super::written::ways::IntermediateStatePlan;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_ir::data::kind_width;
use coral_plan_dataflow::table_writer::{OwnTables, BatchOfUnits};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::{
    of_row, own_written, owner_gives, rows_counted, steps_before, table_at, WriterBatchCounts,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The numbers that a writer sees of `batch`, with what the store said of it (`said`).
// verus-lint: allow(no-new-open-spec): the same rows by number
pub open spec fn seen_of(said: SpecUnitWords, batch: Batch) -> WriterBatchCounts {
    let n = batch.requests@.len();
    WriterBatchCounts {
        counts: Seq::new(n, |r: int| batch.requests@[r].count as int),
        ways: Seq::new(n, |r: int| steps_before_intermediate_state(batch, r)),
        kept: Seq::new(n, |r: int| unit_at(said.writes, r * 2)),
        last: Seq::new(n, |r: int| unit_at(said.writes, r * 2 + 1)),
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

/// The steps before batched request `r` are as many by the writer's numbers as by the batch.
proof fn lemma_same_steps(said: SpecUnitWords, batch: Batch, r: int)
    requires
        0 <= r,
    ensures
        steps_before(seen_of(said, batch).counts, r) == tokens_before(batch, r),
    decreases r,
{
    let n = batch.requests@.len() as int;
    if r <= 0 {
        lemma_no_more_tokens(batch, n);
    } else {
        lemma_same_steps(said, batch, r - 1);
        if r <= n {
            lemma_next_tokens(batch, r - 1);
        } else {
            lemma_no_more_tokens(batch, r - 1);
            lemma_no_more_tokens(batch, r);
        }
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

/// No two units that the batched requests write are the same, and none of them is a unit that a
/// batched request reads, unless that one writes its last state where it read. Said of the writer's
/// numbers.
proof fn lemma_units_apart(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
)
    requires
        way_given(k, params, said, batch),
    ensures
        ({
            let (v, n) = (seen_of(said, batch), batch.requests@.len() as int);
            &&& forall|r: int, x: int|
                0 <= r < n && 0 <= x < n && r != x && 0 < v.kept[r] ==> #[trigger] v.kept[r]
                    != #[trigger] v.kept[x]
            &&& forall|r: int, x: int|
                0 <= r < n && 0 <= x < n && r != x ==> #[trigger] v.last[r] != #[trigger] v.last[x]
            &&& forall|r: int, x: int|
                0 <= r < n && 0 <= x < n ==> #[trigger] v.kept[r] != #[trigger] v.last[x]
            &&& forall|r: int, x: int|
                0 <= r < n && 0 <= x < n && 0 < v.kept[r] ==> #[trigger] v.kept[r]
                    != #[trigger] v.from[x]
            &&& forall|r: int, x: int|
                0 <= r < n && 0 <= x < n && v.last[x] != v.from[x] ==> #[trigger] v.last[r]
                    != #[trigger] v.from[x]
        }),
{
    reveal(way_given);
    let (v, n) = (seen_of(said, batch), batch.requests@.len() as int);
    assert forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && r != x && 0 < v.kept[r] implies #[trigger] v.kept[r]
        != #[trigger] v.kept[x] by {
        assert(kept_of(said, r) != kept_of(said, x));
    }
    assert forall|r: int, x: int| 0 <= r < n && 0 <= x < n && r != x implies #[trigger] v.last[r]
        != #[trigger] v.last[x] by {
        assert(last_state_unit(said, r) != last_state_unit(said, x));
    }
    assert forall|r: int, x: int| 0 <= r < n && 0 <= x < n implies #[trigger] v.kept[r]
        != #[trigger] v.last[x] by {
        assert(kept_of(said, r) != last_state_unit(said, x));
    }
    assert forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && 0 < v.kept[r] implies #[trigger] v.kept[r]
        != #[trigger] v.from[x] by {
        assert(kept_of(said, r) != said.reads[x].from);
    }
    assert forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && v.last[x] != v.from[x] implies #[trigger] v.last[r]
        != #[trigger] v.from[x] by {
        assert(last_state_unit(said, x) != said.reads[x].from);
        assert(last_state_unit(said, r) != said.reads[x].from);
    }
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
            &&& owner_gives(v, steps, k.of.most as int) && v.counts.len() == n <= k.of.w.requests
                && said.writes.len() == n * 2
            &&& steps_before(v.counts, n) == tokens_before(batch, n)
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
        0 <= r < n implies way_request(k, said, batch, r) && v.kept[r] == kept_of(said, r)
        && v.last[r] == last_state_unit(said, r) && v.from[r] == said.reads[r].from && v.ways[r]
        == steps_before_intermediate_state(batch, r) && v.counts[r] == batch.requests@[r].count
        && v.ways[r] % steps == 0 by {
        reveal(way_given);
        reveal(ways_whole);
        assert(way_request(k, said, batch, r));
        assert(steps_before_intermediate_state(batch, r) % steps == 0);
    }
    lemma_units_apart(k, params, said, batch);
    assert(owner_gives(v, steps, k.of.most as int)) by {
        reveal(owner_gives);
    }
    lemma_same_steps(said, batch, n);
}

/// Word `r` of the second half of a table is word `rows + r` of the whole.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_half_word(b: Seq<u8>, from: int, kind: WordKindData, requests: int, r: int)
    ensures
        word_at(b, from + requests * word_width(kind.den()), kind, r) == word_at(
            b,
            from,
            kind,
            r + requests,
        ),
{
    reveal(word_at);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
        word_width(kind.den()) as int,
        r,
        requests,
    );
}

/// **The engine's own tables hold the writer's numbers** in a block that has the store's words, and
/// the record's parameters count them. The laws of a writer rest on this and on the writer's own
/// words.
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
        own_written(b, t, seen_of(said, batch)) && rows_counted(params, t, seen_of(said, batch)),
{
    let (v, n, requests) = (
        seen_of(said, batch),
        batch.requests@.len() as int,
        k.of.w.requests as int,
    );
    reveal(way_known);
    assert(way_ok(k) && said.writes.len() == n * 2 && n <= requests && said.cuts[0] == 0) by {
        reveal(way_given);
    }
    assert(rows_counted(params, t, v)) by {
        reveal(way_given);
        reveal(rows_counted);
        lemma_same_steps(said, batch, n);
    }
    assert forall|r: int| 0 <= r <= requests implies #[trigger] table_at(b, t.starts, r)
        == steps_before(v.counts, r) by {
        lemma_same_steps(said, batch, r);
        reveal(starts_are);
        assert(word_at(b, k.starts.at as int, k.starts.kind, r) == tokens_before(batch, r));
    }
    let c = k.of.w.cut_at->0;
    assert(k.of.w.cut_at == Some(c) && c == k.cut);
    assert forall|r: int| 0 <= r <= requests implies #[trigger] table_at(b, t.cuts, r)
        == said.cuts[r] by {
        reveal(cuts_written);
        assert(word_at(b, c.0 as int, c.1, r) == said.cuts[r]);
    }
    assert forall|r: int| 0 <= r < requests implies #[trigger] table_at(b, t.cuts, r + 1)
        == steps_before(v.counts, r) + of_row(v.ways, r) by {
        lemma_same_steps(said, batch, r);
        assert(way_cut(said, batch, r)) by {
            reveal(way_given);
        }
    }
    assert forall|r: int| 0 <= r < requests implies #[trigger] table_at(b, t.kept, r) == of_row(
        v.kept,
        r,
    ) by {
        vstd::arithmetic::mul::lemma_mul_basics(requests);
        reveal(units_written);
        assert(part_written(b, k.of.w, said.writes, r, 0));
    }
    assert forall|r: int| 0 <= r < requests implies #[trigger] table_at(b, t.last, r) == of_row(
        v.last,
        r,
    ) by {
        lemma_half_word(b, k.of.w.to_at as int, k.of.w.kind, requests, r);
        vstd::arithmetic::mul::lemma_mul_basics(requests);
        reveal(units_written);
        assert(part_written(b, k.of.w, said.writes, r, 1));
    }
    reveal(own_written);
}

} // verus!

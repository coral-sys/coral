//! **Which batch tokens give an output, by the staged words.** A plan that samples some of its
//! batch tokens reads their token indices from a table: the entries of a batched request are the
//! batch tokens of its steps that give an output (`emit_first`, `emit_count`), and they follow
//! those of the batched requests before (`picks_match`). So the `k`-th output is of the step that
//! the entry names (`lemma_pick_output`), and no two outputs are of one step
//! (`lemma_picks_differ`): the plan's part of the core's `invocation_names_ok` takes both from
//! here. `kept_block::picks` writes the table.
//!
//! Nothing is said of the entries past the last one: the record's parameters say how many are in
//! use, and the count comes from the same batch (`output_count_before`).
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_spec::model::value::WordKindData;
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::page_words::table_word, crate::frame_names::first_token_index,
    coral_spec::model::graph::StepId,
};

verus! {

/// The pick table of a plan on one device. Several tables may share a buffer.
#[derive(Clone, Copy)]
pub struct PicksAt {
    /// The table.
    pub at: TableAt,
    /// The kind of its words.
    pub kind: WordKindData,
    /// How many entries it has.
    pub entries: u32,
}

/// How many outputs the first `s` batched requests give together.
// verus-lint: allow(no-new-open-spec): the place of a batched request's output among the record's outputs
pub open spec fn output_count_before(b: Batch, s: int) -> int
    decreases s,
{
    if s <= 0 {
        0
    } else {
        output_count_before(b, s - 1) + b.requests@[s - 1].emit_count()
    }
}

/// Batched request `s` gives an output `j`. Its number among the record's outputs is `emitting(b,
/// s) + j`.
// verus-lint: allow(no-new-open-spec): two ranges, which every statement about an output starts with
pub open spec fn gives(b: Batch, s: int, j: int) -> bool {
    0 <= s < b.requests@.len() && 0 <= j < b.requests@[s].emit_count()
}

/// The token index of output `j` of batched request `s`.
// verus-lint: allow(no-new-open-spec): one sum, the row that the pick table names
pub open spec fn output_token(b: Batch, s: int, j: int) -> int {
    first_token_index(b.den(), s) + b.requests@[s].emit_first() + j
}

/// The step of output `j` of batched request `s`.
// verus-lint: allow(no-new-open-spec): one sum, the step that the output is noted for
pub open spec fn output_step(b: Batch, s: int, j: int) -> StepId {
    StepId((b.requests@[s].first + b.requests@[s].emit_first() + j) as nat)
}

/// The table's entry for output `j` of batched request `s` is the token index of that output's
/// step.
// verus-lint: allow(no-new-open-spec): one equation, the term that the opaque `picks_of_request` is matched on
pub open spec fn pick_entry(m: Mem, args: Args, b: Batch, t: PicksAt, s: int, j: int) -> bool {
    table_word(m, args, t.at, t.kind, output_count_before(b, s) + j) == Some(output_token(b, s, j))
}

/// The table's entries for batched request `s` are the token indices of the steps that give its
/// outputs.
#[verifier::opaque]
pub open spec fn picks_of_request(m: Mem, args: Args, b: Batch, t: PicksAt, s: int) -> bool {
    forall|j: int|
        0 <= j < b.requests@[s].emit_count() ==> #[trigger] pick_entry(m, args, b, t, s, j)
}

/// **The table's entries in use are the batch's outputs**, in memory `m` under `args`.
#[verifier::opaque]
pub open spec fn picks_match(m: Mem, args: Args, b: Batch, t: PicksAt) -> bool {
    &&& output_count_before(b, b.requests@.len() as int) <= t.entries
    &&& forall|s: int| 0 <= s < b.requests@.len() ==> #[trigger] picks_of_request(m, args, b, t, s)
}

/// More batched requests give no fewer outputs.
pub proof fn lemma_emitting(b: Batch, s: int, n: int)
    requires
        0 <= s <= n <= b.requests@.len(),
    ensures
        0 <= output_count_before(b, s) <= output_count_before(b, n),
        s < n ==> output_count_before(b, s) + b.requests@[s].emit_count() <= output_count_before(
            b,
            n,
        ),
    decreases n,
{
    if s < n {
        lemma_emitting(b, s, n - 1);
    } else if n > 0 {
        lemma_emitting(b, n - 1, n - 1);
    }
}

/// A batch gives no more outputs than it has tokens.
pub proof fn lemma_outputs_in_tokens(b: Batch, s: int)
    requires
        b.wf(),
        0 <= s <= b.requests@.len(),
    ensures
        0 <= output_count_before(b, s) <= first_token_index(b.den(), s),
    decreases s,
{
    if s > 0 {
        lemma_outputs_in_tokens(b, s - 1);
        b.lemma_start_bounds(s - 1);
        reveal(Batch::wf);
        reveal(crate::batch::BatchEntry::wf);
        assert(b.requests@[s - 1].wf());
    }
}

/// The batched request that gives output `k`, and which of its outputs it is.
pub proof fn lemma_nth_output(b: Batch, k: int, n: int) -> (at: (int, int))
    requires
        0 <= n <= b.requests@.len(),
        0 <= k < output_count_before(b, n),
    ensures
        gives(b, at.0, at.1) && at.0 < n,
        output_count_before(b, at.0) + at.1 == k,
    decreases n,
{
    if k >= output_count_before(b, n - 1) {
        (n - 1, k - output_count_before(b, n - 1))
    } else {
        lemma_nth_output(b, k, n - 1)
    }
}

/// Two outputs with the same number are the same output.
pub proof fn lemma_one_output(b: Batch, x: (int, int), y: (int, int))
    requires
        gives(b, x.0, x.1) && gives(b, y.0, y.1),
        output_count_before(b, x.0) + x.1 == output_count_before(b, y.0) + y.1,
    ensures
        x == y,
{
    if x.0 < y.0 {
        lemma_emitting(b, x.0, y.0);
    } else if y.0 < x.0 {
        lemma_emitting(b, y.0, x.0);
    }
}

/// **The step of an output** is one that the record runs, at the output's token index.
pub proof fn lemma_output_runs(b: Batch, s: int, j: int)
    requires
        b.wf(),
        gives(b, s, j),
    ensures
        b.requests@[s].emit_first() + j < b.requests@[s].count,
        b.den().len() == b.requests@.len() && b.den()[s].wf() && b.den()[s].count
            == b.requests@[s].count && b.den()[s].first == b.requests@[s].first,
        b.den()[s].chain.len() == b.requests@[s].old + b.requests@[s].count,
        b.den()[s].chain[b.requests@[s].old + b.requests@[s].emit_first() + j] == output_step(
            b,
            s,
            j,
        ),
        0 <= first_token_index(b.den(), s) <= output_token(b, s, j) < first_token_index(
            b.den(),
            s + 1,
        ) <= first_token_index(b.den(), b.den().len() as int),
{
    reveal(Batch::wf);
    reveal(crate::batch::BatchEntry::wf);
    b.lemma_batch();
    assert(b.requests@[s].wf());
    b.lemma_given(s);
    assert(b.given(s)[j] == output_step(b, s, j));
    b.lemma_start_bounds(s);
    b.lemma_start_bounds(s + 1);
}

/// **What entry `k` of the table is**: the token index of output `at.1` of batched request `at.0`.
/// With `lemma_batch_token_names_step` at that request's step `emit_first + at.1`, output `k` is of
/// that step.
pub proof fn lemma_pick_output(m: Mem, args: Args, b: Batch, t: PicksAt, k: int) -> (at: (int, int))
    requires
        b.wf(),
        picks_match(m, args, b, t),
        0 <= k < output_count_before(b, b.requests@.len() as int),
    ensures
        gives(b, at.0, at.1),
        b.requests@[at.0].emit_first() + at.1 < b.requests@[at.0].count,
        output_count_before(b, at.0) + at.1 == k,
        table_word(m, args, t.at, t.kind, k) == Some(output_token(b, at.0, at.1)),
{
    let at = lemma_nth_output(b, k, b.requests@.len() as int);
    reveal(picks_match);
    reveal(picks_of_request);
    reveal(Batch::wf);
    reveal(crate::batch::BatchEntry::wf);
    assert(b.requests@[at.0].wf());
    assert(picks_of_request(m, args, b, t, at.0));
    assert(pick_entry(m, args, b, t, at.0, at.1));
    at
}

/// **No two entries in use are equal**, so in a unit whose items are picked by the table no two
/// items name the same step.
pub proof fn lemma_picks_differ(m: Mem, args: Args, b: Batch, t: PicksAt, k1: int, k2: int)
    requires
        b.wf(),
        picks_match(m, args, b, t),
        0 <= k1 < k2 < output_count_before(b, b.requests@.len() as int),
    ensures
        table_word(m, args, t.at, t.kind, k1) != table_word(m, args, t.at, t.kind, k2),
{
    let (a1, a2) = (lemma_pick_output(m, args, b, t, k1), lemma_pick_output(m, args, b, t, k2));
    b.lemma_start_bounds(a1.0);
    b.lemma_start_bounds(a2.0);
    if a2.0 < a1.0 {
        lemma_emitting(b, a2.0, a1.0);
    } else if a1.0 < a2.0 {
        lemma_starts_between(b, a1.0 + 1, a2.0);
    }
}

/// The starts of the batched requests do not decrease.
pub proof fn lemma_starts_between(b: Batch, s: int, n: int)
    requires
        b.wf(),
        0 <= s <= n <= b.requests@.len(),
    ensures
        first_token_index(b.den(), s) <= first_token_index(b.den(), n),
    decreases n - s,
{
    if s < n {
        b.lemma_start_bounds(s);
        lemma_starts_between(b, s + 1, n);
    }
}

} // verus!

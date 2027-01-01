//! **What the written tables say is what `written/` asks**. From each column as the writer left it,
//! this file derives the predicates over the plan's writer, the batch, the pages and the values
//! from which the block's statement follows.
#[cfg(verus_keep_ghost)]
use super::super::record_window::WindowWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_write_runs::RunsWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_write_beside::SplitListTable;
#[cfg(verus_keep_ghost)]
use super::super::record_write_states::StateWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_write_states::one_table;
#[cfg(verus_keep_ghost)]
use super::super::record_writer::{
    AuxiliaryInputWritePlan, CellsWritePlan, ConstWriteSpec, FeedWritePlan, LeafWriteSpec,
    PicksWritePlan, PlanBlockWriter,
};
#[cfg(verus_keep_ghost)]
use super::block::{BlockColumn, ColumnContent};
#[cfg(verus_keep_ghost)]
use super::rows::{gpu_feeds, BatchSource};
#[cfg(verus_keep_ghost)]
use super::{
    beside::{beside_is, beside_room},
    block::{input_alike, lemma_leaf_says, room_in, says},
    aux_inputs::{aux_inputs_room, AuxiliaryInputColumn},
    cells::request_cells_written,
    feed::feed_room,
    leaf::{first_of, lemma_first_next, request_input_written, steps_of},
    lists::{lemma_list_words_right, list_column, list_room},
    tables::{
        unit_asks_of, beside_in, aux_inputs_at, aux_inputs_in, const_in, element_in, element_is,
        feed_in, has_table, leaf_in, list_in, list_used, lists_in, part_at, picks_in,
        plan_window_in, state_in, store_in, tables_right, whole_in, window_in,
    },
    units::ReadWord,
    whole_written::{lemma_whole_one, lemma_whole_rest, lemma_whole_item},
    windows::request_lows,
};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before, words_say},
    record_aux_inputs::{aux_say, column_says},
    record_feed::{feed_say, FeedColumn},
    record_picks::{gives, output_step, picks_match},
    record_states::{
        cuts_say, intermediate_states_match_table, part_says, reads_say, starts_say, state_read_at,
        unit_at, units_say, units_listed, writes_say, SpecUnitWords,
    },
    written::{
        aux_inputs::aux_of,
        cells::{cells_of, lemma_starts_rise, write_room},
        const_laws::{const_written, consts_written},
        feed::feed_words,
        leaf::{leaf_output, item_holds, items_used, leaf_word, leaf_written},
        picks::pick_words,
        block::env_grows,
        beside::{beside_word, beside_written},
        block_lists::{
            begin, lists_fit, lists_written, table_there, table_words_written,
            run_table_words_right,
        },
        cell_laws::runs,
        leaf_laws::{elem_in, fed, output_in, values_in, ElemBound},
        leaf_rest::{ends_inside, leaf_empty, leaf_rest},
        window_laws::{listed_of, lowest, window_written},
        plan_laws::{asks_fit, leaf_plan, leaf_given_of, value_met, PlanAsks},
        plan::{
            beside_there, block_written, rest_written, store_written, values_written, window_there,
            StepGives,
        },
        states::{own_state_written, state_fits, states_written, store_words_of, units_room},
    },
};
#[cfg(verus_keep_ghost)]
use crate::{
    batch::Batch,
    frame_names::{batch_steps, lemma_batch_len, lemma_batch_steps, BatchedRequest},
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::Column;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{column_at, lemma_words_of, step_of, word_of, words_of},
    table::empty_from,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Each table of the list, except number `late`, says what `rows` say.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn tables_match_batch<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    batch: &R,
    late: int,
) -> bool {
    forall|i: int| 0 <= i < ts.len() && i != late ==> says(b, #[trigger] ts[i], batch)
}

/// The batched requests have room in each table except number `late`.
#[verifier::opaque]
pub open spec fn all_room<R: BatchSource>(ts: Seq<BlockColumn>, batch: &R, late: int) -> bool {
    forall|i: int| 0 <= i < ts.len() && i != late ==> room_in(#[trigger] ts[i], batch)
}

/// A single table of the list says what `rows` say, and they have room in it.
pub(super) proof fn lemma_one_says<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    batch: &R,
    t: BlockColumn,
)
    requires
        ts.contains(t) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ),
    ensures
        says(b, t, batch) && room_in(t, batch),
{
    reveal(tables_match_batch);
    reveal(all_room);
    let i = choose|i: int| 0 <= i < ts.len() && ts[i] == t;
    assert(says(b, ts[i], batch) && room_in(ts[i], batch));
}

/// **The starts, lengths, first pages and cells of store `e` are written.**
pub proof fn lemma_columns_give_cells<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: CellsWritePlan,
    e: usize,
    source: &R,
)
    requires
        store_in(ts, w, e) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ),
        forall|s: int|
            source.batch().requests@.len() <= s < w.requests ==> #[trigger] source.pages(
                e as int,
            ).first_of(s) == 0,
    ensures
        w.requests < usize::MAX,
        words_say(cells_of(b, w), source.pages(e as int), source.batch(), write_room(w)),
{
    reveal(store_in);
    let u = source.pages(e as int);
    let starts = column_at(w.starts_at, w.kind, w.requests + 1);
    let lens = column_at(w.lens_at, w.kind, w.requests as int);
    let slots = column_at(w.slots_at, w.slot_kind, w.tokens as int);
    lemma_one_says(b, ts, source, BlockColumn { at: starts, what: ColumnContent::Starts });
    lemma_one_says(b, ts, source, BlockColumn { at: lens, what: ColumnContent::Lens });
    lemma_one_says(
        b,
        ts,
        source,
        BlockColumn { at: slots, what: ColumnContent::Slots(e, w.cells) },
    );
    if let Some(at) = w.first_at {
        lemma_one_says(
            b,
            ts,
            source,
            BlockColumn {
                at: column_at(at, w.kind, w.requests as int),
                what: ColumnContent::Firsts(e),
            },
        );
        let c = column_at(at, w.kind, w.requests as int);
        lemma_words_of(b, c);
        reveal(says);
        assert forall|s: int| 0 <= s < w.requests implies #[trigger] u.first_of(s) == words_of(
            b,
            c,
        )[s] by {
            assert(word_of(b, c, s) == words_of(b, c)[s]);
        }
    }
    reveal(says);
    reveal(room_in);
    reveal(words_say);
}

/// **The picks are written.**
pub proof fn lemma_columns_give_picks<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: PicksWritePlan,
    source: &R,
)
    requires
        picks_in(ts, Some(w)) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ),
    ensures
        picks_match(pick_words(b, w), source.batch()),
{
    let c = column_at(w.at, w.kind, w.entries as int);
    lemma_one_says(b, ts, source, BlockColumn { at: c, what: ColumnContent::Picks });
    reveal(says);
}

/// Word `r` of the second part is word `r + rows` of the table.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_second_part(b: Seq<u8>, w: StateWritePlan, r: int)
    requires
        part_at(w) <= usize::MAX,
    ensures
        word_of(b, column_at(part_at(w) as usize, w.kind, w.requests as int), r) == word_of(
            b,
            column_at(w.to_at, w.kind, w.requests * w.keeps),
            r + 1 * w.requests,
        ),
{
    reveal(word_of);
    reveal(step_of);
    let x = word_width(w.kind.den()) as int;
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(x, r, w.requests as int);
}

/// What the tables of the written units say, of the block's words (`store_words_of`). The units and
/// the cuts are written, and the store lists `keeps` units for each batched request. Each batched
/// request leaves a mid-prompt state exactly if the plan has a table of cuts. Without a table of
/// starts each runs one token, and without a table of cells each reads cell 0. If one table serves
/// for reading and writing, it holds the units that are read.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
spec fn columns_say(
    b: Seq<u8>,
    w: StateWritePlan,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    let x = store_words_of(b, w);
    &&& writes_say(x, said.writes, units_room(w)) && cuts_say(x.cut, said.cuts, w.requests as int)
    &&& w.requests < usize::MAX && x.to.len() == w.requests * w.keeps
    &&& said.writes.len() == said.reads.len() * w.keeps && intermediate_states_match_table(
        w.cut_at is Some,
        batch,
    )
    &&& w.starts_at is None ==> forall|r: int|
        0 <= r < batch.len() ==> (#[trigger] batch[r]).count == 1
    &&& w.cell_at is None ==> forall|r: int| (#[trigger] state_read_at(said.reads, r)).1 == 0
    &&& one_table(w) ==> forall|r: int|
        0 <= r < w.requests ==> #[trigger] x.from[r] == state_read_at(said.reads, r).0
}

/// `columns_say` holds where all written units stand in one table.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_columns_give_units<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: StateWritePlan,
    batch: &R,
)
    requires
        w.cut_at is None && state_in(ts, w) && tables_match_batch(b, ts, batch, ts.len() as int)
            && all_room(ts, batch, ts.len() as int),
        one_table(w) ==> batch.said(w.store as int).stays(),
    ensures
        columns_say(b, w, batch.said(w.store as int), batch.batch().den()),
{
    reveal(store_words_of);
    let to = column_at(w.to_at, w.kind, w.requests * w.keeps);
    assert(w.requests < usize::MAX && w.requests * w.keeps <= usize::MAX && ts.contains(
        BlockColumn { at: to, what: ColumnContent::Unit(w.store, unit_asks_of(w)) },
    )) by {
        reveal(state_in);
    }
    lemma_one_says(
        b,
        ts,
        batch,
        BlockColumn { at: to, what: ColumnContent::Unit(w.store, unit_asks_of(w)) },
    );
    reveal(says);
    reveal(units_listed);
    reveal(room_in);
    batch.batch().lemma_batch();
    let from = column_at(w.from_at, w.kind, w.requests as int);
    lemma_words_of(b, to);
    lemma_words_of(b, from);
    let (said, x) = (batch.said(w.store as int), store_words_of(b, w));
    if one_table(w) {
        vstd::arithmetic::mul::lemma_mul_basics(w.requests as int);
        reveal(SpecUnitWords::stays);
        assert forall|r: int| 0 <= r < w.requests implies #[trigger] x.from[r] == state_read_at(
            said.reads,
            r,
        ).0 by {
            assert(x.from[r] == word_of(b, from, r) && word_of(b, from, r) == word_of(b, to, r)
                && x.to[r] == word_of(b, to, r));
        }
    }
    reveal(writes_say);
    reveal(cuts_say);
    reveal(intermediate_states_match_table);
    reveal(columns_say);
}

/// `columns_say` holds where the written units stand in two tables, one for the mid-prompt states
/// and one for the last states, and a third says where the mid-prompt states lie.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_columns_give_parts<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: StateWritePlan,
    batch: &R,
)
    requires
        w.cut_at is Some && state_in(ts, w) && tables_match_batch(b, ts, batch, ts.len() as int)
            && all_room(ts, batch, ts.len() as int),
    ensures
        columns_say(b, w, batch.said(w.store as int), batch.batch().den()),
{
    reveal(store_words_of);
    let (s, asks, n) = (w.cut_at->0, unit_asks_of(w), w.requests as int);
    let (one, two, cut) = (
        column_at(w.to_at, w.kind, n),
        column_at(part_at(w) as usize, w.kind, n),
        column_at(s.0, s.1, w.requests + 1),
    );
    assert(w.requests < usize::MAX && w.requests * w.keeps <= usize::MAX && w.keeps == 2 && part_at(
        w,
    ) <= usize::MAX && ts.contains(
        BlockColumn { at: one, what: ColumnContent::Part(w.store, asks, 0) },
    ) && ts.contains(BlockColumn { at: two, what: ColumnContent::Part(w.store, asks, 1) })
        && ts.contains(
        BlockColumn { at: cut, what: ColumnContent::Cut(w.store, (w.requests + 1) as usize) },
    )) by {
        reveal(state_in);
    }
    lemma_one_says(
        b,
        ts,
        batch,
        BlockColumn { at: one, what: ColumnContent::Part(w.store, asks, 0) },
    );
    lemma_one_says(
        b,
        ts,
        batch,
        BlockColumn { at: two, what: ColumnContent::Part(w.store, asks, 1) },
    );
    lemma_one_says(
        b,
        ts,
        batch,
        BlockColumn { at: cut, what: ColumnContent::Cut(w.store, (w.requests + 1) as usize) },
    );
    reveal(says);
    reveal(units_listed);
    reveal(room_in);
    batch.batch().lemma_batch();
    let to = column_at(w.to_at, w.kind, n * w.keeps);
    lemma_words_of(b, to);
    lemma_words_of(b, one);
    lemma_words_of(b, two);
    lemma_words_of(b, cut);
    let (said, x) = (batch.said(w.store as int), store_words_of(b, w));
    assert(x.to.len() == n + n) by {
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(n, 1, 1);
        vstd::arithmetic::mul::lemma_mul_basics(n);
        assert(w.requests * w.keeps == n * 2);
    }
    vstd::arithmetic::mul::lemma_mul_basics(n);
    assert forall|r: int, j: int|
        0 <= r < w.requests && 0 <= j < w.keeps implies #[trigger] part_says(
        x,
        said.writes,
        units_room(w),
        r,
        j,
    ) by {
        assert(j == 0 || j == 1);
        if j == 0 {
            assert(r + 0 * n == r && r * w.keeps + 0 == r * w.keeps);
            assert(word_of(b, one, r) == word_of(b, to, r)) by {
                reveal(word_of);
            }
        } else {
            lemma_second_part(b, w, r);
            assert(r + 1 * n == r + n);
            assert(word_of(b, two, r) == word_of(b, to, r + n));
        }
    }
    assert forall|r: int| 0 <= r <= w.requests implies #[trigger] (x.cut->0)[r] == said.cuts[r] by {
        assert((x.cut->0)[r] == unit_at(said.cuts, r));
    }
    reveal(writes_say);
    reveal(cuts_say);
    reveal(intermediate_states_match_table);
    reveal(columns_say);
}

/// The words that the batched requests read, from the block's columns: `reads_say` of the block's
/// words.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_columns_give_reads<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: StateWritePlan,
    source: &R,
)
    requires
        state_in(ts, w) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ),
        columns_say(b, w, source.said(w.store as int), source.batch().den()),
    ensures
        reads_say(store_words_of(b, w), source.said(w.store as int).reads, w.requests as int),
{
    reveal(store_words_of);
    reveal(state_in);
    let (from, has) = (
        column_at(w.from_at, w.kind, w.requests as int),
        column_at(w.has_at, w.has_kind, w.requests as int),
    );
    if !one_table(w) {
        lemma_one_says(
            b,
            ts,
            source,
            BlockColumn { at: from, what: ColumnContent::Read(w.store, ReadWord::From) },
        );
    }
    lemma_one_says(
        b,
        ts,
        source,
        BlockColumn { at: has, what: ColumnContent::Read(w.store, ReadWord::Has) },
    );
    if let Some(at) = w.cell_at {
        lemma_one_says(
            b,
            ts,
            source,
            BlockColumn {
                at: column_at(at, w.kind, w.requests as int),
                what: ColumnContent::Read(w.store, ReadWord::Cell),
            },
        );
    }
    reveal(says);
    reveal(room_in);
    reveal(columns_say);
    source.batch().lemma_batch();
    let (said, x) = (source.said(w.store as int), store_words_of(b, w));
    lemma_words_of(b, from);
    lemma_words_of(b, has);
    if let Some(at) = w.cell_at {
        lemma_words_of(b, column_at(at, w.kind, w.requests as int));
    }
    reveal(reads_say);
    assert forall|r: int| 0 <= r < w.requests implies {
        let y = #[trigger] state_read_at(said.reads, r);
        &&& x.from[r] == y.0 && x.has[r] == y.2
        &&& match x.cell {
            Some(c) => c[r] == y.1,
            None => y.1 == 0,
        }
    } by {
        assert(word_of(b, from, r) == x.from[r]);
        assert(word_of(b, has, r) == x.has[r]);
        if let Some(at) = w.cell_at {
            assert(word_of(b, column_at(at, w.kind, w.requests as int), r) == (x.cell->0)[r]);
        }
    }
}

/// **What store of units `w.store` says is written**: the words that the batched requests read, the
/// units that they write, and where their tokens start.
pub proof fn lemma_columns_give_state<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: StateWritePlan,
    words: Seq<SpecUnitWords>,
    source: &R,
)
    requires
        state_in(ts, w) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ),
        words.len() == source.unit_stores() && forall|g: int|
            0 <= g < words.len() ==> #[trigger] words[g] == source.said(g),
        one_table(w) ==> words[w.store as int].stays(),
    ensures
        own_state_written(b, w, words, source.batch().den()),
{
    reveal(store_words_of);
    let batch = source.batch();
    let said = source.said(w.store as int);
    assert(w.store < words.len() && said.reads.len() == batch.requests@.len() <= w.requests) by {
        reveal(state_in);
        reveal(room_in);
        lemma_one_says(
            b,
            ts,
            source,
            BlockColumn {
                at: column_at(w.has_at, w.has_kind, w.requests as int),
                what: ColumnContent::Read(w.store, ReadWord::Has),
            },
        );
        reveal(says);
        batch.lemma_batch();
    }
    assert(words[w.store as int] == said);
    batch.lemma_batch();
    if w.cut_at is Some {
        lemma_columns_give_parts(b, ts, w, source);
    } else {
        lemma_columns_give_units(b, ts, w, source);
    }
    lemma_columns_give_reads(b, ts, w, source);
    assert(store_words_of(b, w).starts matches Some(c) ==> starts_say(
        c,
        batch.den(),
        w.requests as int,
    )) by {
        reveal(state_in);
        reveal(columns_say);
        if let Some(s) = w.starts_at {
            let col = BlockColumn {
                at: column_at(s.0, s.1, w.requests + 1),
                what: ColumnContent::Starts,
            };
            lemma_one_says(b, ts, source, col);
            reveal(says);
        }
    }
    reveal(columns_say);
    lemma_words_of(b, column_at(w.from_at, w.kind, w.requests as int));
    lemma_words_of(b, column_at(w.has_at, w.has_kind, w.requests as int));
    if let Some(at) = w.cell_at {
        lemma_words_of(b, column_at(at, w.kind, w.requests as int));
    }
    if let Some(s) = w.cut_at {
        lemma_words_of(b, column_at(s.0, s.1, w.requests + 1));
    }
    assert(state_fits(w, said, batch.den())) by {
        reveal(state_fits);
        batch.lemma_batch();
    }
    reveal(units_say);
}

/// **A word that is the same in every record holds its number.**
proof fn lemma_columns_give_const<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    c: ConstWriteSpec,
    batch: &R,
)
    requires
        const_in(ts, c) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ),
    ensures
        const_written(b, c),
{
    let at = column_at(c.at, c.kind, 1);
    lemma_one_says(b, ts, batch, BlockColumn { at, what: ColumnContent::Word(c.value) });
    reveal(says);
    reveal(empty_from);
}

/// What the owner of the batch says of input `x`: the words that it gives are the input's values at
/// the record's tokens, or at its outputs alone for an input that goes by them.
#[verifier::opaque]
pub open spec fn values_are<R: BatchSource>(batch: &R, x: int, s: LeafWriteSpec, env: Env) -> bool {
    &&& s.elem_count == batch.leaf_elems(x)
    &&& forall|r: int, i: int|
        0 <= r < batch.batch().requests@.len() && steps_of(batch.batch(), s.picked_only, r).0 <= i
            < steps_of(batch.batch(), s.picked_only, r).0 + steps_of(
            batch.batch(),
            s.picked_only,
            r,
        ).1 ==> #[trigger] value_is(batch, x, s, env, r, i)
}

/// `rows` give the value of input `x` at new token `i` of batched request `r`.
#[verifier::opaque]
pub open spec fn value_is<R: BatchSource>(
    batch: &R,
    x: int,
    s: LeafWriteSpec,
    env: Env,
    r: int,
    i: int,
) -> bool {
    let id = ValueId {
        step: StepId((batch.batch().requests@[r].first + i) as nat),
        node: s.node.den(),
    };
    &&& env.contains_key(id) && env[id] is Ok && env[id]->Ok_0.len() >= s.elem_count
    &&& forall|j: int|
        0 <= j < s.elem_count ==> #[trigger] batch.leaf_at(x, r, i, j) as real == env[id]->Ok_0[j]
}

/// Of the tokens of batched request `at.0` for which the input has a value, the one at place `at.1`
/// has its value in the input's row for it.
proof fn lemma_item_is_value<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: (LeafWriteSpec, int),
    source: &R,
    env: Env,
    at: (int, int),
)
    requires
        leaf_in(ts, w.0, w.1) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ) && values_are(source, w.1, w.0, env),
        w.0.elem_count > 0 && 0 <= w.1 <= usize::MAX,
        0 <= at.0 < source.batch().requests@.len() && 0 <= at.1 < steps_of(
            source.batch(),
            w.0.picked_only,
            at.0,
        ).1,
    ensures
        item_holds(
            b,
            w.0,
            first_of(source.batch(), w.0.picked_only, at.0) + at.1,
            StepId(
                (source.batch().requests@[at.0].first + steps_of(
                    source.batch(),
                    w.0.picked_only,
                    at.0,
                ).0 + at.1) as nat,
            ),
            env,
        ),
{
    reveal(tables_match_batch);
    reveal(all_room);
    reveal(leaf_in);
    let ((s, x), (r, d)) = (w, at);
    let (batch, n) = (source.batch(), source.batch().requests@.len() as int);
    let (from, first) = (steps_of(batch, s.picked_only, r).0, first_of(batch, s.picked_only, r));
    let k = first + d;
    lemma_first_next(batch, s.picked_only, r, n);
    reveal(values_are);
    reveal(value_is);
    assert(value_is(source, x, s, env, r, from + d));
    reveal(item_holds);
    if whole_in(ts, s, x) {
        lemma_whole_item(b, ts, w, source, at);
    }
    assert forall|j: int| 0 <= j < s.elem_count implies leaf_word(b, s, k, j)
        == #[trigger] source.leaf_at(x, r, from + d, j) && s.span_start + k * s.row_stride
        + s.elem_count * s.elem_stride <= s.span_end by {
        if whole_in(ts, s, x) {
            assert(leaf_word(b, s, k, j) == source.leaf_at(x, r, from + d, j));
        } else {
            assert(element_in(ts, s, x, j));
            reveal(element_in);
            let i = choose|i: int| 0 <= i < ts.len() && element_is(#[trigger] ts[i], s, x, j);
            let c = ts[i].at;
            assert(says(b, ts[i], source) && room_in(ts[i], source));
            lemma_leaf_says(b, ts[i], source, (x as usize, s.picked_only, j as usize));
            assert((x as usize) as int == x && (j as usize) as int == j);
            assert(request_input_written(b, c, source, (x, s.picked_only, j), r));
            reveal(room_in);
            reveal(request_input_written);
            assert(word_of(b, c, k) == source.leaf_at(x, r, from + d, j));
            reveal(word_of);
            reveal(leaf_word);
            vstd::arithmetic::mul::lemma_mul_inequality(k, c.n - 1, s.row_stride as int);
        }
    }
    assert(s.span_start + k * s.row_stride + s.elem_count * s.elem_stride <= s.span_end) by {
        let _ = source.leaf_at(x, r, from + d, 0);
    }
    let id = ValueId {
        step: StepId((batch.requests@[r].first + from + d) as nat),
        node: s.node.den(),
    };
    assert forall|j: int| 0 <= j < s.elem_count implies #[trigger] leaf_word(b, s, k, j) as real
        == env[id]->Ok_0[j] by {
        assert(leaf_word(b, s, k, j) == source.leaf_at(x, r, from + d, j));
    }
}

/// Batch token `t` is new token `at.1` of batched request `at.0`.
proof fn lemma_step_of_token(batch: Batch, n: int, t: int) -> (at: (int, int))
    requires
        0 <= n <= batch.requests@.len() && 0 <= t < tokens_before(batch, n),
    ensures
        0 <= at.0 < n && 0 <= at.1 < batch.requests@[at.0].count && t == tokens_before(batch, at.0)
            + at.1,
    decreases n,
{
    lemma_starts_rise(batch, 0, n);
    if n > 0 {
        lemma_next_tokens(batch, n - 1);
        if t < tokens_before(batch, n - 1) {
            lemma_step_of_token(batch, n - 1, t)
        } else {
            (n - 1, t - tokens_before(batch, n - 1))
        }
    } else {
        (0, 0)
    }
}

/// **Input `x` is written**: each row of it that is in use holds the value of its token.
pub proof fn lemma_columns_give_leaf<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    s: LeafWriteSpec,
    x: int,
    source: &R,
    env: Env,
)
    requires
        leaf_in(ts, s, x) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ) && values_are(source, x, s, env),
        s.elem_count > 0 && 0 <= x <= usize::MAX,
    ensures
        leaf_written(b, s, source.batch(), env),
{
    reveal(leaf_in);
    reveal(leaf_written);
    let (batch, n) = (source.batch(), source.batch().requests@.len() as int);
    if s.picked_only {
        assert forall|k: int, j: int| gives(batch, k, j) implies #[trigger] leaf_output(
            b,
            s,
            batch,
            (k, j),
            env,
        ) by {
            lemma_item_is_value(b, ts, (s, x), source, env, (k, j));
        }
    } else {
        let steps = batch_steps(batch.den(), n);
        assert forall|t: int| 0 <= t < steps.len() implies #[trigger] item_holds(
            b,
            s,
            t,
            steps[t],
            env,
        ) by {
            batch.lemma_batch();
            lemma_batch_len(batch.den(), n);
            let at = lemma_step_of_token(batch, n, t);
            lemma_batch_steps(batch.den(), n, at.0, at.1);
            lemma_item_is_value(b, ts, (s, x), source, env, at);
        }
    }
}

/// Element `at.2` of input `at.0` at new token `i` of batched request `s` lies in `lo ..= hi`.
// verus-lint: allow(no-new-open-spec): the term that `between` is matched on
pub open spec fn number_in<R: BatchSource>(
    batch: &R,
    at: (int, bool, int),
    lo: int,
    hi: int,
    s: int,
    i: int,
) -> bool {
    lo <= batch.leaf_at(at.0, s, i, at.2) && batch.leaf_at(at.0, s, i, at.2) <= hi
}

/// Batch token `t` is not asked: the GPU feeds it, and the input goes by the batch tokens.
/// `but_fed`: the plan excuses such tokens.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn excused<R: BatchSource>(batch: &R, picked: bool, but_fed: bool, t: int) -> bool {
    but_fed && !picked && gpu_feeds(batch.fed(), t)
}

/// Element `at.2` of input `at.0`, which goes by the outputs if `at.1`, lies in `range.0 ..=
/// range.1` at each token for which the input has a value, except those that are excused.
#[verifier::opaque]
pub open spec fn between<R: BatchSource>(
    batch: &R,
    at: (int, bool, int),
    range: (int, int),
    but_fed: bool,
) -> bool {
    forall|s: int, i: int|
        0 <= s < batch.batch().requests@.len() && steps_of(batch.batch(), at.1, s).0 <= i
            < steps_of(batch.batch(), at.1, s).0 + steps_of(batch.batch(), at.1, s).1 ==> excused(
            batch,
            at.1,
            but_fed,
            tokens_before(batch.batch(), s) + i,
        ) || #[trigger] number_in(batch, at, range.0, range.1, s, i)
}

/// Two batches that say the same of an input have it in the same range, where no token is excused.
pub proof fn lemma_between_alike<R: BatchSource, S: BatchSource>(
    a: &R,
    b: &S,
    x: (int, int),
    of: (bool, int),
    range: (int, int),
)
    requires
        input_alike(a, b, x),
    ensures
        between(a, (x.0, of.0, of.1), range, false) ==> between(b, (x.1, of.0, of.1), range, false),
{
    reveal(input_alike);
    reveal(between);
    let (y, z) = ((x.0, of.0, of.1), (x.1, of.0, of.1));
    if between(a, y, range, false) {
        assert forall|s: int, i: int|
            0 <= s < b.batch().requests@.len() && steps_of(b.batch(), z.1, s).0 <= i < steps_of(
                b.batch(),
                z.1,
                s,
            ).0 + steps_of(b.batch(), z.1, s).1 implies excused(
            b,
            z.1,
            false,
            tokens_before(b.batch(), s) + i,
        ) || #[trigger] number_in(b, z, range.0, range.1, s, i) by {
            assert(number_in(a, y, range.0, range.1, s, i));
        }
    }
}

/// An input's values are the same in an environment that has more, for any batch that says the same
/// of the input.
pub proof fn lemma_values_grow<R: BatchSource, S: BatchSource>(
    sources: (&R, &S),
    x: int,
    s: LeafWriteSpec,
    env: (Env, Env),
)
    requires
        values_are(sources.0, x, s, env.0) && env_grows(env.0, env.1) && input_alike(
            sources.0,
            sources.1,
            (x, x),
        ),
    ensures
        values_are(sources.1, x, s, env.1),
{
    reveal(values_are);
    reveal(input_alike);
    let (a, b) = sources;
    assert forall|r: int, i: int|
        0 <= r < b.batch().requests@.len() && steps_of(b.batch(), s.picked_only, r).0 <= i
            < steps_of(b.batch(), s.picked_only, r).0 + steps_of(
            b.batch(),
            s.picked_only,
            r,
        ).1 implies #[trigger] value_is(b, x, s, env.1, r, i) by {
        assert(value_is(a, x, s, env.0, r, i));
        reveal(value_is);
        reveal(env_grows);
        assert forall|j: int| 0 <= j < s.elem_count implies #[trigger] b.leaf_at(x, r, i, j) as real
            == env.1[ValueId {
            step: StepId((b.batch().requests@[r].first + i) as nat),
            node: s.node.den(),
        }]->Ok_0[j] by {
            assert(a.leaf_at(x, r, i, j) == b.leaf_at(x, r, i, j));
        }
    }
}

/// The input's value at new token `at.1` of batched request `at.0` has the element in its range.
proof fn lemma_element_in<R: BatchSource>(
    batch: &R,
    x: (int, LeafWriteSpec),
    env: Env,
    e: ElemBound,
    at: (int, int),
    but_fed: bool,
)
    requires
        values_are(batch, x.0, x.1, env) && e.elem < x.1.elem_count && between(
            batch,
            (x.0, x.1.picked_only, e.elem as int),
            (e.lo as int, e.hi as int),
            but_fed,
        ),
        !excused(batch, x.1.picked_only, but_fed, tokens_before(batch.batch(), at.0) + at.1),
        0 <= at.0 < batch.batch().requests@.len() && steps_of(
            batch.batch(),
            x.1.picked_only,
            at.0,
        ).0 <= at.1 < steps_of(batch.batch(), x.1.picked_only, at.0).0 + steps_of(
            batch.batch(),
            x.1.picked_only,
            at.0,
        ).1,
    ensures
        elem_in(
            env,
            StepId((batch.batch().requests@[at.0].first + at.1) as nat),
            x.1.node.den(),
            e,
        ),
{
    reveal(values_are);
    reveal(value_is);
    reveal(between);
    assert(value_is(batch, x.0, x.1, env, at.0, at.1));
    let (y, range) = ((x.0, x.1.picked_only, e.elem as int), (e.lo as int, e.hi as int));
    assert(between(batch, y, range, but_fed) && !excused(
        batch,
        y.1,
        but_fed,
        tokens_before(batch.batch(), at.0) + at.1,
    ));
    assert(number_in(batch, y, range.0, range.1, at.0, at.1));
    let v = batch.leaf_at(x.0, at.0, at.1, e.elem as int);
    assert(e.lo as real <= v as real && v as real <= e.hi as real);
}

/// **What the plan asks of a value is met** if the element lies in its range at each token.
pub proof fn lemma_value_met<R: BatchSource>(
    source: &R,
    k: PlanAsks,
    w: PlanBlockWriter,
    r: StepGives,
    i: int,
)
    requires
        batch_matches_step(source, w, r) && asks_fit(k, w) && 0 <= i < k.values@.len(),
        ({
            let (v, s) = (k.values@[i], w.leaves_plan@[k.values@[i].leaf as int]);
            v.at.elem < s.elem_count && between(
                source,
                (v.leaf as int, s.picked_only, v.at.elem as int),
                (v.at.lo as int, v.at.hi as int),
                v.fed && w.feed_plan is Some,
            )
        }),
    ensures
        value_met(k, w, r, i),
{
    reveal(asks_fit);
    reveal(batch_matches_step);
    reveal(values_in);
    let (v, batch, n) = (k.values@[i], source.batch(), source.batch().requests@.len() as int);
    let (x, s) = (v.leaf as int, w.leaves_plan@[v.leaf as int]);
    assert(values_are(source, x, s, r.values));
    let (p, given) = (leaf_plan(k, &w, v), leaf_given_of(r));
    if s.picked_only {
        assert forall|a: int, j: int| gives(batch, a, j) implies #[trigger] output_in(
            *p.s,
            given,
            v.at,
            (a, j),
        ) by {
            lemma_element_in(
                source,
                (x, s),
                r.values,
                v.at,
                (a, batch.requests@[a].emit_first() + j),
                v.fed && w.feed_plan is Some,
            );
        }
    } else {
        let steps = batch_steps(batch.den(), n);
        assert forall|t: int| 0 <= t < steps.len() && !fed(p, given, t) implies #[trigger] elem_in(
            given.env,
            steps[t],
            p.s.node.den(),
            v.at,
        ) by {
            batch.lemma_batch();
            lemma_batch_len(batch.den(), n);
            let at = lemma_step_of_token(batch, n, t);
            lemma_batch_steps(batch.den(), n, at.0, at.1);
            lemma_element_in(source, (x, s), r.values, v.at, at, v.fed && w.feed_plan is Some);
        }
    }
}

/// **Input `x` is 0 in each of its rows that belongs to no token**, as far as its part of the block
/// goes.
proof fn lemma_columns_give_rest<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    s: LeafWriteSpec,
    x: int,
    source: &R,
)
    requires
        leaf_in(ts, s, x) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ),
        0 <= x <= usize::MAX,
    ensures
        leaf_rest(b, s, source.batch()),
{
    reveal(tables_match_batch);
    reveal(all_room);
    reveal(leaf_in);
    reveal(leaf_rest);
    let (batch, n) = (source.batch(), source.batch().requests@.len() as int);
    batch.lemma_batch();
    lemma_batch_len(batch.den(), n);
    lemma_first_next(batch, s.picked_only, n, n);
    if whole_in(ts, s, x) {
        lemma_whole_one(b, ts, s, x, source);
        lemma_first_next(batch, s.picked_only, 0, n);
        lemma_whole_rest(b, ts, s, x, source);
        return;
    }
    assert forall|r: int|
        items_used(s, batch) <= r && ends_inside(s, r) implies #[trigger] leaf_empty(b, s, r) by {
        reveal(leaf_empty);
        assert forall|j: int| 0 <= j < s.elem_count implies #[trigger] leaf_word(b, s, r, j)
            == 0 by {
            assert(element_in(ts, s, x, j));
            reveal(element_in);
            let i = choose|i: int| 0 <= i < ts.len() && element_is(#[trigger] ts[i], s, x, j);
            let c = ts[i].at;
            assert(says(b, ts[i], source) && room_in(ts[i], source));
            // The column is a leaf, so `says` opens to that arm alone.
            assert(ts[i].what == ColumnContent::Leaf(x as usize, s.picked_only, j as usize));
            reveal(says);
            reveal(empty_from);
            if r >= c.n {
                vstd::arithmetic::mul::lemma_mul_inequality(c.n as int, r, s.row_stride as int);
            }
            assert(word_of(b, c, r) == 0);
            reveal(word_of);
            reveal(leaf_word);
        }
    }
}

/// **The two extra tables of a store that is read through a window are written.**
proof fn lemma_columns_give_window<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: WindowWritePlan,
    at: CellsWritePlan,
    source: &R,
)
    requires
        window_in(ts, w, at) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ),
    ensures
        w.store < source.stores() && window_written(
            b,
            w,
            at,
            source.pages(w.store as int),
            source.batch(),
        ),
{
    reveal(window_in);
    let (batch, u, n) = (
        source.batch(),
        source.pages(w.store as int),
        source.batch().requests@.len() as int,
    );
    let (listed, low) = (
        column_at(w.listed.0, w.listed.1, at.requests as int),
        column_at(w.low.0, w.low.1, at.tokens as int),
    );
    lemma_one_says(
        b,
        ts,
        source,
        BlockColumn { at: listed, what: ColumnContent::Listed(w.store, at.cells) },
    );
    lemma_one_says(b, ts, source, BlockColumn { at: low, what: ColumnContent::Low(w.back) });
    reveal(says);
    reveal(room_in);
    reveal(window_written);
    lemma_starts_rise(batch, 0, n);
    assert forall|s: int| 0 <= s < at.requests implies #[trigger] word_of(b, listed, s) == if s
        < n {
        listed_of(batch, u, at.cells as int, s)
    } else {
        0
    } by {}
    assert forall|s: int, i: int| #[trigger] runs(batch, s, i) implies word_of(
        b,
        low,
        tokens_before(batch, s) + i,
    ) == lowest(batch.requests@[s].old + i, w.back as int) by {
        assert(request_lows(b, low, batch, w.back as int, s, batch.requests@[s].count as int));
        reveal(request_lows);
    }
    assert forall|t: int| tokens_before(batch, n) <= t < at.tokens implies #[trigger] word_of(
        b,
        low,
        t,
    ) == 0 by {
        reveal(empty_from);
    }
}

/// **The plan's lists of blocks are written.**
proof fn lemma_columns_give_lists<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    p: RunsWritePlan,
    source: &R,
)
    requires
        lists_in(ts, p) && tables_match_batch(b, ts, source, ts.len() as int) && all_room(
            ts,
            source,
            ts.len() as int,
        ),
    ensures
        lists_written(b, p, source.batch()),
{
    reveal(lists_in);
    reveal(lists_written);
    let batch = source.batch();
    assert forall|j: int| 0 <= j < p.tables@.len() implies #[trigger] table_words_written(
        b,
        p,
        batch,
        j,
    ) by {
        assert(list_in(ts, p, j));
        let (t, l) = (p.tables@[j], p.lists@[p.tables@[j].list as int]);
        lemma_one_says(
            b,
            ts,
            source,
            BlockColumn { at: list_column(t), what: ColumnContent::List(t, l) },
        );
        reveal(says);
        reveal(room_in);
        reveal(table_words_written);
        let v = lemma_list_words_right(b, t, l, batch);
        assert(run_table_words_right(t, l, batch, v) && table_there(b, t, v));
    }
    assert(lists_fit(p, batch, p.lists@.len() as int)) by {
        reveal(lists_fit);
        assert forall|i: int| 0 <= i < p.lists@.len() implies 0 < (#[trigger] p.lists@[i]).block
            && begin(batch, p.lists@[i].block as int, p.lists@[i].runs as int)
            <= p.lists@[i].places by {
            assert(has_table(p, i));
            reveal(has_table);
            let j = choose|j: int| #[trigger] list_used(p, i, j);
            assert(list_in(ts, p, j));
            let t = p.tables@[j];
            lemma_one_says(
                b,
                ts,
                source,
                BlockColumn { at: list_column(t), what: ColumnContent::List(t, p.lists@[i]) },
            );
            reveal(room_in);
            reveal(list_room);
        }
    }
}

/// **A list that splits the requests between two kernels is written.**
proof fn lemma_split_list_written<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    t: SplitListTable,
    batch: &R,
)
    requires
        beside_in(ts, t) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ),
    ensures
        t.store < batch.unit_stores() && beside_written(
            b,
            t,
            batch.said(t.store as int),
            batch.batch(),
        ),
{
    let c = column_at(t.at, t.kind, t.n as int);
    lemma_one_says(b, ts, batch, BlockColumn { at: c, what: ColumnContent::Beside(t) });
    reveal(says);
    reveal(room_in);
    reveal(beside_is);
    reveal(beside_room);
    reveal(beside_written);
    assert forall|k: int| 0 <= k < t.n implies #[trigger] word_of(b, c, k) == beside_word(
        t.word,
        t.keeps as int,
        batch.said(t.store as int),
        batch.batch(),
        k,
    ) by {}
}

/// **The feed table is written**: for each batch token whether the GPU feeds it, and which kept
/// output it takes in.
proof fn lemma_columns_give_feed<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: FeedWritePlan,
    batch: &R,
)
    requires
        feed_in(ts, w) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ),
    ensures
        batch.fed() matches Some(x) && feed_say(feed_words(b, w), x.ups, x.prev),
{
    reveal(feed_in);
    let (has, src) = (
        column_at(w.has_at, WordKindData::I32, w.tokens as int),
        column_at(w.src_at, WordKindData::I32, w.tokens as int),
    );
    lemma_one_says(
        b,
        ts,
        batch,
        BlockColumn { at: has, what: ColumnContent::Feed(FeedColumn::Has) },
    );
    lemma_one_says(
        b,
        ts,
        batch,
        BlockColumn { at: src, what: ColumnContent::Feed(FeedColumn::Src) },
    );
    reveal(says);
    reveal(room_in);
    reveal(feed_room);
    reveal(feed_say);
    lemma_words_of(b, has);
}

/// One column of the tables of values and of groups is written: its words are column `w` of the
/// batch tokens.
proof fn lemma_columns_give_word<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    at: usize,
    n: u32,
    w: AuxiliaryInputColumn,
    batch: &R,
)
    requires
        aux_inputs_at(ts, at, n, w) && tables_match_batch(b, ts, batch, ts.len() as int)
            && all_room(ts, batch, ts.len() as int),
    ensures
        column_says(
            words_of(b, column_at(at, WordKindData::I32, n as int)),
            n as int,
            batch.token_aux_inputs(),
            w,
        ),
{
    let c = column_at(at, WordKindData::I32, n as int);
    lemma_one_says(b, ts, batch, BlockColumn { at: c, what: ColumnContent::AuxiliaryInput(w) });
    reveal(says);
}

/// **The tables of values and of groups are written**: their words say what `aux_say` asks, for
/// each batch token what the session says of it.
proof fn lemma_aux_input_tables_written<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    w: AuxiliaryInputWritePlan,
    batch: &R,
)
    requires
        aux_inputs_in(ts, w) && tables_match_batch(b, ts, batch, ts.len() as int) && all_room(
            ts,
            batch,
            ts.len() as int,
        ),
    ensures
        aux_say(aux_of(b, w), (w.tokens as int, 0), batch.token_aux_inputs()),
{
    reveal(aux_inputs_in);
    reveal(aux_say);
    reveal(aux_of);
    if let Some(v) = w.values {
        lemma_columns_give_word(b, ts, v.has_at, w.tokens, AuxiliaryInputColumn::Has, batch);
        lemma_columns_give_word(b, ts, v.unit_at, w.tokens, AuxiliaryInputColumn::Unit, batch);
        if let Some(at) = v.at_at {
            lemma_columns_give_word(b, ts, at, w.tokens, AuxiliaryInputColumn::ValueIndex, batch);
        }
    }
    if let Some(g) = w.groups {
        lemma_columns_give_word(b, ts, g.high_at, w.tokens, AuxiliaryInputColumn::High, batch);
        lemma_columns_give_word(b, ts, g.req_at, w.tokens, AuxiliaryInputColumn::Req, batch);
        lemma_columns_give_word(b, ts, g.pos_at, w.tokens, AuxiliaryInputColumn::Pos, batch);
    }
}

/// The batch `rows`, as its owner gives it for the plan's writer `w`, is the one of the step `r`:
/// the same batch, pages, units and values.
#[verifier::opaque]
pub open spec fn batch_matches_step<R: BatchSource>(
    batch: &R,
    w: PlanBlockWriter,
    r: StepGives,
) -> bool {
    &&& r.batch == batch.batch() && r.fed == batch.fed() && r.token_aux_inputs
        == batch.token_aux_inputs() && r.pages.len() == batch.stores() && r.words.len()
        == batch.unit_stores() && forall|g: int|
        0 <= g < r.words.len() ==> #[trigger] r.words[g] == batch.said(g)
    &&& forall|e: int| 0 <= e < w.cells_plans@.len() ==> #[trigger] r.pages[e] == batch.pages(e)
    &&& forall|e: int, s: int|
        0 <= e < w.cells_plans@.len() && r.batch.requests@.len() <= s < w.cells_plans@[e].requests
            ==> #[trigger] r.pages[e].first_of(s) == 0
    &&& forall|x: int|
        0 <= x < w.leaves_plan@.len() ==> #[trigger] values_are(
            batch,
            x,
            w.leaves_plan@[x],
            r.values,
        )
}

/// **A block is written (`block_written`) if every table says what `rows` say.** That is all that
/// the block's statement asks of a writer.
pub proof fn lemma_columns_give_block<R: BatchSource>(
    b: Seq<u8>,
    w: PlanBlockWriter,
    ts: Seq<BlockColumn>,
    batch: &R,
    r: StepGives,
)
    requires
        b.len() == w.block_len && tables_right(ts, w),
        tables_match_batch(b, ts, batch, ts.len() as int) && all_room(ts, batch, ts.len() as int)
            && batch_matches_step(batch, w, r),
        forall|i: int|
            0 <= i < w.states_plan@.len() && one_table(#[trigger] w.states_plan@[i])
                ==> r.words[w.states_plan@[i].store as int].stays(),
    ensures
        block_written(b, w, r),
{
    reveal(tables_right);
    reveal(batch_matches_step);
    reveal(block_written);
    // The length of a list fits a machine number.
    let (stores, leaves) = (w.cells_plans.len(), w.leaves_plan.len());
    assert(stores == w.cells_plans@.len() && leaves == w.leaves_plan@.len());
    assert forall|e: int| 0 <= e < w.cells_plans@.len() implies #[trigger] store_written(
        b,
        w,
        r,
        e,
    ) by {
        assert(store_in(ts, w.cells_plans@[e], e as usize) && r.pages[e] == batch.pages(e));
        assert forall|s: int|
            batch.batch().requests@.len() <= s
                < w.cells_plans@[e].requests implies #[trigger] batch.pages(e).first_of(s) == 0 by {
            assert(r.pages[e].first_of(s) == 0);
        }
        lemma_columns_give_cells(b, ts, w.cells_plans@[e], e as usize, batch);
    }
    if let Some(k) = w.picks_plan {
        lemma_columns_give_picks(b, ts, k, batch);
    }
    assert forall|x: int| 0 <= x < w.leaves_plan@.len() implies #[trigger] values_written(
        b,
        w,
        r,
        x,
    ) by {
        assert(leaf_in(ts, w.leaves_plan@[x], x) && values_are(
            batch,
            x,
            w.leaves_plan@[x],
            r.values,
        ));
        reveal(leaf_in);
        lemma_columns_give_leaf(b, ts, w.leaves_plan@[x], x, batch, r.values);
    }
    assert forall|x: int| 0 <= x < w.leaves_plan@.len() implies #[trigger] rest_written(
        b,
        w,
        r,
        x,
    ) by {
        assert(leaf_in(ts, w.leaves_plan@[x], x));
        lemma_columns_give_rest(b, ts, w.leaves_plan@[x], x, batch);
    }
    assert forall|i: int| 0 <= i < w.windows_plan@.len() implies #[trigger] window_there(
        b,
        w,
        r,
        i,
    ) by {
        assert(plan_window_in(ts, w, i));
        let x = w.windows_plan@[i];
        lemma_columns_give_window(b, ts, x, w.cells_plans@[x.store as int], batch);
        assert(r.pages[x.store as int] == batch.pages(x.store as int));
    }
    lemma_columns_give_lists(b, ts, w.runs_plan, batch);
    assert forall|i: int| 0 <= i < w.beside_plan@.len() implies #[trigger] beside_there(
        b,
        w,
        r,
        i,
    ) by {
        let t = w.beside_plan@[i];
        assert(beside_in(ts, t));
        lemma_split_list_written(b, ts, t, batch);
        assert(r.words[t.store as int] == batch.said(t.store as int));
    }
    if let Some(k) = w.feed_plan {
        lemma_columns_give_feed(b, ts, k, batch);
    }
    if let Some(k) = w.aux_inputs_plan {
        lemma_aux_input_tables_written(b, ts, k, batch);
    }
    assert(states_written(b, w.states_plan@, r.words, r.batch.den())) by {
        reveal(states_written);
        assert forall|i: int| 0 <= i < w.states_plan@.len() implies #[trigger] own_state_written(
            b,
            w.states_plan@[i],
            r.words,
            r.batch.den(),
        ) by {
            assert(state_in(ts, w.states_plan@[i]));
            lemma_columns_give_state(b, ts, w.states_plan@[i], r.words, batch);
        }
    }
    assert(consts_written(b, w.consts_plan@)) by {
        reveal(consts_written);
        assert forall|i: int| 0 <= i < w.consts_plan@.len() implies const_written(
            b,
            #[trigger] w.consts_plan@[i],
        ) by {
            assert(const_in(ts, w.consts_plan@[i]));
            lemma_columns_give_const(b, ts, w.consts_plan@[i], batch);
        }
    }
}

} // verus!

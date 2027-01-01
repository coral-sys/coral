//! **What the right tables give**: the named conditions of the cache write's `Apart` fact, from
//! `cells_say` (which a serving record's block has as it is written, and a pass's block by
//! `check_cells`) and the engine's own block table (`block_table`).
//!
//! - `lemma_cells_copied`: a GPU buffer that holds a part of the record's block has the block's
//!   words of a store's tables in that part, at the same words (`tables_in`), so they say what the
//!   block's say.
//! - `lemma_slot_is_new`: a cache row that a slot names is a new step's.
//!
//! That the cell of a new step held nothing before the record is shown for the request slots
//! (`request_cells`). That no two batch tokens write one cell is not shown here either: the plan
//! states it as a `Distinct` fact of the slot mapping, whose words all go out with the record, so
//! it follows from the batch's own numbers (`written::cell_laws`).
#[cfg(verus_keep_ghost)]
use {
    super::page_words::table_word,
    super::record_cells::{
        cached_position_of_step, cells_at, cells_say, lens_say, slot_words_say, words_say,
        lemma_cells_at, lemma_next_tokens, request_fits, slots_say, tokens_before, CellTables,
        CellWords, BatchPages, WindowAt,
    },
    super::record_check::{
        block_in, part_in_memory, parts_apart, parts_cover, parts_inside, InboxPart,
    },
    super::record_writer::{cells_for, lies_in, placed},
    super::written::{
        cells::cells_of,
        placed_words::{cells_place, lemma_cells_place, lemma_cells_place_for, lemma_cells_placed},
    },
    crate::batch::Batch,
    coral_plan_ir::ids::BufferIx,
    coral_plan_units::paged_read::TableAt,
    coral_spec::execution::memory::{Args, Mem},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// **The parts that cover a block lie inside it.**
pub proof fn lemma_parts_inside(parts: Seq<InboxPart>, n: int)
    requires
        parts_cover(parts, n),
    ensures
        parts_inside(parts, n),
{
    reveal(parts_cover);
    reveal(parts_inside);
    assert forall|i: int| 0 <= i < parts.len() implies (#[trigger] parts[i]).start <= parts[i].end
        <= n by {
        lemma_end_below(parts, n, i);
    }
}

/// Part `i` ends no later than the last part.
proof fn lemma_end_below(parts: Seq<InboxPart>, n: int, i: int)
    requires
        parts_cover(parts, n),
        0 <= i < parts.len(),
    ensures
        parts[i].end <= n,
    decreases parts.len() - i,
{
    reveal(parts_cover);
    if i + 1 < parts.len() {
        lemma_end_below(parts, n, i + 1);
        assert(parts[i].end == parts[i + 1].start);
        assert(parts[i + 1].start <= parts[i + 1].end);
    }
}

/// **The tables `t` at the same words of buffer `d`**: where a GPU's copy of the part that holds
/// them has them.
#[verifier::opaque]
pub open spec fn tables_in(t: CellTables, d: u64) -> CellTables {
    CellTables {
        starts: TableAt { buf: d, at: t.starts.at },
        lens: TableAt { buf: d, at: t.lens.at },
        slots: TableAt { buf: d, at: t.slots.at },
        window: match t.window {
            Some(x) => Some(WindowAt { first: TableAt { buf: d, at: x.first.at }, ..x }),
            None => None,
        },
        ..t
    }
}

/// **A table that lies in part `p` lies at the same byte of the part's copy in buffer `d`**: the
/// parts are in buffers of their own, so the part of the table's buffer is `p`.
pub(in crate::staged_facts) proof fn lemma_placed_in_copy(
    parts: Seq<InboxPart>,
    p: InboxPart,
    d: BufferIx,
    x: TableAt,
    kind: WordKindData,
    n: int,
    from: int,
)
    requires
        parts_apart(parts) && parts.contains(p) && x.buf == p.buffer.0,
        placed(parts, x, kind, n, from),
    ensures
        placed(seq![InboxPart { buffer: d, ..p }], TableAt { buf: d.0, at: x.at }, kind, n, from),
{
    reveal(placed);
    reveal(parts_apart);
    let i = choose|i: int| 0 <= i < parts.len() && #[trigger] lies_in(parts[i], x, kind, n, from);
    let k = parts.index_of(p);
    if i < k {
        assert(parts[i].buffer != parts[k].buffer);
    } else if k < i {
        assert(parts[k].buffer != parts[i].buffer);
    }
    let q = seq![InboxPart { buffer: d, ..p }];
    assert(lies_in(q[0], TableAt { buf: d.0, at: x.at }, kind, n, from));
}

/// **A GPU buffer that holds part `p` of the block has the block's words of a store's tables in
/// that part**, at the same words (`tables_in`), and the same words say the same of them: a
/// record's one block is checked once, and each GPU reads its own copy of it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_cells_copied(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: CellTables,
    p: InboxPart,
    d: BufferIx,
)
    requires
        part_in_memory(m, args, InboxPart { buffer: d, ..p }, b),
        parts_apart(parts) && parts_cover(parts, b.len() as int) && parts.contains(p),
        t.starts.buf == p.buffer.0 && t.lens.buf == p.buffer.0 && t.slots.buf == p.buffer.0,
        t.window matches Some(x) ==> x.first.buf == p.buffer.0,
        cells_place(parts, t) is Some,
    ensures
        cells_at(m, args, tables_in(t, d.0)) == Some(cells_of(b, cells_place(parts, t)->0)),
        forall|x: Option<CellWords>, u: BatchPages, bt: Batch|
            cells_say(x, u, bt, t) ==> #[trigger] cells_say(x, u, bt, tables_in(t, d.0)),
{
    let (w, there, q) = (
        cells_place(parts, t)->0,
        tables_in(t, d.0),
        seq![InboxPart { buffer: d, ..p }],
    );
    lemma_cells_place_for(parts, t);
    reveal(tables_in);
    let n = t.requests as int;
    lemma_placed_in_copy(parts, p, d, t.starts, t.kind, n + 1, w.starts_at as int);
    lemma_placed_in_copy(parts, p, d, t.lens, t.kind, n, w.lens_at as int);
    lemma_placed_in_copy(parts, p, d, t.slots, t.slot_kind, t.tokens as int, w.slots_at as int);
    if let Some(x) = t.window {
        lemma_placed_in_copy(parts, p, d, x.first, t.kind, n, (w.first_at->0) as int);
    }
    assert(cells_for(w, there, q));
    assert(parts_apart(q) && parts_inside(q, b.len() as int)) by {
        lemma_parts_inside(parts, b.len() as int);
        reveal(parts_apart);
        reveal(parts_inside);
        assert(parts[parts.index_of(p)] == p);
    }
    lemma_cells_place(q, there, w);
    assert(block_in(m, args, q, b)) by {
        reveal(block_in);
    }
    lemma_cells_placed(m, args, q, b, there);
    assert forall|x: Option<CellWords>, u: BatchPages, bt: Batch|
        cells_say(x, u, bt, t) implies #[trigger] cells_say(x, u, bt, there) by {
        reveal(cells_say);
        reveal(words_say);
        reveal(lens_say);
        reveal(slot_words_say);
        reveal(slots_say);
        reveal(request_fits);
    }
}

/// Cache row `v` is the cell of no step that the record runs.
#[verifier::opaque]
pub open spec fn no_new_step(u: BatchPages, batch: Batch, cells: int, v: int) -> bool {
    forall|s: int, i: int|
        0 <= s < batch.requests@.len() && 0 <= i < batch.requests@[s].count
            ==> #[trigger] cached_position_of_step(u, s, batch.requests@[s], cells, i) != v
}

/// **A cache row that a checked slot names is a new step's**: so no batch token names one that is
/// no new step's cell.
pub proof fn lemma_slot_is_new(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
    k: int,
    v: int,
)
    requires
        cells_say(cells_at(m, args, t), u, batch, t),
        0 <= k < t.tokens,
        table_word(m, args, t.slots, t.slot_kind, k) == Some(v),
        0 <= v,
    ensures
        !no_new_step(u, batch, t.cells as int, v),
{
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    reveal(no_new_step);
    lemma_cells_at(m, args, t);
    let w = cells_at(m, args, t)->Some_0;
    if k < tokens_before(batch, batch.requests@.len() as int) {
        let s = lemma_request_of_token(batch, batch.requests@.len() as int, k);
        let i = k - tokens_before(batch, s);
        assert(slots_say(w.slots, u, batch, t.cells as int, s, batch.requests@[s].count as int));
        reveal(slots_say);
        assert(w.slots[tokens_before(batch, s) + i] == cached_position_of_step(
            u,
            s,
            batch.requests@[s],
            t.cells as int,
            i,
        ));
    }
}

/// Batch token `k` belongs to a batched request.
pub(super) proof fn lemma_request_of_token(batch: Batch, n: int, k: int) -> (s: int)
    requires
        0 <= n <= batch.requests@.len(),
        0 <= k < tokens_before(batch, n),
    ensures
        0 <= s < n,
        tokens_before(batch, s) <= k < tokens_before(batch, s) + batch.requests@[s].count,
    decreases n,
{
    if n > 0 {
        lemma_next_tokens(batch, n - 1);
    } else {
        batch.lemma_batch();
    }
    if k >= tokens_before(batch, n - 1) {
        n - 1
    } else {
        lemma_request_of_token(batch, n - 1, k)
    }
}

} // verus!

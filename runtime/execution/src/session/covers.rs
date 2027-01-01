//! **What the table words about a batched request are**, as a fact about kept pages reads them in
//! the tables that a record's check judged: its length (`lemma_length_read`), its start and the
//! next one's (`lemma_start_read`), and how many of its oldest pages were released
//! (`lemma_first_read`). `paged_store` turns them into the list of positions that the fact speaks
//! of.
//!
//! The lemmas take from the session that the parameter which bounds the batched requests is their
//! number in the batch, and that the tables named by the facts are the checked ones
//! (`cells_say`).
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::record_cells::CellTables;
use coral_runtime_table_checks::staged_facts::record_cells::BatchPages;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::frame_names::first_token_index,
    coral_runtime_table_checks::staged_facts::exit_lens::{
        first_page_table_matches, first_of_cells,
    },
    coral_runtime_table_checks::staged_facts::page_words::{lemma_buffer_word, table_word},
    coral_runtime_table_checks::staged_facts::record_states::starts_say,
    coral_runtime_table_checks::staged_facts::record_cells::{
        cells_at, cells_say, lens_say, words_say, lemma_cells_at, lens_judged, request_fits,
        tokens_before,
    },
    coral_plan_ir::ids::BufferIx,
    coral_plan_dataflow::entry_page::{first_page, released_count_word, ReleasedPageCounts},
    coral_plan_dataflow::kept_covers::{length_word, RowGuard},
    coral_plan_dataflow::kept_reads::{start_word, ReadGuard},
    coral_plan_units::paged_read::TableAt,
    coral_spec::execution::memory::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// What a record's check judged: its batch, the pages of each batched request, and where its tables
/// are.
pub ghost struct JudgedTables {
    /// The pages of each batched request.
    pub pages: BatchPages<'static>,
    /// The batch.
    pub batch: Batch,
    /// The tables.
    pub cells: CellTables,
}

/// Memory `m` holds the record's tables under `args`, and parameter `reqs` is the number of batched
/// requests.
#[verifier::opaque]
pub open spec fn judged(m: Mem, args: Args, j: JudgedTables, reqs: u64) -> bool {
    &&& cells_say(cells_at(m, args, j.cells), j.pages, j.batch, j.cells)
    &&& args.ints.contains_key(ParamId(reqs as nat)) && args.ints[ParamId(reqs as nat)]
        == j.batch.requests@.len()
}

/// A word whose index is a table's start plus coordinate `row` is that word of the table.
proof fn lemma_row_word(m: Mem, args: Args, pt: Point, w: Word, row: u64, at: int)
    requires
        row < pt.len(),
        w.index == (Linear {
            constant: at,
            terms: seq![(1int, Var::Dim(DimId(row as nat)))],
            stride_terms: seq![],
        }),
    ensures
        eval_linear(args, pt, w.index) == Some(at + pt[row as int]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(w.index.terms[0] == (1int, Var::Dim(DimId(row as nat))));
}

/// The judged words about batched request `s`: its length, its start and the next one's start.
proof fn lemma_judged_words(m: Mem, args: Args, j: JudgedTables, reqs: u64, s: int)
    requires
        judged(m, args, j, reqs),
        0 <= s < j.batch.requests@.len(),
    ensures
        table_word(m, args, j.cells.lens, j.cells.kind, s) == Some(
            j.batch.requests@[s].old + j.batch.requests@[s].count,
        ),
        table_word(m, args, j.cells.starts, j.cells.kind, s) == Some(tokens_before(j.batch, s)),
        table_word(m, args, j.cells.starts, j.cells.kind, s + 1) == Some(
            tokens_before(j.batch, s + 1),
        ),
{
    reveal(judged);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(starts_say);
    j.batch.lemma_batch();
    lemma_cells_at(m, args, j.cells);
}

/// The length word at a point is the batched request's length after the record.
pub(super) proof fn lemma_length_read(m: Mem, args: Args, pt: Point, g: RowGuard, j: JudgedTables)
    requires
        judged(m, args, j, g.reqs),
        lens_judged(g, j.cells),
        g.row < pt.len(),
        0 <= pt[g.row as int] < j.batch.requests@.len(),
    ensures
        word_value(m, args, pt, length_word(g)) == Some(
            j.batch.requests@[pt[g.row as int]].old + j.batch.requests@[pt[g.row as int]].count,
        ),
{
    let s = pt[g.row as int];
    lemma_judged_words(m, args, j, g.reqs, s);
    let t = j.cells;
    lemma_row_word(m, args, pt, length_word(g), g.row, g.at as int);
    lemma_buffer_word(m, args, pt, length_word(g).index, BufferIx(g.buffer), t.kind, g.at + s);
    assert(table_word(m, args, t.lens, t.kind, s) == Some(
        j.batch.requests@[s].old + j.batch.requests@[s].count,
    ));
}

/// A word whose index is a table's start plus coordinate `row` has the value of that word of the
/// table.
proof fn lemma_table_read(
    m: Mem,
    args: Args,
    pt: Point,
    w: Word,
    row: u64,
    t: (TableAt, WordKindData),
    i: int,
)
    requires
        row < pt.len(),
        w == (Word {
            buffer: BufferId(t.0.buf as nat),
            index: Linear {
                constant: t.0.at + i - pt[row as int],
                terms: seq![(1int, Var::Dim(DimId(row as nat)))],
                stride_terms: seq![],
            },
            kind: t.1.den(),
        }),
    ensures
        word_value(m, args, pt, w) == table_word(m, args, t.0, t.1, i),
{
    lemma_row_word(m, args, pt, w, row, t.0.at + i - pt[row as int]);
    lemma_buffer_word(m, args, pt, w.index, BufferIx(t.0.buf), t.1, t.0.at + i);
}

/// The start words at a point: the start of its batched request, and the next one's.
pub(super) proof fn lemma_start_read(m: Mem, args: Args, pt: Point, g: ReadGuard, j: JudgedTables)
    requires
        judged(m, args, j, g.len.reqs),
        lens_judged(g.len, j.cells),
        j.cells.starts == (TableAt { buf: g.starts, at: g.starts_at }),
        g.len.row < pt.len(),
        0 <= pt[g.len.row as int] < j.batch.requests@.len(),
    ensures
        word_value(m, args, pt, start_word(g, 0)) == Some(
            tokens_before(j.batch, pt[g.len.row as int]),
        ),
        word_value(m, args, pt, start_word(g, 1)) == Some(
            tokens_before(j.batch, pt[g.len.row as int] + 1),
        ),
{
    let s = pt[g.len.row as int];
    let t = (j.cells.starts, j.cells.kind);
    lemma_judged_words(m, args, j, g.len.reqs, s);
    lemma_table_read(m, args, pt, start_word(g, 0), g.len.row, t, s);
    lemma_table_read(m, args, pt, start_word(g, 1), g.len.row, t, s + 1);
}

/// The word that a fact reads for the released pages is the first page that the batched request
/// lists. Without a table every page is kept.
pub(super) proof fn lemma_first_read(
    m: Mem,
    args: Args,
    f: Option<ReleasedPageCounts>,
    j: JudgedTables,
    reqs: u64,
    s: int,
)
    requires
        judged(m, args, j, reqs),
        first_page_table_matches(f, first_of_cells(j.cells), j.cells.kind),
        0 <= s < j.batch.requests@.len(),
    ensures
        first_page(m, args, f, s) == Some(j.pages.first_of(s)),
{
    reveal(judged);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    lemma_cells_at(m, args, j.cells);
    if let (Some(w), Some(x)) = (f, j.cells.window) {
        lemma_table_read(
            m,
            args,
            seq![s],
            released_count_word(w, 0),
            0,
            (x.first, j.cells.kind),
            s,
        );
    }
}

/// **A batched request in the judged tables**: the released pages hold only older steps, the listed
/// pages hold the rest, and if pages are released, the request is no longer than the plan's facts
/// cover.
pub(super) proof fn lemma_row_fits(m: Mem, args: Args, j: JudgedTables, reqs: u64, s: int)
    requires
        judged(m, args, j, reqs),
        0 <= s < j.batch.requests@.len(),
    ensures
        j.cells.cells > 0 && 0 <= j.pages.first_of(s),
        j.batch.requests@[s].old + j.batch.requests@[s].count <= j.cells.cells * (j.pages.first_of(
            s,
        ) + j.pages.units@[s].len()),
        j.cells.window matches Some(x) ==> j.batch.requests@[s].old + j.batch.requests@[s].count
            <= x.most,
{
    reveal(judged);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    assert(request_fits(j.pages, s, j.batch.requests@[s], j.cells));
    reveal(request_fits);
}

/// The batch tokens that a batched request adds are between its start and the next one's.
pub(super) proof fn lemma_rows_added(b: Batch, s: int)
    requires
        0 <= s < b.requests@.len(),
    ensures
        tokens_before(b, s + 1) - tokens_before(b, s) == b.requests@[s].count,
{
    b.lemma_batch();
    assert(b.den()[s].count == b.requests@[s].count);
    reveal_with_fuel(first_token_index, 2);
}

} // verus!

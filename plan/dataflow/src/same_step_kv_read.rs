//! Rule::ReachingDefs, value half: a read of the paged KV cache that finds rows written in the same
//! step.
//!
//! The formulas of this file use the notation below. A batch token is one token that the step
//! computes, numbered over the whole step.
//!
//! | Written | Means |
//! |---|---|
//! | `t`, `s`, `p`, `r`, `e` | a batch token, a live request, an entry of the request's row of the block table, a row in a page, an element of a row |
//! | `N`, `S` | the live batch tokens, the live requests |
//! | `query_start[s]` | the first batch token of request `s`; its tokens end before `query_start[s+1]` |
//! | `length[s]` | the positions of request `s` after the step |
//! | `token_slot[t]` | the position in the pool where the step writes batch token `t` |
//! | `block_table[s, p]` | the page of the pool at entry `p` of request `s` |
//! | `released_pages[s]` | how many of the oldest pages of request `s` its store has given back |
//! | `readable_rows[t]` | how many stored rows batch token `t` reads |
//! | `k` | the positions for which the cache stores one row (`positions_per_stored_row`) |
//!
//! A paged read of request `s` at position `j` has two halves. The request had `old_length(s) =
//! length[s] - query_start[s+1] + query_start[s]` positions before the step. Positions below that
//! come from the pool's entry fact (`values_pieces`). This file is the other half: for
//! `j >= old_length(s)`, position `j` is batch token `t' = j - length[s] + query_start[s+1]`, which
//! the KV write stored under the key `(-2, t')` in row `r` of page `block_table[s, p]`, for
//! `j = rows_per_page * p + r`. Three things show that the read finds it there:
//! - the token: `t'` lies in `[query_start[s], t]`, so the write has it (`query_start[s] >= 0`,
//!   `t < N`);
//! - the page and the row: the two halves of the slot fact give
//!   `token_slot[t'] = rows_per_page * block_table[s, p] + r`, and the block table facts put
//!   `block_table[s, p]` among the pages, so `(t', 0, e, block_table[s, p], r)` is a point of the
//!   write, and its cell is the read's cell;
//! - the name: the record's link (`reach_values::NameLink`) says that `(-2, t')` and `(s, j)` name
//!   one item.
//!
//! Where a store gives old pages back, entry `p` of request `s` is its page
//! `p + released_pages[s]`, in the read, the exit and the slot fact alike (`entry_page`). A store
//! that keeps every page has no such table.
//!
//! A cache may store one row for `k` positions. Row `i` of a request is then the value of the last
//! of its positions, `closing_place(i) = k * i + k-1`. The names, the slots and the guards that
//! compare positions count in positions, `k * rows_per_page` a page; the cells count in rows. A
//! batch token writes a row only where its slot is the last position of a row
//! (`coral_plan_units::packed_out`). With `k = 1` a row and its position are one number.
//!
//! The numbers of the page layout are read off the read's bounds and compared in every form. The
//! forms are the served ones (`kv_write.rs` and `attention.rs` of the MI210 kernel contracts), with
//! their buffers, words and page layout as parameters (`SameStepKvReadSpec`).
//! `same_step_kv_read_proof::lemma_same_step_kv_read` is the statement at one memory.
#[cfg(verus_keep_ghost)]
pub use coral_plan_analysis::moved_tokens::{linear_sum, parameter_plus};
use crate::entry_page::*;
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::values_kv::page_dim;
#[cfg(verus_keep_ghost)]
use crate::values_in_window::window_start_fact;
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_out::{packed_guards, packed_pin};
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The served forms
/// A read of one layer's keys, or of its values, that finds rows written in the same step: the
/// buffers, words and page layout of the read and of the write.
pub struct SameStepKvReadSpec {
    /// The buffer of the layer's page pool, which the write writes and the read reads.
    pub pool: BufferId,
    /// Where the keys or the values start in the buffer, in bytes.
    pub base_byte_offset: int,
    /// The bytes from one page to the next.
    pub page_bytes: int,
    /// The bytes from one row of a page to the next.
    pub cached_position_bytes: int,
    /// The elements of one row.
    pub elements_per_row: int,
    /// The type of one cell.
    pub cell_type: DType,
    /// The codec of the cells.
    pub codec: CodecId,
    /// The value's node (the write's `k` or `v`, which attention reads).
    pub node: GraphNodeId,
    /// The pool position of each batch token: `token_slot[t]` is i64 word `token_slot_table.1 + t`
    /// of buffer `token_slot_table.0`.
    pub token_slot_table: (BufferId, int),
    /// The pages of each request: `block_table[x]` is i32 word `block_table.1 + x` of buffer
    /// `block_table.0`. Entry `p` of request `s` is `x = pages_per_request * s + p`.
    pub block_table: (BufferId, int),
    /// The length of each request, in positions: `length[s]` is i32 word
    /// `request_length_table.1 + s` of buffer `request_length_table.0`.
    pub request_length_table: (BufferId, int),
    /// The first batch token of each request: `query_start[s]` is i32 word
    /// `query_start_offsets.1 + s` of buffer `query_start_offsets.0`.
    pub query_start_offsets: (BufferId, int),
    /// The parameter that holds the number `N` of live batch tokens.
    pub live_token_count_param: ParamId,
    /// The parameter that holds the number `S` of live requests.
    pub live_request_count_param: ParamId,
    /// The parameter that holds the number of pages in the pool.
    pub page_count_param: ParamId,
    /// The entries of the block table that its facts cover: a term in the parameters.
    pub block_table_entry_bound: Linear,
    /// The requests that the fact on the query starts covers: the most that the plan was captured
    /// for.
    pub request_capacity: int,
    /// The stored rows of one page.
    pub rows_per_page: int,
    /// The entries of one request in the block table: the most pages it lists.
    pub pages_per_request: int,
    /// The bound of the row that the read names, in stored rows.
    pub max_rows_per_request: int,
    /// How many pages of each request the store has given back, one word a request; `None` where
    /// every page stays.
    pub released_page_counts: Option<ReleasedPageCounts>,
    /// The positions for which the cache stores one row: row `i` is the value of position
    /// `k * i + k-1`.
    pub positions_per_stored_row: int,
    /// How many stored rows each batch token reads, one word a token; `None`: those whose position
    /// is not past its own.
    pub readable_row_counts: Option<ReleasedPageCounts>,
}

// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn coordinate_var(i: nat) -> Var {
    Var::Dim(DimId(i))
}

// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn affine_sum(l: Linear, ws: Seq<(int, Word)>) -> Affine {
    Affine { linear: l, words: ws }
}

/// The word `b.1 + k + pt[i]` of `b.0`.
// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn word_at_coordinate(b: (BufferId, int), k: int, i: nat, kind: WordKind) -> Word {
    Word { buffer: b.0, index: linear_sum(b.1 + k, seq![(1, coordinate_var(i))]), kind }
}

/// `query_start[pt[i] + k]`.
// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn query_start_word(kv: SameStepKvReadSpec, k: int, i: nat) -> Word {
    word_at_coordinate(kv.query_start_offsets, k, i, WordKind::I32)
}

/// `length[pt[i]]`.
// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn request_length_word(kv: SameStepKvReadSpec, i: nat) -> Word {
    word_at_coordinate(kv.request_length_table, 0, i, WordKind::I32)
}

/// `token_slot[pt[0]]`.
// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn token_slot_word(kv: SameStepKvReadSpec) -> Word {
    word_at_coordinate(kv.token_slot_table, 0, 0, WordKind::I64)
}

/// `block_table[pages_per_request * pt[i] + pt[j]]`.
// verus-lint: allow(no-new-open-spec): a term constructor of the served forms; the matcher builds the same term
pub open spec fn block_table_word(kv: SameStepKvReadSpec, i: nat, j: nat) -> Word {
    Word {
        buffer: kv.block_table.0,
        index: linear_sum(
            kv.block_table.1,
            seq![(kv.pages_per_request, coordinate_var(i)), (1, coordinate_var(j))],
        ),
        kind: WordKind::I32,
    }
}

// ---------------------------------------------------------------- The read
/// `t - query_start[s]` (the batch token is one of request `s`, coordinate 3).
#[verifier::opaque]
pub open spec fn read_guard_query_start(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(linear_sum(0, seq![(1, coordinate_var(0))]), seq![(-1, query_start_word(kv, 0, 3))])
}

/// `query_start[s+1] - 1 - t`.
#[verifier::opaque]
pub open spec fn read_guard_query_end(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(linear_sum(-1, seq![(-1, coordinate_var(0))]), seq![(1, query_start_word(kv, 1, 3))])
}

/// `length[s] - query_start[s+1] + t - closing_place(j)` (the position of row `j` is not past the
/// token's), or `readable_rows[t] - 1 - j` where the read has a count of readable rows.
#[verifier::opaque]
pub open spec fn read_guard_causal(kv: SameStepKvReadSpec) -> Affine {
    match kv.readable_row_counts {
        None => affine_sum(
            linear_sum(
                1 - kv.positions_per_stored_row,
                seq![(1, coordinate_var(0)), (-kv.positions_per_stored_row, coordinate_var(1))],
            ),
            seq![(1, request_length_word(kv, 3)), (-1, query_start_word(kv, 1, 3))],
        ),
        Some(w) => affine_sum(
            linear_sum(-1, seq![(-1, coordinate_var(1))]),
            left_words(Some(w), 1, 0),
        ),
    }
}

/// `j - rows_per_page * (p + released_pages[s]) - r`.
#[verifier::opaque]
pub open spec fn read_guard_row_lower(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            0,
            seq![
                (1, coordinate_var(1)),
                (-kv.rows_per_page, coordinate_var(4)),
                (-1, coordinate_var(5)),
            ],
        ),
        left_words(kv.released_page_counts, -kv.rows_per_page, 3),
    )
}

/// `rows_per_page * (p + released_pages[s]) + r - j`.
#[verifier::opaque]
pub open spec fn read_guard_row_upper(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            0,
            seq![
                (-1, coordinate_var(1)),
                (kv.rows_per_page, coordinate_var(4)),
                (1, coordinate_var(5)),
            ],
        ),
        left_words(kv.released_page_counts, kv.rows_per_page, 3),
    )
}

/// The read's guard on the rows of this step, `closing_place(j) - old_length(s) >= 0` (the
/// complement of the split `old_length(s) - 1 - closing_place(j) >= 0`).
#[verifier::opaque]
pub open spec fn read_guard_same_step(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            kv.positions_per_stored_row - 1,
            seq![(kv.positions_per_stored_row, coordinate_var(1))],
        ),
        seq![
            (-1, request_length_word(kv, 3)),
            (1, query_start_word(kv, 1, 3)),
            (-1, query_start_word(kv, 0, 3)),
        ],
    )
}

/// The read's cell offset, `base_byte_offset + cached_position_bytes * r + cell_width * e +
/// page_bytes * block_table[pages_per_request * s + p]`.
#[verifier::opaque]
pub open spec fn read_cell_offset(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            kv.base_byte_offset,
            seq![
                (kv.cached_position_bytes, coordinate_var(5)),
                (kv.cell_type.width as int, coordinate_var(2)),
            ],
        ),
        seq![(kv.page_bytes, block_table_word(kv, 3, 4))],
    )
}

/// Attention's K or V port, sliced to the rows of this step: rank 6 `(t, j, e, s, p, r)`, bounds
/// `[N, max_rows_per_request, elements_per_row, S, pages_per_request, rows_per_page]`; guards
/// `read_guard_query_start` to `read_guard_row_upper`, then `read_guard_same_step`; cell
/// `read_cell_offset`.
#[verifier::opaque]
pub open spec fn same_step_read_view(kv: SameStepKvReadSpec) -> View {
    View {
        rank: 6,
        bounds: seq![
            parameter_plus(kv.live_token_count_param, 0),
            linear_sum(kv.max_rows_per_request, seq![]),
            linear_sum(kv.elements_per_row, seq![]),
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
            linear_sum(kv.rows_per_page, seq![]),
        ],
        guards: seq![
            read_guard_query_start(kv),
            read_guard_query_end(kv),
            read_guard_causal(kv),
            read_guard_row_lower(kv),
            read_guard_row_upper(kv),
            read_guard_same_step(kv),
        ],
        cells: seq![Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type }],
        write_units: seq![],
        codec: kv.codec,
        lane: linear_sum(0, seq![]),
    }
}

/// The read's key `(s, closing_place(j))`, element `e`, with any pin (a point's pin is its own
/// coordinate).
#[verifier::opaque]
pub open spec fn is_read_target(kv: SameStepKvReadSpec, t: TargetName) -> bool {
    &&& t.node == kv.node
    &&& t.group == affine_sum(linear_sum(0, seq![(1, coordinate_var(3))]), seq![])
    &&& t.index == affine_sum(
        linear_sum(
            kv.positions_per_stored_row - 1,
            seq![(kv.positions_per_stored_row, coordinate_var(1))],
        ),
        seq![],
    )
    &&& t.element == affine_sum(linear_sum(0, seq![(1, coordinate_var(2))]), seq![])
}

// ---------------------------------------------------------------- The write
/// The positions of one page, which the slots count in.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn positions_per_page(kv: SameStepKvReadSpec) -> int {
    kv.positions_per_stored_row * kv.rows_per_page
}

/// One more than the stored rows of the pool: how many values the pin of a packed write can have.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn pool_row_bound(kv: SameStepKvReadSpec) -> Linear {
    linear_sum(1, seq![(kv.rows_per_page, Var::Param(kv.page_count_param))])
}

/// `token_slot[t]` (the batch token is live).
#[verifier::opaque]
pub open spec fn write_guard_slot_live(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(linear_sum(0, seq![]), seq![(1, token_slot_word(kv))])
}

/// `rows_per_page * q + r - token_slot[t]`.
#[verifier::opaque]
pub open spec fn write_guard_slot_upper(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(0, seq![(kv.rows_per_page, coordinate_var(3)), (1, coordinate_var(4))]),
        seq![(-1, token_slot_word(kv))],
    )
}

/// `token_slot[t] - rows_per_page * q - r`.
#[verifier::opaque]
pub open spec fn write_guard_slot_lower(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(0, seq![(-kv.rows_per_page, coordinate_var(3)), (-1, coordinate_var(4))]),
        seq![(1, token_slot_word(kv))],
    )
}

/// The write's cell offset, `base_byte_offset + page_bytes * q + cached_position_bytes * r +
/// cell_width * e`.
#[verifier::opaque]
pub open spec fn write_cell_offset(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            kv.base_byte_offset,
            seq![
                (kv.page_bytes, coordinate_var(page_dim(kv.positions_per_stored_row))),
                (
                    kv.cached_position_bytes,
                    coordinate_var(page_dim(kv.positions_per_stored_row) + 1),
                ),
                (kv.cell_type.width as int, coordinate_var(2)),
            ],
        ),
        seq![],
    )
}

/// The KV write's output: rank 5 `(t, member, e, q, r)`, bounds
/// `[N, 1, elements_per_row, pages, rows_per_page]`; guards `write_guard_slot_live` to
/// `write_guard_slot_lower`; cell `write_cell_offset`. Where a row stands for `k > 1` positions it
/// has the slot's quotient in front of the page, and the six guards of a packed write.
#[verifier::opaque]
pub open spec fn kv_write_view(kv: SameStepKvReadSpec) -> View {
    let cell = Cell { buffer: kv.pool, offset: write_cell_offset(kv), dtype: kv.cell_type };
    if kv.positions_per_stored_row == 1 {
        View {
            rank: 5,
            bounds: seq![
                parameter_plus(kv.live_token_count_param, 0),
                linear_sum(1, seq![]),
                linear_sum(kv.elements_per_row, seq![]),
                parameter_plus(kv.page_count_param, 0),
                linear_sum(kv.rows_per_page, seq![]),
            ],
            guards: seq![
                write_guard_slot_live(kv),
                write_guard_slot_upper(kv),
                write_guard_slot_lower(kv),
            ],
            cells: seq![cell],
            write_units: seq![cell],
            codec: kv.codec,
            lane: linear_sum(0, seq![]),
        }
    } else {
        View {
            rank: 6,
            bounds: seq![
                parameter_plus(kv.live_token_count_param, 0),
                linear_sum(1, seq![]),
                linear_sum(kv.elements_per_row, seq![]),
                pool_row_bound(kv),
                parameter_plus(kv.page_count_param, 0),
                linear_sum(kv.rows_per_page, seq![]),
            ],
            guards: packed_guards(
                token_slot_word(kv),
                kv.positions_per_stored_row,
                kv.rows_per_page,
            ),
            cells: seq![cell],
            write_units: seq![cell],
            codec: kv.codec,
            lane: linear_sum(0, seq![]),
        }
    }
}

/// The pin of the write's name: none where every position has a row, else the slot's quotient.
// verus-lint: allow(no-new-open-spec): one choice, which the matcher establishes
pub open spec fn write_pin(kv: SameStepKvReadSpec) -> PinRef {
    if kv.positions_per_stored_row == 1 {
        no_pin()
    } else {
        pinned(packed_pin(token_slot_word(kv), kv.positions_per_stored_row, pool_row_bound(kv)))
    }
}

/// The write's key `(-2, t)`, element `e`; the name of a packed write has the write's pin.
// verus-lint: allow(no-new-open-spec): a field test of the served forms, which the matcher establishes
pub open spec fn kv_write_target(kv: SameStepKvReadSpec) -> TargetName {
    TargetName {
        node: kv.node,
        group: affine_sum(linear_sum(-2, seq![]), seq![]),
        index: affine_sum(linear_sum(0, seq![(1, coordinate_var(0))]), seq![]),
        element: affine_sum(linear_sum(0, seq![(1, coordinate_var(2))]), seq![]),
        pin: write_pin(kv),
    }
}

// ---------------------------------------------------------------- The facts
/// `t - query_start[s]` over `(t, s, p, r)`.
#[verifier::opaque]
pub open spec fn slot_fact_guard_query_start(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(linear_sum(0, seq![(1, coordinate_var(0))]), seq![(-1, query_start_word(kv, 0, 1))])
}

/// `query_start[s+1] - 1 - t`.
#[verifier::opaque]
pub open spec fn slot_fact_guard_query_end(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(linear_sum(-1, seq![(-1, coordinate_var(0))]), seq![(1, query_start_word(kv, 1, 1))])
}

/// `positions_per_page * (released_pages[s] + p) + r - (length[s] - query_start[s+1] + t)`, with
/// the released pages in front, as the contracts write them.
#[verifier::opaque]
pub open spec fn slot_fact_guard_position_upper(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            0,
            seq![
                (positions_per_page(kv), coordinate_var(2)),
                (1, coordinate_var(3)),
                (-1, coordinate_var(0)),
            ],
        ),
        left_words(kv.released_page_counts, positions_per_page(kv), 1) + seq![
            (-1int, request_length_word(kv, 1)),
            (1int, query_start_word(kv, 1, 1)),
        ],
    )
}

/// `(length[s] - query_start[s+1] + t) - positions_per_page * (p + released_pages[s]) - r`.
#[verifier::opaque]
pub open spec fn slot_fact_guard_position_lower(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            0,
            seq![
                (1, coordinate_var(0)),
                (-positions_per_page(kv), coordinate_var(2)),
                (-1, coordinate_var(3)),
            ],
        ),
        seq![(1int, request_length_word(kv, 1)), (-1int, query_start_word(kv, 1, 1))] + left_words(
            kv.released_page_counts,
            -positions_per_page(kv),
            1,
        ),
    )
}

/// The slot fact's conclusion, half `h`:
/// `token_slot[t] - positions_per_page * block_table[s, p] - r` (0) or its reverse (1).
#[verifier::opaque]
pub open spec fn slot_fact_conclusion(kv: SameStepKvReadSpec, h: int) -> Affine {
    if h == 0 {
        affine_sum(
            linear_sum(0, seq![(-1, coordinate_var(3))]),
            seq![(1, token_slot_word(kv)), (-positions_per_page(kv), block_table_word(kv, 1, 2))],
        )
    } else {
        affine_sum(
            linear_sum(0, seq![(1, coordinate_var(3))]),
            seq![(positions_per_page(kv), block_table_word(kv, 1, 2)), (-1, token_slot_word(kv))],
        )
    }
}

/// The slot fact, half `h`, rank 4 over `[N, S, pages_per_request, positions_per_page]`: token `t`
/// of request `s` at position `positions_per_page * (p + released_pages[s]) + r` has position `r`
/// of page `block_table[s, p]`.
#[verifier::opaque]
pub open spec fn slot_fact(kv: SameStepKvReadSpec, h: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 4,
        bounds: seq![
            parameter_plus(kv.live_token_count_param, 0),
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
            linear_sum(positions_per_page(kv), seq![]),
        ],
        guards: seq![
            slot_fact_guard_query_start(kv),
            slot_fact_guard_query_end(kv),
            slot_fact_guard_position_upper(kv),
            slot_fact_guard_position_lower(kv),
        ],
        conclusion: slot_fact_conclusion(kv, h),
    }
}

/// The table facts' conclusion: `block_table[x]` (0) or `pages - 1 - block_table[x]` (1).
#[verifier::opaque]
pub open spec fn block_table_fact_conclusion(kv: SameStepKvReadSpec, h: int) -> Affine {
    if h == 0 {
        affine_sum(
            linear_sum(0, seq![]),
            seq![(1, word_at_coordinate(kv.block_table, 0, 0, WordKind::I32))],
        )
    } else {
        affine_sum(
            parameter_plus(kv.page_count_param, -1),
            seq![(-1, word_at_coordinate(kv.block_table, 0, 0, WordKind::I32))],
        )
    }
}

/// The table facts, for `x` below `block_table_entry_bound`.
#[verifier::opaque]
pub open spec fn block_table_fact(kv: SameStepKvReadSpec, h: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![kv.block_table_entry_bound],
        guards: seq![],
        conclusion: block_table_fact_conclusion(kv, h),
    }
}

/// The start fact `query_start[s] >= 0` for `s < request_capacity`.
#[verifier::opaque]
pub open spec fn query_start_fact(kv: SameStepKvReadSpec) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![linear_sum(kv.request_capacity, seq![])],
        guards: seq![],
        conclusion: affine_sum(linear_sum(0, seq![]), seq![(1, query_start_word(kv, 0, 0))]),
    }
}

/// `length[s] - query_start[s+1] + t + 1 - k * readable_rows[t]` over `(t, s)`.
#[verifier::opaque]
pub open spec fn readable_rows_conclusion(kv: SameStepKvReadSpec, w: ReleasedPageCounts) -> Affine {
    affine_sum(
        linear_sum(1, seq![(1, coordinate_var(0))]),
        seq![(1int, request_length_word(kv, 1)), (-1int, query_start_word(kv, 1, 1))] + left_words(
            Some(w),
            -kv.positions_per_stored_row,
            0,
        ),
    )
}

/// The fact on the count of readable rows: the positions of the first `readable_rows[t]` stored
/// rows are not past the position of batch token `t`.
#[verifier::opaque]
pub open spec fn readable_rows_fact(kv: SameStepKvReadSpec, w: ReleasedPageCounts) -> MemAssert {
    MemAssert::AllHold {
        rank: 2,
        bounds: seq![
            parameter_plus(kv.live_token_count_param, 0),
            parameter_plus(kv.live_request_count_param, 0),
        ],
        guards: seq![slot_fact_guard_query_start(kv), slot_fact_guard_query_end(kv)],
        conclusion: readable_rows_conclusion(kv, w),
    }
}

/// The two facts on the count of readable rows, where the read has one: it is 0 or more, and
/// `readable_rows_fact`.
// verus-lint: allow(no-new-open-spec): two opaque facts, for the word that a case may have
pub open spec fn readable_rows_facts_hold(m: Mem, args: Args, kv: SameStepKvReadSpec) -> bool {
    kv.readable_row_counts matches Some(w) ==> int_fact_holds(m, args, window_start_fact(kv, w))
        && int_fact_holds(m, args, readable_rows_fact(kv, w))
}

/// The link's second index, `length[s] - query_start[s+1] + t` over `(t, s)`.
#[verifier::opaque]
pub open spec fn batch_token_position(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(0, seq![(1, coordinate_var(0))]),
        seq![(1, request_length_word(kv, 1)), (-1, query_start_word(kv, 1, 1))],
    )
}

/// The record's link: token `t` of request `s` (coordinates `(t, s)` over `[N, S]`) is keyed
/// `(-2, t)` and `(s, length[s] - query_start[s+1] + t)` alike.
#[verifier::opaque]
pub open spec fn token_position_link(kv: SameStepKvReadSpec) -> NameLink {
    NameLink {
        bounds: seq![
            parameter_plus(kv.live_token_count_param, 0),
            parameter_plus(kv.live_request_count_param, 0),
        ],
        guards: seq![slot_fact_guard_query_start(kv), slot_fact_guard_query_end(kv)],
        from: (
            affine_sum(linear_sum(-2, seq![]), seq![]),
            affine_sum(linear_sum(0, seq![(1, coordinate_var(0))]), seq![]),
        ),
        to: (
            affine_sum(linear_sum(0, seq![(1, coordinate_var(1))]), seq![]),
            batch_token_position(kv),
        ),
    }
}

/// Page `p` of request `s` is an entry of the table: `pages_per_request * s + p` is below the table
/// facts' bound.
#[verifier::opaque]
pub open spec fn is_block_table_entry(kv: SameStepKvReadSpec, args: Args, s: int, p: int) -> bool {
    in_box(args, seq![kv.pages_per_request * s + p], 1, seq![kv.block_table_entry_bound])
}

/// The table has room for the live requests' pages: every page of each is one of its entries. Its
/// own atom, so the product reaches only the proof that reads the table
/// (`lemma_block_table_facts`).
#[verifier::opaque]
pub open spec fn block_table_has_room(kv: SameStepKvReadSpec, args: Args) -> bool {
    forall|s: int, p: int|
        0 <= s < args.ints[kv.live_request_count_param] && 0 <= p < kv.pages_per_request
            ==> #[trigger] is_block_table_entry(kv, args, s, p)
}

/// The parameters have values, and the facts on the block table and the query starts cover the live
/// requests.
#[verifier::opaque]
pub open spec fn same_step_args_ok(kv: SameStepKvReadSpec, args: Args) -> bool {
    &&& args.ints.contains_key(kv.live_token_count_param)
    &&& args.ints.contains_key(kv.live_request_count_param)
    &&& args.ints.contains_key(kv.page_count_param)
    &&& 0 < kv.rows_per_page && 0 < kv.pages_per_request && 0 < kv.positions_per_stored_row
    &&& block_table_has_room(kv, args)
    &&& args.ints[kv.live_request_count_param] <= kv.request_capacity
}

} // verus!

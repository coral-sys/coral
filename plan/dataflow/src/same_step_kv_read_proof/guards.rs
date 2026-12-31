//! What the guards and facts of the read and of the write say at one point, each as a sentence
//! about their words: the row, the slot, the count.
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_page_terms};
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
#[cfg(verus_keep_ghost)]
use super::{
    block_table_value, lemma_block_table_word, lemma_one_coordinate_one_word,
    lemma_word_at_coordinate, query_start_value, readable_rows_value, released_pages_value,
    request_length_value, token_slot_value,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_distributive_add, lemma_mul_unary_negation};
use coral_spec::execution::memory::*;
use crate::entry_page::*;
use crate::kv_terms::*;
use crate::released_pages_terms::*;
use crate::same_step_kv_read::*;
use vstd::prelude::*;

verus! {

/// The read's guards at `pt`, in the step's words (`s = pt[3]`).
pub(crate) proof fn lemma_read_query_guards(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, read_guard_query_start(kv)) == match query_start_value(
            m,
            args,
            kv,
            pt[3],
        ) {
            Some(y) => Some(pt[0] - y),
            None => None::<int>,
        },
        eval_affine(m, args, pt, read_guard_query_end(kv)) == match query_start_value(
            m,
            args,
            kv,
            pt[3] + 1,
        ) {
            Some(y) => Some(-1 - pt[0] + y),
            None => None::<int>,
        },
{
    reveal(read_guard_query_start);
    reveal(read_guard_query_end);
    lemma_word_at_coordinate(m, args, pt, kv.query_start_offsets, 0, 3, WordKind::I32);
    lemma_word_at_coordinate(m, args, pt, kv.query_start_offsets, 1, 3, WordKind::I32);
    lemma_one_coordinate_one_word((m, args, pt), 0, 1, 0, -1, query_start_word(kv, 0, 3));
    lemma_one_coordinate_one_word((m, args, pt), -1, -1, 0, 1, query_start_word(kv, 1, 3));
}

/// The read's guard on the position of a stored row, where the read has no count of readable rows.
pub(super) proof fn lemma_read_position_guard(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
        kv.readable_row_counts is None,
    ensures
        eval_affine(m, args, pt, read_guard_causal(kv)) == match (
            request_length_value(m, args, kv, pt[3]),
            query_start_value(m, args, kv, pt[3] + 1),
        ) {
            (Some(y1), Some(y2)) => Some(
                pt[0] - closing_place(kv.positions_per_stored_row, pt[1]) + y1 - y2,
            ),
            _ => None::<int>,
        },
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    let k = kv.positions_per_stored_row;
    let l = linear_sum(1 - k, seq![(1, coordinate_var(0)), (-k, coordinate_var(1))]);
    let ws = (request_length_word(kv, 3), query_start_word(kv, 1, 3));
    assert(read_guard_causal(kv) == affine_sum(l, seq![(1, ws.0), (-1, ws.1)])) by {
        reveal(read_guard_causal);
    }
    lemma_word_at_coordinate(m, args, pt, kv.request_length_table, 0, 3, WordKind::I32);
    lemma_word_at_coordinate(m, args, pt, kv.query_start_offsets, 1, 3, WordKind::I32);
    lemma_linear_two_coordinates(args, pt, 1 - k, 1, 0, -k, 1);
    lemma_affine_two_words((m, args, pt), l, 1, -1, ws);
    lemma_mul_unary_negation(k, pt[1]);
}

/// The read's guard on a stored row, where the read has a count of readable rows.
pub(super) proof fn lemma_read_count_guard(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    w: ReleasedPageCounts,
    pt: Point,
)
    requires
        pt.len() == 6,
        kv.readable_row_counts == Some(w),
    ensures
        eval_affine(m, args, pt, read_guard_causal(kv)) == match readable_rows_value(
            m,
            args,
            kv,
            pt[0],
        ) {
            Some(y) => Some(y - 1 - pt[1]),
            None => None::<int>,
        },
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    let l = linear_sum(-1, seq![(-1, coordinate_var(1))]);
    let ws = left_words(Some(w), 1, 0);
    assert(read_guard_causal(kv) == affine_sum(l, ws)) by {
        reveal(read_guard_causal);
    }
    lemma_linear_one_coordinate(args, pt, -1, -1, 1);
    lemma_aff_w0(m, args, pt, l);
    lemma_left_words(m, args, pt, affine_sum(l, seq![]), Some(w), 1, 0);
    assert(Seq::<(int, Word)>::empty() + ws =~= ws);
}

pub(crate) proof fn lemma_read_causal_guard(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
    ensures
        kv.readable_row_counts is None ==> eval_affine(m, args, pt, read_guard_causal(kv))
            == match (
            request_length_value(m, args, kv, pt[3]),
            query_start_value(m, args, kv, pt[3] + 1),
        ) {
            (Some(y1), Some(y2)) => Some(
                pt[0] - closing_place(kv.positions_per_stored_row, pt[1]) + y1 - y2,
            ),
            _ => None::<int>,
        },
        kv.readable_row_counts is Some ==> eval_affine(m, args, pt, read_guard_causal(kv))
            == match readable_rows_value(m, args, kv, pt[0]) {
            Some(y) => Some(y - 1 - pt[1]),
            None => None::<int>,
        },
{
    hide(eval_affine);
    match kv.readable_row_counts {
        None => lemma_read_position_guard(m, args, kv, pt),
        Some(w) => lemma_read_count_guard(m, args, kv, w, pt),
    }
}

/// The guard that the stored row is not below the row which the point's page and row coordinates
/// give.
proof fn lemma_read_row_lower(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, read_guard_row_lower(kv)) == match released_pages_value(
            m,
            args,
            kv,
            pt[3],
        ) {
            Some(y) => Some(pt[1] - kv.rows_per_page * (pt[4] + y) - pt[5]),
            None => None::<int>,
        },
{
    reveal(read_guard_row_lower);
    lemma_linear_three_coordinates(args, pt, 0, 1, -kv.rows_per_page, -1, (1, 4, 5));
    lemma_released_pages_term(
        (m, args, pt),
        kv,
        linear_sum(
            0,
            seq![
                (1, coordinate_var(1)),
                (-kv.rows_per_page, coordinate_var(4)),
                (-1, coordinate_var(5)),
            ],
        ),
        -kv.rows_per_page,
        3,
    );
    if let Some(y) = released_pages_value(m, args, kv, pt[3]) {
        lemma_mul_is_distributive_add(kv.rows_per_page, pt[4], y);
        lemma_mul_unary_negation(kv.rows_per_page, pt[4]);
        lemma_mul_unary_negation(kv.rows_per_page, y);
    }
}

/// The guard that the stored row is not above that row.
proof fn lemma_read_row_upper(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, read_guard_row_upper(kv)) == match released_pages_value(
            m,
            args,
            kv,
            pt[3],
        ) {
            Some(y) => Some(-pt[1] + kv.rows_per_page * (pt[4] + y) + pt[5]),
            None => None::<int>,
        },
{
    reveal(read_guard_row_upper);
    lemma_linear_three_coordinates(args, pt, 0, -1, kv.rows_per_page, 1, (1, 4, 5));
    lemma_released_pages_term(
        (m, args, pt),
        kv,
        linear_sum(
            0,
            seq![
                (-1, coordinate_var(1)),
                (kv.rows_per_page, coordinate_var(4)),
                (1, coordinate_var(5)),
            ],
        ),
        kv.rows_per_page,
        3,
    );
    if let Some(y) = released_pages_value(m, args, kv, pt[3]) {
        lemma_mul_is_distributive_add(kv.rows_per_page, pt[4], y);
        lemma_mul_unary_negation(kv.rows_per_page, pt[4]);
        lemma_mul_unary_negation(kv.rows_per_page, y);
    }
}

pub(crate) proof fn lemma_read_row_guards(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, read_guard_row_lower(kv)) == match released_pages_value(
            m,
            args,
            kv,
            pt[3],
        ) {
            Some(y) => Some(pt[1] - kv.rows_per_page * (pt[4] + y) - pt[5]),
            None => None::<int>,
        },
        eval_affine(m, args, pt, read_guard_row_upper(kv)) == match released_pages_value(
            m,
            args,
            kv,
            pt[3],
        ) {
            Some(y) => Some(-pt[1] + kv.rows_per_page * (pt[4] + y) + pt[5]),
            None => None::<int>,
        },
{
    lemma_read_row_lower(m, args, kv, pt);
    lemma_read_row_upper(m, args, kv, pt);
}

pub(super) proof fn lemma_read_same_step_guard(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    pt: Point,
)
    requires
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, read_guard_same_step(kv)) == match (
            request_length_value(m, args, kv, pt[3]),
            query_start_value(m, args, kv, pt[3] + 1),
            query_start_value(m, args, kv, pt[3]),
        ) {
            (Some(y1), Some(y2), Some(y3)) => Some(
                closing_place(kv.positions_per_stored_row, pt[1]) - y1 + y2 - y3,
            ),
            _ => None::<int>,
        },
{
    reveal(read_guard_same_step);
    lemma_word_at_coordinate(m, args, pt, kv.request_length_table, 0, 3, WordKind::I32);
    lemma_word_at_coordinate(m, args, pt, kv.query_start_offsets, 1, 3, WordKind::I32);
    lemma_word_at_coordinate(m, args, pt, kv.query_start_offsets, 0, 3, WordKind::I32);
    lemma_linear_one_coordinate(
        args,
        pt,
        kv.positions_per_stored_row - 1,
        kv.positions_per_stored_row,
        1,
    );
    lemma_affine_three_words(
        (m, args, pt),
        linear_sum(
            kv.positions_per_stored_row - 1,
            seq![(kv.positions_per_stored_row, coordinate_var(1))],
        ),
        -1,
        1,
        -1,
        (request_length_word(kv, 3), query_start_word(kv, 1, 3), query_start_word(kv, 0, 3)),
    );
}

/// The slot fact's guards at `slot_point = (t, s, p, r)`.
pub(super) proof fn lemma_slot_fact_query_guards(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    slot_point: Point,
)
    requires
        slot_point.len() >= 2,
    ensures
        eval_affine(m, args, slot_point, slot_fact_guard_query_start(kv))
            == match query_start_value(m, args, kv, slot_point[1]) {
            Some(y) => Some(slot_point[0] - y),
            None => None::<int>,
        },
        eval_affine(m, args, slot_point, slot_fact_guard_query_end(kv)) == match query_start_value(
            m,
            args,
            kv,
            slot_point[1] + 1,
        ) {
            Some(y) => Some(-1 - slot_point[0] + y),
            None => None::<int>,
        },
{
    reveal(slot_fact_guard_query_start);
    reveal(slot_fact_guard_query_end);
    lemma_word_at_coordinate(m, args, slot_point, kv.query_start_offsets, 0, 1, WordKind::I32);
    lemma_word_at_coordinate(m, args, slot_point, kv.query_start_offsets, 1, 1, WordKind::I32);
    lemma_one_coordinate_one_word((m, args, slot_point), 0, 1, 0, -1, query_start_word(kv, 0, 1));
    lemma_one_coordinate_one_word((m, args, slot_point), -1, -1, 0, 1, query_start_word(kv, 1, 1));
}

/// The slot fact's guard 2, `positions_per_page * p + r - t - length[s] + query_start[s+1]`, with
/// the released pages of the request.
pub(super) proof fn lemma_slot_fact_position_upper(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    slot_point: Point,
)
    requires
        slot_point.len() == 4,
    ensures
        eval_affine(m, args, slot_point, slot_fact_guard_position_upper(kv)) == match (
            request_length_value(m, args, kv, slot_point[1]),
            query_start_value(m, args, kv, slot_point[1] + 1),
            released_pages_value(m, args, kv, slot_point[1]),
        ) {
            (Some(y1), Some(y2), Some(y)) => Some(
                positions_per_page(kv) * (slot_point[2] + y) + slot_point[3] - slot_point[0] - y1
                    + y2,
            ),
            _ => None::<int>,
        },
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    reveal(slot_fact_guard_position_upper);
    lemma_word_at_coordinate(m, args, slot_point, kv.request_length_table, 0, 1, WordKind::I32);
    lemma_word_at_coordinate(m, args, slot_point, kv.query_start_offsets, 1, 1, WordKind::I32);
    let z = positions_per_page(kv);
    lemma_linear_three_coordinates(args, slot_point, 0, z, 1, -1, (2, 3, 0));
    lemma_released_pages_in_front(
        (m, args, slot_point),
        kv,
        linear_sum(
            0,
            seq![(z, coordinate_var(2)), (1, coordinate_var(3)), (-1, coordinate_var(0))],
        ),
        (-1, 1, z),
        (request_length_word(kv, 1), query_start_word(kv, 1, 1)),
        1,
    );
    if let Some(y) = released_pages_value(m, args, kv, slot_point[1]) {
        lemma_page_terms(z, slot_point[2], y);
    }
}

/// The slot fact's guard 3, `t - positions_per_page * p - r + length[s] - query_start[s+1]`, with
/// the released pages of the request.
pub(super) proof fn lemma_slot_fact_position_lower(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    slot_point: Point,
)
    requires
        slot_point.len() == 4,
    ensures
        eval_affine(m, args, slot_point, slot_fact_guard_position_lower(kv)) == match (
            request_length_value(m, args, kv, slot_point[1]),
            query_start_value(m, args, kv, slot_point[1] + 1),
            released_pages_value(m, args, kv, slot_point[1]),
        ) {
            (Some(y1), Some(y2), Some(y)) => Some(
                slot_point[0] - positions_per_page(kv) * (slot_point[2] + y) - slot_point[3] + y1
                    - y2,
            ),
            _ => None::<int>,
        },
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    reveal(slot_fact_guard_position_lower);
    lemma_word_at_coordinate(m, args, slot_point, kv.request_length_table, 0, 1, WordKind::I32);
    lemma_word_at_coordinate(m, args, slot_point, kv.query_start_offsets, 1, 1, WordKind::I32);
    let z = positions_per_page(kv);
    lemma_linear_three_coordinates(args, slot_point, 0, 1, -z, -1, (0, 2, 3));
    lemma_released_pages_last(
        (m, args, slot_point),
        kv,
        linear_sum(
            0,
            seq![(1, coordinate_var(0)), (-z, coordinate_var(2)), (-1, coordinate_var(3))],
        ),
        (1, -1, -z),
        (request_length_word(kv, 1), query_start_word(kv, 1, 1)),
        1,
    );
    if let Some(y) = released_pages_value(m, args, kv, slot_point[1]) {
        lemma_page_terms(z, slot_point[2], y);
    }
}

/// The slot fact's first conclusion at `slot_point = (t, s, p, r)`: `token_slot[t] +
/// (-positions_per_page) * block_table[s, p] - r`, as the form writes it.
pub(super) proof fn lemma_slot_fact_conclusion_lower(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    slot_point: Point,
)
    requires
        slot_point.len() == 4,
    ensures
        eval_affine(m, args, slot_point, slot_fact_conclusion(kv, 0)) == match (
            token_slot_value(m, args, kv, slot_point[0]),
            block_table_value(m, args, kv, kv.pages_per_request * slot_point[1] + slot_point[2]),
        ) {
            (Some(y1), Some(y2)) => Some(-slot_point[3] + y1 + (-positions_per_page(kv)) * y2),
            _ => None::<int>,
        },
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    reveal(slot_fact_conclusion);
    lemma_word_at_coordinate(m, args, slot_point, kv.token_slot_table, 0, 0, WordKind::I64);
    lemma_block_table_word(m, args, slot_point, kv, 1, 2);
    lemma_linear_one_coordinate(args, slot_point, 0, -1, 3);
    lemma_affine_two_words(
        (m, args, slot_point),
        linear_sum(0, seq![(-1, coordinate_var(3))]),
        1,
        -positions_per_page(kv),
        (token_slot_word(kv), block_table_word(kv, 1, 2)),
    );
}

/// The slot fact's second conclusion at `slot_point = (t, s, p, r)`:
/// `positions_per_page * block_table[s, p] + r - token_slot[t]`.
pub(super) proof fn lemma_slot_fact_conclusion_upper(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    slot_point: Point,
)
    requires
        slot_point.len() == 4,
    ensures
        eval_affine(m, args, slot_point, slot_fact_conclusion(kv, 1)) == match (
            block_table_value(m, args, kv, kv.pages_per_request * slot_point[1] + slot_point[2]),
            token_slot_value(m, args, kv, slot_point[0]),
        ) {
            (Some(y1), Some(y2)) => Some(slot_point[3] + positions_per_page(kv) * y1 - y2),
            _ => None::<int>,
        },
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    reveal(slot_fact_conclusion);
    lemma_word_at_coordinate(m, args, slot_point, kv.token_slot_table, 0, 0, WordKind::I64);
    lemma_block_table_word(m, args, slot_point, kv, 1, 2);
    lemma_linear_one_coordinate(args, slot_point, 0, 1, 3);
    lemma_affine_two_words(
        (m, args, slot_point),
        linear_sum(0, seq![(1, coordinate_var(3))]),
        positions_per_page(kv),
        -1,
        (block_table_word(kv, 1, 2), token_slot_word(kv)),
    );
}

/// The write's guards at `write_point = (t, 0, e, q, r)`.
pub(super) proof fn lemma_write_guards(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    write_point: Point,
)
    requires
        write_point.len() == 5,
    ensures
        eval_affine(m, args, write_point, write_guard_slot_live(kv)) == match token_slot_value(
            m,
            args,
            kv,
            write_point[0],
        ) {
            Some(y) => Some(y),
            None => None::<int>,
        },
        eval_affine(m, args, write_point, write_guard_slot_upper(kv)) == match token_slot_value(
            m,
            args,
            kv,
            write_point[0],
        ) {
            Some(y) => Some(kv.rows_per_page * write_point[3] + write_point[4] - y),
            None => None::<int>,
        },
        eval_affine(m, args, write_point, write_guard_slot_lower(kv)) == match token_slot_value(
            m,
            args,
            kv,
            write_point[0],
        ) {
            Some(y) => Some(y - kv.rows_per_page * write_point[3] - write_point[4]),
            None => None::<int>,
        },
{
    lemma_write_guard_slot_live(m, args, kv, write_point);
    lemma_write_guard_slot_upper(m, args, kv, write_point);
    lemma_write_guard_slot_lower(m, args, kv, write_point);
}

pub(super) proof fn lemma_write_guard_slot_live(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    write_point: Point,
)
    requires
        write_point.len() == 5,
    ensures
        eval_affine(m, args, write_point, write_guard_slot_live(kv)) == match token_slot_value(
            m,
            args,
            kv,
            write_point[0],
        ) {
            Some(y) => Some(y),
            None => None::<int>,
        },
{
    reveal(write_guard_slot_live);
    lemma_word_at_coordinate(m, args, write_point, kv.token_slot_table, 0, 0, WordKind::I64);
    lemma_lin0(args, write_point, 0);
    lemma_affine_one_word(m, args, write_point, linear_sum(0, seq![]), 1, token_slot_word(kv));
}

pub(super) proof fn lemma_write_guard_slot_upper(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    write_point: Point,
)
    requires
        write_point.len() == 5,
    ensures
        eval_affine(m, args, write_point, write_guard_slot_upper(kv)) == match token_slot_value(
            m,
            args,
            kv,
            write_point[0],
        ) {
            Some(y) => Some(kv.rows_per_page * write_point[3] + write_point[4] - y),
            None => None::<int>,
        },
{
    reveal(write_guard_slot_upper);
    lemma_word_at_coordinate(m, args, write_point, kv.token_slot_table, 0, 0, WordKind::I64);
    lemma_linear_two_coordinates(args, write_point, 0, kv.rows_per_page, 3, 1, 4);
    lemma_affine_one_word(
        m,
        args,
        write_point,
        linear_sum(0, seq![(kv.rows_per_page, coordinate_var(3)), (1, coordinate_var(4))]),
        -1,
        token_slot_word(kv),
    );
}

pub(super) proof fn lemma_write_guard_slot_lower(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    write_point: Point,
)
    requires
        write_point.len() == 5,
    ensures
        eval_affine(m, args, write_point, write_guard_slot_lower(kv)) == match token_slot_value(
            m,
            args,
            kv,
            write_point[0],
        ) {
            Some(y) => Some(y - kv.rows_per_page * write_point[3] - write_point[4]),
            None => None::<int>,
        },
{
    reveal(write_guard_slot_lower);
    lemma_word_at_coordinate(m, args, write_point, kv.token_slot_table, 0, 0, WordKind::I64);
    lemma_linear_two_coordinates(args, write_point, 0, -kv.rows_per_page, 3, -1, 4);
    lemma_mul_unary_negation(kv.rows_per_page, write_point[3]);
    lemma_affine_one_word(
        m,
        args,
        write_point,
        linear_sum(0, seq![(-kv.rows_per_page, coordinate_var(3)), (-1, coordinate_var(4))]),
        1,
        token_slot_word(kv),
    );
}

} // verus!

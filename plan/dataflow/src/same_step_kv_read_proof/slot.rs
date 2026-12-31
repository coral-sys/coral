//! The slot of a stored row: the token's position in the block, its key, and the fact that ties
//! both.
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use super::{
    block_table_value, lemma_closing_place_in_page, lemma_slot_fact_at, query_start_value,
    released_pages_value, request_length_value, step_facts_hold, token_slot_value,
};
#[cfg(verus_keep_ghost)]
use super::guards::{
    lemma_slot_fact_conclusion_lower, lemma_slot_fact_conclusion_upper,
    lemma_slot_fact_position_lower, lemma_slot_fact_position_upper, lemma_slot_fact_query_guards,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use coral_spec::execution::memory::*;
use crate::same_step_kv_read::*;
use vstd::prelude::*;

verus! {

/// Four guards that each have a value, none negative, hold.
pub(super) proof fn lemma_guards4(
    m: Mem,
    args: Args,
    pt: Point,
    g0: Affine,
    g1: Affine,
    g2: Affine,
    g3: Affine,
)
    requires
        eval_affine(m, args, pt, g0) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, g1) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, g2) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, g3) matches Some(y) && y >= 0,
    ensures
        guards_hold(m, args, pt, seq![g0, g1, g2, g3]),
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    let gs = seq![g0, g1, g2, g3];
    assert forall|k: int| 0 <= k < gs.len() implies match eval_affine(
        m,
        args,
        pt,
        #[trigger] gs[k],
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
    }
}

/// The slot fact's guards hold at `(t', s, p, r)`, `t'` a token of request `s` at position
/// `positions_per_page * (p + released_pages[s]) + r`.
pub(super) proof fn lemma_slot_guards(m: Mem, args: Args, kv: SameStepKvReadSpec, slot_point: Point)
    requires
        slot_point.len() == 4,
        query_start_value(m, args, kv, slot_point[1]) matches Some(t0) && slot_point[0] - t0 >= 0,
        query_start_value(m, args, kv, slot_point[1] + 1) matches Some(t1) && t1 - 1 - slot_point[0]
            >= 0,
        released_pages_value(m, args, kv, slot_point[1]) is Some,
        request_length_value(m, args, kv, slot_point[1]) matches Some(length) && positions_per_page(
            kv,
        ) * (slot_point[2] + released_pages_value(m, args, kv, slot_point[1])->Some_0)
            + slot_point[3] == length - query_start_value(m, args, kv, slot_point[1] + 1)->Some_0
            + slot_point[0],
    ensures
        guards_hold(
            m,
            args,
            slot_point,
            seq![
                slot_fact_guard_query_start(kv),
                slot_fact_guard_query_end(kv),
                slot_fact_guard_position_upper(kv),
                slot_fact_guard_position_lower(kv),
            ],
        ),
{
    lemma_slot_fact_query_guards(m, args, kv, slot_point);
    lemma_slot_fact_position_upper(m, args, kv, slot_point);
    lemma_slot_fact_position_lower(m, args, kv, slot_point);
    lemma_guards4(
        m,
        args,
        slot_point,
        slot_fact_guard_query_start(kv),
        slot_fact_guard_query_end(kv),
        slot_fact_guard_position_upper(kv),
        slot_fact_guard_position_lower(kv),
    );
}

/// Where the slot fact's guards hold at a point in range, its two halves give `token_slot[t'] =
/// positions_per_page * block_table[s, p] + r`.
pub(super) proof fn lemma_slot_halves(m: Mem, args: Args, kv: SameStepKvReadSpec, slot_point: Point)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        slot_point.len() == 4,
        0 <= slot_point[0] < args.ints[kv.live_token_count_param],
        0 <= slot_point[1] < args.ints[kv.live_request_count_param],
        0 <= slot_point[2] < kv.pages_per_request,
        0 <= slot_point[3] < positions_per_page(kv),
        guards_hold(
            m,
            args,
            slot_point,
            seq![
                slot_fact_guard_query_start(kv),
                slot_fact_guard_query_end(kv),
                slot_fact_guard_position_upper(kv),
                slot_fact_guard_position_lower(kv),
            ],
        ),
    ensures
        token_slot_value(m, args, kv, slot_point[0]) matches Some(sl) && block_table_value(
            m,
            args,
            kv,
            kv.pages_per_request * slot_point[1] + slot_point[2],
        ) matches Some(b) && sl == positions_per_page(kv) * b + slot_point[3],
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    reveal(same_step_args_ok);
    lemma_slot_fact_at(m, args, kv, slot_point);
    lemma_slot_fact_conclusion_lower(m, args, kv, slot_point);
    lemma_slot_fact_conclusion_upper(m, args, kv, slot_point);
    lemma_mul_unary_negation(
        positions_per_page(kv),
        block_table_value(
            m,
            args,
            kv,
            kv.pages_per_request * slot_point[1] + slot_point[2],
        )->Some_0,
    );
}

/// The slot fact at `(t', s, p, r)`, `t'` a token of request `s` at position
/// `positions_per_page * (p + released_pages[s]) + r`: `token_slot[t'] = positions_per_page *
/// block_table[s, p] + r`.
pub(super) proof fn lemma_slot(m: Mem, args: Args, kv: SameStepKvReadSpec, slot_point: Point)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        slot_point.len() == 4,
        0 <= slot_point[0] < args.ints[kv.live_token_count_param],
        0 <= slot_point[1] < args.ints[kv.live_request_count_param],
        0 <= slot_point[2] < kv.pages_per_request,
        0 <= slot_point[3] < positions_per_page(kv),
        query_start_value(m, args, kv, slot_point[1]) matches Some(t0) && slot_point[0] - t0 >= 0,
        query_start_value(m, args, kv, slot_point[1] + 1) matches Some(t1) && t1 - 1 - slot_point[0]
            >= 0,
        released_pages_value(m, args, kv, slot_point[1]) is Some,
        request_length_value(m, args, kv, slot_point[1]) matches Some(length) && positions_per_page(
            kv,
        ) * (slot_point[2] + released_pages_value(m, args, kv, slot_point[1])->Some_0)
            + slot_point[3] == length - query_start_value(m, args, kv, slot_point[1] + 1)->Some_0
            + slot_point[0],
    ensures
        token_slot_value(m, args, kv, slot_point[0]) matches Some(sl) && block_table_value(
            m,
            args,
            kv,
            kv.pages_per_request * slot_point[1] + slot_point[2],
        ) matches Some(b) && sl == positions_per_page(kv) * b + slot_point[3],
{
    reveal(same_step_args_ok);
    lemma_slot_guards(m, args, kv, slot_point);
    lemma_slot_halves(m, args, kv, slot_point);
}

/// **The slot of a stored row's last position**: token `a` of request `s`, at the position of
/// stored row `rows_per_page * (p + released_pages[s]) + r`, has as its slot the last position of
/// row `rows_per_page * block_table[s, p] + r` of the pool.
pub(crate) proof fn lemma_slot_of_stored_row(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    slot_point: Point,
)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        slot_point.len() == 4,
        0 <= slot_point[0] < args.ints[kv.live_token_count_param],
        0 <= slot_point[1] < args.ints[kv.live_request_count_param],
        0 <= slot_point[2] < kv.pages_per_request,
        0 <= slot_point[3] < kv.rows_per_page,
        query_start_value(m, args, kv, slot_point[1]) matches Some(t0) && slot_point[0] - t0 >= 0,
        query_start_value(m, args, kv, slot_point[1] + 1) matches Some(t1) && t1 - 1 - slot_point[0]
            >= 0,
        released_pages_value(m, args, kv, slot_point[1]) is Some,
        request_length_value(m, args, kv, slot_point[1]) matches Some(length) && closing_place(
            kv.positions_per_stored_row,
            kv.rows_per_page * (slot_point[2] + released_pages_value(
                m,
                args,
                kv,
                slot_point[1],
            )->Some_0) + slot_point[3],
        ) == length - query_start_value(m, args, kv, slot_point[1] + 1)->Some_0 + slot_point[0],
    ensures
        token_slot_value(m, args, kv, slot_point[0]) matches Some(sl) && block_table_value(
            m,
            args,
            kv,
            kv.pages_per_request * slot_point[1] + slot_point[2],
        ) matches Some(b) && sl == closing_place(
            kv.positions_per_stored_row,
            kv.rows_per_page * b + slot_point[3],
        ),
{
    assert(0 < kv.positions_per_stored_row) by {
        reveal(same_step_args_ok);
    }
    let y = released_pages_value(m, args, kv, slot_point[1])->Some_0;
    lemma_closing_place_in_page(kv, slot_point[2] + y, slot_point[3]);
    lemma_slot(
        m,
        args,
        kv,
        seq![
            slot_point[0],
            slot_point[1],
            slot_point[2],
            closing_place(kv.positions_per_stored_row, slot_point[3]),
        ],
    );
    lemma_closing_place_in_page(
        kv,
        block_table_value(
            m,
            args,
            kv,
            kv.pages_per_request * slot_point[1] + slot_point[2],
        )->Some_0,
        slot_point[3],
    );
}

} // verus!

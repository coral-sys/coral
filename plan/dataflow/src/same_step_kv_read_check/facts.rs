//! The facts of a step that the read of the cache rests on, each built as data beside the formula
//! that it stands for.
#[cfg(verus_keep_ghost)]
use super::read_numbers_bounded;
use coral_plan_ir::data::*;
use coral_spec::model::value::WordKindData;
use crate::entry_page::*;
use crate::reach_values::*;
use crate::same_step_kv_read::*;
use crate::values_pieces::copy_linear;
use super::{
    SameStepKvReadData, affine_joined_words_data, affine_no_word_data, affine_one_word_data,
    affine_two_words_data, block_table_word_data, constant_data, one_coordinate_data,
    parameter_plus_data, query_start_word_data, request_length_word_data,
    slot_fact_guard_query_end_data, slot_fact_guard_query_start_data, three_coordinates_data,
    token_slot_word_data, word_at_coordinate_data,
};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

pub(super) fn slot_fact_guard_position_upper_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == slot_fact_guard_position_upper(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(slot_fact_guard_position_upper);
    let two = vec![(-1, request_length_word_data(kv, 1)), (1, query_start_word_data(kv, 1, 1))];
    proof {
        let kv_spec = kv.den();
        assert(two@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) =~= seq![
            (-1int, request_length_word(kv_spec, 1)),
            (1int, query_start_word(kv_spec, 1, 1)),
        ]);
    }
    let page_positions = kv.positions_per_stored_row * kv.rows_per_page;
    affine_joined_words_data(
        three_coordinates_data(0, (page_positions, 2), (1, 3), (-1, 0)),
        left_words_x(&kv.released_page_counts, page_positions, 1),
        two,
    )
}

pub(super) fn slot_fact_guard_position_lower_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == slot_fact_guard_position_lower(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(slot_fact_guard_position_lower);
    let two = vec![(1, request_length_word_data(kv, 1)), (-1, query_start_word_data(kv, 1, 1))];
    proof {
        let kv_spec = kv.den();
        assert(two@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) =~= seq![
            (1int, request_length_word(kv_spec, 1)),
            (-1int, query_start_word(kv_spec, 1, 1)),
        ]);
    }
    let page_positions = kv.positions_per_stored_row * kv.rows_per_page;
    affine_joined_words_data(
        three_coordinates_data(0, (1, 0), (-page_positions, 2), (-1, 3)),
        two,
        left_words_x(&kv.released_page_counts, -page_positions, 1),
    )
}

pub(super) fn slot_fact_conclusion_data(kv: &SameStepKvReadData, h: u64) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
        h <= 1,
    ensures
        r.den() == slot_fact_conclusion(kv.den(), h as int),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(slot_fact_conclusion);
    let page_positions = kv.positions_per_stored_row * kv.rows_per_page;
    if h == 0 {
        affine_two_words_data(
            one_coordinate_data(0, -1, 3),
            (1, token_slot_word_data(kv)),
            (-page_positions, block_table_word_data(kv, 1, 2)),
        )
    } else {
        affine_two_words_data(
            one_coordinate_data(0, 1, 3),
            (page_positions, block_table_word_data(kv, 1, 2)),
            (-1, token_slot_word_data(kv)),
        )
    }
}

pub(super) fn slot_fact_data(kv: &SameStepKvReadData, h: u64) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
        h <= 1,
    ensures
        r.den() == slot_fact(kv.den(), h as int),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let ghost kv_spec = kv.den();
    reveal(slot_fact);
    let bounds =
        vec![
        parameter_plus_data(kv.live_token_count_param, 0),
        parameter_plus_data(kv.live_request_count_param, 0),
        constant_data(kv.pages_per_request),
        constant_data(kv.positions_per_stored_row * kv.rows_per_page),
    ];
    let guards =
        vec![
        slot_fact_guard_query_start_data(kv),
        slot_fact_guard_query_end_data(kv),
        slot_fact_guard_position_upper_data(kv),
        slot_fact_guard_position_lower_data(kv),
    ];
    let r = AssertData::AllHold {
        rank: 4,
        bounds,
        guards,
        conclusion: slot_fact_conclusion_data(kv, h),
    };
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![
            parameter_plus(kv_spec.live_token_count_param, 0),
            parameter_plus(kv_spec.live_request_count_param, 0),
            linear_sum(kv_spec.pages_per_request, seq![]),
            linear_sum(positions_per_page(kv_spec), seq![]),
        ]);
        assert(affines_den(guards@) =~= seq![
            slot_fact_guard_query_start(kv_spec),
            slot_fact_guard_query_end(kv_spec),
            slot_fact_guard_position_upper(kv_spec),
            slot_fact_guard_position_lower(kv_spec),
        ]);
    }
    r
}

pub(super) fn block_table_fact_data(kv: &SameStepKvReadData, h: u64) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
        h <= 1,
    ensures
        r.den() == block_table_fact(kv.den(), h as int),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let ghost kv_spec = kv.den();
    reveal(block_table_fact);
    reveal(block_table_fact_conclusion);
    let b = word_at_coordinate_data(kv.block_table, 0, 0, WordKindData::I32);
    let conclusion = if h == 0 {
        affine_one_word_data(constant_data(0), 1, b)
    } else {
        affine_one_word_data(parameter_plus_data(kv.page_count_param, -1), -1, b)
    };
    let bounds = vec![copy_linear(&kv.block_table_entry_bound)];
    let guards: Vec<AffineData> = vec![];
    let r = AssertData::AllHold { rank: 1, bounds, guards, conclusion };
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![kv_spec.block_table_entry_bound]);
        assert(affines_den(guards@) =~= seq![]);
    }
    r
}

pub(super) fn query_start_fact_data(kv: &SameStepKvReadData) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == query_start_fact(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let ghost kv_spec = kv.den();
    reveal(query_start_fact);
    let bounds = vec![constant_data(kv.request_capacity)];
    let guards: Vec<AffineData> = vec![];
    let r = AssertData::AllHold {
        rank: 1,
        bounds,
        guards,
        conclusion: affine_one_word_data(constant_data(0), 1, query_start_word_data(kv, 0, 0)),
    };
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![linear_sum(kv_spec.request_capacity, seq![])]);
        assert(affines_den(guards@) =~= seq![]);
    }
    r
}

/// The fact on the count of readable rows, as data.
pub(super) fn readable_rows_fact_data(kv: &SameStepKvReadData, w: &ReleasedPageCounts) -> (r:
    AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == readable_rows_fact(kv.den(), *w),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(readable_rows_fact);
        reveal(readable_rows_conclusion);
    }
    let ghost kv_spec = kv.den();
    let two = vec![(1, request_length_word_data(kv, 1)), (-1, query_start_word_data(kv, 1, 1))];
    assert(two@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) =~= seq![
        (1int, request_length_word(kv_spec, 1)),
        (-1int, query_start_word(kv_spec, 1, 1)),
    ]);
    let bounds =
        vec![parameter_plus_data(kv.live_token_count_param, 0), parameter_plus_data(kv.live_request_count_param, 0)];
    let guards = vec![slot_fact_guard_query_start_data(kv), slot_fact_guard_query_end_data(kv)];
    let r = AssertData::AllHold {
        rank: 2,
        bounds,
        guards,
        conclusion: affine_joined_words_data(
            one_coordinate_data(1, 1, 0),
            two,
            left_words_x(&Some(*w), -kv.positions_per_stored_row, 0),
        ),
    };
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![
            parameter_plus(kv_spec.live_token_count_param, 0),
            parameter_plus(kv_spec.live_request_count_param, 0),
        ]);
        assert(affines_den(guards@) =~= seq![
            slot_fact_guard_query_start(kv_spec),
            slot_fact_guard_query_end(kv_spec),
        ]);
    }
    r
}

/// The record's link, as data.
pub fn token_position_link_data(kv: &SameStepKvReadData) -> (r: NameLinkData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == token_position_link(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let ghost kv_spec = kv.den();
    reveal(token_position_link);
    reveal(batch_token_position);
    let bounds =
        vec![parameter_plus_data(kv.live_token_count_param, 0), parameter_plus_data(kv.live_request_count_param, 0)];
    let guards = vec![slot_fact_guard_query_start_data(kv), slot_fact_guard_query_end_data(kv)];
    let r = NameLinkData {
        bounds,
        guards,
        from: (
            affine_no_word_data(constant_data(-2)),
            affine_no_word_data(one_coordinate_data(0, 1, 0)),
        ),
        to: (
            affine_no_word_data(one_coordinate_data(0, 1, 1)),
            affine_two_words_data(
                one_coordinate_data(0, 1, 0),
                (1, request_length_word_data(kv, 1)),
                (-1, query_start_word_data(kv, 1, 1)),
            ),
        ),
    };
    proof {
        assert(linears_den(bounds@) =~= seq![
            parameter_plus(kv_spec.live_token_count_param, 0),
            parameter_plus(kv_spec.live_request_count_param, 0),
        ]);
        assert(affines_den(guards@) =~= seq![
            slot_fact_guard_query_start(kv_spec),
            slot_fact_guard_query_end(kv_spec),
        ]);
    }
    r
}

} // verus!

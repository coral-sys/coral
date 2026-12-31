//! What a read's words become where a request goes on by the positions of one step: the start of
//! the window, the cut length and the page of a member.
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
#[cfg(verus_keep_ghost)]
use super::{
    guard_or_complement, listed_positions_fact, listed_positions_value, old_length_cut,
    old_length_cut_by_member, point_by_position, read_box, request_length_fact,
    table_words_defined, window_args_ok, window_guard_causal, window_guard_listed,
    window_guard_row_lower, window_guard_row_upper, window_read_view, window_start_fact,
    window_start_value,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_distributive_add, lemma_mul_unary_negation};
use coral_spec::execution::memory::{*, View};
use coral_spec::execution::plan_verifier::*;
use crate::entry_page::*;
use crate::kv_terms::*;
use crate::reach_values::*;
use crate::same_step_kv_read::*;
use crate::same_step_kv_read_check::*;
use crate::same_step_kv_read_proof::*;
use super::WindowedReadTables;
use vstd::prelude::*;

verus! {

/// A page guard with `low` in front.
pub(super) proof fn lemma_window_start_in_front(
    at: (Mem, Args, Point),
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    l: Linear,
    k: int,
    rp: int,
)
    requires
        table_words_defined(at.0, at.1, kv, low, at.2),
        eval_linear(at.1, at.2, l) is Some,
    ensures
        eval_affine(
            at.0,
            at.1,
            at.2,
            affine_sum(l, left_words(Some(low), k, 0) + left_words(kv.released_page_counts, rp, 3)),
        ) == Some(
            eval_linear(at.1, at.2, l)->Some_0 + k * window_start_value(
                at.0,
                at.1,
                low,
                at.2[0],
            )->Some_0 + rp * released_pages_value(at.0, at.1, kv, at.2[3])->Some_0,
        ),
{
    let (m, args, pt) = at;
    let front = left_words(Some(low), k, 0);
    lemma_aff_w0(m, args, pt, l);
    lemma_left_words(m, args, pt, affine_sum(l, seq![]), Some(low), k, 0);
    assert(Seq::<(int, Word)>::empty() + front =~= front);
    lemma_left_words(m, args, pt, affine_sum(l, front), kv.released_page_counts, rp, 3);
}

/// The guard on the token's own position by member at `pt` has the value it has by position at the
/// moved point.
pub(super) proof fn lemma_own_moves(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
)
    requires
        table_words_defined(m, args, kv, low, pt),
    ensures
        eval_affine(m, args, pt, window_guard_causal(kv, low)) == eval_affine(
            m,
            args,
            point_by_position(m, args, low, pt),
            read_guard_causal(kv),
        ),
        eval_affine(m, args, pt, window_guard_causal(kv, low)) is Some,
{
    lemma_read_causal_guard(m, args, kv, pt);
    lemma_read_causal_guard(m, args, kv, point_by_position(m, args, low, pt));
    lemma_unpacked_row_is_position(kv, pt[1]);
    lemma_unpacked_row_is_position(kv, point_by_position(m, args, low, pt)[1]);
    lemma_left_words(m, args, pt, read_guard_causal(kv), Some(low), -1, 0);
    reveal(window_guard_causal);
}

/// The page guard by member and its reverse, each a linear part with its words after.
pub(super) proof fn lemma_window_row_guards(kv: SameStepKvReadSpec, low: ReleasedPageCounts)
    ensures
        window_guard_row_lower(kv, low) == affine_sum(
            linear_sum(
                0,
                seq![
                    (1, coordinate_var(1)),
                    (-kv.rows_per_page, coordinate_var(4)),
                    (-1, coordinate_var(5)),
                ],
            ),
            left_words(Some(low), 1, 0) + left_words(kv.released_page_counts, -kv.rows_per_page, 3),
        ),
        window_guard_row_upper(kv, low) == affine_sum(
            linear_sum(
                0,
                seq![
                    (-1, coordinate_var(1)),
                    (kv.rows_per_page, coordinate_var(4)),
                    (1, coordinate_var(5)),
                ],
            ),
            left_words(Some(low), -1, 0) + left_words(kv.released_page_counts, kv.rows_per_page, 3),
        ),
{
    hide(left_words);
    reveal(window_guard_row_lower);
    reveal(read_guard_row_lower);
    reveal(window_guard_row_upper);
    reveal(read_guard_row_upper);
}

/// The value of the page guard by member.
pub(super) proof fn lemma_page_member(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
)
    requires
        table_words_defined(m, args, kv, low, pt),
    ensures
        eval_affine(m, args, pt, window_guard_row_lower(kv, low)) == Some(
            pt[1] + (-kv.rows_per_page) * pt[4] - pt[5] + window_start_value(
                m,
                args,
                low,
                pt[0],
            )->Some_0 + (-kv.rows_per_page) * released_pages_value(m, args, kv, pt[3])->Some_0,
        ),
{
    lemma_window_row_guards(kv, low);
    lemma_linear_three_coordinates(args, pt, 0, 1, -kv.rows_per_page, -1, (1, 4, 5));
    lemma_window_start_in_front(
        (m, args, pt),
        kv,
        low,
        linear_sum(
            0,
            seq![
                (1, coordinate_var(1)),
                (-kv.rows_per_page, coordinate_var(4)),
                (-1, coordinate_var(5)),
            ],
        ),
        1,
        -kv.rows_per_page,
    );
}

/// The value of its reverse.
pub(super) proof fn lemma_page_member_back(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
)
    requires
        table_words_defined(m, args, kv, low, pt),
    ensures
        eval_affine(m, args, pt, window_guard_row_upper(kv, low)) == Some(
            -pt[1] + kv.rows_per_page * pt[4] + pt[5] - window_start_value(
                m,
                args,
                low,
                pt[0],
            )->Some_0 + kv.rows_per_page * released_pages_value(m, args, kv, pt[3])->Some_0,
        ),
{
    lemma_window_row_guards(kv, low);
    lemma_linear_three_coordinates(args, pt, 0, -1, kv.rows_per_page, 1, (1, 4, 5));
    lemma_window_start_in_front(
        (m, args, pt),
        kv,
        low,
        linear_sum(
            0,
            seq![
                (-1, coordinate_var(1)),
                (kv.rows_per_page, coordinate_var(4)),
                (1, coordinate_var(5)),
            ],
        ),
        -1,
        kv.rows_per_page,
    );
}

/// The page guard likewise, and its reverse.
pub(super) proof fn lemma_page_moves(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
)
    requires
        table_words_defined(m, args, kv, low, pt),
    ensures
        eval_affine(m, args, pt, window_guard_row_lower(kv, low)) == eval_affine(
            m,
            args,
            point_by_position(m, args, low, pt),
            read_guard_row_lower(kv),
        ),
        eval_affine(m, args, pt, window_guard_row_lower(kv, low)) is Some,
        eval_affine(m, args, pt, window_guard_row_upper(kv, low)) == eval_affine(
            m,
            args,
            point_by_position(m, args, low, pt),
            read_guard_row_upper(kv),
        ),
        eval_affine(m, args, pt, window_guard_row_upper(kv, low)) is Some,
{
    hide(eval_affine);
    lemma_page_member(m, args, kv, low, pt);
    lemma_page_member_back(m, args, kv, low, pt);
    lemma_read_row_guards(m, args, kv, point_by_position(m, args, low, pt));
    let f = released_pages_value(m, args, kv, pt[3])->Some_0;
    lemma_mul_is_distributive_add(kv.rows_per_page, pt[4], f);
    lemma_mul_unary_negation(kv.rows_per_page, pt[4]);
    lemma_mul_unary_negation(kv.rows_per_page, f);
}

/// The cut's value, and its complement's, by position.
pub(super) proof fn lemma_cut_value(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    pt: Point,
    neg: bool,
)
    requires
        pt.len() == 6,
        request_length_value(m, args, kv, pt[3]) is Some && query_start_value(
            m,
            args,
            kv,
            pt[3],
        ) is Some && query_start_value(m, args, kv, pt[3] + 1) is Some,
    ensures
        ({
            let v = -1 - pt[1] + request_length_value(m, args, kv, pt[3])->Some_0
                - query_start_value(m, args, kv, pt[3] + 1)->Some_0 + query_start_value(
                m,
                args,
                kv,
                pt[3],
            )->Some_0;
            &&& eval_affine(m, args, pt, old_length_cut(kv)) == Some(v)
            &&& eval_affine(m, args, pt, guard_or_complement(old_length_cut(kv), neg)) == Some(
                if neg {
                    -v - 1
                } else {
                    v
                },
            )
        }),
{
    assert(old_length_cut(kv) == affine_sum(
        linear_sum(-1, seq![(-1, coordinate_var(1))]),
        seq![
            (1, request_length_word(kv, 3)),
            (-1, query_start_word(kv, 1, 3)),
            (1, query_start_word(kv, 0, 3)),
        ],
    )) by {
        reveal(old_length_cut);
    }
    lemma_word_at_coordinate(m, args, pt, kv.request_length_table, 0, 3, WordKind::I32);
    lemma_word_at_coordinate(m, args, pt, kv.query_start_offsets, 1, 3, WordKind::I32);
    lemma_word_at_coordinate(m, args, pt, kv.query_start_offsets, 0, 3, WordKind::I32);
    lemma_linear_one_coordinate(args, pt, -1, -1, 1);
    lemma_affine_three_words(
        (m, args, pt),
        linear_sum(-1, seq![(-1, coordinate_var(1))]),
        1,
        -1,
        1,
        (request_length_word(kv, 3), query_start_word(kv, 1, 3), query_start_word(kv, 0, 3)),
    );
    lemma_eval_complement_guard(m, args, pt, old_length_cut(kv));
}

/// The cut by member at `pt` is the cut by position at the moved point.
pub(super) proof fn lemma_cut_member(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
)
    requires
        table_words_defined(m, args, kv, low, pt),
    ensures
        eval_affine(m, args, pt, old_length_cut_by_member(kv, low)) == eval_affine(
            m,
            args,
            point_by_position(m, args, low, pt),
            old_length_cut(kv),
        ),
        eval_affine(m, args, pt, old_length_cut_by_member(kv, low)) is Some,
{
    hide(eval_affine);
    lemma_cut_value(m, args, kv, pt, false);
    lemma_cut_value(m, args, kv, point_by_position(m, args, low, pt), false);
    lemma_left_words(m, args, pt, old_length_cut(kv), Some(low), -1, 0);
    reveal(old_length_cut_by_member);
}

/// The same on either side.
pub(super) proof fn lemma_cut_moves(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
    neg: bool,
)
    requires
        table_words_defined(m, args, kv, low, pt),
    ensures
        eval_affine(m, args, pt, guard_or_complement(old_length_cut_by_member(kv, low), neg))
            == eval_affine(
            m,
            args,
            point_by_position(m, args, low, pt),
            guard_or_complement(old_length_cut(kv), neg),
        ),
        eval_affine(
            m,
            args,
            pt,
            guard_or_complement(old_length_cut_by_member(kv, low), neg),
        ) is Some,
{
    hide(eval_affine);
    lemma_cut_member(m, args, kv, low, pt);
    assert(old_length_cut(kv).linear.stride_terms.len() == 0 && old_length_cut_by_member(
        kv,
        low,
    ).linear == old_length_cut(kv).linear) by {
        reveal(old_length_cut);
        reveal(old_length_cut_by_member);
    }
    lemma_eval_complement_guard(m, args, pt, old_length_cut_by_member(kv, low));
    lemma_eval_complement_guard(m, args, point_by_position(m, args, low, pt), old_length_cut(kv));
}

/// The two facts at a live token and a live request.
pub(super) proof fn lemma_facts_say(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    b: int,
    t: int,
    s: int,
)
    requires
        window_args_ok(kv, b, args),
        int_fact_holds(m, args, window_start_fact(kv, low)) && int_fact_holds(
            m,
            args,
            request_length_fact(kv, b),
        ),
        0 <= t < args.ints[kv.live_token_count_param],
        0 <= s < args.ints[kv.live_request_count_param],
    ensures
        window_start_value(m, args, low, t) matches Some(y) && y >= 0,
        request_length_value(m, args, kv, s) matches Some(le) && le <= kv.max_rows_per_request,
{
    reveal(window_start_fact);
    reveal(request_length_fact);
    let (p, q) = (seq![t], seq![s]);
    lemma_parameter_plus(args, p, kv.live_token_count_param, 0);
    lemma_lin0(args, q, b);
    assert(in_box(args, p, 1, seq![parameter_plus(kv.live_token_count_param, 0)]));
    assert(in_box(args, q, 1, seq![linear_sum(b, seq![])]));
    assert(guards_hold(m, args, p, seq![]) && guards_hold(m, args, q, seq![]));
    lemma_all_at(m, args, window_start_fact(kv, low), p);
    lemma_all_at(m, args, request_length_fact(kv, b), q);
    lemma_lin0(args, p, 0);
    lemma_lin0(args, q, kv.max_rows_per_request);
    lemma_aff_w0(m, args, p, linear_sum(0, seq![]));
    lemma_left_words(m, args, p, affine_sum(linear_sum(0, seq![]), seq![]), Some(low), 1, 0);
    assert(Seq::<(int, Word)>::empty() + left_words(Some(low), 1, 0) =~= left_words(
        Some(low),
        1,
        0,
    ));
    lemma_word_at_coordinate(m, args, q, kv.request_length_table, 0, 0, WordKind::I32);
    lemma_affine_one_word(
        m,
        args,
        q,
        linear_sum(kv.max_rows_per_request, seq![]),
        -1,
        request_length_word(kv, 0),
    );
}

/// The third fact gives `listed` a value at a live request.
pub(super) proof fn lemma_listed_positions_defined(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    listed: ReleasedPageCounts,
    s: int,
)
    requires
        args.ints.contains_key(kv.live_request_count_param) && 0 <= s
            < args.ints[kv.live_request_count_param],
        int_fact_holds(m, args, listed_positions_fact(kv, listed)),
    ensures
        listed_positions_value(m, args, listed, s) is Some,
{
    hide(word_value);
    reveal(listed_positions_fact);
    let (q, l) = (seq![s], linear_sum(0, seq![]));
    let (one, two) = (
        left_words(Some(listed), 1, 0),
        left_words(Some(listed), 1, 0) + seq![(-1int, request_length_word(kv, 0))],
    );
    lemma_parameter_plus(args, q, kv.live_request_count_param, 0);
    assert(in_box(args, q, 1, seq![parameter_plus(kv.live_request_count_param, 0)]));
    assert(guards_hold(m, args, q, seq![]));
    lemma_all_at(m, args, listed_positions_fact(kv, listed), q);
    lemma_left_words(m, args, q, affine_sum(l, two), kv.released_page_counts, kv.rows_per_page, 0);
    assert(eval_affine(m, args, q, affine_sum(l, two)) is Some);
    assert(two[0] == one[0] && two.len() == 2);
    reveal_with_fuel(sum_words, 3);
    lemma_first_word(m, args, q, listed, 0);
}

/// The guard on the listed positions has a value where the request's word has one.
pub(super) proof fn lemma_listed_guard_defined(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    listed: ReleasedPageCounts,
    pt: Point,
)
    requires
        pt.len() == 6,
        listed_positions_value(m, args, listed, pt[3]) is Some,
    ensures
        eval_affine(m, args, pt, window_guard_listed(kv, listed)) is Some,
{
    let l = linear_sum(-1, seq![(-kv.rows_per_page, coordinate_var(4)), (-1, coordinate_var(5))]);
    lemma_linear_two_coordinates(args, pt, -1, -kv.rows_per_page, 4, -1, 5);
    lemma_aff_w0(m, args, pt, l);
    lemma_left_words(m, args, pt, affine_sum(l, seq![]), Some(listed), 1, 3);
    assert(Seq::<(int, Word)>::empty() + left_words(Some(listed), 1, 3) =~= left_words(
        Some(listed),
        1,
        3,
    ));
    reveal(window_guard_listed);
}

// ---------------------------------------------------------------- One point
/// A point below each of six bounds is in their box.
pub(super) proof fn lemma_in_box6(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        pt.len() == 6 && bs.len() == 6,
        eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b,
        eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b,
        eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b,
        eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b,
        eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b,
        eval_linear(args, pt, bs[5]) matches Some(b) && 0 <= pt[5] < b,
    ensures
        in_box(args, pt, 6, bs),
{
    assert forall|k: int| 0 <= k < 6 implies match #[trigger] eval_linear(args, pt, bs[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
}

/// A point of a box of six bounds has six coordinates.
pub(super) proof fn lemma_six_coordinates(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        in_box(args, pt, 6, bs),
    ensures
        pt.len() == 6,
{
}

/// A point of the box, coordinate by coordinate.
pub(super) proof fn lemma_read_box_says(args: Args, kv: SameStepKvReadSpec, w: int, pt: Point)
    requires
        args.ints.contains_key(kv.live_token_count_param) && args.ints.contains_key(
            kv.live_request_count_param,
        ),
        pt.len() == 6,
    ensures
        in_box(args, pt, 6, read_box(kv, w)) <==> 0 <= pt[0] < args.ints[kv.live_token_count_param]
            && 0 <= pt[1] < w && 0 <= pt[2] < kv.elements_per_row && 0 <= pt[3]
            < args.ints[kv.live_request_count_param] && 0 <= pt[4] < kv.pages_per_request && 0
            <= pt[5] < kv.rows_per_page,
{
    let bs = read_box(kv, w);
    lemma_parameter_plus(args, pt, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, pt, kv.live_request_count_param, 0);
    lemma_lin0(args, pt, w);
    lemma_lin0(args, pt, kv.elements_per_row);
    lemma_lin0(args, pt, kv.pages_per_request);
    lemma_lin0(args, pt, kv.rows_per_page);
    if in_box(args, pt, 6, bs) {
        lemma_box6(args, pt, bs);
    }
    if 0 <= pt[0] < args.ints[kv.live_token_count_param] && 0 <= pt[1] < w && 0 <= pt[2]
        < kv.elements_per_row && 0 <= pt[3] < args.ints[kv.live_request_count_param] && 0 <= pt[4]
        < kv.pages_per_request && 0 <= pt[5] < kv.rows_per_page {
        lemma_in_box6(args, pt, bs);
    }
}

/// The read by member with one more guard, field by field.
pub(super) proof fn lemma_window_view_slice(
    kv: SameStepKvReadSpec,
    ws: WindowedReadTables,
    w: int,
    g: Affine,
)
    ensures
        ({
            let low = ws.low;
            let v = View {
                guards: window_read_view(kv, ws, w).guards.push(g),
                ..window_read_view(kv, ws, w)
            };
            &&& v.rank == 6 && v.bounds == read_box(kv, w) && v.guards == seq![
                read_guard_query_start(kv),
                read_guard_query_end(kv),
                window_guard_causal(kv, low),
                window_guard_row_lower(kv, low),
                window_guard_row_upper(kv, low),
                window_guard_listed(kv, ws.listed),
                g,
            ]
            &&& v.cells == seq![
                Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type },
            ] && v.codec == kv.codec && v.lane == linear_sum(0, seq![])
        }),
{
    reveal(window_read_view);
    let low = ws.low;
    assert(window_read_view(kv, ws, w).guards.push(g) =~= seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        window_guard_causal(kv, low),
        window_guard_row_lower(kv, low),
        window_guard_row_upper(kv, low),
        window_guard_listed(kv, ws.listed),
        g,
    ]);
}

/// The read by position with one more guard, field by field.
pub(super) proof fn lemma_position_slice(kv: SameStepKvReadSpec, g: Affine)
    ensures
        ({
            let v = View { guards: port_read_view(kv).guards.push(g), ..port_read_view(kv) };
            &&& v.rank == 6 && v.bounds == read_box(kv, kv.max_rows_per_request) && v.guards
                == seq![
                read_guard_query_start(kv),
                read_guard_query_end(kv),
                read_guard_causal(kv),
                read_guard_row_lower(kv),
                read_guard_row_upper(kv),
                g,
            ]
            &&& v.cells == seq![
                Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type },
            ] && v.codec == kv.codec && v.lane == linear_sum(0, seq![])
        }),
{
    reveal(port_read_view);
    assert(port_read_view(kv).guards.push(g) =~= seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        read_guard_causal(kv),
        read_guard_row_lower(kv),
        read_guard_row_upper(kv),
        g,
    ]);
}

} // verus!

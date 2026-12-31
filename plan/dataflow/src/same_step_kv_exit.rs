//! **The same-step rows of a pool exit** (`lemma_same_step_kv_exit`): what a step leaves in the
//! pool of the rows that it wrote, at the plan's end memory. The forms, the write and the facts are
//! those of `same_step_kv_read`; an exit has no batch token, so one more fact says that the tokens
//! of a request end within the record's.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use crate::entry_page::*;
use crate::kv_terms::*;
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
#[cfg(verus_keep_ghost)]
use crate::values_kv::page_dim;
use crate::released_pages_terms::*;
use crate::same_step_kv_read::*;
use crate::same_step_kv_read_proof::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_distributive_add, lemma_mul_unary_negation};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The pool exits
// A pool exit fact has no batch token: its point is `(j, e, s, p, r)`. The rows of this step are
// those of the tokens `t' = j - length[s] + query_start[s+1]`; `t' < N` comes from `j < length[s]`
// and `query_end_fact`, `query_start[s+1] <= N` for `s < S`.
/// `length[s] - 1 - closing_place(j)` over the exit's point.
#[verifier::opaque]
pub open spec fn exit_guard_within_length(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            -kv.positions_per_stored_row,
            seq![(-kv.positions_per_stored_row, coordinate_var(0))],
        ),
        seq![(1, request_length_word(kv, 2))],
    )
}

/// `j - rows_per_page * (p + released_pages[s]) - r`.
#[verifier::opaque]
pub open spec fn exit_guard_row_lower(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            0,
            seq![
                (1, coordinate_var(0)),
                (-kv.rows_per_page, coordinate_var(3)),
                (-1, coordinate_var(4)),
            ],
        ),
        left_words(kv.released_page_counts, -kv.rows_per_page, 2),
    )
}

/// `rows_per_page * (p + released_pages[s]) + r - j`.
#[verifier::opaque]
pub open spec fn exit_guard_row_upper(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            0,
            seq![
                (-1, coordinate_var(0)),
                (kv.rows_per_page, coordinate_var(3)),
                (1, coordinate_var(4)),
            ],
        ),
        left_words(kv.released_page_counts, kv.rows_per_page, 2),
    )
}

/// The exit's same-step guard, `closing_place(j) - old_length(s) >= 0`.
#[verifier::opaque]
pub open spec fn exit_guard_same_step(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            kv.positions_per_stored_row - 1,
            seq![(kv.positions_per_stored_row, coordinate_var(0))],
        ),
        seq![
            (-1, request_length_word(kv, 2)),
            (1, query_start_word(kv, 1, 2)),
            (-1, query_start_word(kv, 0, 2)),
        ],
    )
}

/// The exit's cell, `base_byte_offset + cached_position_bytes * r + cell_width * e + page_bytes *
/// block_table[pages_per_request * s + p]`.
#[verifier::opaque]
pub open spec fn exit_cell_offset(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(
            kv.base_byte_offset,
            seq![
                (kv.cached_position_bytes, coordinate_var(4)),
                (kv.cell_type.width as int, coordinate_var(1)),
            ],
        ),
        seq![(kv.page_bytes, block_table_word(kv, 2, 3))],
    )
}

/// A pool exit fact sliced to the rows of this step: rank 5 `(j, e, s, p, r)`, bounds
/// `[max_rows_per_request, elements_per_row, S, pages_per_request, rows_per_page]`; guards
/// `exit_guard_within_length` to `exit_guard_row_upper`, then `exit_guard_same_step`; cell
/// `exit_cell_offset`.
#[verifier::opaque]
pub open spec fn same_step_exit_view(kv: SameStepKvReadSpec) -> View {
    View {
        rank: 5,
        bounds: seq![
            linear_sum(kv.max_rows_per_request, seq![]),
            linear_sum(kv.elements_per_row, seq![]),
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
            linear_sum(kv.rows_per_page, seq![]),
        ],
        guards: seq![
            exit_guard_within_length(kv),
            exit_guard_row_lower(kv),
            exit_guard_row_upper(kv),
            exit_guard_same_step(kv),
        ],
        cells: seq![Cell { buffer: kv.pool, offset: exit_cell_offset(kv), dtype: kv.cell_type }],
        write_units: seq![],
        codec: kv.codec,
        lane: linear_sum(0, seq![]),
    }
}

/// The exit's key `(s, closing_place(j))`, element `e`.
#[verifier::opaque]
pub open spec fn is_exit_target(kv: SameStepKvReadSpec, t: TargetName) -> bool {
    &&& t.node == kv.node
    &&& t.group == affine_sum(linear_sum(0, seq![(1, coordinate_var(2))]), seq![])
    &&& t.index == affine_sum(
        linear_sum(
            kv.positions_per_stored_row - 1,
            seq![(kv.positions_per_stored_row, coordinate_var(0))],
        ),
        seq![],
    )
    &&& t.element == affine_sum(linear_sum(0, seq![(1, coordinate_var(1))]), seq![])
}

/// The fact that the tokens of each live request end within the record's:
/// `N - query_start[s+1] >= 0` for `s < S`.
#[verifier::opaque]
pub open spec fn query_end_fact(kv: SameStepKvReadSpec) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![parameter_plus(kv.live_request_count_param, 0)],
        guards: seq![],
        conclusion: affine_sum(
            parameter_plus(kv.live_token_count_param, 0),
            seq![(-1, query_start_word(kv, 1, 0))],
        ),
    }
}

/// The exit's first guard and its same-step guard at `exit_point = (j, e, s, p, r)`, given
/// `length[s]`, `query_start[s]`, `query_start[s+1]`.
proof fn lemma_exit_position_guards(m: Mem, args: Args, kv: SameStepKvReadSpec, exit_point: Point)
    requires
        exit_point.len() == 5,
        request_length_value(m, args, kv, exit_point[2]) is Some,
        query_start_value(m, args, kv, exit_point[2]) is Some,
        query_start_value(m, args, kv, exit_point[2] + 1) is Some,
    ensures
        eval_affine(m, args, exit_point, exit_guard_within_length(kv)) == Some(
            request_length_value(m, args, kv, exit_point[2])->Some_0 - 1 - closing_place(
                kv.positions_per_stored_row,
                exit_point[0],
            ),
        ),
        eval_affine(m, args, exit_point, exit_guard_same_step(kv)) == Some(
            closing_place(kv.positions_per_stored_row, exit_point[0]) - request_length_value(
                m,
                args,
                kv,
                exit_point[2],
            )->Some_0 + query_start_value(m, args, kv, exit_point[2] + 1)->Some_0
                - query_start_value(m, args, kv, exit_point[2])->Some_0,
        ),
{
    reveal(exit_guard_within_length);
    reveal(exit_guard_same_step);
    lemma_word_at_coordinate(m, args, exit_point, kv.request_length_table, 0, 2, WordKind::I32);
    lemma_word_at_coordinate(m, args, exit_point, kv.query_start_offsets, 1, 2, WordKind::I32);
    lemma_word_at_coordinate(m, args, exit_point, kv.query_start_offsets, 0, 2, WordKind::I32);
    lemma_one_coordinate_one_word(
        (m, args, exit_point),
        -kv.positions_per_stored_row,
        -kv.positions_per_stored_row,
        0,
        1,
        request_length_word(kv, 2),
    );
    lemma_mul_unary_negation(kv.positions_per_stored_row, exit_point[0]);
    lemma_linear_one_coordinate(
        args,
        exit_point,
        kv.positions_per_stored_row - 1,
        kv.positions_per_stored_row,
        0,
    );
    lemma_affine_three_words(
        (m, args, exit_point),
        linear_sum(
            kv.positions_per_stored_row - 1,
            seq![(kv.positions_per_stored_row, coordinate_var(0))],
        ),
        -1,
        1,
        -1,
        (request_length_word(kv, 2), query_start_word(kv, 1, 2), query_start_word(kv, 0, 2)),
    );
}

/// The exit's page guards at `exit_point`, given `released_pages[s]`.
proof fn lemma_exit_row_guards(m: Mem, args: Args, kv: SameStepKvReadSpec, exit_point: Point)
    requires
        exit_point.len() == 5,
        released_pages_value(m, args, kv, exit_point[2]) is Some,
    ensures
        eval_affine(m, args, exit_point, exit_guard_row_lower(kv)) == Some(
            exit_point[0] - kv.rows_per_page * (exit_point[3] + released_pages_value(
                m,
                args,
                kv,
                exit_point[2],
            )->Some_0) - exit_point[4],
        ),
        eval_affine(m, args, exit_point, exit_guard_row_upper(kv)) == Some(
            kv.rows_per_page * (exit_point[3] + released_pages_value(
                m,
                args,
                kv,
                exit_point[2],
            )->Some_0) + exit_point[4] - exit_point[0],
        ),
{
    hide(eval_linear);
    hide(eval_affine);
    reveal(exit_guard_row_lower);
    reveal(exit_guard_row_upper);
    lemma_linear_three_coordinates(args, exit_point, 0, 1, -kv.rows_per_page, -1, (0, 3, 4));
    lemma_linear_three_coordinates(args, exit_point, 0, -1, kv.rows_per_page, 1, (0, 3, 4));
    lemma_released_pages_term(
        (m, args, exit_point),
        kv,
        linear_sum(
            0,
            seq![
                (1, coordinate_var(0)),
                (-kv.rows_per_page, coordinate_var(3)),
                (-1, coordinate_var(4)),
            ],
        ),
        -kv.rows_per_page,
        2,
    );
    lemma_released_pages_term(
        (m, args, exit_point),
        kv,
        linear_sum(
            0,
            seq![
                (-1, coordinate_var(0)),
                (kv.rows_per_page, coordinate_var(3)),
                (1, coordinate_var(4)),
            ],
        ),
        kv.rows_per_page,
        2,
    );
    lemma_mul_is_distributive_add(
        kv.rows_per_page,
        exit_point[3],
        released_pages_value(m, args, kv, exit_point[2])->Some_0,
    );
    lemma_mul_unary_negation(kv.rows_per_page, exit_point[3]);
    lemma_mul_unary_negation(
        kv.rows_per_page,
        released_pages_value(m, args, kv, exit_point[2])->Some_0,
    );
}

/// The exit's rank, bounds and guards, one by one.
proof fn lemma_exit_view_fields(kv: SameStepKvReadSpec)
    ensures
        same_step_exit_view(kv).rank == 5,
        same_step_exit_view(kv).bounds.len() == 5,
        same_step_exit_view(kv).bounds[0] == linear_sum(kv.max_rows_per_request, seq![]),
        same_step_exit_view(kv).bounds[1] == linear_sum(kv.elements_per_row, seq![]),
        same_step_exit_view(kv).bounds[2] == parameter_plus(kv.live_request_count_param, 0),
        same_step_exit_view(kv).bounds[3] == linear_sum(kv.pages_per_request, seq![]),
        same_step_exit_view(kv).bounds[4] == linear_sum(kv.rows_per_page, seq![]),
        same_step_exit_view(kv).guards.len() == 4,
        same_step_exit_view(kv).guards[0] == exit_guard_within_length(kv),
        same_step_exit_view(kv).guards[1] == exit_guard_row_lower(kv),
        same_step_exit_view(kv).guards[2] == exit_guard_row_upper(kv),
        same_step_exit_view(kv).guards[3] == exit_guard_same_step(kv),
{
    reveal(same_step_exit_view);
}

/// A point of a rank-5 box: each coordinate below its bound.
proof fn lemma_box5(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        in_box(args, pt, 5, bs),
    ensures
        pt.len() == 5 && bs.len() == 5,
        eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b,
        eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b,
        eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b,
        eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b,
        eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b,
{
    assert(eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b);
    assert(eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b);
    assert(eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b);
    assert(eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b);
    assert(eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b);
}

/// A point of the exit's box: its five coordinates in range.
proof fn lemma_exit_point_in_range(args: Args, kv: SameStepKvReadSpec, exit_point: Point)
    requires
        args.ints.contains_key(kv.live_request_count_param),
        in_box(args, exit_point, same_step_exit_view(kv).rank, same_step_exit_view(kv).bounds),
    ensures
        exit_point.len() == 5,
        0 <= exit_point[0],
        0 <= exit_point[1] < kv.elements_per_row,
        0 <= exit_point[2] < args.ints[kv.live_request_count_param],
        0 <= exit_point[3] < kv.pages_per_request,
        0 <= exit_point[4] < kv.rows_per_page,
{
    lemma_exit_view_fields(kv);
    lemma_box5(args, exit_point, same_step_exit_view(kv).bounds);
    lemma_parameter_plus(args, exit_point, kv.live_request_count_param, 0);
    lemma_lin0(args, exit_point, kv.elements_per_row);
    lemma_lin0(args, exit_point, kv.pages_per_request);
    lemma_lin0(args, exit_point, kv.rows_per_page);
}

/// Four guards: all evaluate gives them defined, and where they hold each is not negative.
proof fn lemma_guards4_each(at: (Mem, Args, Point), gs: Seq<Affine>)
    requires
        gs.len() == 4,
    ensures
        eval_affine(at.0, at.1, at.2, gs[0]) is Some && eval_affine(at.0, at.1, at.2, gs[1]) is Some
            && eval_affine(at.0, at.1, at.2, gs[2]) is Some && eval_affine(
            at.0,
            at.1,
            at.2,
            gs[3],
        ) is Some ==> guards_defined(at.0, at.1, at.2, gs),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[0]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[1]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[2]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[3]) matches Some(g)
            && g >= 0),
{
    let (m, args, pt) = (at.0, at.1, at.2);
    if eval_affine(m, args, pt, gs[0]) is Some && eval_affine(m, args, pt, gs[1]) is Some
        && eval_affine(m, args, pt, gs[2]) is Some && eval_affine(m, args, pt, gs[3]) is Some {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            gs[k],
        )) is Some by {
            assert(k == 0 || k == 1 || k == 2 || k == 3);
        }
    }
    if guards_hold(m, args, pt, gs) {
        assert(eval_affine(m, args, pt, gs[0]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[1]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[2]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[3]) matches Some(g) && g >= 0);
    }
}

/// The exit's four guards at a point: they evaluate, and where they hold, row `j` has a position
/// that request `s` got in this step.
proof fn lemma_exit_guards_say(m: Mem, args: Args, kv: SameStepKvReadSpec, exit_point: Point)
    requires
        exit_point.len() == 5,
        request_length_value(m, args, kv, exit_point[2]) is Some,
        query_start_value(m, args, kv, exit_point[2]) is Some,
        query_start_value(m, args, kv, exit_point[2] + 1) is Some,
        released_pages_value(m, args, kv, exit_point[2]) is Some,
    ensures
        ({
            let gs = same_step_exit_view(kv).guards;
            let (j, s) = (exit_point[0], exit_point[2]);
            let length = request_length_value(m, args, kv, s)->Some_0;
            let t0 = query_start_value(m, args, kv, s)->Some_0;
            let t1 = query_start_value(m, args, kv, s + 1)->Some_0;
            &&& guards_defined(m, args, exit_point, gs)
            &&& guards_hold(m, args, exit_point, gs) ==> length - 1 - closing_place(
                kv.positions_per_stored_row,
                j,
            ) >= 0 && j == kv.rows_per_page * (exit_point[3] + released_pages_value(
                m,
                args,
                kv,
                s,
            )->Some_0) + exit_point[4] && closing_place(kv.positions_per_stored_row, j) - length
                + t1 - t0 >= 0
        }),
{
    lemma_exit_position_guards(m, args, kv, exit_point);
    lemma_exit_row_guards(m, args, kv, exit_point);
    lemma_exit_view_fields(kv);
    lemma_guards4_each((m, args, exit_point), same_step_exit_view(kv).guards);
}

/// `query_end_fact` at request `s`: `query_start[s+1] <= N`.
proof fn lemma_query_end_at(m: Mem, args: Args, kv: SameStepKvReadSpec, s: int)
    requires
        args.ints.contains_key(kv.live_token_count_param),
        args.ints.contains_key(kv.live_request_count_param),
        int_fact_holds(m, args, query_end_fact(kv)),
        0 <= s < args.ints[kv.live_request_count_param],
    ensures
        query_start_value(m, args, kv, s + 1) matches Some(t1)
            && args.ints[kv.live_token_count_param] - t1 >= 0,
{
    reveal(query_end_fact);
    let bs = seq![parameter_plus(kv.live_request_count_param, 0)];
    lemma_parameter_plus(args, seq![s], kv.live_request_count_param, 0);
    assert(eval_linear(args, seq![s], bs[0]) == Some(args.ints[kv.live_request_count_param]));
    assert(in_box(args, seq![s], 1, bs));
    assert(guards_hold(m, args, seq![s], seq![]));
    lemma_all_at(m, args, query_end_fact(kv), seq![s]);
    lemma_parameter_plus(args, seq![s], kv.live_token_count_param, 0);
    lemma_word_at_coordinate(m, args, seq![s], kv.query_start_offsets, 1, 0, WordKind::I32);
    lemma_affine_one_word(
        m,
        args,
        seq![s],
        parameter_plus(kv.live_token_count_param, 0),
        -1,
        query_start_word(kv, 1, 0),
    );
}

/// The exit's element at `exit_point` is the write's at `write_point`.
proof fn lemma_exit_has_written_element(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    exit_target: TargetName,
    exit_point: Point,
    write_point: Point,
)
    requires
        is_exit_target(kv, exit_target),
        exit_point.len() == 5,
        write_point.len() == page_dim(kv.positions_per_stored_row) + 2,
        write_point[2] == exit_point[1],
        write_point[page_dim(kv.positions_per_stored_row) as int + 1] == exit_point[4],
        block_table_value(m, h.args, kv, kv.pages_per_request * exit_point[2] + exit_point[3])
            == Some(write_point[page_dim(kv.positions_per_stored_row) as int]),
        h.names.contains_key(ItemKey { group: -2, index: write_point[0] }) ==> h.names.contains_key(
            ItemKey {
                group: exit_point[2],
                index: closing_place(kv.positions_per_stored_row, exit_point[0]),
            },
        ) && h.names[(ItemKey {
            group: exit_point[2],
            index: closing_place(kv.positions_per_stored_row, exit_point[0]),
        })] == h.names[(ItemKey { group: -2, index: write_point[0] })],
        stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            kv_write_view(kv),
            kv_write_target(kv),
            h.env,
            write_point,
        ),
    ensures
        stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            same_step_exit_view(kv),
            exit_target,
            h.env,
            exit_point,
        ),
{
    reveal(is_exit_target);
    reveal(same_step_exit_view);
    reveal(kv_write_view);
    reveal(exit_cell_offset);
    reveal(write_cell_offset);
    let (w, d) = (kv.cell_type.width as int, page_dim(kv.positions_per_stored_row));
    lemma_block_table_word(m, h.args, exit_point, kv, 2, 3);
    lemma_linear_two_coordinates(
        h.args,
        exit_point,
        kv.base_byte_offset,
        kv.cached_position_bytes,
        4,
        w,
        1,
    );
    lemma_affine_one_word(
        m,
        h.args,
        exit_point,
        linear_sum(
            kv.base_byte_offset,
            seq![(kv.cached_position_bytes, coordinate_var(4)), (w, coordinate_var(1))],
        ),
        kv.page_bytes,
        block_table_word(kv, 2, 3),
    );
    lemma_linear_three_coordinates(
        h.args,
        write_point,
        kv.base_byte_offset,
        kv.page_bytes,
        kv.cached_position_bytes,
        w,
        (d, d + 1, 2),
    );
    lemma_aff_w0(
        m,
        h.args,
        write_point,
        linear_sum(
            kv.base_byte_offset,
            seq![
                (kv.page_bytes, coordinate_var(d)),
                (kv.cached_position_bytes, coordinate_var(d + 1)),
                (w, coordinate_var(2)),
            ],
        ),
    );
    lemma_same_scalar(
        h.cx,
        m,
        h.args,
        same_step_exit_view(kv),
        exit_point,
        kv_write_view(kv),
        write_point,
    );
    lemma_coordinate_key(m, h.args, exit_point, 2);
    lemma_closing_place_key(m, h.args, exit_point, kv, 0);
    lemma_coordinate_key(m, h.args, exit_point, 1);
    lemma_constant_key(m, h.args, write_point, -2);
    lemma_coordinate_key(m, h.args, write_point, 0);
    lemma_coordinate_key(m, h.args, write_point, 2);
    assert(target_id(m, h.args, h.names, exit_target, exit_point) == target_id(
        m,
        h.args,
        h.names,
        kv_write_target(kv),
        write_point,
    ));
}

/// The element of a stored row at the exit, from the write of token `at.0`, whose slot is the last
/// position of the row in page `at.1`.
proof fn lemma_exit_stores_written_row(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    exit_target: TargetName,
    exit_point: Point,
    at: (int, int),
)
    requires
        same_step_args_ok(kv, h.args),
        is_exit_target(kv, exit_target),
        kv_write_holds(h.cx, m, h.args, h.names, h.env, kv),
        link_holds(token_position_link(kv), m, h.args, h.names),
        exit_point.len() == 5,
        0 <= exit_point[1] < kv.elements_per_row && 0 <= exit_point[2]
            < h.args.ints[kv.live_request_count_param] && 0 <= exit_point[4] < kv.rows_per_page,
        0 <= at.0 < h.args.ints[kv.live_token_count_param] && 0 <= at.1
            < h.args.ints[kv.page_count_param],
        block_table_value(m, h.args, kv, kv.pages_per_request * exit_point[2] + exit_point[3])
            == Some(at.1),
        token_slot_value(m, h.args, kv, at.0) == Some(
            closing_place(kv.positions_per_stored_row, kv.rows_per_page * at.1 + exit_point[4]),
        ),
        query_start_value(m, h.args, kv, exit_point[2]) matches Some(t0) && at.0 - t0 >= 0,
        query_start_value(m, h.args, kv, exit_point[2] + 1) matches Some(t1) && t1 - 1 - at.0 >= 0,
        request_length_value(m, h.args, kv, exit_point[2]) matches Some(length) && at.0
            == closing_place(kv.positions_per_stored_row, exit_point[0]) - length
            + query_start_value(m, h.args, kv, exit_point[2] + 1)->Some_0,
    ensures
        stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            same_step_exit_view(kv),
            exit_target,
            h.env,
            exit_point,
        ),
{
    hide(stores_at);
    let (a, b) = at;
    let write_point = kv_write_point(kv, a, exit_point[1], b, exit_point[4]);
    lemma_write_stores_row(h, m, kv, a, exit_point[1], (b, exit_point[4]));
    lemma_link_at(m, h.args, h.names, kv, a, exit_point[2]);
    lemma_exit_has_written_element(h, m, kv, exit_target, exit_point, write_point);
}

/// A row `j` of request `s` at the exit, whose position `x = closing_place(j)` is one of this step,
/// holds the element the write stored for token `x - length[s] + query_start[s+1]`.
proof fn lemma_exit_row_written(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    exit_target: TargetName,
    exit_point: Point,
)
    requires
        same_step_args_ok(kv, h.args),
        is_exit_target(kv, exit_target),
        kv_write_holds(h.cx, m, h.args, h.names, h.env, kv),
        step_facts_hold(m, h.args, kv),
        int_fact_holds(m, h.args, query_end_fact(kv)),
        link_holds(token_position_link(kv), m, h.args, h.names),
        exit_point.len() == 5,
        0 <= exit_point[1] < kv.elements_per_row,
        0 <= exit_point[2] < h.args.ints[kv.live_request_count_param],
        0 <= exit_point[3] < kv.pages_per_request,
        0 <= exit_point[4] < kv.rows_per_page,
        request_length_value(m, h.args, kv, exit_point[2]) matches Some(length) && length - 1
            - closing_place(kv.positions_per_stored_row, exit_point[0]) >= 0,
        query_start_value(m, h.args, kv, exit_point[2]) is Some,
        query_start_value(m, h.args, kv, exit_point[2] + 1) is Some,
        closing_place(kv.positions_per_stored_row, exit_point[0]) - request_length_value(
            m,
            h.args,
            kv,
            exit_point[2],
        )->Some_0 + query_start_value(m, h.args, kv, exit_point[2] + 1)->Some_0 - query_start_value(
            m,
            h.args,
            kv,
            exit_point[2],
        )->Some_0 >= 0,
        released_pages_value(m, h.args, kv, exit_point[2]) matches Some(y) && exit_point[0]
            == kv.rows_per_page * (exit_point[3] + y) + exit_point[4],
    ensures
        stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            same_step_exit_view(kv),
            exit_target,
            h.env,
            exit_point,
        ),
{
    reveal(same_step_args_ok);
    let (j, s, p, r) = (exit_point[0], exit_point[2], exit_point[3], exit_point[4]);
    let a = closing_place(kv.positions_per_stored_row, j) - request_length_value(
        m,
        h.args,
        kv,
        s,
    )->Some_0 + query_start_value(m, h.args, kv, s + 1)->Some_0;
    lemma_block_table_facts(m, h.args, kv, s, p);
    lemma_query_end_at(m, h.args, kv, s);
    lemma_slot_of_stored_row(m, h.args, kv, seq![a, s, p, r]);
    lemma_exit_stores_written_row(
        h,
        m,
        kv,
        exit_target,
        exit_point,
        (a, block_table_value(m, h.args, kv, kv.pages_per_request * s + p)->Some_0),
    );
}

/// **One point of an exit's same-step rows.**
proof fn lemma_exit_point_stored(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    exit_target: TargetName,
    exit_point: Point,
)
    requires
        same_step_args_ok(kv, h.args),
        h.args.ints[kv.live_token_count_param] >= 1,
        is_exit_target(kv, exit_target),
        kv_write_holds(h.cx, m, h.args, h.names, h.env, kv),
        step_facts_hold(m, h.args, kv),
        int_fact_holds(m, h.args, query_end_fact(kv)),
        link_holds(token_position_link(kv), m, h.args, h.names),
        in_box(h.args, exit_point, same_step_exit_view(kv).rank, same_step_exit_view(kv).bounds),
    ensures
        guards_defined(m, h.args, exit_point, same_step_exit_view(kv).guards),
        guards_hold(m, h.args, exit_point, same_step_exit_view(kv).guards) ==> stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            same_step_exit_view(kv),
            exit_target,
            h.env,
            exit_point,
        ),
{
    reveal(same_step_args_ok);
    lemma_exit_point_in_range(h.args, kv, exit_point);
    lemma_words_defined(m, h.args, kv, 0, exit_point[2]);
    lemma_exit_guards_say(m, h.args, kv, exit_point);
    if guards_hold(m, h.args, exit_point, same_step_exit_view(kv).guards) {
        lemma_exit_row_written(h, m, kv, exit_target, exit_point);
    }
}

/// **The same-step rows of a pool exit**, at the plan's end memory: as `lemma_same_step_kv_read`,
/// with `query_end_fact` for the bound of the tokens (an exit has no batch token), given at least
/// one live one.
pub proof fn lemma_same_step_kv_exit(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    kv: SameStepKvReadSpec,
    exit_target: TargetName,
)
    requires
        same_step_args_ok(kv, args),
        args.ints[kv.live_token_count_param] >= 1,
        is_exit_target(kv, exit_target),
        holds(
            cx,
            m,
            args,
            names,
            MemAssert::Stores { view: kv_write_view(kv), target: kv_write_target(kv) },
            env,
        ),
        int_fact_holds(m, args, slot_fact(kv, 0)),
        int_fact_holds(m, args, slot_fact(kv, 1)),
        int_fact_holds(m, args, block_table_fact(kv, 0)),
        int_fact_holds(m, args, block_table_fact(kv, 1)),
        int_fact_holds(m, args, query_start_fact(kv)),
        int_fact_holds(m, args, query_end_fact(kv)),
        link_holds(token_position_link(kv), m, args, names),
    ensures
        holds(
            cx,
            m,
            args,
            names,
            MemAssert::Stores { view: same_step_exit_view(kv), target: exit_target },
            env,
        ),
{
    reveal(step_facts_hold);
    reveal(kv_write_holds);
    let exit_view = same_step_exit_view(kv);
    assert forall|exit_point: Point| #[trigger]
        in_box(args, exit_point, exit_view.rank, exit_view.bounds) implies guards_defined(
        m,
        args,
        exit_point,
        exit_view.guards,
    ) && (guards_hold(m, args, exit_point, exit_view.guards) ==> stores_at(
        cx,
        m,
        args,
        names,
        exit_view,
        exit_target,
        env,
        exit_point,
    )) by {
        lemma_exit_point_stored(
            ReadContext { cx, args, names, env },
            m,
            kv,
            exit_target,
            exit_point,
        );
    }
}

} // verus!

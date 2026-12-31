//! **A read of the paged KV cache finds the rows written in the same step**
//! (`lemma_same_step_kv_read`), at one memory. What the read, the write and the facts are, and the
//! notation of the formulas, stands in `same_step_kv_read`. Here: the values of their words and
//! terms at a point, the slot of a stored row, and the row at the read's point.
mod slot;
mod guards;

#[cfg(verus_keep_ghost)]
pub use coral_plan_analysis::moved_tokens::lemma_all_at;
use crate::entry_page::*;
use crate::kv_terms::*;
use crate::same_step_kv_read::*;
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::values_kv::page_dim;
#[cfg(verus_keep_ghost)]
use crate::values_in_window::window_start_fact;
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_place_below};
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_out::{lemma_packed_stored, packed_guards};
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_unary_negation,
};
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use guards::{
    lemma_read_same_step_guard, lemma_slot_fact_position_lower, lemma_slot_fact_position_upper,
    lemma_slot_fact_query_guards, lemma_write_guards,
};
#[cfg(verus_keep_ghost)]
pub(crate) use guards::{lemma_read_causal_guard, lemma_read_query_guards, lemma_read_row_guards};

#[cfg(verus_keep_ghost)]
pub(crate) use slot::lemma_slot_of_stored_row;

verus! {

/// The parameters have values.
proof fn lemma_params_defined(kv: SameStepKvReadSpec, args: Args)
    requires
        same_step_args_ok(kv, args),
    ensures
        args.ints.contains_key(kv.live_token_count_param) && args.ints.contains_key(
            kv.live_request_count_param,
        ) && args.ints.contains_key(kv.page_count_param),
{
    reveal(same_step_args_ok);
}

/// The five carried facts hold at `m`: the slot fact's two halves, the table facts' two, and the
/// start fact.
#[verifier::opaque]
pub(crate) open spec fn step_facts_hold(m: Mem, args: Args, kv: SameStepKvReadSpec) -> bool {
    &&& int_fact_holds(m, args, slot_fact(kv, 0))
    &&& int_fact_holds(m, args, slot_fact(kv, 1))
    &&& int_fact_holds(m, args, block_table_fact(kv, 0))
    &&& int_fact_holds(m, args, block_table_fact(kv, 1))
    &&& int_fact_holds(m, args, query_start_fact(kv))
}

/// The KV write's output holds at `m`.
#[verifier::opaque]
pub(crate) open spec fn kv_write_holds(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    kv: SameStepKvReadSpec,
) -> bool {
    holds(
        cx,
        m,
        args,
        names,
        MemAssert::Stores { view: kv_write_view(kv), target: kv_write_target(kv) },
        env,
    )
}

// ---------------------------------------------------------------- Word values
/// Word `i` of buffer `b` (base `b.1`), of kind `kind`, at memory `m`.
#[verifier::opaque]
pub(crate) open spec fn table_word_value(
    m: Mem,
    args: Args,
    b: (BufferId, int),
    kind: WordKind,
    i: int,
) -> Option<int> {
    word_value(m, args, seq![i], word_at_coordinate(b, 0, 0, kind))
}

/// `query_start[i]`.
// verus-lint: allow(no-new-open-spec): one word, whose value the lemmas of the read by position compute with
pub(crate) open spec fn query_start_value(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    i: int,
) -> Option<int> {
    table_word_value(m, args, kv.query_start_offsets, WordKind::I32, i)
}

/// `length[i]`.
// verus-lint: allow(no-new-open-spec): one word, whose value the lemmas of the read by position compute with
pub(crate) open spec fn request_length_value(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    i: int,
) -> Option<int> {
    table_word_value(m, args, kv.request_length_table, WordKind::I32, i)
}

/// `token_slot[i]`.
pub(crate) open spec fn token_slot_value(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    i: int,
) -> Option<int> {
    table_word_value(m, args, kv.token_slot_table, WordKind::I64, i)
}

/// `block_table[i]`.
pub(crate) closed spec fn block_table_value(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    i: int,
) -> Option<int> {
    table_word_value(m, args, kv.block_table, WordKind::I32, i)
}

/// How many pages of request `s` the store has given back, 0 where every page stays.
// verus-lint: allow(no-new-open-spec): one word, whose value the lemmas of the read by position compute with
pub(crate) open spec fn released_pages_value(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    s: int,
) -> Option<int> {
    first_page(m, args, kv.released_page_counts, s)
}

/// How many stored rows batch token `t` reads, where the read has a count.
// verus-lint: allow(no-new-open-spec): one word, whose value the lemmas of the read by position compute with
pub(crate) open spec fn readable_rows_value(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    t: int,
) -> Option<int> {
    first_page(m, args, kv.readable_row_counts, t)
}

/// Where every position has a row of its own, a row and its position are one number.
pub(crate) proof fn lemma_unpacked_row_is_position(kv: SameStepKvReadSpec, i: int)
    requires
        kv.positions_per_stored_row == 1,
    ensures
        closing_place(kv.positions_per_stored_row, i) == i,
{
    assert(closing_place(1, i) == i);
}

/// The last position of stored row `rows_per_page * x + r` is position `closing_place(k, r)` of
/// page `x`, which has `k * rows_per_page` positions.
proof fn lemma_closing_place_in_page(kv: SameStepKvReadSpec, x: int, r: int)
    requires
        0 < kv.positions_per_stored_row && 0 <= r < kv.rows_per_page,
    ensures
        closing_place(kv.positions_per_stored_row, kv.rows_per_page * x + r) == positions_per_page(
            kv,
        ) * x + closing_place(kv.positions_per_stored_row, r),
        0 <= closing_place(kv.positions_per_stored_row, r) < positions_per_page(kv),
{
    lemma_mul_is_distributive_add(kv.positions_per_stored_row, kv.rows_per_page * x, r);
    lemma_mul_is_associative(kv.positions_per_stored_row, kv.rows_per_page, x);
    lemma_place_below(kv.positions_per_stored_row, kv.rows_per_page, r);
}

/// A word `b.1 + k + pt[i]` reads word `pt[i] + k`.
pub(crate) proof fn lemma_word_at_coordinate(
    m: Mem,
    args: Args,
    pt: Point,
    b: (BufferId, int),
    k: int,
    i: nat,
    kind: WordKind,
)
    requires
        i < pt.len(),
    ensures
        word_value(m, args, pt, word_at_coordinate(b, k, i, kind)) == table_word_value(
            m,
            args,
            b,
            kind,
            pt[i as int] + k,
        ),
{
    reveal(table_word_value);
    lemma_linear_one_coordinate(args, pt, b.1 + k, 1, i);
    lemma_linear_one_coordinate(args, seq![pt[i as int] + k], b.1, 1, 0);
    lemma_word_eq(
        m,
        args,
        (pt, word_at_coordinate(b, k, i, kind)),
        (seq![pt[i as int] + k], word_at_coordinate(b, 0, 0, kind)),
    );
}

/// `block_table[pages_per_request * pt[i] + pt[j]]` reads table word
/// `pages_per_request * pt[i] + pt[j]`.
pub(crate) proof fn lemma_block_table_word(
    m: Mem,
    args: Args,
    pt: Point,
    kv: SameStepKvReadSpec,
    i: nat,
    j: nat,
)
    requires
        i < pt.len(),
        j < pt.len(),
    ensures
        word_value(m, args, pt, block_table_word(kv, i, j)) == block_table_value(
            m,
            args,
            kv,
            kv.pages_per_request * pt[i as int] + pt[j as int],
        ),
{
    reveal(table_word_value);
    let x = kv.pages_per_request * pt[i as int] + pt[j as int];
    lemma_linear_two_coordinates(args, pt, kv.block_table.1, kv.pages_per_request, i, 1, j);
    lemma_linear_one_coordinate(args, seq![x], kv.block_table.1, 1, 0);
    lemma_word_eq(
        m,
        args,
        (pt, block_table_word(kv, i, j)),
        (seq![x], word_at_coordinate(kv.block_table, 0, 0, WordKind::I32)),
    );
}

// ---------------------------------------------------------------- Terms at a point
/// `k0 + a * pt[i] + cw * w`, one word.
pub(crate) proof fn lemma_one_coordinate_one_word(
    at: (Mem, Args, Point),
    k0: int,
    a: int,
    i: nat,
    cw: int,
    w: Word,
)
    requires
        i < at.2.len(),
    ensures
        eval_affine(
            at.0,
            at.1,
            at.2,
            affine_sum(linear_sum(k0, seq![(a, coordinate_var(i))]), seq![(cw, w)]),
        ) == match word_value(at.0, at.1, at.2, w) {
            Some(y) => Some(k0 + a * at.2[i as int] + cw * y),
            None => None::<int>,
        },
{
    lemma_linear_one_coordinate(at.1, at.2, k0, a, i);
    lemma_affine_one_word(at.0, at.1, at.2, linear_sum(k0, seq![(a, coordinate_var(i))]), cw, w);
}

/// The link's second index at `link_point = (t, s)`.
proof fn lemma_batch_token_position(m: Mem, args: Args, kv: SameStepKvReadSpec, link_point: Point)
    requires
        link_point.len() == 2,
    ensures
        eval_affine(m, args, link_point, batch_token_position(kv)) == match (
            request_length_value(m, args, kv, link_point[1]),
            query_start_value(m, args, kv, link_point[1] + 1),
        ) {
            (Some(y1), Some(y2)) => Some(link_point[0] + y1 - y2),
            _ => None::<int>,
        },
{
    reveal(batch_token_position);
    lemma_word_at_coordinate(m, args, link_point, kv.request_length_table, 0, 1, WordKind::I32);
    lemma_word_at_coordinate(m, args, link_point, kv.query_start_offsets, 1, 1, WordKind::I32);
    lemma_linear_one_coordinate(args, link_point, 0, 1, 0);
    lemma_affine_two_words(
        (m, args, link_point),
        linear_sum(0, seq![(1, coordinate_var(0))]),
        1,
        -1,
        (request_length_word(kv, 1), query_start_word(kv, 1, 1)),
    );
}

/// Plain key terms: a constant, or one coordinate.
pub(crate) proof fn lemma_constant_key(m: Mem, args: Args, pt: Point, k: int)
    ensures
        eval_affine(m, args, pt, affine_sum(linear_sum(k, seq![]), seq![])) == Some(k),
{
    lemma_lin0(args, pt, k);
    lemma_aff_w0(m, args, pt, linear_sum(k, seq![]));
}

pub(crate) proof fn lemma_coordinate_key(m: Mem, args: Args, pt: Point, i: nat)
    requires
        i < pt.len(),
    ensures
        eval_affine(m, args, pt, affine_sum(linear_sum(0, seq![(1, coordinate_var(i))]), seq![]))
            == Some(pt[i as int]),
{
    lemma_linear_one_coordinate(args, pt, 0, 1, i);
    lemma_aff_w0(m, args, pt, linear_sum(0, seq![(1, coordinate_var(i))]));
}

/// The key of stored row `pt[i]`: its position.
pub(crate) proof fn lemma_closing_place_key(
    m: Mem,
    args: Args,
    pt: Point,
    kv: SameStepKvReadSpec,
    i: nat,
)
    requires
        i < pt.len(),
    ensures
        eval_affine(
            m,
            args,
            pt,
            affine_sum(
                linear_sum(
                    kv.positions_per_stored_row - 1,
                    seq![(kv.positions_per_stored_row, coordinate_var(i))],
                ),
                seq![],
            ),
        ) == Some(closing_place(kv.positions_per_stored_row, pt[i as int])),
{
    lemma_linear_one_coordinate(
        args,
        pt,
        kv.positions_per_stored_row - 1,
        kv.positions_per_stored_row,
        i,
    );
    lemma_aff_w0(
        m,
        args,
        pt,
        linear_sum(
            kv.positions_per_stored_row - 1,
            seq![(kv.positions_per_stored_row, coordinate_var(i))],
        ),
    );
}

/// The two cells: the read's at `pt` and the write's at the point of element `e`, page
/// `block_table[s, p]` and row `r` have one offset.
proof fn lemma_read_and_write_cells(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    pt: Point,
    write_point: Point,
)
    requires
        pt.len() == 6,
        write_point.len() == page_dim(kv.positions_per_stored_row) + 2,
        write_point[2] == pt[2],
        write_point[page_dim(kv.positions_per_stored_row) as int + 1] == pt[5],
        block_table_value(m, args, kv, kv.pages_per_request * pt[3] + pt[4]) == Some(
            write_point[page_dim(kv.positions_per_stored_row) as int],
        ),
    ensures
        eval_affine(m, args, pt, read_cell_offset(kv)) == eval_affine(
            m,
            args,
            write_point,
            write_cell_offset(kv),
        ),
{
    reveal(read_cell_offset);
    reveal(write_cell_offset);
    let (w, d) = (kv.cell_type.width as int, page_dim(kv.positions_per_stored_row));
    lemma_block_table_word(m, args, pt, kv, 3, 4);
    lemma_linear_two_coordinates(args, pt, kv.base_byte_offset, kv.cached_position_bytes, 5, w, 2);
    lemma_affine_one_word(
        m,
        args,
        pt,
        linear_sum(
            kv.base_byte_offset,
            seq![(kv.cached_position_bytes, coordinate_var(5)), (w, coordinate_var(2))],
        ),
        kv.page_bytes,
        block_table_word(kv, 3, 4),
    );
    lemma_linear_three_coordinates(
        args,
        write_point,
        kv.base_byte_offset,
        kv.page_bytes,
        kv.cached_position_bytes,
        w,
        (d, d + 1, 2),
    );
    lemma_aff_w0(
        m,
        args,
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
}

// ---------------------------------------------------------------- The views' fields
/// The read's rank, bounds and guards, one by one.
proof fn lemma_read_view_fields(kv: SameStepKvReadSpec)
    ensures
        same_step_read_view(kv).rank == 6,
        same_step_read_view(kv).bounds.len() == 6,
        same_step_read_view(kv).bounds[0] == parameter_plus(kv.live_token_count_param, 0),
        same_step_read_view(kv).bounds[1] == linear_sum(kv.max_rows_per_request, seq![]),
        same_step_read_view(kv).bounds[2] == linear_sum(kv.elements_per_row, seq![]),
        same_step_read_view(kv).bounds[3] == parameter_plus(kv.live_request_count_param, 0),
        same_step_read_view(kv).bounds[4] == linear_sum(kv.pages_per_request, seq![]),
        same_step_read_view(kv).bounds[5] == linear_sum(kv.rows_per_page, seq![]),
        same_step_read_view(kv).guards.len() == 6,
        same_step_read_view(kv).guards[0] == read_guard_query_start(kv),
        same_step_read_view(kv).guards[1] == read_guard_query_end(kv),
        same_step_read_view(kv).guards[2] == read_guard_causal(kv),
        same_step_read_view(kv).guards[3] == read_guard_row_lower(kv),
        same_step_read_view(kv).guards[4] == read_guard_row_upper(kv),
        same_step_read_view(kv).guards[5] == read_guard_same_step(kv),
{
    reveal(same_step_read_view);
}

/// The write's rank, bounds and guards, one by one, where every position has a row.
proof fn lemma_write_view_fields(kv: SameStepKvReadSpec)
    requires
        kv.positions_per_stored_row == 1,
    ensures
        kv_write_view(kv).rank == 5,
        kv_write_view(kv).bounds.len() == 5,
        kv_write_view(kv).bounds[0] == parameter_plus(kv.live_token_count_param, 0),
        kv_write_view(kv).bounds[1] == linear_sum(1, seq![]),
        kv_write_view(kv).bounds[2] == linear_sum(kv.elements_per_row, seq![]),
        kv_write_view(kv).bounds[3] == parameter_plus(kv.page_count_param, 0),
        kv_write_view(kv).bounds[4] == linear_sum(kv.rows_per_page, seq![]),
        kv_write_view(kv).guards.len() == 3,
        kv_write_view(kv).guards[0] == write_guard_slot_live(kv),
        kv_write_view(kv).guards[1] == write_guard_slot_upper(kv),
        kv_write_view(kv).guards[2] == write_guard_slot_lower(kv),
{
    reveal(kv_write_view);
}

/// The slot fact's first half: its rank, bounds and guards, one by one.
proof fn lemma_slot_fact_fields(kv: SameStepKvReadSpec, h: int)
    ensures
        slot_fact(kv, h) is AllHold,
        slot_fact(kv, h)->AllHold_rank == 4,
        slot_fact(kv, h)->AllHold_bounds.len() == 4,
        slot_fact(kv, h)->AllHold_bounds[0] == parameter_plus(kv.live_token_count_param, 0),
        slot_fact(kv, h)->AllHold_bounds[1] == parameter_plus(kv.live_request_count_param, 0),
        slot_fact(kv, h)->AllHold_bounds[2] == linear_sum(kv.pages_per_request, seq![]),
        slot_fact(kv, h)->AllHold_bounds[3] == linear_sum(positions_per_page(kv), seq![]),
        slot_fact(kv, h)->AllHold_guards.len() == 4,
        slot_fact(kv, h)->AllHold_guards[0] == slot_fact_guard_query_start(kv),
        slot_fact(kv, h)->AllHold_guards[1] == slot_fact_guard_query_end(kv),
        slot_fact(kv, h)->AllHold_guards[2] == slot_fact_guard_position_upper(kv),
        slot_fact(kv, h)->AllHold_guards[3] == slot_fact_guard_position_lower(kv),
{
    reveal(slot_fact);
}

/// The slot fact's first half holds where the five facts do.
proof fn lemma_slot_fact_holds(m: Mem, args: Args, kv: SameStepKvReadSpec)
    requires
        step_facts_hold(m, args, kv),
    ensures
        int_fact_holds(m, args, slot_fact(kv, 0)),
{
    reveal(step_facts_hold);
}

// ---------------------------------------------------------------- Boxes and guards over plain
// terms
/// A point below each of four bounds is in their box.
proof fn lemma_in_box4(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        pt.len() == 4 && bs.len() == 4,
        eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b,
        eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b,
        eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b,
        eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b,
    ensures
        in_box(args, pt, 4, bs),
{
    assert forall|k: int| 0 <= k < 4 implies match #[trigger] eval_linear(args, pt, bs[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
    }
}

/// A point of a rank-6 box lies below each bound.
pub(crate) proof fn lemma_box6(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        in_box(args, pt, 6, bs),
    ensures
        pt.len() == 6 && bs.len() == 6,
        eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b,
        eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b,
        eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b,
        eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b,
        eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b,
        eval_linear(args, pt, bs[5]) matches Some(b) && 0 <= pt[5] < b,
{
    assert(eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b);
    assert(eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b);
    assert(eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b);
    assert(eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b);
    assert(eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b);
    assert(eval_linear(args, pt, bs[5]) matches Some(b) && 0 <= pt[5] < b);
}

/// A point below each of five bounds is in their box.
proof fn lemma_in_box5(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        pt.len() == 5 && bs.len() == 5,
        eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b,
        eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b,
        eval_linear(args, pt, bs[2]) matches Some(b) && 0 <= pt[2] < b,
        eval_linear(args, pt, bs[3]) matches Some(b) && 0 <= pt[3] < b,
        eval_linear(args, pt, bs[4]) matches Some(b) && 0 <= pt[4] < b,
    ensures
        in_box(args, pt, 5, bs),
{
    assert forall|k: int| 0 <= k < 5 implies match #[trigger] eval_linear(args, pt, bs[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4);
    }
}

/// Three guards each with a value at least 0 hold.
proof fn lemma_hold3(at: (Mem, Args, Point), gs: Seq<Affine>)
    requires
        gs.len() == 3,
        eval_affine(at.0, at.1, at.2, gs[0]) matches Some(g) && g >= 0,
        eval_affine(at.0, at.1, at.2, gs[1]) matches Some(g) && g >= 0,
        eval_affine(at.0, at.1, at.2, gs[2]) matches Some(g) && g >= 0,
    ensures
        guards_hold(at.0, at.1, at.2, gs),
{
    let (m, args, pt) = (at.0, at.1, at.2);
    assert forall|k: int| 0 <= k < gs.len() implies match #[trigger] eval_affine(
        m,
        args,
        pt,
        gs[k],
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2);
    }
}

/// Six guards: they are defined when each has a value, and when they hold each has a value at
/// least 0.
pub(crate) proof fn lemma_guards6(at: (Mem, Args, Point), gs: Seq<Affine>)
    requires
        gs.len() == 6,
    ensures
        eval_affine(at.0, at.1, at.2, gs[0]) is Some && eval_affine(at.0, at.1, at.2, gs[1]) is Some
            && eval_affine(at.0, at.1, at.2, gs[2]) is Some && eval_affine(
            at.0,
            at.1,
            at.2,
            gs[3],
        ) is Some && eval_affine(at.0, at.1, at.2, gs[4]) is Some && eval_affine(
            at.0,
            at.1,
            at.2,
            gs[5],
        ) is Some ==> guards_defined(at.0, at.1, at.2, gs),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[0]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[1]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[2]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[3]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[4]) matches Some(g)
            && g >= 0),
        guards_hold(at.0, at.1, at.2, gs) ==> (eval_affine(at.0, at.1, at.2, gs[5]) matches Some(g)
            && g >= 0),
{
    let (m, args, pt) = (at.0, at.1, at.2);
    if eval_affine(m, args, pt, gs[0]) is Some && eval_affine(m, args, pt, gs[1]) is Some
        && eval_affine(m, args, pt, gs[2]) is Some && eval_affine(m, args, pt, gs[3]) is Some
        && eval_affine(m, args, pt, gs[4]) is Some && eval_affine(m, args, pt, gs[5]) is Some {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            gs[k],
        )) is Some by {
            assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
        }
    }
    if guards_hold(m, args, pt, gs) {
        assert(eval_affine(m, args, pt, gs[0]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[1]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[2]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[3]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[4]) matches Some(g) && g >= 0);
        assert(eval_affine(m, args, pt, gs[5]) matches Some(g) && g >= 0);
    }
}

/// Four defined guards each have a value.
proof fn lemma_defined4(at: (Mem, Args, Point), gs: Seq<Affine>)
    requires
        gs.len() == 4,
        guards_defined(at.0, at.1, at.2, gs),
    ensures
        eval_affine(at.0, at.1, at.2, gs[0]) is Some,
        eval_affine(at.0, at.1, at.2, gs[1]) is Some,
        eval_affine(at.0, at.1, at.2, gs[2]) is Some,
        eval_affine(at.0, at.1, at.2, gs[3]) is Some,
{
    assert(eval_affine(at.0, at.1, at.2, gs[0]) is Some);
    assert(eval_affine(at.0, at.1, at.2, gs[1]) is Some);
    assert(eval_affine(at.0, at.1, at.2, gs[2]) is Some);
    assert(eval_affine(at.0, at.1, at.2, gs[3]) is Some);
}

// ---------------------------------------------------------------- Boxes
/// A point of the read's box: its six coordinates in range.
proof fn lemma_read_point_in_range(args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        same_step_args_ok(kv, args),
        in_box(args, pt, same_step_read_view(kv).rank, same_step_read_view(kv).bounds),
    ensures
        pt.len() == 6,
        0 <= pt[0] < args.ints[kv.live_token_count_param],
        0 <= pt[1],
        0 <= pt[2] < kv.elements_per_row,
        0 <= pt[3] < args.ints[kv.live_request_count_param],
        0 <= pt[4] < kv.pages_per_request,
        0 <= pt[5] < kv.rows_per_page,
{
    reveal(same_step_args_ok);
    lemma_read_view_fields(kv);
    lemma_box6(args, pt, same_step_read_view(kv).bounds);
    lemma_parameter_plus(args, pt, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, pt, kv.live_request_count_param, 0);
    lemma_lin0(args, pt, kv.elements_per_row);
    lemma_lin0(args, pt, kv.pages_per_request);
    lemma_lin0(args, pt, kv.rows_per_page);
}

/// A `Stores` that holds, at a point of its box where its guards hold: the point stores its
/// element.
pub(crate) proof fn lemma_stores_at(h: ReadContext, m: Mem, v: View, t: TargetName, pt: Point)
    requires
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: v, target: t }, h.env),
        in_box(h.args, pt, v.rank, v.bounds),
        guards_hold(m, h.args, pt, v.guards),
    ensures
        stores_at(h.cx, m, h.args, h.names, v, t, h.env, pt),
{
    let a = MemAssert::Stores { view: v, target: t };
    match a {
        MemAssert::Stores { view, target } => {
            assert(in_box(h.args, pt, view.rank, view.bounds));
        },
        _ => {},
    }
}

/// A `Stores` that holds, at a point of its box: its guards have values.
pub(crate) proof fn lemma_stores_defined(h: ReadContext, m: Mem, v: View, t: TargetName, pt: Point)
    requires
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: v, target: t }, h.env),
        in_box(h.args, pt, v.rank, v.bounds),
    ensures
        guards_defined(m, h.args, pt, v.guards),
{
    let a = MemAssert::Stores { view: v, target: t };
    match a {
        MemAssert::Stores { view, target } => {
            assert(in_box(h.args, pt, view.rank, view.bounds));
        },
        _ => {},
    }
}

/// The slot fact at a point in range: its guards evaluate there, and where they hold its two
/// conclusions do.
proof fn lemma_slot_fact_at(m: Mem, args: Args, kv: SameStepKvReadSpec, slot_point: Point)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        slot_point.len() == 4,
        0 <= slot_point[0] < args.ints[kv.live_token_count_param],
        0 <= slot_point[1] < args.ints[kv.live_request_count_param],
        0 <= slot_point[2] < kv.pages_per_request,
        0 <= slot_point[3] < positions_per_page(kv),
    ensures
        ({
            let gs = seq![
                slot_fact_guard_query_start(kv),
                slot_fact_guard_query_end(kv),
                slot_fact_guard_position_upper(kv),
                slot_fact_guard_position_lower(kv),
            ];
            &&& guards_defined(m, args, slot_point, gs)
            &&& guards_hold(m, args, slot_point, gs) ==> (eval_affine(
                m,
                args,
                slot_point,
                slot_fact_conclusion(kv, 0),
            ) matches Some(y) && y >= 0) && (eval_affine(
                m,
                args,
                slot_point,
                slot_fact_conclusion(kv, 1),
            ) matches Some(y) && y >= 0)
        }),
{
    hide(eval_linear);
    hide(eval_affine);
    hide(word_value);
    reveal(same_step_args_ok);
    reveal(step_facts_hold);
    reveal(slot_fact);
    let bs = seq![
        parameter_plus(kv.live_token_count_param, 0),
        parameter_plus(kv.live_request_count_param, 0),
        linear_sum(kv.pages_per_request, seq![]),
        linear_sum(positions_per_page(kv), seq![]),
    ];
    lemma_parameter_plus(args, slot_point, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, slot_point, kv.live_request_count_param, 0);
    lemma_lin0(args, slot_point, kv.pages_per_request);
    lemma_lin0(args, slot_point, positions_per_page(kv));
    assert(eval_linear(args, slot_point, bs[0]) == Some(args.ints[kv.live_token_count_param]));
    assert(eval_linear(args, slot_point, bs[1]) == Some(args.ints[kv.live_request_count_param]));
    assert(eval_linear(args, slot_point, bs[2]) == Some(kv.pages_per_request));
    assert(eval_linear(args, slot_point, bs[3]) == Some(positions_per_page(kv)));
    assert(in_box(args, slot_point, 4, bs));
    lemma_all_at(m, args, slot_fact(kv, 0), slot_point);
    lemma_all_at(m, args, slot_fact(kv, 1), slot_point);
}

/// The table and start facts at a request `s` and an entry `x` of the table: `query_start[s] >= 0`
/// and `0 <= block_table[x] < pages`.
proof fn lemma_table_facts_at(m: Mem, args: Args, kv: SameStepKvReadSpec, s: int, x: int)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        0 <= s < args.ints[kv.live_request_count_param],
        in_box(args, seq![x], 1, seq![kv.block_table_entry_bound]),
    ensures
        query_start_value(m, args, kv, s) matches Some(y) && y >= 0,
        block_table_value(m, args, kv, x) matches Some(y) && 0 <= y
            < args.ints[kv.page_count_param],
{
    reveal(same_step_args_ok);
    reveal(step_facts_hold);
    reveal(block_table_fact);
    reveal(query_start_fact);
    reveal(block_table_fact_conclusion);
    lemma_lin0(args, seq![s], kv.request_capacity);
    assert(eval_linear(args, seq![s], seq![linear_sum(kv.request_capacity, seq![])][0]) == Some(
        kv.request_capacity,
    ));
    assert(in_box(args, seq![s], 1, seq![linear_sum(kv.request_capacity, seq![])]));
    assert(guards_hold(m, args, seq![s], seq![]));
    assert(guards_hold(m, args, seq![x], seq![]));
    lemma_all_at(m, args, query_start_fact(kv), seq![s]);
    lemma_all_at(m, args, block_table_fact(kv, 0), seq![x]);
    lemma_all_at(m, args, block_table_fact(kv, 1), seq![x]);
    lemma_lin0(args, seq![s], 0);
    lemma_lin0(args, seq![x], 0);
    lemma_parameter_plus(args, seq![x], kv.page_count_param, -1);
    lemma_word_at_coordinate(m, args, seq![s], kv.query_start_offsets, 0, 0, WordKind::I32);
    lemma_word_at_coordinate(m, args, seq![x], kv.block_table, 0, 0, WordKind::I32);
    lemma_affine_one_word(m, args, seq![s], linear_sum(0, seq![]), 1, query_start_word(kv, 0, 0));
    lemma_affine_one_word(
        m,
        args,
        seq![x],
        linear_sum(0, seq![]),
        1,
        word_at_coordinate(kv.block_table, 0, 0, WordKind::I32),
    );
    lemma_affine_one_word(
        m,
        args,
        seq![x],
        parameter_plus(kv.page_count_param, -1),
        -1,
        word_at_coordinate(kv.block_table, 0, 0, WordKind::I32),
    );
}

/// The table and start facts at a request `s` and its page `p`: `query_start[s] >= 0` and
/// `0 <= block_table[pages_per_request * s + p] < pages`. Page `p` of request `s` is entry
/// `pages_per_request * s + p`, inside the table by its room (`block_table_has_room`).
pub(crate) proof fn lemma_block_table_facts(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    s: int,
    p: int,
)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        0 <= s < args.ints[kv.live_request_count_param],
        0 <= p < kv.pages_per_request,
    ensures
        query_start_value(m, args, kv, s) matches Some(y) && y >= 0,
        block_table_value(m, args, kv, kv.pages_per_request * s + p) matches Some(y) && 0 <= y
            < args.ints[kv.page_count_param],
{
    reveal(same_step_args_ok);
    reveal(block_table_has_room);
    reveal(is_block_table_entry);
    assert(is_block_table_entry(kv, args, s, p));
    lemma_table_facts_at(m, args, kv, s, kv.pages_per_request * s + p);
}

/// The words a slot-fact guard reads at a point `slot_point = (t, s, p, r)` in range have values:
/// `query_start[s]`, `query_start[s+1]`, `length[s]` and `released_pages[s]`.
proof fn lemma_words_at(m: Mem, args: Args, kv: SameStepKvReadSpec, slot_point: Point)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        slot_point.len() == 4,
        0 <= slot_point[0] < args.ints[kv.live_token_count_param],
        0 <= slot_point[1] < args.ints[kv.live_request_count_param],
        0 <= slot_point[2] < kv.pages_per_request,
        0 <= slot_point[3] < positions_per_page(kv),
    ensures
        query_start_value(m, args, kv, slot_point[1]) is Some,
        query_start_value(m, args, kv, slot_point[1] + 1) is Some,
        request_length_value(m, args, kv, slot_point[1]) is Some,
        released_pages_value(m, args, kv, slot_point[1]) is Some,
{
    reveal(same_step_args_ok);
    let a = slot_fact(kv, 0);
    lemma_slot_fact_holds(m, args, kv);
    lemma_slot_fact_fields(kv, 0);
    lemma_parameter_plus(args, slot_point, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, slot_point, kv.live_request_count_param, 0);
    lemma_lin0(args, slot_point, kv.pages_per_request);
    lemma_lin0(args, slot_point, positions_per_page(kv));
    lemma_in_box4(args, slot_point, a->AllHold_bounds);
    lemma_all_at(m, args, a, slot_point);
    lemma_defined4((m, args, slot_point), a->AllHold_guards);
    lemma_slot_fact_query_guards(m, args, kv, slot_point);
    lemma_slot_fact_position_upper(m, args, kv, slot_point);
    lemma_slot_fact_position_lower(m, args, kv, slot_point);
}

/// The words a slot-fact guard reads at `(t, s, 0, 0)` have values: `query_start[s]`,
/// `query_start[s+1]`, `length[s]` and `released_pages[s]`.
pub(crate) proof fn lemma_words_defined(m: Mem, args: Args, kv: SameStepKvReadSpec, t: int, s: int)
    requires
        same_step_args_ok(kv, args),
        step_facts_hold(m, args, kv),
        0 <= t < args.ints[kv.live_token_count_param],
        0 <= s < args.ints[kv.live_request_count_param],
    ensures
        query_start_value(m, args, kv, s) is Some,
        query_start_value(m, args, kv, s + 1) is Some,
        request_length_value(m, args, kv, s) is Some,
        released_pages_value(m, args, kv, s) is Some,
{
    reveal(same_step_args_ok);
    let v0 = seq![t, s, 0int, 0int];
    lemma_closing_place_in_page(kv, 0, 0);
    assert(v0.len() == 4 && v0[0] == t && v0[1] == s && v0[2] == 0 && v0[3] == 0);
    lemma_words_at(m, args, kv, v0);
}

/// The write's point of element `e` of token `a`, in row `r` of page `b`.
pub(crate) open spec fn kv_write_point(
    kv: SameStepKvReadSpec,
    a: int,
    e: int,
    b: int,
    r: int,
) -> Point {
    if kv.positions_per_stored_row == 1 {
        seq![a, 0, e, b, r]
    } else {
        seq![a, 0, e, 1 + kv.rows_per_page * b + r, b, r]
    }
}

/// The write's output at a point in range whose guards hold: it stores its element there. Every
/// position has a row.
proof fn lemma_write_unpacked(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    kv: SameStepKvReadSpec,
    write_point: Point,
)
    requires
        same_step_args_ok(kv, args),
        kv_write_holds(cx, m, args, names, env, kv),
        kv.positions_per_stored_row == 1 && write_point.len() == 5,
        0 <= write_point[0] < args.ints[kv.live_token_count_param],
        write_point[1] == 0,
        0 <= write_point[2] < kv.elements_per_row,
        0 <= write_point[3] < args.ints[kv.page_count_param],
        0 <= write_point[4] < kv.rows_per_page,
        token_slot_value(m, args, kv, write_point[0]) matches Some(y) && y == kv.rows_per_page
            * write_point[3] + write_point[4] && y >= 0,
    ensures
        stores_at(cx, m, args, names, kv_write_view(kv), kv_write_target(kv), env, write_point),
{
    reveal(same_step_args_ok);
    reveal(kv_write_holds);
    lemma_write_view_fields(kv);
    let write_view = kv_write_view(kv);
    lemma_parameter_plus(args, write_point, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, write_point, kv.page_count_param, 0);
    lemma_lin0(args, write_point, 1);
    lemma_lin0(args, write_point, kv.elements_per_row);
    lemma_lin0(args, write_point, kv.rows_per_page);
    lemma_in_box5(args, write_point, write_view.bounds);
    lemma_write_guards(m, args, kv, write_point);
    lemma_hold3((m, args, write_point), write_view.guards);
    lemma_stores_at(
        ReadContext { cx, args, names, env },
        m,
        write_view,
        kv_write_target(kv),
        write_point,
    );
}

/// The value of `pool_row_bound`: the stored rows of the pool, and one.
proof fn lemma_pool_row_bound(args: Args, pt: Point, kv: SameStepKvReadSpec)
    requires
        args.ints.contains_key(kv.page_count_param),
    ensures
        eval_linear(args, pt, pool_row_bound(kv)) == Some(
            1 + kv.rows_per_page * args.ints[kv.page_count_param],
        ),
{
    let l = pool_row_bound(kv);
    assert(l.terms[0] == (kv.rows_per_page, Var::Param(kv.page_count_param)));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(
        0 + kv.rows_per_page * args.ints[kv.page_count_param],
    ));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// The point of a packed write lies in its box.
proof fn lemma_packed_write_in_box(args: Args, kv: SameStepKvReadSpec, write_point: Point)
    requires
        same_step_args_ok(kv, args),
        kv.positions_per_stored_row != 1 && write_point.len() == 6,
        0 <= write_point[0] < args.ints[kv.live_token_count_param],
        write_point[1] == 0,
        0 <= write_point[2] < kv.elements_per_row,
        0 <= write_point[4] < args.ints[kv.page_count_param],
        0 <= write_point[5] < kv.rows_per_page,
        write_point[3] == 1 + kv.rows_per_page * write_point[4] + write_point[5],
    ensures
        in_box(args, write_point, kv_write_view(kv).rank, kv_write_view(kv).bounds),
{
    reveal(same_step_args_ok);
    reveal(kv_write_view);
    let bs = kv_write_view(kv).bounds;
    lemma_parameter_plus(args, write_point, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, write_point, kv.page_count_param, 0);
    lemma_pool_row_bound(args, write_point, kv);
    lemma_lin0(args, write_point, 1);
    lemma_lin0(args, write_point, kv.elements_per_row);
    lemma_lin0(args, write_point, kv.rows_per_page);
    vstd::arithmetic::mul::lemma_mul_nonnegative(kv.rows_per_page, write_point[4]);
    lemma_mul_inequality(write_point[4] + 1, args.ints[kv.page_count_param], kv.rows_per_page);
    vstd::arithmetic::mul::lemma_mul_is_commutative(write_point[4] + 1, kv.rows_per_page);
    vstd::arithmetic::mul::lemma_mul_is_commutative(
        args.ints[kv.page_count_param],
        kv.rows_per_page,
    );
    lemma_mul_is_distributive_add(kv.rows_per_page, write_point[4], 1);
    assert forall|k: int| 0 <= k < 6 implies match #[trigger] eval_linear(
        args,
        write_point,
        bs[k],
    ) {
        Some(b) => 0 <= write_point[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
}

/// The write's output at a point in range whose guards hold: it stores its element there. A row
/// stands for more than one position.
proof fn lemma_write_packed(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    kv: SameStepKvReadSpec,
    write_point: Point,
)
    requires
        same_step_args_ok(kv, args),
        kv_write_holds(cx, m, args, names, env, kv),
        kv.positions_per_stored_row != 1 && write_point.len() == 6,
        0 <= write_point[0] < args.ints[kv.live_token_count_param],
        write_point[1] == 0,
        0 <= write_point[2] < kv.elements_per_row,
        0 <= write_point[4] < args.ints[kv.page_count_param],
        0 <= write_point[5] < kv.rows_per_page,
        write_point[3] == 1 + kv.rows_per_page * write_point[4] + write_point[5],
        token_slot_value(m, args, kv, write_point[0]) == Some(
            closing_place(
                kv.positions_per_stored_row,
                kv.rows_per_page * write_point[4] + write_point[5],
            ),
        ),
    ensures
        stores_at(cx, m, args, names, kv_write_view(kv), kv_write_target(kv), env, write_point),
{
    reveal(kv_write_holds);
    let write_view = kv_write_view(kv);
    lemma_packed_write_in_box(args, kv, write_point);
    assert(0 < kv.positions_per_stored_row && 0 < kv.rows_per_page) by {
        reveal(same_step_args_ok);
    }
    assert(write_view.guards == packed_guards(
        token_slot_word(kv),
        kv.positions_per_stored_row,
        kv.rows_per_page,
    )) by {
        reveal(kv_write_view);
    }
    lemma_word_at_coordinate(m, args, write_point, kv.token_slot_table, 0, 0, WordKind::I64);
    vstd::arithmetic::mul::lemma_mul_nonnegative(kv.rows_per_page, write_point[4]);
    lemma_packed_stored(
        m,
        args,
        token_slot_word(kv),
        kv.positions_per_stored_row,
        kv.rows_per_page,
        write_point,
    );
    lemma_stores_at(
        ReadContext { cx, args, names, env },
        m,
        write_view,
        kv_write_target(kv),
        write_point,
    );
}

/// **The write stores a row at its token**: the slot of batch token `a` is the last position of row
/// `to.1` of page `to.0`.
pub(crate) proof fn lemma_write_stores_row(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    a: int,
    e: int,
    to: (int, int),
)
    requires
        same_step_args_ok(kv, h.args),
        kv_write_holds(h.cx, m, h.args, h.names, h.env, kv),
        0 <= a < h.args.ints[kv.live_token_count_param],
        0 <= e < kv.elements_per_row,
        0 <= to.0 < h.args.ints[kv.page_count_param],
        0 <= to.1 < kv.rows_per_page,
        token_slot_value(m, h.args, kv, a) == Some(
            closing_place(kv.positions_per_stored_row, kv.rows_per_page * to.0 + to.1),
        ),
    ensures
        stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            kv_write_view(kv),
            kv_write_target(kv),
            h.env,
            kv_write_point(kv, a, e, to.0, to.1),
        ),
{
    let (b, r) = to;
    let write_point = kv_write_point(kv, a, e, b, r);
    vstd::arithmetic::mul::lemma_mul_nonnegative(kv.rows_per_page, b);
    if kv.positions_per_stored_row == 1 {
        lemma_unpacked_row_is_position(kv, kv.rows_per_page * b + r);
        lemma_write_unpacked(h.cx, m, h.args, h.names, h.env, kv, write_point);
    } else {
        lemma_write_packed(h.cx, m, h.args, h.names, h.env, kv, write_point);
    }
}

/// Two guards each with a value at least 0 hold.
pub(crate) proof fn lemma_hold2(m: Mem, args: Args, pt: Point, g0: Affine, g1: Affine)
    requires
        eval_affine(m, args, pt, g0) matches Some(y) && y >= 0,
        eval_affine(m, args, pt, g1) matches Some(y) && y >= 0,
    ensures
        guards_hold(m, args, pt, seq![g0, g1]),
{
    hide(eval_affine);
    let gs = seq![g0, g1];
    assert forall|k: int| 0 <= k < gs.len() implies match #[trigger] eval_affine(
        m,
        args,
        pt,
        gs[k],
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(k == 0 || k == 1);
    }
}

/// The link's guards at `(t', s)` with `query_start[s] <= t' < query_start[s+1]`.
proof fn lemma_link_guards(m: Mem, args: Args, kv: SameStepKvReadSpec, a: int, s: int)
    requires
        query_start_value(m, args, kv, s) matches Some(t0) && a - t0 >= 0,
        query_start_value(m, args, kv, s + 1) matches Some(t1) && t1 - 1 - a >= 0,
    ensures
        guards_hold(m, args, seq![a, s], token_position_link(kv).guards),
{
    hide(eval_affine);
    let link_point = seq![a, s];
    lemma_slot_fact_query_guards(m, args, kv, link_point);
    lemma_hold2(
        m,
        args,
        link_point,
        slot_fact_guard_query_start(kv),
        slot_fact_guard_query_end(kv),
    );
    assert(token_position_link(kv).guards == seq![
        slot_fact_guard_query_start(kv),
        slot_fact_guard_query_end(kv),
    ]) by {
        reveal(token_position_link);
    }
}

/// The link at `(t', s)` with `query_start[s] <= t' < query_start[s+1]`: `(-2, t')` and
/// `(s, length[s] - query_start[s+1] + t')` name one step.
pub(crate) proof fn lemma_link_at(
    m: Mem,
    args: Args,
    names: Names,
    kv: SameStepKvReadSpec,
    a: int,
    s: int,
)
    requires
        same_step_args_ok(kv, args),
        link_holds(token_position_link(kv), m, args, names),
        0 <= a < args.ints[kv.live_token_count_param],
        0 <= s < args.ints[kv.live_request_count_param],
        query_start_value(m, args, kv, s) matches Some(t0) && a - t0 >= 0,
        query_start_value(m, args, kv, s + 1) matches Some(t1) && t1 - 1 - a >= 0,
        request_length_value(m, args, kv, s) is Some,
    ensures
        ({
            let k1 = ItemKey { group: -2, index: a };
            let k2 = ItemKey {
                group: s,
                index: a + request_length_value(m, args, kv, s)->Some_0 - query_start_value(
                    m,
                    args,
                    kv,
                    s + 1,
                )->Some_0,
            };
            names.contains_key(k1) ==> names.contains_key(k2) && names[k2] == names[k1]
        }),
{
    lemma_params_defined(kv, args);
    reveal(token_position_link);
    reveal(link_holds);
    reveal(link_at);
    let l = token_position_link(kv);
    let link_point = seq![a, s];
    lemma_parameter_plus(args, link_point, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, link_point, kv.live_request_count_param, 0);
    assert(eval_linear(args, link_point, l.bounds[0]) == Some(
        args.ints[kv.live_token_count_param],
    ));
    assert(eval_linear(args, link_point, l.bounds[1]) == Some(
        args.ints[kv.live_request_count_param],
    ));
    assert(in_box(args, link_point, l.bounds.len(), l.bounds));
    lemma_link_guards(m, args, kv, a, s);
    lemma_constant_key(m, args, link_point, -2);
    lemma_coordinate_key(m, args, link_point, 0);
    lemma_coordinate_key(m, args, link_point, 1);
    lemma_batch_token_position(m, args, kv, link_point);
    assert(link_at(l, m, args, names, link_point));
}

/// One cell at two points with one offset reads the same bytes.
proof fn lemma_same_cell_value(m: Mem, args: Args, p1: Point, c1: Cell, p2: Point, c2: Cell)
    requires
        c1.buffer == c2.buffer,
        c1.dtype == c2.dtype,
        eval_affine(m, args, p1, c1.offset) == eval_affine(m, args, p2, c2.offset),
    ensures
        cell_value(m, args, p1, c1) == cell_value(m, args, p2, c2),
{
}

/// One cell at two points with one address reads one scalar.
pub(crate) proof fn lemma_same_scalar(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v1: View,
    p1: Point,
    v2: View,
    p2: Point,
)
    requires
        v1.cells.len() == 1,
        v2.cells.len() == 1,
        v1.codec == v2.codec,
        v1.lane == linear_sum(0, seq![]),
        v2.lane == linear_sum(0, seq![]),
        v1.cells[0].buffer == v2.cells[0].buffer,
        v1.cells[0].dtype == v2.cells[0].dtype,
        eval_affine(m, args, p1, v1.cells[0].offset) == eval_affine(
            m,
            args,
            p2,
            v2.cells[0].offset,
        ),
    ensures
        view_scalar(cx, m, args, v1, p1) == view_scalar(cx, m, args, v2, p2),
{
    hide(cell_value);
    hide(eval_linear);
    hide(eval_affine);
    lemma_lin0(args, p1, 0);
    lemma_lin0(args, p2, 0);
    lemma_same_cell_value(m, args, p1, v1.cells[0], p2, v2.cells[0]);
    let s1 = Seq::new(v1.cells.len(), |k: int| cell_value(m, args, p1, v1.cells[k]).unwrap());
    let s2 = Seq::new(v2.cells.len(), |k: int| cell_value(m, args, p2, v2.cells[k]).unwrap());
    assert(s1 =~= s2);
}

/// The read's element at `pt` is the write's at `write_point`: one value and element, one cell.
proof fn lemma_read_has_written_element(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    read_target: TargetName,
    pt: Point,
    write_point: Point,
)
    requires
        is_read_target(kv, read_target),
        pt.len() == 6,
        write_point.len() == page_dim(kv.positions_per_stored_row) + 2,
        write_point[2] == pt[2],
        write_point[page_dim(kv.positions_per_stored_row) as int + 1] == pt[5],
        block_table_value(m, h.args, kv, kv.pages_per_request * pt[3] + pt[4]) == Some(
            write_point[page_dim(kv.positions_per_stored_row) as int],
        ),
        h.names.contains_key(ItemKey { group: -2, index: write_point[0] }) ==> h.names.contains_key(
            ItemKey { group: pt[3], index: closing_place(kv.positions_per_stored_row, pt[1]) },
        ) && h.names[(ItemKey {
            group: pt[3],
            index: closing_place(kv.positions_per_stored_row, pt[1]),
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
        stores_at(h.cx, m, h.args, h.names, same_step_read_view(kv), read_target, h.env, pt),
{
    reveal(is_read_target);
    reveal(same_step_read_view);
    reveal(kv_write_view);
    lemma_read_and_write_cells(m, h.args, kv, pt, write_point);
    lemma_same_scalar(h.cx, m, h.args, same_step_read_view(kv), pt, kv_write_view(kv), write_point);
    lemma_coordinate_key(m, h.args, pt, 3);
    lemma_closing_place_key(m, h.args, pt, kv, 1);
    lemma_coordinate_key(m, h.args, pt, 2);
    lemma_constant_key(m, h.args, write_point, -2);
    lemma_coordinate_key(m, h.args, write_point, 0);
    lemma_coordinate_key(m, h.args, write_point, 2);
    assert(target_id(m, h.args, h.names, read_target, pt) == target_id(
        m,
        h.args,
        h.names,
        kv_write_target(kv),
        write_point,
    ));
}

/// The count of readable rows of a live batch token `t` has a value. Where `t` is a token of
/// request `s`, the positions of that many stored rows are not past the token's own.
proof fn lemma_readable_rows_at(m: Mem, args: Args, kv: SameStepKvReadSpec, t: int, s: int)
    requires
        same_step_args_ok(kv, args),
        readable_rows_facts_hold(m, args, kv),
        0 <= t < args.ints[kv.live_token_count_param],
        0 <= s < args.ints[kv.live_request_count_param],
        query_start_value(m, args, kv, s) is Some && query_start_value(m, args, kv, s + 1) is Some
            && request_length_value(m, args, kv, s) is Some,
    ensures
        readable_rows_value(m, args, kv, t) is Some,
        kv.readable_row_counts is Some && t - query_start_value(m, args, kv, s)->Some_0 >= 0
            && query_start_value(m, args, kv, s + 1)->Some_0 - 1 - t >= 0
            ==> kv.positions_per_stored_row * readable_rows_value(m, args, kv, t)->Some_0
            <= request_length_value(m, args, kv, s)->Some_0 - query_start_value(
            m,
            args,
            kv,
            s + 1,
        )->Some_0 + t + 1,
{
    if let Some(w) = kv.readable_row_counts {
        lemma_params_defined(kv, args);
        lemma_readable_rows_defined(m, args, kv, w, t);
        let slot_point = seq![t, s];
        lemma_slot_fact_query_guards(m, args, kv, slot_point);
        if t - query_start_value(m, args, kv, s)->Some_0 >= 0 && query_start_value(
            m,
            args,
            kv,
            s + 1,
        )->Some_0 - 1 - t >= 0 {
            lemma_readable_rows_fact_at(m, args, kv, w, slot_point);
            lemma_readable_rows_conclusion(m, args, kv, w, slot_point);
            lemma_mul_unary_negation(
                kv.positions_per_stored_row,
                readable_rows_value(m, args, kv, t)->Some_0,
            );
        }
    }
}

/// The fact that a word of each batch token is 0 or more gives it a value at each live one.
proof fn lemma_readable_rows_defined(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    w: ReleasedPageCounts,
    t: int,
)
    requires
        args.ints.contains_key(kv.live_token_count_param) && 0 <= t
            < args.ints[kv.live_token_count_param],
        int_fact_holds(m, args, window_start_fact(kv, w)),
    ensures
        first_page(m, args, Some(w), t) is Some,
{
    reveal(window_start_fact);
    let (p, l) = (seq![t], linear_sum(0, seq![]));
    lemma_parameter_plus(args, p, kv.live_token_count_param, 0);
    assert(in_box(args, p, 1, seq![parameter_plus(kv.live_token_count_param, 0)]));
    assert(guards_hold(m, args, p, seq![]));
    lemma_all_at(m, args, window_start_fact(kv, w), p);
    lemma_lin0(args, p, 0);
    lemma_aff_w0(m, args, p, l);
    lemma_left_words(m, args, p, affine_sum(l, seq![]), Some(w), 1, 0);
    assert(Seq::<(int, Word)>::empty() + left_words(Some(w), 1, 0) =~= left_words(Some(w), 1, 0));
}

/// `readable_rows_fact` at a batch token of a request: its conclusion holds.
proof fn lemma_readable_rows_fact_at(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    w: ReleasedPageCounts,
    slot_point: Point,
)
    requires
        args.ints.contains_key(kv.live_token_count_param) && args.ints.contains_key(
            kv.live_request_count_param,
        ),
        int_fact_holds(m, args, readable_rows_fact(kv, w)),
        slot_point.len() == 2 && 0 <= slot_point[0] < args.ints[kv.live_token_count_param] && 0
            <= slot_point[1] < args.ints[kv.live_request_count_param],
        eval_affine(m, args, slot_point, slot_fact_guard_query_start(kv)) matches Some(y) && y >= 0,
        eval_affine(m, args, slot_point, slot_fact_guard_query_end(kv)) matches Some(y) && y >= 0,
    ensures
        eval_affine(m, args, slot_point, readable_rows_conclusion(kv, w)) matches Some(y) && y >= 0,
{
    hide(eval_affine);
    hide(eval_linear);
    hide(word_value);
    reveal(readable_rows_fact);
    let (bs, gs) = (
        seq![
            parameter_plus(kv.live_token_count_param, 0),
            parameter_plus(kv.live_request_count_param, 0),
        ],
        seq![slot_fact_guard_query_start(kv), slot_fact_guard_query_end(kv)],
    );
    lemma_parameter_plus(args, slot_point, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, slot_point, kv.live_request_count_param, 0);
    assert(eval_linear(args, slot_point, bs[0]) == Some(args.ints[kv.live_token_count_param])
        && eval_linear(args, slot_point, bs[1]) == Some(args.ints[kv.live_request_count_param]));
    assert(in_box(args, slot_point, 2, bs));
    assert(guards_hold(m, args, slot_point, gs)) by {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            slot_point,
            gs[k],
        ) matches Some(g) && g >= 0) by {
            assert(k == 0 || k == 1);
        }
    }
    lemma_all_at(m, args, readable_rows_fact(kv, w), slot_point);
}

/// The value of the conclusion of `readable_rows_fact`.
proof fn lemma_readable_rows_conclusion(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    w: ReleasedPageCounts,
    slot_point: Point,
)
    requires
        slot_point.len() == 2,
        request_length_value(m, args, kv, slot_point[1]) is Some && query_start_value(
            m,
            args,
            kv,
            slot_point[1] + 1,
        ) is Some && first_page(m, args, Some(w), slot_point[0]) is Some,
    ensures
        eval_affine(m, args, slot_point, readable_rows_conclusion(kv, w)) == Some(
            1 + slot_point[0] + request_length_value(m, args, kv, slot_point[1])->Some_0
                - query_start_value(m, args, kv, slot_point[1] + 1)->Some_0 + (
            -kv.positions_per_stored_row) * first_page(m, args, Some(w), slot_point[0])->Some_0,
        ),
{
    hide(word_value);
    reveal(readable_rows_conclusion);
    let (l, two) = (
        linear_sum(1, seq![(1, coordinate_var(0))]),
        (request_length_word(kv, 1), query_start_word(kv, 1, 1)),
    );
    lemma_word_at_coordinate(m, args, slot_point, kv.request_length_table, 0, 1, WordKind::I32);
    lemma_word_at_coordinate(m, args, slot_point, kv.query_start_offsets, 1, 1, WordKind::I32);
    lemma_linear_one_coordinate(args, slot_point, 1, 1, 0);
    lemma_affine_two_words((m, args, slot_point), l, 1, -1, two);
    lemma_left_words(
        m,
        args,
        slot_point,
        affine_sum(l, seq![(1int, two.0), (-1int, two.1)]),
        Some(w),
        -kv.positions_per_stored_row,
        0,
    );
}

/// The read's six guards at a point of its box: they evaluate. Where they hold, the point is row
/// `j = rows_per_page * (p + released_pages[s]) + r`, whose position request `s` got in this step:
/// one not past the position of token `t`, or a row below the token's count of readable rows.
proof fn lemma_read_guards_say(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
        query_start_value(m, args, kv, pt[3]) is Some,
        query_start_value(m, args, kv, pt[3] + 1) is Some,
        request_length_value(m, args, kv, pt[3]) is Some,
        released_pages_value(m, args, kv, pt[3]) is Some,
        readable_rows_value(m, args, kv, pt[0]) is Some,
    ensures
        ({
            let gs = same_step_read_view(kv).guards;
            let (t, j, s) = (pt[0], pt[1], pt[3]);
            let t0 = query_start_value(m, args, kv, s)->Some_0;
            let t1 = query_start_value(m, args, kv, s + 1)->Some_0;
            let length = request_length_value(m, args, kv, s)->Some_0;
            &&& guards_defined(m, args, pt, gs)
            &&& guards_hold(m, args, pt, gs) ==> t - t0 >= 0 && t1 - 1 - t >= 0 && j
                == kv.rows_per_page * (pt[4] + released_pages_value(m, args, kv, s)->Some_0) + pt[5]
                && closing_place(kv.positions_per_stored_row, j) - length + t1 - t0 >= 0
            &&& guards_hold(m, args, pt, gs) ==> if kv.readable_row_counts is None {
                t - closing_place(kv.positions_per_stored_row, j) + length - t1 >= 0
            } else {
                readable_rows_value(m, args, kv, t)->Some_0 - 1 - j >= 0
            }
        }),
{
    lemma_read_query_guards(m, args, kv, pt);
    lemma_read_causal_guard(m, args, kv, pt);
    lemma_read_row_guards(m, args, kv, pt);
    lemma_read_same_step_guard(m, args, kv, pt);
    lemma_read_view_fields(kv);
    lemma_guards6((m, args, pt), same_step_read_view(kv).guards);
}

/// A row below the count of a batch token has a position not past the token's own.
proof fn lemma_readable_row_is_past(kv: SameStepKvReadSpec, j: int, count: int, own: int)
    requires
        0 < kv.positions_per_stored_row,
        j + 1 <= count,
        kv.positions_per_stored_row * count <= own,
    ensures
        closing_place(kv.positions_per_stored_row, j) + 1 <= own,
{
    lemma_mul_inequality(j + 1, count, kv.positions_per_stored_row);
    lemma_mul_is_distributive_add(kv.positions_per_stored_row, j, 1);
    lemma_mul_is_commutative(kv.positions_per_stored_row, j + 1);
    lemma_mul_is_commutative(kv.positions_per_stored_row, count);
}

/// The element of a stored row at the read's point, from the write of token `at.0`, whose slot is
/// the last position of the row in page `at.1`.
proof fn lemma_read_stores_written_row(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    read_target: TargetName,
    pt: Point,
    at: (int, int),
)
    requires
        same_step_args_ok(kv, h.args),
        is_read_target(kv, read_target),
        kv_write_holds(h.cx, m, h.args, h.names, h.env, kv),
        link_holds(token_position_link(kv), m, h.args, h.names),
        pt.len() == 6,
        0 <= pt[2] < kv.elements_per_row && 0 <= pt[3] < h.args.ints[kv.live_request_count_param]
            && 0 <= pt[5] < kv.rows_per_page,
        0 <= at.0 < h.args.ints[kv.live_token_count_param] && 0 <= at.1
            < h.args.ints[kv.page_count_param],
        block_table_value(m, h.args, kv, kv.pages_per_request * pt[3] + pt[4]) == Some(at.1),
        token_slot_value(m, h.args, kv, at.0) == Some(
            closing_place(kv.positions_per_stored_row, kv.rows_per_page * at.1 + pt[5]),
        ),
        query_start_value(m, h.args, kv, pt[3]) matches Some(t0) && at.0 - t0 >= 0,
        query_start_value(m, h.args, kv, pt[3] + 1) matches Some(t1) && t1 - 1 - at.0 >= 0,
        request_length_value(m, h.args, kv, pt[3]) matches Some(length) && at.0 == closing_place(
            kv.positions_per_stored_row,
            pt[1],
        ) - length + query_start_value(m, h.args, kv, pt[3] + 1)->Some_0,
    ensures
        stores_at(h.cx, m, h.args, h.names, same_step_read_view(kv), read_target, h.env, pt),
{
    hide(stores_at);
    let (a, b) = at;
    let write_point = kv_write_point(kv, a, pt[2], b, pt[5]);
    lemma_write_stores_row(h, m, kv, a, pt[2], (b, pt[5]));
    lemma_link_at(m, h.args, h.names, kv, a, pt[3]);
    lemma_read_has_written_element(h, m, kv, read_target, pt, write_point);
}

/// A row `j` of request `s` that batch token `t` reads, with position
/// `x = closing_place(j) >= old_length(s)`, holds the element the write stored for token
/// `x - length[s] + query_start[s+1]`.
proof fn lemma_read_row_written(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    read_target: TargetName,
    pt: Point,
)
    requires
        same_step_args_ok(kv, h.args),
        is_read_target(kv, read_target),
        kv_write_holds(h.cx, m, h.args, h.names, h.env, kv),
        step_facts_hold(m, h.args, kv),
        link_holds(token_position_link(kv), m, h.args, h.names),
        pt.len() == 6,
        0 <= pt[0] < h.args.ints[kv.live_token_count_param],
        0 <= pt[2] < kv.elements_per_row,
        0 <= pt[3] < h.args.ints[kv.live_request_count_param],
        0 <= pt[4] < kv.pages_per_request,
        0 <= pt[5] < kv.rows_per_page,
        query_start_value(m, h.args, kv, pt[3]) matches Some(t0) && pt[0] - t0 >= 0,
        query_start_value(m, h.args, kv, pt[3] + 1) matches Some(t1) && t1 - 1 - pt[0] >= 0,
        request_length_value(m, h.args, kv, pt[3]) matches Some(length) && pt[0] - closing_place(
            kv.positions_per_stored_row,
            pt[1],
        ) + length - query_start_value(m, h.args, kv, pt[3] + 1)->Some_0 >= 0 && closing_place(
            kv.positions_per_stored_row,
            pt[1],
        ) - length + query_start_value(m, h.args, kv, pt[3] + 1)->Some_0 - query_start_value(
            m,
            h.args,
            kv,
            pt[3],
        )->Some_0 >= 0,
        released_pages_value(m, h.args, kv, pt[3]) matches Some(y) && pt[1] == kv.rows_per_page * (
        pt[4] + y) + pt[5],
    ensures
        stores_at(h.cx, m, h.args, h.names, same_step_read_view(kv), read_target, h.env, pt),
{
    reveal(same_step_args_ok);
    let (j, s, p, r) = (pt[1], pt[3], pt[4], pt[5]);
    let a = closing_place(kv.positions_per_stored_row, j) - request_length_value(
        m,
        h.args,
        kv,
        s,
    )->Some_0 + query_start_value(m, h.args, kv, s + 1)->Some_0;
    lemma_block_table_facts(m, h.args, kv, s, p);
    lemma_slot_of_stored_row(m, h.args, kv, seq![a, s, p, r]);
    lemma_read_stores_written_row(
        h,
        m,
        kv,
        read_target,
        pt,
        (a, block_table_value(m, h.args, kv, kv.pages_per_request * s + p)->Some_0),
    );
}

/// **One point of the same-step rows**: its guards evaluate, and where they hold it stores the
/// element the write stored for its token.
proof fn lemma_read_point_stored(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    read_target: TargetName,
    pt: Point,
)
    requires
        same_step_args_ok(kv, h.args),
        is_read_target(kv, read_target),
        kv_write_holds(h.cx, m, h.args, h.names, h.env, kv),
        step_facts_hold(m, h.args, kv),
        readable_rows_facts_hold(m, h.args, kv),
        link_holds(token_position_link(kv), m, h.args, h.names),
        in_box(h.args, pt, same_step_read_view(kv).rank, same_step_read_view(kv).bounds),
    ensures
        guards_defined(m, h.args, pt, same_step_read_view(kv).guards),
        guards_hold(m, h.args, pt, same_step_read_view(kv).guards) ==> stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            same_step_read_view(kv),
            read_target,
            h.env,
            pt,
        ),
{
    reveal(same_step_args_ok);
    reveal(is_read_target);
    lemma_read_point_in_range(h.args, kv, pt);
    lemma_words_defined(m, h.args, kv, pt[0], pt[3]);
    lemma_readable_rows_at(m, h.args, kv, pt[0], pt[3]);
    lemma_read_guards_say(m, h.args, kv, pt);
    if guards_hold(m, h.args, pt, same_step_read_view(kv).guards) {
        if kv.readable_row_counts is Some {
            let own = request_length_value(m, h.args, kv, pt[3])->Some_0 - query_start_value(
                m,
                h.args,
                kv,
                pt[3] + 1,
            )->Some_0 + pt[0] + 1;
            lemma_readable_row_is_past(
                kv,
                pt[1],
                readable_rows_value(m, h.args, kv, pt[0])->Some_0,
                own,
            );
        }
        lemma_read_row_written(h, m, kv, read_target, pt);
    }
}

/// **The same-step rows of a paged read**, at one memory: the KV write's output, the slot and table
/// facts, the facts on the count of readable rows, if there is one, and the record's link give the
/// read sliced to the rows this step wrote. Where the cache stores one row for `k` positions, a row
/// whose last position is of this step lies where the batch token at that position wrote it.
pub proof fn lemma_same_step_kv_read(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    kv: SameStepKvReadSpec,
    read_target: TargetName,
)
    requires
        same_step_args_ok(kv, args),
        is_read_target(kv, read_target),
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
        readable_rows_facts_hold(m, args, kv),
        link_holds(token_position_link(kv), m, args, names),
    ensures
        holds(
            cx,
            m,
            args,
            names,
            MemAssert::Stores { view: same_step_read_view(kv), target: read_target },
            env,
        ),
{
    reveal(same_step_args_ok);
    reveal(is_read_target);
    reveal(step_facts_hold);
    reveal(kv_write_holds);
    let read_view = same_step_read_view(kv);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, read_view.rank, read_view.bounds) implies guards_defined(
        m,
        args,
        pt,
        read_view.guards,
    ) && (guards_hold(m, args, pt, read_view.guards) ==> stores_at(
        cx,
        m,
        args,
        names,
        read_view,
        read_target,
        env,
        pt,
    )) by {
        lemma_read_point_stored(ReadContext { cx, args, names, env }, m, kv, read_target, pt);
    }
}

} // verus!

//! That the guards and the cells of two reads agree where the read starts later in the window,
//! member by member.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
#[cfg(verus_keep_ghost)]
use super::{
    WindowedKvRead, guard_or_complement, guard_place_by_member, guards_by_member,
    guards_by_position, guards_defined_at_zero, listed_positions_fact, listed_positions_value,
    old_length_cut, old_length_cut_by_member, point_by_position, read_box, request_length_fact,
    same_value, slices_of_both_reads, table_words_defined, window_args_ok, window_guard_causal,
    window_guard_listed, window_guard_row_lower, window_guard_row_upper, window_names_match,
    window_read_view, window_start_fact, window_start_value,
};
#[cfg(verus_keep_ghost)]
use super::moves::{
    lemma_cut_moves, lemma_facts_say, lemma_listed_guard_defined, lemma_listed_positions_defined,
    lemma_own_moves, lemma_page_moves, lemma_position_slice, lemma_read_box_says,
    lemma_six_coordinates, lemma_window_view_slice,
};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::{*, View};
use coral_spec::execution::plan_verifier::*;
use crate::entry_page::*;
use crate::reach_values::*;
use crate::same_step_kv_read::*;
use crate::same_step_kv_read_check::*;
use crate::same_step_kv_read_proof::*;
use crate::values_pieces::*;
use super::WindowedReadTables;
use vstd::prelude::*;

verus! {

/// Six guards that each have a value 0 or more hold.
pub(super) proof fn lemma_hold6(at: (Mem, Args, Point), gs: Seq<Affine>)
    requires
        gs.len() == 6,
        forall|k: int|
            0 <= k < 6 ==> (#[trigger] eval_affine(at.0, at.1, at.2, gs[k]) matches Some(v) && v
                >= 0),
    ensures
        guards_hold(at.0, at.1, at.2, gs),
{
}

/// Of six guards that all have a value, the first two and the fourth have one.
proof fn lemma_three_defined(
    at: (Mem, Args, Point),
    g: (Affine, Affine, Affine),
    r: (Affine, Affine, Affine),
)
    requires
        guards_defined(at.0, at.1, at.2, seq![g.0, g.1, g.2, r.0, r.1, r.2]),
    ensures
        eval_affine(at.0, at.1, at.2, g.0) is Some && eval_affine(at.0, at.1, at.2, g.1) is Some,
        eval_affine(at.0, at.1, at.2, r.0) is Some,
{
    let gs = seq![g.0, g.1, g.2, r.0, r.1, r.2];
    assert(gs[0] == g.0 && gs[1] == g.1 && gs[3] == r.0);
}

/// At position 0 the point is in the box, and three of its guards have a value.
pub(super) proof fn lemma_zero_says(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    b: int,
    g: Affine,
    pt: Point,
)
    requires
        window_args_ok(kv, b, args) && guards_defined_at_zero(m, args, kv, g, pt),
    ensures
        pt.len() == 6 && 0 <= pt[0] < args.ints[kv.live_token_count_param] && 0 <= pt[3]
            < args.ints[kv.live_request_count_param],
        eval_affine(m, args, pt.update(1, 0), read_guard_query_start(kv)) is Some,
        eval_affine(m, args, pt.update(1, 0), read_guard_query_end(kv)) is Some,
        eval_affine(m, args, pt.update(1, 0), read_guard_row_lower(kv)) is Some,
{
    reveal(guards_defined_at_zero);
    let q = pt.update(1, 0);
    lemma_read_box_says(args, kv, kv.max_rows_per_request, q);
    lemma_three_defined(
        (m, args, q),
        (read_guard_query_start(kv), read_guard_query_end(kv), read_guard_causal(kv)),
        (read_guard_row_lower(kv), read_guard_row_upper(kv), g),
    );
}

/// Where those guards have a value, the words that they load are there.
pub(super) proof fn lemma_guard_words_there(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
        eval_affine(m, args, pt, read_guard_query_start(kv)) is Some,
        eval_affine(m, args, pt, read_guard_query_end(kv)) is Some,
        eval_affine(m, args, pt, read_guard_row_lower(kv)) is Some,
    ensures
        query_start_value(m, args, kv, pt[3]) is Some && query_start_value(
            m,
            args,
            kv,
            pt[3] + 1,
        ) is Some && released_pages_value(m, args, kv, pt[3]) is Some,
{
    lemma_read_query_guards(m, args, kv, pt);
    lemma_read_row_guards(m, args, kv, pt);
}

/// The words of the token and the request are there: the read by position has guards at position 0,
/// and they load the same words.
pub(super) proof fn lemma_table_words_defined(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    ws: WindowedReadTables,
    b: int,
    g: Affine,
    pt: Point,
)
    requires
        window_args_ok(kv, b, args),
        int_fact_holds(m, args, listed_positions_fact(kv, ws.listed)) && int_fact_holds(
            m,
            args,
            window_start_fact(kv, ws.low),
        ) && int_fact_holds(m, args, request_length_fact(kv, b)),
        guards_defined_at_zero(m, args, kv, g, pt),
    ensures
        table_words_defined(m, args, kv, ws.low, pt),
        listed_positions_value(m, args, ws.listed, pt[3]) is Some,
        window_start_value(m, args, ws.low, pt[0])->Some_0 >= 0,
        request_length_value(m, args, kv, pt[3])->Some_0 <= kv.max_rows_per_request,
{
    lemma_zero_says(m, args, kv, b, g, pt);
    lemma_guard_words_there(m, args, kv, pt.update(1, 0));
    lemma_listed_positions_defined(m, args, kv, ws.listed, pt[3]);
    lemma_facts_say(m, args, kv, ws.low, b, pt[0], pt[3]);
}

/// The value of the cell's offset.
pub(super) proof fn lemma_cell_at(m: Mem, args: Args, kv: SameStepKvReadSpec, pt: Point)
    requires
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, read_cell_offset(kv)) == match block_table_value(
            m,
            args,
            kv,
            kv.pages_per_request * pt[3] + pt[4],
        ) {
            Some(b) => Some(
                kv.base_byte_offset + kv.cached_position_bytes * pt[5] + kv.cell_type.width as int
                    * pt[2] + kv.page_bytes * b,
            ),
            None => None::<int>,
        },
{
    reveal(read_cell_offset);
    let w = kv.cell_type.width as int;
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
}

/// The cell of an element does not depend on coordinate 1.
pub(super) proof fn lemma_cell_stays(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    pt: Point,
    q: Point,
)
    requires
        pt.len() == 6 && q.len() == 6,
        q[2] == pt[2] && q[3] == pt[3] && q[4] == pt[4] && q[5] == pt[5],
    ensures
        eval_affine(m, args, pt, read_cell_offset(kv)) == eval_affine(
            m,
            args,
            q,
            read_cell_offset(kv),
        ),
{
    lemma_cell_at(m, args, kv, pt);
    lemma_cell_at(m, args, kv, q);
}

/// Member `pt[1]` and the moved point have one name.
pub(super) proof fn lemma_name_moves(
    m: Mem,
    args: Args,
    names: Names,
    low: ReleasedPageCounts,
    ts: (TargetName, TargetName),
    pt: Point,
)
    requires
        pt.len() == 6,
        window_start_value(m, args, low, pt[0]) is Some,
        window_names_match(low, ts.0, ts.1),
    ensures
        target_id(m, args, names, ts.0, pt) == target_id(
            m,
            args,
            names,
            ts.1,
            point_by_position(m, args, low, pt),
        ),
{
    let q = point_by_position(m, args, low, pt);
    reveal(window_names_match);
    lemma_coordinate_key(m, args, pt, 3);
    lemma_coordinate_key(m, args, q, 3);
    lemma_coordinate_key(m, args, pt, 2);
    lemma_coordinate_key(m, args, q, 2);
    lemma_coordinate_key(m, args, pt, 1);
    lemma_coordinate_key(m, args, q, 1);
    lemma_left_words(
        m,
        args,
        pt,
        affine_sum(linear_sum(0, seq![(1, coordinate_var(1))]), seq![]),
        Some(low),
        1,
        0,
    );
    assert(Seq::<(int, Word)>::empty() + left_words(Some(low), 1, 0) =~= left_words(
        Some(low),
        1,
        0,
    ));
}

/// The element by member at `pt` is the element by position at the moved point.
pub(super) proof fn lemma_element_moves(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    vs: (View, View),
    ts: (TargetName, TargetName),
    pt: Point,
)
    requires
        table_words_defined(m, h.args, kv, low, pt),
        window_names_match(low, ts.0, ts.1),
        vs.0.cells == seq![
            Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type },
        ] && vs.1.cells == vs.0.cells,
        vs.0.codec == vs.1.codec && vs.0.lane == linear_sum(0, seq![]) && vs.1.lane == linear_sum(
            0,
            seq![],
        ),
        stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            vs.1,
            ts.1,
            h.env,
            point_by_position(m, h.args, low, pt),
        ),
    ensures
        stores_at(h.cx, m, h.args, h.names, vs.0, ts.0, h.env, pt),
{
    let q = point_by_position(m, h.args, low, pt);
    lemma_cell_stays(m, h.args, kv, pt, q);
    lemma_same_scalar(h.cx, m, h.args, vs.0, pt, vs.1, q);
    lemma_name_moves(m, h.args, h.names, low, ts, pt);
}

/// Seven guards, of which all but guard 5 have the values of six others at another point: they are
/// defined where guard 5 is, and where they hold, so do the six.
pub(super) proof fn lemma_six_alike(
    m: Mem,
    args: Args,
    pt: Point,
    q: Point,
    ga: Seq<Affine>,
    gx: Seq<Affine>,
)
    requires
        ga.len() == 7 && gx.len() == 6,
        forall|k: int|
            0 <= k < 6 ==> #[trigger] same_value(
                m,
                args,
                pt,
                q,
                ga[guard_place_by_member(k)],
                gx[k],
            ),
        eval_affine(m, args, pt, ga[5]) is Some,
    ensures
        guards_defined(m, args, pt, ga),
        guards_hold(m, args, pt, ga) ==> guards_hold(m, args, q, gx),
{
    reveal(same_value);
    assert forall|k: int| 0 <= k < ga.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        ga[k],
    )) is Some by {
        if k != 5 {
            let j = if k == 6 {
                5
            } else {
                k
            };
            assert(guard_place_by_member(j) == k && same_value(
                m,
                args,
                pt,
                q,
                ga[guard_place_by_member(j)],
                gx[j],
            ));
        }
    }
    if guards_hold(m, args, pt, ga) {
        assert forall|k: int| 0 <= k < 6 implies (#[trigger] eval_affine(
            m,
            args,
            q,
            gx[k],
        ) matches Some(v) && v >= 0) by {
            assert(same_value(m, args, pt, q, ga[guard_place_by_member(k)], gx[k]));
            assert(eval_affine(m, args, pt, ga[guard_place_by_member(k)]) matches Some(v) && v
                >= 0);
        }
        lemma_hold6((m, args, q), gx);
    }
}

/// The guards by member at `pt`, but for the one on the listed positions, have the values of those
/// by position at the moved point.
pub(super) proof fn lemma_guards_alike(m: Mem, args: Args, x: WindowedKvRead, neg: bool, pt: Point)
    requires
        table_words_defined(m, args, x.kv, x.tables.low, pt),
    ensures
        ({
            let (kv, low, q) = (x.kv, x.tables.low, point_by_position(m, args, x.tables.low, pt));
            &&& same_value(m, args, pt, q, read_guard_query_start(kv), read_guard_query_start(kv))
                && same_value(m, args, pt, q, read_guard_query_end(kv), read_guard_query_end(kv))
            &&& same_value(m, args, pt, q, window_guard_causal(kv, low), read_guard_causal(kv))
                && same_value(
                m,
                args,
                pt,
                q,
                window_guard_row_lower(kv, low),
                read_guard_row_lower(kv),
            )
            &&& same_value(
                m,
                args,
                pt,
                q,
                window_guard_row_upper(kv, low),
                read_guard_row_upper(kv),
            ) && same_value(
                m,
                args,
                pt,
                q,
                guard_or_complement(old_length_cut_by_member(kv, low), neg),
                guard_or_complement(old_length_cut(kv), neg),
            )
        }),
{
    reveal(same_value);
    let (kv, low, q) = (x.kv, x.tables.low, point_by_position(m, args, x.tables.low, pt));
    lemma_read_query_guards(m, args, kv, pt);
    lemma_read_query_guards(m, args, kv, q);
    lemma_own_moves(m, args, kv, low, pt);
    lemma_page_moves(m, args, kv, low, pt);
    lemma_cut_moves(m, args, kv, low, pt, neg);
}

/// Where the two guards of the token's request and that of its own position hold, the moved point
/// is a position from 0 up to the longest.
pub(super) proof fn lemma_moved_inside(m: Mem, args: Args, x: WindowedKvRead, pt: Point)
    requires
        table_words_defined(m, args, x.kv, x.tables.low, pt),
        pt[1] >= 0 && window_start_value(m, args, x.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, args, x.kv, pt[3])->Some_0 <= x.kv.max_rows_per_request,
        eval_affine(m, args, pt, read_guard_query_end(x.kv)) matches Some(v) && v >= 0,
        eval_affine(m, args, pt, window_guard_causal(x.kv, x.tables.low)) matches Some(v) && v >= 0,
    ensures
        0 <= point_by_position(m, args, x.tables.low, pt)[1] < x.kv.max_rows_per_request,
{
    let q = point_by_position(m, args, x.tables.low, pt);
    lemma_read_query_guards(m, args, x.kv, pt);
    lemma_own_moves(m, args, x.kv, x.tables.low, pt);
    lemma_read_causal_guard(m, args, x.kv, q);
    lemma_unpacked_row_is_position(x.kv, q[1]);
}

/// Guard by guard the two lists have one value, each at its own point.
pub(super) proof fn lemma_lists_alike(m: Mem, args: Args, x: WindowedKvRead, neg: bool, pt: Point)
    requires
        table_words_defined(m, args, x.kv, x.tables.low, pt),
    ensures
        guards_by_member(x, neg).len() == 7 && guards_by_position(x, neg).len() == 6,
        guards_by_member(x, neg)[1] == read_guard_query_end(x.kv) && guards_by_member(x, neg)[2]
            == window_guard_causal(x.kv, x.tables.low) && guards_by_member(x, neg)[5]
            == window_guard_listed(x.kv, x.tables.listed),
        forall|k: int|
            0 <= k < 6 ==> #[trigger] same_value(
                m,
                args,
                pt,
                point_by_position(m, args, x.tables.low, pt),
                guards_by_member(x, neg)[guard_place_by_member(k)],
                guards_by_position(x, neg)[k],
            ),
{
    reveal(guards_by_member);
    reveal(guards_by_position);
    lemma_guards_alike(m, args, x, neg, pt);
    let (q, ga, gx) = (
        point_by_position(m, args, x.tables.low, pt),
        guards_by_member(x, neg),
        guards_by_position(x, neg),
    );
    assert forall|k: int| 0 <= k < 6 implies #[trigger] same_value(
        m,
        args,
        pt,
        q,
        ga[guard_place_by_member(k)],
        gx[k],
    ) by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
}

/// The step from the one list to the other.
pub(super) proof fn lemma_lists_carry(m: Mem, args: Args, x: WindowedKvRead, neg: bool, pt: Point)
    requires
        table_words_defined(m, args, x.kv, x.tables.low, pt),
        pt[1] >= 0 && window_start_value(m, args, x.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, args, x.kv, pt[3])->Some_0 <= x.kv.max_rows_per_request,
        listed_positions_value(m, args, x.tables.listed, pt[3]) is Some,
    ensures
        guards_defined(m, args, pt, guards_by_member(x, neg)),
        guards_hold(m, args, pt, guards_by_member(x, neg)) ==> guards_hold(
            m,
            args,
            point_by_position(m, args, x.tables.low, pt),
            guards_by_position(x, neg),
        ) && 0 <= point_by_position(m, args, x.tables.low, pt)[1] < x.kv.max_rows_per_request,
{
    let (q, ga, gx) = (
        point_by_position(m, args, x.tables.low, pt),
        guards_by_member(x, neg),
        guards_by_position(x, neg),
    );
    lemma_lists_alike(m, args, x, neg, pt);
    lemma_listed_guard_defined(m, args, x.kv, x.tables.listed, pt);
    lemma_six_alike(m, args, pt, q, ga, gx);
    if guards_hold(m, args, pt, ga) {
        assert(eval_affine(m, args, pt, ga[1]) matches Some(v) && v >= 0);
        assert(eval_affine(m, args, pt, ga[2]) matches Some(v) && v >= 0);
        lemma_moved_inside(m, args, x, pt);
    }
}

/// At a point where the words are there, the guards by member have values, and where they hold
/// those by position hold at the moved point, a position from 0 up to the longest.
pub(super) proof fn lemma_guards_carry(m: Mem, args: Args, x: WindowedKvRead, neg: bool, pt: Point)
    requires
        table_words_defined(m, args, x.kv, x.tables.low, pt),
        pt[1] >= 0 && window_start_value(m, args, x.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, args, x.kv, pt[3])->Some_0 <= x.kv.max_rows_per_request,
        listed_positions_value(m, args, x.tables.listed, pt[3]) is Some,
    ensures
        ({
            let (kv, low, q) = (x.kv, x.tables.low, point_by_position(m, args, x.tables.low, pt));
            let ga = seq![
                read_guard_query_start(kv),
                read_guard_query_end(kv),
                window_guard_causal(kv, low),
                window_guard_row_lower(kv, low),
                window_guard_row_upper(kv, low),
                window_guard_listed(kv, x.tables.listed),
                guard_or_complement(old_length_cut_by_member(kv, low), neg),
            ];
            let gx = seq![
                read_guard_query_start(kv),
                read_guard_query_end(kv),
                read_guard_causal(kv),
                read_guard_row_lower(kv),
                read_guard_row_upper(kv),
                guard_or_complement(old_length_cut(kv), neg),
            ];
            guards_defined(m, args, pt, ga) && (guards_hold(m, args, pt, ga) ==> guards_hold(
                m,
                args,
                q,
                gx,
            ) && 0 <= q[1] < kv.max_rows_per_request)
        }),
{
    lemma_lists_carry(m, args, x, neg, pt);
    reveal(guards_by_member);
    reveal(guards_by_position);
}

/// Position 0 of the token and the request of a point of the read by member is a point of the box
/// by position.
pub(super) proof fn lemma_position_zero_in_box(args: Args, x: WindowedKvRead, pt: Point)
    requires
        x.args_ok(args),
        in_box(args, pt, 6, read_box(x.kv, x.window)),
    ensures
        pt.len() == 6 && pt[1] >= 0,
        in_box(args, pt.update(1, 0), 6, read_box(x.kv, x.kv.max_rows_per_request)),
{
    lemma_six_coordinates(args, pt, read_box(x.kv, x.window));
    lemma_read_box_says(args, x.kv, x.window, pt);
    lemma_read_box_says(args, x.kv, x.kv.max_rows_per_request, pt.update(1, 0));
}

/// A read that holds has its guards defined at a point of its box.
pub(super) proof fn lemma_stored_guards_defined(
    h: ReadContext,
    m: Mem,
    v: View,
    t: TargetName,
    gs: Seq<Affine>,
    pt: Point,
)
    requires
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: v, target: t }, h.env),
        in_box(h.args, pt, v.rank, v.bounds) && v.guards == gs,
    ensures
        guards_defined(m, h.args, pt, gs),
{
    lemma_stores_at_point(h, m, v, t, pt);
}

/// The read by position has its guards defined at position 0 of the point's token and request.
pub(super) proof fn lemma_guards_defined_at_zero(
    h: ReadContext,
    m: Mem,
    x: WindowedKvRead,
    vs: (View, View),
    ts: (TargetName, TargetName),
    neg: bool,
    pt: Point,
)
    requires
        x.args_ok(h.args),
        slices_of_both_reads(x, vs, neg),
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: vs.1, target: ts.1 }, h.env),
        in_box(h.args, pt, 6, read_box(x.kv, x.window)),
    ensures
        pt[1] >= 0,
        guards_defined_at_zero(m, h.args, x.kv, guard_or_complement(old_length_cut(x.kv), neg), pt),
{
    let c = x.kv;
    let gs = seq![
        read_guard_query_start(c),
        read_guard_query_end(c),
        read_guard_causal(c),
        read_guard_row_lower(c),
        read_guard_row_upper(c),
        guard_or_complement(old_length_cut(c), neg),
    ];
    lemma_position_zero_in_box(h.args, x, pt);
    assert(vs.1.rank == 6 && vs.1.bounds == read_box(c, c.max_rows_per_request) && vs.1.guards
        == gs) by {
        reveal(slices_of_both_reads);
    }
    lemma_stored_guards_defined(h, m, vs.1, ts.1, gs, pt.update(1, 0));
    reveal(guards_defined_at_zero);
}

/// The words that a point of the read by member needs are there, `low` is 0 or more, and the
/// request is no longer than the longest.
pub(super) proof fn lemma_point_words(
    h: ReadContext,
    m: Mem,
    x: WindowedKvRead,
    vs: (View, View),
    ts: (TargetName, TargetName),
    neg: bool,
    pt: Point,
)
    requires
        x.args_ok(h.args),
        int_fact_holds(m, h.args, window_start_fact(x.kv, x.tables.low)) && int_fact_holds(
            m,
            h.args,
            request_length_fact(x.kv, x.request_capacity),
        ),
        int_fact_holds(m, h.args, listed_positions_fact(x.kv, x.tables.listed)),
        slices_of_both_reads(x, vs, neg),
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: vs.1, target: ts.1 }, h.env),
        in_box(h.args, pt, 6, read_box(x.kv, x.window)),
    ensures
        table_words_defined(m, h.args, x.kv, x.tables.low, pt),
        window_start_value(m, h.args, x.tables.low, pt[0])->Some_0 >= 0 && request_length_value(
            m,
            h.args,
            x.kv,
            pt[3],
        )->Some_0 <= x.kv.max_rows_per_request,
        listed_positions_value(m, h.args, x.tables.listed, pt[3]) is Some,
        pt[1] >= 0,
{
    lemma_guards_defined_at_zero(h, m, x, vs, ts, neg, pt);
    lemma_table_words_defined(
        m,
        h.args,
        x.kv,
        x.tables,
        x.request_capacity,
        guard_or_complement(old_length_cut(x.kv), neg),
        pt,
    );
}

/// One point of [`lemma_by_position`], for the slices `vs` of the read by member and the read by
/// position.
pub(super) proof fn lemma_point_by_position(
    h: ReadContext,
    m: Mem,
    x: WindowedKvRead,
    vs: (View, View),
    ts: (TargetName, TargetName),
    neg: bool,
    pt: Point,
)
    requires
        x.args_ok(h.args),
        window_names_match(x.tables.low, ts.0, ts.1),
        int_fact_holds(m, h.args, window_start_fact(x.kv, x.tables.low)) && int_fact_holds(
            m,
            h.args,
            request_length_fact(x.kv, x.request_capacity),
        ),
        int_fact_holds(m, h.args, listed_positions_fact(x.kv, x.tables.listed)),
        slices_of_both_reads(x, vs, neg),
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: vs.1, target: ts.1 }, h.env),
        in_box(h.args, pt, 6, read_box(x.kv, x.window)),
    ensures
        guards_defined(m, h.args, pt, vs.0.guards),
        guards_hold(m, h.args, pt, vs.0.guards) ==> stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            vs.0,
            ts.0,
            h.env,
            pt,
        ),
{
    hide(stores_at);
    let (kv, low, args) = (x.kv, x.tables.low, h.args);
    lemma_point_words(h, m, x, vs, ts, neg, pt);
    reveal(slices_of_both_reads);
    lemma_guards_carry(m, args, x, neg, pt);
    if guards_hold(m, args, pt, vs.0.guards) {
        let q = point_by_position(m, args, low, pt);
        lemma_read_box_says(args, kv, x.window, pt);
        lemma_read_box_says(args, kv, kv.max_rows_per_request, q);
        lemma_stores_at_point(h, m, vs.1, ts.1, q);
        lemma_element_moves(h, m, kv, low, vs, ts, pt);
    }
}

/// **The read by position gives the read by member**, on one side of the cut, at one memory where
/// the three facts hold.
pub proof fn lemma_by_position(
    h: ReadContext,
    m: Mem,
    x: WindowedKvRead,
    ts: (TargetName, TargetName),
    neg: bool,
)
    requires
        x.args_ok(h.args),
        window_names_match(x.tables.low, ts.0, ts.1),
        int_fact_holds(m, h.args, window_start_fact(x.kv, x.tables.low)) && int_fact_holds(
            m,
            h.args,
            request_length_fact(x.kv, x.request_capacity),
        ),
        int_fact_holds(m, h.args, listed_positions_fact(x.kv, x.tables.listed)),
        holds(h.cx, m, h.args, h.names, x.by_position(ts.1, neg), h.env),
    ensures
        holds(h.cx, m, h.args, h.names, x.by_member(ts.0, neg), h.env),
{
    reveal(restrict);
    let (kv, low, w, args) = (x.kv, x.tables.low, x.window, h.args);
    let (ga, gx) = (
        guard_or_complement(old_length_cut_by_member(kv, low), neg),
        guard_or_complement(old_length_cut(kv), neg),
    );
    let va = View {
        guards: window_read_view(kv, x.tables, w).guards.push(ga),
        ..window_read_view(kv, x.tables, w)
    };
    let vx = View { guards: port_read_view(kv).guards.push(gx), ..port_read_view(kv) };
    lemma_window_view_slice(kv, x.tables, w, ga);
    lemma_position_slice(kv, gx);
    assert(slices_of_both_reads(x, (va, vx), neg)) by {
        reveal(slices_of_both_reads);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, va.rank, va.bounds) implies guards_defined(
        m,
        args,
        pt,
        va.guards,
    ) && (guards_hold(m, args, pt, va.guards) ==> stores_at(
        h.cx,
        m,
        args,
        h.names,
        va,
        ts.0,
        h.env,
        pt,
    )) by {
        lemma_point_by_position(h, m, x, (va, vx), ts, neg, pt);
    }
}

/// Facts of a joined list that hold, hold of both lists.
pub(crate) proof fn lemma_live_both(
    f: Seq<(MemAssert, IntFactSource)>,
    more: Seq<(MemAssert, IntFactSource)>,
    u: int,
    m: Mem,
    args: Args,
)
    requires
        facts_live(f + more, u, m, args),
    ensures
        facts_live(f, u, m, args) && facts_live(more, u, m, args),
{
    reveal(facts_live);
    let all = f + more;
    assert forall|k: int|
        0 <= k < f.len() && fact_live_at(f[k].1, u) implies #[trigger] int_fact_holds(
        m,
        args,
        f[k].0,
    ) by {
        assert(all[k] == f[k]);
    }
    assert forall|k: int|
        0 <= k < more.len() && fact_live_at(more[k].1, u) implies #[trigger] int_fact_holds(
        m,
        args,
        more[k].0,
    ) by {
        assert(all[f.len() + k] == more[k]);
    }
}

/// A source with its carried facts carries more facts too.
pub(crate) proof fn lemma_carry_more(
    dd: Deployment,
    q: nat,
    args: Args,
    c: int,
    p: ValPiece,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        src_carry(dd, q, args, c, p.2, p.0, p.1),
        facts_quiet(dd, q, args, c, more),
    ensures
        src_carry(dd, q, args, c, p.2, p.0, p.1 + more),
{
    reveal(src_carry);
    let all = p.1 + more;
    assert(facts_quiet(dd, q, args, c, all)) by {
        reveal(facts_quiet);
        assert forall|k: int| 0 <= k < all.len() implies #[trigger] int_quiet_from(
            dd,
            q,
            args,
            all[k].1,
            c,
            all[k].0,
        ) by {
            if k < p.1.len() {
                assert(all[k] == p.1[k]);
            } else {
                assert(all[k] == more[k - p.1.len()]);
            }
        }
    }
    reveal(vals_quiet_given);
    assert forall|u3: int, j3: int|
        src_lo(p.0) <= u3 < c && 0 <= j3 < contract_of(
            dd,
            q,
            u3,
        ).events.len() implies #[trigger] writes_miss_live(
        contract_of(dd, q, u3).events[j3],
        args,
        p.2,
        all,
        u3,
    ) by {
        let e = contract_of(dd, q, u3).events[j3];
        assert(writes_miss_live(e, args, p.2, p.1, u3));
        reveal(writes_miss_live);
        assert forall|m: Mem| #[trigger]
            ints_hold(e.int_pre, m, args) && facts_live(all, u3, m, args) implies views_write_bytes(
            m,
            args,
            e.writes,
        ).disjoint(footprint(m, args, p.2)) by {
            lemma_live_both(p.1, more, u3, m, args);
        }
    }
}

/// A piece of `a2` is one of `a`, with the facts that step from one to the other.
pub(super) proof fn lemma_piece_steps(
    dd: Deployment,
    q: nat,
    c: int,
    a2: MemAssert,
    a: MemAssert,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        piece_found(dd, q, c, a2),
        forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> facts_quiet(dd, q, args, c, more) && steps_to(
                args,
                a2,
                a,
                more,
                c,
            ),
    ensures
        piece_found(dd, q, c, a),
{
    reveal(piece_found);
    reveal(piece_ok);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|pc: ValPiece|
     #[trigger]
        piece_ok(dd, q, args, c, a, pc) by {
        let p = choose|p: ValPiece| #[trigger] piece_ok(dd, q, args, c, a2, p);
        let all = p.1 + more;
        lemma_carry_more(dd, q, args, c, p, more);
        assert(trans_ok(args, p.2, a, all, c)) by {
            reveal(trans_ok);
            reveal(steps_to);
            assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
                holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, p.2, env)
                    && facts_live(all, c, m, args) ==> holds(cx, m, args, names, a, env)) by {
                if holds(cx, m, args, names, p.2, env) && facts_live(all, c, m, args) {
                    lemma_live_both(p.1, more, c, m, args);
                    assert(holds(cx, m, args, names, a2, env));
                }
            }
        }
        let r: ValPiece = (p.0, all, p.2);
        assert(piece_ok(dd, q, args, c, a, r));
    }
}

/// The same of a piece through a name link.
pub(super) proof fn lemma_named_steps(
    dd: Deployment,
    q: nat,
    c: int,
    a2: MemAssert,
    a: MemAssert,
    more: Seq<(MemAssert, IntFactSource)>,
    l: NameLink,
)
    requires
        named_found(dd, q, c, a2, l),
        forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> facts_quiet(dd, q, args, c, more) && steps_to(
                args,
                a2,
                a,
                more,
                c,
            ),
    ensures
        named_found(dd, q, c, a, l),
{
    reveal(named_found);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|p: ValPiece|
     #[trigger]
        src_carry(dd, q, args, c, p.2, p.0, p.1) && trans_named_ok(args, p.2, a, p.1, c, l) by {
        let p = choose|p: ValPiece| #[trigger]
            src_carry(dd, q, args, c, p.2, p.0, p.1) && trans_named_ok(args, p.2, a2, p.1, c, l);
        let all = p.1 + more;
        lemma_carry_more(dd, q, args, c, p, more);
        assert(trans_named_ok(args, p.2, a, all, c, l)) by {
            reveal(trans_named_ok);
            reveal(steps_to);
            assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
                holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, p.2, env)
                    && facts_live(all, c, m, args) && link_holds(l, m, args, names) ==> holds(
                    cx,
                    m,
                    args,
                    names,
                    a,
                    env,
                )) by {
                if holds(cx, m, args, names, p.2, env) && facts_live(all, c, m, args) && link_holds(
                    l,
                    m,
                    args,
                    names,
                ) {
                    lemma_live_both(p.1, more, c, m, args);
                    assert(holds(cx, m, args, names, a2, env));
                }
            }
        }
        let r: ValPiece = (p.0, all, p.2);
        assert(src_carry(dd, q, args, c, r.2, r.0, r.1) && trans_named_ok(args, r.2, a, r.1, c, l));
    }
}

/// The step of [`lemma_by_position`] at every memory, with its three facts carried.
pub(super) proof fn lemma_window_step(
    args: Args,
    x: WindowedKvRead,
    ts: (TargetName, TargetName),
    neg: bool,
    more: Seq<(MemAssert, IntFactSource)>,
    u: int,
)
    requires
        x.args_ok(args),
        window_names_match(x.tables.low, ts.0, ts.1),
        more.len() == 3 && more[0].0 == window_start_fact(x.kv, x.tables.low) && more[1].0
            == request_length_fact(x.kv, x.request_capacity) && more[2].0 == listed_positions_fact(
            x.kv,
            x.tables.listed,
        ),
        fact_live_at(more[0].1, u) && fact_live_at(more[1].1, u) && fact_live_at(more[2].1, u),
    ensures
        steps_to(args, x.by_position(ts.1, neg), x.by_member(ts.0, neg), more, u),
{
    reveal(steps_to);
    let (a2, a) = (x.by_position(ts.1, neg), x.by_member(ts.0, neg));
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, a2, env) && facts_live(
            more,
            u,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env)) by {
        if holds(cx, m, args, names, a2, env) && facts_live(more, u, m, args) {
            assert(int_fact_holds(m, args, more[0].0) && int_fact_holds(m, args, more[1].0)
                && int_fact_holds(m, args, more[2].0)) by {
                reveal(facts_live);
            }
            lemma_by_position(ReadContext { cx, args, names, env }, m, x, ts, neg);
        }
    }
}

} // verus!

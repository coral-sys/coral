//! Rule::ReachingDefs, value half: **a read through a window, said by position.**
//!
//! The attention of a store that gives old pages back names member `j` of batch token `t` as
//! position `low[t] + j` (`coral-plan-units`' `WindowReadForm`). Every source of kept values speaks
//! of positions: the entry fact, and the write through the record's link. So the read is checked by
//! position, `x = low[t] + j`: `low` falls out of its name and its guards, and what is left is the
//! read of `same_step_kv_read` (`port_read_view`). Its pieces are found and checked as any paged
//! read's, and `lemma_by_position` gives the read by member from them.
//!
//! Three facts make the step, at the memory where the unit starts: `low[t] >= 0` for each live
//! token, no live request is longer than the box of `x`, and
//! `listed[s] >= length[s] - rows_per_page * released_pages[s]` for each live request. The unit's
//! first event states them, and its sources give them here as carried facts. The third is asked for
//! the word alone: a guard of the read by member loads `listed[s]`, the read by position does not,
//! and a stored read wants a value of every guard at every point.
//!
//! The read by position is the larger one: it also has the positions before the window that are
//! still listed. The step goes from it to the read by member only. It says nothing of a member
//! without a point, before the listed pages or past the token's own position: that there is none is
//! `coral-plan-units`' to say of every port (`PointsWanted::reached`), by the fact
//! `low[t] >= rows_per_page * released_pages[s]`.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
mod alike;
mod moves;

use crate::card_rows::found::{find_card_tokens, find_left_fact};
use crate::entry_page::*;
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
use crate::fact_spans::FactSpans;
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use crate::reach_values::*;
use crate::values_facts::*;
use crate::values_index::*;
use crate::values_pieces::*;
use crate::values_src::*;
use crate::released_pages_terms::*;
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
use crate::same_step_kv_read::*;
use crate::same_step_kv_read_proof::*;
use crate::same_step_kv_read_check::*;
use crate::words_live::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{params_in, within};
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

#[cfg(verus_keep_ghost)]
use moves::{
    lemma_cut_moves, lemma_cut_value, lemma_listed_guard_defined, lemma_page_moves,
    lemma_position_slice, lemma_read_box_says, lemma_window_view_slice,
};

#[cfg(verus_keep_ghost)]
use alike::{
    lemma_cell_stays, lemma_element_moves, lemma_hold6, lemma_named_steps, lemma_piece_steps,
    lemma_point_words, lemma_window_step,
};
#[cfg(verus_keep_ghost)]
pub use alike::lemma_by_position;
#[cfg(verus_keep_ghost)]
pub(crate) use alike::{lemma_carry_more, lemma_live_both};

verus! {

/// Refused: a read that names its members from a word of the token, whose guards, name or cells are
/// not those of a read through a window, or whose unit states no fact that the word is 0 or more,
/// that no request is longer than a number, or that a request lists every position from its first
/// page up to its length.
pub const CAUSE_WINDOW_READ_FORM: &'static str =
    "a read counted from a word of its row is not the read behind a window, with its three facts";

// ---------------------------------------------------------------- The read by member
/// Guard `length[s] - query_start[s+1] + t - (low[t] + j)`. `low` is a table of one word a batch
/// token.
#[verifier::opaque]
pub open spec fn window_guard_causal(kv: SameStepKvReadSpec, low: ReleasedPageCounts) -> Affine {
    Affine {
        linear: read_guard_causal(kv).linear,
        words: read_guard_causal(kv).words + left_words(Some(low), -1, 0),
    }
}

/// `low[t] + j - rows_per_page * (p + released_pages[s]) - r`.
#[verifier::opaque]
pub open spec fn window_guard_row_lower(kv: SameStepKvReadSpec, low: ReleasedPageCounts) -> Affine {
    Affine {
        linear: read_guard_row_lower(kv).linear,
        words: left_words(Some(low), 1, 0) + read_guard_row_lower(kv).words,
    }
}

/// `rows_per_page * (p + released_pages[s]) + r - low[t] - j`.
#[verifier::opaque]
pub open spec fn window_guard_row_upper(kv: SameStepKvReadSpec, low: ReleasedPageCounts) -> Affine {
    Affine {
        linear: read_guard_row_upper(kv).linear,
        words: left_words(Some(low), -1, 0) + read_guard_row_upper(kv).words,
    }
}

/// `listed[s] - rows_per_page * p - r - 1`: the member's position is one that the request lists.
/// `listed` is a table of one word a request.
#[verifier::opaque]
pub open spec fn window_guard_listed(kv: SameStepKvReadSpec, listed: ReleasedPageCounts) -> Affine {
    affine_sum(
        linear_sum(-1, seq![(-kv.rows_per_page, coordinate_var(4)), (-1, coordinate_var(5))]),
        left_words(Some(listed), 1, 3),
    )
}

/// The two tables that only the read by member loads.
#[derive(Clone, Copy)]
pub struct WindowedReadTables {
    /// The first position that each batch token reads.
    pub low: ReleasedPageCounts,
    /// How many positions the kernel counts on the pages that each request lists.
    pub listed: ReleasedPageCounts,
}

/// The read of the live tokens' members: `port_read_view` with `low[t] + j` for the position, over
/// at most `window` members, each on a listed position.
#[verifier::opaque]
pub open spec fn window_read_view(
    kv: SameStepKvReadSpec,
    ws: WindowedReadTables,
    window: int,
) -> View {
    let low = ws.low;
    View {
        rank: 6,
        bounds: seq![
            parameter_plus(kv.live_token_count_param, 0),
            linear_sum(window, seq![]),
            linear_sum(kv.elements_per_row, seq![]),
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
            linear_sum(kv.rows_per_page, seq![]),
        ],
        guards: seq![
            read_guard_query_start(kv),
            read_guard_query_end(kv),
            window_guard_causal(kv, low),
            window_guard_row_lower(kv, low),
            window_guard_row_upper(kv, low),
            window_guard_listed(kv, ws.listed),
        ],
        cells: seq![Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type }],
        write_units: seq![],
        codec: kv.codec,
        lane: linear_sum(0, seq![]),
    }
}

/// The two names of one element: by member, `(s, low[t] + j)`, and by position, `(s, x)`; element
/// `e` of one node.
#[verifier::opaque]
pub open spec fn window_names_match(
    low: ReleasedPageCounts,
    ta: TargetName,
    tx: TargetName,
) -> bool {
    &&& ta.node == tx.node
    &&& ta.group == affine_sum(linear_sum(0, seq![(1, coordinate_var(3))]), seq![]) && tx.group
        == ta.group
    &&& ta.index == affine_sum(
        linear_sum(0, seq![(1, coordinate_var(1))]),
        left_words(Some(low), 1, 0),
    ) && tx.index == affine_sum(linear_sum(0, seq![(1, coordinate_var(1))]), seq![])
    &&& ta.element == affine_sum(linear_sum(0, seq![(1, coordinate_var(2))]), seq![]) && tx.element
        == ta.element
}

/// Where the read by position is cut: `old_length(s) - 1 - x`, the rows of earlier records.
#[verifier::opaque]
pub open spec fn old_length_cut(kv: SameStepKvReadSpec) -> Affine {
    affine_sum(
        linear_sum(-1, seq![(-1, coordinate_var(1))]),
        seq![
            (1, request_length_word(kv, 3)),
            (-1, query_start_word(kv, 1, 3)),
            (1, query_start_word(kv, 0, 3)),
        ],
    )
}

/// The same cut by member: `old_length(s) - 1 - low[t] - j`.
#[verifier::opaque]
pub open spec fn old_length_cut_by_member(
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
) -> Affine {
    Affine {
        linear: old_length_cut(kv).linear,
        words: old_length_cut(kv).words + left_words(Some(low), -1, 0),
    }
}

/// `low[t] >= 0` for each live token.
#[verifier::opaque]
pub open spec fn window_start_fact(kv: SameStepKvReadSpec, low: ReleasedPageCounts) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![parameter_plus(kv.live_token_count_param, 0)],
        guards: seq![],
        conclusion: affine_sum(linear_sum(0, seq![]), left_words(Some(low), 1, 0)),
    }
}

/// `max_rows_per_request - length[s] >= 0` for the first `b` requests.
#[verifier::opaque]
pub open spec fn request_length_fact(kv: SameStepKvReadSpec, b: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![linear_sum(b, seq![])],
        guards: seq![],
        conclusion: affine_sum(
            linear_sum(kv.max_rows_per_request, seq![]),
            seq![(-1, request_length_word(kv, 0))],
        ),
    }
}

/// `listed[s] - length[s] + rows_per_page * released_pages[s] >= 0` for each live request.
#[verifier::opaque]
pub open spec fn listed_positions_fact(
    kv: SameStepKvReadSpec,
    listed: ReleasedPageCounts,
) -> MemAssert {
    let words = left_words(Some(listed), 1, 0) + seq![(-1int, request_length_word(kv, 0))]
        + left_words(kv.released_page_counts, kv.rows_per_page, 0);
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![parameter_plus(kv.live_request_count_param, 0)],
        guards: seq![],
        conclusion: affine_sum(linear_sum(0, seq![]), words),
    }
}

/// A read through a window.
pub ghost struct WindowedKvRead {
    /// The read by position, `x` below `kv.max_rows_per_request`.
    pub kv: SameStepKvReadSpec,
    /// The tables that the read by member loads beside those of the read by position.
    pub tables: WindowedReadTables,
    /// The most members a token has.
    pub window: int,
    /// How many requests the fact on the lengths covers.
    pub request_capacity: int,
}

impl WindowedKvRead {
    /// The three facts.
    // verus-lint: allow(no-new-open-spec): a list of three opaque facts
    pub open spec fn facts(self) -> Seq<MemAssert> {
        seq![
            window_start_fact(self.kv, self.tables.low),
            request_length_fact(self.kv, self.request_capacity),
            listed_positions_fact(self.kv, self.tables.listed),
        ]
    }

    /// The parameters have values, the facts cover the live requests, and the box of positions is
    /// not empty.
    // verus-lint: allow(no-new-open-spec): four comparisons
    pub open spec fn args_ok(self, args: Args) -> bool {
        window_args_ok(self.kv, self.request_capacity, args)
    }

    /// The read by position under the name `t`, on one side of the cut.
    // verus-lint: allow(no-new-open-spec): names one slice
    pub open spec fn by_position(self, t: TargetName, neg: bool) -> MemAssert {
        restrict(
            MemAssert::Stores { view: port_read_view(self.kv), target: t },
            guard_or_complement(old_length_cut(self.kv), neg),
        )
    }

    /// The read by member under the name `t`, on one side of the cut.
    // verus-lint: allow(no-new-open-spec): names one slice
    pub open spec fn by_member(self, t: TargetName, neg: bool) -> MemAssert {
        restrict(
            MemAssert::Stores {
                view: window_read_view(self.kv, self.tables, self.window),
                target: t,
            },
            guard_or_complement(old_length_cut_by_member(self.kv, self.tables.low), neg),
        )
    }
}

/// The parameters have values, `b` requests cover the live ones, the box of positions is not empty,
/// and every position has a stored row of its own, up to the batch token's own.
// verus-lint: allow(no-new-open-spec): six comparisons
pub open spec fn window_args_ok(kv: SameStepKvReadSpec, b: int, args: Args) -> bool {
    kv.positions_per_stored_row == 1 && kv.readable_row_counts is None && args.ints.contains_key(
        kv.live_token_count_param,
    ) && args.ints.contains_key(kv.live_request_count_param)
        && args.ints[kv.live_request_count_param] <= b && kv.max_rows_per_request >= 1
}

/// Guard `g`, or its complement.
// verus-lint: allow(no-new-open-spec): a choice between two terms
pub open spec fn guard_or_complement(g: Affine, neg: bool) -> Affine {
    if neg {
        neg1(g)
    } else {
        g
    }
}

// ---------------------------------------------------------------- Values at a point
/// How many positions request `s` lists.
spec fn listed_positions_value(m: Mem, args: Args, listed: ReleasedPageCounts, s: int) -> Option<
    int,
> {
    first_page(m, args, Some(listed), s)
}

/// The first position that token `t` reads.
spec fn window_start_value(m: Mem, args: Args, low: ReleasedPageCounts, t: int) -> Option<int> {
    first_page(m, args, Some(low), t)
}

/// What the words at token `pt[0]` and request `pt[3]` say.
spec fn table_words_defined(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
) -> bool {
    &&& pt.len() == 6 && kv.positions_per_stored_row == 1 && kv.readable_row_counts is None
    &&& window_start_value(m, args, low, pt[0]) is Some && released_pages_value(
        m,
        args,
        kv,
        pt[3],
    ) is Some
    &&& request_length_value(m, args, kv, pt[3]) is Some && query_start_value(
        m,
        args,
        kv,
        pt[3],
    ) is Some && query_start_value(m, args, kv, pt[3] + 1) is Some
}

/// The point by position.
spec fn point_by_position(m: Mem, args: Args, low: ReleasedPageCounts, pt: Point) -> Point {
    pt.update(1, window_start_value(m, args, low, pt[0])->Some_0 + pt[1])
}

/// The box of either read, for `w` numbers of coordinate 1.
spec fn read_box(kv: SameStepKvReadSpec, w: int) -> Seq<Linear> {
    seq![
        parameter_plus(kv.live_token_count_param, 0),
        linear_sum(w, seq![]),
        linear_sum(kv.elements_per_row, seq![]),
        parameter_plus(kv.live_request_count_param, 0),
        linear_sum(kv.pages_per_request, seq![]),
        linear_sum(kv.rows_per_page, seq![]),
    ]
}

/// The read by position, on one side of the cut, has guards at position 0 of the token and the
/// request of `pt`.
#[verifier::opaque]
spec fn guards_defined_at_zero(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    g: Affine,
    pt: Point,
) -> bool {
    &&& pt.len() == 6 && in_box(args, pt.update(1, 0), 6, read_box(kv, kv.max_rows_per_request))
    &&& guards_defined(
        m,
        args,
        pt.update(1, 0),
        seq![
            read_guard_query_start(kv),
            read_guard_query_end(kv),
            read_guard_causal(kv),
            read_guard_row_lower(kv),
            read_guard_row_upper(kv),
            g,
        ],
    )
}

/// The index among the seven guards by member of guard `k` by position.
spec fn guard_place_by_member(k: int) -> int {
    if k == 5 {
        6
    } else {
        k
    }
}

/// `a` at `pt` and `b` at `q` have one value.
#[verifier::opaque]
spec fn same_value(m: Mem, args: Args, pt: Point, q: Point, a: Affine, b: Affine) -> bool {
    eval_affine(m, args, pt, a) == eval_affine(m, args, q, b) && eval_affine(m, args, pt, a) is Some
}

/// The seven guards of the read by member.
#[verifier::opaque]
spec fn guards_by_member(x: WindowedKvRead, neg: bool) -> Seq<Affine> {
    let (kv, low) = (x.kv, x.tables.low);
    seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        window_guard_causal(kv, low),
        window_guard_row_lower(kv, low),
        window_guard_row_upper(kv, low),
        window_guard_listed(kv, x.tables.listed),
        guard_or_complement(old_length_cut_by_member(kv, low), neg),
    ]
}

/// The six guards of the read by position.
#[verifier::opaque]
spec fn guards_by_position(x: WindowedKvRead, neg: bool) -> Seq<Affine> {
    let c = x.kv;
    seq![
        read_guard_query_start(c),
        read_guard_query_end(c),
        read_guard_causal(c),
        read_guard_row_lower(c),
        read_guard_row_upper(c),
        guard_or_complement(old_length_cut(c), neg),
    ]
}

/// `vs` are the two reads on one side of the cut, field by field.
#[verifier::opaque]
spec fn slices_of_both_reads(x: WindowedKvRead, vs: (View, View), neg: bool) -> bool {
    let (kv, low) = (x.kv, x.tables.low);
    &&& vs.0.rank == 6 && vs.0.bounds == read_box(kv, x.window) && vs.1.rank == 6 && vs.1.bounds
        == read_box(kv, kv.max_rows_per_request)
    &&& vs.0.guards == seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        window_guard_causal(kv, low),
        window_guard_row_lower(kv, low),
        window_guard_row_upper(kv, low),
        window_guard_listed(kv, x.tables.listed),
        guard_or_complement(old_length_cut_by_member(kv, low), neg),
    ]
    &&& vs.1.guards == seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        read_guard_causal(kv),
        read_guard_row_lower(kv),
        read_guard_row_upper(kv),
        guard_or_complement(old_length_cut(kv), neg),
    ]
    &&& vs.0.cells == seq![
        Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type },
    ] && vs.1.cells == vs.0.cells
    &&& vs.0.codec == vs.1.codec && vs.0.lane == linear_sum(0, seq![]) && vs.1.lane == linear_sum(
        0,
        seq![],
    )
}

// ---------------------------------------------------------------- The forms, as data
/// `a` with `low[t]`, `k` times, after its words.
fn append_window_start(a: AffineData, low: &ReleasedPageCounts, k: i64) -> (r: AffineData)
    ensures
        r.den() == (Affine {
            linear: a.den().linear,
            words: a.den().words + left_words(Some(*low), k as int, 0),
        }),
{
    affine_joined_words_data(a.linear, a.words, left_words_x(&Some(*low), k, 0))
}

/// `a` with `low[t]`, `k` times, in front of its words.
fn prepend_window_start(a: AffineData, low: &ReleasedPageCounts, k: i64) -> (r: AffineData)
    ensures
        r.den() == (Affine {
            linear: a.den().linear,
            words: left_words(Some(*low), k as int, 0) + a.den().words,
        }),
{
    affine_joined_words_data(a.linear, left_words_x(&Some(*low), k, 0), a.words)
}

/// `window_guard_listed` as data.
fn window_guard_listed_data(kv: &SameStepKvReadData, listed: &ReleasedPageCounts) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == window_guard_listed(kv.den(), *listed),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(window_guard_listed);
    }
    let zero = affine_no_word_data(two_coordinates_data(-1, (-kv.rows_per_page, 4), (-1, 5)));
    assert(Seq::<(int, Word)>::empty() + left_words(Some(*listed), 1, 3) =~= left_words(
        Some(*listed),
        1,
        3,
    ));
    affine_joined_words_data(zero.linear, zero.words, left_words_x(&Some(*listed), 1, 3))
}

/// `window_read_view` as data.
pub(crate) fn window_read_view_data(
    kv: &SameStepKvReadData,
    ws: &WindowedReadTables,
    window: i64,
) -> (r: ViewData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == window_read_view(kv.den(), *ws, window as int),
{
    let low = &ws.low;
    proof {
        reveal(SameStepKvReadData::den);
        reveal(window_read_view);
        reveal(window_guard_causal);
        reveal(window_guard_row_lower);
        reveal(window_guard_row_upper);
    }
    let ghost want = window_read_view(kv.den(), *ws, window as int);
    let bounds =
        vec![
        parameter_plus_data(kv.live_token_count_param, 0),
        constant_data(window),
        constant_data(kv.elements_per_row),
        parameter_plus_data(kv.live_request_count_param, 0),
        constant_data(kv.pages_per_request),
        constant_data(kv.rows_per_page),
    ];
    let guards =
        vec![
        read_guard_query_start_data(kv),
        read_guard_query_end_data(kv),
        append_window_start(read_guard_causal_data(kv), low, -1),
        prepend_window_start(read_guard_row_lower_data(kv), low, 1),
        prepend_window_start(read_guard_row_upper_data(kv), low, -1),
        window_guard_listed_data(kv, &ws.listed),
    ];
    let cell = CellData {
        buffer: kv.pool,
        offset: read_cell_offset_data(kv),
        width: kv.cell_width_bytes,
    };
    let r = ViewData {
        rank: 6,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: kv.codec,
        lane: constant_data(0),
    };
    proof {
        reveal(ViewData::den);
        assert(linears_den(r.bounds@) =~= want.bounds);
        assert(affines_den(r.guards@) =~= want.guards);
        assert(cells_den(r.cells@) =~= want.cells);
        assert(cells_den(r.write_units@) =~= want.write_units);
    }
    r
}

/// `old_length_cut` as data.
pub(crate) fn old_length_cut_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == old_length_cut(kv.den()),
{
    reveal(old_length_cut);
    affine_three_words_data(
        one_coordinate_data(-1, -1, 1),
        (1, request_length_word_data(kv, 3)),
        (-1, query_start_word_data(kv, 1, 3)),
        (1, query_start_word_data(kv, 0, 3)),
    )
}

/// A fact over one coordinate, as data.
pub(crate) fn build_fact_over_one_coordinate(bound: LinearData, conclusion: AffineData) -> (r:
    AssertData)
    ensures
        r.den() == (MemAssert::AllHold {
            rank: 1,
            bounds: seq![bound.den()],
            guards: seq![],
            conclusion: conclusion.den(),
        }),
{
    let ghost (b, k) = (bound.den(), conclusion.den());
    let bounds = vec![bound];
    let guards: Vec<AffineData> = Vec::new();
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![b]);
        assert(affines_den(guards@) =~= seq![]);
    }
    AssertData::AllHold { rank: 1, bounds, guards, conclusion }
}

/// `window_start_fact` as data.
pub(crate) fn window_start_fact_data(kv: &SameStepKvReadData, low: &ReleasedPageCounts) -> (r:
    AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == window_start_fact(kv.den(), *low),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(window_start_fact);
    }
    let zero = affine_no_word_data(constant_data(0));
    assert(Seq::<(int, Word)>::empty() + left_words(Some(*low), 1, 0) =~= left_words(
        Some(*low),
        1,
        0,
    ));
    build_fact_over_one_coordinate(
        parameter_plus_data(kv.live_token_count_param, 0),
        append_window_start(zero, low, 1),
    )
}

/// `request_length_fact` as data.
pub(crate) fn request_length_fact_data(kv: &SameStepKvReadData, b: i64) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == request_length_fact(kv.den(), b as int),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(request_length_fact);
    }
    build_fact_over_one_coordinate(
        constant_data(b),
        affine_one_word_data(
            constant_data(kv.max_rows_per_request),
            -1,
            request_length_word_data(kv, 0),
        ),
    )
}

/// `listed_positions_fact` as data.
pub(crate) fn listed_positions_fact_data(
    kv: &SameStepKvReadData,
    listed: &ReleasedPageCounts,
) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == listed_positions_fact(kv.den(), *listed),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(listed_positions_fact);
    }
    let length = vec![(-1i64, request_length_word_data(kv, 0))];
    assert(length@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) =~= seq![
        (-1int, request_length_word(kv.den(), 0)),
    ]);
    let two = affine_joined_words_data(
        constant_data(0),
        left_words_x(&Some(*listed), 1, 0),
        length,
    );
    build_fact_over_one_coordinate(
        parameter_plus_data(kv.live_request_count_param, 0),
        affine_joined_words_data(
            two.linear,
            two.words,
            left_words_x(&kv.released_page_counts, kv.rows_per_page, 0),
        ),
    )
}

/// The read's name by position.
pub(crate) fn build_position_target(t: &TargetData) -> (r: TargetData) {
    TargetData {
        node: NodeIdData { base: NodeIx(t.node.base.0), sub: t.node.sub },
        group: affine_no_word_data(one_coordinate_data(0, 1, 3)),
        index: affine_no_word_data(one_coordinate_data(0, 1, 1)),
        element: affine_no_word_data(one_coordinate_data(0, 1, 2)),
        pin: None,
    }
}

/// `window_names_match`, computed.
pub(crate) fn check_window_names(low: &ReleasedPageCounts, t: &TargetData, tx: &TargetData) -> (r:
    bool)
    ensures
        r ==> window_names_match(*low, t.den(), tx.den()),
{
    let index = append_window_start(affine_no_word_data(one_coordinate_data(0, 1, 1)), low, 1);
    proof {
        reveal(window_names_match);
        assert(Seq::<(int, Word)>::empty() + left_words(Some(*low), 1, 0) =~= left_words(
            Some(*low),
            1,
            0,
        ));
    }
    t.node.base.0 == tx.node.base.0 && t.node.sub == tx.node.sub && affine_eq(
        &t.group,
        &affine_no_word_data(one_coordinate_data(0, 1, 3)),
    ) && affine_eq(&tx.group, &t.group) && affine_eq(&t.index, &index) && affine_eq(
        &tx.index,
        &affine_no_word_data(one_coordinate_data(0, 1, 1)),
    ) && affine_eq(&t.element, &affine_no_word_data(one_coordinate_data(0, 1, 2))) && affine_eq(
        &tx.element,
        &t.element,
    )
}

// ---------------------------------------------------------------- Reading the numbers off the unit
/// What the reading unit's first event says of the lengths in the table that starts at word `lens`:
/// the longest, and for how many requests, a number (`coral-plan-units`' check of the read takes no
/// other bound). A guess, compared whole later.
fn find_length_fact(pre: &Vec<AssertData>, lens: (BufferIx, i64)) -> (r: Option<(i64, i64)>) {
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        if let AssertData::AllHold { bounds, guards, conclusion, .. } = &pre[i] {
            if bounds.len() == 1 && guards.is_empty() {
                let (l, b) = (conclusion.linear.constant, bounds[0].constant);
                let word = WordData {
                    buffer: lens.0,
                    index: one_coordinate_data(lens.1, 1, 0),
                    kind: WordKindData::I32,
                };
                if affine_eq(conclusion, &affine_one_word_data(constant_data(l), -1, word))
                    && linear_eq(&bounds[0], &constant_data(b)) {
                    return Some((l, b));
                }
            }
        }
        i += 1;
    }
    None
}

/// The numbers of the read, the tables of the window, its length and how many requests the lengths'
/// fact covers. A guess: every form is rebuilt from it and compared whole.
pub(crate) fn read_data_of_window(v: &ViewData, t: &TargetData, pre: &Vec<AssertData>) -> (r:
    Option<(SameStepKvReadData, WindowedReadTables, i64, i64)>)
    ensures
        r matches Some(x) ==> read_numbers_bounded(x.0),
{
    // Of three words the third guard ends the read at the row's own position, of four before the
    // step (`old_rows`).
    if v.guards.len() != 6 || v.guards[2].words.len() < 3 || v.guards[2].words.len() > 4 {
        return None;
    }
    let lens = &v.guards[2].words[0].1;
    read_data_of_window_with_lengths(v, t, pre, (lens.buffer, lens.index.constant))
}

/// The first event of the unit whose facts give the numbers of the read, and which has sources for
/// its facts. A unit that runs on several GPUs has an event for each, and an event states facts of
/// its own GPU's tables alone. It is a guess: each fact is carried to the unit from its source,
/// whichever event names it.
fn find_event_that_says(k: &ContractData, un: &UnitData, v: &ViewData, t: &TargetData) -> (r:
    Option<usize>)
    ensures
        r matches Some(e) ==> e < k.events@.len() && e < un.int_srcs@.len(),
{
    let mut e: usize = 0;
    while e < k.events.len() && e < un.int_srcs.len()
        decreases k.events@.len() - e,
    {
        if read_data_of_window(v, t, &k.events[e].int_pre).is_some() {
            return Some(e);
        }
        e += 1;
    }
    None
}

/// The same, with the lengths' table `lens` given: the read of a group does not load it.
pub(crate) fn read_data_of_window_with_lengths(
    v: &ViewData,
    t: &TargetData,
    pre: &Vec<AssertData>,
    lens: (BufferIx, i64),
) -> (r: Option<(SameStepKvReadData, WindowedReadTables, i64, i64)>)
    ensures
        r matches Some(x) ==> read_numbers_bounded(x.0),
{
    if v.cells.len() != 1 || v.bounds.len() != 6 || v.guards.len() != 6 || t.index.words.len()
        != 1 {
        return None;
    }
    let cell = &v.cells[0];
    if cell.offset.linear.terms.len() != 2 || cell.offset.words.len() != 1
        || v.guards[0].words.len() != 1 || v.guards[5].words.len() != 1 {
        return None;
    }
    let (row, page) = (&t.index.words[0].1, &v.guards[3].words);
    let low = ReleasedPageCounts { buffer: row.buffer.0, at: row.index.constant, kind: row.kind };
    let place = &v.guards[5].words[0].1;
    let listed = ReleasedPageCounts {
        buffer: place.buffer.0,
        at: place.index.constant,
        kind: place.kind,
    };
    let first = if page.len() == 2 {
        let w = &page[1].1;
        Some(ReleasedPageCounts { buffer: w.buffer.0, at: w.index.constant, kind: w.kind })
    } else {
        None
    };
    let starts = &v.guards[0].words[0].1;
    let (pl, b) = find_length_fact(pre, lens)?;
    let kv = SameStepKvReadData {
        pool: cell.buffer,
        base_byte_offset: cell.offset.linear.constant,
        page_bytes: cell.offset.words[0].0,
        cached_position_bytes: cell.offset.linear.terms[0].0,
        elements_per_row: v.bounds[2].constant,
        cell_width_bytes: cell.width,
        codec: v.codec,
        node: (t.node.base.0, t.node.sub),
        // The read does not say these: `check_same_step_kv_read` reads them off the write and the
        // facts.
        token_slot_table: (BufferIx(0), 0),
        page_count_param: ParamIx(0),
        block_table_entry_bound: constant_data(0),
        request_capacity: 0,
        block_table: (cell.offset.words[0].1.buffer, cell.offset.words[0].1.index.constant),
        request_length_table: lens,
        query_start_offsets: (starts.buffer, starts.index.constant),
        live_token_count_param: param_of(&v.bounds[0])?,
        live_request_count_param: param_of(&v.bounds[3])?,
        rows_per_page: v.bounds[5].constant,
        pages_per_request: v.bounds[4].constant,
        max_rows_per_request: pl,
        released_page_counts: first,
        // A read through a window has a stored row for each position, up to the token's own.
        positions_per_stored_row: 1,
        readable_row_counts: None,
    };
    if !check_read_numbers(&kv) {
        return None;
    }
    Some((kv, WindowedReadTables { low, listed }, v.bounds[1].constant, b))
}

/// Where the reading unit takes its start fact `want` from.
pub(crate) fn find_fact_source(pre: &Vec<AssertData>, srcs: &Vec<SrcData>, want: &AssertData) -> (r:
    Option<SrcData>) {
    let mut i: usize = 0;
    while i < pre.len() && i < srcs.len()
        decreases pre@.len() - i,
    {
        if check_same_fact(&pre[i], want) {
            return Some(
                match &srcs[i] {
                    SrcData::Entry(x) => SrcData::Entry(*x),
                    SrcData::Args => SrcData::Args,
                    SrcData::Post { unit, event, index } => SrcData::Post {
                        unit: *unit,
                        event: *event,
                        index: *index,
                    },
                },
            );
        }
        i += 1;
    }
    None
}

/// Where the reading unit `at.1` of plan `at.0` takes the step's fact `want` from: from what it
/// starts with, or, since a GPU's unit may start with the fact of its own tokens alone, from who
/// left it.
fn find_step_fact(
    d: &DeploymentData,
    at: (usize, usize),
    has: (&Vec<AssertData>, &Vec<SrcData>),
    want: &AssertData,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Option<SrcData>)
    requires
        at.0 < d.plans@.len(),
        contracts_named(*d, at.0 as int),
        at.1 <= d.plans@[at.0 as int].units@.len(),
{
    match find_fact_source(has.0, has.1, want) {
        Some(s) => Some(s),
        None => match find_card_tokens(d, at.0, at.1, spans, steps) {
            Some(_) => find_left_fact(d, at.0, at.1, want, steps),
            None => None,
        },
    }
}

/// `window_args_ok` at every argument in the frame's ranges.
pub(crate) fn check_window_args(kv: &SameStepKvReadData, b: i64, ps: &Vec<(i64, i64)>) -> (r: bool)
    ensures
        r ==> forall|args: Args| #[trigger]
            params_in(args, ps@) ==> window_args_ok(kv.den(), b as int, args),
{
    if kv.live_token_count_param.0 >= ps.len() as u64 || kv.live_request_count_param.0
        >= ps.len() as u64 || ps[kv.live_request_count_param.0 as usize].1 > b
        || kv.max_rows_per_request < 1 || kv.positions_per_stored_row != 1
        || kv.readable_row_counts.is_some() {
        return false;
    }
    proof {
        reveal(SameStepKvReadData::den);
        assert forall|args: Args| #[trigger] params_in(args, ps@) implies window_args_ok(
            kv.den(),
            b as int,
            args,
        ) by {
            reveal(params_in);
            assert(ps@[kv.live_token_count_param.0 as int]
                == ps@[kv.live_token_count_param.0 as int]
                && ps@[kv.live_request_count_param.0 as int]
                == ps@[kv.live_request_count_param.0 as int]);
            assert(within(
                args.ints[ParamId(kv.live_token_count_param.0 as nat)],
                ps@[kv.live_token_count_param.0 as int],
            ));
            assert(within(
                args.ints[ParamId(kv.live_request_count_param.0 as nat)],
                ps@[kv.live_request_count_param.0 as int],
            ));
        }
    }
    true
}

// ---------------------------------------------------------------- The check
/// Both pieces of the read by position, with the three facts, give the read by member.
proof fn lemma_window_read_found(
    d: DeploymentData,
    at: (nat, int),
    x: WindowedKvRead,
    ts: (TargetName, TargetName),
    l: NameLink,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        at.0 < d.plans@.len(),
        contracts_named(d, at.0 as int),
        window_names_match(x.tables.low, ts.0, ts.1),
        forall|args: Args| #[trigger]
            params_in(args, d.plans@[at.0 as int].frame.params@) ==> x.args_ok(args),
        forall|args: Args| #[trigger]
            args_ok(d.den(), at.0, args) ==> facts_quiet(d.den(), at.0, args, at.1, more),
        facts_of(more) == x.facts() && all_live(more, at.1),
        piece_found(d.den(), at.0, at.1, x.by_position(ts.1, false)),
        named_found(d.den(), at.0, at.1, x.by_position(ts.1, true), l),
    ensures
        pieces_found(
            d.den(),
            at.0,
            at.1,
            MemAssert::Stores { view: window_read_view(x.kv, x.tables, x.window), target: ts.0 },
        ),
{
    let (dd, q, u) = (d.den(), at.0, at.1);
    let a = MemAssert::Stores { view: window_read_view(x.kv, x.tables, x.window), target: ts.0 };
    let g = old_length_cut_by_member(x.kv, x.tables.low);
    assert(more.len() == 3 && more[0].0 == window_start_fact(x.kv, x.tables.low) && more[1].0
        == request_length_fact(x.kv, x.request_capacity) && more[2].0 == listed_positions_fact(
        x.kv,
        x.tables.listed,
    )) by {
        assert(facts_of(more).len() == more.len());
        assert(facts_of(more)[0] == more[0].0 && facts_of(more)[1] == more[1].0 && facts_of(more)[2]
            == more[2].0);
    }
    assert(fact_live_at(more[0].1, u) && fact_live_at(more[1].1, u) && fact_live_at(more[2].1, u))
        by {
        reveal(all_live);
    }
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies steps_to(
        args,
        x.by_position(ts.1, false),
        x.by_member(ts.0, false),
        more,
        u,
    ) && steps_to(args, x.by_position(ts.1, true), x.by_member(ts.0, true), more, u) by {
        lemma_plan_den(d, q);
        lemma_frame_params(dd, q, args, d.plans@[q as int].frame);
        lemma_window_step(args, x, ts, false, more, u);
        lemma_window_step(args, x, ts, true, more, u);
    }
    lemma_piece_steps(dd, q, u, x.by_position(ts.1, false), x.by_member(ts.0, false), more);
    lemma_named_steps(dd, q, u, x.by_position(ts.1, true), x.by_member(ts.0, true), more, l);
    assert(g.linear.stride_terms.len() == 0) by {
        reveal(old_length_cut);
        reveal(old_length_cut_by_member);
    }
    lemma_two_named_pieces(dd, q, u, a, (g, l), restrict(a, g));
}

/// **A read through a window, in the two pieces of the read by position**: the rows of earlier
/// records, and the rows this step wrote. `g` cuts the read by position where the first token of
/// this step is.
pub fn check_window_read_pieces(
    d: &DeploymentData,
    rd: &ReadAt,
    read: (&ViewData, &TargetData),
    g: &AffineData,
    pieces: (&PieceData, &PieceData),
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r is Ok ==> pieces_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            MemAssert::Stores { view: read.0.den(), target: read.1.den() },
        ),
{
    let ((v, t), q, c, at) = (read, rd.q, rd.c, rd.at);
    if c >= d.plans[q].units.len() {
        return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![]));
    }
    let (k, un) = (contract_at(d, q, c), &d.plans[q].units[c]);
    let e = match find_event_that_says(k, un, v, t) {
        Some(e) => e,
        None => return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![])),
    };
    let pre = &k.events[e].int_pre;
    let (kv, ws, window, b) = match read_data_of_window(v, t, pre) {
        Some(y) => y,
        None => return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![])),
    };
    let (vx, tx) = (port_read_view_data(&kv), build_position_target(t));
    if !(view_eq(v, &window_read_view_data(&kv, &ws, window)) && check_window_names(&ws.low, t, &tx)
        && affine_eq(g, &old_length_cut_data(&kv)) && check_window_args(
        &kv,
        b,
        &d.plans[q].frame.params,
    )) {
        return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![]));
    }
    let (low_said, len_said, listed_said) = (
        window_start_fact_data(&kv, &ws.low),
        request_length_fact_data(&kv, b),
        listed_positions_fact_data(&kv, &ws.listed),
    );
    let srcs = &un.int_srcs[e].srcs;
    let facts = match (
        find_step_fact(d, (q, c), (pre, srcs), &low_said, rd.spans, steps),
        find_step_fact(d, (q, c), (pre, srcs), &len_said, rd.spans, steps),
        find_step_fact(d, (q, c), (pre, srcs), &listed_said, rd.spans, steps),
    ) {
        (Some(f), Some(g), Some(h)) => vec![f, g, h],
        _ => return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![])),
    };
    let (more, said, _) = check_facts(d, q, c, &facts, rd.spans, (at.0, at.1, 0), steps)?;
    if said.len() != 3 || !check_same_fact(&said[0], &low_said) || !check_same_fact(
        &said[1],
        &len_said,
    ) {
        return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![]));
    }
    let counted = check_same_fact(&said[2], &listed_said);
    if !counted {
        return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![]));
    }
    let n = match neg1_x(g) {
        Some(n) => n,
        None => return Err(refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![])),
    };
    let l = check_named_piece(d, rd, (&vx, &tx), &n, pieces.1, wix, steps)?;
    let old = slice_view(&vx, Some(g));
    check_piece(d, rd, (&old, &tx), pieces.0, 0, wix, steps)?;
    proof {
        let sc = WindowedKvRead {
            kv: kv.den(),
            tables: ws,
            window: window as int,
            request_capacity: b as int,
        };
        assert(facts_of(more@) =~= sc.facts()) by {
            assert(asserts_den(said@).len() == 3);
            assert(asserts_den(said@)[0] == said@[0].den() && asserts_den(said@)[1]
                == said@[1].den() && asserts_den(said@)[2] == said@[2].den());
        }
        lemma_restrict(vx, tx, *g, old);
        reveal(stores_den);
        lemma_window_read_found(*d, (q as nat, c as int), sc, (t.den(), tx.den()), l@, more@);
    }
    Ok(())
}

} // verus!
pub(crate) mod group_end;
pub(crate) mod old_rows;

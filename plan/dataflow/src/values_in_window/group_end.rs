//! **The read of a whole group from the read by position** (`values_of_group`): the proof of its
//! one step.
//!
//! Member `j` of token `t` is position `low[t] + j`, below `high[t]`. The read by position has that
//! position at the last token of the group, the one whose own position is `high[t] - 1`: a token of
//! the same request, since `own <= high[t] <= length[s]`, and one of the live tokens, since
//! `query_start[s + 1] <= N`. From that token back to token `t` nothing changes: neither the cell
//! nor the name of a position reads the token, and the cut is the request's. The step from the
//! position to the member is that of the read through a window (`lemma_element_moves`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
use crate::values_of_group::*;
use coral_spec::execution::memory::View;

verus! {

// ---------------------------------------------------------------- The facts, one by one
/// The position after the last one of the group of token `t`.
spec fn group_end_value(m: Mem, args: Args, high: ReleasedPageCounts, t: int) -> Option<int> {
    first_page(m, args, Some(high), t)
}

/// The seven facts hold.
#[verifier::opaque]
spec fn all_facts_hold(m: Mem, args: Args, g: GroupKvRead) -> bool {
    let (kv, low, high) = (g.window_read.kv, g.window_read.tables.low, g.high);
    &&& int_fact_holds(m, args, window_start_fact(kv, low)) && int_fact_holds(
        m,
        args,
        request_length_fact(kv, g.window_read.request_capacity),
    ) && int_fact_holds(m, args, listed_positions_fact(kv, g.window_read.tables.listed))
    &&& int_fact_holds(m, args, group_end_reaches_token_fact(kv, high)) && int_fact_holds(
        m,
        args,
        group_end_within_length_fact(kv, high),
    )
    &&& int_fact_holds(m, args, group_not_empty_fact(kv, low, high)) && int_fact_holds(
        m,
        args,
        query_end_within_batch_fact(kv),
    )
}

/// They do where each of the list does.
proof fn lemma_all_facts_hold(m: Mem, args: Args, g: GroupKvRead)
    requires
        forall|i: int| 0 <= i < 7 ==> int_fact_holds(m, args, #[trigger] g.facts()[i]),
    ensures
        all_facts_hold(m, args, g),
{
    let (kv, low, high) = (g.window_read.kv, g.window_read.tables.low, g.high);
    let f = g.facts();
    assert(f[0] == window_start_fact(kv, low) && f[1] == request_length_fact(
        kv,
        g.window_read.request_capacity,
    ) && f[2] == listed_positions_fact(kv, g.window_read.tables.listed));
    assert(f[3] == group_end_reaches_token_fact(kv, high) && f[4] == group_end_within_length_fact(
        kv,
        high,
    ) && f[5] == group_not_empty_fact(kv, low, high) && f[6] == query_end_within_batch_fact(kv));
    assert(int_fact_holds(m, args, f[0]) && int_fact_holds(m, args, f[1]) && int_fact_holds(
        m,
        args,
        f[2],
    ) && int_fact_holds(m, args, f[3]));
    assert(int_fact_holds(m, args, f[4]) && int_fact_holds(m, args, f[5]) && int_fact_holds(
        m,
        args,
        f[6],
    ));
    reveal(all_facts_hold);
}

/// Every token has an end of its group, one of no request too.
proof fn lemma_group_end_defined(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    high: ReleasedPageCounts,
    t: int,
)
    requires
        args.ints.contains_key(kv.live_token_count_param) && 0 <= t
            < args.ints[kv.live_token_count_param],
        int_fact_holds(m, args, group_not_empty_fact(kv, low, high)),
    ensures
        group_end_value(m, args, high, t) is Some,
{
    reveal(group_not_empty_fact);
    let p = seq![t];
    lemma_parameter_plus(args, p, kv.live_token_count_param, 0);
    assert(in_box(args, p, 1, seq![parameter_plus(kv.live_token_count_param, 0)]));
    assert(guards_hold(m, args, p, seq![]));
    lemma_all_at(m, args, group_not_empty_fact(kv, low, high), p);
    lemma_lin0(args, p, -1);
    lemma_first_word(m, args, p, high, 0);
    lemma_affine_two_words(
        (m, args, p),
        linear_sum(-1, seq![]),
        1,
        -1,
        (released_count_word(high, 0), released_count_word(low, 0)),
    );
}

/// The tokens of a live request are among the tokens.
proof fn lemma_query_end_within_batch(m: Mem, args: Args, kv: SameStepKvReadSpec, s: int)
    requires
        args.ints.contains_key(kv.live_token_count_param) && args.ints.contains_key(
            kv.live_request_count_param,
        ) && 0 <= s < args.ints[kv.live_request_count_param],
        int_fact_holds(m, args, query_end_within_batch_fact(kv)),
    ensures
        query_start_value(m, args, kv, s + 1) matches Some(y) && y
            <= args.ints[kv.live_token_count_param],
{
    reveal(query_end_within_batch_fact);
    let p = seq![s];
    lemma_parameter_plus(args, p, kv.live_request_count_param, 0);
    lemma_parameter_plus(args, p, kv.live_token_count_param, 0);
    assert(in_box(args, p, 1, seq![parameter_plus(kv.live_request_count_param, 0)]));
    assert(guards_hold(m, args, p, seq![]));
    lemma_all_at(m, args, query_end_within_batch_fact(kv), p);
    lemma_word_at_coordinate(m, args, p, kv.query_start_offsets, 1, 0, WordKind::I32);
    lemma_affine_one_word(
        m,
        args,
        p,
        parameter_plus(kv.live_token_count_param, 0),
        -1,
        query_start_word(kv, 1, 0),
    );
}

/// Token `t` is one of request `s`.
spec fn is_token_of(m: Mem, args: Args, kv: SameStepKvReadSpec, t: int, s: int) -> bool {
    &&& args.ints.contains_key(kv.live_token_count_param) && args.ints.contains_key(
        kv.live_request_count_param,
    ) && 0 <= t < args.ints[kv.live_token_count_param] && 0 <= s
        < args.ints[kv.live_request_count_param]
    &&& query_start_value(m, args, kv, s) matches Some(a) && a <= t
    &&& query_start_value(m, args, kv, s + 1) matches Some(z) && t < z
}

/// A point of two coordinates, each below its bound, is in the box.
proof fn lemma_in_two(args: Args, p: Point, b0: Linear, b1: Linear)
    requires
        p.len() == 2,
        eval_linear(args, p, b0) matches Some(b) && 0 <= p[0] < b,
        eval_linear(args, p, b1) matches Some(b) && 0 <= p[1] < b,
    ensures
        in_box(args, p, 2, seq![b0, b1]),
{
    let bs = seq![b0, b1];
    assert forall|i: int| 0 <= i < 2 implies match #[trigger] eval_linear(args, p, bs[i]) {
        Some(b) => 0 <= p[i] < b,
        None => false,
    } by {
        assert(i == 0 || i == 1);
    }
}

/// A fact on the tokens and their requests, at one token and its request.
proof fn lemma_token_fact_at(m: Mem, args: Args, kv: SameStepKvReadSpec, k: Affine, t: int, s: int)
    requires
        is_token_of(m, args, kv, t, s),
        int_fact_holds(m, args, token_fact(kv, k)),
    ensures
        eval_affine(m, args, seq![t, s], k) matches Some(y) && y >= 0,
{
    let p = seq![t, s];
    let bounds = seq![
        parameter_plus(kv.live_token_count_param, 0),
        parameter_plus(kv.live_request_count_param, 0),
    ];
    let gs = seq![
        affine_sum(
            linear_sum(0, seq![(1, coordinate_var(0))]),
            seq![(-1, query_start_word(kv, 0, 1))],
        ),
        affine_sum(
            linear_sum(-1, seq![(-1, coordinate_var(0))]),
            seq![(1, query_start_word(kv, 1, 1))],
        ),
    ];
    lemma_parameter_plus(args, p, kv.live_token_count_param, 0);
    lemma_parameter_plus(args, p, kv.live_request_count_param, 0);
    lemma_in_two(args, p, bounds[0], bounds[1]);
    lemma_word_at_coordinate(m, args, p, kv.query_start_offsets, 0, 1, WordKind::I32);
    lemma_word_at_coordinate(m, args, p, kv.query_start_offsets, 1, 1, WordKind::I32);
    lemma_one_coordinate_one_word((m, args, p), 0, 1, 0, -1, query_start_word(kv, 0, 1));
    lemma_one_coordinate_one_word((m, args, p), -1, -1, 0, 1, query_start_word(kv, 1, 1));
    lemma_hold2(m, args, p, gs[0], gs[1]);
    lemma_all_at(m, args, token_fact(kv, k), p);
}

/// The token's group ends after the token's own position, and within its request's length.
proof fn lemma_group_ends(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    high: ReleasedPageCounts,
    t: int,
    s: int,
)
    requires
        is_token_of(m, args, kv, t, s),
        request_length_value(m, args, kv, s) is Some && group_end_value(m, args, high, t) is Some,
        int_fact_holds(m, args, group_end_reaches_token_fact(kv, high)) && int_fact_holds(
            m,
            args,
            group_end_within_length_fact(kv, high),
        ),
    ensures
        t + request_length_value(m, args, kv, s)->Some_0 - query_start_value(
            m,
            args,
            kv,
            s + 1,
        )->Some_0 < group_end_value(m, args, high, t)->Some_0 <= request_length_value(
            m,
            args,
            kv,
            s,
        )->Some_0,
{
    // Hidden: 580,175 with it, 655,046 without (dearest of four seeds).
    hide(word_value);
    hide(eval_affine);
    reveal(group_end_reaches_token_fact);
    reveal(group_end_within_length_fact);
    let p = seq![t, s];
    let w = released_count_word(high, 0);
    lemma_first_word(m, args, p, high, 0);
    lemma_word_at_coordinate(m, args, p, kv.request_length_table, 0, 1, WordKind::I32);
    lemma_word_at_coordinate(m, args, p, kv.query_start_offsets, 1, 1, WordKind::I32);
    lemma_linear_one_coordinate(args, p, -1, -1, 0);
    lemma_affine_three_words(
        (m, args, p),
        linear_sum(-1, seq![(-1, coordinate_var(0))]),
        1,
        -1,
        1,
        (w, request_length_word(kv, 1), query_start_word(kv, 1, 1)),
    );
    lemma_token_fact_at(
        m,
        args,
        kv,
        affine_sum(
            linear_sum(-1, seq![(-1, coordinate_var(0))]),
            seq![(1, w), (-1, request_length_word(kv, 1)), (1, query_start_word(kv, 1, 1))],
        ),
        t,
        s,
    );
    lemma_lin0(args, p, 0);
    lemma_affine_two_words(
        (m, args, p),
        linear_sum(0, seq![]),
        1,
        -1,
        (request_length_word(kv, 1), w),
    );
    lemma_token_fact_at(
        m,
        args,
        kv,
        affine_sum(linear_sum(0, seq![]), seq![(1, request_length_word(kv, 1)), (-1, w)]),
        t,
        s,
    );
}

// ---------------------------------------------------------------- The last token of the group
/// The token of request `pt[3]` whose own position is the last one of the group of token `pt[0]`.
spec fn last_token_of_group(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    high: ReleasedPageCounts,
    pt: Point,
) -> int {
    group_end_value(m, args, high, pt[0])->Some_0 - 1 - request_length_value(
        m,
        args,
        kv,
        pt[3],
    )->Some_0 + query_start_value(m, args, kv, pt[3] + 1)->Some_0
}

/// The point by position, at the last token of the group.
spec fn point_at_group_end(m: Mem, args: Args, g: GroupKvRead, pt: Point) -> Point {
    point_by_position(m, args, g.window_read.tables.low, pt).update(
        0,
        last_token_of_group(m, args, g.window_read.kv, g.high, pt),
    )
}

/// What the guards of a point of a group's read say of it, in numbers: its token is one of its
/// request, and its position is below the end of the token's group.
spec fn in_group(m: Mem, args: Args, g: GroupKvRead, pt: Point) -> bool {
    &&& pt[1] >= 0 && is_token_of(m, args, g.window_read.kv, pt[0], pt[3])
    &&& window_start_value(m, args, g.window_read.tables.low, pt[0])->Some_0 + pt[1]
        < group_end_value(m, args, g.high, pt[0])->Some_0
}

/// The value of the guard on the end of the group.
proof fn lemma_group_end_guard_value(
    m: Mem,
    args: Args,
    low: ReleasedPageCounts,
    high: ReleasedPageCounts,
    pt: Point,
)
    requires
        pt.len() == 6,
        window_start_value(m, args, low, pt[0]) is Some && group_end_value(
            m,
            args,
            high,
            pt[0],
        ) is Some,
    ensures
        eval_affine(m, args, pt, group_end_guard(low, high)) == Some(
            group_end_value(m, args, high, pt[0])->Some_0 - window_start_value(
                m,
                args,
                low,
                pt[0],
            )->Some_0 - 1 - pt[1],
        ),
{
    hide(word_value);
    reveal(group_end_guard);
    lemma_first_word(m, args, pt, low, 0);
    lemma_first_word(m, args, pt, high, 0);
    lemma_linear_one_coordinate(args, pt, -1, -1, 1);
    lemma_affine_two_words(
        (m, args, pt),
        linear_sum(-1, seq![(-1, coordinate_var(1))]),
        1,
        -1,
        (released_count_word(high, 0), released_count_word(low, 0)),
    );
}

/// The guards of a group's read, on one side of the cut.
spec fn group_guards(g: GroupKvRead, neg: bool) -> Seq<Affine> {
    let (kv, low) = (g.window_read.kv, g.window_read.tables.low);
    seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        group_end_guard(low, g.high),
        window_guard_row_lower(kv, low),
        window_guard_row_upper(kv, low),
        window_guard_listed(kv, g.window_read.tables.listed),
        guard_or_complement(old_length_cut_by_member(kv, low), neg),
    ]
}

/// Those of the read by position.
spec fn position_guards(kv: SameStepKvReadSpec, neg: bool) -> Seq<Affine> {
    seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        read_guard_causal(kv),
        read_guard_row_lower(kv),
        read_guard_row_upper(kv),
        guard_or_complement(old_length_cut(kv), neg),
    ]
}

/// Every guard has a value where the words are there.
proof fn lemma_group_defined(m: Mem, args: Args, g: GroupKvRead, neg: bool, pt: Point)
    requires
        table_words_defined(m, args, g.window_read.kv, g.window_read.tables.low, pt),
        listed_positions_value(m, args, g.window_read.tables.listed, pt[3]) is Some
            && group_end_value(m, args, g.high, pt[0]) is Some,
    ensures
        guards_defined(m, args, pt, group_guards(g, neg)),
{
    hide(eval_affine);
    let (kv, low, gs) = (g.window_read.kv, g.window_read.tables.low, group_guards(g, neg));
    lemma_read_query_guards(m, args, kv, pt);
    lemma_group_end_guard_value(m, args, low, g.high, pt);
    lemma_page_moves(m, args, kv, low, pt);
    lemma_listed_guard_defined(m, args, kv, g.window_read.tables.listed, pt);
    lemma_cut_moves(m, args, kv, low, pt, neg);
    assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        gs[k],
    )) is Some by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5 || k == 6);
    }
}

/// Where they hold, the point is one of its token's group, and the guards on the page and the cut
/// hold at its position.
proof fn lemma_group_guards_say(m: Mem, args: Args, g: GroupKvRead, neg: bool, pt: Point)
    requires
        table_words_defined(m, args, g.window_read.kv, g.window_read.tables.low, pt),
        group_end_value(m, args, g.high, pt[0]) is Some,
        pt[1] >= 0 && args.ints.contains_key(g.window_read.kv.live_token_count_param)
            && args.ints.contains_key(g.window_read.kv.live_request_count_param),
        0 <= pt[0] < args.ints[g.window_read.kv.live_token_count_param] && 0 <= pt[3]
            < args.ints[g.window_read.kv.live_request_count_param],
        guards_hold(m, args, pt, group_guards(g, neg)),
    ensures
        in_group(m, args, g, pt),
        ({
            let (kv, p) = (
                g.window_read.kv,
                point_by_position(m, args, g.window_read.tables.low, pt),
            );
            &&& eval_affine(m, args, p, read_guard_row_lower(kv)) matches Some(v) && v >= 0
            &&& eval_affine(m, args, p, read_guard_row_upper(kv)) matches Some(v) && v >= 0
            &&& eval_affine(m, args, p, guard_or_complement(old_length_cut(kv), neg)) matches Some(
                v,
            ) && v >= 0
        }),
{
    hide(eval_affine);
    let (kv, low, gs) = (g.window_read.kv, g.window_read.tables.low, group_guards(g, neg));
    assert(eval_affine(m, args, pt, gs[0]) matches Some(v) && v >= 0);
    assert(eval_affine(m, args, pt, gs[1]) matches Some(v) && v >= 0);
    assert(eval_affine(m, args, pt, gs[2]) matches Some(v) && v >= 0);
    assert(eval_affine(m, args, pt, gs[3]) matches Some(v) && v >= 0);
    assert(eval_affine(m, args, pt, gs[4]) matches Some(v) && v >= 0);
    assert(eval_affine(m, args, pt, gs[6]) matches Some(v) && v >= 0);
    lemma_read_query_guards(m, args, kv, pt);
    lemma_group_end_guard_value(m, args, low, g.high, pt);
    lemma_page_moves(m, args, kv, low, pt);
    lemma_cut_moves(m, args, kv, low, pt, neg);
}

/// The guards on the page and the cut do not read the token.
proof fn lemma_guards_free_of_token(
    m: Mem,
    args: Args,
    kv: SameStepKvReadSpec,
    neg: bool,
    p: Point,
    q: Point,
)
    requires
        p.len() == 6 && q.len() == 6,
        q[1] == p[1] && q[3] == p[3] && q[4] == p[4] && q[5] == p[5],
        released_pages_value(m, args, kv, p[3]) is Some,
        request_length_value(m, args, kv, p[3]) is Some && query_start_value(
            m,
            args,
            kv,
            p[3],
        ) is Some && query_start_value(m, args, kv, p[3] + 1) is Some,
    ensures
        eval_affine(m, args, q, read_guard_row_lower(kv)) == eval_affine(
            m,
            args,
            p,
            read_guard_row_lower(kv),
        ),
        eval_affine(m, args, q, read_guard_row_upper(kv)) == eval_affine(
            m,
            args,
            p,
            read_guard_row_upper(kv),
        ),
        eval_affine(m, args, q, guard_or_complement(old_length_cut(kv), neg)) == eval_affine(
            m,
            args,
            p,
            guard_or_complement(old_length_cut(kv), neg),
        ),
{
    lemma_read_row_guards(m, args, kv, p);
    lemma_read_row_guards(m, args, kv, q);
    lemma_cut_value(m, args, kv, p, neg);
    lemma_cut_value(m, args, kv, q, neg);
}

/// **The last token of the group is a live token of the same request, and reads the position.**
proof fn lemma_last_token_reads(m: Mem, args: Args, g: GroupKvRead, pt: Point)
    requires
        g.window_read.args_ok(args) && all_facts_hold(m, args, g),
        table_words_defined(m, args, g.window_read.kv, g.window_read.tables.low, pt),
        group_end_value(m, args, g.high, pt[0]) is Some,
        window_start_value(m, args, g.window_read.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, args, g.window_read.kv, pt[3])->Some_0
            <= g.window_read.kv.max_rows_per_request,
        in_group(m, args, g, pt),
    ensures
        ({
            let (kv, q) = (g.window_read.kv, point_at_group_end(m, args, g, pt));
            &&& q.len() == 6 && pt[0] <= q[0] < args.ints[kv.live_token_count_param] && 0 <= q[1]
                < kv.max_rows_per_request
            &&& eval_affine(m, args, q, read_guard_query_start(kv)) matches Some(v) && v >= 0
            &&& eval_affine(m, args, q, read_guard_query_end(kv)) matches Some(v) && v >= 0
            &&& eval_affine(m, args, q, read_guard_causal(kv)) matches Some(v) && v >= 0
        }),
{
    let (kv, q) = (g.window_read.kv, point_at_group_end(m, args, g, pt));
    reveal(all_facts_hold);
    lemma_group_ends(m, args, kv, g.high, pt[0], pt[3]);
    lemma_query_end_within_batch(m, args, kv, pt[3]);
    assert(q.len() == 6 && q[0] == last_token_of_group(m, args, kv, g.high, pt) && q[1]
        == window_start_value(m, args, g.window_read.tables.low, pt[0])->Some_0 + pt[1] && q[3]
        == pt[3]);
    lemma_read_query_guards(m, args, kv, q);
    lemma_read_causal_guard(m, args, kv, q);
    lemma_unpacked_row_is_position(kv, q[1]);
}

/// Six guards hold where each has a value that is not negative, whatever they are.
proof fn lemma_six_hold(m: Mem, args: Args, q: Point, gs: Seq<Affine>)
    requires
        gs.len() == 6,
        eval_affine(m, args, q, gs[0]) matches Some(v) && v >= 0,
        eval_affine(m, args, q, gs[1]) matches Some(v) && v >= 0,
        eval_affine(m, args, q, gs[2]) matches Some(v) && v >= 0,
        eval_affine(m, args, q, gs[3]) matches Some(v) && v >= 0,
        eval_affine(m, args, q, gs[4]) matches Some(v) && v >= 0,
        eval_affine(m, args, q, gs[5]) matches Some(v) && v >= 0,
    ensures
        guards_hold(m, args, q, gs),
{
    assert forall|k: int| 0 <= k < 6 implies (#[trigger] eval_affine(
        m,
        args,
        q,
        gs[k],
    ) matches Some(v) && v >= 0) by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
    lemma_hold6((m, args, q), gs);
}

/// The guards by position hold where each has a value that is not negative.
proof fn lemma_position_guards_hold(m: Mem, args: Args, kv: SameStepKvReadSpec, neg: bool, q: Point)
    requires
        eval_affine(m, args, q, read_guard_query_start(kv)) matches Some(v) && v >= 0,
        eval_affine(m, args, q, read_guard_query_end(kv)) matches Some(v) && v >= 0,
        eval_affine(m, args, q, read_guard_causal(kv)) matches Some(v) && v >= 0,
        eval_affine(m, args, q, read_guard_row_lower(kv)) matches Some(v) && v >= 0,
        eval_affine(m, args, q, read_guard_row_upper(kv)) matches Some(v) && v >= 0,
        eval_affine(m, args, q, guard_or_complement(old_length_cut(kv), neg)) matches Some(v) && v
            >= 0,
    ensures
        guards_hold(m, args, q, position_guards(kv, neg)),
{
    hide(eval_affine);
    lemma_six_hold(m, args, q, position_guards(kv, neg));
}

/// The group's last token at the point's position is in the box of the read by position.
proof fn lemma_group_end_in_box(m: Mem, args: Args, g: GroupKvRead, neg: bool, pt: Point)
    requires
        g.window_read.args_ok(args) && all_facts_hold(m, args, g),
        table_words_defined(m, args, g.window_read.kv, g.window_read.tables.low, pt),
        group_end_value(m, args, g.high, pt[0]) is Some,
        window_start_value(m, args, g.window_read.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, args, g.window_read.kv, pt[3])->Some_0
            <= g.window_read.kv.max_rows_per_request,
        in_box(args, pt, 6, read_box(g.window_read.kv, g.window_read.window)),
        guards_hold(m, args, pt, group_guards(g, neg)),
    ensures
        in_group(m, args, g, pt),
        in_box(
            args,
            point_at_group_end(m, args, g, pt),
            6,
            read_box(g.window_read.kv, g.window_read.kv.max_rows_per_request),
        ),
{
    let kv = g.window_read.kv;
    lemma_read_box_says(args, kv, g.window_read.window, pt);
    lemma_group_guards_say(m, args, g, neg, pt);
    lemma_last_token_reads(m, args, g, pt);
    lemma_read_box_says(args, kv, kv.max_rows_per_request, point_at_group_end(m, args, g, pt));
}

/// Each guard by position holds there.
proof fn lemma_group_end_guards_hold(m: Mem, args: Args, g: GroupKvRead, neg: bool, pt: Point)
    requires
        g.window_read.args_ok(args) && all_facts_hold(m, args, g),
        table_words_defined(m, args, g.window_read.kv, g.window_read.tables.low, pt),
        group_end_value(m, args, g.high, pt[0]) is Some,
        window_start_value(m, args, g.window_read.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, args, g.window_read.kv, pt[3])->Some_0
            <= g.window_read.kv.max_rows_per_request,
        in_box(args, pt, 6, read_box(g.window_read.kv, g.window_read.window)),
        guards_hold(m, args, pt, group_guards(g, neg)),
    ensures
        guards_hold(
            m,
            args,
            point_at_group_end(m, args, g, pt),
            position_guards(g.window_read.kv, neg),
        ),
{
    let (kv, p, q) = (
        g.window_read.kv,
        point_by_position(m, args, g.window_read.tables.low, pt),
        point_at_group_end(m, args, g, pt),
    );
    lemma_read_box_says(args, kv, g.window_read.window, pt);
    lemma_group_guards_say(m, args, g, neg, pt);
    lemma_last_token_reads(m, args, g, pt);
    lemma_guards_free_of_token(m, args, kv, neg, p, q);
    lemma_position_guards_hold(m, args, kv, neg, q);
}

/// The position of a point in its token's group is a point of the read by position, at the group's
/// last token: in its box, and every guard holds.
proof fn lemma_arrives(m: Mem, args: Args, g: GroupKvRead, neg: bool, pt: Point)
    requires
        g.window_read.args_ok(args) && all_facts_hold(m, args, g),
        table_words_defined(m, args, g.window_read.kv, g.window_read.tables.low, pt),
        group_end_value(m, args, g.high, pt[0]) is Some,
        window_start_value(m, args, g.window_read.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, args, g.window_read.kv, pt[3])->Some_0
            <= g.window_read.kv.max_rows_per_request,
        in_box(args, pt, 6, read_box(g.window_read.kv, g.window_read.window)),
        guards_hold(m, args, pt, group_guards(g, neg)),
    ensures
        in_box(
            args,
            point_at_group_end(m, args, g, pt),
            6,
            read_box(g.window_read.kv, g.window_read.kv.max_rows_per_request),
        ),
        guards_hold(
            m,
            args,
            point_at_group_end(m, args, g, pt),
            position_guards(g.window_read.kv, neg),
        ),
{
    lemma_group_end_in_box(m, args, g, neg, pt);
    lemma_group_end_guards_hold(m, args, g, neg, pt);
}

// ---------------------------------------------------------------- One point
/// The element that the read by position has does not depend on the token: `ps` are two points that
/// differ in it alone.
proof fn lemma_element_free_of_token(
    h: ReadContext,
    m: Mem,
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    v: View,
    ts: (TargetName, TargetName),
    ps: (Point, Point),
)
    requires
        ps.0.len() == 6 && ps.1.len() == 6,
        ps.1[1] == ps.0[1] && ps.1[2] == ps.0[2] && ps.1[3] == ps.0[3] && ps.1[4] == ps.0[4]
            && ps.1[5] == ps.0[5],
        window_names_match(low, ts.0, ts.1),
        v.cells == seq![Cell { buffer: kv.pool, offset: read_cell_offset(kv), dtype: kv.cell_type }]
            && v.lane == linear_sum(0, seq![]),
        stores_at(h.cx, m, h.args, h.names, v, ts.1, h.env, ps.1),
    ensures
        stores_at(h.cx, m, h.args, h.names, v, ts.1, h.env, ps.0),
{
    let (args, p, q) = (h.args, ps.0, ps.1);
    lemma_cell_stays(m, args, kv, p, q);
    lemma_same_scalar(h.cx, m, args, v, p, v, q);
    assert(target_id(m, args, h.names, ts.1, p) == target_id(m, args, h.names, ts.1, q)) by {
        reveal(window_names_match);
        lemma_coordinate_key(m, args, p, 1);
        lemma_coordinate_key(m, args, q, 1);
        lemma_coordinate_key(m, args, p, 2);
        lemma_coordinate_key(m, args, q, 2);
        lemma_coordinate_key(m, args, p, 3);
        lemma_coordinate_key(m, args, q, 3);
    }
}

/// `vs` are the read of a group, the read through a window with the same words and the read by
/// position, on one side of the cut, field by field.
#[verifier::opaque]
spec fn group_slices(g: GroupKvRead, vs: (View, View, View), neg: bool) -> bool {
    &&& slices_of_both_reads(g.window_read, (vs.1, vs.2), neg)
    &&& vs.0.guards == group_guards(g, neg) && vs.2.guards == position_guards(g.window_read.kv, neg)
        && vs.2.rank == 6 && vs.2.bounds == read_box(
        g.window_read.kv,
        g.window_read.kv.max_rows_per_request,
    )
    &&& vs.0.cells == seq![
        Cell {
            buffer: g.window_read.kv.pool,
            offset: read_cell_offset(g.window_read.kv),
            dtype: g.window_read.kv.cell_type,
        },
    ] && vs.2.cells == vs.0.cells
    &&& vs.0.codec == vs.2.codec && vs.0.lane == linear_sum(0, seq![]) && vs.2.lane == linear_sum(
        0,
        seq![],
    )
}

/// The words that a point of the read of a group loads are there.
proof fn lemma_group_words(
    h: ReadContext,
    m: Mem,
    g: GroupKvRead,
    vs: (View, View, View),
    ts: (TargetName, TargetName),
    neg: bool,
    pt: Point,
)
    requires
        g.window_read.args_ok(h.args) && all_facts_hold(m, h.args, g),
        group_slices(g, vs, neg),
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: vs.2, target: ts.1 }, h.env),
        in_box(h.args, pt, 6, read_box(g.window_read.kv, g.window_read.window)),
    ensures
        table_words_defined(m, h.args, g.window_read.kv, g.window_read.tables.low, pt),
        window_start_value(m, h.args, g.window_read.tables.low, pt[0])->Some_0 >= 0
            && request_length_value(m, h.args, g.window_read.kv, pt[3])->Some_0
            <= g.window_read.kv.max_rows_per_request,
        listed_positions_value(m, h.args, g.window_read.tables.listed, pt[3]) is Some
            && group_end_value(m, h.args, g.high, pt[0]) is Some,
{
    reveal(all_facts_hold);
    reveal(group_slices);
    lemma_point_words(h, m, g.window_read, (vs.1, vs.2), ts, neg, pt);
    lemma_read_box_says(h.args, g.window_read.kv, g.window_read.window, pt);
    lemma_group_end_defined(m, h.args, g.window_read.kv, g.window_read.tables.low, g.high, pt[0]);
}

/// One point of [`lemma_group_points`].
proof fn lemma_group_point(
    h: ReadContext,
    m: Mem,
    g: GroupKvRead,
    vs: (View, View, View),
    ts: (TargetName, TargetName),
    neg: bool,
    pt: Point,
)
    requires
        g.window_read.args_ok(h.args) && all_facts_hold(m, h.args, g),
        window_names_match(g.window_read.tables.low, ts.0, ts.1),
        group_slices(g, vs, neg),
        holds(h.cx, m, h.args, h.names, MemAssert::Stores { view: vs.2, target: ts.1 }, h.env),
        in_box(h.args, pt, 6, read_box(g.window_read.kv, g.window_read.window)),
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
    let (kv, low, args) = (g.window_read.kv, g.window_read.tables.low, h.args);
    lemma_group_words(h, m, g, vs, ts, neg, pt);
    reveal(group_slices);
    lemma_group_defined(m, args, g, neg, pt);
    if guards_hold(m, args, pt, vs.0.guards) {
        let (p, q) = (point_by_position(m, args, low, pt), point_at_group_end(m, args, g, pt));
        lemma_arrives(m, args, g, neg, pt);
        lemma_stores_at_point(h, m, vs.2, ts.1, q);
        lemma_element_free_of_token(h, m, kv, low, vs.2, ts, (p, q));
        lemma_element_moves(h, m, kv, low, (vs.0, vs.2), ts, pt);
    }
}

/// **The read by position gives the read of a group** (`values_of_group::lemma_group_by_position`).
pub(crate) proof fn lemma_group_points(
    h: ReadContext,
    m: Mem,
    g: GroupKvRead,
    ts: (TargetName, TargetName),
    neg: bool,
)
    requires
        g.window_read.args_ok(h.args),
        window_names_match(g.window_read.tables.low, ts.0, ts.1),
        forall|i: int| 0 <= i < 7 ==> int_fact_holds(m, h.args, #[trigger] g.facts()[i]),
        holds(h.cx, m, h.args, h.names, g.window_read.by_position(ts.1, neg), h.env),
    ensures
        holds(h.cx, m, h.args, h.names, g.by_member(ts.0, neg), h.env),
{
    reveal(restrict);
    let (x, c, low, w, args) = (
        g.window_read,
        g.window_read.kv,
        g.window_read.tables.low,
        g.window_read.window,
        h.args,
    );
    let (ga, gx) = (
        guard_or_complement(old_length_cut_by_member(c, low), neg),
        guard_or_complement(old_length_cut(c), neg),
    );
    let (r0, r1, r2) = (group_read_view(g), window_read_view(c, x.tables, w), port_read_view(c));
    let va = View { guards: r0.guards.push(ga), ..r0 };
    let vb = View { guards: r1.guards.push(ga), ..r1 };
    let vx = View { guards: r2.guards.push(gx), ..r2 };
    lemma_all_facts_hold(m, args, g);
    lemma_window_view_slice(c, x.tables, w, ga);
    lemma_position_slice(c, gx);
    assert(va.rank == 6 && va.bounds == read_box(c, w) && va.cells == vb.cells && va.codec
        == vb.codec && va.lane == vb.lane && va.guards =~= group_guards(g, neg)) by {
        reveal(group_read_view);
        assert(r1.guards.len() == 6 && r1.guards =~= vb.guards.take(6)) by {
            assert(vb.guards.len() == 7);
        }
    }
    assert(group_slices(g, (va, vb, vx), neg)) by {
        assert(slices_of_both_reads(x, (vb, vx), neg)) by {
            reveal(slices_of_both_reads);
        }
        reveal(group_slices);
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
        lemma_group_point(h, m, g, (va, vb, vx), ts, neg, pt);
    }
}

// ---------------------------------------------------------------- Both pieces
/// The step of [`lemma_group_points`] at every memory, with its seven facts carried.
proof fn lemma_group_steps(
    args: Args,
    g: GroupKvRead,
    ts: (TargetName, TargetName),
    neg: bool,
    more: Seq<(MemAssert, IntFactSource)>,
    u: int,
)
    requires
        g.window_read.args_ok(args),
        window_names_match(g.window_read.tables.low, ts.0, ts.1),
        facts_of(more) == g.facts() && all_live(more, u),
    ensures
        steps_to(args, g.window_read.by_position(ts.1, neg), g.by_member(ts.0, neg), more, u),
{
    reveal(steps_to);
    let (a2, a) = (g.window_read.by_position(ts.1, neg), g.by_member(ts.0, neg));
    assert(more.len() == 7) by {
        assert(facts_of(more).len() == more.len() && g.facts().len() == 7);
    }
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, a2, env) && facts_live(
            more,
            u,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env)) by {
        if holds(cx, m, args, names, a2, env) && facts_live(more, u, m, args) {
            assert forall|i: int| 0 <= i < 7 implies int_fact_holds(
                m,
                args,
                #[trigger] g.facts()[i],
            ) by {
                reveal(facts_live);
                reveal(all_live);
                assert(facts_of(more)[i] == more[i].0 && fact_live_at(more[i].1, u));
            }
            lemma_group_points(ReadContext { cx, args, names, env }, m, g, ts, neg);
        }
    }
}

/// **Both pieces of the read by position, with the seven facts, give the read of a group**
/// (`values_of_group::lemma_group_found`).
pub(crate) proof fn lemma_group_pieces(
    d: DeploymentData,
    at: (nat, int),
    g: GroupKvRead,
    ts: (TargetName, TargetName),
    l: NameLink,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        at.0 < d.plans@.len(),
        contracts_named(d, at.0 as int),
        window_names_match(g.window_read.tables.low, ts.0, ts.1),
        forall|args: Args| #[trigger]
            params_in(args, d.plans@[at.0 as int].frame.params@) ==> g.window_read.args_ok(args),
        forall|args: Args| #[trigger]
            args_ok(d.den(), at.0, args) ==> facts_quiet(d.den(), at.0, args, at.1, more),
        facts_of(more) == g.facts() && all_live(more, at.1),
        piece_found(d.den(), at.0, at.1, g.window_read.by_position(ts.1, false)),
        named_found(d.den(), at.0, at.1, g.window_read.by_position(ts.1, true), l),
    ensures
        pieces_found(
            d.den(),
            at.0,
            at.1,
            MemAssert::Stores { view: group_read_view(g), target: ts.0 },
        ),
{
    let (dd, q, u) = (d.den(), at.0, at.1);
    let a = MemAssert::Stores { view: group_read_view(g), target: ts.0 };
    let cut = old_length_cut_by_member(g.window_read.kv, g.window_read.tables.low);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies steps_to(
        args,
        g.window_read.by_position(ts.1, false),
        g.by_member(ts.0, false),
        more,
        u,
    ) && steps_to(
        args,
        g.window_read.by_position(ts.1, true),
        g.by_member(ts.0, true),
        more,
        u,
    ) by {
        lemma_plan_den(d, q);
        lemma_frame_params(dd, q, args, d.plans@[q as int].frame);
        lemma_group_steps(args, g, ts, false, more, u);
        lemma_group_steps(args, g, ts, true, more, u);
    }
    lemma_piece_steps(
        dd,
        q,
        u,
        g.window_read.by_position(ts.1, false),
        g.by_member(ts.0, false),
        more,
    );
    lemma_named_steps(
        dd,
        q,
        u,
        g.window_read.by_position(ts.1, true),
        g.by_member(ts.0, true),
        more,
        l,
    );
    assert(cut.linear.stride_terms.len() == 0) by {
        reveal(old_length_cut);
        reveal(old_length_cut_by_member);
    }
    lemma_two_named_pieces(dd, q, u, a, (cut, l), restrict(a, cut));
}

} // verus!

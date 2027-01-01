//! **A read through a window that ends before the step** ([`check_old_rows_read`]): the port of a
//! unit that stores the step's rows itself and goes on with them (`Operand::Extended`). It has the
//! members of the read through a window whose positions a request had before the step, so its rows
//! are the entry fact's alone, in one piece.
//!
//! It is checked by position, as the whole read is ([`super::check_window_read_pieces`]): the read
//! of the positions below the old length ([`old_position_view`]) is one piece from an entry fact,
//! and three facts of the unit give the read by member from it ([`lemma_old_rows`]). The guard that
//! ends the members stands where the whole read has that of the row's own position, and says more:
//! a row of the step is no earlier than its request's first one, so a position below the old
//! length is below the row's own.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::alike::*;
#[cfg(verus_keep_ghost)]
use super::moves::*;
use coral_spec::execution::memory::View;

verus! {

// ---------------------------------------------------------------- The two reads
/// The read by member of the positions from before the step: `window_read_view` whose third guard
/// is `old_length(s) - 1 - low[t] - j`.
#[verifier::opaque]
pub open spec fn old_rows_view(
    kv: SameStepKvReadSpec,
    ws: WindowedReadTables,
    window: int,
) -> View {
    let all = window_read_view(kv, ws, window);
    View { guards: all.guards.update(2, old_length_cut_by_member(kv, ws.low)), ..all }
}

/// The same by position: `port_read_view` whose third guard is `old_length(s) - 1 - x`.
#[verifier::opaque]
pub open spec fn old_position_view(kv: SameStepKvReadSpec) -> View {
    let all = port_read_view(kv);
    View { guards: all.guards.update(2, old_length_cut(kv)), ..all }
}

// ---------------------------------------------------------------- The step from one to the other
/// Below the old length is below the row's own position, for a row of the request.
proof fn lemma_own_behind_cut(m: Mem, args: Args, x: WindowedKvRead, pt: Point)
    requires
        table_words_defined(m, args, x.kv, x.tables.low, pt),
        eval_affine(m, args, pt, read_guard_query_start(x.kv)) matches Some(v) && v >= 0,
        eval_affine(m, args, pt, old_length_cut_by_member(x.kv, x.tables.low)) matches Some(v) && v
            >= 0,
    ensures
        eval_affine(m, args, pt, window_guard_causal(x.kv, x.tables.low)) matches Some(v) && v >= 0,
{
    let (kv, low) = (x.kv, x.tables.low);
    let q = point_by_position(m, args, low, pt);
    lemma_read_query_guards(m, args, kv, pt);
    lemma_cut_member(m, args, kv, low, pt);
    lemma_cut_value(m, args, kv, q, false);
    lemma_own_moves(m, args, kv, low, pt);
    lemma_read_causal_guard(m, args, kv, q);
    lemma_unpacked_row_is_position(kv, q[1]);
}

/// The view by position, field by field.
proof fn lemma_old_position_parts(kv: SameStepKvReadSpec)
    ensures
        ({
            let v = old_position_view(kv);
            &&& v.rank == 6 && v.bounds == read_box(kv, kv.max_rows_per_request) && v.guards
                == seq![
                read_guard_query_start(kv),
                read_guard_query_end(kv),
                old_length_cut(kv),
                read_guard_row_lower(kv),
                read_guard_row_upper(kv),
            ]
            &&& v.cells == port_read_view(kv).cells && v.codec == port_read_view(kv).codec && v.lane
                == port_read_view(kv).lane
        }),
{
    reveal(old_position_view);
    reveal(port_read_view);
    assert(old_position_view(kv).guards =~= seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        old_length_cut(kv),
        read_guard_row_lower(kv),
        read_guard_row_upper(kv),
    ]);
}

/// The view by member, field by field.
proof fn lemma_old_rows_parts(kv: SameStepKvReadSpec, ws: WindowedReadTables, w: int)
    ensures
        ({
            let (v, all) = (old_rows_view(kv, ws, w), window_read_view(kv, ws, w));
            &&& v.rank == 6 && v.bounds == read_box(kv, w) && v.guards == seq![
                read_guard_query_start(kv),
                read_guard_query_end(kv),
                old_length_cut_by_member(kv, ws.low),
                window_guard_row_lower(kv, ws.low),
                window_guard_row_upper(kv, ws.low),
                window_guard_listed(kv, ws.listed),
            ]
            &&& v.cells == all.cells && v.codec == all.codec && v.lane == all.lane
        }),
{
    reveal(old_rows_view);
    reveal(window_read_view);
    assert(old_rows_view(kv, ws, w).guards =~= seq![
        read_guard_query_start(kv),
        read_guard_query_end(kv),
        old_length_cut_by_member(kv, ws.low),
        window_guard_row_lower(kv, ws.low),
        window_guard_row_upper(kv, ws.low),
        window_guard_listed(kv, ws.listed),
    ]);
}

/// `gs` hold at a point where each is a guard of `of` that holds there, at the place that `at`
/// says.
proof fn lemma_hold_among(
    m: Mem,
    args: Args,
    pt: Point,
    of: Seq<Affine>,
    gs: Seq<Affine>,
    at: spec_fn(int) -> int,
)
    requires
        guards_hold(m, args, pt, of),
        forall|k: int| 0 <= k < gs.len() ==> 0 <= #[trigger] at(k) < of.len() && gs[k] == of[at(k)],
    ensures
        guards_hold(m, args, pt, gs),
{
    assert forall|k: int| #![trigger eval_affine(m, args, pt, gs[k])] 0 <= k < gs.len() implies (
    eval_affine(m, args, pt, gs[k]) matches Some(g) && g >= 0) by {
        assert(gs[k] == of[at(k)]);
        assert(eval_affine(m, args, pt, of[at(k)]) matches Some(g) && g >= 0);
    }
}

/// The old side of the whole read by position: its five guards and the cut behind them.
spec fn old_side_view(kv: SameStepKvReadSpec) -> View {
    View { guards: port_read_view(kv).guards.push(old_length_cut(kv)), ..port_read_view(kv) }
}

/// The old side of the whole read by member.
spec fn old_side_by_member(kv: SameStepKvReadSpec, ws: WindowedReadTables, w: int) -> View {
    let all = window_read_view(kv, ws, w);
    View { guards: all.guards.push(old_length_cut_by_member(kv, ws.low)), ..all }
}

/// The five guards of the old rows by position have a value at a point of the box, and then so has
/// the one more of the whole read.
proof fn lemma_own_guard_defined(m: Mem, args: Args, x: WindowedKvRead, pt: Point)
    requires
        x.args_ok(args),
        int_fact_holds(m, args, window_start_fact(x.kv, x.tables.low)) && int_fact_holds(
            m,
            args,
            request_length_fact(x.kv, x.request_capacity),
        ),
        in_box(args, pt, 6, read_box(x.kv, x.kv.max_rows_per_request)),
        eval_affine(m, args, pt, read_guard_query_end(x.kv)) is Some,
    ensures
        eval_affine(m, args, pt, read_guard_causal(x.kv)) is Some,
{
    let kv = x.kv;
    lemma_six_coordinates(args, pt, read_box(kv, kv.max_rows_per_request));
    lemma_read_box_says(args, kv, kv.max_rows_per_request, pt);
    lemma_facts_say(m, args, kv, x.tables.low, x.request_capacity, pt[0], pt[3]);
    lemma_read_query_guards(m, args, kv, pt);
    lemma_read_causal_guard(m, args, kv, pt);
}

/// The old rows by position at one point of the whole read's old side.
proof fn lemma_old_side_at(h: ReadContext, m: Mem, x: WindowedKvRead, t: TargetName, pt: Point)
    requires
        x.args_ok(h.args),
        int_fact_holds(m, h.args, window_start_fact(x.kv, x.tables.low)) && int_fact_holds(
            m,
            h.args,
            request_length_fact(x.kv, x.request_capacity),
        ),
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            MemAssert::Stores { view: old_position_view(x.kv), target: t },
            h.env,
        ),
        in_box(h.args, pt, 6, read_box(x.kv, x.kv.max_rows_per_request)),
    ensures
        guards_defined(m, h.args, pt, old_side_view(x.kv).guards),
        guards_hold(m, h.args, pt, old_side_view(x.kv).guards) ==> stores_at(
            h.cx,
            m,
            h.args,
            h.names,
            old_side_view(x.kv),
            t,
            h.env,
            pt,
        ),
{
    hide(eval_affine);
    let (kv, args) = (x.kv, h.args);
    let (vo, vx) = (old_position_view(kv), old_side_view(kv));
    lemma_old_position_parts(kv);
    lemma_position_slice(kv, old_length_cut(kv));
    lemma_stores_at_point(h, m, vo, t, pt);
    assert(eval_affine(m, args, pt, vo.guards[1]) is Some);
    lemma_own_guard_defined(m, args, x, pt);
    let at = |k: int|
        if k == 5 {
            2int
        } else {
            k
        };
    assert forall|k: int| 0 <= k < vx.guards.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        vx.guards[k],
    )) is Some by {
        if k != 2 {
            assert(vx.guards[k] == vo.guards[at(k)]);
        }
    }
    if guards_hold(m, args, pt, vx.guards) {
        let there = |k: int|
            if k == 2 {
                5int
            } else {
                k
            };
        lemma_hold_among(m, args, pt, vx.guards, vo.guards, there);
        assert(view_scalar(h.cx, m, args, vx, pt) == view_scalar(h.cx, m, args, vo, pt));
    }
}

/// The old rows by position are the old side of the whole read by position, whose one guard more
/// has a value.
proof fn lemma_old_side(h: ReadContext, m: Mem, x: WindowedKvRead, t: TargetName)
    requires
        x.args_ok(h.args),
        int_fact_holds(m, h.args, window_start_fact(x.kv, x.tables.low)) && int_fact_holds(
            m,
            h.args,
            request_length_fact(x.kv, x.request_capacity),
        ),
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            MemAssert::Stores { view: old_position_view(x.kv), target: t },
            h.env,
        ),
    ensures
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            MemAssert::Stores { view: old_side_view(x.kv), target: t },
            h.env,
        ),
{
    let vx = old_side_view(x.kv);
    lemma_position_slice(x.kv, old_length_cut(x.kv));
    assert forall|pt: Point| #[trigger]
        in_box(h.args, pt, vx.rank, vx.bounds) implies guards_defined(m, h.args, pt, vx.guards) && (
    guards_hold(m, h.args, pt, vx.guards) ==> stores_at(
        h.cx,
        m,
        h.args,
        h.names,
        vx,
        t,
        h.env,
        pt,
    )) by {
        lemma_old_side_at(h, m, x, t, pt);
    }
}

/// Where the guards of the old rows hold, so do those of the whole read's old side: the one more
/// follows from the cut.
proof fn lemma_whole_guards_hold(m: Mem, args: Args, x: WindowedKvRead, pt: Point)
    requires
        table_words_defined(m, args, x.kv, x.tables.low, pt),
        guards_hold(m, args, pt, old_rows_view(x.kv, x.tables, x.window).guards),
    ensures
        guards_hold(m, args, pt, old_side_by_member(x.kv, x.tables, x.window).guards),
{
    hide(eval_affine);
    let (vo, va) = (
        old_rows_view(x.kv, x.tables, x.window),
        old_side_by_member(x.kv, x.tables, x.window),
    );
    lemma_old_rows_parts(x.kv, x.tables, x.window);
    lemma_window_view_slice(x.kv, x.tables, x.window, old_length_cut_by_member(x.kv, x.tables.low));
    assert(eval_affine(m, args, pt, vo.guards[0]) matches Some(g) && g >= 0);
    assert(eval_affine(m, args, pt, vo.guards[2]) matches Some(g) && g >= 0);
    lemma_own_behind_cut(m, args, x, pt);
    let at = |k: int|
        if k == 6 {
            2int
        } else {
            k
        };
    assert forall|k: int|
        #![trigger eval_affine(m, args, pt, va.guards[k])]
        0 <= k < va.guards.len() implies (eval_affine(m, args, pt, va.guards[k]) matches Some(g)
        && g >= 0) by {
        if k != 2 {
            assert(va.guards[k] == vo.guards[at(k)]);
            assert(eval_affine(m, args, pt, vo.guards[at(k)]) matches Some(g) && g >= 0);
        }
    }
}

/// The old rows by member at one point, from the whole read's old side there.
proof fn lemma_old_rows_at(
    h: ReadContext,
    m: Mem,
    x: WindowedKvRead,
    ts: (TargetName, TargetName),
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
        slices_of_both_reads(
            x,
            (old_side_by_member(x.kv, x.tables, x.window), old_side_view(x.kv)),
            false,
        ),
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            MemAssert::Stores { view: old_side_view(x.kv), target: ts.1 },
            h.env,
        ),
        in_box(h.args, pt, 6, read_box(x.kv, x.window)),
    ensures
        ({
            let vo = old_rows_view(x.kv, x.tables, x.window);
            &&& guards_defined(m, h.args, pt, vo.guards)
            &&& guards_hold(m, h.args, pt, vo.guards) ==> stores_at(
                h.cx,
                m,
                h.args,
                h.names,
                vo,
                ts.0,
                h.env,
                pt,
            )
        }),
{
    hide(eval_affine);
    let (kv, low, w, args) = (x.kv, x.tables.low, x.window, h.args);
    let vs = (old_side_by_member(kv, x.tables, w), old_side_view(kv));
    let (vo, va) = (old_rows_view(kv, x.tables, w), vs.0);
    lemma_old_rows_parts(kv, x.tables, w);
    lemma_window_view_slice(kv, x.tables, w, old_length_cut_by_member(kv, low));
    lemma_point_by_position(h, m, x, vs, ts, false, pt);
    // Guard 2 of the old rows is the last of the whole read's old side; the others have their
    // places.
    let there = |k: int|
        if k == 2 {
            6int
        } else {
            k
        };
    assert forall|k: int| 0 <= k < vo.guards.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        vo.guards[k],
    )) is Some by {
        assert(vo.guards[k] == va.guards[there(k)]);
    }
    if guards_hold(m, args, pt, vo.guards) {
        lemma_point_words(h, m, x, vs, ts, false, pt);
        lemma_whole_guards_hold(m, args, x, pt);
        assert(view_scalar(h.cx, m, args, vo, pt) == view_scalar(h.cx, m, args, va, pt));
    }
}

/// **The old rows by position give the old rows by member**, at one memory where the three facts
/// hold.
proof fn lemma_old_rows(h: ReadContext, m: Mem, x: WindowedKvRead, ts: (TargetName, TargetName))
    requires
        x.args_ok(h.args),
        window_names_match(x.tables.low, ts.0, ts.1),
        int_fact_holds(m, h.args, window_start_fact(x.kv, x.tables.low)) && int_fact_holds(
            m,
            h.args,
            request_length_fact(x.kv, x.request_capacity),
        ),
        int_fact_holds(m, h.args, listed_positions_fact(x.kv, x.tables.listed)),
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            MemAssert::Stores { view: old_position_view(x.kv), target: ts.1 },
            h.env,
        ),
    ensures
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            MemAssert::Stores { view: old_rows_view(x.kv, x.tables, x.window), target: ts.0 },
            h.env,
        ),
{
    let (kv, ws, w) = (x.kv, x.tables, x.window);
    let vo = old_rows_view(kv, ws, w);
    lemma_old_side(h, m, x, ts.1);
    lemma_old_rows_parts(kv, ws, w);
    lemma_window_view_slice(kv, ws, w, old_length_cut_by_member(kv, ws.low));
    lemma_position_slice(kv, old_length_cut(kv));
    assert(slices_of_both_reads(x, (old_side_by_member(kv, ws, w), old_side_view(kv)), false)) by {
        reveal(slices_of_both_reads);
    }
    assert forall|pt: Point| #[trigger]
        in_box(h.args, pt, vo.rank, vo.bounds) implies guards_defined(m, h.args, pt, vo.guards) && (
    guards_hold(m, h.args, pt, vo.guards) ==> stores_at(
        h.cx,
        m,
        h.args,
        h.names,
        vo,
        ts.0,
        h.env,
        pt,
    )) by {
        lemma_old_rows_at(h, m, x, ts, pt);
    }
}

/// The carried facts are the three of the read, one by one, and each is live at the unit.
proof fn lemma_three_carried(
    x: WindowedKvRead,
    more: Seq<(MemAssert, IntFactSource)>,
    u: int,
    m: Mem,
    args: Args,
)
    requires
        facts_of(more) == x.facts() && all_live(more, u),
        facts_live(more, u, m, args),
    ensures
        int_fact_holds(m, args, window_start_fact(x.kv, x.tables.low)),
        int_fact_holds(m, args, request_length_fact(x.kv, x.request_capacity)),
        int_fact_holds(m, args, listed_positions_fact(x.kv, x.tables.listed)),
{
    reveal(all_live);
    reveal(facts_live);
    let (said, want) = (facts_of(more), x.facts());
    assert(said.len() == more.len() && want.len() == 3);
    assert(said[0] == more[0].0 && said[1] == more[1].0 && said[2] == more[2].0);
    assert(int_fact_holds(m, args, more[0].0) && int_fact_holds(m, args, more[1].0)
        && int_fact_holds(m, args, more[2].0));
}

/// The same at every memory, with the three facts carried.
proof fn lemma_old_rows_step(
    args: Args,
    x: WindowedKvRead,
    ts: (TargetName, TargetName),
    more: Seq<(MemAssert, IntFactSource)>,
    u: int,
)
    requires
        x.args_ok(args),
        window_names_match(x.tables.low, ts.0, ts.1),
        facts_of(more) == x.facts() && all_live(more, u),
    ensures
        steps_to(
            args,
            MemAssert::Stores { view: old_position_view(x.kv), target: ts.1 },
            MemAssert::Stores { view: old_rows_view(x.kv, x.tables, x.window), target: ts.0 },
            more,
            u,
        ),
{
    reveal(steps_to);
    let (a2, a) = (
        MemAssert::Stores { view: old_position_view(x.kv), target: ts.1 },
        MemAssert::Stores { view: old_rows_view(x.kv, x.tables, x.window), target: ts.0 },
    );
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, a2, env) && facts_live(
            more,
            u,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env)) by {
        if holds(cx, m, args, names, a2, env) && facts_live(more, u, m, args) {
            lemma_three_carried(x, more, u, m, args);
            lemma_old_rows(ReadContext { cx, args, names, env }, m, x, ts);
        }
    }
}

/// A step from a read with one piece from an entry fact gives a read with one.
proof fn lemma_entry_piece_steps(
    dd: Deployment,
    q: nat,
    c: int,
    a2: MemAssert,
    a: MemAssert,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        entry_piece_found(dd, q, c, a2),
        forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> facts_quiet(dd, q, args, c, more) && steps_to(
                args,
                a2,
                a,
                more,
                c,
            ),
    ensures
        entry_piece_found(dd, q, c, a),
{
    reveal(entry_piece_found);
    reveal(piece_ok);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies exists|pc: ValPiece|
     #[trigger]
        piece_ok(dd, q, args, c, a, pc) && pc.0 is Entry by {
        let p = choose|p: ValPiece| #[trigger] piece_ok(dd, q, args, c, a2, p) && p.0 is Entry;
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

// ---------------------------------------------------------------- The forms, as data
/// `old_rows_view` as data.
fn old_rows_view_data(kv: &SameStepKvReadData, ws: &WindowedReadTables, window: i64) -> (r:
    ViewData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == old_rows_view(kv.den(), *ws, window as int),
{
    let all = window_read_view_data(kv, ws, window);
    let cut = append_window_start(old_length_cut_data(kv), &ws.low, -1);
    let ghost want = old_rows_view(kv.den(), *ws, window as int);
    let ghost guards = window_read_view(kv.den(), *ws, window as int).guards;
    proof {
        reveal(ViewData::den);
        reveal(old_rows_view);
        reveal(old_length_cut_by_member);
        assert(guards.len() == 6) by {
            reveal(window_read_view);
        }
        assert(affines_den(all.guards@) == guards);
        assert(all.guards@.len() == 6);
    }
    let r = with_third_guard(all, cut);
    proof {
        assert(r.den() == want);
    }
    r
}

/// `old_position_view` as data.
fn old_position_view_data(kv: &SameStepKvReadData) -> (r: ViewData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == old_position_view(kv.den()),
{
    let all = port_read_view_data(kv);
    let cut = old_length_cut_data(kv);
    let ghost guards = port_read_view(kv.den()).guards;
    proof {
        reveal(ViewData::den);
        reveal(old_position_view);
        assert(guards.len() == 5) by {
            reveal(port_read_view);
        }
        assert(affines_den(all.guards@) == guards);
        assert(all.guards@.len() == 5);
    }
    with_third_guard(all, cut)
}

/// `v` with `g` for its third guard.
fn with_third_guard(v: ViewData, g: AffineData) -> (r: ViewData)
    requires
        v.guards@.len() > 2,
    ensures
        r.den() == (View { guards: v.den().guards.update(2, g.den()), ..v.den() }),
{
    let ghost (was, last) = (v.den(), g.den());
    let mut r = v;
    let mut guards = r.guards;
    guards.set(2, g);
    r.guards = guards;
    proof {
        reveal(ViewData::den);
        assert(affines_den(r.guards@) =~= was.guards.update(2, last));
    }
    r
}

// ---------------------------------------------------------------- The check
/// The read names its members from a word of the row and ends before the step: the guard that ends
/// them has the request's first row and that word, beside the length and the end of its rows. A
/// guess: the forms are compared whole later.
pub(crate) fn ends_before_step(v: &ViewData, t: &TargetData) -> (r: bool) {
    t.index.words.len() == 1 && v.guards.len() == 6 && v.guards[2].words.len() == 4
}

/// **A read through a window of the positions from before the step, in one piece from an entry
/// fact**: the read by position has `pc`, and the unit states the three facts from which the read
/// by member follows.
pub(crate) fn check_old_rows_read(
    d: &DeploymentData,
    rd: &ReadAt,
    read: (&ViewData, &TargetData),
    pc: &PieceData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r is Ok ==> entry_piece_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            MemAssert::Stores { view: read.0.den(), target: read.1.den() },
        ),
{
    let ((v, t), q, c, at) = (read, rd.q, rd.c, rd.at);
    let no = || -> (e: Refusal) { refuse_piece(q, at, CAUSE_WINDOW_READ_FORM, vec![]) };
    if c >= d.plans[q].units.len() || !matches!(pc.src, ValSrcData::Entry(_)) {
        return Err(no());
    }
    let (k, un) = (contract_at(d, q, c), &d.plans[q].units[c]);
    let Some(e) = find_event_that_says(k, un, v, t) else { return Err(no()) };
    let pre = &k.events[e].int_pre;
    let Some((kv, ws, window, b)) = read_data_of_window(v, t, pre) else { return Err(no()) };
    let tx = build_position_target(t);
    if !(view_eq(v, &old_rows_view_data(&kv, &ws, window)) && check_window_names(&ws.low, t, &tx)
        && check_window_args(&kv, b, &d.plans[q].frame.params)) {
        return Err(no());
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
        _ => return Err(no()),
    };
    let (more, said, _) = check_facts(d, q, c, &facts, rd.spans, (at.0, at.1, 0), steps)?;
    if said.len() != 3 || !check_same_fact(&said[0], &low_said) || !check_same_fact(
        &said[1],
        &len_said,
    ) || !check_same_fact(&said[2], &listed_said) {
        return Err(no());
    }
    let old = old_position_view_data(&kv);
    check_piece(d, rd, (&old, &tx), pc, 0, wix, steps)?;
    proof {
        let x = WindowedKvRead {
            kv: kv.den(),
            tables: ws,
            window: window as int,
            request_capacity: b as int,
        };
        let (dd, ts) = (d.den(), (t.den(), tx.den()));
        let (a2, a) = (
            MemAssert::Stores { view: old_position_view(x.kv), target: ts.1 },
            MemAssert::Stores { view: old_rows_view(x.kv, x.tables, x.window), target: ts.0 },
        );
        reveal(stores_den);
        assert(facts_of(more@) =~= x.facts()) by {
            assert(asserts_den(said@).len() == 3);
            assert(asserts_den(said@)[0] == said@[0].den() && asserts_den(said@)[1]
                == said@[1].den() && asserts_den(said@)[2] == said@[2].den());
        }
        assert forall|args: Args| #[trigger] args_ok(dd, q as nat, args) implies facts_quiet(
            dd,
            q as nat,
            args,
            c as int,
            more@,
        ) && steps_to(args, a2, a, more@, c as int) by {
            lemma_plan_den(*d, q as nat);
            lemma_frame_params(dd, q as nat, args, d.plans@[q as int].frame);
            lemma_old_rows_step(args, x, ts, more@, c as int);
        }
        lemma_entry_piece_steps(dd, q as nat, c as int, a2, a, more@);
    }
    Ok(())
}

} // verus!

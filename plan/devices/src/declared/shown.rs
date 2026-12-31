//! **An input shows its items no more rows than are read** (`rows_shown`). A declaration says of an
//! input which cell each item is shown, and its events say what is loaded. An input that shows item
//! `t` row `t` of a buffer of which a launch reads fewer rows gives the last items a value that
//! nobody loaded.
//!
//! It is asked of a place that goes by the item in steps, `t` or `t / n`, and of a buffer that some
//! event reads in steps of the same size. It says nothing of a place that goes by an index word,
//! nor of where a read begins.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::DeclaredKernel;
use super::read::top;
use coral_plan_analysis::ranges::Ivl;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in as args_in;
use coral_plan_ir::data::{EventData, LinearData, VarData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::linears_den;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::linear_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{*, View};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_is_ordered, lemma_div_nonincreasing};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- What is claimed
/// The place in a step of `by` bytes that a variable of the item gives: `(by, n)` for item `t` in
/// row `t / n`.
spec fn row_step(t: (i64, VarData)) -> Option<(i64, u64)> {
    match t.1 {
        VarData::Dim(0) => Some((t.0, 1)),
        VarData::ItemDiv(n) => if n > 0 {
            Some((t.0, n))
        } else {
            None
        },
        _ => None,
    }
}

/// Coordinate `d` of the read `w` steps by `by` bytes through buffer `b`.
spec fn steps(w: ViewData, d: int, b: BufferIx, by: i64) -> bool {
    0 <= d < w.bounds@.len() && exists|c: int, t: int|
        0 <= c < w.cells@.len() && w.cells@[c].buffer == b && 0 <= t
            < w.cells@[c].offset.linear.terms@.len()
            && #[trigger] w.cells@[c].offset.linear.terms@[t] == (by, VarData::Dim(d as u64))
}

/// Row `t / n` of each item `t` of `v` lies below the bound of coordinate `d` of the read `w`.
spec fn covers(ps: Seq<Ivl>, v: ViewData, n: u64, w: ViewData, d: int) -> bool {
    forall|args: Args, pt: Point|
        args_in(args, ps) && #[trigger] in_box(args, pt, v.rank as nat, linears_den(v.bounds@))
            && pt.len() > 0 ==> (eval_linear(args, pt, w.bounds@[d].den()) matches Some(rows)
            && pt[0] / (n as int) < rows)
}

/// The read `k` of event `e` steps so and is long enough.
spec fn is_long(
    ps: Seq<Ivl>,
    es: Seq<EventData>,
    v: ViewData,
    b: BufferIx,
    by: i64,
    n: u64,
    at: (int, int, int),
) -> bool {
    let (e, k, d) = at;
    0 <= e < es.len() && 0 <= k < es[e].reads@.len() && steps(es[e].reads@[k], d, b, by) && covers(
        ps,
        v,
        n,
        es[e].reads@[k],
        d,
    )
}

/// No event reads buffer `b` in steps of `by`.
spec fn no_step(es: Seq<EventData>, b: BufferIx, by: i64) -> bool {
    forall|e: int, k: int, d: int|
        0 <= e < es.len() && 0 <= k < es[e].reads@.len() ==> !#[trigger] steps(
            es[e].reads@[k],
            d,
            b,
            by,
        )
}

/// Each place of `v` that goes by the item in steps has its rows read.
spec fn view_shown(ps: Seq<Ivl>, es: Seq<EventData>, v: ViewData) -> bool {
    forall|c: int, t: int|
        #![trigger v.cells@[c].offset.linear.terms@[t]]
        0 <= c < v.cells@.len() && 0 <= t < v.cells@[c].offset.linear.terms@.len() ==> {
            let b = v.cells@[c].buffer;
            row_step(v.cells@[c].offset.linear.terms@[t]) matches Some(s) ==> no_step(es, b, s.0)
                || exists|at: (int, int, int)| is_long(ps, es, v, b, s.0, s.1, at)
        }
}

/// **Each input of `x` that goes through a buffer item by item, or some items a row, shows no row
/// behind those that an event reads in such steps**, where one does.
pub closed spec fn rows_shown(x: DeclaredKernel) -> bool {
    forall|i: int|
        0 <= i < x.contract.inputs@.len() ==> view_shown(
            x.params@,
            x.contract.events@,
            (#[trigger] x.contract.inputs@[i]).view,
        )
}

// ---------------------------------------------------------------- The check
/// Whether the bound `rows` is above row `t / n` of each item `t` below `items`.
fn check_above(ps: &Vec<Ivl>, v: &ViewData, n: u64, rows: &LinearData) -> (r: bool)
    requires
        n > 0,
    ensures
        r ==> forall|args: Args, pt: Point|
            args_in(args, ps@) && #[trigger] in_box(args, pt, v.rank as nat, linears_den(v.bounds@))
                && pt.len() > 0 ==> (eval_linear(args, pt, rows.den()) matches Some(x) && pt[0] / (
            n as int) < x),
{
    if v.bounds.is_empty() {
        proof {
            assert forall|args: Args, pt: Point| #[trigger]
                in_box(args, pt, v.rank as nat, linears_den(v.bounds@)) implies pt.len() == 0 by {}
        }
        return true;
    }
    let items = &v.bounds[0];
    if linear_eq(items, rows) {
        proof {
            assert forall|args: Args, pt: Point|
                args_in(args, ps@) && #[trigger] in_box(
                    args,
                    pt,
                    v.rank as nat,
                    linears_den(v.bounds@),
                ) && pt.len() > 0 implies (eval_linear(args, pt, rows.den()) matches Some(x)
                && pt[0] / (n as int) < x) by {
                assert(linears_den(v.bounds@)[0] == items.den());
                assert(eval_linear(args, pt, linears_den(v.bounds@)[0]) is Some);
                lemma_div_nonincreasing(pt[0], n as int);
            }
        }
        return true;
    }
    if !rows.terms.is_empty() || !rows.stride_terms.is_empty() || n > i64::MAX as u64 {
        return false;
    }
    let Some(most) = top(items, ps) else {
        return false;
    };
    let last = if most > 0 {
        (most - 1) as u64 / n
    } else {
        0
    };
    if most > 0 && (rows.constant <= 0 || last >= rows.constant as u64) {
        return false;
    }
    proof {
        assert forall|args: Args, pt: Point|
            args_in(args, ps@) && #[trigger] in_box(args, pt, v.rank as nat, linears_den(v.bounds@))
                && pt.len() > 0 implies (eval_linear(args, pt, rows.den()) matches Some(x) && pt[0]
            / (n as int) < x) by {
            assert(linears_den(v.bounds@)[0] == items.den());
            assert(eval_linear(args, pt, linears_den(v.bounds@)[0]) is Some);
            assert(eval_linear(args, pt, items.den()) is Some);
            assert(0 <= pt[0] < most);
            lemma_div_is_ordered(pt[0], most - 1, n as int);
            assert(sum_terms(args, pt, rows.den().terms, 0) == Some(0int));
            assert(sum_strides(args, pt, rows.den().stride_terms, 0) == Some(0int));
        }
    }
    true
}

/// What the read `w` says of the step `by` through `b`: whether a coordinate steps so, and whether
/// one of them is long enough.
fn ask_read(ps: &Vec<Ivl>, v: &ViewData, n: u64, w: &ViewData, b: BufferIx, by: i64) -> (r: (
    bool,
    Option<u64>,
))
    requires
        n > 0,
    ensures
        !r.0 ==> forall|d: int| !#[trigger] steps(*w, d, b, by),
        r.1 matches Some(d) ==> steps(*w, d as int, b, by) && covers(ps@, *v, n, *w, d as int),
{
    let mut any = false;
    let mut c: usize = 0;
    while c < w.cells.len()
        invariant
            c <= w.cells@.len(),
            n > 0,
            !any ==> forall|j: int, t: int|
                0 <= j < c && w.cells@[j].buffer == b && 0 <= t
                    < w.cells@[j].offset.linear.terms@.len() ==> !is_step(
                    *w,
                    by,
                    #[trigger] w.cells@[j].offset.linear.terms@[t],
                ),
        decreases w.cells@.len() - c,
    {
        if w.cells[c].buffer.0 == b.0 {
            let ts = &w.cells[c].offset.linear.terms;
            let mut t: usize = 0;
            while t < ts.len()
                invariant
                    t <= ts@.len(),
                    c < w.cells@.len(),
                    n > 0,
                    w.cells@[c as int].buffer == b,
                    ts@ == w.cells@[c as int].offset.linear.terms@,
                    !any ==> forall|j: int, i: int|
                        (0 <= j < c || j == c && i < t) && w.cells@[j].buffer == b && 0 <= i
                            < w.cells@[j].offset.linear.terms@.len() ==> !is_step(
                            *w,
                            by,
                            #[trigger] w.cells@[j].offset.linear.terms@[i],
                        ),
                decreases ts@.len() - t,
            {
                if let VarData::Dim(d) = ts[t].1 {
                    if ts[t].0 == by && d < w.bounds.len() as u64 {
                        any = true;
                        let at = d as usize;
                        proof {
                            assert(w.cells@[c as int].offset.linear.terms@[t as int] == (
                                by,
                                VarData::Dim(d as int as u64),
                            ));
                            assert(steps(*w, d as int, b, by));
                        }
                        if check_above(ps, v, n, &w.bounds[at]) {
                            assert(covers(ps@, *v, n, *w, d as int));
                            return (true, Some(d));
                        }
                    }
                }
                t += 1;
            }
        }
        c += 1;
    }
    (any, None)
}

/// The term `t` of a read is a coordinate that steps by `by`.
spec fn is_step(w: ViewData, by: i64, t: (i64, VarData)) -> bool {
    t.0 == by && (t.1 matches VarData::Dim(d) && d < w.bounds@.len())
}

fn check_place(
    ps: &Vec<Ivl>,
    es: &Vec<EventData>,
    v: &ViewData,
    b: BufferIx,
    by: i64,
    n: u64,
) -> (r: bool)
    requires
        n > 0,
    ensures
        r ==> no_step(es@, b, by) || exists|at: (int, int, int)|
            is_long(ps@, es@, *v, b, by, n, at),
{
    let mut any = false;
    let mut e: usize = 0;
    while e < es.len()
        invariant
            e <= es@.len(),
            n > 0,
            !any ==> forall|i: int, k: int, d: int|
                0 <= i < e && 0 <= k < es@[i].reads@.len() ==> !#[trigger] steps(
                    es@[i].reads@[k],
                    d,
                    b,
                    by,
                ),
        decreases es@.len() - e,
    {
        let ws = &es[e].reads;
        let mut k: usize = 0;
        while k < ws.len()
            invariant
                k <= ws@.len(),
                e < es@.len(),
                n > 0,
                ws@ == es@[e as int].reads@,
                !any ==> forall|i: int, j: int, d: int|
                    (0 <= i < e || i == e && j < k) && 0 <= j < es@[i].reads@.len()
                        ==> !#[trigger] steps(es@[i].reads@[j], d, b, by),
            decreases ws@.len() - k,
        {
            let (one, long) = ask_read(ps, v, n, &ws[k], b, by);
            if let Some(d) = long {
                assert(is_long(ps@, es@, *v, b, by, n, (e as int, k as int, d as int)));
                return true;
            }
            any = any || one;
            k += 1;
        }
        e += 1;
    }
    !any
}

fn check_view_shown(ps: &Vec<Ivl>, es: &Vec<EventData>, v: &ViewData) -> (r: bool)
    ensures
        r ==> view_shown(ps@, es@, *v),
{
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
            forall|i: int, j: int|
                #![trigger v.cells@[i].offset.linear.terms@[j]]
                0 <= i < c && 0 <= j < v.cells@[i].offset.linear.terms@.len() ==> place_shown(
                    ps@,
                    es@,
                    *v,
                    i,
                    j,
                ),
        decreases v.cells@.len() - c,
    {
        let ts = &v.cells[c].offset.linear.terms;
        let b = BufferIx(v.cells[c].buffer.0);
        let mut t: usize = 0;
        while t < ts.len()
            invariant
                t <= ts@.len(),
                c < v.cells@.len(),
                b == v.cells@[c as int].buffer,
                ts@ == v.cells@[c as int].offset.linear.terms@,
                forall|i: int, j: int|
                    #![trigger v.cells@[i].offset.linear.terms@[j]]
                    (0 <= i < c || i == c && j < t) && 0 <= j
                        < v.cells@[i].offset.linear.terms@.len() ==> place_shown(
                        ps@,
                        es@,
                        *v,
                        i,
                        j,
                    ),
            decreases ts@.len() - t,
        {
            let step = match ts[t].1 {
                VarData::Dim(0) => Some(1u64),
                VarData::ItemDiv(n) => if n > 0 {
                    Some(n)
                } else {
                    None
                },
                _ => None,
            };
            let ghost own = v.cells@[c as int].offset.linear.terms@[t as int];
            assert(own == ts@[t as int]);
            match step {
                Some(n) => {
                    if !check_place(ps, es, v, b, ts[t].0, n) {
                        return false;
                    }
                    proof {
                        assert(row_step(own) == Some((own.0, n)));
                        lemma_place_shown(ps@, es@, *v, c as int, t as int, n);
                    }
                },
                None => {
                    assert(row_step(own) is None);
                    assert(place_shown(ps@, es@, *v, c as int, t as int));
                },
            }
            t += 1;
        }
        c += 1;
    }
    true
}

/// One place of [`view_shown`].
spec fn place_shown(ps: Seq<Ivl>, es: Seq<EventData>, v: ViewData, c: int, t: int) -> bool {
    let b = v.cells@[c].buffer;
    row_step(v.cells@[c].offset.linear.terms@[t]) matches Some(s) ==> no_step(es, b, s.0) || exists|
        at: (int, int, int),
    |
        is_long(ps, es, v, b, s.0, s.1, at)
}

/// What `check_place` gives, as one place of the statement.
proof fn lemma_place_shown(ps: Seq<Ivl>, es: Seq<EventData>, v: ViewData, c: int, t: int, n: u64)
    requires
        row_step(v.cells@[c].offset.linear.terms@[t]) == Some(
            (v.cells@[c].offset.linear.terms@[t].0, n),
        ),
        no_step(es, v.cells@[c].buffer, v.cells@[c].offset.linear.terms@[t].0) || exists|
            at: (int, int, int),
        |
            is_long(ps, es, v, v.cells@[c].buffer, v.cells@[c].offset.linear.terms@[t].0, n, at),
    ensures
        place_shown(ps, es, v, c, t),
{
    let (b, by) = (v.cells@[c].buffer, v.cells@[c].offset.linear.terms@[t].0);
    if !no_step(es, b, by) {
        let at = choose|at: (int, int, int)| is_long(ps, es, v, b, by, n, at);
        let s: (i64, u64) = row_step(v.cells@[c].offset.linear.terms@[t])->0;
        assert(s.0 == by && s.1 == n);
        assert(is_long(ps, es, v, b, s.0, s.1, at));
    }
}

/// Whether each input of `x` is shown to give its items no more rows than are read.
pub fn check_rows_shown(x: &DeclaredKernel) -> (r: bool)
    ensures
        r ==> rows_shown(*x),
{
    let mut i: usize = 0;
    while i < x.contract.inputs.len()
        invariant
            i <= x.contract.inputs@.len(),
            forall|j: int|
                0 <= j < i ==> view_shown(
                    x.params@,
                    x.contract.events@,
                    (#[trigger] x.contract.inputs@[j]).view,
                ),
        decreases x.contract.inputs@.len() - i,
    {
        if !check_view_shown(&x.params, &x.contract.events, &x.contract.inputs[i].view) {
            return false;
        }
        i += 1;
    }
    true
}

} // verus!

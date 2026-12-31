//! How far a read of the cache can begin before the first position: a guard and a linear form of
//! the plan's numbers, found and proved.
#[cfg(verus_keep_ghost)]
use coral_math::blocks::lemma_by_sign;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{in_ranges, lemma_const_at, params_in, val_in, within};
#[cfg(verus_keep_ghost)]
use crate::pool_reads::{index_is, lemma_eval_is_linear_value, lemma_one_word, lemma_word_at, word_at};
#[cfg(verus_keep_ghost)]
use super::{ReadFound, bound_form, place_bytes, point_from, read_form, reads_from, splits, sum_under};
#[cfg(verus_keep_ghost)]
use super::stored::lemma_in_the_box;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use super::Bound;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::kind_eq;
use coral_plan_analysis::ranges::{Ivl, linear_range};
use coral_plan_units::paged_read::TableAt;
use coral_spec::execution::memory::{*, View};
use coral_spec::model::value::WordKindData;
use crate::pool_reads::{check_index_is, form_low};
use crate::reach_lin::*;
use super::{CachedPositionShape, FirstTable};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// `splits`, with the range that is found; `a` and `b` are two coordinates of the term with their
/// coefficients, or a coefficient is 0.
pub(super) fn split_range(
    f: &FrameData,
    ds: &Vec<Ivl>,
    l: &LinearData,
    a: (usize, i64),
    b: (usize, i64),
) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> splits(
            *f,
            ds@,
            l.den(),
            (a.0 as int, a.1 as int),
            (b.0 as int, b.1 as int),
            s,
        ),
{
    if a.1 == i64::MIN || b.1 == i64::MIN {
        return None;
    }
    // The term without the two: a guess, which the difference below holds against the term.

    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut k: usize = 0;
    while k < l.terms.len()
        decreases l.terms@.len() - k,
    {
        match &l.terms[k].1 {
            VarData::Dim(x) => {
                let c = l.terms[k].0;
                let (is_a, is_b) = (*x == a.0 as u64 && c == a.1, *x == b.0 as u64 && c == b.1);
                if !is_a && !is_b {
                    terms.push((c, VarData::Dim(*x)));
                }
            },
            VarData::Param(x) => terms.push((l.terms[k].0, VarData::Param(*x))),
            _ => return None,
        }
        k += 1;
    }
    let rest = LinearData { constant: l.constant, terms, stride_terms: Vec::new() };
    let mut r = form_zero();
    if !add_scaled_linear(&mut r, l, 1) {
        return None;
    }
    let ghost r1 = r;
    if !add_scaled_linear(&mut r, &rest, -1) {
        return None;
    }
    let ghost r2 = r;
    if !form_var(&mut r, (0, a.0 as u64), -a.1) {
        return None;
    }
    let ghost r3 = r;
    if !form_var(&mut r, (0, b.0 as u64), -b.1) || !form_flat(&r) || r.c != 0 {
        return None;
    }
    let s = linear_range(&rest, &f.params, ds)?;
    proof {
        reveal(splits);
        let (d, e) = (l.den(), rest.den());
        assert forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, f.params@, ds@) && 0 <= a.0 < pt.len() && 0 <= b.0
                < pt.len() implies (eval_linear(args, pt, d) matches Some(v) ==> s.0 <= v - a.1
            * pt[a.0 as int] - b.1 * pt[b.0 as int] <= s.1) by {
            if eval_linear(args, pt, d) is Some {
                lemma_eval_is_linear_value(args, pt, d);
                assert(val_in(eval_linear(args, pt, e), s));
                lemma_eval_is_linear_value(args, pt, e);
                assert(var_value(args, pt, key_var((0, a.0 as u64))) == pt[a.0 as int]);
                assert(var_value(args, pt, key_var((0, b.0 as u64))) == pt[b.0 as int]);
                assert(r1.val(args, pt) == 1 * lv(args, pt, d));
                assert(r2.val(args, pt) == r1.val(args, pt) + (-1) * lv(args, pt, e));
                assert(r3.val(args, pt) == r2.val(args, pt) + (-a.1) * pt[a.0 as int]);
                assert(r.val(args, pt) == r3.val(args, pt) + (-b.1) * pt[b.0 as int]);
                assert(r.val(args, pt) == 0);
                lemma_mul_unary_negation(a.1 as int, pt[a.0 as int]);
                lemma_mul_unary_negation(b.1 as int, pt[b.0 as int]);
            }
        }
    }
    Some(s)
}

/// `sum_under`, decided.
pub(super) fn sum_under_x(
    g: &LinearData,
    h: &LinearData,
    k: (i64, i64),
    p: usize,
    i: usize,
    c: i64,
) -> (ok: bool)
    ensures
        ok ==> sum_under(g.den(), h.den(), (k.0 as int, k.1 as int), p as int, i as int, c as int),
{
    if k.0 == i64::MIN || k.1 == i64::MIN {
        return false;
    }
    let mut r = form_zero();
    if !add_scaled_linear(&mut r, g, 1) {
        return false;
    }
    let ghost r1 = r;
    if !add_scaled_linear(&mut r, h, 1) {
        return false;
    }
    let ghost r2 = r;
    if !form_var(&mut r, (0, p as u64), -k.0) {
        return false;
    }
    let ghost r3 = r;
    if !form_var(&mut r, (0, i as u64), -k.1) || !form_low(&r) || r.c > c {
        return false;
    }
    proof {
        reveal(sum_under);
        let (x, y) = (g.den(), h.den());
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, x), eval_linear(args, pt, y)]
            0 <= p < pt.len() && 0 <= i < pt.len() && (forall|k: int|
                0 <= k < pt.len() ==> 0 <= #[trigger] pt[k]) implies (eval_linear(
            args,
            pt,
            x,
        ) matches Some(a) ==> (eval_linear(args, pt, y) matches Some(b) ==> a + b <= k.0
            * pt[p as int] + k.1 * pt[i as int] + c)) by {
            if eval_linear(args, pt, x) is Some && eval_linear(args, pt, y) is Some {
                lemma_eval_is_linear_value(args, pt, x);
                lemma_eval_is_linear_value(args, pt, y);
                assert(var_value(args, pt, key_var((0, p as u64))) == pt[p as int]);
                assert(var_value(args, pt, key_var((0, i as u64))) == pt[i as int]);
                assert(r1.val(args, pt) == 1 * lv(args, pt, x));
                assert(r2.val(args, pt) == r1.val(args, pt) + 1 * lv(args, pt, y));
                assert(r3.val(args, pt) == r2.val(args, pt) + (-k.0) * pt[p as int]);
                assert(r.val(args, pt) == r3.val(args, pt) + (-k.1) * pt[i as int]);
                lemma_mul_unary_negation(k.0 as int, pt[p as int]);
                lemma_mul_unary_negation(k.1 as int, pt[i as int]);
                assert(r.val(args, pt) <= r.c);
            }
        }
    }
    true
}

/// What the guards say at a point: the table's word `n` with its sign and `x` beside it are not
/// below 0, nor is `y`, and `x + y` is bounded by the place.
pub(super) proof fn lemma_guards_say(
    v: View,
    t: TableAt,
    by: (int, int),
    d: (int, int, int),
    o: Bound,
    mem: (Mem, Args),
    pt: Point,
) -> (r: (int, int, int))
    requires
        bound_form(v, t, by.0, by.1, d, o) && point_ok(mem.0, mem.1, v, pt) && pt.len() == v.rank
            && 0 <= d.0 < v.rank && 0 <= d.1 < v.rank && 0 <= d.2 < v.rank,
        forall|k: int| 0 <= k < pt.len() ==> 0 <= #[trigger] pt[k],
    ensures
        word_at(mem.0, mem.1, t.buf, WordKindData::I32, t.at + pt[d.0]) == Some(r.0) && r.1 + by.0
            * r.0 >= 0 && r.2 >= 0,
        r.1 + r.2 <= (-by.0 * by.1) * pt[d.1] + (-by.0) * pt[d.2] + if by.0 == 1 {
            -1int
        } else {
            0int
        },
{
    let (m, args) = mem;
    reveal(bound_form);
    let g = v.guards[o.g];
    assert(eval_affine(m, args, pt, g) is Some && eval_affine(m, args, pt, g)->Some_0 >= 0);
    lemma_one_word(m, args, pt, g);
    assert(eval_linear(args, pt, g.words[0].1.index) == Some(t.at + pt[d.0])) by {
        reveal(index_is);
        assert(1 * pt[d.0] == pt[d.0] && 0 * pt[d.1] == 0);
    }
    lemma_word_at(m, args, pt, g.words[0].1, t.buf, WordKindData::I32, t.at + pt[d.0]);
    let h = match o.h {
        Some(h) => v.guards[h].linear,
        None => lin_c(0),
    };
    assert(eval_linear(args, pt, h) is Some && eval_linear(args, pt, h)->Some_0 >= 0) by {
        match o.h {
            Some(h) => {
                assert(eval_affine(m, args, pt, v.guards[h]) is Some && eval_affine(
                    m,
                    args,
                    pt,
                    v.guards[h],
                )->Some_0 >= 0);
                reveal_with_fuel(sum_words, 1);
            },
            None => {
                lemma_const_at(args, pt, 0);
            },
        }
    }
    let (x, y) = (eval_linear(args, pt, g.linear)->Some_0, eval_linear(args, pt, h)->Some_0);
    assert(x + y <= (-by.0 * by.1) * pt[d.1] + (-by.0) * pt[d.2] + if by.0 == 1 {
        -1int
    } else {
        0int
    }) by {
        reveal(sum_under);
    }
    (word_value(m, args, pt, g.words[0].1)->Some_0, x, y)
}

/// So the word of the point's table row is no more than its place, or more; `by`: the sign, and the
/// rows of a page.
pub(super) proof fn lemma_bound(
    v: View,
    t: TableAt,
    by: (int, int),
    d: (int, int, int),
    o: Bound,
    mem: (Mem, Args),
    pt: Point,
)
    requires
        bound_form(v, t, by.0, by.1, d, o) && (by.0 == 1 || by.0 == -1) && point_ok(
            mem.0,
            mem.1,
            v,
            pt,
        ) && pt.len() == v.rank && 0 <= d.0 < v.rank && 0 <= d.1 < v.rank && 0 <= d.2 < v.rank,
        forall|k: int| 0 <= k < pt.len() ==> 0 <= #[trigger] pt[k],
    ensures
        word_at(mem.0, mem.1, t.buf, WordKindData::I32, t.at + pt[d.0]) matches Some(n) && (if by.0
            == 1 {
            by.1 * pt[d.1] + pt[d.2] < n
        } else {
            n <= by.1 * pt[d.1] + pt[d.2]
        }),
{
    let (n, _, _) = lemma_guards_say(v, t, by, d, o, mem, pt);
    let (sign, places, p, i) = (by.0, by.1, pt[d.1], pt[d.2]);
    lemma_by_sign(sign, places, p, i, n);
}

/// So the form is enough.
pub(super) proof fn lemma_read_form(
    f: FrameData,
    v: View,
    w: CachedPositionShape,
    t: FirstTable,
    o: ReadFound,
    b: BufferIx,
)
    requires
        read_form(f, v, w, t, o) && v.cells[0].buffer == BufferId(b.0 as nat),
    ensures
        reads_from(f, v, b, w, t),
{
    reveal(reads_from);
    assert forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) implies exists|
        at: (int, int, int),
    | #[trigger]
        point_from((m, args), v, pt, b, (w, t), at) by {
        reveal(read_form);
        lemma_in_the_box(f, v, o.ds, m, args, pt);
        lemma_bound(v, t.at, (-1, w.places as int), o.d, o.first, (m, args), pt);
        lemma_bound(v, t.ends, (1, w.places as int), o.d, o.end, (m, args), pt);
        let (s, q, i, c) = (pt[o.d.0], pt[o.d.1], pt[o.d.2], v.cells[0]);
        assert(within(s, o.ds[o.d.0]) && within(i, o.ds[o.d.2])) by {
            reveal(in_ranges);
        }
        assert forall|x: Addr| #[trigger] cells_bytes(m, args, pt, v.cells).contains(x) implies (
        word_at(m, args, t.pages.0, WordKindData::I32, t.width * s + q) matches Some(u)
            && place_bytes(args, b, w, u, i).contains(x)) by {
            lemma_read_cell(f, v, (w, t, o), b, (m, args), pt, x);
        }
        assert(point_from((m, args), v, pt, b, (w, t), (s, q, i))) by {
            reveal(point_from);
        }
    }
}

/// The cell of a point lies in the row of the page that the point's entry of the page table names.
pub(super) proof fn lemma_read_cell(
    f: FrameData,
    v: View,
    of: (CachedPositionShape, FirstTable, ReadFound),
    b: BufferIx,
    mem: (Mem, Args),
    pt: Point,
    x: Addr,
)
    requires
        read_form(f, v, of.0, of.1, of.2) && v.cells[0].buffer == BufferId(b.0 as nat) && in_ranges(
            mem.1,
            pt,
            f.params@,
            of.2.ds,
        ) && pt.len() == v.rank && cells_bytes(mem.0, mem.1, pt, v.cells).contains(x),
    ensures
        word_at(
            mem.0,
            mem.1,
            of.1.pages.0,
            WordKindData::I32,
            of.1.width * pt[of.2.d.0] + pt[of.2.d.1],
        ) matches Some(u) && place_bytes(mem.1, b, of.0, u, pt[of.2.d.2]).contains(x),
{
    let ((w, t, o), (m, args)) = (of, mem);
    reveal(read_form);
    let (s, q, i, c) = (pt[o.d.0], pt[o.d.1], pt[o.d.2], v.cells[0]);
    assert(cell_bytes(m, args, pt, c).contains(x));
    assert(eval_affine(m, args, pt, c.offset) is Some);
    lemma_one_word(m, args, pt, c.offset);
    let y = c.offset.words[0].1;
    assert(eval_linear(args, pt, y.index) == Some(t.width * s + q)) by {
        reveal(index_is);
        assert(1 * q == q);
    }
    lemma_word_at(m, args, pt, y, t.pages.0, WordKindData::I32, t.width * s + q);
    reveal(splits);
    assert(0 * i == 0);
}

/// The table whose word for the table row bounds the place, with the guards that say so
/// (`bound_form`): from below with the sign -1, from above with 1. `d`: the coordinates of the
/// table row, the entry and the row in the page.
pub(super) fn find_bound(v: &ViewData, sign: i64, places: i64, d: (usize, usize, usize)) -> (x:
    Option<(TableAt, Ghost<Bound>)>)
    requires
        (sign == 1 || sign == -1) && 0 < places,
    ensures
        x matches Some((t, o)) ==> bound_form(
            v.den(),
            t,
            sign as int,
            places as int,
            (d.0 as int, d.1 as int, d.2 as int),
            o@,
        ),
{
    let zero = LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() };
    let ghost di = (d.0 as int, d.1 as int, d.2 as int);
    proof {
        assert(zero.den().terms =~= Seq::empty() && zero.den().stride_terms =~= Seq::empty());
        assert(zero.den() == lin_c(0));
        assert(v.den().guards == affines_den(v.guards@)) by {
            reveal(ViewData::den);
        }
    }
    let (k, c) = if sign == 1 {
        ((-places, -1i64), -1i64)
    } else {
        ((places, 1i64), 0i64)
    };
    assert(k.0 == -sign * places && k.1 == -sign) by {
        assert(-(-1int) * places == places && -(1int) * places == -places);
    }
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            zero.den() == lin_c(0) && v.den().guards == affines_den(v.guards@) && di == (
                d.0 as int,
                d.1 as int,
                d.2 as int,
            ) && (sign == 1 || sign == -1),
            k.0 == -sign * places && k.1 == -sign && c == (if sign == 1 {
                -1int
            } else {
                0int
            }),
        decreases v.guards@.len() - g,
    {
        let a = &v.guards[g];
        if a.words.len() == 1 && a.words[0].0 == sign && kind_eq(
            &a.words[0].1.kind,
            &WordKindData::I32,
        ) {
            let y = &a.words[0].1;
            if check_index_is(&y.index, y.index.constant, (d.0, 1), (d.1, 0)) {
                let t = TableAt { buf: y.buffer.0, at: y.index.constant };
                proof {
                    assert(v.den().guards[g as int] == a.den() && a.den().words[0] == (
                        a.words@[0].0 as int,
                        y.den(),
                    ));
                }
                if sum_under_x(&a.linear, &zero, k, d.1, d.2, c) {
                    let ghost o = Bound { g: g as int, h: None };
                    assert(bound_form(v.den(), t, sign as int, places as int, di, o)) by {
                        reveal(bound_form);
                    }
                    return Some((t, Ghost(o)));
                }
                let mut h: usize = 0;
                while h < v.guards.len()
                    invariant
                        g < v.guards@.len() && *a == v.guards@[g as int] && v.den().guards
                            == affines_den(v.guards@) && di == (d.0 as int, d.1 as int, d.2 as int),
                        k.0 == -sign * places && k.1 == -sign && c == (if sign == 1 {
                            -1int
                        } else {
                            0int
                        }),
                        t == (TableAt { buf: y.buffer.0, at: y.index.constant })
                            && v.den().guards[g as int] == a.den() && a.den().words.len() == 1
                            && a.den().words[0] == (sign as int, y.den()),
                        y.den().kind == WordKindData::I32.den() && index_is(
                            y.index.den(),
                            t.at as int,
                            (d.0 as int, 1),
                            (d.1 as int, 0),
                        ),
                    decreases v.guards@.len() - h,
                {
                    if v.guards[h].words.len() == 0 && sum_under_x(
                        &a.linear,
                        &v.guards[h].linear,
                        k,
                        d.1,
                        d.2,
                        c,
                    ) {
                        let ghost o = Bound { g: g as int, h: Some(h as int) };
                        assert(bound_form(v.den(), t, sign as int, places as int, di, o)) by {
                            reveal(bound_form);
                            assert(v.den().guards[h as int] == v.guards@[h as int].den());
                        }
                        return Some((t, Ghost(o)));
                    }
                    h += 1;
                }
            }
        }
        g += 1;
    }
    None
}

} // verus!

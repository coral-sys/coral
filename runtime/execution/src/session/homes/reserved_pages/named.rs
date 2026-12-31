//! **A load whose page is named by a word of memory through the view's guards** (`row_named`), and
//! not by a word in the offset.
//!
//! A kernel that follows a list of rows states this: `pool[page_bytes * p + row * i + ..]` where
//! `list[t] == rows * p + i`. The offset has no word, yet the plan alone does not determine the
//! page. The equality is written as two guards, one for each direction; a single guard leaves every
//! page on one side of the word possible. The form is narrow: one word, one coordinate that counts
//! the pages, and constant bounds for everything that moves within a page.
use coral_plan_ir::data::{AffineData, CellData, FrameData, LinearData, VarData, ViewData};
use coral_plan_ir::facts::word_eq;
use coral_plan_ir::terms::var_eq;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::data::linears_den,
    coral_spec::execution::plan_verifier::ArgFrame,
    coral_spec::execution::memory::{
        eval_affine, eval_linear, in_box, point_ok, sum_strides, sum_terms, sum_words, var_val,
        word_addr, word_value, Affine, Args, Cell, DimId, Linear, Mem, ParamId, Point, Var, View,
    },
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_sub,
        lemma_mul_unary_negation,
    },
    vstd::view::View as _, // the trait behind `@`, which `execution::memory::View` hides
};

verus! {

/// `v` is a coordinate other than `p`, with a constant bound of at least 1.
#[verifier::opaque]
pub open spec fn within(v: Var, bounds: Seq<Linear>, p: DimId) -> bool {
    v matches Var::Dim(k) && k != p && k.0 < bounds.len() && bounds[k.0 as int].terms.len() == 0
        && bounds[k.0 as int].stride_terms.len() == 0 && bounds[k.0 as int].constant >= 1
}

/// By how much the first `n` terms, except the one at `at`, can change a sum over the box: the sum
/// of the largest change of each, without its sign.
#[verifier::opaque]
pub open spec fn others_move(ts: Seq<(int, Var)>, bounds: Seq<Linear>, at: int, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        others_move(ts, bounds, at, (n - 1) as nat) + if n - 1 == at {
            0
        } else {
            vstd::math::abs(ts[n - 1].0) as int * (bounds[ts[n - 1].1->Dim_0.0 as int].constant - 1)
        }
    }
}

/// In linear term `l`, term `at` counts coordinate `p` with a factor other than 0, and every other
/// term counts another coordinate with a constant bound. There is no parameter, digit or stride.
#[verifier::opaque]
pub open spec fn counts_page(l: Linear, bounds: Seq<Linear>, p: DimId, at: int) -> bool {
    &&& l.stride_terms.len() == 0 && 0 <= at < l.terms.len() && l.terms[at].1 == Var::Dim(p)
        && l.terms[at].0 != 0
    &&& forall|i: int|
        0 <= i < l.terms.len() && i != at ==> within((#[trigger] l.terms[i]).1, bounds, p)
}

/// Guard `h` is guard `g` with every sign turned. So where both hold, `g` is 0.
#[verifier::opaque]
pub open spec fn turned(g: Affine, h: Affine) -> bool {
    &&& h.linear.constant == -g.linear.constant && h.linear.stride_terms.len() == 0
        && g.linear.stride_terms.len() == 0
    &&& h.linear.terms.len() == g.linear.terms.len() && forall|i: int|
        0 <= i < g.linear.terms.len() ==> #[trigger] h.linear.terms[i] == (
            -g.linear.terms[i].0,
            g.linear.terms[i].1,
        )
    &&& h.words.len() == 1 && g.words.len() == 1 && h.words[0] == (-g.words[0].0, g.words[0].1)
}

/// The place of the word that `g` counts does not depend on `p`: its index has only parameters and
/// coordinates other than `p`.
#[verifier::opaque]
pub open spec fn word_still(g: Affine, p: DimId) -> bool {
    let l = g.words[0].1.index;
    g.words[0].0 != 0 && l.stride_terms.len() == 0 && forall|i: int|
        0 <= i < l.terms.len() ==> ((#[trigger] l.terms[i]).1 is Dim && l.terms[i].1->Dim_0 != p
            || l.terms[i].1 is Param)
}

/// **Guards `at.0` and `at.1` of view `v` fix coordinate `p` by one word of memory.** Together they
/// say that a sum is 0 which counts the word, and which counts `p` in steps longer than all other
/// coordinates in it can move.
#[verifier::opaque]
pub open spec fn fixed_by_word(v: View, p: DimId, at: (int, int, int)) -> bool {
    let (g, h) = (v.guards[at.0], v.guards[at.1]);
    &&& 0 <= at.0 < v.guards.len() && 0 <= at.1 < v.guards.len()
    &&& turned(g, h) && word_still(g, p) && counts_page(g.linear, v.bounds, p, at.2)
    &&& others_move(g.linear.terms, v.bounds, at.2, g.linear.terms.len()) < vstd::math::abs(
        g.linear.terms[at.2].0,
    )
}

/// A coordinate with this bound may have more than one value. Either the bound is a constant above
/// 1, or it counts one parameter upwards, like the bound for the pages in use, and exceeds 1 at the
/// largest value that frame `f` allows for the parameter.
#[verifier::opaque]
pub open spec fn over_one(f: ArgFrame, b: Linear) -> bool {
    b.stride_terms.len() == 0 && if b.terms.len() == 0 {
        b.constant > 1
    } else {
        b.terms.len() == 1 && b.terms[0].0 > 0 && b.constant >= 0 && (
        b.terms[0].1 matches Var::Param(k) && f.params.contains_key(k) && b.terms[0].0
            * f.params[k].hi + b.constant > 1)
    }
}

/// **Coordinate `p` counts the pages, of `pb` bytes each, in which cell `x` of view `v` lies.** One
/// step of it is one page, it may have more than one value (`over_one`), and the cell lies in page
/// `p` whatever the other coordinates are: none of them moves it down, and its constant, the most
/// that they move it up, and its own width together are at most one page.
#[verifier::opaque]
pub open spec fn steps_by_page(f: ArgFrame, v: View, x: Cell, p: DimId, at: int, pb: int) -> bool {
    let l = x.offset.linear;
    &&& counts_page(l, v.bounds, p, at) && l.terms[at].0 == pb
    &&& p.0 < v.bounds.len() && over_one(f, v.bounds[p.0 as int])
    &&& l.constant >= 0 && forall|i: int| 0 <= i < l.terms.len() ==> (#[trigger] l.terms[i]).0 >= 0
    &&& l.constant + others_move(l.terms, v.bounds, at, l.terms.len()) + x.dtype.width <= pb
}

/// **A word of memory names the page of `pb` bytes in which cell `x` of view `v` lies**, in a plan
/// with frame `f`, through two guards: some coordinate counts the pages, and the guards fix it by
/// the word.
#[verifier::opaque]
pub open spec fn row_named(f: ArgFrame, v: View, x: Cell, pb: int) -> bool {
    exists|p: DimId, g: (int, int, int), at: int| #[trigger]
        fixed_by_word(v, p, g) && #[trigger] steps_by_page(f, v, x, p, at, pb)
}

// ---------------------------------------------------------------- What the form says
/// A coordinate with a constant bound changes a sum by at most the absolute value of its factor
/// times the coordinate's last value.
proof fn lemma_moves(args: Args, bounds: Seq<Linear>, t: (int, Var), p: DimId, a: Point, b: Point)
    requires
        within(t.1, bounds, p) && in_box(args, a, bounds.len(), bounds) && in_box(
            args,
            b,
            bounds.len(),
            bounds,
        ),
    ensures
        ({
            let k = t.1->Dim_0.0 as int;
            let most = vstd::math::abs(t.0) as int * (bounds[k].constant - 1);
            0 <= k < bounds.len() && -most <= t.0 * a[k] - t.0 * b[k] <= most
        }),
{
    reveal(within);
    let (c, k) = (t.0, t.1->Dim_0.0 as int);
    let (n, s, d) = (bounds[k].constant, vstd::math::abs(c) as int, a[k] - b[k]);
    assert(eval_linear(args, a, bounds[k]) == Some(n) && eval_linear(args, b, bounds[k]) == Some(n))
        by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    lemma_mul_is_distributive_sub(c, a[k], b[k]);
    // The absolute value of `c * d` is at most that of `c` times `n - 1`, whatever the sign of `c`.
    lemma_mul_inequality(d, n - 1, s);
    lemma_mul_inequality(-d, n - 1, s);
    lemma_mul_is_commutative(d, s);
    lemma_mul_is_commutative(-d, s);
    lemma_mul_is_commutative(n - 1, s);
    lemma_mul_unary_negation(s, d);
    assert(c * d == s * d || c * d == -(s * d));
}

/// At two points of the box, the sums of the first `n` terms differ by the steps of the coordinate
/// that term `at` counts, and otherwise by at most what all other terms can change.
proof fn lemma_sums_near(
    args: Args,
    l: Linear,
    bounds: Seq<Linear>,
    at: int,
    a: Point,
    b: Point,
    n: nat,
)
    requires
        counts_page(l, bounds, l.terms[at].1->Dim_0, at) && in_box(args, a, bounds.len(), bounds)
            && in_box(args, b, bounds.len(), bounds),
        n <= l.terms.len() && sum_terms(args, a, l.terms, n) is Some && sum_terms(
            args,
            b,
            l.terms,
            n,
        ) is Some,
    ensures
        ({
            let p = l.terms[at].1->Dim_0;
            let steps = if at < n {
                l.terms[at].0 * (a[p.0 as int] - b[p.0 as int])
            } else {
                0
            };
            let most = others_move(l.terms, bounds, at, n);
            -most <= sum_terms(args, a, l.terms, n)->0 - sum_terms(args, b, l.terms, n)->0 - steps
                <= most
        }),
    decreases n,
{
    let p = l.terms[at].1->Dim_0;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(others_move, 2);
    reveal(counts_page);
    if n > 0 {
        let i = n - 1;
        lemma_sums_near(args, l, bounds, at, a, b, i as nat);
        if i == at {
            let (c, x, y) = (l.terms[at].0, a[p.0 as int], b[p.0 as int]);
            lemma_mul_is_distributive_sub(c, x, y);
        } else {
            lemma_moves(args, bounds, l.terms[i], p, a, b);
            reveal(within);
        }
    }
}

/// The terms of `h` add up to the negated sum of the terms of `g`.
proof fn lemma_terms_turned(args: Args, g: Linear, h: Linear, pt: Point, n: nat)
    requires
        n <= g.terms.len() == h.terms.len() && sum_terms(args, pt, g.terms, n) is Some,
        forall|i: int|
            0 <= i < g.terms.len() ==> #[trigger] h.terms[i] == (-g.terms[i].0, g.terms[i].1),
    ensures
        sum_terms(args, pt, h.terms, n) == Some(-sum_terms(args, pt, g.terms, n)->0),
    decreases n,
{
    reveal_with_fuel(sum_terms, 2);
    if n > 0 {
        lemma_terms_turned(args, g, h, pt, (n - 1) as nat);
        let (c, v) = g.terms[n - 1];
        assert(h.terms[n - 1] == (-c, v));
        let x = var_val(args, pt, v)->0;
        lemma_mul_unary_negation(c, x);
    }
}

/// If a guard and its negation both hold, the guard is 0.
proof fn lemma_both_sides(m: Mem, args: Args, pt: Point, g: Affine, h: Affine)
    requires
        turned(g, h),
        eval_affine(m, args, pt, g) matches Some(x) && 0 <= x,
        eval_affine(m, args, pt, h) matches Some(y) && 0 <= y,
    ensures
        eval_affine(m, args, pt, g) == Some(0int),
{
    reveal(turned);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    lemma_terms_turned(args, g.linear, h.linear, pt, g.linear.terms.len());
    let (c, w) = g.words[0];
    let x = word_value(m, args, pt, w)->0;
    lemma_mul_unary_negation(c, x);
}

/// **The word fixes the page**: coordinate `p` is the same at two points of the view at which the
/// guards hold and the word that guard `at.0` counts has the same value. So each value of the word
/// names one page.
pub proof fn lemma_fixed_by_word(
    v: View,
    p: DimId,
    at: (int, int, int),
    m: Mem,
    args: Args,
    a: Point,
    b: Point,
)
    requires
        fixed_by_word(v, p, at) && point_ok(m, args, v, a) && point_ok(m, args, v, b),
        word_value(m, args, a, v.guards[at.0].words[0].1) == word_value(
            m,
            args,
            b,
            v.guards[at.0].words[0].1,
        ),
    ensures
        a[p.0 as int] == b[p.0 as int],
{
    reveal(fixed_by_word);
    let (g, h) = (v.guards[at.0], v.guards[at.1]);
    let l = g.linear;
    assert(eval_affine(m, args, a, g) is Some && eval_affine(m, args, a, h) is Some && eval_affine(
        m,
        args,
        b,
        g,
    ) is Some && eval_affine(m, args, b, h) is Some);
    lemma_both_sides(m, args, a, g, h);
    lemma_both_sides(m, args, b, g, h);
    assert(g.words.len() == 1 && l.stride_terms.len() == 0) by {
        reveal(turned);
    }
    assert(0 <= at.2 < l.terms.len() && l.terms[at.2].1 == Var::Dim(p)) by {
        reveal(counts_page);
    }
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    lemma_sums_near(args, l, v.bounds, at.2, a, b, l.terms.len());
    // A difference smaller than one step is 0.
    coral_math::index::lemma_less_than_a_step(l.terms[at.2].0, a[p.0 as int] - b[p.0 as int]);
}

/// A sum of parameters and of coordinates other than `p` is the same at two points that differ only
/// in `p`.
proof fn lemma_index_still(args: Args, ts: Seq<(int, Var)>, p: DimId, a: Point, b: Point, n: nat)
    requires
        n <= ts.len() && a.len() == b.len() && forall|k: int|
            0 <= k < a.len() && k != p.0 ==> #[trigger] a[k] == b[k],
        forall|i: int|
            0 <= i < ts.len() ==> ((#[trigger] ts[i]).1 is Dim && ts[i].1->Dim_0 != p
                || ts[i].1 is Param),
    ensures
        sum_terms(args, a, ts, n) == sum_terms(args, b, ts, n),
    decreases n,
{
    reveal_with_fuel(sum_terms, 2);
    if n > 0 {
        lemma_index_still(args, ts, p, a, b, (n - 1) as nat);
        assert(ts[n - 1].1 is Dim && ts[n - 1].1->Dim_0 != p || ts[n - 1].1 is Param);
        assert(var_val(args, a, ts[n - 1].1) == var_val(args, b, ts[n - 1].1));
    }
}

/// **One page for each choice of the other coordinates**: two points of the view at which the
/// guards hold, and which differ at most in `p`, are equal.
pub proof fn lemma_one_page(
    v: View,
    p: DimId,
    at: (int, int, int),
    m: Mem,
    args: Args,
    a: Point,
    b: Point,
)
    requires
        fixed_by_word(v, p, at) && point_ok(m, args, v, a) && point_ok(m, args, v, b),
        forall|k: int| 0 <= k < a.len() && k != p.0 ==> #[trigger] a[k] == b[k],
    ensures
        a == b,
{
    let w = v.guards[at.0].words[0].1;
    assert(word_value(m, args, a, w) == word_value(m, args, b, w)) by {
        reveal(fixed_by_word);
        reveal(word_still);
        lemma_index_still(args, w.index.terms, p, a, b, w.index.terms.len());
        reveal_with_fuel(sum_strides, 1);
        assert(eval_linear(args, a, w.index) == eval_linear(args, b, w.index));
        assert(word_addr(args, a, w) == word_addr(args, b, w));
    }
    lemma_fixed_by_word(v, p, at, m, args, a, b);
    assert(a =~= b);
}

/// `row_named`, from its two halves for one coordinate.
proof fn lemma_row_named(f: ArgFrame, v: View, x: Cell, p: DimId, at: int, pb: int)
    requires
        steps_by_page(f, v, x, p, at, pb) && exists|g: (int, int, int)| #[trigger]
            fixed_by_word(v, p, g),
    ensures
        row_named(f, v, x, pb),
{
    reveal(row_named);
    let g = choose|g: (int, int, int)| #[trigger] fixed_by_word(v, p, g);
    assert(fixed_by_word(v, p, g));
}

// ---------------------------------------------------------------- The check
/// Checks `within`, and returns the bound.
fn find_coordinate_bound(v: &VarData, bounds: &[LinearData], p: u64) -> (r: Option<i64>)
    ensures
        r matches Some(b) ==> within(v.den(), linears_den(bounds@), DimId(p as nat)) && b >= 1 && b
            == linears_den(bounds@)[v.den()->Dim_0.0 as int].constant,
{
    let VarData::Dim(k) = v else {
        return None;
    };
    if *k == p || *k >= bounds.len() as u64 {
        return None;
    }
    let b = &bounds[*k as usize];
    if !b.terms.is_empty() || !b.stride_terms.is_empty() || b.constant < 1 {
        return None;
    }
    proof {
        reveal(within);
        let bs = linears_den(bounds@);
        assert(bs[*k as int] == b.den());
        assert(b.den().terms.len() == 0 && b.den().stride_terms.len() == 0);
    }
    Some(b.constant)
}

/// Which term of `l` counts coordinate `p`, and by how much all other terms can change it
/// (`counts_page`, `others_move`). `None`: it has another form, or the numbers are too large.
fn page_term(l: &LinearData, bounds: &[LinearData], p: u64) -> (r: Option<(usize, i128)>)
    ensures
        r matches Some((at, m)) ==> at < l.terms@.len() && counts_page(
            l.den(),
            linears_den(bounds@),
            DimId(p as nat),
            at as int,
        ) && m == others_move(l.den().terms, linears_den(bounds@), at as int, l.den().terms.len()),
{
    let ghost (ts, bs, dim) = (l.den().terms, linears_den(bounds@), DimId(p as nat));
    let n = l.terms.len();
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut at: usize = 0;
    while at < n && !var_eq(&l.terms[at].1, &VarData::Dim(p))
        invariant
            at <= n && n == l.terms@.len(),
        decreases n - at,
    {
        at += 1;
    }
    if at >= n || l.terms[at].0 == 0 {
        return None;
    }
    let mut m: i128 = 0;
    let mut i: usize = 0;
    proof {
        reveal(others_move);
    }
    while i < n
        invariant
            i <= n && at < n && n == l.terms@.len() && ts == l.den().terms && ts.len() == n && bs
                == linears_den(bounds@) && dim == DimId(p as nat),
            m == others_move(ts, bs, at as int, i as nat),
            forall|j: int| 0 <= j < i && j != at ==> within((#[trigger] ts[j]).1, bs, dim),
        decreases n - i,
    {
        let t = &l.terms[i];
        assert(ts[i as int] == (t.0 as int, t.1.den()));
        proof {
            reveal_with_fuel(others_move, 2);
        }
        if i != at {
            let b = find_coordinate_bound(&t.1, bounds, p)?;
            let c = if t.0 < 0 {
                -(t.0 as i128)
            } else {
                t.0 as i128
            };
            assert(c == vstd::math::abs(ts[i as int].0));
            m = m.checked_add(c.checked_mul(b as i128 - 1)?)?;
        }
        i += 1;
    }
    proof {
        reveal(counts_page);
        assert(ts[at as int] == (l.terms@[at as int].0 as int, l.terms@[at as int].1.den()));
        assert(l.den().stride_terms.len() == 0);
    }
    Some((at, m))
}

/// Checks `turned`. A `false` proves nothing.
fn check_turned(g: &AffineData, h: &AffineData) -> (r: bool)
    ensures
        r ==> turned(g.den(), h.den()),
{
    let (a, b) = (&g.linear, &h.linear);
    if !a.stride_terms.is_empty() || !b.stride_terms.is_empty() || a.terms.len() != b.terms.len()
        || g.words.len() != 1 || h.words.len() != 1 || b.constant as i128 != -(a.constant as i128) {
        return false;
    }
    let ghost (da, db) = (g.den().linear, h.den().linear);
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            i <= a.terms@.len() && a.terms@.len() == b.terms@.len() && da == a.den() && db
                == b.den(),
            forall|j: int| 0 <= j < i ==> #[trigger] db.terms[j] == (-da.terms[j].0, da.terms[j].1),
        decreases a.terms@.len() - i,
    {
        let (x, y) = (&a.terms[i], &b.terms[i]);
        assert(da.terms[i as int] == (x.0 as int, x.1.den()) && db.terms[i as int] == (
            y.0 as int,
            y.1.den(),
        ));
        if y.0 as i128 != -(x.0 as i128) || !var_eq(&x.1, &y.1) {
            return false;
        }
        i += 1;
    }
    let (x, y) = (&g.words[0], &h.words[0]);
    if y.0 as i128 != -(x.0 as i128) || !word_eq(&y.1, &x.1) {
        return false;
    }
    proof {
        reveal(turned);
        assert(g.den().words[0] == (x.0 as int, x.1.den()) && h.den().words[0] == (
            y.0 as int,
            y.1.den(),
        ));
        assert(da.stride_terms.len() == 0 && db.stride_terms.len() == 0);
    }
    true
}

/// Checks `word_still` for a guard with one word. A `false` proves nothing.
fn check_word_still(g: &AffineData, p: u64) -> (r: bool)
    requires
        g.words@.len() == 1,
    ensures
        r ==> word_still(g.den(), DimId(p as nat)),
{
    let (c, l) = (g.words[0].0, &g.words[0].1.index);
    if c == 0 || !l.stride_terms.is_empty() {
        return false;
    }
    let ghost dl = l.den();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && dl == l.den(),
            forall|j: int|
                0 <= j < i ==> ((#[trigger] dl.terms[j]).1 is Dim && dl.terms[j].1->Dim_0 != DimId(
                    p as nat,
                ) || dl.terms[j].1 is Param),
        decreases l.terms@.len() - i,
    {
        assert(dl.terms[i as int] == (l.terms@[i as int].0 as int, l.terms@[i as int].1.den()));
        let still = match &l.terms[i].1 {
            VarData::Dim(k) => *k != p,
            VarData::Param(_) => true,
            _ => false,
        };
        if !still {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(word_still);
        assert(g.den().words[0] == (c as int, g.words@[0].1.den()));
        assert(dl.stride_terms.len() == 0);
    }
    true
}

/// Whether two guards of the view fix coordinate `p` by a word. A `false` proves nothing.
fn check_fixed_by_word(v: &ViewData, p: u64) -> (r: bool)
    ensures
        r ==> exists|g: (int, int, int)| #[trigger] fixed_by_word(v.den(), DimId(p as nat), g),
{
    let gs = &v.guards;
    let mut a: usize = 0;
    while a < gs.len()
        invariant
            a <= gs@.len() && *gs == v.guards,
        decreases gs@.len() - a,
    {
        let g = &gs[a];
        if g.words.len() == 1 && check_word_still(g, p) {
            if let Some((at, m)) = page_term(&g.linear, v.bounds.as_slice(), p) {
                let c = g.linear.terms[at].0 as i128;
                if m < c || m < -c {
                    let mut b: usize = 0;
                    while b < gs.len()
                        invariant
                            b <= gs@.len() && a < gs@.len() && *gs == v.guards && *g
                                == gs@[a as int] && at < g.linear.terms@.len() && c
                                == g.linear.terms@[at as int].0 && (m < c || m < -c),
                            word_still(g.den(), DimId(p as nat)) && counts_page(
                                g.linear.den(),
                                linears_den(v.bounds@),
                                DimId(p as nat),
                                at as int,
                            ),
                            m == others_move(
                                g.linear.den().terms,
                                linears_den(v.bounds@),
                                at as int,
                                g.linear.den().terms.len(),
                            ),
                        decreases gs@.len() - b,
                    {
                        if check_turned(g, &gs[b]) {
                            proof {
                                reveal(ViewData::den);
                                reveal(fixed_by_word);
                                let d = v.den();
                                assert(d.guards[a as int] == g.den() && d.guards[b as int]
                                    == gs@[b as int].den());
                                assert(g.den().linear.terms[at as int].0 == c);
                                assert(fixed_by_word(
                                    d,
                                    DimId(p as nat),
                                    (a as int, b as int, at as int),
                                ));
                            }
                            return true;
                        }
                        b += 1;
                    }
                }
            }
        }
        a += 1;
    }
    false
}

/// Checks `over_one`. A `false` proves nothing.
fn check_over_one(f: &FrameData, b: &LinearData) -> (r: bool)
    ensures
        r ==> over_one(f.den(), b.den()),
{
    proof {
        reveal(over_one);
        assert(b.den().terms.len() == b.terms@.len() && b.den().stride_terms.len()
            == b.stride_terms@.len());
    }
    if !b.stride_terms.is_empty() || b.terms.len() > 1 {
        return false;
    }
    if b.terms.is_empty() {
        return b.constant > 1;
    }
    let t = &b.terms[0];
    assert(b.den().terms[0] == (t.0 as int, t.1.den()));
    let VarData::Param(k) = &t.1 else {
        return false;
    };
    let k = k.0;
    if t.0 <= 0 || b.constant < 0 || k >= f.params.len() as u64 {
        return false;
    }
    proof {
        reveal(FrameData::den);
        assert(f.den().params.contains_key(ParamId(k as nat)) && f.den().params[ParamId(
            k as nat,
        )].hi == f.params@[k as int].1);
    }
    match (t.0 as i128).checked_mul(f.params[k as usize].1 as i128) {
        Some(most) => most > 1 - b.constant as i128,
        None => false,
    }
}

/// Whether no term of `l` has a negative factor. A `false` proves nothing.
fn rising(l: &LinearData) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < l.den().terms.len() ==> (#[trigger] l.den().terms[i]).0 >= 0,
{
    let ghost dl = l.den();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && dl == l.den(),
            forall|j: int| 0 <= j < i ==> (#[trigger] dl.terms[j]).0 >= 0,
        decreases l.terms@.len() - i,
    {
        assert(dl.terms[i as int] == (l.terms@[i as int].0 as int, l.terms@[i as int].1.den()));
        if l.terms[i].0 < 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether a word of memory names the page of cell `x` of view `v` through the guards
/// (`row_named`). `false` means only that this check did not recognize the form.
pub fn check_row_named(f: &FrameData, v: &ViewData, x: &CellData, pb: i64) -> (r: bool)
    ensures
        r ==> row_named(f.den(), v.den(), x.den(), pb as int),
{
    let l = &x.offset.linear;
    if l.constant < 0 || !rising(l) {
        return false;
    }
    let mut j: usize = 0;
    while j < l.terms.len()
        invariant
            j <= l.terms@.len() && *l == x.offset.linear && l.constant >= 0,
            forall|i: int| 0 <= i < l.den().terms.len() ==> (#[trigger] l.den().terms[i]).0 >= 0,
        decreases l.terms@.len() - j,
    {
        if let VarData::Dim(p) = &l.terms[j].1 {
            let p = *p;
            if l.terms[j].0 == pb && p < v.bounds.len() as u64 && check_over_one(
                f,
                &v.bounds[p as usize],
            ) {
                if let Some((at, m)) = page_term(l, v.bounds.as_slice(), p) {
                    let whole = m.checked_add(x.width as i128 + l.constant as i128);
                    let inside = match whole {
                        Some(w) => w <= pb as i128,
                        None => false,
                    };
                    if inside && l.terms[at].0 == pb && check_fixed_by_word(v, p) {
                        proof {
                            reveal(ViewData::den);
                            reveal(steps_by_page);
                            let (d, dim) = (v.den(), DimId(p as nat));
                            assert(d.bounds[p as int] == v.bounds@[p as int].den());
                            assert(x.den().offset.linear == l.den() && l.den().terms[at as int].0
                                == pb);
                            lemma_row_named(f.den(), d, x.den(), dim, at as int, pb as int);
                        }
                        return true;
                    }
                }
            }
        }
        j += 1;
    }
    false
}

} // verus!

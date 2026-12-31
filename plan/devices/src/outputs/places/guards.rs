//! A write with guards, judged where its point is the output's under other names: **each guard of
//! the write follows from the output's own guards** (`check_guards_given`). It is one of them, or
//! the sum of two of them, once each coordinate of the write is taken as the one of the output's
//! that the cell gave it. Two sums that are both 0 or more add up to 0 or more.
//!
//! An example: an output lies in row `t` of a request with the rows `a .. b`, so `t - a - j >= 0`
//! and `b - t - 1 >= 0`. The write stores it if the request has a row `j`: `b - a - j - 1 >= 0`.
//! That is the sum of the two.
//!
//! The numbers are compared as they stand: one constant, and the terms after those of one variable
//! are added. The index words of the two guards follow each other, and are the ones of the write's
//! guard one for one. No guard gives a coordinate a name.
#[cfg(verus_keep_ghost)]
use {
    super::{
        affine_named, lemma_linear_named, lemma_sum_remove, lemma_total_push, lemma_words_named,
        more_names, names_below, named_point, terms_den, total, words_den, words_named,
    },
    super::{lemma_affine_named, linear_named, word_named},
    coral_spec::execution::memory::*,
    vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_distributive_add_other_way},
};
use super::{check_affine_named, check_linear_named, copy_term, check_words_named};
use coral_plan_ir::data::*;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::var_eq;
use coral_plan_analysis::ranges::Ivl;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What it says
/// Where `a` and `b` have a value, `l` has one too, and it is theirs added.
#[verifier::opaque]
spec fn linear_sum(a: LinearData, b: LinearData, l: LinearData) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l.den())]
        eval_linear(args, pt, a.den()) is Some && eval_linear(args, pt, b.den()) is Some
            ==> eval_linear(args, pt, l.den()) == Some(
            eval_linear(args, pt, a.den())->Some_0 + eval_linear(args, pt, b.den())->Some_0,
        )
}

/// Guard `g` of the write is the sum of the output's guards `a` and `b` under the names.
spec fn guard_sum(names: Seq<Option<usize>>, a: AffineData, b: AffineData, g: AffineData) -> bool {
    &&& exists|l: LinearData| #[trigger]
        linear_sum(a.linear, b.linear, l) && linear_named(names, g.linear, l)
    &&& words_named(names, g.words@, a.words@ + b.words@)
}

/// Guard `g` of the write is one of the output's guards `gs` under the names, or the sum of two.
spec fn guard_given(names: Seq<Option<usize>>, gs: Seq<AffineData>, g: AffineData) -> bool {
    ||| exists|h: int| 0 <= h < gs.len() && affine_named(names, g, #[trigger] gs[h])
    ||| exists|h: int, k: int|
        0 <= h < gs.len() && 0 <= k < gs.len() && guard_sum(
            names,
            #[trigger] gs[h],
            #[trigger] gs[k],
            g,
        )
}

/// Each guard of the write, `ws`, is.
pub(super) closed spec fn guards_given(
    names: Seq<Option<usize>>,
    gs: Seq<AffineData>,
    ws: Seq<AffineData>,
) -> bool {
    forall|g: int| 0 <= g < ws.len() ==> guard_given(names, gs, #[trigger] ws[g])
}

/// **So where the output's guards hold, the write's hold at the write's point**, in one memory.
/// `at`: the memory, the arguments and the output's point.
pub(super) proof fn lemma_guards_given(
    names: Seq<Option<usize>>,
    gs: Seq<AffineData>,
    ws: Seq<AffineData>,
    at: (Mem, Args, Point),
)
    requires
        guards_given(names, gs, ws) && names_below(names, at.2) && guards_hold(
            at.0,
            at.1,
            at.2,
            affines_den(gs),
        ),
    ensures
        guards_hold(at.0, at.1, named_point(names, at.2), affines_den(ws)),
{
    let (m, args, pt) = at;
    let q = named_point(names, pt);
    let ds = affines_den(ws);
    assert forall|g: int| #![trigger eval_affine(m, args, q, ds[g])] 0 <= g < ds.len() implies (
    eval_affine(m, args, q, ds[g]) matches Some(v) && v >= 0) by {
        assert(ds[g] == ws[g].den());
        assert(guard_given(names, gs, ws[g]));
        lemma_guard_given(names, gs, ws[g], at);
    }
}

/// One guard.
proof fn lemma_guard_given(
    names: Seq<Option<usize>>,
    gs: Seq<AffineData>,
    g: AffineData,
    at: (Mem, Args, Point),
)
    requires
        guard_given(names, gs, g) && names_below(names, at.2) && guards_hold(
            at.0,
            at.1,
            at.2,
            affines_den(gs),
        ),
    ensures
        eval_affine(at.0, at.1, named_point(names, at.2), g.den()) matches Some(v) && v >= 0,
{
    let (m, args, pt) = at;
    let ds = affines_den(gs);
    if exists|h: int| 0 <= h < gs.len() && affine_named(names, g, #[trigger] gs[h]) {
        let h = choose|h: int| 0 <= h < gs.len() && affine_named(names, g, #[trigger] gs[h]);
        assert(ds[h] == gs[h].den());
        assert(eval_affine(m, args, pt, ds[h]) is Some);
        lemma_affine_named(names, g, gs[h], at);
    } else {
        let (h, k) = choose|h: int, k: int|
            0 <= h < gs.len() && 0 <= k < gs.len() && guard_sum(
                names,
                #[trigger] gs[h],
                #[trigger] gs[k],
                g,
            );
        assert(ds[h] == gs[h].den() && ds[k] == gs[k].den());
        assert(eval_affine(m, args, pt, ds[h]) is Some && eval_affine(m, args, pt, ds[k]) is Some);
        lemma_guard_sum(names, gs[h], gs[k], g, at);
    }
}

/// The write's guard has the value of the two guards added.
proof fn lemma_guard_sum(
    names: Seq<Option<usize>>,
    a: AffineData,
    b: AffineData,
    g: AffineData,
    at: (Mem, Args, Point),
)
    requires
        guard_sum(names, a, b, g) && names_below(names, at.2),
        eval_affine(at.0, at.1, at.2, a.den()) is Some && eval_affine(
            at.0,
            at.1,
            at.2,
            b.den(),
        ) is Some,
    ensures
        eval_affine(at.0, at.1, named_point(names, at.2), g.den()) == Some(
            eval_affine(at.0, at.1, at.2, a.den())->Some_0 + eval_affine(
                at.0,
                at.1,
                at.2,
                b.den(),
            )->Some_0,
        ),
{
    hide(sum_words);
    hide(eval_linear);
    let (_, args, pt) = at;
    lemma_linear_part(names, a, b, g, args, pt);
    lemma_words_part(names, a.words@, b.words@, g.words@, at);
    assert(g.den().words == words_den(g.words@) && a.den().words == words_den(a.words@)
        && b.den().words == words_den(b.words@));
}

/// Its part without the words.
proof fn lemma_linear_part(
    names: Seq<Option<usize>>,
    a: AffineData,
    b: AffineData,
    g: AffineData,
    args: Args,
    pt: Point,
)
    requires
        guard_sum(names, a, b, g) && names_below(names, pt),
        eval_linear(args, pt, a.linear.den()) is Some && eval_linear(
            args,
            pt,
            b.linear.den(),
        ) is Some,
    ensures
        eval_linear(args, named_point(names, pt), g.linear.den()) == Some(
            eval_linear(args, pt, a.linear.den())->Some_0 + eval_linear(
                args,
                pt,
                b.linear.den(),
            )->Some_0,
        ),
{
    let l = choose|l: LinearData| #[trigger]
        linear_sum(a.linear, b.linear, l) && linear_named(names, g.linear, l);
    lemma_linear_named(names, g.linear, l, args, pt);
    reveal(linear_sum);
}

/// The sum of all the index words `ws`.
spec fn words_total(at: (Mem, Args, Point), ws: Seq<(int, Word)>) -> Option<int> {
    sum_words(at.0, at.1, at.2, ws, ws.len())
}

/// Its index words.
proof fn lemma_words_part(
    names: Seq<Option<usize>>,
    a: Seq<(i64, WordData)>,
    b: Seq<(i64, WordData)>,
    g: Seq<(i64, WordData)>,
    at: (Mem, Args, Point),
)
    requires
        words_named(names, g, a + b) && names_below(names, at.2),
        words_total(at, words_den(a)) is Some && words_total(at, words_den(b)) is Some,
    ensures
        words_total((at.0, at.1, named_point(names, at.2)), words_den(g)) == Some(
            words_total(at, words_den(a))->Some_0 + words_total(at, words_den(b))->Some_0,
        ),
{
    hide(sum_words);
    lemma_words_named(names, g, a + b, at, g.len());
    assert(words_den(a + b) =~= words_den(a) + words_den(b));
    lemma_words_concat(words_den(a), words_den(b), at, words_den(b).len());
}

/// The words of `a` and then the first `n` of `b` have the two sums added.
proof fn lemma_words_concat(
    a: Seq<(int, Word)>,
    b: Seq<(int, Word)>,
    at: (Mem, Args, Point),
    n: nat,
)
    requires
        n <= b.len(),
        sum_words(at.0, at.1, at.2, a, a.len()) is Some && sum_words(
            at.0,
            at.1,
            at.2,
            b,
            n,
        ) is Some,
    ensures
        sum_words(at.0, at.1, at.2, a + b, a.len() + n) == Some(
            sum_words(at.0, at.1, at.2, a, a.len())->Some_0 + sum_words(
                at.0,
                at.1,
                at.2,
                b,
                n,
            )->Some_0,
        ),
    decreases n,
{
    hide(word_value);
    if n > 0 {
        lemma_words_concat(a, b, at, (n - 1) as nat);
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
    } else {
        lemma_words_first(a, b, at, a.len());
    }
}

/// The first `n` words of `a + b` are those of `a`.
proof fn lemma_words_first(a: Seq<(int, Word)>, b: Seq<(int, Word)>, at: (Mem, Args, Point), n: nat)
    requires
        n <= a.len(),
    ensures
        sum_words(at.0, at.1, at.2, a + b, n) == sum_words(at.0, at.1, at.2, a, n),
    decreases n,
{
    if n > 0 {
        lemma_words_first(a, b, at, (n - 1) as nat);
        assert((a + b)[n - 1] == a[n - 1]);
    }
}

// ---------------------------------------------------------------- Two sums of terms, added
/// Where the terms `a` and the first `n` of `b` have a value, `r` has one too, and it is theirs
/// added.
#[verifier::opaque]
spec fn terms_added(
    a: Seq<(i64, VarData)>,
    b: Seq<(i64, VarData)>,
    n: nat,
    r: Seq<(i64, VarData)>,
) -> bool {
    forall|args: Args, pt: Point|
        #![trigger total(args, pt, r)]
        total(args, pt, a) is Some && sum_terms(args, pt, terms_den(b), n) is Some ==> total(
            args,
            pt,
            r,
        ) == Some(total(args, pt, a)->Some_0 + sum_terms(args, pt, terms_den(b), n)->Some_0)
}

/// A term of `b` whose variable is not in `r` goes to its end.
proof fn lemma_added_push(
    a: Seq<(i64, VarData)>,
    b: Seq<(i64, VarData)>,
    n: nat,
    r: Seq<(i64, VarData)>,
)
    requires
        terms_added(a, b, n, r) && n < b.len(),
    ensures
        terms_added(a, b, n + 1, r.push(b[n as int])),
{
    reveal(terms_added);
    assert(terms_den(b)[n as int] == (b[n as int].0 as int, b[n as int].1.den()));
    assert forall|args: Args, pt: Point|
        #![trigger total(args, pt, r.push(b[n as int]))]
        total(args, pt, a) is Some && sum_terms(
            args,
            pt,
            terms_den(b),
            n + 1,
        ) is Some implies total(args, pt, r.push(b[n as int])) == Some(
        total(args, pt, a)->Some_0 + sum_terms(args, pt, terms_den(b), n + 1)->Some_0,
    ) by {
        lemma_total_push(args, pt, r, b[n as int]);
        assert(total(args, pt, r) is Some);
    }
}

/// `r` with its term `i` as `k` times the same variable at the end, or without it where `k` is 0.
spec fn with_step(r: Seq<(i64, VarData)>, i: int, k: i64, v: VarData) -> Seq<(i64, VarData)> {
    if k == 0 {
        r.remove(i)
    } else {
        r.remove(i).push((k, v))
    }
}

/// A term of `b` whose variable term `i` of `r` has is added to that one.
proof fn lemma_added_step(
    a: Seq<(i64, VarData)>,
    b: Seq<(i64, VarData)>,
    n: nat,
    r: Seq<(i64, VarData)>,
    i: int,
    k: i64,
)
    requires
        terms_added(a, b, n, r) && n < b.len() && 0 <= i < r.len() && r[i].1.den()
            == b[n as int].1.den() && k == r[i].0 + b[n as int].0,
    ensures
        terms_added(a, b, n + 1, with_step(r, i, k, b[n as int].1)),
{
    reveal(terms_added);
    let x = b[n as int];
    let new = with_step(r, i, k, x.1);
    assert(terms_den(b)[n as int] == (x.0 as int, x.1.den()));
    assert forall|args: Args, pt: Point|
        #![trigger total(args, pt, new)]
        total(args, pt, a) is Some && sum_terms(
            args,
            pt,
            terms_den(b),
            n + 1,
        ) is Some implies total(args, pt, new) == Some(
        total(args, pt, a)->Some_0 + sum_terms(args, pt, terms_den(b), n + 1)->Some_0,
    ) by {
        assert(total(args, pt, r) is Some);
        lemma_sum_remove(args, pt, r, i, r.len());
        lemma_total_push(args, pt, r.remove(i), (k, x.1));
        let v = var_val(args, pt, x.1.den())->Some_0;
        lemma_mul_is_distributive_add_other_way(v, r[i].0 as int, x.0 as int);
        lemma_mul_basics(v);
    }
}

/// The sum of two sums of terms, as data: terms of one variable are one term, and there is none
/// where they add up to 0. `None`: a stride term, or a number past an i64.
fn find_linear_sum(a: &LinearData, b: &LinearData, steps: &mut u64) -> (r: Option<LinearData>)
    ensures
        r matches Some(l) ==> linear_sum(*a, *b, l),
{
    if !a.stride_terms.is_empty() || !b.stride_terms.is_empty() {
        return None;
    }
    let constant = match a.constant.checked_add(b.constant) {
        Some(c) => c,
        None => return None,
    };
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    while terms.len() < a.terms.len()
        invariant
            terms@.len() <= a.terms@.len() && forall|x: int|
                0 <= x < terms@.len() ==> #[trigger] terms@[x] == a.terms@[x],
        decreases a.terms@.len() - terms@.len(),
    {
        terms.push(copy_term(&a.terms[terms.len()]));
    }
    proof {
        assert(terms@ =~= a.terms@);
        reveal(terms_added);
    }
    let mut n: usize = 0;
    while n < b.terms.len()
        invariant
            n <= b.terms@.len() && terms_added(a.terms@, b.terms@, n as nat, terms@),
        decreases b.terms@.len() - n,
    {
        let x = &b.terms[n];
        let mut i: usize = 0;
        while i < terms.len()
            invariant_except_break
                i <= terms@.len(),
            ensures
                i < terms@.len() ==> terms@[i as int].1.den() == x.1.den(),
            decreases terms@.len() - i,
        {
            count(steps, 1);
            if var_eq(&terms[i].1, &x.1) {
                break;
            }
            i += 1;
        }
        let ghost was = terms@;
        let mut more = copy_term(x);
        if i < terms.len() {
            more.0 = match terms[i].0.checked_add(x.0) {
                Some(k) => k,
                None => return None,
            };
            proof {
                lemma_added_step(a.terms@, b.terms@, n as nat, was, i as int, more.0);
            }
            terms.remove(i);
            if more.0 != 0 {
                terms.push(more);
            }
        } else {
            proof {
                lemma_added_push(a.terms@, b.terms@, n as nat, was);
            }
            terms.push(more);
        }
        n += 1;
    }
    let l = LinearData { constant, terms, stride_terms: Vec::new() };
    proof {
        lemma_linear_sum(*a, *b, l);
    }
    Some(l)
}

/// The terms added and the constants added are the sum.
proof fn lemma_linear_sum(a: LinearData, b: LinearData, l: LinearData)
    requires
        a.stride_terms@.len() == 0 && b.stride_terms@.len() == 0 && l.stride_terms@.len() == 0,
        l.constant == a.constant + b.constant && terms_added(
            a.terms@,
            b.terms@,
            b.terms@.len(),
            l.terms@,
        ),
    ensures
        linear_sum(a, b, l),
{
    reveal(linear_sum);
    reveal(terms_added);
    assert(a.den().terms == terms_den(a.terms@) && b.den().terms == terms_den(b.terms@)
        && l.den().terms == terms_den(l.terms@));
    assert(a.den().stride_terms.len() == 0 && b.den().stride_terms.len() == 0
        && l.den().stride_terms.len() == 0);
    assert forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l.den())]
        eval_linear(args, pt, a.den()) is Some && eval_linear(
            args,
            pt,
            b.den(),
        ) is Some implies eval_linear(args, pt, l.den()) == Some(
        eval_linear(args, pt, a.den())->Some_0 + eval_linear(args, pt, b.den())->Some_0,
    ) by {
        assert(total(args, pt, a.terms@) is Some && total(args, pt, b.terms@) is Some);
        assert(total(args, pt, l.terms@) is Some);
    }
}

// ---------------------------------------------------------------- Decided
/// A copy of the names, on which a guard is tried.
fn copy_names(names: &Vec<Option<usize>>) -> (r: Vec<Option<usize>>)
    ensures
        r@ == names@,
{
    let mut r: Vec<Option<usize>> = Vec::new();
    while r.len() < names.len()
        invariant
            r@.len() <= names@.len() && forall|e: int|
                0 <= e < r@.len() ==> #[trigger] r@[e] == names@[e],
        decreases names@.len() - r@.len(),
    {
        r.push(names[r.len()]);
    }
    assert(r@ =~= names@);
    r
}

/// The guard that was tried on `tried` gave no coordinate a name.
fn check_no_new_name(names: &Vec<Option<usize>>, tried: &Vec<Option<usize>>) -> (ok: bool)
    requires
        more_names(names@, tried@),
    ensures
        ok ==> tried@ == names@,
{
    let mut e: usize = 0;
    while e < names.len()
        invariant
            e <= names@.len() && more_names(names@, tried@) && forall|x: int|
                0 <= x < e ==> #[trigger] tried@[x] == names@[x],
        decreases names@.len() - e,
    {
        if names[e].is_none() && tried[e].is_some() {
            return false;
        }
        assert(names@[e as int] is Some ==> tried@[e as int] == names@[e as int]);
        e += 1;
    }
    assert(tried@ =~= names@);
    true
}

/// Names between two that are the same are those too.
proof fn lemma_names_kept(
    mid: Seq<Option<usize>>,
    end: Seq<Option<usize>>,
    names: Seq<Option<usize>>,
)
    requires
        more_names(names, mid) && more_names(mid, end) && end == names,
    ensures
        mid == names,
{
    assert forall|e: int| 0 <= e < names.len() implies mid[e] == names[e] by {
        assert(mid[e] is Some ==> end[e] == mid[e]);
    }
    assert(mid =~= names);
}

/// `guard_sum`, decided.
fn check_guard_is_sum(
    ns: &Vec<Ivl>,
    views: (&ViewData, &ViewData),
    names: &Vec<Option<usize>>,
    a: &AffineData,
    b: &AffineData,
    g: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> guard_sum(names@, *a, *b, *g),
{
    if g.words.len() < a.words.len() || g.words.len() - a.words.len() != b.words.len() {
        return false;
    }
    let l = match find_linear_sum(&a.linear, &b.linear, steps) {
        Some(l) => l,
        None => return false,
    };
    let (o, w) = views;
    let mut tried = copy_names(names);
    if !check_words_named(ns, views, &mut tried, &g.words, 0, &a.words, steps) {
        return false;
    }
    let ghost first = tried@;
    if !check_words_named(ns, views, &mut tried, &g.words, a.words.len(), &b.words, steps) {
        return false;
    }
    let ghost second = tried@;
    if !check_linear_named(ns, o, w, &mut tried, &g.linear, &l, steps) || !check_no_new_name(
        names,
        &tried,
    ) {
        return false;
    }
    proof {
        lemma_names_kept(second, tried@, names@);
        lemma_names_kept(first, second, names@);
        let ws = a.words@ + b.words@;
        assert forall|x: int| 0 <= x < g.words@.len() implies word_named(
            names@,
            #[trigger] g.words@[x],
            ws[x],
        ) by {
            if x < a.words@.len() {
                assert(ws[x] == a.words@[x]);
            } else {
                assert(ws[x] == b.words@[x - a.words@.len()]);
            }
        }
    }
    true
}

/// `guard_given`, decided. `views`: the output's and the write's.
fn check_guard_given(
    ns: &Vec<Ivl>,
    views: (&ViewData, &ViewData),
    names: &Vec<Option<usize>>,
    g: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> guard_given(names@, views.0.guards@, *g),
{
    let gs = &views.0.guards;
    let mut h: usize = 0;
    while h < gs.len()
        invariant
            *gs == views.0.guards,
        decreases gs@.len() - h,
    {
        count(steps, 1);
        let mut tried = copy_names(names);
        if check_affine_named(ns, views, &mut tried, g, &gs[h], steps) && check_no_new_name(
            names,
            &tried,
        ) {
            assert(affine_named(names@, *g, gs@[h as int]));
            return true;
        }
        let mut k: usize = 0;
        while k < gs.len()
            invariant
                *gs == views.0.guards && h < gs@.len(),
            decreases gs@.len() - k,
        {
            count(steps, 1);
            if check_guard_is_sum(ns, views, names, &gs[h], &gs[k], g, steps) {
                assert(guard_sum(names@, gs@[h as int], gs@[k as int], *g));
                return true;
            }
            k += 1;
        }
        h += 1;
    }
    false
}

/// **Each guard of the write follows from the output's**, under the names that the cell gave.
/// `views`: the output's and the write's.
pub(super) fn check_guards_given(
    ns: &Vec<Ivl>,
    views: (&ViewData, &ViewData),
    names: &Vec<Option<usize>>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> guards_given(names@, views.0.guards@, views.1.guards@),
{
    let (o, w) = views;
    let mut g: usize = 0;
    while g < w.guards.len()
        invariant
            g <= w.guards@.len() && views == (o, w) && forall|x: int|
                0 <= x < g ==> guard_given(names@, o.guards@, #[trigger] w.guards@[x]),
        decreases w.guards@.len() - g,
    {
        if !check_guard_given(ns, views, names, &w.guards[g], steps) {
            return false;
        }
        g += 1;
    }
    true
}

} // verus!

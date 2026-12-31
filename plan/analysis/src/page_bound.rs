//! An index word of a view is at most `up`, a linear term over the plan's parameters, wherever the
//! event's integer facts hold: `up - w >= 0` over the view's own box, or over every entry of `w`'s
//! table (`word_below`). `up` need not be a constant: a page number is below the pool's page count,
//! which is a parameter, and the pool's size grows with the same parameter.
//!
//! The view may bound its word itself: a guard `up - w >= 0` holds at every point where the view
//! touches a cell, so `w` is at most `up` there; of other points it says nothing. A sorted list
//! that fills its unused places with the token count `n` is read under the guard `n - 1 - w >= 0`:
//! its own facts give `n`, one token past the end, and only the guard gives `n - 1`.
//!
//! `with_page(l, k, up)` is the largest offset of a cell at `l` in a page of `k` bytes:
//! `l + k * up`, as one linear term, so that it can cancel against the buffer's size.
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for Option here"
)]
#![allow(
    clippy::manual_unwrap_or_default,
    clippy::manual_unwrap_or,
    reason = "the match is the form Verus reads"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::coverage::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use crate::ranges::*;
use crate::room::*;
use crate::table_words::*;
use coral_plan_ir::terms::*;
use crate::word_range::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `up - w`.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn up_less(up: Linear, w: Word) -> Affine {
    Affine { linear: up, words: seq![(-1int, w)] }
}

/// `up - entry >= 0` for entries `c` to `c + b` of the buffer `w` reads: a table that starts at
/// `c`.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn table_up(up: Linear, w: Word, c: int, b: Linear) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![b],
        guards: Seq::empty(),
        conclusion: up_less(up, entry_at(w, c)),
    }
}

/// One of the view's guards is `up - w >= 0`.
#[verifier::opaque]
pub open spec fn up_guarded(v: View, w: Word, up: Linear) -> bool {
    exists|g: int| 0 <= g < v.guards.len() && #[trigger] v.guards[g] == up_less(up, w)
}

/// The facts, or a guard of the view, put `w` at or below `up` at every point of the view, where
/// its guards hold; `up` reads no coordinate.
#[verifier::opaque]
pub open spec fn word_below(
    ps: Seq<Ivl>,
    v: ViewData,
    pre: Seq<AssertData>,
    w: Word,
    up: Linear,
) -> bool {
    &&& linear_dims_below(up, 0)
    &&& {
        ||| has_fact(pre, box_fact(v.den(), up_less(up, w)))
        ||| exists|c: int, b: Linear| #[trigger]
            has_fact(pre, table_up(up, w, c, b)) && index_below(
                ps,
                less(w.index, c),
                b,
                linears_den(v.bounds@),
            )
        ||| up_guarded(v.den(), w, up)
    }
}

/// `k * t` for every term.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn scaled(ts: Seq<(int, Var)>, k: int) -> Seq<(int, Var)> {
    ts.map_values(|t: (int, Var)| (k * t.0, t.1))
}

/// `l + k * up`, for an `up` without runtime strides.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn with_page(l: Linear, k: int, up: Linear) -> Linear {
    Linear {
        constant: l.constant + k * up.constant,
        terms: l.terms + scaled(up.terms, k),
        stride_terms: l.stride_terms,
    }
}

// ---------------------------------------------------------------- Proofs
/// `up - w` evaluates through both.
proof fn lemma_up_less(at: At, up: Linear, w: Word)
    requires
        eval_affine(at.m, at.args, at.pt, up_less(up, w)) matches Some(y) && y >= 0,
    ensures
        eval_linear(at.args, at.pt, up) is Some,
        word_value(at.m, at.args, at.pt, w) is Some,
        word_value(at.m, at.args, at.pt, w)->Some_0 <= eval_linear(at.args, at.pt, up)->Some_0,
{
    let a = up_less(up, w);
    reveal_with_fuel(sum_words, 2);
    assert(a.words[0] == (-1int, w));
    assert(sum_words(at.m, at.args, at.pt, a.words, 1) is Some);
}

/// **The word is at most `up`** at every point of the view.
pub proof fn lemma_word_below(
    at: At,
    ps: Seq<Ivl>,
    v: ViewData,
    pre: Seq<AssertData>,
    w: Word,
    up: Linear,
)
    requires
        params_in(at.args, ps),
        v.rank == v.bounds@.len(),
        word_below(ps, v, pre, w, up),
        ints_hold(asserts_den(pre), at.m, at.args),
        point_ok(at.m, at.args, v.den(), at.pt),
    ensures
        eval_linear(at.args, at.pt, up) is Some,
        word_value(at.m, at.args, at.pt, w) is Some,
        word_value(at.m, at.args, at.pt, w)->Some_0 <= eval_linear(at.args, at.pt, up)->Some_0,
{
    reveal(has_fact);
    reveal(index_below);
    reveal(params_in);
    reveal(word_below);
    let At { m, args, pt } = at;
    let bs = linears_den(v.bounds@);
    assert(at_box(args, pt, bs)) by {
        reveal(ViewData::den);
    }
    if has_fact(pre, box_fact(v.den(), up_less(up, w))) {
        lemma_listed_fact(m, args, pre, box_fact(v.den(), up_less(up, w)));
        lemma_all_hold(m, args, box_fact(v.den(), up_less(up, w)), pt);
        lemma_up_less(at, up, w);
    } else if up_guarded(v.den(), w, up) {
        reveal(up_guarded);
        reveal(guards_hold);
        let g = choose|g: int|
            0 <= g < v.den().guards.len() && #[trigger] v.den().guards[g] == up_less(up, w);
        assert(eval_affine(m, args, pt, v.den().guards[g]) is Some);
        lemma_up_less(at, up, w);
    } else {
        let (c, b) = choose|c: int, b: Linear| #[trigger]
            has_fact(pre, table_up(up, w, c, b)) && index_below(ps, less(w.index, c), b, bs);
        let x = eval_linear(args, pt, less(w.index, c))->Some_0;
        let q = seq![x];
        assert(eval_linear(args, pt, less(w.index, c)) is Some && 0 <= x && eval_linear(
            args,
            q,
            b,
        ) is Some && x < eval_linear(args, q, b)->Some_0);
        lemma_listed_fact(m, args, pre, table_up(up, w, c, b));
        assert(in_box(args, q, 1, seq![b])) by {
            reveal(in_box);
            assert(seq![b][0] == b);
        }
        assert(guards_hold(m, args, q, Seq::empty())) by {
            reveal(guards_hold);
        }
        lemma_all_hold(m, args, table_up(up, w, c, b), q);
        lemma_up_less(At { m, args, pt: q }, up, entry_at(w, c));
        lemma_linear_prefix(args, q, pt, up, 0);
        lemma_shifted_word(m, args, pt, w, c);
    }
}

/// The first terms of a joined list are the first list's.
proof fn lemma_terms_first(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= a.len(),
    ensures
        sum_terms(args, pt, a + b, n) == sum_terms(args, pt, a, n),
    decreases n,
{
    reveal(sum_terms);
    if n > 0 {
        lemma_terms_first(args, pt, a, b, (n - 1) as nat);
        assert((a + b)[n - 1] == a[n - 1]);
    }
}

/// `a` followed by `n` scaled terms of `b`.
proof fn lemma_terms_scaled(
    args: Args,
    pt: Point,
    a: Seq<(int, Var)>,
    b: Seq<(int, Var)>,
    k: int,
    n: nat,
)
    requires
        n <= b.len(),
        sum_terms(args, pt, a, a.len()) is Some,
        sum_terms(args, pt, b, n) is Some,
    ensures
        sum_terms(args, pt, a + scaled(b, k), a.len() + n) == Some(
            sum_terms(args, pt, a, a.len())->Some_0 + k * sum_terms(args, pt, b, n)->Some_0,
        ),
    decreases n,
{
    reveal(sum_terms);
    let s = a + scaled(b, k);
    if n == 0 {
        lemma_terms_first(args, pt, a, scaled(b, k), a.len());
        lemma_mul_basics(k);
    } else {
        lemma_terms_scaled(args, pt, a, b, k, (n - 1) as nat);
        assert(s[a.len() + n - 1] == (k * b[n - 1].0, b[n - 1].1));
        let (r, c, x) = (
            sum_terms(args, pt, b, (n - 1) as nat)->Some_0,
            b[n - 1].0,
            var_val(args, pt, b[n - 1].1)->Some_0,
        );
        lemma_mul_is_distributive_add(k, r, c * x);
        lemma_mul_is_associative(k, c, x);
    }
}

/// `l + k * up` has that value.
pub proof fn lemma_with_page(args: Args, pt: Point, l: Linear, k: int, up: Linear)
    requires
        up.stride_terms.len() == 0,
        eval_linear(args, pt, l) is Some,
        eval_linear(args, pt, up) is Some,
    ensures
        eval_linear(args, pt, with_page(l, k, up)) == Some(
            eval_linear(args, pt, l)->Some_0 + k * eval_linear(args, pt, up)->Some_0,
        ),
{
    reveal(eval_linear);
    reveal(sum_strides);
    lemma_terms_scaled(args, pt, l.terms, up.terms, k, up.terms.len());
    assert(scaled(up.terms, k).len() == up.terms.len());
    let t = sum_terms(args, pt, up.terms, up.terms.len())->Some_0;
    lemma_mul_is_distributive_add(k, up.constant, t);
}

/// A listed fact, by what it says.
proof fn lemma_fact_in(pre: Seq<AssertData>, a: AssertData, fact: MemAssert)
    requires
        pre.contains(a),
        a.den() == fact,
    ensures
        has_fact(pre, fact),
{
    reveal(has_fact);
    let i = choose|i: int| 0 <= i < pre.len() && pre[i] == a;
    assert(pre[i].den() == fact);
}

// ---------------------------------------------------------------- The checks
/// The fact `a` puts `w` at or below its linear part.
pub fn find_word_bound_in_fact<'a>(
    ps: &Vec<Ivl>,
    v: &ViewData,
    a: &'a AssertData,
    w: &WordData,
) -> (r: Option<&'a LinearData>)
    ensures
        r matches Some(up) ==> up.stride_terms@.len() == 0 && forall|pre: Seq<AssertData>|
            pre.contains(*a) ==> #[trigger] word_below(ps@, *v, pre, w.den(), up.den()),
{
    proof {
        reveal(has_fact);
        reveal(word_below);
    }
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if conclusion.words.len() != 1 || conclusion.words[0].0 != -1
                || !conclusion.linear.stride_terms.is_empty() || !linear_below(
                &conclusion.linear,
                0,
            ) {
                return None;
            }
            let up = &conclusion.linear;
            let e = &conclusion.words[0].1;
            let (whole, own) = (entry_shift(e, w), word_eq(e, w));
            let c = match whole {
                Some(c) => c,
                None => 0,
            };
            if whole.is_some() && *rank == 1 && bounds.len() == 1 && guards.is_empty()
                && check_shifted_index_below(ps, &w.index, c, &bounds[0], &v.bounds) {
                proof {
                    let b = bounds@[0].den();
                    assert(a.den() == table_up(up.den(), w.den(), c as int, b)) by {
                        reveal(AssertData::den);
                        assert(linears_den(bounds@) =~= seq![b]);
                        assert(affines_den(guards@) =~= Seq::<Affine>::empty());
                        assert(conclusion.den().words =~= seq![
                            (-1int, entry_at(w.den(), c as int)),
                        ]);
                    }
                    assert forall|pre: Seq<AssertData>|
                        pre.contains(*a) implies #[trigger] word_below(
                        ps@,
                        *v,
                        pre,
                        w.den(),
                        up.den(),
                    ) by {
                        lemma_fact_in(pre, *a, table_up(up.den(), w.den(), c as int, b));
                    }
                }
                return Some(up);
            }
            if own && *rank == v.rank && bounds.len() == v.bounds.len() && guards.len()
                == v.guards.len() && bounds_guards_eq(bounds, guards, v) {
                proof {
                    assert(a.den() == box_fact(v.den(), up_less(up.den(), w.den()))) by {
                        reveal(AssertData::den);
                        reveal(ViewData::den);
                        assert(linears_den(bounds@) =~= linears_den(v.bounds@));
                        assert(affines_den(guards@) =~= affines_den(v.guards@));
                        assert(conclusion.den().words =~= seq![(-1int, w.den())]);
                    }
                    assert forall|pre: Seq<AssertData>|
                        pre.contains(*a) implies #[trigger] word_below(
                        ps@,
                        *v,
                        pre,
                        w.den(),
                        up.den(),
                    ) by {
                        lemma_fact_in(pre, *a, box_fact(v.den(), up_less(up.den(), w.den())));
                    }
                }
                return Some(up);
            }
            None
        },
        _ => None,
    }
}

/// The view's guard `g` puts `w` at or below its linear part.
pub fn find_word_bound_in_guard<'a>(v: &'a ViewData, g: usize, w: &WordData) -> (r: Option<
    &'a LinearData,
>)
    requires
        g < v.guards@.len(),
    ensures
        r matches Some(up) ==> up.stride_terms@.len() == 0 && forall|
            ps: Seq<Ivl>,
            pre: Seq<AssertData>,
        | #[trigger]
            word_below(ps, *v, pre, w.den(), up.den()),
{
    let a = &v.guards[g];
    let up = &a.linear;
    if a.words.len() != 1 || a.words[0].0 != -1 || !up.stride_terms.is_empty() || !linear_below(
        up,
        0,
    ) {
        return None;
    }
    if !word_eq(&a.words[0].1, w) {
        return None;
    }
    proof {
        reveal(ViewData::den);
        reveal(up_guarded);
        reveal(word_below);
        assert(a.den().words =~= seq![(-1int, w.den())]);
        assert(v.den().guards[g as int] == up_less(up.den(), w.den()));
    }
    Some(up)
}

/// `with_page`, when it fits.
pub fn compute_offset_at_page_bound(l: &LinearData, k: i64, up: &LinearData) -> (r: Option<
    LinearData,
>)
    ensures
        r matches Some(s) ==> s.den() == with_page(l.den(), k as int, up.den()),
{
    let c = match k.checked_mul(up.constant) {
        Some(c) => c,
        None => return None,
    };
    let constant = match l.constant.checked_add(c) {
        Some(c) => c,
        None => return None,
    };
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut terms = copy_terms(&l.terms);
    let mut i: usize = 0;
    while i < up.terms.len()
        invariant
            i <= up.terms@.len(),
            terms@.len() == l.terms@.len() + i,
            forall|x: int|
                0 <= x < l.terms@.len() ==> (#[trigger] terms@[x]).0 == l.terms@[x].0
                    && terms@[x].1.den() == l.terms@[x].1.den(),
            forall|x: int|
                l.terms@.len() <= x < terms@.len() ==> (#[trigger] terms@[x]).0 == k * up.terms@[x
                    - l.terms@.len()].0 && terms@[x].1.den() == up.terms@[x
                    - l.terms@.len()].1.den(),
        decreases up.terms@.len() - i,
    {
        let q = match k.checked_mul(up.terms[i].0) {
            Some(q) => q,
            None => return None,
        };
        terms.push((q, copy_var(&up.terms[i].1)));
        i += 1;
    }
    let s = LinearData { constant, terms, stride_terms: Vec::new() };
    proof {
        let (a, b) = (s.den(), with_page(l.den(), k as int, up.den()));
        assert(a.terms =~= b.terms) by {
            assert forall|x: int| 0 <= x < a.terms.len() implies a.terms[x] == b.terms[x] by {
                assert(a.terms[x] == (s.terms@[x].0 as int, s.terms@[x].1.den()));
                if x < l.terms@.len() {
                    assert(b.terms[x] == (l.terms@[x].0 as int, l.terms@[x].1.den()));
                } else {
                    let y = x - l.terms@.len();
                    assert(up.den().terms[y] == (up.terms@[y].0 as int, up.terms@[y].1.den()));
                    assert(b.terms[x] == (k * up.den().terms[y].0, up.den().terms[y].1));
                }
            }
        }
        assert(a.stride_terms =~= b.stride_terms);
    }
    Some(s)
}

} // verus!

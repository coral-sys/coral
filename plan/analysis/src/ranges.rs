//! Bounds on index terms over a plan's argument frame: `linear_range` returns an interval that
//! holds the term's value at every argument whose parameters lie in their ranges and every point
//! whose coordinates lie in theirs, and shows that the term evaluates there. It is sound, not
//! exact: a term it cannot bound (a parameter or coordinate with no range, a stride product with a
//! negative side, a bound outside `i64`) gets no interval, and the check that asked refuses.
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for Option here"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_spec::execution::memory::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::ids::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// An interval of integers, both ends included.
pub type Ivl = (i64, i64);

/// `x` is in the interval.
// verus-lint: allow(no-new-open-spec): two comparisons; the interval arithmetic unfolds them
pub open spec fn within(x: int, r: Ivl) -> bool {
    r.0 <= x <= r.1
}

/// The parameters lie in `ps`.
#[verifier::opaque]
pub open spec fn params_in(args: Args, ps: Seq<Ivl>) -> bool {
    forall|p: int|
        0 <= p < ps.len() ==> args.ints.contains_key(ParamId(p as nat)) && within(
            args.ints[ParamId(p as nat)],
            #[trigger] ps[p],
        )
}

/// The constant `c` has the value `c` everywhere.
pub proof fn lemma_const_at(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, lin_c(c)) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// Parameters in their ranges have values.
pub proof fn lemma_params_ints(args: Args, ps: Seq<Ivl>)
    requires
        params_in(args, ps),
    ensures
        forall|p: ParamId| p.0 < ps.len() ==> #[trigger] args.ints.contains_key(p),
{
    reveal(params_in);
    assert forall|p: ParamId| p.0 < ps.len() implies #[trigger] args.ints.contains_key(p) by {
        assert(within(args.ints[ParamId(p.0)], ps[p.0 as int]));
    }
}

/// The parameters lie in `ps` and the point's coordinates in `ds`, by index.
#[verifier::opaque]
pub open spec fn in_ranges(args: Args, pt: Point, ps: Seq<Ivl>, ds: Seq<Ivl>) -> bool {
    &&& params_in(args, ps)
    &&& pt.len() == ds.len()
    &&& forall|d: int| 0 <= d < ds.len() ==> within(#[trigger] pt[d], ds[d])
}

/// `o` evaluates to a value in `r`.
// verus-lint: allow(no-new-open-spec): an evaluated term in an interval; the interval arithmetic unfolds it
pub open spec fn val_in(o: Option<int>, r: Ivl) -> bool {
    o matches Some(x) && within(x, r)
}

fn add_range(a: Ivl, b: Ivl) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> forall|x: int, y: int|
            within(x, a) && within(y, b) ==> within(#[trigger] (x + y), s),
{
    match (a.0.checked_add(b.0), a.1.checked_add(b.1)) {
        (Some(lo), Some(hi)) => Some((lo, hi)),
        _ => None,
    }
}

/// The range of `c * x` for `x` in `a`.
fn coef_range(c: i64, a: Ivl) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> forall|x: int| within(x, a) ==> within(#[trigger] (c * x), s),
{
    let up = c >= 0;
    let (l, h) = if up {
        (a.0, a.1)
    } else {
        (a.1, a.0)
    };
    match (c.checked_mul(l), c.checked_mul(h)) {
        (Some(lo), Some(hi)) => {
            assert forall|x: int| within(x, a) implies within(#[trigger] (c * x), (lo, hi)) by {
                if c >= 0 {
                    lemma_mul_inequality(a.0 as int, x, c as int);
                    lemma_mul_inequality(x, a.1 as int, c as int);
                    lemma_mul_is_commutative(c as int, x);
                    lemma_mul_is_commutative(c as int, a.0 as int);
                    lemma_mul_is_commutative(c as int, a.1 as int);
                } else {
                    lemma_mul_inequality(a.0 as int, x, -(c as int));
                    lemma_mul_inequality(x, a.1 as int, -(c as int));
                    lemma_mul_unary_negation(x, c as int);
                    lemma_mul_unary_negation(a.0 as int, c as int);
                    lemma_mul_unary_negation(a.1 as int, c as int);
                    lemma_mul_is_commutative(c as int, x);
                    lemma_mul_is_commutative(c as int, a.0 as int);
                    lemma_mul_is_commutative(c as int, a.1 as int);
                }
            }
            Some((lo, hi))
        },
        _ => None,
    }
}

/// The range of `x * y` for non-negative ranges.
fn prod_range(a: Ivl, b: Ivl) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> forall|x: int, y: int|
            within(x, a) && within(y, b) ==> within(#[trigger] (x * y), s),
{
    if a.0 < 0 || b.0 < 0 {
        return None;
    }
    match (a.0.checked_mul(b.0), a.1.checked_mul(b.1)) {
        (Some(lo), Some(hi)) => {
            assert forall|x: int, y: int| within(x, a) && within(y, b) implies within(
                #[trigger] (x * y),
                (lo, hi),
            ) by {
                lemma_mul_inequality(a.0 as int, x, b.0 as int);
                lemma_mul_inequality(b.0 as int, y, x);
                lemma_mul_is_commutative(x, b.0 as int);
                lemma_mul_is_commutative(x, y);
                lemma_mul_inequality(x, a.1 as int, y);
                lemma_mul_inequality(y, b.1 as int, a.1 as int);
                lemma_mul_is_commutative(a.1 as int, y);
                lemma_mul_is_commutative(a.1 as int, b.1 as int);
            }
            Some((lo, hi))
        },
        _ => None,
    }
}

fn var_range(v: &VarData, ps: &Vec<Ivl>, ds: &Vec<Ivl>) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, ps@, ds@) ==> val_in(var_val(args, pt, v.den()), s),
{
    proof {
        reveal(in_ranges);
        reveal(params_in);
    }
    proof {
        reveal(var_val);
    }
    match v {
        VarData::Dim(d) => if *d < ds.len() as u64 {
            let s = ds[*d as usize];
            assert forall|args: Args, pt: Point| #[trigger]
                in_ranges(args, pt, ps@, ds@) implies val_in(var_val(args, pt, v.den()), s) by {
                assert(within(pt[*d as int], ds@[*d as int]));
            }
            Some(s)
        } else {
            None
        },
        VarData::Param(ParamIx(p)) => if *p < ps.len() as u64 {
            let s = ps[*p as usize];
            assert forall|args: Args, pt: Point| #[trigger]
                in_ranges(args, pt, ps@, ds@) implies val_in(var_val(args, pt, v.den()), s) by {
                assert(within(args.ints[ParamId(*p as nat)], ps@[*p as int]));
            }
            Some(s)
        } else {
            None
        },
        // Item digits are not bounded here: a view that uses one is refused.
        VarData::ItemDiv(_) | VarData::ItemMod(_) => None,
    }
}

/// The sum of the first `n` terms (then of the first `k` strides) lies in `s`, at every argument
/// and point in range.
spec fn terms_in(d: Linear, ps: Seq<Ivl>, ds: Seq<Ivl>, n: nat, s: Ivl) -> bool {
    forall|args: Args, pt: Point| #[trigger]
        in_ranges(args, pt, ps, ds) ==> val_in(sum_terms(args, pt, d.terms, n), s)
}

spec fn strides_in(d: Linear, ps: Seq<Ivl>, ds: Seq<Ivl>, n: nat, s: Ivl) -> bool {
    forall|args: Args, pt: Point| #[trigger]
        in_ranges(args, pt, ps, ds) ==> val_in(sum_strides(args, pt, d.stride_terms, n), s)
}

fn terms_range(l: &LinearData, ps: &Vec<Ivl>, ds: &Vec<Ivl>) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> terms_in(l.den(), ps@, ds@, l.den().terms.len(), s),
{
    proof {
        reveal(sum_terms);
        reveal(var_val);
    }
    let ghost d = l.den();
    let mut s: Ivl = (0, 0);
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            d == l.den(),
            d.terms.len() == l.terms@.len(),
            terms_in(d, ps@, ds@, i as nat, s),
        decreases l.terms@.len() - i,
    {
        proof {
            reveal(sum_terms);
            reveal(var_val);
        }
        let c = l.terms[i].0;
        let v = match var_range(&l.terms[i].1, ps, ds) {
            Some(v) => v,
            None => return None,
        };
        let t = match coef_range(c, v) {
            Some(t) => t,
            None => return None,
        };
        let s2 = match add_range(s, t) {
            Some(x) => x,
            None => return None,
        };
        proof {
            assert(d.terms[i as int] == (c as int, l.terms@[i as int].1.den()));
            assert forall|args: Args, pt: Point| #[trigger]
                in_ranges(args, pt, ps@, ds@) implies val_in(
                sum_terms(args, pt, d.terms, (i + 1) as nat),
                s2,
            ) by {
                let x = sum_terms(args, pt, d.terms, i as nat)->Some_0;
                let y = var_val(args, pt, d.terms[i as int].1)->Some_0;
                assert(within(c * y, t));
                assert(within(x + c * y, s2));
            }
        }
        s = s2;
        i += 1;
    }
    Some(s)
}

fn strides_range(l: &LinearData, ps: &Vec<Ivl>, ds: &Vec<Ivl>) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> strides_in(l.den(), ps@, ds@, l.den().stride_terms.len(), s),
{
    proof {
        reveal(sum_strides);
        reveal(var_val);
    }
    let ghost d = l.den();
    let mut s: Ivl = (0, 0);
    let mut i: usize = 0;
    while i < l.stride_terms.len()
        invariant
            i <= l.stride_terms@.len(),
            d == l.den(),
            d.stride_terms.len() == l.stride_terms@.len(),
            strides_in(d, ps@, ds@, i as nat, s),
        decreases l.stride_terms@.len() - i,
    {
        proof {
            reveal(sum_strides);
            reveal(var_val);
        }
        let (a, b) = l.stride_terms[i];
        let (u, v) = match (
            var_range(&VarData::Dim(a), ps, ds),
            var_range(&VarData::Param(ParamIx(b)), ps, ds),
        ) {
            (Some(u), Some(v)) => (u, v),
            _ => return None,
        };
        let t = match prod_range(u, v) {
            Some(t) => t,
            None => return None,
        };
        let s2 = match add_range(s, t) {
            Some(x) => x,
            None => return None,
        };
        proof {
            assert(d.stride_terms[i as int] == (DimId(a as nat), ParamId(b as nat)));
            assert forall|args: Args, pt: Point| #[trigger]
                in_ranges(args, pt, ps@, ds@) implies val_in(
                sum_strides(args, pt, d.stride_terms, (i + 1) as nat),
                s2,
            ) by {
                let w = sum_strides(args, pt, d.stride_terms, i as nat)->Some_0;
                let x = var_val(args, pt, Var::Dim(DimId(a as nat)))->Some_0;
                let y = var_val(args, pt, Var::Param(ParamId(b as nat)))->Some_0;
                assert(within(x * y, t));
                assert(within(w + x * y, s2));
            }
        }
        s = s2;
        i += 1;
    }
    Some(s)
}

/// An interval holding `l`'s value at every argument and point in range, where one is found (module
/// doc).
pub fn linear_range(l: &LinearData, ps: &Vec<Ivl>, ds: &Vec<Ivl>) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, ps@, ds@) ==> val_in(eval_linear(args, pt, l.den()), s),
{
    let (a, b) = match (terms_range(l, ps, ds), strides_range(l, ps, ds)) {
        (Some(a), Some(b)) => (a, b),
        _ => return None,
    };
    let c = l.constant;
    let s1 = match add_range((c, c), a) {
        Some(x) => x,
        None => return None,
    };
    let s2 = match add_range(s1, b) {
        Some(x) => x,
        None => return None,
    };
    proof {
        let d = l.den();
        assert forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, ps@, ds@) implies val_in(eval_linear(args, pt, d), s2) by {
            let x = sum_terms(args, pt, d.terms, d.terms.len())->Some_0;
            let y = sum_strides(args, pt, d.stride_terms, d.stride_terms.len())->Some_0;
            assert(within(c + x, s1));
            assert(within((c + x) + y, s2));
        }
    }
    Some(s2)
}

/// `l` has a value from `lo` to `hi`, both included, whatever values in their ranges the frame's
/// parameters take.
#[verifier::opaque]
pub open spec fn always_in(f: FrameData, l: Linear, lo: int, hi: int) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (eval_linear(args, Seq::empty(), l) matches Some(v) && lo
            <= v <= hi)
}

/// Whether `l` is shown to lie from `lo` to `hi`: by its interval ([`linear_range`]), so sound and
/// not exact.
pub fn check_always_in_range(f: &FrameData, l: &LinearData, lo: i64, hi: i64) -> (r: bool)
    ensures
        r ==> always_in(*f, l.den(), lo as int, hi as int),
{
    let none: Vec<Ivl> = Vec::new();
    let Some(s) = linear_range(l, &f.params, &none) else {
        return false;
    };
    if s.0 < lo || s.1 > hi {
        return false;
    }
    proof {
        reveal(always_in);
        assert forall|args: Args| #[trigger] params_in(args, f.params@) implies (eval_linear(
            args,
            Seq::empty(),
            l.den(),
        ) matches Some(v) && lo <= v <= hi) by {
            assert(in_ranges(args, Seq::empty(), f.params@, none@)) by {
                reveal(in_ranges);
            }
        }
    }
    true
}

} // verus!

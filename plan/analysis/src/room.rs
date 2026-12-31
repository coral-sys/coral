//! A linear form over a plan's parameters ([`Room`], a short list of the ones it names), for bounds
//! where both sides may grow with the same parameter: equal terms cancel before the form is bounded
//! over the parameter ranges ([`room_left`]).
//!
//! [`sub_max`] subtracts the most an index term can be over a view's box: a coordinate is at most
//! its bound less one, and a bound reads parameters and coordinates whose bounds read only
//! parameters. Sound, not exact: a longer chain of bounds, or a value outside `i64`, is refused.
//! Apart from `inside` so that the byte-level definitions stay out of these proofs' solver context.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- One linear form over the
// parameters
/// `sum t[i].1 * param t[i].0` over the first `n` pairs.
// verus-lint: allow(no-new-open-spec): the recursive sum the form denotes; its induction lemmas unfold it
pub open spec fn pair_sum(args: Args, t: Seq<(u64, i64)>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        pair_sum(args, t, (n - 1) as nat) + t[n - 1].1 * args.ints[ParamId(t[n - 1].0 as nat)]
    }
}

/// `c + sum t[i].1 * param t[i].0`: a short list of the parameters the terms so far name, so its
/// cost follows the view and not the plan's parameter count.
pub struct Room {
    /// The constant.
    pub c: i64,
    /// Pairs of a parameter and its coefficient.
    pub t: Vec<(u64, i64)>,
}

impl Room {
    /// The form's value at `args`.
    // verus-lint: allow(no-new-open-spec): the number the form denotes; every room lemma computes with it
    pub open spec fn val(self, args: Args) -> int {
        self.c + pair_sum(args, self.t@, self.t@.len())
    }
}

/// Every parameter the form names is below `np`.
#[verifier::opaque]
pub open spec fn room_in(r: Room, np: int) -> bool {
    forall|i: int| 0 <= i < r.t@.len() ==> (#[trigger] r.t@[i]).0 < np
}

proof fn lemma_pair_update(args: Args, t: Seq<(u64, i64)>, i: int, x: i64, n: nat)
    requires
        0 <= i < t.len(),
        n <= t.len(),
    ensures
        pair_sum(args, t.update(i, (t[i].0, x)), n) == pair_sum(args, t, n) + if i < n {
            (x - t[i].1) * args.ints[ParamId(t[i].0 as nat)]
        } else {
            0
        },
    decreases n,
{
    if n > 0 {
        lemma_pair_update(args, t, i, x, (n - 1) as nat);
        if i == n - 1 {
            let y = args.ints[ParamId(t[i].0 as nat)];
            lemma_mul_is_distributive_sub_other_way(y, x as int, t[i].1 as int);
        }
    }
}

proof fn lemma_pair_push(args: Args, t: Seq<(u64, i64)>, e: (u64, i64), n: nat)
    requires
        n <= t.len(),
    ensures
        pair_sum(args, t.push(e), n) == pair_sum(args, t, n),
    decreases n,
{
    if n > 0 {
        lemma_pair_push(args, t, e, (n - 1) as nat);
    }
}

/// `r += k`.
pub fn add_const(r: &mut Room, k: i64) -> (ok: bool)
    ensures
        final(r).t@ == old(r).t@,
        ok ==> forall|args: Args| #[trigger] final(r).val(args) == old(r).val(args) + k,
{
    match r.c.checked_add(k) {
        Some(c) => {
            r.c = c;
            true
        },
        None => false,
    }
}

/// `r += k * param p`, for a parameter of the plan.
fn add_param(r: &mut Room, p: u64, k: i64, np: usize) -> (ok: bool)
    requires
        room_in(*old(r), np as int),
    ensures
        room_in(*final(r), np as int),
        ok ==> p < np && forall|args: Args| #[trigger]
            final(r).val(args) == old(r).val(args) + k * args.ints[ParamId(p as nat)],
{
    proof {
        reveal(room_in);
    }
    if p >= np as u64 {
        return false;
    }
    let ghost t0 = r.t@;
    let mut i: usize = 0;
    while i < r.t.len()
        invariant
            i <= r.t@.len(),
            r.t@ == t0,
            r == old(r),
            p < np,
            room_in(*r, np as int),
        decreases r.t@.len() - i,
    {
        proof {
            reveal(room_in);
        }
        if r.t[i].0 == p {
            let x = match r.t[i].1.checked_add(k) {
                Some(x) => x,
                None => return false,
            };
            r.t.set(i, (p, x));
            proof {
                assert forall|args: Args| #[trigger]
                    r.val(args) == old(r).val(args) + k * args.ints[ParamId(p as nat)] by {
                    lemma_pair_update(args, t0, i as int, x, t0.len());
                }
                assert forall|j: int| 0 <= j < r.t@.len() implies (#[trigger] r.t@[j]).0 < np by {
                    if j != i {
                        assert(r.t@[j] == t0[j]);
                        assert(t0[j].0 < np);
                    }
                }
            }
            return true;
        }
        i += 1;
    }
    r.t.push((p, k));
    proof {
        assert forall|args: Args| #[trigger]
            r.val(args) == old(r).val(args) + k * args.ints[ParamId(p as nat)] by {
            lemma_pair_push(args, t0, (p, k), t0.len());
        }
        assert forall|j: int| 0 <= j < r.t@.len() implies (#[trigger] r.t@[j]).0 < np by {
            if j < t0.len() {
                assert(r.t@[j] == t0[j]);
            }
        }
    }
    true
}

/// `l` reads only parameters: at every argument in range and any point it evaluates, and `r` has
/// grown by `k` times it.
#[verifier::opaque]
pub open spec fn grown(r0: Room, r1: Room, l: Linear, k: int, ps: Seq<Ivl>) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), params_in(args, ps)]
        params_in(args, ps) ==> eval_linear(args, pt, l) is Some && r1.val(args) == r0.val(args) + k
            * eval_linear(args, pt, l)->Some_0
}

/// No terms and no strides sum to 0.
proof fn lemma_sums_start(l: Linear)
    ensures
        forall|args: Args, pt: Point| #[trigger] sum_terms(args, pt, l.terms, 0) == Some(0int),
        forall|args: Args, pt: Point| #[trigger]
            sum_strides(args, pt, l.stride_terms, 0) == Some(0int),
{
    reveal(sum_strides);
    reveal(sum_terms);
}

/// `r += k * l`, for an `l` that reads only parameters.
pub fn add_linear(r: &mut Room, l: &LinearData, k: i64, ps: &Vec<Ivl>) -> (ok: bool)
    requires
        room_in(*old(r), ps@.len() as int),
    ensures
        room_in(*final(r), ps@.len() as int),
        ok ==> grown(*old(r), *final(r), l.den(), k as int, ps@),
{
    proof {
        reveal(grown);
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(sum_strides);
        reveal(sum_terms);
        reveal(var_val);
    }
    if !l.stride_terms.is_empty() {
        return false;
    }
    let c = match k.checked_mul(l.constant) {
        Some(c) => c,
        None => return false,
    };
    if !add_const(r, c) {
        return false;
    }
    let ghost d = l.den();
    let ghost r0 = *old(r);
    proof {
        lemma_sums_start(d);
        assert(k * 0 == 0);
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            d == l.den(),
            d.terms.len() == l.terms@.len(),
            room_in(*r, ps@.len() as int),
            c == k * l.constant,
            forall|args: Args, pt: Point|
                #![trigger sum_terms(args, pt, d.terms, i as nat), params_in(args, ps@)]
                params_in(args, ps@) ==> sum_terms(args, pt, d.terms, i as nat) is Some && r.val(
                    args,
                ) == r0.val(args) + c + k * sum_terms(args, pt, d.terms, i as nat)->Some_0,
        decreases l.terms@.len() - i,
    {
        proof {
            reveal(grown);
            reveal(params_in);
            reveal(room_in);
        }
        proof {
            reveal(sum_strides);
            reveal(sum_terms);
            reveal(var_val);
        }
        let q = match k.checked_mul(l.terms[i].0) {
            Some(q) => q,
            None => return false,
        };
        let p = match l.terms[i].1 {
            VarData::Param(p) => p.0,
            _ => return false,
        };
        let ghost r1 = *r;
        if !add_param(r, p, q, ps.len()) {
            return false;
        }
        proof {
            let t = l.terms@[i as int];
            assert(d.terms[i as int] == (t.0 as int, t.1.den()));
            assert forall|args: Args, pt: Point|
                #![trigger sum_terms(args, pt, d.terms, (i + 1) as nat), params_in(args, ps@)]
                params_in(args, ps@) implies sum_terms(args, pt, d.terms, (i + 1) as nat) is Some
                && r.val(args) == r0.val(args) + c + k * sum_terms(
                args,
                pt,
                d.terms,
                (i + 1) as nat,
            )->Some_0 by {
                assert(within(args.ints[ParamId(p as nat)], ps@[p as int]));
                let s = sum_terms(args, pt, d.terms, i as nat)->Some_0;
                let x = args.ints[ParamId(p as nat)];
                assert(r1.val(args) == r0.val(args) + c + k * s);
                lemma_mul_is_distributive_add(k as int, s, t.0 * x);
                lemma_mul_is_associative(k as int, t.0 as int, x);
            }
        }
        i += 1;
    }
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), params_in(args, ps@)]
            params_in(args, ps@) implies eval_linear(args, pt, d) is Some && r.val(args) == r0.val(
            args,
        ) + k * eval_linear(args, pt, d)->Some_0 by {
            let s = sum_terms(args, pt, d.terms, d.terms.len())->Some_0;
            assert(sum_strides(args, pt, d.stride_terms, 0) == Some(0int));
            lemma_mul_is_distributive_add(k as int, l.constant as int, s);
        }
    }
    true
}

proof fn lemma_pair_terms(args: Args, pt: Point, t: Seq<(u64, i64)>, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= t.len(),
        ts.len() == t.len(),
        forall|i: int|
            0 <= i < t.len() ==> #[trigger] ts[i] == (
                t[i].1 as int,
                Var::Param(ParamId(t[i].0 as nat)),
            ),
        forall|i: int|
            0 <= i < t.len() ==> args.ints.contains_key(ParamId((#[trigger] t[i]).0 as nat)),
    ensures
        sum_terms(args, pt, ts, n) == Some(pair_sum(args, t, n)),
    decreases n,
{
    reveal(sum_terms);
    reveal(var_val);
    if n > 0 {
        lemma_pair_terms(args, pt, t, ts, (n - 1) as nat);
        assert(ts[n - 1].1 == Var::Param(ParamId(t[n - 1].0 as nat)));
    }
}

/// The form is never negative over the parameter ranges.
pub fn room_left(r: &Room, ps: &Vec<Ivl>) -> (ok: bool)
    requires
        room_in(*r, ps@.len() as int),
    ensures
        ok ==> forall|args: Args| #[trigger] params_in(args, ps@) ==> r.val(args) >= 0,
{
    match room_range(r, ps) {
        Some(s) => s.0 >= 0,
        None => false,
    }
}

/// An interval that holds the form's value over the parameter ranges, where one is found.
pub fn room_range(r: &Room, ps: &Vec<Ivl>) -> (s: Option<Ivl>)
    requires
        room_in(*r, ps@.len() as int),
    ensures
        s matches Some(i) ==> forall|args: Args| #[trigger]
            params_in(args, ps@) ==> within(r.val(args), i),
{
    proof {
        reveal(in_ranges);
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(sum_strides);
    }
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    let n = r.t.len();
    while i < n
        invariant
            n == r.t@.len(),
            i <= n,
            terms@.len() == i,
            forall|k: int|
                0 <= k < i ==> #[trigger] terms@[k] == (
                    r.t@[k].1,
                    VarData::Param(ParamIx(r.t@[k].0)),
                ),
        decreases n - i,
    {
        proof {
            reveal(in_ranges);
            reveal(params_in);
            reveal(room_in);
        }
        proof {
            reveal(sum_strides);
        }
        terms.push((r.t[i].1, VarData::Param(ParamIx(r.t[i].0))));
        i += 1;
    }
    let l = LinearData { constant: r.c, terms, stride_terms: Vec::new() };
    let ds: Vec<Ivl> = Vec::new();
    match linear_range(&l, ps, &ds) {
        Some(s) => {
            proof {
                let d = l.den();
                assert forall|args: Args| #[trigger] params_in(args, ps@) implies within(
                    r.val(args),
                    s,
                ) by {
                    let pt = Seq::<int>::empty();
                    assert(in_ranges(args, pt, ps@, ds@));
                    assert(val_in(eval_linear(args, pt, d), s));
                    assert forall|k: int| 0 <= k < r.t@.len() implies #[trigger] d.terms[k] == (
                        r.t@[k].1 as int,
                        Var::Param(ParamId(r.t@[k].0 as nat)),
                    ) by {
                        assert(l.terms@[k] == (r.t@[k].1, VarData::Param(ParamIx(r.t@[k].0))));
                    }
                    assert forall|k: int| 0 <= k < r.t@.len() implies args.ints.contains_key(
                        ParamId((#[trigger] r.t@[k]).0 as nat),
                    ) by {
                        assert(within(args.ints[ParamId(r.t@[k].0 as nat)], ps@[r.t@[k].0 as int]));
                    }
                    lemma_pair_terms(args, pt, r.t@, d.terms, r.t@.len());
                    assert(sum_strides(args, pt, d.stride_terms, 0) == Some(0int));
                }
            }
            Some(s)
        },
        None => None,
    }
}

// ---------------------------------------------------------------- The largest value over a box
/// The point is in the box of `bounds`.
// verus-lint: allow(no-new-open-spec): the core's in_box at the rank of the bounds
pub open spec fn at_box(args: Args, pt: Point, bounds: Seq<Linear>) -> bool {
    in_box(args, pt, bounds.len(), bounds)
}

/// `r1` is at most `r0` less `k` times the first `n` terms of `l`, anywhere in the box.
spec fn below_terms(
    r0: Room,
    r1: Room,
    l: Linear,
    bs: Seq<Linear>,
    k: int,
    ps: Seq<Ivl>,
    n: nat,
) -> bool {
    forall|args: Args, pt: Point|
        #![trigger sum_terms(args, pt, l.terms, n), at_box(args, pt, bs), params_in(args, ps)]
        params_in(args, ps) && at_box(args, pt, bs) ==> sum_terms(args, pt, l.terms, n) is Some
            && r1.val(args) <= r0.val(args) - k * sum_terms(args, pt, l.terms, n)->Some_0
}

/// `r1` is at most `r0` less `k * l`, anywhere in the box, and `l` evaluates there.
#[verifier::opaque]
pub open spec fn below(
    r0: Room,
    r1: Room,
    l: Linear,
    bs: Seq<Linear>,
    k: int,
    ps: Seq<Ivl>,
) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), at_box(args, pt, bs), params_in(args, ps)]
        params_in(args, ps) && at_box(args, pt, bs) ==> eval_linear(args, pt, l) is Some && r1.val(
            args,
        ) <= r0.val(args) - k * eval_linear(args, pt, l)->Some_0
}

/// `sub_dim` for a coordinate whose bound reads only parameters.
fn sub_dim_flat(r: &mut Room, d: u64, q: i64, bs: &Vec<LinearData>, ps: &Vec<Ivl>) -> (ok: bool)
    requires
        room_in(*old(r), ps@.len() as int),
        q > i64::MIN,
    ensures
        room_in(*final(r), ps@.len() as int),
        ok ==> d < bs@.len() && forall|args: Args, pt: Point|
            #![trigger at_box(args, pt, linears_den(bs@)), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, linears_den(bs@)) ==> 0 <= pt[d as int]
                && final(r).val(args) <= old(r).val(args) - q * pt[d as int],
{
    proof {
        reveal(grown);
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(in_box);
        reveal(sum_strides);
        reveal(sum_terms);
    }
    if d >= bs.len() as u64 {
        return false;
    }
    let ghost ds = linears_den(bs@);
    let ghost b = bs@[d as int].den();
    if q <= 0 {
        proof {
            assert forall|args: Args, pt: Point|
                #![trigger at_box(args, pt, ds), params_in(args, ps@)]
                params_in(args, ps@) && at_box(args, pt, ds) implies 0 <= pt[d as int] && r.val(
                args,
            ) <= old(r).val(args) - q * pt[d as int] by {
                assert(eval_linear(args, pt, ds[d as int]) is Some);
                let x = pt[d as int];
                lemma_mul_inequality(q as int, 0, x);
            }
        }
        return true;
    }
    let ghost r0 = *r;
    if !add_linear(r, &bs[d as usize], -q, ps) {
        return false;
    }
    let ghost r1 = *r;
    let back = q;
    if !add_const(r, back) {
        return false;
    }
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger at_box(args, pt, ds), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, ds) implies 0 <= pt[d as int] && r.val(args)
            <= old(r).val(args) - q * pt[d as int] by {
            assert(ds[d as int] == b);
            assert(eval_linear(args, pt, ds[d as int]) is Some);
            let (x, n) = (pt[d as int], eval_linear(args, pt, b)->Some_0);
            assert(r1.val(args) == r0.val(args) + (-q) * n);
            lemma_mul_unary_negation(q as int, n);
            lemma_mul_inequality(x, n - 1, q as int);
            lemma_mul_is_commutative(q as int, x);
            lemma_mul_is_commutative(q as int, n - 1);
            lemma_mul_is_distributive_sub(q as int, n, 1);
        }
    }
    true
}

/// Subtract the most `q * coordinate d` can be over the box: `q * (bound - 1)` for `q >= 0`,
/// else 0. The bound may read coordinates whose own bounds read only parameters
/// (`j < start + t + 1`): each is bounded in turn.
fn sub_dim(r: &mut Room, d: u64, q: i64, bs: &Vec<LinearData>, ps: &Vec<Ivl>) -> (ok: bool)
    requires
        room_in(*old(r), ps@.len() as int),
        q > i64::MIN,
    ensures
        room_in(*final(r), ps@.len() as int),
        ok ==> d < bs@.len() && forall|args: Args, pt: Point|
            #![trigger at_box(args, pt, linears_den(bs@)), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, linears_den(bs@)) ==> 0 <= pt[d as int]
                && final(r).val(args) <= old(r).val(args) - q * pt[d as int],
    decreases 1int,
{
    proof {
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(in_box);
        reveal(sum_strides);
        reveal(sum_terms);
        reveal(var_val);
    }
    if d >= bs.len() as u64 {
        return false;
    }
    let b = &bs[d as usize];
    if q <= 0 || !reads_dim(b) {
        return sub_dim_flat(r, d, q, bs, ps);
    }
    let ghost (ds, bd, r0) = (linears_den(bs@), b.den(), *r);
    if !b.stride_terms.is_empty() || !sub_terms(r, b, bs, q, ps, true) {
        return false;
    }
    let ghost r1 = *r;
    let c = match q.checked_mul(b.constant) {
        Some(c) => c,
        None => return false,
    };
    let e = match q.checked_sub(c) {
        Some(e) => e,
        None => return false,
    };
    if !add_const(r, e) {
        return false;
    }
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger at_box(args, pt, ds), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, ds) implies 0 <= pt[d as int] && r.val(args)
            <= old(r).val(args) - q * pt[d as int] by {
            assert(ds[d as int] == bd);
            assert(eval_linear(args, pt, ds[d as int]) is Some);
            assert(sum_strides(args, pt, bd.stride_terms, 0) == Some(0int));
            assert(bd.stride_terms.len() == 0);
            let (x, t, k) = (
                pt[d as int],
                sum_terms(args, pt, bd.terms, bd.terms.len())->Some_0,
                b.constant as int,
            );
            assert(r1.val(args) <= r0.val(args) - q * t);
            assert(x < k + t);
            lemma_mul_inequality(x, k + t - 1, q as int);
            lemma_mul_is_commutative(q as int, x);
            lemma_mul_is_commutative(q as int, k + t - 1);
            lemma_mul_is_distributive_sub(q as int, k + t, 1);
            lemma_mul_is_distributive_add(q as int, k, t);
        }
    }
    true
}

/// `l` has a term in a coordinate or an item digit.
fn reads_dim(l: &LinearData) -> (r: bool) {
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        proof {
            reveal(params_in);
            reveal(room_in);
        }
        proof {
            reveal(in_box);
            reveal(sum_strides);
            reveal(sum_terms);
        }
        if let VarData::Param(_) = &l.terms[i].1 {
        } else {
            return true;
        }
        i += 1;
    }
    false
}

/// Subtract the most `k * coordinate d * param p` can be over the box, for a parameter that is
/// never negative: 0 for `k <= 0`, else `k * (largest bound - 1) * param p`.
fn sub_stride(r: &mut Room, d: u64, p: u64, k: i64, bs: &Vec<LinearData>, ps: &Vec<Ivl>) -> (ok:
    bool)
    requires
        room_in(*old(r), ps@.len() as int),
    ensures
        room_in(*final(r), ps@.len() as int),
        ok ==> d < bs@.len() && p < ps@.len() && forall|args: Args, pt: Point|
            #![trigger at_box(args, pt, linears_den(bs@)), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, linears_den(bs@)) ==> 0 <= pt[d as int]
                && final(r).val(args) <= old(r).val(args) - k * (pt[d as int] * args.ints[ParamId(
                p as nat,
            )]),
{
    proof {
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(in_box);
        reveal(sum_strides);
        reveal(sum_terms);
        reveal(var_val);
    }
    if d >= bs.len() as u64 || p >= ps.len() as u64 || ps[p as usize].0 < 0 {
        return false;
    }
    let ghost ds = linears_den(bs@);
    if k <= 0 {
        proof {
            assert forall|args: Args, pt: Point|
                #![trigger at_box(args, pt, ds), params_in(args, ps@)]
                params_in(args, ps@) && at_box(args, pt, ds) implies 0 <= pt[d as int] && r.val(
                args,
            ) <= old(r).val(args) - k * (pt[d as int] * args.ints[ParamId(p as nat)]) by {
                assert(eval_linear(args, pt, ds[d as int]) is Some);
                assert(within(args.ints[ParamId(p as nat)], ps@[p as int]));
                let (x, y) = (pt[d as int], args.ints[ParamId(p as nat)]);
                lemma_mul_nonnegative(x, y);
                lemma_mul_inequality(k as int, 0, x * y);
            }
        }
        return true;
    }
    let b = add_box_free(&bs[d as usize], ps);
    let top = match b {
        Some(s) => s.1,
        None => return false,
    };
    if top < 1 {
        // The box is empty: nothing to subtract.
        proof {
            assert forall|args: Args, pt: Point|
                #![trigger at_box(args, pt, ds), params_in(args, ps@)]
                params_in(args, ps@) && at_box(args, pt, ds) implies 0 <= pt[d as int] && r.val(
                args,
            ) <= old(r).val(args) - k * (pt[d as int] * args.ints[ParamId(p as nat)]) by {
                assert(eval_linear(args, pt, ds[d as int]) is Some);
                assert(ds[d as int] == bs@[d as int].den());
            }
        }
        return true;
    }
    let m = match k.checked_mul(top - 1) {
        Some(m) => m,
        None => return false,
    };
    if m == i64::MIN || !add_param(r, p, -m, ps.len()) {
        return false;
    }
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger at_box(args, pt, ds), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, ds) implies 0 <= pt[d as int] && r.val(args)
            <= old(r).val(args) - k * (pt[d as int] * args.ints[ParamId(p as nat)]) by {
            assert(eval_linear(args, pt, ds[d as int]) is Some);
            assert(ds[d as int] == bs@[d as int].den());
            assert(within(args.ints[ParamId(p as nat)], ps@[p as int]));
            let (x, y) = (pt[d as int], args.ints[ParamId(p as nat)]);
            let z = top - 1;
            lemma_mul_unary_negation(m as int, y);
            lemma_mul_is_associative(k as int, z, y);
            lemma_mul_inequality(x, z, y);
            lemma_mul_inequality(x * y, z * y, k as int);
            lemma_mul_is_commutative(k as int, x * y);
            lemma_mul_is_commutative(k as int, z * y);
        }
    }
    true
}

/// The range of a bound that reads only parameters.
fn add_box_free(l: &LinearData, ps: &Vec<Ivl>) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, l.den()), params_in(args, ps@)]
            params_in(args, ps@) ==> val_in(eval_linear(args, pt, l.den()), s),
{
    proof {
        reveal(grown);
        reveal(in_ranges);
        reveal(params_in);
        reveal(room_in);
    }
    let mut z = zero_room(ps.len());
    let ghost z0 = z;
    if !add_linear(&mut z, l, 1, ps) {
        return None;
    }
    let ds: Vec<Ivl> = Vec::new();
    match linear_range(l, ps, &ds) {
        Some(s) => {
            proof {
                assert forall|args: Args, pt: Point|
                    #![trigger eval_linear(args, pt, l.den()), params_in(args, ps@)]
                    params_in(args, ps@) implies val_in(eval_linear(args, pt, l.den()), s) by {
                    let e = Seq::<int>::empty();
                    assert(in_ranges(args, e, ps@, ds@));
                    assert(val_in(eval_linear(args, e, l.den()), s));
                    assert(z.val(args) == z0.val(args) + 1 * eval_linear(args, e, l.den())->Some_0);
                    assert(z.val(args) == z0.val(args) + 1 * eval_linear(
                        args,
                        pt,
                        l.den(),
                    )->Some_0);
                }
            }
            Some(s)
        },
        None => None,
    }
}

/// `r1` is at most `r0` less `k` times the first `n` strides of `l`, anywhere in the box.
spec fn below_strides(
    r0: Room,
    r1: Room,
    l: Linear,
    bs: Seq<Linear>,
    k: int,
    ps: Seq<Ivl>,
    n: nat,
) -> bool {
    forall|args: Args, pt: Point|
        #![trigger sum_strides(args, pt, l.stride_terms, n), at_box(args, pt, bs), params_in(args, ps)]
        params_in(args, ps) && at_box(args, pt, bs) ==> sum_strides(
            args,
            pt,
            l.stride_terms,
            n,
        ) is Some && r1.val(args) <= r0.val(args) - k * sum_strides(
            args,
            pt,
            l.stride_terms,
            n,
        )->Some_0
}

/// `r -= the most k * (the terms of l) can be over the box`. `flat`: every coordinate `l` reads has
/// a bound that reads only parameters, so nothing recurses further and the cost stays terms x
/// terms.
fn sub_terms(
    r: &mut Room,
    l: &LinearData,
    bs: &Vec<LinearData>,
    k: i64,
    ps: &Vec<Ivl>,
    flat: bool,
) -> (ok: bool)
    requires
        room_in(*old(r), ps@.len() as int),
    ensures
        room_in(*final(r), ps@.len() as int),
        ok ==> below_terms(
            *old(r),
            *final(r),
            l.den(),
            linears_den(bs@),
            k as int,
            ps@,
            l.den().terms.len(),
        ),
    decreases
            if flat {
                0int
            } else {
                2int
            },
{
    proof {
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(in_box);
        reveal(sum_terms);
        reveal(var_val);
    }
    let ghost (d, ds, r0) = (l.den(), linears_den(bs@), *r);
    proof {
        lemma_sums_start(d);
        assert(k * 0 == 0);
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            d == l.den(),
            ds == linears_den(bs@),
            d.terms.len() == l.terms@.len(),
            room_in(*r, ps@.len() as int),
            below_terms(r0, *r, d, ds, k as int, ps@, i as nat),
        decreases l.terms@.len() - i,
    {
        proof {
            reveal(params_in);
            reveal(room_in);
        }
        proof {
            reveal(in_box);
            reveal(sum_terms);
            reveal(var_val);
        }
        let q = match k.checked_mul(l.terms[i].0) {
            Some(q) => q,
            None => return false,
        };
        if q == i64::MIN {
            return false;
        }
        let ghost r1 = *r;
        let ok = match l.terms[i].1 {
            VarData::Param(p) => add_param(r, p.0, -q, ps.len()),
            VarData::Dim(x) => if flat {
                sub_dim_flat(r, x, q, bs, ps)
            } else {
                sub_dim(r, x, q, bs, ps)
            },
            VarData::ItemDiv(_) | VarData::ItemMod(_) => false,
        };
        if !ok {
            return false;
        }
        proof {
            let t = l.terms@[i as int];
            assert(d.terms[i as int] == (t.0 as int, t.1.den()));
            assert forall|args: Args, pt: Point|
                #![trigger sum_terms(args, pt, d.terms, (i + 1) as nat), at_box(args, pt, ds), params_in(args, ps@)]
                params_in(args, ps@) && at_box(args, pt, ds) implies sum_terms(
                args,
                pt,
                d.terms,
                (i + 1) as nat,
            ) is Some && r.val(args) <= r0.val(args) - k * sum_terms(
                args,
                pt,
                d.terms,
                (i + 1) as nat,
            )->Some_0 by {
                let s = sum_terms(args, pt, d.terms, i as nat)->Some_0;
                if let VarData::Param(ParamIx(p)) = t.1 {
                    assert(within(args.ints[ParamId(p as nat)], ps@[p as int]));
                }
                let x = var_val(args, pt, t.1.den())->Some_0;
                lemma_mul_unary_negation(q as int, x);
                assert(r.val(args) <= r1.val(args) - q * x);
                lemma_mul_is_distributive_add(k as int, s, t.0 * x);
                lemma_mul_is_associative(k as int, t.0 as int, x);
            }
        }
        i += 1;
    }
    true
}

/// `r -= the most k * (the strides of l) can be over the box`.
fn sub_strides(r: &mut Room, l: &LinearData, bs: &Vec<LinearData>, k: i64, ps: &Vec<Ivl>) -> (ok:
    bool)
    requires
        room_in(*old(r), ps@.len() as int),
    ensures
        room_in(*final(r), ps@.len() as int),
        ok ==> below_strides(
            *old(r),
            *final(r),
            l.den(),
            linears_den(bs@),
            k as int,
            ps@,
            l.den().stride_terms.len(),
        ),
{
    proof {
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(in_box);
        reveal(sum_strides);
        reveal(var_val);
    }
    let ghost (d, ds, r2) = (l.den(), linears_den(bs@), *r);
    proof {
        lemma_sums_start(d);
        assert(k * 0 == 0);
    }
    let mut j: usize = 0;
    while j < l.stride_terms.len()
        invariant
            j <= l.stride_terms@.len(),
            d == l.den(),
            ds == linears_den(bs@),
            d.stride_terms.len() == l.stride_terms@.len(),
            room_in(*r, ps@.len() as int),
            below_strides(r2, *r, d, ds, k as int, ps@, j as nat),
        decreases l.stride_terms@.len() - j,
    {
        proof {
            reveal(params_in);
            reveal(room_in);
        }
        proof {
            reveal(in_box);
            reveal(sum_strides);
            reveal(var_val);
        }
        let (x, p) = l.stride_terms[j];
        let ghost r1 = *r;
        if !sub_stride(r, x, p, k, bs, ps) {
            return false;
        }
        proof {
            assert(d.stride_terms[j as int] == (DimId(x as nat), ParamId(p as nat)));
            assert forall|args: Args, pt: Point|
                #![trigger sum_strides(args, pt, d.stride_terms, (j + 1) as nat), at_box(args, pt, ds), params_in(args, ps@)]
                params_in(args, ps@) && at_box(args, pt, ds) implies sum_strides(
                args,
                pt,
                d.stride_terms,
                (j + 1) as nat,
            ) is Some && r.val(args) <= r2.val(args) - k * sum_strides(
                args,
                pt,
                d.stride_terms,
                (j + 1) as nat,
            )->Some_0 by {
                let s = sum_strides(args, pt, d.stride_terms, j as nat)->Some_0;
                assert(within(args.ints[ParamId(p as nat)], ps@[p as int]));
                let z = pt[x as int] * args.ints[ParamId(p as nat)];
                lemma_mul_is_distributive_add(k as int, s, z);
            }
        }
        j += 1;
    }
    true
}

/// `r -= the most k * l can be over the box`.
pub fn sub_max(r: &mut Room, l: &LinearData, bs: &Vec<LinearData>, k: i64, ps: &Vec<Ivl>) -> (ok:
    bool)
    requires
        room_in(*old(r), ps@.len() as int),
    ensures
        room_in(*final(r), ps@.len() as int),
        ok ==> below(*old(r), *final(r), l.den(), linears_den(bs@), k as int, ps@),
{
    proof {
        reveal(below);
        reveal(params_in);
        reveal(room_in);
    }
    let ghost (d, ds, r0) = (l.den(), linears_den(bs@), *r);
    let c = match k.checked_mul(l.constant) {
        Some(c) => c,
        None => return false,
    };
    if !sub_terms(r, l, bs, k, ps, false) {
        return false;
    }
    let ghost r2 = *r;
    if !sub_strides(r, l, bs, k, ps) {
        return false;
    }
    let ghost r3 = *r;
    if c == i64::MIN || !add_const(r, -c) {
        return false;
    }
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), at_box(args, pt, ds), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, ds) implies eval_linear(args, pt, d) is Some
            && r.val(args) <= r0.val(args) - k * eval_linear(args, pt, d)->Some_0 by {
            let a = sum_terms(args, pt, d.terms, d.terms.len())->Some_0;
            let b = sum_strides(args, pt, d.stride_terms, d.stride_terms.len())->Some_0;
            lemma_mul_is_distributive_add(k as int, l.constant + a, b);
            lemma_mul_is_distributive_add(k as int, l.constant as int, a);
        }
    }
    true
}

/// At every argument in `ps` and any point, `l` evaluates and `k * l` is not negative.
#[verifier::opaque]
pub open spec fn signed(ps: Seq<Ivl>, l: Linear, k: int) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), params_in(args, ps)]
        params_in(args, ps) ==> eval_linear(args, pt, l) is Some && k * eval_linear(
            args,
            pt,
            l,
        )->Some_0 >= 0
}

/// `signed`, soundly: `l` must read only parameters.
pub fn check_scaled_not_negative(ps: &Vec<Ivl>, l: &LinearData, k: i64) -> (ok: bool)
    ensures
        ok ==> signed(ps@, l.den(), k as int),
{
    let mut r = zero_room(ps.len());
    let ghost r0 = r;
    if !add_linear(&mut r, l, k, ps) || !room_left(&r, ps) {
        return false;
    }
    proof {
        reveal(signed);
        reveal(grown);
        let d = l.den();
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), params_in(args, ps@)]
            params_in(args, ps@) implies eval_linear(args, pt, d) is Some && k * eval_linear(
            args,
            pt,
            d,
        )->Some_0 >= 0 by {
            assert(r.val(args) == r0.val(args) + k * eval_linear(args, pt, d)->Some_0);
        }
    }
    true
}

// ---------------------------------------------------------------- Zero
/// The form 0, over a plan of `n` parameters.
pub fn zero_room(n: usize) -> (r: Room)
    ensures
        room_in(r, n as int),
        forall|args: Args| #[trigger] r.val(args) == 0,
{
    proof {
        reveal(room_in);
    }
    Room { c: 0, t: Vec::new() }
}

} // verus!

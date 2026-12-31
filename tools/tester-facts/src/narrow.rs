//! Narrowing the guarded walk (`guarded::grow`). For a prefix `q` of a box point (its first `n`
//! coordinates) and the guards, `narrow` gives the interval `[lo, hi)` of the next coordinate `y`
//! outside which no box point under `q` has all its guards holding, so the walk tries only the `y`
//! inside it.
//!
//! The bound of one guard (`guard_bound`, stated by `guard_below`): when every word of guard `g`
//! reads only coordinates below `n`, then at every box point under `q` whose next coordinate is
//! `y`, `g` is at most `(its words' and fixed terms' value at q) + c_n * y + (the sum over later
//! coordinates d of max(0, c_d * (bs[d] - 1)))`, where `c_d` is the coefficient of coordinate `d`
//! (a stride term `pt[d] * args[p]` has coefficient `args[p]`). Where that is negative, no such
//! point meets `g` (`lemma_guard_out`). A guard whose words read coordinate `n` or later, or with a
//! term it cannot bound, narrows nothing. Arithmetic is checked: a value that leaves `i64` is a
//! refusal.
use coral_plan_analysis::args::*;
use crate::box_points::*;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use crate::guarded::defined::check_words_in;
use crate::guarded::*;
use crate::ints_refusal::IntsCause;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_scaled_least;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_is_ordered, lemma_div_multiples_vanish, lemma_div_nonincreasing,
    lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_pos_bound,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What a bound says
/// The box points a bound speaks of: those of bounds `bs` whose first `n` coordinates are `q`.
struct Under {
    bs: Seq<i64>,
    q: Point,
    n: int,
}

/// `q` has `n` coordinates and a next one is in the box.
spec fn fits(u: Under) -> bool {
    u.q.len() == u.n && 0 <= u.n < u.bs.len()
}

/// `pt` is a box point whose first `n` coordinates are `q`.
spec fn under(u: Under, pt: Point) -> bool {
    below(pt, u.bs, u.bs.len() as int) && prefix(pt, u.n) == u.q
}

/// The coordinates below `n`.
spec fn coords_below(n: int) -> ISet<int> {
    ISet::new(|d: int| 0 <= d < n)
}

/// Under `u`, the term `t.0 * t.1` (where its variable has a value) is at most `b.0 + b.1 * pt[n]`.
#[verifier::opaque]
spec fn term_below(args: Args, u: Under, t: (int, Var), b: (int, int)) -> bool {
    forall|pt: Point| #[trigger]
        under(u, pt) ==> (var_val(args, pt, t.1) matches Some(x) ==> t.0 * x <= b.0 + b.1 * pt[u.n])
}

/// Under `u`, the first `k` terms of `ts` (where they have a value) sum to at most
/// `b.0 + b.1 * pt[n]`.
#[verifier::opaque]
spec fn terms_below(args: Args, u: Under, ts: Seq<(int, Var)>, k: nat, b: (int, int)) -> bool {
    forall|pt: Point| #[trigger]
        under(u, pt) ==> (sum_terms(args, pt, ts, k) matches Some(s) ==> s <= b.0 + b.1 * pt[u.n])
}

/// Under `u`, the first `k` stride terms of `ss` sum to at most `b.0 + b.1 * pt[n]`.
#[verifier::opaque]
spec fn strides_below(
    args: Args,
    u: Under,
    ss: Seq<(DimId, ParamId)>,
    k: nat,
    b: (int, int),
) -> bool {
    forall|pt: Point| #[trigger]
        under(u, pt) ==> (sum_strides(args, pt, ss, k) matches Some(s) ==> s <= b.0 + b.1 * pt[u.n])
}

/// **The bound of a guard**: under `u`, guard `g` (where it has a value) is at most
/// `b.0 + b.1 * pt[n]`.
#[verifier::opaque]
spec fn guard_below(m: Mem, args: Args, u: Under, g: Affine, b: (int, int)) -> bool {
    forall|pt: Point| #[trigger]
        under(u, pt) ==> (eval_affine(m, args, pt, g) matches Some(v) ==> v <= b.0 + b.1 * pt[u.n])
}

/// The bound `f + e * y` is negative.
spec fn out_at(f: int, e: int, y: int) -> bool {
    f + e * y < 0
}

// ---------------------------------------------------------------- The lemma
/// **A guard whose bound is negative at `y` leaves no point there**: when guard `gs[j]` is at most
/// `b.0 + b.1 * pt[n]` under `u` and `b.0 + b.1 * y < 0`, no box point under `u` with next
/// coordinate `y` has all its guards holding.
proof fn lemma_guard_out(
    m: Mem,
    args: Args,
    u: Under,
    gs: Seq<Affine>,
    j: int,
    b: (int, int),
    y: int,
)
    requires
        0 <= j < gs.len(),
        fits(u),
        guard_below(m, args, u, gs[j], b),
        out_at(b.0, b.1, y),
    ensures
        no_point_under(m, args, u.bs, gs, u.q.push(y), u.n + 1),
{
    reveal(guard_below);
    let bs = u.bs;
    let q = u.q;
    let n = u.n;
    assert forall|pt: Point| #[trigger]
        below(pt, bs, bs.len() as int) && prefix(pt, n + 1) == q.push(y) implies !guards_hold(
        m,
        args,
        pt,
        gs,
    ) by {
        assert forall|i: int| 0 <= i < n implies prefix(pt, n)[i] == q[i] by {
            assert(prefix(pt, n + 1)[i] == q.push(y)[i]);
        }
        assert(prefix(pt, n) =~= q);
        assert(prefix(pt, n + 1)[n] == q.push(y)[n]);
        assert(under(u, pt));
        if guards_hold(m, args, pt, gs) {
            assert(eval_affine(m, args, pt, gs[j]) matches Some(v) && v >= 0);
        }
    }
}

/// A box point under `u` agrees with `q` on every coordinate of `c` (all below `n`).
proof fn lemma_under_agree(u: Under, pt: Point, c: ISet<int>)
    requires
        fits(u),
        under(u, pt),
        forall|d: int| #[trigger] c.contains(d) ==> 0 <= d < u.n,
    ensures
        agree(u.q, pt, c),
{
    assert forall|d: int| #[trigger] c.contains(d) implies 0 <= d < u.q.len() && d < pt.len()
        && u.q[d] == pt[d] by {
        assert(prefix(pt, u.n)[d] == pt[d]);
    }
}

// ---------------------------------------------------------------- Bounds of terms
/// No term sums to 0.
proof fn lemma_terms_none(args: Args, u: Under, ts: Seq<(int, Var)>)
    ensures
        terms_below(args, u, ts, 0, (0, 0)),
{
    reveal(terms_below);
    reveal(sum_terms);
}

/// One more term: the bounds add.
proof fn lemma_terms_step(
    args: Args,
    u: Under,
    ts: Seq<(int, Var)>,
    k: nat,
    b: (int, int),
    b1: (int, int),
)
    requires
        k < ts.len(),
        terms_below(args, u, ts, k, b),
        term_below(args, u, ts[k as int], b1),
    ensures
        terms_below(args, u, ts, k + 1, (b.0 + b1.0, b.1 + b1.1)),
{
    reveal(terms_below);
    reveal(term_below);
    assert forall|pt: Point| #[trigger] under(u, pt) implies (sum_terms(
        args,
        pt,
        ts,
        k + 1,
    ) matches Some(s) ==> s <= (b.0 + b1.0) + (b.1 + b1.1) * pt[u.n]) by {
        reveal(sum_terms);
        lemma_mul_is_distributive_add_other_way(pt[u.n], b.1, b1.1);
    }
}

/// No stride term sums to 0.
proof fn lemma_strides_none(args: Args, u: Under, ss: Seq<(DimId, ParamId)>)
    ensures
        strides_below(args, u, ss, 0, (0, 0)),
{
    reveal(strides_below);
    reveal(sum_strides);
}

/// One more stride term `pt[d] * args[p]` (`args[p]` is `a`), bounded as the term `a * pt[d]`: the
/// bounds add.
proof fn lemma_strides_step(
    args: Args,
    u: Under,
    ss: Seq<(DimId, ParamId)>,
    k: nat,
    b: (int, int),
    a: int,
    b1: (int, int),
)
    requires
        k < ss.len(),
        strides_below(args, u, ss, k, b),
        args.ints.contains_key(ss[k as int].1),
        args.ints[ss[k as int].1] == a,
        term_below(args, u, (a, Var::Dim(ss[k as int].0)), b1),
    ensures
        strides_below(args, u, ss, k + 1, (b.0 + b1.0, b.1 + b1.1)),
{
    reveal(strides_below);
    reveal(term_below);
    assert forall|pt: Point| #[trigger] under(u, pt) implies (sum_strides(
        args,
        pt,
        ss,
        k + 1,
    ) matches Some(s) ==> s <= (b.0 + b1.0) + (b.1 + b1.1) * pt[u.n]) by {
        reveal(sum_strides);
        reveal(var_val);
        if var_val(args, pt, Var::Dim(ss[k as int].0)) is Some {
            lemma_mul_is_commutative(pt[ss[k as int].0.0 as int], a);
        }
        lemma_mul_is_distributive_add_other_way(pt[u.n], b.1, b1.1);
    }
}

/// The bound of one term `c * v`: `Ok(None)` when it has none here (a coordinate past the box, a
/// parameter not given, or an item term before coordinate 0 is fixed); `Err` when a value leaves
/// `i64`.
fn term_bound(args: &RealArgs, q: &[i64], bs: &[i64], n: usize, c: i64, v: &VarData) -> (r: Result<
    Option<(i64, i64)>,
    IntsCause,
>)
    requires
        n < bs@.len(),
        q@.len() == n,
    ensures
        r matches Ok(Some((f, e))) ==> term_below(
            args.den(),
            Under { bs: bs@, q: pt_den(q@), n: n as int },
            (c as int, v.den()),
            (f as int, e as int),
        ),
{
    let ghost aa = args.den();
    let ghost u = Under { bs: bs@, q: pt_den(q@), n: n as int };
    let later = match v {
        VarData::Dim(d) => *d >= n as u64,
        VarData::ItemDiv(_) | VarData::ItemMod(_) => n == 0,
        VarData::Param(_) => false,
    };
    if later {
        let d = match v {
            VarData::Dim(d) => *d,
            _ => return Ok(None),
        };
        if d == n as u64 {
            proof {
                reveal(term_below);
                assert forall|pt: Point| #[trigger] under(u, pt) implies (var_val(
                    aa,
                    pt,
                    v.den(),
                ) matches Some(x) ==> c * x <= 0 + c * pt[u.n]) by {
                    reveal(var_val);
                }
            }
            return Ok(Some((0, c)));
        }
        if d >= bs.len() as u64 {
            return Ok(None);
        }
        let top = match bs[d as usize].checked_sub(1) {
            Some(t) => t,
            None => return Err(IntsCause::GuardUndefined),
        };
        let most = match c.checked_mul(top) {
            Some(p) => if p > 0 {
                p
            } else {
                0
            },
            None => return Err(IntsCause::GuardUndefined),
        };
        proof {
            reveal(term_below);
            assert forall|pt: Point| #[trigger] under(u, pt) implies (var_val(
                aa,
                pt,
                v.den(),
            ) matches Some(x) ==> c * x <= most + 0 * pt[u.n]) by {
                reveal(var_val);
                let x = pt[d as int];
                assert(0 <= x < bs@[d as int]);
                // `-c * x` is least at an end of `[0, top]`.
                lemma_scaled_least(-(c as int), x, 0, top as int);
                lemma_mul_unary_negation(c as int, x);
                lemma_mul_unary_negation(c as int, top as int);
                lemma_mul_basics(-(c as int));
            }
        }
        return Ok(Some((most, 0)));
    }
    // The term reads only coordinates below `n`: its value at `q` is its value at every point under
    // `q`.

    let x = match var_at(Ghost(aa), args.ints.as_slice(), q, v) {
        Some(x) => x,
        None => return Ok(None),
    };
    let f = match c.checked_mul(x) {
        Some(p) => p,
        None => return Err(IntsCause::GuardUndefined),
    };
    proof {
        reveal(term_below);
        assert(var_in(v.den(), coords_below(n as int)));
        assert forall|pt: Point| #[trigger] under(u, pt) implies (var_val(
            aa,
            pt,
            v.den(),
        ) matches Some(y) ==> c * y <= f + 0 * pt[u.n]) by {
            lemma_under_agree(u, pt, coords_below(n as int));
            lemma_agree_var(aa, u.q, pt, coords_below(n as int), v.den());
        }
    }
    Ok(Some((f, 0)))
}

/// The terms of a linear term's data, as its `den` gives them.
spec fn terms_of(ts: Seq<(i64, VarData)>) -> Seq<(int, Var)> {
    ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den()))
}

/// The stride terms of a linear term's data, as its `den` gives them.
spec fn strides_of(ss: Seq<(u64, u64)>) -> Seq<(DimId, ParamId)> {
    ss.map_values(|t: (u64, u64)| (DimId(t.0 as nat), ParamId(t.1 as nat)))
}

/// `x + y`, an overflow refused.
fn add(x: i64, y: i64) -> (r: Result<i64, IntsCause>)
    ensures
        r matches Ok(z) ==> z == x + y,
{
    match x.checked_add(y) {
        Some(z) => Ok(z),
        None => Err(IntsCause::GuardUndefined),
    }
}

/// The bound of a list of terms: the bounds of each, added.
fn terms_bound(args: &RealArgs, q: &[i64], bs: &[i64], n: usize, ts: &[(i64, VarData)]) -> (r:
    Result<Option<(i64, i64)>, IntsCause>)
    requires
        n < bs@.len(),
        q@.len() == n,
    ensures
        r matches Ok(Some((f, e))) ==> terms_below(
            args.den(),
            Under { bs: bs@, q: pt_den(q@), n: n as int },
            terms_of(ts@),
            ts@.len(),
            (f as int, e as int),
        ),
{
    let ghost (aa, td) = (args.den(), terms_of(ts@));
    let ghost u = Under { bs: bs@, q: pt_den(q@), n: n as int };
    let mut f: i64 = 0;
    let mut e: i64 = 0;
    proof {
        lemma_terms_none(aa, u, td);
    }
    let mut k: usize = 0;
    while k < ts.len()
        invariant
            k <= ts@.len(),
            n < bs@.len(),
            q@.len() == n,
            aa == args.den(),
            u == (Under { bs: bs@, q: pt_den(q@), n: n as int }),
            td == terms_of(ts@),
            terms_below(aa, u, td, k as nat, (f as int, e as int)),
        decreases ts@.len() - k,
    {
        let (f1, e1) = match term_bound(args, q, bs, n, ts[k].0, &ts[k].1)? {
            Some(b) => b,
            None => return Ok(None),
        };
        let f2 = add(f, f1)?;
        let e2 = add(e, e1)?;
        proof {
            assert(td[k as int] == (ts@[k as int].0 as int, ts@[k as int].1.den()));
            lemma_terms_step(aa, u, td, k as nat, (f as int, e as int), (f1 as int, e1 as int));
        }
        f = f2;
        e = e2;
        k += 1;
    }
    Ok(Some((f, e)))
}

/// The bound of a list of stride terms: each `pt[d] * args[p]` bounded as the term
/// `args[p] * pt[d]`, added.
fn strides_bound(args: &RealArgs, q: &[i64], bs: &[i64], n: usize, ss: &[(u64, u64)]) -> (r: Result<
    Option<(i64, i64)>,
    IntsCause,
>)
    requires
        n < bs@.len(),
        q@.len() == n,
    ensures
        r matches Ok(Some((f, e))) ==> strides_below(
            args.den(),
            Under { bs: bs@, q: pt_den(q@), n: n as int },
            strides_of(ss@),
            ss@.len(),
            (f as int, e as int),
        ),
{
    let ghost (aa, sd) = (args.den(), strides_of(ss@));
    let ghost u = Under { bs: bs@, q: pt_den(q@), n: n as int };
    let mut f: i64 = 0;
    let mut e: i64 = 0;
    proof {
        lemma_strides_none(aa, u, sd);
    }
    let mut k: usize = 0;
    while k < ss.len()
        invariant
            k <= ss@.len(),
            n < bs@.len(),
            q@.len() == n,
            aa == args.den(),
            u == (Under { bs: bs@, q: pt_den(q@), n: n as int }),
            sd == strides_of(ss@),
            strides_below(aa, u, sd, k as nat, (f as int, e as int)),
        decreases ss@.len() - k,
    {
        let (d, p) = ss[k];
        if p >= args.ints.len() as u64 {
            return Ok(None);
        }
        let a = args.ints[p as usize];
        let (f1, e1) = match term_bound(args, q, bs, n, a, &VarData::Dim(d))? {
            Some(b) => b,
            None => return Ok(None),
        };
        let f2 = add(f, f1)?;
        let e2 = add(e, e1)?;
        proof {
            assert(sd[k as int] == (DimId(d as nat), ParamId(p as nat)));
            assert(aa.ints.contains_key(ParamId(p as nat)));
            lemma_strides_step(
                aa,
                u,
                sd,
                k as nat,
                (f as int, e as int),
                a as int,
                (f1 as int, e1 as int),
            );
        }
        f = f2;
        e = e2;
        k += 1;
    }
    Ok(Some((f, e)))
}

/// A guard's bound from its parts: the constant, the terms' and stride terms' bounds, and its
/// words' value `w` (one value at every point under `u`).
proof fn lemma_guard_sum(
    m: Mem,
    args: Args,
    u: Under,
    g: Affine,
    w: int,
    t: (int, int),
    s: (int, int),
)
    requires
        terms_below(args, u, g.linear.terms, g.linear.terms.len(), t),
        strides_below(args, u, g.linear.stride_terms, g.linear.stride_terms.len(), s),
        forall|pt: Point| #[trigger]
            under(u, pt) ==> sum_words(m, args, pt, g.words, g.words.len()) == Some(w),
    ensures
        guard_below(m, args, u, g, (g.linear.constant + t.0 + s.0 + w, t.1 + s.1)),
{
    reveal(guard_below);
    reveal(terms_below);
    reveal(strides_below);
    assert forall|pt: Point| #[trigger] under(u, pt) implies (eval_affine(
        m,
        args,
        pt,
        g,
    ) matches Some(v) ==> v <= (g.linear.constant + t.0 + s.0 + w) + (t.1 + s.1) * pt[u.n]) by {
        lemma_mul_is_distributive_add_other_way(pt[u.n], t.1, s.1);
    }
}

/// **The bound of a guard** (`guard_below`): `Ok(None)` when its words read coordinate `n` or
/// later, or a term has no bound; `Err` when a word has no value at `q` or a value leaves `i64`.
fn guard_bound(
    m: &ByteMemory,
    args: &RealArgs,
    q: &[i64],
    bs: &[i64],
    n: usize,
    g: &AffineData,
) -> (r: Result<Option<(i64, i64)>, IntsCause>)
    requires
        n < bs@.len(),
        q@.len() == n,
    ensures
        r matches Ok(Some((f, e))) ==> guard_below(
            m.mem(),
            args.den(),
            Under { bs: bs@, q: pt_den(q@), n: n as int },
            g.den(),
            (f as int, e as int),
        ),
{
    let ghost (mm, aa, gd) = (m.mem(), args.den(), g.den());
    let ghost u = Under { bs: bs@, q: pt_den(q@), n: n as int };
    let mut mk: Vec<bool> = Vec::new();
    while mk.len() < n
        invariant
            mk@.len() <= n,
            forall|i: int| 0 <= i < mk@.len() ==> mk@[i],
        decreases n - mk@.len(),
    {
        mk.push(true);
    }
    if !check_words_in(g, mk.as_slice()) {
        return Ok(None);
    }
    let w = match words_at(m, args, q, g.words.as_slice()) {
        Some(w) => w,
        None => return Err(IntsCause::GuardUndefined),
    };
    let (ft, et) = match terms_bound(args, q, bs, n, g.linear.terms.as_slice())? {
        Some(b) => b,
        None => return Ok(None),
    };
    let (fs, es) = match strides_bound(args, q, bs, n, g.linear.stride_terms.as_slice())? {
        Some(b) => b,
        None => return Ok(None),
    };
    let f = add(add(add(g.linear.constant, ft)?, fs)?, w)?;
    let e = add(et, es)?;
    proof {
        assert(gd.linear.terms =~= terms_of(g.linear.terms@));
        assert(gd.linear.stride_terms =~= strides_of(g.linear.stride_terms@));
        assert(gd.words =~= words_den(g.words@));
        assert(mk@.len() == n);
        assert forall|pt: Point| #[trigger] under(u, pt) implies sum_words(
            mm,
            aa,
            pt,
            gd.words,
            gd.words.len(),
        ) == Some(w as int) by {
            lemma_under_agree(u, pt, mask_set(mk@));
            lemma_agree_words(mm, aa, u.q, pt, mask_set(mk@), gd.words, gd.words.len());
        }
        lemma_guard_sum(mm, aa, u, gd, w as int, (ft as int, et as int), (fs as int, es as int));
    }
    Ok(Some((f, e)))
}

// ---------------------------------------------------------------- The interval
/// `[lo, hi)` narrowed by one guard's bound `f + e * y`: every `y >= 0` it drops from `[lo, hi)`
/// has a negative bound.
fn cut(f: i64, e: i64, lo: i64, hi: i64) -> (r: Result<(i64, i64), IntsCause>)
    requires
        0 <= lo,
    ensures
        r matches Ok((l2, h2)) ==> lo <= l2 && h2 <= hi && forall|y: int|
            0 <= y && lo <= y < hi && !(l2 <= y < h2) ==> #[trigger] out_at(f as int, e as int, y),
{
    if e <= 0 && f < 0 {
        // Negative at every `y >= 0`.
        proof {
            assert forall|y: int|
                0 <= y && lo <= y < hi && !(lo <= y < (if hi < 0 {
                    hi
                } else {
                    0
                })) implies #[trigger] out_at(f as int, e as int, y) by {
                lemma_mul_nonnegative(-(e as int), y);
                lemma_mul_unary_negation(e as int, y);
            }
        }
        return Ok(
            (
                lo,
                if hi < 0 {
                    hi
                } else {
                    0
                },
            ),
        );
    }
    if e == 0 || (e > 0 && f >= 0) {
        return Ok((lo, hi));
    }
    if e > 0 {
        // `f < 0`: below the ceiling of `-f / e`, `e * y < -f`.
        if f == i64::MIN {
            return Err(IntsCause::GuardUndefined);
        }
        let d = -f;
        let qu = d as u64 / e as u64;
        let ru = d as u64 % e as u64;
        proof {
            lemma_div_nonincreasing(d as int, e as int);
            lemma_div_pos_is_pos(d as int, e as int);
            assert(qu as int == d as int / e as int);
            assert(ru as int == d as int % e as int);
        }
        let t = if ru == 0 {
            qu as i64
        } else {
            add(qu as i64, 1)?
        };
        let l2 = if t > lo {
            t
        } else {
            lo
        };
        proof {
            assert forall|y: int|
                0 <= y && lo <= y < hi && !(l2 <= y < hi) implies #[trigger] out_at(
                f as int,
                e as int,
                y,
            ) by {
                let (di, ei) = (d as int, e as int);
                if ei * y >= di {
                    lemma_div_is_ordered(di, ei * y, ei);
                    lemma_div_multiples_vanish(y, ei);
                    lemma_fundamental_div_mod(di, ei);
                    lemma_mod_pos_bound(di, ei);
                    assert(y == di / ei);
                }
            }
        }
        Ok((l2, hi))
    } else {
        // `e < 0`, `f >= 0`: from `f / -e + 1` on, `-e * y > f`.
        if e == i64::MIN {
            return Err(IntsCause::GuardUndefined);
        }
        let ep = -e;
        let qu = f as u64 / ep as u64;
        proof {
            lemma_div_nonincreasing(f as int, ep as int);
            lemma_div_pos_is_pos(f as int, ep as int);
            assert(qu as int == f as int / ep as int);
        }
        let t = add(qu as i64, 1)?;
        let h2 = if t < hi {
            t
        } else {
            hi
        };
        proof {
            assert forall|y: int|
                0 <= y && lo <= y < hi && !(lo <= y < h2) implies #[trigger] out_at(
                f as int,
                e as int,
                y,
            ) by {
                let (fi, pi) = (f as int, ep as int);
                if pi * y <= fi {
                    lemma_div_is_ordered(pi * y, fi, pi);
                    lemma_div_multiples_vanish(y, pi);
                }
                lemma_mul_unary_negation(pi, y);
            }
        }
        Ok((lo, h2))
    }
}

/// **The interval of the next coordinate still possible after prefix `q`**: outside `[lo, hi)`, no
/// box point under `q` has all its guards holding. Each guard narrows it by its bound
/// (`guard_bound`, `lemma_guard_out`).
pub(crate) fn narrow(
    m: &ByteMemory,
    args: &RealArgs,
    q: &[i64],
    bs: &[i64],
    gs: &[AffineData],
    n: usize,
) -> (r: Result<(i64, i64), IntsCause>)
    requires
        n < bs@.len(),
        q@.len() == n,
    ensures
        r matches Ok((lo, hi)) ==> 0 <= lo && hi <= bs@[n as int] && forall|y: int|
            0 <= y < bs@[n as int] && !(lo <= y < hi) ==> #[trigger] no_point_under(
                m.mem(),
                args.den(),
                bs@,
                affines_den(gs@),
                pt_den(q@).push(y),
                n + 1,
            ),
{
    let ghost (mm, aa, gd) = (m.mem(), args.den(), affines_den(gs@));
    let ghost u = Under { bs: bs@, q: pt_den(q@), n: n as int };
    let b = bs[n];
    let mut lo: i64 = 0;
    let mut hi: i64 = b;
    let mut j: usize = 0;
    while j < gs.len()
        invariant
            j <= gs@.len(),
            n < bs@.len(),
            q@.len() == n,
            b == bs@[n as int],
            mm == m.mem(),
            aa == args.den(),
            gd == affines_den(gs@),
            u == (Under { bs: bs@, q: pt_den(q@), n: n as int }),
            0 <= lo,
            hi <= b,
            forall|y: int|
                0 <= y < b && !(lo <= y < hi) ==> #[trigger] no_point_under(
                    mm,
                    aa,
                    bs@,
                    gd,
                    u.q.push(y),
                    n + 1,
                ),
        decreases gs@.len() - j,
    {
        if let Some((f, e)) = guard_bound(m, args, q, bs, n, &gs[j])? {
            let (l2, h2) = cut(f, e, lo, hi)?;
            proof {
                assert(gd[j as int] == gs@[j as int].den());
                assert forall|y: int|
                    0 <= y < b && !(l2 <= y < h2) implies #[trigger] no_point_under(
                    mm,
                    aa,
                    bs@,
                    gd,
                    u.q.push(y),
                    n + 1,
                ) by {
                    if lo <= y < hi {
                        assert(out_at(f as int, e as int, y));
                        lemma_guard_out(mm, aa, u, gd, j as int, (f as int, e as int), y);
                    }
                }
            }
            lo = l2;
            hi = h2;
        }
        j += 1;
    }
    proof {
        assert(u.q == pt_den(q@));
        assert forall|y: int| 0 <= y < b && !(lo <= y < hi) implies #[trigger] no_point_under(
            m.mem(),
            args.den(),
            bs@,
            affines_den(gs@),
            pt_den(q@).push(y),
            n + 1,
        ) by {
            assert(no_point_under(mm, aa, bs@, gd, u.q.push(y), n + 1));
        }
    }
    Ok((lo, hi))
}

/// `narrow` for tools and tests, at the depth `q.len()`: `Err(IntsCause::Rank)` when `q` is not
/// shorter than `bs`.
pub fn next_interval(
    m: &ByteMemory,
    args: &RealArgs,
    q: &[i64],
    bs: &[i64],
    gs: &[AffineData],
) -> (r: Result<(i64, i64), IntsCause>) {
    if q.len() >= bs.len() {
        return Err(IntsCause::Rank);
    }
    narrow(m, args, q, bs, gs, q.len())
}

} // verus!

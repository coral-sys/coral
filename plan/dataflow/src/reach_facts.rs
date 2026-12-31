//! The facts a reindex certificate may use about the slice it covers, and their sums
//! (`reach_reindex`).
//!
//! Fact `i` is a value that is never negative at a point of the slice, for arguments that fit the
//! frame (`avail`). For a slice of rank `r` with `g` guards:
//!
//! - `2k`: coordinate `k` is at least 0; `2k + 1`: it is below its bound;
//! - `2r + i`: guard `i`;
//! - `2r + g + 2p`: parameter `p` is at least the low end of its range in the frame; the next one:
//!   at most the high end.
//!
//! A hint lists facts with multipliers of at least 0. `sub_hint` takes their sum off a form, and
//! refuses a negative multiplier or a fact that does not exist.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::manual_is_multiple_of,
    reason = "Verus specifies %, which the proofs read"
)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_plan_ir::data::*;
use coral_plan_analysis::ranges::*;
use crate::reach_lin::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Fact `i` of the slice view at `pt` (see `ReindexData`), as a value that the slice's box, its
/// guards and the parameters' ranges `ps` make nonnegative.
#[verifier::opaque]
pub open spec fn avail(args: Args, pt: Point, va: View, ps: Seq<Ivl>, i: int) -> int {
    let ra = va.rank as int;
    let ng = va.guards.len() as int;
    if i < 2 * ra {
        let k = i / 2;
        if i % 2 == 0 {
            var_value(args, pt, Var::Dim(DimId(k as nat)))
        } else {
            lv(args, pt, va.bounds[k]) - 1 - var_value(args, pt, Var::Dim(DimId(k as nat)))
        }
    } else if i < 2 * ra + ng {
        lv(args, pt, va.guards[i - 2 * ra].linear)
    } else {
        let p = (i - 2 * ra - ng) / 2;
        let x = var_value(args, pt, Var::Param(ParamId(p as nat)));
        if (i - 2 * ra - ng) % 2 == 0 {
            x - ps[p].0
        } else {
            ps[p].1 - x
        }
    }
}

/// How many facts the slice has.
// verus-lint: allow(no-new-open-spec): a count, named
pub open spec fn facts_count(va: View, ps: Seq<Ivl>) -> nat {
    2 * va.rank + va.guards.len() + 2 * ps.len()
}

/// `sum lam * avail` over the first `n` pairs of a hint.
// verus-lint: allow(no-new-open-spec): a recursive sum its own lemmas unfold step by step
pub open spec fn hint_sum(
    args: Args,
    pt: Point,
    va: View,
    ps: Seq<Ivl>,
    h: Seq<(i64, u64)>,
    n: nat,
) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        hint_sum(args, pt, va, ps, h, (n - 1) as nat) + h[n - 1].0 * avail(
            args,
            pt,
            va,
            ps,
            h[n - 1].1 as int,
        )
    }
}

/// Every pair of the hint has a nonnegative multiplier and names a fact of the slice view.
#[verifier::opaque]
pub open spec fn hint_wf(h: Seq<(i64, u64)>, va: View, ps: Seq<Ivl>) -> bool {
    forall|j: int|
        0 <= j < h.len() ==> (#[trigger] h[j]).0 >= 0 && (h[j].1 as int) < facts_count(va, ps)
}

/// The slice's facts hold at `pt`.
#[verifier::opaque]
pub open spec fn avail_hold(args: Args, pt: Point, va: View, ps: Seq<Ivl>) -> bool {
    forall|i: int| 0 <= i < facts_count(va, ps) ==> #[trigger] avail(args, pt, va, ps, i) >= 0
}

/// A hint's sum is never negative where the facts hold.
pub proof fn lemma_hint_sum_nonneg(
    args: Args,
    pt: Point,
    va: View,
    ps: Seq<Ivl>,
    h: Seq<(i64, u64)>,
    n: nat,
)
    requires
        n <= h.len(),
        hint_wf(h, va, ps),
        avail_hold(args, pt, va, ps),
    ensures
        hint_sum(args, pt, va, ps, h, n) >= 0,
    decreases n,
{  /* reveals */
    reveal(avail);
    reveal(avail_hold);
    reveal(hint_wf);
    if n > 0 {
        lemma_hint_sum_nonneg(args, pt, va, ps, h, (n - 1) as nat);
        let x = avail(args, pt, va, ps, h[n - 1].1 as int);
        assert(x >= 0);
        let l = h[n - 1].0 as int;
        vstd::arithmetic::mul::lemma_mul_nonnegative(l, x);
    }
}

/// `sub_one`, for a fact about a parameter's range.
fn sub_param(f: &mut Form, va: &ViewData, ps: &Vec<Ivl>, lam: i64, i: u64) -> (ok: bool)
    requires
        lam >= 0,
        va.bounds@.len() == va.rank,
        va.rank <= 0x1000_0000,
        va.guards@.len() <= 0x1000_0000,
        ps@.len() <= 0x1000_0000,
        2 * va.rank + va.guards@.len() <= i < facts_count(va.den(), ps@),
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(f).val(args, pt) == old(f).val(args, pt) - lam * avail(
                args,
                pt,
                va.den(),
                ps@,
                i as int,
            ),
{
    proof {
        reveal(ViewData::den);
    }
    let at = i - 2 * va.rank - va.guards.len() as u64;
    let p = at / 2;
    let (lo, hi) = ps[p as usize];
    let up = at % 2 == 1;
    let (k, end) = if up {
        (lam, hi)
    } else {
        (0i64 - lam, lo)
    };
    // lam * (x - lo) or lam * (hi - x), taken off `f`: k * x and -k * end.
    let c = match k.checked_mul(end) {
        Some(c) => c,
        None => return false,
    };
    if c == i64::MIN {
        return false;
    }
    let ghost f1 = *f;
    if !form_var(f, (1u64, p), k) {
        return false;
    }
    let ghost f2 = *f;
    if !form_const(f, 0i64 - c) {
        return false;
    }
    proof {
        let vd = va.den();
        assert(key_var((1u64, p)) == Var::Param(ParamId(p as nat)));
        assert forall|args: Args, pt: Point| #[trigger]
            f.val(args, pt) == f1.val(args, pt) - lam * avail(args, pt, vd, ps@, i as int) by {
            let x = var_value(args, pt, Var::Param(ParamId(p as nat)));
            assert(f2.val(args, pt) == f1.val(args, pt) + k * x);
            assert(avail(args, pt, vd, ps@, i as int) == if up {
                hi - x
            } else {
                x - lo
            }) by {
                reveal(avail);
            }
            if up {
                vstd::arithmetic::mul::lemma_mul_is_distributive_sub(lam as int, hi as int, x);
            } else {
                vstd::arithmetic::mul::lemma_mul_is_distributive_sub(lam as int, x, lo as int);
                vstd::arithmetic::mul::lemma_mul_unary_negation(lam as int, x);
                vstd::arithmetic::mul::lemma_mul_unary_negation(lam as int, lo as int);
            }
        }
    }
    true
}

/// `sub_one`, for `pt[k] < bound k`.
fn sub_upper(f: &mut Form, va: &ViewData, ps: &Vec<Ivl>, lam: i64, i: u64) -> (ok: bool)
    requires
        lam >= 0,
        va.bounds@.len() == va.rank,
        va.rank <= 0x1000_0000,
        i < 2 * va.rank,
        i % 2 == 1,
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(f).val(args, pt) == old(f).val(args, pt) - lam * avail(
                args,
                pt,
                va.den(),
                ps@,
                i as int,
            ),
{
    proof {
        reveal(ViewData::den);
        reveal(avail);
    }
    let k = i / 2;
    let nl = 0i64 - lam;
    let ghost vd = va.den();
    let ghost f1 = *f;
    if !add_scaled_linear(f, &va.bounds[k as usize], nl) {
        return false;
    }
    let ghost fa = *f;
    if !form_const(f, lam) {
        return false;
    }
    let ghost fb = *f;
    if !form_var(f, (0u64, k), lam) {
        return false;
    }
    proof {
        assert(key_var((0u64, k)) == Var::Dim(DimId(((i as int) / 2) as nat)));
        assert(vd.bounds[k as int] == va.bounds@[k as int].den());
        assert forall|args: Args, pt: Point| #[trigger]
            f.val(args, pt) == f1.val(args, pt) - lam * avail(args, pt, vd, ps@, i as int) by {
            let y = var_value(args, pt, Var::Dim(DimId(((i as int) / 2) as nat)));
            let bb = lv(args, pt, vd.bounds[k as int]);
            assert(avail(args, pt, vd, ps@, i as int) == bb - 1 - y);
            assert(fa.val(args, pt) == f1.val(args, pt) + nl * bb);
            assert(fb.val(args, pt) == fa.val(args, pt) + lam);
            vstd::arithmetic::mul::lemma_mul_unary_negation(lam as int, bb);
            vstd::arithmetic::mul::lemma_mul_is_distributive_sub(lam as int, bb - 1, y);
            vstd::arithmetic::mul::lemma_mul_is_distributive_sub(lam as int, bb, 1);
        }
    }
    true
}

/// `sub_one`, for a guard.
fn sub_guard(f: &mut Form, va: &ViewData, ps: &Vec<Ivl>, lam: i64, i: u64) -> (ok: bool)
    requires
        lam >= 0,
        va.rank <= 0x1000_0000,
        va.guards@.len() <= 0x1000_0000,
        2 * va.rank <= i < 2 * va.rank + va.guards@.len(),
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(f).val(args, pt) == old(f).val(args, pt) - lam * avail(
                args,
                pt,
                va.den(),
                ps@,
                i as int,
            ),
{
    proof {
        reveal(ViewData::den);
        reveal(avail);
    }
    let gi = (i - 2 * va.rank) as usize;
    let nl = 0i64 - lam;
    let ghost vd = va.den();
    let ghost f1 = *f;
    if !add_scaled_linear(f, &va.guards[gi].linear, nl) {
        return false;
    }
    proof {
        assert(vd.guards[gi as int] == va.guards@[gi as int].den());
        assert(vd.guards[gi as int].linear == va.guards@[gi as int].linear.den());
        assert forall|args: Args, pt: Point| #[trigger]
            f.val(args, pt) == f1.val(args, pt) - lam * avail(args, pt, vd, ps@, i as int) by {
            let a = avail(args, pt, vd, ps@, i as int);
            assert(a == lv(args, pt, va.guards@[gi as int].linear.den()));
            vstd::arithmetic::mul::lemma_mul_unary_negation(lam as int, a);
        }
    }
    true
}

/// `sub_one`, for `pt[k] >= 0`.
fn sub_lower(f: &mut Form, va: &ViewData, ps: &Vec<Ivl>, lam: i64, i: u64) -> (ok: bool)
    requires
        lam >= 0,
        i < 2 * va.rank,
        i % 2 == 0,
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(f).val(args, pt) == old(f).val(args, pt) - lam * avail(
                args,
                pt,
                va.den(),
                ps@,
                i as int,
            ),
{
    proof {
        reveal(ViewData::den);
        reveal(avail);
    }
    let k = i / 2;
    let ghost vd = va.den();
    let ghost f1 = *f;
    if !form_var(f, (0u64, k), 0i64 - lam) {
        return false;
    }
    proof {
        assert(key_var((0u64, k)) == Var::Dim(DimId(((i as int) / 2) as nat)));
        assert forall|args: Args, pt: Point| #[trigger]
            f.val(args, pt) == f1.val(args, pt) - lam * avail(args, pt, vd, ps@, i as int) by {
            let y = var_value(args, pt, Var::Dim(DimId(((i as int) / 2) as nat)));
            assert(avail(args, pt, vd, ps@, i as int) == y);
            vstd::arithmetic::mul::lemma_mul_unary_negation(lam as int, y);
        }
    }
    true
}

/// `f -= lam * avail(i)`, for one pair of a hint.
fn sub_one(f: &mut Form, va: &ViewData, ps: &Vec<Ivl>, lam: i64, i: u64) -> (ok: bool)
    requires
        va.bounds@.len() == va.rank,
        va.rank <= 0x1000_0000,
        va.guards@.len() <= 0x1000_0000,
        ps@.len() <= 0x1000_0000,
    ensures
        ok ==> lam >= 0 && (i as int) < facts_count(va.den(), ps@),
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(f).val(args, pt) == old(f).val(args, pt) - lam * avail(
                args,
                pt,
                va.den(),
                ps@,
                i as int,
            ),
{
    proof {
        assert(va.den().rank == va.rank && va.den().guards.len() == va.guards@.len()) by {
            reveal(ViewData::den);
        }
    }
    let (r, g) = (2 * va.rank, va.guards.len() as u64);
    if lam < 0 || i >= r + g + 2 * ps.len() as u64 {
        false
    } else if i >= r + g {
        sub_param(f, va, ps, lam, i)
    } else if i >= r {
        sub_guard(f, va, ps, lam, i)
    } else if i % 2 == 0 {
        sub_lower(f, va, ps, lam, i)
    } else {
        sub_upper(f, va, ps, lam, i)
    }
}

/// `f -= sum lam * avail` over the hint, checking each pair.
pub fn sub_hint(f: &mut Form, va: &ViewData, ps: &Vec<Ivl>, h: &Vec<(i64, u64)>) -> (ok: bool)
    ensures
        ok ==> hint_wf(h@, va.den(), ps@),
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(f).val(args, pt) == old(f).val(args, pt) - hint_sum(
                args,
                pt,
                va.den(),
                ps@,
                h@,
                h@.len(),
            ),
{
    proof {
        reveal(ViewData::den);
        reveal(hint_wf);
    }
    if va.rank > 0x1000_0000 || va.guards.len() as u64 > 0x1000_0000 || va.bounds.len() as u64
        != va.rank || ps.len() as u64 > 0x1000_0000 {
        return false;
    }
    let ghost f0 = *f;
    let ghost vd = va.den();
    let mut j: usize = 0;
    while j < h.len()
        invariant
            j <= h@.len(),
            va.rank <= 0x1000_0000,
            va.guards@.len() <= 0x1000_0000,
            ps@.len() <= 0x1000_0000,
            va.bounds@.len() == va.rank,
            vd == va.den(),
            vd.rank == va.rank,
            vd.guards.len() == va.guards@.len(),
            forall|jj: int|
                0 <= jj < j ==> (#[trigger] h@[jj]).0 >= 0 && (h@[jj].1 as int) < facts_count(
                    vd,
                    ps@,
                ),
            forall|args: Args, pt: Point| #[trigger]
                f.val(args, pt) == f0.val(args, pt) - hint_sum(args, pt, vd, ps@, h@, j as nat),
        decreases h@.len() - j,
    {  /* reveals */
        proof {
            reveal(hint_wf);
        }
        let (lam, i) = h[j];
        let ghost f1 = *f;
        if !sub_one(f, va, ps, lam, i) {
            return false;
        }
        proof {
            assert forall|args: Args, pt: Point| #[trigger]
                f.val(args, pt) == f0.val(args, pt) - hint_sum(
                    args,
                    pt,
                    vd,
                    ps@,
                    h@,
                    (j + 1) as nat,
                ) by {
                assert(h@[j as int] == (lam, i));
                assert(hint_sum(args, pt, vd, ps@, h@, (j + 1) as nat) == hint_sum(
                    args,
                    pt,
                    vd,
                    ps@,
                    h@,
                    j as nat,
                ) + lam * avail(args, pt, vd, ps@, i as int));
                assert(f1.val(args, pt) == f0.val(args, pt) - hint_sum(
                    args,
                    pt,
                    vd,
                    ps@,
                    h@,
                    j as nat,
                ));
            }
        }
        j += 1;
    }
    true
}

} // verus!

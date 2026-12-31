//! **The image of a slice's point is inside the source's box**, where the source's guards hold.
use super::*;

verus! {

/// At a slice point in its box, the slice's facts hold where its guards do, for parameters in their
/// ranges.
pub(super) proof fn lemma_avail_hold(args: Args, pt: Point, va: View, ps: Seq<Ivl>, np: nat)
    requires
        params_in(args, ps),
        params_known(args, np),
        va.bounds.len() == va.rank,
        forall|k: int| 0 <= k < va.rank ==> vars_in(#[trigger] va.bounds[k], va.rank, np),
        forall|k: int|
            0 <= k < va.guards.len() ==> vars_in((#[trigger] va.guards[k]).linear, va.rank, np),
        in_box(args, pt, va.rank, va.bounds),
        linear_parts_hold(args, pt, va.guards),
    ensures
        avail_hold(args, pt, va, ps),
{  /* reveals */
    reveal(params_in);
    reveal(avail);
    reveal(avail_hold);
    reveal(linear_parts_hold);
    reveal(params_known);
    reveal(vars_in);
    let ra = va.rank as int;
    assert forall|i: int| 0 <= i < facts_count(va, ps) implies #[trigger] avail(args, pt, va, ps, i)
        >= 0 by {
        if i < 2 * ra {
            let k = i / 2;
            assert(0 <= k < ra);
            assert(var_value(args, pt, Var::Dim(DimId(k as nat))) == pt[k]);
            lemma_vars_eval(args, pt, va.bounds[k], va.rank, np);
            assert(match eval_linear(args, pt, va.bounds[k]) {
                Some(b) => 0 <= pt[k] < b,
                None => false,
            });
        } else if i < 2 * ra + va.guards.len() {
            let g = i - 2 * ra;
            lemma_vars_eval(args, pt, va.guards[g].linear, va.rank, np);
            assert(match eval_linear(args, pt, va.guards[g].linear) {
                Some(x) => x >= 0,
                None => false,
            });
        } else {
            let p = (i - 2 * ra - va.guards.len()) / 2;
            assert(0 <= p < ps.len());
            assert(within(args.ints[ParamId(p as nat)], ps[p]));
            assert(var_value(args, pt, Var::Param(ParamId(p as nat))) == args.ints[ParamId(
                p as nat,
            )]);
        }
    }
}

/// Where the slice's facts hold, every needed fact is nonnegative.
proof fn lemma_needed_nonneg(
    args: Args,
    pt: Point,
    va: View,
    ps: Seq<Ivl>,
    vb: View,
    sig: Seq<Linear>,
    hints: Seq<MultipliersData>,
)
    requires
        sig_total(args, pt, sig),
        avail_hold(args, pt, va, ps),
        reindex_needed(va, ps, vb, sig, hints),
    ensures
        forall|n: int| 0 <= n < hints.len() ==> #[trigger] needed(args, pt, vb, sig, n) >= 0,
{  /* reveals */
    reveal(avail_hold);
    reveal(needed);
    reveal(needed_ok);
    reveal(reindex_needed);
    reveal(sig_total);
    assert forall|n: int| 0 <= n < hints.len() implies #[trigger] needed(args, pt, vb, sig, n)
        >= 0 by {
        assert(needed_ok(va, ps, vb, sig, hints[n].pairs@, n));
        lemma_hint_sum_nonneg(args, pt, va, ps, hints[n].pairs@, hints[n].pairs@.len());
    }
}

/// One source coordinate of the substituted point lies in its bound, from the needed facts `2k` and
/// `2k + 1`.
proof fn lemma_image_coord(args: Args, pt: Point, vb: View, sig: Seq<Linear>, np: nat, k: int)
    requires
        params_known(args, np),
        0 <= k < vb.rank,
        vb.bounds.len() == vb.rank,
        sig.len() == vb.rank,
        vars_in(vb.bounds[k], vb.rank, np),
        sig_total(args, pt, sig),
        needed(args, pt, vb, sig, 2 * k) >= 0,
        needed(args, pt, vb, sig, 2 * k + 1) >= 0,
    ensures
        match eval_linear(args, sub_at(args, pt, sig), vb.bounds[k]) {
            Some(b) => 0 <= sub_at(args, pt, sig)[k] < b,
            None => false,
        },
{  /* reveals */
    reveal(needed);
    reveal(params_known);
    reveal(sig_total);
    reveal(sub_at);
    reveal(vars_in);
    let q = sub_at(args, pt, sig);
    lemma_vars_eval(args, q, vb.bounds[k], vb.rank, np);
    assert(eval_linear(args, pt, sig[k]) == Some(lv(args, pt, sig[k])));
    assert(q[k] == lv(args, pt, sig[k]));
}

/// Where the slice's facts hold, the substituted point is in the source's box under its guards.
/// `a`: the slice and the parameters' ranges.
pub(super) proof fn lemma_image_box(
    args: Args,
    pt: Point,
    a: (View, Seq<Ivl>),
    vb: View,
    sig: Seq<Linear>,
    hints: Seq<MultipliersData>,
    np: nat,
)
    requires
        params_known(args, np),
        vb.bounds.len() == vb.rank,
        sig.len() == vb.rank,
        forall|k: int| 0 <= k < vb.rank ==> vars_in(#[trigger] vb.bounds[k], vb.rank, np),
        forall|k: int|
            0 <= k < vb.guards.len() ==> vars_in((#[trigger] vb.guards[k]).linear, vb.rank, np),
        sig_total(args, pt, sig),
        avail_hold(args, pt, a.0, a.1),
        reindex_needed(a.0, a.1, vb, sig, hints),
        hints.len() == 2 * vb.rank + vb.guards.len(),
    ensures
        in_box(args, sub_at(args, pt, sig), vb.rank, vb.bounds),
        linear_parts_hold(args, sub_at(args, pt, sig), vb.guards),
{  /* reveals */
    reveal(avail_hold);
    reveal(linear_parts_hold);
    reveal(params_known);
    reveal(reindex_needed);
    reveal(sig_total);
    reveal(sub_at);
    reveal(vars_in);
    let q = sub_at(args, pt, sig);
    let rb = vb.rank as int;
    lemma_needed_nonneg(args, pt, a.0, a.1, vb, sig, hints);
    assert forall|k: int|
        #![trigger eval_linear(args, q, vb.bounds[k])]
        0 <= k < vb.rank implies match eval_linear(args, q, vb.bounds[k]) {
        Some(b) => 0 <= q[k] < b,
        None => false,
    } by {
        assert(needed(args, pt, vb, sig, 2 * k) >= 0);
        assert(needed(args, pt, vb, sig, 2 * k + 1) >= 0);
        lemma_image_coord(args, pt, vb, sig, np, k);
    }
    assert forall|k: int| 0 <= k < vb.guards.len() implies match #[trigger] eval_linear(
        args,
        q,
        vb.guards[k].linear,
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        lemma_vars_eval(args, q, vb.guards[k].linear, vb.rank, np);
        assert(needed(args, pt, vb, sig, 2 * rb + k) >= 0);
        reveal(needed);
    }
}

/// One term pair agrees at the slice point and its image.
pub(super) proof fn lemma_term_moves(
    args: Args,
    pt: Point,
    a: Linear,
    b: Linear,
    sig: Seq<Linear>,
    ns: (nat, nat, nat),
)
    requires
        params_known(args, ns.2),
        vars_in(a, ns.0, ns.2),
        vars_in(b, ns.1, ns.2),
        ns.0 <= pt.len(),
        ns.1 == sig.len(),
        sig_total(args, pt, sig),
        same_after_substitution(a, b, sig),
    ensures
        eval_linear(args, pt, a) == eval_linear(args, sub_at(args, pt, sig), b),
{  /* reveals */
    reveal(params_known);
    reveal(same_after_substitution);
    reveal(sig_total);
    reveal(sub_at);
    reveal(vars_in);
    let na = ns.0;
    let nb = ns.1;
    let np = ns.2;
    lemma_vars_eval(args, pt, a, na, np);
    lemma_vars_eval(args, sub_at(args, pt, sig), b, nb, np);
}

} // verus!

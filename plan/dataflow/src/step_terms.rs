//! The value of a term of a step's forms at a point: a parameter, or a sum over coordinates and
//! words, for the terms that `same_step_kv_read` builds (`linear_sum`, `affine_sum`,
//! `parameter_plus`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read::{affine_sum, coordinate_var, linear_sum, parameter_plus};
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `k + args[p]`.
pub proof fn lemma_parameter_plus(args: Args, pt: Point, p: ParamId, k: int)
    requires
        args.ints.contains_key(p),
    ensures
        eval_linear(args, pt, parameter_plus(p, k)) == Some(k + args.ints[p]),
{
    let l = parameter_plus(p, k);
    assert(l.terms[0] == (1int, Var::Param(p)));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1 * args.ints[p]));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

// ---------------------------------------------------------------- Terms, with plain coefficients
// The coefficients are plain arguments, so a call with literals gives linear arithmetic (a
// coefficient read out of a tuple argument is not a literal to the solver).
/// `k0 + a1 * pt[d1]`.
pub(crate) proof fn lemma_linear_one_coordinate(args: Args, pt: Point, k0: int, a1: int, d1: nat)
    requires
        d1 < pt.len(),
    ensures
        eval_linear(args, pt, linear_sum(k0, seq![(a1, coordinate_var(d1))])) == Some(
            k0 + a1 * pt[d1 as int],
        ),
{
    lemma_lin1(args, pt, k0, (a1, d1));
}

/// `k0 + a1 * pt[d1] + a2 * pt[d2]`.
pub proof fn lemma_linear_two_coordinates(
    args: Args,
    pt: Point,
    k0: int,
    a1: int,
    d1: nat,
    a2: int,
    d2: nat,
)
    requires
        d1 < pt.len(),
        d2 < pt.len(),
    ensures
        eval_linear(
            args,
            pt,
            linear_sum(k0, seq![(a1, coordinate_var(d1)), (a2, coordinate_var(d2))]),
        ) == Some(k0 + a1 * pt[d1 as int] + a2 * pt[d2 as int]),
{
    lemma_lin2(args, pt, k0, (a1, d1), (a2, d2));
}

/// `k0 + a1 * pt[d1] + a2 * pt[d2] + a3 * pt[d3]`, dimensions `ds`.
pub(crate) proof fn lemma_linear_three_coordinates(
    args: Args,
    pt: Point,
    k0: int,
    a1: int,
    a2: int,
    a3: int,
    ds: (nat, nat, nat),
)
    requires
        ds.0 < pt.len(),
        ds.1 < pt.len(),
        ds.2 < pt.len(),
    ensures
        eval_linear(
            args,
            pt,
            linear_sum(
                k0,
                seq![
                    (a1, coordinate_var(ds.0)),
                    (a2, coordinate_var(ds.1)),
                    (a3, coordinate_var(ds.2)),
                ],
            ),
        ) == Some(k0 + a1 * pt[ds.0 as int] + a2 * pt[ds.1 as int] + a3 * pt[ds.2 as int]),
{
    lemma_lin3(args, pt, k0, ((a1, ds.0), (a2, ds.1), (a3, ds.2)));
}

/// `l + k1 * w1`.
pub(crate) proof fn lemma_affine_one_word(
    m: Mem,
    args: Args,
    pt: Point,
    l: Linear,
    k1: int,
    w1: Word,
)
    ensures
        eval_affine(m, args, pt, affine_sum(l, seq![(k1, w1)])) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, w1),
        ) {
            (Some(a), Some(y)) => Some(a + k1 * y),
            _ => None::<int>,
        },
{
    lemma_aff_w1(m, args, pt, l, (k1, w1));
}

/// `l + k1 * w1 + k2 * w2`, the words `ws`.
pub(crate) proof fn lemma_affine_two_words(
    at: (Mem, Args, Point),
    l: Linear,
    k1: int,
    k2: int,
    ws: (Word, Word),
)
    ensures
        eval_affine(at.0, at.1, at.2, affine_sum(l, seq![(k1, ws.0), (k2, ws.1)])) == match (
            eval_linear(at.1, at.2, l),
            word_value(at.0, at.1, at.2, ws.0),
            word_value(at.0, at.1, at.2, ws.1),
        ) {
            (Some(a), Some(y1), Some(y2)) => Some(a + k1 * y1 + k2 * y2),
            _ => None::<int>,
        },
{
    lemma_aff_w2(at.0, at.1, at.2, l, ((k1, ws.0), (k2, ws.1)));
}

/// `l + k1 * w1 + k2 * w2 + k3 * w3`, the words `ws`.
pub(crate) proof fn lemma_affine_three_words(
    at: (Mem, Args, Point),
    l: Linear,
    k1: int,
    k2: int,
    k3: int,
    ws: (Word, Word, Word),
)
    ensures
        eval_affine(at.0, at.1, at.2, affine_sum(l, seq![(k1, ws.0), (k2, ws.1), (k3, ws.2)]))
            == match (
            eval_linear(at.1, at.2, l),
            word_value(at.0, at.1, at.2, ws.0),
            word_value(at.0, at.1, at.2, ws.1),
            word_value(at.0, at.1, at.2, ws.2),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y3)) => Some(a + k1 * y1 + k2 * y2 + k3 * y3),
            _ => None::<int>,
        },
{
    lemma_aff_w3(at.0, at.1, at.2, l, ((k1, ws.0), (k2, ws.1), (k3, ws.2)));
}

} // verus!

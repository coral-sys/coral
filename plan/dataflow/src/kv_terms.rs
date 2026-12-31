//! Evaluation and arithmetic helpers for the check that a KV write and a read of the paged KV pool
//! are disjoint by their rows (`values_kv`): linear terms over up to three coordinates, affine
//! terms with up to three words, and cells apart. The row gaps are
//! `coral_math::index::lemma_row_gap`.
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
    lemma_mul_nonnegative, lemma_mul_basics, lemma_mul_unary_negation,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Linear terms
/// The constant `c`.
pub proof fn lemma_lin0(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, Linear { constant: c, terms: seq![], stride_terms: seq![] }) == Some(
            c,
        ),
{
    let l = Linear { constant: c, terms: seq![], stride_terms: seq![] };
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// `c + k1 * pt[d1]`.
pub proof fn lemma_lin1(args: Args, pt: Point, c: int, t1: (int, nat))
    requires
        t1.1 < pt.len(),
    ensures
        eval_linear(
            args,
            pt,
            Linear {
                constant: c,
                terms: seq![(t1.0, Var::Dim(DimId(t1.1)))],
                stride_terms: seq![],
            },
        ) == Some(c + t1.0 * pt[t1.1 as int]),
{
    let l = Linear {
        constant: c,
        terms: seq![(t1.0, Var::Dim(DimId(t1.1)))],
        stride_terms: seq![],
    };
    assert(l.terms[0] == (t1.0, Var::Dim(DimId(t1.1))));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + t1.0 * pt[t1.1 as int]));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// `c + k1 * pt[d1] + k2 * pt[d2]`.
pub proof fn lemma_lin2(args: Args, pt: Point, c: int, t1: (int, nat), t2: (int, nat))
    requires
        t1.1 < pt.len(),
        t2.1 < pt.len(),
    ensures
        eval_linear(
            args,
            pt,
            Linear {
                constant: c,
                terms: seq![(t1.0, Var::Dim(DimId(t1.1))), (t2.0, Var::Dim(DimId(t2.1)))],
                stride_terms: seq![],
            },
        ) == Some(c + t1.0 * pt[t1.1 as int] + t2.0 * pt[t2.1 as int]),
{
    let l = Linear {
        constant: c,
        terms: seq![(t1.0, Var::Dim(DimId(t1.1))), (t2.0, Var::Dim(DimId(t2.1)))],
        stride_terms: seq![],
    };
    assert(l.terms[0] == (t1.0, Var::Dim(DimId(t1.1))) && l.terms[1] == (
        t2.0,
        Var::Dim(DimId(t2.1)),
    ));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + t1.0 * pt[t1.1 as int]));
    assert(sum_terms(args, pt, l.terms, 2) == Some(
        0 + t1.0 * pt[t1.1 as int] + t2.0 * pt[t2.1 as int],
    ));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// `c + k1 * pt[d1] + k2 * pt[d2] + k3 * pt[d3]`.
pub proof fn lemma_lin3(args: Args, pt: Point, c: int, ts: ((int, nat), (int, nat), (int, nat)))
    requires
        ts.0.1 < pt.len(),
        ts.1.1 < pt.len(),
        ts.2.1 < pt.len(),
    ensures
        eval_linear(
            args,
            pt,
            Linear {
                constant: c,
                terms: seq![
                    (ts.0.0, Var::Dim(DimId(ts.0.1))),
                    (ts.1.0, Var::Dim(DimId(ts.1.1))),
                    (ts.2.0, Var::Dim(DimId(ts.2.1))),
                ],
                stride_terms: seq![],
            },
        ) == Some(
            c + ts.0.0 * pt[ts.0.1 as int] + ts.1.0 * pt[ts.1.1 as int] + ts.2.0
                * pt[ts.2.1 as int],
        ),
{
    let (t1, t2, t3) = ts;
    let l = Linear {
        constant: c,
        terms: seq![
            (t1.0, Var::Dim(DimId(t1.1))),
            (t2.0, Var::Dim(DimId(t2.1))),
            (t3.0, Var::Dim(DimId(t3.1))),
        ],
        stride_terms: seq![],
    };
    assert(l.terms[0] == (t1.0, Var::Dim(DimId(t1.1))) && l.terms[1] == (
        t2.0,
        Var::Dim(DimId(t2.1)),
    ) && l.terms[2] == (t3.0, Var::Dim(DimId(t3.1))));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + t1.0 * pt[t1.1 as int]));
    assert(sum_terms(args, pt, l.terms, 2) == Some(
        0 + t1.0 * pt[t1.1 as int] + t2.0 * pt[t2.1 as int],
    ));
    assert(sum_terms(args, pt, l.terms, 3) == Some(
        0 + t1.0 * pt[t1.1 as int] + t2.0 * pt[t2.1 as int] + t3.0 * pt[t3.1 as int],
    ));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

// ---------------------------------------------------------------- Affine terms
/// A term with no word.
pub proof fn lemma_aff_w0(m: Mem, args: Args, pt: Point, l: Linear)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![] }) == eval_linear(args, pt, l),
{
    assert(sum_words(m, args, pt, Seq::<(int, Word)>::empty(), 0) == Some(0int));
}

/// A term with one word.
pub proof fn lemma_aff_w1(m: Mem, args: Args, pt: Point, l: Linear, kw: (int, Word))
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![kw] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, kw.1),
        ) {
            (Some(a), Some(y)) => Some(a + kw.0 * y),
            _ => None::<int>,
        },
{
    let ws = seq![kw];
    assert(ws[0] == kw);
    reveal_with_fuel(sum_words, 2);
}

/// A term with two words.
pub proof fn lemma_aff_w2(m: Mem, args: Args, pt: Point, l: Linear, kws: ((int, Word), (int, Word)))
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![kws.0, kws.1] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, kws.0.1),
            word_value(m, args, pt, kws.1.1),
        ) {
            (Some(a), Some(y1), Some(y2)) => Some(a + kws.0.0 * y1 + kws.1.0 * y2),
            _ => None::<int>,
        },
{
    let ws = seq![kws.0, kws.1];
    assert(ws[0] == kws.0 && ws[1] == kws.1);
    reveal_with_fuel(sum_words, 3);
}

/// A term with three words.
pub proof fn lemma_aff_w3(
    m: Mem,
    args: Args,
    pt: Point,
    l: Linear,
    kws: ((int, Word), (int, Word), (int, Word)),
)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![kws.0, kws.1, kws.2] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, kws.0.1),
            word_value(m, args, pt, kws.1.1),
            word_value(m, args, pt, kws.2.1),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y3)) => Some(
                a + kws.0.0 * y1 + kws.1.0 * y2 + kws.2.0 * y3,
            ),
            _ => None::<int>,
        },
{
    let ws = seq![kws.0, kws.1, kws.2];
    assert(ws[0] == kws.0 && ws[1] == kws.1 && ws[2] == kws.2);
    reveal_with_fuel(sum_words, 4);
}

/// A linear term whose terms all read parameters, with no stride term, has one value at every
/// point.
pub proof fn lemma_params_only(args: Args, p1: Point, p2: Point, l: Linear)
    requires
        forall|k: int| 0 <= k < l.terms.len() ==> (#[trigger] l.terms[k]).1 is Param,
        l.stride_terms.len() == 0,
    ensures
        eval_linear(args, p1, l) == eval_linear(args, p2, l),
{
    lemma_params_terms(args, p1, p2, l.terms, l.terms.len());
}

proof fn lemma_params_terms(args: Args, p1: Point, p2: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
        forall|k: int| 0 <= k < ts.len() ==> (#[trigger] ts[k]).1 is Param,
    ensures
        sum_terms(args, p1, ts, n) == sum_terms(args, p2, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_params_terms(args, p1, p2, ts, (n - 1) as nat);
        assert(ts[n - 1].1 is Param);
    }
}

/// Two words of one buffer and kind whose indices evaluate alike read alike.
pub proof fn lemma_word_eq(m: Mem, args: Args, pw1: (Point, Word), pw2: (Point, Word))
    requires
        pw1.1.buffer == pw2.1.buffer,
        pw1.1.kind == pw2.1.kind,
        eval_linear(args, pw1.0, pw1.1.index) == eval_linear(args, pw2.0, pw2.1.index),
    ensures
        word_value(m, args, pw1.0, pw1.1) == word_value(m, args, pw2.0, pw2.1),
{
}

/// The difference of two words: `w1 - w2` where both have a value.
pub proof fn lemma_diff_words(m: Mem, args: Args, q: Point, w1: Word, w2: Word)
    ensures
        eval_affine(
            m,
            args,
            q,
            Affine {
                linear: Linear { constant: 0, terms: seq![], stride_terms: seq![] },
                words: seq![(1int, w1), (-1int, w2)],
            },
        ) == match (word_value(m, args, q, w1), word_value(m, args, q, w2)) {
            (Some(a), Some(b)) => Some(a - b),
            _ => None::<int>,
        },
{
    let ws = seq![(1int, w1), (-1int, w2)];
    assert(ws[0] == (1int, w1) && ws[1] == (-1int, w2));
    lemma_lin0(args, q, 0);
    reveal_with_fuel(sum_words, 3);
    if let (Some(a), Some(b)) = (word_value(m, args, q, w1), word_value(m, args, q, w2)) {
        lemma_mul_basics(a);
        lemma_mul_basics(b);
        lemma_mul_unary_negation(1, b);
    }
}

// ---------------------------------------------------------------- Cells apart
/// Two cells of one width share no byte when their offsets lie apart, the first buffer starting
/// `sh` bytes past the second.
pub proof fn lemma_shifted_cells_apart(
    m: Mem,
    args: Args,
    pc1: (Point, Cell),
    pc2: (Point, Cell),
    os: (int, int),
    sh: int,
)
    requires
        args.base.contains_key(pc1.1.buffer) && args.base.contains_key(pc2.1.buffer),
        args.base[pc1.1.buffer] == addr_plus(args.base[pc2.1.buffer], sh),
        eval_affine(m, args, pc1.0, pc1.1.offset) == Some(os.0),
        eval_affine(m, args, pc2.0, pc2.1.offset) == Some(os.1),
        os.0 + sh + pc1.1.dtype.width <= os.1 || os.1 + pc2.1.dtype.width <= os.0 + sh,
    ensures
        cell_bytes(m, args, pc1.0, pc1.1).disjoint(cell_bytes(m, args, pc2.0, pc2.1)),
{
    assert forall|a: Addr|
        !(cell_bytes(m, args, pc1.0, pc1.1).contains(a) && cell_bytes(
            m,
            args,
            pc2.0,
            pc2.1,
        ).contains(a)) by {}
}

} // verus!

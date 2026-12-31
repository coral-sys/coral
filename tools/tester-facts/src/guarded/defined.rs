//! A guard is defined at every point of the box as soon as it is defined over the coordinates its
//! words read: its linear part is defined at every point of a given length as soon as at one, and
//! its words read only those coordinates.
use super::*;
use coral_plan_analysis::args::*;
use crate::box_points::*;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use crate::ints_refusal::IntsCause;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Definedness reads only the
// words' coordinates
/// Every word of `a` has an index reading only coordinates in `c` (its linear part may read any).
pub(crate) open spec fn words_in(a: Affine, c: ISet<int>) -> bool {
    forall|w: int| 0 <= w < a.words.len() ==> linear_in((#[trigger] a.words[w]).1.index, c)
}

proof fn lemma_var_defined(args: Args, p: Point, q: Point, v: Var)
    requires
        p.len() == q.len(),
    ensures
        (var_val(args, p, v) is Some) == (var_val(args, q, v) is Some),
{
    reveal(var_val);
}

proof fn lemma_terms_defined(args: Args, p: Point, q: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        p.len() == q.len(),
        n <= ts.len(),
    ensures
        (sum_terms(args, p, ts, n) is Some) == (sum_terms(args, q, ts, n) is Some),
    decreases n,
{
    reveal(sum_terms);
    if n > 0 {
        lemma_terms_defined(args, p, q, ts, (n - 1) as nat);
        lemma_var_defined(args, p, q, ts[n - 1].1);
    }
}

proof fn lemma_strides_defined(args: Args, p: Point, q: Point, ss: Seq<(DimId, ParamId)>, n: nat)
    requires
        p.len() == q.len(),
        n <= ss.len(),
    ensures
        (sum_strides(args, p, ss, n) is Some) == (sum_strides(args, q, ss, n) is Some),
    decreases n,
{
    reveal(sum_strides);
    if n > 0 {
        lemma_strides_defined(args, p, q, ss, (n - 1) as nat);
        lemma_var_defined(args, p, q, Var::Dim(ss[n - 1].0));
        lemma_var_defined(args, p, q, Var::Param(ss[n - 1].1));
    }
}

/// **A linear term is defined at a point exactly when it is defined at any other point of the same
/// length**: whether a variable has a value depends on the point's length and the arguments, not on
/// the coordinates' values.
pub(crate) proof fn lemma_linear_defined(args: Args, p: Point, q: Point, l: Linear)
    requires
        p.len() == q.len(),
    ensures
        (eval_linear(args, p, l) is Some) == (eval_linear(args, q, l) is Some),
{
    lemma_terms_defined(args, p, q, l.terms, l.terms.len());
    lemma_strides_defined(args, p, q, l.stride_terms, l.stride_terms.len());
}

/// **An affine term is defined at `p` when it is defined at `q`, of the same length, agreeing on
/// its words' coordinates.**
pub(crate) proof fn lemma_affine_defined(
    m: Mem,
    args: Args,
    p: Point,
    q: Point,
    c: ISet<int>,
    a: Affine,
)
    requires
        p.len() == q.len(),
        words_in(a, c),
        agree(p, q, c),
        eval_affine(m, args, q, a) is Some,
    ensures
        eval_affine(m, args, p, a) is Some,
{
    lemma_linear_defined(args, p, q, a.linear);
    lemma_agree_words(m, args, p, q, c, a.words, a.words.len());
}

/// The words of `a` read only the marked coordinates.
pub(crate) fn check_words_in(a: &AffineData, mk: &[bool]) -> (r: bool)
    ensures
        r ==> words_in(a.den(), mask_set(mk@)),
{
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            w <= a.words@.len(),
            forall|x: int|
                0 <= x < w ==> linear_in((#[trigger] a.words@[x]).1.index.den(), mask_set(mk@)),
        decreases a.words@.len() - w,
    {
        if !check_linear_in(&a.words[w].1.index, mk) {
            return false;
        }
        w += 1;
    }
    proof {
        let ad = a.den();
        assert forall|x: int| 0 <= x < ad.words.len() implies linear_in(
            (#[trigger] ad.words[x]).1.index,
            mask_set(mk@),
        ) by {
            assert(ad.words[x].1.index == a.words@[x].1.index.den());
        }
    }
    true
}

/// The coordinates (below `rank`) that the words of guard `a` read, checked: `None` when one reads
/// past the box.
fn word_mask_of(a: &AffineData, rank: usize) -> (r: Option<Vec<bool>>)
    ensures
        r matches Some(mk) ==> mk@.len() == rank && words_in(a.den(), mask_set(mk@)),
{
    let mut mk: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < rank
        invariant
            i <= rank,
            mk@.len() == i,
        decreases rank - i,
    {
        mk.push(false);
        i += 1;
    }
    let mut w: usize = 0;
    while w < a.words.len()
        decreases a.words@.len() - w,
    {
        mark_linear(&mut mk, &a.words[w].1.index);
        w += 1;
    }
    if mk.len() == rank && check_words_in(a, mk.as_slice()) {
        Some(mk)
    } else {
        None
    }
}

/// Every point of the box `bs` has a value of `g` when every point of the sub-box `sb` over its
/// words' coordinates does.
proof fn lemma_words_defined(
    m: Mem,
    args: Args,
    bs: Seq<i64>,
    sb: Seq<i64>,
    mk: Seq<bool>,
    ps: Seq<Coords>,
    g: Affine,
)
    requires
        mk.len() == bs.len(),
        sb.len() == bs.len(),
        forall|j: int|
            0 <= j < bs.len() ==> #[trigger] sb[j] == if mk[j] {
                bs[j]
            } else {
                1
            },
        words_in(g, mask_set(mk)),
        lists(ps, sb, sb.len() as int),
        forall|j: int|
            0 <= j < ps.len() ==> eval_affine(m, args, pt_den(#[trigger] ps[j].x@), g) is Some,
    ensures
        defined_on(m, args, bs, g),
{
    reveal(defined_on);
    assert forall|pt: Point| #[trigger] below(pt, bs, bs.len() as int) implies eval_affine(
        m,
        args,
        pt,
        g,
    ) is Some by {
        let pj = project(pt, mk);
        assert(below(pj, sb, sb.len() as int)) by {
            assert forall|c: int| 0 <= c < sb.len() implies 0 <= #[trigger] pj[c] < sb[c] by {
                if mk[c] {
                    assert(pj[c] == pt[c]);
                }
            }
        }
        let j = choose|j: int| 0 <= j < ps.len() && pt_den(#[trigger] ps[j].x@) == pj;
        assert(agree(pt, pj, mask_set(mk))) by {
            assert forall|d: int| #[trigger] mask_set(mk).contains(d) implies 0 <= d < pt.len() && d
                < pj.len() && pt[d] == pj[d] by {
                assert(mk[d]);
            }
        }
        lemma_affine_defined(m, args, pt, pj, mask_set(mk), g);
    }
}

/// The sub-box over the marked coordinates: a marked coordinate keeps its bound, an unmarked one is
/// 0 only.
fn sub_box(bs: &[i64], mk: &[bool]) -> (sb: Vec<i64>)
    requires
        mk@.len() == bs@.len(),
    ensures
        sb@.len() == bs@.len(),
        forall|j: int|
            0 <= j < bs@.len() ==> #[trigger] sb@[j] == if mk@[j] {
                bs@[j]
            } else {
                1
            },
{
    let mut sb: Vec<i64> = Vec::new();
    let mut k: usize = 0;
    while k < bs.len()
        invariant
            k <= bs@.len(),
            mk@.len() == bs@.len(),
            sb@.len() == k,
            forall|j: int|
                0 <= j < k ==> #[trigger] sb@[j] == if mk@[j] {
                    bs@[j]
                } else {
                    1
                },
        decreases bs@.len() - k,
    {
        sb.push(
            if mk[k] {
                bs[k]
            } else {
                1
            },
        );
        k += 1;
    }
    sb
}

/// `g` has a value at point `x`: `all_defined`'s loop states it without unfolding `eval_affine`.
#[verifier::opaque]
spec fn valued(m: Mem, a: Args, x: Seq<i64>, g: Affine) -> bool {
    eval_affine(m, a, pt_den(x), g) is Some
}

/// `g` has a value at point `x`.
fn check_has_value(m: &ByteMemory, args: &RealArgs, x: &[i64], g: &AffineData) -> (r: bool)
    ensures
        r ==> valued(m.mem(), args.den(), x@, g.den()),
{
    let r = affine_at(m, args, x, g).is_some();
    proof {
        reveal(valued);
    }
    r
}

/// `g` has a value at every listed point.
fn all_defined(m: &ByteMemory, args: &RealArgs, ps: &[Coords], g: &AffineData) -> (r: bool)
    ensures
        r ==> forall|j: int|
            0 <= j < ps@.len() ==> eval_affine(
                m.mem(),
                args.den(),
                pt_den(#[trigger] ps@[j].x@),
                g.den(),
            ) is Some,
{
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            forall|j: int|
                0 <= j < i ==> valued(m.mem(), args.den(), #[trigger] ps@[j].x@, g.den()),
        decreases ps@.len() - i,
    {
        if !check_has_value(m, args, ps[i].x.as_slice(), g) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(valued);
    }
    true
}

/// **Guard `g` has a value at every point of the box `bs`** (each bound at least 1): it is
/// evaluated once at every point of the sub-box over the coordinates its words read, the others 0.
/// Its linear part is defined at every point of the box as soon as at one; only its words can be
/// undefined, and they read only those coordinates.
pub(crate) fn guard_defined(m: &ByteMemory, args: &RealArgs, bs: &[i64], g: &AffineData) -> (r:
    Result<(), IntsCause>)
    requires
        forall|k: int| 0 <= k < bs@.len() ==> bs@[k] >= 1,
    ensures
        r is Ok ==> defined_on(m.mem(), args.den(), bs@, g.den()),
{
    let mk = match word_mask_of(g, bs.len()) {
        Some(mk) => mk,
        None => return Err(IntsCause::GuardUndefined),
    };
    let sb = sub_box(bs, mk.as_slice());
    let ps = match box_points(sb.as_slice()) {
        Some(ps) => ps,
        None => return Err(IntsCause::TooManyPoints),
    };
    if !all_defined(m, args, ps.as_slice(), g) {
        return Err(IntsCause::GuardUndefined);
    }
    proof {
        lemma_words_defined(m.mem(), args.den(), bs@, sb@, mk@, ps@, g.den());
    }
    Ok(())
}

} // verus!

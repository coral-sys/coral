//! **What a GPU's own count of rows says of the record's rows** ([`CountLaw`]): where each GPU
//! works on its own rows of a record, the engine sets the count of each (`per_gpu_counts_hold`),
//! and the plan carries two facts of it. Each row that a GPU counts is a row of the record; and
//! where the record has a row behind the ones that it counts, it has all that it can have. They
//! read two parameters and no word of the block.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::record_params::ParamNames;
#[cfg(verus_keep_ghost)]
use super::super::{eval::params_are, fact_in};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{affines_den, linears_den};
use coral_plan_ir::ids::ParamIx;
use coral_plan_ir::terms::affine_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{per_gpu_counts_hold, per_gpu_count_is, shard_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, guards_defined, guards_hold, holds, in_box, sum_strides, sum_terms, sum_words,
    Affine, Args, Linear, Mem, MemAssert, Names, ParamId, Point, Var,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_distributive_add_other_way};
use vstd::prelude::*;

#[cfg(test)]
mod tests;

verus! {

/// One GPU's own count: which parameters count the record's rows and its own, the row that it
/// starts at, and the most that it can have.
pub struct CountLaw {
    /// The parameter that counts the record's rows.
    pub tokens_param: u64,
    /// The one that counts this GPU's.
    pub count_param: u64,
    /// Its first row.
    pub from: i64,
    /// The most rows that it can have.
    pub each: i64,
}

/// **The law is true under `params`**: a row that the GPU counts is one of the record's, and it
/// counts all that it can have where the record has one behind them.
#[verifier::opaque]
pub open spec fn count_holds(params: Seq<i64>, l: CountLaw) -> bool {
    l.tokens_param < params.len() && l.count_param < params.len() && {
        let (n, c) = (params[l.tokens_param as int] as int, params[l.count_param as int] as int);
        (c >= 1 ==> n - l.from - c >= 0) && (n - l.from - c >= 1 ==> c >= l.each)
    }
}

/// `c + (parameter p)`.
pub(super) open(super) spec fn own_term(c: int, p: u64) -> Affine {
    Affine {
        linear: Linear {
            constant: c,
            terms: seq![(1int, Var::Param(ParamId(p as nat)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// `c + (parameter p) - (parameter q)`.
pub(super) open(super) spec fn rest_term(c: int, p: u64, q: u64) -> Affine {
    Affine {
        linear: Linear {
            constant: c,
            terms: seq![
                (1int, Var::Param(ParamId(p as nat))),
                (-1int, Var::Param(ParamId(q as nat))),
            ],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The fact: where `g` is 0 or more, so is `n`.
spec fn where_so(g: Affine, n: Affine) -> MemAssert {
    MemAssert::AllHold { rank: 0, bounds: Seq::empty(), guards: seq![g], conclusion: n }
}

/// **Fact `a` is one of the two of law `l`.**
#[verifier::opaque]
pub closed spec fn count_by(a: AssertData, l: CountLaw) -> bool {
    ||| a.den() == where_so(
        own_term(-1, l.count_param),
        rest_term(-l.from, l.tokens_param, l.count_param),
    )
    ||| a.den() == where_so(
        rest_term(-l.from - 1, l.tokens_param, l.count_param),
        own_term(-l.each, l.count_param),
    )
}

/// `own_term`, as plan data.
fn own_term_data(c: i64, p: u64) -> (r: AffineData)
    ensures
        r.den() == own_term(c as int, p),
{
    let r = AffineData {
        linear: LinearData {
            constant: c,
            terms: vec![(1, VarData::Param(ParamIx(p)))],
            stride_terms: Vec::new(),
        },
        words: Vec::new(),
    };
    proof {
        assert(r.den().linear.terms =~= own_term(c as int, p).linear.terms);
        assert(r.den().linear.stride_terms =~= Seq::empty() && r.den().words =~= Seq::empty());
    }
    r
}

/// `rest_term`, as plan data.
fn rest_term_data(c: i64, p: u64, q: u64) -> (r: AffineData)
    ensures
        r.den() == rest_term(c as int, p, q),
{
    let r = AffineData {
        linear: LinearData {
            constant: c,
            terms: vec![(1, VarData::Param(ParamIx(p))), (-1, VarData::Param(ParamIx(q)))],
            stride_terms: Vec::new(),
        },
        words: Vec::new(),
    };
    proof {
        assert(r.den().linear.terms =~= rest_term(c as int, p, q).linear.terms);
        assert(r.den().linear.stride_terms =~= Seq::empty() && r.den().words =~= Seq::empty());
    }
    r
}

/// Decides `count_by`.
pub fn is_count(a: &AssertData, l: &CountLaw) -> (r: bool)
    ensures
        r ==> count_by(*a, *l),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = a else { return false };
    if *rank != 0 || !bounds.is_empty() || guards.len() != 1 || l.from < 0 || l.each < 0 {
        return false;
    }
    let g = &guards[0];
    proof {
        reveal(count_by);
        reveal(AssertData::den);
        assert(affines_den(guards@) =~= seq![g.den()] && linears_den(bounds@) =~= Seq::empty());
        assert(a.den() == where_so(g.den(), conclusion.den()));
    }
    affine_eq(g, &own_term_data(-1, l.count_param)) && affine_eq(
        conclusion,
        &rest_term_data(-l.from, l.tokens_param, l.count_param),
    ) || affine_eq(g, &rest_term_data(-l.from - 1, l.tokens_param, l.count_param)) && affine_eq(
        conclusion,
        &own_term_data(-l.each, l.count_param),
    )
}

/// The value of such a term, at any point.
pub(super) proof fn lemma_own_value(m: Mem, args: Args, params: Seq<i64>, q: Point, c: int, p: u64)
    requires
        params_are(params, args) && p < params.len(),
    ensures
        eval_affine(m, args, q, own_term(c, p)) == Some(c + params[p as int]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    reveal(params_are);
    assert(args.ints.contains_key(ParamId(p as nat)) && args.ints[ParamId(p as nat)]
        == params[p as int]);
}

/// The same of the other.
pub(super) proof fn lemma_rest_value(
    m: Mem,
    args: Args,
    params: Seq<i64>,
    x: Point,
    c: int,
    p: u64,
    q: u64,
)
    requires
        params_are(params, args) && p < params.len() && q < params.len(),
    ensures
        eval_affine(m, args, x, rest_term(c, p, q)) == Some(
            c + params[p as int] - params[q as int],
        ),
{
    reveal(params_are);
    let l = rest_term(c, p, q).linear;
    let (a, b) = (params[p as int] as int, params[q as int] as int);
    assert(args.ints.contains_key(ParamId(p as nat)) && args.ints[ParamId(p as nat)] == a);
    assert(args.ints.contains_key(ParamId(q as nat)) && args.ints[ParamId(q as nat)] == b);
    assert(l.terms.len() == 2 && l.terms[0] == (1int, Var::Param(ParamId(p as nat))) && l.terms[1]
        == (-1int, Var::Param(ParamId(q as nat))));
    assert(1 * a == a && (-1int) * b == -b);
    assert(sum_terms(args, x, l.terms, 0) == Some(0int));
    assert(sum_terms(args, x, l.terms, 1) == Some(a));
    assert(sum_terms(args, x, l.terms, 2) == Some(a - b));
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// A fact of two such terms holds where their values say so.
proof fn lemma_where_so(ma: (Mem, Args), a: AssertData, g: Affine, n: Affine, y: int, x: int)
    requires
        a.den() == where_so(g, n) && (y >= 0 ==> x >= 0),
        forall|q: Point| #[trigger] eval_affine(ma.0, ma.1, q, g) == Some(y),
        forall|q: Point| #[trigger] eval_affine(ma.0, ma.1, q, n) == Some(x),
    ensures
        fact_in(ma.0, ma.1, a),
{
    let gs = seq![g];
    assert forall|q: Point| #[trigger] in_box(ma.1, q, 0, Seq::empty()) implies guards_defined(
        ma.0,
        ma.1,
        q,
        gs,
    ) && (guards_hold(ma.0, ma.1, q, gs) ==> y >= 0) by {
        assert(eval_affine(ma.0, ma.1, q, gs[0]) == Some(y));
    }
    assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, ma.0, ma.1, names, a.den(), env) by {}
    reveal(fact_in);
}

/// The first fact: a row that the GPU counts is one of the record's.
proof fn lemma_count_inside(ma: (Mem, Args), params: Seq<i64>, a: AssertData, l: CountLaw)
    requires
        params_are(params, ma.1) && count_holds(params, l),
        a.den() == where_so(
            own_term(-1, l.count_param),
            rest_term(-l.from, l.tokens_param, l.count_param),
        ),
    ensures
        fact_in(ma.0, ma.1, a),
{
    let (g, r) = (own_term(-1, l.count_param), rest_term(-l.from, l.tokens_param, l.count_param));
    let (y, x) = (
        params[l.count_param as int] - 1,
        params[l.tokens_param as int] - l.from - params[l.count_param as int],
    );
    assert(l.tokens_param < params.len() && l.count_param < params.len() && (y >= 0 ==> x >= 0))
        by {
        reveal(count_holds);
    }
    assert forall|q: Point| #[trigger] eval_affine(ma.0, ma.1, q, g) == Some(y) by {
        lemma_own_value(ma.0, ma.1, params, q, -1, l.count_param);
    }
    assert forall|q: Point| #[trigger] eval_affine(ma.0, ma.1, q, r) == Some(x) by {
        lemma_rest_value(ma.0, ma.1, params, q, -l.from, l.tokens_param, l.count_param);
    }
    lemma_where_so(ma, a, g, r, y, x);
}

/// The second: it counts all that it can have where the record has a row behind them.
proof fn lemma_count_full(ma: (Mem, Args), params: Seq<i64>, a: AssertData, l: CountLaw)
    requires
        params_are(params, ma.1) && count_holds(params, l),
        a.den() == where_so(
            rest_term(-l.from - 1, l.tokens_param, l.count_param),
            own_term(-l.each, l.count_param),
        ),
    ensures
        fact_in(ma.0, ma.1, a),
{
    let (g, r) = (
        rest_term(-l.from - 1, l.tokens_param, l.count_param),
        own_term(-l.each, l.count_param),
    );
    let (y, x) = (
        params[l.tokens_param as int] - l.from - 1 - params[l.count_param as int],
        params[l.count_param as int] - l.each,
    );
    assert(l.tokens_param < params.len() && l.count_param < params.len() && (y >= 0 ==> x >= 0))
        by {
        reveal(count_holds);
    }
    assert forall|q: Point| #[trigger] eval_affine(ma.0, ma.1, q, g) == Some(y) by {
        lemma_rest_value(ma.0, ma.1, params, q, -l.from - 1, l.tokens_param, l.count_param);
    }
    assert forall|q: Point| #[trigger] eval_affine(ma.0, ma.1, q, r) == Some(x) by {
        lemma_own_value(ma.0, ma.1, params, q, -l.each, l.count_param);
    }
    lemma_where_so(ma, a, g, r, y, x);
}

/// **If the law is true of the record's parameters, both facts hold in every memory.**
pub(in crate::staged_facts) proof fn lemma_count_by(
    ma: (Mem, Args),
    params: Seq<i64>,
    a: AssertData,
    l: CountLaw,
)
    requires
        params_are(params, ma.1),
        count_by(a, l) && count_holds(params, l),
    ensures
        fact_in(ma.0, ma.1, a),
{
    reveal(count_by);
    if a.den() == where_so(
        own_term(-1, l.count_param),
        rest_term(-l.from, l.tokens_param, l.count_param),
    ) {
        lemma_count_inside(ma, params, a, l);
    } else {
        lemma_count_full(ma, params, a, l);
    }
}

/// `l` is of GPU `q`, by the parameters `names` of a plan that has `params` of them.
// verus-lint: allow(no-new-open-spec): the term that `count_law` is matched on
pub open spec fn count_of(names: ParamNames, params: int, l: CountLaw, q: int) -> bool {
    &&& 0 <= q < names.per_gpu_counts.1 && l.count_param == names.per_gpu_counts.0 + q
        && l.tokens_param == names.steps
    &&& l.tokens_param < params && l.count_param < params && l.each == names.each && l.from == q
        * names.each
}

/// It is of one of the GPUs.
#[verifier::opaque]
pub open spec fn count_law(names: ParamNames, params: int, l: CountLaw) -> bool {
    exists|q: int| #[trigger] count_of(names, params, l, q)
}

/// **The law of each GPU is true of a record whose counts the engine set.**
pub proof fn lemma_count_law(names: ParamNames, params: Seq<i64>, l: CountLaw, tokens: int)
    requires
        count_law(names, params.len() as int, l),
        per_gpu_counts_hold(names.per_gpu_counts, names.each as int, ints_den(params), tokens)
            && tokens >= 1 && params[names.steps as int] == tokens,
    ensures
        count_holds(params, l),
{
    reveal(count_law);
    reveal(count_holds);
    reveal(per_gpu_counts_hold);
    let q = choose|q: int| #[trigger] count_of(names, params.len() as int, l, q);
    assert(per_gpu_count_is(names.per_gpu_counts, names.each as int, ints_den(params), tokens, q));
    assert(ints_den(params).contains_key(ParamId((names.per_gpu_counts.0 + q) as nat)));
    assert(params[l.count_param as int] == shard_tokens(tokens, q, names.each as int));
}

/// The laws of all GPUs that have a count of their own.
pub fn count_laws(names: &ParamNames, params: usize) -> (r: Vec<CountLaw>)
    ensures
        forall|j: int| 0 <= j < r@.len() ==> count_law(*names, params as int, #[trigger] r@[j]),
{
    let mut r: Vec<CountLaw> = Vec::new();
    let mut q: u64 = 0;
    let mut from: i64 = 0;
    if names.steps >= params as u64 || names.each < 0 {
        return r;
    }
    while q < names.per_gpu_counts.1 && names.per_gpu_counts.0 < params as u64 && q < params as u64
        - names.per_gpu_counts.0
        invariant
            names.steps < params && names.each >= 0 && 0 <= from == q * names.each,
            forall|j: int| 0 <= j < r@.len() ==> count_law(*names, params as int, #[trigger] r@[j]),
        decreases names.per_gpu_counts.1 - q,
    {
        let l = CountLaw {
            tokens_param: names.steps,
            count_param: names.per_gpu_counts.0 + q,
            from,
            each: names.each,
        };
        proof {
            reveal(count_law);
            assert(count_of(*names, params as int, l, q as int));
            lemma_mul_is_distributive_add_other_way(names.each as int, q as int, 1);
            lemma_mul_basics(names.each as int);
        }
        r.push(l);
        if from > i64::MAX - names.each {
            return r;
        }
        from += names.each;
        q += 1;
    }
    r
}

} // verus!

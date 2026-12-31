//! **Integer facts that follow from the parameter ranges**: in the core, facts whose source is the
//! arguments.
//!
//! A fact such as `0 <= live tokens <= class` needs no event and no earlier record to supply it
//! when the frame's range for the live-token parameter is already `[0, class]`: every argument the
//! frame admits makes it true. The plan names such a source with `SrcData::Args`, and
//! `check_args_fact` decides it: the fact has no point and no guard, its conclusion reads no word
//! and has no runtime-stride term, and it is not negative at the corner of the parameter ranges
//! that makes it least. Linear in the conclusion's terms.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_i64_product, lemma_scaled_least};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The refusal when a fact named as following from the parameter ranges does not.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_ARGS_FACT: &'static str = "the fact does not follow from the parameter ranges";

/// The refusal when an exit fact names the parameter ranges as its source (the core's exit sources
/// are entry facts and posts only).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_EXIT_ARGS: &'static str = "an exit fact names the parameter ranges as its source";

/// Term `t` names a parameter of the frame.
spec fn param_term(fr: FrameData, t: (i64, VarData)) -> bool {
    match t.1 {
        VarData::Param(p) => (p.0 as int) < fr.params@.len(),
        _ => false,
    }
}

/// The least value term `t` (`coef * param`) takes over the frame's ranges (0 for a term that names
/// no parameter).
spec fn term_min(fr: FrameData, t: (i64, VarData)) -> int {
    match t.1 {
        VarData::Param(p) => if (p.0 as int) < fr.params@.len() {
            if t.0 >= 0 {
                (t.0 as int) * (fr.params@[p.0 as int].0 as int)
            } else {
                (t.0 as int) * (fr.params@[p.0 as int].1 as int)
            }
        } else {
            0
        },
        _ => 0,
    }
}

/// The least value of the first `n` terms' sum over the frame's ranges.
spec fn terms_min(fr: FrameData, ts: Seq<(i64, VarData)>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        terms_min(fr, ts, (n - 1) as nat) + term_min(fr, ts[n - 1])
    }
}

/// **Fact `f` follows from the frame's parameter ranges alone**: no point and no guard; a
/// conclusion that reads no word, has no runtime-stride term, names only parameters of the frame,
/// and is not negative at its least corner.
pub closed spec fn args_fact_data(fr: FrameData, f: AssertData) -> bool {
    match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let l = conclusion.linear;
            &&& rank == 0
            &&& bounds@.len() == 0
            &&& guards@.len() == 0
            &&& conclusion.words@.len() == 0
            &&& l.stride_terms@.len() == 0
            &&& forall|k: int| 0 <= k < l.terms@.len() ==> param_term(fr, #[trigger] l.terms@[k])
            &&& l.constant as int + terms_min(fr, l.terms@, l.terms@.len()) >= 0
        },
        _ => false,
    }
}

/// Parameter `k` of an argument record the frame admits is inside its range.
proof fn lemma_in_range(d: Deployment, q: nat, fr: FrameData, args: Args, k: int)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == fr.den(),
        0 <= k < fr.params@.len(),
    ensures
        args.ints.contains_key(ParamId(k as nat)),
        fr.params@[k].0 <= args.ints[ParamId(k as nat)] <= fr.params@[k].1,
{
    reveal(FrameData::den);
    let p = ParamId(k as nat);
    let f = d.plans[q as int].frame;
    assert(f.params.contains_key(p));
    assert(f.params[p] == ParamRange { lo: fr.params@[k].0 as int, hi: fr.params@[k].1 as int });
}

/// The first `n` terms have a sum at any point, and it is at least their least value.
proof fn lemma_terms_least(
    d: Deployment,
    q: nat,
    fr: FrameData,
    args: Args,
    pt: Point,
    ts: Seq<(i64, VarData)>,
    n: nat,
)
    requires
        n <= ts.len(),
        forall|k: int| 0 <= k < ts.len() ==> param_term(fr, #[trigger] ts[k]),
        args_ok(d, q, args),
        d.plans[q as int].frame == fr.den(),
    ensures
        sum_terms(args, pt, ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())), n) is Some,
        sum_terms(args, pt, ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())), n).unwrap()
            >= terms_min(fr, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_least(d, q, fr, args, pt, ts, (n - 1) as nat);
        let td = ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den()));
        let t = ts[n - 1];
        assert(td[n - 1] == (t.0 as int, t.1.den()));
        assert(param_term(fr, t));
        match t.1 {
            VarData::Param(p) => {
                let k = p.0 as int;
                lemma_in_range(d, q, fr, args, k);
                assert(fr.params@[k].0 <= args.ints[ParamId(k as nat)] <= fr.params@[k].1);
                assert(var_val(args, pt, t.1.den()) == Some(args.ints[ParamId(k as nat)]));
                let c = t.0 as int;
                let v = args.ints[ParamId(k as nat)];
                let lo = fr.params@[k].0 as int;
                let hi = fr.params@[k].1 as int;
                lemma_scaled_least(c, v, lo, hi);
                assert(c * v >= term_min(fr, t));
            },
            _ => {},
        }
    }
}

/// **`args_fact_data` gives the core's `args_fact`.**
pub proof fn lemma_args_fact(d: Deployment, q: nat, fr: FrameData, f: AssertData)
    requires
        q < d.plans.len(),
        d.plans[q as int].frame == fr.den(),
        args_fact_data(fr, f),
    ensures
        args_fact(d, q, f.den()),
        !(f.den() is Stores),
        loads_no_word(f.den()),
{
    reveal(args_fact);
    reveal(AssertData::den);
    reveal(FrameData::den);
    if let AssertData::AllHold { rank, bounds, guards, conclusion } = f {
        let l = conclusion.linear;
        let a = f.den();
        assert(loads_no_word(a)) by {
            reveal(loads_no_word);
            assert(a->AllHold_guards.len() == 0 && a->AllHold_conclusion == conclusion.den());
            assert(conclusion.den().words.len() == 0);
        }
        assert forall|args: Args, m: Mem| args_ok(d, q, args) implies #[trigger] holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            a,
            IMap::empty(),
        ) by {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, 0, linears_den(bounds@)) implies guards_defined(
                m,
                args,
                pt,
                affines_den(guards@),
            ) && (guards_hold(m, args, pt, affines_den(guards@)) ==> match eval_affine(
                m,
                args,
                pt,
                conclusion.den(),
            ) {
                Some(c) => c >= 0,
                None => false,
            }) by {
                lemma_terms_least(d, q, fr, args, pt, l.terms@, l.terms@.len());
                assert(l.den().terms == l.terms@.map_values(
                    |t: (i64, VarData)| (t.0 as int, t.1.den()),
                ));
                assert(l.den().stride_terms.len() == 0);
                assert(conclusion.den().words.len() == 0);
            }
        }
    }
}

/// Decides `args_fact_data`: one step per term.
pub fn check_args_fact(fr: &FrameData, f: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> args_fact_data(*fr, *f),
{
    match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let l = &conclusion.linear;
            if *rank != 0 || !bounds.is_empty() || !guards.is_empty()
                || !conclusion.words.is_empty() || !l.stride_terms.is_empty() {
                return false;
            }
            let ts = &l.terms;
            let mut acc: i128 = 0;
            let mut k: usize = 0;
            while k < ts.len()
                invariant
                    k <= ts@.len(),
                    acc as int == terms_min(*fr, ts@, k as nat),
                    forall|i: int| 0 <= i < k ==> param_term(*fr, #[trigger] ts@[i]),
                decreases ts@.len() - k,
            {
                *steps = coral_graph_ir::steps::add_steps(*steps, 1);
                let c = ts[k].0;
                let x: i128 = match &ts[k].1 {
                    VarData::Param(p) => {
                        if p.0 >= fr.params.len() as u64 {
                            return false;
                        }
                        let (lo, hi) = fr.params[p.0 as usize];
                        let e: i64 = if c >= 0 {
                            lo
                        } else {
                            hi
                        };
                        proof {
                            lemma_i64_product(c as int, e as int);
                        }
                        (c as i128) * (e as i128)
                    },
                    _ => {
                        return false;
                    },
                };
                if (x > 0 && acc > i128::MAX - x) || (x < 0 && acc < i128::MIN - x) {
                    return false;
                }
                assert(param_term(*fr, ts@[k as int]));
                assert(x as int == term_min(*fr, ts@[k as int]));
                acc += x;
                k += 1;
            }
            acc >= -(l.constant as i128)
        },
        _ => false,
    }
}

} // verus!

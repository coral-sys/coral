//! Integer facts across records, their parameters: every parameter an integer entry fact of any
//! plan names (in a bound, a guard, its conclusion or value, a word's index, a stride term; both
//! families of an `Apart`) has one value in every plan (its frame range is one point, alike in
//! every plan). Two records whose arguments fit their plans then agree on every parameter such a
//! fact names: the parameter half of `neighbour_args_agree` (coral-theorems).
//!
//! The statement is the core's `entry_params_fixed`
//! (core/spec/src/execution/run/physical_safety/ownership.rs), read through `assert_uses_param`
//! itself. One pass over every plan's integer entry facts; each parameter met is looked up in every
//! plan's frame.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    affine_uses_param, assert_uses_param, entry_params_fixed, family_uses_param, linear_uses_param,
    param_fixed,
};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The refusal cause of an integer entry fact that names a parameter some plan does not fix. The
/// site names the plan that holds the fact (not the plan whose frame differs); `values` = the
/// fact's index in that plan's entry facts.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PARAM_NOT_FIXED: &'static str =
    "an integer entry fact names a parameter that is not one value alike in every plan";

/// Every parameter linear term `l` names is fixed.
spec fn lin_fixed(d: DeploymentData, l: Linear) -> bool {
    forall|p: ParamId| #[trigger] linear_uses_param(l, p) ==> param_fixed(d.den(), p)
}

/// Every parameter affine term `a` names, in its linear part or a word's index, is fixed.
spec fn aff_fixed(d: DeploymentData, a: Affine) -> bool {
    &&& lin_fixed(d, a.linear)
    &&& forall|w: int| 0 <= w < a.words.len() ==> lin_fixed(d, (#[trigger] a.words[w]).1.index)
}

/// Parameter `p` is one value alike in every plan, exactly: a check that skips what is not fixed
/// needs the false too.
pub fn param_is_fixed(d: &DeploymentData, p: u64) -> (r: bool)
    ensures
        r == param_fixed(d.den(), ParamId(p as nat)),
{
    let n = d.plans.len();
    if n == 0 || p >= d.plans[0].frame.params.len() as u64 {
        proof {
            lemma_not_fixed(*d, p, 0);
        }
        return false;
    }
    let lo0 = d.plans[0].frame.params[p as usize].0;
    let mut q: usize = 0;
    while q < n
        invariant
            n == d.plans@.len(),
            0 < n,
            (p as int) < d.plans@[0].frame.params@.len(),
            lo0 == d.plans@[0].frame.params@[p as int].0,
            q <= n,
            forall|q2: int|
                0 <= q2 < q ==> (p as int) < (#[trigger] d.plans@[q2]).frame.params@.len()
                    && d.plans@[q2].frame.params@[p as int].0
                    == d.plans@[q2].frame.params@[p as int].1
                    && d.plans@[q2].frame.params@[p as int].0 == lo0,
        decreases n - q,
    {
        let ps = &d.plans[q].frame.params;
        if p >= ps.len() as u64 || ps[p as usize].0 != ps[p as usize].1 || ps[p as usize].0 != lo0 {
            proof {
                lemma_not_fixed(*d, p, q as int);
            }
            return false;
        }
        q += 1;
    }
    proof {
        lemma_fixed_den(*d, p);
    }
    true
}

/// A parameter that plan `q` lacks, or gives a range of more than plan 0's least value, is not
/// fixed; nor is any without a plan.
proof fn lemma_not_fixed(d: DeploymentData, p: u64, q: int)
    requires
        d.plans@.len() > 0 ==> 0 <= q < d.plans@.len(),
        d.plans@.len() > 0 && p < d.plans@[q].frame.params@.len() && p
            < d.plans@[0].frame.params@.len() ==> d.plans@[q].frame.params@[p as int].0
            != d.plans@[q].frame.params@[p as int].1 || d.plans@[q].frame.params@[p as int].0
            != d.plans@[0].frame.params@[p as int].0,
    ensures
        !param_fixed(d.den(), ParamId(p as nat)),
{
    reveal(param_fixed);
    reveal(PlanData::den);
    reveal(FrameData::den);
    let g = d.den();
    assert(g.plans.len() == d.plans@.len());
    if d.plans@.len() > 0 {
        assert(g.plans[q] == d.plans@[q].den() && g.plans[0] == d.plans@[0].den());
        if param_fixed(g, ParamId(p as nat)) {
            assert(g.plans[q].frame.params.contains_key(ParamId(p as nat))
                && g.plans[0].frame.params.contains_key(ParamId(p as nat)));
        }
    }
}

/// A parameter that has one value in every plan's data, plan 0's, is fixed as the core says it
/// (`param_fixed`).
proof fn lemma_fixed_den(d: DeploymentData, p: u64)
    requires
        0 < d.plans@.len(),
        forall|q2: int|
            0 <= q2 < d.plans@.len() ==> (p as int) < (#[trigger] d.plans@[q2]).frame.params@.len()
                && d.plans@[q2].frame.params@[p as int].0 == d.plans@[q2].frame.params@[p as int].1
                && d.plans@[q2].frame.params@[p as int].0 == d.plans@[0].frame.params@[p as int].0,
    ensures
        param_fixed(d.den(), ParamId(p as nat)),
{
    reveal(param_fixed);
    reveal(PlanData::den);
    reveal(FrameData::den);
    let g = d.den();
    assert(g.plans.len() == d.plans@.len());
    assert forall|q: int| 0 <= q < g.plans.len() implies (
    #[trigger] g.plans[q]).frame.params.contains_key(ParamId(p as nat))
        && g.plans[q].frame.params[ParamId(p as nat)].lo == g.plans[q].frame.params[ParamId(
        p as nat,
    )].hi && g.plans[q].frame.params[ParamId(p as nat)].lo == g.plans[0].frame.params[ParamId(
        p as nat,
    )].lo by {
        assert(g.plans[q] == d.plans@[q].den());
        assert(g.plans[0] == d.plans@[0].den());
        assert(g.plans[q].frame == d.plans@[q].frame.den());
        assert(g.plans[0].frame == d.plans@[0].frame.den());
        assert(g.plans[q].frame.params.contains_key(ParamId(p as nat)));
        assert(g.plans[0].frame.params.contains_key(ParamId(p as nat)));
    }
}

/// A linear term whose terms and stride terms name only fixed parameters names only fixed
/// parameters.
proof fn lemma_linear_fixed(d: DeploymentData, l: LinearData)
    requires
        forall|t2: int|
            0 <= t2 < l.terms@.len() ==> match (#[trigger] l.terms@[t2]).1 {
                VarData::Param(p) => param_fixed(d.den(), ParamId(p.0 as nat)),
                _ => true,
            },
        forall|s2: int|
            0 <= s2 < l.stride_terms@.len() ==> param_fixed(
                d.den(),
                ParamId((#[trigger] l.stride_terms@[s2]).1 as nat),
            ),
    ensures
        lin_fixed(d, l.den()),
{
    let ld = l.den();
    assert forall|p: ParamId| #[trigger] linear_uses_param(ld, p) implies param_fixed(
        d.den(),
        p,
    ) by {
        if exists|t2: int|
            0 <= t2 < ld.terms.len() && (#[trigger] ld.terms[t2]).1 == Var::Param(p) {
            let t2 = choose|t2: int|
                0 <= t2 < ld.terms.len() && (#[trigger] ld.terms[t2]).1 == Var::Param(p);
            assert(ld.terms[t2].1 == l.terms@[t2].1.den());
        } else {
            let s2 = choose|s2: int|
                0 <= s2 < ld.stride_terms.len() && (#[trigger] ld.stride_terms[s2]).1 == p;
            assert(ld.stride_terms[s2].1 == ParamId(l.stride_terms@[s2].1 as nat));
        }
    }
}

/// Every parameter `l` names is fixed: its terms' and its stride terms'.
fn linear_fixed(d: &DeploymentData, l: &LinearData) -> (r: bool)
    ensures
        r ==> lin_fixed(*d, l.den()),
{
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|t2: int|
                0 <= t2 < t ==> match (#[trigger] l.terms@[t2]).1 {
                    VarData::Param(p) => param_fixed(d.den(), ParamId(p.0 as nat)),
                    _ => true,
                },
        decreases l.terms@.len() - t,
    {
        if let VarData::Param(p) = &l.terms[t].1 {
            if !param_is_fixed(d, p.0) {
                return false;
            }
        }
        t += 1;
    }
    let mut s: usize = 0;
    while s < l.stride_terms.len()
        invariant
            s <= l.stride_terms@.len(),
            forall|s2: int|
                0 <= s2 < s ==> param_fixed(
                    d.den(),
                    ParamId((#[trigger] l.stride_terms@[s2]).1 as nat),
                ),
        decreases l.stride_terms@.len() - s,
    {
        if !param_is_fixed(d, l.stride_terms[s].1) {
            return false;
        }
        s += 1;
    }
    proof {
        lemma_linear_fixed(*d, *l);
    }
    true
}

/// Every parameter `a` names, in its linear part or a word's index, is fixed.
fn affine_fixed(d: &DeploymentData, a: &AffineData) -> (r: bool)
    ensures
        r ==> aff_fixed(*d, a.den()),
{
    if !linear_fixed(d, &a.linear) {
        return false;
    }
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            w <= a.words@.len(),
            forall|w2: int| 0 <= w2 < w ==> lin_fixed(*d, (#[trigger] a.words@[w2]).1.index.den()),
        decreases a.words@.len() - w,
    {
        if !linear_fixed(d, &a.words[w].1.index) {
            return false;
        }
        w += 1;
    }
    proof {
        let ad = a.den();
        assert forall|w2: int| 0 <= w2 < ad.words.len() implies lin_fixed(
            *d,
            (#[trigger] ad.words[w2]).1.index,
        ) by {
            assert(ad.words[w2].1 == a.words@[w2].1.den());
        }
    }
    true
}

/// Every parameter of each bound is fixed.
fn bounds_fixed(d: &DeploymentData, bs: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> forall|k: int| 0 <= k < bs@.len() ==> lin_fixed(*d, (#[trigger] linears_den(bs@)[k])),
{
    let mut k: usize = 0;
    while k < bs.len()
        invariant
            k <= bs@.len(),
            forall|k2: int| 0 <= k2 < k ==> lin_fixed(*d, (#[trigger] bs@[k2]).den()),
        decreases bs@.len() - k,
    {
        if !linear_fixed(d, &bs[k]) {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|k2: int| 0 <= k2 < bs@.len() implies lin_fixed(
            *d,
            (#[trigger] linears_den(bs@)[k2]),
        ) by {
            assert(linears_den(bs@)[k2] == bs@[k2].den());
        }
    }
    true
}

/// Every parameter of each guard is fixed.
fn guards_fixed(d: &DeploymentData, gs: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> forall|k: int| 0 <= k < gs@.len() ==> aff_fixed(*d, (#[trigger] affines_den(gs@)[k])),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            forall|k2: int| 0 <= k2 < k ==> aff_fixed(*d, (#[trigger] gs@[k2]).den()),
        decreases gs@.len() - k,
    {
        if !affine_fixed(d, &gs[k]) {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|k2: int| 0 <= k2 < gs@.len() implies aff_fixed(
            *d,
            (#[trigger] affines_den(gs@)[k2]),
        ) by {
            assert(affines_den(gs@)[k2] == gs@[k2].den());
        }
    }
    true
}

/// A fact's part: bounds, guards and a value term, all of whose parameters are fixed, name only
/// fixed parameters.
proof fn lemma_part_fixed(
    d: DeploymentData,
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    value: Affine,
    p: ParamId,
)
    requires
        forall|k: int| 0 <= k < bounds.len() ==> lin_fixed(d, #[trigger] bounds[k]),
        forall|k: int| 0 <= k < guards.len() ==> aff_fixed(d, #[trigger] guards[k]),
        aff_fixed(d, value),
        (exists|k: int| 0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p)) || (
        exists|k: int| 0 <= k < guards.len() && affine_uses_param(#[trigger] guards[k], p))
            || affine_uses_param(value, p),
    ensures
        param_fixed(d.den(), p),
{
    if exists|k: int| 0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p) {
        let k = choose|k: int| 0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p);
        assert(lin_fixed(d, bounds[k]));
    } else if exists|k: int| 0 <= k < guards.len() && affine_uses_param(#[trigger] guards[k], p) {
        let k = choose|k: int| 0 <= k < guards.len() && affine_uses_param(#[trigger] guards[k], p);
        lemma_affine_fixed(d, guards[k], p);
    } else {
        lemma_affine_fixed(d, value, p);
    }
}

/// An affine term whose parameters are all fixed names only fixed parameters.
proof fn lemma_affine_fixed(d: DeploymentData, a: Affine, p: ParamId)
    requires
        aff_fixed(d, a),
        affine_uses_param(a, p),
    ensures
        param_fixed(d.den(), p),
{
    if !linear_uses_param(a.linear, p) {
        let w = choose|w: int|
            0 <= w < a.words.len() && linear_uses_param((#[trigger] a.words[w]).1.index, p);
        assert(lin_fixed(d, a.words[w].1.index));
    }
}

/// Every parameter fact `a` names is fixed (`assert_uses_param`, both families of an `Apart`
/// included).
fn assert_fixed(d: &DeploymentData, a: &AssertData) -> (r: bool)
    ensures
        r ==> forall|p: ParamId| #[trigger]
            assert_uses_param(a.den(), p) ==> param_fixed(d.den(), p),
{
    reveal(AssertData::den);
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { bounds, guards, conclusion, .. } => {
            if !(bounds_fixed(d, bounds) && guards_fixed(d, guards) && affine_fixed(
                d,
                conclusion,
            )) {
                return false;
            }
            proof {
                assert forall|p: ParamId| #[trigger]
                    assert_uses_param(a.den(), p) implies param_fixed(d.den(), p) by {
                    lemma_part_fixed(
                        *d,
                        linears_den(bounds@),
                        affines_den(guards@),
                        conclusion.den(),
                        p,
                    );
                }
            }
            true
        },
        AssertData::Distinct { bounds, guards, value, .. } => {
            if !(bounds_fixed(d, bounds) && guards_fixed(d, guards) && affine_fixed(d, value)) {
                return false;
            }
            proof {
                assert forall|p: ParamId| #[trigger]
                    assert_uses_param(a.den(), p) implies param_fixed(d.den(), p) by {
                    lemma_part_fixed(
                        *d,
                        linears_den(bounds@),
                        affines_den(guards@),
                        value.den(),
                        p,
                    );
                }
            }
            true
        },
        AssertData::Apart { left, right } => {
            if !(bounds_fixed(d, &left.bounds) && guards_fixed(d, &left.guards) && affine_fixed(
                d,
                &left.value,
            ) && bounds_fixed(d, &right.bounds) && guards_fixed(d, &right.guards) && affine_fixed(
                d,
                &right.value,
            )) {
                return false;
            }
            proof {
                reveal(family_uses_param);
                assert forall|p: ParamId| #[trigger]
                    assert_uses_param(a.den(), p) implies param_fixed(d.den(), p) by {
                    if family_uses_param(left.den(), p) {
                        lemma_part_fixed(
                            *d,
                            linears_den(left.bounds@),
                            affines_den(left.guards@),
                            left.value.den(),
                            p,
                        );
                    } else {
                        lemma_part_fixed(
                            *d,
                            linears_den(right.bounds@),
                            affines_den(right.guards@),
                            right.value.den(),
                            p,
                        );
                    }
                }
            }
            true
        },
    }
}

/// Entry fact `x` of plan `q`, an integer fact, names only fixed parameters.
spec fn entry_fixed(d: DeploymentData, q: int, x: int) -> bool {
    forall|p: ParamId| #[trigger]
        assert_uses_param(d.plans@[q].entry@[x].den(), p) ==> param_fixed(d.den(), p)
}

fn refuse_param(q: usize, x: usize) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_PARAM_NOT_FIXED,
        site: Site {
            plan: Some(q as u64),
            unit: None,
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values: vec![x as i64],
    }
}

/// **Every parameter an integer entry fact of any plan names is one value alike in every plan**, or
/// the refusal naming the plan and the fact.
pub fn check_entry_params_fixed(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> entry_params_fixed(d.den()),
{
    let n = d.plans.len();
    let mut q: usize = 0;
    while q < n
        invariant
            n == d.plans@.len(),
            q <= n,
            forall|q2: int, x: int|
                0 <= q2 < q && 0 <= x < d.plans@[q2].entry@.len() && !(
                d.plans@[q2].entry@[x].den() is Stores) ==> #[trigger] entry_fixed(*d, q2, x),
        decreases n - q,
    {
        let es = &d.plans[q].entry;
        count(steps, add_steps(es.len() as u64, 1));
        let mut x: usize = 0;
        while x < es.len()
            invariant
                n == d.plans@.len(),
                q < n,
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|q2: int, x2: int|
                    0 <= q2 < q && 0 <= x2 < d.plans@[q2].entry@.len() && !(
                    d.plans@[q2].entry@[x2].den() is Stores) ==> #[trigger] entry_fixed(*d, q2, x2),
                forall|x2: int|
                    0 <= x2 < x && !(es@[x2].den() is Stores) ==> #[trigger] entry_fixed(
                        *d,
                        q as int,
                        x2,
                    ),
            decreases es@.len() - x,
        {
            if !matches!(es[x], AssertData::Stores { .. }) {
                if !assert_fixed(d, &es[x]) {
                    return Err(refuse_param(q, x));
                }
                proof {
                    assert(entry_fixed(*d, q as int, x as int));
                }
            }
            proof {
                reveal(AssertData::den);
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        lemma_params_fixed(*d, d.den());
    }
    Ok(())
}

/// The data result gives the core statement, for `g` the deployment the data denotes.
proof fn lemma_params_fixed(d: DeploymentData, g: Deployment)
    requires
        g == d.den(),
        forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && !(
            d.plans@[q].entry@[x].den() is Stores) ==> #[trigger] entry_fixed(d, q, x),
    ensures
        entry_params_fixed(g),
{
    reveal(entry_params_fixed);
    reveal(PlanData::den);
    assert(g.plans.len() == d.plans@.len());
    assert forall|q: int, x: int, p: ParamId|
        0 <= q < g.plans.len() && 0 <= x < g.plans[q].entry.len() && !(
        g.plans[q].entry[x] is Stores) && #[trigger] assert_uses_param(
            g.plans[q].entry[x],
            p,
        ) implies param_fixed(g, p) by {
        let pd = d.plans@[q];
        assert(g.plans[q] == pd.den());
        assert(g.plans[q].entry == asserts_den(pd.entry@));
        assert(g.plans[q].entry[x] == pd.entry@[x].den());
        assert(entry_fixed(d, q, x));
    }
}

} // verus!

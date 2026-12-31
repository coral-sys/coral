//! **Words held at 0 must be held from below too** ([`without_floor`], [`in_plans`]). What a kernel
//! does with the 0 of a row after the live ones is shown by a step with fewer live items than it
//! has room for, and only if the word there is a 0. A contract that says `word <= 0` alone also
//! admits -1, which a kernel may skip where it does not skip 0. So the contract must say
//! `word >= 0` as well, of the same words, in the same event. `tests/zero_words.rs` and
//! `tests/llama/zero_words.rs` ask it of every served and small plan.
use coral_plan_ir::data::{
    AffineData, AssertData, ContractData, DeploymentData, LinearData, VarData, WordData,
};
use coral_plan_ir::terms::{affines_eq, kind_eq, linear_eq, linears_eq};
use coral_test_plans::contracts::runs_kernel;
use coral_spec::model::value::WordKindData;
use std::collections::BTreeSet;

/// `l` at the parameters `ints`; `None` where it reads anything else, or a parameter with no value.
fn value(l: &LinearData, ints: &[Option<i64>]) -> Option<i128> {
    let term = |(k, v): &(i64, VarData)| match v {
        VarData::Param(p) => ints
            .get(p.0 as usize)
            .copied()
            .flatten()
            .map(|x| i128::from(*k) * i128::from(x)),
        _ => None,
    };
    let sum: Option<i128> = l.terms.iter().map(term).sum();
    sum.filter(|_| l.stride_terms.is_empty())
        .map(|s| s + i128::from(l.constant))
}

/// The one word of `a` with its factor, and the rest of `a` at `ints`.
fn one_word<'a>(a: &'a AffineData, ints: &[Option<i64>]) -> Option<(&'a WordData, i128, i128)> {
    match a.words.as_slice() {
        [(k, w)] => value(&a.linear, ints).map(|l| (w, i128::from(*k), l)),
        _ => None,
    }
}

/// **The facts of `c` that hold a word at 0 and no lower bound of 0 beside them**, by event and
/// place, at the parameters `ints`: the fact's largest value is 0, the word is of a signed type,
/// and no fact of the same event says `word >= 0` over the same box. A lower bound under a guard
/// counts only where the first fact has the same guards.
pub fn without_floor(c: &ContractData, ints: &[Option<i64>]) -> Vec<(usize, usize)> {
    let mut open = vec![];
    for (e, event) in c.events.iter().enumerate() {
        for (f, fact) in event.int_pre.iter().enumerate() {
            let AssertData::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } = fact
            else {
                continue;
            };
            let Some((w, k, l)) = one_word(conclusion, ints) else {
                continue;
            };
            let signed = matches!(w.kind, WordKindData::I32 | WordKindData::I64);
            // `l - |k| w >= 0`: the word is at most `l / |k|`, rounded down.
            if k >= 0 || l.div_euclid(-k) != 0 || !signed {
                continue;
            }
            let floor = |other: &AssertData| match other {
                AssertData::AllHold {
                    bounds: n,
                    guards: g,
                    conclusion,
                    ..
                } => {
                    let from = one_word(conclusion, ints);
                    // `a x + b >= 0` with `a > 0` holds of no whole `x` below 0 exactly when
                    // `b < a`.
                    let zero = from.is_some_and(|(x, a, b)| {
                        let same = x.buffer == w.buffer
                            && kind_eq(&x.kind, &w.kind)
                            && linear_eq(&x.index, &w.index);
                        same && a > 0 && b < a
                    });
                    zero && linears_eq(n, bounds) && (g.is_empty() || affines_eq(g, guards))
                }
                _ => false,
            };
            if !event.int_pre.iter().any(floor) {
                open.push((e, f));
            }
        }
    }
    open
}

/// **[`without_floor`] of every contract of `d` that launches a kernel**, by name, in each plan
/// that runs it, with each parameter at the largest value of that plan's range; and how many were
/// asked.
///
/// # Errors
/// A unit names no contract.
pub fn in_plans(d: &DeploymentData) -> Result<(usize, Vec<String>), String> {
    let (mut open, mut seen) = (vec![], BTreeSet::new());
    for (q, plan) in d.plans.iter().enumerate() {
        let ints: Vec<Option<i64>> = plan
            .frame
            .params
            .iter()
            .map(|(_, most)| Some(*most))
            .collect();
        for u in &plan.units {
            let k = u.contract.0;
            let c = d
                .contracts
                .get(k as usize)
                .ok_or("a unit without a contract")?;
            if !runs_kernel(d, c) || !seen.insert((q, k)) {
                continue;
            }
            open.extend(without_floor(c, &ints).iter().map(|(e, f)| {
                format!(
                    "plan {q}, contract {k}, event {e}: fact {f} holds a word at 0 and none says that it is not below"
                )
            }));
        }
    }
    Ok((seen.len(), open))
}

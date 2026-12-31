//! **What a kernel is taken for is held as closely as its launch**: the words of its operator, the
//! ranges of its live counts, its number formats and the facts that it asks. In each of these two
//! units can differ whose launches are the same. So a layer that sees the last key places alone
//! does not get a kernel that sees them all, and a kernel does not get more rows than it is
//! declared for. The plans are built as a start builds them, with the origins that the planner
//! writes, and the kernels are the card's own.
use coral_test_plans::libraries::V4Library;
use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::libraries::{H100LmLibrary, LmLibrary};
use coral_device_h100::H100Kernels;
use coral_device_mi210::Mi210Kernels;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{AffineData, ArgData, ContractData, DeploymentData, VarData};
use coral_plan_ir::ids::{ContractIx, ParamIx, PlanIx};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_devices::declared::{other_meaning, DeclarationCheck, DeclaredVerdict};
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_server_startup::Application;
use coral_llama31_h100::H100;
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_gemma3_mi210::MI210_GEMMA3_PICTURES;
use coral_llama31_mi210::MI210;
use std::collections::{BTreeMap, BTreeSet};

#[path = "../support/as_started.rs"]
mod as_started;
use as_started::{deepseek_v4_whole, on_card, started};

/// The places of an attention's words `mask` and `window`: mask 1 sees each key place up to the
/// query's own, mask 2 the last `window` of those.
const MASK: usize = 4;
const WINDOW: usize = 5;

/// What the kernels of a target compute: how many attentions without a window and with one.
#[derive(Default)]
struct AttentionCounts {
    without: usize,
    with: usize,
}

/// What the declarations leave open: of a word of an operator or of a range, the kernels.
type Open = BTreeMap<String, BTreeSet<String>>;

/// Whether a launch of `c` is given parameter `p` of its plan, or has a grid by it.
fn is_given(c: &ContractData, p: ParamIx) -> bool {
    let by = |a: &AffineData| {
        a.linear
            .terms
            .iter()
            .any(|(_, v)| matches!(v, VarData::Param(x) if *x == p))
    };
    c.events.iter().flat_map(|e| &e.launches).any(|l| {
        l.grid.iter().any(by)
            || l.args.iter().any(|a| match a {
                ArgData::Ptr { offset, .. } => by(offset),
                ArgData::Scalar { value, .. } => by(value),
                ArgData::Null => false,
            })
    })
}

/// **Asks the declarations of each kernel and row that the plans run for one thing changed at a
/// time**, and gives what they leave open. Never open are a number format, a fact that the kernel
/// asks, and the range of a count that a launch is given.
///
/// # Errors
/// One of those three is open, or the right contract is not declared.
fn one_thing_changed<L: ServedLibrary>(
    d: &mut DeploymentData,
    origins: &[Option<OriginData>],
) -> Result<Open, String> {
    let (mut open, mut seen, mut wrong) = (Open::new(), BTreeSet::new(), vec![]);
    let (mut formats, mut facts, mut ranges) = (0, 0, 0);
    for q in 0..d.plans.len() {
        for u in 0..d.plans[q].units.len() {
            let c = d.plans[q].units[u].contract;
            let k = c.0 as usize;
            let Some(o) = &origins[k] else { continue };
            if !seen.insert((o.name.clone(), o.variant)) {
                continue;
            }
            let taken = |d: &DeploymentData| {
                let at = (PlanIx(q as u64), ContractIx(c.0));
                DeclarationCheck::<L>::of(d, origins).contract_verdict(at.0, at.1)
                    == DeclaredVerdict::Declared
            };
            if !taken(d) {
                return Err(format!(
                    "{}, variant {}: not declared as it is",
                    o.name, o.variant
                ));
            }
            for op in &o.ops {
                let row = *op as usize;
                for w in 0..d.policy.ops[row].attributes.len() {
                    let was = d.policy.ops[row].attributes[w];
                    d.policy.ops[row].attributes[w] = was + 1;
                    if taken(d) {
                        let what = format!("word {w} of {}", d.policy.ops[row].id);
                        open.entry(what).or_default().insert(o.name.clone());
                    }
                    d.policy.ops[row].attributes[w] = was;
                }
            }
            for (n, p) in o.params.iter().enumerate() {
                let was = d.plans[q].frame.params[p.0 as usize];
                d.plans[q].frame.params[p.0 as usize] = (was.0, i64::MAX);
                ranges += 1;
                if taken(d) {
                    let what = format!("the most of count {n}");
                    if is_given(&d.contracts[k], *p) {
                        wrong.push(format!("{}: {what}, which a launch is given", o.name));
                    }
                    open.entry(what).or_default().insert(o.name.clone());
                }
                d.plans[q].frame.params[p.0 as usize] = was;
            }
            for (_, to) in &o.codecs {
                let to = *to as usize;
                let was = d.policy.codecs[to].clone();
                for other in (0..d.policy.codecs.len()).filter(|r| *r != to) {
                    d.policy.codecs[to] = d.policy.codecs[other].clone();
                    formats += 1;
                    if taken(d) {
                        wrong.push(format!(
                            "{}: {} for {}",
                            o.name, d.policy.codecs[to].id, was.id
                        ));
                    }
                    d.policy.codecs[to] = was.clone();
                }
            }
            for e in 0..d.contracts[k].events.len() {
                for f in 0..d.contracts[k].events[e].int_pre.len() {
                    let was = d.contracts[k].events[e].int_pre.remove(f);
                    facts += 1;
                    if taken(d) {
                        wrong.push(format!("{}: without fact {f} of event {e}", o.name));
                    }
                    d.contracts[k].events[e].int_pre.insert(f, was);
                }
            }
        }
    }
    println!(
        "{} kernels and rows: {ranges} ranges, {formats} other formats, {facts} facts left out",
        seen.len()
    );
    if ranges == 0 || formats == 0 || facts == 0 {
        return Err("one of the three was asked of nothing".to_string());
    }
    if wrong.is_empty() {
        Ok(open)
    } else {
        Err(format!(
            "{} are taken: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(12)]
        ))
    }
}

/// Asks the declarations of each kernel of the plans for one thing changed: none of them is
/// declared with another window. `whole`: then verified startup of the plans too, as they are and
/// with each attention's sight another one, in the model and in the plans alike.
fn ask<L: ServedLibrary>(
    name: &str,
    mut model: ModelData,
    mut d: DeploymentData,
    origins: &[Option<OriginData>],
    whole: bool,
) -> Result<AttentionCounts, String> {
    for (what, kernels) in one_thing_changed::<L>(&mut d, origins)
        .map_err(|why| format!("one thing changed: {why}"))?
    {
        println!("{name}: {what} is open in {kernels:?}");
        if what.starts_with(&format!("word {WINDOW} of coral/attention")) {
            return Err(format!("{kernels:?}: declared with another window"));
        }
    }
    // What the attentions see that a kernel of the plans computes.
    let sees = |r: &RegisteredSpec| {
        r.id.starts_with("coral/attention")
            .then(|| (r.attributes[MASK], r.attributes[WINDOW]))
    };
    let used: BTreeSet<usize> = origins
        .iter()
        .flatten()
        .flat_map(|o| &o.ops)
        .map(|i| *i as usize)
        .collect();
    let all: BTreeSet<(u64, u64)> = used
        .iter()
        .filter_map(|i| d.policy.ops.get(*i).and_then(sees))
        .collect();
    let with = all.iter().filter(|a| a.0 == 2).count();
    let asked = AttentionCounts {
        without: all.len() - with,
        with,
    };
    if !whole {
        return Ok(asked);
    }
    if let Some(why) = verify_deployment::<L>(&model, &d, origins).err() {
        return Err(format!("the right plans: {why:?}"));
    }
    for was in all {
        // Every row with that sight, in the model and in the plans, where each GPU's part of an
        // attention has a row of its own.
        let rows = (model.ops.clone(), d.policy.ops.clone());
        for r in model
            .ops
            .iter_mut()
            .chain(&mut d.policy.ops)
            .filter(|r| sees(r) == Some(was))
        {
            (r.attributes[MASK], r.attributes[WINDOW]) = (2, was.1 + 512);
        }
        let said = verify_deployment::<L>(&model, &d, origins).err();
        (model.ops, d.policy.ops) = rows;
        let what = format!(
            "mask {} and window {} made a window of {}",
            was.0,
            was.1,
            was.1 + 512
        );
        println!("{name}: attention with {what}: {said:?}");
        if !matches!(&said, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause, .. }) if *cause == other_meaning())
        {
            return Err(format!("{what}: {said:?}"));
        }
    }
    Ok(asked)
}

/// [`ask`] of each of `those`, side by side; the plans of Llama, whose target has the card's own
/// name `card`, through the whole startup too. Left out is Gemma with images, whose kernels are
/// Gemma's (`served/declared_kernels.rs` asks each contract of it).
fn asked_on(card: &str, those: &[(&'static Application, String)]) -> AttentionCounts {
    let all: Vec<(String, Result<AttentionCounts, String>)> = std::thread::scope(|s| {
        let runs: Vec<_> = those
            .iter()
            .filter(|(t, _)| t.name != MI210_GEMMA3_PICTURES.name)
            .map(|(t, text)| {
                let run = s.spawn(move || {
                    let one = started(t, text)?;
                    let (model, d) = (model_of(one.model), deployment_of(one.plans.deployment));
                    let (origins, whole) = (origins_of(one.plans.origins), t.name == card);
                    match t.name {
                        n if n.starts_with("mi210") => {
                            ask::<LmLibrary<Mi210Kernels>>(n, model, d, &origins, whole)
                        }
                        n if n.contains("fp8") => {
                            ask::<Fp8Library<H100Kernels>>(n, model, d, &origins, whole)
                        }
                        n if n == H100_DEEPSEEK4.name || n == H100_DEEPSEEK4_DRAFTS.name => {
                            ask::<V4Library<H100Kernels>>(n, model, d, &origins, whole)
                        }
                        n => ask::<H100LmLibrary<H100Kernels>>(n, model, d, &origins, whole),
                    }
                });
                (t.name.to_string(), run)
            })
            .collect();
        runs.into_iter()
            .map(|(n, r)| (n, r.join().unwrap_or_else(|_| Err("a panic".to_string()))))
            .collect()
    });
    assert!(!all.is_empty(), "no target was asked");
    let wrong: Vec<String> = all
        .iter()
        .filter_map(|(n, r)| r.as_ref().err().map(|why| format!("{n}: {why}")))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    all.iter()
        .filter_map(|(_, r)| r.as_ref().ok())
        .fold(AttentionCounts::default(), |sum, a| AttentionCounts {
            without: sum.without + a.without,
            with: sum.with + a.with,
        })
}

/// **No kernel of the MI210 is declared with another meaning**: another window, another number
/// format, a longer range of a count that a launch is given, or a fact less than it asks. Gemma's
/// layers with a window are among them.
#[test]
fn a_unit_of_the_mi210_that_means_something_else_is_not_declared() -> Result<(), String> {
    let those = on_card(MI210.name)?;
    assert!(
        those.iter().any(|(t, _)| t.name == MI210.name),
        "Llama is not among them"
    );
    let asked = asked_on(MI210.name, &those);
    assert!(
        asked.with > 0 && asked.without > 0,
        "one of the two was never asked"
    );
    Ok(())
}

/// The same of the H100, whose served models have no attention with a window.
#[test]
fn a_unit_of_the_h100_that_means_something_else_is_not_declared() -> Result<(), String> {
    let those = on_card(H100.name)?;
    assert!(
        those.iter().any(|(t, _)| t.name == H100.name),
        "Llama is not among them"
    );
    assert!(
        asked_on(H100.name, &those).without > 0,
        "no attention was asked"
    );
    Ok(())
}

/// The same of all 43 layers of DeepSeek-V4. Its attentions are operators of its own.
#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn a_unit_of_deepseek_v4_whole_that_means_something_else_is_not_declared() {
    asked_on(H100.name, &deepseek_v4_whole());
}

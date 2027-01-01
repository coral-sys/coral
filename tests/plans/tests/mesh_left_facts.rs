//! **The integer facts that the programs of the mesh leave behind** (`int_post`): Llama 3.1 8B's
//! plans over eight ranks, with neighbouring units merged as they are served,
//! and unit by unit. Each kind once: the operator that makes the numbers, what the fact says of
//! them, how often, and what relies on it. A server goes on from such a fact without looking at the
//! numbers, so the program has to keep it whatever it is given.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
/// The target of Llama whose programs this lowering writes.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;

#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod llama_plans;

use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_llama31_tpu::Form;
use coral_planner_lm::merge::{merge, HowFar};
use coral_planner_lm::plan::Plans;
use llama_plans::{ClonePlans, PLANS};
use std::collections::{BTreeMap, BTreeSet};

/// The buffers whose words a fact speaks of.
fn spoken_of(f: &AssertWire) -> BTreeSet<BufferIxWire> {
    let mut all = BTreeSet::new();
    let mut of = |a: &AffineWire| all.extend(a.words.iter().map(|w| w.1.buffer));
    match f {
        AssertWire::AllHold {
            guards, conclusion, ..
        } => guards.iter().chain([conclusion]).for_each(&mut of),
        AssertWire::Distinct { guards, value, .. } => {
            guards.iter().chain([value]).for_each(&mut of);
        }
        AssertWire::Apart { left, right } => {
            for f in [left, right] {
                f.guards.iter().chain([&f.value]).for_each(&mut of);
            }
        }
        AssertWire::Stores { .. } => panic!("a launch leaves a stored value as a fact"),
    }
    all
}

/// What makes the numbers that lie in buffer `b` after a launch of `k`.
fn maker(d: &DeploymentWire, k: &ContractWire, b: BufferIxWire) -> String {
    let writes = |v: &ViewWire| v.cells.iter().any(|c| c.buffer == b);
    let made = k.outputs.iter().filter(|o| writes(&o.view));
    let made: BTreeSet<String> = made
        .map(|o| match &o.source {
            OperandWire::Body(n) => {
                let op = k.body[*n as usize].op as usize;
                let spec = &d.policy.ops[op];
                let kind = &d.reference_graph.kinds[op];
                format!("{} {:?} ({kind:?})", spec.id, spec.attributes)
            }
            other => format!("{other:?}"),
        })
        .collect();
    let written = k.events.iter().flat_map(|e| &e.writes).any(writes);
    match (made.is_empty(), written) {
        (false, _) => made.into_iter().collect::<Vec<_>>().join(" and "),
        (true, true) => "WRITTEN, AND NO OUTPUT SAYS IT".into(),
        (true, false) => "not written by the launch".into(),
    }
}

fn linear(l: &LinearWire) -> String {
    let mut s = l.constant.to_string();
    for (n, v) in &l.terms {
        s += &format!(" + {n} {v:?}");
    }
    for t in &l.stride_terms {
        s += &format!(" + stride {t:?}");
    }
    s
}

fn affine(a: &AffineWire) -> String {
    let mut s = linear(&a.linear);
    for (n, w) in &a.words {
        s += &format!(" + {n} x[{}]:{:?}", linear(&w.index), w.kind);
    }
    s
}

/// A fact in words, with `x` for its table.
fn says(f: &AssertWire) -> String {
    let list = |all: &[LinearWire]| all.iter().map(linear).collect::<Vec<_>>().join(", ");
    let many = |all: &[AffineWire]| all.iter().map(affine).collect::<Vec<_>>().join(", ");
    match f {
        AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } => {
            let (b, g) = (list(bounds), many(guards));
            format!("each of [{b}] where [{g}]: {} >= 0", affine(conclusion))
        }
        AssertWire::Distinct {
            bounds,
            guards,
            value,
            ..
        } => {
            let (b, g) = (list(bounds), many(guards));
            format!("no two alike of [{b}] where [{g}]: {}", affine(value))
        }
        other => format!("{other:?}"),
    }
}

/// A kind of fact.
#[derive(Default)]
struct Kind {
    /// How many facts, and by how many launches.
    facts: usize,
    launches: BTreeSet<(usize, usize)>,
    /// What relies on one, and how often.
    relied: BTreeMap<&'static str, usize>,
}

/// Every fact that a program of the plans leaves, by its maker and its words. Gives the kinds.
fn listed(what: &str, plans: &Plans) -> BTreeSet<String> {
    let d = &plans.deployment;
    let mut kinds: BTreeMap<String, Kind> = BTreeMap::new();
    let mut programs = 0;
    for (q, plan) in d.plans.iter().enumerate() {
        let mut key_of: BTreeMap<(u64, u64, u64), String> = BTreeMap::new();
        for (u, unit) in plan.units.iter().enumerate() {
            let k = &d.contracts[unit.contract.0 as usize];
            for (n, e) in k.events.iter().enumerate() {
                let on_chip = |l: &LaunchWire| {
                    let kind = &d.devices[l.device as usize].kind;
                    l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
                };
                if !e.launches.iter().any(on_chip) {
                    continue;
                }
                programs += 1;
                for (i, f) in e.int_post.iter().enumerate() {
                    let of: Vec<_> = spoken_of(f).into_iter().map(|b| maker(d, k, b)).collect();
                    let key = format!("{}: {}", of.join(" with "), says(f));
                    let kind = kinds.entry(key.clone()).or_default();
                    kind.facts += 1;
                    kind.launches.insert((q, u));
                    key_of.insert((u as u64, n as u64, i as u64), key);
                }
            }
        }
        let mut relies = |by: &'static str, s: &SrcWire| {
            let SrcWire::Post { unit, event, index } = s else {
                return;
            };
            if let Some(key) = key_of.get(&(*unit, *event, *index)) {
                let kind = kinds.get_mut(key).expect("it was listed");
                *kind.relied.entry(by).or_default() += 1;
            }
        };
        for unit in &plan.units {
            let k = &d.contracts[unit.contract.0 as usize];
            let copies = k.events.iter().flat_map(|e| &e.launches);
            let by = if copies.into_iter().any(|l| l.peer.is_some()) {
                "a copy"
            } else {
                "a later program"
            };
            let srcs = unit.int_srcs.iter().flat_map(|e| &e.srcs);
            srcs.for_each(|s| relies(by, s));
        }
        plan.exit_srcs
            .iter()
            .for_each(|s| relies("the plan's end", s));
        for ProofHintWire::Pieces { pieces, .. } in &plan.hints {
            let facts = pieces.iter().flat_map(|p| &p.facts);
            facts.for_each(|s| relies("a read's certificate", s));
        }
    }
    println!("LEFT {what}: {} kinds, {programs} programs", kinds.len());
    for (key, k) in &kinds {
        let (n, by) = (k.launches.len(), &k.relied);
        println!(
            "  {} facts of {n} launches, relied on by {by:?}: {key}",
            k.facts
        );
    }
    assert!(programs > 0, "{what}: nothing was asked");
    let unmade = |key: &&String| key.contains("NO OUTPUT") || key.contains("not written");
    let unmade: Vec<_> = kinds.keys().filter(unmade).collect();
    assert!(unmade.is_empty(), "{what}: {unmade:?}");
    kinds.into_keys().collect()
}

fn both(model: &str, plans: Plans, far: HowFar<'_>) {
    let single = listed(&format!("{model}, single"), &plans);
    let one = |all: &[LaunchWire], inside: &BTreeSet<_>| {
        as_one_launch(all, inside).expect("a unit has a launch")
    };
    let now = merge(plans, far, &one).unwrap_or_else(|e| panic!("not merged: {e:?}"));
    let merged = listed(&format!("{model}, merged"), &now.plans);
    assert!(merged.is_subset(&single), "merging made a fact");
    assert!(!merged.is_empty(), "no fact is left");
}

#[test]
fn llama_leaves_these_facts() {
    both("Llama", PLANS.clone_plans(), &Of::merging);
}

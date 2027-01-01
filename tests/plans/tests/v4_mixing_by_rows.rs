//! **DeepSeek-V4's plans for four H100s where the GPUs share the mixing by rows**, one size of a
//! step at a time: whether the builder makes the plan from the target's own contracts, and what
//! each check of the plan verifier says of it. One layer of each kind that the published model has,
//! at the published sizes; on a CPU, without a file.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_server_scheduling_policy::{WindowPoolSizing, Window};
use coral_deepseek4_h100::{plans, CLASSES, GPUS, H100_DEEPSEEK4, LONGEST, PAGE_ROWS};
use coral_deepseek4_h100_kernels::joins;
use coral_deepseek4_h100_kernels::mixing::{self, SHARED_FROM};
use coral_model_deepseek4::cards::one_value;
use coral_plan_schema::data::{DeploymentWire, SrcWire, TargetWire, UnitWire};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::pieces::unsourced;
use coral_plan_schema::planned::Placement;
use coral_test_plans::config;
use coral_test_plans::h100::placement;
use coral_test_plans::libraries::V4Library;
use coral_test_plans::v4_slice::one_of_each_kind;

#[path = "support/copy_plans.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "this file asks for the list of every check's answer alone"
)]
mod every_check;
use every_check::refusals;

/// The plan of a step of `class` alone, of one layer of each kind, or why there is none.
fn plan(class: BatchBucketWire) -> Result<(DeploymentWire, Vec<String>, Vec<u64>), String> {
    let target = &H100_DEEPSEEK4;
    let cut = || config(&one_of_each_kind().expect("the cut")).expect("JSON");
    let m = target.model.read(cut()).expect("the model");
    let most = target.config.world.max_pages.unwrap_or(0) * GPUS as u64;
    let steps = CLASSES.iter().map(|c| c.tokens).max().expect("a class") as u32;
    let load = WindowPoolSizing {
        request_slots: 32,
        places: LONGEST as u32,
        ahead: 1,
        batches: 1,
        steps,
        kept: 0,
    };
    let one = placement(most);
    let mut pages = vec![Window::sized(128, PAGE_ROWS as u32, load).pages.into(); m.stores.len()];
    pages[0] = most;
    let devices = (one.devices[0]..).take(GPUS).collect();
    let at = Placement {
        devices,
        rows_per_page: PAGE_ROWS,
        pages,
        ..one
    };
    let mut catalog = (target.catalog)();
    catalog
        .batch_buckets
        .iter_mut()
        .for_each(|c| c.buckets.retain(|c| *c == class));
    let mixing = one_value(&m.graph).mixing.iter().map(|n| n.0).collect();
    plans(cut(), &m, &catalog, &at).map(|mut p| (p.deployment, p.plans.remove(0).kernels, mixing))
}

/// How many units compute a node of `nodes`, and how many launches they have.
fn of_nodes(d: &DeploymentWire, nodes: &[u64]) -> (usize, usize) {
    let makes = |u: &&UnitWire| {
        u.binding
            .body_nodes
            .iter()
            .any(|n| nodes.contains(&n.base.0))
    };
    let units: Vec<_> = d.plans[0].units.iter().filter(makes).collect();
    let launches = |u: &UnitWire| {
        d.contracts[u.contract.0 as usize]
            .events
            .iter()
            .map(|e| e.launches.len())
            .sum()
    };
    (
        units.len(),
        units.iter().map(|u| -> usize { launches(u) }).sum(),
    )
}

/// The target's catalog drops an entry whose text has a fault, so it is asked here.
#[test]
fn no_contract_of_the_mixing_has_a_fault() {
    let all = joins::by_contract(&CLASSES)
        .into_iter()
        .chain(mixing::by_contract(&CLASSES));
    let faults: Vec<_> = all
        .filter_map(|(name, entries)| Some((name, entries.err()?)))
        .collect();
    println!("BUILT faults {faults:?}");
    for e in joins::by_contract(&CLASSES)
        .into_iter()
        .flat_map(|(_, e)| e.into_iter().flatten())
    {
        if e.id.contains("by_rows") {
            println!("BUILT entry {} {:?}", e.id, e.covers);
        }
    }
    assert_eq!(faults, []);
}

#[test]
fn every_size_has_a_plan_that_every_check_takes() {
    let mut bad = vec![];
    std::thread::scope(|s| {
        let asked: Vec<_> = CLASSES.iter().map(|c| (c, s.spawn(|| plan(*c)))).collect();
        for (class, made) in asked {
            let of = format!("{} rows of {}", class.tokens, class.requests);
            match made.join().expect("the builder") {
                Err(why) => {
                    println!(
                        "BUILT V4 {of}: NO PLAN {}",
                        why.chars().take(900).collect::<String>()
                    );
                    bad.push(of);
                }
                Ok((d, kernels, mixing)) => {
                    let p = &d.plans[0];
                    let leaning = p.hints.iter().flat_map(
                        |coral_plan_schema::data::ProofHintWire::Pieces { pieces, .. }| pieces,
                    );
                    let leaning = leaning
                        .filter(|p| matches!(p.facts[..], [SrcWire::Post { .. }]))
                        .count();
                    println!(
                        "BUILT V4 {of}: {} units, of the mixing {:?} units and launches, parameters {:?}, {leaning} pieces with a fact, unsourced {:?}",
                        p.units.len(),
                        of_nodes(&d, &mixing),
                        p.frame.params,
                        unsourced(p, &d.contracts).iter().take(6).collect::<Vec<_>>(),
                    );
                    let said = refusals::<V4Library>(&d);
                    let uploads = p.units.len() - kernels.len();
                    for no in &said {
                        println!("BUILT V4 {of} SAID {no:?}");
                        if let (None, [at, ..]) = (no.unit, &no.values[..]) {
                            println!(
                                "BUILT V4 {of}   the entry's {at}: {:?}",
                                p.entry.get(*at as usize)
                            );
                        }
                        let Some(u) = no.unit.map(|u| u as usize) else {
                            continue;
                        };
                        let b = &p.units[u].binding;
                        let names = |all: &[TargetWire]| {
                            let one = |t: &TargetWire| {
                                format!(
                                    "{}.{} ({}, {})",
                                    t.node.base.0,
                                    t.node.sub,
                                    t.group.linear.constant,
                                    t.index.linear.constant
                                )
                            };
                            all.iter().map(one).collect::<Vec<_>>().join(" ")
                        };
                        let near = u.checked_sub(uploads).and_then(|k| kernels.get(k));
                        println!("BUILT V4 {of}   unit {u} is about {near:?}, stream {}, waits {:?}, makes {:?}, reads {}, stores {}", p.units[u].stream.0, p.units[u].waits, b.body_nodes.iter().map(|n| (n.base.0, n.sub)).collect::<Vec<_>>(), names(&b.inputs), names(&b.outputs));
                    }
                    for r in unsourced(p, &d.contracts).iter().take(3) {
                        let Some(u) = r.unit else { continue };
                        let t = &p.units[u.0 as usize].binding.inputs[r.port as usize];
                        let port = &d.contracts[p.units[u.0 as usize].contract.0 as usize].inputs
                            [r.port as usize]
                            .view;
                        println!(
                            "BUILT V4 {of}   READS unit {} port {}: {}.{} op {} at {:?}",
                            u.0,
                            r.port,
                            t.node.base.0,
                            t.node.sub,
                            d.policy.ops
                                [d.reference_graph.nodes[t.node.base.0 as usize].op as usize]
                                .id,
                            port.cells[0]
                        );
                        for (x, w) in p.units.iter().enumerate() {
                            for (o, s) in w
                                .binding
                                .outputs
                                .iter()
                                .enumerate()
                                .filter(|(_, s)| s.node.base == t.node.base)
                            {
                                let v = &d.contracts[w.contract.0 as usize].outputs[o].view;
                                println!(
                                    "BUILT V4 {of}   STORED by unit {x} output {o} as {}.{} at {:?}",
                                    s.node.base.0, s.node.sub, v.cells[0]
                                );
                            }
                        }
                    }
                    if !said.is_empty() {
                        bad.push(of);
                    }
                }
            }
        }
    });
    assert_eq!(
        bad,
        Vec::<String>::new(),
        "sizes without a plan that is taken; shared from {SHARED_FROM} rows on"
    );
}

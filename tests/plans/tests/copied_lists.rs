//! **Every list of whole numbers that a call over several GPUs copies keeps the range that its
//! maker left, on every target with several GPUs**, and each unit that reads such a copy finds it
//! as the call left it. DeepSeek-V4's experts are the one list that a served target copies, to
//! compare the GPUs' choices: each is from 0 to 255 on every GPU. DeepSeek-V4 has a layer of each
//! make here; its whole plans have the same contracts at more layers. No card runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_gemma3_mi210::{MI210_GEMMA3, MI210_GEMMA3_PICTURES};
use coral_llama31_h100::H100_TWO;
use coral_llama31_mi210::{drafter::MI210_DRAFTER, MI210_TWO};
use coral_plan_ir::data::{DeploymentData, OperandData, ViewData};
use coral_plan_ir::terms::view_eq;
use coral_plan_dataflow::copied_facts::check_copied_lists;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_dataflow::values_src::check_between;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_server_startup::Application;
use coral_test_plans::libraries::{H100LmLibrary, LmLibrary, V4Library};
use std::collections::BTreeMap;
use vstd::prelude::Ghost;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the list of targets")]
mod as_started;

/// What was seen of one target.
#[derive(Debug, Default, PartialEq, Eq)]
struct Seen {
    /// Units with a call on several GPUs, and those of them that name no output: a plan of a
    /// drafter states no value.
    calls: usize,
    silent: usize,
    /// The copied lists by their contract and range, and how many units read one of them.
    ranges: BTreeMap<(String, i64, i64), usize>,
    readers: usize,
}

/// The units that read the list `v` behind unit `c` before another unit stores there, each held to
/// finding it as `c` left it.
fn readers(d: &DeploymentData, q: usize, c: usize, v: &ViewData) -> usize {
    let us = &d.plans[q].units;
    let of = |u: usize| &d.contracts[us[u].contract.0 as usize];
    let again = |u: &usize| {
        of(*u)
            .outputs
            .iter()
            .any(|o| o.view.cells[0].buffer.0 == v.cells[0].buffer.0)
    };
    let end = (c + 1..us.len()).find(again).unwrap_or(us.len());
    let mut n = 0;
    for (r, reader) in us.iter().enumerate().take(end).skip(c + 1) {
        for (p, port) in of(r).inputs.iter().enumerate() {
            let read = ViewData {
                write_units: v.write_units.clone(),
                ..port.view.clone()
            };
            if view_eq(&read, v) {
                let name = &reader.binding.inputs[p];
                check_between(d, q, (c + 1, r), &port.view, name, (Some(r), p), &mut 0)
                    .unwrap_or_else(|e| panic!("plan {q}, unit {r}: {e:?}"));
                n += 1;
            }
        }
    }
    n
}

fn seen<L: ServedLibrary>(target: &Application, config: &str) -> Seen {
    let made = as_started::started(target, config).expect("the plans");
    let names = origins_of(made.plans.origins);
    let d = deployment_of(made.plans.deployment);
    let formats = L::formats(&d).expect("the formats");
    let mut n = Seen::default();
    for u in d.plans.iter().flat_map(|p| &p.units) {
        let k = &d.contracts[u.contract.0 as usize];
        if k.events.iter().any(|e| e.launches.len() > 1) {
            n.calls += 1;
            n.silent += usize::from(k.outputs.is_empty());
        }
    }
    let from = std::time::Instant::now();
    let ranges = check_copied_lists(&d, &formats, Ghost::assume_new(), &mut 0)
        .unwrap_or_else(|e| panic!("{}: {e:?}", target.name));
    let took = from.elapsed();
    for r in &ranges {
        let c = d.plans[r.plan].units[r.unit].contract.0 as usize;
        let name = names[c].as_ref().expect("a declared contract").name.clone();
        assert!(matches!(
            d.contracts[c].outputs[r.output].source,
            OperandData::Input(_)
        ));
        *n.ranges.entry((name, r.low, r.high)).or_default() += 1;
        n.readers += readers(&d, r.plan, r.unit, &d.contracts[c].outputs[r.output].view);
    }
    println!(
        "{} on {} GPUs, checked in {took:?}: {n:?}",
        target.name, target.config.world.devices
    );
    assert!(
        n.calls > 0,
        "{}: no call on several GPUs was seen",
        target.name
    );
    n
}

/// The lists that a target copies: how many, of which contract, and the least and the largest
/// number that each may have.
fn experts(
    copies: usize,
    contract: &str,
    least: i64,
    most: i64,
) -> BTreeMap<(String, i64, i64), usize> {
    BTreeMap::from([((contract.into(), least, most), copies)])
}

/// How a target's plans are asked: with the library of its server.
type Ask = fn(&Application, &str) -> Seen;

/// Each target on several GPUs, with its library, how many copied lists it has and how many units
/// read one. `coral serve` lists the first five. Each of DeepSeek-V4's GPUs chooses its experts
/// itself, and their lists are copied to be compared: two layers here choose, at eight step sizes,
/// so sixteen calls, each to four GPUs. No unit reads a copy: the count of what differs is made in
/// the same call. The drafter's plans copy a list too and state no value, so it is not asked.
const ASKED: [(&Application, Ask, usize, usize); 7] = [
    (&MI210_TWO, seen::<LmLibrary>, 0, 0),
    (&MI210_DRAFTER, seen::<LmLibrary>, 0, 0),
    (&MI210_GEMMA3, seen::<LmLibrary>, 0, 0),
    (&MI210_GEMMA3_PICTURES, seen::<LmLibrary>, 0, 0),
    (&H100_DEEPSEEK4_DRAFTS, seen::<V4Library>, 64, 0),
    (&H100_DEEPSEEK4, seen::<V4Library>, 64, 0),
    (&H100_TWO, seen::<H100LmLibrary>, 0, 0),
];

/// Every target on several GPUs passes, and what each copies is counted. The targets are those of
/// the list of all: one that is new and is not asked here fails this.
#[test]
fn every_target_on_several_gpus_keeps_its_ranges() {
    let listed: Vec<_> = as_started::TARGETS
        .iter()
        .filter(|(t, _)| t.config.world.devices > 1)
        .collect();
    let mut names: Vec<_> = listed.iter().map(|(t, _)| t.name).collect();
    let mut asked: Vec<_> = ASKED.iter().map(|(t, ..)| t.name).collect();
    names.sort_unstable();
    asked.sort_unstable();
    assert_eq!(names, asked);
    std::thread::scope(|s| {
        for (t, ask, lists, readers) in ASKED {
            let (_, text) = listed
                .iter()
                .find(|(l, _)| l.name == t.name)
                .expect("listed");
            s.spawn(move || {
                let n = ask(t, &as_started::quick(text).expect("its config.json"));
                let ranges = if lists == 0 {
                    BTreeMap::new()
                } else {
                    experts(lists, "one_list_alike", 0, 255)
                };
                assert_eq!((n.ranges, n.readers), (ranges, readers), "{}", t.name);
            });
        }
    });
}

/// The served plans with every layer: the slices above have the same contracts, and this counts
/// them all.
#[test]
#[ignore = "building DeepSeek-V4's plans with all its layers takes over a minute"]
fn all_of_deepseek_v4s_layers_keep_the_range() {
    let whole = as_started::deepseek_v4_whole();
    let (t, config) = whole
        .iter()
        .find(|(t, _)| t.name == H100_DEEPSEEK4_DRAFTS.name)
        .expect("the served target");
    let n = seen::<V4Library>(t, config);
    assert_eq!(n.ranges, experts(1_280, "lists_alike", 0, 255));
}

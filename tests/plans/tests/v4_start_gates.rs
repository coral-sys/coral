//! **Every check that a start makes of DeepSeek-V4's plans on the mesh alone**, behind the plan
//! verifier (`v4_target`): verified startup's checks of the plans (`support/opens.rs`), the writers
//! of a step's tables (`support/written.rs`), the points that are still evaluated, the pages that a
//! store sets aside, and the plans that would carry a chat's pages to the host's memory and back.
//! The plans are the target's own, of both step sizes, a unit an operator and merged as far as they
//! go. No program, no weight and no device is behind a yes here.
//!
//! One layer of each kind, and all 43 behind `--ignored`, for their time. Each answer is printed by
//! its gate, so that one run names all that stands in the way.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "support/asks.rs"]
#[macro_use]
#[allow(
    dead_code,
    unused_macros,
    reason = "each program asks its own part of it"
)]
mod asks;
#[path = "support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;
#[path = "support/opens.rs"]
mod opens;
#[path = "support/own_queue.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod own_queue;
#[path = "support/reserved_pages.rs"]
mod reserved_pages;
#[path = "support/v4_blocks.rs"]
mod v4_blocks;
#[path = "support/v4_eight_stand_ins.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod v4_eight_stand_ins;
#[path = "support/v4_mesh_plans.rs"]
mod v4_mesh_plans;
#[path = "support/verified_parts.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod verified_parts;
#[path = "support/written.rs"]
mod written;

use coral_decode_rules::token::sample_one::SampleOne;
use coral_deepseek4_h100_session::H100DeepSeek4;
use coral_deepseek4_tpu::{tpu_deepseek4, PAGES};
use coral_device_tpu::{TpuKernels, V6e};
use coral_format_tensor::lists::Fp4ExpertCodecPositions;
use coral_kernel_host::weights::{fp4_weight_kernels, Fp4WeightKernels};
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_plan_ir::plugin::Plugins;
use coral_plan_devices::declared::{DeclarationCheck, DeclaredVerdict};
use coral_plan_ir::ids::PlanIx;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations, NamesKernels, PartAsked};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_schema::token_step::TokenModel;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_planner_lm::plan::PlanRole;
use coral_rewrite_deepseek4::lists::{V4MeshHeld, V4MeshLaws, V4MeshOperators};
use coral_runtime_execution::session::opened::weight_limits::limited_weights;
use coral_runtime_runner::host_memory::host_memory;
use coral_runtime_runner::host_units::open_host_units;
use coral_runtime_serving::{Cons, RootPicks};
use coral_simulated_backend::backend::CpuBackend;
use coral_test_plans::libraries::V4Codecs;
use coral_test_plans::made_up::{self, Kernels};
use coral_test_plans::read::{checked, ReadPlans};
use coral_server_startup::{load_held, LoadTakes};
use coral_test_plans::start::{check_points, load_takes, points_allowed};
use std::collections::BTreeSet;
use std::time::Instant;
use v4_eight_stand_ins::V4MeshLibrary;
use v4_mesh_plans::{built, model, Of};

/// The token rule of V4's root on the mesh.
type Rule = SampleOne<V4MeshOperators, V4MeshHeld>;

/// What is said of the plans, each line by its gate.
struct Gates {
    name: String,
    refused: Vec<String>,
}

impl Gates {
    /// The answer of gate `gate`, and how long it took: the words of its refusals, none if it
    /// takes the plans.
    fn ask(&mut self, gate: &str, of: impl FnOnce() -> Vec<String>) {
        let from = Instant::now();
        let said = of();
        println!(
            "GATE {}, {gate}: {} refusals, {:.1} s",
            self.name,
            said.len(),
            from.elapsed().as_secs_f64()
        );
        for why in said {
            println!("STOP {}, {gate}: {why}", self.name);
            self.refused.push(format!("{gate}: {why}"));
        }
    }
}

/// What the writer of plan `q`'s tables says: that it has no column for a word, or what is broken
/// by the blocks that it writes, of the facts that a server asks of each (`support/v4_blocks.rs`).
fn writer(p: &ReadPlans, (q, class): (usize, BatchBucketWire)) -> Vec<String> {
    let late = asks::asks::<V4MeshLibrary, V4Codecs>(p, &[q]);
    println!(
        "WRITER plan {q}: behind its words: {:?}",
        late.map(|all| all[0].1)
    );
    let pages = PAGES.map(|n| n as u32);
    let asked = v4_blocks::asked::<V4MeshLibrary, V4Codecs>;
    match asked(&p.deployment, q, class, &pages, 400) {
        Ok(mut x) => {
            x.took.sort_unstable();
            println!(
                "WRITER plan {q}: {} facts asked of a block; {} blocks, in the middle {:?}, at the \
                 longest {:?}; not the pages for {} records, no room for {}; {} words changed, \
                 {} of them unseen",
                x.facts,
                x.asked,
                x.took.get(x.took.len() / 2),
                x.took.last(),
                x.no_pages,
                x.no_room.0,
                x.changed.0,
                x.changed.1.len()
            );
            let unseen = x.changed.1.into_iter().map(|w| format!("no fact sees {w}"));
            let room = x.no_room.1.map(|w| format!("no room: {w}"));
            x.broken.into_iter().chain(unseen).chain(room).collect()
        }
        Err(e) => vec![e],
    }
}

/// The library with made-up kernels, for what asks a deployment whose contracts are declared.
type Made = Plugins<
    V4MeshOperators,
    V4MeshLaws,
    V4Codecs,
    Cons<Rule, ()>,
    <H100DeepSeek4 as RootPicks>::Stores,
    Kernels,
>;

/// The library of V4's root on the mesh, with the kernels `K`.
type With<K> = Plugins<
    V4MeshOperators,
    V4MeshLaws,
    V4Codecs,
    Cons<Rule, ()>,
    <H100DeepSeek4 as RootPicks>::Stores,
    K,
>;

/// The mesh's own kernels, with a program for every merged unit: the made-up one of the stand-ins
/// (`whole_steps`). So a yes says that a merged unit is the join of parts that the mesh's kernels
/// declare, and nothing of a program.
struct WithPrograms;

impl KernelDeclarations for WithPrograms {
    fn target() -> &'static str {
        TpuKernels::<V6e>::target()
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        TpuKernels::<V6e>::declared(name, row, args)
    }

    fn program(_: &[PartAsked], _: &[bool]) -> Option<Vec<u8>> {
        Some(vec![7; 32])
    }
}

/// Each contract that no kernel of `L` declares as the planner says where it comes from, with the
/// kernel that it names; a merged one is the join of its parts there.
fn undeclared<L: NamesKernels + Send + Sync + 'static>(p: &ReadPlans) -> Vec<String> {
    let d = &p.deployment;
    let origins = origins_of(p.built.origins.clone());
    let check = DeclarationCheck::<L>::of(d, &origins);
    let (mut asked, mut said, mut all) = (BTreeSet::new(), vec![], 0);
    for (q, plan) in d.plans.iter().enumerate() {
        for (u, unit) in plan.units.iter().enumerate() {
            if !asked.insert((q, unit.contract.0)) {
                continue;
            }
            all += 1;
            let verdict = check.contract_verdict(PlanIx(q as u64), unit.contract);
            if let DeclaredVerdict::Lacks(why) = verdict {
                let of = p.built.origins[unit.contract.0 as usize].as_ref();
                let name = of.map_or("no origin", |o| &o.name);
                said.push(format!("plan {q} unit {u}, {name}: {why:?}"));
            }
        }
    }
    println!(
        "DECLARED {} of {all} contracts of the plans",
        all - said.len()
    );
    for why in said.iter().skip(12) {
        println!("UNDECLARED {why}");
    }
    said.truncate(12);
    said
}

/// The host's own kernels of V4's root on the mesh.
type HostKernel = Fp4WeightKernels<V4MeshHeld, Fp4ExpertCodecPositions>;

/// What the host does in each plan, as a session opens it: a read of its own, or a kernel of the
/// root, for every unit that runs on a host.
fn host_units(m: &TokenModel, d: &DeploymentData) -> Vec<String> {
    let model = model_of(m.reference.data.clone());
    let v = match made_up::verified::<Made>(&model, d) {
        Ok(v) => v,
        Err(e) => return vec![e],
    };
    let hosts = (0..).zip(&d.devices);
    let hosts: Vec<u64> = hosts
        .filter(|(_, x)| matches!(x.kind, DeviceKindData::Host))
        .map(|(h, _)| h)
        .collect();
    let k: HostKernel = fp4_weight_kernels();
    let mut said = vec![];
    for (q, h) in (0..d.plans.len()).flat_map(|q| hosts.iter().map(move |h| (q, *h))) {
        if let Err(e) = open_host_units::<_, CpuBackend, _, _>(&k, &v, q, h) {
            said.push(format!("plan {q}, host {h}: {e:?}"));
        }
    }
    println!("HOSTS {hosts:?} of {} plans", d.plans.len());
    said
}

/// What a load takes of the host's memory beside the checkpoint's files, as a start of this card
/// adds it up before it reads a weight; and the load plan's whole frame, which a card would be
/// asked for that does not say what its driver holds. Told, and not held against a host.
fn load_memory(m: &TokenModel, p: &ReadPlans, d: &DeploymentData) -> Result<(), String> {
    let of_load = p.plans.iter().position(|o| o.role == PlanRole::Load);
    let q = of_load.ok_or("no plan loads")?;
    let most: Vec<i64> = d.plans[q].frame.params.iter().map(|x| x.1).collect();
    let whole = host_memory(d, q, &most).map_err(|_| "the frame cannot be added up")?;
    println!(
        "HOST MEMORY of the load plan's frame: {} bytes, {} pieces",
        whole.total,
        whole.pieces.len()
    );
    // The mesh is the plans' second device, behind the host.
    let mesh = [1];
    let weights = &m.reference.data.weights;
    let takes = load_takes(&p.built, &most, &mesh, weights, (&[], 0))?;
    let holds = tpu_deepseek4().card.load_holds;
    let holds = holds.ok_or("the card does not say what its driver holds")?;
    let held = load_held(&p.built.deployment, &p.built.uses()?, &most, &mesh, holds)?;
    let takes = LoadTakes {
        held: Some(held),
        ..takes
    };
    println!(
        "HOST MEMORY beside the checkpoint's files: {:?} bytes at once, {held} of them held",
        takes.at_once(&[])?
    );
    Ok(())
}

/// The weights whose numbers an operator limits, as a start lists them before it reads one.
fn limited(m: &TokenModel, d: &DeploymentData) -> Vec<String> {
    let model = model_of(m.reference.data.clone());
    match limited_weights::<V4MeshOperators>(&model, d) {
        Ok(list) => {
            println!("LIMITED {} weights", list.len());
            vec![]
        }
        Err(e) => vec![format!("{e:?}")],
    }
}

/// The plan verifier's word, which each start asks first.
fn verified(m: &TokenModel, d: &DeploymentData) -> Vec<String> {
    let said = verify_plan::<V4MeshLibrary>(&model_of(m.reference.data.clone()), d).err();
    said.iter().map(|e| format!("{e:?}")).collect()
}

fn gates(of: Of) -> Vec<String> {
    let m = model(of.whole);
    let name = format!(
        "{} layers, {}",
        if of.whole { 43 } else { 3 },
        if of.merged {
            "merged"
        } else {
            "a unit an operator"
        }
    );
    let mut all = Gates {
        name,
        refused: vec![],
    };
    let from = Instant::now();
    let p = ReadPlans::from(built(&m, of));
    println!(
        "PLANS {}: {:.1} s, {:?} units",
        all.name,
        from.elapsed().as_secs_f64(),
        p.plans
            .iter()
            .map(|o| format!("{:?}", o.role))
            .zip(p.deployment.plans.iter().map(|x| x.units.len()))
            .collect::<Vec<_>>()
    );
    let d = &p.deployment;
    all.ask("the plan verifier", || verified(&m, d));
    all.ask("verified startup's checks of the plans", || {
        opens::refusals::<V4MeshLibrary, Rule, _>(&p, d).unwrap_or_else(|e| vec![e])
    });
    all.ask("the mesh's own kernels declare each part", || {
        undeclared::<With<WithPrograms>>(&p)
    });
    // A merged unit needs a program of the mesh's table besides, and none of V4 is there yet.
    let lacking = undeclared::<With<TpuKernels<V6e>>>(&p);
    println!("PROGRAMS lacking: {lacking:?}");
    all.ask("the host's units", || host_units(&m, d));
    all.ask("the weights that an operator limits", || limited(&m, d));
    all.ask("the host's memory for a load", || {
        load_memory(&m, &p, d).err().into_iter().collect()
    });
    for (q, o) in p.plans.iter().enumerate() {
        if let PlanRole::Serving(c) = &o.role {
            let gate = format!("the writer of {} rows", c.tokens);
            all.ask(&gate, || writer(&p, (q, *c)));
        }
    }
    all.ask("a load names no rows of a chat", || {
        let named = asks::named(&p.built, d, |r| *r == PlanRole::Load);
        (named != [false])
            .then(|| format!("{named:?}"))
            .into_iter()
            .collect()
    });
    all.ask("the points that are evaluated", || {
        println!("POINTS {:?}", check_points(&p.built, u64::MAX));
        let said = check_points(&p.built, points_allowed(&p.built)).err();
        said.into_iter().collect()
    });
    all.ask("the pages set aside", || {
        let asked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            reserved_pages::sets_nothing_aside(&p);
        }));
        asked
            .err()
            .map(|_| "its words are above".into())
            .into_iter()
            .collect()
    });
    all.refused
}

/// A start takes the plans, but for what `known` names.
fn takes(of: Of) {
    let refused = gates(of);
    assert!(refused.is_empty(), "{refused:#?}");
}

#[test]
fn a_start_takes_a_unit_an_operator() {
    takes(Of {
        whole: false,
        merged: false,
    });
}

#[test]
fn a_start_takes_the_step_as_one_program() {
    takes(Of {
        whole: false,
        merged: true,
    });
}

#[test]
#[ignore = "all 43 layers: minutes"]
fn a_start_takes_all_layers_as_one_program() {
    takes(Of {
        whole: true,
        merged: true,
    });
}

/// **The plans that carry a chat's pages to the host's memory and back**: the target has no such
/// memory, so a start has none of them; what stands in their way is said all the same.
#[test]
fn the_plans_that_copy_pages_are_told() {
    let m = model(false);
    let mut p = built(
        &m,
        Of {
            whole: false,
            merged: true,
        },
    );
    assert_eq!(asks::copies(&p), 0, "a start has plans that copy");
    if let Err(why) = asks::copied(&mut p) {
        println!("COPIES none can be made: {why:?}");
        return;
    }
    let d = checked(&p.deployment);
    println!(
        "COPIES {} plans, the verifier: {:?}",
        asks::copies(&p),
        verified(&m, &d)
    );
    println!(
        "COPIES as a session picks them: {:?}",
        copy_plans::offload_plans_of::<V4MeshLibrary>(&p, &d).map(|t| format!("{t:?}"))
    );
}

//! **The small DeepSeek's plans over eight ranks with one program a step**: the plan check of a
//! start takes them, and the check of the programs' data does. No chip is opened here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_fit::plans::{check_moves, check_plans, find_cut_inside};
use coral_plan_schema::data::{DeploymentWire, DeviceKindWire, LaunchWire};
use coral_plan_schema::program::{ElementWire, ProgramPlaceWire::OnChip, ProgramWire};
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_runtime_serving::LibraryOf;
use coral_tpu_sim::chips::{EmittedPrograms, SimulatedMesh};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_tpu_sim::deepseek::{DeepSeekInRanks, WholeDeepSeek, POOL_SHAPE, STEPS};
use coral_tpu_sim::root::SmallRoot;
use coral_tpu_sim::small::SmallModel;
use coral_tpu_sim::texts::{all_of, plans, Emitted};

/// What a start of `M` checks its plans against.
type Library<M> = LibraryOf<SmallRoot<SimulatedMesh<EmittedPrograms, M>, M>>;

/// How many programs each plan launches on the mesh.
fn programs(d: &DeploymentWire) -> Vec<usize> {
    let on_the_mesh = |l: &&LaunchWire| {
        let kind = &d.devices[l.device as usize].kind;
        l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
    };
    let of = |units: &[coral_plan_schema::data::UnitWire]| {
        let own = units.iter().map(|u| &d.contracts[u.contract.0 as usize]);
        let launches = own.flat_map(|c| &c.events).flat_map(|e| &e.launches);
        launches.filter(on_the_mesh).count()
    };
    d.plans.iter().map(|p| of(&p.units)).collect()
}

/// Holds that the plan check takes the plans of `M`. The texts are made first, so that the plans
/// and the table name the same digests, whatever another test makes meanwhile.
fn taken<M: SmallModel>() -> Vec<usize> {
    assert!(!all_of::<M>().is_empty(), "no texts");
    let p = plans::<M>();
    let programs = programs(&p.deployment);
    println!("{}: {programs:?} programs a plan", M::NAME);
    let (model, d) = (
        model_of(M::model().reference.data),
        deployment_of(p.deployment),
    );
    let why = verify_deployment::<Library<M>>(&model, &d, &origins_of(p.origins)).err();
    assert!(why.is_none(), "{}: {why:?}", M::NAME);
    programs
}

/// **The plan check takes the plans**, two of each size: the one that samples, and behind all of
/// those the greedy one. A step in which each row gives a token is one program; one that takes
/// prompts is two, since the head has other items.
#[test]
fn a_step_is_one_program_or_two() {
    let (single, whole) = (taken::<DeepSeekInRanks>(), taken::<WholeDeepSeek>());
    // Between the two lie the plans that launch nothing on the mesh.
    let steps = |all: &[usize]| all.iter().copied().filter(|n| *n > 0).collect::<Vec<_>>();
    let (single, whole) = (steps(&single), steps(&whole));
    assert_eq!(single.len(), 2 * STEPS.len());
    assert!(single.iter().all(|n| *n > 30), "{single:?}");
    let of = |s: &BatchBucketWire| if s.requests == s.tokens { 1 } else { 2 };
    let want: Vec<usize> = STEPS.iter().chain(STEPS).map(of).collect();
    assert_eq!(whole, want);
}

/// **The check of the programs' data takes what the emitter says of its programs**: the three
/// questions that the start asks, in its order.
#[test]
fn the_check_of_the_data_takes_the_programs() {
    let texts = all_of::<WholeDeepSeek>();
    let p = plans::<WholeDeepSeek>();
    let d = deployment_of(p.deployment);
    let data: Vec<&ProgramWire> = texts.iter().map(|p| &p.wire).collect();
    assert_eq!(find_cut_inside(&data), None);
    let moves = check_moves(&d, &data);
    assert!(moves.is_ok(), "moves: {moves:?}");
    let launches = check_plans(&d, &data);
    println!("{} programs, launches held: {launches:?}", texts.len());
    assert!(launches.is_ok_and(|n| n > 0));
}

/// Every program that has a layer gives back its pools in place, as whole numbers, a chip its own
/// part of each, and none is called a copy of another chip's. With `CORAL_MESH_TEXTS` set to a
/// folder it gets the texts.
#[test]
fn a_step_gives_back_three_pools_in_place() {
    let on_chip_0 = |p: &Emitted| {
        let own = p.wire.gives.iter().filter(|g| g.array.place == OnChip(0));
        own.cloned().collect::<Vec<_>>()
    };
    let folder = std::env::var_os("CORAL_MESH_TEXTS");
    let mut steps = 0;
    for p in all_of::<WholeDeepSeek>() {
        if let Some(folder) = &folder {
            let at = std::path::Path::new(folder).join(format!("{}.mlir", p.name));
            std::fs::write(at, &p.text).expect("a folder for the texts");
        }
        let own = on_chip_0(p);
        let pools: Vec<usize> = (0..own.len())
            .filter(|at| own[*at].array.shape == POOL_SHAPE)
            .collect();
        println!(
            "{}: {} results a chip, pools at {pools:?}, copies {:?}",
            p.name,
            own.len(),
            p.copies
        );
        for at in &pools {
            assert_eq!(own[*at].array.element, ElementWire::U16);
            assert!(!p.copies.contains(at), "{}: pool {at}", p.name);
        }
        if !pools.is_empty() {
            assert_eq!(pools.len(), 3, "{}", p.name);
            steps += 1;
        }
    }
    // Four steps of answers with either head inside, and six whose head is a program of its own.
    assert_eq!(steps, 14, "texts that store");
}

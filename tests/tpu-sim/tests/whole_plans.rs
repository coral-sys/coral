//! **The small Llama's plans with one program a step**: the plan check of a start takes them, and
//! every program has its text. No chip is opened here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::data::{DeviceKindWire, LaunchWire};
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_planner_lm::plan::Plans;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_runtime_serving::LibraryOf;
use coral_tpu_sim::chips::{EmittedPrograms, SimulatedMesh};
use coral_tpu_sim::root::SmallRoot;
use coral_tpu_sim::small::{MergedInRanks, SmallModel, WholeInRanks};
use coral_tpu_sim::texts::{all_of, plans};

/// What a start of `M` checks its plans against.
type Library<M> = LibraryOf<SmallRoot<SimulatedMesh<EmittedPrograms, M>, M>>;

/// Holds that the plan check takes the plans of `M`, and gives the units of each plan.
fn taken<M: SmallModel>() -> Vec<usize> {
    let p = plans::<M>();
    let units: Vec<usize> = p.deployment.plans.iter().map(|q| q.units.len()).collect();
    let events = p.deployment.contracts.iter().flat_map(|c| &c.events);
    let launches: Vec<&LaunchWire> = events.flat_map(|e| &e.launches).collect();
    let joined = |o: &&Option<DeclarationOriginWire>| o.as_ref().is_some_and(|o| o.join.is_some());
    println!(
        "{}: {units:?} units a plan, {} contracts with {} launches, {} of them merged",
        M::NAME,
        p.deployment.contracts.len(),
        launches.len(),
        p.origins.iter().filter(joined).count()
    );
    let (model, d) = (
        model_of(M::model().reference.data),
        deployment_of(p.deployment),
    );
    let why = verify_deployment::<Library<M>>(&model, &d, &origins_of(p.origins)).err();
    assert!(why.is_none(), "{}: {why:?}", M::NAME);
    units
}

/// **A step of answers is one program**: its plan launches one, where the form with a program a
/// layer launches several, and all other plans are the same in both.
#[test]
fn a_step_of_answers_is_one_program() {
    let (layers, whole) = (taken::<MergedInRanks>(), taken::<WholeInRanks>());
    assert!(
        whole[0] < layers[0] && whole[1..] == layers[1..],
        "{whole:?} and {layers:?} units"
    );
    let programs = |p: &Plans| {
        let d = &p.deployment;
        let own = d.plans[0]
            .units
            .iter()
            .map(|u| &d.contracts[u.contract.0 as usize]);
        let launches = own.flat_map(|c| &c.events).flat_map(|e| &e.launches);
        let on_the_mesh = |l: &&LaunchWire| {
            let kind = &d.devices[l.device as usize].kind;
            l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
        };
        launches.filter(on_the_mesh).count()
    };
    let all = [
        programs(&plans::<MergedInRanks>()),
        programs(&plans::<WholeInRanks>()),
    ];
    println!(
        "programs of a step of answers: {} a layer at a time, {} whole",
        all[0], all[1]
    );
    assert!(all[0] > 1 && all[1] == 1, "{all:?}");
    let texts = all_of::<WholeInRanks>()
        .iter()
        .filter(|p| !p.asked.is_empty());
    assert!(texts.count() > 0, "no merged unit has a text");
}

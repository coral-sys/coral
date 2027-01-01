//! **The plans of the small Gemma 3**, whose layers see the whole text or the last 16 places: the
//! plan check of a start takes them, a step is one program and one that takes prompts has the head
//! as a second, and every program has its text. No chip is opened here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::data::{DeviceKindWire, LaunchWire, OperandWire};
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::plan::PlanRole;
use coral_runtime_serving::LibraryOf;
use coral_tpu_sim::chips::{EmittedPrograms, SimulatedMesh};
use coral_tpu_sim::gemma::{GemmaWhole, SIZES};
use coral_tpu_sim::root::SmallRoot;
use coral_tpu_sim::small::SmallModel;
use coral_tpu_sim::texts::{all_of, plans};

/// What a start checks its plans against.
type Library = LibraryOf<SmallRoot<SimulatedMesh<EmittedPrograms, GemmaWhole>, GemmaWhole>>;

#[test]
fn a_step_is_one_program_and_the_plan_check_takes_it() {
    // The texts first: until they are there a merged unit has a stand-in for its digest.
    let texts = all_of::<GemmaWhole>();
    let p = plans::<GemmaWhole>();
    let d = &p.deployment;
    let mut of = vec![];
    // Each size with the sampler, and behind them each for a step in which nobody draws.
    let serving = d.plans.iter().zip(&p.plans);
    let serving = serving.filter(|(_, own)| matches!(own.role, PlanRole::Serving(_)));
    for ((q, _), size) in serving.zip(SIZES.iter().chain(SIZES)) {
        let own = q.units.iter().map(|u| &d.contracts[u.contract.0 as usize]);
        let on_the_mesh = |l: &&LaunchWire| {
            let kind = &d.devices[l.device as usize].kind;
            l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
        };
        let launches = own
            .clone()
            .flat_map(|c| &c.events)
            .flat_map(|e| &e.launches);
        let programs = launches.filter(on_the_mesh).count();
        let args = own.flat_map(|c| &c.body).flat_map(|b| &b.args);
        let on = args
            .filter(|a| matches!(a, OperandWire::Extended { .. }))
            .count();
        println!("{size:?}: {programs} programs, {on} operands go on with the step's own rows");
        of.push((programs, on));
    }
    // Eight ranks, 7 layers, keys and values.
    assert_eq!(of, [(1, 112), (1, 112), (2, 112)].repeat(2));
    println!("{} texts", texts.len());
    // **Each store of a step promises that no two rows have one slot.** The chips here refuse a run
    // in which two have, so every load of this model holds the promise too.
    let stores = |how: &str| {
        let of = texts.iter().map(|p| p.text.matches(how).count());
        of.filter(|n| *n > 0).collect::<Vec<_>>()
    };
    let (all, promise) = (
        stores("stablehlo.scatter\""),
        stores("unique_indices = true"),
    );
    println!("stores a text {all:?}, of them with the promise {promise:?}");
    assert_eq!(all, promise);
    // A text for the layers of each size, and at the two where each row gives a token one for
    // either head. Seven layers, whose eight parts lie on a chip each.
    assert_eq!(all, [7; 5]);
    let model = model_of(GemmaWhole::model().reference.data);
    let wire = deployment_of(p.deployment);
    let why = verify_deployment::<Library>(&model, &wire, &origins_of(p.origins)).err();
    assert!(why.is_none(), "{why:?}");
}

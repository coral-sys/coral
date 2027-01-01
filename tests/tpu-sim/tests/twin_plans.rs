//! **The plans of the small Llama as eight v6e chips are to have it**: the plan check of a start
//! takes them, two for each step size, a step of answers is one program at each of its four sizes,
//! and every program has its text. No chip is opened here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::data::{DeviceKindWire, LaunchWire};
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_planner_lm::plan::PlanRole;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_runtime_serving::LibraryOf;
use coral_tpu_sim::chips::{EmittedPrograms, SimulatedMesh};
use coral_tpu_sim::root::SmallRoot;
use coral_tpu_sim::llama::twin::{SIZES, SIZES_OF_MANY};
use coral_tpu_sim::small::{SmallModel, TwinWhole};
use coral_tpu_sim::otherwise::{planted, Otherwise};
use coral_tpu_sim::texts::{all_of, plans, Emitted};

/// What a start of `M` checks its plans against.
type Library<M> = LibraryOf<SmallRoot<SimulatedMesh<EmittedPrograms, M>, M>>;

/// Holds that the plan check takes the plans of `M`, and gives the units of each plan.
fn taken<M: SmallModel>() -> Vec<usize> {
    // The texts first: until they are there a merged unit has a stand-in for its digest, and
    // another test of this file may make them meanwhile.
    let _made = all_of::<M>();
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

/// **At 32, 64, 128 and 256 rows a step of answers is one program**, and a step that takes prompts
/// has more.
#[test]
fn a_step_of_answers_is_one_program_at_each_size() {
    let units = taken::<TwinWhole>();
    let p = plans::<TwinWhole>();
    let d = &p.deployment;
    let mut of = vec![];
    for q in &d.plans {
        let own = q.units.iter().map(|u| &d.contracts[u.contract.0 as usize]);
        let launches = own.flat_map(|c| &c.events).flat_map(|e| &e.launches);
        let on_the_mesh = |l: &&LaunchWire| {
            let kind = &d.devices[l.device as usize].kind;
            l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
        };
        of.push(launches.filter(on_the_mesh).count());
    }
    println!("programs of each plan: {of:?}");
    // Two plans of each size: the one that samples, and behind all of those the greedy one.
    let serving = (0..units.len()).filter(|q| matches!(p.plans[*q].role, PlanRole::Serving(_)));
    let serving: Vec<usize> = serving.collect();
    assert_eq!(serving.len(), 2 * SIZES.len());
    for (at, size) in serving.iter().zip(SIZES.iter().chain(SIZES)) {
        let one = of[*at] == 1;
        let (requests, rows) = (size.requests, size.tokens);
        assert_eq!(one, requests == rows, "{rows} rows: {} programs", of[*at]);
    }
    let whole = all_of::<TwinWhole>()
        .iter()
        .filter(|p| planted(p, Otherwise::ReadsBefore).1 > 0);
    assert_eq!(whole.count(), 8, "texts of a whole step, two a size");
}

/// **At every step size the first program can take a token from the picks of the step before**: it
/// has the words that say which rows are fed, and which pick each takes. A step of answers has one
/// text with each head; where prompts go in, the head is a program of its own.
#[test]
fn every_step_size_has_the_feed() {
    let fed = all_of::<TwinWhole>().iter().filter(|p| {
        let has = |name| p.tables.iter().any(|t| t.0 == name);
        has("tok") && has("fed") && has("src")
    });
    let rows = |p: &Emitted| {
        let at = p.tables.iter().find(|t| t.0 == "tok").expect("tokens").1;
        p.wire.takes[at].array.shape[0]
    };
    let mut of: Vec<u64> = fed.map(rows).collect();
    of.sort_unstable();
    println!("programs with the feed, by their rows: {of:?}");
    let whole = SIZES.iter().filter(|s| s.requests == s.tokens);
    // The first program of a step with prompts ends before its attention, so it has no page lists
    // and is one for few requests and many.
    let mut want: Vec<u64> = SIZES_OF_MANY
        .iter()
        .chain(whole)
        .map(|s| s.tokens)
        .collect();
    want.sort_unstable();
    assert_eq!(of, want);
}

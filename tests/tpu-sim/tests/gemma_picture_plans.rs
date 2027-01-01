//! **The plans of the small Gemma 3 with pictures**: what each is made of, that every
//! program has its text, and that the plan check of a start takes them. No chip is opened here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::plan::PlanRole;
use coral_runtime_serving::LibraryOf;
use coral_tpu_sim::chips::{EmittedPrograms, SimulatedMesh};
use coral_tpu_sim::gemma::pictures::{GemmaWithPictures, PicturesInRanks, STEPS_WITH_PICTURE};
use coral_tpu_sim::gemma::SIZES;
use coral_tpu_sim::root::SmallRoot;
use coral_tpu_sim::small::SmallModel;
use coral_tpu_sim::texts::{all_of, plans};

/// What a start checks its plans against.
type Library =
    LibraryOf<SmallRoot<SimulatedMesh<EmittedPrograms, GemmaWithPictures>, GemmaWithPictures>>;

/// How many units each plan has, by what it is for.
fn sizes<M: SmallModel>() -> Vec<(PlanRole, usize)> {
    let p = plans::<M>();
    let of = p.plans.iter().zip(&p.deployment.plans);
    of.map(|(own, plan)| (own.role.clone(), plan.units.len()))
        .collect()
}

/// Every operator of a step, of a step with a picture and of the encoder has a kernel.
#[test]
fn every_operator_has_a_kernel() {
    let all = sizes::<PicturesInRanks>();
    for (role, units) in &all {
        println!("{role:?}: {units} units");
    }
    let of = |is: fn(&PlanRole) -> bool| all.iter().filter(|a| is(&a.0)).count();
    // Each size with the sampler, and once more for steps in which nobody draws.
    assert_eq!(of(|r| matches!(r, PlanRole::Serving(_))), 2 * SIZES.len());
    let using = of(|r| matches!(r, PlanRole::Using(_)));
    assert_eq!(using, 2 * STEPS_WITH_PICTURE.len());
    assert_eq!(of(|r| matches!(r, PlanRole::Value(_))), 1);
}

/// Every program has its text, a kernel alone and merged as the target has them, and the check of a
/// start takes the merged plans.
#[test]
fn every_program_has_its_text_and_the_plan_check_takes_them() {
    println!(
        "{} texts of a kernel each",
        all_of::<PicturesInRanks>().len()
    );
    println!("{} texts as served", all_of::<GemmaWithPictures>().len());
    for (role, units) in sizes::<GemmaWithPictures>() {
        println!("{role:?}: {units} units as served");
    }
    let p = plans::<GemmaWithPictures>();
    let model = model_of(GemmaWithPictures::model().reference.data);
    let wire = deployment_of(p.deployment);
    let why = verify_deployment::<Library>(&model, &wire, &origins_of(p.origins)).err();
    assert!(why.is_none(), "{why:?}");
}

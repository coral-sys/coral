//! Every plan of the real Llama 3.1 8B that states a weight says all that any plan's entry says of
//! it (`check_kept_whole`), and the load plan states every one (`check_load_states`).
use crate::plans;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::each_part::Sequential;
use coral_plan_dataflow::kept_whole::{check_kept_whole, check_load_states};
use coral_test_plans::lasting::count;
use std::time::Instant;

fn whole(gpus: u64) -> Result<(), String> {
    let all = plans(gpus)?;
    let d = &all.deployment;
    let load = all
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .ok_or("a load plan")?;
    let n = count(d, load);
    println!("{gpus} GPUs: {} plans, {n:?}", d.plans.len());
    assert!(n.all_judged());
    let (mut steps, at) = (0, Instant::now());
    let kept = check_kept_whole(d, &Sequential, &mut steps);
    println!(
        "{gpus} GPUs: whole in {steps} steps, {} us: {kept:?}",
        at.elapsed().as_micros()
    );
    let (mut steps, at) = (0, Instant::now());
    let loaded = check_load_states(d, load, &mut steps);
    println!(
        "{gpus} GPUs: loaded in {steps} steps, {} us: {loaded:?}",
        at.elapsed().as_micros()
    );
    assert_eq!((kept, loaded), (Ok(()), Ok(())));
    Ok(())
}

#[test]
fn the_weights_are_stated_whole_on_one_gpu() -> Result<(), String> {
    whole(1)
}

#[test]
fn the_weights_are_stated_whole_on_two_gpus() -> Result<(), String> {
    whole(2)
}

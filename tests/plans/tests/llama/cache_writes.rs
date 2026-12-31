//! Every event of every plan of the real Llama 3.1 8B stores into the page pool only at the rows
//! its own slot table names (`check_cache_writes`).
use coral_test_plans::listed::lists_of;
use crate::plans;

fn by_row(gpus: u64) -> Result<(), String> {
    let d = &plans(gpus)?.deployment;
    let mut steps = 0;
    coral_plan_dataflow::kept_cache_writes::check_cache_writes(
        d,
        &lists_of(d),
        &coral_plan_ir::each_part::Sequential,
        &mut steps,
    )
    .map_err(|e| format!("{e:?}"))?;
    println!("{gpus} GPUs: {} plans, {steps} steps", d.plans.len());
    Ok(())
}

#[test]
fn every_cache_write_is_by_row_on_one_gpu() -> Result<(), String> {
    by_row(1)
}

#[test]
fn every_cache_write_is_by_row_on_two_gpus() -> Result<(), String> {
    by_row(2)
}

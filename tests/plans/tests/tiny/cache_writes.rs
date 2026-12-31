//! `check_cache_writes` on the tiny paged plans and on block diffusion's. The refusals are the plan
//! verifier's own tests.
use coral_plan_dataflow::kept_cache_writes::check_cache_writes;
use coral_test_plans::listed::lists_of;
use coral_test_plans::tiny::paged::build_paged;

#[test]
fn the_tiny_plans_write_by_row() -> Result<(), String> {
    assert_eq!(
        check_cache_writes(
            &build_paged()?.deployment,
            &lists_of(&build_paged()?.deployment),
            &coral_plan_ir::each_part::Sequential,
            &mut 0
        ),
        Ok(())
    );
    Ok(())
}

/// Block diffusion finds its rows by request slot, not in a page: no fact of its plans loads a page
/// word, so nothing is judged.
#[test]
fn the_block_plans_keep_no_page_pool() {
    use coral_test_plans::block::{config, plans};
    let plan = plans(config(6));
    let Ok(plan) = plan else { panic!("a plan") };
    assert_eq!(
        check_cache_writes(
            &plan.data,
            &lists_of(&plan.data),
            &coral_plan_ir::each_part::Sequential,
            &mut 0
        ),
        Ok(())
    );
}

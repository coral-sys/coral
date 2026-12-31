//! The check that every plan keeps the paged values cell by cell (`check_kept_cells`), over the
//! plans that serve Llama 3.1 8B.
use coral_plan_ir::each_part::Sequential;
use crate::plans;
use coral_plan_dataflow::kept_cells_check::check_kept_cells;
use coral_plan_dataflow::kept_covers::paged_x;

/// There are facts to look at, for one GPU and for two, and none is refused.
#[test]
fn every_paged_value_is_kept_by_cells() -> Result<(), String> {
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let seen = d
            .plans
            .iter()
            .flat_map(|p| &p.entry)
            .filter(|a| paged_x(a))
            .count();
        assert!(seen > 0, "{gpus} GPUs: no entry fact of a page");
        check_kept_cells(d, &Sequential, &mut 0).map_err(|r| format!("{gpus} GPUs: {r:?}"))?;
    }
    Ok(())
}

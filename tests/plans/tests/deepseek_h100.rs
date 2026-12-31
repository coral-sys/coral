//! **The plans of the real DeepSeek-V2-Lite on one H100**, for each size of a step that its catalog
//! has, by the H100's own contracts, on a CPU. Nothing runs on a GPU.
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::deepseek_h100::{plans_in_halves, PAGES};

#[path = "support/pool_reads.rs"]
mod pool_reads;

/// Each of its step plans takes words of a prompt, read off its facts.
#[test]
fn each_step_plan_takes_prompts() -> Result<(), String> {
    let p = plans_in_halves(&(H100_DEEPSEEK.catalog)(), PAGES)?.built;
    let says: Vec<_> = p
        .plans
        .iter()
        .filter(|o| matches!(o.role, PlanRole::Serving(_)))
        .map(|o| o.takes_prompts)
        .collect();
    assert!(!says.is_empty() && says.iter().all(|p| *p), "{says:?}");
    Ok(())
}

/// Every read that a serving plan's event declares of a page pool stays on pages which its rows
/// list, whatever a port takes of it.
#[test]
fn every_declared_read_of_a_pool_stays_on_listed_pages() -> Result<(), String> {
    pool_reads::check_all(&plans_in_halves(&(H100_DEEPSEEK.catalog)(), PAGES)?);
    Ok(())
}

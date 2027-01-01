//! What clients hear of plans in the engine's own session on the CPU backend. A test run, not
//! verified: the declarations of the kernels are made up.
use crate::cpu_session::{with_session, Small, Store, REQUEST_SLOTS};
use coral_plan_ir::model::ModelData;
use coral_planner_lm::plan::Plans;
use coral_test_plans::libraries::LmRule;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::{state_ranges, Linked, PAGES, PAGE_ROWS};
use coral_test_plans::tiny::CLIENTS;

const TOKENS: u32 = 20;
const PROMPTS: [usize; 3] = [2, 3, 7];

/// What each client hears: one alone, then three side by side, whose prompts go in by 8 tokens a
/// step.
pub(crate) fn words(
    plans: Plans,
    model: ModelData,
    weights: &dyn Fn(&str) -> Vec<f32>,
) -> Vec<(Vec<u32>, bool)> {
    let mut plans = ReadPlans::from(plans);
    state_ranges(&mut plans.deployment);
    let small = Small {
        plans,
        model,
        weights,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores: Store::one(PAGES, (32, 16)),
        request_slots: REQUEST_SLOTS,
    };
    let mut heard = vec![];
    with_session::<Linked, LmRule, _, _>(small, |mut live| {
        let mut alone = [live.admit(CLIENTS[0].prompt, TOKENS)];
        live.whole(&mut alone, 64).unwrap_or_else(|e| panic!("{e}"));
        heard.push(alone[0].heard());
        let mut cs: Vec<_> = PROMPTS
            .iter()
            .map(|p| live.admit(CLIENTS[*p].prompt, TOKENS))
            .collect();
        live.whole(&mut cs, 8).unwrap_or_else(|e| panic!("{e}"));
        heard.extend(cs.iter_mut().map(|c| c.heard()));
        live.close();
    });
    heard
}

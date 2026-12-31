//! **A session of the builder's plan with one layer has a run that covers its values**
//! (`session::check_session`, a proof behind the yes), asked of a session that has handed a prompt
//! over and read nothing back. The plans are those of the smallest dense model, the device is the
//! simulated one.
use coral_model_llama31::Llama31;
use coral_plan_schema::config::reference_of;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::{build_layers, state_ranges, PAGES, PAGE_ROWS};
use coral_test_plans::tiny::{config_of, weights};
use coral_witness_one_layer::session::{check_session, NotShown, Shown};
use crate::cpu_session::{with_session, Small, Store, REQUEST_SLOTS};

/// The yes is of sessions that have read nothing: the sampler of the simulated device does not ask
/// for settings that leave a choice, as the served ones do, so its host read is not known.
const BEFORE_ANSWERS: Shown = Shown::BeforeAnswers(0, 29);

#[test]
fn a_prompt_handed_over_has_a_run_that_covers_the_session() {
    let stored = weights().expect("weights");
    let numbers = |name: &str| {
        let w = stored.iter().find(|w| w.name == name);
        w.expect("a tensor").values.clone()
    };
    let mut plans = ReadPlans::from(build_layers(1).expect("plans"));
    state_ranges(&mut plans.deployment);
    let d = plans.deployment.clone();
    let unit = |why: NotShown| {
        let NotShown::Unit(q, u) = why else {
            return format!("{why:?}");
        };
        let k = &d.contracts[d.plans[q].units[u].contract.0 as usize];
        let ops: Vec<_> = k
            .body
            .iter()
            .map(|b| &d.policy.ops[b.op as usize].id)
            .collect();
        let l: Vec<_> = k.events[0]
            .launches
            .iter()
            .map(|l| (l.device, l.peer))
            .collect();
        format!("unit {u} of plan {q}: {ops:?}, launches {l:?}")
    };
    let model = reference_of(&Llama31, &mut config_of(1)).expect("a model");
    let small = Small {
        plans,
        model: model_of(model.data),
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores: Store::one(PAGES, (32, 16)),
        request_slots: REQUEST_SLOTS,
    };
    with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, |mut live| {
        // What the load did, and nothing else.
        assert_eq!(
            check_session(live.session()).map_err(&unit),
            Ok(BEFORE_ANSWERS),
            "after the load"
        );
        let mut cs = [live.admit(&[3, 7, 11], 3)];
        let row = live.row(&cs[0], 3);
        let plan = live.plan(1, 3);
        live.hand_over(plan, &mut cs, &[0], &[row])
            .unwrap_or_else(|e| panic!("{e}"));
        // The prompt is with the device, all three tokens of it, and no word came back.
        assert_eq!(
            check_session(live.session()).map_err(&unit),
            Ok(BEFORE_ANSWERS),
            "after the prompt"
        );
    });
}

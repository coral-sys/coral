//! A model that keeps nothing between steps, by the servers' own plan builder: a session opens on
//! its plans, and a request gets its tokens. No unit of these plans runs over a record's outputs,
//! so the builder gives their parameter one value: verified startup refuses a parameter that has
//! several and no name.
use crate::cpu_session::{with_session, Small};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::made_up::Kernels;
use coral_test_plans::tiny::embed::{built, model};
use coral_test_plans::tiny::paged::state_ranges;

#[test]
fn a_model_that_keeps_nothing_is_opened_and_gives_its_tokens() {
    for vocab in [2, 4] {
        let mut plans: ReadPlans = built(vocab).expect("the builder's plans").into();
        state_ranges(&mut plans.deployment);
        // Behind each token comes the next one, and after the last the first.
        let next = |token: u64| (token + 1) % vocab;
        let table = |_: &str| {
            (0..vocab * vocab)
                .map(|i| {
                    if next(i / vocab) == i % vocab {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<f32>>()
        };
        let model = model_of(model(vocab).expect("the model").data);
        let small = Small {
            plans,
            model,
            weights: &table,
            apart: &[],
            page_rows: 4,
            stores: vec![],
            request_slots: 1,
        };
        with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, |mut live| {
            // Prompts of one token: these plans have a step of one token that gives an output, and
            // none for a token of a prompt that gives none.
            for token in 0..vocab {
                let mut asked = [live.admit(&[token as u32], 2)];
                live.whole(&mut asked, 1).expect("the records");
                let due = [next(token), next(next(token))].map(|w| w as u32).to_vec();
                assert_eq!(
                    asked[0].heard(),
                    (due, true),
                    "{vocab} words, behind {token}"
                );
            }
            live.close();
        });
    }
}

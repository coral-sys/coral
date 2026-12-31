//! The names check of verified startup (`coral_runtime_execution::session::names::plan_takes`) on
//! the plans of the tiny Qwen3.6. Each kernel of a recurrent layer reads the state of the step
//! before by the key `(-3, t)`, as often as a flag of its row says. That key has a name in a record
//! of token rows, so the plans are taken; and the flag is the word of the store that keeps the
//! states (`record_open_backs`).
use coral_runtime_execution::session::names::plan_takes::{open_kind, KindFault, KindRefused};
use coral_runtime_table_checks::frame_names::kind::{runs_last_step, InvocationKind};
use coral_runtime_table_checks::served_list::{cells_of_stores, named_of};
use coral_runtime_table_checks::staged_facts::record_states::StoreCopies;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::record_open_backs::{check_backs, PreviousStepFault};
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, DeploymentData, LinearData, UnitData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_forms::{check_is_constant, token_flag_x, KeyParts};
use coral_plan_units::key_plans::check_key_forms;
use coral_test_plans::qwen36::{build_plans, classes, model, TinyPart};

/// The names check's answer for plan `q`.
fn kind(
    d: &DeploymentData,
    n: &KeyParts,
    q: usize,
    load: usize,
) -> Result<InvocationKind, KindRefused> {
    open_kind(
        d,
        n,
        q,
        load,
        runs_last_step(&d.plans[q]).expect("one names map"),
    )
}

/// The ports of `u` that read the step before.
fn backs(u: &UnitData) -> Vec<usize> {
    u.binding
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, t)| check_is_constant(&t.group, -3))
        .map(|(p, _)| p)
        .collect()
}

#[test]
fn a_state_is_read_by_the_word_of_its_store() {
    for (part, recurrent_states) in [(TinyPart::TwoLayersNoExperts, 2), (TinyPart::Whole, 4)] {
        let p = build_plans(&model(part).expect("a model"), &classes(8)).expect("plans");
        let mut d = p.deployment;
        let (ns, t) =
            derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's own graph");
        let n = check_key_forms(&d, &ns, &t, &mut 0)
            .expect("known keys")
            .parts;
        let load = p
            .plans
            .iter()
            .position(|x| matches!(x.role, PlanRole::Load))
            .expect("a load plan");
        for q in 0..d.plans.len() {
            if !matches!(p.plans[q].role, PlanRole::Serving(_)) {
                assert!(kind(&d, &n, q, load).is_ok(), "{part:?}, plan {q}");
                continue;
            }
            let of: Vec<(usize, usize)> = d.plans[q]
                .units
                .iter()
                .enumerate()
                .flat_map(|(u, x)| backs(x).into_iter().map(move |p| (u, p)))
                .collect();
            assert!(of.len() >= recurrent_states, "{part:?}, plan {q}: {of:?}");
            let count = |d: &DeploymentData, (u, p): (usize, usize)| {
                d.contracts[d.plans[q].units[u].contract.0 as usize].inputs[p]
                    .members
                    .clone()
            };
            assert!(
                of.iter().all(|x| token_flag_x(&count(&d, *x))),
                "{part:?}, plan {q}"
            );
            let first = of[0].0;
            assert_eq!(
                kind(&d, &n, q, load),
                Ok(InvocationKind::Tokens),
                "{part:?}, plan {q}"
            );
            let cells = cells_of_stores::<<LmLibrary as SessionLibrary>::Kinds>(&d, &n);
            let named = named_of::<<LmLibrary as SessionLibrary>::Kinds>(&d, &n, q, &cells);
            assert_eq!(
                check_backs(&d, q, &named.tables, &named.copies),
                Ok(()),
                "{part:?}, plan {q}"
            );
            // Planted: a plan without the store has nobody who says the word.
            let refused = check_backs(&d, q, &[None], &StoreCopies::from_rows(&[&[]]))
                .map_err(|e| (e.unit, e.why));
            assert_eq!(refused, Err((first, PreviousStepFault::Table)));
            // Planted: one state for every row, though a request's first step has none before it.
            let k = d.plans[q].units[first].contract.0 as usize;
            let flag = count(&d, of[0]);
            let one = LinearData {
                constant: 1,
                terms: vec![],
                stride_terms: vec![],
            };
            d.contracts[k].inputs[of[0].1].members = AffineData {
                linear: one,
                words: vec![],
            };
            assert_eq!(
                kind(&d, &n, q, load),
                Err(KindRefused {
                    unit: first,
                    why: KindFault::ReadsUnflagged
                })
            );
            d.contracts[k].inputs[of[0].1].members = flag;
        }
    }
}

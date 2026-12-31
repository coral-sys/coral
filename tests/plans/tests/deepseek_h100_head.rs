//! **The plans of the real DeepSeek-V2-Lite on one H100 with its trained draft head**: at each step
//! size of the server's, behind each step a plan of the head's passes. No server runs them yet. On
//! a CPU; nothing runs on a GPU.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek2_h100::drafter::{
    catalog_of_passes, with_drafter, BOTH, DRAFTS_BEHIND, H100_DEEPSEEK_DRAFTER,
};
use coral_device_h100::H100Kernels;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::{ContractIx, PlanIx};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::Refusal;
use coral_plan_devices::declared::{DeclarationCheck, DeclaredVerdict};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::select::SelectError;
use coral_planner_lm::plan::halves::survey_with_drafter;
use coral_planner_lm::plan::{DrafterSpec, PlanRole};
use coral_planner_lm::with_drafter::WithTrainedDrafter;
use coral_test_plans::config;
use coral_test_plans::deepseek::LITE_EAGLE;
use coral_test_plans::deepseek_h100::PAGES;
use coral_test_plans::h100::placement;
use coral_test_plans::libraries::H100LmLibrary;
use coral_test_plans::read::{ReadPlan, ReadPlans};
use std::collections::{BTreeMap, BTreeSet};

/// The settings of the head, beside the model's.
fn served() -> ConfigReader {
    config(LITE_EAGLE).expect("a config")
}

/// The steps of the head without a kernel, each with the sizes at which one is wanted.
type Lacking = BTreeMap<String, BTreeSet<(u64, u64)>>;

/// Of how many steps of the passes a kernel is known, and those without one: of a head that sees
/// `window` tokens and makes `drafts` draft tokens behind each step size of the server's, by the
/// catalog of the passes as `change` leaves it.
fn lacking(
    window: u64,
    drafts: usize,
    change: impl Fn(&mut KernelCatalogWire),
) -> (usize, Lacking) {
    let (source, kernels) = (served(), (H100_DEEPSEEK_DRAFTER.catalog)());
    let both = WithTrainedDrafter { window, ..BOTH };
    let (model, network) = both.both(&source).expect("the model and its head");
    let mut passes = catalog_of_passes();
    change(&mut passes);
    let answers = with_drafter(&source, &passes, |on, kept, head| {
        let after = vec![1 + drafts as u64; head.passes_after.len()];
        let head = DrafterSpec {
            network: &network,
            passes_after: &after,
            ..head
        };
        survey_with_drafter(&model, on, &kernels, &placement(PAGES), kept, head)
            .map_err(|e| format!("plan builder: {e:?}"))
    });
    let (answers, mut none, mut covered) = (answers.expect("the head's steps"), Lacking::new(), 0);
    assert!(
        answers.len() >= kernels.classes_on(1).expect("a list for one GPU").len(),
        "{} step sizes",
        answers.len()
    );
    for (step, answer) in answers.iter().flat_map(|(_, survey)| survey) {
        match answer {
            Ok((_, steps)) => covered += steps,
            Err(SelectError::Uncovered(u)) => {
                let step = format!("{} {:?}, {:?}, {:?}", u.op, u.words, u.part, u.mode);
                none.entry(step)
                    .or_default()
                    .insert((u.bucket.requests, u.bucket.tokens));
            }
            Err(other) => panic!("step {step}: {other:?}"),
        }
    }
    (covered, none)
}

/// Each step of the passes has one kernel too where as many draft tokens are made behind a step as
/// the token rule takes. That of the target's own number: `deepseek_h100_drafter.rs`.
#[test]
fn every_step_has_a_kernel_with_the_most_draft_tokens() {
    let drafts = BOTH.draft_tokens as usize;
    let (covered, none) = lacking(BOTH.window, drafts, |_| ());
    let lines: Vec<_> = none
        .iter()
        .map(|(step, sizes)| format!("{step}: {sizes:?}"))
        .collect();
    println!(
        "{drafts} draft tokens: {covered} steps have a kernel, {} have none",
        none.len()
    );
    assert!(
        covered > 0 && lines.is_empty(),
        "{drafts} draft tokens: these have none:\n{}",
        lines.join("\n")
    );
}

/// Planted: a head that sees more tokens than the kernels of its attention are for, and a catalog
/// without the attention of seven requests, whom a step of eight rows with a draft token is for.
#[test]
fn another_window_and_a_size_too_few_are_seen() {
    let (_, none) = lacking(2_048, 3, |_| ());
    let sizes: Vec<_> = none.values().map(BTreeSet::len).collect();
    assert_eq!(
        sizes,
        [11],
        "the attention alone, at each number of requests that a step is for: {none:?}"
    );
    let gone = |c: &mut KernelCatalogWire| {
        let all = c.entries.len();
        c.entries.retain(|e| !e.id.contains("draft_head_split_7"));
        assert_eq!(
            all - c.entries.len(),
            1,
            "entries of the attention of seven requests"
        );
    };
    let (_, none) = lacking(BOTH.window, 3, gone);
    assert_eq!(
        none.into_values().collect::<Vec<_>>(),
        [BTreeSet::from([(7, 7)])]
    );
}

/// What the plan check says no to: of all plans at once, and, if that is no, of each plan of the
/// head beside the first plan of the model, with the size that it is behind, the kernel and the
/// fact.
fn refused(model: &ModelData, p: &ReadPlans) -> Vec<String> {
    let d = &p.deployment;
    let Err(why) = verify_plan::<H100LmLibrary>(model, d) else {
        return vec![];
    };
    let origins = origins_of(p.built.origins.clone());
    let mut all = vec![format!("all plans at once: {why:?}")];
    for (q, out) in p.plans.iter().enumerate() {
        let PlanRole::Proposes {
            after_class: c,
            passes,
        } = &out.role
        else {
            continue;
        };
        let two = DeploymentData {
            policy: d.policy.clone(),
            devices: d.devices.clone(),
            reference_graph: d.reference_graph.clone(),
            cert: d.cert.clone(),
            contracts: d.contracts.clone(),
            plans: vec![d.plans[0].clone(), d.plans[q].clone()],
        };
        let Err(why) = verify_plan::<H100LmLibrary>(model, &two) else {
            continue;
        };
        let of = format!(
            "plan {q}, {} passes behind {} requests with {} rows",
            passes.len(),
            c.requests,
            c.tokens
        );
        let Refusal::Failed {
            site,
            cause,
            values,
            ..
        } = &why
        else {
            all.push(format!("{of}: {why:?}"));
            continue;
        };
        let unit = site
            .unit
            .map(|u| (u.0, d.plans[q].units[u.0 as usize].contract.0 as usize));
        let name = unit.map(|(_, c)| origins[c].as_ref().map_or("no kernel", |o| o.name.as_str()));
        let fact =
            unit.zip(values.first().zip(values.get(1)))
                .and_then(|((_, c), (event, fact))| {
                    p.built.deployment.contracts[c]
                        .events
                        .get(*event as usize)?
                        .int_pre
                        .get(*fact as usize)
                });
        all.push(format!(
            "{of}: {cause}: unit {unit:?} is {name:?}, the fact {values:?} is {fact:?}"
        ));
    }
    all
}

/// **The plan check takes the model's plans and the head's together, and the card declares each
/// kernel that they launch.**
#[test]
fn verify_plan_accepts_the_model_with_its_head() {
    let kernels = (H100_DEEPSEEK_DRAFTER.catalog)();
    let (model, _) = BOTH.both(&served()).expect("the model and its head");
    let built = coral_deepseek2_h100::drafter::plans(served(), &model, &kernels, &placement(PAGES));
    let p = ReadPlans::from(built.unwrap_or_else(|e| panic!("no plans: {e}")));

    // Behind each step size a plan of the first pass alone, and one with the target's number of
    // draft tokens.
    let after = |o: &ReadPlan| match &o.role {
        PlanRole::Proposes {
            after_class,
            passes,
        } => Some((after_class.requests, after_class.tokens, passes.len())),
        _ => None,
    };
    let after: Vec<_> = p.plans.iter().filter_map(after).collect();
    let classes = kernels.classes_on(1).expect("a list for one GPU");
    let want = classes
        .iter()
        .flat_map(|c| [1, 1 + DRAFTS_BEHIND as usize].map(|passes| (c.requests, c.tokens, passes)));
    println!(
        "{} plans of the head, behind {} step sizes",
        after.len(),
        classes.len()
    );
    assert_eq!(
        (after.iter().copied().collect::<BTreeSet<_>>(), after.len()),
        (want.collect(), 2 * classes.len())
    );

    let data = model_of(model.reference.data.clone());
    let refused: Vec<String> = refused(&data, &p);
    assert!(refused.is_empty(), "{}", refused.join("\n"));

    let (d, origins) = (&p.deployment, origins_of(p.built.origins.clone()));
    let of = DeclarationCheck::<H100LmLibrary<H100Kernels>>::of(d, &origins);
    let asked: BTreeSet<(u64, u64)> = (0..)
        .zip(&d.plans)
        .flat_map(|(q, plan)| plan.units.iter().map(move |u| (q, u.contract.0)))
        .collect();
    let name = |c: u64| origins[c as usize].as_ref().map(|o| o.name.clone());
    let mut lacks = BTreeMap::new();
    for (q, c) in &asked {
        if let DeclaredVerdict::Lacks(why) = of.contract_verdict(PlanIx(*q), ContractIx(*c)) {
            lacks
                .entry(name(*c))
                .or_insert(format!("plan {q}, contract {c}: {why}"));
        }
    }
    assert!(lacks.is_empty(), "{lacks:#?}");
    let names: BTreeSet<_> = asked.iter().filter_map(|(_, c)| name(*c)).collect();
    for own in [
        "draft_head_start",
        "turn_rows",
        "add_rows",
        "first_largest_at_once",
    ] {
        assert!(names.contains(own), "no plan launches {own}: {names:?}");
    }
}

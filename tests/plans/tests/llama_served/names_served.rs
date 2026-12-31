//! What the stages of every plan serve (`coral_runtime_execution::session::names::served`): each
//! plan fits the steps that its records name, by the links of its own decode rule. Then one entry
//! changed at a time, each refused at its stage by the clause's own name.
use super::names_kind::{blocks, llama_8b_deployment};
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_table_checks::frame_names::kind::runs_last_step;
use coral_runtime_execution::session::names::plan_takes::open_kind;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_execution::session::names::served::{check_stages, StageRefused, UseFault};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_block_diffusion_plugins::{BlockLibrary, Rounds};
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_planner_lm::plan::run_lengths;
use coral_plan_ir::data::DeploymentData;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_forms::StageUses;
use coral_plan_units::key_plans::{check_key_forms, KeyForms, PlanStages};
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::Library;
use coral_plan_ir::plugin::links::Links;
use coral_test_plans::tiny::{embed, paged::build_paged};

fn forms(d: &DeploymentData) -> KeyForms {
    let (ns, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's own graph");
    check_key_forms(d, &ns, &t, &mut 0).expect("known keys")
}

fn token_links(d: &DeploymentData) -> Links {
    token_links_exec(&d.policy.decode[0].attributes)
}

fn block_links(d: &DeploymentData) -> Links {
    <Rounds as DecodeSpec<<BlockLibrary as Library>::Ops>>::links_exec(
        &d.policy.decode[0].attributes,
    )
}

fn kind(d: &DeploymentData, f: &KeyForms, q: usize, load: usize) -> InvocationKind {
    open_kind(
        d,
        &f.parts,
        q,
        load,
        runs_last_step(&d.plans[q]).expect("one names map"),
    )
    .expect("a kind")
}

/// Every plan of `d` serves its records; how many of its token rows' plans sample every row, and
/// how many the picked ones.
fn all_serve(d: &DeploymentData, l: &Links, load: usize) -> (usize, usize) {
    let f = forms(d);
    let (mut every, mut picked) = (0, 0);
    for (q, p) in f.plans.iter().enumerate() {
        let k = kind(d, &f, q, load);
        let every_step = open_places(d, q, &mut 0).expect("places").every_step;
        assert_eq!(
            check_stages(Some(p), l, k, every_step),
            Ok(()),
            "plan {q}, {k:?}"
        );
        if k == InvocationKind::Tokens {
            // A plan samples every row exactly if it has no pick table.
            let picks = d.plans[q]
                .units
                .iter()
                .any(|u| !u.binding.item_index.words.is_empty());
            assert_eq!(
                (p.stages[l.input_stage as usize].batch_token, every_step),
                (picks, !picks),
                "plan {q}"
            );
            *(if picks { &mut picked } else { &mut every }) += 1;
        }
    }
    (every, picked)
}

#[test]
fn every_plan_serves_the_steps_its_records_name() {
    let small = embed::deployment().expect("plans").data;
    // An update plan for each length of a run of the block table's 32 rows.
    let runs = run_lengths(32).len();
    let counts = [
        (llama_8b_deployment(false).expect("one GPU"), runs),
        (llama_8b_deployment(true).expect("two GPUs"), runs),
        (build_paged().expect("plans").deployment, runs),
        (small, 0),
    ]
    .map(|(d, updates)| all_serve(&d, &token_links(&d), d.plans.len() - 1 - updates));
    assert_eq!(counts, [(8, 23), (8, 25), (2, 1), (1, 0)]);
    let d = blocks().expect("plans");
    assert_eq!(all_serve(&d, &block_links(&d), LOAD_PLAN), (0, 0));
}

/// Plan `p` serves records of kind `k`; with the entry of stage `s` changed by `change`, stage `s`
/// is refused for `why`.
fn refused(
    p: &PlanStages,
    l: &Links,
    k: InvocationKind,
    s: u64,
    why: UseFault,
    change: impl Fn(&mut StageUses),
) {
    assert_eq!(check_stages(Some(p), l, k, false), Ok(()));
    let mut p = p.clone();
    change(&mut p.stages[s as usize]);
    assert_eq!(
        check_stages(Some(&p), l, k, false),
        Err(StageRefused { stage: s, why }),
        "{k:?}"
    );
}

#[test]
fn a_stage_that_does_not_serve_a_key_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let (f, l) = (forms(&d), token_links(&d));
    let (p, k) = (&f.plans[0], InvocationKind::Tokens);
    refused(p, &l, k, l.load_stage, UseFault::Load, |e| e.load = false);
    refused(p, &l, k, l.input_stage, UseFault::Position, |e| {
        e.kept = false
    });
    refused(p, &l, k, l.stage, UseFault::Row, |e| e.batch_token = false);
    refused(p, &l, k, l.stage, UseFault::Pick, |e| e.pick = false);
    refused(p, &l, k, l.stage, UseFault::Feed, |e| e.feed = false);
    // Refused: a stage whose input steps are no batch tokens, where the record check does not ask
    // for one step a batched request. Plan 1, which has no pick table, is asked with it and is
    // taken.
    refused(p, &l, k, l.input_stage, UseFault::EveryRow, |e| {
        e.batch_token = false
    });
    assert_eq!(check_stages(Some(&f.plans[1]), &l, k, true), Ok(()));
    assert_eq!(
        check_stages(None, &l, k, true),
        Err(StageRefused {
            stage: l.load_stage,
            why: UseFault::NoStage
        })
    );
    let d = blocks().expect("plans");
    let (f, l) = (forms(&d), block_links(&d));
    refused(
        &f.plans[INPUT_PLAN],
        &l,
        InvocationKind::TakesInput,
        l.input_stage,
        UseFault::Position,
        |e| e.past = false,
    );
    let (p, k) = (&f.plans[ROUND_PLAN], InvocationKind::RunsStep);
    refused(p, &l, k, l.input_stage, UseFault::Position, |e| {
        e.past = false
    });
    refused(p, &l, k, l.stage, UseFault::Row, |e| e.batch_token = false);
    refused(p, &l, k, l.stage, UseFault::Back, |e| e.back = false);
}

/// Under a rule whose rounds go on beside the input, one plan may serve the input's rows and
/// another the rounds'. A plan that serves neither is refused, and so is one that reads a step of
/// the wrong stage.
#[test]
fn one_plan_may_serve_the_input_and_another_the_rounds() {
    let d = blocks().expect("plans");
    let l = block_links(&d);
    assert!(l.input_stage != l.first_stage && !l.input_first);
    let k = InvocationKind::Tokens;
    let all = StageUses {
        batch_token: true,
        pick: true,
        load: true,
        kept: true,
        older: true,
        back: true,
        past: true,
        feed: true,
        value: true,
    };
    let plan = |change: &dyn Fn(u64, &mut StageUses)| {
        let mut stages = vec![all; d.reference_graph.stages.len()];
        for (s, e) in stages.iter_mut().enumerate() {
            change(s as u64, e);
        }
        PlanStages { stages }
    };
    let input = |s| s == l.input_stage;
    // The input's plan computes and picks no row of a round, and reads no position and no step
    // before there.
    let prompts = plan(&|s, e| {
        e.batch_token = input(s);
        e.pick = input(s);
        e.kept = input(s);
        e.past = input(s);
        e.older = input(s);
        e.back = input(s);
    });
    // The rounds' plan computes no row of the input; it reads the positions before its own there,
    // and the step before at a round.
    let rounds = plan(&|s, e| {
        e.batch_token = !input(s);
        e.older = input(s);
        e.back = !input(s);
    });
    assert_eq!(check_stages(Some(&prompts), &l, k, false), Ok(()));
    assert_eq!(check_stages(Some(&rounds), &l, k, true), Ok(()));
    let neither = plan(&|_, e| e.batch_token = false);
    refused_at(&neither, &l, l.first_stage, UseFault::Row);
    // The rounds' plan has to ask an output of every row, and the input's may read a step before
    // that is of the input.
    assert_eq!(
        check_stages(Some(&rounds), &l, k, false),
        Err(StageRefused {
            stage: l.input_stage,
            why: UseFault::EveryRow
        })
    );
    let mut p = prompts.clone();
    p.stages[l.input_stage as usize].back = false;
    refused_at(&p, &l, l.input_stage, UseFault::Back);
    let mut p = rounds.clone();
    p.stages[l.input_stage as usize].older = false;
    refused_at(&p, &l, l.input_stage, UseFault::Position);
    let mut p = rounds.clone();
    p.stages[l.stage as usize].back = false;
    refused_at(&p, &l, l.stage, UseFault::Back);
    // A plan that runs rounds, and reads each position up to its own there, has to find what it
    // reads at the round.
    for change in [
        |e: &mut StageUses| e.kept = false,
        |e: &mut StageUses| e.past = false,
    ] {
        let mut p = rounds.clone();
        change(&mut p.stages[l.stage as usize]);
        refused_at(&p, &l, l.stage, UseFault::Position);
    }
    let mut p = rounds.clone();
    p.stages[l.stage as usize].pick = false;
    refused_at(&p, &l, l.stage, UseFault::Pick);
    // A copy runs no row, so its plan is asked for every stage.
    assert_eq!(
        check_stages(Some(&prompts), &l, InvocationKind::Copies, true),
        Err(StageRefused {
            stage: l.first_stage,
            why: UseFault::Position
        })
    );
    // Where the rule is fed the row before, as a token's is, the same two plans are refused.
    let fed = token_links(&build_paged().expect("plans").deployment);
    let mut one = plan(&|_, _| ());
    one.stages.resize(8, all);
    assert_eq!(check_stages(Some(&one), &fed, k, true), Ok(()));
    for s in [fed.first_stage, fed.stage] {
        let mut p = one.clone();
        p.stages[s as usize].batch_token = false;
        refused_at(&p, &fed, s, UseFault::Row);
    }
    let mut p = one.clone();
    p.stages[fed.stage as usize].older = false;
    refused_at(&p, &fed, fed.stage, UseFault::Position);
}

/// Plan `p` of token rows, which gives an output of every row, is refused at stage `s` for `why`.
fn refused_at(p: &PlanStages, l: &Links, s: u64, why: UseFault) {
    assert_eq!(
        check_stages(Some(p), l, InvocationKind::Tokens, true),
        Err(StageRefused { stage: s, why })
    );
}

/// The plan's own entries, with links that give an output step the stage of an earlier input step:
/// that stage does not sample.
#[test]
fn a_rule_whose_outputs_are_of_the_input_stage_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let f = forms(&d);
    let mut l = token_links(&d);
    l.first_stage = l.input_stage;
    let at = |why| {
        Err(StageRefused {
            stage: l.input_stage,
            why,
        })
    };
    assert_eq!(
        check_stages(Some(&f.plans[0]), &l, InvocationKind::Tokens, true),
        at(UseFault::Pick)
    );
    assert_eq!(
        check_stages(Some(&f.plans[1]), &l, InvocationKind::Tokens, true),
        at(UseFault::Row)
    );
    // A stage that the graph does not have.
    l.first_stage = 9;
    let none = Err(StageRefused {
        stage: 9,
        why: UseFault::NoStage,
    });
    assert_eq!(
        check_stages(Some(&f.plans[0]), &l, InvocationKind::Tokens, true),
        none
    );
}

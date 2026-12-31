//! **The shared start takes a second planner**: what the start asks of plans before it reads a
//! file, asked of the plans that this model's own planner made (`src/application.rs`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::planned::{CopyPages, BufferContent, Placement, PlanPurpose, PlannedDeployment};
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_server_startup::{
    check_placement, check_points, check_uses, drafts, load_takes, points_allowed, sizes, step_size,
};
use coral_test_plans::block::{config, REQUESTS};
use external_block_run::application::BLOCK_DIFFUSION;
use external_block_run::model::CONTEXT;

/// The plans that the start gets from the application.
fn planned(copies: &CopyPages) -> Result<PlannedDeployment, String> {
    let fixed = (BLOCK_DIFFUSION.card.root.constants)();
    let model = BLOCK_DIFFUSION
        .model
        .read(config(CONTEXT))
        .map_err(|e| format!("{e:?}"))?;
    let at = Placement {
        device_kind: fixed.device_kind,
        backend: fixed.backend,
        devices: vec![fixed.first_gpu],
        rows_per_page: 1,
        pages: vec![],
        slots: fixed.max_requests,
        recurrent_states: None,
        copy_digest: fixed.copy_digest,
        host_copy_digest: fixed.host_copy_digest.to_vec(),
        host_read_digest: fixed.host_read_digest.to_vec(),
        host_slice_digest: fixed.host_slice_digest.to_vec(),
    };
    let catalog = (BLOCK_DIFFUSION.catalog)();
    (BLOCK_DIFFUSION.plans)(config(CONTEXT), &model, &catalog, &at, copies)
}

#[test]
fn the_start_takes_the_plans_of_this_planner() {
    let p = planned(&CopyPages::default()).expect("plans");
    let (d, uses) = (&p.deployment, &p.uses);
    assert_eq!(check_uses(d, uses), Ok(()));
    let taken: Vec<_> = sizes(uses)
        .iter()
        .map(|s| {
            s.map(|s| {
                let kinds = (s.takes_prompts, s.takes_silent_steps, s.takes_answers);
                (s.max_requests, s.max_steps, kinds)
            })
        })
        .collect();
    let context = CONTEXT as u64;
    assert_eq!((INPUT_PLAN, ROUND_PLAN, LOAD_PLAN), (0, 1, 2));
    let (prompt, round) = ((true, true, false), (false, false, true));
    assert_eq!(
        taken,
        [Some((1, context, prompt)), Some((1, 1, round)), None],
        "no step of a prompt gives an output, and each round gives one"
    );
    assert_eq!(step_size(&uses.plans, LOAD_PLAN), None);
    assert!(drafts::of(d, uses)
        .expect("no drafts to be wrong")
        .is_none());
    assert_eq!(check_points(d, uses, points_allowed(uses)), Ok(None));

    // The prompts and the blocks of all requests, and each weight, are counted once.
    let sizing: Vec<i64> = d.plans[LOAD_PLAN]
        .frame
        .params
        .iter()
        .map(|p| p.0)
        .collect();
    let memory = check_placement(d, uses, &sizing, 1, u64::MAX).expect("one place in every plan");
    assert!(memory.bytes > 0);
    let short = check_placement(d, uses, &sizing, 1, memory.bytes - 1).expect_err("a byte short");
    assert!(short.contains("bytes of device memory"), "{short}");
    let kept = uses.plans[ROUND_PLAN]
        .buffers
        .iter()
        .filter(|b| b.holds == BufferContent::Kept)
        .count();
    assert_eq!(kept, 2, "the prompts and the blocks of {REQUESTS} requests");

    // What the load holds of the host's memory is the weights and a slot for each.
    let weights = BLOCK_DIFFUSION
        .model
        .read(config(CONTEXT))
        .expect("the model")
        .reference
        .data
        .weights;
    let takes = load_takes(d, uses, &sizing, &[1], &weights, (&[], 0)).expect("the load");
    assert_eq!((takes.made, takes.kept), (0, 0));
}

/// Planted: a word of this planner that does not fit its plans is refused as one of any other.
#[test]
fn a_wrong_word_of_this_planner_is_refused() {
    let said = |change: &dyn Fn(&mut PlannedDeployment)| {
        let mut p = planned(&CopyPages::default()).expect("plans");
        change(&mut p);
        check_uses(&p.deployment, &p.uses).expect_err("a refusal")
    };
    let why = said(&|p| p.uses.plans[ROUND_PLAN].buffers.clear());
    assert!(why.contains("and the builder does not say what"), "{why}");
    let why = said(&|p| p.uses.load_plan = ROUND_PLAN as u64);
    assert!(why.contains("is to load the weights"), "{why}");
    let why = said(&|p| p.uses.plans[ROUND_PLAN].purpose = PlanPurpose::RunsAfter(1));
    assert_eq!(why, "plan 1 is to run after itself");
}

#[test]
fn it_has_no_pages_to_copy() {
    let copies = CopyPages {
        offload: vec![1],
        restore: vec![1],
    };
    assert!(planned(&copies).is_err_and(|why| why.contains("no pages to copy")));
}

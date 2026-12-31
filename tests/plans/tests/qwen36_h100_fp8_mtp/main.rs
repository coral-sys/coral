//! **The plans of the real Qwen3.6-35B-A3B from its published FP8 weights on one H100, with its own
//! drafter**, the small network of the checkpoint that proposes tokens: steps of 1, 2, 4, 8, 16, 24
//! and 32 requests with their last token and three draft tokens, a token of each of up to 32,
//! pieces of prompts, and behind each a plan of the drafter's passes. On a CPU; nothing runs on a
//! GPU, and the kernels are made up except where a test asks the card's table.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_server_scheduling_policy::{pick, Knobs, Req};
use coral_test_plans::libraries::Fp8Library;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_device_h100::{constants, H100Kernels};
use coral_plan_ir::data::{AssertData, DeploymentData, PlanData, TargetData, ViewData};
use coral_plan_ir::ids::{ContractIx, PlanIx};
use coral_plan_ir::model::ModelData;
use coral_plan_devices::declared::{no_origin, DeclarationCheck, DeclaredVerdict};
use coral_plan_dataflow::proposals::proposes_x;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_qwen36_h100_kernels::fp8_with_drafts as with_drafts;
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{ops::FIRST_LARGEST, TokenModel};
use coral_server_worker::wire::PassValue;
use coral_server_worker::{DraftBatch, DraftRequest, Drafter};
use coral_test_plans::start::{check_placement, check_points, points_allowed, sizes, drafter};
use coral_qwen36_h100_fp8::kernels::PREFERENCES_WITH_DRAFTS;
use coral_qwen36_h100_fp8::{
    catalog_of_passes, plans_with, plans_with_drafter, H100_QWEN36_FP8_SPECULATIVE,
};
use coral_test_plans::qwen36_h100::{placement, PUBLISHED_FP8};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, made_up};
use coral_runtime_requests::{BatchIndex, InvocationIdWire, PlanLimits};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock};
use verified_parts::verified_check_by_check;

#[path = "../support/asks.rs"]
#[allow(
    dead_code,
    unused_macros,
    reason = "only its threads are used here, by `verified_parts`"
)]
mod asks;
#[path = "../support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;
#[path = "../support/launched.rs"]
mod launched;
#[path = "../support/own_queue.rs"]
#[allow(dead_code, reason = "`asks` asks it, and nothing here asks that")]
mod own_queue;
#[path = "../support/pool_reads.rs"]
mod pool_reads;
#[path = "../support/reserved_pages.rs"]
#[allow(dead_code, reason = "`asks` asks it, and nothing here asks that")]
mod reserved_pages;
#[path = "../support/state_reads.rs"]
mod state_reads;
#[path = "../support/states_aside.rs"]
mod states_aside;
#[path = "../support/verified_parts.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod verified_parts;
#[path = "../support/written.rs"]
mod written;

/// The lists that part the requests of a step with prompts beside draft tokens.
mod beside;
/// Where the codes and the scales of each weight lie, the drafter's too.
mod codes;
/// What must be refused.
mod faults;
/// Of which tokens the rows are made that the first pass keeps.
mod first_tokens;

/// The classes of steps: with draft tokens for 1, 2, 4, 8, 16, 24 and 32 requests, with a token of
/// each request, and with pieces of prompts. With each, how many passes of the drafter stand behind
/// a record of it. Behind a record without draft tokens its one pass fills its cache and gives each
/// request its first draft token.
const CLASSES: [(BatchBucketWire, u64); 20] = [
    (
        BatchBucketWire {
            requests: 1,
            tokens: 4,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 2,
            tokens: 8,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 4,
            tokens: 16,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 8,
            tokens: 32,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 32,
        },
        1,
    ),
    (
        BatchBucketWire {
            requests: 16,
            tokens: 64,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 64,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 24,
            tokens: 96,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 96,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 128,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 512,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 768,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 1024,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 1280,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 2048,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 4096,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 6144,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 8192,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 12288,
        },
        DRAFTS,
    ),
    (
        BatchBucketWire {
            requests: 32,
            tokens: 16384,
        },
        DRAFTS,
    ),
];
/// The plans of the drafter's passes in their order, each by the class that it stands behind and
/// its number of passes: first one behind each class, then, for each class with three passes, one
/// of a single pass, for a record in which nobody wants a guess.
fn passes_after() -> impl Iterator<Item = (BatchBucketWire, u64)> {
    let several = |(c, n): (BatchBucketWire, u64)| (c, n + u64::from(keeps_first(c)));
    CLASSES.into_iter().map(several).chain(
        CLASSES
            .into_iter()
            .filter(|(_, n)| *n > 1)
            .map(|(c, _)| (c, 1)),
    )
}
/// Whether the first pass behind class `c` only keeps keys and values: behind each with room for
/// more of a prompt than a last token and its draft tokens.
fn keeps_first(c: BatchBucketWire) -> bool {
    c.tokens > c.requests * (1 + DRAFTS)
}
/// The sizes that take prompts and no guess beside a prompt: the shortest, for the end of a prompt.
const PROMPTS_ALONE: [u64; 1] = [64];
/// The draft tokens that the drafter proposes for a request.
const DRAFTS: u64 = 3;
/// The most draft tokens that a step verifies for a request: the drafter's, and five of its own
/// text.
const VERIFIED: u64 = 8;
/// The recurrent layers. Each keeps two states a request: the last inputs of its convolution, and
/// its memory.
const RECURRENT: usize = 30;

/// The model as the target reads it, and where its plans run: with the target's own pages.
fn model() -> Result<(TokenModel, Placement), String> {
    let (t, world) = (
        &H100_QWEN36_FP8_SPECULATIVE,
        &H100_QWEN36_FP8_SPECULATIVE.config.world,
    );
    let m = t
        .model
        .read(config(PUBLISHED_FP8)?)
        .map_err(|e| format!("{e:?}"))?;
    Ok((
        m,
        Placement {
            recurrent_states: world.recurrent_states,
            ..placement(world.max_pages.unwrap_or(0))
        },
    ))
}

/// The target's own plans, as a start builds them.
fn target() -> Result<(Plans, ModelData), String> {
    let ((m, at), t) = (model()?, &H100_QWEN36_FP8_SPECULATIVE);
    let plans = plans_with_drafter(config(PUBLISHED_FP8)?, &m, &(t.catalog)(), &at)?;
    Ok((plans, model_of(m.reference.data)))
}

static BUILT: LazyLock<Result<(ReadPlans, ModelData), String>> =
    LazyLock::new(|| target().map(|(p, m)| (p.into(), m)));

fn built() -> Result<(&'static ReadPlans, &'static ModelData), String> {
    BUILT.as_ref().map(|(p, m)| (p, m)).map_err(Clone::clone)
}

/// The plan of `role`, by its place.
fn find_plan(p: &ReadPlans, role: impl Fn(&PlanRole) -> bool) -> usize {
    p.plans
        .iter()
        .position(|o| role(&o.role))
        .expect("a plan of the role")
}

/// How often plan `q` runs each kernel whose name ends so.
fn runs(p: &ReadPlans, q: usize, name: &str) -> usize {
    p.plans[q]
        .kernels
        .iter()
        .filter(|k| k.ends_with(name))
        .count()
}

/// Whether `a` is an exit fact of a state whose unit a table names. The step of the record that it
/// speaks of is named by one word, or by the row itself.
fn is_state(a: &AssertData) -> bool {
    let AssertData::Stores { view, target } = a else {
        return false;
    };
    let placed = view
        .cells
        .first()
        .is_some_and(|c| !c.offset.words.is_empty());
    placed && target.group.linear.constant == -2 && target.index.words.len() <= 1
}

/// **Each class says what it takes, and keeps the states for it**: up to eight draft tokens, as far
/// as its rows go, with a place for a state after each of a request's nine rows, or none with the
/// state after its last row alone. A step with a word of each request needs no table that names the
/// rows that emit. The start asks it again (`sizes`).
#[test]
fn a_class_takes_as_many_draft_tokens_as_it_keeps_states_for() -> Result<(), String> {
    let (p, _) = built()?;
    let mut said = vec![];
    for (class, _) in CLASSES {
        let q = find_plan(p, |r| *r == PlanRole::Serving(class));
        let (plan, out) = (&p.deployment.plans[q], &p.built.plans[q]);
        said.push((
            out.has_pick_table,
            out.draft_tokens,
            plan.frame.params[3],
            plan.exit.iter().filter(|a| is_state(a)).count(),
        ));
        let kernels = [
            "conv_runs",
            "gated_delta_runs",
            "conv_drafts",
            "gated_delta_drafts",
            "conv_beside",
            "gated_delta_beside",
        ];
        println!(
            "STATES {class:?}: {:?}",
            kernels.map(|n| (n, runs(p, q, n)))
        );
    }
    let each = 2 * RECURRENT;
    let want = CLASSES.map(|(c, _)| match c.requests {
        n if c.tokens == n => (false, 0, (0, n as i64), each),
        32 if PROMPTS_ALONE.contains(&c.tokens) => (true, 0, (0, 32), each),
        // A request has no more words than its last one and its draft tokens, so a step with
        // prompts gives 288 at most.
        _ => (
            true,
            VERIFIED.min(c.tokens - 1),
            (0, c.tokens.min(c.requests * (VERIFIED + 1)) as i64),
            each * (VERIFIED as usize + 1),
        ),
    });
    assert_eq!(said, want);
    assert_eq!(sizes(&p.built).err(), None);
    Ok(())
}

/// **Each plan that serves keeps its states in one store**, those behind draft tokens too: a server
/// by request slots refuses one with states in two at its start.
#[test]
fn each_plan_keeps_its_states_in_one_store() -> Result<(), String> {
    let (p, _) = built()?;
    let serving = written::serving(p);
    assert_eq!(serving.len(), CLASSES.len());
    for q in serving {
        assert_eq!(
            written::state_stores::<Fp8Library>(&p.deployment, q)?,
            1,
            "plan {q}"
        );
    }
    Ok(())
}

/// **The store of states opens with room for every request that is let in**, beside what one record
/// writes: verified startup's own count, over these plans. The plan check does not ask it, and a
/// start that finds room for fewer requests than its largest record has is refused after the load.
#[test]
fn the_states_have_room_for_every_request() -> Result<(), String> {
    let units = H100_QWEN36_FP8_SPECULATIVE
        .config
        .world
        .recurrent_states
        .ok_or("a target without a number of states")?;
    // A start says the same of it, when it names how many states can stay for chats.
    let aside = states_aside::set_aside(built()?.0, units)?;
    assert_eq!(aside, 32);
    // More are for the states that stay for a chat's next turn.
    assert!(
        units - 1 - aside >= CLASSES[CLASSES.len() - 1].0.requests,
        "{units}"
    );
    Ok(())
}

/// The size of the step that the batcher takes for `requests` that each ask for the token after
/// their last one and have `tries` draft tokens to try, and the rows of it.
fn step(of: &[Option<PlanLimits>], requests: u64, tries: u32) -> (u64, u64, u32) {
    let k = Knobs {
        chunk: 512,
        page: 64,
        grain: 64,
        steps_per_batch: VERIFIED as u32 + 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 262_144,
        pages: 19456,
        window: None,
    };
    let running = |id| Req {
        request_slot: Some(id as u32),
        started: true,
        need: 4,
        draft_tokens: tries,
        ..Req::new(id, 64, 64)
    };
    let queue: Vec<Req> = (0..requests).map(running).collect();
    let taken = pick(&queue, of, k).expect("a record");
    assert_eq!(taken.parts.len() as u64, requests);
    (
        taken.bucket.max_requests,
        taken.bucket.max_steps,
        taken.parts.iter().map(|p| p.steps).sum(),
    )
}

/// **No token of a running request goes through the step for prompts.** Up to 32 requests have
/// their draft tokens tried at once, in a size with four rows for each of so many. Without a draft
/// token up to 8 run there too, with one row each, and more in the step with a row for each of 32.
/// Planted: without that one the batcher takes the 64 rows for prompts.
#[test]
fn a_running_request_never_goes_through_the_step_for_prompts() -> Result<(), String> {
    let mut of = sizes(&built()?.0.built).map_err(|e| format!("{e:?}"))?;
    for n in 1..=32 {
        let least = [1, 2, 4, 8, 16, 24, 32]
            .into_iter()
            .find(|requests| n <= *requests)
            .expect("a size");
        for tries in 0..=DRAFTS as u32 {
            let (requests, rows, each) = match (n, tries) {
                (9.., 0) => (32, 32, 1),
                _ => (least, 4 * least, 1 + tries),
            };
            assert_eq!(
                step(&of, n, tries),
                (requests, rows, n as u32 * each),
                "{n} requests, {tries} draft tokens each"
            );
        }
    }
    // With the text's tokens behind the drafter's a step is as large as its rows, however few
    // requests they are of.
    for (n, tries, size) in [
        (1, 7, (2, 8)),
        (1, 8, (4, 16)),
        (2, 7, (4, 16)),
        (2, 8, (8, 32)),
        (3, 8, (8, 32)),
        (4, 8, (16, 64)),
        (14, 8, (32, 128)),
    ] {
        assert_eq!(
            step(&of, n, tries),
            (size.0, size.1, n as u32 * (1 + tries)),
            "{n} requests, {tries} draft tokens each"
        );
    }
    let words = |s: &PlanLimits| s.max_requests == s.max_steps;
    of.iter_mut()
        .filter(|s| s.as_ref().is_some_and(words))
        .for_each(|s| *s = None);
    assert_eq!(step(&of, 17, 0), (32, 64, 17));
    Ok(())
}

/// **Behind each class stands a plan of the drafter's passes that only proposes tokens**: three
/// behind a record with draft tokens, one behind the others. Every kernel is printed with how often
/// a plan runs it.
#[test]
fn the_drafter_has_a_plan_after_each_class() -> Result<(), String> {
    let (p, _) = built()?;
    let mut found = vec![];
    for (q, plan) in p.plans.iter().enumerate() {
        let PlanRole::Proposes {
            after_class,
            passes,
        } = &plan.role
        else {
            assert!(!proposes_x(&p.deployment, q, &mut 0), "plan {q}");
            continue;
        };
        let mut counts = BTreeMap::new();
        plan.kernels
            .iter()
            .for_each(|k| *counts.entry(k).or_insert(0) += 1);
        println!(
            "STATES plan {q} behind {after_class:?}, {} units",
            p.deployment.plans[q].units.len()
        );
        counts
            .iter()
            .for_each(|(k, n)| println!("STATES plan {q} kernel {n:>2} x {k}"));
        assert!(proposes_x(&p.deployment, q, &mut 0), "plan {q}");
        found.push((*after_class, passes.len() as u64));
    }
    assert_eq!(found, passes_after().collect::<Vec<_>>());
    Ok(())
}

/// **A row whose numbers are not finite is told by its draft tokens**, though the kernel that picks
/// the drafter's words gives word 0 for such a row. Each later pass goes on from the same row, so
/// every draft token is then 0. Behind a decode step a single 0 may be a real draft token and says
/// nothing; behind a prompt's last piece, where one draft token is made, it counts. A first draft
/// token other than 0 clears the row, whatever follows: the first pass had numbers, and only its
/// rows stay in the pages.
///
/// **A kernel whose contract does not say that every result is a token reports such a row itself**:
/// then zeros are draft tokens like others, and the number that is no token says it.
#[test]
fn a_row_without_numbers_is_told_by_its_draft_tokens() -> Result<(), String> {
    let mut plans = target()?.0;
    let mute = drafter(&plans)?.ok_or("no drafter")?.0;
    // The same plans, their pick by a contract without the range of a token.
    let pick = plans
        .deployment
        .policy
        .ops
        .iter()
        .position(|o| o.id == FIRST_LARGEST)
        .ok_or("no pick")? as u64;
    let mut ranges = 0;
    for c in &mut plans.deployment.contracts {
        if c.body.iter().any(|n| n.op == pick) {
            for e in &mut c.events {
                ranges += e.int_post.len();
                e.int_post.clear();
            }
        }
    }
    assert!(ranges > 0, "no pick states a range");
    let reports = drafter(&plans)?.ok_or("no drafter")?.0;
    let class = |rows, steps| {
        let is = |o: &PlanOut| matches!(o.role, PlanRole::Serving(c) if (c.requests, c.tokens) == (rows, steps));
        plans.plans.iter().position(is).ok_or("no such class")
    };
    let judged =
        |writer: &Arc<dyn Drafter>, plan: usize, rows: u32, words: &[i64], wanted: bool| {
            let row_tokens = (0..rows).map(|_| PassValue::Number(7)).collect();
            let request = DraftRequest {
                batch_index: BatchIndex(0),
                first: 0,
                step_inputs: row_tokens,
                resume_step: wanted.then(|| rows - 1),
                resume_token: PassValue::Number(7),
            };
            // The draft tokens of each pass are a tile of their own, 32 words of 64 bits.
            let left: Vec<u8> = words
                .iter()
                .flat_map(|w| [vec![*w], vec![9; 31]].concat())
                .flat_map(i64::to_le_bytes)
                .collect();
            let mut broken = None;
            writer.read_draft_outputs(
                plan as u32,
                &DraftBatch {
                    invocation: InvocationIdWire(0),
                    requests: vec![request],
                },
                &left,
                &mut |_, g| broken = Some(g.has_invalid_output),
            );
            broken.ok_or("no word of the row")
        };
    let said = |plan: usize, rows: u32, words: &[i64]| judged(&mute, plan, rows, words, true);
    let three = class(1, 4)?;
    for (words, broken) in [
        ([9, 0, 0], false),
        ([0, 0, 0], true),
        ([0, 9, 0], false),
        ([0, 0, 9], false),
    ] {
        assert_eq!(said(three, 4, &words)?, broken, "{words:?}");
    }
    let (word, prompt) = (class(32, 32)?, class(32, 512)?);
    assert_eq!(
        [
            said(word, 1, &[0])?,
            said(prompt, 5, &[0])?,
            said(prompt, 5, &[9])?
        ],
        [false, true, false]
    );
    // A piece in the middle of a prompt: the pick takes its last row, and nobody asked for a draft
    // token.
    assert!(!judged(&mute, prompt, 5, &[0], false)?);
    for (plan, rows, words, broken) in [
        (three, 4, &[0, 0, 0][..], false),
        (prompt, 5, &[0], false),
        (three, 4, &[-2, 9, 9], true),
        (three, 4, &[0, 0, -2], true),
        (prompt, 5, &[-2], true),
    ] {
        assert_eq!(
            judged(&reports, plan, rows, words, true)?,
            broken,
            "{words:?} of a pick that reports"
        );
    }
    Ok(())
}

/// **All the plans at once pass every check of `verify_plan`**, each check once and side by side:
/// one after the other they take over a minute.
#[test]
fn the_plan_verifier_accepts_model_and_drafter_together() -> Result<(), String> {
    let (p, m) = built()?;
    verified_check_by_check::<Fp8Library>(m, &p.deployment)
}

/// **Draft tokens beside a prompt are right in the shortest step with prompts too**, where the
/// server has the prompt alone: with them there the plans pass the same checks. So from which size
/// on it has them is a matter of speed.
#[test]
fn draft_tokens_beside_a_prompt_are_right_in_the_shortest_step() -> Result<(), String> {
    let (m, at) = model()?;
    let sizes = (H100_QWEN36_FP8_SPECULATIVE.catalog)().batch_buckets[0]
        .buckets
        .clone();
    let beside: &[_] = &[("pieces beside draft tokens", BatchBucketRange::ANY)];
    let kernels = with_drafts::catalog_for(KernelChoice {
        classes: &sizes,
        preferences: &[beside, PREFERENCES_WITH_DRAFTS].concat(),
    });
    let shortest = |all: &KernelCatalogWire| {
        all.entries
            .iter()
            .filter(|e| e.id.ends_with("conv_beside"))
            .any(|e| {
                e.covers
                    .buckets
                    .iter()
                    .any(|c| c.tokens == PROMPTS_ALONE[0])
            })
    };
    assert_eq!(
        [&kernels, &(H100_QWEN36_FP8_SPECULATIVE.catalog)()].map(shortest),
        [true, false]
    );
    let plans: ReadPlans = plans_with(
        config(PUBLISHED_FP8)?,
        &m,
        (&kernels, &catalog_of_passes()),
        &at,
    )?
    .into();
    verified_check_by_check::<Fp8Library>(&model_of(m.reference.data), &plans.deployment)
}

/// With each contract declared the deployment is certified; with none it is refused for that alone.
/// The check of a deployment takes the plans first, as the test above asks, and then the
/// declarations, which are asked here.
#[test]
fn the_deployment_is_certified_on_made_up_kernels() -> Result<(), String> {
    type Made = Fp8Library<made_up::Kernels>;
    let d = &built()?.0.deployment;
    assert_eq!(
        made_up::undeclared::<Made>(d, vec![None; d.contracts.len()]),
        Some(no_origin())
    );
    assert_eq!(made_up::undeclared::<Made>(d, made_up::origins(d)?), None);
    Ok(())
}

/// **Every kernel of the plans is one that the card declares and lets run**, by the table that a
/// real start asks, not by made-up kernels: those of the steps with draft tokens and of the
/// network's passes, its pick of a word among them. The served targets are asked so beside their
/// whole startup (`served/declared_kernels.rs`); of this one the whole startup takes over two
/// minutes, so it is asked here.
#[test]
fn every_kernel_of_the_plans_is_one_that_the_card_lets_run() -> Result<(), String> {
    type Real = Fp8Library<H100Kernels>;
    let p = built()?.0;
    let d = &p.deployment;
    let origins = origins_of(p.built.origins.clone());
    let units = |(q, plan): (u64, &PlanData)| {
        plan.units
            .iter()
            .map(|u| (q, u.contract.0))
            .collect::<Vec<_>>()
    };
    let all: BTreeSet<(u64, u64)> = (0..).zip(&d.plans).flat_map(units).collect();
    let name = |c: u64| origins[c as usize].as_ref().map(|o| o.name.clone());
    let of = DeclarationCheck::<Real>::of(d, &origins);
    let mut lacks = BTreeMap::new();
    for (q, c) in &all {
        if let DeclaredVerdict::Lacks(why) = of.contract_verdict(PlanIx(*q), ContractIx(*c)) {
            lacks
                .entry(name(*c))
                .or_insert(format!("plan {q}, contract {c}: {why}"));
        }
    }
    assert!(lacks.is_empty(), "{lacks:#?}");
    let picks = all
        .iter()
        .filter(|(_, c)| name(*c).as_deref() == Some("first_largest"))
        .count();
    assert!(
        picks >= CLASSES.len(),
        "{picks} picks of a draft token, and each class has a pass"
    );
    // Planted: the first of the picks by a name that is not in the card's table.
    let (q, c) = *all
        .iter()
        .find(|(_, c)| name(*c).as_deref() == Some("first_largest"))
        .ok_or("no pick")?;
    let mut other = origins_of(p.built.origins.clone());
    other[c as usize].as_mut().ok_or("no origin")?.name = "a_kernel_of_no_card".into();
    let said = DeclarationCheck::<Real>::of(d, &other).contract_verdict(PlanIx(q), ContractIx(c));
    assert!(
        matches!(said, DeclaredVerdict::Lacks(_)),
        "a kernel that the card does not have is taken"
    );
    Ok(())
}

/// **The card holds all plans, the drafter's weights and passes among them, with the target's
/// pages**, by verified startup's own count. The numbers are printed.
#[test]
fn the_plans_fit_the_card() -> Result<(), String> {
    let (p, _) = built()?;
    let load = &p.deployment.plans[find_plan(p, |r| *r == PlanRole::Load)];
    let sizing: Vec<i64> = load.frame.params.iter().map(|(least, _)| *least).collect();
    let card = constants();
    let held = check_placement(&p.built, &sizing, card.first_gpu, u64::MAX)?;
    let pages = H100_QWEN36_FP8_SPECULATIVE
        .config
        .world
        .max_pages
        .unwrap_or(0);
    println!(
        "STATES {pages} pages: {} of {} bytes",
        held.bytes, card.max_plan_device_bytes
    );
    held.report
        .iter()
        .for_each(|l| println!("STATES memory: {l}"));
    assert!(check_placement(
        &p.built,
        &sizing,
        card.first_gpu,
        card.max_plan_device_bytes
    )
    .is_ok());
    Ok(())
}

/// **A fact of a draft pass may have a point for each row of the longest step**, 16,384: the
/// dearest one has more than 8,192 points, the number that every server is allowed.
#[test]
fn a_draft_pass_may_evaluate_a_fact_once_a_row_of_the_longest_step() -> Result<(), String> {
    let (p, _) = built()?;
    let dearest = check_points(&p.built, points_allowed(&p.built))?
        .ok_or("a draft pass evaluates some fact")?;
    assert_eq!(
        (points_allowed(&p.built), dearest.points > 8_192),
        (16_384, true),
        "{dearest:?}"
    );
    Ok(())
}

/// **Every build that the plans launch is in the lists of the root that opens them**: a start would
/// refuse the first that is not.
#[test]
fn the_roots_lists_hold_every_build_that_the_plans_launch() -> Result<(), String> {
    use coral_qwen36_h100_fp8_pins::{QWEN36_FP8_KERNELS, QWEN36_FP8_PICKS};
    let (all, left) = launched::unlisted(
        &built()?.0.deployment,
        &[QWEN36_FP8_KERNELS, QWEN36_FP8_PICKS],
    );
    assert!(all > 20, "{all} kernels");
    assert!(
        left.is_empty(),
        "the lists lack these builds, one of each line: {left:#?}"
    );
    // Planted: without the products the network's first layer is missing, among others.
    let (_, left) = launched::unlisted(&built()?.0.deployment, &[QWEN36_FP8_KERNELS]);
    assert!(
        left.iter().flatten().any(|n| n.starts_with("lt_q36_out")),
        "{left:?}"
    );
    Ok(())
}

/// Every read that a serving plan's event declares of a page pool stays on pages which its rows
/// list, whatever a port takes of it.
#[test]
fn every_declared_read_of_a_pool_stays_on_listed_pages() -> Result<(), String> {
    pool_reads::check_all(built()?.0);
    Ok(())
}

/// Every read of a state's unit is of the unit that a live request's word names, by a table of
/// which the plan's own facts speak. **In the steps with draft tokens beside a prompt each
/// recurrent layer has eighteen reads by one of a request's nine words**: vLLM's convolution and
/// the rule of the pieces go on in place, in the unit that the contract's first launch made of the
/// old state, and are said to read each of the nine places that the contract writes, which is more
/// than they do.
#[test]
fn every_declared_read_of_a_state() -> Result<(), String> {
    let beside = CLASSES
        .iter()
        .map(|(c, _)| *c)
        .filter(|c| c.requests == 32 && ![32, 64, 128].contains(&c.tokens));
    let want: Vec<_> = beside
        .map(|c| (c, 2 * (VERIFIED as usize + 1) * RECURRENT))
        .collect();
    assert_eq!(want.len(), 11);
    assert_eq!(state_reads::check_all(built()?.0), want);
    Ok(())
}

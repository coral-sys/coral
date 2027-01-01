//! **`qualify` asks every contract that a served plan runs**, by steps that the server itself would
//! take: the batcher is given each step of the list, with the sizes, the request slots and the
//! pieces of a prompt that a start of the target gives it, and has to take all of it by the plan
//! that the step is for. A plan without such a step, and a contract that no plan with one runs, are
//! told by name. On a CPU, over the plans that a start of each target that `coral serve` lists has,
//! with its own number of pages, but for the four with a drafter, whose plans are asked in
//! `tests/plans`. A plan that makes or reads the auxiliary inputs of a request, as a picture's
//! rows, is taken by no step of words alone: its steps are asked in
//! `qualify_decide/value_steps.rs`, and what it alone runs is told here and set aside.
//!
//! **The load plan is no step**: it goes once at every start. What it alone runs `qualify` asks by
//! nothing, so each of it has to be one of the launches that a card was asked apart
//! ([`ASKED_APART`]), and is told here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

#[path = "graph_order/qualify/steps.rs"]
mod steps;
#[path = "graph_order/qualify/windows.rs"]
#[allow(dead_code, reason = "where a window begins is asked in qualify_decide")]
mod windows;

use coral_server_scheduling_policy::active_requests::{Dealing, RequestAsk};
use coral_server_scheduling_policy::{pick, Knobs, NextStep, Req};
use coral_kernel_h100::pools::LATENT_16;
use coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{on_one_gpu, ModelPlans, PlanRole};
use coral_oracle::oracle::sample::{allowed, band, cut_by, first_max, SampleSettings, NO_PICK};
use coral_plan_ir::data::{ArgData, ContractData, DeploymentData, DeviceKindData};
use coral_plan_ir::ids::PlanIx;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_plan_schema::token_step::PromptForm;
use coral_server_startup::{piece, request_slots, Application, PolicyOf};
use coral_test_plans::start::{sizes, started};
use coral_tcb::digest::sha256;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::deepseek::LITE;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::qwen36_h100;
use coral_oracle::longest::{longest_in, most_rows, PageStore, REQUESTS, ROWS};
use coral_runtime_requests::PlanLimits;
use std::collections::{BTreeMap, BTreeSet};
use steps::{
    alike, beside, by_lengths, draws_by, draws_elsewhere, ends_at, part, steps_of, Draws, Step,
    LENGTHS,
};
use windows::{
    beside_fewest, bounded_by_the_longest, grown, longest, taken as taken_by_a_run, taken_by_plan,
};

/// The kernel that stores the weights of a product by input, and the outputs and inputs of each of
/// its launches that was asked apart on an MI210, Gemma 3 27B's four and then Llama 3.1 8B's. Each
/// was launched by its contract's own words on all 65,536 patterns of 16 bits, with guards before
/// and behind, and compared bit for bit with the weights transposed on the host. A launch with one
/// group of threads too few failed that comparison each time.
const ASKED_APART: (&str, [(i64, i64); 8]) = (
    "store_by_input_bf16",
    [
        (4_096, 5_376),
        (21_504, 5_376),
        (5_376, 2_048),
        (5_376, 10_752),
        (3_072, 4_096),
        (14_336, 4_096),
        (4_096, 2_048),
        (4_096, 7_168),
    ],
);

/// The outputs and the inputs that the only launch of `c` is given, if it is the kernel of
/// [`ASKED_APART`].
fn stores_by_input(c: &ContractData) -> Option<(i64, i64)> {
    let mut launches = c.events.iter().flat_map(|e| &e.launches);
    let (launch, None) = (launches.next()?, launches.next()) else {
        return None;
    };
    let digest: String = launch.digest.iter().map(|b| format!("{b:02x}")).collect();
    let of_it = LAUNCH_DIGESTS
        .iter()
        .any(|(name, d)| *name == ASKED_APART.0 && *d == digest);
    let number = |at: usize| match launch.args.get(at)? {
        ArgData::Scalar { value, .. }
            if value.words.is_empty() && value.linear.terms.is_empty() =>
        {
            Some(value.linear.constant)
        }
        _ => None,
    };
    of_it.then(|| Some((number(2)?, number(3)?))).flatten()
}

/// A served target as its start has it.
#[derive(Clone)]
struct Served {
    name: &'static str,
    /// The size of each plan; `None` for one that takes no step.
    sizes: Vec<Option<PlanLimits>>,
    /// The ranges of the numbers of each plan's frame, which the engine holds every step to.
    params: Vec<Vec<(i64, i64)>>,
    request_slots: u32,
    pages: usize,
    /// The rows of a page.
    cells: usize,
    /// The rows of the block table's longest list.
    places: usize,
    /// Whether the model keeps states from step to step.
    recurrent_states: bool,
    /// What the target decides of a step.
    policy: PolicyOf,
    /// For each contract that runs a kernel, by the first digits of its digest, the plans that run
    /// it.
    runs: BTreeMap<String, BTreeSet<usize>>,
    /// Those of `runs` that the load plan alone runs, each with what [`stores_by_input`] says of
    /// it.
    at_load: BTreeMap<String, Option<(i64, i64)>>,
    /// The plans that make or read the auxiliary inputs of a request, each with the most requests
    /// and rows of its record. They have no size in `sizes`.
    beside: BTreeMap<usize, (usize, usize)>,
    /// Those of `runs` with a word that the longest request brings to its edge, and those with one
    /// that a request of two rows less would.
    by_length: [BTreeSet<String>; 2],
}

/// Whether a launch of `c` runs a kernel on a GPU: of a copy and a host's work there is nothing to
/// ask.
fn runs_kernel(d: &DeploymentData, c: &ContractData) -> bool {
    c.events.iter().flat_map(|e| &e.launches).any(|l| {
        let on = usize::try_from(l.device)
            .ok()
            .and_then(|i| d.devices.get(i));
        l.peer.is_none() && on.is_some_and(|x| !matches!(x.kind, DeviceKindData::Host))
    })
}

/// `list` pages are the most that the block table holds for one request.
fn served(
    name: &'static str,
    p: &ReadPlans,
    target: &Application,
    at: &Placement,
    list: usize,
) -> Result<Served, String> {
    let of = sizes(&p.built).map_err(|e| format!("{e:?}"))?;
    let d = &p.deployment;
    let mut runs: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut at_load = BTreeMap::new();
    let mut by_length = [BTreeSet::new(), BTreeSet::new()];
    let pages = at
        .pages
        .first()
        .and_then(|n| usize::try_from(*n).ok())
        .ok_or("no pool")?;
    let most = list.min(pages) * to_usize(at.rows_per_page);
    for (q, plan) in d.plans.iter().enumerate() {
        for c in plan
            .units
            .iter()
            .map(|u| to_usize(u.contract.0))
            .collect::<BTreeSet<_>>()
        {
            let k = d.contracts.get(c).ok_or("a unit names no contract")?;
            if runs_kernel(d, k) {
                let bytes =
                    key_bytes(d, PlanIx(q as u64), k).ok_or("a contract without key bytes")?;
                let name: String = sha256(&bytes)[..6]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                for (all, rows) in by_length.iter_mut().zip([most, most - 2]) {
                    all.extend(bounded_by_the_longest(k, rows).then(|| name.clone()));
                }
                if p.built.plans[q].role == PlanRole::Load {
                    at_load.insert(name.clone(), stores_by_input(k));
                }
                runs.entry(name).or_default().insert(q);
            }
        }
    }
    at_load.retain(|name, _| {
        runs[name]
            .iter()
            .all(|q| p.built.plans[*q].role == PlanRole::Load)
    });
    let request_slots = u32::try_from(request_slots(&of, at.slots)).map_err(|e| e.to_string())?;
    let cells = to_usize(at.rows_per_page);
    let params = d.plans.iter().map(|p| p.frame.params.clone()).collect();
    let (places, recurrent_states) = (list * cells, at.recurrent_states.is_some());
    let brings = |(q, p): (usize, &coral_planner_lm::plan::PlanOut)| match &p.role {
        PlanRole::Value(b) | PlanRole::Using(b) => {
            Some((q, (to_usize(b.requests), to_usize(b.tokens))))
        }
        _ => None,
    };
    let beside: BTreeMap<_, _> = p
        .built
        .plans
        .iter()
        .enumerate()
        .filter_map(brings)
        .collect();
    if beside.is_empty() != target.pictures.is_none() {
        return Err(format!(
            "{name}: {} plans for the auxiliary inputs of a request",
            beside.len()
        ));
    }
    Ok(Served {
        name,
        params,
        sizes: of,
        request_slots,
        pages,
        cells,
        places,
        recurrent_states,
        policy: target.policy,
        runs,
        at_load,
        beside,
        by_length,
    })
}

/// The plan by which the batcher takes the whole of `step` as one record.
fn taken(s: &Served, step: &Step) -> Option<usize> {
    let number = |n: usize| u32::try_from(n).expect("a small number");
    let (chunk, grain) = piece(PromptForm::Pieces, &s.sizes, s.cells as u64);
    let k = Knobs {
        chunk: chunk.try_into().ok()?,
        page: number(s.cells),
        grain: grain.try_into().ok()?,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: number(s.places.min(s.pages * s.cells)),
        pages: number(s.pages),
        window: None,
    };
    // A running request's prompt is over: its next token is one that it was given, and what it
    // takes beside that are draft tokens. Of the others the rows are tokens of the prompt.
    let request = |(i, (all, before)): (usize, &(usize, usize))| {
        let input = if step.running { *before } else { *all };
        let mut r = Req::new(i as u64, number(input), number(*before)).at(number(i));
        r.draft_tokens = if step.running {
            number(all - before - 1)
        } else {
            0
        };
        r
    };
    let queue: Vec<Req> = step.requests.iter().enumerate().map(request).collect();
    let (plan, parts): (u32, Vec<u32>) = if queue.iter().any(|r| r.draft_tokens > 0) {
        // The scheduler looks for a plan for draft tokens behind the policy's answer.
        let c = pick(&queue, &s.sizes, k)?;
        (c.plan, c.parts.iter().map(|p| p.steps).collect())
    } else {
        let mut policy = (s.policy)();
        // The longest text goes first where the plans hold little of long prompts: behind another
        // prompt it would wait for a later step, and one that has waited long stands first.
        let mut order: Vec<&Req> = queue.iter().collect();
        if policy.long_prompts().is_some() {
            order.sort_by_key(|r| std::cmp::Reverse(r.len));
        }
        let request = |i: usize| {
            order.get(i).map_or(RequestAsk::default(), |r| RequestAsk {
                runs: true,
                at: r.taken,
                len: r.len,
                ..RequestAsk::default()
            })
        };
        let dealing = Dealing {
            // With as many writers as there can be, for whom a step has the least room.
            most_beside_answers: policy.most_beside_answers(usize::MAX),
            long_prompts: policy.long_prompts(),
            ..k.into()
        };
        let next = NextStep {
            requests: queue.len(),
            request: &request,
            plans: &s.sizes,
            dealing,
        };
        let mut dealt = vec![];
        (
            policy.deal(&next, &mut dealt)?,
            dealt.into_iter().filter(|n| *n > 0).collect(),
        )
    };
    let rows: usize = parts.iter().map(|n| *n as usize).sum();
    (rows == step.rows() && parts.len() == queue.len() && queue.len() <= s.request_slots as usize)
        .then_some(plan as usize)
}

/// Whether a plan of `by` can be taken by a step of tokens alone.
fn by_words(s: &Served, by: &BTreeSet<usize>) -> bool {
    !by.iter().all(|q| s.beside.contains_key(q))
}

/// What the steps `all` leave out: a step that the batcher does not take by a plan of its size, a
/// plan of `s` without one, a contract that none of the plans with one runs, but for those that
/// only the plans for the auxiliary inputs of a request run ([`Served::beside`]), and those that
/// the load plan alone runs where a card was asked them apart. A second plan of a size takes the
/// same records, and a run takes the step by each of the two ([`taken_by_plan`]).
fn gaps(s: &Served, all: &[Step]) -> Vec<String> {
    let mut out = vec![];
    let mut reached = BTreeSet::new();
    for step in all {
        let size = |q: usize| s.sizes[q].map(|b| (to_usize(b.max_requests), to_usize(b.max_steps)));
        match taken(s, step) {
            Some(q) if size(q) == Some(step.size) => {
                reached.extend((0..s.sizes.len()).filter(|other| s.sizes[*other] == s.sizes[q]));
            }
            other => out.push(format!(
                "{}: the step for {:?} goes to {:?}",
                s.name,
                step.size,
                other.and_then(size)
            )),
        }
    }
    let serving = s
        .sizes
        .iter()
        .enumerate()
        .filter_map(|(q, b)| b.map(|b| (q, (b.max_requests, b.max_steps))));
    out.extend(
        serving
            .filter(|(q, _)| !reached.contains(q))
            .map(|(q, b)| format!("{}: no step for plan {q}, {b:?}", s.name)),
    );
    let apart = |c: &String| {
        s.at_load
            .get(c)
            .copied()
            .flatten()
            .is_some_and(|of| ASKED_APART.1.contains(&of))
    };
    let left = s
        .runs
        .iter()
        .filter(|(c, by)| by.is_disjoint(&reached) && by_words(s, by) && !apart(c));
    out.extend(left.map(|(c, by)| {
        format!(
            "{}: contract {c} of the plans {by:?} is run by no step",
            s.name
        )
    }));
    out
}

/// A plan's number as a place in a list.
fn to_usize(x: u64) -> usize {
    usize::try_from(x).expect("a small number")
}

fn own(s: &Served) -> Vec<Step> {
    let of: Vec<_> = s
        .sizes
        .iter()
        .flatten()
        .map(|b| {
            (
                (to_usize(b.max_requests), to_usize(b.max_steps)),
                b.takes_prompts,
            )
        })
        .collect();
    steps_of(&of, s.recurrent_states, s.cells)
}

#[test]
fn every_contract_of_a_served_plan_is_run_by_a_step_of_the_server() -> Result<(), String> {
    let (mi210, gemma, pictures, card, qwen, deepseek, fp8) = (
        &coral_llama31_mi210::MI210,
        &coral_gemma3_mi210::MI210_GEMMA3,
        &coral_gemma3_mi210::MI210_GEMMA3_PICTURES,
        &coral_llama31_h100::H100,
        &coral_qwen36_h100::H100_QWEN36,
        &coral_deepseek2_h100::H100_DEEPSEEK,
        &coral_qwen36_h100_fp8::H100_QWEN36_FP8,
    );
    // The lists of pages: 131,072 rows in pages of 16, and Qwen3.6's 262,144 in pages of 64.
    // DeepSeek's is its kernel's own, for 163,840 rows.
    let (of_16, of_64) = (8_192, 4_096);
    let as_started = |name, target: &Application, planner: ModelPlans, text: &str, list| {
        let s = started(target, planner, text)?;
        served(name, &s.plans.into(), target, &s.at, list)
    };
    // The plans of a target take seconds, and no target needs another's: side by side.
    let all = std::thread::scope(|s| {
        let as_started = &as_started;
        let rows: [(_, &Application, ModelPlans, _, _); 8] = [
            (
                "Llama on one MI210",
                mi210,
                coral_llama31_mi210::plans,
                EIGHT_B,
                of_16,
            ),
            (
                "Llama on two MI210s",
                &coral_llama31_mi210::MI210_TWO,
                coral_llama31_mi210::plans,
                EIGHT_B,
                of_16,
            ),
            (
                "Gemma 3 on two MI210s",
                gemma,
                coral_gemma3_mi210::plans,
                TWENTY_SEVEN_B,
                of_16,
            ),
            (
                "Gemma 3 with pictures on two MI210s",
                pictures,
                coral_gemma3_mi210::plans_with_pictures,
                TWENTY_SEVEN_B,
                of_16,
            ),
            ("Llama on one H100", card, on_one_gpu, EIGHT_B, of_16),
            (
                "Qwen3.6 on one H100",
                qwen,
                on_one_gpu,
                qwen36_h100::PUBLISHED,
                of_64,
            ),
            (
                "DeepSeek on one H100",
                deepseek,
                coral_deepseek2_h100::plans,
                LITE,
                LATENT_16.TABLE_ROW,
            ),
            (
                "Qwen3.6 FP8 on one H100",
                fp8,
                on_one_gpu,
                qwen36_h100::PUBLISHED_FP8,
                of_64,
            ),
        ];
        rows.map(|(name, target, planner, text, list)| {
            s.spawn(move || as_started(name, target, planner, text, list))
        })
        .map(|target| target.join().expect("a target's plans are read"))
        .into_iter()
        .collect::<Result<Vec<Served>, String>>()
    })?;
    // A target that `coral serve` lists, or listed until it was withdrawn, and that is not here
    // would be asked by nobody.
    let listed: BTreeSet<&str> = coral_cli::SERVED
        .iter()
        .chain(coral_cli::WITHDRAWN)
        .map(|t| t.name())
        .collect();
    assert_eq!(
        listed,
        // `qualify` runs no pass of a drafter, so no step is asked here of the targets that have
        // one: their plans are asked in tests/plans, and on a card by the `graph_order` program of
        // each, which takes the model's steps and the passes behind them. the TPU's
        // are here for another reason: `qualify` runs the kernels of a GPU, and a unit of the TPU's
        // plans is a compiled program, so no step of it asks a contract of those targets. They are
        // asked in tests/plans, where no program runs: `merged_mesh.rs` holds each merged unit to
        // the declarations of its parts and to a program in the mesh's table, and
        // `contracts_met.rs` and `served/index_words.rs` go over its contracts as over those of the
        // GPUs. The texts of `tpu` are frozen: `mesh_targets.rs` holds them
        // to that table.
        BTreeSet::from([
            mi210.name,
            gemma.name,
            pictures.name,
            card.name,
            qwen.name,
            deepseek.name,
            fp8.name,
            coral_qwen36_h100_fp8::H100_QWEN36_FP8_SPECULATIVE.name,
            coral_deepseek4_h100::H100_DEEPSEEK4_DRAFTS.name,
            coral_llama31_mi210::drafter::MI210_DRAFTER.name,
            coral_deepseek2_h100::drafter::H100_DEEPSEEK_DRAFTER.name,
            "tpu",
            "tpu-v6e",
        ]),
        "the served and the withdrawn targets"
    );
    // Contracts are asked with the longest request for a fact alone too: those of the real plans,
    // and none for the bound of another length.
    all.iter().for_each(|s| {
        println!(
            "{}: a word at the longest request's edge in {:?}",
            s.name, s.by_length[0]
        )
    });
    assert!(
        all.iter().any(|s| !s.by_length[0].is_empty()),
        "no contract of any target bounds a position or a length"
    );
    assert!(
        all.iter().all(|s| s.by_length[1].is_empty()),
        "a contract is asked for the bound of another length"
    );
    // The plans that no step here takes, and what they alone run: their sizes are those whose steps
    // `qualify_decide/value_steps.rs` asks, and the one of a picture alone.
    for s in &all {
        let sizes: Vec<_> = s.beside.values().copied().collect();
        let asked: &[_] = if s.beside.is_empty() {
            &[]
        } else {
            &[
                (32, 320),
                (32, 384),
                (32, 512),
                (32, 576),
                (32, 704),
                (32, 1024),
                (32, 2048),
                (1, 1),
            ]
        };
        assert_eq!(
            sizes.iter().collect::<BTreeSet<_>>(),
            asked.iter().collect(),
            "{}",
            s.name
        );
        let aside = s.runs.values().filter(|by| !by_words(s, by)).count();
        println!(
            "{}: {} plans for the auxiliary inputs of a request, {aside} contracts that they alone run",
            s.name,
            sizes.len()
        );
        assert_eq!(aside > 0, !s.beside.is_empty(), "{}", s.name);
    }
    let loads: Vec<_> = all
        .iter()
        .filter(|s| !s.at_load.is_empty())
        .map(|s| s.name)
        .collect();
    let with_a_kernel = [
        "Llama on two MI210s",
        "Gemma 3 on two MI210s",
        "Gemma 3 with pictures on two MI210s",
    ];
    assert_eq!(loads, with_a_kernel, "whose load runs a kernel");
    for s in &all {
        let steps = own(s);
        println!(
            "{}: {} contracts, {} steps, {} pages",
            s.name,
            s.runs.len(),
            steps.len(),
            s.pages
        );
        assert!(!s.runs.is_empty(), "{}: no contract", s.name);
        // A model with states is asked for a request that has none too, by the plans that take
        // prompts: the others get running requests alone.
        let begins = steps.iter().any(|x| x.requests.iter().any(|r| r.1 == 0));
        assert!(
            begins || !s.recurrent_states,
            "{}: no step has a request without a state",
            s.name
        );
        assert_eq!(gaps(s, &steps), Vec::<String>::new());
        println!(
            "{}: run at every start and by no step, asked on a card apart: {:?}",
            s.name, s.at_load
        );
        // Planted: one that the load plan alone runs, of a size that no card was asked, is named.
        if let Some(name) = s.at_load.keys().next() {
            let mut other = s.clone();
            other.at_load.insert(name.clone(), Some((4_096, 5_377)));
            let named = gaps(&other, &steps);
            assert!(
                named.len() == 1 && named[0].contains(&format!("contract {name} ")),
                "{named:?}"
            );
        }

        // The further steps of each plan: the batcher may give such a step to another plan. Told,
        // and not held against it.
        for step in steps.iter().flat_map(|x| beside(x, s.cells)) {
            let size = taken(s, &step)
                .and_then(|q| s.sizes[q])
                .map(|b| (to_usize(b.max_requests), to_usize(b.max_steps)));
            println!(
                "{}: for {:?} {:?}, by the batcher in {size:?}",
                s.name,
                step.size,
                step.requests.iter().take(3).collect::<Vec<_>>()
            );
        }

        // A kernel that picks rows is given row 0 in the smaller step of each plan of several
        // requests with more rows than those, and the last row in every step.
        for step in steps
            .iter()
            .filter(|x| x.requests.len() > 1 && x.rows() > x.requests.len())
        {
            let smaller = part(step, s.cells).expect("a smaller step");
            assert_eq!(
                smaller.requests[0].0 - smaller.requests[0].1,
                1,
                "{:?}",
                smaller.requests
            );
            assert!(!alike(&smaller) && smaller.rows() < step.rows());
            assert_ne!(
                step.requests[0].0 - step.requests[0].1,
                1,
                "the full step begins with a prompt"
            );
        }

        // One request as long as the server lets it be: the batcher takes these steps by the same
        // plans.
        let long: Vec<Step> = steps
            .iter()
            .filter_map(|x| longest(x, s.places, s.pages, s.cells, 0))
            .collect();
        assert_eq!(
            long.len(),
            steps.len(),
            "{}: a step has no longer request",
            s.name
        );
        assert_eq!(
            gaps(s, &long),
            Vec::<String>::new(),
            "with one long request"
        );
        for (a, b) in steps.iter().zip(&long) {
            let most = b.requests.iter().map(|r| r.0).max().unwrap_or(0);
            assert_eq!((a.rows(), a.requests.len()), (b.rows(), b.requests.len()));
            assert!(
                !alike(a) && !alike(b),
                "{}: two requests of one length or start: {a:?}, {b:?}",
                s.name
            );
            assert!(
                b.pages(s.cells) <= s.pages && (most == s.places || b.pages(s.cells) == s.pages),
                "{}: {b:?}",
                s.name
            );
        }

        // The longest request that each plan can have, by the ranges of its frame: from one request
        // on and one row, up to the plan's own numbers. So it is alone, and has the whole pool
        // where that is smaller than a row of the block table.
        let store = PageStore {
            table_pages: (s.places / s.cells) as u64,
            units: s.pages as u64,
            cells: s.cells as u64,
        };
        for (q, (size, params)) in s.sizes.iter().zip(&s.params).enumerate() {
            if s.beside.contains_key(&q) {
                continue;
            }
            let Some((size, running)) = size.map(|b| {
                (
                    (to_usize(b.max_requests), to_usize(b.max_steps)),
                    !b.takes_prompts,
                )
            }) else {
                assert_eq!(
                    longest_in(params, &[store]),
                    None,
                    "{}: a plan for no step",
                    s.name
                );
                continue;
            };
            let most = |n: usize| i64::try_from(n).expect("a small number");
            let (rows, requests) = (params[ROWS], params[REQUESTS]);
            assert_eq!(
                (rows, requests),
                (
                    (1, most(size.1)),
                    (1, most(size.0.min(s.request_slots as usize)))
                ),
                "{}",
                s.name
            );
            let l = longest_in(params, &[store]).ok_or("no step for a plan")?;
            println!(
                "{}: the plan of {size:?}: {:?}, the longest of {} rows",
                s.name, l.fewest, l.rows
            );
            assert_eq!(
                to_usize(l.rows),
                s.places.min(s.pages * s.cells),
                "{}: {size:?}",
                s.name
            );
            let step = beside_fewest(
                size,
                running,
                (to_usize(l.fewest.0), to_usize(l.fewest.1)),
                to_usize(l.rows),
            )
            .ok_or("no step")?;
            let live = if size.0 == size.1 { 1 } else { size.1 };
            assert_eq!(
                (step.requests.len(), step.rows()),
                (1, live),
                "{}: {size:?}",
                s.name
            );
            assert!(
                step.pages(s.cells) <= s.pages,
                "{}: {size:?} needs {} pages",
                s.name,
                step.pages(s.cells)
            );
        }

        // What a run asks for contracts with kept rows, by its own choice of the steps: of each
        // plan some step has the longest request, and some step a request that ends inside a page.
        // Without the second nobody asks what an earlier owner of the page left after the last row.
        let most = to_usize(most_rows(&[store]).ok_or("no store")?);
        let of: Vec<_> = s
            .sizes
            .iter()
            .flatten()
            .map(|b| {
                (
                    (to_usize(b.max_requests), to_usize(b.max_steps)),
                    b.takes_prompts,
                )
            })
            .collect();
        let mut plans = BTreeMap::<((usize, usize), bool), (bool, bool)>::new();
        for (step, _, grows) in
            taken_by_a_run(&of, s.recurrent_states, true, (s.pages, s.cells, most))
        {
            let step = grown(&step, grows, most, s.pages, s.cells, 0).unwrap_or(step);
            let has = plans.entry((step.size, step.running)).or_default();
            has.0 |= step.requests.iter().any(|r| r.0 == most);
            has.1 |= step.requests.iter().any(|r| !r.0.is_multiple_of(s.cells));
        }
        assert_eq!(
            plans.len(),
            of.iter().collect::<BTreeSet<_>>().len(),
            "{}: a plan without a step",
            s.name
        );
        let alone = plans
            .keys()
            .filter(|p| p.0 .0 == 1 && p.0 .1.is_multiple_of(s.cells))
            .count();
        println!(
            "{}: {} plans, {alone} of one request whose rows fill pages",
            s.name,
            plans.len()
        );
        let short: Vec<_> = plans.iter().filter(|p| !p.1 .1).map(|p| p.0).collect();
        assert!(
            short.is_empty(),
            "{}: no step of these plans ends inside a page: {short:?}",
            s.name
        );
        // Beside others that leave too few pages no request is so long: then the run takes one step
        // more (`beside_fewest`), whose length is asked above.
        assert!(
            plans.iter().filter(|p| p.0 .0 .0 == 1).all(|p| p.1 .0),
            "{}: {plans:?}",
            s.name
        );

        // Planted: without its last step the plan has none, and the contracts that it alone runs
        // are named; a step of a row more than its class holds goes elsewhere.
        let last = steps.last().ok_or("no step")?.size;
        let short = gaps(s, &steps[..steps.len() - 1]);
        assert!(
            short.iter().any(|g| g.contains("no step for plan")),
            "{short:?}"
        );
        assert!(
            short.iter().any(|g| g.contains("is run by no step")),
            "{short:?}"
        );
        let mut other = steps.clone();
        other[0].requests[0].0 += 1;
        assert!(
            gaps(s, &other).iter().any(|g| g.contains("goes to")),
            "{}: a step of another class, {last:?}",
            s.name
        );
    }
    Ok(())
}

/// **Each plan has a request with the least top-p, one with the largest min-p and one with the
/// largest top-p**, in its full step or in a further one: the numbers that a sampler's contract is
/// bounded by. The first two draw at temperature 1, since a kernel looks at neither for a greedy
/// request; and one of several requests is greedy, or a further step of the plan has one.
#[test]
fn a_plan_has_requests_at_the_ends_of_a_samplers_settings() {
    const ONE: u32 = 0x3f80_0000;
    for size in [
        (1, 1),
        (2, 2),
        (3, 3),
        (7, 7),
        (8, 8),
        (32, 32),
        (1, 7),
        (1, 512),
        (2, 512),
        (32, 64),
        (32, 2_048),
    ] {
        let full = steps_of(&[(size, true)], false, 16).remove(0);
        let all = [vec![full.clone()], beside(&full, 16)].concat();
        let of = |s: &Step| {
            (0..s.requests.len())
                .map(|r| draws_by(s, r))
                .collect::<Vec<_>>()
        };
        let every: Vec<_> = all.iter().flat_map(of).collect();
        let drawn: Vec<[u32; 4]> = every.iter().copied().flatten().map(|x| x.0).collect();
        assert!(drawn.iter().all(|x| x[0] >= ONE), "{size:?}: {drawn:?}");
        assert!(
            drawn.iter().any(|x| x[2..] == [1, 0]),
            "{size:?}: no least top-p"
        );
        assert!(
            drawn.iter().any(|x| x[2..] == [ONE, ONE]),
            "{size:?}: no largest min-p"
        );
        assert!(every.contains(&None), "{size:?}: no greedy request");
        // In the full step alone too, where it has two requests or more, and among its first ones:
        // the check of the values judges those with the step's own numbers.
        assert!(
            size.0 == 1 || of(&full).iter().take(3).flatten().count() == 2,
            "{size:?}"
        );
        // Each word by which a kernel draws has two values in the full step, so another request's
        // can stand in its place: the temperature, the top-k, the two cuts, and whether there is a
        // seed.
        if size.0 > 1 {
            let words = |x: &Option<Draws>| x.unwrap_or(([0, 0, ONE, 0], None));
            let of: Vec<Draws> = of(&full).iter().map(words).collect();
            assert!(
                (0..4).all(|w| of.iter().any(|x| x.0[w] != of[0].0[w])),
                "{size:?}: {of:?}"
            );
            assert!(
                of.iter().any(|x| x.1.is_some()) && of.iter().any(|x| x.1.is_none()),
                "{size:?}: {of:?}"
            );
            // The upper half of a seed that a request names is one that no lower half has, or a
            // kernel that takes the one for the other would be right.
            let seeds: Vec<[u32; 2]> = of.iter().filter_map(|x| x.1).collect();
            assert!(
                seeds
                    .iter()
                    .all(|x| x[1] > 0 && seeds.iter().all(|y| x[1] != y[0])),
                "{size:?}: {seeds:?}"
            );
        }
    }
}

/// **A graph that kept the step's settings gives other tokens under another step's**: a request of
/// the step keeps two tokens at the most, one of another step all of them, and none of those has a
/// tenth of the weight. Planted: with greedy requests there too both keep the one token, and
/// nothing would show.
#[test]
fn old_settings_give_other_tokens_under_another_step() {
    let scores: Vec<f64> = (0..64_u16).map(|j| f64::from(j * 7 % 64) / 2.0).collect();
    let words = |x: Draws| {
        let [temperature, top_k, top_p, min_p] = x.0;
        let s = SampleSettings {
            temperature,
            top_k,
            top_p,
            min_p,
        };
        (0..scores.len())
            .filter(|j| allowed(s, &scores, i64::try_from(*j).expect("small"), band()))
            .count()
    };
    let greedy: Draws = ([0, 0, 0x3f80_0000, 0], None);
    for size in [(1, 1), (2, 2), (3, 3), (7, 7), (32, 32), (32, 512)] {
        let full = steps_of(&[(size, true)], false, 16).remove(0);
        for step in [vec![full.clone()], beside(&full, 16)].concat() {
            for r in 0..step.requests.len() {
                let (own, there) = (draws_by(&step, r).unwrap_or(greedy), draws_elsewhere(r));
                assert!(
                    words(own) <= 2 && words(there) == scores.len(),
                    "{size:?}, request {r}: {own:?}, {there:?}"
                );
                assert_ne!((own.0, own.1), (there.0, there.1));
            }
        }
    }
    assert_eq!(words(greedy), 1);
    let weights: Vec<f64> = scores.iter().map(|x| (x / 64.0).exp()).collect();
    let most = weights.iter().copied().fold(0.0, f64::max);
    assert!(most < 0.1 * weights.iter().sum::<f64>(), "{most}");
    let seeds: BTreeSet<_> = (0..32).map(|r| draws_elsewhere(r).1).collect();
    assert_eq!(seeds.len(), 32, "each request has a seed of its own");
}

/// **A sampler that takes the first row's top-k for all rows** keeps tokens in some step of each
/// plan of several requests that the operator refuses, in a row that the check of the values judges
/// with the step's own numbers. The two requests at the ends show nothing of it: whatever their
/// top-k, one token is left.
#[test]
fn a_sampler_that_takes_the_first_rows_top_k_is_refused() {
    let scores: Vec<f64> = (0..64_u16).map(|j| f64::from(j * 7 % 64) / 8.0).collect();
    let of = |x: Option<Draws>| {
        let [temperature, top_k, top_p, min_p] = x.map_or([0, 0, 0x3f80_0000, 0], |x| x.0);
        SampleSettings {
            temperature,
            top_k,
            top_p,
            min_p,
        }
    };
    // The tokens that the wrong kernel keeps for `s` and the operator refuses.
    let wrong = |s: SampleSettings, first: SampleSettings| {
        let kept = cut_by(
            SampleSettings {
                top_k: first.top_k,
                ..s
            },
            &scores,
            0.0,
        );
        let refused = |j: &usize| {
            kept[*j].is_none() && !allowed(s, &scores, i64::try_from(*j).expect("small"), band())
        };
        if s.greedy() {
            0
        } else {
            (0..scores.len()).filter(refused).count()
        }
    };
    // Plans of two and three requests with more rows have it in the step that does not fill them.
    let few = [(2, 3), (2, 64), (2, 512), (3, 4), (3, 64), (3, 512)];
    for size in [
        (2, 2),
        (3, 3),
        (7, 7),
        (24, 24),
        (32, 32),
        (32, 64),
        (32, 2_048),
    ]
    .into_iter()
    .chain(few)
    {
        let full = steps_of(&[(size, true)], false, 16).remove(0);
        let (mut shown, mut at_the_ends) = (0, 0);
        for step in [vec![full.clone()], beside(&full, 16)].concat() {
            let rows: Vec<SampleSettings> = (0..step.requests.len().min(4))
                .map(|r| of(draws_by(&step, r)))
                .collect();
            for s in &rows {
                let n = wrong(*s, rows[0]);
                *(if s.top_p == 1 || s.min_p > 0 {
                    &mut at_the_ends
                } else {
                    &mut shown
                }) += n;
            }
        }
        assert!(
            shown > 0 && at_the_ends == 0,
            "{size:?}: {shown} tokens, {at_the_ends} of them at the ends"
        );
    }
}

/// **A kernel that is wrong at the last position alone, as one that turns that row by the angle
/// before it, is right in every step of a plan but in the one with the longest request**, and there
/// the row is one of the last ones, which the check of the values judges with the step's own
/// numbers.
#[test]
fn a_kernel_that_is_wrong_at_the_last_position_is_seen_by_the_longest_request_alone() {
    // The pool has room for the longest request beside 31 others of some pages each.
    let (most, pages, cells) = (4_096, 2_048, 16);
    let positions = |s: &Step| {
        s.requests
            .iter()
            .flat_map(|(all, before)| *before..*all)
            .collect::<Vec<_>>()
    };
    let wrong = |s: &Step| {
        let at = positions(s);
        (0..at.len())
            .filter(|i| at[*i].min(most - 2) != at[*i])
            .map(|i| at.len() - i)
            .collect::<Vec<_>>()
    };
    for size in [
        (1, 1),
        (2, 2),
        (3, 3),
        (7, 7),
        (24, 24),
        (32, 64),
        (32, 768),
    ] {
        let full = steps_of(&[(size, true)], false, cells).remove(0);
        for step in [vec![full.clone()], beside(&full, cells)].concat() {
            assert_eq!(wrong(&step), [0_usize; 0], "{size:?}: {step:?}");
        }
        let long = longest(&full, most, pages, cells, 0).expect("a longer request");
        assert_eq!(wrong(&long), [1], "{size:?}: the last row of the step");
    }
}

/// **Each plan has a row with token 0 and one with the last token of the vocabulary**, in its full
/// step or in a further one: rows that the step takes in, no two of them one, and the last ones.
#[test]
fn a_plan_has_rows_with_both_ends_of_the_vocabulary() {
    let sizes = [
        (1, 1),
        (2, 2),
        (3, 3),
        (7, 7),
        (8, 8),
        (32, 32),
        (1, 7),
        (1, 512),
        (2, 512),
        (32, 64),
        (32, 2_048),
    ];
    for (size, prompts) in sizes
        .into_iter()
        .flat_map(|size| [(size, true), (size, false)])
    {
        let full = steps_of(&[(size, prompts)], false, 16).remove(0);
        let all = [vec![full.clone()], beside(&full, 16)].concat();
        for step in &all {
            let at: Vec<(usize, usize)> = ends_at(step).into_iter().flatten().collect();
            assert_eq!(at.len(), step.rows().min(2), "{step:?}");
            assert!(
                at.iter()
                    .all(|(r, place)| (step.requests[*r].1..step.requests[*r].0).contains(place)),
                "{step:?}"
            );
            assert!(at.len() < 2 || at[0] != at[1], "{step:?}");
            // The row that ends the step is one of them.
            let last = step.requests.len() - 1;
            assert!(at.contains(&(last, step.requests[last].0 - 1)), "{step:?}");
        }
        for (end, name) in ["token 0", "the last token"].into_iter().enumerate() {
            assert!(
                all.iter().any(|x| ends_at(x)[end].is_some()),
                "{size:?}, prompts {prompts}: no row with {name}"
            );
        }
    }
}

/// Whether a wrong sampler finds no token under these settings.
type FindsNoToken = fn(&SampleSettings) -> bool;

/// **A sampler that is wrong at one of these ends alone is refused under the settings of that end,
/// and under no other**: one that takes the least top-p for 0, and one that asks for more than the
/// min-p's share of the largest weight. Neither finds a token there. Under a greedy request both
/// are right, so a step of such requests alone says nothing of them.
#[test]
fn a_sampler_that_is_wrong_at_one_end_is_refused_there_alone() {
    let one = steps_of(&[((1, 1), true)], false, 16).remove(0);
    let all = [vec![one.clone()], beside(&one, 16)].concat();
    let mut drawn: Vec<[u32; 4]> = all
        .iter()
        .map(|s| draws_by(s, 0).map_or([0, 0, 0x3f80_0000, 0], |x| x.0))
        .collect();
    drawn.sort_unstable();
    drawn.dedup();
    let row: Vec<f64> = (0..64_u16).map(|j| f64::from(j * 7 % 64) / 8.0).collect();
    let top = i64::try_from(first_max(&row).expect("a score")).expect("a small number");
    // By the bits of the settings, whether each of the two kernels finds no token.
    let wrong: [(&str, FindsNoToken); 2] = [
        ("the least top-p taken for 0", |s| {
            !s.greedy() && !f32::from_bits(s.top_p).is_normal()
        }),
        ("more than the min-p's share asked for", |s| {
            !s.greedy() && f32::from_bits(s.min_p) >= 1.0
        }),
    ];
    let mut refused: BTreeMap<&str, Vec<[u32; 2]>> = BTreeMap::new();
    for [temperature, top_k, top_p, min_p] in drawn {
        let s = SampleSettings {
            temperature,
            top_k,
            top_p,
            min_p,
        };
        assert!(
            allowed(s, &row, top, band()),
            "{s:?}: the most likely token"
        );
        for (name, no_token) in &wrong {
            let pick = if no_token(&s) { NO_PICK } else { top };
            if !allowed(s, &row, pick, band()) {
                refused.entry(name).or_default().push([top_p, min_p]);
            }
        }
    }
    let ends = [
        (wrong[0].0, vec![[1, 0]]),
        (wrong[1].0, vec![[0x3f80_0000; 2]]),
    ];
    assert_eq!(refused, BTreeMap::from(ends));
}

/// Where no size stands twice, a run takes the steps that it took when it went by sizes, in the
/// same order, each with the plan that has its size.
#[test]
fn plans_of_different_sizes_have_the_steps_of_their_sizes() {
    let sizes = [
        ((32, 2048), true),
        ((1, 1), true),
        ((32, 32), true),
        ((32, 64), true),
        ((8, 8), false),
        ((8, 64), true),
    ];
    let plans: Vec<_> = sizes.into_iter().enumerate().collect();
    for (recurrent_states, asked) in [(false, true), (true, true), (false, false)] {
        let pool = (3_264, 16, 131_072);
        let by_plan = taken_by_plan(&plans, recurrent_states, asked, pool);
        let steps: Vec<_> = by_plan.iter().map(|x| x.1.clone()).collect();
        assert_eq!(steps, taken_by_a_run(&sizes, recurrent_states, asked, pool));
        assert!(steps.len() >= sizes.len());
        assert!(by_plan
            .iter()
            .all(|(q, (step, ..))| sizes[*q].0 == step.size));
    }
}

/// Two plans of one size: each has all steps of the size, by its own number. The steps by sizes
/// alone know one of them.
#[test]
fn two_plans_of_one_size_have_each_its_own_steps() {
    let (size, pool) = (((32, 1024), true), (3_264, 16, 131_072));
    let by_plan = taken_by_plan(
        &[(9, size), (0, ((1, 1), true)), (14, size)],
        false,
        true,
        pool,
    );
    let of = |plan: usize| {
        by_plan
            .iter()
            .filter(|x| x.0 == plan)
            .map(|x| x.1.clone())
            .collect::<Vec<_>>()
    };
    let once = taken_by_a_run(&[size], false, true, pool);
    assert!(once.len() > 1, "{once:?}");
    assert_eq!((of(9), of(14)), (once.clone(), once.clone()));
    assert_eq!(taken_by_a_run(&[size, size], false, true, pool), once);
    let order: Vec<usize> = by_plan.iter().map(|x| x.0).collect();
    assert!(order.is_sorted(), "{order:?}");
}

/// **A request of a plan's steps ends at each length**, at the sizes of the served plans, each step
/// with the rows of its plan and within the pool; a plan of many requests has them in one. A
/// request alone ends at those beyond the rows of its plan. **Planted**: with a pool or a table too
/// small for the longest of them those are named, and all others are still there.
#[test]
fn a_request_ends_at_each_length() {
    let ends = |all: &[Step]| -> BTreeSet<usize> {
        all.iter()
            .flat_map(|s| s.requests.iter().map(|r| r.0))
            .collect()
    };
    for (size, running, count) in [
        ((1, 1), true, 19),
        ((1, 1024), false, 9),
        ((1, 2432), false, 5),
        ((2, 2), true, 10),
        // One row over: a request takes in one, and the last one has no length.
        ((2, 3), false, 19),
        ((7, 8), false, 4),
        ((31, 32), false, 1),
        ((8, 8), true, 3),
        ((8, 512), false, 3),
        ((32, 32), true, 1),
        ((32, 1024), false, 1),
        ((32, 2048), false, 1),
    ] {
        let every: BTreeSet<usize> = LENGTHS
            .into_iter()
            .filter(|l| size.0 > 1 || *l > size.1)
            .collect();
        let (steps, left) = by_lengths(size, running, 16, (131_056, 16_000), 1, &LENGTHS);
        assert!(left.is_empty(), "{size:?}: {left:?}");
        assert_eq!(steps.len(), count, "{size:?}");
        assert!(every.is_subset(&ends(&steps)), "{size:?}: {steps:?}");
        for s in &steps {
            assert_eq!((s.requests.len(), s.rows()), size);
            assert!(s.pages(16) <= 16_000, "{size:?}: {} pages", s.pages(16));
            assert!(s
                .requests
                .iter()
                .all(|(all, before)| *before > 0 && all > before));
        }
        // 65,537 rows are 4,097 pages, and 32,769 are 2,049.
        let (steps, left) = by_lengths(size, running, 16, (131_056, 3_500), 1, &LENGTHS);
        assert_eq!(left, [65_537], "{size:?}");
        let rest: BTreeSet<usize> = every.iter().copied().filter(|l| *l != 65_537).collect();
        assert!(rest.is_subset(&ends(&steps)) && steps.iter().all(|s| s.pages(16) <= 3_500));
        let (_, left) = by_lengths(size, running, 16, (9_000, 16_000), 1, &LENGTHS);
        assert_eq!(left, [16_385, 32_769, 65_537], "{size:?}");
    }
}

/// Lengths that a command names stand in the place of the others: a step ends at each of them and
/// at none of the others, and one that no request may have is told.
#[test]
fn lengths_that_are_named_stand_in_the_place_of_the_others() {
    let named = [49, 768, 98_305, 131_040, 200_000];
    let (steps, left) = by_lengths((32, 64), false, 16, (131_040, 16_000), 1, &named);
    assert_eq!(left, [200_000]);
    let ends: BTreeSet<usize> = steps
        .iter()
        .flat_map(|s| s.requests.iter().map(|r| r.0))
        .collect();
    assert!(named[..4].iter().all(|l| ends.contains(l)), "{ends:?}");
    assert!(
        !ends.contains(&65_537) && !ends.contains(&1_025),
        "{ends:?}"
    );
    // Each of a request alone has a step of its own.
    let (steps, left) = by_lengths((1, 512), false, 16, (131_040, 16_000), 1, &named);
    assert_eq!((steps.len(), left), (3, vec![200_000]));
}

/// In a plan whose rows read a picture of 256 rows, as Gemma's of two MI210s, the last request has
/// room for it, 258 rows, in each step in which others end at the lengths, and no other request has
/// a picture. **Planted**: in a plan with no room for a picture beside its requests no length is
/// taken.
#[test]
fn a_request_with_a_picture_stands_beside_those_that_end_at_each_length() {
    for (rows, count) in [(320, 5), (512, 1), (576, 1), (704, 1), (1024, 1), (2048, 1)] {
        let (steps, left) = by_lengths((32, rows), false, 16, (131_056, 16_000), 258, &LENGTHS);
        assert!(left.is_empty(), "{rows}: {left:?}");
        assert_eq!(steps.len(), count, "{rows}");
        let ends: BTreeSet<usize> = steps
            .iter()
            .flat_map(|s| s.requests.iter().take(31).map(|r| r.0))
            .collect();
        assert!(LENGTHS.iter().all(|l| ends.contains(l)), "{rows}: {ends:?}");
        for s in &steps {
            assert_eq!((s.requests.len(), s.rows()), (32, rows));
            let live: Vec<usize> = s
                .requests
                .iter()
                .map(|(all, before)| all - before)
                .collect();
            assert!(live[31] >= 258 && live[..31].iter().all(|n| (1..256).contains(n)));
        }
    }
    let (steps, left) = by_lengths((32, 288), false, 16, (131_056, 16_000), 258, &LENGTHS);
    assert_eq!((steps.len(), left.len()), (0, LENGTHS.len()));
}

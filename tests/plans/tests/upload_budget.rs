//! **What a served step uploads stays small**: the plans of every target, built as a start builds
//! them, against the budget of `coral_test_plans::budget`. Each model has a few layers of each
//! kind, for the uploads carry a step's tokens and tables, and no layer has one of its own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::data::{DeploymentData, LinearData};
use coral_plan_verifier::from_wire::deployment_of;
use coral_planner_lm::plan::PlanRole;
use coral_cli::{
    DEEPSEEK2_ON_TPU, DEEPSEEK4_ON_TPU, GEMMA_ON_TPU, GEMMA_PICTURES_ON_TPU, LLAMA_ON_TPU_V6E,
};
use coral_model_qwen36::with_drafter::VERIFIED_DRAFT_TOKENS;
use coral_qwen36_h100_fp8::H100_QWEN36_FP8_SPECULATIVE;
use coral_test_plans::budget::{
    is_upload, lies_in, most_bytes, step_bytes, unread_uploads, upload_bytes, A_ROW,
};

#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the model, which a startup is handed beside the plans"
)]
mod as_started;
#[path = "../support/few_layers.rs"]
mod few_layers;
use as_started::{started, TARGETS};
use few_layers::few_layers;

/// One serving plan: its place, and the most rows and requests that a step of it has.
type Step = (usize, u64, u64);

/// **The tables with a word for each row that a step of DeepSeek-V4 on the mesh uploads**, by what
/// its contracts call them, with the bytes a row. They are 84, over the [`A_ROW`] of the others:
/// its attention reads five stores of rows, blocks of 4 and of 128 among them, and each has its own
/// tables of where a row goes and of how many blocks are closed at it. Made shorter they would be
/// other contracts.
const A_ROW_OF_DEEPSEEK4: [(&str, u64); 17] = [
    ("`slots_2`: its place among the entries of closed blocks", 8),
    ("`slots` of the window's store", 8),
    ("`slots` of the raw rows of blocks of 4", 8),
    ("`pos`: its position", 8),
    ("`low` of a window: the first position that it reads", 4),
    (
        "`had` of a window: how many rows from there on were kept before the step",
        4,
    ),
    ("`closed_4`: the blocks of 4 closed at it", 4),
    ("`closed_128`: those of 128", 4),
    (
        "`low` of an entry of 4: the first position that it is made of",
        4,
    ),
    (
        "`had` of an entry of 4: how many rows from there on were kept before the step",
        4,
    ),
    (
        "`nth` of blocks of 4: which of those that end in the step it ends",
        4,
    ),
    ("`nth` of blocks of 128", 4),
    ("`seat`: its group, or its small place", 4),
    ("`front`: the first row of that", 4),
    ("`has`: whether it takes a pick of an earlier step", 4),
    ("`src`: which pick", 4),
    ("`leaf`: the host's token", 4),
];

/// The plans of one target on one number of GPUs.
struct Served {
    name: String,
    gpus: u64,
    /// The bytes that a step may stage for each row.
    a_row: u64,
    steps: Vec<Step>,
    /// After how many rows of its own a request may leave a state in one step, where that is more
    /// than one, else 0.
    states: u64,
    d: DeploymentData,
}

/// Whether `name` is one of Gemma 3's targets on a TPU. They serve all 62 layers alone, which takes
/// minutes, and the bar has half a minute for a file: they are asked once a day.
fn whole_gemma(name: &str) -> bool {
    [GEMMA_ON_TPU.name, GEMMA_PICTURES_ON_TPU.name].contains(&name)
}

/// Those of every target on each number of its GPUs, built side by side: of [`whole_gemma`], or of
/// all the others.
fn served(gemma: bool) -> Result<Vec<Served>, String> {
    std::thread::scope(|s| {
        let one = |target: &coral_server_startup::Application, config: &str| {
            let gpus = target.config.world.devices;
            let name = format!("{} on {gpus} GPUs", target.name);
            // These serve the published model alone and refuse it with fewer layers.
            let whole = [LLAMA_ON_TPU_V6E.name, DEEPSEEK2_ON_TPU.name];
            let text = if whole.contains(&target.name) || whole_gemma(target.name) {
                config.to_string()
            } else {
                few_layers(config)?
            };
            let built = started(target, &text)
                .map_err(|e| format!("{name}: {e}"))?
                .plans;
            let class = |(i, role): (usize, &PlanRole)| match role {
                PlanRole::Serving(c) => Some((i, c.tokens, c.requests)),
                _ => None,
            };
            let steps = built
                .plans
                .iter()
                .map(|p| &p.role)
                .enumerate()
                .filter_map(class)
                .collect();
            Ok(Served {
                name,
                gpus: gpus as u64,
                a_row: if target.name == DEEPSEEK4_ON_TPU.name {
                    A_ROW_OF_DEEPSEEK4.iter().map(|(_, bytes)| bytes).sum()
                } else {
                    A_ROW
                },
                steps,
                // The one target that keeps a state behind each token that it verifies.
                states: if target.name == H100_QWEN36_FP8_SPECULATIVE.name {
                    1 + VERIFIED_DRAFT_TOKENS
                } else {
                    0
                },
                d: deployment_of(built.deployment),
            })
        };
        let all: Vec<_> = TARGETS
            .iter()
            .filter(|(t, _)| whole_gemma(t.name) == gemma)
            .map(|(t, config)| s.spawn(move || one(t, config)))
            .collect();
        all.into_iter()
            .map(|t| t.join().map_err(|_| "a target's plans panicked")?)
            .collect()
    })
}

/// The bytes that step `(i, rows, reqs)` of `d` stages if one of its uploads writes a table of one
/// word more than the budget has, with the facts that the upload states and without.
fn with_a_large_upload(
    d: &mut DeploymentData,
    (i, most): (usize, u128),
) -> Result<[u128; 2], String> {
    let of = |c: usize| {
        d.contracts[c]
            .events
            .iter()
            .position(|e| is_upload(d, e) && !e.writes.is_empty())
            .map(|e| (c, e))
    };
    let (c, e) = d.plans[i]
        .units
        .iter()
        .find_map(|u| of(u.contract.0 as usize))
        .ok_or("no upload")?;
    let words = i64::try_from(most / 4 + 1).map_err(|e| e.to_string())?;
    let was = d.contracts[c].events[e].clone();
    d.contracts[c].events[e].writes[0].bounds = vec![LinearData {
        constant: words,
        terms: vec![],
        stride_terms: vec![],
    }];
    let stated = step_bytes(d, i);
    d.contracts[c].events[e].int_post.clear();
    let bare = step_bytes(d, i);
    d.contracts[c].events[e] = was;
    Ok([stated, bare])
}

/// Every serving step of every target stays in the budget, and none does with one upload too large,
/// whether that states a fact of what it wrote or none. The budget sees a word for each place of a
/// context of 131,072 tokens in a step of 4,096 rows.
#[test]
fn every_served_step_stays_in_the_upload_budget() -> Result<(), String> {
    stays_in_the_budget(false)
}

/// The same of Gemma 3 on a TPU.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn every_step_of_gemma_on_a_tpu_stays_in_the_upload_budget() -> Result<(), String> {
    stays_in_the_budget(true)
}

fn stays_in_the_budget(gemma: bool) -> Result<(), String> {
    assert!(most_bytes(1, A_ROW, 4096, 32, 1 + VERIFIED_DRAFT_TOKENS) < 4 * 131_072);
    let mut over = vec![];
    for mut s in served(gemma)? {
        let mut fullest = (0, 0, 0, 0);
        // A target with more bytes a row needs them: with the others' number a step would be over.
        let needs_more = s.a_row == A_ROW
            || s.steps.iter().any(|(i, rows, reqs)| {
                step_bytes(&s.d, *i) > most_bytes(s.gpus, A_ROW, *rows, *reqs, s.states)
            });
        assert!(
            needs_more,
            "{}: {} bytes a row for nothing",
            s.name, s.a_row
        );
        for (i, rows, reqs) in s.steps {
            let (bytes, most) = (
                step_bytes(&s.d, i),
                most_bytes(s.gpus, s.a_row, rows, reqs, s.states),
            );
            assert!(bytes > 0, "{} plan {i}: no upload was found", s.name);
            println!(
                "{} plan {i}: {bytes} bytes of {most} for {rows} rows of {reqs} requests",
                s.name
            );
            fullest = fullest.max((bytes * 100 / most, bytes, rows, i));
            if bytes > most {
                over.push(format!(
                    "{} plan {i}: {rows} rows of {reqs} requests stage {bytes} bytes, over {most}: {:?}",
                    s.name,
                    upload_bytes(&s.d, i)
                ));
            }
            let large = with_a_large_upload(&mut s.d, (i, most))?;
            assert!(
                large.iter().all(|b| *b > most),
                "{} plan {i}: {large:?} bytes with a large upload, {most} allowed",
                s.name
            );
        }
        println!(
            "{}: the fullest step fills {} % of its budget, {} bytes for {} rows: {:?}",
            s.name,
            fullest.0,
            fullest.1,
            fullest.2,
            upload_bytes(&s.d, fullest.3)
        );
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
    Ok(())
}

/// Some launch of the step's own plan reads each block that the step uploads, on every target. With
/// the reads of one block taken out, that block is named.
#[test]
fn every_upload_is_read_by_a_launch_of_its_step() -> Result<(), String> {
    uploads_are_read(false)
}

/// The same of Gemma 3 on a TPU.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn every_upload_of_gemma_on_a_tpu_is_read_by_a_launch_of_its_step() -> Result<(), String> {
    uploads_are_read(true)
}

fn uploads_are_read(gemma: bool) -> Result<(), String> {
    let (mut unread, mut asked) = (vec![], 0);
    for mut s in served(gemma)? {
        for (i, rows, _) in &s.steps {
            asked += 1;
            let left = unread_uploads(&s.d, *i);
            if !left.is_empty() {
                unread.push(format!(
                    "{} plan {i}, {rows} rows: no launch reads the uploaded buffers {left:?}",
                    s.name
                ));
            }
        }
        let i = s.steps.first().ok_or("a target without a step")?.0;
        let sent = s.d.plans[i]
            .units
            .iter()
            .flat_map(|u| &s.d.contracts[u.contract.0 as usize].events)
            .filter(|e| is_upload(&s.d, e))
            .find_map(|e| e.writes.first()?.cells.first())
            .ok_or("no upload")?
            .buffer
            .0;
        for e in s.d.contracts.iter_mut().flat_map(|c| &mut c.events) {
            e.reads.retain(|v| !lies_in(v, sent));
        }
        assert!(
            unread_uploads(&s.d, i).contains(&sent),
            "{} plan {i}: buffer {sent} without a reader was not seen",
            s.name
        );
    }
    assert!(asked > 0, "no step was asked");
    println!("{asked} steps asked");
    assert!(unread.is_empty(), "{}", unread.join("\n"));
    Ok(())
}

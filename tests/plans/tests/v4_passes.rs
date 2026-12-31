//! **The passes of DeepSeek-V4's drafter, as the server writes them, are taken by the facts of
//! their own plans**: behind a step of each size, and with each number of rows that a request can
//! have in it. The plan verifier asks the plans and not what a server gives them, so without this
//! test a pass that its plan refuses is seen by a whole start alone: a server then answers rightly
//! and guesses nothing. No GPU runs.
//!
//! One test asks all, for the plans of V4 are built once and each plan of the drafter is opened
//! once. The model is cut to one layer of each make: the drafter's plans do not go by the layers in
//! front of it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_decode_rules::token::rule::token_links_exec;
use coral_deepseek4_h100::H100_DEEPSEEK4_DRAFTS;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::record_check::plain::{
    build_plain, PlainFault, ProposingInvocation,
};
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::{PassPositions, PassInputs};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_uploads::{
    open_uploads, BlockUpload, BlockUploads,
};
use coral_runtime_table_checks::staged_facts::record_writer::plain::{
    open_plain_writer, PlainRun, ProposingPlanWriter,
};
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::start::drafter;
use coral_server_worker::wire::{
    InvocationIdWire, IntKind, PassPositionsWire, PassWire, PassValue, BatchIndex,
};
use coral_server_worker::{DraftBatch, DraftRequest, Drafter};
use coral_test_plans::read::{run_by, ReadPlans};
use coral_test_plans::v4_slice::one_of_each_make;
use coral_spec::model::value::WordKindData;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use vstd::prelude::Ghost;

#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the list of targets, and the model beside the plans"
)]
mod as_started;

/// The words of a page.
const PAGE: u32 = 128;

/// A plan of the drafter as a start opens it: the uploads of its block, and who writes that.
type Opened = (Vec<BlockUpload>, ProposingPlanWriter);

/// V4's plans with its drafter, each of the drafter's opened, and the server's own writer of its
/// passes.
struct Asked {
    p: ReadPlans,
    opened: BTreeMap<usize, Opened>,
    writes: Arc<dyn Drafter>,
}

impl Asked {
    fn new() -> Result<Asked, String> {
        let target = &H100_DEEPSEEK4_DRAFTS;
        let p = ReadPlans::from(as_started::started(target, &one_of_each_make()?)?.plans);
        let writes = drafter(&p.built)?.ok_or("no drafter")?.0;
        let d = &p.deployment;
        let input = token_links_exec(&d.policy.decode[0].attributes).input_node;
        let open = |q: usize| -> Result<Opened, String> {
            let places = open_places(d, q, &mut 0).map_err(|e| format!("plan {q}: {e:?}"))?;
            let uploads = open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0)
                .map_err(|e| format!("plan {q}: {e:?}"))?;
            // The model has more tokens than 16 bits can name, and says so.
            let writer = open_plain_writer(d, q, &places, &uploads, input, true, &mut 0);
            Ok((uploads, writer.map_err(|e| format!("plan {q}: {e:?}"))?))
        };
        let proposes = |q: &usize| matches!(p.plans[*q].role, PlanRole::Proposes { .. });
        let opened = std::thread::scope(|s| {
            let all: Vec<_> = (0..p.plans.len())
                .filter(proposes)
                .map(|q| (q, s.spawn(move || open(q))))
                .collect();
            all.into_iter()
                .map(|(q, t)| Ok((q, t.join().expect("a plan")?)))
                .collect::<Result<_, String>>()
        })?;
        Ok(Asked { p, opened, writes })
    }

    /// The sizes of a step, each with its plan.
    fn sizes(&self) -> impl Iterator<Item = (u32, BatchBucketWire)> + '_ {
        (0..).zip(&self.p.plans).filter_map(|(q, o)| match &o.role {
            PlanRole::Serving(class) => Some((q, *class)),
            _ => None,
        })
    }

    /// What a pass is refused for by its plan, as the engine asks it before it sends one. Request
    /// `s` has `each` pages of its own, one behind the other, and of the network's own rows there
    /// each from `first_row` on is its own.
    fn judged(
        &self,
        pass: &PassWire,
        (requests, each): (u32, u32),
        first_row: u32,
    ) -> Result<usize, PlainFault> {
        let (p, d, q) = (&self.p, &self.p.deployment, pass.plan as usize);
        let (uploads, writer) = &self.opened[&q];
        // The table of the store that keeps every step: a row a request slot, and in it a place for
        // each page of the longest text.
        let is = |(_, h, _): &&(_, Home, _)| *h == Home::Shared("table".into());
        let table = p.plans[q]
            .homes
            .iter()
            .find(is)
            .expect("the table of the store that keeps every step")
            .2
             .0;
        let frame = &d.plans[q].frame;
        let b = &frame.buffers[table as usize];
        let tiles =
            &frame.allocs[b.alloc as usize].tiles[b.first as usize..(b.first + b.count) as usize];
        let bytes: i64 = tiles.iter().map(|t| t.constant).sum();
        let rows = usize::try_from(frame.params[4].0).expect("the rows of the table");
        let pages: Vec<Vec<u32>> = (0..requests)
            .map(|s| (s * each..(s + 1) * each).collect())
            .collect();
        let lent: Vec<&[u32]> = pages.iter().map(Vec::as_slice).collect();
        let own = vec![0; requests as usize];
        let table = BlockTable::after_step(35_840, rows, bytes as usize / 4 / rows, &lent, own)
            .expect("the table");
        let number = |w: &PassValue| match *w {
            PassValue::Number(n) => n,
            PassValue::Cell {
                batch_index: BatchIndex(batch_index),
                at,
            } if at < each * PAGE => i64::from((batch_index * each + at / PAGE) * PAGE + at % PAGE),
            PassValue::HeldLength { to, .. } => to.into(),
            PassValue::OwnFirst { .. } => i64::from(first_row),
            other => panic!("{other:?}"),
        };
        let words: Vec<Vec<i64>> = pass
            .runs
            .iter()
            .map(|r| r.words.iter().map(number).collect())
            .collect();
        let kind = |k: IntKind| match k {
            IntKind::I32 => WordKindData::I32,
            IntKind::U32 => WordKindData::U32,
            IntKind::I64 => WordKindData::I64,
            other => panic!("{other:?}"),
        };
        let runs: Vec<PlainRun<'_>> = pass
            .runs
            .iter()
            .zip(&words)
            .map(|(r, words)| PlainRun {
                buffer: BufferIx(r.buffer),
                kind: kind(r.kind),
                words,
            })
            .collect();
        let row = |r: &PassPositionsWire| PassPositions {
            old: r.old,
            count: r.count,
        };
        let stages: Vec<Vec<PassPositions>> = pass
            .stages
            .iter()
            .map(|s| s.requests.iter().map(row).collect())
            .collect();
        let passes: Vec<&[PassPositions]> = stages.iter().map(Vec::as_slice).collect();
        let first = vec![first_row; stages.first().map_or(0, Vec::len)];
        let rows = ProposingInvocation {
            writer,
            uploads: BlockUploads {
                contracts: &d.contracts,
                list: uploads,
            },
            ranges: &frame.params,
            params: &pass.params,
            runs: &runs,
            pass: Some(PassInputs {
                passes: &passes,
                table: &table,
                first: &first,
            }),
        };
        build_plain(
            &rows,
            Ghost::assume_new(),
            Vec::new(),
            &mut FactScratch::new(),
        )
        .map(|b| b.bytes().len())
        .map_err(|(e, _)| e)
    }
}

/// The passes that a server writes behind a step of each size, whatever its chats are: a request
/// alone and as many as the step holds, a few rows each, pieces of prompts, rows at the end of a
/// page, and requests that want no draft token beside some that do.
fn each_pass_is_taken(a: &Asked) -> Result<(), String> {
    let (mut asked, mut refused) = (0, vec![]);
    for (q, class) in a.sizes() {
        let mut ask = |first: u32, n: u32, wants: &[bool]| -> Result<(), String> {
            let row = |(s, wants): (u32, &bool)| DraftRequest {
                batch_index: BatchIndex(s),
                first,
                step_inputs: (0..n)
                    .map(|j| PassValue::Number(i64::from(1_000 + j)))
                    .collect(),
                resume_step: wants.then_some(n - 1),
                resume_token: PassValue::Number(i64::from(1_000 + n - 1)),
            };
            let batch = DraftBatch {
                invocation: InvocationIdWire(5),
                requests: (0..).zip(wants).map(row).collect(),
            };
            let what = format!(
                "{class:?}, {} requests, {n} rows each from {first}",
                wants.len()
            );
            let pass = a
                .writes
                .prepare_draft_pass(q, &batch)?
                .ok_or_else(|| format!("no pass: {what}"))?;
            asked += 1;
            let pages = (first + n + a.writes.past(0)).div_ceil(PAGE);
            if let Err(e) = a.judged(&pass, (wants.len() as u32, pages), 0) {
                refused.push(format!(
                    "{what}: {}",
                    format!("{e:?}").chars().take(300).collect::<String>()
                ));
            }
            Ok(())
        };
        // With each number of rows that a request may have: 1 with no draft token, up to as many as
        // the step holds for each request, 8 at most.
        for n in 1..=(class.tokens / class.requests).min(8) as u32 {
            ask(9, n, &[true])?;
            ask(9, n, &vec![true; class.requests as usize])?;
        }
        for n in [1, 9, 130, 161, 1_900, 4_000]
            .into_iter()
            .filter(|n| u64::from(*n) <= class.tokens)
        {
            for first in [0, 122, 123, 127, 250] {
                ask(first, n, &[true])?;
                if class.requests > 1 && n > 1 {
                    ask(first, n / 2, &[true, false])?;
                    ask(first, n / 2, &[false, true])?;
                }
            }
        }
    }
    println!("{asked} passes asked, {} refused", refused.len());
    assert!(asked > 250, "only {asked} passes were asked");
    assert!(refused.is_empty(), "{}", refused.join("\n"));
    Ok(())
}

/// **Nothing that a pass of V4's drafter keeps is made of a token**: its first pass makes each kept
/// row from the model's own row at that place. So no plan of the drafter has a table of tokens
/// against which the session would hold the kept rows (`first_pass_tokens`).
fn no_kept_row_is_held_to_a_table_of_tokens(a: &Asked) {
    let held: Vec<_> = a
        .opened
        .iter()
        .filter_map(|(q, (_, w))| w.first_pass_tokens.map(|t| (q, t.byte)))
        .collect();
    println!(
        "{} plans asked, {} held to a table",
        a.opened.len(),
        held.len()
    );
    assert_eq!(
        (a.opened.len(), held),
        (2 * a.sizes().count(), vec![]),
        "each plan of the drafter, and the byte of its table"
    );
}

/// **A pass of a request whose own rows begin behind rows that its block reads is refused**, behind
/// a step of each size: the block reads from the request's first row to its own end. A pass whose
/// own rows begin right in front of the block, so that nothing kept of others is read, is taken.
fn a_first_row_behind_the_rows_that_are_there_is_refused(a: &Asked) -> Result<(), String> {
    for (q, _) in a.sizes() {
        // One token behind nine: the first draft token comes from place 9, and the block begins
        // at 10.
        let request = DraftRequest {
            batch_index: BatchIndex(0),
            first: 9,
            step_inputs: vec![PassValue::Number(1_000)],
            resume_step: Some(0),
            resume_token: PassValue::Number(1_000),
        };
        let pass = a
            .writes
            .prepare_draft_pass(
                q,
                &DraftBatch {
                    invocation: InvocationIdWire(5),
                    requests: vec![request],
                },
            )?
            .ok_or("no pass")?;
        let of = |own| a.judged(&pass, (1, 1), own);
        assert!(of(9).is_ok(), "plan {q}, control: {:?}", of(9));
        assert!(
            matches!(of(11), Err(PlainFault::Upload(_) | PlainFault::Pass { .. })),
            "plan {q}: {:?}",
            of(11)
        );
    }
    Ok(())
}

/// Behind a step of each size the drafter's attention is the operator of a block of as many words
/// as the passes behind it guess: the plan counts the block's rows, and the operator names them.
fn the_attention_names_the_rows_of_its_own_block(a: &Asked) {
    let (d, mut seen) = (&a.p.deployment, 0);
    for (q, plan) in a.p.plans.iter().enumerate() {
        let PlanRole::Proposes {
            after_class,
            passes,
        } = &plan.role
        else {
            continue;
        };
        // The first pass keeps the rows of the step, the second is the block, and each further one
        // guesses a word.
        let Some(rows) = passes.len().checked_sub(2) else {
            continue;
        };
        // A draft plan claims no value, so its contracts have no node: what they compute stands in
        // where they come from.
        let from = run_by(&d.plans[q])
            .into_iter()
            .filter_map(|c| a.p.built.origins[c.0 as usize].as_ref());
        let named: BTreeSet<u64> = from
            .flat_map(|o| &o.ops)
            .map(|op| &d.policy.ops[*op as usize])
            .filter(|o| o.id == "coral/attend-block")
            .map(|o| o.attributes[5])
            .collect();
        assert_eq!(
            named,
            BTreeSet::from([rows as u64]),
            "behind {after_class:?}"
        );
        seen += 1;
    }
    assert_eq!(seen, a.sizes().count(), "a drafter behind each size");
}

#[test]
fn the_passes_of_v4s_drafter_are_taken_by_their_plans() -> Result<(), String> {
    let a = Asked::new()?;
    no_kept_row_is_held_to_a_table_of_tokens(&a);
    the_attention_names_the_rows_of_its_own_block(&a);
    a_first_row_behind_the_rows_that_are_there_is_refused(&a)?;
    each_pass_is_taken(&a)
}

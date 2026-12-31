//! **One schedule a step for the attention of Qwen3.6-35B-A3B on one H100**: in each plan of up to
//! 512 rows the launch that cuts the requests into parts stands once, in a unit of its own in front
//! of the first layer that has an attention, and the attention of every such layer asks what it
//! wrote. The plan check takes these plans, and refuses them where the schedule's facts are weaker
//! than what a layer asks, where a layer's join leaves less known of the counter, and where
//! something in between writes over the schedule. No server has these plans, and nothing runs on a
//! GPU.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_kernel_h100::catalog::by_vocab::vocab_248320;
use coral_qwen36_h100_kernels::bf16 as bf16_catalog;
use coral_qwen36_h100::H100_QWEN36;
use coral_kernel_h100::declared::table_digest_of;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::PlanRole;
use coral_model_qwen36::Qwen36;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::*;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_test_plans::config;
use coral_test_plans::qwen36_h100::{plans_of, PAGES, PUBLISHED};
use coral_test_plans::read;
use serde_json::{json, Value};

/// A plan's place, and the most rows and requests of its step.
type Step = (usize, u64, u64);

/// The most parts of a request.
const PARTS: i64 = 32;

/// The layers with an attention: every fourth of 40.
const ATTENTIONS: usize = 10;

/// The model's H100 catalog with the builds that take one schedule a step in place of the
/// `split_kv` builds, and in place of the `flash_rows` builds for up to 512 rows.
fn one_schedule_a_step() -> Result<KernelCatalogWire, String> {
    let mut all = (H100_QWEN36.catalog)();
    let sizes = all.batch_buckets[0].buckets.clone();
    let of = |contract: &str| -> Result<Vec<String>, String> {
        let found = bf16_catalog::by_contract(&sizes)
            .into_iter()
            .find(|(name, _)| *name == contract);
        Ok(found
            .ok_or("no such contract")?
            .1?
            .into_iter()
            .map(|e| e.id)
            .collect())
    };
    let (words, pieces) = (of("split_kv")?, of("flash_rows")?);
    all.entries.retain(|e| !words.contains(&e.id));
    for e in all.entries.iter_mut().filter(|e| pieces.contains(&e.id)) {
        e.covers.buckets.retain(|class| class.tokens > 512);
    }
    all.entries
        .extend(vocab_248320::one_schedule_a_step(&sizes)?);
    Ok(all)
}

/// The published `config.json` with the first 8 layers: two of them have an attention.
fn eight_layers() -> Result<String, String> {
    let mut all: Value = serde_json::from_str(PUBLISHED).map_err(|e| e.to_string())?;
    let text = &mut all["text_config"];
    text["layer_types"]
        .as_array_mut()
        .ok_or("no list of layers")?
        .truncate(8);
    text["num_hidden_layers"] = json!(8);
    Ok(all.to_string())
}

/// The events of a plan that launch one of the builds `named`: unit, event, and the number of the
/// unit's events.
fn launches(d: &DeploymentWire, q: usize, named: &[&str]) -> Vec<(usize, usize, usize)> {
    let digests: Vec<Vec<u8>> = named
        .iter()
        .filter_map(|n| table_digest_of(n))
        .map(|d| d.to_vec())
        .collect();
    assert_eq!(digests.len(), named.len());
    let mut out = vec![];
    for (u, unit) in d.plans[q].units.iter().enumerate() {
        let events = &d.contracts[unit.contract.0 as usize].events;
        for (e, event) in events.iter().enumerate() {
            if event.launches.iter().any(|l| digests.contains(&l.digest)) {
                out.push((u, e, events.len()));
            }
        }
    }
    out
}

const SCHEDULES: [&str; 2] = ["fa3_prepare_varlen_w1", "fa3_prepare_varlen_w2"];
/// One build for every number of parts: the plan of 2,048 rows has it with one.
const SPLIT: [&str; 1] = ["fa3_fwd_hd256_bf16_paged_split_causal"];
const JOIN: [&str; 1] = ["fa3_combine_bf16_k128_s32"];

/// The deployment of configuration `text` with that catalog, and each serving plan's place, rows
/// and requests.
fn steps(text: &str) -> Result<(DeploymentWire, Vec<Step>), String> {
    let p = plans_of(text, &one_schedule_a_step()?, PAGES)?;
    let role = |(q, of): (usize, &coral_planner_lm::plan::PlanOut)| match &of.role {
        PlanRole::Serving(c) => Some((q, c.tokens, c.requests)),
        _ => None,
    };
    let served = p.built.plans.iter().enumerate().filter_map(role).collect();
    Ok((p.built.deployment, served))
}

fn said(text: &str, d: &DeploymentWire) -> Result<Option<Refusal>, String> {
    let model = read::model(&Qwen36, config(text)?)?;
    Ok(verify_plan::<LmLibrary>(&model, &deployment_of(d.clone())).err())
}

#[test]
fn every_step_in_parts_has_one_schedule_in_front_of_its_layers() -> Result<(), String> {
    let (d, served) = steps(PUBLISHED)?;
    let rows: Vec<u64> = served.iter().map(|(_, rows, _)| *rows).collect();
    assert_eq!(rows, [1, 2, 4, 8, 32, 512, 2048]);
    for (q, rows, _) in served {
        let (made, taken, joined) = (
            launches(&d, q, &SCHEDULES),
            launches(&d, q, &SPLIT),
            launches(&d, q, &JOIN),
        );
        println!(
            "{rows} rows: {} schedules, {} attentions, {} joins",
            made.len(),
            taken.len(),
            joined.len()
        );
        if rows > 512 {
            // Its attention has one part and no join, which would set the counter back: a schedule
            // for each layer.
            assert_eq!(
                (made.len(), taken.len(), joined.len()),
                (ATTENTIONS, ATTENTIONS, 0)
            );
            continue;
        }
        let [(unit, 0, 1)] = made[..] else {
            return Err(format!("{rows} rows: {made:?}"));
        };
        assert!(
            taken
                .iter()
                .all(|(u, e, n)| *u > unit && (*e, *n) == (0, 2)),
            "{taken:?}"
        );
        assert_eq!((taken.len(), joined.len()), (ATTENTIONS, ATTENTIONS));
        let c = &d.contracts[d.plans[q].units[unit].contract.0 as usize];
        assert!(
            c.inputs.is_empty() && c.body.is_empty() && c.outputs.is_empty(),
            "it has no value of the model"
        );
        // Everything that the schedule leaves is asked for by the first layer, and by the last.
        for (u, ..) in [taken[0], taken[ATTENTIONS - 1]] {
            let asked = &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].int_pre;
            assert!(
                c.events[0].int_post.iter().all(|f| asked.contains(f)),
                "unit {u}"
            );
        }
    }
    assert_eq!(said(PUBLISHED, &d)?, None);
    Ok(())
}

/// What is planted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Plant {
    /// The schedule says that a request has at most 33 parts.
    TooManyParts,
    /// The join of the first layer says that the counter is 1 at the most.
    ACounterLeft,
    /// The join of the first layer writes over the lists of the schedule that it is given, on which
    /// the second layer rests.
    WrittenOver,
}

impl Plant {
    /// Why the plan check refuses it: a layer's fact is not what the event that it is taken from
    /// says, or a unit in between may write over its words.
    fn cause(self) -> &'static str {
        match self {
            Plant::TooManyParts | Plant::ACounterLeft => {
                "the fact's post source int_post is not this fact"
            }
            Plant::WrittenOver => "a unit not ordered before the source may write the fact's tiles",
        }
    }
}

/// The fact among `facts` whose constant is `c`, made weaker by one.
fn weaker(facts: &mut [AssertWire], c: i64, words: usize) {
    let mut n = 0;
    for f in facts {
        if let AssertWire::AllHold { conclusion, .. } = f {
            if conclusion.linear.constant == c
                && conclusion.words.len() == words
                && conclusion.words[0].0 == -1
            {
                conclusion.linear.constant += 1;
                n += 1;
            }
        }
    }
    assert_eq!(n, 1, "one fact is planted");
}

fn planted(d: &mut DeploymentWire, q: usize, plant: Plant) {
    let made = launches(d, q, &SCHEDULES)[0].0;
    let first = launches(d, q, &SPLIT)[0].0;
    let of = |u: usize| d.plans[q].units[u].contract.0 as usize;
    let (schedule, layer) = (of(made), of(first));
    match plant {
        Plant::TooManyParts => weaker(&mut d.contracts[schedule].events[0].int_post, PARTS, 1),
        Plant::ACounterLeft => weaker(&mut d.contracts[layer].events[1].int_post, 0, 1),
        Plant::WrittenOver => {
            let mut over = d.contracts[schedule].events[0].writes.clone();
            let join = &mut d.contracts[layer].events[1];
            let given: Vec<_> = join
                .reads
                .iter()
                .flat_map(|v| &v.cells)
                .map(|c| c.buffer)
                .collect();
            over.retain(|v| v.cells.iter().all(|c| given.contains(&c.buffer)));
            assert_eq!(over.len(), 2, "the lengths and the parts");
            join.writes.extend(over);
        }
    }
}

#[test]
fn the_plan_check_refuses_a_schedule_that_does_not_hold_for_every_layer() -> Result<(), String> {
    let text = eight_layers()?;
    let (d, served) = steps(&text)?;
    assert_eq!(said(&text, &d)?, None);
    for plant in [Plant::TooManyParts, Plant::ACounterLeft, Plant::WrittenOver] {
        for (q, rows, _) in served.iter().copied().filter(|(_, rows, _)| *rows <= 512) {
            let mut wrong = d.clone();
            planted(&mut wrong, q, plant);
            let why = said(&text, &wrong)?;
            println!("{plant:?}, {rows} rows: {why:?}");
            let Some(Refusal::Failed {
                rule, cause, site, ..
            }) = why
            else {
                return Err(format!("{plant:?}: {why:?}"));
            };
            assert_eq!(
                (rule, cause, site.plan),
                (Rule::ReachingDefs, plant.cause(), Some(q as u64)),
                "{plant:?}, {rows} rows"
            );
        }
    }
    Ok(())
}

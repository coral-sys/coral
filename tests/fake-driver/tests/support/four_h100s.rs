//! **A small model on four H100s, by the way of the server**: a target of its own for four GPUs,
//! which nobody serves, over the H100's card for several, and what its boot hands to startup.
//!
//! The model is Llama 3.1 without its attention (`coral_test_plans::llama::FeedForwardAlone`), two
//! layers, with twice the feed-forward columns and tokens that the kernels of two GPUs are cut for.
//! So a quarter of it is a half of what they serve, and each part of a plan for four is asked of
//! the served entry for one of two. The two joins are the H100's own contracts for four (`joins` of
//! `engines/deepseek4/h100-kernels`): the sum of rows of 4,096, by its very builds and digests, and
//! the join of the tokens, whose contract is cut to the small number of tokens.
//!
//! **What it does not ask**: attention, pages, several requests in a step, the choice of experts,
//! and any kernel's result. No card ran these joins.
use crate::widths::{as_of_two, build_changed, config, matrices, Cut, LLAMA, VOCAB};
use coral_fake_driver::h100::{files_of, Small, SmallServed};
use coral_fake_driver::small::with_an_end;
use coral_deepseek4_h100_kernels::joins;
use coral_kernel_h100::catalog::catalog_for;
use coral_model_llama31::tp2::HALVES;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, BatchBucketListWire, KernelCatalogWire, NeedWire, PartPatternWire,
    BatchBucketWire,
};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_server_startup::{BootConfig, Application, Card, WorldConfig};
use coral_server_device_h100::NCCL_OF_FOUR;
use coral_llama31_h100::H100_TWO;
use coral_test_plans::h100::{placement, IN_PARTS};
use coral_test_plans::llama::FeedForwardAlone;
use std::sync::LazyLock;

/// The GPUs.
pub const GPUS: usize = 4;
/// Its steps: a token of one request, and up to 512 rows of its prompt. **One request a step**: how
/// many a step has is counted by the tables of attention and of the pages alone, and this model has
/// neither, so startup refuses a plan of it for several ("a plan has no form that a record of the
/// session can run").
const STEPS: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 512,
    },
];
/// What the served entries of two are cut from: for a part, a model of half of the tokens; for what
/// a GPU computes whole, one of all of them.
const PART: Cut = LLAMA;
const WHOLE: Cut = LLAMA.of_tokens(2 * VOCAB);
/// The join of the tokens of four, whose shards have 32,320.
const WORDS: Cut = LLAMA.of_tokens(VOCAB).of_served_tokens(2 * 32_320);

/// **The target for four GPUs.** Nobody serves it.
pub const FOUR: Application = Application {
    name: "h100-four",
    card: Card { several: Some(NCCL_OF_FOUR), ..H100_TWO.card },
    model: &FeedForwardAlone,
    catalog,
    plans: |source, m, kernels, at, copies| plans(source, m, kernels, at)?.planned(copies),
    stand_ins: &["a small model that is no model of a family, on four GPUs that no card has shown to be a group"],
    config: BootConfig { world: WorldConfig { devices: GPUS, ranks: GPUS, ..H100_TWO.config.world }, ..H100_TWO.config },
    ..H100_TWO
};

const _: () = assert!(FOUR.config.right_for(&FOUR.card));

fn build_part(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build_changed(PART, &OF_TWO, &as_of_two(need), Ok)
}

fn build_whole(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build_changed(WHOLE, &OF_TWO, &as_of_two(need), Ok)
}

fn build_join(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    build_changed(WORDS, &JOINS, need, Ok)
}

static OF_TWO: LazyLock<KernelCatalogWire> = LazyLock::new(of_two);
static JOINS: LazyLock<KernelCatalogWire> = LazyLock::new(joins);

/// Llama's kernels for two GPUs at these steps.
fn of_two() -> KernelCatalogWire {
    catalog_for(
        2,
        KernelChoice {
            classes: &STEPS,
            preferences: IN_PARTS,
        },
    )
}

fn joins() -> KernelCatalogWire {
    KernelCatalogWire {
        entries: joins::by_contract(&STEPS)
            .into_iter()
            .flat_map(|(_, e)| e.into_iter().flatten())
            .collect(),
        weight_relayouts: vec![],
        images: vec![],
        batch_buckets: vec![BatchBucketListWire {
            devices: GPUS as u64,
            buckets: STEPS.to_vec(),
        }],
    }
}

/// The kernels of the small model on four GPUs: the entries of Llama's catalog but for the joins of
/// two, at the small widths, for parts and copies of four; and the joins of four.
fn catalog() -> KernelCatalogWire {
    let (mut all, mut of_four) = (of_two(), joins());
    all.entries.retain(|e| !e.id.contains("/nccl_"));
    for e in &mut all.entries {
        let split = e
            .covers
            .parts
            .iter()
            .any(|p| matches!(p, PartPatternWire::Split { .. }));
        for p in &mut e.covers.parts {
            if let PartPatternWire::Split { count, .. } | PartPatternWire::Copy { count } = p {
                *count = GPUS as u64;
            }
        }
        if split { PART } else { WHOLE }.words(&mut e.covers);
        e.build = KernelBuild::Whole(if split { build_part } else { build_whole });
    }
    for e in &mut of_four.entries {
        WORDS.words(&mut e.covers);
        e.build = KernelBuild::Whole(build_join);
    }
    all.entries.append(&mut of_four.entries);
    KernelCatalogWire {
        batch_buckets: of_four.batch_buckets,
        ..all
    }
}

fn plans(
    _: ConfigReader,
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus(m, &Parallelism::of(&[GPUS], &HALVES), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// The model's `config.json`.
fn text() -> Result<String, String> {
    let mut text = with_an_end(&config(2)?)?;
    for key in ["vocab_size", "intermediate_size"] {
        let from = text
            .split(&format!("\"{key}\":"))
            .nth(1)
            .and_then(|t| t.split([',', '}']).next());
        let old: u64 = from
            .and_then(|n| n.trim().parse().ok())
            .ok_or(format!("the configuration says no {key}"))?;
        text = text.replace(
            &format!("\"{key}\":{old}"),
            &format!("\"{key}\":{}", 2 * old),
        );
    }
    Ok(text)
}

/// **The small model for four H100s, with the stand-ins of what its plans launch.**
///
/// # Errors
/// The model or its plans were not built: why.
pub fn small() -> Result<SmallServed, String> {
    let text = text()?;
    let source = coral_test_plans::config(&text)?;
    let model = FeedForwardAlone
        .read(source.clone())
        .map_err(|e| format!("{e:?}"))?;
    let one = placement(1);
    let devices = (one.devices[0]..).take(GPUS).collect();
    let at = Placement {
        devices,
        pages: vec![],
        ..one
    };
    let plans = plans(source, &model, &catalog(), &at)?;
    let made = files_of(&plans.deployment, |pick| matrices(PART, pick))?;
    Ok(SmallServed {
        target: FOUR,
        text,
        small: Small {
            made,
            weights: model.reference.data.weights,
        },
    })
}

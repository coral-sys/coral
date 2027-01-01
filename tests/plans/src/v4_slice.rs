//! DeepSeek-V4's whole step as plans for an H100, at the published sizes, with one layer of each
//! kind that the model has: one that sees the window alone, whose experts a table names; one with
//! an entry for every 4 words; and one with an entry for every 128 words. Texts end at 2,048 words,
//! so no index chooses among the entries. A router chooses the experts of the last two. No server
//! is given these plans. For each step that no contract of the GPU covers there is a **stand-in**:
//! a contract of a CPU kernel, by the name `stand-in: <its operators> (<the CPU kernel>)`. No
//! kernel of the GPU is behind it.
//!
//! The stand-ins are the contracts of the CPU's kernels (`coral-cpu-kernels`) under the GPU's name.
//! Two frames have them ([`SliceForm`]): in 32-bit floats throughout, as those kernels are; and
//! with every number in the format in which a checkpoint and the GPU's kernels store it. Only in
//! the second can a contract of the GPU take a step.
use coral_plan_schema::declared::OpModeWire;
use crate::config;
use crate::h100::placement;
use crate::read::ReadPlans;
use coral_cpu_kernels::blocks_catalog;
use coral_cpu_kernels::build::stored::{with, Stored};
use coral_cpu_kernels::build::Format;
use coral_model_deepseek4::config::{DeepSeek4Config, EntrySight, WindowReads};
use coral_model_deepseek4::DeepSeek4;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_model_deepseek4::graph::drafter::DrafterConfig;
use coral_model_deepseek4::graph::own;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::kernel::{
    BatchBucketListWire, KernelCatalogWire, OpPatternWire, BatchBucketWire, StepsWire, WordRuleWire,
};
use coral_plan_schema::model::WeightSourceWire;
use coral_plan_schema::token_step::{elements, ops, TokenFamily, TokenModel};
use std::collections::BTreeMap;

/// The published `config.json`.
const PUBLISHED: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// The words of the longest chat that the target serves.
const LONGEST: u64 = 524_288;

/// The model as these plans read it, with tables of angles for `LONGEST` words. It reads the form
/// in 32-bit floats too, which no target does.
pub const SLICE: DeepSeek4 = DeepSeek4 {
    longest: Some(LONGEST),
    max_request_tokens: None,
    reads: WindowReads::AllSteps,
    chips: None,
    floats: true,
};

/// The words of the longest text of every form: its 512 entries of 4 words are all read, so no
/// index chooses among them.
const FIRST_TEXTS: u64 = 2_048;

/// The steps: a word of 1, of 8 and of 32 requests.
pub const CLASSES: [BatchBucketWire; 3] = [
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 8,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 32,
    },
];

/// The pages of the pool, of [`PAGE_ROWS`] words each.
pub const PAGES: u64 = 4096;
/// The words of a page.
pub const PAGE_ROWS: u64 = 128;
/// The requests that the stand-ins' table of pages has room for.
const SLOTS: u64 = 32;

/// The numbers of a kept row: those that are codes, their scales, and the turned ones that are
/// neither.
const KEPT: [u64; 3] = [448, 7, 64];

/// In what the numbers of the plans are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SliceForm {
    /// 32-bit floats throughout.
    Floats,
    /// Every number as the checkpoint and the GPU's kernels store it.
    AsStored,
}

/// `text` with `new` for `old`, which has to stand there once.
fn put(text: &str, old: &str, new: &str) -> Result<String, String> {
    match text.matches(old).count() {
        1 => Ok(text.replace(old, new)),
        n => Err(format!("{old} stands {n} times in the published file")),
    }
}

/// The published configuration with three layers, one of each kind, the experts of the first named
/// by a table.
///
/// # Errors
/// The published file does not say these things as this reads them.
pub fn cut(form: SliceForm) -> Result<String, String> {
    let (_, ratios) = PUBLISHED
        .split_once("\"compress_ratios\": [")
        .ok_or("no compress_ratios")?;
    let (ratios, _) = ratios
        .split_once(']')
        .ok_or("compress_ratios without an end")?;
    let mut text = put(PUBLISHED, ratios, "0, 4, 128")?;
    for (old, new) in [
        ("\"num_hidden_layers\": 43", "\"num_hidden_layers\": 3"),
        ("\"num_hash_layers\": 3", "\"num_hash_layers\": 1"),
    ] {
        text = put(&text, old, new)?;
    }
    match form {
        SliceForm::AsStored => Ok(text),
        SliceForm::Floats => put(
            &text,
            "\"torch_dtype\": \"bfloat16\"",
            "\"torch_dtype\": \"float32\"",
        ),
    }
}

/// [`cut`] as it is stored, with the drafter that the published file has beside the model: it goes
/// on from the copies behind each of the three layers.
///
/// # Errors
/// As [`cut`].
pub fn cut_with_drafter() -> Result<String, String> {
    let text = put(
        &cut(SliceForm::AsStored)?,
        "\"compress_ratios\": [0, 4, 128]",
        "\"compress_ratios\": [0, 4, 128, 0, 0, 0]",
    )?;
    put(
        &text,
        "\"dspark_target_layer_ids\": [40, 41, 42]",
        "\"dspark_target_layer_ids\": [0, 1, 2]",
    )
}

/// **What tells one layer of the model from another.** The graph is built layer by layer from the
/// first two and the names of the weights; by its place a layer's mixing stands with that of its
/// neighbour in one kernel or alone, and the drafter reads the copies behind some. So the plans of
/// two layers of one kind have the same units, over other weights.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LayerMake {
    /// What its attention sees beside the last words.
    pub sight: EntrySight,
    /// A table names its experts, and no router chooses them.
    pub by_table: bool,
    /// It is the first one.
    pub first: bool,
    /// It is the last one.
    pub last: bool,
    /// The drafter goes on from the copies behind it.
    pub copied: bool,
}

/// The kind of each layer of the model that `text` describes, the drafter's own left out.
///
/// # Errors
/// The model's reader or the drafter's refuses the text.
pub fn layer_kinds(text: &str) -> Result<Vec<LayerMake>, String> {
    let c = DeepSeek4Config::read(&mut config(text)?).map_err(|e| format!("{e:?}"))?;
    let d = DrafterConfig::read(&mut config(text)?, &c).map_err(|e| format!("{e:?}"))?;
    let n = c.layers.len() as u64;
    let of = |(l, sight): (u64, &EntrySight)| LayerMake {
        sight: *sight,
        by_table: l < c.hash_layers,
        first: l == 0,
        last: l + 1 == n,
        copied: d.source_layers.contains(&l),
    };
    Ok((0..).zip(&c.layers).map(of).collect())
}

/// The published configuration with the first layer of each kind that `same` tells apart, in their
/// order, and the drafter behind them: it goes on from the copies behind the last three, as in the
/// whole.
fn first_of_each(same: fn(&LayerMake, &LayerMake) -> bool) -> Result<String, String> {
    let all = layer_kinds(PUBLISHED)?;
    let firsts: Vec<usize> = (0..all.len())
        .filter(|l| !all[..*l].iter().any(|k| same(k, &all[*l])))
        .collect();
    of_layers(&all, &firsts)
}

/// The published configuration with its first `n` layers and the drafter behind them: with all 43
/// it is the published one.
///
/// # Errors
/// The published file does not say these things as this reads them, or it has fewer layers than
/// `n`, or `n` is under three.
pub fn first_layers(n: usize) -> Result<String, String> {
    let all = layer_kinds(PUBLISHED)?;
    if n > all.len() {
        return Err(format!("{n} layers of {}", all.len()));
    }
    of_layers(&all, &(0..n).collect::<Vec<_>>())
}

/// The published configuration with the layers `firsts` of `all`, in their order, and the drafter
/// behind them.
fn of_layers(all: &[LayerMake], firsts: &[usize]) -> Result<String, String> {
    let by_table = firsts.iter().filter(|l| all[**l].by_table).count();
    if !firsts[..by_table].iter().all(|l| all[*l].by_table) {
        return Err(
            "a layer whose experts a router chooses stands before one whose experts a table names"
                .into(),
        );
    }
    let (_, ratios) = PUBLISHED
        .split_once("\"compress_ratios\": [")
        .ok_or("no compress_ratios")?;
    let (ratios, _) = ratios
        .split_once(']')
        .ok_or("compress_ratios without an end")?;
    let each: Vec<&str> = ratios.split(',').map(str::trim).collect();
    let drafters = each.get(all.len()..).ok_or("fewer ratios than layers")?;
    let kept: Vec<&str> = firsts
        .iter()
        .filter_map(|l| each.get(*l))
        .chain(drafters)
        .copied()
        .collect();
    let n = firsts.len();
    let behind = n.checked_sub(3).ok_or("fewer than three kinds of layer")?;
    let mut text = put(PUBLISHED, ratios, &kept.join(", "))?;
    for (old, new) in [
        (
            "\"num_hidden_layers\": 43",
            format!("\"num_hidden_layers\": {n}"),
        ),
        (
            "\"num_hash_layers\": 3",
            format!("\"num_hash_layers\": {by_table}"),
        ),
        (
            "\"dspark_target_layer_ids\": [40, 41, 42]",
            format!(
                "\"dspark_target_layer_ids\": [{behind}, {}, {}]",
                behind + 1,
                behind + 2
            ),
        ),
    ] {
        text = put(&text, old, &new)?;
    }
    Ok(text)
}

/// **The published configuration with one layer of each kind that its layers have**, and the
/// drafter behind them. What a check asks of its plans it asks of every layer of the whole.
///
/// # Errors
/// The published file does not say these things as this reads them, or the layers whose experts a
/// table names are not the first.
pub fn one_of_each_kind() -> Result<String, String> {
    first_of_each(|a, b| a == b)
}

/// The same by the layers' own parts alone, wherever they stand: four layers, for a server on
/// pretend cards, which has the weights of each.
///
/// # Errors
/// As [`one_of_each_kind`].
pub fn one_of_each_make() -> Result<String, String> {
    first_of_each(|a, b| (a.sight, a.by_table) == (b.sight, b.by_table))
}

/// The operators of an entry, as the list says them: a kept value and a gathered one by a word in
/// front.
fn covered(ops: &[OpPatternWire]) -> String {
    let one = |p: &OpPatternWire| {
        let how = match p.mode {
            OpModeWire::Compute => String::new(),
            OpModeWire::Store(1) => "keep ".to_string(),
            OpModeWire::Store(k) => format!("keep each {k}th "),
            OpModeWire::Gather => "gather ".to_string(),
        };
        let when = if p.steps == StepsWire::Emitting {
            " (where a word is asked)"
        } else {
            ""
        };
        format!("{how}{}{when}", p.op.trim_start_matches("coral/"))
    };
    ops.iter().map(one).collect::<Vec<_>>().join(" + ")
}

/// The format word of a pattern may be that of 16-bit floats too: the contracts take what the plan
/// has ([`with`]).
fn any_format(p: &mut OpPatternWire) {
    let at = if p.op == own::EXPERTS_AND_PRODUCT {
        11
    } else {
        p.words.len().saturating_sub(1)
    };
    if let Some(word) = p.words.get_mut(at).filter(|w| **w == WordRuleWire::Is(1)) {
        *word = WordRuleWire::OneOf(vec![0, 1]);
    }
}

/// A stand-in for each operator of the model, on the device kind of `at`.
pub fn stand_ins(at: &Placement) -> KernelCatalogWire {
    let mut all = blocks_catalog();
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: CLASSES.to_vec(),
    }];
    for e in &mut all.entries {
        // Two kernels may cover one operator with other words: the kernel's own name tells them
        // apart.
        let own = e.id.trim_start_matches("coral.cpu/");
        e.id = format!("stand-in: {} ({own})", covered(&e.covers.ops));
        e.covers.target.clone_from(&at.device_kind);
        e.covers.buckets = CLASSES.to_vec();
        e.covers.ops.iter_mut().for_each(any_format);
    }
    all
}

/// One H100 with the slice's pool.
#[must_use]
pub fn one_card() -> Placement {
    Placement {
        rows_per_page: PAGE_ROWS,
        slots: SLOTS,
        ..placement(PAGES)
    }
}

/// The format of each node's value: a weight's as the file has it, a result's by the operator's
/// word for it, and that of a copied or cut row by the row that it is of.
fn formats(g: &ModelGraph, weights: &[WeightSourceWire]) -> Result<BTreeMap<u64, Format>, String> {
    let mut of: BTreeMap<u64, Format> = BTreeMap::new();
    for w in weights {
        let format = match w.codec.id.as_str() {
            "coral/bf16" => Format::Bf16,
            "coral/f32" => Format::F32,
            "coral/u8" => Format::Bytes,
            // A weight without a tensor of scales beside it is read in the very format of its row,
            // bounds and all (plan-units, `check_codec`).
            within @ ("coral/u8-within" | "coral/i64-within") => {
                let bounds = w
                    .codec
                    .attributes
                    .first_chunk()
                    .filter(|_| w.codec.attributes.len() == 2);
                let bounds = *bounds.ok_or("a format with bounds without its two")?;
                if within == "coral/u8-within" {
                    Format::Within(bounds)
                } else {
                    Format::I64Within(bounds)
                }
            }
            "coral/ue8m0" => Format::Scales,
            "coral/fp8-e4m3-blk" => {
                let cols = w
                    .tensors
                    .first()
                    .and_then(|t| t.shape.last())
                    .copied()
                    .ok_or("a weight without a shape")?;
                Format::Coded {
                    rows: w.tensors.iter().map(|t| elements(&t.shape)).sum::<u64>() / cols,
                    cols,
                }
            }
            other => return Err(format!("a weight in {other}")),
        };
        of.insert(w.node.0, format);
    }
    for (n, node) in (0u64..).zip(&g.nodes) {
        let op = &g.ops[node.op];
        let source = |i: usize| node.inputs.get(i).and_then(|(s, _)| of.get(&s.0)).copied();
        let word = |at: usize| {
            if op.attributes.get(at) == Some(&0) {
                Format::Bf16
            } else {
                Format::F32
            }
        };
        let last = op.attributes.len().saturating_sub(1);
        let made = match op.id.as_str() {
            ops::INPUT | ops::WEIGHT | ops::SAMPLE => continue,
            // A token, which the feed gives in 32 bits.
            ops::FEED_TOKEN => Some(Format::I32),
            ops::LOOKUP | own::LOOKUP_BACK | own::LOOKUP_IN_BLOCK => source(1),
            ops::REPEAT_SLICE | own::SLICE | own::CONCAT => source(0),
            // Codes times powers of two: 16 bits hold each such number.
            own::QUANT_MX => source(0),
            own::MX_CODES => Some(Format::Fp8),
            // Of the index's entries the kernels keep them as 32-bit floats.
            own::MX_SCALES if op.attributes.first() == Some(&KEPT[0]) => Some(Format::Scales),
            own::MX_SCALES => Some(Format::F32),
            own::EXPERTS_AND_PRODUCT => Some(word(11)),
            ops::ADD => Some(word(2)),
            // The numbers of the chosen, as a GPU's kernels write them.
            own::CHOICE_OF_PARTS | own::ROUTED_CHOICE => Some(Format::I32),
            own::CHOICE_BY_SCORES => Some(Format::U32),
            // Numbers of entries and their scores in one row, both as 32-bit floats.
            own::BLOCK_CHOICE_PART | own::BLOCK_SCORES | own::ENTRIES_OF_PART => Some(Format::F32),
            _ => Some(word(last)),
        };
        of.insert(
            n,
            made.ok_or_else(|| format!("node {n}, {}: no format", op.id))?,
        );
    }
    Ok(of)
}

/// A frame: the plans, and the model that they are of, as the plan verifier reads it.
pub struct SliceFrame {
    /// The plans.
    pub plans: ReadPlans,
    /// The model.
    pub model: ModelData,
}

/// The model in this form as a server's plans are built from it.
fn token_model(form: SliceForm) -> Result<TokenModel, String> {
    let short = DeepSeek4 {
        max_request_tokens: Some(FIRST_TEXTS),
        ..SLICE
    };
    short
        .read(config(&cut(form)?)?)
        .map_err(|e| format!("the model: {e:?}"))
}

/// The model in this form, and what the stand-ins say of its numbers.
fn model(form: SliceForm) -> Result<(TokenModel, Option<Stored>), String> {
    let m = token_model(form)?;
    let stored = (form == SliceForm::AsStored).then(|| as_stored(&m));
    stored.transpose().map(|stored| (m, stored))
}

/// What the stand-ins say of the numbers of `m`, which is read as it is stored.
///
/// # Errors
/// A value whose format no kernel's word tells.
pub fn as_stored(m: &TokenModel) -> Result<Stored, String> {
    Ok(Stored {
        formats: formats(&m.graph, &m.reference.data.weights)?,
        kept: KEPT,
        apart: m.stores.len() > 1,
        longest: LONGEST,
        requests: SLOTS,
        host_counts: false,
        chips: None,
    })
}

/// The plans of the slice in this form from the kernels of `catalog`.
///
/// # Errors
/// The model or the plan builder refuses.
pub fn plans_of(form: SliceForm, catalog: &KernelCatalogWire) -> Result<SliceFrame, String> {
    let (m, stored) = model(form)?;
    let at = Placement {
        pages: vec![PAGES; m.stores.len()],
        ..one_card()
    };
    let plans = with(stored, || {
        plans_on_gpus(&m, &Parallelism::of(&[1], &[]), catalog, &at).map(ReadPlans::from)
    });
    let plans = plans.map_err(|e| format!("the plan builder: {e:?}"))?;
    Ok(SliceFrame {
        plans,
        model: model_of(m.reference.data),
    })
}

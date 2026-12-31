//! **The same model with an answer of several blocks.** An answer has a fixed number of places, a
//! block [`BLOCK`] of them, and the last block those that are left. A block is filled once all
//! before it are full, and reads them.
//!
//! What goes from round to round is the whole answer, so a round still follows two steps: the round
//! before it, and the last step of the prompt. Of Coral's graph two things change: the marks are
//! `external.block/open-marks`, and between the logits and `coral/unmask` stands
//! `external.block/open-logits` (`external-block-library`). The engine, the plan builder and the
//! step rule are those of one block.
use crate::by_slots::Model;
use crate::model::{catalog, narrowed, table_with, Words, CONTEXT};
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_model_diffusion::graph::{nodes, ops, BlockDiffusion};
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue};
use coral_plan_schema::data::{
    AffineWire, ArgWire, InputWire, LinearWire, NodeIdWire, NodeWire, OpKindWire, PickWire,
    RegisteredSpecWire, ViewWire,
};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, CodeImageWire, KernelCatalogWire, NeedWire, WordRuleWire,
};
use coral_plan_schema::model::ReferenceModelWire;
use coral_planner_block_diffusion::plan::{build, BlockPlan, LOAD_PLAN};
use coral_server_startup::{policy::PlanLimits, sizes};
use coral_runtime_serving::sha256;
use coral_test_plans::block::{
    target, weights, BLOCK, FFN, HEADS, HIDDEN, LAYERS, MASK, SCHEDULE, VOCAB,
};
use serde_json::Value;

mod open_logits;
mod open_marks;

/// Coral's entry whose contract the marks' one is made from.
const CORALS_MARKS: &str = "coral.cpu/block-marks-f32";
/// Coral's entry for `coral/unmask`. The contract of the logits is made from it too.
const CORALS_UNMASK: &str = "coral.cpu/unmask-3-rounds-f32";
const MARKS: &str = "external.block/open-marks";
const LOGITS: &str = "external.block/open-logits";

/// A prompt, and by the reference (`reference/tiny_block.py answers`) the answer after each round.
#[derive(Clone, Debug)]
pub struct Answered {
    /// The prompt.
    pub prompt: Vec<i64>,
    /// The answer after each round, with the mask in each place that is not filled. The last one is
    /// the answer.
    pub after: Vec<Vec<i64>>,
    /// What the answer would be if a block saw masks in the place of the blocks before it.
    pub blind: Vec<i64>,
}

/// The numbers of places that the reference has answers of.
pub fn lengths() -> Vec<u64> {
    let places = |a: &Value| a["places"].as_u64().expect("places");
    said(ANSWERS).iter().map(places).collect()
}

const ANSWERS: &str = include_str!("../../reference/tiny_answers.json");
/// Those of the model whose prompt is taken in word by word.
const KEPT: &str = include_str!("../../reference/tiny_kept.json");

fn said(text: &str) -> Vec<Value> {
    let all: Value = serde_json::from_str(text).expect("json");
    all["answers"].as_array().expect("answers").clone()
}

/// The reference's answers of `places` places.
///
/// # Panics
/// Where the reference has none.
pub fn answers(places: u64) -> Vec<Answered> {
    read(ANSWERS, places)
}

/// The same of the model that keeps its prompt ([`several`](crate::several)).
///
/// # Panics
/// Where the reference has none.
pub fn kept_answers(places: u64) -> Vec<Answered> {
    read(KEPT, places)
}

fn read(text: &str, places: u64) -> Vec<Answered> {
    let all = said(text);
    let of = all
        .iter()
        .find(|a| a["places"].as_u64() == Some(places))
        .expect("answers of this length");
    let list = |v: &Value| v.as_array().expect("a list").clone();
    let ids = |v: &Value| -> Vec<i64> {
        let id = |x: &Value| x.as_i64().expect("an id");
        list(v).iter().map(id).collect()
    };
    let case = |c: &Value| Answered {
        prompt: ids(&c["prompt"]),
        after: list(&c["blocks"]).iter().map(ids).collect(),
        blind: ids(&c["blind"]),
    };
    list(&of["cases"]).iter().map(case).collect()
}

/// How many places of an answer of `places` are filled after each round: each block by the model's
/// schedule, as far as it has places. A round that would fill none is left out.
pub fn schedule(places: u64) -> Vec<u64> {
    let mut all = vec![];
    for start in (0..places).step_by(BLOCK) {
        for goal in SCHEDULE {
            let filled = places.min(start + goal as u64);
            if all.last().is_none_or(|before| *before < filled) {
                all.push(filled);
            }
        }
    }
    all
}

/// The configuration of Coral's model with a block as large as the whole answer.
fn config(places: u64) -> ConfigReader {
    let int = |k: &str, n: u64| (k.to_string(), ConfigValue::Int(n as i64));
    let text = |k: &str, s: &str| (k.to_string(), ConfigValue::Text(s.to_string()));
    let filled = schedule(places)
        .iter()
        .map(|n| ConfigValue::Int(*n as i64))
        .collect();
    let entries = [
        text("model_type", "block_diffusion"),
        text("hidden_act", "silu"),
        text("torch_dtype", "float32"),
        int("max_prompt_words", CONTEXT as u64),
        int("block_length", places),
        int("vocab_size", VOCAB as u64),
        int("mask_token_id", MASK as u64),
        ("filled_after_round".to_string(), ConfigValue::List(filled)),
        int("num_hidden_layers", LAYERS as u64),
        int("hidden_size", HIDDEN as u64),
        int("intermediate_size", FFN as u64),
        int("num_attention_heads", HEADS as u64),
        int("rms_norm_eps_numerator", 1),
        int("rms_norm_eps_denominator", 100_000),
    ];
    ConfigReader::new(entries.into_iter().collect())
}

/// The reference model with an answer of `places` places, for prompts of 32-bit words. `early`: the
/// client gets the answer after every round, said to be not final yet.
pub(crate) fn reference(places: u64, early: bool) -> ReferenceModelWire {
    let mut m = reference_of(&BlockDiffusion, &mut config(places))
        .unwrap_or_else(|e| panic!("the model: {e:?}"));
    let at = nodes(&mut config(places)).unwrap_or_else(|e| panic!("the nodes: {e:?}"));
    narrowed(&mut m, at.prompt);
    let words = |third: u64| {
        let block = BLOCK as u64;
        vec![CONTEXT as u64, places, third, block, MASK as u64]
    };
    let marks = m
        .data
        .ops
        .iter_mut()
        .find(|o| o.id == ops::BLOCK_MARKS)
        .expect("the marks");
    // The padding's id is the first that is no token.
    (marks.id, marks.attributes) = (MARKS.into(), words(VOCAB as u64));
    // The new node goes right before the last one, `unmask`, which then has the next number.
    let (new, moved) = (at.unmask.0, NodeIxWire(at.unmask.0 + 1));
    let g = &mut m.data.graph;
    let now = |n: NodeIxWire| InputWire {
        source: NodeIdWire { base: n, sub: 0 },
        edge: coral_model_diffusion::graph::EDGE_ROUND,
        lo: 0,
        hi: Some(1),
        pick: PickWire::Each,
    };
    for i in g.nodes.iter_mut().flat_map(|n| &mut n.inputs) {
        if i.source.base == at.unmask {
            i.source.base = moved;
        }
    }
    let last = g.nodes.last_mut().expect("unmask");
    last.inputs[0].source.base = NodeIxWire(new);
    g.nodes.insert(
        new as usize,
        NodeWire {
            op: m.data.ops.len() as u64,
            inputs: vec![now(at.logits), now(at.ids)],
        },
    );
    g.kinds.push(OpKindWire::Continuous);
    m.data.ops.push(RegisteredSpecWire {
        id: LOGITS.into(),
        attributes: words(VOCAB as u64),
    });
    g.lens.insert(new as usize, places * VOCAB as u64);
    for stage in &mut g.stages {
        if stage.outputs == [new] {
            stage.nodes.push(moved.0);
            stage.outputs = vec![moved.0];
        }
    }
    for leaf in &mut m.data.leaves {
        if leaf.node == at.unmask {
            leaf.node = moved;
        }
    }
    // The rule's words: `BlockModel::rule_words`. The first says whether a client hears of each
    // round, the ninth is the node of the answer.
    let rule = &mut m.data.decode[0].attributes;
    (rule[0], rule[8]) = (u64::from(early), moved.0);
    m
}

/// **The model with an answer of `places` places, and its plans** on the simulated CPU.
///
/// # Panics
/// Where the plan builder refuses it.
pub fn model(places: u64, early: bool) -> Model {
    let m = reference(places, early);
    let plan = plans(m.clone(), places);
    Model {
        words: Words::Narrow,
        data: m.data,
        plan: plan.data,
        load_plan: LOAD_PLAN as u64,
        numbers: numbers(places),
    }
}

/// The checkpoint's tensors by name, for an answer of `places` places. The table of places grows
/// with the answer and keeps its first rows. No other tensor changes.
pub(crate) fn numbers(places: u64) -> Vec<(String, Vec<f32>)> {
    let same_places = CONTEXT + places as i64 - BLOCK as i64;
    let all = weights(same_places).unwrap_or_else(|e| panic!("the weights: {e:?}"));
    all.into_iter().map(|w| (w.name, w.values)).collect()
}

/// What each of these plans takes, as its planner says and the shared start of a server tells the
/// scheduler.
pub fn limits(places: u64) -> Vec<Option<PlanLimits>> {
    sizes(&plans(reference(places, false), places).uses())
}

fn plans(m: ReferenceModelWire, places: u64) -> BlockPlan {
    build(m, &with_answers(places), &target(), CONTEXT as u64)
        .unwrap_or_else(|e| panic!("the plans: {e:?}"))
}

/// The catalog for an answer of `places` places. The schedule stands in the words of
/// `coral/unmask`, so Coral's entry for it is for another number of rounds here.
pub(crate) fn with_answers(places: u64) -> KernelCatalogWire {
    let mut all = catalog(Words::Narrow);
    let mut logits = None;
    for e in &mut all.entries {
        let any = |n: usize| vec![WordRuleWire::Any; n];
        if e.id == CORALS_MARKS {
            (e.id, e.build) = (MARKS.into(), KernelBuild::Whole(marks_contract));
            (e.covers.ops[0].op, e.covers.ops[0].words) = (MARKS.into(), any(5));
        } else if e.id == CORALS_UNMASK {
            let mut own = e.clone();
            (own.id, own.build) = (LOGITS.into(), KernelBuild::Whole(logits_contract));
            (own.covers.ops[0].op, own.covers.ops[0].words) = (LOGITS.into(), any(5));
            logits = Some(own);
            e.covers.ops[0].words = any(4 + schedule(places).len());
        }
    }
    all.entries.push(logits.expect("Coral's entry for unmask"));
    for (image, _) in kernels() {
        all.images.push(CodeImageWire {
            digest: sha256(&image),
            bytes: image,
        });
    }
    all
}

/// The two kernels: the code of each, which is its file and this one, and what runs.
pub(crate) fn kernels() -> [(Vec<u8>, CpuKernel); 2] {
    [
        (
            image(include_bytes!("answers/open_marks.rs")),
            open_marks::run,
        ),
        (
            image(include_bytes!("answers/open_logits.rs")),
            open_logits::run,
        ),
    ]
}

fn image(own: &[u8]) -> Vec<u8> {
    [&include_bytes!("answers.rs")[..], own].concat()
}

/// The contract of Coral's entry `id` for the operator that is needed, if it had the words `words`.
fn by_words(
    need: &NeedWire<'_>,
    id: &str,
    words: &dyn Fn(&[u64]) -> Vec<u64>,
) -> Result<(BuiltWire, Vec<u64>), &'static str> {
    let mut policy = need.policy.clone();
    let op = need.ops.first().ok_or("nothing is needed")?.op as usize;
    let row = policy.ops.get_mut(op).ok_or("no such operator")?;
    let own = std::mem::take(&mut row.attributes);
    if own.len() != 5 {
        return Err("the operator has five words");
    }
    row.attributes = words(&own);
    let all = coral_cpu_kernels::catalog();
    let corals = all.entries.iter().find(|e| e.id == id);
    let mut need = need.clone();
    need.policy = &policy;
    let built = (corals.ok_or("Coral has no such kernel")?.build).of(&need)?;
    Ok((built, own))
}

/// `built` runs the code `image`, with the words `more` as further arguments.
fn runs(built: &mut BuiltWire, image: &[u8], more: &[u64]) -> Result<(), &'static str> {
    let event = built.contract.events.first_mut();
    for l in &mut event.ok_or("the contract has no event")?.launches {
        l.digest = sha256(image).to_vec();
        l.args.extend(more.iter().map(|w| ArgWire::Scalar {
            value: AffineWire {
                linear: LinearWire {
                    constant: *w as i64,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![],
            },
            width: 8,
        }));
    }
    Ok(())
}

/// The contract of the marks: Coral's for the marks of one block, with three words more.
fn marks_contract(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (mut built, w) = by_words(need, CORALS_MARKS, &|w| w[..3].to_vec())?;
    runs(&mut built, &kernels()[0].0, &[w[0], w[3], w[4]])?;
    Ok(built)
}

/// The contract of the logits: it reads what `coral/unmask` does. That gives whole numbers of 8
/// bytes, and this one floats of 4, as many as it reads.
fn logits_contract(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (mut built, _) = by_words(need, CORALS_UNMASK, &|w| {
        vec![w[0] + w[1], w[1] * w[2], 1, w[0], w[2], w[3], w[4]]
    })?;
    runs(&mut built, &kernels()[1].0, &[])?;
    let floats = need.policy.codecs.iter().position(|c| c.id == "coral/f32");
    let codec = floats.ok_or("the plan lists no floats")? as u64;
    let as_floats = |view: &mut ViewWire| {
        view.codec = codec;
        for c in view.cells.iter_mut().chain(&mut view.write_units) {
            c.width /= 2;
            for (stride, _) in &mut c.offset.linear.terms {
                *stride /= 2;
            }
        }
    };
    let result = built.contract.outputs.first_mut();
    as_floats(&mut result.ok_or("the contract has no result")?.view);
    let event = built.contract.events.first_mut();
    let written = event.ok_or("the contract has no event")?.writes.first_mut();
    as_floats(written.ok_or("the event writes nothing")?);
    let buffer = built
        .buffers
        .last_mut()
        .ok_or("the contract has no buffer")?;
    buffer.bytes = buffer.bytes.map(|n| n / 2);
    Ok(built)
}

/// The block of place `j` of the answer whose ids `answer` begins with is open: no place of a block
/// before it holds the mask.
fn is_open(answer: &[i64], j: usize, block: usize, mask: i64) -> bool {
    !answer[..j / block * block].contains(&mask)
}

/// Argument `i`.
fn at(args: &[KernelArg], i: usize) -> Result<u64, OutOfRange> {
    args.get(i).map(|a| a.word).ok_or(OutOfRange)
}

fn count(args: &[KernelArg], i: usize) -> Result<usize, OutOfRange> {
    usize::try_from(at(args, i)?).map_err(|_| OutOfRange)
}

/// Row `t` of the rows of `places` ids at `first`.
fn ids_at(mem: &DeviceMem, first: u64, t: usize, places: usize) -> Result<Vec<i64>, OutOfRange> {
    Ok(crate::words(
        &mem.read(first + (8 * t * places) as u64, 8 * places)?,
    ))
}

/// **Kernels that go wrong**, each in the place of one of the two, for a test that has to see it.
pub mod planted {
    use super::{
        at, count, ids_at, kernels, open_logits, open_marks, sha256, table_with, CpuKernel,
        DeviceMem, KernelArg, KernelTable, OutOfRange, BLOCK,
    };

    /// `args` with `word` as argument `i`.
    fn with(args: &[KernelArg], i: usize, word: u64) -> Result<Vec<KernelArg>, OutOfRange> {
        let mut args = args.to_vec();
        args.get_mut(i).ok_or(OutOfRange)?.word = word;
        Ok(args)
    }

    /// The table with `run` in the place of kernel `n` of [`kernels`].
    fn instead(n: usize, run: CpuKernel) -> KernelTable {
        table_with(vec![(sha256(&kernels()[n].0), run)])
    }

    /// Every block is seen from the first round on.
    pub fn all_seen() -> KernelTable {
        instead(0, |g, b, args, mem| {
            open_marks::run(g, b, &with(args, 5, u64::from(u32::MAX))?, mem)
        })
    }

    /// Each block but the first begins one place late, or more.
    pub fn begins_late() -> KernelTable {
        instead(0, |g, b, args, mem| {
            open_marks::run(g, b, &with(args, 5, BLOCK as u64 + 1)?, mem)
        })
    }

    /// No place is held back.
    pub fn none_held() -> KernelTable {
        instead(1, |g, b, args, mem| {
            open_logits::run(g, b, &with(args, 8, u64::from(u32::MAX))?, mem)
        })
    }

    /// A round sees nothing of a block that is full.
    pub fn full_unseen() -> KernelTable {
        instead(0, hides_full)
    }

    fn hides_full(
        grid: [u32; 3],
        block: [u32; 3],
        args: &[KernelArg],
        mem: &mut DeviceMem,
    ) -> Result<(), OutOfRange> {
        open_marks::run(grid, block, args, mem)?;
        let (places, context) = (count(args, 2)?, count(args, 4)?);
        let mask = at(args, 6)? as i64;
        let ids = ids_at(mem, at(args, 0)?, 0, places)?;
        let filled = ids[context..].iter().filter(|x| **x != mask).count();
        for j in 0..filled / BLOCK * BLOCK {
            mem.write(
                at(args, 1)? + (4 * (context + j)) as u64,
                &0f32.to_le_bytes(),
            )?;
        }
        Ok(())
    }
}

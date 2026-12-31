//! Qwen3.6-35B-A3B, text only: the reference graph of one token step, read from the checkpoint's
//! `config.json`. [`Qwen36`] is its [`ModelSpec`], and [`Qwen36Fp8`] that of its FP8 checkpoint.
//! Plain Rust: the graph is the model's specification, so it is read against the authors' code
//! (transformers, `models/qwen3_5_moe/modeling_qwen3_5_moe.py` at f49b28ca) and tested against it
//! (`reference.rs`).
//!
//! **Left out:** images and video (the vision tower, and positions that differ between time, height
//! and width). The drafter, which proposes draft tokens (`mtp.*`), has a graph of its own
//! ([`graph::drafter`]); [`with_drafter`] reads the two together.
//!
//! The FP8 checkpoint has its graph here too: the 16-bit one with the input of each converted
//! product rounded, and with weights that are codes and scales.
#![forbid(unsafe_code)]

pub mod config;
pub mod graph;
pub mod with_drafter;
pub mod tp2;

use config::Qwen36Config;
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{ModelWire, ReferenceModelWire};
use coral_plan_schema::rope::made_table;
use coral_plan_schema::token_step::ops::SAMPLE_ONE;
use coral_plan_schema::token_step::{
    MadeTable, PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel, ROPE_TABLE,
};
use graph::{MixerNodes, Qwen36Model};

/// The number formats a plan of the model may store values in: bf16; f32 for the recurrent memory
/// and some sums; and the integers of token ids, positions, chosen experts, sampled tokens and the
/// sampling settings.
pub fn codec_specs() -> Vec<RegisteredSpecWire> {
    [
        "coral/bf16",
        "coral/f32",
        "coral/i32",
        "coral/i64",
        "coral/u32",
    ]
    .map(|id| RegisteredSpecWire {
        id: id.to_string(),
        attributes: vec![],
    })
    .into()
}

/// [`codec_specs`], and what a plan of the FP8 checkpoint stores besides: codes with a 32-bit scale
/// for each block, and codes alone, for a kernel that keeps rows it has rounded itself.
pub fn fp8_codec_specs() -> Vec<RegisteredSpecWire> {
    let own = [("coral/fp8-e4m3-blk", vec![0]), ("coral/fp8-e4m3", vec![])];
    codec_specs()
        .into_iter()
        .chain(own.map(|(id, words)| RegisteredSpecWire {
            id: id.to_string(),
            attributes: words,
        }))
        .collect()
}

/// The store of the attention layers, and that of the recurrent ones.
const PAGES: u64 = 0;
const STATES: u64 = 1;

/// The Qwen3.6 model family, from a checkpoint in 16-bit or 32-bit floats. An FP8 checkpoint is
/// refused by name: it belongs to [`Qwen36Fp8`].
pub struct Qwen36;

/// The same family from its FP8 checkpoint, and from no other: a target names the checkpoint that
/// its kernels are for.
pub struct Qwen36Fp8;

/// Whether the FP8 checkpoint is meant.
type Fp8 = bool;

/// The configuration of the checkpoint that `fp8` asks for. Another one is refused by the key that
/// tells them apart.
fn configured(config: &mut ConfigReader, fp8: Fp8) -> Result<Qwen36Config, ModelError> {
    let key = "quantization_config.quant_method";
    match (config.get(key), fp8) {
        (Some(v), false) => Err(ModelError::Unsupported(key.into(), v.clone())),
        (None, true) => Err(ModelError::Missing(key.into())),
        _ => Qwen36Config::read(config),
    }
}

/// **Qwen3.6 as a server takes it**, with a store of pages for the attention layers' keys and
/// values and one of states for the recurrent layers. A recurrent layer makes its state from that
/// of the step before. A prompt goes in by pieces where the target's kernels can continue a row
/// from the row before it; a target without such kernels says that it goes in token by token.
fn token_model(
    spec: &dyn ModelSpec,
    fp8: Fp8,
    mut source: ConfigReader,
) -> Result<TokenModel, ModelError> {
    let reference = reference_of(spec, &mut source.clone())?;
    let m = Qwen36Model::new(configured(&mut source, fp8)?)
        .map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))?;
    let element = if m.config.format == 0 { 2 } else { 4 };
    let numbers = |n: NodeIxWire| m.graph.nodes[n.0 as usize].len;
    let (mut regions, mut region_of) = (vec![], vec![None; m.graph.nodes.len()]);
    let mut add = |store, cell_bytes, nodes: &[NodeIxWire]| {
        nodes
            .iter()
            .for_each(|n| region_of[n.0 as usize] = Some(regions.len() as u64));
        regions.push(RegionWire {
            store,
            cell_bytes,
            has_stated_values: true,
        });
    };
    for layer in &m.layers {
        match &layer.mixer {
            MixerNodes::Attention(a) => {
                let kept = [a.rotated[1], a.kv[1]];
                let nodes: Vec<_> = (layer.norm_in.0..=layer.sum_experts.0)
                    .map(NodeIxWire)
                    .collect();
                add(
                    PAGES,
                    kept.map(numbers).iter().sum::<u64>() * element,
                    &nodes,
                );
            }
            // Each state has a region of its own, with the nodes that read it. The memory has 32
            // bits per element whatever the model's format.
            MixerNodes::Recurrent(r) => {
                add(
                    STATES,
                    numbers(r.kept_inputs) * element,
                    &[r.kept_inputs, r.conv],
                );
                add(STATES, numbers(r.memory) * 4, &[r.memory, r.read]);
            }
        }
    }
    Ok(TokenModel {
        stores: vec![
            StoreWire {
                cells: None,
                steps_read: None,
                in_place: false,
            },
            StoreWire {
                cells: Some(1),
                steps_read: Some(1),
                in_place: true,
            },
        ],
        regions,
        region_of,
        max_context_tokens: m.config.max_context_tokens,
        prompt: PromptForm::Pieces,
        graph: m.graph,
        reference,
    })
}

/// The table of angles.
fn angles(fp8: Fp8, mut source: ConfigReader) -> Result<Vec<MadeTable>, String> {
    let read = configured(&mut source, fp8).and_then(|c| source.finish().map(|()| c));
    let c = read.map_err(|e| format!("config.json: {e:?}"))?;
    let mut words = c.rope_attributes();
    words[0] = c.max_context_tokens;
    Ok(vec![made_table(ROPE_TABLE, &words)?])
}

/// The reference graph of one token step, the model's rows and the number formats.
fn reference_model(fp8: Fp8, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
    let refused = |e| ModelError::Unsupported(e, ConfigValue::Null);
    let m = Qwen36Model::new(configured(config, fp8)?).map_err(refused)?;
    let step = m.step();
    Ok(ReferenceModelWire {
        data: ModelWire {
            graph: step
                .graph_data(&m.graph)
                .map_err(|e| refused(format!("{e:?}")))?,
            ops: m.graph.registered_specs(),
            decode: vec![RegisteredSpecWire {
                id: SAMPLE_ONE.to_string(),
                attributes: step.rule_words(),
            }],
            weights: m.weight_sources(),
            leaves: step.leaf_codecs(),
        },
        codecs: if fp8 {
            fp8_codec_specs()
        } else {
            codec_specs()
        },
    })
}

impl TokenFamily for Qwen36 {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        token_model(self, false, source)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        angles(false, source)
    }
}

impl ModelSpec for Qwen36 {
    fn name(&self) -> &'static str {
        "Qwen3.6"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["qwen3_5_moe"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        reference_model(false, config)
    }
}

impl TokenFamily for Qwen36Fp8 {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        token_model(self, true, source)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        angles(true, source)
    }
}

impl ModelSpec for Qwen36Fp8 {
    fn name(&self) -> &'static str {
        "Qwen3.6 FP8"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["qwen3_5_moe"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        reference_model(true, config)
    }
}

#[cfg(test)]
mod drafter_reference;
#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

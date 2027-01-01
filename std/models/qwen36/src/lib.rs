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
pub mod key_heads;
pub mod ranks;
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
    MadeTable, PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel, TokenStep, ROPE_TABLE,
};
use coral_plan_schema::graph::ModelGraph;
use graph::{MixerNodes, Qwen36Model};
use key_heads::{for_ranks, ByKeyHead};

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

/// **The same family from its 16-bit checkpoint, each attention taken a key head at a time, and the
/// query heads that read one as `runs` attentions** ([`key_heads`]): the graph for a target of
/// several chips, of which each keeps one key head and computes one attention, and the first one's
/// number for the shared expert's gate counts for all ([`key_heads::for_ranks`]). The values are
/// those of the usual graph; tests/plans holds the two against each other, all but that gate by the
/// verified check of a rewritten graph.
#[derive(Clone, Copy, Debug)]
// verus-lint: allow(newtypes-at-home): a way to read the model with its one setting, no number of another kind
pub struct Qwen36ByHeads {
    /// The attentions that read one key head, each of an equal run of its query heads.
    pub runs: u64,
}

/// Whether the FP8 checkpoint is meant.
type Fp8 = bool;

/// What is read, and in which form.
#[derive(Clone, Copy)]
struct Form {
    fp8: Fp8,
    /// The attentions for a key head; `None`: the usual graph.
    runs: Option<u64>,
}

/// The form of [`Qwen36`] and of [`Qwen36Fp8`].
const USUAL: Form = Form {
    fp8: false,
    runs: None,
};
const FP8: Form = Form {
    fp8: true,
    runs: None,
};

impl Form {
    /// The graph `g` in this form.
    fn of(self, g: &ModelGraph) -> Result<ByKeyHead, String> {
        if let Some(runs) = self.runs {
            return for_ranks(g, runs);
        }
        let all: Vec<_> = (0..g.nodes.len() as u64).map(NodeIxWire).collect();
        Ok(ByKeyHead {
            graph: g.clone(),
            now: all.clone(),
            head: vec![None; all.len()],
            was: all,
        })
    }
}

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
    form: Form,
    mut source: ConfigReader,
) -> Result<TokenModel, ModelError> {
    let reference = reference_of(spec, &mut source.clone())?;
    let refused = |e| ModelError::Unsupported(e, ConfigValue::Null);
    let m = Qwen36Model::new(configured(&mut source, form.fp8)?).map_err(refused)?;
    let made = form.of(&m.graph).map_err(refused)?;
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
    let (regions, region_of) = made.regions(&regions, &region_of);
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
        graph: made.graph,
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
fn reference_model(
    form: Form,
    config: &mut ConfigReader,
) -> Result<ReferenceModelWire, ModelError> {
    let refused = |e| ModelError::Unsupported(e, ConfigValue::Null);
    let m = Qwen36Model::new(configured(config, form.fp8)?).map_err(refused)?;
    let made = form.of(&m.graph).map_err(refused)?;
    let now = |n: NodeIxWire| made.now[n.0 as usize];
    let usual = m.step();
    let step = TokenStep {
        token: now(usual.token),
        position: now(usual.position),
        settings: now(usual.settings),
        logits: now(usual.logits),
        sample: now(usual.sample),
        vocab: usual.vocab,
    };
    let mut weights = m.weight_sources();
    weights.iter_mut().for_each(|w| w.node = now(w.node));
    Ok(ReferenceModelWire {
        data: ModelWire {
            graph: step
                .graph_data(&made.graph)
                .map_err(|e| refused(format!("{e:?}")))?,
            ops: made.graph.registered_specs(),
            decode: vec![RegisteredSpecWire {
                id: SAMPLE_ONE.to_string(),
                attributes: step.rule_words(),
            }],
            weights,
            leaves: step.leaf_codecs(),
        },
        codecs: if form.fp8 {
            fp8_codec_specs()
        } else {
            codec_specs()
        },
    })
}

impl TokenFamily for Qwen36 {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        token_model(self, USUAL, source)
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
        reference_model(USUAL, config)
    }
}

impl Qwen36ByHeads {
    fn form(self) -> Form {
        Form {
            fp8: false,
            runs: Some(self.runs),
        }
    }
}

impl TokenFamily for Qwen36ByHeads {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        token_model(self, self.form(), source)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        angles(false, source)
    }
}

impl ModelSpec for Qwen36ByHeads {
    fn name(&self) -> &'static str {
        "Qwen3.6, its attention a key head at a time"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["qwen3_5_moe"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        reference_model(self.form(), config)
    }
}

impl TokenFamily for Qwen36Fp8 {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        token_model(self, FP8, source)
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
        reference_model(FP8, config)
    }
}

#[cfg(test)]
mod drafter_reference;
#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

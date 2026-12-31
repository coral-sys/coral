//! Llama 3.1: the reference graph of one token step, read from the checkpoint's `config.json`.
//! [`Llama31`] is its [`ModelSpec`]; the plan builders take the graph and its rows as given and
//! only append rows.
#![forbid(unsafe_code)]

use coral_plan_schema::graph::{ModelGraph, Kind, Reach};
use coral_plan_schema::data::{GraphWire, RegisteredSpecWire};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{LeafCodecWire, ModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{self, TokenStep};
pub use coral_plan_schema::token_step::{
    elements, ops, slot, CheckpointTensor, ROPE_TABLE, SETTINGS_WORDS, STAGE_EMIT, STAGE_FILL,
    STAGE_LOAD,
};
use coral_plan_schema::load::LoadStepError;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;

pub mod drafter;
pub mod family;
pub mod plans;
pub mod speculative;
pub mod tp2;

/// What the graph is built from: the sizes and settings of a `config.json`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Config {
    /// `num_hidden_layers`.
    pub layers: u64,
    /// `hidden_size`.
    pub hidden: u64,
    /// `intermediate_size`.
    pub ffn_dim: u64,
    /// `num_attention_heads`.
    pub heads: u64,
    /// `num_key_value_heads`.
    pub kv_heads: u64,
    /// `vocab_size`.
    pub vocab: u64,
    /// `rms_norm_eps` as a fraction `(numerator, denominator)`.
    pub eps: (u64, u64),
    /// `rope_theta`.
    pub theta: u64,
    /// `rope_scaling` of type `llama3`: factor, low and high frequency factors, original context;
    /// `None` for no scaling.
    pub scaling: Option<(u64, u64, u64, u64)>,
    /// `max_position_embeddings`: the longest context.
    pub max_context_tokens: u64,
    /// `torch_dtype` as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
    /// `tie_word_embeddings`: the head reads the embedding table.
    pub tied_embeddings: bool,
    /// `eos_token_id`, one or more.
    pub eos: Vec<u64>,
}

impl Config {
    /// The words of `coral/rope-cos` and `coral/rope-sin` for this model: the exact definitions
    /// that the rotary table file is tested against, entry by entry (trust assumption `ROPE-T`).
    pub fn rope_attributes(&self) -> Vec<u64> {
        let (scaled, (fa, lo, hi, orig)) = match self.scaling {
            Some(s) => (1, s),
            None => (0, (0, 0, 0, 0)),
        };
        vec![
            1,
            self.head_dim(),
            self.theta,
            scaled,
            fa,
            lo,
            hi,
            orig,
            self.format,
        ]
    }

    /// The number of elements of one head.
    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    /// The configuration `config` holds. Every key is read or refused; a setting the graph does not
    /// implement is refused by name.
    pub fn read(config: &mut ConfigReader) -> Result<Config, ModelError> {
        config.expect("model_type", &[text("llama")])?;
        config.expect(
            "architectures",
            &[ConfigValue::List(vec![text("LlamaForCausalLM")])],
        )?;
        config.expect("hidden_act", &[text("silu")])?;
        config.expect("attention_bias", &[ConfigValue::Bool(false)])?;
        config.expect("mlp_bias", &[ConfigValue::Bool(false)])?;
        config.expect(
            "attention_dropout",
            &[ConfigValue::Real(0.0), ConfigValue::Int(0)],
        )?;
        config.expect("pretraining_tp", &[ConfigValue::Int(1)])?;
        // `bos_token_id` belongs to prompt construction (the frontend's template), not to the graph
        // or the step rule.
        config.ignore(&[
            "initializer_range",
            "transformers_version",
            "use_cache",
            "bos_token_id",
        ]);
        let hidden = config.size("hidden_size")?;
        let heads = config.size("num_attention_heads")?;
        if heads == 0 || hidden % heads != 0 {
            return Err(ModelError::Unsupported(
                "num_attention_heads".into(),
                ConfigValue::Int(heads as i64),
            ));
        }
        if config.get("head_dim").is_some() && config.size("head_dim")? != hidden / heads {
            return Err(ModelError::Unsupported(
                "head_dim".into(),
                ConfigValue::Int(config.size("head_dim")? as i64),
            ));
        }
        let kv_heads = config.size("num_key_value_heads")?;
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(ModelError::Unsupported(
                "num_key_value_heads".into(),
                ConfigValue::Int(kv_heads as i64),
            ));
        }
        let format = match config.get("torch_dtype") {
            Some(ConfigValue::Text(t)) if t == "bfloat16" => 0,
            Some(ConfigValue::Text(t)) if t == "float32" => 1,
            Some(v) => return Err(ModelError::Unsupported("torch_dtype".into(), v.clone())),
            None => return Err(ModelError::Missing("torch_dtype".into())),
        };
        let scaling = match config.get("rope_scaling").cloned() {
            Some(ConfigValue::Null) => None,
            Some(v) => return Err(ModelError::Unsupported("rope_scaling".into(), v)),
            None if config.get("rope_scaling.rope_type").is_none() => None,
            None => {
                config.expect("rope_scaling.rope_type", &[text("llama3")])?;
                Some((
                    config.whole("rope_scaling.factor")?,
                    config.whole("rope_scaling.low_freq_factor")?,
                    config.whole("rope_scaling.high_freq_factor")?,
                    config.size("rope_scaling.original_max_position_embeddings")?,
                ))
            }
        };
        let tied = match config.get("tie_word_embeddings") {
            None => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(_) => return Err(ModelError::WrongType("tie_word_embeddings".into())),
        };
        let eos = match config.get("eos_token_id") {
            Some(ConfigValue::Int(_)) => vec![config.size("eos_token_id")?],
            Some(ConfigValue::List(l)) => l
                .iter()
                .map(|v| match v {
                    ConfigValue::Int(n) if *n >= 0 => Ok(*n as u64),
                    _ => Err(ModelError::WrongType("eos_token_id".into())),
                })
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(ModelError::WrongType("eos_token_id".into())),
            None => return Err(ModelError::Missing("eos_token_id".into())),
        };
        Ok(Config {
            layers: config.size("num_hidden_layers")?,
            hidden,
            ffn_dim: config.size("intermediate_size")?,
            heads,
            kv_heads,
            vocab: config.size("vocab_size")?,
            eps: config.fraction("rms_norm_eps")?,
            theta: config.whole("rope_theta")?,
            scaling,
            max_context_tokens: config.size("max_position_embeddings")?,
            format,
            tied_embeddings: tied,
            eos,
        })
    }
}

fn text(s: &str) -> ConfigValue {
    ConfigValue::Text(s.to_string())
}

/// The nodes of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LayerNodes {
    /// The attention input norm.
    pub norm_in: NodeIxWire,
    /// q, k and v.
    pub qkv: [NodeIxWire; 3],
    /// q and k after rotation.
    pub rotated: [NodeIxWire; 2],
    /// The attention output.
    pub attention: NodeIxWire,
    /// The output projection.
    pub o: NodeIxWire,
    /// The residual after attention.
    pub sum_attn: NodeIxWire,
    /// The feed-forward input norm.
    pub norm_ffn: NodeIxWire,
    /// gate and up.
    pub gate_up: [NodeIxWire; 2],
    /// `silu(gate) * up`.
    pub act: NodeIxWire,
    /// The down projection.
    pub down: NodeIxWire,
    /// The residual after the feed-forward block.
    pub sum_ffn: NodeIxWire,
}

/// The graph of one token step and the nodes a builder names.
#[derive(Clone, Debug)]
pub struct Model {
    /// The configuration.
    pub config: Config,
    /// The graph.
    pub graph: ModelGraph,
    /// The token id leaf.
    pub token: NodeIxWire,
    /// The position leaf.
    pub position: NodeIxWire,
    /// The sampling settings leaf.
    pub settings: NodeIxWire,
    /// The checkpoint tensors, in `tensors` order.
    pub weights: Vec<NodeIxWire>,
    /// The embedded token.
    pub embed: NodeIxWire,
    /// The rotary cosines and sines of the position.
    pub angles: [NodeIxWire; 2],
    /// Each layer's nodes.
    pub layers: Vec<LayerNodes>,
    /// The final norm.
    pub norm_out: NodeIxWire,
    /// The logits.
    pub logits: NodeIxWire,
    /// The next token.
    pub sample: NodeIxWire,
}

/// Every checkpoint tensor the graph reads, with its shape as the checkpoint stores it (rows, then
/// columns), in weight-leaf order. The model fixes these names and shapes, never a plan builder:
/// two tensors of one size (a layer's k and v, or a square weight and its transpose) can only be
/// told apart by name and shape.
pub fn tensors(c: &Config) -> Vec<CheckpointTensor> {
    let kv = c.kv_heads * c.head_dim();
    let (h, f) = (c.hidden, c.ffn_dim);
    let mut w = vec![CheckpointTensor {
        name: "model.embed_tokens.weight".to_string(),
        shape: vec![c.vocab, h],
    }];
    for l in 0..c.layers {
        let p = format!("model.layers.{l}.");
        w.extend([
            CheckpointTensor {
                name: format!("{p}input_layernorm.weight"),
                shape: vec![h],
            },
            CheckpointTensor {
                name: format!("{p}self_attn.q_proj.weight"),
                shape: vec![h, h],
            },
            CheckpointTensor {
                name: format!("{p}self_attn.k_proj.weight"),
                shape: vec![kv, h],
            },
            CheckpointTensor {
                name: format!("{p}self_attn.v_proj.weight"),
                shape: vec![kv, h],
            },
            CheckpointTensor {
                name: format!("{p}self_attn.o_proj.weight"),
                shape: vec![h, h],
            },
            CheckpointTensor {
                name: format!("{p}post_attention_layernorm.weight"),
                shape: vec![h],
            },
            CheckpointTensor {
                name: format!("{p}mlp.gate_proj.weight"),
                shape: vec![f, h],
            },
            CheckpointTensor {
                name: format!("{p}mlp.up_proj.weight"),
                shape: vec![f, h],
            },
            CheckpointTensor {
                name: format!("{p}mlp.down_proj.weight"),
                shape: vec![h, f],
            },
        ]);
    }
    w.push(CheckpointTensor {
        name: "model.norm.weight".to_string(),
        shape: vec![h],
    });
    if !c.tied_embeddings {
        w.push(CheckpointTensor {
            name: "lm_head.weight".to_string(),
            shape: vec![c.vocab, h],
        });
    }
    // The rotary table, as the served kernel reads it: row p is the head_dim/2 cosines, then the
    // head_dim/2 sines, of position p's angles. From the target's pinned table file, not the
    // checkpoint.
    w.push(CheckpointTensor {
        name: ROPE_TABLE.to_string(),
        shape: vec![c.max_context_tokens, c.head_dim()],
    });
    w
}

impl Model {
    /// The graph of one token step of `c`.
    pub fn new(c: Config) -> Result<Model, String> {
        let mut g = ModelGraph::default();
        let (d, f) = (c.head_dim(), c.format);
        let kv = c.kv_heads * d;
        let now = |n: NodeIxWire| (n, Reach::Now);

        let input = |g: &mut ModelGraph, s: u64, len: u64| -> Result<NodeIxWire, String> {
            let r = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
            g.node(r, &[], len)
        };
        let token = input(&mut g, slot::TOKEN, 1)?;
        let position = input(&mut g, slot::POSITION, 1)?;
        let settings = input(&mut g, slot::SETTINGS, SETTINGS_WORDS)?;
        let mut weights = vec![];
        for (i, t) in tensors(&c).iter().enumerate() {
            let n = elements(&t.shape);
            let r = g.op_index(ops::WEIGHT, &[i as u64, n], Kind::Weight)?;
            weights.push(g.node(r, &[], n)?);
        }
        let w = |i: usize| weights[i];

        let add_op =
            |g: &mut ModelGraph, id: &str, words: &[u64]| g.op_index(id, words, Kind::Continuous);
        let lookup_r = add_op(&mut g, ops::LOOKUP, &[1, c.vocab, c.hidden])?;
        let embed = g.node(lookup_r, &[now(token), now(w(0))], c.hidden)?;
        // The rotary cosines and sines of the position: the table's row at the position, then each
        // half repeated to the head's width.
        let nw = weights.len();
        let table_r = add_op(&mut g, ops::LOOKUP, &[1, c.max_context_tokens, d])?;
        let table_row = g.node(table_r, &[now(position), now(w(nw - 1))], d)?;
        let cos_r = add_op(&mut g, ops::REPEAT_SLICE, &[d, 0, d / 2, 2])?;
        let sin_r = add_op(&mut g, ops::REPEAT_SLICE, &[d, d / 2, d / 2, 2])?;
        let cos = g.node(cos_r, &[now(table_row)], d)?;
        let sin = g.node(sin_r, &[now(table_row)], d)?;

        let norm_r = add_op(&mut g, ops::RMS_NORM, &[1, c.hidden, c.eps.0, c.eps.1, f])?;
        let add_r = add_op(&mut g, ops::ADD, &[c.hidden, 2, f])?;
        let mm = |g: &mut ModelGraph, out: u64, inn: u64| add_op(g, ops::MATMUL, &[1, out, inn, f]);
        let q_r = mm(&mut g, c.hidden, c.hidden)?;
        let kv_r = mm(&mut g, kv, c.hidden)?;
        let up_r = mm(&mut g, c.ffn_dim, c.hidden)?;
        let down_r = mm(&mut g, c.hidden, c.ffn_dim)?;
        let head_r = mm(&mut g, c.vocab, c.hidden)?;
        let rot_q_r = add_op(&mut g, ops::ROTATE, &[1, c.heads, d, f])?;
        let rot_k_r = add_op(&mut g, ops::ROTATE, &[1, c.kv_heads, d, f])?;
        let attn_r = add_op(
            &mut g,
            ops::ATTENTION,
            &[1, c.heads, c.kv_heads, d, 1, 0, 0, f],
        )?;
        let silu_r = add_op(&mut g, ops::GATED_SILU, &[c.ffn_dim, f])?;

        let mut h = embed;
        let mut layers = vec![];
        for l in 0..c.layers as usize {
            let wl = |k: usize| w(1 + 9 * l + k);
            let norm_in = g.node(norm_r, &[now(h), now(wl(0))], c.hidden)?;
            let q = g.node(q_r, &[now(norm_in), now(wl(1))], c.hidden)?;
            let k = g.node(kv_r, &[now(norm_in), now(wl(2))], kv)?;
            let v = g.node(kv_r, &[now(norm_in), now(wl(3))], kv)?;
            let qr = g.node(rot_q_r, &[now(q), now(cos), now(sin)], c.hidden)?;
            let kr = g.node(rot_k_r, &[now(k), now(cos), now(sin)], kv)?;
            let attention = g.node(
                attn_r,
                &[now(qr), (kr, Reach::Prefix), (v, Reach::Prefix)],
                c.hidden,
            )?;
            let o = g.node(q_r, &[now(attention), now(wl(4))], c.hidden)?;
            let sum_attn = g.node(add_r, &[now(h), now(o)], c.hidden)?;
            let norm_ffn = g.node(norm_r, &[now(sum_attn), now(wl(5))], c.hidden)?;
            let gate = g.node(up_r, &[now(norm_ffn), now(wl(6))], c.ffn_dim)?;
            let up = g.node(up_r, &[now(norm_ffn), now(wl(7))], c.ffn_dim)?;
            let act = g.node(silu_r, &[now(gate), now(up)], c.ffn_dim)?;
            let down = g.node(down_r, &[now(act), now(wl(8))], c.hidden)?;
            let sum_ffn = g.node(add_r, &[now(sum_attn), now(down)], c.hidden)?;
            h = sum_ffn;
            layers.push(LayerNodes {
                norm_in,
                qkv: [q, k, v],
                rotated: [qr, kr],
                attention,
                o,
                sum_attn,
                norm_ffn,
                gate_up: [gate, up],
                act,
                down,
                sum_ffn,
            });
        }
        let norm_w = w(1 + 9 * c.layers as usize);
        let head_w = if c.tied_embeddings {
            w(0)
        } else {
            w(2 + 9 * c.layers as usize)
        };
        let norm_out = g.node(norm_r, &[now(h), now(norm_w)], c.hidden)?;
        let logits = g.node(head_r, &[now(norm_out), now(head_w)], c.vocab)?;
        let sample_r = g.op_index(ops::SAMPLE, &[c.vocab], Kind::Discrete)?;
        let sample = g.node(sample_r, &[now(logits), now(settings), now(position)], 1)?;
        g.emitting = vec![logits, sample];
        Ok(Model {
            config: c,
            graph: g,
            token,
            position,
            settings,
            weights,
            embed,
            angles: [cos, sin],
            layers,
            norm_out,
            logits,
            sample,
        })
    }

    /// The checkpoint tensor of each weight leaf: its name, its shape as stored, its dtype as the
    /// checkpoint writes it, and its number format. The model fixes these; a plan builder never
    /// names a tensor.
    pub fn weight_sources(&self) -> Vec<WeightSourceWire> {
        let (dtype, codec) = if self.config.format == 0 {
            ("BF16", "coral/bf16")
        } else {
            ("F32", "coral/f32")
        };
        tensors(&self.config)
            .into_iter()
            .zip(&self.weights)
            .map(|(t, node)| WeightSourceWire {
                node: *node,
                tensors: vec![CheckpointTensorWire {
                    name: t.name,
                    shape: t.shape,
                }],
                dtype: dtype.to_string(),
                codec: RegisteredSpecWire {
                    id: codec.to_string(),
                    attributes: vec![],
                },
                scales: None,
            })
            .collect()
    }

    /// The nodes of the step that every token model has, by their names in [`TokenStep`].
    pub fn step(&self) -> TokenStep {
        TokenStep {
            token: self.token,
            position: self.position,
            settings: self.settings,
            logits: self.logits,
            sample: self.sample,
            vocab: self.config.vocab,
        }
    }

    /// The words of the `coral/sample-one` row for this graph.
    pub fn sample_one_words(&self) -> Vec<u64> {
        self.step().rule_words()
    }

    /// The number format of each client input and of the sampled token.
    pub fn leaf_codecs(&self) -> Vec<LeafCodecWire> {
        self.step().leaf_codecs()
    }

    /// The vocabulary in the words of a one-token rule ([`token_step::vocab_of`]).
    pub fn vocab_of(words: &[u64]) -> Option<u32> {
        token_step::vocab_of(words)
    }

    /// The graph as plan data ([`TokenStep::graph_data`]).
    pub fn graph_data(&self) -> Result<GraphWire, LoadStepError> {
        self.step().graph_data(&self.graph)
    }

    /// The reference model of this graph: its rows, its rule, its tensors and its number formats.
    pub fn reference(&self) -> Result<ReferenceModelWire, LoadStepError> {
        Ok(ReferenceModelWire {
            data: ModelWire {
                graph: self.graph_data()?,
                ops: self.graph.registered_specs(),
                decode: vec![RegisteredSpecWire {
                    id: ops::SAMPLE_ONE.to_string(),
                    attributes: self.sample_one_words(),
                }],
                weights: self.weight_sources(),
                leaves: self.leaf_codecs(),
            },
            codecs: codec_specs(&self.config),
        })
    }
}

/// The number formats a plan of the model may store values in, as codec specs (one id per format,
/// no words): bf16 and f32 for floats (a bf16 checkpoint's kernels keep some sums in f32), and the
/// 32-bit and 64-bit integers of token ids, positions, sampled tokens and the sampling settings.
/// The model's own format is `c.format`.
pub fn codec_specs(_c: &Config) -> Vec<RegisteredSpecWire> {
    [
        "coral/bf16",
        "coral/f32",
        "coral/i32",
        "coral/i64",
        "coral/u32",
    ]
    .iter()
    .map(|id| RegisteredSpecWire {
        id: id.to_string(),
        attributes: vec![],
    })
    .collect()
}

/// Llama 3.1's model family.
pub struct Llama31;

impl ModelSpec for Llama31 {
    fn name(&self) -> &'static str {
        "Llama 3.1"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["llama"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let m = Model::new(Config::read(config)?)
            .map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))?;
        m.reference()
            .map_err(|e| ModelError::Unsupported(format!("{e:?}"), ConfigValue::Null))
    }
}

#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod reference;

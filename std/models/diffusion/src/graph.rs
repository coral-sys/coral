//! The model graph of discrete block diffusion, with its op specs.
//!
//! A step is the load step, one prompt token, or one round. The load step holds the weights, and
//! every round reads them there. A prompt step holds its token and computes nothing. A round runs
//! over `context + block` places at once, one token ID each: the whole prompt, padded on the left
//! to `context` places, then the block that the round before left. The first round has no round
//! before it and starts from a block of mask tokens. Every place attends to every place that is not
//! padding. The round then fills some places of the block.
//!
//! A place's position is computed from the IDs, so the model has one input leaf: the prompt token.
//! The position of a prompt token does not depend on how much padding stands before it.
use coral_plan_schema::data::{
    GraphWire, HistoryWire, InputWire, NodeIdWire, NodeWire, OpKindWire, PickWire,
    RegisteredSpecWire, StageWire,
};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{LeafCodecWire, ModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::load::with_load_step;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;

/// The op ids the graph uses.
pub mod ops {
    /// A value that the client gives at each step; words `[slot]`.
    pub const INPUT: &str = "coral/input";
    /// A checkpoint tensor; words `[index, elements]`.
    pub const WEIGHT: &str = "coral/weight";
    /// The prompt's ids, padded, then the block's; words `[context, block, mask, pad]`.
    pub const BLOCK_IDS: &str = "coral/block-ids";
    /// Each place's position; words `[context, block, pad]`.
    pub const BLOCK_PLACES: &str = "coral/block-places";
    /// 1 for a place that is not padding, else 0; words `[context, block, pad]`.
    pub const BLOCK_MARKS: &str = "coral/block-marks";
    /// The block with more places filled; words `[places, block, vocabulary, mask]`, then the
    /// schedule.
    pub const UNMASK: &str = "coral/unmask";
    /// Rows of a table chosen by index; words `[places, rows, width]`.
    pub const LOOKUP: &str = "coral/lookup";
    /// `x * W^T`; words `[places, out, in, format]`.
    pub const MATMUL: &str = "coral/matmul";
    /// Root-mean-square normalization; words
    /// `[places, width, eps numerator, eps denominator, format]`.
    pub const RMS_NORM: &str = "coral/rms-norm";
    /// A sum of tensors; words `[length, count, format]`.
    pub const ADD: &str = "coral/add";
    /// `silu(gate) * up`; words `[length, format]`.
    pub const GATED_SILU: &str = "coral/gated-silu";
    /// A run of a value, repeated; words `[width, start, length, times]`.
    pub const REPEAT_SLICE: &str = "coral/repeat-slice";
    /// Attention; words `[places, heads, key heads, dim, mask, window, skip, format]`, mask 0 for
    /// full.
    pub const ATTENTION: &str = "coral/attention";
    /// The block-refinement step rule.
    pub const BLOCK_REFINE: &str = "coral/block-refine";
}

/// The stage of a prompt token. It emits nothing.
pub const STAGE_PROMPT: u64 = 0;
/// The stage of a round. It emits the block.
pub const STAGE_ROUND: u64 = 1;
/// The stage of the load step: the weights. The last one, where `with_load_step` puts it.
pub const STAGE_LOAD: u64 = 2;

// Edge 1 is the edge to the load step, the same in every model:
// `coral_plan_schema::load::LOAD_EDGE`.
/// The edge from a round to the round before it. A step's own values are read on it too.
pub const EDGE_ROUND: u64 = 0;
/// The edge from a prompt token to the token before it, and from a round to the last token.
pub const EDGE_PROMPT: u64 = 2;

/// What the graph is built from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BlockConfig {
    /// The most prompt tokens.
    pub context: u64,
    /// Output places, filled together.
    pub block: u64,
    /// The number of token IDs, the mask ID included.
    pub vocab: u64,
    /// The id of a place not yet filled.
    pub mask: u64,
    /// The least number of filled places after each round, one number a round. It never falls and
    /// ends at `block`.
    pub schedule: Vec<u64>,
    /// Layers.
    pub layers: u64,
    /// Elements per place between layers.
    pub hidden: u64,
    /// Elements per place inside a feed-forward block.
    pub ffn_dim: u64,
    /// Attention heads.
    pub heads: u64,
    /// The normalization's epsilon as a fraction.
    pub eps: (u64, u64),
    /// The number format as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
}

fn text(s: &str) -> ConfigValue {
    ConfigValue::Text(s.to_string())
}

fn refused(key: &str, n: u64) -> ModelError {
    ModelError::Unsupported(key.to_string(), ConfigValue::Int(n as i64))
}

/// A list of integers that are not negative.
fn sizes(config: &mut ConfigReader, key: &str) -> Result<Vec<u64>, ModelError> {
    let wrong = || ModelError::WrongType(key.to_string());
    match config.get(key) {
        Some(ConfigValue::List(l)) => l
            .iter()
            .map(|v| match v {
                ConfigValue::Int(n) => u64::try_from(*n).map_err(|_| wrong()),
                _ => Err(wrong()),
            })
            .collect(),
        Some(_) => Err(wrong()),
        None => Err(ModelError::Missing(key.to_string())),
    }
}

impl BlockConfig {
    /// The configuration `config` holds. A setting the graph does not implement is refused by name.
    pub fn read(config: &mut ConfigReader) -> Result<BlockConfig, ModelError> {
        config.expect("model_type", &[text("block_diffusion")])?;
        config.expect("hidden_act", &[text("silu")])?;
        let format = match config.get("torch_dtype") {
            Some(ConfigValue::Text(t)) if t == "bfloat16" => 0,
            Some(ConfigValue::Text(t)) if t == "float32" => 1,
            Some(v) => return Err(ModelError::Unsupported("torch_dtype".into(), v.clone())),
            None => return Err(ModelError::Missing("torch_dtype".into())),
        };
        let c = BlockConfig {
            context: config.size("max_prompt_words")?,
            block: config.size("block_length")?,
            vocab: config.size("vocab_size")?,
            mask: config.size("mask_token_id")?,
            schedule: sizes(config, "filled_after_round")?,
            layers: config.size("num_hidden_layers")?,
            hidden: config.size("hidden_size")?,
            ffn_dim: config.size("intermediate_size")?,
            heads: config.size("num_attention_heads")?,
            eps: (
                config.size("rms_norm_eps_numerator")?,
                config.size("rms_norm_eps_denominator")?,
            ),
            format,
        };
        c.check()?;
        Ok(c)
    }

    fn check(&self) -> Result<(), ModelError> {
        for (key, n) in [
            ("max_prompt_words", self.context),
            ("block_length", self.block),
            ("hidden_size", self.hidden),
            ("intermediate_size", self.ffn_dim),
            ("rms_norm_eps_numerator", self.eps.0),
            ("rms_norm_eps_denominator", self.eps.1),
        ] {
            if n == 0 {
                return Err(refused(key, n));
            }
        }
        if self.heads == 0 || !self.hidden.is_multiple_of(self.heads) {
            return Err(refused("num_attention_heads", self.heads));
        }
        if self.vocab < 2 {
            return Err(refused("vocab_size", self.vocab));
        }
        if self.mask >= self.vocab {
            return Err(refused("mask_token_id", self.mask));
        }
        if self.schedule.windows(2).any(|w| w[0] > w[1])
            || self.schedule.last() != Some(&self.block)
        {
            let list = self
                .schedule
                .iter()
                .map(|n| ConfigValue::Int(*n as i64))
                .collect();
            return Err(ModelError::Unsupported(
                "filled_after_round".into(),
                ConfigValue::List(list),
            ));
        }
        Ok(())
    }

    /// The places a round runs over.
    pub fn places(&self) -> u64 {
        self.context + self.block
    }

    /// The ID that fills the prompt places a request does not use: the first number that is not a
    /// token ID.
    pub fn pad(&self) -> u64 {
        self.vocab
    }
}

/// A checkpoint tensor: its name, and its shape as stored (rows, then columns).
struct Stored {
    name: String,
    shape: Vec<u64>,
}

/// Every checkpoint tensor the graph reads, in weight-leaf order.
fn tensors(c: &BlockConfig) -> Vec<Stored> {
    let (h, f) = (c.hidden, c.ffn_dim);
    let named = |name: &str, shape: Vec<u64>| Stored {
        name: format!("{name}.weight"),
        shape,
    };
    let mut w = vec![
        named("embed_tokens", vec![c.vocab, h]),
        named("embed_places", vec![c.places(), h]),
    ];
    for l in 0..c.layers {
        let tensor = |name: &str, shape: Vec<u64>| named(&format!("layers.{l}.{name}"), shape);
        w.extend([
            tensor("input_norm", vec![h]),
            tensor("q_proj", vec![h, h]),
            tensor("k_proj", vec![h, h]),
            tensor("v_proj", vec![h, h]),
            tensor("o_proj", vec![h, h]),
            tensor("ffn_norm", vec![h]),
            tensor("gate_proj", vec![f, h]),
            tensor("up_proj", vec![f, h]),
            tensor("down_proj", vec![h, f]),
        ]);
    }
    w.push(named("norm", vec![h]));
    w.push(named("lm_head", vec![c.vocab, h]));
    w
}

/// Weight leaves of one layer.
const LAYER_WEIGHTS: usize = 9;

/// The graph under construction: rows and nodes together, so they cannot disagree on what a node
/// computes.
#[derive(Default)]
struct Draft {
    specs: Vec<(RegisteredSpecWire, OpKindWire)>,
    nodes: Vec<NodeWire>,
    lens: Vec<u64>,
}

fn now(n: NodeIxWire) -> InputWire {
    window(n, EDGE_ROUND, 0, Some(1))
}

fn window(n: NodeIxWire, edge: u64, lo: u64, hi: Option<u64>) -> InputWire {
    InputWire {
        source: NodeIdWire { base: n, sub: 0 },
        edge,
        lo,
        hi,
        pick: PickWire::Each,
    }
}

impl Draft {
    fn leaf(&mut self, id: &str, words: &[u64], kind: OpKindWire, len: u64) -> NodeIxWire {
        self.push(id, words, kind, vec![], len)
    }

    fn op(&mut self, id: &str, words: &[u64], inputs: Vec<InputWire>, len: u64) -> NodeIxWire {
        self.push(id, words, OpKindWire::Continuous, inputs, len)
    }

    /// An op that reads values of its own step, and weights.
    fn at(&mut self, id: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> NodeIxWire {
        self.op(id, words, inputs.iter().map(|n| now(*n)).collect(), len)
    }

    fn push(
        &mut self,
        id: &str,
        words: &[u64],
        kind: OpKindWire,
        inputs: Vec<InputWire>,
        len: u64,
    ) -> NodeIxWire {
        // One id with one list of words has one kind here, so the first row found is the row.
        let op = self
            .specs
            .iter()
            .position(|(r, _)| r.id == id && r.attributes == words)
            .unwrap_or(self.specs.len());
        if op == self.specs.len() {
            self.specs.push((
                RegisteredSpecWire {
                    id: id.to_string(),
                    attributes: words.to_vec(),
                },
                kind,
            ));
        }
        self.nodes.push(NodeWire {
            op: op as u64,
            inputs,
        });
        self.lens.push(len);
        NodeIxWire(self.nodes.len() as u64 - 1)
    }
}

/// The nodes a plan builder or a test names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Nodes {
    /// The prompt token of a prompt step.
    pub prompt: NodeIxWire,
    /// The first weight leaf; the others follow in the checkpoint's order.
    pub weights: NodeIxWire,
    /// The ids of prompt and block.
    pub ids: NodeIxWire,
    /// The logits of the block's places.
    pub logits: NodeIxWire,
    /// The block a round leaves.
    pub unmask: NodeIxWire,
}

/// The graph of one configuration.
pub struct BlockModel {
    /// The configuration.
    pub config: BlockConfig,
    /// The nodes that have a role.
    pub nodes: Nodes,
    /// The graph.
    pub graph: GraphWire,
    /// Its op specs.
    pub ops: Vec<RegisteredSpecWire>,
}

/// Computed nodes of one layer.
const LAYER_NODES: u64 = 13;

impl BlockModel {
    /// The graph of `c`.
    pub fn new(c: BlockConfig) -> Result<BlockModel, ModelError> {
        let mut g = Draft::default();
        let (p, h, f, fmt) = (c.places(), c.hidden, c.ffn_dim, c.format);
        let prompt = g.leaf(ops::INPUT, &[0], OpKindWire::ClientInput, 1);
        let w: Vec<NodeIxWire> = tensors(&c)
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let n = t.shape.iter().product();
                g.leaf(ops::WEIGHT, &[i as u64, n], OpKindWire::Weight, n)
            })
            .collect();
        // The `BLOCK_IDS` op reads the last node of the graph, through a window onto the round
        // before.
        let ids = NodeIxWire(g.nodes.len() as u64);
        let unmask = NodeIxWire(ids.0 + 6 + LAYER_NODES * c.layers + 4 - 1);
        g.op(
            ops::BLOCK_IDS,
            &[c.context, c.block, c.mask, c.pad()],
            vec![
                window(prompt, EDGE_PROMPT, 1, None),
                window(unmask, EDGE_ROUND, 1, Some(2)),
            ],
            p,
        );
        let marked = [c.context, c.block, c.pad()];
        let places = g.at(ops::BLOCK_PLACES, &marked, &[ids], p);
        let marks = g.at(ops::BLOCK_MARKS, &marked, &[ids], p);
        let token = g.at(ops::LOOKUP, &[p, c.vocab, h], &[ids, w[0]], p * h);
        let place = g.at(ops::LOOKUP, &[p, p, h], &[places, w[1]], p * h);
        let norm = [p, h, c.eps.0, c.eps.1, fmt];
        let add = [p * h, 2, fmt];
        let mut x = g.at(ops::ADD, &add, &[token, place], p * h);
        for l in 0..c.layers as usize {
            let w = &w[2 + LAYER_WEIGHTS * l..];
            let square = [p, h, h, fmt];
            let n = g.at(ops::RMS_NORM, &norm, &[x, w[0]], p * h);
            let q = g.at(ops::MATMUL, &square, &[n, w[1]], p * h);
            let k = g.at(ops::MATMUL, &square, &[n, w[2]], p * h);
            let v = g.at(ops::MATMUL, &square, &[n, w[3]], p * h);
            let sees = [p, c.heads, c.heads, h / c.heads, 0, 0, 1, fmt];
            let a = g.at(ops::ATTENTION, &sees, &[q, k, v, marks], p * h);
            let o = g.at(ops::MATMUL, &square, &[a, w[4]], p * h);
            let y = g.at(ops::ADD, &add, &[x, o], p * h);
            let n = g.at(ops::RMS_NORM, &norm, &[y, w[5]], p * h);
            let gate = g.at(ops::MATMUL, &[p, f, h, fmt], &[n, w[6]], p * f);
            let up = g.at(ops::MATMUL, &[p, f, h, fmt], &[n, w[7]], p * f);
            let act = g.at(ops::GATED_SILU, &[p * f, fmt], &[gate, up], p * f);
            let down = g.at(ops::MATMUL, &[p, h, f, fmt], &[act, w[8]], p * h);
            x = g.at(ops::ADD, &add, &[y, down], p * h);
        }
        let last = w.len() - 2;
        let out = g.at(ops::RMS_NORM, &norm, &[x, w[last]], p * h);
        let rows = g.at(
            ops::REPEAT_SLICE,
            &[p * h, c.context * h, c.block * h, 1],
            &[out],
            c.block * h,
        );
        let logits = g.at(
            ops::MATMUL,
            &[c.block, c.vocab, h, fmt],
            &[rows, w[last + 1]],
            c.block * c.vocab,
        );
        let mut words = vec![p, c.block, c.vocab, c.mask];
        words.extend(&c.schedule);
        let last = g.push(
            ops::UNMASK,
            &words,
            OpKindWire::Discrete,
            vec![now(logits), now(ids)],
            c.block,
        );
        debug_assert_eq!(last, unmask);
        let nodes = Nodes {
            prompt,
            weights: w[0],
            ids,
            logits,
            unmask,
        };
        let round = (0..g.nodes.len() as u64)
            .filter(|n| *n != prompt.0)
            .collect();
        let (rows, kinds) = g.specs.into_iter().unzip();
        let graph = GraphWire {
            nodes: g.nodes,
            kinds,
            laws: vec![],
            parts: vec![],
            stages: vec![
                StageWire {
                    nodes: vec![prompt.0],
                    outputs: vec![],
                },
                StageWire {
                    nodes: round,
                    outputs: vec![unmask.0],
                },
            ],
            lens: g.lens,
            hist: HistoryWire {
                pad: None,
                padded: vec![],
            },
        };
        let (graph, load) = with_load_step(graph).map_err(|e| {
            ModelError::Unsupported("the load step".into(), ConfigValue::Text(format!("{e:?}")))
        })?;
        debug_assert_eq!(load, STAGE_LOAD);
        Ok(BlockModel {
            config: c,
            nodes,
            graph,
            ops: rows,
        })
    }

    /// The words of the step rule's row. `early`: rounds before the last are sent to the client
    /// too, unsettled.
    pub fn rule_words(&self, early: bool) -> Vec<u64> {
        let (c, n) = (&self.config, &self.nodes);
        let mut words = vec![
            u64::from(early),
            c.context,
            c.pad(),
            c.block,
            c.vocab,
            c.mask,
        ];
        words.extend([n.prompt.0, n.ids.0, n.unmask.0]);
        words.extend(&c.schedule);
        words
    }

    /// The number formats of the prompt tokens and of the block a round emits.
    pub fn leaf_codecs(&self) -> Vec<LeafCodecWire> {
        let codec = || RegisteredSpecWire {
            id: "coral/i64".to_string(),
            attributes: vec![],
        };
        [self.nodes.prompt, self.nodes.unmask]
            .map(|node| LeafCodecWire {
                node,
                codec: codec(),
            })
            .into()
    }

    /// The checkpoint tensor of each weight leaf.
    pub fn weight_sources(&self) -> Vec<WeightSourceWire> {
        let (dtype, codec) = if self.config.format == 0 {
            ("BF16", "coral/bf16")
        } else {
            ("F32", "coral/f32")
        };
        tensors(&self.config)
            .into_iter()
            .zip(self.nodes.weights.0..)
            .map(|(Stored { name, shape }, node)| WeightSourceWire {
                node: NodeIxWire(node),
                tensors: vec![CheckpointTensorWire { name, shape }],
                dtype: dtype.to_string(),
                codec: RegisteredSpecWire {
                    id: codec.to_string(),
                    attributes: vec![],
                },
                scales: None,
            })
            .collect()
    }
}

/// The number formats the model's values are stored in: the weights', f32, and 64-bit integers for
/// the ids.
fn codec_specs(c: &BlockConfig) -> Vec<RegisteredSpecWire> {
    let float: &[&str] = if c.format == 0 {
        &["coral/bf16", "coral/f32"]
    } else {
        &["coral/f32"]
    };
    float
        .iter()
        .chain(&["coral/i64"])
        .map(|id| RegisteredSpecWire {
            id: id.to_string(),
            attributes: vec![],
        })
        .collect()
}

/// The nodes that have a role, for the code that fills and reads the buffers.
pub fn nodes(config: &mut ConfigReader) -> Result<Nodes, ModelError> {
    Ok(BlockModel::new(BlockConfig::read(config)?)?.nodes)
}

/// The model family.
pub struct BlockDiffusion;

impl ModelSpec for BlockDiffusion {
    fn name(&self) -> &'static str {
        "block diffusion"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["block_diffusion"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let c = BlockConfig::read(config)?;
        let codecs = codec_specs(&c);
        let m = BlockModel::new(c)?;
        let decode = vec![RegisteredSpecWire {
            id: ops::BLOCK_REFINE.to_string(),
            attributes: m.rule_words(false),
        }];
        let weights = m.weight_sources();
        let leaves = m.leaf_codecs();
        let data = ModelWire {
            graph: m.graph,
            weights,
            leaves,
            ops: m.ops,
            decode,
        };
        Ok(ReferenceModelWire { data, codecs })
    }
}

#[cfg(test)]
mod tests;

//! RWKV-7 as a server takes a model: the graph of one token step, its weights by their names in the
//! authors' checkpoints, and what a request keeps from step to step. Written from the RWKV-7 paper
//! (arXiv 2503.14456) and the authors' published step (BlinkDL/RWKV-LM,
//! `RWKV-v7/rwkv_v7_numpy.py`); a comment beside a group of nodes gives the formula.
//!
//! **What outlives a step** is three values a layer: the row after each of the two norms, which the
//! next token's step mixes in, and a matrix a head. Nothing is kept of every step, so the model has
//! no store of pages.
#![forbid(unsafe_code)]
use coral::model::{
    CheckpointTensorWire, ConfigReader, ConfigValue, MadeTable, ModelError, ModelSpec, ModelWire,
    PromptForm, ReferenceModelWire, RegionWire, RegisteredSpecWire, SETTINGS_WORDS, StoreWire,
    TokenFamily, TokenModel, TokenStep, WeightSourceWire, elements, ops, reference_of, slot,
};
use coral::graph::{Kind, ModelGraph, NodeIxWire, Reach};

/// The ids of this plugin's operators.
pub mod own {
    pub const GROUP_NORM: &str = "external.rwkv7/group-norm";
    pub const TOKEN_MIX: &str = "external.rwkv7/token-mix";
    pub const LOW_RANK: &str = "external.rwkv7/low-rank";
    pub const STATE_STEP: &str = "external.rwkv7/state-step";
    pub const STATE_READ: &str = "external.rwkv7/state-read";
    pub const TIME_OUT: &str = "external.rwkv7/time-out";
    pub const SQUARE_RELU: &str = "external.rwkv7/square-relu";
}

/// The word that names f32 as an operator's result format.
const F32: u64 = 1;
/// The epsilon of a layer norm, and that of the norm over heads: `64e-5`, whatever the head's size.
const LAYER_EPS: [u64; 2] = [1, 100_000];
const HEADS_EPS: [u64; 2] = [64, 100_000];

/// The sizes, by the names of the family's `config.json`.
#[derive(Clone, Debug)]
pub struct Config {
    pub layers: u64,
    pub width: u64,
    // The numbers of a head.
    pub size: u64,
    // The width of the channel mix's inside.
    pub inner: u64,
    pub vocab: u64,
    /// The ranks of the small matrices for the decay, the rate, the first layer's share in the
    /// value, and the gate.
    pub ranks: [u64; 4],
    pub context: u64,
}

impl Config {
    /// The sizes that `c` has.
    ///
    /// # Errors
    /// A key that is not there or not of its type, and a width that is no whole number of heads.
    pub fn read(c: &mut ConfigReader) -> Result<Config, ModelError> {
        c.expect("model_type", &[ConfigValue::Text("rwkv7".into())])?;
        let mut size = |key: &str| {
            c.size(key).and_then(|n| {
                if n == 0 {
                    Err(ModelError::Unsupported(key.into(), ConfigValue::Int(0)))
                } else {
                    Ok(n)
                }
            })
        };
        let of = Config {
            layers: size("num_hidden_layers")?,
            width: size("hidden_size")?,
            size: size("head_dim")?,
            inner: size("intermediate_size")?,
            vocab: size("vocab_size")?,
            ranks: [
                size("decay_low_rank_dim")?,
                size("a_low_rank_dim")?,
                size("v_low_rank_dim")?,
                size("gate_low_rank_dim")?,
            ],
            context: size("max_position_embeddings")?,
        };
        if !of.width.is_multiple_of(of.size) {
            return Err(ModelError::Unsupported(
                "head_dim".into(),
                ConfigValue::Int(of.size as i64),
            ));
        }
        Ok(of)
    }
}

/// One value that a request keeps, and the nodes that make and read it.
struct Kept {
    made: NodeIxWire,
    readers: Vec<NodeIxWire>,
}

/// The graph of one token step.
pub struct Model {
    pub config: Config,
    pub graph: ModelGraph,
    pub step: TokenStep,
    weights: Vec<WeightSourceWire>,
    kept: Vec<Kept>,
}

/// The graph under construction. Every node is of one token.
struct Builder {
    c: Config,
    g: ModelGraph,
    weights: Vec<WeightSourceWire>,
    kept: Vec<Kept>,
}

type Made = Result<NodeIxWire, String>;

impl Builder {
    /// The checkpoint's tensor `name`.
    fn weight(&mut self, name: String, shape: &[u64]) -> Made {
        let n = elements(shape);
        let row = self
            .g
            .op_index(ops::WEIGHT, &[self.weights.len() as u64, n], Kind::Weight)?;
        let node = self.g.node(row, &[], n)?;
        self.weights.push(WeightSourceWire {
            node,
            tensors: vec![CheckpointTensorWire {
                name,
                shape: shape.to_vec(),
            }],
            dtype: "F32".to_string(),
            codec: RegisteredSpecWire {
                id: "coral/f32".to_string(),
                attributes: vec![],
            },
            scales: None,
        });
        Ok(node)
    }

    fn node(&mut self, op: &str, words: &[u64], inputs: &[(NodeIxWire, Reach)], len: u64) -> Made {
        let row = self.g.op_index(op, words, Kind::Continuous)?;
        self.g.node(row, inputs, len)
    }

    /// A node over values of this step.
    fn now(&mut self, op: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> Made {
        let inputs: Vec<_> = inputs.iter().map(|n| (*n, Reach::Now)).collect();
        self.node(op, words, &inputs, len)
    }

    /// `W x`, with the checkpoint's matrix `name` of `out` rows.
    fn product(&mut self, name: String, x: NodeIxWire, inner: u64, out: u64) -> Made {
        let w = self.weight(name, &[out, inner])?;
        self.now(ops::MATMUL, &[1, out, inner, F32], &[x, w], out)
    }

    fn sum(&mut self, a: NodeIxWire, b: NodeIxWire) -> Made {
        self.now(ops::ADD, &[self.c.width, 2, F32], &[a, b], self.c.width)
    }

    /// The norm `name` over `groups` of the row.
    fn norm(&mut self, name: &str, x: NodeIxWire, groups: u64, eps: [u64; 2]) -> Made {
        let c = self.c.width;
        let scale = self.weight(format!("{name}.weight"), &[c])?;
        let offset = self.weight(format!("{name}.bias"), &[c])?;
        self.now(
            own::GROUP_NORM,
            &[groups, c / groups, eps[0], eps[1]],
            &[x, scale, offset],
            c,
        )
    }

    /// The layer norm `name` of `x`, and for each of `shares` the normed row moved toward the one
    /// of the token before: `x + m (before - x)`. The normed row is what the request keeps.
    fn shifted(
        &mut self,
        name: &str,
        x: NodeIxWire,
        shares: &[String],
    ) -> Result<Vec<NodeIxWire>, String> {
        let c = self.c.width;
        let shares = shares
            .iter()
            .map(|m| self.weight(m.clone(), &[1, 1, c]))
            .collect::<Result<Vec<_>, _>>()?;
        let made = self.norm(name, x, 1, LAYER_EPS)?;
        let mixed = |m| {
            self.node(
                own::TOKEN_MIX,
                &[c],
                &[(made, Reach::Before), (made, Reach::Now), (m, Reach::Now)],
                c,
            )
        };
        let readers = shares
            .into_iter()
            .map(mixed)
            .collect::<Result<Vec<_>, _>>()?;
        self.kept.push(Kept {
            made,
            readers: readers.clone(),
        });
        Ok(readers)
    }

    /// `outer(inner(x M1) M2 + b)`, with the matrices `<name>1` and `<name>2` as the checkpoint has
    /// them; `b` is there if `outer` is.
    fn low_rank(&mut self, name: &str, x: NodeIxWire, rank: u64, inner: u64, outer: u64) -> Made {
        let c = self.c.width;
        let mut inputs = vec![
            x,
            self.weight(format!("{name}1"), &[c, rank])?,
            self.weight(format!("{name}2"), &[rank, c])?,
        ];
        if outer != 0 {
            inputs.push(self.weight(format!("{name}0"), &[1, 1, c])?);
        }
        self.now(own::LOW_RANK, &[c, rank, c, inner, outer], &inputs, c)
    }

    /// The time mix of layer `l` over `x`. `first`: the first layer's value, for every layer after
    /// it. Gives the output and this layer's value.
    fn time_mix(
        &mut self,
        l: u64,
        x: NodeIxWire,
        first: Option<NodeIxWire>,
    ) -> Result<(NodeIxWire, NodeIxWire), String> {
        let (c, size) = (self.c.width, self.c.size);
        let heads = c / size;
        let [decay, rate, value, gate] = self.c.ranks;
        let at = |n: &str| format!("blocks.{l}.att.{n}");
        let shares = ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"].map(at);
        let mixed = self.shifted(&format!("blocks.{l}.ln1"), x, &shares)?;
        let [xr, xw, xk, xv, xa, xg] = mixed[..] else {
            return Err("six mixes".into());
        };
        // r = Wr xr; w = exp(-e^(-1/2) sigmoid(tanh(xw D1) D2 + d)); k = Wk xk; v = Wv xv, and
        // after the first layer v + s (v0 - v), s = sigmoid(xv V1 V2 + u); a = sigmoid(xa A1 A2 +
        // b); g = sigmoid(xg G1) G2.
        let r = self.product(at("receptance.weight"), xr, c, c)?;
        let w = self.low_rank(&at("w"), xw, decay, 1, 2)?;
        let k = self.product(at("key.weight"), xk, c, c)?;
        let mut v = self.product(at("value.weight"), xv, c, c)?;
        if let Some(first) = first {
            let share = self.low_rank(&at("v"), xv, value, 0, 1)?;
            v = self.now(own::TOKEN_MIX, &[c], &[first, v, share], c)?;
        }
        let a = self.low_rank(&at("a"), xa, rate, 0, 1)?;
        let g = self.low_rank(&at("g"), xg, gate, 2, 0)?;
        // S' = S diag(w) - (S u) (a u)^T + v k'^T with u = k k_k over its length and k' = k (1 +
        // (a - 1) k_a); then S' r.
        let (k_k, k_a) = (
            self.weight(at("k_k"), &[1, 1, c])?,
            self.weight(at("k_a"), &[1, 1, c])?,
        );
        let state = NodeIxWire(self.g.nodes.len() as u64);
        let inputs: Vec<_> = [(state, Reach::Before)]
            .into_iter()
            .chain([w, k, v, a, k_k, k_a].map(|n| (n, Reach::Now)))
            .collect();
        let made = self.node(own::STATE_STEP, &[heads, size], &inputs, c * size)?;
        let read = self.now(own::STATE_READ, &[heads, size], &[made, r], c)?;
        self.kept.push(Kept {
            made,
            readers: vec![read],
        });
        // y = norm over heads; y + (sum r k' r_k) v; o = Wo (g y).
        let y = self.norm(&at("ln_x"), read, heads, HEADS_EPS)?;
        let r_k = self.weight(at("r_k"), &[heads, size])?;
        let y = self.now(
            own::TIME_OUT,
            &[heads, size],
            &[y, r, k, a, v, g, k_a, r_k],
            c,
        )?;
        Ok((self.product(at("output.weight"), y, c, c)?, v))
    }

    /// The channel mix of layer `l`: `Wv max(Wk xk, 0)^2`.
    fn channel_mix(&mut self, l: u64, x: NodeIxWire) -> Made {
        let (c, f) = (self.c.width, self.c.inner);
        let at = |n: &str| format!("blocks.{l}.ffn.{n}");
        let mixed = self.shifted(&format!("blocks.{l}.ln2"), x, &[at("x_k")])?;
        let k = self.product(at("key.weight"), mixed[0], c, f)?;
        let k = self.now(own::SQUARE_RELU, &[f], &[k], f)?;
        self.product(at("value.weight"), k, f, c)
    }
}

impl Model {
    /// The model of these sizes.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(config: Config) -> Result<Model, String> {
        let c = config.clone();
        let mut b = Builder {
            c: config,
            g: ModelGraph::default(),
            weights: vec![],
            kept: vec![],
        };
        let mut leaf = |s, len| {
            let row = b.g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
            b.g.node(row, &[], len)
        };
        let (token, position, settings) = (
            leaf(slot::TOKEN, 1)?,
            leaf(slot::POSITION, 1)?,
            leaf(slot::SETTINGS, SETTINGS_WORDS)?,
        );
        let table = b.weight("emb.weight".into(), &[c.vocab, c.width])?;
        let embed = b.now(
            ops::LOOKUP,
            &[1, c.vocab, c.width],
            &[token, table],
            c.width,
        )?;
        let mut x = b.norm("blocks.0.ln0", embed, 1, LAYER_EPS)?;
        let mut first = None;
        for l in 0..c.layers {
            let (out, value) = b.time_mix(l, x, first)?;
            first = first.or(Some(value));
            x = b.sum(x, out)?;
            let out = b.channel_mix(l, x)?;
            x = b.sum(x, out)?;
        }
        let x = b.norm("ln_out", x, 1, LAYER_EPS)?;
        let logits = b.product("head.weight".into(), x, c.width, c.vocab)?;
        let row = b.g.op_index(ops::SAMPLE, &[c.vocab], Kind::Discrete)?;
        let sample = b.g.node(
            row,
            &[
                (logits, Reach::Now),
                (settings, Reach::Now),
                (position, Reach::Now),
            ],
            1,
        )?;
        b.g.emitting = vec![logits, sample];
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab: c.vocab,
        };
        Ok(Model {
            config: c,
            graph: b.g,
            step,
            weights: b.weights,
            kept: b.kept,
        })
    }

    /// The reference model: the graph as plan data, with what its rows, weights and leaves mean.
    fn reference(&self) -> Result<ReferenceModelWire, ModelError> {
        let refused = |e: String| ModelError::Unsupported(e, ConfigValue::Null);
        let codecs = ["coral/f32", "coral/i32", "coral/i64", "coral/u32"];
        Ok(ReferenceModelWire {
            data: ModelWire {
                graph: self
                    .step
                    .graph_data(&self.graph)
                    .map_err(|e| refused(format!("{e:?}")))?,
                ops: self.graph.registered_specs(),
                decode: vec![RegisteredSpecWire {
                    id: ops::SAMPLE_ONE.to_string(),
                    attributes: self.step.rule_words(),
                }],
                weights: self.weights.clone(),
                leaves: self.step.leaf_codecs(),
            },
            codecs: codecs
                .map(|id| RegisteredSpecWire {
                    id: id.to_string(),
                    attributes: vec![],
                })
                .into(),
        })
    }

    /// One store of states, a unit a request, with a region for each kept value.
    fn token_model(self) -> Result<TokenModel, ModelError> {
        let mut region_of = vec![None; self.graph.nodes.len()];
        for (region, k) in (0..).zip(&self.kept) {
            [k.made]
                .iter()
                .chain(&k.readers)
                .for_each(|n| region_of[n.0 as usize] = Some(region));
        }
        let bytes = |k: &Kept| 4 * self.graph.nodes[k.made.0 as usize].len;
        Ok(TokenModel {
            stores: vec![StoreWire {
                cells: Some(1),
                steps_read: Some(1),
                in_place: true,
            }],
            regions: self
                .kept
                .iter()
                .map(|k| RegionWire {
                    store: 0,
                    cell_bytes: bytes(k),
                    has_stated_values: true,
                })
                .collect(),
            region_of,
            max_context_tokens: self.config.context,
            prompt: PromptForm::Pieces,
            reference: self.reference()?,
            graph: self.graph,
        })
    }
}

/// The RWKV-7 family.
pub struct Rwkv7;

fn made(config: &mut ConfigReader) -> Result<Model, ModelError> {
    Model::new(Config::read(config)?).map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))
}

impl ModelSpec for Rwkv7 {
    fn name(&self) -> &'static str {
        "RWKV-7"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["rwkv7"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        made(config)?.reference()
    }
}

impl TokenFamily for Rwkv7 {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        reference_of(self, &mut source.clone())?;
        made(&mut source)?.token_model()
    }

    fn tables(&self, _source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Ok(vec![])
    }
}

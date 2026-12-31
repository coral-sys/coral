//! **A drafter for Llama 3.1**: one layer of an EAGLE-3 checkpoint, which proposes the token after
//! the next one. Nothing trusts its draft tokens: the model's own pick accepts or rejects each, and
//! no token that a client gets is computed from them.
//!
//! The checkpoint is another one than the model's. In a served checkpoint both stand together: the
//! drafter's tensors under names that begin with [`PREFIX`], and its settings in the object
//! `drafter` of the `config.json`. The graph is read from the authors' code (their EAGLE
//! repository, `eagle/model/cnets.py`: `Model.forward` and the decoder layer that it calls), which
//! is what vLLM v0.34.0 runs too (`vllm/model_executor/models/llama_eagle3.py`).
//!
//! **It runs in three parts:**
//! 1. [`Eagle3Start`], appended to the model's own nodes: the rows that go into three of the
//!    model's layers, joined and projected to one row. Every row of the model has one, those of a
//!    prompt too.
//! 2. [`Eagle3Keep`], from that row at `p` and the token at `p + 1`: the drafter's key and value at
//!    `p`. It computes no query and proposes nothing, so a prompt costs no attention.
//! 3. [`Eagle3Step`], one step for each draft token. **At position `p`** it reads the token at
//!    `p + 1` and [`Eagle3Start::row`] at `p`, attends to the last positions up to `p`, and
//!    proposes the token at `p + 2`. The next step takes that draft token and this step's own row
//!    [`Eagle3Step::made`] in place of the model's: one graph serves both. The first step takes the
//!    last row that [`Eagle3Keep`] had once more, at the position behind it: every pass writes only
//!    behind what the one before it wrote. So it sees its own row twice and the others one position
//!    further away. Counted with the exact model along 53 recorded answers, that costs nothing:
//!    2.68 and 2.60 tokens a step either way.
//!
//! **It attends to a window.** The authors' code attends to the whole text, but such a drafter is
//! trained on short texts and proposes noise at the end of a long one.
//!
//! **It picks among fewer tokens than the model has.** Its head has a row for each of the more
//! frequent ones, and a table says which token of the model each row stands for ([`VOCABULARY`]).
use crate::{slot, Config, Model, ModelGraph, SETTINGS_WORDS};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::graph::{Kind, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{elements, ops, CheckpointTensor, ProposerSampling};
use coral_plan_schema::token_step::slot::ROW;
pub use coral_plan_schema::token_step::{PROPOSER_ANGLES as ANGLES, PROPOSER_PREFIX as PREFIX};

/// The operator that joins rows.
pub(crate) const CONCAT: &str = "coral/concat";

/// The table that gives the model's token for each row of the drafter's head. The checkpoint stores
/// the distance to it (`d2t`).
pub const VOCABULARY: &str = "drafter.vocabulary";

/// The settings of a drafter.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Eagle3Config {
    /// `intermediate_size`.
    pub ffn: u64,
    /// `draft_vocab_size`: the rows of its head.
    pub vocab: u64,
    /// `rms_norm_eps` as a fraction.
    pub eps: (u64, u64),
    /// `rope_theta`; without scaling.
    pub theta: u64,
    /// How many of its last steps it attends to. Not in the checkpoint.
    pub window: u64,
}

impl Eagle3Config {
    /// The drafter's settings in the served `config.json`, for the model `c`: its own published
    /// ones, each key behind [`PREFIX`].
    ///
    /// # Errors
    /// The first key that is missing or has a setting this graph does not compute. The drafter's
    /// layer has the widths and the heads of the model's.
    pub fn read(
        config: &mut ConfigReader,
        c: &Config,
        window: u64,
    ) -> Result<Eagle3Config, ModelError> {
        let key = |name: &str| format!("{PREFIX}{name}");
        let text = |s: &str| ConfigValue::Text(s.into());
        let int = |n: u64| ConfigValue::Int(n as i64);
        for (name, value) in [
            ("model_type", text("llama")),
            ("hidden_act", text("silu")),
            ("num_hidden_layers", int(1)),
            ("hidden_size", int(c.hidden)),
            ("num_attention_heads", int(c.heads)),
            ("num_key_value_heads", int(c.kv_heads)),
            ("vocab_size", int(c.vocab)),
            ("tie_word_embeddings", ConfigValue::Bool(false)),
        ] {
            config.expect(&key(name), &[value])?;
        }
        // `max_position_embeddings` is the length of its training texts; the window stands for it.
        // The weights are stored in `torch_dtype` and served in the model's format.
        for name in [
            "architectures",
            "bos_token_id",
            "eos_token_id",
            "initializer_range",
            "max_position_embeddings",
            "pad_token_id",
            "torch_dtype",
            "transformers_version",
            "use_cache",
            "use_custom_architecture",
        ] {
            config.ignore(&[&key(name)]);
        }
        // The authors' code takes 10,000 where the file says nothing.
        let theta = key("rope_theta");
        let theta = if config.get(&theta).is_some() {
            config.whole(&theta)?
        } else {
            10_000
        };
        let d = Eagle3Config {
            ffn: config.size(&key("intermediate_size"))?,
            vocab: config.size(&key("draft_vocab_size"))?,
            eps: config.fraction(&key("rms_norm_eps"))?,
            theta,
            window,
        };
        if d.vocab == 0 || d.vocab > c.vocab {
            return Err(ModelError::Unsupported(
                key("draft_vocab_size"),
                int(d.vocab),
            ));
        }
        if window == 0 || c.layers < 6 {
            return Err(ModelError::Unsupported(
                "num_hidden_layers".into(),
                int(c.layers),
            ));
        }
        Ok(d)
    }

    /// The words of the drafter's table of angles, as [`Config::rope_attributes`] has them for the
    /// model's, for every position.
    pub fn angle_words(&self, c: &Config) -> Vec<u64> {
        vec![
            c.max_context_tokens,
            c.head_dim(),
            self.theta,
            0,
            0,
            0,
            0,
            0,
            c.format,
        ]
    }
}

/// The layers of the model whose input rows the drafter reads: the third, the middle one and the
/// last but two (`modeling_llama_kv.py`: 2, L / 2, L - 3).
pub const fn source_layers(layers: u64) -> [u64; 3] {
    [2, layers / 2, layers - 3]
}

fn tensor(name: &str, shape: &[u64]) -> CheckpointTensor {
    CheckpointTensor {
        name: format!("{PREFIX}{name}"),
        shape: shape.to_vec(),
    }
}

fn input(g: &mut ModelGraph, s: u64, len: u64) -> Result<NodeIxWire, String> {
    let row = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
    g.node(row, &[], len)
}

/// A node that reads only the step's own values.
fn now(
    g: &mut ModelGraph,
    id: &str,
    words: &[u64],
    from: &[NodeIxWire],
    len: u64,
) -> Result<NodeIxWire, String> {
    let op = g.op_index(id, words, Kind::Continuous)?;
    let from: Vec<_> = from.iter().map(|n| (*n, Reach::Now)).collect();
    g.node(op, &from, len)
}

/// **Part 1**: nodes appended after those of the model, which stay as they are.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Eagle3Start {
    /// The projection's weight.
    pub weight: NodeIxWire,
    /// The three rows in one, in the order of the layers.
    pub joined: NodeIxWire,
    /// The row that a step of the drafter starts from.
    pub row: NodeIxWire,
}

impl Eagle3Start {
    /// The tensor that these nodes read.
    pub fn tensor(c: &Config) -> CheckpointTensor {
        tensor("fc.weight", &[c.hidden, 3 * c.hidden])
    }

    /// The nodes, appended to the graph of `m`; `leaf` is the number of the weight.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn append(m: &mut Model, leaf: u64) -> Result<Eagle3Start, String> {
        let (h, f) = (m.config.hidden, m.config.format);
        let rows = source_layers(m.config.layers).map(|l| m.layers[l as usize - 1].sum_ffn);
        let g = &mut m.graph;
        let len = elements(&Eagle3Start::tensor(&m.config).shape);
        let op = g.op_index(ops::WEIGHT, &[leaf, len], Kind::Weight)?;
        let weight = g.node(op, &[], len)?;
        let two = now(g, CONCAT, &[1, h, h], &rows[..2], 2 * h)?;
        let joined = now(g, CONCAT, &[1, 2 * h, h], &[two, rows[2]], 3 * h)?;
        let row = now(g, ops::MATMUL, &[1, h, 3 * h, f], &[joined, weight], h)?;
        Ok(Eagle3Start {
            weight,
            joined,
            row,
        })
    }
}

/// The front that both later parts have: the leaves, the two norms, and the key and value. The
/// query of a drafting step is made and turned beside them, as the model's layers have it: the
/// three products read one row, the two turns the same angles, and a kernel can compute each group
/// as one.
struct Front {
    graph: ModelGraph,
    weights: Vec<NodeIxWire>,
    token: NodeIxWire,
    position: NodeIxWire,
    row: NodeIxWire,
    /// The rotated query; none for [`Eagle3Keep`].
    query: Option<NodeIxWire>,
    /// The rotated key, and the value.
    kept: [NodeIxWire; 2],
}

/// How many of [`Eagle3Step::tensors`] the front reads: those are its first ones.
const FRONT: usize = 6;

impl Front {
    /// The front over the weights `all`, of which the first [`FRONT`] are its own and the next one,
    /// if there is one, is the query's.
    fn new(c: &Config, d: &Eagle3Config, all: &[CheckpointTensor]) -> Result<Front, String> {
        let mut graph = ModelGraph::default();
        let g = &mut graph;
        let (h, hd, f) = (c.hidden, c.head_dim(), c.format);
        let kv = c.kv_heads * hd;
        let (token, position) = (input(g, slot::TOKEN, 1)?, input(g, slot::POSITION, 1)?);
        let row = input(g, ROW, h)?;
        let mut weights = vec![];
        for (i, t) in all.iter().enumerate() {
            let len = elements(&t.shape);
            let op = g.op_index(ops::WEIGHT, &[i as u64, len], Kind::Weight)?;
            weights.push(g.node(op, &[], len)?);
        }
        let [table, angles, norm_token, norm_row, wk, wv, ..] = weights[..] else {
            return Err("the drafter's front has six weights".into());
        };
        let embed = now(g, ops::LOOKUP, &[1, c.vocab, h], &[token, table], h)?;
        let norm = [1, h, d.eps.0, d.eps.1, f];
        let normed = [
            now(g, ops::RMS_NORM, &norm, &[embed, norm_token], h)?,
            now(g, ops::RMS_NORM, &norm, &[row, norm_row], h)?,
        ];
        let joined = now(g, CONCAT, &[1, h, h], &normed, 2 * h)?;
        let query = weights
            .get(FRONT)
            .map(|w| now(g, ops::MATMUL, &[1, h, 2 * h, f], &[joined, *w], h));
        let query = query.transpose()?;
        let k = now(g, ops::MATMUL, &[1, kv, 2 * h, f], &[joined, wk], kv)?;
        let v = now(g, ops::MATMUL, &[1, kv, 2 * h, f], &[joined, wv], kv)?;
        let at = now(
            g,
            ops::LOOKUP,
            &[1, c.max_context_tokens, hd],
            &[position, angles],
            hd,
        )?;
        let cos = now(g, ops::REPEAT_SLICE, &[hd, 0, hd / 2, 2], &[at], hd)?;
        let sin = now(g, ops::REPEAT_SLICE, &[hd, hd / 2, hd / 2, 2], &[at], hd)?;
        let turned = [1, c.heads, hd, f];
        let query = query.map(|q| now(g, ops::ROTATE, &turned, &[q, cos, sin], h));
        let query = query.transpose()?;
        let k = now(g, ops::ROTATE, &[1, c.kv_heads, hd, f], &[k, cos, sin], kv)?;
        Ok(Front {
            graph,
            weights,
            token,
            position,
            row,
            query,
            kept: [k, v],
        })
    }
}

/// **Part 2**: the drafter's key and value of one row of the model.
#[derive(Clone, Debug)]
pub struct Eagle3Keep {
    /// Its graph.
    pub graph: ModelGraph,
    /// The weight leaves, in the order of [`Eagle3Keep::tensors`].
    pub weights: Vec<NodeIxWire>,
    /// The token after the row's.
    pub token: NodeIxWire,
    /// The row's position.
    pub position: NodeIxWire,
    /// [`Eagle3Start::row`].
    pub row: NodeIxWire,
    /// The rotated key, and the value.
    pub kept: [NodeIxWire; 2],
}

impl Eagle3Keep {
    /// The tensors that the graph reads.
    pub fn tensors(c: &Config, d: &Eagle3Config) -> Vec<CheckpointTensor> {
        let mut all = Eagle3Step::tensors(c, d);
        all.truncate(FRONT);
        all
    }

    /// The graph for the model `c`.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(c: &Config, d: &Eagle3Config) -> Result<Eagle3Keep, String> {
        let Front {
            mut graph,
            weights,
            token,
            position,
            row,
            kept,
            ..
        } = Front::new(c, d, &Eagle3Keep::tensors(c, d))?;
        graph.emitting = kept.to_vec();
        Ok(Eagle3Keep {
            graph,
            weights,
            token,
            position,
            row,
            kept,
        })
    }
}

/// **Part 3**: one step of the drafter.
#[derive(Clone, Debug)]
pub struct Eagle3Step {
    /// Its graph.
    pub graph: ModelGraph,
    /// The token after the row's.
    pub token: NodeIxWire,
    /// The row's position.
    pub position: NodeIxWire,
    /// The settings of the request, which no step reads.
    pub settings: NodeIxWire,
    /// The row that the step starts from: [`Eagle3Start::row`], or [`Eagle3Step::made`] of the step
    /// before.
    pub row: NodeIxWire,
    /// The weight leaves, in the order of [`Eagle3Step::tensors`].
    pub weights: Vec<NodeIxWire>,
    /// The rotated key, and the value: what [`Eagle3Keep`] makes of the same row and token.
    pub kept: [NodeIxWire; 2],
    /// The attention output.
    pub attention: NodeIxWire,
    /// The row that the next step starts from. The last norm comes behind it.
    pub made: NodeIxWire,
    /// The logits of the head's rows.
    pub logits: NodeIxWire,
    /// The largest of them: a row of the head, not a token.
    pub largest: NodeIxWire,
    /// The draft token.
    pub draft_token: NodeIxWire,
}

impl Eagle3Step {
    /// How a step picks its token. The draft token is one of the model's, so the next step holds it
    /// against the model's vocabulary.
    pub fn pick(&self, c: &Config) -> ProposerSampling {
        ProposerSampling {
            settings: self.settings,
            proposed_token: self.draft_token,
            vocab: c.vocab,
        }
    }

    /// The tensors that the graph reads, in the order of its weight leaves. The embedding table is
    /// the model's.
    pub fn tensors(c: &Config, d: &Eagle3Config) -> Vec<CheckpointTensor> {
        let (h, kv, f) = (c.hidden, c.kv_heads * c.head_dim(), d.ffn);
        let layer = |name: &str, shape: &[u64]| tensor(&format!("layers.0.{name}.weight"), shape);
        vec![
            CheckpointTensor {
                name: "model.embed_tokens.weight".into(),
                shape: vec![c.vocab, h],
            },
            CheckpointTensor {
                name: ANGLES.into(),
                shape: vec![c.max_context_tokens, c.head_dim()],
            },
            layer("input_layernorm", &[h]),
            layer("hidden_norm", &[h]),
            layer("self_attn.k_proj", &[kv, 2 * h]),
            layer("self_attn.v_proj", &[kv, 2 * h]),
            layer("self_attn.q_proj", &[h, 2 * h]),
            layer("self_attn.o_proj", &[h, h]),
            layer("post_attention_layernorm", &[h]),
            layer("mlp.gate_proj", &[f, h]),
            layer("mlp.up_proj", &[f, h]),
            layer("mlp.down_proj", &[h, f]),
            tensor("norm.weight", &[h]),
            tensor("lm_head.weight", &[d.vocab, h]),
            CheckpointTensor {
                name: VOCABULARY.into(),
                shape: vec![d.vocab, 1],
            },
        ]
    }

    /// The graph for the model `c`.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(c: &Config, d: &Eagle3Config) -> Result<Eagle3Step, String> {
        let Front {
            mut graph,
            weights,
            token,
            position,
            row,
            query: Some(q),
            kept: [k, v],
        } = Front::new(c, d, &Eagle3Step::tensors(c, d))?
        else {
            return Err("a step of the drafter has a query".into());
        };
        let g = &mut graph;
        let (h, hd, f) = (c.hidden, c.head_dim(), c.format);
        let settings = input(g, slot::SETTINGS, SETTINGS_WORDS)?;
        let [_, wo, norm_ffn, gate, up, down, norm, head, vocabulary] = weights[FRONT..] else {
            return Err("the drafter's weights are not those that its graph names".into());
        };
        let norm_of = |g: &mut ModelGraph, x, w| {
            now(g, ops::RMS_NORM, &[1, h, d.eps.0, d.eps.1, f], &[x, w], h)
        };
        let product = |g: &mut ModelGraph, out: u64, inn: u64, x, w| {
            now(g, ops::MATMUL, &[1, out, inn, f], &[x, w], out)
        };

        // The words 2 and `window` say what the reach of the keys and values says.
        let op = g.op_index(
            ops::ATTENTION,
            &[1, c.heads, c.kv_heads, hd, 2, d.window, 0, f],
            Kind::Continuous,
        )?;
        let last = Reach::Last(d.window);
        let attention = g.node(op, &[(q, Reach::Now), (k, last), (v, last)], h)?;
        let o = product(g, h, h, attention, wo)?;
        // The row itself is added, not its norm.
        let sum = now(g, ops::ADD, &[h, 2, f], &[row, o], h)?;
        let x = norm_of(g, sum, norm_ffn)?;
        let sides = [product(g, d.ffn, h, x, gate)?, product(g, d.ffn, h, x, up)?];
        let act = now(g, ops::GATED_SILU, &[d.ffn, f], &sides, d.ffn)?;
        let down = product(g, h, d.ffn, act, down)?;
        let made = now(g, ops::ADD, &[h, 2, f], &[sum, down], h)?;
        let last = norm_of(g, made, norm)?;
        let logits = product(g, d.vocab, h, last, head)?;
        let pick = g.op_index(ops::FIRST_LARGEST, &[d.vocab], Kind::Discrete)?;
        let largest = g.node(pick, &[(logits, Reach::Now)], 1)?;
        let named = g.op_index(ops::LOOKUP, &[1, d.vocab, 1], Kind::Continuous)?;
        let draft_token = g.node(named, &[(largest, Reach::Now), (vocabulary, Reach::Now)], 1)?;
        g.emitting = vec![last, logits, largest, draft_token];
        Ok(Eagle3Step {
            graph,
            weights,
            token,
            position,
            settings,
            row,
            kept: [k, v],
            attention,
            made,
            logits,
            largest,
            draft_token,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests;

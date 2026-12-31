//! **EAGLE's first form of a trained draft head**: one layer of Llama's kind that proposes the
//! token after the next one from a token and the last row of another model ([`Eagle1Base`]).
//! Nothing trusts its draft tokens: each is judged by that model's own pick, and no emitted token
//! is computed from them.
//!
//! The one head that is read here is published without its code
//! (Momorami/EAGLE-DeepSeek-V2-Lite-Chat-v2 at 14ca7759, Apache-2.0 by its page). The code is
//! EAGLE's (SafeAILab/EAGLE at cb7e0841, `eagle/model/cnets1.py`, Apache-2.0); the numbers in the
//! comments below are its lines.
//!
//! **A step at position `p`** reads the token at `p + 1` and the model's row at `p`, after its last
//! norm. It turns its queries and keys by `p`, attends to its own last steps up to `p`, and
//! proposes the token at `p + 2`. For the draft token after that, the next step takes this draft
//! token as its token and this step's own row in place of the model's (697-725): one graph serves
//! both.
//!
//! **It runs in two parts**, each a graph of one row. [`Eagle1Keep`] runs on every row of the
//! model, those of a prompt too, and gives the key and the value of that step and nothing else.
//! [`Eagle1Step`] is the whole step, on one row a request for each draft token. **A server's first
//! pass is not the published one.** The published code drafts from the last kept row on its own
//! place `p`. A server's pass may not write a kept place again, so its first pass takes the same
//! row and token at `p + 1` and stores its key there once more; each further pass stands one place
//! on.
//!
//! **It attends to a window** ([`Eagle1Config::window`]). The published code attends to the whole
//! text. On recorded answers this drafter's tokens are worse than those from the text alone where
//! it sees all of a long text, and better where it sees the last 2,048 tokens.
//!
//! **What is unlike a layer of Llama, and unlike the model's own**:
//! - no norm stands before attention: the first layer has none (398-400), and there is no other;
//! - no norm stands before the output matrix, which is the model's own (702, 733);
//! - the projection into the layer has a bias (524);
//! - a head's halves are turned against each other, as in Llama, whatever the model's own layers
//!   do.
//!
//! **The table of the tokens is the model's own.** The published file has a copy of it, which no
//! server needs to hold: `tools/drafters/make_drafter.py` leaves it out, once every number of it is
//! the model's. All 209,715,200 are.
#![forbid(unsafe_code)]

use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::rope::made_table;
use coral_plan_schema::token_step::{
    elements, ops, slot, CheckpointTensor, MadeTable, TokenStep, SETTINGS_WORDS,
};
use coral_plan_schema::token_step::slot::ROW;
use coral_plan_schema::token_step::{PROPOSER_ANGLES as ANGLES, PROPOSER_PREFIX as PREFIX};
use std::collections::BTreeMap;

/// The operator that joins rows.
const CONCAT: &str = "coral/concat";

/// The model's table of the tokens.
const TOKENS: &str = "model.embed_tokens.weight";

/// The model's output matrix.
const HEAD: &str = "lm_head.weight";

/// A matrix of the layer's attention.
fn attn(part: &str) -> String {
    format!("drafter.layers.0.self_attn.{part}.weight")
}

fn text(s: &str) -> ConfigValue {
    ConfigValue::Text(s.into())
}

fn unsupported(key: &str, n: u64) -> ModelError {
    ModelError::Unsupported(key.into(), ConfigValue::Int(n as i64))
}

/// `key` must be there and hold one of `accepted`. If it is missing, the published code uses a
/// default that is another setting.
fn required(
    config: &mut ConfigReader,
    key: &str,
    accepted: &[ConfigValue],
) -> Result<(), ModelError> {
    if config.get(key).is_none() {
        return Err(ModelError::Missing(key.into()));
    }
    config.expect(key, accepted)
}

/// A size of at least 1.
fn size(config: &mut ConfigReader, key: &str) -> Result<u64, ModelError> {
    match config.size(key)? {
        0 => Err(unsupported(key, 0)),
        n => Ok(n),
    }
}

/// **What the drafter takes of the model whose rows it reads.**
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Eagle1Base {
    /// The `model_type` of its `config.json`, which the head's own repeats.
    pub model_type: &'static str,
    /// The class that the head's settings name under `architectures`: a published head carries that
    /// of the model from which its layer is copied.
    pub architecture: &'static str,
    /// `hidden_size`: the numbers of a row.
    pub hidden: u64,
    /// `vocab_size`.
    pub vocab: u64,
    /// The longest context.
    pub max_context_tokens: u64,
    /// Its number format as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
}

/// What the graph of the drafter is built from: its own `config.json`, which stands under the key
/// `drafter` in the model's, and the model whose rows it reads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Eagle1Config {
    /// `hidden_size`, the model's.
    pub hidden: u64,
    /// `intermediate_size`: the width inside the feed-forward block.
    pub ffn_dim: u64,
    /// `num_attention_heads`.
    pub heads: u64,
    /// `num_key_value_heads`.
    pub kv_heads: u64,
    /// `vocab_size`, the model's.
    pub vocab: u64,
    /// `rms_norm_eps` as a fraction `(numerator, denominator)`.
    pub eps: (u64, u64),
    /// `rope_theta`.
    pub theta: u64,
    /// `max_position_embeddings`, or the model's if that is less.
    pub max_context_tokens: u64,
    /// The model's number format as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
    /// How many of its last steps a step attends to, itself among them. No checkpoint says it: the
    /// target does.
    pub window: u64,
}

impl Eagle1Config {
    /// The drafter that `config` describes, for the model `m`. A setting that the graph does not
    /// compute is refused by its name, and a key that is not read here stays unread.
    pub fn read(
        config: &mut ConfigReader,
        m: &Eagle1Base,
        window: u64,
    ) -> Result<Eagle1Config, ModelError> {
        let c = config;
        let k = |key: &str| format!("{PREFIX}{key}");
        let int = |n: u64| [ConfigValue::Int(n as i64)];
        required(c, &k("model_type"), &[text(m.model_type)])?;
        required(
            c,
            &k("architectures"),
            &[ConfigValue::List(vec![text(m.architecture)])],
        )?;
        required(c, &k("num_hidden_layers"), &int(1))?;
        required(c, &k("hidden_act"), &[text("silu")])?;
        required(c, &k("rope_scaling"), &[ConfigValue::Null])?;
        required(c, &k("tie_word_embeddings"), &[ConfigValue::Bool(false)])?;
        c.expect(&k("pretraining_tp"), &int(1))?;
        // What says nothing of the graph. The weights are stored in `torch_dtype` and served in the
        // model's format.
        for key in [
            "bos_token_id",
            "eos_token_id",
            "initializer_range",
            "torch_dtype",
            "transformers_version",
        ] {
            c.ignore(&[&k(key)]);
        }
        c.ignore(&[&k("use_cache")]);
        // The drafter reads the model's rows, and the model's table of the tokens and its output
        // matrix.
        required(c, &k("hidden_size"), &int(m.hidden))?;
        required(c, &k("vocab_size"), &int(m.vocab))?;
        let heads = size(c, &k("num_attention_heads"))?;
        if !m.hidden.is_multiple_of(heads) || !(m.hidden / heads).is_multiple_of(2) {
            return Err(unsupported(&k("num_attention_heads"), heads));
        }
        let kv_heads = size(c, &k("num_key_value_heads"))?;
        if !heads.is_multiple_of(kv_heads) {
            return Err(unsupported(&k("num_key_value_heads"), kv_heads));
        }
        if window == 0 {
            return Err(unsupported("window", window));
        }
        Ok(Eagle1Config {
            hidden: m.hidden,
            ffn_dim: size(c, &k("intermediate_size"))?,
            heads,
            kv_heads,
            vocab: m.vocab,
            eps: c.fraction(&k("rms_norm_eps"))?,
            theta: size(c, &k("rope_theta"))?,
            max_context_tokens: size(c, &k("max_position_embeddings"))?.min(m.max_context_tokens),
            format: m.format,
            window,
        })
    }

    /// The number of elements of one head.
    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    /// The table [`ANGLES`], made and checked: every position of the context.
    pub fn table(&self) -> Result<MadeTable, String> {
        made_table(
            ANGLES,
            &[
                self.max_context_tokens,
                self.head_dim(),
                self.theta,
                0,
                0,
                0,
                0,
                0,
                self.format,
            ],
        )
    }
}

/// Every tensor that a whole step reads, with its shape as stored, in the order of its weight
/// leaves. The first and the last but one are the model's own. The head's have their published
/// names, behind `drafter.`: they stand in a file beside the model's, whose names would not tell
/// them apart.
pub fn tensors(c: &Eagle1Config) -> Vec<CheckpointTensor> {
    let (h, kv) = (c.hidden, c.kv_heads * c.head_dim());
    let row = |name: &str, shape: &[u64]| CheckpointTensor {
        name: name.into(),
        shape: shape.to_vec(),
    };
    let own = |name: &str, shape: &[u64]| row(&format!("{PREFIX}{name}"), shape);
    let layer = |name: &str, shape: &[u64]| own(&format!("layers.0.{name}.weight"), shape);
    vec![
        row(TOKENS, &[c.vocab, h]),
        own("fc.weight", &[h, 2 * h]),
        own("fc.bias", &[h]),
        layer("self_attn.q_proj", &[h, h]),
        layer("self_attn.k_proj", &[kv, h]),
        layer("self_attn.v_proj", &[kv, h]),
        layer("self_attn.o_proj", &[h, h]),
        layer("post_attention_layernorm", &[h]),
        layer("mlp.gate_proj", &[c.ffn_dim, h]),
        layer("mlp.up_proj", &[c.ffn_dim, h]),
        layer("mlp.down_proj", &[h, c.ffn_dim]),
        row(HEAD, &[c.vocab, h]),
        row(ANGLES, &[c.max_context_tokens, c.head_dim()]),
    ]
}

/// What both parts compute: the row that goes into the layer, and its key and value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Eagle1Kept {
    /// The embedded token.
    pub embed: NodeIxWire,
    /// It and the row in one row, the token first.
    pub joined: NodeIxWire,
    /// Their product with the projection, before the bias.
    pub product: NodeIxWire,
    /// The row that goes into the layer.
    pub into: NodeIxWire,
    /// The cosines and the sines of the position.
    pub angles: [NodeIxWire; 2],
    /// The key as the weight gives it.
    pub key: NodeIxWire,
    /// The key, turned. Later steps read it.
    pub key_turned: NodeIxWire,
    /// The value. Later steps read it.
    pub value: NodeIxWire,
}

/// **The part that keeps**: the key and the value of a step, for every row of the model.
#[derive(Clone, Debug)]
pub struct Eagle1Keep {
    /// The graph.
    pub graph: ModelGraph,
    /// The token behind the row.
    pub token: NodeIxWire,
    /// The position of the row.
    pub position: NodeIxWire,
    /// The model's row, which the part hands on as it is.
    pub row: NodeIxWire,
    /// The weight leaves, in the order of [`Eagle1Keep::tensors`].
    pub weights: Vec<NodeIxWire>,
    /// What it computes.
    pub kept: Eagle1Kept,
}

/// **The part that proposes**: the graph of one whole step of the head, and its nodes by name.
#[derive(Clone, Debug)]
pub struct Eagle1Step {
    /// The configuration.
    pub config: Eagle1Config,
    /// The graph.
    pub graph: ModelGraph,
    /// The token.
    pub token: NodeIxWire,
    /// The position of the row.
    pub position: NodeIxWire,
    /// The settings of the request, which no step of the head reads.
    pub settings: NodeIxWire,
    /// The row that the step continues from.
    pub row: NodeIxWire,
    /// The weight leaves, in the order of [`tensors`].
    pub weights: Vec<NodeIxWire>,
    /// What the step computes as [`Eagle1Keep`] does.
    pub kept: Eagle1Kept,
    /// The query, as the weight gives it.
    pub query: NodeIxWire,
    /// The query, turned.
    pub query_turned: NodeIxWire,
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
    /// The layer's row, which has no norm behind it: what the output matrix reads and what the next
    /// step continues from.
    pub made: NodeIxWire,
    /// The logits.
    pub logits: NodeIxWire,
    /// The draft token.
    pub draft_token: NodeIxWire,
}

/// The graph under construction, with the weight leaves by name.
struct Builder<'a> {
    c: &'a Eagle1Config,
    g: ModelGraph,
    named: BTreeMap<String, NodeIxWire>,
}

impl Builder<'_> {
    /// Appends a leaf for each of `tensors`.
    fn weights(&mut self, tensors: Vec<CheckpointTensor>) -> Result<Vec<NodeIxWire>, String> {
        let mut all = vec![];
        for (i, t) in (0..).zip(tensors) {
            let n = elements(&t.shape);
            let op = self.g.op_index(ops::WEIGHT, &[i, n], Kind::Weight)?;
            let leaf = self.g.node(op, &[], n)?;
            self.named.insert(t.name, leaf);
            all.push(leaf);
        }
        Ok(all)
    }

    fn weight(&self, name: &str) -> Result<NodeIxWire, String> {
        self.named
            .get(name)
            .copied()
            .ok_or_else(|| format!("no tensor {name}"))
    }

    fn input(&mut self, slot: u64, len: u64) -> Result<NodeIxWire, String> {
        let op = self.g.op_index(ops::INPUT, &[slot], Kind::ClientInput)?;
        self.g.node(op, &[], len)
    }

    /// A node that computes `id` with `words` from values of this step.
    fn now(
        &mut self,
        id: &str,
        words: &[u64],
        inputs: &[NodeIxWire],
        len: u64,
    ) -> Result<NodeIxWire, String> {
        let op = self.g.op_index(id, words, Kind::Continuous)?;
        self.g.node(
            op,
            &inputs.iter().map(|n| (*n, Reach::Now)).collect::<Vec<_>>(),
            len,
        )
    }

    /// `x`, of `inn` numbers, times the matrix `name`.
    fn matmul(
        &mut self,
        x: NodeIxWire,
        name: &str,
        out: u64,
        inn: u64,
    ) -> Result<NodeIxWire, String> {
        let w = self.weight(name)?;
        self.now(ops::MATMUL, &[1, out, inn, self.c.format], &[x, w], out)
    }

    fn add(&mut self, a: NodeIxWire, b: NodeIxWire) -> Result<NodeIxWire, String> {
        self.now(
            ops::ADD,
            &[self.c.hidden, 2, self.c.format],
            &[a, b],
            self.c.hidden,
        )
    }

    /// `x`, of `heads` heads, turned by `angles`.
    fn turned(
        &mut self,
        x: NodeIxWire,
        heads: u64,
        angles: [NodeIxWire; 2],
    ) -> Result<NodeIxWire, String> {
        let d = self.c.head_dim();
        self.now(
            ops::ROTATE,
            &[1, heads, d, self.c.format],
            &[x, angles[0], angles[1]],
            heads * d,
        )
    }

    /// The row that goes into the layer, its key and its value, and its query if the step `asks`.
    /// The products of that one row stand side by side, before anything is turned: the plan builder
    /// makes one product of them only so.
    fn kept(
        &mut self,
        inputs: [NodeIxWire; 3],
        asks: bool,
    ) -> Result<(Eagle1Kept, Option<NodeIxWire>), String> {
        let [token, position, row] = inputs;
        let c = self.c;
        let (h, d, kv) = (c.hidden, c.head_dim(), c.kv_heads * c.head_dim());
        // 591 and 627-628: `fc(cat((inputs_embeds, hidden_states)))`.
        let table = self.weight(TOKENS)?;
        let embed = self.now(ops::LOOKUP, &[1, c.vocab, h], &[token, table], h)?;
        let joined = self.now(CONCAT, &[1, h, h], &[embed, row], 2 * h)?;
        let product = self.matmul(joined, "drafter.fc.weight", h, 2 * h)?;
        let bias = self.weight("drafter.fc.bias")?;
        let into = self.add(product, bias)?;
        // 278-280, on the row as it is: the first layer has no norm (428-429).
        let query = if asks {
            Some(self.matmul(into, &attn("q_proj"), h, h)?)
        } else {
            None
        };
        let key = self.matmul(into, &attn("k_proj"), kv, h)?;
        let value = self.matmul(into, &attn("v_proj"), kv, h)?;
        // 98-107 and 110-143: the angles of the position, the cosines and the sines of a half
        // twice.
        let table = self.weight(ANGLES)?;
        let of_position = self.now(
            ops::LOOKUP,
            &[1, c.max_context_tokens, d],
            &[position, table],
            d,
        )?;
        let cos = self.now(ops::REPEAT_SLICE, &[d, 0, d / 2, 2], &[of_position], d)?;
        let sin = self.now(ops::REPEAT_SLICE, &[d, d / 2, d / 2, 2], &[of_position], d)?;
        let key_turned = self.turned(key, c.kv_heads, [cos, sin])?;
        Ok((
            Eagle1Kept {
                embed,
                joined,
                product,
                into,
                angles: [cos, sin],
                key,
                key_turned,
                value,
            },
            query,
        ))
    }
}

impl Eagle1Keep {
    /// The tensors that this part reads, in the order of its weight leaves: some of [`tensors`].
    pub fn tensors(c: &Eagle1Config) -> Vec<CheckpointTensor> {
        let read = [
            TOKENS,
            "drafter.fc.weight",
            "drafter.fc.bias",
            &attn("k_proj"),
            &attn("v_proj"),
            ANGLES,
        ];
        tensors(c)
            .into_iter()
            .filter(|t| read.contains(&&t.name[..]))
            .collect()
    }

    /// The graph of this part of the head `c`.
    pub fn new(c: &Eagle1Config) -> Result<Eagle1Keep, String> {
        let mut b = Builder {
            c,
            g: ModelGraph::default(),
            named: BTreeMap::new(),
        };
        let (token, position) = (b.input(slot::TOKEN, 1)?, b.input(slot::POSITION, 1)?);
        let row = b.input(ROW, c.hidden)?;
        let weights = b.weights(Eagle1Keep::tensors(c))?;
        let (kept, _) = b.kept([token, position, row], false)?;
        b.g.emitting = vec![kept.key_turned, kept.value];
        Ok(Eagle1Keep {
            graph: b.g,
            token,
            position,
            row,
            weights,
            kept,
        })
    }
}

impl Eagle1Step {
    /// The graph of one step of the head `config`: `Model.forward` (570-668), then the model's
    /// output matrix as `topK_genrate` calls it.
    pub fn new(config: Eagle1Config) -> Result<Eagle1Step, String> {
        let c = &config;
        let (h, d, f) = (c.hidden, c.head_dim(), c.format);
        let mut b = Builder {
            c,
            g: ModelGraph::default(),
            named: BTreeMap::new(),
        };
        let (token, position) = (b.input(slot::TOKEN, 1)?, b.input(slot::POSITION, 1)?);
        let (settings, row) = (b.input(slot::SETTINGS, SETTINGS_WORDS)?, b.input(ROW, h)?);
        let weights = b.weights(tensors(c))?;
        let (kept, query) = b.kept([token, position, row], true)?;
        let query = query.ok_or("a step that proposes has a query")?;

        // 246-338.
        let query_turned = b.turned(query, c.heads, kept.angles)?;
        // The words 2 and `window` say what the reach of the keys and values says.
        let words = [1, c.heads, c.kv_heads, d, 2, c.window, 0, f];
        let attend = b.g.op_index(ops::ATTENTION, &words, Kind::Continuous)?;
        let last = Reach::Last(c.window);
        let read = [
            (query_turned, Reach::Now),
            (kept.key_turned, last),
            (kept.value, last),
        ];
        let attention = b.g.node(attend, &read, h)?;
        let o = b.matmul(attention, &attn("o_proj"), h, h)?;
        let sum_attn = b.add(kept.into, o)?;

        // 442-446, with `LlamaMLP` (352-372).
        let norm = b.weight("drafter.layers.0.post_attention_layernorm.weight")?;
        let norm_ffn = b.now(
            ops::RMS_NORM,
            &[1, h, c.eps.0, c.eps.1, f],
            &[sum_attn, norm],
            h,
        )?;
        let mlp = |part: &str| format!("drafter.layers.0.mlp.{part}.weight");
        let gate = b.matmul(norm_ffn, &mlp("gate_proj"), c.ffn_dim, h)?;
        let up = b.matmul(norm_ffn, &mlp("up_proj"), c.ffn_dim, h)?;
        let act = b.now(ops::GATED_SILU, &[c.ffn_dim, f], &[gate, up], c.ffn_dim)?;
        let down = b.matmul(act, &mlp("down_proj"), h, c.ffn_dim)?;
        let made = b.add(sum_attn, down)?;

        // 697-707. The largest logit, whatever the request's settings are.
        let logits = b.matmul(made, HEAD, c.vocab, h)?;
        let pick =
            b.g.op_index(ops::FIRST_LARGEST, &[c.vocab], Kind::Discrete)?;
        let draft_token = b.g.node(pick, &[(logits, Reach::Now)], 1)?;
        b.g.emitting = vec![logits, draft_token];
        let graph = b.g;
        Ok(Eagle1Step {
            config,
            graph,
            token,
            position,
            settings,
            row,
            weights,
            kept,
            query,
            query_turned,
            attention,
            o,
            sum_attn,
            norm_ffn,
            gate_up: [gate, up],
            act,
            down,
            made,
            logits,
            draft_token,
        })
    }

    /// The step's nodes in the form that all one-token models share.
    pub fn step(&self) -> TokenStep {
        TokenStep {
            token: self.token,
            position: self.position,
            settings: self.settings,
            logits: self.logits,
            sample: self.draft_token,
            vocab: self.config.vocab,
        }
    }
}

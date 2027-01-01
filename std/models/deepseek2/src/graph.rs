//! The reference graph of one token step of DeepSeek-V2-Lite, node by node after
//! `modeling_deepseek.py` of the checkpoint (revision 604d5664; the numbers in the comments below
//! are its lines). [`DeepSeek`] is its [`ModelSpec`]. The graph is the model's specification: a
//! plan builder takes it and its rows as given and only appends rows.
//!
//! Some values of the graph are laid out differently from the authors':
//! - **The rotated parts.** The authors' `apply_rotary_pos_emb` (363-370) rotates the neighbours
//!   `2 i` and `2 i + 1` and returns the first elements of all pairs, then the second ones.
//!   `coral/rotate-pairs` leaves each element in its place. The query and the key are both rotated
//!   in this way, and only their product reads them, so every score is the same.
//! - **The cache.** The authors keep every head's key and value. The graph keeps the normalized
//!   latent and the rotated key part, from which `coral/mla-attend-latent` makes them; nothing else
//!   reads them.
//! - **The experts** (591-664). The authors sort the tokens by expert, run each expert on its
//!   tokens, and put the results back in order. The graph describes one token: the results of its
//!   chosen experts, times their weights, added.
//! - **The experts' matrices.** The authors have a tensor for each. Here a layer has two weights,
//!   each a list of tensors: expert 0's gate, its up, expert 1's gate, and so on; and the downs,
//!   expert after expert ([`tensors`]). The graph cuts the first list into the gates and the ups,
//!   one block of numbers for each expert, and multiplies by each: the two products are the
//!   authors' (389), number for number.
//!
//! **The order of a layer's nodes.** A plan's kernel covers nodes that are next to each other, and
//! a plan makes each node once. So every layer has its own cosines and sines, as each layer of the
//! authors calls its own `rotary_emb` (854), and the query and the key are rotated one after the
//! other. The latent is cut off and normalized before that. The authors do these in another order,
//! on the same values.
//!
//! A target may take the cosines and sines from a table instead ([`Angles::Table`]): then the step
//! looks them up once, in front of its layers, and all layers read them. The numbers are the
//! authors', the angles of the exact frequencies in 32 bits.
//!
//! What the authors compute in 32 bits is stored in 32 bits here: the experts' scores and weights
//! (424-428, 657-661). So are the cosines and sines, which the authors compute in 32 bits (314-327)
//! and then round to the model's format: a kernel that rotates by them does not store them.
use crate::config::{Angles, DeepSeekConfig};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::experts::RoutedExperts;
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{elements, ops, slot, TokenStep, ROPE_TABLE, SETTINGS_WORDS};
use std::collections::BTreeMap;

/// The op ids of this model that a dense decoder does not have.
pub mod own {
    pub use coral_plan_schema::experts::{
        EXPERT_CHOICE, EXPERT_PRODUCT, EXPERT_SUM, EXPERT_WEIGHTS, GATED_SILU, SLICE,
    };
    /// The inputs' rows joined side by side: words `[rows, columns of the first, columns of the
    /// second, ..]`.
    pub const CONCAT: &str = "coral/concat";
    /// Each head rotated by pairs of neighbours: words `[places, heads, dim, format]`.
    pub const ROTATE_PAIRS: &str = "coral/rotate-pairs";
    /// Cosines of the positions times the frequencies: words `[places, half, format]`.
    pub const TURN_COS: &str = "coral/turn-cos";
    /// Sines of the positions times the frequencies, with the same words.
    pub const TURN_SIN: &str = "coral/turn-sin";
    /// Attention whose keys and values are made from the latent: words `[places, heads, nope, rope,
    /// latent, value, gain, over, format]`.
    pub const ATTEND_LATENT: &str = "coral/mla-attend-latent";
}

/// The tensor that holds the rotary frequencies, in the target's own pinned file: the authors'
/// buffer `inv_freq` (310).
pub const FREQUENCIES: &str = "rope.inv_freq";

/// The format word of 32-bit floats.
const F32: u64 = 1;

/// The `score` word of the two expert ops for scores by softmax.
const SOFTMAX: u64 = 0;

/// A gated feed-forward block, `down(silu(gate(x)) * up(x))`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Gated {
    /// The gate.
    pub gate: NodeIxWire,
    /// The up projection.
    pub up: NodeIxWire,
    /// `silu(gate) * up`.
    pub act: NodeIxWire,
    /// The down projection.
    pub down: NodeIxWire,
}

/// The feed-forward part of a layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FeedForward {
    /// One block, in the first layers.
    Dense(Gated),
    /// Experts, in the layers after the dense ones.
    Experts(Experts),
}

/// The nodes of a layer's experts. The gated block of the chosen experts has one row for each of
/// them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Experts {
    /// One logit for each expert, before the softmax.
    pub router: NodeIxWire,
    /// The numbers of the chosen experts.
    pub taken: NodeIxWire,
    /// Their weights.
    pub weights: NodeIxWire,
    /// The gates of all experts, then the ups of all, each cut out of the one weight that holds
    /// both.
    pub gate_and_up_weights: [NodeIxWire; 2],
    /// The chosen experts' blocks.
    pub routed: Gated,
    /// Their results times the weights, added.
    pub sum: NodeIxWire,
    /// The shared experts, one block that every token takes.
    pub shared: Gated,
    /// The sum of the chosen and the shared experts' results.
    pub out: NodeIxWire,
}

/// The nodes of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DeepSeekLayer {
    /// The attention input norm.
    pub norm_in: NodeIxWire,
    /// The query, both parts of every head.
    pub query: NodeIxWire,
    /// The latent, then the key's part with position, as the weight gives them.
    pub latent_and_key: NodeIxWire,
    /// The latent, normalized. Kept: later steps read it.
    pub latent: NodeIxWire,
    /// The cosines and the sines of the position. All layers have the same two nodes if they come
    /// from a table.
    pub angles: [NodeIxWire; 2],
    /// Every head's part with position, rotated.
    pub query_rope: NodeIxWire,
    /// The query with that part in its place.
    pub query_turned: NodeIxWire,
    /// The key's part with position, rotated: all heads share it. Kept.
    pub key_rope: NodeIxWire,
    /// The two parts of the query after rotation, without position and with it.
    pub query_parts: [NodeIxWire; 2],
    /// The attention output.
    pub attention: NodeIxWire,
    /// The output projection.
    pub o: NodeIxWire,
    /// The residual after attention.
    pub sum_attn: NodeIxWire,
    /// The feed-forward input norm.
    pub norm_ffn: NodeIxWire,
    /// The feed-forward part.
    pub feed_forward: FeedForward,
    /// The residual after it.
    pub sum_ffn: NodeIxWire,
}

/// The graph of one token step and the nodes a builder names.
#[derive(Clone, Debug)]
pub struct DeepSeekModel {
    /// The configuration.
    pub config: DeepSeekConfig,
    /// The graph.
    pub graph: ModelGraph,
    /// The client's leaves, the logits and the next token.
    pub step: TokenStep,
    /// The weight leaves, in [`tensors`] order.
    pub weights: Vec<NodeIxWire>,
    /// The embedded token.
    pub embed: NodeIxWire,
    /// Each layer's nodes.
    pub layers: Vec<DeepSeekLayer>,
    /// The final norm.
    pub norm_out: NodeIxWire,
}

/// **What one weight leaf holds**: tensors of one shape, one after another.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LeafTensors {
    /// Their names in the checkpoint, in the leaf's order.
    pub names: Vec<String>,
    /// The shape of each as the checkpoint stores it: rows, then columns.
    pub shape: Vec<u64>,
}

impl LeafTensors {
    /// The number of elements of the leaf.
    pub fn numbers(&self) -> u64 {
        self.names.len() as u64 * elements(&self.shape)
    }
}

/// The sizes of a layer's experts.
fn expert_sizes(c: &DeepSeekConfig) -> RoutedExperts {
    RoutedExperts {
        count: c.experts,
        experts_per_token: c.experts_per_token,
        hidden: c.hidden,
        expert_width: c.expert_ffn,
        format_word: c.format,
    }
}

/// The two weights of a layer's experts: the gate and the up of each, and the down of each. **The
/// order is the authors'**: expert `e` is entry `e` of their list `self.experts` (553-560), and
/// column `e` of the router's scores belongs to it (638).
fn experts_tensors(layer: &str, c: &DeepSeekConfig) -> [LeafTensors; 2] {
    let of = |parts: &'static [&'static str]| {
        let named = move |e: u64| {
            parts
                .iter()
                .map(move |part| format!("{layer}.mlp.experts.{e}.{part}.weight"))
        };
        (0..c.experts).flat_map(named).collect()
    };
    [
        LeafTensors {
            names: of(&["gate_proj", "up_proj"]),
            shape: vec![c.expert_ffn, c.hidden],
        },
        LeafTensors {
            names: of(&["down_proj"]),
            shape: vec![c.hidden, c.expert_ffn],
        },
    ]
}

/// The tensors of every weight leaf, in the leaves' order. The model fixes the names, their order
/// and the shapes, never a plan builder: tensors of one size can only be told apart by name.
pub fn tensors(c: &DeepSeekConfig) -> Vec<LeafTensors> {
    let h = c.hidden;
    let t = |name: String, shape: Vec<u64>| LeafTensors {
        names: vec![name],
        shape,
    };
    let gated = |block: String, inner: u64| {
        [
            t(format!("{block}.gate_proj.weight"), vec![inner, h]),
            t(format!("{block}.up_proj.weight"), vec![inner, h]),
            t(format!("{block}.down_proj.weight"), vec![h, inner]),
        ]
    };
    let mut w = vec![t("model.embed_tokens.weight".into(), vec![c.vocab, h])];
    for l in 0..c.layers {
        let p = format!("model.layers.{l}");
        w.extend([
            t(format!("{p}.input_layernorm.weight"), vec![h]),
            t(
                format!("{p}.self_attn.q_proj.weight"),
                vec![c.heads * (c.nope_dim + c.rope_dim), h],
            ),
            t(
                format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                vec![c.latent_dim + c.rope_dim, h],
            ),
            t(
                format!("{p}.self_attn.kv_a_layernorm.weight"),
                vec![c.latent_dim],
            ),
            t(
                format!("{p}.self_attn.kv_b_proj.weight"),
                vec![c.heads * (c.nope_dim + c.value_dim), c.latent_dim],
            ),
            t(
                format!("{p}.self_attn.o_proj.weight"),
                vec![h, c.heads * c.value_dim],
            ),
            t(format!("{p}.post_attention_layernorm.weight"), vec![h]),
        ]);
        if l < c.dense_layers {
            w.extend(gated(format!("{p}.mlp"), c.ffn_dim));
        } else {
            w.push(t(format!("{p}.mlp.gate.weight"), vec![c.experts, h]));
            w.extend(experts_tensors(&p, c));
            w.extend(gated(
                format!("{p}.mlp.shared_experts"),
                c.shared_experts * c.expert_ffn,
            ));
        }
    }
    w.push(t("model.norm.weight".into(), vec![h]));
    w.push(t("lm_head.weight".into(), vec![c.vocab, h]));
    w.push(match c.angles {
        Angles::Computed => t(FREQUENCIES.into(), vec![c.rope_dim / 2]),
        Angles::Table { positions } => t(ROPE_TABLE.into(), vec![positions, c.rope_dim]),
    });
    w
}

/// The graph under construction, with the weight leaves by the names of their tensors.
struct Builder<'a> {
    c: &'a DeepSeekConfig,
    g: ModelGraph,
    named: BTreeMap<String, NodeIxWire>,
}

fn now(n: NodeIxWire) -> (NodeIxWire, Reach) {
    (n, Reach::Now)
}

impl Builder<'_> {
    /// The leaf that has the checkpoint tensor `name`.
    fn weight(&self, name: &str) -> Result<NodeIxWire, String> {
        self.named
            .get(name)
            .copied()
            .ok_or_else(|| format!("no tensor {name}"))
    }

    /// A node that computes `id` with `words` from values of this step.
    fn node(
        &mut self,
        id: &str,
        words: &[u64],
        inputs: &[NodeIxWire],
        len: u64,
    ) -> Result<NodeIxWire, String> {
        let op_ix = self.g.op_index(id, words, Kind::Continuous)?;
        let inputs: Vec<_> = inputs.iter().copied().map(now).collect();
        self.g.node(op_ix, &inputs, len)
    }

    /// `x`, of `inn` numbers, times the weight `name`, stored in `format`.
    fn matmul(
        &mut self,
        name: &str,
        x: NodeIxWire,
        inn: u64,
        out: u64,
        format: u64,
    ) -> Result<NodeIxWire, String> {
        let w = self.weight(name)?;
        self.node(ops::MATMUL, &[1, out, inn, format], &[x, w], out)
    }

    /// The norm of `x` with the weight `name`.
    fn norm(
        &mut self,
        name: &str,
        x: NodeIxWire,
        width: u64,
        eps: (u64, u64),
    ) -> Result<NodeIxWire, String> {
        let w = self.weight(name)?;
        self.node(
            ops::RMS_NORM,
            &[1, width, eps.0, eps.1, self.c.format],
            &[x, w],
            width,
        )
    }

    /// Columns `first .. first + count` of each of the `rows` rows of `x`.
    fn slice(
        &mut self,
        x: NodeIxWire,
        rows: u64,
        columns: u64,
        first: u64,
        count: u64,
    ) -> Result<NodeIxWire, String> {
        self.node(
            own::SLICE,
            &[rows, columns, first, count],
            &[x],
            rows * count,
        )
    }

    fn add(&mut self, a: NodeIxWire, b: NodeIxWire) -> Result<NodeIxWire, String> {
        let (h, f) = (self.c.hidden, self.c.format);
        self.node(ops::ADD, &[h, 2, f], &[a, b], h)
    }

    /// `DeepseekV2MLP` (374-390).
    fn gated(&mut self, block: &str, x: NodeIxWire, inner: u64) -> Result<Gated, String> {
        let (h, f) = (self.c.hidden, self.c.format);
        let gate = self.matmul(&format!("{block}.gate_proj.weight"), x, h, inner, f)?;
        let up = self.matmul(&format!("{block}.up_proj.weight"), x, h, inner, f)?;
        let act = self.node(own::GATED_SILU, &[inner, f], &[gate, up], inner)?;
        let down = self.matmul(&format!("{block}.down_proj.weight"), act, inner, h, f)?;
        Ok(Gated {
            gate,
            up,
            act,
            down,
        })
    }

    /// `DeepseekV2MoE` (568-588) with its gate (420-467).
    fn experts(&mut self, layer: &str, x: NodeIxWire) -> Result<Experts, String> {
        let c = self.c;
        let (experts, chosen, h, inner, f) = (
            c.experts,
            c.experts_per_token,
            c.hidden,
            c.expert_ffn,
            c.format,
        );
        let router = self.matmul(&format!("{layer}.mlp.gate.weight"), x, h, experts, F32)?;
        let choice = self.g.op_index(
            own::EXPERT_CHOICE,
            &[experts, chosen, SOFTMAX, 1, 1],
            Kind::Discrete,
        )?;
        let taken = self.g.node(choice, &[now(router)], chosen)?;
        let (factor, over) = c.expert_factor;
        let words = [experts, chosen, SOFTMAX, 0, factor, over, F32];
        let weights = self.node(own::EXPERT_WEIGHTS, &words, &[router, taken], chosen)?;
        // The leaf that begins with expert 0's gate holds all gates and ups, and the one that
        // begins with its down holds all downs.
        let [both, downs] = ["gate_proj", "down_proj"]
            .map(|part| self.weight(&format!("{layer}.mlp.experts.0.{part}.weight")));
        let sizes = expert_sizes(c);
        let first = sizes.gated(&mut self.g, x, taken, both?)?;
        let down = sizes.down(&mut self.g, first.act, taken, downs?)?;
        let routed = Gated {
            gate: first.gate,
            up: first.up,
            act: first.act,
            down,
        };
        let sum = self.node(own::EXPERT_SUM, &[chosen, h, f], &[weights, down], h)?;
        let shared = self.gated(
            &format!("{layer}.mlp.shared_experts"),
            x,
            c.shared_experts * inner,
        )?;
        let out = self.add(sum, shared.down)?;
        Ok(Experts {
            router,
            taken,
            weights,
            gate_and_up_weights: first.weights,
            routed,
            sum,
            shared,
            out,
        })
    }

    /// The cosines and sines of `position`, each half a head's part with position wide, as a layer
    /// computes them.
    fn computed_angles(&mut self, position: NodeIxWire) -> Result<[NodeIxWire; 2], String> {
        let (frequencies, half) = (self.weight(FREQUENCIES)?, self.c.rope_dim / 2);
        let mut of = |id| self.node(id, &[1, half, F32], &[position, frequencies], half);
        Ok([of(own::TURN_COS)?, of(own::TURN_SIN)?])
    }

    /// The same two rows out of the table: its row at `position`, then each half of it.
    fn angles_of_table(
        &mut self,
        position: NodeIxWire,
        positions: u64,
    ) -> Result<[NodeIxWire; 2], String> {
        let (table, rope) = (self.weight(ROPE_TABLE)?, self.c.rope_dim);
        let half = rope / 2;
        let row = self.node(ops::LOOKUP, &[1, positions, rope], &[position, table], rope)?;
        let mut of = |from| self.node(ops::REPEAT_SLICE, &[rope, from, half, 1], &[row], half);
        Ok([of(0)?, of(half)?])
    }

    /// `DeepseekV2DecoderLayer` (1223-1273) with `DeepseekV2Attention` (806-912).
    fn layer(
        &mut self,
        l: u64,
        h: NodeIxWire,
        position: NodeIxWire,
        looked_up: Option<[NodeIxWire; 2]>,
    ) -> Result<DeepSeekLayer, String> {
        let c = self.c;
        let (heads, nope, rope, latent, value, f) = (
            c.heads,
            c.nope_dim,
            c.rope_dim,
            c.latent_dim,
            c.value_dim,
            c.format,
        );
        let layer = format!("model.layers.{l}");
        let attn = format!("{layer}.self_attn");
        let norm_in = self.norm(
            &format!("{layer}.input_layernorm.weight"),
            h,
            c.hidden,
            c.eps,
        )?;

        // The query (822), the latent and the key's part with position (831), and the latent
        // normalized (836).
        let head = nope + rope;
        let query = self.matmul(
            &format!("{attn}.q_proj.weight"),
            norm_in,
            c.hidden,
            heads * head,
            f,
        )?;
        let name = format!("{attn}.kv_a_proj_with_mqa.weight");
        let latent_and_key = self.matmul(&name, norm_in, c.hidden, latent + rope, f)?;
        let part = self.slice(latent_and_key, 1, latent + rope, 0, latent)?;
        let kept = self.norm(
            &format!("{attn}.kv_a_layernorm.weight"),
            part,
            latent,
            DeepSeekConfig::LATENT_EPS,
        )?;

        // The angles (854). The query is split in each head (826-829), its second part is rotated
        // (856), and both parts are joined in one row again (858-860).
        let [cos, sin] = match looked_up {
            Some(angles) => angles,
            None => self.computed_angles(position)?,
        };
        let first = self.slice(query, heads, head, 0, nope)?;
        let part = self.slice(query, heads, head, nope, rope)?;
        let query_rope = self.node(
            own::ROTATE_PAIRS,
            &[1, heads, rope, f],
            &[part, cos, sin],
            heads * rope,
        )?;
        let query_turned = self.node(
            own::CONCAT,
            &[heads, nope, rope],
            &[first, query_rope],
            heads * head,
        )?;

        // The key's part with position, rotated (832-835, 856).
        let part = self.slice(latent_and_key, 1, latent + rope, latent, rope)?;
        let key_rope = self.node(own::ROTATE_PAIRS, &[1, 1, rope, f], &[part, cos, sin], rope)?;

        // The rotated query in its two parts, as attention takes it.
        let query_parts = [
            self.slice(query_turned, heads, head, 0, nope)?,
            self.slice(query_turned, heads, head, nope, rope)?,
        ];

        // Keys and values made from the latent (838-846), the scores with their gain (871-873), the
        // softmax and the sum (889-895).
        let (gain, over) = c.yarn.score_scale;
        let words = [1, heads, nope, rope, latent, value, gain, over, f];
        let attend = self
            .g
            .op_index(own::ATTEND_LATENT, &words, Kind::Continuous)?;
        let key_value = self.weight(&format!("{attn}.kv_b_proj.weight"))?;
        let inputs = [
            now(query_parts[0]),
            now(query_parts[1]),
            now(key_value),
            (kept, Reach::Prefix),
            (key_rope, Reach::Prefix),
        ];
        let attention = self.g.node(attend, &inputs, heads * value)?;
        let o = self.matmul(
            &format!("{attn}.o_proj.weight"),
            attention,
            heads * value,
            c.hidden,
            f,
        )?;
        let sum_attn = self.add(h, o)?;

        let norm_ffn = self.norm(
            &format!("{layer}.post_attention_layernorm.weight"),
            sum_attn,
            c.hidden,
            c.eps,
        )?;
        let (feed_forward, out) = if l < c.dense_layers {
            let block = self.gated(&format!("{layer}.mlp"), norm_ffn, c.ffn_dim)?;
            (FeedForward::Dense(block), block.down)
        } else {
            let block = self.experts(&layer, norm_ffn)?;
            (FeedForward::Experts(block), block.out)
        };
        let sum_ffn = self.add(sum_attn, out)?;
        Ok(DeepSeekLayer {
            norm_in,
            query,
            latent_and_key,
            latent: kept,
            angles: [cos, sin],
            query_rope,
            query_turned,
            key_rope,
            query_parts,
            attention,
            o,
            sum_attn,
            norm_ffn,
            feed_forward,
            sum_ffn,
        })
    }
}

/// How the shared experts' block is cut into two halves of a routed expert's width
/// ([`DeepSeekModel::shared_experts`]): its products by the plan builder's own rule, the activation
/// between them as its inputs are cut.
pub const SHARED_HALVES: [DeviceOpSplit; 1] =
    [DeviceOpSplit::dense(own::GATED_SILU, &[0, 1], &[0])];

impl DeepSeekModel {
    /// The nodes of every layer's shared experts, of the model that `source` describes.
    /// DeepSeek-V2-Lite has two of them, which are one block here, as in the published code, twice
    /// as wide as a routed expert.
    pub fn shared_experts(mut source: ConfigReader) -> Result<Vec<NodeIxWire>, String> {
        let config =
            DeepSeekConfig::read(&mut source).map_err(|e| format!("config.json: {e:?}"))?;
        let of = |l: &DeepSeekLayer| match l.feed_forward {
            FeedForward::Experts(Experts {
                shared:
                    Gated {
                        gate,
                        up,
                        act,
                        down,
                    },
                ..
            }) => vec![gate, up, act, down],
            FeedForward::Dense(_) => vec![],
        };
        Ok(DeepSeekModel::new(config)?
            .layers
            .iter()
            .flat_map(of)
            .collect())
    }

    /// The graph of one token step of `config`.
    pub fn new(config: DeepSeekConfig) -> Result<DeepSeekModel, String> {
        let c = &config;
        let mut b = Builder {
            c,
            g: ModelGraph::default(),
            named: BTreeMap::new(),
        };
        let mut input = |s: u64, len: u64| -> Result<NodeIxWire, String> {
            let r = b.g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
            b.g.node(r, &[], len)
        };
        let token = input(slot::TOKEN, 1)?;
        let position = input(slot::POSITION, 1)?;
        let settings = input(slot::SETTINGS, SETTINGS_WORDS)?;
        let mut weights = vec![];
        for (i, t) in tensors(c).into_iter().enumerate() {
            let n = t.numbers();
            let r = b.g.op_index(ops::WEIGHT, &[i as u64, n], Kind::Weight)?;
            let leaf = b.g.node(r, &[], n)?;
            weights.push(leaf);
            b.named.extend(t.names.into_iter().map(|name| (name, leaf)));
        }

        let table = b.weight("model.embed_tokens.weight")?;
        let embed = b.node(
            ops::LOOKUP,
            &[1, c.vocab, c.hidden],
            &[token, table],
            c.hidden,
        )?;

        let looked_up = match c.angles {
            Angles::Computed => None,
            Angles::Table { positions } => Some(b.angles_of_table(position, positions)?),
        };
        let mut h = embed;
        let mut layers = vec![];
        for l in 0..c.layers {
            let nodes = b.layer(l, h, position, looked_up)?;
            h = nodes.sum_ffn;
            layers.push(nodes);
        }
        let norm_out = b.norm("model.norm.weight", h, c.hidden, c.eps)?;
        let logits = b.matmul("lm_head.weight", norm_out, c.hidden, c.vocab, c.format)?;
        let sample_r = b.g.op_index(ops::SAMPLE, &[c.vocab], Kind::Discrete)?;
        let sample =
            b.g.node(sample_r, &[now(logits), now(settings), now(position)], 1)?;
        b.g.emitting = vec![logits, sample];
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab: c.vocab,
        };
        let graph = b.g;
        Ok(DeepSeekModel {
            config,
            graph,
            step,
            weights,
            embed,
            layers,
            norm_out,
        })
    }

    /// The reference model of this graph: its rows, its rule, its tensors and its number formats.
    pub fn reference(&self) -> Result<ReferenceModelWire, String> {
        Ok(ReferenceModelWire {
            data: ModelWire {
                graph: self
                    .step
                    .graph_data(&self.graph)
                    .map_err(|e| format!("{e:?}"))?,
                ops: self.graph.registered_specs(),
                decode: vec![RegisteredSpecWire {
                    id: ops::SAMPLE_ONE.to_string(),
                    attributes: self.step.rule_words(),
                }],
                weights: self.weight_sources(),
                leaves: self.step.leaf_codecs(),
            },
            // What a plan may store values in: the two float formats, and the integers of ids,
            // positions and settings.
            codecs: [
                "coral/bf16",
                "coral/f32",
                "coral/i32",
                "coral/i64",
                "coral/u32",
            ]
            .map(codec_spec)
            .into(),
        })
    }

    /// The tensors of each weight leaf: their names, the shape of each as stored, its dtype as the
    /// file writes it, and its number format. The model fixes these; a plan builder never names a
    /// tensor. The frequencies, or the table of angles, are 32-bit floats whatever the checkpoint's
    /// format is.
    pub fn weight_sources(&self) -> Vec<WeightSourceWire> {
        let row = |(t, node): (LeafTensors, &NodeIxWire)| {
            let wide =
                self.config.format == F32 || t.names == [FREQUENCIES] || t.names == [ROPE_TABLE];
            let (dtype, codec) = if wide {
                ("F32", "coral/f32")
            } else {
                ("BF16", "coral/bf16")
            };
            WeightSourceWire {
                node: *node,
                tensors: CheckpointTensorWire::alike(t.names, &t.shape),
                dtype: dtype.into(),
                codec: codec_spec(codec),
                scales: None,
            }
        };
        tensors(&self.config)
            .into_iter()
            .zip(&self.weights)
            .map(row)
            .collect()
    }
}

fn codec_spec(id: &str) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.to_string(),
        attributes: vec![],
    }
}

/// The model family DeepSeek-V2, in the form of DeepSeek-V2-Lite.
pub struct DeepSeek;

/// **The same family with its cosines and sines from a table** of so many positions
/// ([`Angles::Table`]).
// verus-lint: allow(newtypes-at-home): a model family with its one setting, no number of another kind
pub struct DeepSeekByTable {
    /// How many positions the table has.
    pub positions: u64,
}

impl ModelSpec for DeepSeekByTable {
    fn name(&self) -> &'static str {
        DeepSeek.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        DeepSeek.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        reference_model(DeepSeekConfig::read(config)?.by_table(self.positions)?)
    }
}

fn reference_model(config: DeepSeekConfig) -> Result<ReferenceModelWire, ModelError> {
    DeepSeekModel::new(config)
        .and_then(|m| m.reference())
        .map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
}

impl ModelSpec for DeepSeek {
    fn name(&self) -> &'static str {
        "DeepSeek-V2"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["deepseek_v2"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        reference_model(DeepSeekConfig::read(config)?)
    }
}

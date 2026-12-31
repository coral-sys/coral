//! The graph of one token step. A comment beside a group of nodes gives the lines of the authors'
//! code that it stands for (transformers, `models/qwen3_5_moe/modeling_qwen3_5_moe.py` at
//! f49b28ca).
//!
//! Three kinds of value outlive their step: a recurrent layer's last inputs of the convolution and
//! its memory, each made from the value of the step before ([`Reach::Before`]), and an attention
//! layer's keys and values of every step ([`Reach::Prefix`]). A request's first step has no step
//! before it, and the ops read that as zeros.
//!
//! **An FP8 checkpoint** has one node more before each product that the published code turns into
//! an FP8 one: the input, rounded to 8 bits in groups of a block's width (transformers f49b28ca,
//! `integrations/finegrained_fp8.py`, `fp8_linear`, and the same in its forwards of the experts).
//! The published code rounds in every product by itself. Products that read one value round it
//! alike, so here they share the node, as the routed experts and the shared one do for the row that
//! both read. **At one place the graph follows vLLM and not the published code**: the numbers
//! between the two products of an expert have a least magnitude of `1/512` for each group
//! (`BETWEEN_PRODUCTS`), where the published code has `10^-10` as for a row.
//!
//! **Several tensors in one weight.** An FP8 weight is codes followed by their scales, and some FP8
//! kernels take several of the checkpoint's matrices through one pointer: queries, keys and values
//! with the gate of a recurrent layer; queries, keys and values of an attention layer; and all
//! experts with the shared one as the last. Those are one weight each (`stacked`), and every
//! product reads its own matrix cut out of it, element for element.
//!
//! A kernel covers nodes that stand side by side, so those that one kernel computes do: the
//! products of one row, a state and what is read from it, the angles with the queries and keys they
//! turn, a sum and the norm after it.
use crate::config::{Fp8Config, Qwen36Config, LayerKind};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::experts::{GatedNodes, RoutedExperts};
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{WeightScalesWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{
    elements, ops, slot, CheckpointTensor, TokenStep, ROPE_TABLE, SETTINGS_WORDS,
};

pub mod drafter;

/// The op ids of this model that a dense decoder does not use.
pub mod own_ops {
    pub use coral_plan_schema::experts::{
        EXPERT_CHOICE, EXPERT_PRODUCT, EXPERT_SUM, EXPERT_WEIGHTS, GATED_SILU, SLICE,
    };
    /// The norm whose weight is stored as its distance from 1.
    pub const RMS_NORM_PLUS_ONE: &str = "coral/rms-norm-plus-one";
    /// `sigmoid(gate) * up`, one gate for `each` numbers.
    pub const GATED_SIGMOID: &str = "coral/gated-sigmoid";
    /// Rows joined, piece after piece.
    pub const CONCAT: &str = "coral/concat";
    /// One step of the convolution over the kept inputs and the new one, then SiLU.
    pub const CONV_STEP: &str = "coral/conv-step";
    /// The kept inputs with the new one in place of the oldest.
    pub const CONV_SHIFT: &str = "coral/conv-shift";
    /// The memory after this step.
    pub const GATED_DELTA: &str = "coral/gated-delta";
    /// What the queries read from the memory.
    pub const GATED_DELTA_READ: &str = "coral/gated-delta-read";
    pub use coral_plan_schema::token_step::ops::FIRST_LARGEST;
    /// Rows rounded to FP8, a scale for each group of numbers.
    pub const QUANT_FP8: &str = "coral/quant-fp8-e4m3";
}

/// The format word of f32.
const F32: u64 = 1;

/// The operator's `scale_form` for a row that a product reads: a group's largest number over 448,
/// its least magnitude `10^-10` (`fp8_linear` of the published code, and what vLLM's rounding of a
/// row is given).
const OF_A_ROW: u64 = 0;
/// The `scale_form` for the numbers between the two products of an expert: the same with a least
/// magnitude of `1/512`, as in the kernel of vLLM that multiplies and rounds them
/// (`fused_silu_mul_block_quant.cu`, `max(largest / 448, 1 / (448 * 512))`).
const BETWEEN_PRODUCTS: u64 = 2;

/// What a layer does before its experts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MixerNodes {
    /// A recurrent layer.
    Recurrent(RecurrentNodes),
    /// An attention layer.
    Attention(AttentionNodes),
}

/// The nodes of a recurrent layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RecurrentNodes {
    /// The queries, keys and values before the convolution, in one row.
    pub qkv: NodeIxWire,
    /// The gate of the output.
    pub z: NodeIxWire,
    /// What the write gate and the decay are made from.
    pub write_gate_and_decay: [NodeIxWire; 2],
    /// The convolution's last inputs, kept for the next step: a row of all channels an input, the
    /// oldest first.
    pub kept_inputs: NodeIxWire,
    /// The convolution's result.
    pub conv: NodeIxWire,
    /// The memory, kept for the next step: a matrix a value head, a row a value.
    pub memory: NodeIxWire,
    /// What the queries read from it.
    pub read: NodeIxWire,
    /// Each head's row normalized.
    pub normed: NodeIxWire,
    /// `silu(z)` times that.
    pub gated: NodeIxWire,
    /// The output projection.
    pub out: NodeIxWire,
}

/// The nodes of an attention layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AttentionNodes {
    /// Each head's query, then its gate.
    pub q_gate: NodeIxWire,
    /// The queries and the gate, apart.
    pub q_and_gate: [NodeIxWire; 2],
    /// Keys and values.
    pub kv: [NodeIxWire; 2],
    /// q and k, each head normalized by itself.
    pub normed: [NodeIxWire; 2],
    /// The position's row of the table of angles, and the cosines and sines from it. Every layer
    /// has its own: a kernel that rotates the keys looks its angles up itself, and a plan makes
    /// each node once.
    pub angles: [NodeIxWire; 3],
    /// q and k with the first part of each head rotated. The keys and the values outlive the step.
    pub rotated: [NodeIxWire; 2],
    /// The attention output.
    pub attention: NodeIxWire,
    /// `sigmoid(gate)` times that.
    pub gated: NodeIxWire,
    /// The output projection.
    pub out: NodeIxWire,
}

/// The nodes of a layer's experts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertNodes {
    /// A score for every expert.
    pub scores: NodeIxWire,
    /// The chosen experts.
    pub ids: NodeIxWire,
    /// Their weights.
    pub weights: NodeIxWire,
    /// Each chosen expert's gate and up, each times its own half of their one weight, and
    /// `silu(gate) * up`.
    pub gated: GatedNodes,
    /// Each chosen expert's result.
    pub down: NodeIxWire,
    /// Their weighted sum.
    pub sum: NodeIxWire,
    /// The shared expert's gate and up.
    pub shared_gate_up: [NodeIxWire; 2],
    /// The shared expert's result.
    pub shared_down: NodeIxWire,
    /// The number whose sigmoid the shared expert's result is multiplied by.
    pub shared_gate: NodeIxWire,
    /// That product.
    pub shared: NodeIxWire,
    /// Chosen and shared experts together.
    pub out: NodeIxWire,
}

/// The nodes of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Qwen36Layer {
    /// The input norm.
    pub norm_in: NodeIxWire,
    /// The recurrent or the attention half.
    pub mixer: MixerNodes,
    /// The residual after it.
    pub sum_mixer: NodeIxWire,
    /// The experts' input norm.
    pub norm_experts: NodeIxWire,
    /// The experts.
    pub experts: ExpertNodes,
    /// The residual after them.
    pub sum_experts: NodeIxWire,
}

/// The graph of one token step and the nodes a builder names.
#[derive(Clone, Debug)]
pub struct Qwen36Model {
    /// The configuration.
    pub config: Qwen36Config,
    /// The graph.
    pub graph: ModelGraph,
    /// The token id leaf.
    pub token: NodeIxWire,
    /// The position leaf.
    pub position: NodeIxWire,
    /// The sampling settings leaf.
    pub settings: NodeIxWire,
    /// The checkpoint tensors, in [`tensors`] order.
    pub weights: Vec<NodeIxWire>,
    /// The embedded token.
    pub embed: NodeIxWire,
    /// Each layer's nodes.
    pub layers: Vec<Qwen36Layer>,
    /// The last norm.
    pub norm_out: NodeIxWire,
    /// The logits.
    pub logits: NodeIxWire,
    /// The next token.
    pub sample: NodeIxWire,
}

/// The checkpoint tensors of one weight leaf.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoredLeaf {
    /// The tensors, each with its shape as stored, in the order in which the leaf has their
    /// elements.
    pub tensors: Vec<CheckpointTensorWire>,
    /// Where they hold FP8 codes, the tensor of scales of each, in the same order, with one element
    /// per block: rows of blocks, then blocks of a row.
    pub scales: Option<Vec<CheckpointTensorWire>>,
}

impl StoredLeaf {
    /// The elements of the leaf.
    pub fn elements(&self) -> u64 {
        self.tensors.iter().map(|t| elements(&t.shape)).sum()
    }
}

/// Every checkpoint tensor the graph reads, by weight leaf and in the leaves' order; last the table
/// of angles, which comes from the target's own file. The model fixes these names, their order and
/// the shapes, never a plan builder: two tensors of one size can only be told apart by their names.
pub fn tensors(c: &Qwen36Config) -> Vec<StoredLeaf> {
    as_stored(c, unquantized(c))
}

/// `all` as the checkpoint of `c` stores them.
fn as_stored(c: &Qwen36Config, all: Vec<CheckpointTensor>) -> Vec<StoredLeaf> {
    let all = all.into_iter();
    match &c.fp8 {
        None => all
            .map(|t| StoredLeaf {
                tensors: CheckpointTensorWire::alike(vec![t.name], &t.shape),
                scales: None,
            })
            .collect(),
        Some(q) => stacked(all.map(|t| in_fp8(q, t))),
    }
}

/// The leaves, with each tensor of codes that stands behind another ([`stands_behind`]) in that
/// one's leaf. A tensor that the checkpoint's list keeps as it is has no scales and stays apart,
/// and the graph is refused for that list.
fn stacked(all: impl Iterator<Item = StoredLeaf>) -> Vec<StoredLeaf> {
    let mut out: Vec<StoredLeaf> = vec![];
    for t in all {
        let last = |leaf: &StoredLeaf| {
            leaf.tensors
                .last()
                .is_some_and(|last| stands_behind(&t.tensors[0].name, &last.name))
        };
        match out.iter_mut().rev().find(|leaf| last(leaf)) {
            Some(StoredLeaf {
                tensors,
                scales: Some(scales),
            }) if t.scales.is_some() => {
                tensors.extend(t.tensors);
                scales.extend(t.scales.into_iter().flatten());
            }
            _ => out.push(t),
        }
    }
    out
}

/// Whether the matrix `tensor` directly follows `last` in a weight that an FP8 kernel takes whole.
/// Both are of the same layer, of the model or of its drafter. The order is the kernels': they find
/// their results and their experts by position, and the products say which part is whose.
fn stands_behind(tensor: &str, last: &str) -> bool {
    let part = |name| {
        let of = |at: &'static str| Some((at, str::strip_prefix(name, at)?.split_once('.')?));
        ["model.language_model.layers.", "mtp.layers."]
            .into_iter()
            .find_map(of)
    };
    let (Some((model, (layer, tensor))), Some((of, (its, last)))) = (part(tensor), part(last))
    else {
        return false;
    };
    let expert = |end: &str| last.starts_with("mlp.experts.") && last.ends_with(end);
    (model, layer) == (of, its)
        && match tensor {
            "linear_attn.in_proj_z.weight" => last == "linear_attn.in_proj_qkv.weight",
            "self_attn.k_proj.weight" => last == "self_attn.q_proj.weight",
            "self_attn.v_proj.weight" => last == "self_attn.k_proj.weight",
            "mlp.shared_expert.gate_proj.weight" => expert(".up_proj.weight"),
            "mlp.shared_expert.up_proj.weight" => last == "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.down_proj.weight" => expert(".down_proj.weight"),
            _ => false,
        }
}

/// A weight as the published FP8 checkpoint stores it.
///
/// **Its experts are apart**: the gate, the up and the down matrix of each are three tensors. The
/// authors' code joins them (transformers f49b28ca, `conversion_mapping.py` 1560-1574): it puts the
/// experts one after another by their numbers, then gate and up of each side by side. So a leaf has
/// the gate of expert 0, its up, the gate of expert 1, its up, and so on. The scales follow by a
/// copy of the same rule (`quantizers/base.py` 367-375).
///
/// The weights of the products that the checkpoint's list converts are codes with scales. A matrix
/// that is no product's is a table: of the token embeddings, or of the angles.
fn in_fp8(q: &Fp8Config, t: CheckpointTensor) -> StoredLeaf {
    let CheckpointTensor { name, shape } = t;
    let (names, shape) = match (name.split_once(".experts."), &shape[..]) {
        (Some((mlp, joined)), [count, rows, cols]) => {
            let parts: &[&str] = if joined == "gate_up_proj" {
                &["gate_proj", "up_proj"]
            } else {
                &[joined]
            };
            let of = |e: u64| {
                parts
                    .iter()
                    .map(move |part| format!("{mlp}.experts.{e}.{part}.weight"))
            };
            (
                (0..*count).flat_map(of).collect(),
                vec![rows / parts.len() as u64, *cols],
            )
        }
        _ => (vec![name], shape),
    };
    let table = [EMBEDDING, ROPE_TABLE].contains(&&names[0][..]);
    let codes = shape.len() == 2 && !table && converts(q, &names[0]);
    let scales = codes.then(|| {
        let blocks: Vec<u64> = shape
            .iter()
            .zip(q.scale_block_shape)
            .map(|(n, block)| n.div_ceil(block))
            .collect();
        CheckpointTensorWire::alike(
            names
                .iter()
                .map(|name| format!("{name}_scale_inv"))
                .collect(),
            &blocks,
        )
    });
    StoredLeaf {
        tensors: CheckpointTensorWire::alike(names, &shape),
        scales,
    }
}

/// Whether the matrix `tensor` is stored as codes: the checkpoint's list does not keep it, or it is
/// the drafter's [own head](drafter::own_head). That one is made by `coral pin` and is not in the
/// checkpoint, so the list does not speak of it, though the list's entry for the model's head is
/// also an end of its name.
fn converts(q: &Fp8Config, tensor: &str) -> bool {
    tensor == drafter::OWN_HEAD || !q.keeps(module(tensor))
}

/// The module of the published code that has the tensor. The experts of a layer are one.
fn module(tensor: &str) -> &str {
    let part = tensor.strip_suffix(".weight").unwrap_or(tensor);
    part.find(".experts.")
        .map_or(part, |at| &part[..at + ".experts".len()])
}

/// The table with a row for each token.
const EMBEDDING: &str = "model.language_model.embed_tokens.weight";

/// The matrix with a row for each token: its product with a row of the model gives the logits.
const HEAD: &str = "lm_head.weight";

/// The tensors as the bf16 checkpoint stores them, one a leaf.
fn unquantized(c: &Qwen36Config) -> Vec<CheckpointTensor> {
    let h = c.hidden;
    let mut out = vec![tensor(EMBEDDING, &[c.vocab, h])];
    for (l, kind) in c.layers.iter().enumerate() {
        out.extend(layer_tensors(
            c,
            *kind,
            &format!("model.language_model.layers.{l}"),
        ));
    }
    out.push(tensor("model.language_model.norm.weight", &[h]));
    out.extend(head_and_angles(c));
    out
}

fn tensor(name: &str, shape: &[u64]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        shape: shape.to_vec(),
    }
}

/// The head, and the table of angles behind it.
fn head_and_angles(c: &Qwen36Config) -> [CheckpointTensor; 2] {
    [
        tensor(HEAD, &[c.vocab, c.hidden]),
        tensor(ROPE_TABLE, &[c.max_context_tokens, c.attention.turned]),
    ]
}

/// The tensors of a layer of `kind`, whose names begin with `at`.
fn layer_tensors(c: &Qwen36Config, kind: LayerKind, at: &str) -> Vec<CheckpointTensor> {
    let (h, a, r, e) = (c.hidden, &c.attention, &c.recurrent, &c.experts);
    let mut out = vec![];
    let mut layer = |name: &str, shape: &[u64]| out.push(tensor(&format!("{at}.{name}"), shape));
    layer("input_layernorm.weight", &[h]);
    match kind {
        LayerKind::Recurrent => {
            layer("linear_attn.in_proj_qkv.weight", &[r.channels(), h]);
            layer("linear_attn.in_proj_z.weight", &[r.values(), h]);
            layer("linear_attn.in_proj_b.weight", &[r.v_heads, h]);
            layer("linear_attn.in_proj_a.weight", &[r.v_heads, h]);
            layer("linear_attn.conv1d.weight", &[r.channels(), 1, r.taps + 1]);
            layer("linear_attn.A_log", &[r.v_heads]);
            layer("linear_attn.dt_bias", &[r.v_heads]);
            layer("linear_attn.norm.weight", &[r.value_dim]);
            layer("linear_attn.out_proj.weight", &[h, r.values()]);
        }
        LayerKind::Attention => {
            layer("self_attn.q_proj.weight", &[2 * a.heads * a.dim, h]);
            layer("self_attn.k_proj.weight", &[a.kv_heads * a.dim, h]);
            layer("self_attn.v_proj.weight", &[a.kv_heads * a.dim, h]);
            layer("self_attn.q_norm.weight", &[a.dim]);
            layer("self_attn.k_norm.weight", &[a.dim]);
            layer("self_attn.o_proj.weight", &[h, a.heads * a.dim]);
        }
    }
    layer("post_attention_layernorm.weight", &[h]);
    layer("mlp.gate.weight", &[e.count, h]);
    layer("mlp.experts.gate_up_proj", &[e.count, 2 * e.inner, h]);
    layer("mlp.experts.down_proj", &[e.count, h, e.inner]);
    layer("mlp.shared_expert.gate_proj.weight", &[e.shared_inner, h]);
    layer("mlp.shared_expert.up_proj.weight", &[e.shared_inner, h]);
    layer("mlp.shared_expert.down_proj.weight", &[h, e.shared_inner]);
    layer("mlp.shared_expert_gate.weight", &[1, h]);
    out
}

/// A graph under construction, with the values that every layer reads.
struct Build<'a> {
    c: &'a Qwen36Config,
    g: ModelGraph,
    /// The weight leaves that no node has taken yet and the names of each one's tensors, in
    /// [`tensors`] order.
    weights: std::vec::IntoIter<(NodeIxWire, StoredLeaf)>,
    /// The nodes that round a product's input.
    rounded: Vec<NodeIxWire>,
    /// The first tensor of each product so far, and whether its input is one of those.
    products: Vec<(String, bool)>,
    /// The position leaf and the table of angles.
    angles: [NodeIxWire; 2],
}

type Built = Result<NodeIxWire, String>;

impl<'a> Build<'a> {
    /// The build over `g` with a leaf for each of `stored`, the last of them the table of angles;
    /// and the leaves.
    fn over(
        c: &'a Qwen36Config,
        mut g: ModelGraph,
        stored: Vec<StoredLeaf>,
        position: NodeIxWire,
    ) -> Result<(Vec<NodeIxWire>, Build<'a>), String> {
        if let Some(q) = &c.fp8 {
            stacks_of_whole_blocks(q, c, &stored)?;
        }
        let (mut weights, mut left) = (vec![], vec![]);
        for (i, t) in stored.into_iter().enumerate() {
            let n = t.elements();
            let op_ix = g.op_index(ops::WEIGHT, &[i as u64, n], Kind::Weight)?;
            weights.push(g.node(op_ix, &[], n)?);
            left.push((weights[i], t));
        }
        let (table, _) = left.pop().ok_or("no table of angles")?;
        let (rounded, products) = (vec![], vec![]);
        Ok((
            weights,
            Build {
                c,
                g,
                weights: left.into_iter(),
                rounded,
                products,
                angles: [position, table],
            },
        ))
    }

    /// The graph, and its products. Refused: a leaf that no node has read, and products that
    /// disagree with the checkpoint's list ([`sites_are_the_checkpoints`]).
    fn done(mut self) -> Result<(ModelGraph, Vec<(String, bool)>), String> {
        if self.weights.next().is_some() {
            return Err("a checkpoint tensor that no node reads".into());
        }
        if let Some(q) = &self.c.fp8 {
            sites_are_the_checkpoints(q, &self.products)?;
        }
        Ok((self.g, self.products))
    }

    /// The next leaf of [`tensors`]: the graph takes them in that order, each once.
    fn weight(&mut self) -> Built {
        Ok(self.leaf()?.0)
    }

    fn leaf(&mut self) -> Result<(NodeIxWire, StoredLeaf), String> {
        self.weights
            .next()
            .ok_or_else(|| "a node wants a tensor after the last one".to_string())
    }

    /// The next leaf of an FP8 checkpoint, which has to be a stack of `count` tensors. Where it is
    /// not, the checkpoint's list keeps one of them, and the graph is refused by that one's module.
    fn stack(&mut self, count: usize) -> Result<(NodeIxWire, Vec<CheckpointTensorWire>), String> {
        let (w, leaf) = self.leaf()?;
        if leaf.scales.is_some() && leaf.tensors.len() == count {
            return Ok((w, leaf.tensors));
        }
        let rest =
            std::iter::once(&leaf).chain(self.weights.as_slice().iter().map(|(_, leaf)| leaf));
        let kept = rest
            .filter(|leaf| leaf.scales.is_none())
            .find_map(|leaf| leaf.tensors.first());
        let kept = kept.map_or("", |t| module(&t.name));
        Err(format!(
            "quantization_config.modules_to_not_convert: {kept}"
        ))
    }

    /// Records that `x` is multiplied by the tensor `name`.
    fn multiplies(&mut self, x: NodeIxWire, name: &str) {
        self.products
            .push((name.to_string(), self.rounded.contains(&x)));
    }

    /// The next tensor, for a product with `x`.
    fn factor(&mut self, x: NodeIxWire) -> Built {
        let (w, leaf) = self.leaf()?;
        self.multiplies(
            x,
            &leaf.tensors.first().ok_or("a leaf without a tensor")?.name,
        );
        Ok(w)
    }

    /// `rows` rows of `x` as an FP8 product reads them: rounded, or `x` itself in a checkpoint that
    /// is not quantized. `scale_form`: how a group's scale is made of its numbers.
    fn as_fp8(&mut self, x: NodeIxWire, rows: u64, width: u64, scale_form: u64) -> Built {
        let Some(q) = &self.c.fp8 else { return Ok(x) };
        let group = q.scale_block_shape[1];
        if !width.is_multiple_of(group) {
            return Err(format!(
                "quantization_config.weight_block_size: a row of {width} is no whole groups of {group}"
            ));
        }
        let n = self.now(
            own_ops::QUANT_FP8,
            &[rows, width, group, scale_form],
            &[x],
            rows * width,
        )?;
        self.rounded.push(n);
        Ok(n)
    }

    /// A node over values of this step.
    fn now(&mut self, id: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> Built {
        let inputs: Vec<_> = inputs.iter().map(|n| (*n, Reach::Now)).collect();
        self.reaching(id, words, &inputs, len)
    }

    fn reaching(
        &mut self,
        id: &str,
        words: &[u64],
        inputs: &[(NodeIxWire, Reach)],
        len: u64,
    ) -> Built {
        let op_ix = self.g.op_index(id, words, Kind::Continuous)?;
        self.g.node(op_ix, inputs, len)
    }

    /// A node over its own value of the step before, then values of this step.
    fn carried(&mut self, id: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> Built {
        let itself = NodeIxWire(self.g.nodes.len() as u64);
        let now = inputs.iter().map(|n| (*n, Reach::Now));
        let inputs: Vec<_> = std::iter::once((itself, Reach::Before))
            .chain(now)
            .collect();
        self.reaching(id, words, &inputs, len)
    }

    /// `x` times the next tensor, `inner` numbers to `out`.
    fn product(&mut self, x: NodeIxWire, out: u64, inner: u64) -> Built {
        self.product_in(self.c.format, x, out, inner)
    }

    /// [`Build::product`] with its result in number format `format`.
    fn product_in(&mut self, format: u64, x: NodeIxWire, out: u64, inner: u64) -> Built {
        let w = self.factor(x)?;
        self.now(ops::MATMUL, &[1, out, inner, format], &[x, w], out)
    }

    /// `x` times each of the next `N` tensors, `inner` numbers to `outs[i]`. An FP8 checkpoint has
    /// them in one weight.
    fn products<const N: usize>(
        &mut self,
        x: NodeIxWire,
        outs: [u64; N],
        inner: u64,
    ) -> Result<[NodeIxWire; N], String> {
        if self.c.fp8.is_some() {
            let (w, tensors) = self.stack(N)?;
            return self.cut_products(x, w, &tensors, outs, inner);
        }
        let mut made = [x; N];
        for (n, out) in made.iter_mut().zip(outs) {
            *n = self.product(x, out, inner)?;
        }
        Ok(made)
    }

    /// `x` times each of the matrices `tensors`, `inner` numbers to `outs[i]`, which stand one
    /// after another in `w`. All are cut out of it first and the products follow, so the nodes of
    /// the kernel that takes them whole stand side by side.
    fn cut_products<const N: usize>(
        &mut self,
        x: NodeIxWire,
        w: NodeIxWire,
        tensors: &[CheckpointTensorWire],
        outs: [u64; N],
        inner: u64,
    ) -> Result<[NodeIxWire; N], String> {
        let (mut made, mut first, whole) = ([w; N], 0, outs.iter().sum::<u64>() * inner);
        for (n, out) in made.iter_mut().zip(outs) {
            *n = self.columns(w, [1, whole], first, out * inner)?;
            first += out * inner;
        }
        for ((n, out), t) in made.iter_mut().zip(outs).zip(tensors) {
            self.multiplies(x, &t.name);
            *n = self.now(ops::MATMUL, &[1, out, inner, self.c.format], &[x, *n], out)?;
        }
        Ok(made)
    }

    /// The next weight of all experts, for products with `x`. It has `routed` tensors, and in an
    /// FP8 checkpoint `shared` more after them, the shared expert's, which are returned. The
    /// checkpoint's list has one name for all routed ones.
    fn experts_weight(
        &mut self,
        x: NodeIxWire,
        [routed, shared]: [u64; 2],
    ) -> Result<(NodeIxWire, Vec<CheckpointTensorWire>), String> {
        if self.c.fp8.is_none() {
            return Ok((self.factor(x)?, vec![]));
        }
        let (w, tensors) = self.stack((routed + shared) as usize)?;
        self.multiplies(x, &tensors[0].name);
        Ok((w, tensors[routed as usize..].to_vec()))
    }

    /// The routed experts' part of `w`, `each` numbers an expert: all of it, or, where `shared`
    /// names the shared expert's tensors, all but the last expert, which is the shared one.
    fn routed(&mut self, w: NodeIxWire, shared: &[CheckpointTensorWire], each: u64) -> Built {
        let n = self.c.experts.count;
        if shared.is_empty() {
            return Ok(w);
        }
        self.columns(w, [1, (n + 1) * each], 0, n * each)
    }

    /// `rows` rows of `x`, each normalized, times 1 plus the next tensor.
    fn norm(&mut self, x: NodeIxWire, rows: u64, width: u64) -> Built {
        let w = self.weight()?;
        let words = [rows, width, self.c.eps.0, self.c.eps.1, self.c.format];
        self.now(own_ops::RMS_NORM_PLUS_ONE, &words, &[x, w], rows * width)
    }

    fn add(&mut self, a: NodeIxWire, b: NodeIxWire) -> Built {
        let h = self.c.hidden;
        self.now(ops::ADD, &[h, 2, self.c.format], &[a, b], h)
    }

    /// Columns `first .. first + count` of each of `rows` rows of `width`.
    fn columns(&mut self, x: NodeIxWire, [rows, width]: [u64; 2], first: u64, count: u64) -> Built {
        self.now(
            own_ops::SLICE,
            &[rows, width, first, count],
            &[x],
            rows * count,
        )
    }

    fn silu(&mut self, gate: NodeIxWire, up: NodeIxWire, len: u64) -> Built {
        self.now(own_ops::GATED_SILU, &[len, self.c.format], &[gate, up], len)
    }

    fn sigmoid(&mut self, gate: NodeIxWire, up: NodeIxWire, gates: u64, each: u64) -> Built {
        self.now(
            own_ops::GATED_SIGMOID,
            &[gates, each, self.c.format],
            &[gate, up],
            gates * each,
        )
    }

    /// Lines 613-731.
    fn recurrent(&mut self, x: NodeIxWire) -> Result<RecurrentNodes, String> {
        let (c, r) = (self.c, &self.c.recurrent);
        let (h, f, channels, values) = (c.hidden, c.format, r.channels(), r.values());
        let x8 = self.as_fp8(x, 1, h, OF_A_ROW)?;
        let [qkv, z] = self.products(x8, [channels, values], h)?;
        let b = self.product(x, r.v_heads, h)?;
        let a = self.product(x, r.v_heads, h)?;
        // The convolution reads the inputs that the step before kept (258-284). `kept_inputs` comes
        // first, since the convolution names it one step back.
        let kept_inputs = self.carried(
            own_ops::CONV_SHIFT,
            &[channels, r.taps],
            &[qkv],
            channels * r.taps,
        )?;
        let taps = self.weight()?;
        let conv = self.reaching(
            own_ops::CONV_STEP,
            &[channels, r.taps, f],
            &[
                (kept_inputs, Reach::Before),
                (qkv, Reach::Now),
                (taps, Reach::Now),
            ],
            channels,
        )?;
        // The memory of the step before, moved on by this one, and read after it (509-549).
        let (a_log, dt_bias) = (self.weight()?, self.weight()?);
        let words = [
            r.heads,
            r.v_heads,
            r.key_dim,
            r.value_dim,
            c.eps_memory().0,
            c.eps_memory().1,
        ];
        let memory = self.carried(
            own_ops::GATED_DELTA,
            &words,
            &[conv, b, a, a_log, dt_bias],
            values * r.key_dim,
        )?;
        let read = self.now(
            own_ops::GATED_DELTA_READ,
            &[&words[..], &[f]].concat(),
            &[memory, conv],
            values,
        )?;
        // The norm of a head, its weight as stored, then the gate (217-226).
        let w = self.weight()?;
        let normed = self.now(
            ops::RMS_NORM,
            &[r.v_heads, r.value_dim, c.eps.0, c.eps.1, f],
            &[read, w],
            values,
        )?;
        let gated = self.silu(z, normed, values)?;
        let gated8 = self.as_fp8(gated, 1, values, OF_A_ROW)?;
        let out = self.product(gated8, h, values)?;
        Ok(RecurrentNodes {
            qkv,
            z,
            write_gate_and_decay: [b, a],
            kept_inputs,
            conv,
            memory,
            read,
            normed,
            gated,
            out,
        })
    }

    /// The first part of each head rotated by the position's angles, the rest as it is (744-782).
    fn turned(&mut self, x: NodeIxWire, heads: u64, [cos, sin]: [NodeIxWire; 2]) -> Built {
        let (d, t, f) = (self.c.attention.dim, self.c.attention.turned, self.c.format);
        if t == d {
            return self.now(ops::ROTATE, &[1, heads, d, f], &[x, cos, sin], heads * d);
        }
        let first = self.columns(x, [heads, d], 0, t)?;
        let first = self.now(
            ops::ROTATE,
            &[1, heads, t, f],
            &[first, cos, sin],
            heads * t,
        )?;
        let rest = self.columns(x, [heads, d], t, d - t)?;
        self.now(
            own_ops::CONCAT,
            &[heads, t, d - t],
            &[first, rest],
            heads * d,
        )
    }

    /// The position's row of the table of angles: half cosines, half sines. Then each half twice
    /// (163-185).
    fn angles(&mut self) -> Result<[NodeIxWire; 3], String> {
        let t = self.c.attention.turned;
        let row = self.now(
            ops::LOOKUP,
            &[1, self.c.max_context_tokens, t],
            &self.angles.clone(),
            t,
        )?;
        let cos = self.now(ops::REPEAT_SLICE, &[t, 0, t / 2, 2], &[row], t)?;
        let sin = self.now(ops::REPEAT_SLICE, &[t, t / 2, t / 2, 2], &[row], t)?;
        Ok([row, cos, sin])
    }

    /// Lines 852-909.
    fn attention(&mut self, x: NodeIxWire) -> Result<AttentionNodes, String> {
        let (h, f, a) = (self.c.hidden, self.c.format, &self.c.attention);
        let (d, all, kv) = (a.dim, a.heads * a.dim, a.kv_heads * a.dim);
        let x8 = self.as_fp8(x, 1, h, OF_A_ROW)?;
        let [q_gate, k, v] = self.products(x8, [2 * all, kv, kv], h)?;
        let angles = self.angles()?;
        let [_, cos, sin] = angles;
        let q = self.columns(q_gate, [a.heads, 2 * d], 0, d)?;
        let q_normed = self.norm(q, a.heads, d)?;
        let q_turned = self.turned(q_normed, a.heads, [cos, sin])?;
        let k_normed = self.norm(k, a.kv_heads, d)?;
        let k_turned = self.turned(k_normed, a.kv_heads, [cos, sin])?;
        let gate = self.columns(q_gate, [a.heads, 2 * d], d, d)?;
        let (normed, rotated) = ([q_normed, k_normed], [q_turned, k_turned]);
        let attention = self.reaching(
            ops::ATTENTION,
            &[1, a.heads, a.kv_heads, d, 1, 0, 0, f],
            &[
                (rotated[0], Reach::Now),
                (rotated[1], Reach::Prefix),
                (v, Reach::Prefix),
            ],
            all,
        )?;
        let gated = self.sigmoid(gate, attention, all, 1)?;
        let gated8 = self.as_fp8(gated, 1, all, OF_A_ROW)?;
        let out = self.product(gated8, h, all)?;
        Ok(AttentionNodes {
            q_gate,
            q_and_gate: [q, gate],
            kv: [k, v],
            normed,
            angles,
            rotated,
            attention,
            gated,
            out,
        })
    }

    /// Lines 912-1010.
    fn experts(&mut self, x: NodeIxWire) -> Result<ExpertNodes, String> {
        let (h, f, e) = (self.c.hidden, self.c.format, &self.c.experts);
        let (n, k, m) = (e.count, e.chosen, e.inner);
        // Every expert, the shared one too, reads the row as an FP8 product does. The published
        // code rounds it in each product, the same row by the same rule, so here it is rounded
        // once, right after its norm, where one kernel gives both.
        let x8 = self.as_fp8(x, 1, h, OF_A_ROW)?;
        // The choice reads the row itself.
        let scores = self.product(x, n, h)?;
        // The scores are a softmax, there are no groups, and the chosen weights are divided by
        // their sum (977-985).
        let (softmax, groups, kept, normalized) = (0, 1, 1, 1);
        let op_ix = self.g.op_index(
            own_ops::EXPERT_CHOICE,
            &[n, k, softmax, groups, kept],
            Kind::Discrete,
        )?;
        let ids = self.g.node(op_ix, &[(scores, Reach::Now)], k)?;
        // A softmax in f32 whatever the model's format is, and the kernels keep it so (980; line
        // 983 rounds it to the model's format).
        let weights = self.now(
            own_ops::EXPERT_WEIGHTS,
            &[n, k, softmax, normalized, 1, 1, F32],
            &[scores, ids],
            k,
        )?;
        // Gate and up of every expert are one tensor (`gate_up_proj`), the gate first, and
        // `down_proj` is another (953-963).
        let sizes = RoutedExperts {
            count: n,
            experts_per_token: k,
            hidden: h,
            expert_width: m,
            format_word: f,
        };
        // An FP8 checkpoint has the shared expert after the others in both of their weights: its
        // gate and up, and its down. The elements of one expert in each weight:
        let (two, one) = (2 * m * h, h * m);
        let (gate_up, shared_two) = self.experts_weight(x8, [2 * n, 2])?;
        let routed = self.routed(gate_up, &shared_two, two)?;
        let gated = sizes.gated(&mut self.g, x8, ids, routed)?;
        let act8 = self.as_fp8(gated.act, k, m, BETWEEN_PRODUCTS)?;
        let (downs, shared_one) = self.experts_weight(act8, [n, 1])?;
        let routed = self.routed(downs, &shared_one, one)?;
        let down = sizes.down(&mut self.g, act8, ids, routed)?;
        let sum = self.now(own_ops::EXPERT_SUM, &[k, h, f], &[weights, down], h)?;
        // The shared expert (921-923), times the sigmoid of one number, joins the others
        // (999-1008).
        let s = e.shared_inner;
        let shared_gate_up = if shared_two.is_empty() {
            self.products(x8, [s, s], h)?
        } else {
            let own = self.columns(gate_up, [1, (n + 1) * two], n * two, two)?;
            self.cut_products(x8, own, &shared_two, [s, s], h)?
        };
        let act = self.silu(shared_gate_up[0], shared_gate_up[1], s)?;
        let act8 = self.as_fp8(act, 1, s, BETWEEN_PRODUCTS)?;
        let shared_down = match shared_one.first() {
            None => self.product(act8, h, s)?,
            Some(t) => {
                let own = self.columns(downs, [1, (n + 1) * one], n * one, one)?;
                self.multiplies(act8, &t.name);
                self.now(ops::MATMUL, &[1, h, s, f], &[act8, own], h)?
            }
        };
        // One number, made from the row itself and not from the rounded one, and kept in f32
        // whatever the model's format is, as the kernels store it (the authors' line keeps the
        // model's format).
        let shared_gate = self.product_in(F32, x, 1, h)?;
        let shared = self.sigmoid(shared_gate, shared_down, 1, h)?;
        let out = self.add(sum, shared)?;
        Ok(ExpertNodes {
            scores,
            ids,
            weights,
            gated,
            down,
            sum,
            shared_gate_up,
            shared_down,
            shared_gate,
            shared,
            out,
        })
    }

    /// Lines 1062-1108.
    fn layer(&mut self, x: NodeIxWire, kind: LayerKind) -> Result<Qwen36Layer, String> {
        let h = self.c.hidden;
        let norm_in = self.norm(x, 1, h)?;
        let (mixer, out) = match kind {
            LayerKind::Recurrent => {
                let n = self.recurrent(norm_in)?;
                (MixerNodes::Recurrent(n), n.out)
            }
            LayerKind::Attention => {
                let n = self.attention(norm_in)?;
                (MixerNodes::Attention(n), n.out)
            }
        };
        let sum_mixer = self.add(x, out)?;
        let norm_experts = self.norm(sum_mixer, 1, h)?;
        let experts = self.experts(norm_experts)?;
        let sum_experts = self.add(sum_mixer, experts.out)?;
        Ok(Qwen36Layer {
            norm_in,
            mixer,
            sum_mixer,
            norm_experts,
            experts,
            sum_experts,
        })
    }
}

/// **The products that read a rounded input are those that the checkpoint's own list converts**,
/// and the drafter's own head ([`converts`]). `Err` names the first module where the two differ.
fn sites_are_the_checkpoints(q: &Fp8Config, products: &[(String, bool)]) -> Result<(), String> {
    for (tensor, rounded) in products {
        let module = module(tensor);
        if *rounded != converts(q, tensor) || (*rounded && q.splits(module)) {
            return Err(format!(
                "quantization_config.modules_to_not_convert: {module}"
            ));
        }
    }
    Ok(())
}

/// **A matrix of a stack begins where a block does**, since a kernel finds the scale of a row by
/// the row's position in the stack; and the shared expert is as wide as the others, since a kernel
/// finds an expert by its number. `Err` names the first tensor, or the setting, that breaks this.
fn stacks_of_whole_blocks(
    q: &Fp8Config,
    c: &Qwen36Config,
    leaves: &[StoredLeaf],
) -> Result<(), String> {
    let (own, inner) = (c.experts.shared_inner, c.experts.inner);
    if own != inner {
        return Err(format!(
            "shared_expert_intermediate_size: {own} numbers, and the other experts have {inner}"
        ));
    }
    let rows = q.scale_block_shape[0];
    let inside = leaves
        .iter()
        .filter(|leaf| leaf.scales.is_some())
        .flat_map(|leaf| &leaf.tensors[..leaf.tensors.len() - 1]);
    match inside
        .into_iter()
        .find(|t| !t.shape[0].is_multiple_of(rows))
    {
        None => Ok(()),
        Some(t) => Err(format!(
            "quantization_config.weight_block_size: {} has {} rows, no whole blocks of {rows}",
            t.name, t.shape[0]
        )),
    }
}

impl Qwen36Model {
    /// The graph of one token step of `c`.
    pub fn new(c: Qwen36Config) -> Result<Qwen36Model, String> {
        Self::with_products(c).map(|(m, _)| m)
    }

    /// The graph, and the tensor of each product with whether its input is rounded: what is
    /// compared with the checkpoint's own list.
    pub(crate) fn with_products(
        c: Qwen36Config,
    ) -> Result<(Qwen36Model, Vec<(String, bool)>), String> {
        let mut g = ModelGraph::default();
        let mut input = |s: u64, len: u64| {
            let op_ix = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
            g.node(op_ix, &[], len)
        };
        let (token, position) = (input(slot::TOKEN, 1)?, input(slot::POSITION, 1)?);
        let settings = input(slot::SETTINGS, SETTINGS_WORDS)?;
        let (weights, mut b) = Build::over(&c, g, tensors(&c), position)?;

        let table = b.weight()?;
        let embed = b.now(
            ops::LOOKUP,
            &[1, c.vocab, c.hidden],
            &[token, table],
            c.hidden,
        )?;
        // Lines 1454-1468.
        let mut x = embed;
        let mut layers = vec![];
        for kind in &c.layers {
            let layer = b.layer(x, *kind)?;
            x = layer.sum_experts;
            layers.push(layer);
        }
        let norm_out = b.norm(x, 1, c.hidden)?;
        let logits = b.product(norm_out, c.vocab, c.hidden)?;
        let (mut g, products) = b.done()?;
        let op_ix = g.op_index(ops::SAMPLE, &[c.vocab], Kind::Discrete)?;
        let sample = g.node(
            op_ix,
            &[logits, settings, position].map(|n| (n, Reach::Now)),
            1,
        )?;
        g.emitting = vec![logits, sample];
        let model = Qwen36Model {
            config: c,
            graph: g,
            token,
            position,
            settings,
            weights,
            embed,
            layers,
            norm_out,
            logits,
            sample,
        };
        Ok((model, products))
    }

    /// The step's nodes in the form that all one-token models share.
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

    /// The checkpoint tensors of each weight leaf: their names, their shape as stored, their dtype
    /// as the checkpoint writes it, and their number format. Weights of FP8 codes have scales
    /// beside them, which the checkpoint stores in the format of its other tensors; the one word of
    /// the weight's own format says which that is.
    pub fn weight_sources(&self) -> Vec<WeightSourceWire> {
        stored_rows(
            &self.config,
            tensors(&self.config)
                .into_iter()
                .zip(self.weights.iter().copied()),
        )
    }
}

/// The row of each of `leaves`, the checkpoint tensors of a weight leaf and its node
/// ([`Qwen36Model::weight_sources`]).
pub(crate) fn stored_rows(
    c: &Qwen36Config,
    leaves: impl IntoIterator<Item = (StoredLeaf, NodeIxWire)>,
) -> Vec<WeightSourceWire> {
    let (dtype, id, scale) = if c.format == 0 {
        ("BF16", "coral/bf16", 2)
    } else {
        ("F32", "coral/f32", 0)
    };
    let block = c.fp8.as_ref().map_or([1, 1], |q| q.scale_block_shape);
    let codec = |id: &str, words: Vec<u64>| RegisteredSpecWire {
        id: id.to_string(),
        attributes: words,
    };
    let source_of = |(t, node): (StoredLeaf, NodeIxWire)| {
        // The scales that `coral pin` makes have 32 bits, whatever the checkpoint's own have.
        let (scale_dtype, scale) = if t.tensors[0].name == drafter::OWN_HEAD {
            ("F32", 0)
        } else {
            (dtype, scale)
        };
        let (stored, format) = match &t.scales {
            Some(_) => ("F8_E4M3", codec("coral/fp8-e4m3-blk", vec![scale])),
            None => (dtype, codec(id, vec![])),
        };
        let scales = t.scales.map(|s| WeightScalesWire {
            tensors: s,
            dtype: scale_dtype.to_string(),
            block_rows: block[0],
            block_cols: block[1],
        });
        WeightSourceWire {
            node,
            tensors: t.tensors,
            dtype: stored.to_string(),
            codec: format,
            scales,
        }
    };
    leaves.into_iter().map(source_of).collect()
}

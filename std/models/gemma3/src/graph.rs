//! The reference graph of one token step of Gemma 3, and [`Gemma3Window`], its [`ModelSpec`].
use crate::config::{Gemma3Config, Sight};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{elements, ops, slot, CheckpointTensor, TokenStep, SETTINGS_WORDS};

/// The ops that Gemma 3 uses and Llama does not.
pub mod gemma_ops {
    /// Root-mean-square normalization by a weight `w` that is stored as its distance from 1:
    /// `x (1 + w) / sqrt(mean(x^2) + eps)`.
    /// Words `[rows, width, eps numerator, eps denominator, format]`.
    pub const RMS_NORM_PLUS_ONE: &str = "coral/rms-norm-plus-one";
    /// `gelu(gate) * up`, the GELU by `tanh`. Words `[length, format]`.
    pub const GATED_GELU_TANH: &str = "coral/gated-gelu-tanh";
    /// A value times a fraction. Words `[length, numerator, denominator, format]`.
    pub const SCALE: &str = "coral/scale";
    /// Attention whose scores are divided by the root of a number that is not the size of a head.
    /// Words: those of `coral/attention`, then the number.
    pub const ATTENTION_SCALED: &str = "coral/attention-scaled";
}

/// How several GPUs compute the operators, apart from the products and the sampler. The norms of q
/// and k get an input that is already cut, so each GPU has its share of the heads and the whole
/// weight. The norms after the sums over the GPUs do not, so each GPU computes them whole.
pub const HALVES: [DeviceOpSplit; 9] = [
    // The embedding table, whose rows the last product reads too. Nothing else reads the tables of
    // angles, so each GPU has them whole.
    DeviceOpSplit::dense(ops::LOOKUP, &[1], &[]),
    DeviceOpSplit::unsplit(gemma_ops::SCALE),
    DeviceOpSplit::unsplit(ops::REPEAT_SLICE),
    DeviceOpSplit::unsplit(ops::ADD),
    DeviceOpSplit::dense(gemma_ops::RMS_NORM_PLUS_ONE, &[0], &[0]),
    DeviceOpSplit::dense(ops::ROTATE, &[0], &[1]),
    DeviceOpSplit::dense(ops::ATTENTION, &[0, 1, 2], &[1, 2]),
    DeviceOpSplit::dense(gemma_ops::ATTENTION_SCALED, &[0, 1, 2], &[1, 2]),
    DeviceOpSplit::dense(gemma_ops::GATED_GELU_TANH, &[0, 1], &[0]),
];

/// The table of angles of the layers with a sliding window: its tensor's name in the target's table
/// file.
pub const WINDOW_ANGLES: &str = "rope.cos_sin.sliding_attention";
/// The table of angles of the layers that attend to every position.
pub const WHOLE_ANGLES: &str = "rope.cos_sin.full_attention";

/// The checkpoint tensors of one layer.
const LAYER_TENSORS: usize = 13;

/// Every tensor that the graph reads, with its shape as stored (rows, then columns), in the order
/// of the weight leaves. Two tensors of the same shape can only be told apart by name, so the model
/// fixes the names and never leaves that to a plan builder.
pub fn tensors(c: &Gemma3Config) -> Vec<CheckpointTensor> {
    let (h, f, q, kv, d) = (c.hidden, c.ffn_dim, c.q_width(), c.kv_width(), c.head_dim);
    let tensor = |name: String, shape: &[u64]| CheckpointTensor {
        name,
        shape: shape.to_vec(),
    };
    let mut w = vec![tensor(
        format!("{}model.embed_tokens.weight", c.prefix),
        &[c.vocab, h],
    )];
    for l in 0..c.layers {
        let of: [(&str, &[u64]); LAYER_TENSORS] = [
            ("input_layernorm", &[h]),
            ("self_attn.q_proj", &[q, h]),
            ("self_attn.k_proj", &[kv, h]),
            ("self_attn.v_proj", &[kv, h]),
            ("self_attn.q_norm", &[d]),
            ("self_attn.k_norm", &[d]),
            ("self_attn.o_proj", &[h, q]),
            ("post_attention_layernorm", &[h]),
            ("pre_feedforward_layernorm", &[h]),
            ("mlp.gate_proj", &[f, h]),
            ("mlp.up_proj", &[f, h]),
            ("mlp.down_proj", &[h, f]),
            ("post_feedforward_layernorm", &[h]),
        ];
        w.extend(of.map(|(role, shape)| {
            tensor(format!("{}model.layers.{l}.{role}.weight", c.prefix), shape)
        }));
    }
    w.push(tensor(format!("{}model.norm.weight", c.prefix), &[h]));
    // The tables come from the target's pinned table file, not from the checkpoint. Row p holds the
    // cosines, then the sines, of the angles of position p (`Gemma3Config::rope_attributes`).
    w.push(tensor(
        WINDOW_ANGLES.to_string(),
        &[c.max_context_tokens, d],
    ));
    w.push(tensor(WHOLE_ANGLES.to_string(), &[c.max_context_tokens, d]));
    w
}

/// The nodes of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Gemma3Layer {
    /// `input_layernorm`.
    pub norm_in: NodeIxWire,
    /// q, k and v.
    pub qkv: [NodeIxWire; 3],
    /// q and k after their norms, which normalize each head by itself.
    pub normed: [NodeIxWire; 2],
    /// The cosines and sines of the position, from the table of the layer's kind.
    pub angles: [NodeIxWire; 2],
    /// q and k after rotation.
    pub rotated: [NodeIxWire; 2],
    /// The attention output.
    pub attention: NodeIxWire,
    /// The output projection.
    pub o: NodeIxWire,
    /// `post_attention_layernorm`, of the projection's result, not of the residual sum.
    pub norm_attn: NodeIxWire,
    /// The residual after attention.
    pub sum_attn: NodeIxWire,
    /// `pre_feedforward_layernorm`.
    pub norm_ffn: NodeIxWire,
    /// gate and up.
    pub gate_up: [NodeIxWire; 2],
    /// `gelu(gate) * up`.
    pub act: NodeIxWire,
    /// The down projection.
    pub down: NodeIxWire,
    /// `post_feedforward_layernorm`, of the projection's result, not of the residual sum.
    pub norm_down: NodeIxWire,
    /// The residual after the feed-forward block.
    pub sum_ffn: NodeIxWire,
}

/// The graph of one token step and the nodes a builder names.
#[derive(Clone, Debug)]
pub struct Gemma3Model {
    /// The configuration.
    pub config: Gemma3Config,
    /// The graph.
    pub graph: ModelGraph,
    /// The leaves the client gives, the logits and the next token.
    pub step: TokenStep,
    /// The tensors, in [`tensors`] order.
    pub weights: Vec<NodeIxWire>,
    /// The token's row of the embedding table, and that row scaled.
    pub embed: [NodeIxWire; 2],
    /// Each layer's nodes.
    pub layers: Vec<Gemma3Layer>,
    /// The final norm.
    pub norm_out: NodeIxWire,
}

fn now(n: NodeIxWire) -> (NodeIxWire, Reach) {
    (n, Reach::Now)
}

impl Gemma3Model {
    /// The graph of one token step of `c`.
    pub fn new(c: Gemma3Config) -> Result<Gemma3Model, String> {
        let mut g = ModelGraph::default();
        let (h, d, f) = (c.hidden, c.head_dim, c.format);
        let (q_width, kv_width) = (c.q_width(), c.kv_width());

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
        let last = 1 + LAYER_TENSORS * c.layers as usize;
        let [norm_w, window_w, whole_w] = [last, last + 1, last + 2].map(|i| weights[i]);

        let add_op =
            |g: &mut ModelGraph, id: &str, words: &[u64]| g.op_index(id, words, Kind::Continuous);
        let lookup_r = add_op(&mut g, ops::LOOKUP, &[1, c.vocab, h])?;
        let token_row = g.node(lookup_r, &[now(token), now(weights[0])], h)?;
        let (numerator, denominator) = c.embed_scale();
        let scale_r = add_op(&mut g, gemma_ops::SCALE, &[h, numerator, denominator, f])?;
        let embed = g.node(scale_r, &[now(token_row)], h)?;

        // The cosines and sines of the position: the table's row at the position, then each half
        // repeated to the width of a head. Each layer has its own look-up, so that one kernel may
        // compute it together with the layer's rotation.
        let table_r = add_op(&mut g, ops::LOOKUP, &[1, c.max_context_tokens, d])?;
        let cos_r = add_op(&mut g, ops::REPEAT_SLICE, &[d, 0, d / 2, 2])?;
        let sin_r = add_op(&mut g, ops::REPEAT_SLICE, &[d, d / 2, d / 2, 2])?;
        let norm_words = |rows: u64, width: u64| [rows, width, c.eps.0, c.eps.1, f];
        let norm_r = add_op(&mut g, gemma_ops::RMS_NORM_PLUS_ONE, &norm_words(1, h))?;
        let q_norm_r = add_op(
            &mut g,
            gemma_ops::RMS_NORM_PLUS_ONE,
            &norm_words(c.heads, d),
        )?;
        let k_norm_r = add_op(
            &mut g,
            gemma_ops::RMS_NORM_PLUS_ONE,
            &norm_words(c.kv_heads, d),
        )?;
        let add_r = add_op(&mut g, ops::ADD, &[h, 2, f])?;
        let mm = |g: &mut ModelGraph, out: u64, inn: u64| add_op(g, ops::MATMUL, &[1, out, inn, f]);
        let q_r = mm(&mut g, q_width, h)?;
        let kv_r = mm(&mut g, kv_width, h)?;
        let o_r = mm(&mut g, h, q_width)?;
        let up_r = mm(&mut g, c.ffn_dim, h)?;
        let down_r = mm(&mut g, h, c.ffn_dim)?;
        let head_r = mm(&mut g, c.vocab, h)?;
        let rot_q_r = add_op(&mut g, ops::ROTATE, &[1, c.heads, d, f])?;
        let rot_k_r = add_op(&mut g, ops::ROTATE, &[1, c.kv_heads, d, f])?;
        let attend = |g: &mut ModelGraph, mask: u64, window: u64| {
            let mut words = vec![1, c.heads, c.kv_heads, d, mask, window, 0, f];
            // With a divisor that is the size of a head, this is `coral/attention` itself.
            if c.query_pre_attn_scalar == d {
                return add_op(g, ops::ATTENTION, &words);
            }
            words.push(c.query_pre_attn_scalar);
            add_op(g, gemma_ops::ATTENTION_SCALED, &words)
        };
        // Mask 2 sees the last `window` positions, its own among them. Mask 1 sees every position
        // up to its own.
        let (window_r, whole_r) = (attend(&mut g, 2, c.window)?, attend(&mut g, 1, 0)?);
        let gelu_r = add_op(&mut g, gemma_ops::GATED_GELU_TANH, &[c.ffn_dim, f])?;

        let mut x = embed;
        let mut layers = vec![];
        for l in 0..c.layers {
            let w = |k: usize| now(weights[1 + LAYER_TENSORS * l as usize + k]);
            let (table, attn_r) = match c.sight(l) {
                Sight::Window => (window_w, window_r),
                Sight::Whole => (whole_w, whole_r),
            };
            let norm_in = g.node(norm_r, &[now(x), w(0)], h)?;
            let q = g.node(q_r, &[now(norm_in), w(1)], q_width)?;
            let k = g.node(kv_r, &[now(norm_in), w(2)], kv_width)?;
            let v = g.node(kv_r, &[now(norm_in), w(3)], kv_width)?;
            let qn = g.node(q_norm_r, &[now(q), w(4)], q_width)?;
            let kn = g.node(k_norm_r, &[now(k), w(5)], kv_width)?;
            let at = g.node(table_r, &[now(position), now(table)], d)?;
            let cos = g.node(cos_r, &[now(at)], d)?;
            let sin = g.node(sin_r, &[now(at)], d)?;
            let qr = g.node(rot_q_r, &[now(qn), now(cos), now(sin)], q_width)?;
            let kr = g.node(rot_k_r, &[now(kn), now(cos), now(sin)], kv_width)?;
            // A step is one position, so the last `window` steps are the positions that the mask of
            // a layer with a window allows.
            let kept = match c.sight(l) {
                Sight::Window => Reach::Last(c.window),
                Sight::Whole => Reach::Prefix,
            };
            let attention = g.node(attn_r, &[now(qr), (kr, kept), (v, kept)], q_width)?;
            let o = g.node(o_r, &[now(attention), w(6)], h)?;
            let norm_attn = g.node(norm_r, &[now(o), w(7)], h)?;
            let sum_attn = g.node(add_r, &[now(x), now(norm_attn)], h)?;
            let norm_ffn = g.node(norm_r, &[now(sum_attn), w(8)], h)?;
            let gate = g.node(up_r, &[now(norm_ffn), w(9)], c.ffn_dim)?;
            let up = g.node(up_r, &[now(norm_ffn), w(10)], c.ffn_dim)?;
            let act = g.node(gelu_r, &[now(gate), now(up)], c.ffn_dim)?;
            let down = g.node(down_r, &[now(act), w(11)], h)?;
            let norm_down = g.node(norm_r, &[now(down), w(12)], h)?;
            let sum_ffn = g.node(add_r, &[now(sum_attn), now(norm_down)], h)?;
            x = sum_ffn;
            layers.push(Gemma3Layer {
                norm_in,
                qkv: [q, k, v],
                normed: [qn, kn],
                angles: [cos, sin],
                rotated: [qr, kr],
                attention,
                o,
                norm_attn,
                sum_attn,
                norm_ffn,
                gate_up: [gate, up],
                act,
                down,
                norm_down,
                sum_ffn,
            });
        }
        let norm_out = g.node(norm_r, &[now(x), now(norm_w)], h)?;
        // The head is the embedding table, without the scale.
        let logits = g.node(head_r, &[now(norm_out), now(weights[0])], c.vocab)?;
        let sample_r = g.op_index(ops::SAMPLE, &[c.vocab], Kind::Discrete)?;
        let sample = g.node(sample_r, &[now(logits), now(settings), now(position)], 1)?;
        g.emitting = vec![logits, sample];
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab: c.vocab,
        };
        Ok(Gemma3Model {
            config: c,
            graph: g,
            step,
            weights,
            embed: [token_row, embed],
            layers,
            norm_out,
        })
    }

    /// The checkpoint tensor of each weight leaf: its name, its shape as stored, its dtype and its
    /// number format.
    pub fn weight_sources(&self) -> Vec<WeightSourceWire> {
        let (dtype, codec) = if self.config.format == 0 {
            ("BF16", "coral/bf16")
        } else {
            ("F32", "coral/f32")
        };
        let source_of = |(t, node): (CheckpointTensor, &NodeIxWire)| WeightSourceWire {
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
        };
        tensors(&self.config)
            .into_iter()
            .zip(&self.weights)
            .map(source_of)
            .collect()
    }

    /// The model as the plan verifier takes it.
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
            codecs: codec_specs(),
        })
    }
}

/// The number formats a plan of the model may store values in.
fn codec_specs() -> Vec<RegisteredSpecWire> {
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

/// The model of a configuration.
pub(crate) fn read_model(config: &mut ConfigReader) -> Result<Gemma3Model, ModelError> {
    Gemma3Model::new(Gemma3Config::read(config)?).map_err(refused)
}

fn refused(e: String) -> ModelError {
    ModelError::Unsupported(e, ConfigValue::Null)
}

/// **The model family Gemma 3.** Its layers with a sliding window read only the last steps
/// ([`Sight::Window`]). It is tested against the published code. The application `mi210-gemma3`
/// serves it.
pub struct Gemma3Window;

impl ModelSpec for Gemma3Window {
    fn name(&self) -> &'static str {
        "Gemma 3"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["gemma3", "gemma3_text"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        read_model(config)?.reference().map_err(refused)
    }
}

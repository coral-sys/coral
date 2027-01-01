//! The reference graph of Gemma 3's picture part: one picture in, the rows for its positions in the
//! text out. It is a step of its own, whose one input leaf is the picture.
//!
//! Written against `modeling_siglip.py` and `Gemma3MultiModalProjector` of `modeling_gemma3.py` of
//! Hugging Face transformers 5.12.1. In order: the picture's bytes as numbers from -1 to 1, a
//! product for each patch, a learned position for each, the encoder's layers (each norm before its
//! part, each part added to what it read), a last norm, the mean over square blocks of patches, a
//! norm and a product to the text's width. The rows are not multiplied by the factor that the
//! text's embedded tokens get: the authors insert them after that multiplication.
//!
//! Every patch attends to every patch. Every product but the last has a bias, which has nodes of
//! its own: the product, the bias once for each row, their sum.
use crate::graph::gemma_ops::RMS_NORM_PLUS_ONE;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::halves::DeviceOpRowSplit;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{LeafCodecWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{elements, ops, CheckpointTensor};

/// The ops that the picture encoder has and the text model has not.
pub mod vision_ops {
    /// `(a x - b) / d`. Words `[length, a, b, d, format]`.
    pub const AFFINE: &str = "coral/affine";
    /// The middle two of four axes exchanged. Words `[a, b, c, d]`: `a` x `b` x `c` x `d` numbers
    /// in, `a` x `c` x `b` x `d` out.
    pub const SWAP_AXES: &str = "coral/swap-axes";
    /// Normalization by mean and variance, then a weight and a bias. Words
    /// `[rows, width, eps numerator, eps denominator, format]`.
    pub const LAYER_NORM: &str = "coral/layer-norm";
    /// The GELU by `tanh`. Words `[length, format]`.
    pub const GELU_TANH: &str = "coral/gelu-tanh";
    /// The mean of the rows of each group. Words `[groups, rows a group, width, format]`.
    pub const MEAN_ROWS: &str = "coral/mean-rows";
    /// Some rows of an attention in which every position attends to every position. Words `[rows,
    /// places, heads, key heads, numbers a head, format]`.
    pub const ATTENTION_ROWS: &str = "coral/attention-rows";
}

/// How several GPUs compute a picture's rows together, each a run of the patches. A bias is
/// repeated once for each patch, and the positions are a weight with a row for each patch.
pub const BY_PATCHES: [DeviceOpRowSplit; 6] = [
    DeviceOpRowSplit::of(ops::MATMUL, &[0], 0),
    DeviceOpRowSplit::of(ops::REPEAT_SLICE, &[], 3),
    DeviceOpRowSplit::of(ops::ADD, &[0, 1], 0),
    DeviceOpRowSplit::of(vision_ops::LAYER_NORM, &[0], 0),
    DeviceOpRowSplit::of(vision_ops::GELU_TANH, &[0], 0),
    // Every patch attends to all of them, so a GPU reads the keys and values whole.
    DeviceOpRowSplit {
        op: ops::ATTENTION,
        sliced_inputs: &[0],
        count_word: 0,
        part_op: Some((vision_ops::ATTENTION_ROWS, &[0, 1, 2, 3, 7])),
    },
];

/// The input slot of the picture: its bytes, channel by channel, each row by row.
pub const PICTURE: u64 = 3;

/// What a byte `x` of the picture becomes: `(x / 255 - 0.5) / 0.5`, as `(a x - b) / d`. The numbers
/// are those of the checkpoint's `preprocessor_config.json` (`rescale_factor`, `image_mean`,
/// `image_std`), which `config.json` does not repeat.
pub const PIXEL: [u64; 3] = [2, 255, 255];

/// The checkpoint tensors of one layer.
const LAYER_TENSORS: usize = 16;

/// The sizes and settings of the picture part.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VisionConfig {
    /// `vision_config.num_hidden_layers`.
    pub layers: u64,
    /// `vision_config.hidden_size`.
    pub hidden: u64,
    /// `vision_config.intermediate_size`.
    pub ffn_dim: u64,
    /// `vision_config.num_attention_heads`.
    pub heads: u64,
    /// `vision_config.num_channels`.
    pub channels: u64,
    /// `vision_config.image_size`: rows, and columns, of the picture.
    pub image: u64,
    /// `vision_config.patch_size`: rows, and columns, of a patch.
    pub patch: u64,
    /// The root of `mm_tokens_per_image`: the positions that the picture has in the text along each
    /// side.
    pub tokens_per_side: u64,
    /// `vision_config.layer_norm_eps` as a fraction `(numerator, denominator)`: of every norm here,
    /// the projector's too.
    pub eps: (u64, u64),
    /// `text_config.hidden_size`: the width of the rows that come out.
    pub text_hidden: u64,
    /// `vision_config.torch_dtype` as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
}

impl VisionConfig {
    /// Patches a side.
    pub fn grid(&self) -> u64 {
        self.image / self.patch
    }

    /// Patches of the picture.
    pub fn patches(&self) -> u64 {
        self.grid() * self.grid()
    }

    /// Patches a side of a block, from which one position in the text is made.
    pub fn block(&self) -> u64 {
        self.grid() / self.tokens_per_side
    }

    /// Positions that the picture gets in the text.
    pub fn places(&self) -> u64 {
        self.tokens_per_side * self.tokens_per_side
    }

    /// Elements of the picture, over all channels.
    pub fn pixels(&self) -> u64 {
        self.channels * self.image * self.image
    }

    /// Elements of a patch, over all channels.
    pub fn patch_numbers(&self) -> u64 {
        self.channels * self.patch * self.patch
    }

    /// The picture part of `config`, the `config.json` of a model with images. A setting that the
    /// graph does not compute is refused by name.
    pub fn read(config: &mut ConfigReader) -> Result<VisionConfig, ModelError> {
        let text = |s: &str| ConfigValue::Text(s.to_string());
        let refused =
            |key: &str, n: u64| ModelError::Unsupported(key.into(), ConfigValue::Int(n as i64));
        let of = |k: &str| format!("vision_config.{k}");
        config.expect("model_type", &[text("gemma3")])?;
        config.expect(&of("model_type"), &[text("siglip_vision_model")])?;
        config.expect(&of("hidden_act"), &[text("gelu_pytorch_tanh")])?;
        config.expect(
            &of("attention_dropout"),
            &[ConfigValue::Real(0.0), ConfigValue::Int(0)],
        )?;
        // The model reads the last layer's rows, never the output of a pooling head.
        config.expect(&of("vision_use_head"), &[ConfigValue::Bool(false)])?;
        let positive = |config: &mut ConfigReader, key: &str| match config.size(key)? {
            0 => Err(refused(key, 0)),
            n => Ok(n),
        };
        let format = match config.get(&of("torch_dtype")).cloned() {
            Some(ConfigValue::Text(t)) if t == "bfloat16" => 0,
            Some(ConfigValue::Text(t)) if t == "float32" => 1,
            Some(v) => return Err(ModelError::Unsupported(of("torch_dtype"), v)),
            None => return Err(ModelError::Missing(of("torch_dtype"))),
        };
        let places = positive(config, "mm_tokens_per_image")?;
        let side = places.isqrt();
        if side * side != places {
            return Err(refused("mm_tokens_per_image", places));
        }
        let c = VisionConfig {
            layers: positive(config, &of("num_hidden_layers"))?,
            hidden: positive(config, &of("hidden_size"))?,
            ffn_dim: positive(config, &of("intermediate_size"))?,
            heads: positive(config, &of("num_attention_heads"))?,
            channels: positive(config, &of("num_channels"))?,
            image: positive(config, &of("image_size"))?,
            patch: positive(config, &of("patch_size"))?,
            tokens_per_side: side,
            eps: config.fraction(&of("layer_norm_eps"))?,
            text_hidden: positive(config, "text_config.hidden_size")?,
            format,
        };
        if !c.hidden.is_multiple_of(c.heads) {
            return Err(refused(&of("num_attention_heads"), c.heads));
        }
        if !c.image.is_multiple_of(c.patch) {
            return Err(refused(&of("patch_size"), c.patch));
        }
        if !c.grid().is_multiple_of(c.tokens_per_side) {
            return Err(refused("mm_tokens_per_image", places));
        }
        Ok(c)
    }
}

/// Every tensor the graph reads, with its shape as stored, in weight-leaf order.
pub fn tensors(c: &VisionConfig) -> Vec<CheckpointTensor> {
    let (h, f) = (c.hidden, c.ffn_dim);
    let tensor = |name: String, shape: &[u64]| CheckpointTensor {
        name,
        shape: shape.to_vec(),
    };
    let tower = |name: &str| format!("vision_tower.vision_model.{name}");
    let mut w = vec![
        tensor(
            tower("embeddings.patch_embedding.weight"),
            &[h, c.channels, c.patch, c.patch],
        ),
        tensor(tower("embeddings.patch_embedding.bias"), &[h]),
        tensor(
            tower("embeddings.position_embedding.weight"),
            &[c.patches(), h],
        ),
    ];
    for l in 0..c.layers {
        let of: [(&str, &[u64]); LAYER_TENSORS] = [
            ("layer_norm1.weight", &[h]),
            ("layer_norm1.bias", &[h]),
            ("self_attn.q_proj.weight", &[h, h]),
            ("self_attn.q_proj.bias", &[h]),
            ("self_attn.k_proj.weight", &[h, h]),
            ("self_attn.k_proj.bias", &[h]),
            ("self_attn.v_proj.weight", &[h, h]),
            ("self_attn.v_proj.bias", &[h]),
            ("self_attn.out_proj.weight", &[h, h]),
            ("self_attn.out_proj.bias", &[h]),
            ("layer_norm2.weight", &[h]),
            ("layer_norm2.bias", &[h]),
            ("mlp.fc1.weight", &[f, h]),
            ("mlp.fc1.bias", &[f]),
            ("mlp.fc2.weight", &[h, f]),
            ("mlp.fc2.bias", &[h]),
        ];
        w.extend(
            of.map(|(role, shape)| tensor(tower(&format!("encoder.layers.{l}.{role}")), shape)),
        );
    }
    w.push(tensor(tower("post_layernorm.weight"), &[h]));
    w.push(tensor(tower("post_layernorm.bias"), &[h]));
    w.push(tensor(
        "multi_modal_projector.mm_soft_emb_norm.weight".into(),
        &[h],
    ));
    // The one product whose weight is stored with a row for each element that it reads.
    w.push(tensor(
        "multi_modal_projector.mm_input_projection_weight".into(),
        &[h, c.text_hidden],
    ));
    w
}

/// A product and its bias.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Biased {
    /// The product alone.
    pub product: NodeIxWire,
    /// The bias, once for each row.
    pub bias: NodeIxWire,
    /// Their sum, which is what the next operator reads.
    pub sum: NodeIxWire,
}

/// The nodes of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VisionLayer {
    /// `layer_norm1`.
    pub norm_attn: NodeIxWire,
    /// q, k and v.
    pub qkv: [Biased; 3],
    /// The attention output.
    pub attention: NodeIxWire,
    /// `out_proj`.
    pub out: Biased,
    /// The residual after attention.
    pub sum_attn: NodeIxWire,
    /// `layer_norm2`.
    pub norm_ffn: NodeIxWire,
    /// `fc1`.
    pub fc1: Biased,
    /// The activation.
    pub act: NodeIxWire,
    /// `fc2`.
    pub fc2: Biased,
    /// The residual after the feed-forward block.
    pub sum_ffn: NodeIxWire,
}

/// The nodes of the picture part.
#[derive(Clone, Debug)]
pub struct Vision {
    /// The configuration.
    pub config: VisionConfig,
    /// The leaf that holds the picture.
    pub picture: NodeIxWire,
    /// The tensors, in [`tensors`] order.
    pub weights: Vec<NodeIxWire>,
    /// The picture as numbers from -1 to 1.
    pub scaled: NodeIxWire,
    /// The rows of patches one after another, each with all its channels.
    pub rows_apart: NodeIxWire,
    /// A row for each patch: its numbers by channel, row and column.
    pub patches: NodeIxWire,
    /// `patch_embedding`.
    pub patch_out: Biased,
    /// The patches with their positions.
    pub embedded: NodeIxWire,
    /// Each layer's nodes.
    pub layers: Vec<VisionLayer>,
    /// `post_layernorm`.
    pub norm_out: NodeIxWire,
    /// The patches of each block one after another.
    pub blocks: NodeIxWire,
    /// The mean of each block.
    pub pooled: NodeIxWire,
    /// `mm_soft_emb_norm`.
    pub normed: NodeIxWire,
    /// The projection's weight, with a row for each element that comes out.
    pub projection: NodeIxWire,
    /// **What comes out**: a row of the text's width for each position of the picture.
    pub rows: NodeIxWire,
}

fn now(n: NodeIxWire) -> (NodeIxWire, Reach) {
    (n, Reach::Now)
}

impl Vision {
    /// The graph of the picture part alone.
    pub fn alone(c: VisionConfig) -> Result<(ModelGraph, Vision), String> {
        let mut g = ModelGraph::default();
        let v = Vision::add_to(&mut g, c, 0)?;
        Ok((g, v))
    }

    /// The picture part as further nodes of `g`, its first tensor the model's weight number
    /// `first_weight`.
    pub fn add_to(
        g: &mut ModelGraph,
        c: VisionConfig,
        first_weight: u64,
    ) -> Result<Vision, String> {
        let (h, p, f) = (c.hidden, c.patches(), c.format);
        let (grid, block) = (c.grid(), c.block());

        let leaf = g.op_index(ops::INPUT, &[PICTURE], Kind::ClientInput)?;
        let picture = g.node(leaf, &[], c.pixels())?;
        let mut weights = vec![];
        for (i, t) in (first_weight..).zip(tensors(&c)) {
            let n = elements(&t.shape);
            let r = g.op_index(ops::WEIGHT, &[i, n], Kind::Weight)?;
            weights.push(g.node(r, &[], n)?);
        }

        let add_op =
            |g: &mut ModelGraph, id: &str, words: &[u64]| g.op_index(id, words, Kind::Continuous);
        // `x`, a row of `inn` numbers for each patch, times a weight of `out` rows, and the sum
        // with its bias.
        let biased = |g: &mut ModelGraph,
                      x: NodeIxWire,
                      weight: usize,
                      out: u64,
                      inn: u64|
         -> Result<Biased, String> {
            let product_r = add_op(g, ops::MATMUL, &[p, out, inn, f])?;
            let bias_r = add_op(g, ops::REPEAT_SLICE, &[out, 0, out, p])?;
            let sum_r = add_op(g, ops::ADD, &[p * out, 2, f])?;
            let product = g.node(product_r, &[now(x), now(weights[weight])], p * out)?;
            let bias = g.node(bias_r, &[now(weights[weight + 1])], p * out)?;
            let sum = g.node(sum_r, &[now(product), now(bias)], p * out)?;
            Ok(Biased { product, bias, sum })
        };

        let [a, b, d] = PIXEL;
        let scale_r = add_op(g, vision_ops::AFFINE, &[c.pixels(), a, b, d, f])?;
        let scaled = g.node(scale_r, &[now(picture)], c.pixels())?;
        // Channel, row of patches, row in the patch and column become row of patches, channel, row
        // in the patch and column. Then channel and row in the patch change places with the column
        // of patches.
        let apart_r = add_op(
            g,
            vision_ops::SWAP_AXES,
            &[1, c.channels, grid, c.patch * c.image],
        )?;
        let rows_apart = g.node(apart_r, &[now(scaled)], c.pixels())?;
        let patches_r = add_op(
            g,
            vision_ops::SWAP_AXES,
            &[grid, c.channels * c.patch, grid, c.patch],
        )?;
        let patches = g.node(patches_r, &[now(rows_apart)], c.pixels())?;
        let patch_out = biased(g, patches, 0, h, c.patch_numbers())?;
        let add_r = add_op(g, ops::ADD, &[p * h, 2, f])?;
        let embedded = g.node(add_r, &[now(patch_out.sum), now(weights[2])], p * h)?;

        let norm_r = add_op(g, vision_ops::LAYER_NORM, &[p, h, c.eps.0, c.eps.1, f])?;
        // Mask 0: every patch sees every patch. The scores are divided by the root of the head's
        // size.
        let attend_r = add_op(
            g,
            ops::ATTENTION,
            &[p, c.heads, c.heads, h / c.heads, 0, 0, 0, f],
        )?;
        let gelu_r = add_op(g, vision_ops::GELU_TANH, &[p * c.ffn_dim, f])?;
        let mut x = embedded;
        let mut layers = vec![];
        for l in 0..c.layers as usize {
            let at = |k: usize| 3 + LAYER_TENSORS * l + k;
            let w = |k: usize| now(weights[at(k)]);
            let norm_attn = g.node(norm_r, &[now(x), w(0), w(1)], p * h)?;
            let q = biased(g, norm_attn, at(2), h, h)?;
            let k = biased(g, norm_attn, at(4), h, h)?;
            let v = biased(g, norm_attn, at(6), h, h)?;
            let attention = g.node(attend_r, &[now(q.sum), now(k.sum), now(v.sum)], p * h)?;
            let out = biased(g, attention, at(8), h, h)?;
            let sum_attn = g.node(add_r, &[now(x), now(out.sum)], p * h)?;
            let norm_ffn = g.node(norm_r, &[now(sum_attn), w(10), w(11)], p * h)?;
            let fc1 = biased(g, norm_ffn, at(12), c.ffn_dim, h)?;
            let act = g.node(gelu_r, &[now(fc1.sum)], p * c.ffn_dim)?;
            let fc2 = biased(g, act, at(14), h, c.ffn_dim)?;
            let sum_ffn = g.node(add_r, &[now(sum_attn), now(fc2.sum)], p * h)?;
            x = sum_ffn;
            layers.push(VisionLayer {
                norm_attn,
                qkv: [q, k, v],
                attention,
                out,
                sum_attn,
                norm_ffn,
                fc1,
                act,
                fc2,
                sum_ffn,
            });
        }
        let last = 3 + LAYER_TENSORS * c.layers as usize;
        let w = |k: usize| now(weights[last + k]);
        let norm_out = g.node(norm_r, &[now(x), w(0), w(1)], p * h)?;

        // Row of blocks, row in the block, column of blocks, column in the block: the middle two
        // change places.
        let blocks_r = add_op(
            g,
            vision_ops::SWAP_AXES,
            &[c.tokens_per_side, block, c.tokens_per_side, block * h],
        )?;
        let blocks = g.node(blocks_r, &[now(norm_out)], p * h)?;
        let mean_r = add_op(g, vision_ops::MEAN_ROWS, &[c.places(), block * block, h, f])?;
        let pooled = g.node(mean_r, &[now(blocks)], c.places() * h)?;
        let soft_r = add_op(g, RMS_NORM_PLUS_ONE, &[c.places(), h, c.eps.0, c.eps.1, f])?;
        let normed = g.node(soft_r, &[now(pooled), w(2)], c.places() * h)?;
        let t = c.text_hidden;
        let turn_r = add_op(g, vision_ops::SWAP_AXES, &[1, h, t, 1])?;
        let projection = g.node(turn_r, &[w(3)], h * t)?;
        let rows_r = add_op(g, ops::MATMUL, &[c.places(), t, h, f])?;
        let rows = g.node(rows_r, &[now(normed), now(projection)], c.places() * t)?;
        Ok(Vision {
            config: c,
            picture,
            weights,
            scaled,
            rows_apart,
            patches,
            patch_out,
            embedded,
            layers,
            norm_out,
            blocks,
            pooled,
            normed,
            projection,
            rows,
        })
    }

    /// The nodes that cut the picture into patches. One GPU computes them for all patches, because
    /// the numbers of one patch are not contiguous in the picture.
    pub fn before_the_patches(&self) -> [NodeIxWire; 3] {
        [self.scaled, self.rows_apart, self.patches]
    }

    /// The nodes of which each GPU computes its own patches ([`BY_PATCHES`]): all from the first
    /// product to the last norm, except the keys and the values. Every GPU computes those for all
    /// patches from the norm's rows, which are fewer numbers than the keys and values together.
    pub fn by_patches(&self) -> Vec<NodeIxWire> {
        let of = |b: &Biased| [b.product, b.bias, b.sum];
        let mut all = of(&self.patch_out).to_vec();
        all.push(self.embedded);
        for l in &self.layers {
            all.push(l.norm_attn);
            all.extend(of(&l.qkv[0]));
            all.push(l.attention);
            all.extend(of(&l.out));
            all.extend([l.sum_attn, l.norm_ffn]);
            all.extend(of(&l.fc1));
            all.push(l.act);
            all.extend(of(&l.fc2));
            all.push(l.sum_ffn);
        }
        all.push(self.norm_out);
        all
    }

    /// Those of [`Vision::by_patches`], and with them the keys and the values, for a card whose
    /// parts give each other these two, behind their bias, and not the norm before them.
    pub fn by_patches_with_keys_and_values(&self) -> Vec<NodeIxWire> {
        let mut all = self.by_patches();
        let of = self.layers.iter().flat_map(|l| &l.qkv[1..]);
        all.extend(of.flat_map(|b| [b.product, b.bias, b.sum]));
        all.sort_unstable();
        all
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
            codec: format_row(codec),
            scales: None,
        };
        tensors(&self.config)
            .into_iter()
            .zip(&self.weights)
            .map(source_of)
            .collect()
    }

    /// How the picture's leaf is read: one byte per element.
    pub fn leaf_codec(&self) -> LeafCodecWire {
        LeafCodecWire {
            node: self.picture,
            codec: format_row("coral/u8"),
        }
    }
}

/// A number format without words.
fn format_row(id: &str) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.to_string(),
        attributes: vec![],
    }
}

#[cfg(test)]
mod tests;

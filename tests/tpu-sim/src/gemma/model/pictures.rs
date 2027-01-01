//! **The same program for prompts with pictures** ([`WordProgram::told_with`]): the picture part of
//! Gemma 3, written out from what the authors' code does, and rows of a picture that see one
//! another. It shares no code with the graph, the emitter or the simulated chips. Held against the
//! published code's own answers with the published tiny model (`tests/gemma_picture_words.rs`).
//!
//! The small Gemma's picture part is made up here too: pictures of 16 x 16, 16 patches, 2 layers,
//! and 4 rows of a picture in the text, as many as a page has places.
use super::{drawn, gelu, weights, Numbers, WordProgram, SMALL};
use crate::model::{SmallTensor, WordsTold};
use std::collections::BTreeMap;

/// The sizes of a picture part, by the names of its `vision_config`.
#[derive(Clone, Copy, Debug)]
pub struct VisionSizes {
    /// `num_hidden_layers`.
    pub layers: usize,
    /// `hidden_size`.
    pub width: usize,
    /// `num_attention_heads`.
    pub heads: usize,
    /// `num_channels`.
    pub channels: usize,
    /// `image_size`: rows, and columns.
    pub image: usize,
    /// `patch_size`: rows, and columns.
    pub patch: usize,
    /// `layer_norm_eps`.
    pub eps: f64,
    /// The root of `mm_tokens_per_image`.
    pub side: usize,
}

/// The small Gemma's.
pub const SMALL_VISION: VisionSizes = VisionSizes {
    layers: 2,
    width: 16,
    heads: 2,
    channels: 3,
    image: 16,
    patch: 4,
    eps: 1e-6,
    side: 2,
};
/// The rows of a picture in the text.
pub const ROWS: usize = SMALL_VISION.side * SMALL_VISION.side;
/// The numbers of the picture part's inner rows.
const INNER: usize = 32;
/// The bytes of a picture, channel by channel and each row by row.
pub const BYTES: usize = SMALL_VISION.channels * SMALL_VISION.image * SMALL_VISION.image;

/// **What a row of a picture sees in a layer with a window.** The rows of a picture always see one
/// another, and a layer of the other kind has no such bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sees {
    /// As the authors' mask says: the last `window` places from the row itself back, and its
    /// picture.
    AsPublished,
    /// **A wrong mask, for the tests alone: no kernel, contract or program of this tree has it.**
    /// The last `window` places from the END of its picture back, as a kernel would count that
    /// knows a row's length alone. A picture's first rows lose their oldest places then, as many as
    /// rows stand behind them in the picture, if so much stands before it. The target's kernel
    /// counts from the row's own place (`attend_runs_read` of
    /// `tools/tpubuild/kernels/attention/kernel.py`), and its contract asks that of every step
    /// (`low` of `coral_kernel_contract_parts::attention_group`). The published chats tell this
    /// mask from the authors' (`the_published_chats_have_the_published_tokens`).
    FromThePicturesEnd,
}

impl Sees {
    /// The first place that the row at `place` sees, in a group of the places `first..end` that see
    /// one another.
    pub(super) fn from(self, place: usize, (first, end): (usize, usize), window: usize) -> usize {
        match self {
            Sees::AsPublished => (place + 1).saturating_sub(window).min(first),
            Sees::FromThePicturesEnd => end.saturating_sub(window),
        }
    }
}

/// A part of a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// A word.
    Word(u32),
    /// All rows of the picture of this number.
    Picture(usize),
}

/// The configuration of the small Gemma with pictures: [`super::CONFIG`] with a small picture part.
#[must_use]
pub fn config() -> String {
    let v = SMALL_VISION;
    let (before, _) = super::CONFIG
        .split_once(r#""vision_config":"#)
        .expect("a picture part");
    let before = before.replace(
        r#""mm_tokens_per_image":256"#,
        &format!(r#""mm_tokens_per_image":{ROWS}"#),
    );
    format!(
        r#"{before}"vision_config":{{"model_type":"siglip_vision_model","hidden_act":"gelu_pytorch_tanh","num_hidden_layers":{},"hidden_size":{},"intermediate_size":{INNER},"num_attention_heads":{},"num_channels":{},"image_size":{},"patch_size":{},"layer_norm_eps":1e-06,"attention_dropout":0.0,"vision_use_head":false,"torch_dtype":"bfloat16"}}}}"#,
        v.layers, v.width, v.heads, v.channels, v.image, v.patch
    )
}

/// The checkpoint of the small Gemma with pictures: the text's tensors, and behind them the picture
/// part's.
#[must_use]
pub fn weights_with_pictures() -> Vec<SmallTensor> {
    let (v, d) = (SMALL_VISION, SMALL_VISION.width);
    let patches = (v.image / v.patch).pow(2);
    let tower = |name: &str| format!("vision_tower.vision_model.{name}");
    let mut of: Vec<(String, Vec<usize>)> = vec![
        (
            tower("embeddings.patch_embedding.weight"),
            vec![d, v.channels, v.patch, v.patch],
        ),
        (tower("embeddings.patch_embedding.bias"), vec![d]),
        (
            tower("embeddings.position_embedding.weight"),
            vec![patches, d],
        ),
    ];
    for l in 0..v.layers {
        let layer = [
            ("layer_norm1.weight", vec![d]),
            ("layer_norm1.bias", vec![d]),
            ("self_attn.q_proj.weight", vec![d, d]),
            ("self_attn.q_proj.bias", vec![d]),
            ("self_attn.k_proj.weight", vec![d, d]),
            ("self_attn.k_proj.bias", vec![d]),
            ("self_attn.v_proj.weight", vec![d, d]),
            ("self_attn.v_proj.bias", vec![d]),
            ("self_attn.out_proj.weight", vec![d, d]),
            ("self_attn.out_proj.bias", vec![d]),
            ("layer_norm2.weight", vec![d]),
            ("layer_norm2.bias", vec![d]),
            ("mlp.fc1.weight", vec![INNER, d]),
            ("mlp.fc1.bias", vec![INNER]),
            ("mlp.fc2.weight", vec![d, INNER]),
            ("mlp.fc2.bias", vec![d]),
        ];
        let named =
            layer.map(|(name, shape)| (tower(&format!("encoder.layers.{l}.{name}")), shape));
        of.extend(named);
    }
    of.push((tower("post_layernorm.weight"), vec![d]));
    of.push((tower("post_layernorm.bias"), vec![d]));
    let projector = |name: &str| format!("multi_modal_projector.{name}");
    of.push((projector("mm_soft_emb_norm.weight"), vec![d]));
    of.push((
        projector("mm_input_projection_weight"),
        vec![d, SMALL.width],
    ));
    let made = (1_000..).zip(of).map(|(n, (name, shape))| {
        let count = shape.iter().product::<usize>() as u64;
        // A layer norm's weight is a factor, about 1.
        let factor = name.contains("norm") && !name.contains("soft") && name.ends_with("weight");
        let number = |i| f32::from(u8::from(factor)) + 0.25 * drawn(n, i);
        SmallTensor {
            numbers: (0..count).map(number).collect(),
            shape: shape.iter().map(|s| *s as u64).collect(),
            name,
        }
    });
    weights().into_iter().chain(made).collect()
}

/// The bytes of a made-up picture.
#[must_use]
pub fn picture(seed: u64) -> Vec<u8> {
    let byte = |i: u64| ((drawn(9_000 + seed, i) + 1.0) * 127.0) as u8;
    (0..BYTES as u64).map(byte).collect()
}

/// The small Gemma with pictures as a program of its own.
#[must_use]
pub fn small(rounds: bool, sees: Sees) -> WordProgram {
    let tensors = weights_with_pictures().into_iter().map(|t| {
        let numbers = t.numbers.into_iter().map(f64::from).collect();
        (t.name, numbers)
    });
    WordProgram::of(SMALL, Some(SMALL_VISION), tensors.collect(), rounds).with_pictures_seeing(sees)
}

impl WordProgram {
    /// The same whose pictures' rows see what `sees` says.
    #[must_use]
    pub fn with_pictures_seeing(self, sees: Sees) -> Self {
        WordProgram { sees, ..self }
    }

    /// The `n` words that follow `prompt`, whose pictures are of `pictures`.
    ///
    /// # Panics
    /// The prompt has no part, or a picture that is not there.
    #[must_use]
    pub fn told_with(&self, prompt: &[Part], pictures: &[Vec<u8>], n: usize) -> WordsTold {
        let mut past = self.nothing_yet();
        let mut rows_of = BTreeMap::new();
        let mut h = None;
        for part in prompt {
            h = match part {
                Part::Word(word) => Some(self.after(*word, &mut past)),
                Part::Picture(k) => {
                    let rows = rows_of
                        .entry(*k)
                        .or_insert_with(|| self.rows_of(&pictures[*k]));
                    self.through(rows.clone(), &mut past).pop()
                }
            };
        }
        self.goes_on(h.expect("a prompt has a part"), &mut past, n)
    }

    /// `x` times the weight `name`, and its bias.
    fn biased(&self, name: &str, x: &[f64]) -> Numbers {
        let product = self.times(&format!("{name}.weight"), x);
        self.sum(&product, &self.tensors[&format!("{name}.bias")])
    }

    /// `x` less its mean and over its deviation, times a weight, and a bias.
    fn layer_normed(&self, name: &str, x: &[f64], eps: f64) -> Numbers {
        let of = |what: &str| &self.tensors[&format!("{name}.{what}")];
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let deviation = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n + eps).sqrt();
        let one = |((v, w), b): ((&f64, &f64), &f64)| (v - mean) / deviation * w + b;
        self.kept(
            x.iter()
                .zip(of("weight"))
                .zip(of("bias"))
                .map(one)
                .collect(),
        )
    }

    /// **The rows of the text's width that stand for a picture**, in the order of its places.
    ///
    /// # Panics
    /// The model has no picture part, or the picture another size.
    #[must_use]
    pub fn rows_of(&self, bytes: &[u8]) -> Vec<Numbers> {
        let v = self.vision.expect("a model with pictures");
        let (image, patch, d) = (v.image, v.patch, v.width);
        assert_eq!(bytes.len(), v.channels * image * image, "a picture's bytes");
        let tower = |name: &str| format!("vision_tower.vision_model.{name}");
        // A byte becomes a number from -1 to 1.
        let pixels = bytes.iter().map(|b| (2.0 * f64::from(*b) - 255.0) / 255.0);
        let pixels = self.kept(pixels.collect());
        let grid = image / patch;
        let of_patch = |at: usize| -> Numbers {
            let (row, column) = (at / grid * patch, at % grid * patch);
            let places = (0..v.channels * patch * patch).map(|i| {
                let (c, y, x) = (i / patch / patch, i / patch % patch, i % patch);
                pixels[(c * image + row + y) * image + column + x]
            });
            places.collect()
        };
        let positions = &self.tensors[&tower("embeddings.position_embedding.weight")];
        let mut h: Vec<Numbers> = (0..grid * grid)
            .map(|at| {
                let row = self.biased(&tower("embeddings.patch_embedding"), &of_patch(at));
                self.sum(&row, &positions[at * d..][..d])
            })
            .collect();
        for l in 0..v.layers {
            let of = |name: &str| tower(&format!("encoder.layers.{l}.{name}"));
            let x: Vec<Numbers> = h
                .iter()
                .map(|h| self.layer_normed(&of("layer_norm1"), h, v.eps))
                .collect();
            let by = |name: &str| -> Vec<Numbers> {
                x.iter().map(|x| self.biased(&of(name), x)).collect()
            };
            let [q, k, values] =
                ["q_proj", "k_proj", "v_proj"].map(|n| by(&format!("self_attn.{n}")));
            for (h, q) in h.iter_mut().zip(&q) {
                let seen = self.every_patch(q, &k, &values, d / v.heads);
                let r = self.sum(h, &self.biased(&of("self_attn.out_proj"), &seen));
                let m = self.layer_normed(&of("layer_norm2"), &r, v.eps);
                let act = self.biased(&of("mlp.fc1"), &m).into_iter().map(gelu);
                let act = self.kept(act.collect());
                *h = self.sum(&r, &self.biased(&of("mlp.fc2"), &act));
            }
        }
        let last: Vec<Numbers> = h
            .iter()
            .map(|h| self.layer_normed(&tower("post_layernorm"), h, v.eps))
            .collect();
        // The mean over a square block of patches for each place, a norm, and the product with a
        // weight that is stored with a row for each number that it reads.
        let block = grid / v.side;
        let projection = &self.tensors["multi_modal_projector.mm_input_projection_weight"];
        let soft = &self.tensors["multi_modal_projector.mm_soft_emb_norm.weight"];
        let width = projection.len() / d;
        (0..v.side * v.side)
            .map(|at| {
                let (top, left) = (at / v.side * block, at % v.side * block);
                let of_block: Vec<&Numbers> = (0..block * block)
                    .map(|i| &last[(top + i / block) * grid + left + i % block])
                    .collect();
                let mean = (0..d).map(|j| {
                    of_block.iter().map(|row| row[j]).sum::<f64>() / of_block.len() as f64
                });
                let mean = self.kept(mean.collect());
                let square = mean.iter().map(|x| x * x).sum::<f64>() / d as f64;
                let root = (square + v.eps).sqrt();
                let normed = mean.iter().zip(soft).map(|(x, w)| x / root * (1.0 + w));
                let normed = self.kept(normed.collect());
                let out = (0..width).map(|j| {
                    let each = normed.iter().enumerate();
                    each.map(|(i, x)| x * projection[i * width + j])
                        .sum::<f64>()
                });
                self.kept(out.collect())
            })
            .collect()
    }

    /// Every head of `head` numbers of `q` over the keys and values of all patches.
    fn every_patch(&self, q: &[f64], k: &[Numbers], values: &[Numbers], head: usize) -> Numbers {
        let mut out = vec![];
        for (h, q) in q.chunks(head).enumerate() {
            let at = h * head;
            let dot = |k: &Numbers| q.iter().zip(&k[at..]).map(|(a, b)| a * b).sum::<f64>();
            let scores: Numbers = k.iter().map(|k| dot(k) / (head as f64).sqrt()).collect();
            let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Numbers = scores.iter().map(|s| (s - most).exp()).collect();
            let total: f64 = e.iter().sum();
            out.extend((0..head).map(|i| {
                let each = e.iter().zip(values);
                each.map(|(e, v)| e / total * v[at + i]).sum::<f64>()
            }));
        }
        self.kept(out)
    }
}

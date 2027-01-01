//! The small Gemma's checkpoint, whose numbers a formula gives, and its words by a separate program
//! ([`WordProgram`]). As [`crate::model`]'s for the small Llama it knows no page, step, chip or
//! plan and shares no code with the emitter: it goes through a text word by word and keeps the keys
//! and values of every place. A layer with a window looks at the last places alone.
use super::two_windows::SHORT_LAYER;
use crate::model::{to_bf16, SmallTensor, WordsTold};
use std::collections::BTreeMap;

pub mod pictures;
use pictures::{Sees, VisionSizes};

/// The model's configuration: the published one of Gemma 3 27B with small numbers.
pub const CONFIG: &str = r#"{"torch_dtype":"bfloat16","model_type":"gemma3","mm_tokens_per_image":256,"eos_token_id":255,"text_config":{"model_type":"gemma3_text","hidden_activation":"gelu_pytorch_tanh","num_hidden_layers":7,"sliding_window_pattern":3,"sliding_window":16,"hidden_size":64,"intermediate_size":128,"num_attention_heads":32,"num_key_value_heads":16,"head_dim":8,"query_pre_attn_scalar":10,"vocab_size":256,"max_position_embeddings":128,"rms_norm_eps":1e-06,"rope_theta":1000000.0,"rope_local_base_freq":10000.0,"rope_scaling":{"factor":8.0,"rope_type":"linear"},"attention_bias":false,"attn_logit_softcapping":null,"final_logit_softcapping":null,"torch_dtype":"bfloat16"},"vision_config":{"model_type":"siglip_vision_model","hidden_act":"gelu_pytorch_tanh","num_hidden_layers":27,"hidden_size":1152,"intermediate_size":4304,"num_attention_heads":16,"num_channels":3,"image_size":896,"patch_size":14,"layer_norm_eps":1e-06,"vision_use_head":false,"torch_dtype":"bfloat16"}}"#;

const LAYERS: usize = 7;
/// Every third layer sees the whole text.
const PATTERN: usize = 3;
/// The places that the other layers see.
pub const WINDOW: usize = 16;
const WIDTH: usize = 64;
const INNER: usize = 128;
const HEAD: usize = 8;
const HEADS: usize = 32;
const KV_HEADS: usize = 16;
const DIVISOR: f64 = 10.0;
/// The words of the model.
pub const VOCAB: usize = 256;

const PREFIX: &str = "language_model.model";

/// Number `i` of tensor `n`, from -1 to 1 in steps of a sixteenth, by a formula.
fn drawn(n: u64, i: u64) -> f32 {
    let mut x = ((n + 77) << 32 | i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x % 33) as f32 - 16.0) / 16.0
}

/// The checkpoint's tensors. A norm has its distance from 1.
#[must_use]
pub fn weights() -> Vec<SmallTensor> {
    let mut of: Vec<(String, Vec<usize>)> =
        vec![(format!("{PREFIX}.embed_tokens.weight"), vec![VOCAB, WIDTH])];
    for l in 0..LAYERS {
        let layer: [(&str, Vec<usize>); 13] = [
            ("input_layernorm", vec![WIDTH]),
            ("self_attn.q_proj", vec![HEADS * HEAD, WIDTH]),
            ("self_attn.k_proj", vec![KV_HEADS * HEAD, WIDTH]),
            ("self_attn.v_proj", vec![KV_HEADS * HEAD, WIDTH]),
            ("self_attn.q_norm", vec![HEAD]),
            ("self_attn.k_norm", vec![HEAD]),
            ("self_attn.o_proj", vec![WIDTH, HEADS * HEAD]),
            ("post_attention_layernorm", vec![WIDTH]),
            ("pre_feedforward_layernorm", vec![WIDTH]),
            ("mlp.gate_proj", vec![INNER, WIDTH]),
            ("mlp.up_proj", vec![INNER, WIDTH]),
            ("mlp.down_proj", vec![WIDTH, INNER]),
            ("post_feedforward_layernorm", vec![WIDTH]),
        ];
        let named =
            layer.map(|(name, shape)| (format!("{PREFIX}.layers.{l}.{name}.weight"), shape));
        of.extend(named);
    }
    of.push((format!("{PREFIX}.norm.weight"), vec![WIDTH]));
    let made = (0..).zip(of).map(|(n, (name, shape))| {
        let count = shape.iter().product::<usize>() as u64;
        let by = if shape.len() == 1 { 0.5 } else { 0.25 };
        SmallTensor {
            numbers: (0..count).map(|i| by * drawn(n, i)).collect(),
            shape: shape.iter().map(|s| *s as u64).collect(),
            name,
        }
    });
    made.collect()
}

/// Numbers of a row or a tensor.
pub type Numbers = Vec<f64>;

/// The sizes of a model's text, by the names of its `config.json`.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    /// `num_hidden_layers`.
    pub layers: usize,
    /// `sliding_window_pattern`: every so many layers one sees the whole text.
    pub pattern: usize,
    /// `sliding_window`.
    pub window: usize,
    /// `hidden_size`.
    pub width: usize,
    /// `head_dim`.
    pub head: usize,
    /// `num_attention_heads`.
    pub heads: usize,
    /// `num_key_value_heads`.
    pub kv_heads: usize,
    /// `query_pre_attn_scalar`.
    pub divisor: f64,
}

/// The small Gemma's.
pub const SMALL: Sizes = Sizes {
    layers: LAYERS,
    pattern: PATTERN,
    window: WINDOW,
    width: WIDTH,
    head: HEAD,
    heads: HEADS,
    kv_heads: KV_HEADS,
    divisor: DIVISOR,
};

/// The keys and values of a layer, of each place so far.
#[derive(Default)]
struct Past {
    keys: Vec<Numbers>,
    values: Vec<Numbers>,
}

/// The model as a program of its own.
pub struct WordProgram {
    tensors: BTreeMap<String, Numbers>,
    sizes: Sizes,
    /// The picture part, if the model has one.
    vision: Option<VisionSizes>,
    /// Whether each operator's result is rounded to bf16.
    rounds: bool,
    /// What a row of a picture sees.
    sees: Sees,
    /// The places that the layer [`SHORT_LAYER`] sees: as many as each other layer with a window,
    /// unless [`WordProgram::seeing`] says otherwise.
    short: usize,
}

impl WordProgram {
    /// The small model with the checkpoint's numbers. `window`: the places that a layer with a
    /// window sees, [`WINDOW`] or another number for a program that is wrong on purpose.
    #[must_use]
    pub fn new(rounds: bool, window: usize) -> Self {
        let tensors = weights().into_iter().map(|t| {
            let numbers = t.numbers.into_iter().map(f64::from).collect();
            (t.name, numbers)
        });
        let sizes = Sizes { window, ..SMALL };
        WordProgram::of(sizes, None, tensors.collect(), rounds)
    }

    /// The model of these sizes with these tensors, each by its name in the checkpoint.
    #[must_use]
    pub fn of(
        sizes: Sizes,
        vision: Option<VisionSizes>,
        tensors: BTreeMap<String, Numbers>,
        rounds: bool,
    ) -> Self {
        WordProgram {
            tensors,
            sizes,
            vision,
            rounds,
            sees: Sees::AsPublished,
            short: sizes.window,
        }
    }

    /// The same, but that the layer [`SHORT_LAYER`] sees `short` places.
    #[must_use]
    pub fn seeing(self, short: usize) -> Self {
        WordProgram { short, ..self }
    }

    fn kept(&self, x: Numbers) -> Numbers {
        if !self.rounds {
            return x;
        }
        let round = |x: f64| f64::from(to_bf16(x as f32));
        x.into_iter().map(round).collect()
    }

    fn times(&self, name: &str, x: &[f64]) -> Numbers {
        let rows = self.tensors[name].chunks(x.len());
        let one = |w: &[f64]| w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
        self.kept(rows.map(one).collect())
    }

    /// Each piece of `x` as long as the weight, normed for itself, times 1 and the weight.
    fn normed(&self, name: &str, x: &[f64]) -> Numbers {
        let w = &self.tensors[name];
        let one = |x: &[f64]| -> Numbers {
            let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let root = (mean + 1e-6).sqrt();
            x.iter().zip(w).map(|(v, w)| v / root * (1.0 + w)).collect()
        };
        self.kept(x.chunks(w.len()).flat_map(one).collect())
    }

    fn sum(&self, a: &[f64], b: &[f64]) -> Numbers {
        self.kept(a.iter().zip(b).map(|(a, b)| a + b).collect())
    }

    /// Each pair of a head turned by its angle: over the whole text by the larger base, eight times
    /// as slow.
    fn turned(&self, x: &[f64], place: usize, whole: bool) -> Numbers {
        let (base, slower) = if whole { (1e6, 8.0) } else { (1e4, 1.0) };
        let mut y = x.to_vec();
        let head = self.sizes.head;
        for h in (0..x.len()).step_by(head) {
            for i in 0..head / 2 {
                let by = f64::powf(base, i as f64 * 2.0 / head as f64) * slower;
                let angle = place as f64 / by;
                let turn = self.kept(vec![angle.cos(), angle.sin()]);
                let (a, b) = (x[h + i], x[h + i + head / 2]);
                y[h + i] = a * turn[0] - b * turn[1];
                y[h + i + head / 2] = b * turn[0] + a * turn[1];
            }
        }
        self.kept(y)
    }

    /// Every query head of `q` over these keys and values.
    fn seen(&self, q: &[f64], keys: &[Numbers], values: &[Numbers]) -> Numbers {
        let Sizes {
            head,
            heads,
            kv_heads,
            divisor,
            ..
        } = self.sizes;
        let mut out = vec![];
        for (h, q) in q.chunks(head).enumerate() {
            let at = h * kv_heads / heads * head;
            let dot = |k: &Numbers| q.iter().zip(&k[at..]).map(|(a, b)| a * b).sum::<f64>();
            let scores: Numbers = keys.iter().map(|k| dot(k) / divisor.sqrt()).collect();
            let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Numbers = scores.iter().map(|s| (s - most).exp()).collect();
            let total: f64 = e.iter().sum();
            let of = |i| {
                let each = e.iter().zip(values);
                each.map(|(e, v)| e / total * v[at + i]).sum::<f64>()
            };
            out.extend((0..head).map(of));
        }
        self.kept(out)
    }

    /// The row that the first layer gets for `word`.
    fn embedded(&self, word: u32) -> Numbers {
        let width = self.sizes.width;
        let table = &self.tensors[&format!("{PREFIX}.embed_tokens.weight")];
        let row = &table[word as usize * width..][..width];
        self.kept(row.iter().map(|x| x * (width as f64).sqrt()).collect())
    }

    /// What stands behind `word`, which comes after the places of `past`, and is a place of it from
    /// now on.
    fn after(&self, word: u32, past: &mut [Past]) -> Numbers {
        self.through(vec![self.embedded(word)], past).remove(0)
    }

    /// **What stands behind each of `rows`**, which come together after the places of `past`: one
    /// row for a word, or all rows of a picture, which see one another. They are places of it from
    /// now on.
    fn through(&self, rows: Vec<Numbers>, past: &mut [Past]) -> Vec<Numbers> {
        let (first, mut h) = (past[0].keys.len(), rows);
        let end = first + h.len();
        for (l, past) in past.iter_mut().enumerate() {
            let of = |name: &str| format!("{PREFIX}.layers.{l}.{name}.weight");
            let whole = (l + 1) % self.sizes.pattern == 0;
            let normed: Vec<Numbers> = h
                .iter()
                .map(|h| self.normed(&of("input_layernorm"), h))
                .collect();
            let head = |name: &str, norm: &str, i: usize| {
                let x = self.normed(&of(norm), &self.times(&of(name), &normed[i]));
                self.turned(&x, first + i, whole)
            };
            for (i, n) in normed.iter().enumerate() {
                past.keys
                    .push(head("self_attn.k_proj", "self_attn.k_norm", i));
                past.values.push(self.times(&of("self_attn.v_proj"), n));
            }
            for (i, h) in h.iter_mut().enumerate() {
                let q = head("self_attn.q_proj", "self_attn.q_norm", i);
                let from = if whole {
                    0
                } else {
                    let window = if l == SHORT_LAYER {
                        self.short
                    } else {
                        self.sizes.window
                    };
                    self.sees.from(first + i, (first, end), window)
                };
                // A word is the last of its group, so nothing behind it is seen.
                let seen = self.seen(&q, &past.keys[from..end], &past.values[from..end]);
                let o = self.times(&of("self_attn.o_proj"), &seen);
                let r = self.sum(h, &self.normed(&of("post_attention_layernorm"), &o));
                let m = self.normed(&of("pre_feedforward_layernorm"), &r);
                let up = self.times(&of("mlp.up_proj"), &m);
                let gate = self.times(&of("mlp.gate_proj"), &m);
                let act = gate.iter().zip(up).map(|(g, u)| gelu(*g) * u);
                let down = self.times(&of("mlp.down_proj"), &self.kept(act.collect()));
                *h = self.sum(&r, &self.normed(&of("post_feedforward_layernorm"), &down));
            }
        }
        h
    }

    /// The `n` words that follow `prompt`, each the one with the largest logit. The head is the
    /// embedding.
    ///
    /// # Panics
    /// The prompt has no word.
    #[must_use]
    pub fn told(&self, prompt: &[u32], n: usize) -> WordsTold {
        let mut past = self.nothing_yet();
        let rows = prompt.iter().map(|word| self.after(*word, &mut past));
        let h = rows.last().expect("a prompt has a word");
        self.goes_on(h, &mut past, n)
    }

    fn nothing_yet(&self) -> Vec<Past> {
        (0..self.sizes.layers).map(|_| Past::default()).collect()
    }

    /// The `n` words behind the places of `past`, the last of which gave `h`.
    fn goes_on(&self, mut h: Numbers, past: &mut [Past], n: usize) -> WordsTold {
        let mut told = WordsTold {
            lead: f64::INFINITY,
            ..WordsTold::default()
        };
        for at in 0..n {
            let last = self.normed(&format!("{PREFIX}.norm.weight"), &h);
            let logits = self.times(&format!("{PREFIX}.embed_tokens.weight"), &last);
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            told.lead = told.lead.min(logits[order[0]] - logits[order[1]]);
            told.words.push(order[0] as u32);
            told.logits.push(logits);
            if at + 1 < n {
                h = self.after(order[0] as u32, past);
            }
        }
        told
    }
}

/// The GELU by `tanh`.
fn gelu(x: f64) -> f64 {
    let z = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
    0.5 * x * (1.0 + z.tanh())
}

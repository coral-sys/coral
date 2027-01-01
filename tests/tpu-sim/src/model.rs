//! **The small model**: Llama's form at sizes that are not Llama's, its checkpoint, whose numbers a
//! formula gives, and its words, which a separate program computes ([`WordProgram`]).
//!
//! That program knows no page, step, chip or plan, and shares no code with the emitter, the
//! simulated chips or a kernel. It goes through a text word by word and keeps the keys and values
//! of every place, which no later word changes. It does so once with the numbers as they are and
//! once with each operator's result rounded to bf16, as the programs round.
use coral_model_llama31::Llama31;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use std::collections::BTreeMap;

/// The model's configuration, as its `config.json` says it.
pub const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"attention_bias":false,"attention_dropout":0.0,"bos_token_id":0,"eos_token_id":47,"hidden_act":"silu","hidden_size":128,"initializer_range":0.02,"intermediate_size":96,"max_position_embeddings":256,"mlp_bias":false,"model_type":"llama","num_attention_heads":32,"num_hidden_layers":2,"num_key_value_heads":8,"pretraining_tp":1,"rms_norm_eps":1e-05,"rope_theta":10000.0,"tie_word_embeddings":false,"torch_dtype":"bfloat16","transformers_version":"4.43.0.dev0","use_cache":true,"vocab_size":48}"#;

const LAYERS: usize = 2;
const WIDTH: usize = 128;
const HEAD: usize = 4;
/// Query heads that read one key and value head.
const SHARE: usize = 4;
/// The words of the model.
pub const VOCAB: usize = 48;

/// The model as a start reads it.
#[must_use]
pub fn token_model() -> TokenModel {
    let source = read_config(CONFIG.as_bytes()).unwrap_or_else(|e| panic!("{e:?}"));
    Llama31.read(source).unwrap_or_else(|e| panic!("{e:?}"))
}

/// A tensor of the checkpoint.
#[derive(Clone, Debug)]
pub struct SmallTensor {
    /// Its name.
    pub name: String,
    /// Its shape.
    pub shape: Vec<u64>,
    /// Its numbers. Bf16 has each of them as it is.
    pub numbers: Vec<f32>,
}

/// The checkpoint's tensors, without the table of angles, which `coral pin` makes. A weight's
/// numbers are 256ths of up to a quarter, a norm's 64ths around 1.
#[must_use]
pub fn weights() -> Vec<SmallTensor> {
    let model = token_model();
    let all = model.reference.data.weights.iter().flat_map(|w| &w.tensors);
    all.filter(|t| t.name != coral_model_llama31::ROPE_TABLE)
        .enumerate()
        .map(|(n, t)| {
            let count = t.shape.iter().product::<u64>();
            let norm = t.name.contains("norm");
            SmallTensor {
                name: t.name.clone(),
                shape: t.shape.clone(),
                numbers: (0..count).map(|i| number(n as u64, i, norm)).collect(),
            }
        })
        .collect()
}

/// The bits that number `i` of tensor `n` is made of.
pub(crate) fn mixed(n: u64, i: u64) -> u64 {
    let mut x = (n << 32 | i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ x >> 31
}

/// Number `i` of tensor `n`.
fn number(n: u64, i: u64, norm: bool) -> f32 {
    let x = mixed(n, i);
    if norm {
        1.0 + ((x % 33) as f32 - 16.0) / 64.0
    } else {
        ((x % 129) as f32 - 64.0) / 256.0
    }
}

/// The nearest number of bf16, the even one of two.
#[must_use]
pub fn to_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let (kept, rest) = (bits >> 16, bits & 0xFFFF);
    let up = rest > 0x8000 || rest == 0x8000 && kept & 1 == 1;
    f32::from_bits((kept + u32::from(up)) << 16)
}

/// The checkpoint as one safetensors file.
#[must_use]
pub fn file_of(tensors: Vec<SmallTensor>) -> Vec<u8> {
    let (mut entries, mut data) = (vec![], Vec::<u8>::new());
    for t in tensors {
        let from = data.len();
        for x in t.numbers {
            assert!(to_bf16(x).to_bits() == x.to_bits(), "{}: {x}", t.name);
            data.extend(((x.to_bits() >> 16) as u16).to_le_bytes());
        }
        // The reader of the format takes no space.
        let shape: Vec<String> = t.shape.iter().map(u64::to_string).collect();
        entries.push(format!(
            r#""{}":{{"dtype":"BF16","shape":[{}],"data_offsets":[{from},{}]}}"#,
            t.name,
            shape.join(","),
            data.len()
        ));
    }
    let mut head = format!("{{{}}}", entries.join(",")).into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    [&(head.len() as u64).to_le_bytes()[..], &head, &data].concat()
}

type Numbers = Vec<f64>;

/// The keys and values of a layer, of each place so far.
#[derive(Default)]
struct Past {
    keys: Vec<Numbers>,
    values: Vec<Numbers>,
}

/// The model as a program of its own.
pub struct WordProgram {
    tensors: BTreeMap<String, Numbers>,
    /// Whether each operator's result is rounded to bf16.
    rounds: bool,
}

/// What the program says of a prompt: the words that follow it, each with how far its logit leads
/// the next one, and all logits, word by word.
#[derive(Clone, Debug, Default)]
pub struct WordsTold {
    /// The words.
    pub words: Vec<u32>,
    /// The least lead of a word.
    pub lead: f64,
    /// The logits before each word.
    pub logits: Vec<Numbers>,
}

impl WordProgram {
    /// The model with the checkpoint's numbers.
    #[must_use]
    pub fn new(rounds: bool) -> Self {
        let tensors = weights().into_iter().map(|t| {
            let numbers = t.numbers.into_iter().map(f64::from).collect();
            (t.name, numbers)
        });
        WordProgram {
            tensors: tensors.collect(),
            rounds,
        }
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

    fn normed(&self, name: &str, x: &[f64]) -> Numbers {
        let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let root = (mean + 1e-5).sqrt();
        let w = &self.tensors[name];
        self.kept(x.iter().zip(w).map(|(v, w)| v / root * w).collect())
    }

    fn sum(&self, a: &[f64], b: &[f64]) -> Numbers {
        self.kept(a.iter().zip(b).map(|(a, b)| a + b).collect())
    }

    /// Each pair of a head, `x[i]` and `x[i + 2]`, turned by the angle `place / 10000^(i / 2)`.
    fn turned(&self, x: &[f64], place: usize) -> Numbers {
        let mut y = x.to_vec();
        for h in (0..x.len()).step_by(HEAD) {
            for i in 0..HEAD / 2 {
                let angle = place as f64 / 10_000f64.powf(i as f64 * 2.0 / HEAD as f64);
                let turn = self.kept(vec![angle.cos(), angle.sin()]);
                let (a, b) = (x[h + i], x[h + i + HEAD / 2]);
                y[h + i] = a * turn[0] - b * turn[1];
                y[h + i + HEAD / 2] = b * turn[0] + a * turn[1];
            }
        }
        self.kept(y)
    }

    /// Every query head of `q` over the keys and values of the places up to its own, which are all
    /// there are.
    fn seen(&self, q: &[f64], keys: &[Numbers], values: &[Numbers]) -> Numbers {
        let mut out = vec![];
        for (h, q) in q.chunks(HEAD).enumerate() {
            let at = h / SHARE * HEAD;
            let dot = |k: &Numbers| q.iter().zip(&k[at..]).map(|(a, b)| a * b).sum::<f64>();
            let scores: Numbers = keys.iter().map(|k| dot(k) / (HEAD as f64).sqrt()).collect();
            let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Numbers = scores.iter().map(|s| (s - most).exp()).collect();
            let total: f64 = e.iter().sum();
            let of = |i| {
                e.iter()
                    .zip(values)
                    .map(|(e, v)| e / total * v[at + i])
                    .sum::<f64>()
            };
            out.extend((0..HEAD).map(of));
        }
        self.kept(out)
    }

    /// What stands behind `word`, which comes after the places of `past`, and is a place of it from
    /// now on.
    fn after(&self, word: u32, past: &mut [Past; LAYERS]) -> Numbers {
        let table = &self.tensors["model.embed_tokens.weight"];
        let mut h = table[word as usize * WIDTH..][..WIDTH].to_vec();
        for (l, past) in past.iter_mut().enumerate() {
            let of = |name: &str| format!("model.layers.{l}.{name}.weight");
            let place = past.keys.len();
            let n = self.normed(&of("input_layernorm"), &h);
            let key = self.turned(&self.times(&of("self_attn.k_proj"), &n), place);
            past.keys.push(key);
            past.values.push(self.times(&of("self_attn.v_proj"), &n));
            let q = self.turned(&self.times(&of("self_attn.q_proj"), &n), place);
            let seen = self.seen(&q, &past.keys, &past.values);
            let r = self.sum(&h, &self.times(&of("self_attn.o_proj"), &seen));
            let m = self.normed(&of("post_attention_layernorm"), &r);
            let up = self.times(&of("mlp.up_proj"), &m);
            let gate = self.times(&of("mlp.gate_proj"), &m);
            let act = gate.iter().zip(up).map(|(g, u)| g / (1.0 + (-g).exp()) * u);
            let act = self.kept(act.collect());
            h = self.sum(&r, &self.times(&of("mlp.down_proj"), &act));
        }
        h
    }

    /// The `n` words that follow `prompt`, each the one with the largest logit.
    ///
    /// # Panics
    /// The prompt has no word.
    #[must_use]
    pub fn told(&self, prompt: &[u32], n: usize) -> WordsTold {
        let mut past: [Past; LAYERS] = Default::default();
        let rows = prompt.iter().map(|word| self.after(*word, &mut past));
        let mut h = rows.last().expect("a prompt has a word");
        let mut told = WordsTold {
            lead: f64::INFINITY,
            ..WordsTold::default()
        };
        for at in 0..n {
            let logits = self.times("lm_head.weight", &self.normed("model.norm.weight", &h));
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            told.lead = told.lead.min(logits[order[0]] - logits[order[1]]);
            told.words.push(order[0] as u32);
            told.logits.push(logits);
            if at + 1 < n {
                h = self.after(order[0] as u32, &mut past);
            }
        }
        told
    }
}

/// `n` words of a text of its own for each `seed`, none of them the first or the last of the
/// vocabulary.
#[must_use]
pub fn prompt(seed: u64, n: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        1 + (x >> 20) as u32 % (VOCAB as u32 - 2)
    };
    (0..n).map(next).collect()
}

//! **The small DeepSeek**: DeepSeek-V2's form at sizes that are not DeepSeek-V2-Lite's, its
//! checkpoint, whose numbers a formula gives, and its words, which a separate program computes
//! ([`WordProgram`]).
//!
//! Three layers, each with an attention over latents: one with a dense block, two with experts and
//! a shared block. That program goes through a text one word after another and has what the
//! authors' code keeps from word to word: every head's keys and values, made from the latent as it
//! comes. It knows no page, unit, step, chip or plan, and shares no code with the emitter, the
//! simulated chips, a kernel or `coral-model-deepseek2`'s own reference.
//!
//! **Which experts a word takes is sure.** A near choice would fall by rounding alone and change
//! the answer. So the first `CODE` numbers of a row say which word it is, no layer adds anything to
//! them, and the router reads them alone: the third score leads the fourth by 0.15 of the largest
//! at the least, whatever the word, and rounding in bf16 moves that lead by 0.02 of it at the most
//! (three roundings of a number that the router reads and one of its result). All 16 experts are
//! taken by some word.
use super::contracts::POOL;
use crate::model::{mixed, to_bf16, SmallTensor, WordsTold, VOCAB};
use coral_model_deepseek2::DeepSeekByTable;
use coral_plan_schema::config::{ConfigReader, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel, ROPE_TABLE};
use std::collections::BTreeMap;
use std::sync::LazyLock;

/// The model's configuration, as its `config.json` says it.
pub const CONFIG: &str = r#"{"architectures":["DeepseekV2ForCausalLM"],"model_type":"deepseek_v2","hidden_act":"silu","num_hidden_layers":3,"first_k_dense_replace":1,"moe_layer_freq":1,"hidden_size":32,"intermediate_size":40,"moe_intermediate_size":16,"n_routed_experts":16,"num_experts_per_tok":3,"n_shared_experts":2,"scoring_func":"softmax","topk_method":"greedy","n_group":1,"topk_group":1,"norm_topk_prob":false,"routed_scaling_factor":1.0,"num_attention_heads":16,"num_key_value_heads":16,"q_lora_rank":null,"kv_lora_rank":16,"qk_nope_head_dim":2,"qk_rope_head_dim":4,"v_head_dim":2,"vocab_size":48,"max_position_embeddings":256,"rms_norm_eps":0.01,"rope_theta":10000,"rope_scaling":{"beta_fast":32,"beta_slow":1,"factor":40,"mscale":0.707,"mscale_all_dim":0.707,"original_max_position_embeddings":4096,"type":"yarn"},"attention_bias":false,"tie_word_embeddings":false,"bos_token_id":0,"eos_token_id":47,"torch_dtype":"bfloat16"}"#;

const LAYERS: usize = 3;
const DENSE_LAYERS: usize = 1;
const WIDTH: usize = 32;
const HEADS: usize = 16;
/// The numbers of a head's query and key that stay, and those that turn.
const STAY: usize = 2;
const TURN: usize = 4;
const LATENT: usize = 16;
/// The numbers of a head's value.
const VALUE: usize = 2;
const TAKEN: usize = 3;

/// The numbers of a row that say which word it is.
const CODE: usize = 4;
const EXPERTS: usize = 16;

/// 32 times the router's weights at the code of a word, a row an expert. They were searched for:
/// over all 16 codes the third largest score leads the fourth by 0.15 of the largest, every expert
/// is among the first three of some code, and no two codes choose the same three.
const ROUTER: [[i8; CODE]; EXPERTS] = [
    [6, -7, -5, -2],
    [-8, 0, 7, -4],
    [-3, 2, 7, 7],
    [-5, 1, 7, -6],
    [-7, 2, -6, 5],
    [-7, 1, 3, -4],
    [-5, -3, -8, -1],
    [-8, -5, 1, -3],
    [0, 3, 1, 4],
    [-8, -7, 0, 5],
    [7, -4, 8, 0],
    [-1, -5, 1, 7],
    [0, -4, -7, -2],
    [-2, -2, 8, -2],
    [-1, 8, 2, 8],
    [-1, 0, -3, -2],
];

/// The model with a table of angles for every position that a request may have.
const BY_TABLE: DeepSeekByTable = DeepSeekByTable {
    positions: super::MAX_LEN as u64,
};

/// DeepSeek-V2, whose positions take the bytes of a row of [`POOL`], and whose cosines and sines
/// come out of a table, as the served target has it.
pub struct OnSmallPool;

impl ModelSpec for OnSmallPool {
    fn name(&self) -> &'static str {
        BY_TABLE.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        BY_TABLE.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        BY_TABLE.reference(config)
    }
}

impl TokenFamily for OnSmallPool {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let mut m = BY_TABLE.read(source)?;
        for r in &mut m.regions {
            r.cell_bytes = (POOL.PAGE_BYTES / POOL.PAGE) as u64;
        }
        Ok(m)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        BY_TABLE.tables(source)
    }
}

/// The model as a start reads it.
#[must_use]
pub fn token_model() -> TokenModel {
    let source = read_config(CONFIG.as_bytes()).unwrap_or_else(|e| panic!("{e:?}"));
    OnSmallPool.read(source).unwrap_or_else(|e| panic!("{e:?}"))
}

/// The `n` words behind `prompt` by the separate program, with each operator's result rounded to
/// bf16 if `rounds`.
#[must_use]
pub fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
    static BOTH: LazyLock<[WordProgram; 2]> = LazyLock::new(|| [false, true].map(WordProgram::new));
    BOTH[usize::from(rounds)].told(prompt, n)
}

/// What a pool has to keep of each word of `text`, of each layer: the 16 numbers of its latent and
/// the 4 of its key that turned, by the separate program.
#[must_use]
pub fn positions(rounds: bool, text: &[u32]) -> Vec<Vec<Vec<f64>>> {
    let program = WordProgram::new(rounds);
    let mut past: [Past; LAYERS] = Default::default();
    for word in text {
        program.after(*word, &mut past);
    }
    past.map(|p| p.looked_at).into()
}

/// The checkpoint's tensors, without the table of angles, which `coral pin` makes.
#[must_use]
pub fn weights() -> Vec<SmallTensor> {
    let model = token_model();
    let all = model.reference.data.weights.iter().flat_map(|w| &w.tensors);
    all.filter(|t| t.name != ROPE_TABLE)
        .enumerate()
        .map(|(n, t)| {
            let count = t.shape.iter().product::<u64>();
            let one = |i| number(&t.name, &t.shape, n as u64, i);
            SmallTensor {
                name: t.name.clone(),
                shape: t.shape.clone(),
                numbers: (0..count).map(one).collect(),
            }
        })
        .collect()
}

/// Number `i` of tensor `n`, whose name and shape are these: 256ths of up to a quarter for a
/// product, 64ths around 1 for a norm; and at the code of a word what keeps it: no layer
/// adds to it, and the norm before the router leaves it.
fn number(name: &str, shape: &[u64], n: u64, i: u64) -> f32 {
    let x = mixed(n, i);
    let wide = ((x % 129) as f32 - 64.0) / 256.0;
    let columns = shape[shape.len() - 1];
    let (row, column) = ((i / columns) as usize, (i % columns) as usize);
    let of_code = column < CODE;
    match name {
        _ if name.ends_with("embed_tokens.weight") && of_code => [-0.25, 0.25][row >> column & 1],
        _ if name.ends_with("mlp.gate.weight") => {
            let own = ROUTER[row].get(column);
            own.map_or(0.0, |r| f32::from(*r) / 32.0)
        }
        _ if name.ends_with("o_proj.weight") || name.ends_with("down_proj.weight") => {
            if row < CODE {
                0.0
            } else {
                wide
            }
        }
        _ if name.ends_with("post_attention_layernorm.weight") && of_code => 1.0,
        _ if name.contains("norm") => 1.0 + ((x % 33) as f32 - 16.0) / 64.0,
        _ => wide,
    }
}

type Row = Vec<f64>;

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn softmax(x: &[f64]) -> Row {
    let most = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Row = x.iter().map(|v| (v - most).exp()).collect();
    let total: f64 = e.iter().sum();
    e.iter().map(|v| v / total).collect()
}

/// The places of `x` from the largest number to the least.
fn order(x: &[f64]) -> Vec<usize> {
    let mut at: Vec<usize> = (0..x.len()).collect();
    at.sort_by(|a, b| x[*b].total_cmp(&x[*a]));
    at
}

/// What a text leaves for its next word: of each earlier word, every head's key without position
/// and its value, and the key's part with position, which the heads share.
#[derive(Default)]
struct Past {
    made: Vec<Row>,
    turned: Vec<Row>,
    /// The latent and the turned key of each word, for whoever holds a pool against them
    /// ([`positions`]). The program itself reads none of them again.
    looked_at: Vec<Row>,
}

/// The model as a program of its own.
pub struct WordProgram {
    tensors: BTreeMap<String, Row>,
    /// Whether each operator's result is rounded to bf16. The angles, the router's scores and the
    /// experts' shares are kept in f32 and are not.
    rounds: bool,
}

/// The frequencies of the two pairs that turn, by the authors' `DeepseekV2YarnRotaryEmbedding`: a
/// slow one is divided by the factor 40, a fast one is not, and between them is a ramp.
fn frequencies() -> [f64; TURN / 2] {
    let (base, factor, original) = (10_000f64, 40.0, 4_096.0);
    let of = |turns: f64| {
        let ratio = original / (turns * 2.0 * std::f64::consts::PI);
        TURN as f64 * f64::ln(ratio) / (2.0 * base.ln())
    };
    let (low, high) = (
        of(32.0).floor().max(0.0),
        of(1.0).ceil().min(TURN as f64 - 1.0),
    );
    std::array::from_fn(|i| {
        let fast = 1.0 / base.powf(2.0 * i as f64 / TURN as f64);
        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        let keeps = 1.0 - ramp;
        f64::from((fast / factor * (1.0 - keeps) + fast * keeps) as f32)
    })
}

impl WordProgram {
    /// The model with the checkpoint's numbers.
    #[must_use]
    pub fn new(rounds: bool) -> Self {
        let tensors = weights().into_iter().map(|t| {
            let numbers = t.numbers.into_iter().map(f64::from).collect();
            let name = t.name.strip_prefix("model.").unwrap_or(&t.name).to_string();
            (name, numbers)
        });
        WordProgram {
            tensors: tensors.collect(),
            rounds,
        }
    }

    fn kept(&self, x: impl IntoIterator<Item = f64>) -> Row {
        let one = |x: f64| {
            if self.rounds {
                f64::from(to_bf16(x as f32))
            } else {
                x
            }
        };
        x.into_iter().map(one).collect()
    }

    fn tensor(&self, name: &str) -> &[f64] {
        let of = self.tensors.get(&format!("{name}.weight"));
        of.unwrap_or_else(|| panic!("the checkpoint has no {name}"))
    }

    /// The tensor `name` times `x`, as it comes.
    fn product(&self, name: &str, x: &[f64]) -> Row {
        self.tensor(name)
            .chunks(x.len())
            .map(|w| dot(w, x))
            .collect()
    }

    fn times(&self, name: &str, x: &[f64]) -> Row {
        self.kept(self.product(name, x))
    }

    /// `x` over the root of its mean square and `eps`, times the tensor.
    fn normed(&self, name: &str, x: &[f64], eps: f64) -> Row {
        let root = (dot(x, x) / x.len() as f64 + eps).sqrt();
        self.kept(x.iter().zip(self.tensor(name)).map(|(x, w)| x / root * w))
    }

    fn sum(&self, a: &[f64], b: &[f64]) -> Row {
        self.kept(a.iter().zip(b).map(|(a, b)| a + b))
    }

    /// Each pair of neighbours of the `TURN` numbers `x` turned by its angle at `place`.
    fn turned(&self, x: &[f64], place: usize) -> Row {
        let pairs = x.chunks(2).zip(frequencies());
        self.kept(pairs.flat_map(|(p, f)| {
            let (sin, cos) = (place as f64 * f).sin_cos();
            [p[0] * cos - p[1] * sin, p[1] * cos + p[0] * sin]
        }))
    }

    fn attention(&self, p: &str, x: &[f64], past: &mut Past) -> Row {
        let place = past.made.len();
        let queries = self.times(&format!("{p}.q_proj"), x);
        let both = self.times(&format!("{p}.kv_a_proj_with_mqa"), x);
        let latent = self.normed(&format!("{p}.kv_a_layernorm"), &both[..LATENT], 1e-6);
        // Of each head its key's numbers without position, then its value.
        past.made
            .push(self.product(&format!("{p}.kv_b_proj"), &latent));
        past.turned.push(self.turned(&both[LATENT..], place));
        let position = [&latent[..], &past.turned[place]].concat();
        past.looked_at.push(position);
        let gain = 0.1 * 0.707 * 40f64.ln() + 1.0;
        let seen = (0..HEADS).flat_map(|h| {
            let (stay, turn) = queries[h * (STAY + TURN)..][..STAY + TURN].split_at(STAY);
            let turn = self.turned(turn, place);
            let own = |made: &Row| made[h * (STAY + VALUE)..][..STAY + VALUE].to_vec();
            let scores = past.made.iter().zip(&past.turned).map(|(made, key)| {
                let score = dot(stay, &own(made)[..STAY]) + dot(&turn, key);
                score * gain * gain / ((STAY + TURN) as f64).sqrt()
            });
            let shares = softmax(&scores.collect::<Row>());
            let of = |i: usize| -> f64 {
                let each = shares.iter().zip(&past.made);
                each.map(|(s, made)| s * own(made)[STAY + i]).sum()
            };
            (0..VALUE).map(of).collect::<Row>()
        });
        let seen = self.kept(seen);
        self.times(&format!("{p}.o_proj"), &seen)
    }

    /// `down * (silu(gate * x) * (up * x))`.
    fn gated(&self, p: &str, x: &[f64]) -> Row {
        let [gate, up] = ["gate", "up"].map(|n| self.times(&format!("{p}.{n}_proj"), x));
        let act = self.kept(gate.iter().zip(up).map(|(g, u)| silu(*g) * u));
        self.times(&format!("{p}.down_proj"), &act)
    }

    /// The experts with the largest scores, each by its share of the softmax over all of them, and
    /// the shared block.
    fn experts(&self, p: &str, x: &[f64]) -> Row {
        let scores = self.product(&format!("{p}.gate"), x);
        let shares = softmax(&scores);
        let mut routed = vec![0.0; WIDTH];
        for e in &order(&scores)[..TAKEN] {
            let own = self.gated(&format!("{p}.experts.{e}"), x);
            let sums = routed.iter_mut().zip(own);
            sums.for_each(|(r, o)| *r += shares[*e] * o);
        }
        let shared = self.gated(&format!("{p}.shared_experts"), x);
        self.sum(&self.kept(routed), &shared)
    }

    /// The logits after one more word.
    fn after(&self, word: u32, past: &mut [Past; LAYERS]) -> Row {
        let mut x = self.tensor("embed_tokens")[word as usize * WIDTH..][..WIDTH].to_vec();
        for (l, past) in past.iter_mut().enumerate() {
            let p = |name: &str| format!("layers.{l}.{name}");
            let n = self.normed(&p("input_layernorm"), &x, 0.01);
            x = self.sum(&x, &self.attention(&p("self_attn"), &n, past));
            let n = self.normed(&p("post_attention_layernorm"), &x, 0.01);
            let own = if l < DENSE_LAYERS {
                self.gated(&p("mlp"), &n)
            } else {
                self.experts(&p("mlp"), &n)
            };
            x = self.sum(&x, &own);
        }
        self.times("lm_head", &self.normed("norm", &x, 0.01))
    }

    /// The `n` words that follow `prompt`, each the one with the largest logit.
    ///
    /// # Panics
    /// The prompt has no word.
    #[must_use]
    pub fn told(&self, prompt: &[u32], n: usize) -> WordsTold {
        let mut past: [Past; LAYERS] = Default::default();
        let mut logits = vec![];
        let mut told = WordsTold {
            lead: f64::INFINITY,
            ..WordsTold::default()
        };
        for word in prompt {
            logits = self.after(*word, &mut past);
        }
        assert_eq!(logits.len(), VOCAB);
        for _ in 0..n {
            let at = order(&logits);
            told.lead = told.lead.min(logits[at[0]] - logits[at[1]]);
            told.words.push(at[0] as u32);
            told.logits.push(logits);
            logits = self.after(at[0] as u32, &mut past);
        }
        told
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::rope::yarn_frequencies;

    /// Every number of the checkpoint is one of bf16, and the code of a word goes through every
    /// layer: no product adds to it.
    #[test]
    fn the_checkpoint_has_the_numbers_as_they_are() {
        let all = weights();
        for t in &all {
            let mut numbers = t.numbers.iter();
            assert!(
                numbers.all(|x| to_bf16(*x).to_bits() == x.to_bits()),
                "{}",
                t.name
            );
        }
        assert!(all
            .iter()
            .any(|t| t.name.ends_with("experts.15.down_proj.weight")));
    }

    /// The two frequencies are those that the authors' table has in 32 bits, to the last bit.
    #[test]
    fn the_frequencies_are_those_of_the_made_table() {
        let made = yarn_frequencies(&[4, 10_000, 40, 32, 1, 4_096, 1]).expect("a table");
        let own = frequencies().map(|f| (f as f32).to_bits());
        println!("frequencies {:?}", frequencies());
        assert_eq!(made.entries, own);
    }

    /// The gain is the one that the graph's attention has.
    #[test]
    fn the_gain_is_the_graphs() {
        let gain = POOL.GAIN_NUM as f64 / POOL.GAIN_DEN as f64;
        assert_eq!(gain, 0.1 * 0.707 * 40f64.ln() + 1.0);
        let model = token_model();
        let of = model.graph.ops.iter();
        let attends = of.filter(|o| o.id == "coral/mla-attend-latent");
        let words: Vec<_> = attends.map(|o| o.attributes[6..8].to_vec()).collect();
        assert!(!words.is_empty());
        for w in words {
            assert_eq!(w, [POOL.GAIN_NUM as u64, POOL.GAIN_DEN as u64]);
        }
    }
}

//! A two-layer dense model in Llama's shape with small sizes and fixed weights, for running a whole
//! engine on the CPU. The graph is `coral-model-llama31`'s for the configuration here, the kernels
//! are `coral-cpu-kernels`', and [`paged`] has the plans, for several requests whose keys and
//! values lie in pages. [`embed`] is a smaller model, a table and a sampler, and [`plan`] its
//! plans.
//!
//! The tokens in [`PROMPTS`] and [`CLIENTS`] come from a separate straight-line program that keeps
//! no state between tokens and shares no code with the kernels; `tests/tiny/reference.rs` holds the
//! same program in Rust and computes them again.
pub mod carried;
pub mod carried_drafter;
pub mod copy;
pub mod block_drafter;
pub mod drafter;
pub mod embed;
pub mod paged;
pub mod plan;
pub mod record;
pub mod words;

use crate::checkpoint::one_name;
use coral_model_llama31::{elements, Llama31, ROPE_TABLE};
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::model::{ReferenceModelWire, WeightSourceWire};

/// The model's configuration, as a `config.json` would state it.
pub fn config() -> ConfigReader {
    config_of(2)
}

/// The configuration of the same model with `layers` layers.
pub fn config_of(layers: i64) -> ConfigReader {
    let int = |k: &str, n| (k.to_string(), ConfigValue::Int(n));
    let text = |k: &str, s: &str| (k.to_string(), ConfigValue::Text(s.to_string()));
    let entries = [
        text("model_type", "llama"),
        text("hidden_act", "silu"),
        text("torch_dtype", "float32"),
        int("hidden_size", 16),
        int("intermediate_size", 24),
        int("num_attention_heads", 2),
        int("num_key_value_heads", 1),
        int("num_hidden_layers", layers),
        int("vocab_size", 32),
        int("max_position_embeddings", 64),
        int("bos_token_id", 0),
        int("eos_token_id", 31),
        ("rms_norm_eps".to_string(), ConfigValue::Real(1e-5)),
        ("rope_theta".to_string(), ConfigValue::Real(10_000.0)),
        ("tie_word_embeddings".to_string(), ConfigValue::Bool(false)),
    ];
    ConfigReader::new(entries.into_iter().collect())
}

/// The model graph, its rows and its checkpoint tensors.
pub fn model() -> Result<ReferenceModelWire, ModelError> {
    reference_of(&Llama31, &mut config())
}

/// One checkpoint tensor.
pub struct StoredTensor {
    /// Its name in the checkpoint.
    pub name: String,
    /// Its leaf in the graph.
    pub node: u64,
    /// Its numbers.
    pub values: Vec<f32>,
}

/// The checkpoint: small multiples of a 32nd from a fixed formula, a norm's around 1; and the table
/// of the rotary cosines and sines, a row a place.
pub fn weights() -> Result<Vec<StoredTensor>, ModelError> {
    let tensor = |(n, source): (usize, WeightSourceWire)| {
        let name = one_name(&source.tensors);
        let norm = name.contains("norm");
        let values = match &source.tensors[0].shape[..] {
            [places, dim] if name == ROPE_TABLE => rotary(*places, *dim),
            shape => (0..elements(shape))
                .map(|i| number(n as u64, i, norm))
                .collect(),
        };
        StoredTensor {
            values,
            name,
            node: source.node.0,
        }
    };
    Ok(model()?
        .data
        .weights
        .into_iter()
        .enumerate()
        .map(tensor)
        .collect())
}

/// For each place, the cosines of its `dim / 2` angles, then their sines. Angle `i` is
/// `place / 10000^(2 i / dim)`.
fn rotary(places: u64, dim: u64) -> Vec<f32> {
    let angle = |p: u64, i: u64| p as f64 / 10_000f64.powf((2 * i) as f64 / dim as f64);
    let row = |p| {
        (0..dim / 2)
            .map(move |i| angle(p, i).cos())
            .chain((0..dim / 2).map(move |i| angle(p, i).sin()))
    };
    (0..places).flat_map(row).map(|x| x as f32).collect()
}

/// Number `i` of checkpoint tensor `n`.
fn number(n: u64, i: u64, norm: bool) -> f32 {
    let mixed = (n * 7919 + i * 104_729 + 577) * 2_654_435_761 % (1 << 32);
    let v = ((mixed >> 16) % 129) as f32 / 32.0 - 2.0;
    if norm {
        1.0 + v / 8.0
    } else {
        v
    }
}

/// A prompt and the greedy tokens that must follow it.
pub struct Expected {
    /// The prompt.
    pub prompt: &'static [u32],
    /// The next 12 tokens.
    pub tokens: [u32; 12],
}

const FIRST: Expected = Expected {
    prompt: &[3, 1, 4, 1, 5],
    tokens: [1, 27, 24, 3, 0, 1, 3, 24, 3, 0, 14, 3],
};
const SECOND: Expected = Expected {
    prompt: &[9, 2, 6, 5, 3, 5, 8, 9],
    tokens: [3, 24, 9, 3, 24, 3, 0, 28, 14, 3, 0, 3],
};

/// Two prompts. At every step the largest logit leads the next one by more than 0.05, far above the
/// kernels' error.
pub const PROMPTS: [Expected; 2] = [FIRST, SECOND];

/// Prompts of eight clients that a server answers together, of 3 to 40 tokens, with the same lead
/// at every step. The sixth begins with the 9 tokens that the fifth begins with, two whole pages.
/// No reply holds the token that ends one.
pub const CLIENTS: [Expected; 8] = [
    FIRST,
    SECOND,
    Expected {
        prompt: &[5, 7, 19],
        tokens: [24, 17, 0, 14, 3, 24, 17, 3, 0, 3, 0, 17],
    },
    Expected {
        prompt: &[12, 26, 27, 8, 17, 8, 9, 13, 6, 15, 12, 14, 27],
        tokens: [24, 9, 3, 24, 17, 3, 0, 9, 3, 0, 17, 3],
    },
    Expected {
        prompt: &[
            21, 28, 20, 29, 28, 20, 20, 13, 4, 18, 29, 18, 10, 6, 1, 18, 21,
        ],
        tokens: [1, 24, 28, 14, 3, 18, 1, 3, 18, 1, 6, 3],
    },
    Expected {
        prompt: &[
            21, 28, 20, 29, 28, 20, 20, 13, 4, 21, 12, 29, 20, 12, 29, 18, 5, 18, 29, 22, 9,
        ],
        tokens: [24, 28, 1, 3, 18, 1, 3, 18, 1, 6, 3, 18],
    },
    Expected {
        prompt: &[
            18, 23, 26, 7, 26, 28, 23, 30, 15, 7, 21, 22, 30, 12, 16, 15, 3, 19, 5, 24, 9, 23, 3,
            30, 26, 5, 3, 4, 3, 22,
        ],
        tokens: [3, 18, 1, 3, 18, 1, 17, 17, 17, 7, 14, 9],
    },
    Expected {
        prompt: &[
            23, 13, 26, 24, 29, 4, 30, 10, 7, 22, 8, 24, 26, 14, 29, 3, 25, 9, 30, 7, 13, 9, 11,
            26, 2, 7, 23, 29, 1, 29, 14, 2, 29, 13, 28, 16, 5, 1, 8, 14,
        ],
        tokens: [3, 24, 3, 24, 9, 3, 0, 28, 17, 9, 17, 3],
    },
];

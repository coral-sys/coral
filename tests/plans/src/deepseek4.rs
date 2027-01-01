//! DeepSeek-V4 at small sizes with made-up weights, for the CPU: the weights by a formula, and the
//! plans for several requests whose rows and entries lie in pages. There are three configurations
//! ([`Tiny::of`]): in two of them every layer's experts are named by a table and every entry is
//! read, and the third has both of the model's choices. The graph is the model's own
//! (`coral-model-deepseek4`), the kernels are `coral-cpu-kernels`'. The plans are checked under the
//! model's library (the picks of `coral-deepseek4-h100-session`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "for tests alone: a tiny model that is not there is a loud failure"
)]
use crate::read::ReadPlans;
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use crate::tiny::paged::state_ranges;
use crate::tiny::plan::DEVICE;
use coral_operator_values::math::WideNumbers;
use coral_cpu_kernels::{blocks_catalog, TARGET};
pub use crate::libraries::{V4Library, V4Rule};
use coral_model_deepseek4::config::{DeepSeek4Config, WindowReads};
use coral_model_deepseek4::graph::{
    tensors, DeepSeek4Model, NamedLeaf, LeafForm, ENTRY_ANGLES, WINDOW_ANGLES,
};
use coral_model_deepseek4::DeepSeek4;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::config::{reference_of, ConfigReader};
use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire};
use coral_plan_schema::model::{ReferenceModelWire, CheckpointTensorWire};
use coral_plan_schema::token_step::{elements, TokenFamily, TokenModel};
use std::collections::BTreeMap;
use std::rc::Rc;

/// The model for all that its file allows.
const WHOLE: DeepSeek4 = DeepSeek4 {
    longest: None,
    max_request_tokens: None,
    reads: WindowReads::AllSteps,
    chips: None,
    floats: true,
};

/// A row of numbers that several steps share.
pub type SharedNumbers = Rc<WideNumbers>;

/// The weights by the names of their tensors.
pub type TinyWeights = BTreeMap<String, SharedNumbers>;

/// The hash of element `i` of the tensor `name`.
pub fn hash(name: &str, i: u64) -> u64 {
    let step = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    let mut x =
        name.bytes().fold(0xcbf2_9ce4_8422_2325u64, step) ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^ (x >> 33)
}

/// The size of the numbers of a tensor of floats, a power of two for each role.
fn size_of(name: &str) -> f64 {
    let sizes = [
        ("embed.weight", 1.0),
        ("head.weight", 0.5),
        ("gate.weight", 0.25),
        ("gate.bias", 0.5),
        ("attn_sink", 2.0),
        (".ape", 1.0),
        ("compressor.wkv.weight", 0.125),
        ("compressor.wgate.weight", 0.25),
        ("weights_proj.weight", 0.125),
        ("markov_w1.weight", 1.0),
        ("markov_w2.weight", 0.125),
        ("_fn", 0.125),
        ("_base", 1.0),
        ("_scale", 1.0),
    ];
    sizes
        .iter()
        .find(|(end, _)| name.ends_with(end))
        .unwrap_or_else(|| panic!("no size for {name}"))
        .1
}

/// The number of an FP8 code (E4M3).
fn e4m3(byte: u64) -> f64 {
    let (e, m) = ((byte >> 3) & 15, (byte & 7) as f64);
    let size = if e == 0 {
        m * 2f64.powi(-9)
    } else {
        (8.0 + m) * 2f64.powi(e as i32 - 10)
    };
    if byte & 128 == 0 {
        size
    } else {
        -size
    }
}

/// The numbers of the tensor `name` of the tiny model: a hash of the name and the place, as the
/// file of published answers says. No two tensors have the same.
fn tensor(
    stored: LeafForm,
    CheckpointTensorWire { name, shape }: &CheckpointTensorWire,
) -> WideNumbers {
    let count = elements(shape);
    let centred = |i: u64, top: u64| (hash(name, i) % (2 * top + 1)) as f64 - top as f64;
    // A scale's byte is the exponent of a power of two, 127 above it.
    let power =
        |of: &str, first: u64, place: u64| 2f64.powi((first + hash(of, place) % 3) as i32 - 127);
    match stored {
        LeafForm::Bf16 if name.ends_with("norm.weight") => {
            (0..count).map(|i| 1.0 + centred(i, 63) / 128.0).collect()
        }
        LeafForm::Bf16 => (0..count)
            .map(|i| size_of(name) * centred(i, 127) / 128.0)
            .collect(),
        LeafForm::F32 => (0..count)
            .map(|i| size_of(name) * centred(i, (1 << 20) - 1) / 1_048_576.0)
            .collect(),
        LeafForm::Fp8 => {
            let (of, row, side) = (name.replace(".weight", ".scale"), shape[1], 128);
            let scale = |i: u64| {
                power(
                    &of,
                    116,
                    i / row / side * row.div_ceil(side) + i % row / side,
                )
            };
            let code = |i| hash(name, i) % 254;
            (0..count)
                .map(|i| e4m3((code(i) % 127) | ((code(i) / 127) << 7)) * scale(i))
                .collect()
        }
        LeafForm::Bytes => (0..count).map(|i| (hash(name, i) % 256) as f64).collect(),
        // A scale of FP4 codes is the byte of the file, which its operator reads.
        LeafForm::Scales => (0..count)
            .map(|i| (121 + hash(name, i) % 3) as f64)
            .collect(),
        LeafForm::Below(experts) => {
            let taken = shape[1];
            let of = |i: u64| {
                let x = hash(name, i / taken);
                (x % experts + i % taken * [1, 5, 7, 11][((x >> 32) % 4) as usize]) % experts
            };
            (0..count).map(|i| of(i) as f64).collect()
        }
    }
}

/// `precompute_freqs_cis`, in 64 bits.
fn frequencies(words: &[u64]) -> WideNumbers {
    let [dim, theta, factor, fast, slow, original] = [0, 1, 2, 3, 4, 5].map(|i| words[i] as f64);
    let place = |turns: f64| {
        dim * (original / (turns * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln())
    };
    let (low, high) = (
        place(fast).floor().max(0.0),
        place(slow).ceil().min(dim - 1.0),
    );
    let of = |i: f64| {
        let (f, ramp) = (
            theta.powf(-2.0 * i / dim),
            ((i - low) / (high - low)).clamp(0.0, 1.0),
        );
        f / factor * ramp + f * (1.0 - ramp)
    };
    (0..words[0] / 2).map(|i| of(i as f64)).collect()
}

/// The table of angles of the layers that see the window alone (`plain`) or of the others, in 64
/// bits: a row a position, the cosines, then the sines.
fn angles(c: &DeepSeek4Config, plain: bool) -> WideNumbers {
    let all = frequencies(&c.yarn_words(plain));
    let row = |p: u64| {
        [f64::cos, f64::sin]
            .map(|f| all.iter().map(|w| f(p as f64 * w)).collect::<Vec<_>>())
            .concat()
    };
    (0..c.max_context_tokens).flat_map(row).collect()
}

/// All weights of the tiny model.
pub fn weights(m: &DeepSeek4Model) -> TinyWeights {
    // The numbers are those that the published formats hold, whatever the form of `m`.
    weights_of(
        &m.config,
        tensors(&DeepSeek4Config {
            format: 0,
            ..m.config.clone()
        }),
    )
}

/// The numbers of the tensors of `leaves`, leaves in the published formats of a model `c` or of its
/// drafter.
pub fn weights_of(c: &DeepSeek4Config, leaves: Vec<NamedLeaf>) -> TinyWeights {
    let mut out = TinyWeights::new();
    for leaf in leaves {
        for t in &leaf.tensors {
            let row = match &t.name[..] {
                WINDOW_ANGLES => angles(c, true),
                ENTRY_ANGLES => angles(c, false),
                _ => tensor(leaf.stored, t),
            };
            out.insert(t.name.clone(), Rc::new(row));
        }
    }
    out
}

/// What each leaf holds, in the order of [`tensors`]: the numbers of its tensors, one tensor after
/// another.
pub fn by_leaf(m: &DeepSeek4Model, w: &TinyWeights) -> Vec<SharedNumbers> {
    joined(tensors(&m.config), w)
}

/// What each of `leaves` holds.
pub fn joined(leaves: Vec<NamedLeaf>, w: &TinyWeights) -> Vec<SharedNumbers> {
    let of = |leaf: NamedLeaf| match &leaf.tensors[..] {
        [one] => w[&one.name].clone(),
        many => Rc::new(
            many.iter()
                .flat_map(|t| w[&t.name].iter().copied())
                .collect(),
        ),
    };
    leaves.into_iter().map(of).collect()
}

/// Token `i` of the prompt of `n` tokens.
pub fn token(n: usize, i: usize) -> u64 {
    hash(&format!("prompt/{n}"), i as u64) % 300
}

/// The rows of the longest request that the CPU's kernels for blocks take.
const LONGEST: u64 = 512;
/// The rows of the block table.
const SLOTS: u64 = 32;

/// One of the small models with its pages.
pub struct Tiny {
    /// A file of expected answers, with its configuration. With blocks of 8 and of 128 they are
    /// those of the published code with vLLM's rounding at the places where the graph follows vLLM,
    /// except that the logits stay as the authors have them; `tiny_deepseek4_card.py`, written
    /// apart from the graph, puts the rounding in. With blocks of 4 they are the authors' own
    /// numbers.
    pub published: &'static str,
    /// Rows a page holds.
    pub page_rows: u64,
    /// Pages in the pool.
    pub pages: u64,
    /// The entries that the index takes. The file has answers for 512 alone.
    pub chosen: u64,
    /// The longest text in tokens, where that is another number than the file's.
    pub longest: Option<u64>,
}

impl Tiny {
    /// The model whose entries stand for `block` tokens: 8, with a window of 12, or 128, with one
    /// of 128 as published. A page holds whole blocks: two of 8, or one of 128. With 4 it is the
    /// model with both choices, as published: layers that see the window alone, that choose among
    /// entries of 4 words, and that see all of 128; and a router behind the third layer.
    pub fn of(block: u64) -> Tiny {
        match block {
            8 => Tiny {
                published: include_str!(
                    "../../hardware/bench/reference/tiny_deepseek4_blocks_8_card-but-logits-bf16.json"
                ),
                page_rows: 16,
                pages: 97,
                chosen: 512,
                longest: None,
            },
            128 => Tiny {
                published: include_str!(
                    "../../hardware/bench/reference/tiny_deepseek4_blocks_128_card-but-logits-bf16.json"
                ),
                page_rows: 128,
                pages: 13,
                chosen: 512,
                longest: None,
            },
            4 => Tiny {
                published: include_str!("../../hardware/bench/reference/tiny_deepseek4_full_authors.json"),
                page_rows: 128,
                pages: 13,
                chosen: 512,
                longest: None,
            },
            other => panic!("no model with blocks of {other}"),
        }
    }

    /// The `config.json`, as the file has it but for [`Tiny::chosen`].
    pub fn config(&self) -> String {
        let (_, rest) = self.published.split_once("\"config\": ").expect("a config");
        let (text, best) = (
            rest.split_once(",\n \"cases\"")
                .expect("the cases after it")
                .0,
            "\"index_topk\": 512",
        );
        assert_eq!(text.matches(best).count(), 1);
        let text = text.replace(best, &format!("\"index_topk\": {}", self.chosen));
        let Some(longest) = self.longest else {
            return text;
        };
        let (before, rest) = text
            .split_once("\"max_position_embeddings\": ")
            .expect("the longest text");
        let (_, after) = rest.split_once(',').expect("a number");
        format!("{before}\"max_position_embeddings\": {longest},{after}")
    }

    /// Its graph, in the formats of the file.
    pub fn model(&self) -> DeepSeek4Model {
        let config = DeepSeek4Config::read(&mut crate::config(&self.config()).expect("JSON"))
            .expect("config");
        DeepSeek4Model::new(config).expect("graph")
    }

    /// The rows of the block table and the entries of one, as the CPU's kernels read it.
    pub fn table(&self) -> (usize, usize) {
        (SLOTS as usize, (LONGEST / self.page_rows) as usize)
    }

    /// The `config.json` in 32-bit floats, which the CPU's kernels alone have.
    pub fn in_floats(&self) -> String {
        let (text, bf16) = (self.config(), "\"torch_dtype\": \"bfloat16\"");
        assert_eq!(text.matches(bf16).count(), 1);
        text.replace(bf16, "\"torch_dtype\": \"float32\"")
    }

    fn reader(&self) -> ConfigReader {
        crate::config(&self.in_floats()).expect("JSON")
    }

    /// Its reference model.
    pub fn reference(&self) -> Result<ReferenceModelWire, String> {
        reference_of(&WHOLE, &mut self.reader()).map_err(|e| format!("{e:?}"))
    }

    /// The numbers of each of its tensors, by name, as 32-bit floats: the codes and the scales too
    /// are such numbers there.
    pub fn stored(&self) -> BTreeMap<String, Vec<f32>> {
        weights(&self.model())
            .into_iter()
            .map(|(name, row)| (name, row.iter().map(|x| *x as f32).collect()))
            .collect()
    }

    /// It for a target whose tables of angles have `longest` rows and whose texts have at most
    /// `texts` tokens, or as many as the file says where those are fewer.
    pub fn no_longer_than(&self, longest: u64, texts: u64) -> TokenModel {
        let target = DeepSeek4 {
            longest: Some(longest),
            max_request_tokens: Some(texts),
            ..WHOLE
        };
        target.read(self.reader()).expect("a model")
    }

    /// The plans, one for each of [`CLASSES`] and those that load and store the table. Their
    /// contracts bound their parameters ([`state_ranges`]).
    pub fn plans(&self) -> Result<ReadPlans, String> {
        self.plans_of(&WHOLE.read(self.reader()).map_err(|e| format!("{e:?}"))?)
    }

    /// The model with reads of the last steps: its entries in a store that keeps every page, and
    /// its rows in stores behind the window, which give old pages back.
    pub fn with_windows(&self) -> TokenModel {
        DeepSeek4 {
            reads: WindowReads::LastSteps,
            ..WHOLE
        }
        .read(self.reader())
        .expect("a model")
    }

    /// The same of another model, in pages like this one's.
    pub fn plans_of(&self, model: &TokenModel) -> Result<ReadPlans, String> {
        self.plans_in(model, vec![self.pages])
    }

    /// The same with so many pages in each of the model's stores.
    pub fn plans_in(&self, model: &TokenModel, pages: Vec<u64>) -> Result<ReadPlans, String> {
        let at = Placement {
            device_kind: TARGET.to_string(),
            backend: TARGET.to_string(),
            devices: vec![DEVICE],
            rows_per_page: self.page_rows,
            pages,
            slots: SLOTS,
            recurrent_states: None,
            copy_digest: COPY_DIGEST.to_vec(),
            host_copy_digest: HOST_COPY_DIGEST.to_vec(),
            host_read_digest: HOST_READ_DIGEST.to_vec(),
            host_slice_digest: vec![6; 32],
        };
        let mut kernels = blocks_catalog();
        // The CPU's kernels take any number of rows; their entries list the classes that other
        // tests use.
        kernels.batch_buckets = vec![BatchBucketListWire {
            devices: 1,
            buckets: CLASSES.to_vec(),
        }];
        kernels
            .entries
            .iter_mut()
            .for_each(|e| e.covers.buckets = CLASSES.to_vec());
        let mut plans: ReadPlans = plans_on_gpus(model, &Parallelism::ONE, &kernels, &at)
            .map_err(|e| format!("{e:?}"))?
            .into();
        state_ranges(&mut plans.deployment);
        Ok(plans)
    }
}

/// The record classes, one plan each, of no more than 8 rows: tokens and pieces of prompts of up to
/// four requests, a token of one, a piece of one.
pub const CLASSES: [BatchBucketWire; 3] = [
    BatchBucketWire {
        requests: 4,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 8,
    },
];

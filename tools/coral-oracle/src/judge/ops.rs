//! **The op table**: each op id the judge knows, the rule its outputs are judged by (the output's
//! stored format comes from the plan, [`OpRule::at`]), and the meaning digest it is pinned to. The
//! judge is keyed by both: an unknown id or a digest other than the pinned one is refused
//! ([`lookup`]), so a changed op meaning forces a changed judge entry.
//!
//! The ids are the dense ops' (`coral-op-dense`: `coral/matmul`, `coral/rms-norm`, ...). Each
//! rounded one's rule is a row of the one table ([`crate::policy::RULES`]; [`ToleranceClass`]). The
//! lookups, slices and concatenations are exact. Copies with no op (the KV writes, the logits
//! permute) have no entry: the receipt compares their bytes through `copies_exact` and never calls
//! the judge.
//!
//! An operator of a family ([`crate::oracle::family`]) has its entry in the family's file, and
//! [`entry`] finds it there.
//!
//! The digests are the ops' meaning digests (`cargo coral meanings`), pinned in [`meanings`]: a
//! spec digest other than the pinned one, or an op whose meaning changed and is not pinned again,
//! is refused by name ([`lookup`]).

use super::relation::{OutMatch, Relation, ToleranceClass};
use super::stored::Elem;
use crate::oracle::family;
use crate::policy::Size;

/// **How an op's outputs are judged, whatever their stored format**: the format comes from the
/// plan's output port and is applied by [`OpRule::at`], so one op serves a bf16 and an f32 output
/// with one class (an op's `rel` states its bound as a function of the output's format, never per
/// kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpRule {
    /// Every byte the oracle's.
    Exact,
    /// Within the class's allowance at the output's format.
    Within {
        /// The tolerance class.
        class: ToleranceClass,
        /// How rows are matched.
        matching: OutMatch,
    },
    /// A discrete output judged through one latent witness, the latent read at the given format.
    Latent {
        /// The latent's tolerance class.
        class: ToleranceClass,
    },
    /// A discrete output judged by the op's own relation over its decoded inputs
    /// ([`Relation::Choice`]).
    Choice,
}

impl OpRule {
    /// **The relation at stored format `out`** (for a latent rule, the latent's format).
    ///
    /// # Errors
    /// A numeric or latent rule at a format that is not floating point (an integer output is exact
    /// or wrong).
    pub fn at(self, out: Elem) -> Result<Relation, String> {
        match self {
            OpRule::Exact => Ok(Relation::Exact),
            OpRule::Choice => Ok(Relation::Choice),
            _ if !out.is_floating() => {
                Err(format!("a numeric relation at the {} format", out.name()))
            }
            OpRule::Within { class, matching } => Ok(Relation::Within {
                class,
                elem: out,
                matching,
            }),
            OpRule::Latent { class } => Ok(Relation::Latent { class, elem: out }),
        }
    }
}

/// **One op the judge knows**: its id, its rule, and its pinned spec digest (`None` until `Meaning`
/// is defined).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpEntry {
    /// The op id, as a receipt key records it.
    pub id: &'static str,
    /// How its outputs are judged.
    pub rule: OpRule,
    /// The op's pinned spec digest.
    pub digest: Option<[u8; 32]>,
}

/// Within the allowance of rule `id` of the one table ([`crate::policy::RULES`]), rows matched each
/// at its own scale. An operator without a row does not compile.
const fn rounded(id: &str) -> OpRule {
    let rule = crate::policy::rule(id);
    assert!(rule.is_some(), "a rounded operator without a rule");
    match rule {
        Some(rule) => OpRule::Within {
            class: ToleranceClass(*rule),
            matching: OutMatch::Approximate,
        },
        // The line above ends the build.
        None => OpRule::Exact,
    }
}

/// The rate that op `id`'s rule has for the size `of`; 0 where it reads none, and for an operator
/// that is not rounded.
pub fn rate(id: &str, of: Size) -> f64 {
    match entry(id).map(|e| e.rule) {
        Some(OpRule::Within { class, .. }) => class.0.rate_of(of),
        _ => 0.0,
    }
}

/// Every op the judge knows, by id: the dense ops (`coral-op-dense`), each at its row of the one
/// table and pinned to its meaning digest ([`meanings`]); the sampler judged by its own relation.
pub const OPS: &[OpEntry] = &[
    OpEntry {
        id: "coral/matmul",
        rule: rounded("coral/matmul"),
        digest: Some(meanings::MATMUL),
    },
    OpEntry {
        id: "coral/rms-norm",
        rule: rounded("coral/rms-norm"),
        digest: Some(meanings::RMS_NORM),
    },
    OpEntry {
        id: "coral/attention",
        rule: rounded("coral/attention"),
        digest: Some(meanings::ATTENTION),
    },
    OpEntry {
        id: "coral/mla-attend-latent",
        rule: rounded("coral/mla-attend-latent"),
        digest: Some(meanings::ATTEND_LATENT),
    },
    OpEntry {
        id: "coral/attention-scaled",
        rule: rounded("coral/attention-scaled"),
        digest: Some(meanings::ATTENTION_SCALED),
    },
    OpEntry {
        id: "coral/rope-cos",
        rule: rounded("coral/rope-cos"),
        digest: Some(meanings::ROPE_COS),
    },
    OpEntry {
        id: "coral/rope-sin",
        rule: rounded("coral/rope-sin"),
        digest: Some(meanings::ROPE_SIN),
    },
    OpEntry {
        id: "coral/add",
        rule: rounded("coral/add"),
        digest: Some(meanings::ADD),
    },
    OpEntry {
        id: "coral/gated-silu",
        rule: rounded("coral/gated-silu"),
        digest: Some(meanings::GATED_SILU),
    },
    OpEntry {
        id: "coral/rms-norm-plus-one",
        rule: rounded("coral/rms-norm-plus-one"),
        digest: Some(meanings::RMS_NORM_PLUS_ONE),
    },
    OpEntry {
        id: "coral/gated-gelu-tanh",
        rule: rounded("coral/gated-gelu-tanh"),
        digest: Some(meanings::GATED_GELU_TANH),
    },
    OpEntry {
        id: "coral/scale",
        rule: rounded("coral/scale"),
        digest: Some(meanings::SCALE),
    },
    OpEntry {
        id: "coral/rotate",
        rule: rounded("coral/rotate"),
        digest: Some(meanings::ROTATE),
    },
    OpEntry {
        id: "coral/turn-cos",
        rule: rounded("coral/turn-cos"),
        digest: Some(meanings::TURN_COS),
    },
    OpEntry {
        id: "coral/turn-sin",
        rule: rounded("coral/turn-sin"),
        digest: Some(meanings::TURN_SIN),
    },
    OpEntry {
        id: "coral/rotate-pairs",
        rule: rounded("coral/rotate-pairs"),
        digest: Some(meanings::ROTATE_PAIRS),
    },
    // Data movement: every byte the oracle's (rope rows are a lookup into the pinned table and two
    // repeat-slices).
    OpEntry {
        id: "coral/lookup",
        rule: OpRule::Exact,
        digest: Some(meanings::LOOKUP),
    },
    OpEntry {
        id: "coral/lookup-rows",
        rule: OpRule::Exact,
        digest: Some(meanings::LOOKUP_ROWS),
    },
    OpEntry {
        id: "coral/slice",
        rule: OpRule::Exact,
        digest: Some(meanings::SLICE),
    },
    OpEntry {
        id: "coral/repeat-slice",
        rule: OpRule::Exact,
        digest: Some(meanings::REPEAT_SLICE),
    },
    OpEntry {
        id: "coral/concat",
        rule: OpRule::Exact,
        digest: Some(meanings::CONCAT),
    },
    // The word a step takes in: a choice between two words and a range test, exact.
    OpEntry {
        id: "coral/feed-word",
        rule: OpRule::Exact,
        digest: Some(meanings::FEED_TOKEN),
    },
    // The layers that carry a state.
    OpEntry {
        id: "coral/conv-step",
        rule: rounded("coral/conv-step"),
        digest: Some(meanings::CONV_STEP),
    },
    OpEntry {
        id: "coral/conv-shift",
        rule: OpRule::Exact,
        digest: Some(meanings::CONV_SHIFT),
    },
    OpEntry {
        id: "coral/gated-delta",
        rule: rounded("coral/gated-delta"),
        digest: Some(meanings::GATED_DELTA),
    },
    OpEntry {
        id: "coral/gated-delta-read",
        rule: rounded("coral/gated-delta-read"),
        digest: Some(meanings::GATED_DELTA_READ),
    },
    OpEntry {
        id: "coral/gated-sigmoid",
        rule: rounded("coral/gated-sigmoid"),
        digest: Some(meanings::GATED_SIGMOID),
    },
    // The sampler: its pick judged by the op's own relation (greedy exact; the cuts up to the op's
    // band).
    OpEntry {
        id: "coral/sample",
        rule: OpRule::Choice,
        digest: Some(meanings::SAMPLE),
    },
    // The experts: which ones, by the op's own relation; their weights, in units of what is stored,
    // stricter than the op, which counts units of bf16 whatever a kernel stores; the products and
    // the sum.
    OpEntry {
        id: "coral/expert-choice",
        rule: OpRule::Choice,
        digest: Some(meanings::EXPERT_CHOICE),
    },
    OpEntry {
        id: "coral/expert-weights",
        rule: rounded("coral/expert-weights"),
        digest: Some(meanings::EXPERT_WEIGHTS),
    },
    OpEntry {
        id: "coral/expert-product",
        rule: rounded("coral/expert-product"),
        digest: Some(meanings::EXPERT_PRODUCT),
    },
    OpEntry {
        id: "coral/expert-sum",
        rule: rounded("coral/expert-sum"),
        digest: Some(meanings::EXPERT_SUM),
    },
    // What a picture's encoder has besides.
    OpEntry {
        id: "coral/affine",
        rule: rounded("coral/affine"),
        digest: Some(meanings::AFFINE),
    },
    OpEntry {
        id: "coral/swap-axes",
        rule: OpRule::Exact,
        digest: Some(meanings::SWAP_AXES),
    },
    OpEntry {
        id: "coral/layer-norm",
        rule: rounded("coral/layer-norm"),
        digest: Some(meanings::LAYER_NORM),
    },
    OpEntry {
        id: "coral/gelu-tanh",
        rule: rounded("coral/gelu-tanh"),
        digest: Some(meanings::GELU_TANH),
    },
    OpEntry {
        id: "coral/mean-rows",
        rule: rounded("coral/mean-rows"),
        digest: Some(meanings::MEAN_ROWS),
    },
    // The first operator of a text whose request brings such rows.
    OpEntry {
        id: "coral/lookup-or-auxiliary",
        rule: rounded("coral/lookup-or-auxiliary"),
        digest: Some(meanings::LOOKUP_OR_AUX_INPUT),
    },
    // FP8's quantizer: its codes and scales of numbers within `policy::QUANT_SLACK` of those it
    // reads, compared exactly.
    OpEntry {
        id: "coral/quant-fp8-e4m3",
        rule: OpRule::Choice,
        digest: Some(meanings::QUANT_FP8),
    },
];

/// **The pinned meaning digests**, one per op: what `cargo coral meanings` computes from the text
/// of each op's `exact` and `rel` and every definition they reach. A changed meaning moves its
/// digest, so the judge refuses that op until its digest is pinned again here;
/// `the_pinned_meanings_are_cargo_coral_meanings` runs the command's computation on this checkout
/// and fails on any difference.
pub mod meanings {
    /// `coral/matmul` (`Matmul`).
    pub const MATMUL: [u8; 32] = [
        0xfe, 0x3a, 0xfe, 0xcf, 0xc3, 0x7a, 0x44, 0x6f, 0x5b, 0xf6, 0x16, 0x1e, 0x64, 0xde, 0x87,
        0xed, 0xb8, 0x1d, 0x27, 0x4c, 0x86, 0xdf, 0x2a, 0x57, 0xa2, 0xe3, 0x3e, 0x95, 0xd7, 0x64,
        0x50, 0xba,
    ];
    /// `coral/rms-norm` (`RmsNorm`).
    pub const RMS_NORM: [u8; 32] = [
        0x3e, 0x61, 0xe9, 0xb0, 0xcc, 0x07, 0x19, 0xc7, 0xc9, 0x4a, 0x5d, 0xc7, 0xca, 0xd5, 0x20,
        0xac, 0x55, 0xe7, 0x9f, 0x4c, 0xce, 0xb8, 0x75, 0xf7, 0x77, 0xf2, 0xad, 0x31, 0x46, 0xff,
        0x3b, 0x52,
    ];
    /// `coral/attention` (`Attend`).
    pub const ATTENTION: [u8; 32] = [
        0x15, 0x8d, 0x2b, 0x46, 0x44, 0xc3, 0x53, 0x36, 0x6c, 0x9a, 0xec, 0xe1, 0xe6, 0x58, 0xa7,
        0x21, 0xbd, 0x50, 0x6f, 0xf6, 0x83, 0xa0, 0xcc, 0x27, 0x87, 0x00, 0xd6, 0x4e, 0x45, 0xbb,
        0x04, 0x7d,
    ];
    /// `coral/mla-attend-latent` (`AttendLatent`).
    pub const ATTEND_LATENT: [u8; 32] = [
        0x46, 0x0a, 0x87, 0x1c, 0x93, 0xd3, 0x60, 0xce, 0x3e, 0x2f, 0x9a, 0xc9, 0xf3, 0x57, 0x20,
        0xc3, 0xf8, 0x95, 0xcc, 0x30, 0x31, 0xf5, 0x64, 0xd8, 0x88, 0x15, 0xe8, 0x48, 0xc1, 0xae,
        0x46, 0xd9,
    ];
    /// `coral/attention-scaled` (`AttendScaled`).
    pub const ATTENTION_SCALED: [u8; 32] = [
        0xb9, 0xb1, 0x46, 0x7b, 0x34, 0x06, 0xc4, 0x2e, 0xb2, 0x22, 0x0a, 0xc6, 0x97, 0x28, 0x7d,
        0x06, 0xaa, 0xfe, 0xa7, 0xc1, 0xd6, 0x05, 0x70, 0xd3, 0x9a, 0x62, 0x21, 0x11, 0x93, 0x1d,
        0x26, 0x59,
    ];
    /// `coral/rope-cos` (`RopeCos`).
    pub const ROPE_COS: [u8; 32] = [
        0xab, 0xec, 0xba, 0x8b, 0x1e, 0xa8, 0xab, 0xcd, 0x2b, 0xdd, 0xdc, 0x96, 0x79, 0xac, 0x53,
        0x69, 0x15, 0xf7, 0x8f, 0xe7, 0xa4, 0x4e, 0xf2, 0x2b, 0xef, 0xff, 0x04, 0x74, 0xbe, 0xfe,
        0x07, 0xea,
    ];
    /// `coral/rope-sin` (`RopeSin`).
    pub const ROPE_SIN: [u8; 32] = [
        0xae, 0x83, 0x98, 0x2b, 0xed, 0xfd, 0xfa, 0x0f, 0xc6, 0xf6, 0x53, 0x90, 0xb6, 0x37, 0x97,
        0x1c, 0xf1, 0x68, 0xcd, 0xc7, 0xaf, 0xdf, 0xcd, 0x13, 0x95, 0x8d, 0x3c, 0xd6, 0xd1, 0xc3,
        0x34, 0x4c,
    ];
    /// `coral/add` (`Add`).
    pub const ADD: [u8; 32] = [
        0x82, 0x02, 0x28, 0xf0, 0xf4, 0x09, 0x75, 0xef, 0x4a, 0xe6, 0xf0, 0x20, 0x2a, 0xe5, 0xf8,
        0xe6, 0x66, 0xaf, 0xe2, 0x7b, 0x13, 0x92, 0x11, 0xd8, 0x66, 0xd7, 0x38, 0x78, 0x64, 0x9a,
        0x13, 0xc5,
    ];
    /// `coral/gated-silu` (`GatedSilu`).
    pub const GATED_SILU: [u8; 32] = [
        0x3f, 0x9f, 0xe6, 0x18, 0x0e, 0x94, 0x69, 0x55, 0x26, 0x12, 0xe1, 0x53, 0xdb, 0x31, 0xec,
        0xc1, 0x3c, 0xe6, 0xdf, 0x54, 0x4a, 0x92, 0x19, 0x5d, 0x64, 0xa5, 0xa2, 0x3b, 0x78, 0xd0,
        0x7d, 0x5d,
    ];
    /// `coral/rotate` (`Rotate`).
    pub const ROTATE: [u8; 32] = [
        0x18, 0xdb, 0x82, 0xa4, 0x2b, 0x4a, 0x41, 0x12, 0xd4, 0xea, 0x1a, 0x0c, 0x3c, 0xa6, 0x01,
        0xb2, 0x2a, 0xbc, 0x68, 0x0b, 0xab, 0x9e, 0x9e, 0x59, 0x48, 0xd3, 0x82, 0x21, 0xc9, 0x63,
        0x3f, 0xea,
    ];
    /// `coral/turn-cos` (`TurnCos`).
    pub const TURN_COS: [u8; 32] = [
        0xdb, 0x4e, 0xf0, 0x8e, 0xe6, 0xe8, 0xec, 0xbd, 0x34, 0x47, 0x5c, 0xe6, 0x46, 0x0b, 0x66,
        0x82, 0xf9, 0xd8, 0xcb, 0xea, 0x08, 0xd2, 0xe8, 0x2b, 0x61, 0xa8, 0xe1, 0xbc, 0xb6, 0xce,
        0x2f, 0x7a,
    ];
    /// `coral/turn-sin` (`TurnSin`).
    pub const TURN_SIN: [u8; 32] = [
        0x51, 0x02, 0x46, 0x73, 0x8c, 0xf8, 0x3b, 0xed, 0xd6, 0xbc, 0x4b, 0xc0, 0xe2, 0xe8, 0x13,
        0x31, 0x07, 0x55, 0x76, 0x08, 0xc6, 0xfc, 0xe8, 0x87, 0x22, 0xb8, 0x25, 0x4d, 0xf3, 0xea,
        0x6b, 0x18,
    ];
    /// `coral/rotate-pairs` (`RotatePairs`).
    pub const ROTATE_PAIRS: [u8; 32] = [
        0xac, 0x8e, 0x5d, 0x42, 0xa5, 0xd4, 0x80, 0x1c, 0x16, 0xe9, 0x66, 0x48, 0x8a, 0x14, 0x4a,
        0x78, 0x3d, 0x6a, 0x94, 0x48, 0xe7, 0x40, 0x56, 0x2a, 0xeb, 0xd9, 0xf6, 0x0f, 0xb5, 0x12,
        0x98, 0xeb,
    ];
    /// `coral/lookup` (`Lookup`).
    pub const LOOKUP: [u8; 32] = [
        0x36, 0x66, 0xa6, 0xe3, 0x85, 0x4a, 0x75, 0xa1, 0x2a, 0x84, 0x8e, 0xba, 0x6d, 0xc0, 0xfe,
        0xd2, 0xdb, 0xa6, 0xca, 0xaa, 0x20, 0xd2, 0x4f, 0x8f, 0xf4, 0x9e, 0xf6, 0xe8, 0xae, 0x6a,
        0xd4, 0xdb,
    ];
    /// `coral/lookup-rows` (`LookupRows`).
    pub const LOOKUP_ROWS: [u8; 32] = [
        0x3a, 0xb7, 0x15, 0xfe, 0x26, 0x64, 0x0b, 0x82, 0x31, 0xf2, 0x87, 0x5a, 0x6a, 0xd7, 0x8c,
        0xb2, 0x1a, 0x33, 0xd7, 0x98, 0x32, 0x49, 0x46, 0x6d, 0xe7, 0xd4, 0xb5, 0x9c, 0xfe, 0x18,
        0x59, 0x6a,
    ];
    /// `coral/slice` (`Slice`).
    pub const SLICE: [u8; 32] = [
        0xba, 0x28, 0x7c, 0x4f, 0x3b, 0xea, 0x8e, 0x51, 0x82, 0x47, 0x14, 0xfd, 0x66, 0x4c, 0x6e,
        0x66, 0x7e, 0x79, 0xd7, 0x68, 0x55, 0x75, 0xc4, 0x41, 0xe7, 0xb4, 0x89, 0x95, 0xa6, 0xc4,
        0x22, 0xa3,
    ];
    /// `coral/repeat-slice` (`RepeatSlice`).
    pub const REPEAT_SLICE: [u8; 32] = [
        0xe8, 0xea, 0xf4, 0x5d, 0xeb, 0xa8, 0xde, 0xe2, 0x64, 0x27, 0x32, 0xd1, 0x28, 0xc5, 0x5b,
        0x13, 0x58, 0x51, 0xcf, 0x80, 0xa2, 0x78, 0xd7, 0xdb, 0x3b, 0x03, 0xea, 0x07, 0xff, 0x34,
        0x23, 0x90,
    ];
    /// `coral/concat` (`Concat`).
    pub const CONCAT: [u8; 32] = [
        0x76, 0x19, 0x36, 0xca, 0x19, 0x1a, 0x87, 0xf6, 0xdc, 0xfb, 0x69, 0x1a, 0x6c, 0x1c, 0xa0,
        0x6f, 0xa5, 0xd7, 0xdc, 0x05, 0x97, 0x13, 0xfc, 0x76, 0x3f, 0xc9, 0xa9, 0xcf, 0x23, 0xbf,
        0xce, 0x3f,
    ];

    /// `coral/sample` (`Sample`).
    pub const SAMPLE: [u8; 32] = [
        0x00, 0x9e, 0xef, 0x65, 0xe7, 0x68, 0xc9, 0x10, 0x9c, 0xe8, 0x4b, 0xd1, 0x1a, 0x6c, 0x5e,
        0xed, 0xfd, 0x84, 0x0b, 0x28, 0x56, 0x7a, 0x6a, 0x9d, 0x71, 0xf1, 0x7a, 0x05, 0xab, 0x05,
        0x46, 0x43,
    ];

    /// `coral/rms-norm-plus-one` (`RmsNormPlusOne`).
    pub const RMS_NORM_PLUS_ONE: [u8; 32] = [
        0x77, 0x8a, 0x41, 0x46, 0x4f, 0x47, 0xbd, 0x0c, 0xa2, 0x89, 0xb3, 0x23, 0x48, 0x24, 0x25,
        0x41, 0x9f, 0x41, 0xb6, 0x9c, 0x17, 0x9d, 0xfc, 0x04, 0x1e, 0x50, 0x6e, 0x84, 0xe4, 0x2a,
        0xfe, 0x5c,
    ];
    /// `coral/gated-gelu-tanh` (`GatedGeluTanh`).
    pub const GATED_GELU_TANH: [u8; 32] = [
        0x2b, 0x64, 0x84, 0x72, 0x7a, 0x83, 0x9a, 0x3c, 0x21, 0xeb, 0x5a, 0x7c, 0xec, 0x4f, 0xb4,
        0x01, 0x8f, 0x53, 0x68, 0xb4, 0xd6, 0x31, 0x3c, 0x0b, 0x39, 0x90, 0x6b, 0x18, 0xee, 0x0f,
        0xd0, 0xd3,
    ];
    /// `coral/scale` (`Scale`).
    pub const SCALE: [u8; 32] = [
        0x76, 0x29, 0x82, 0xaf, 0x0c, 0x66, 0x9c, 0x2a, 0xcd, 0x10, 0xa1, 0xc1, 0x5d, 0xa4, 0xfe,
        0xdf, 0x28, 0xf8, 0xd3, 0xc5, 0xf9, 0xfc, 0x00, 0x99, 0x9b, 0x7f, 0x2e, 0x66, 0xcc, 0xde,
        0x05, 0x83,
    ];
    /// `coral/feed-word` (`FeedToken`).
    pub const FEED_TOKEN: [u8; 32] = [
        0x67, 0x9f, 0x6d, 0x54, 0xad, 0xf1, 0x58, 0xfd, 0x81, 0x10, 0x36, 0xd4, 0x67, 0x62, 0xdb,
        0xf8, 0x19, 0x29, 0xac, 0x79, 0x1a, 0x9b, 0x4d, 0xc4, 0xa1, 0x01, 0xab, 0x7c, 0xb3, 0x86,
        0xfa, 0xeb,
    ];

    /// `coral/conv-step` (`ConvStep`).
    pub const CONV_STEP: [u8; 32] = [
        0xef, 0x52, 0xe2, 0x29, 0xfd, 0x4e, 0x5e, 0x0a, 0xd5, 0x86, 0x4f, 0x9e, 0x75, 0x55, 0x52,
        0xc6, 0x16, 0x9e, 0x64, 0x84, 0x38, 0x6d, 0x80, 0x3c, 0xc3, 0x26, 0xe0, 0x27, 0x45, 0x0b,
        0xf6, 0x5c,
    ];
    /// `coral/conv-shift` (`ConvShift`).
    pub const CONV_SHIFT: [u8; 32] = [
        0xcb, 0x57, 0xb3, 0x39, 0x9a, 0xf1, 0xc1, 0x9c, 0x32, 0x12, 0xf3, 0xa9, 0x9c, 0xd0, 0x0c,
        0x58, 0xc1, 0x6d, 0xd7, 0xa4, 0x31, 0x8f, 0x10, 0xf7, 0xc5, 0xaa, 0x6b, 0x00, 0x84, 0x66,
        0xfa, 0x11,
    ];
    /// `coral/gated-delta` (`GatedDelta`).
    pub const GATED_DELTA: [u8; 32] = [
        0xf9, 0x6a, 0x92, 0x36, 0x50, 0x5a, 0xec, 0x4a, 0x9c, 0xe9, 0xd4, 0x83, 0xb7, 0xc5, 0x9a,
        0xbe, 0x2c, 0xb2, 0x0b, 0x31, 0x27, 0xf1, 0x96, 0x76, 0x2b, 0x3b, 0xa1, 0xbd, 0x5a, 0xda,
        0xaa, 0xc2,
    ];
    /// `coral/gated-delta-read` (`GatedDeltaRead`).
    pub const GATED_DELTA_READ: [u8; 32] = [
        0x91, 0xa1, 0xa6, 0x3b, 0x91, 0x07, 0xb7, 0x76, 0x0c, 0x54, 0x5d, 0x8b, 0x47, 0x3e, 0xc4,
        0x13, 0x87, 0x09, 0x90, 0xa5, 0x31, 0x58, 0xb7, 0x98, 0x53, 0x85, 0x9f, 0x06, 0x33, 0xa5,
        0x52, 0x58,
    ];

    /// `coral/gated-sigmoid` (`GatedSigmoid`).
    pub const GATED_SIGMOID: [u8; 32] = [
        0x6c, 0xc5, 0x42, 0x52, 0x0a, 0xec, 0xcf, 0xf0, 0xe4, 0xe3, 0x3e, 0xfa, 0x89, 0xa5, 0x11,
        0x7f, 0xf2, 0x4c, 0xf8, 0x64, 0x73, 0x70, 0xf6, 0xb7, 0xc8, 0x82, 0x05, 0x36, 0xab, 0xe4,
        0x2e, 0x2c,
    ];

    /// `coral/expert-choice` (`ExpertChoice`).
    pub const EXPERT_CHOICE: [u8; 32] = [
        0xdd, 0xa2, 0x5b, 0x9b, 0x0b, 0xbd, 0xb1, 0xd7, 0x31, 0x36, 0x7b, 0x97, 0xd4, 0x5e, 0x4e,
        0xba, 0x0c, 0x86, 0xa1, 0x30, 0xac, 0x38, 0xc0, 0xb8, 0xcb, 0x1f, 0x04, 0x15, 0x20, 0xb6,
        0xdf, 0xf0,
    ];
    /// `coral/expert-weights` (`ExpertWeights`).
    pub const EXPERT_WEIGHTS: [u8; 32] = [
        0x85, 0xd0, 0x3c, 0x06, 0x16, 0x9a, 0x86, 0xf0, 0xb1, 0x3d, 0x43, 0x17, 0x86, 0x5e, 0xcd,
        0x0f, 0xce, 0x1b, 0x75, 0x28, 0x16, 0xe9, 0xee, 0x7d, 0x0e, 0x5c, 0x25, 0x5a, 0xbc, 0x37,
        0x0f, 0xff,
    ];
    /// `coral/expert-product` (`ExpertProduct`).
    pub const EXPERT_PRODUCT: [u8; 32] = [
        0x30, 0xa9, 0x1c, 0x48, 0xe2, 0x56, 0xc6, 0x3e, 0xa1, 0xec, 0x81, 0x63, 0x4c, 0x93, 0x97,
        0xab, 0x36, 0x49, 0x5f, 0x09, 0x83, 0xd5, 0xcf, 0xd8, 0xee, 0x40, 0xc8, 0x84, 0x32, 0x43,
        0x62, 0x0c,
    ];
    /// `coral/expert-sum` (`ExpertSum`).
    pub const EXPERT_SUM: [u8; 32] = [
        0x8f, 0x29, 0xab, 0xc7, 0x35, 0x0f, 0xb2, 0xc3, 0x6c, 0x23, 0x59, 0x79, 0x14, 0xc5, 0x42,
        0x4e, 0x82, 0x49, 0xef, 0x4d, 0xae, 0x23, 0x1b, 0xe3, 0x13, 0xd2, 0xee, 0x0c, 0xad, 0x10,
        0x3a, 0x18,
    ];

    /// `coral/quant-fp8-e4m3` (`QuantFp8`).
    pub const QUANT_FP8: [u8; 32] = [
        0xb3, 0xac, 0x3b, 0x7e, 0x52, 0x49, 0xf5, 0xcb, 0x0d, 0xb0, 0x92, 0xed, 0xcc, 0xfd, 0x63,
        0x3e, 0xa2, 0xf5, 0x28, 0xa2, 0x49, 0xb7, 0x29, 0x4b, 0x36, 0x1f, 0x5a, 0x17, 0xb1, 0x0d,
        0x84, 0x10,
    ];
    /// `coral/affine` (`AffineMap`).
    pub const AFFINE: [u8; 32] = [
        0xcd, 0xf2, 0x52, 0x4a, 0x28, 0x1a, 0x95, 0x94, 0xc9, 0xe2, 0x49, 0x30, 0xc0, 0x7f, 0x79,
        0x55, 0x7a, 0x51, 0xd7, 0xc1, 0x9d, 0xca, 0x7a, 0xb4, 0x7c, 0x59, 0x3c, 0xa2, 0xc2, 0x95,
        0x92, 0xf0,
    ];
    /// `coral/swap-axes` (`SwapAxes`).
    pub const SWAP_AXES: [u8; 32] = [
        0x34, 0x65, 0x5d, 0xf7, 0xac, 0x8a, 0x4a, 0x09, 0x4f, 0x35, 0x45, 0xdf, 0x8d, 0xf3, 0x11,
        0x8e, 0x1a, 0xb8, 0xcc, 0x27, 0xd3, 0xbe, 0x2c, 0xad, 0x78, 0x81, 0x63, 0x22, 0x70, 0xa3,
        0x1a, 0x4f,
    ];
    /// `coral/layer-norm` (`LayerNorm`).
    pub const LAYER_NORM: [u8; 32] = [
        0x21, 0x4e, 0xe4, 0xbd, 0x5f, 0xfc, 0x83, 0x83, 0xde, 0x67, 0xe0, 0xd9, 0x18, 0xa6, 0x27,
        0x10, 0xea, 0x72, 0x0a, 0xa8, 0xd3, 0x76, 0xb1, 0x78, 0xf0, 0x83, 0x57, 0x0e, 0x6c, 0xb7,
        0x78, 0xf9,
    ];
    /// `coral/gelu-tanh` (`GeluTanh`).
    pub const GELU_TANH: [u8; 32] = [
        0x60, 0x0a, 0x05, 0x96, 0x56, 0x95, 0x32, 0x68, 0x14, 0xd2, 0x8c, 0xfa, 0x06, 0xb7, 0x3c,
        0x26, 0x04, 0x0e, 0x30, 0xd9, 0x64, 0xb4, 0x07, 0xda, 0x20, 0x3f, 0xb3, 0xbc, 0x4f, 0xb5,
        0x72, 0x03,
    ];
    /// `coral/mean-rows` (`MeanRows`).
    pub const MEAN_ROWS: [u8; 32] = [
        0x72, 0x88, 0x98, 0x9b, 0x85, 0xed, 0xd3, 0xc8, 0x46, 0xa3, 0x58, 0x05, 0x25, 0x16, 0x76,
        0x67, 0x1f, 0x56, 0xa1, 0x4a, 0x70, 0x6e, 0x79, 0x61, 0x06, 0x9a, 0x82, 0xc3, 0xc4, 0x6f,
        0x11, 0xfc,
    ];
    /// `coral/lookup-or-auxiliary` (`LookupOrAuxiliary`).
    pub const LOOKUP_OR_AUX_INPUT: [u8; 32] = [
        0xcf, 0xe5, 0xc1, 0x09, 0xde, 0x37, 0x8b, 0x97, 0x73, 0x77, 0x0e, 0x10, 0x55, 0xe5, 0x1a,
        0xb7, 0xd5, 0x74, 0x19, 0x2b, 0x1d, 0x13, 0x5b, 0x1b, 0xdb, 0x47, 0x53, 0xbb, 0xb2, 0x25,
        0xbf, 0xf8,
    ];
    /// Each pinned op id with the type `cargo coral meanings` names it by.
    pub const TYPES: &[(&str, &str)] = &[
        ("coral/matmul", "Matmul"),
        ("coral/rms-norm", "RmsNorm"),
        ("coral/attention", "Attend"),
        ("coral/mla-attend-latent", "AttendLatent"),
        ("coral/attention-scaled", "AttendScaled"),
        ("coral/rope-cos", "RopeCos"),
        ("coral/rope-sin", "RopeSin"),
        ("coral/add", "Add"),
        ("coral/gated-silu", "GatedSilu"),
        ("coral/rms-norm-plus-one", "RmsNormPlusOne"),
        ("coral/gated-gelu-tanh", "GatedGeluTanh"),
        ("coral/scale", "Scale"),
        ("coral/rotate", "Rotate"),
        ("coral/turn-cos", "TurnCos"),
        ("coral/turn-sin", "TurnSin"),
        ("coral/rotate-pairs", "RotatePairs"),
        ("coral/lookup", "Lookup"),
        ("coral/lookup-rows", "LookupRows"),
        ("coral/slice", "Slice"),
        ("coral/repeat-slice", "RepeatSlice"),
        ("coral/concat", "Concat"),
        ("coral/feed-word", "FeedToken"),
        ("coral/sample", "Sample"),
        ("coral/conv-step", "ConvStep"),
        ("coral/conv-shift", "ConvShift"),
        ("coral/gated-delta", "GatedDelta"),
        ("coral/gated-delta-read", "GatedDeltaRead"),
        ("coral/gated-sigmoid", "GatedSigmoid"),
        ("coral/expert-choice", "ExpertChoice"),
        ("coral/expert-weights", "ExpertWeights"),
        ("coral/expert-product", "ExpertProduct"),
        ("coral/expert-sum", "ExpertSum"),
        ("coral/quant-fp8-e4m3", "QuantFp8"),
        ("coral/affine", "AffineMap"),
        ("coral/swap-axes", "SwapAxes"),
        ("coral/layer-norm", "LayerNorm"),
        ("coral/gelu-tanh", "GeluTanh"),
        ("coral/mean-rows", "MeanRows"),
        ("coral/lookup-or-auxiliary", "LookupOrAuxiliary"),
    ];
}

/// **The relation that node `op`'s output is judged by**, stored as `out`: the op's own, by the
/// line at its sizes where the table has one ([`crate::policy::SIZED`]). The judge of a whole unit
/// ([`crate::unit`]) goes by it.
///
/// # Errors
/// An op the table does not hold, or a numeric rule at a format that is not floating point.
pub fn relation(op: &crate::oracle::Op, out: Elem) -> Result<Relation, String> {
    let own = entry(op.id())
        .ok_or_else(|| format!("op {} is not in the judge's table", op.id()))?
        .rule;
    match (own, rule_of(op)) {
        (OpRule::Within { matching, .. }, Some(line)) => OpRule::Within {
            class: ToleranceClass(*line),
            matching,
        }
        .at(out),
        _ => own.at(out),
    }
}

/// The line of the table that holds for `op`, by its sizes where the table has one for them
/// ([`crate::policy::SIZED`]).
pub fn rule_of(op: &crate::oracle::Op) -> Option<&'static crate::policy::PolicyRule> {
    let words = match op {
        crate::oracle::Op::RmsNorm {
            places,
            width,
            eps_num,
            eps_den,
            ..
        } => {
            vec![*places as u64, *width as u64, *eps_num, *eps_den]
        }
        _ => Vec::new(),
    };
    crate::policy::rule_at(op.id(), &words)
}

/// The entry of op `id`, if the judge knows it: one of [`OPS`], else its family's.
pub fn entry(id: &str) -> Option<&'static OpEntry> {
    OPS.iter()
        .find(|e| e.id == id)
        .or_else(|| family::operator(id).map(|row| &row.entry))
}

/// **The relation of op `id` at spec digest `spec`, for an output stored as `out`**.
///
/// # Errors
/// An unknown id, an id with no pinned digest yet, a digest other than the pinned one, or a format
/// the rule does not take, each named.
pub fn lookup(id: &str, spec: &[u8; 32], out: Elem) -> Result<Relation, String> {
    let own: &[OpEntry] = entry(id).map_or(&[], std::slice::from_ref);
    lookup_in(own, id, spec, out)
}

/// [`lookup`] over table `table`.
///
/// # Errors
/// As [`lookup`].
pub fn lookup_in(
    table: &[OpEntry],
    id: &str,
    spec: &[u8; 32],
    out: Elem,
) -> Result<Relation, String> {
    let e = table
        .iter()
        .find(|e| e.id == id)
        .ok_or_else(|| format!("op {id:?}: the judge has no entry for it"))?;
    match e.digest {
        None => Err(format!(
            "op {id:?}: no spec digest is pinned yet (the op's Meaning is not defined)"
        )),
        Some(d) if &d != spec => Err(format!(
            "op {id:?}: spec digest {} is not the pinned {}",
            hex(spec),
            hex(&d)
        )),
        Some(_) => e.rule.at(out).map_err(|why| format!("op {id:?}: {why}")),
    }
}

/// Lowercase hex of `d`.
fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
#[path = "ops_tests.rs"]
mod tests;

//! **DeepSeek-V4's router and its cut gate** (`coral/routed-choice`, `coral/routed-weights`,
//! `coral/cut-gated-silu`). An expert's score is the root of the softplus of its logit. The choice
//! ranks by the score plus a bias, and the weights are the scores of those taken over their sum,
//! times a factor, without the bias.
//!
//! **A score has a room of its own.** The served kernels make `log(1 + exp(x))` in 32 bits. That
//! rounds `1 + exp(x)` by up to `2^-24`, and the root of it is `2^-12`: for a logit below some
//! -16.6 they have 0. The choice's meaning allows as much for each score
//! ([`ROUTED_CHOICE_SLACK_BITS`]), and the weights' rule says what it changes there: nothing beside
//! scores of a common size, and anything where all scores are as small.
use super::family::{rounded, tensor_of, FamilyOp, FamilyOperator, Words};
use super::{dense, experts, Members, Value};
use crate::inputs::routed as inputs;
use crate::judge::ops::{OpEntry, OpRule};
use crate::judge::stored::Elem;
use crate::mistakes::routed as mistakes;
use crate::policy::{GATED, SUMMED};
use coral_op_dense::routed::ROUTED_CHOICE_SLACK_BITS;
use coral_operator_values::math::root_softplus;

/// How far a kernel's score may be from the exact one.
const SLACK: f64 = 1.0 / (1u64 << ROUTED_CHOICE_SLACK_BITS) as f64;

/// What the rule of the weights adds, as its text says it.
const BESIDE: &str =
    "; and what scores that are each off by 1/2^12 change in a weight, no more than the factor";

/// The operators of this family.
pub const OPERATORS: &[FamilyOperator] = &[
    FamilyOperator {
        entry: rounded(
            "coral/cut-gated-silu",
            GATED,
            [
                0x34, 0x63, 0xda, 0xcb, 0x72, 0x57, 0x68, 0xa4, 0xa9, 0xa8, 0x10, 0x4c, 0x4b, 0x9e,
                0x55, 0xad, 0x27, 0xc7, 0xd8, 0x15, 0x0a, 0xd7, 0xf8, 0x5c, 0x98, 0xf6, 0x9e, 0xdb,
                0x83, 0x9b, 0x28, 0x0c,
            ],
        ),
        ty: "CutGatedSilu",
        beside: "",
        required: mistakes::CUT_REQUIRED,
        mistakes: mistakes::CUT,
        more: &[],
        words: &[16, 10, 1, 0],
        inputs: inputs::cut,
        formula: None,
    },
    FamilyOperator {
        entry: OpEntry {
            id: "coral/routed-choice",
            rule: OpRule::Choice,
            digest: Some([
                0x1d, 0xe4, 0x78, 0xa3, 0x72, 0x2d, 0xc7, 0xb6, 0x99, 0xa8, 0x70, 0x6c, 0x3f, 0xb6,
                0xec, 0x49, 0xe2, 0x9a, 0x1d, 0x1f, 0xb3, 0xcd, 0xa7, 0xad, 0xfa, 0xd2, 0x93, 0xc6,
                0x69, 0xec, 0xa5, 0x14,
            ]),
        },
        ty: "RoutedChoice",
        beside: "",
        required: mistakes::CHOICE_REQUIRED,
        mistakes: mistakes::CHOICE,
        more: &[],
        words: &[16, 2],
        inputs: inputs::choice,
        formula: None,
    },
    FamilyOperator {
        entry: rounded(
            "coral/routed-weights",
            SUMMED,
            [
                0xb5, 0x30, 0x45, 0xfe, 0x8b, 0x9c, 0xfd, 0x76, 0x97, 0x5d, 0x45, 0xe2, 0xa3, 0xc6,
                0x0b, 0xdf, 0xd2, 0x2c, 0x42, 0xbd, 0x59, 0x9a, 0x73, 0x78, 0x9a, 0xbb, 0x97, 0x7e,
                0xa0, 0xfb, 0xe4, 0x31,
            ],
        ),
        ty: "RoutedWeights",
        beside: BESIDE,
        required: mistakes::WEIGHTS_REQUIRED,
        mistakes: mistakes::WEIGHTS,
        more: &[],
        words: &[16, 2, 3, 2, 1],
        inputs: inputs::weights,
        formula: None,
    },
];

/// **An operator of this family with its words.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoutedOp {
    /// `coral/routed-choice` (experts, chosen): a logit for each expert; a bias for each.
    Choice {
        /// The experts in all.
        experts: usize,
        /// Those that a row takes.
        chosen: usize,
    },
    /// `coral/routed-weights` (experts, chosen, factor, over, format): the logits; the experts
    /// taken.
    Weights {
        /// The experts in all.
        experts: usize,
        /// Those that a row takes.
        chosen: usize,
        /// What the weights add up to.
        factor: f64,
    },
    /// `coral/cut-gated-silu` (length, limit, over, format): gates; ups.
    Cut {
        /// Numbers of a row.
        length: usize,
        /// Where both are cut.
        limit: f64,
    },
}

fn read(id: &str, w: &[u64]) -> Result<(RoutedOp, Option<Elem>), String> {
    let few = |experts: usize, chosen: usize| {
        (chosen <= experts)
            .then_some(())
            .ok_or_else(|| format!("{chosen} of {experts} experts"))
    };
    match id {
        "coral/routed-choice" => {
            let words = Words::of(w, 2, 2)?;
            let (experts, chosen) = (words.size(0)?, words.size(1)?);
            few(experts, chosen)?;
            Ok((RoutedOp::Choice { experts, chosen }, None))
        }
        "coral/routed-weights" => {
            let words = Words::of(w, 5, 4)?;
            let (experts, chosen) = (words.size(0)?, words.size(1)?);
            few(experts, chosen)?;
            let factor = w[2] as f64 / w[3] as f64;
            Ok((
                RoutedOp::Weights {
                    experts,
                    chosen,
                    factor,
                },
                words.format(4)?,
            ))
        }
        _ => {
            let words = Words::of(w, 4, 3)?;
            let (length, limit) = (words.size(0)?, w[1] as f64 / w[2] as f64);
            Ok((RoutedOp::Cut { length, limit }, words.format(3)?))
        }
    }
}

/// The numbers of operand `i`, all finite.
fn finite<'a>(args: &[Members<'a>], i: usize, len: usize) -> Result<&'a [f64], String> {
    let x = tensor_of(args, i, len)?.values;
    match x.iter().position(|x| !x.is_finite()) {
        Some(at) => Err(format!("number {at} of operand {i} is {}", x[at])),
        None => Ok(x),
    }
}

/// What a row's experts are ranked by.
///
/// # Errors
/// Operands that do not fit, or a number that is none.
pub(crate) fn ranking(args: &[Members<'_>], experts: usize) -> Result<Vec<f64>, String> {
    let (logits, bias) = (finite(args, 0, experts)?, finite(args, 1, experts)?);
    Ok(root_softplus(logits)
        .iter()
        .zip(bias)
        .map(|(s, b)| s + b)
        .collect())
}

/// The scores of those taken.
///
/// # Errors
/// Operands that do not fit, a logit that is none, and a number that names no expert.
pub(crate) fn taken(
    args: &[Members<'_>],
    experts: usize,
    chosen: usize,
) -> Result<Vec<f64>, String> {
    let scores = root_softplus(finite(args, 0, experts)?);
    let ids = experts::named(tensor_of(args, 1, chosen)?.values, experts)?;
    Ok(ids.into_iter().map(|e| scores[e]).collect())
}

/// Gates and ups, each cut to `limit`.
pub(crate) fn cut(gate: &[f64], up: &[f64], limit: f64) -> (Vec<f64>, Vec<f64>) {
    (
        gate.iter().map(|x| x.min(limit)).collect(),
        up.iter().map(|x| x.clamp(-limit, limit)).collect(),
    )
}

impl FamilyOp for RoutedOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(RoutedOp, Option<Elem>), String>> {
        OPERATORS
            .iter()
            .any(|row| row.entry.id == id)
            .then(|| read(id, w))
    }

    fn id(&self) -> &'static str {
        match self {
            RoutedOp::Choice { .. } => "coral/routed-choice",
            RoutedOp::Weights { .. } => "coral/routed-weights",
            RoutedOp::Cut { .. } => "coral/cut-gated-silu",
        }
    }

    fn row_len(&self) -> usize {
        match self {
            RoutedOp::Choice { chosen, .. } | RoutedOp::Weights { chosen, .. } => *chosen,
            RoutedOp::Cut { length, .. } => *length,
        }
    }

    fn arity(&self) -> usize {
        2
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        match *self {
            // The choice with no slack.
            RoutedOp::Choice { experts, chosen } => {
                experts::ranked(&ranking(args, experts)?, chosen)
            }
            RoutedOp::Weights {
                experts,
                chosen,
                factor,
            } => {
                let scores = taken(args, experts, chosen)?;
                let (sum, off) = (scores.iter().sum::<f64>(), chosen as f64 * SLACK);
                if sum == 0.0 {
                    return Err("scores too small for 64 bits".into());
                }
                let also = |s: &f64| {
                    if off < sum {
                        (SLACK + s / sum * off) / (sum - off) * factor
                    } else {
                        factor
                    }
                };
                let values: Vec<f64> = scores.iter().map(|s| factor * s / sum).collect();
                // The score's few functions, the sum and the quotient, with room.
                let bounds = values.iter().map(|x| x * 2f64.powi(-40)).collect();
                Ok(Value {
                    also: scores.iter().map(|s| also(s).min(factor)).collect(),
                    ..Value::of(values, bounds)
                })
            }
            RoutedOp::Cut { length, limit } => {
                let (gate, up) = cut(finite(args, 0, length)?, finite(args, 1, length)?, limit);
                dense::silu_mul(&gate, &up)
            }
        }
    }

    fn is_choice(&self) -> bool {
        matches!(self, RoutedOp::Choice { .. })
    }

    fn chooses(&self, args: &[Members<'_>], ids: &[f64]) -> Result<(), String> {
        match *self {
            RoutedOp::Choice { experts, chosen } if ids.len() == chosen => {
                experts::best_of(&ranking(args, experts)?, ids, 2.0 * SLACK)
            }
            _ => Err(format!("{} experts for {self:?}", ids.len())),
        }
    }
}

#[cfg(test)]
#[path = "routed_tests.rs"]
mod tests;

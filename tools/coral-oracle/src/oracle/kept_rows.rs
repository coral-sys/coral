//! **What DeepSeek-V4 keeps of a row** (`coral/mx-codes`, `coral/mx-scales`), and the norm without
//! a weight in front of its queries (`coral/rms-scale`).
//!
//! A kept row is rounded as `coral/quant-mx` rounds a product's, but its codes and its scales are
//! stored apart, so each is a result of its own. Both have the quantizer's rule ([`super::quant`]):
//! a number beside the middle of two codes may get either, and a group beside a power of two times
//! 448 either scale. Where no output holds the row, each of its numbers may be what a right kernel
//! has there, within its bound. Which of the two a kernel took for its codes is not held against
//! the scale that it stored.
use super::family::{rounded, tensor_of, FamilyOp, FamilyOperator, Words};
use super::quant::{accepts_codes, accepts_scales, two_parts, Quant};
use super::{dense, Members, Value};
use crate::inputs::{fp8, norms};
use crate::judge::ops::{OpEntry, OpRule};
use crate::judge::stored::Elem;
use crate::mistakes::{fp8 as of_codes, norm as of_norm};
use crate::policy::SUMMED;

/// The operators of this family.
pub const OPERATORS: &[FamilyOperator] = &[
    FamilyOperator {
        entry: OpEntry {
            id: "coral/mx-codes",
            rule: OpRule::Choice,
            digest: Some([
                0x31, 0x7f, 0x37, 0xfd, 0x45, 0x10, 0xf6, 0xde, 0x3d, 0x10, 0x17, 0x18, 0xfb, 0x14,
                0xdf, 0x99, 0x33, 0x31, 0x43, 0x7a, 0xa4, 0xe2, 0x41, 0xc4, 0x2f, 0x96, 0xd1, 0xb7,
                0x52, 0x28, 0x4d, 0x3b,
            ]),
        },
        ty: "MxCodes",
        beside: "",
        required: of_codes::MX_REQUIRED,
        mistakes: of_codes::MX_CODES,
        more: &[],
        // Two groups of four.
        words: &[8, 4, 8, 33],
        inputs: fp8::mx,
        formula: None,
    },
    FamilyOperator {
        entry: OpEntry {
            id: "coral/mx-scales",
            rule: OpRule::Choice,
            digest: Some([
                0xc8, 0xd9, 0xe3, 0xdd, 0xd8, 0x51, 0x7c, 0xe3, 0x3d, 0x95, 0x43, 0x74, 0xf0, 0x3f,
                0x0d, 0x4e, 0x2a, 0x55, 0x2f, 0x99, 0x9c, 0xc4, 0xf4, 0x24, 0x20, 0x89, 0x32, 0xc9,
                0x05, 0xd2, 0xd0, 0xf6,
            ]),
        },
        ty: "MxScales",
        beside: "",
        required: of_codes::MX_SCALES_REQUIRED,
        mistakes: of_codes::MX_SCALES,
        more: &[],
        // Two groups of four.
        words: &[8, 4, 8, 33],
        inputs: fp8::mx,
        formula: None,
    },
    FamilyOperator {
        entry: rounded(
            "coral/rms-scale",
            SUMMED,
            [
                0xf2, 0xd9, 0x57, 0x4d, 0x51, 0x4c, 0x65, 0xc3, 0xab, 0xd9, 0xf1, 0x41, 0xb4, 0x86,
                0x2e, 0x4d, 0x3c, 0x91, 0xc6, 0x7d, 0x20, 0xad, 0x81, 0xee, 0x67, 0x23, 0x2a, 0x98,
                0x48, 0x05, 0x2c, 0xa7,
            ],
        ),
        ty: "RmsScale",
        beside: "",
        required: of_norm::SCALE_REQUIRED,
        mistakes: of_norm::SCALE,
        more: of_norm::SCALE_MORE,
        words: &[2, 8, 1, 100_000, 0],
        inputs: norms::scale,
        formula: None,
    },
];

/// **An operator of this family with its words.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KeptOp {
    /// `coral/mx-codes` (length, group, bits, least): the number of each code.
    Codes(Quant),
    /// `coral/mx-scales`, the same words: a scale a group.
    Scales(Quant),
    /// `coral/rms-scale` (rows, width, epsilon as numerator and denominator, format): each row over
    /// the root of its mean square and the epsilon.
    Norm {
        /// Rows.
        rows: usize,
        /// Numbers of a row.
        width: usize,
        /// The epsilon's numerator.
        num: u64,
        /// Its denominator.
        den: u64,
    },
}

fn read(id: &str, w: &[u64]) -> Result<(KeptOp, Option<Elem>), String> {
    match id {
        "coral/mx-codes" => Ok((KeptOp::Codes(Quant::of_mx(w)?), None)),
        "coral/mx-scales" => Ok((KeptOp::Scales(Quant::of_mx(w)?), None)),
        _ => {
            let words = Words::of(w, 5, 4)?;
            Ok((
                KeptOp::Norm {
                    rows: words.size(0)?,
                    width: words.size(1)?,
                    num: w[2],
                    den: w[3],
                },
                words.format(4)?,
            ))
        }
    }
}

impl FamilyOp for KeptOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(KeptOp, Option<Elem>), String>> {
        OPERATORS
            .iter()
            .any(|row| row.entry.id == id)
            .then(|| read(id, w))
    }

    fn id(&self) -> &'static str {
        match self {
            KeptOp::Codes(_) => "coral/mx-codes",
            KeptOp::Scales(_) => "coral/mx-scales",
            KeptOp::Norm { .. } => "coral/rms-scale",
        }
    }

    fn row_len(&self) -> usize {
        match self {
            KeptOp::Codes(q) => q.width,
            KeptOp::Scales(q) => q.width / q.group,
            KeptOp::Norm { width, .. } => *width,
        }
    }

    fn arity(&self) -> usize {
        1
    }

    fn takes_a_bound(&self, i: usize) -> bool {
        i == 0
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let exact = |x: Vec<f64>| Value::of(x, vec![]);
        match *self {
            KeptOp::Codes(q) => {
                let (codes, _) = two_parts(q, tensor_of(args, 0, q.width)?.values)?;
                Ok(exact(codes))
            }
            KeptOp::Scales(q) => {
                let (_, scales) = two_parts(q, tensor_of(args, 0, q.width)?.values)?;
                Ok(exact(scales))
            }
            KeptOp::Norm {
                rows,
                width,
                num,
                den,
            } => {
                let x = tensor_of(args, 0, rows * width)?;
                dense::rms_norm(&x, &vec![1.0; width], width, num, den, 0)
            }
        }
    }

    fn accepts(&self, args: &[Members<'_>], got: &[f64]) -> Result<(), String> {
        match *self {
            KeptOp::Codes(q) => accepts_codes(q, tensor_of(args, 0, q.width)?, got),
            KeptOp::Scales(q) => accepts_scales(q, tensor_of(args, 0, q.width)?, got),
            KeptOp::Norm { .. } => Err("a norm's result has a line, and no choice".into()),
        }
    }
}

#[cfg(test)]
#[path = "kept_rows_tests.rs"]
mod tests;

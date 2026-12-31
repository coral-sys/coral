//! **A rounding to FP8 with a power of two as each group's scale, and its least one by a word**
//! (`coral/quant-mx` with 8 bits): what DeepSeek-V4 rounds the row of each product with. It is the
//! quantizer's form 1 with another least scale, so its value and its judge are that one's
//! ([`super::quant`]), and it has a row in the families' table for what is asked of it by id alone.
//! With 4 bits nobody judges it here.
use super::family::FamilyOperator;
use crate::inputs::fp8 as inputs;
use crate::judge::ops::{OpEntry, OpRule};
use crate::mistakes::fp8 as mistakes;

/// The operator.
pub const OPERATORS: &[FamilyOperator] = &[FamilyOperator {
    entry: OpEntry {
        id: "coral/quant-mx",
        rule: OpRule::Choice,
        digest: Some([
            0x95, 0x0d, 0x12, 0xbd, 0x38, 0x18, 0x4c, 0x2f, 0x34, 0x12, 0x95, 0x89, 0xbf, 0x9b,
            0xf3, 0xb2, 0x4a, 0x12, 0xcd, 0xd5, 0xc2, 0x71, 0x09, 0x66, 0x2d, 0x81, 0x4f, 0xca,
            0x8e, 0xa7, 0x51, 0xc9,
        ]),
    },
    ty: "QuantMx",
    beside: "",
    required: mistakes::MX_REQUIRED,
    mistakes: mistakes::MX,
    more: &[],
    // Two groups of four.
    words: &[8, 4, 8, 33],
    inputs: inputs::mx,
    formula: None,
}];

//! **The form in which a GPU's kernel reads the FP4 weights of experts**: the two operators by
//! which the host lays a checkpoint's codes and scales out while the weights are loaded, as a plan
//! builder takes them. `coral-op-quant` defines and proves the operators; the ids and the numbers
//! here are theirs. An application gives this form to its model's lines
//! (`coral_model_deepseek4::cards`).
#![forbid(unsafe_code)]

use coral_plan_schema::halves::LaidOperator;

/// The FP4 codes of whole matrices in tiles of 64 rows and 64 columns, two codes a byte
/// (`coral_op_quant::humming::tiled`).
pub const TILES: LaidOperator = LaidOperator {
    id: "coral/fp4-tiles",
    form: 0,
    block: [64, 64],
    in_a_byte: 2,
    more: 0,
};
/// Their scales, one a byte, in blocks of 64 rows and each less by a number that the model
/// says (`coral_op_quant::humming::card_scales`).
pub const SCALES: LaidOperator = LaidOperator {
    id: "coral/fp4-scales",
    form: 1,
    block: [64, 1],
    in_a_byte: 1,
    more: 1,
};

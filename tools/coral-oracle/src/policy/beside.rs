//! **Which rules a contract has beside its operators' lines** ([`beside`]), told from the contract
//! alone: how its kernels round. Whoever judges a run and whoever counts the lines of older rules
//! ask it here.
use super::RulesBeside;
use coral_plan_ir::data::{BodyNodeData, ContractData, OperandData, PolicyData};

/// **The launch that holds a square of 64 rows in 16 bits**
/// ([`crate::oracle::recurrent::square_room`]), by the digest that a contract names it by:
/// FlashInfer's gated delta rule over runs of rows on an H100 (`fi_gdn_prefill_rows_bf16`), whose
/// block holds one head of one run. The room is derived from that kernel's own rounding. vLLM's for
/// the MI210 round two other products, so their contracts keep the rule of one row.
pub const SQUARED: [u8; 32] = [
    0x3d, 0xc1, 0xbc, 0xe9, 0x77, 0xe9, 0xa3, 0xda, 0xd0, 0x1d, 0xfc, 0x07, 0xfa, 0x32, 0x6a, 0x58,
    0x07, 0x65, 0x39, 0x23, 0xdd, 0xdc, 0x72, 0x6e, 0x13, 0x15, 0x85, 0xa6, 0x85, 0x72, 0xcf, 0x60,
];

/// **Whether a launch of `c` is [`SQUARED`]**: then a gated delta rule over runs of rows has the
/// room for its squares.
#[must_use]
pub fn squares(c: &ContractData) -> bool {
    c.events
        .iter()
        .flat_map(|e| &e.launches)
        .any(|l| l.digest == SQUARED)
}

/// **The products of `c` whose row and weights are FP8 numbers**, a word for each node of its body:
/// a row that the body rounds, or a port that holds codes with scales; weights in such a port, or
/// slices of one. An H100 adds those in a way of its own ([`crate::oracle::cuts`]). A run on
/// another card gets no line for such a contract ([`RulesBeside::on`]).
#[must_use]
pub fn fp8_products(p: &PolicyData, c: &ContractData) -> Vec<bool> {
    let op = |j: u64| {
        p.ops
            .get(usize::try_from(c.body.get(usize::try_from(j).ok()?)?.op).ok()?)
            .map(|r| r.id.as_str())
    };
    let codec = |i: u64| {
        let port = c.inputs.get(usize::try_from(i).ok()?)?;
        p.codecs
            .get(usize::try_from(port.view.codec).ok()?)
            .map(|r| r.id.as_str())
    };
    let row = |n: &BodyNodeData| match n.args.first() {
        Some(OperandData::Body(j)) => op(*j) == Some("coral/quant-fp8-e4m3"),
        Some(OperandData::Input(i)) => codec(*i) == Some("coral/fp8-e4m3-blk"),
        _ => false,
    };
    let scaled = |a: &OperandData| {
        // A slice reads a node before it, so there are no more steps than nodes.
        let port = (0..c.body.len()).try_fold(a, |a, _| match a {
            OperandData::Body(j) if op(*j) == Some("coral/slice") => {
                c.body.get(usize::try_from(*j).ok()?)?.args.first()
            }
            a => Some(a),
        });
        matches!(port, Some(OperandData::Input(i)) if codec(*i) == Some("coral/fp8-e4m3-blk"))
    };
    let weights = |j: usize, n: &BodyNodeData| {
        let from = match op(j as u64) {
            Some("coral/matmul") => 1,
            Some("coral/expert-product") => 2,
            _ => return false,
        };
        n.args
            .get(from..)
            .is_some_and(|w| !w.is_empty() && w.iter().all(scaled))
    };
    c.body
        .iter()
        .enumerate()
        .map(|(j, n)| row(n) && weights(j, n))
        .collect()
}

/// **What the rules of `c` have beside its operators' lines.**
#[must_use]
pub fn beside(p: &PolicyData, c: &ContractData) -> RulesBeside {
    RulesBeside {
        squares: squares(c),
        fp8_sums: fp8_products(p, c).contains(&true),
    }
}

#[cfg(test)]
#[path = "beside_tests.rs"]
mod tests;

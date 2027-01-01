//! **The rows of the picture's encoder of Gemma 3 27B over eight ranks**, cut by its patches: up to
//! the last norm a rank computes 512 of the 4,096, behind it all of them
//! ([`crate::contracts::ranks::picture_cut`] and [`crate::contracts::ranks::picture`]).
use super::*;
use crate::catalog::offer::{said, RowSaid};
use crate::contracts::ranks::picture::{
    all_picture_biased_positions, all_picture_biased_sums, all_picture_biases, all_picture_gelus,
    all_picture_layer_norms, all_picture_means, all_picture_norms_plus_one, all_picture_products,
    all_picture_projections,
};

use crate::contracts::ranks::picture_cut::{
    all_picture_attends_rows, all_picture_biases_joined, all_picture_layer_norms_joined,
    all_picture_patches_cut,
};

/// Row `$row` of the contract `$contract`, whose live rows are pictures.
macro_rules! by_pictures {
    ($contract:ident, $row:literal) => {
        offered!(table_digest_of, RowSizes::Any, |n| {
            let (live, rows) = n.live("ROWS")?;
            $contract::variant($row, live, rows)
        })
    };
}

/// A bias and a second sum behind it. At the start of the encoder the positions are added, a table
/// of the model, and in a layer what its part read, a value of the picture. The operations and
/// their words are the same, so they are one entry: at the start the sum with the bias is the first
/// operand of the second sum, in a layer its second one. Row 1 of both is of
/// a rank's own patches.
fn biased_row(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    let first = match n {
        RowNumbers::Unasked(_) => true,
        RowNumbers::Need(need) => match &need.ops[..] {
            [_, biased, sum, ..] => sum.inputs.first().map(|i| i.base) == Some(biased.node.base),
            _ => return Err("the need has fewer operations than the entry covers"),
        },
    };
    if first {
        said(&all_picture_biased_positions::variant(1, live, rows)?)
    } else {
        said(&all_picture_biased_sums::variant(1, live, rows)?)
    }
}

/// In the order of the encoder: an eighth of the patches on each rank, up to the last norm.
/// What is behind it, the rows of the text's places, each rank has whole.
const ROWS: &[OfferedRow] = &[
    by_pictures!(all_picture_patches_cut, 0),
    by_pictures!(all_picture_products, 4),
    offered!(table_digest_of, RowSizes::Any, biased_row),
    by_pictures!(all_picture_layer_norms, 1),
    by_pictures!(all_picture_products, 5),
    by_pictures!(all_picture_biases, 2),
    by_pictures!(all_picture_biases_joined, 0),
    by_pictures!(all_picture_attends_rows, 0),
    by_pictures!(all_picture_products, 6),
    by_pictures!(all_picture_biases, 3),
    by_pictures!(all_picture_gelus, 1),
    by_pictures!(all_picture_products, 7),
    by_pictures!(all_picture_layer_norms_joined, 0),
    by_pictures!(all_picture_means, 0),
    by_pictures!(all_picture_norms_plus_one, 0),
    by_pictures!(all_picture_projections, 0),
];

/// **The kernels of the encoder cut by its patches**, on v6e. Its rows are of one picture a launch,
/// so `sizes` has that size alone.
#[must_use]
pub fn catalog_ranks_picture_cut(sizes: &[BatchBucketWire]) -> KernelCatalogWire {
    v6e::of_v6e(offer::ranks::catalog(&[ROWS], sizes))
}

/// Why a row of [`catalog_ranks_picture_cut`] gives no entry.
#[must_use]
pub fn faults_ranks_picture_cut(sizes: &[BatchBucketWire]) -> Vec<String> {
    offer::ranks::faults(&[ROWS], sizes)
}

#[cfg(test)]
#[path = "ranks_picture_tests.rs"]
mod tests;

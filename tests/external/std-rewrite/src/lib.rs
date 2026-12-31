//! A check of a rewritten graph, with the operators and the split laws of Coral's standard library.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a refusal carries what a user reads"
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

#[cfg(verus_keep_ghost)]
use coral::author::rewrite::data::cert_den;
use coral::author::rewrite::data::{GraphData, RewriteData};
#[cfg(verus_keep_ghost)]
use coral::author::rewrite::law::operator_semantics_of;
use coral::author::rewrite::{check_rewrites, GraphRefusal, GraphSpecs};
#[cfg(verus_keep_ghost)]
use coral::proof::eval::lemma_rewrites_keep_reference;
#[cfg(verus_keep_ghost)]
use coral::spec::preservation::rewrites_keep_reference;
use coral_std::ops::dense::operators::{DenseOperators, DensePositions};
use coral_std::rewrites::dense::PartitionLaws;
use vstd::prelude::*;

/// The laws that say when a split is right.
type Laws = PartitionLaws<DensePositions>;

verus! {

/// Whether the graph `reference` may be rewritten as `rewrites` say. After a yes, the rewritten
/// graph computes what `reference` computes.
pub fn check(reference: &GraphData, rewrites: &[RewriteData], rows: &GraphSpecs) -> (r: Result<
    (),
    GraphRefusal,
>)
    ensures
        r is Ok ==> rewrites_keep_reference(
            operator_semantics_of::<DenseOperators>(rows.ops@),
            reference.den(),
            cert_den(rewrites@),
        ),
{
    let mut steps = 0;
    let r = check_rewrites::<DenseOperators, Laws>(reference, rewrites, rows, &mut steps);
    proof {
        if r is Ok {
            lemma_rewrites_keep_reference(
                operator_semantics_of::<DenseOperators>(rows.ops@),
                reference.den(),
                cert_den(rewrites@),
            );
        }
    }
    r
}

} // verus!

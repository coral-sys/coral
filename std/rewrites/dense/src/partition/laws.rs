//! **The split laws of this crate as one list** ([`PartitionLaws`]), and the server's descriptions
//! of the operators that they add to a plan.
use crate::partition::law::Partition;
use crate::partition::section_law::SectionPartition;
use coral_graph_ir::list;
use vstd::prelude::*;

/// The laws for a list of operators whose positions `P` gives: the split of an operator over GPUs,
/// and the split of rows that hold several values one after another.
pub type PartitionLaws<P> = list![Partition<P>, SectionPartition<P>];

verus! {

/// The descriptions that [`operator_descriptions`] returns. They are in a static because neither a
/// function nor a constant as Verus compiles it can return a slice built of other functions'
/// values.
#[allow(clippy::redundant_static_lifetimes, reason = "as on the constants that Verus reads, the lifetime is named")]
exec static DESCRIPTIONS: [(&'static str, &'static str); 5] = [
    ("coral/slice", "cuts a value for the GPUs of a split, exactly"),
    ("coral/section-slice", "cuts each section of a row for the GPUs of a split, exactly"),
    ("coral/section-concat", "joins the parts of a row section by section, exactly"),
    ("coral/concat", "joins the parts of a split value, exactly"),
    (
        "coral/lookup-rows",
        "gives the rows of a table that this GPU holds and zeros for all others, exactly",
    ),
];

/// **The server's description of each operator that these laws add to a plan** and that is not one
/// of the model's. The server also names an operator that has no line here.
pub const fn operator_descriptions() -> &'static [(&'static str, &'static str)] {
    &DESCRIPTIONS
}

} // verus!

//! **The policy rows of the builder's plan**: what the plan data says of its operators, number
//! formats and step rule. The operators' rows and the rule's words are the token example's; the
//! formats are four.
#[cfg(verus_keep_ghost)]
pub use crate::data::{one_op, one_words, row_is};
#[cfg(verus_keep_ghost)]
use crate::size::rule_name;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::PolicyData;
use vstd::prelude::*;

verus! {

/// The format rows, in the builder's order.
pub open spec fn formats_right(specs: Seq<RegisteredSpec>) -> bool {
    &&& specs.len() == 4
    &&& row_is(specs[0], ("coral/f32"@, Seq::empty())) && row_is(
        specs[1],
        ("coral/i32"@, Seq::empty()),
    )
    &&& row_is(specs[2], ("coral/i64"@, Seq::empty())) && row_is(
        specs[3],
        ("coral/u32"@, Seq::empty()),
    )
}

/// The op rows, the format rows and the decode row of `p`.
pub open spec fn rows_right(p: PolicyData) -> bool {
    &&& p.ops@.len() == 6 && forall|i: int|
        0 <= i < 6 ==> row_is(#[trigger] p.ops@[i], one_op(i as nat))
    &&& formats_right(p.codecs@)
    &&& p.decode@.len() == 1 && row_is(p.decode@[0], (rule_name(), one_words()))
}

} // verus!

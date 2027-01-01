//! **Whether a plan's table names an operator that rounds in groups**: of one that does, the check
//! says nothing of a row with a number that no float holds (`crate::meaning::requests`,
//! `rounding_asked`). Of a plan whose table names none the statement asks what it asks of a drawn
//! token alone (`a_table_without_them_leaves_out_draws_alone`, `crate::proofs::cases::rounding`).
#[cfg(verus_keep_ghost)]
use crate::meaning::requests::rounded_operand;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_schema::data::RegisteredSpecWire;
use vstd::prelude::*;

verus! {

/// Whether the operator with this id rounds one of its operands so.
fn rounds(id: &str) -> (r: bool)
    ensures
        r == (rounded_operand(id@) is Some),
{
    same_text(id, "coral/quant-mx") || same_text(id, "coral/mx-codes") || same_text(
        id,
        "coral/mx-scales",
    ) || same_text(id, "coral/rounded-experts-and-product")
}

/// Whether the table names no such operator.
pub fn names_no_rounding(ops: &[RegisteredSpecWire]) -> (r: bool)
    ensures
        r == (forall|n: int|
            0 <= n < ops@.len() ==> rounded_operand((#[trigger] ops@[n]).id@) is None),
{
    let mut n: usize = 0;
    while n < ops.len()
        invariant
            n <= ops@.len(),
            forall|m: int| 0 <= m < n ==> rounded_operand((#[trigger] ops@[m]).id@) is None,
        decreases ops@.len() - n,
    {
        if rounds(ops[n].id.as_str()) {
            assert(rounded_operand(ops@[n as int].id@) is Some);
            return false;
        }
        n += 1;
    }
    true
}

} // verus!

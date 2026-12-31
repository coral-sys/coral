//! `reaching_defs_int_ok` for the miniature (the integer half of `reaching_defs_ok`), through the
//! plan verifier's `lemma_src_gives_int`: happens-before points forward in submission order
//! (`deployment`), unordered events do not conflict (`conflict_rules`), and the page-table range
//! has its source (`src_ok`).
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::reach_int::lemma_src_gives_int;
use crate::conflict_rules::*;
use crate::deployment::*;
use crate::src_ok::*;
use vstd::prelude::*;

verus! {

/// **`reaching_defs_int_ok` for the miniature.**
pub proof fn lemma_b1_reaching_defs_int_ok()
    ensures
        reaching_defs_int_ok(b1_deployment()),
{
    reveal(plan_accesses_safe);
    lemma_b1_plans_forward();
    lemma_b1_plans_have_contracts();
    lemma_b1_conflicts_ok();
    lemma_b1_reaching_src_ok();
    lemma_src_gives_int(b1_deployment());
}

} // verus!

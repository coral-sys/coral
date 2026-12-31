//! Rule::ReachingDefs, value half: the executable check (`reaching_values_ok`).
//!
//! Two passes, then the soundness lemmas:
//! - `nodes_order::check_nodes_ordered`: producers come first. For each input port, no unit at or
//!   after its reader defines the node that it reads; or the port reads an entry fact (a carried
//!   state), picks an entry of one (an output kept on the device) or is derived from one (a state
//!   in a slot); or it never has a member. `reach_values_entry::lemma_prod_ok_entry` turns this
//!   into the core's order, with coverage from the bindings check.
//! - `values_src::check_value_sources`: every read has a verbatim source with no writer between, or
//!   has no point at any argument (`values_src_but` with the ports that have no point, which
//!   `ports_direct` proves by hand).
//!
//! With the integer half (`reaching_defs_int_ok`, the integer rule's result) these give the core's
//! clause through `reach_values::lemma_values_sound_but`.
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
use crate::nodes_order::*;
use crate::reach_values::*;
use crate::reach_values_entry::*;
use coral_plan_ir::each_part::CheckExecutor;
use coral_plan_ir::refusal::*;
use std::sync::Arc;
use crate::values_src::*;
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

/// **Rule::ReachingDefs, values.** `hands` ask it of the plans.
pub fn check_values<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    ns: &Arc<NodesData>,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        plans_forward(d.den()),
        reaching_defs_int_ok(d.den()),
        bindings_static_ok(d.den()),
        links_ready(*d, **ns),
    ensures
        r is Ok ==> reaching_values_ok(d.den()),
{
    check_nodes_ordered(d, ns, hands, steps)?;
    check_value_sources(d, ns, hands, steps)?;
    proof {
        lemma_prod_ok_entry(d.den());
        lemma_values_sound_but(d.den(), empty_ports(d.den()));
    }
    Ok(())
}

} // verus!

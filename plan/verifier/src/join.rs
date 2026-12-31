//! The joins of `verify_plan`: conjuncts of `verified` that follow from checks already run, with no
//! pass of their own. Each lemma names the check whose result it reads.
use coral_plan_ir::bounds::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::plugin::library::*;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

/// **`laws_match`**: the reference graph's law tables are the policy environment's. Both are the
/// data's own law tables (`laws_den`) once `Library::check` has shown that the environment is the
/// one the tables give (`env_of`).
pub proof fn lemma_laws_match<L: ServedLibrary>(d: DeploymentData)
    requires
        L::env(d) == env_of::<L::Ops, L::Codecs>(d),
    ensures
        laws_match(d.den(), L::env(d)),
{
    reveal(GraphData::den);
}

/// **`plans_have_contracts`**, from Rule::InputBounds: every unit names a listed contract.
pub proof fn lemma_plans_have_contracts(d: DeploymentData)
    requires
        input_bounds_ok(d),
    ensures
        plans_have_contracts(d.den()),
{
    let dd = d.den();
    assert forall|q: int, u: int|
        0 <= q < dd.plans.len() && 0 <= u
            < dd.plans[q].units.len() implies dd.contracts.contains_key(
        #[trigger] dd.plans[q].units[u].contract,
    ) by {
        reveal(PlanData::den);
        lemma_bounds_unit(d, q, u);
    }
}

/// **`units_wf`**, from Rule::InputBounds: every plan uses at most `stream_cap()` streams and every
/// unit names one.
pub proof fn lemma_units_wf(d: DeploymentData)
    requires
        input_bounds_ok(d),
    ensures
        units_wf(d.den()),
{
    let dd = d.den();
    assert forall|q: int| 0 <= q < dd.plans.len() implies (#[trigger] dd.plans[q]).streams
        <= stream_cap() && forall|u: int|
        0 <= u < dd.plans[q].units.len() ==> (#[trigger] dd.plans[q].units[u]).stream
            < dd.plans[q].streams by {
        reveal(PlanData::den);
        lemma_bounds_streams(d, q);
        assert forall|u: int| 0 <= u < dd.plans[q].units.len() implies (
        #[trigger] dd.plans[q].units[u]).stream < dd.plans[q].streams by {
            lemma_bounds_unit(d, q, u);
        }
    }
}

} // verus!

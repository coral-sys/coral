//! **No output stays on the GPU for a later record** in a session of this deployment
//! (`lemma_kept_list`): no plan starts from one, since each entry fact is about the table, which
//! the load step gave, or about a word of the record's own step. So a record names its rows and
//! nothing beside them.
#[cfg(verus_keep_ghost)]
use super::{
    deploy::*,
    plan_numbers::*,
    fits::lemma_parts,
    is_run::OneParts,
    run::{n_records, plan_of},
    told::kept_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::PageReusePolicy,
    opened_ok::{lemma_opened_plan, opened_ok, plan_ok, OpenCtx},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::built_of::kept_of;
#[cfg(verus_keep_ghost)]
use coral_kernel_host::fill::FillKernel;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{asserts_den, DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::{keeps_outputs, kept_at, kept_pick};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

/// The load plan's one entry fact is about a value of the load step.
proof fn lemma_load_no_pick()
    ensures
        load_execution_plan().entry.len() == 1 && !kept_pick(load_execution_plan().entry[0]),
{
}

/// The token plan's four are about the table and the words of the record's own step.
proof fn lemma_token_no_pick(x: int)
    requires
        0 <= x < token_execution_plan().entry.len(),
    ensures
        !kept_pick(token_execution_plan().entry[x]),
{
    assert(token_execution_plan().entry.len() == 4);
    assert(x == 0 || x == 1 || x == 2 || x == 3);
}

/// No plan starts from a kept output.
proof fn lemma_no_pick(q: int, x: int)
    requires
        0 <= q < one_d().plans.len() && 0 <= x < one_d().plans[q].entry.len(),
    ensures
        !kept_pick(one_d().plans[q].entry[x]),
{
    lemma_parts();
    if q == LOAD_PLAN {
        lemma_load_no_pick();
    } else {
        lemma_token_no_pick(x);
    }
}

/// So no plan of the plan data leaves one.
proof fn lemma_keeps_none(raw: DeploymentData, p: int)
    requires
        raw.den() == one_d(),
    ensures
        !keeps_outputs(raw, p),
{
    hide(one_d);
    if keeps_outputs(raw, p) {
        reveal(keeps_outputs);
        reveal(kept_at);
        let (q, x) = choose|q: int, x: int| #[trigger] kept_at(raw, q, x);
        assert(raw.den().plans.len() == raw.plans@.len() && raw.den().plans[q]
            == raw.plans@[q].den());
        reveal(PlanData::den);
        assert(asserts_den(raw.plans@[q].entry@)[x] == raw.plans@[q].entry@[x].den());
        lemma_no_pick(q, x);
    }
}

/// **The list of kept outputs is empty at each record**, of a session whose records before run the
/// example's plans.
pub(crate) proof fn lemma_kept_list<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    q: nat,
)
    requires
        opened_ok::<B, FillKernel>(x.path.opened.0, c, x.path.host.0) && c.deployment == one_d(),
        q < n_records() && forall|j: int|
            0 <= j < q ==> (#[trigger] x.path.lists.2[j]).plan == plan_of(j as nat),
    ensures
        kept_of(x.producer_session_parts(), q as int) == kept_before(q),
{
    hide(one_d);
    assert(c.raw.den() == one_d() && c.raw.plans@.len() == 2) by {
        reveal(opened_ok);
        lemma_parts();
        assert(c.raw.den().plans.len() == c.raw.plans@.len());
    }
    assert forall|j: int| 0 <= j < q implies !x.path.opened.0.spec_plans()[(
    #[trigger] x.path.lists.2[j]).plan as int].spec_writes_kept_outputs() by {
        let p = x.path.lists.2[j].plan as int;
        assert(x.path.lists.2[j].plan == plan_of(j as nat));
        lemma_opened_plan::<B, FillKernel>(x.path.opened.0, c, x.path.host.0, p);
        lemma_keeps_none(c.raw, p);
        reveal(plan_ok);
    }
    x.lemma_none_kept(q as int);
}

} // verus!

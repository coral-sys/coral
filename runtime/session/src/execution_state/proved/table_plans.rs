//! **Which plans write the block table**: each update plan has a copy for the table of every GPU
//! (`lemma_copy_of`), and a record of any other plan after the load leaves it alone
//! (`lemma_other_leaves`). It calls no other file here.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::lemma_two_plans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_notes_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{
    lemma_path, lemma_state, lemma_state_table, path_holds, path_state,
};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_steps_shape;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::weights_sourced::loads_first;
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::{
    rows_of, table_opened, tables_of, updates_opened,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_words::{
    is_table, plan_never_writes_table, only_writers_write_table,
};
use coral_plan_ir::data::{DeploymentData, PlanData};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::only_upload::never_written;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The buffer's name in the core's words.
pub(super) open spec fn id_of(b: BufferIx) -> BufferId {
    BufferId(b.0 as nat)
}

/// The copy of an update plan that brings the run to the table's buffer `b`.
pub(super) proof fn lemma_copy_of(
    d: DeploymentData,
    us: Seq<UpdatePlan>,
    load: usize,
    size: (int, int),
    b: BufferIx,
    x: int,
) -> (c: int)
    requires
        table_opened(d, us, load, Some(size)),
        is_table(rows_of(us, Some(size)), b),
        0 <= x < us.len(),
    ensures
        0 <= c < us[x].copies@.len() && us[x].copies@[c].table == b,
{
    reveal(table_opened);
    reveal(updates_opened);
    reveal(is_table);
    let ts = tables_of(us[0]);
    let c = choose|c: int| 0 <= c < ts.len() && #[trigger] ts[c] == b;
    assert(tables_of(us[x]) == tables_of(us[0]));
    assert(tables_of(us[x])[c] == us[x].copies@[c].table);
    c
}

/// **A record of a plan that is none of table `t`'s update plans writes none of it**, but for the
/// load: a record of another table's update neither. It asks nothing of what the devices did, so it
/// holds of a record that has not ended too.
pub(super) proof fn lemma_other_leaves<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: int,
    b: BufferIx,
    q: int,
)
    requires
        path_holds(p, d, r),
        0 < q < r.invocations.len(),
        0 <= t < p.tables.len(),
        forall|z: int|
            0 <= z < p.update@[t].len() ==> (#[trigger] p.update@[t][z]).plan
                != r.invocations[q].plan,
        is_table(rows_of(p.update@[t], Some(p.tables[t].shape)), b),
        p.opened.1.raw.den() == d,
    ensures
        never_written(d, r.invocations[q].plan, id_of(b)),
{
    let (raw, v) = (p.opened.1.raw, r.invocations[q].plan as int);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_state_table(p, d, t);
    lemma_steps_shape(d, r);
    assert(v < raw.plans@.len() && p.opened.1.load_plan < raw.plans@.len()) by {
        assert(invocation_shape_ok(d, r.invocations[q]) && invocation_shape_ok(
            d,
            r.invocations[0],
        ));
        reveal(PlanData::den);
    }
    assert(v != p.opened.1.load_plan) by {
        reveal(loads_first);
    }
    assert(raw.plans@.len() == raw.plans.len());
    let ws = p.update@[t].map_values(|u: UpdatePlan| u.plan).push(p.opened.1.load_plan as usize);
    assert(!ws.contains(v as usize)) by {
        if ws.contains(v as usize) {
            let z = choose|z: int| 0 <= z < ws.len() && ws[z] == v as usize;
            if z < p.update@[t].len() {
                assert(p.update@[t][z].plan == v);
            }
        }
    }
    reveal(table_opened);
    reveal(only_writers_write_table);
    assert(plan_never_writes_table(raw, v, rows_of(p.update@[t], Some(p.tables[t].shape))));
    reveal(plan_never_writes_table);
    reveal(is_table);
}

/// No plan is in the lists of two tables.
pub(super) proof fn lemma_plans_apart<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    a: (int, int),
    b: (int, int),
)
    requires
        path_state(p, d),
        0 <= a.0 < p.tables.len() && 0 <= b.0 < p.tables.len() && a.0 != b.0,
        0 <= a.1 < p.update@[a.0].len() && 0 <= b.1 < p.update@[b.0].len(),
    ensures
        p.update@[a.0][a.1].plan != p.update@[b.0][b.1].plan,
{
    lemma_state_table(p, d, a.0);
    lemma_state_table(p, d, b.0);
    lemma_two_plans(p.update, a, b);
}

/// So a record that is no update writes none of any table: every update plan is of the kind
/// `Update`.
pub(super) proof fn lemma_no_update_leaves<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: int,
    b: BufferIx,
    q: int,
)
    requires
        path_holds(p, d, r),
        0 < q < r.invocations.len(),
        !(
        p.opened.0.spec_plans()[r.invocations[q].plan as int].spec_plan_invocation_kind() is Update),
        0 <= t < p.tables.len(),
        is_table(rows_of(p.update@[t], Some(p.tables[t].shape)), b),
        p.opened.1.raw.den() == d,
    ensures
        never_written(d, r.invocations[q].plan, id_of(b)),
{
    lemma_path(p, d, r);
    lemma_state_table(p, d, t);
    lemma_notes_kept(p, d, t);
    assert forall|z: int| 0 <= z < p.update@[t].len() implies (#[trigger] p.update@[t][z]).plan
        != r.invocations[q].plan by {
        assert(p.opened.0.spec_plans()[p.update@[t][z].plan as int].spec_plan_invocation_kind() is Update);
    }
    lemma_other_leaves(p, d, r, t, b, q);
}

} // verus!

//! **The list of the outputs that the GPUs keep, after a submission** (`lemma_submit_kept`): a
//! clause of the session's state.
#[cfg(verus_keep_ghost)]
use super::super::clauses::numbers_right;
#[cfg(verus_keep_ghost)]
use super::super::last_picks::lemma_kept_after;
#[cfg(verus_keep_ghost)]
use super::super::steps::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::readouts_sent::lemma_sent_lists;
use coral_runtime_execution::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{keys_opened, opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::kinds_opened;
use coral_runtime_execution::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_submit_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::{computes_value, keeps_outputs, kept_at};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::request_plans::computes;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::{bytes_only, proposes, units_bytes_only};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_unit_checked, name_facts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
use coral_spec::execution::plan_verifier::SemanticsEnv;
use vstd::prelude::*;

verus! {

/// **A plan that updates the block table writes no kept output, nor does a plan that copies**:
/// neither computes anything.
pub(super) proof fn lemma_update_keeps_none<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    q: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= q < o.spec_plans().len(),
        o.spec_plans()[q].spec_plan_invocation_kind() is Update
            || o.spec_plans()[q].spec_plan_invocation_kind() is Copies,
    ensures
        !o.spec_plans()[q].spec_writes_kept_outputs(),
{
    let po = o.spec_plans()[q];
    assert(plan_ok::<B, K>(po, c, k, o.spec_hosts(), q) && !computes(c.raw.plans@[q])) by {
        reveal(opened_ok);
        reveal(keys_opened);
        reveal(kinds_opened);
    }
    assert(po.spec_writes_kept_outputs() == keeps_outputs(c.raw, q)) by {
        reveal(plan_ok);
    }
    if keeps_outputs(c.raw, q) {
        reveal(keeps_outputs);
        let (p, e) = choose|p: int, e: int| #[trigger]
            kept_at(c.raw, p, e) && computes_value(c.raw, q, c.raw.plans@[p].entry@[e]);
        reveal(computes_value);
        reveal(computes);
        assert(computes_value(c.raw, q, c.raw.plans@[p].entry@[e]));
        assert(false);
    }
}

/// A plan of the kind `Proposes` only proposes.
pub(in crate::execution_state) proof fn lemma_kind_proposes<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    q: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= q < o.spec_plans().len(),
        o.spec_plans()[q].spec_plan_invocation_kind() is Proposes,
    ensures
        proposes(c.raw, q),
{
    reveal(opened_ok);
    reveal(keys_opened);
    reveal(kinds_opened);
    assert(plan_ok::<B, K>(o.spec_plans()[q], c, k, o.spec_hosts(), q));
}

/// **A plan that only proposes writes no kept output either**: its contracts compute nothing, and a
/// unit's binding names one node for each thing that its contract computes.
pub(super) proof fn lemma_pass_keeps_none<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    pe: SemanticsEnv,
    q: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        verified(c.raw.den(), pe),
        0 <= q < o.spec_plans().len(),
        o.spec_plans()[q].spec_plan_invocation_kind() is Proposes,
    ensures
        !o.spec_plans()[q].spec_writes_kept_outputs(),
{
    let (po, dd) = (o.spec_plans()[q], c.raw);
    assert(plan_ok::<B, K>(po, c, k, o.spec_hosts(), q) && proposes(dd, q) && q < dd.plans@.len()
        && name_facts(dd, c.keys)) by {
        reveal(opened_ok);
        reveal(keys_opened);
        reveal(kinds_opened);
    }
    assert(po.spec_writes_kept_outputs() == keeps_outputs(dd, q)) by {
        reveal(plan_ok);
    }
    if keeps_outputs(dd, q) {
        reveal(keeps_outputs);
        let (p, e) = choose|p: int, e: int| #[trigger]
            kept_at(dd, p, e) && computes_value(dd, q, dd.plans@[p].entry@[e]);
        reveal(computes_value);
        reveal(PlanData::den);
        let u = choose|u: int|
            0 <= u < dd.plans@[q].units@.len() && (
            #[trigger] dd.plans@[q].units@[u]).binding.body_nodes@.len() > 0;
        lemma_unit_checked(dd, c.keys, q as nat, u);
        assert(contract_of(dd.den(), q as nat, u).body.len() > 0) by {
            reveal(coral_plan_units::bindings::shape_ok);
            assert(dd.den().plans[q].units[u].binding == dd.plans@[q].units@[u].binding.den());
        }
        assert(bytes_only(dd.contracts@[dd.plans@[q].units@[u].contract.0 as int])) by {
            reveal(units_bytes_only);
        }
        reveal(ContractData::den);
        assert(false);
    }
}

/// **The session's list still is what the records on the list left**: a block table update leaves
/// the buffer alone, and the new record's own outputs replace the older ones if its plan writes the
/// buffer.
pub(in crate::execution_state) proof fn lemma_submit_kept<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        kept_right(
            t.new.last_picks,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (l0, l1, u) = (p0.lists.2, p1.lists.2, s.updates());
    let (k0, k1, opened) = (t.old.kinds@, t.new.kinds@, p1.opened.0.spec_plans());
    lemma_sent_lists(t, s);
    assert(kept_right(t.old.last_picks, k0, l0, opened) && path_state(p0, d)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(p0, d);
    assert(p0.next == l0.len()) by {
        assert(t.old.fault is None) by {
            reveal(sent_links);
        }
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    assert forall|q: int| l0.len() <= q < l1.len() && q < l0.len() + u implies !opened[(
    #[trigger] l1[q]).plan as int].spec_writes_kept_outputs() by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
        lemma_update_keeps_none::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, l1[q].plan as int);
    }
    assert(k1.subrange(0, k0.len() as int) =~= k0);
    assert(t.new.last_picks.named() == picks_after(t, s)) by {
        reveal(sent_ghosts);
    }
    lemma_kept_after((t.old.last_picks, t.new.last_picks), (k0, k1), (l0, l1), opened, u, s.kind);
}

} // verus!

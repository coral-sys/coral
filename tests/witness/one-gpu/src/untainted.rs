//! **No value of a run faulted or missed**, if every unit met its contract and no item of a kernel
//! faulted. The ten assumptions alone do not say it: `device_ok` holds as well of a run whose every
//! result is wrong, and the claim says nothing of a word with a fault or a miss in its history.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::run_miss::*;
use vstd::prelude::*;

verus! {

/// No item of the unit faulted, if it computes anything: an item with no body has no value of its
/// own.
pub open spec fn no_item_faulted(cx: CodecEnv, k: KernelContract, ev: UnitEvent) -> bool {
    k.body.len() > 0 ==> forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_faulted(cx, k, ev, i)
}

/// A correct item did not fault: its inputs decode, and each place of its outputs holds a number.
pub proof fn lemma_right_item(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        item_ok(sem, k, ev, i),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).view.rank >= 3,
    ensures
        !item_faulted(sem.codecs, k, ev, i),
{
    let (cx, m, a) = (sem.codecs, exit(ev), ev.args);
    let ins = item_inputs(cx, entry(ev), a, k, i)->0;
    if output_nonfinite(cx, k, ev, i) {
        let (o, pt) = choose|o: int, pt: Point|
            0 <= o < k.outputs.len() && #[trigger] point_ok(m, a, k.outputs[o].view, pt) && pt.len()
                >= 1 && pt[0] == i && view_scalar(cx, m, a, k.outputs[o].view, pt) == Some(
                Scalar::NonFinite,
            );
        assert(output_stored(
            cx,
            m,
            a,
            k.outputs[o],
            i,
            operand_vals(k, ev, ins, i, k.outputs[o].source),
        ));
        assert(in_box(a, pt, k.outputs[o].view.rank, k.outputs[o].view.bounds));
        assert(false);
    }
}

/// **No fault in a run**, if no item of a unit that computes faulted.
pub proof fn lemma_no_faults(cx: CodecEnv, d: Deployment, r: Run)
    requires
        forall|k: int, u: int|
            #![trigger r.invocations[k].units[u]]
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                ==> no_item_faulted(
                cx,
                contract_of(d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            ),
    ensures
        run_faults(cx, d, r) == ISet::<ValueId>::empty(),
{
    assert forall|id: ValueId| !run_faults(cx, d, r).contains(id) by {
        if run_faults(cx, d, r).contains(id) {
            let k = choose|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_faults(
                    cx,
                    d,
                    r.invocations[k],
                ).contains(id);
            let st = r.invocations[k];
            let u = choose|u: int|
                0 <= u < st.units.len() && #[trigger] unit_faults(
                    cx,
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                ).contains(id);
            let (c, ev) = (contract_of(d, st.plan, u), r.invocations[k].units[u]);
            assert(no_item_faulted(cx, c, ev));
            let ib = choose|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, c) && 0 <= ib.1 < c.body.len()
                    && item_faulted(cx, c, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    st.names,
                    plan_unit(d, st.plan, u).binding,
                    ib.0,
                    ib.1,
                ) == Some(id);
            assert(item_faulted(cx, c, ev, ib.0));
        }
    }
    assert(run_faults(cx, d, r) =~= ISet::<ValueId>::empty());
}

/// What each unit of a run has to show.
pub open spec fn unit_right(sem: Sem, d: Deployment, st: PlanInvocation, u: int) -> bool {
    let c = contract_of(d, st.plan, u);
    meets(c, sem, st.units[u]) && all_int_pre(c, st.units[u]) && no_item_faulted(
        sem.codecs,
        c,
        st.units[u],
    )
}

/// **The run's taint is empty**: so its claim speaks of every word that it gave out.
pub proof fn lemma_untainted(sem: Sem, d: Deployment, r: Run)
    requires
        forall|k: int, u: int|
            #![trigger r.invocations[k].units[u]]
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> unit_right(
                sem,
                d,
                r.invocations[k],
                u,
            ),
    ensures
        run_taint(sem, d, r) == ISet::<ValueId>::empty(),
{
    lemma_all_met_no_miss(sem, d, r);
    lemma_no_faults(sem.codecs, d, r);
    lemma_run_taint_split(sem, d, r);
    assert(run_taint(sem, d, r) =~= ISet::<ValueId>::empty());
}

} // verus!

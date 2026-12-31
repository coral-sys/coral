//! What an engine needs to show that no output is emitted after devices decided differently
//! (`emitted_decisions_match`), and what a right server has anyway.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{fits, judged_by, sem_with};
use coral_spec::serving::any_relation::Accepts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{buffer_device, contract_of, optimized_graph};
use coral_spec::execution::plan_verifier::{ArgFrame, Deployment, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    entry, exit, item_inputs, item_ok, operand_vals, output_stored,
};
use coral_spec::execution::kernel_contract::{KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::{
    decisions_match, decisions_stored, emitted_decisions_match, leaves_nothing_open,
    one_decision_on_two, one_right_answer, rests_on, invocation_decisions_match, stores_from,
    touches,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::eval::Sem;
use coral_spec::model::graph::OperatorGraph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, Point, point_ok, view_scalar};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
use coral_spec::execution::session::SessionTrace;
use coral_spec::serving::request::Served;
use vstd::prelude::*;

verus! {

/// **A right item's copies match**: each stores the one value of its body node. So the condition
/// refuses no server whose kernels gave right results.
pub proof fn lemma_right_item_matches(
    sem: Sem,
    f: ArgFrame,
    g: OperatorGraph,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        item_ok(sem, k, ev, i),
    ensures
        decisions_match(sem, f, g, k, ev, i),
{
    reveal(decisions_match);
    reveal(one_decision_on_two);
    let cx = sem.codecs;
    let ins = item_inputs(cx, entry(ev), ev.args, k, i)->0;
    assert forall|o: int, o2: int, p: Point, p2: Point|
        0 <= o < k.outputs.len() && 0 <= o2 < k.outputs.len() && one_decision_on_two(
            sem,
            f,
            g,
            k,
            o,
            o2,
        ) && #[trigger] point_ok(exit(ev), ev.args, k.outputs[o].view, p) && #[trigger] point_ok(
            exit(ev),
            ev.args,
            k.outputs[o2].view,
            p2,
        ) && p.len() >= 3 && p2.len() >= 3 && p[0] == i && p2[0] == i && p[1] == p2[1] && p[2]
            == p2[2] implies view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, p)
        == view_scalar(cx, exit(ev), ev.args, k.outputs[o2].view, p2) by {
        assert(output_stored(
            cx,
            exit(ev),
            ev.args,
            k.outputs[o],
            i,
            operand_vals(k, ev, ins, i, k.outputs[o].source),
        ));
        assert(output_stored(
            cx,
            exit(ev),
            ev.args,
            k.outputs[o2],
            i,
            operand_vals(k, ev, ins, i, k.outputs[o2].source),
        ));
    }
}

/// No decision of the contract `k` reaches outputs on two devices.
#[verifier::opaque]
pub open spec fn decides_on_one(f: ArgFrame, g: OperatorGraph, k: KernelContract) -> bool {
    forall|o: int, o2: int, b: int, x: BufferId, y: BufferId| #[trigger]
        stores_from(g, k, o, b, x) && #[trigger] stores_from(g, k, o2, b, y) ==> buffer_device(f, x)
            == buffer_device(f, y)
}

/// **An invocation in which each decision is made and used on one device has nothing to compare**,
/// whatever its kernels did.
pub proof fn lemma_one_decider_matches(sem: Sem, d: Deployment, r: PlanInvocation)
    requires
        forall|u: int|
            0 <= u < r.units.len() ==> decides_on_one(
                d.plans[r.plan as int].frame,
                optimized_graph(d),
                #[trigger] contract_of(d, r.plan, u),
            ),
    ensures
        invocation_decisions_match(sem, d, r),
{
    reveal(decisions_match);
    reveal(decides_on_one);
    reveal(invocation_decisions_match);
    let (f, g) = (d.plans[r.plan as int].frame, optimized_graph(d));
    assert forall|u: int| 0 <= u < r.units.len() implies decisions_stored(
        sem,
        f,
        g,
        #[trigger] contract_of(d, r.plan, u),
    ) by {
        reveal(decisions_stored);
        lemma_none_on_two(sem, f, g, contract_of(d, r.plan, u));
    }
    assert forall|u: int, i: int| 0 <= u < r.units.len() implies #[trigger] decisions_match(
        sem,
        f,
        g,
        contract_of(d, r.plan, u),
        r.units[u],
        i,
    ) by {
        lemma_none_on_two(sem, f, g, contract_of(d, r.plan, u));
    }
}

/// Then no two outputs store one decision on two devices.
proof fn lemma_none_on_two(sem: Sem, f: ArgFrame, g: OperatorGraph, k: KernelContract)
    requires
        decides_on_one(f, g, k),
    ensures
        forall|o: int, o2: int|
            0 <= o < k.outputs.len() && 0 <= o2 < k.outputs.len()
                ==> !#[trigger] one_decision_on_two(sem, f, g, k, o, o2),
{
    reveal(one_decision_on_two);
    reveal(decides_on_one);
    reveal(rests_on);
    assert forall|o: int, o2: int|
        0 <= o < k.outputs.len() && 0 <= o2
            < k.outputs.len() implies !#[trigger] one_decision_on_two(sem, f, g, k, o, o2) by {
        if one_decision_on_two(sem, f, g, k, o, o2) {
            let b = k.outputs[o].source->Body_0 as int;
            let (x, y) = choose|x: BufferId, y: BufferId| #[trigger]
                touches(k.outputs[o].view, x) && #[trigger] touches(k.outputs[o2].view, y)
                    && buffer_device(f, x) != buffer_device(f, y);
            assert(rests_on(k, b, b));
            assert(stores_from(g, k, o, b, x) && stores_from(g, k, o2, b, y));
        }
    }
}

/// **The condition holds by every measure that fits, if it holds by the served one.** A measure
/// that fits accepts, where a decision has no exact result, nothing that the served one refuses: so
/// an operator that leaves nothing open by the served measure leaves nothing open by that one, and
/// no decision has to be compared that had not to be before.
pub proof fn lemma_decisions_match_any(t: SessionTrace, rel: Accepts, w: Served)
    requires
        fits(t, rel) && emitted_decisions_match(t, w),
    ensures
        emitted_decisions_match(
            judged_by(t, rel),
            Served { sem: sem_with(t.opened.sem, rel), ..w },
        ),
{
    reveal(decisions_match);
    let (t2, sem, sem2, d) = (
        judged_by(t, rel),
        t.opened.sem,
        sem_with(t.opened.sem, rel),
        t.opened.d,
    );
    let w2 = Served { sem: sem2, ..w };
    let r = read_run(t, w).r;
    reveal(emitted_decisions_match);
    assert(read_run(t2, w2).r == r);
    lemma_derive_fields(d.reference_graph, d.cert);
    assert forall|e: int, k: int|
        0 <= e < r.emitted.len() && 0 <= k <= (#[trigger] r.emitted[e]).invocation && k
            < r.invocations.len() implies #[trigger] invocation_decisions_match(
        sem2,
        d,
        r.invocations[k],
    ) by {
        let st = r.invocations[k];
        assert(invocation_decisions_match(sem, d, st));
        reveal(invocation_decisions_match);
        let (f, g) = (d.plans[st.plan as int].frame, optimized_graph(d));
        assert forall|u: int| 0 <= u < st.units.len() implies decisions_stored(
            sem2,
            f,
            g,
            #[trigger] contract_of(d, st.plan, u),
        ) by {
            let c = contract_of(d, st.plan, u);
            assert(decisions_stored(sem, f, g, c));
            reveal(decisions_stored);
            assert forall|o: int, o2: int| #[trigger]
                one_decision_on_two(sem2, f, g, c, o, o2) implies one_decision_on_two(
                sem,
                f,
                g,
                c,
                o,
                o2,
            ) by {
                lemma_fewer_decisions(t, rel, f, c, o, o2);
            }
        }
        assert forall|u: int, i: int| 0 <= u < st.units.len() implies #[trigger] decisions_match(
            sem2,
            f,
            g,
            contract_of(d, st.plan, u),
            st.units[u],
            i,
        ) by {
            let (c, ev) = (contract_of(d, st.plan, u), st.units[u]);
            assert(decisions_match(sem, f, g, c, ev, i));
            assert forall|o: int, o2: int, p: Point, p2: Point|
                0 <= o < c.outputs.len() && 0 <= o2 < c.outputs.len() && one_decision_on_two(
                    sem2,
                    f,
                    g,
                    c,
                    o,
                    o2,
                ) && #[trigger] point_ok(exit(ev), ev.args, c.outputs[o].view, p)
                    && #[trigger] point_ok(exit(ev), ev.args, c.outputs[o2].view, p2) && p.len()
                    >= 3 && p2.len() >= 3 && p[0] == i && p2[0] == i && p[1] == p2[1] && p[2]
                    == p2[2] implies view_scalar(
                sem2.codecs,
                exit(ev),
                ev.args,
                c.outputs[o].view,
                p,
            ) == view_scalar(sem2.codecs, exit(ev), ev.args, c.outputs[o2].view, p2) by {
                lemma_fewer_decisions(t, rel, f, c, o, o2);
            }
        }
    }
}

/// What has to be compared by a measure that fits had to be compared by the served one.
proof fn lemma_fewer_decisions(
    t: SessionTrace,
    rel: Accepts,
    f: ArgFrame,
    c: KernelContract,
    o: int,
    o2: int,
)
    requires
        fits(t, rel),
        one_decision_on_two(sem_with(t.opened.sem, rel), f, optimized_graph(t.opened.d), c, o, o2),
    ensures
        one_decision_on_two(t.opened.sem, f, optimized_graph(t.opened.d), c, o, o2),
{
    reveal(one_decision_on_two);
    let (sem, sem2, d) = (t.opened.sem, sem_with(t.opened.sem, rel), t.opened.d);
    let b = c.outputs[o].source->Body_0 as int;
    let op = c.body[b].op;
    lemma_derive_fields(d.reference_graph, d.cert);
    if one_right_answer(sem, f, c, b) {
        reveal(one_right_answer);
        assert(leaves_nothing_open(sem2, op)) by {
            reveal(leaves_nothing_open);
            reveal(fits);
            assert forall|ins: Seq<Seq<Tensor>>, x: Tensor| #[trigger]
                (sem2.policy.rel)(op, ins, x) implies (sem2.policy.exact)(op, ins) is Some by {
                assert(rel(op, ins, x));
                if (sem.policy.exact)(op, ins) is None {
                    assert((sem.policy.rel)(op, ins, x));
                }
            }
        }
        assert(one_right_answer(sem2, f, c, b));
    }
}

} // verus!

//! **A wrong result that a word was computed from leaves the word out, by some relation that fits**
//! (`lemma_wrong_result_leaves_out`), whatever the served library accepts. It is why a session says
//! its claim for every relation: with one that accepts any numbers at a rounding operator, the
//! words computed from a wrong mask are clean and explained. Here it is said from the trace: of a
//! run that it can be, an item of a kernel that stored another value than the exact one, and an
//! output that was computed from that value.
#[cfg(verus_keep_ghost)]
use super::super::any_relation::{lemma_refused_is_missed, lemma_same_runs};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{fits, judged_by, sem_with, server_computes};
use coral_spec::serving::any_relation::Accepts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, env_matches, optimized_graph, plan_unit, policy_env_ok, invocation_taint,
};
use coral_spec::execution::plan_verifier::SemanticsEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    body_value_id, body_ins, entry, item_count, item_faulted, item_inputs, item_tainted,
    mirrors_agree, unit_taint,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{ancestor_closed, clean};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::exact_in_rel;
use coral_spec::model::eval::{Sem, Tensor, EvaluationContext};
use coral_spec::model::graph::{OpId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::input_ids;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::clean_outputs;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{read_run, rule_run, seen_read, word_place};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::join_right;
#[cfg(verus_keep_ghost)]
use crate::serving::seen_rule::lemma_seen_taint;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::run_of;
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{read_path, reads};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_taint, evaluation_context_of};
use vstd::prelude::*;

verus! {

/// One result of a run: body node `b` of item `i` of unit `u` of invocation `k`.
pub ghost struct ResultAt {
    /// The invocation.
    pub k: int,
    /// The unit.
    pub u: int,
    /// The item.
    pub i: int,
    /// The body node.
    pub b: int,
}

/// An output that was computed from a value of the run: output `j` of the steps `s` of a request of
/// rule `rule`, whose links are `l`, and the reads from it to the value.
pub ghost struct DependentOutput {
    /// The rule's number.
    pub rule: int,
    /// Its links.
    pub l: LinksV,
    /// The steps.
    pub s: Seq<StepId>,
    /// The output's place.
    pub j: nat,
    /// The reads.
    pub p: Seq<ValueId>,
}

/// The operator of that result, the inputs that it was computed from, and what was stored.
#[verifier::opaque]
pub open spec fn result_of(t: SessionTrace, w: Served, a: ResultAt) -> (
    OpId,
    Seq<Seq<Tensor>>,
    Tensor,
) {
    let st = read_run(t, w).r.invocations[a.k];
    let (c, ev) = (contract_of(t.opened.d, st.plan, a.u), st.units[a.u]);
    (
        c.body[a.b].op,
        body_ins(c, ev, item_inputs(t.opened.sem.codecs, entry(ev), ev.args, c, a.i)->0, a.i, a.b),
        ev.body_values[(a.i, a.b)],
    )
}

/// **It is wrong**: its item had all its inputs, finite, its operator has one exact result on them,
/// another value was stored, and the server did not compute it itself. `v` is the value of the
/// graph that it stands for.
#[verifier::opaque]
pub open spec fn wrong_result(t: SessionTrace, w: Served, a: ResultAt, v: ValueId) -> bool {
    let (r, d) = (read_run(t, w).r, t.opened.d);
    let st = r.invocations[a.k];
    let (c, ev) = (contract_of(d, st.plan, a.u), st.units[a.u]);
    let (op, ins, x) = result_of(t, w, a);
    &&& 0 <= a.k < r.invocations.len() && 0 <= a.u < st.units.len() && 0 <= a.i < item_count(
        entry(ev),
        ev.args,
        c,
    ) && 0 <= a.b < c.body.len()
    &&& !item_faulted(t.opened.sem.codecs, c, ev, a.i) && mirrors_agree(
        t.opened.sem.codecs,
        c,
        ev,
        a.i,
    )
    &&& (t.opened.sem.policy.exact)(op, ins) matches Some(z) && z != x
    &&& !server_computes(t, op)
    &&& body_value_id(entry(ev), ev.args, st.names, plan_unit(d, st.plan, a.u).binding, a.i, a.b)
        == Some(v)
}

/// What `sem` accepts, but for the one result `x` of `op` on `ins`.
#[verifier::opaque]
pub open spec fn refusing_one_result(
    sem: Sem,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
) -> Accepts {
    |o: OpId, i: Seq<Seq<Tensor>>, y: Tensor|
        (sem.policy.rel)(o, i, y) && !(o == op && i == ins && y == x)
}

/// It fits, if that result is not the exact one and the server does not compute the operator.
proof fn lemma_all_but_fits(
    t: SessionTrace,
    pe: SemanticsEnv,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
)
    requires
        policy_env_ok(pe) && env_matches(pe, t.opened.sem),
        (t.opened.sem.policy.exact)(op, ins) matches Some(z) && z != x,
        !server_computes(t, op),
        // The result is not one that goes in where a token does, or the same token from the leaf is
        // refused too.
        join_right(
            sem_with(t.opened.sem, refusing_one_result(t.opened.sem, op, ins, x)),
            t.opened.d,
            word_place(t.opened),
        ),
    ensures
        fits(t, refusing_one_result(t.opened.sem, op, ins, x)),
{
    reveal(fits);
    reveal(exact_in_rel);
    reveal(refusing_one_result);
}

/// A closed set that has the first value of a path of reads has each.
proof fn lemma_along_reads(w: EvaluationContext, k: ISet<ValueId>, p: Seq<ValueId>, m: int)
    requires
        read_path(w.operator_graph, w.step_graph, p) && 0 <= m < p.len(),
        ancestor_closed(w, k) && k.contains(p[0]),
    ensures
        k.contains(p[m]),
    decreases m,
{
    if m > 0 {
        lemma_along_reads(w, k, p, m - 1);
        assert(reads(w.operator_graph, w.step_graph, p[m - 1], p[m])) by {
            reveal(read_path);
            assert(reads(w.operator_graph, w.step_graph, p[m - 1], p[(m - 1) + 1]));
        }
        reveal(reads);
        let ids = input_ids(w.operator_graph, w.step_graph, p[m - 1]);
        let (i, j) = choose|i: int, j: int|
            0 <= i < ids.len() && 0 <= j < ids[i].len() && #[trigger] ids[i][j] == p[m];
        assert(k.contains(ids[i][j]));
    }
}

/// The value of a refused result is one that the run lost, by the relation that refuses it.
proof fn lemma_refused_is_lost(t: SessionTrace, rel: Accepts, w: Served, a: ResultAt, v: ValueId)
    requires
        wrong_result(t, w, a, v),
        ({
            let (op, ins, x) = result_of(t, w, a);
            !rel(op, ins, x)
        }),
    ensures
        run_taint(sem_with(t.opened.sem, rel), t.opened.d, read_run(t, w).r).contains(v),
{
    reveal(wrong_result);
    reveal(result_of);
    let (r, d, sem2) = (read_run(t, w).r, t.opened.d, sem_with(t.opened.sem, rel));
    let st = r.invocations[a.k];
    let (c, ev, b) = (
        contract_of(d, st.plan, a.u),
        st.units[a.u],
        plan_unit(d, st.plan, a.u).binding,
    );
    lemma_refused_is_missed(t.opened.sem, rel, c, ev, a.i, a.b);
    assert(item_tainted(sem2, c, ev, a.i)) by {
        reveal(item_tainted);
    }
    assert(unit_taint(sem2, c, b, ev, st.names).contains(v)) by {
        reveal(unit_taint);
        let ib = (a.i, a.b);
        assert(body_value_id(entry(ev), ev.args, st.names, b, ib.0, ib.1) == Some(v));
    }
    assert(invocation_taint(sem2, d, st).contains(v)) by {
        reveal(invocation_taint);
    }
    reveal(run_taint);
}

/// **A wrong result takes each output that was computed from it out of the claim, by a relation
/// that fits.** `rel` is what the served library accepts but for that one result. `o`: the output,
/// whose reads end at the wrong value. So of `answered_by_any` the part by `rel` says nothing of
/// this output, though the served relation may call it clean.
pub proof fn lemma_wrong_result_leaves_out(
    t: SessionTrace,
    pe: SemanticsEnv,
    w: Served,
    a: ResultAt,
    v: ValueId,
    o: DependentOutput,
) -> (rel: Accepts)
    requires
        policy_env_ok(pe) && env_matches(pe, t.opened.sem) && run_of(t, w),
        wrong_result(t, w, a, v),
        ({
            let (op, ins, x) = result_of(t, w, a);
            join_right(
                sem_with(t.opened.sem, refusing_one_result(t.opened.sem, op, ins, x)),
                t.opened.d,
                word_place(t.opened),
            )
        }),
        read_path(optimized_graph(t.opened.d), seen_read(t, w).r.step_graph, o.p) && o.p[0] == (
        ValueId { step: o.s[o.j as int], node: o.l.output }) && o.p.last() == v,
    ensures
        fits(t, rel),
        ({
            let (t2, w2) = (judged_by(t, rel), Served { sem: sem_with(t.opened.sem, rel), ..w });
            run_of(t2, w2) && !clean_outputs(rule_run(t2, w2, o.rule), o.l, o.s).contains(o.j)
        }),
{
    let (op, ins, x) = result_of(t, w, a);
    let rel = refusing_one_result(t.opened.sem, op, ins, x);
    assert(!rel(op, ins, x)) by {
        reveal(refusing_one_result);
    }
    assert((t.opened.sem.policy.exact)(op, ins) matches Some(z) && z != x && !server_computes(
        t,
        op,
    )) by {
        reveal(wrong_result);
    }
    lemma_all_but_fits(t, pe, op, ins, x);
    lemma_same_runs(t, rel, w);
    lemma_refused_is_lost(t, rel, w, a, v);
    let (t2, w2) = (judged_by(t, rel), Served { sem: sem_with(t.opened.sem, rel), ..w });
    let c = rule_run(t2, w2, o.rule);
    assert(c.sem == sem_with(t.opened.sem, rel) && c.r == seen_read(t, w).r && c.d == t.opened.d)
        by {
        reveal(run_of);
    }
    lemma_seen_taint(c.sem, c.d, read_run(t, w).r, word_place(t.opened));
    let (world, taint) = (evaluation_context_of(c.sem, c.d, c.r), run_taint(c.sem, c.d, c.r));
    let out = ValueId { step: o.s[o.j as int], node: o.l.output };
    if clean_outputs(c, o.l, o.s).contains(o.j) {
        assert(clean(world, taint, out)) by {
            reveal(clean_outputs);
        }
        let k = choose|k: ISet<ValueId>|
            k.contains(out) && ancestor_closed(world, k) && forall|x: ValueId| #[trigger]
                k.contains(x) ==> !taint.contains(x);
        assert(o.p.len() >= 1) by {
            reveal(read_path);
        }
        lemma_along_reads(world, k, o.p, o.p.len() - 1);
        assert(k.contains(v) && taint.contains(v));
    }
    rel
}

} // verus!

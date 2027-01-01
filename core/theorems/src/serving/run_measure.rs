//! **What the claim says by the run's own measure** (`run_accepts`, coral-spec, `any_relation`):
//! each number that a clean word was computed from that no decision and no host operator gave is
//! the exact one, or one that a call of this run computed from exactly the values that the graph
//! names there (`lemma_each_number_computed`). And so on back to the prompt and the weights, since
//! those values are of the same valuation.
//!
//! It is one more relation that fits (`lemma_run_accepts_fits`), so `theorem_release_any` gives the
//! claim by it and nothing new is asked of the engine. It says nothing of how right a kernel is: a
//! wrong mask is accepted (`control_wrong_mask_accepted`). A number that was computed from another
//! request's page is not (`control_another_requests_page`).
//!
//! **What an invocation vouches for.** A call is a witness only if what it stored is what its
//! invocation says that it computed (`control_stored_another_number`), if it stored it, each byte
//! (`control_skipped_write`), and if the invocation has each value that the result was computed
//! from (`control_operand_missing`). A value that a kernel has only inside itself is stored
//! nowhere, and of it the invocation says no more than its length: nothing here ties it to the
//! call's inputs or to what the call stored. What the theorems say holds however those values are
//! filled in, so also with the ones that the kernel had.
//!
//! **Whose wrong page.** What a call computed from is what stood in its input places when it began;
//! that it read them is not said. If the server gives a call another request's page, that is
//! another input, and the number is refused. A kernel that reads outside its bytes by itself is not
//! caught by it: that it does not is assumed of it (`device_safe`).
//!
//! The graph is the one that the plan runs: the model's, with the rewrites that verified startup
//! checked. Of an operator that two GPUs share, each part is an operator of that graph.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::any_relation::lemma_same_runs;
#[cfg(verus_keep_ghost)]
use crate::execution::right_contracts::theorem_right_contracts;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::explains_output;
use coral_spec::serving::any_relation::{Accepts, ExplanationCase};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{
    call_stored, claimed_by_any, computation, computed_in, fits, item_chain_whole, item_whole,
    judged_by, uses_served_relation, operand_there, output_written, run_accepts, sem_with,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    Operand, body_ins, carry_eval, entry, exit, extended_item, item_count, item_faulted,
    item_inputs, item_missed, item_ok, member_count, mirrors_agree, operand_vals, output_stored,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::in_item_chain;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{
    Outcome, Scalar, EvaluationContext, all_ok, explains, node_ok, ok_value, ok_values,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::exact_in_rel;
use coral_spec::execution::kernel_contract::{KernelContract, UnitEvent};
use coral_spec::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpKind, input_ids, is_pad};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::derive;
use coral_spec::model::graph::{OpId, ValueId};
use coral_spec::execution::memory::{Addr, Args, Mem, Point};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{cells_bytes, point_ok, view_scalar};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{is_answer_so_far, answered_by_any};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{one_client, reference_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{read_run, word_place};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::join_right;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::joins_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::serving::session::ItemV;
use coral_spec::execution::session::SessionTrace;
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_assumptions::{contract_right, kernel_units_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::run_misses;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{library_joins_tokens};
use vstd::prelude::*;

verus! {

/// Where a token goes in, every measure takes what the library accepts.
pub proof fn lemma_joins_use_served_relation(t: SessionTrace)
    ensures
        forall|n: GraphNodeId| #[trigger]
            word_place(t.opened).joins.contains(n) ==> uses_served_relation(
                t,
                optimized_graph(t.opened.d).nodes[n].op,
            ),
{
    reveal(joins_words);
}

/// **The run's own measure fits**, whatever the run, so the claim holds by it.
pub proof fn lemma_run_accepts_fits(t: SessionTrace, w: Served)
    requires
        exact_in_rel(t.opened.sem.policy) && library_joins_tokens(t),
    ensures
        fits(t, run_accepts(t, w)),
        claimed_by_any(t) ==> release_claim(judged_by(t, run_accepts(t, w))),
{
    let rel = run_accepts(t, w);
    assert(join_right(sem_with(t.opened.sem, rel), t.opened.d, word_place(t.opened))) by {
        lemma_joins_use_served_relation(t);
        reveal(join_right);
        reveal(run_accepts);
    }
    assert(fits(t, rel)) by {
        reveal(fits);
        reveal(run_accepts);
        reveal(exact_in_rel);
    }
    reveal(claimed_by_any);
}

/// An item is in its own chain, whatever the call.
pub(super) proof fn lemma_in_own_chain(c: KernelContract, args: Args, m: Mem, i: int)
    ensures
        in_item_chain(c, args, m, i, i),
{
    reveal(in_item_chain);
}

/// So where its chain is whole, it is.
pub(super) proof fn lemma_chain_whole_item(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int)
    requires
        item_chain_whole(cx, c, ev, i),
    ensures
        item_whole(cx, c, ev, i),
{
    lemma_in_own_chain(c, ev.args, entry(ev), i);
    reveal(item_chain_whole);
}

/// **No number that a kernel computed is a miss by the run's own measure**: of an item of the run
/// what is left to miss is the form (`item_chain_whole`, of the item and of each that it goes on
/// from: a value of another length than its node has, places that hold another number than the
/// value, or that the call did not write; `operand_there`: the item before, where a value goes on
/// from it), and a result that the library refuses at a decision or at an operator that the server
/// computes.
pub proof fn lemma_computed_is_no_miss(t: SessionTrace, w: Served, k: int, u: int, i: int)
    requires
        ({
            let (cx, r) = (t.opened.sem.codecs, read_run(t, w).r);
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            &&& 0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= i
                < item_count(entry(ev), ev.args, c)
            &&& item_inputs(cx, entry(ev), ev.args, c, i) matches Some(ins) ==> {
                // The form.
                &&& item_chain_whole(cx, c, ev, i)
                &&& forall|b: int, a: int|
                    0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() ==> operand_there(
                        cx,
                        c,
                        ev,
                        i,
                        #[trigger] c.body[b].args[a],
                    )
                // What stays the library's.
                &&& forall|b: int|
                    0 <= b < c.body.len() && uses_served_relation(t, (#[trigger] c.body[b]).op)
                        ==> (t.opened.sem.policy.rel)(
                        c.body[b].op,
                        body_ins(c, ev, ins, i, b),
                        ev.body_values[(i, b)],
                    )
            }
        }),
    ensures
        ({
            let r = read_run(t, w).r;
            !item_missed(
                sem_with(t.opened.sem, run_accepts(t, w)),
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
                i,
            )
        }),
{
    let (cx, r, sem2) = (
        t.opened.sem.codecs,
        read_run(t, w).r,
        sem_with(t.opened.sem, run_accepts(t, w)),
    );
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    if item_inputs(cx, entry(ev), ev.args, c, i) is Some {
        let ins = item_inputs(cx, entry(ev), ev.args, c, i)->0;
        assert forall|b: int| 0 <= b < c.body.len() implies (sem2.policy.rel)(
            c.body[b].op,
            body_ins(c, ev, ins, i, b),
            #[trigger] ev.body_values[(i, b)],
        ) by {
            let op = c.body[b].op;
            assert(computed_in(t, w, op, body_ins(c, ev, ins, i, b), ev.body_values[(i, b)])) by {
                assert(computation(cx, t.opened.d, r, (k, u, i, b)) == Some(
                    (op, body_ins(c, ev, ins, i, b), ev.body_values[(i, b)]),
                )) by {
                    reveal(computation);
                }
                reveal(computed_in);
            }
            reveal(run_accepts);
        }
        assert(item_ok(sem2, c, ev, i)) by {
            lemma_chain_whole_item(cx, c, ev, i);
            reveal(item_whole);
        }
    }
}

/// **Each number of an explanation by the run's own measure was computed in this run, or is
/// exact.** `v`: a value that the output was computed from, of an operator of the graph that the
/// plan runs. Its inputs are the values that the graph names for it, each of them in the
/// explanation too, so the same holds of them, back to the prompt's words, the weights and what
/// else came in.
pub proof fn lemma_each_number_computed(t: SessionTrace, w: Served, e: ExplanationCase, v: ValueId)
    requires
        explains_output(
            reference_of(judged_by(t, run_accepts(t, w)).opened),
            e.rule,
            e.q,
            e.y,
            e.i,
            e.x,
        ),
        e.x.env.contains_key(v),
        ({
            let g = derive(t.opened.d.reference_graph, t.opened.d.cert);
            let op = g.nodes[v.node].op;
            !is_pad(g, e.x.step_graph, v.step) && !(g.kinds[op] is ClientInput) && !(
            g.kinds[op] is Weight)
        }),
    ensures
        ({
            let g = derive(t.opened.d.reference_graph, t.opened.d.cert);
            let (op, ids) = (g.nodes[v.node].op, input_ids(g, e.x.step_graph, v));
            let (ins, z) = (ok_values(e.x.env, ids), ok_value(e.x.env[v]));
            &&& forall|a: int, j: int|
                0 <= a < ids.len() && 0 <= j < ids[a].len() ==> e.x.env.contains_key(
                    #[trigger] ids[a][j],
                ) && e.x.env[ids[a][j]] is Ok
            &&& if uses_served_relation(t, op) {
                (t.opened.sem.policy.rel)(op, ins, z)
            } else {
                (t.opened.sem.policy.exact)(op, ins) == Some(z) || computed_in(t, w, op, ins, z)
            }
        }),
{
    let m = reference_of(judged_by(t, run_accepts(t, w)).opened);
    let g = derive(m.graph, m.cert);
    let world = EvaluationContext {
        operator_graph: g,
        step_graph: e.x.step_graph,
        policy: m.sem.policy,
        codecs: m.sem.codecs,
        ingress: e.x.ingress,
        weights: m.weights,
    };
    let ids = input_ids(g, e.x.step_graph, v);
    assert(explains(world, ISet::empty(), e.x.env) && forall|v: ValueId| #[trigger]
        e.x.env.contains_key(v) ==> e.x.env[v] is Ok) by {
        reveal(explains_output);
    }
    assert(node_ok(world, ISet::empty(), e.x.env, v));
    assert forall|a: int, j: int|
        0 <= a < ids.len() && 0 <= j < ids[a].len() implies e.x.env.contains_key(
        #[trigger] ids[a][j],
    ) && e.x.env[ids[a][j]] is Ok by {
        assert(e.x.env.contains_key(ids[a][j]));
    }
    assert(all_ok(e.x.env, ids));
    assert((m.sem.policy.rel)(g.nodes[v.node].op, ok_values(e.x.env, ids), ok_value(e.x.env[v])));
    reveal(run_accepts);
}

/// **What a client read is its answer by the run's own measure**, in this very run: so each output
/// that is clean by it has an explanation by it, of which `lemma_each_number_computed` speaks.
///
/// `answered_by_any` is what the session gives (`theorem_client_answered`), nothing that a client
/// has to know.
pub proof fn theorem_client_by_the_run(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        answered_by_any(t, q, items) && exact_in_rel(t.opened.sem.policy) && run_of(t, w),
        library_joins_tokens(t),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
    ensures
        one_client(
            judged_by(t, run_accepts(t, w)),
            Served { sem: sem_with(t.opened.sem, run_accepts(t, w)), ..w },
            q,
            items,
        ),
{
    let rel = run_accepts(t, w);
    let (t2, w2) = (judged_by(t, rel), Served { sem: sem_with(t.opened.sem, rel), ..w });
    lemma_run_accepts_fits(t, w);
    lemma_same_runs(t, rel, w);
    assert(kernel_assumption(t2, w2.r)) by {
        reveal(kernel_units_ok);
    }
    assert(is_answer_so_far(t2, q, items)) by {
        reveal(answered_by_any);
    }
    reveal(is_answer_so_far);
}

/// Control: **a number that was computed from another request's page.** Call `other` of this run
/// computed the value of `v`, from other inputs than the graph names for `v`; no call computed it
/// from those, and it is not the exact result. No explanation has it. By the measure that accepts
/// any numbers there one has.
proof fn control_another_requests_page(
    t: SessionTrace,
    w: Served,
    e: ExplanationCase,
    v: ValueId,
    other: (int, int, int, int),
)
    requires
        e.x.env.contains_key(v),
        ({
            let g = derive(t.opened.d.reference_graph, t.opened.d.cert);
            let op = g.nodes[v.node].op;
            let (ins, z) = (
                ok_values(e.x.env, input_ids(g, e.x.step_graph, v)),
                ok_value(e.x.env[v]),
            );
            &&& !is_pad(g, e.x.step_graph, v.step) && !(g.kinds[op] is ClientInput) && !(
            g.kinds[op] is Weight) && !uses_served_relation(t, op)
            &&& (t.opened.sem.policy.exact)(op, ins) != Some(z)
            &&& computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, other) matches Some(
                c,
            ) && c.0 == op && c.1 != ins && c.2 == z
            &&& forall|at: (int, int, int, int)| #[trigger]
                computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) != Some(
                    (op, ins, z),
                )
        }),
    ensures
        !explains_output(
            reference_of(judged_by(t, run_accepts(t, w)).opened),
            e.rule,
            e.q,
            e.y,
            e.i,
            e.x,
        ),
{
    if explains_output(
        reference_of(judged_by(t, run_accepts(t, w)).opened),
        e.rule,
        e.q,
        e.y,
        e.i,
        e.x,
    ) {
        lemma_each_number_computed(t, w, e, v);
        reveal(computed_in);
    }
}

/// Control: **a call that stored another number is no witness.** Output `o` holds body node `b`,
/// and at place `pt` of item `i` it holds something else than the invocation's value of the node
/// there. So that invocation vouches for no value of the node.
proof fn control_stored_another_number(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    o: int,
    pt: Point,
)
    requires
        ({
            let (cx, r, (k, u, i, b)) = (t.opened.sem.codecs, read_run(t, w).r, at);
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            &&& 0 <= o < c.outputs.len() && b >= 0 && c.outputs[o].source == Operand::Body(b as nat)
            &&& point_ok(exit(ev), ev.args, c.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i
            &&& view_scalar(cx, exit(ev), ev.args, c.outputs[o].view, pt) != Some(
                Scalar::Finite(ev.body_values[(i, b)][pt[2]]),
            )
        }),
    ensures
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) is None,
{
    let (cx, r, (k, u, i, b)) = (t.opened.sem.codecs, read_run(t, w).r, at);
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    reveal(computation);
    if item_chain_whole(cx, c, ev, i) {
        lemma_chain_whole_item(cx, c, ev, i);
        reveal(item_whole);
        let ins = item_inputs(cx, entry(ev), ev.args, c, i)->0;
        assert(output_stored(
            cx,
            exit(ev),
            ev.args,
            c.outputs[o],
            i,
            operand_vals(c, ev, ins, i, c.outputs[o].source),
        ));
        assert(false);
    }
}

/// Byte `x` of output `o` of item `at.2` is one that no launch of the call stored, and the output
/// holds body node `at.3`: `pt` is its place.
spec fn skipped(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    o: int,
    pt: Point,
    x: Addr,
) -> bool {
    let (r, (k, u, i, b)) = (read_run(t, w).r, at);
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    &&& 0 <= o < c.outputs.len() && b >= 0 && c.outputs[o].source == Operand::Body(b as nat)
    &&& point_ok(exit(ev), ev.args, c.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i
    &&& cells_bytes(exit(ev), ev.args, pt, c.outputs[o].view.cells).contains(x) && !call_stored(
        ev,
        x,
    )
}

/// Control: **a call that skipped a write is no witness.** Memory at the end shows nothing of it:
/// the numbers there may be finite, another request's, and just the ones that the invocation names.
proof fn control_skipped_write(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    o: int,
    pt: Point,
    x: Addr,
)
    requires
        skipped(t, w, at, o, pt, x),
    ensures
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) is None,
{
    let (cx, r, (k, u, i, b)) = (t.opened.sem.codecs, read_run(t, w).r, at);
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    reveal(computation);
    if item_chain_whole(cx, c, ev, i) {
        lemma_chain_whole_item(cx, c, ev, i);
        reveal(item_whole);
        reveal(output_written);
        assert(output_written(ev, c.outputs[o], i));
        assert(false);
    }
}

/// Control: **a kernel that skips an item over another request's numbers missed there**, by the
/// run's own measure, so no word computed from it is clean by it. Its inputs were there and the
/// numbers in the item are finite, no other call computed them from the inputs of this item, and
/// they are not the exact result.
proof fn control_skipped_item_missed(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    o: int,
    pt: Point,
    x: Addr,
)
    requires
        skipped(t, w, at, o, pt, x),
        ({
            let (cx, r, (k, u, i, b)) = (t.opened.sem.codecs, read_run(t, w).r, at);
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            let (op, ins, z) = (
                c.body[b].op,
                body_ins(c, ev, item_inputs(cx, entry(ev), ev.args, c, i)->0, i, b),
                ev.body_values[(i, b)],
            );
            &&& b < c.body.len() && !item_faulted(cx, c, ev, i) && mirrors_agree(cx, c, ev, i)
            &&& !uses_served_relation(t, op) && (t.opened.sem.policy.exact)(op, ins) != Some(z)
            &&& forall|a: (int, int, int, int)|
                a != at ==> #[trigger] computation(cx, t.opened.d, r, a) != Some((op, ins, z))
        }),
    ensures
        ({
            let r = read_run(t, w).r;
            item_missed(
                sem_with(t.opened.sem, run_accepts(t, w)),
                contract_of(t.opened.d, r.invocations[at.0].plan, at.1),
                r.invocations[at.0].units[at.1],
                at.2,
            )
        }),
{
    let (cx, r, (k, u, i, b)) = (t.opened.sem.codecs, read_run(t, w).r, at);
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    let ins = item_inputs(cx, entry(ev), ev.args, c, i)->0;
    control_skipped_write(t, w, at, o, pt, x);
    if item_ok(sem_with(t.opened.sem, run_accepts(t, w)), c, ev, i) {
        assert(ev.body_values.contains_key((i, b)));
        assert(run_accepts(t, w)(c.body[b].op, body_ins(c, ev, ins, i, b), ev.body_values[(i, b)]));
        reveal(run_accepts);
        reveal(computed_in);
        assert(false);
    }
}

/// Control: **a value from inside that the invocation does not have is no input.** Operand `a` of
/// body node `b` is a value of the same item, or of the item before, and the invocation has none
/// there. So it vouches for no value of the node.
proof fn control_operand_missing(t: SessionTrace, w: Served, at: (int, int, int, int), a: int)
    requires
        ({
            let (r, (k, u, i, b)) = (read_run(t, w).r, at);
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            &&& 0 <= a < c.body[b].args.len()
            &&& match c.body[b].args[a] {
                Operand::Input(_) => false,
                Operand::Body(b0) => !ev.body_values.contains_key((i, b0 as int)),
                Operand::Carry { init, body, cont } => !ev.body_values.contains_key(
                    (i - 1, body as int),
                ) && (carry_eval(entry(ev), ev.args, c, init, cont, i) matches Some(v) && v >= 0),
                Operand::Extended { init, body, count, own } => carry_eval(
                    entry(ev),
                    ev.args,
                    c,
                    init,
                    count,
                    i,
                ) matches Some(n) && carry_eval(
                    entry(ev),
                    ev.args,
                    c,
                    init,
                    own.last,
                    i,
                ) matches Some(last) && exists|j: int|
                    member_count(entry(ev), ev.args, c.inputs[init as int], i) <= j < n
                        && !ev.body_values.contains_key(
                        (#[trigger] extended_item(last, own.every, n, j), body as int),
                    ),
            }
        }),
    ensures
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) is None,
{
    let (cx, r, (k, u, i, b)) = (t.opened.sem.codecs, read_run(t, w).r, at);
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    reveal(computation);
    if item_chain_whole(cx, c, ev, i) && operand_there(cx, c, ev, i, c.body[b].args[a]) {
        lemma_chain_whole_item(cx, c, ev, i);
        reveal(item_whole);
        reveal(operand_there);
        assert(false);
    }
}

/// Control: **a wrong mask is accepted.** A kernel of this run computed `x` from the right inputs,
/// and the exact result is another. By the run's own measure it stands, so what the claim says by
/// it is no word on whether a kernel is right.
proof fn control_wrong_mask_accepted(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
)
    requires
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) == Some((op, ins, x)),
        !uses_served_relation(t, op) && (t.opened.sem.policy.exact)(op, ins) != Some(x),
    ensures
        run_accepts(t, w)(op, ins, x),
{
    reveal(run_accepts);
    reveal(computed_in);
}

/// **If each declared contract is right by a relation that fits, no value of the run is a miss by
/// it** (`theorem_right_contracts`, for each such relation). So whoever proves a kernel's program
/// against a measure of their own has what follows for the words of a client by that measure.
pub proof fn theorem_right_contracts_any(t: SessionTrace, rel: Accepts, w: Served)
    requires
        claimed_by_any(t) && fits(t, rel) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        forall|p: nat, c: ContractId| #[trigger]
            t.opened.declared.contains((p, c)) ==> contract_right(
                sem_with(t.opened.sem, rel),
                t.opened.d,
                read_run(t, w).r,
                c,
            ),
    ensures
        run_misses(sem_with(t.opened.sem, rel), t.opened.d, read_run(t, w).r) == ISet::<
            ValueId,
        >::empty(),
{
    let (t2, w2) = (judged_by(t, rel), Served { sem: sem_with(t.opened.sem, rel), ..w });
    assert(release_claim(t2)) by {
        reveal(claimed_by_any);
    }
    lemma_same_runs(t, rel, w);
    assert(kernel_assumption(t2, w2.r)) by {
        reveal(kernel_units_ok);
    }
    theorem_right_contracts(t2, w2);
}

} // verus!

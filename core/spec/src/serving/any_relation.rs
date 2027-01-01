//! **The release claim by another measure of what is an acceptable result.** The claim calls a
//! result of an operator acceptable by one relation, `OperatorSemantics::rel`: the served
//! library's. `judged_by` is the same trace with another one, `fits` says which can stand in its
//! place, and `claimed_by_any` is the claim by each of those. `theorem_release_any`
//! (coral-theorems, `serving::any_relation`) proves it from what `theorem_release` asks.
use crate::model::explanation::{OutputExplanation, SeededRequest};
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{contract_of, optimized_graph};
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{
    KernelContract, Operand, Output, UnitEvent, body_ins, body_len, carry_eval, entry, exit,
    extended_item, item_count, item_inputs, member_count, operand_vals, output_stored,
};
use crate::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use crate::model::eval::{CodecEnv, OperatorSemantics, Sem};
use crate::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use crate::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::{Addr, Point, cells_bytes, point_ok};
use crate::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use crate::execution::session::{PinnedStartup, SessionTrace};
#[cfg(verus_keep_ghost)]
use crate::serving::seen::join_right;
#[cfg(verus_keep_ghost)]
use crate::serving::session::{read_run, word_place};
#[cfg(verus_keep_ghost)]
use crate::claim::release_claim;
#[cfg(verus_keep_ghost)]
use crate::execution::session::run_of;
#[cfg(verus_keep_ghost)]
use crate::serving::request::Served;
#[cfg(verus_keep_ghost)]
use crate::execution::item_isolation::in_item_chain;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unit_engine_built;
#[cfg(verus_keep_ghost)]
use crate::execution::run::Run;
use crate::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Which results of an operator on given inputs are acceptable.
pub type Accepts = spec_fn(OpId, Seq<Seq<Tensor>>, Tensor) -> bool;

/// The meanings `sem`, with `rel` for what is acceptable. The exact results and the number formats
/// stay.
pub open spec fn sem_with(sem: Sem, rel: Accepts) -> Sem {
    Sem { policy: OperatorSemantics { rel, exact: sem.policy.exact }, codecs: sem.codecs }
}

/// The same trace, judged by `rel`. What the server did, was given and emitted is `t`'s in every
/// field.
pub open spec fn judged_by(t: SessionTrace, rel: Accepts) -> SessionTrace {
    SessionTrace { opened: PinnedStartup { sem: sem_with(t.opened.sem, rel), ..t.opened }, ..t }
}

/// Unit `u` of invocation `k` is one whose result is the server's own to show, and its body node
/// `b` computes `op`.
pub open spec fn host_unit_computes(
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    b: int,
    op: OpId,
) -> bool {
    let c = contract_of(d, r.invocations[k].plan, u);
    0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && unit_engine_built(
        d,
        r,
        k,
        u,
    ) && 0 <= b < c.body.len() && c.body[b].op == op
}

/// The server itself computes `op`, on the host, in some run that the trace can be.
#[verifier::opaque]
pub open spec fn server_computes(t: SessionTrace, op: OpId) -> bool {
    exists|w: Served, k: int, u: int, b: int|
        run_of(t, w) && #[trigger] host_unit_computes(t.opened.d, read_run(t, w).r, k, u, b, op)
}

/// **`rel` can stand in the place of the served relation**: it accepts every exact result; of an
/// operator that the server itself computes it accepts what the served one accepts, since what the
/// server computed was shown right by that one; and where a decision has no one exact result, such
/// as which experts an item takes, it accepts nothing that the served one refuses.
///
/// It is said of one trace, and a session's trace grows: an operator that the server computes for
/// the first time in a later call is asked from then on. A relation that accepts what the served
/// one accepts at each operator that the server may ever compute fits at every moment.
#[verifier::opaque]
pub open spec fn fits(t: SessionTrace, rel: Accepts) -> bool {
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        #![trigger rel(op, ins, x)]
        (t.opened.sem.policy.exact)(op, ins) == Some(x) ==> rel(op, ins, x)
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        #![trigger rel(op, ins, x)]
        server_computes(t, op) && (t.opened.sem.policy.rel)(op, ins, x) ==> rel(op, ins, x)
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        #![trigger rel(op, ins, x)]
        t.opened.d.reference_graph.kinds.contains_key(op)
            && t.opened.d.reference_graph.kinds[op] is Discrete && (t.opened.sem.policy.exact)(
            op,
            ins,
        ) is None && rel(op, ins, x) ==> (t.opened.sem.policy.rel)(
            op,
            ins,
            x,
        )
    // What it accepts of a token that a step took on the device, it accepts of the same token from
    // the step's own leaf: the claim reads the run so (`seen_read`).
    &&& join_right(sem_with(t.opened.sem, rel), t.opened.d, word_place(t.opened))
}

// ---------------------------------------------------------------- The run's own measure
/// The call stored byte `x`: one of its events did.
#[verifier::opaque]
pub open spec fn call_stored(ev: UnitEvent, x: Addr) -> bool {
    exists|j: int| 0 <= j < ev.events.len() && #[trigger] ev.events[j].stores.contains(x)
}

/// Output source `o` of item `i` is a value that the call computed, and no copy of an input: a body
/// node's, one that goes on from the item before, or one that is computed in part.
pub open spec fn from_body(c: KernelContract, ev: UnitEvent, i: int, o: Operand) -> bool {
    match o {
        Operand::Input(_) => false,
        Operand::Body(_) => true,
        Operand::Carry { init, cont, .. } => carry_eval(
            entry(ev),
            ev.args,
            c,
            init,
            cont,
            i,
        ) matches Some(v) && v >= 0,
        Operand::Extended { .. } => true,
    }
}

/// **The call stored what output `out` holds for item `i`**, each byte of it. Memory at the end
/// does not show it: a kernel that skips an item leaves there what another call had written, such
/// as another request's numbers.
#[verifier::opaque]
pub open spec fn output_written(ev: UnitEvent, out: Output, i: int) -> bool {
    forall|pt: Point, x: Addr|
        #![trigger point_ok(exit(ev), ev.args, out.view, pt), cells_bytes(exit(ev), ev.args, pt, out.view.cells).contains(x)]
        point_ok(exit(ev), ev.args, out.view, pt) && pt.len() >= 3 && pt[0] == i && cells_bytes(
            exit(ev),
            ev.args,
            pt,
            out.view.cells,
        ).contains(x) ==> call_stored(ev, x)
}

/// **Item `i` is whole**: its inputs are there and finite, each value that it computed has its
/// declared length, each output holds the value that it is said to hold, and the call itself stored
/// the ones that it computed (`output_written`). So of a whole item only the results can be wrong.
/// What an invocation says that a kernel computed is tied to the call by the outputs alone, so of
/// an item that is not whole it says nothing.
#[verifier::opaque]
pub open spec fn item_whole(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int) -> bool {
    match item_inputs(cx, entry(ev), ev.args, c, i) {
        Some(ins) => {
            &&& forall|b: int|
                0 <= b < c.body.len() ==> #[trigger] ev.body_values.contains_key((i, b))
                    && body_len(entry(ev), ev.args, c, i, b) == Some(
                    ev.body_values[(i, b)].len() as int,
                )
            &&& forall|o: int|
                0 <= o < c.outputs.len() ==> output_stored(
                    cx,
                    exit(ev),
                    ev.args,
                    #[trigger] c.outputs[o],
                    i,
                    operand_vals(c, ev, ins, i, c.outputs[o].source),
                )
            &&& forall|o: int|
                0 <= o < c.outputs.len() && from_body(c, ev, i, c.outputs[o].source)
                    ==> output_written(ev, #[trigger] c.outputs[o], i)
        },
        None => false,
    }
}

/// **Item `i` is whole, and so is each item that it goes on from** (`in_item_chain`). What an item
/// computed hangs on the values that those handed on, so a call vouches for it only if they are
/// whole too. An item that goes on from none is asked for itself alone. In a run where a row of a
/// call was lost, nothing vouches for the values of the later rows of that request in the same
/// call, also not for one of a node that does not use the row before; no served contract has such a
/// node (`tests/plans/tests/unread_cells.rs`).
#[verifier::opaque]
pub open spec fn item_chain_whole(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int) -> bool {
    forall|j: int|
        in_item_chain(c, ev.args, entry(ev), i, j) ==> #[trigger] item_whole(cx, c, ev, j)
}

/// Operand `o` of whole item `i` is there: it names a port or a body node of the contract, and each
/// value that it takes of another item is one of a whole item.
#[verifier::opaque]
pub open spec fn operand_there(
    cx: CodecEnv,
    c: KernelContract,
    ev: UnitEvent,
    i: int,
    o: Operand,
) -> bool {
    match o {
        Operand::Input(p) => p < c.inputs.len(),
        Operand::Body(b) => b < c.body.len(),
        Operand::Carry { init, body, cont } => if carry_eval(
            entry(ev),
            ev.args,
            c,
            init,
            cont,
            i,
        ) matches Some(v) && v >= 0 {
            0 < i && body < c.body.len() && item_whole(cx, c, ev, i - 1)
        } else {
            init < c.inputs.len()
        },
        Operand::Extended { init, body, count, own } => {
            &&& init < c.inputs.len() && body < c.body.len()
            &&& carry_eval(entry(ev), ev.args, c, init, count, i) matches Some(n) && carry_eval(
                entry(ev),
                ev.args,
                c,
                init,
                own.last,
                i,
            ) matches Some(last) && forall|j: int|
                member_count(entry(ev), ev.args, c.inputs[init as int], i) <= j < n ==> {
                    &&& 0 <= #[trigger] extended_item(last, own.every, n, j)
                    &&& item_whole(cx, c, ev, extended_item(last, own.every, n, j))
                }
        },
    }
}

/// What body node `at.3` of item `at.2` of unit `at.1` of invocation `at.0` computed, if the item
/// and each that it goes on from are whole: its operator, its inputs, and the result. The inputs
/// are the numbers that stood in the call's input places when it began. Whether the call read them
/// no host sees, and it is not said. A result that a kernel has only inside itself, which nobody
/// stores, is what the run's invocation says it is: no memory shows it.
#[verifier::opaque]
pub open spec fn computation(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    at: (int, int, int, int),
) -> Option<(OpId, Seq<Seq<Tensor>>, Tensor)> {
    let (k, u, i, b) = at;
    let (c, ev) = (contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    let placed = 0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= i
        < item_count(entry(ev), ev.args, c) && 0 <= b < c.body.len();
    let there = forall|a: int|
        0 <= a < c.body[b].args.len() ==> operand_there(cx, c, ev, i, #[trigger] c.body[b].args[a]);
    if placed && item_chain_whole(cx, c, ev, i) && there {
        Some(
            (
                c.body[b].op,
                body_ins(c, ev, item_inputs(cx, entry(ev), ev.args, c, i)->0, i, b),
                ev.body_values[(i, b)],
            ),
        )
    } else {
        None
    }
}

/// **Some call of run `w` computed `x` as the result of `op` from exactly the inputs `ins`.**
/// Inputs are compared by their values, so it does not matter where they stood.
#[verifier::opaque]
pub open spec fn computed_in(
    t: SessionTrace,
    w: Served,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
) -> bool {
    exists|at: (int, int, int, int)| #[trigger]
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) == Some((op, ins, x))
}

/// Where the library's relation stands in any measure's place: at a decision, at an operator that
/// the server itself computes, and where a token goes in: the claim reads a token that a step took
/// on the device as one from its leaf (`seen_read`), and no call computed it from there.
pub open spec fn uses_served_relation(t: SessionTrace, op: OpId) -> bool {
    server_computes(t, op) || t.opened.d.reference_graph.kinds.contains_key(op)
        && t.opened.d.reference_graph.kinds[op] is Discrete || joins_words(t, op)
}

/// `op` is what joins the token of a step's leaf with the token that it took on the device.
#[verifier::opaque]
pub open spec fn joins_words(t: SessionTrace, op: OpId) -> bool {
    exists|n: GraphNodeId| #[trigger]
        word_place(t.opened).joins.contains(n) && optimized_graph(t.opened.d).nodes[n].op == op
}

/// **The measure that run `w` has of itself**: a result is acceptable if it is the exact one, or if
/// a call of this run computed it from exactly these inputs; at a decision and at an operator that
/// the server itself computes, if the library accepts it.
///
/// It fits (`lemma_run_accepts_fits`, coral-theorems, `serving::run_measure`), so the claim holds
/// by it. No number that a kernel computed is a miss by it, since the call is its own witness: a
/// wrong mask is accepted. What it does not accept is a number that was computed from other values
/// than those that the graph names there, such as another request's page. An item that stored
/// another number than its invocation says, or did not store one that it computed, vouches for
/// nothing, and no item that goes on from it does.
///
/// It hangs on the run, and a trace can be several: each has its own.
#[verifier::opaque]
pub open spec fn run_accepts(t: SessionTrace, w: Served) -> Accepts {
    |op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        if uses_served_relation(t, op) {
            (t.opened.sem.policy.rel)(op, ins, x)
        } else {
            (t.opened.sem.policy.exact)(op, ins) == Some(x) || computed_in(t, w, op, ins, x)
        }
}

/// One output and its explanation: `explains_output` says of the five together that they fit.
pub ghost struct ExplanationCase {
    /// What the decode rule says of a token.
    pub rule: ClaimRule,
    /// The request, with its seed.
    pub q: SeededRequest,
    /// The outputs of the request.
    pub y: Seq<TensorDataV>,
    /// Which of them.
    pub i: nat,
    /// What it was computed from.
    pub x: OutputExplanation,
}

/// **At operator `op` the measure `p` accepts nothing that `served` does not.** It may accept less.
/// A decode rule's own words (that a word was sampled, that a block was unmasked) are said by the
/// served relation, so they hold by another one that has this at the operators that the rule names.
#[verifier::opaque]
pub open spec fn accepts_no_more(
    p: OperatorSemantics,
    served: OperatorSemantics,
    op: OpId,
) -> bool {
    forall|ins: Seq<Seq<Tensor>>, x: Tensor| #[trigger]
        (p.rel)(op, ins, x) ==> (served.rel)(op, ins, x)
}

/// **The release claim, by every relation that fits**: whatever one takes for an acceptable result,
/// within `fits`, the claim holds of the trace with it.
#[verifier::opaque]
pub open spec fn claimed_by_any(t: SessionTrace) -> bool {
    forall|rel: Accepts| #[trigger] fits(t, rel) ==> release_claim(judged_by(t, rel))
}

} // verus!

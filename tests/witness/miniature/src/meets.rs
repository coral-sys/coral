//! `meets`: the attention chain (contract 6) and the fused add + relu unit (contract 7) meet their
//! contracts on an execution whose memories decode to given values. Each has two cases: a clean
//! item (request 1), and an item that faulted (request 0: attention overflows and stores a
//! non-finite element, which the fused unit then reads, so its inputs do not decode).
//!
//! The statements take the values as parameters and speak of memory only through the core's
//! `member_tensor` and `elem_at`; what bytes decode to those values is the run's business.
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::*;
use crate::model::*;
use crate::layout::*;
use crate::contracts::*;
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::meets_kit::*;
use crate::terms::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the memories hold
/// The attention chain's inputs in `m`: the query is `q`, and window member `j` is `ms[j]`.
#[verifier::opaque]
pub open spec fn b1_attn_reads(m: Mem, step: nat, q: Tensor, ms: Seq<Tensor>) -> bool {
    &&& member_tensor(b1_codecs(), m, b1_args(step), b1_port(b1_v_q(0, 2)), 0, 0) == Some(q)
    &&& ms.len() == 1 + b1_pos(step)
    &&& forall|j: int|
        0 <= j < ms.len() ==> #[trigger] member_tensor(
            b1_codecs(),
            m,
            b1_args(step),
            b1_kv_port(),
            0,
            j,
        ) == Some(ms[j])
}

/// The one member of a dense view is `x`.
pub open spec fn b1_holds_vec(m: Mem, step: nat, v: View, x: Tensor) -> bool {
    member_tensor(b1_codecs(), m, b1_args(step), b1_port(v), 0, 0) == Some(x)
}

/// Some element of the dense view is not finite.
pub open spec fn b1_nonfinite_vec(m: Mem, step: nat, v: View, e: int) -> bool {
    0 <= e < 2 && elem_at(b1_codecs(), m, b1_args(step), b1_port(v), 0, 0, e) == Some(
        Scalar::NonFinite,
    )
}

/// The events of `ev` are `k`'s, each physically safe.
#[verifier::opaque]
pub open spec fn b1_events_ok(k: KernelContract, ev: UnitEvent) -> bool {
    &&& ev.events.len() == k.events.len()
    &&& forall|j: int|
        0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j])
}

/// What `meets` asks of item `i`.
#[verifier::opaque]
pub open spec fn b1_item_meets(k: KernelContract, sem: Sem, ev: UnitEvent, i: int) -> bool {
    &&& !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i) ==> item_ok(
        sem,
        k,
        ev,
        i,
    )
    &&& copies_exact(sem.codecs, k, ev, i)
}

// ---------------------------------------------------------------- Joins and elements
/// A one-item contract is met when its events are safe and its item is.
// verus-lint: allow(spinoff-prover-cap): rlimit 772943 -> 261827 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_meets_one(k: KernelContract, sem: Sem, ev: UnitEvent)
    requires
        b1_events_ok(k, ev),
        k.items == b1_one(),
        b1_item_meets(k, sem, ev, 0),
    ensures
        meets(k, sem, ev),
{
    hide(event_ok);
    hide(item_faulted);
    hide(item_ok);
    hide(copies_exact);
    reveal(b1_events_ok);
    reveal(b1_item_meets);
    lemma_b1_one_item(entry(ev), ev.args, k);
}

/// An item that did not fault meets the contract when it is `item_ok`.
pub proof fn lemma_b1_item_clean(k: KernelContract, sem: Sem, ev: UnitEvent, i: int)
    requires
        item_ok(sem, k, ev, i),
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some,
        !output_nonfinite(sem.codecs, k, ev, i),
        copies_exact(sem.codecs, k, ev, i),
    ensures
        b1_item_meets(k, sem, ev, i),
        !item_faulted(sem.codecs, k, ev, i),
{
    reveal(b1_item_meets);
}

/// An item that faulted meets the contract when its copies are exact.
pub proof fn lemma_b1_item_fault(k: KernelContract, sem: Sem, ev: UnitEvent, i: int)
    requires
        item_faulted(sem.codecs, k, ev, i),
        copies_exact(sem.codecs, k, ev, i),
    ensures
        b1_item_meets(k, sem, ev, i),
{
    reveal(b1_item_meets);
}

/// Body node `b` of item `i` has a value of its declared length that its relation accepts.
#[verifier::opaque]
pub open spec fn b1_body_fact(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    b: int,
) -> bool {
    &&& ev.body_values.contains_key((i, b))
    &&& body_len(entry(ev), ev.args, k, i, b) == Some(ev.body_values[(i, b)].len() as int)
    &&& (sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), ev.body_values[(i, b)])
}

/// Output `o` of item `i` stores its source's values.
#[verifier::opaque]
pub open spec fn b1_out_fact(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    o: int,
) -> bool {
    output_stored(
        sem.codecs,
        exit(ev),
        ev.args,
        k.outputs[o],
        i,
        operand_vals(k, ev, ins, i, k.outputs[o].source),
    )
}

/// `item_ok` from one fact per body node and one per output.
pub proof fn lemma_b1_item_ok(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
)
    requires
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) == Some(ins),
        forall|b: int| 0 <= b < k.body.len() ==> #[trigger] b1_body_fact(k, sem, ev, ins, i, b),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] b1_out_fact(k, sem, ev, ins, i, o),
    ensures
        item_ok(sem, k, ev, i),
{
    assert forall|b: int| 0 <= b < k.body.len() implies #[trigger] ev.body_values.contains_key(
        (i, b),
    ) && body_len(entry(ev), ev.args, k, i, b) == Some(ev.body_values[(i, b)].len() as int) && (
    sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), ev.body_values[(i, b)]) by {
        assert(b1_body_fact(k, sem, ev, ins, i, b));
        reveal(b1_body_fact);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        sem.codecs,
        exit(ev),
        ev.args,
        #[trigger] k.outputs[o],
        i,
        operand_vals(k, ev, ins, i, k.outputs[o].source),
    ) by {
        assert(b1_out_fact(k, sem, ev, ins, i, o));
        reveal(b1_out_fact);
    }
}

/// An event with no integer postcondition is physically safe (`event_ok`) when it loaded and stored
/// only what its views cover and changed nothing outside its stores.
pub proof fn lemma_b1_event_ok(e: AtomicEvent, args: Args, se: EventExecution)
    requires
        e.int_post == Seq::<MemAssert>::empty(),
        se.loads.subset_of(views_footprint(se.m0, args, e.reads)),
        se.stores.subset_of(views_write_bytes(se.m0, args, e.writes)),
        same_outside(se.m0, se.m1, se.stores),
    ensures
        event_ok(e, args, se),
{
}

/// An element of a dense view is what the view decodes at its one point.
pub proof fn lemma_b1_elem_at_point(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    b: BufferId,
    len: nat,
    pt: Point,
)
    requires
        point_ok(m, args, b1_v_vec(b, len), pt),
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len,
        elem_at(cx, m, args, b1_port(b1_v_vec(b, len)), 0, 0, pt[2]) == view_scalar(
            cx,
            m,
            args,
            b1_v_vec(b, len),
            pt,
        ),
{
    let v = b1_v_vec(b, len);
    lemma_b1_vec_point_coords(m, args, b, len, pt);
    assert(at_ije(m, args, v, 0, 0, pt[2], pt));
    lemma_b1_v_vec(b, len);
    let c = lemma_b1_element_point(m, args, v, 0, 0, pt[2], pt);
    lemma_b1_vec_point_coords(m, args, b, len, c);
    lemma_b1_pt3_eq(c, pt);
}

/// A dense member has `len` elements.
pub proof fn lemma_b1_vec_len(m: Mem, args: Args, b: BufferId, len: nat)
    ensures
        member_len(args, b1_v_vec(b, len), 0, 0) == len,
{
    lemma_b1_v_vec(b, len);
    lemma_b1_const_eval(m, args, seq![0int, 0int], len as int);
}

/// A dense output that holds `t` stores it, and has no non-finite element.
pub proof fn lemma_b1_vec_stored(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    b: BufferId,
    len: nat,
    source: Operand,
    t: Tensor,
)
    requires
        member_tensor(cx, m, args, b1_port(b1_v_vec(b, len)), 0, 0) == Some(t),
    ensures
        output_stored(cx, m, args, out(b1_v_vec(b, len), source), 0, seq![t]),
        forall|pt: Point| #[trigger]
            point_ok(m, args, b1_v_vec(b, len), pt) ==> view_scalar(
                cx,
                m,
                args,
                b1_v_vec(b, len),
                pt,
            ) != Some(Scalar::NonFinite),
{
    let v = b1_v_vec(b, len);
    lemma_b1_vec_len(m, args, b, len);
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) implies pt.len() == 3 && pt[1] == 0
        && 0 <= pt[2] < t.len() && view_scalar(cx, m, args, v, pt) == Some(
        Scalar::Finite(t[pt[2]]),
    ) by {
        lemma_b1_elem_at_point(cx, m, args, b, len, pt);
        assert(elem_at(cx, m, args, b1_port(v), 0, 0, pt[2]) matches Some(Scalar::Finite(_)));
    }
}

/// A one-member port gives its member.
pub proof fn lemma_b1_port_one(cx: CodecEnv, m: Mem, args: Args, v: View, x: Tensor)
    requires
        member_tensor(cx, m, args, b1_port(v), 0, 0) == Some(x),
    ensures
        port_tensors(cx, m, args, b1_port(v), 0) == Some(seq![x]),
{
    lemma_no_pin();
    lemma_b1_const_eval(m, args, seq![0int], 1);
    assert(member_count(m, args, b1_port(v), 0) == 1);
    let got = Seq::new(1, |j: int| member_tensor(cx, m, args, b1_port(v), 0, j).unwrap());
    assert(got =~= seq![x]);
    assert forall|j: int| 0 <= j < 1 implies (#[trigger] member_tensor(
        cx,
        m,
        args,
        b1_port(v),
        0,
        j,
    )) is Some by {
        assert(j == 0);
    }
}

/// A one-member port of `len` elements with a non-finite element gives nothing.
pub proof fn lemma_b1_port_nonfinite(m: Mem, step: nat, b: BufferId, len: nat, e: int)
    requires
        e < len,
        b1_nonfinite_vec(m, step, b1_v_vec(b, len), e),
    ensures
        port_tensors(b1_codecs(), m, b1_args(step), b1_port(b1_v_vec(b, len)), 0) is None,
{
    lemma_no_pin();
    let (cx, args, v) = (b1_codecs(), b1_args(step), b1_v_vec(b, len));
    lemma_b1_vec_len(m, args, b, len);
    lemma_b1_const_eval(m, args, seq![0int], 1);
    assert(!(elem_at(cx, m, args, b1_port(v), 0, 0, e) matches Some(Scalar::Finite(_))));
    assert(member_tensor(cx, m, args, b1_port(v), 0, 0) is None);
    assert(member_count(m, args, b1_port(v), 0) == 1);
}

/// A non-finite element of a dense view is one at a point of it.
pub proof fn lemma_b1_nonfinite_point(m: Mem, step: nat, b: BufferId, e: int) -> (pt: Point)
    requires
        b1_nonfinite_vec(m, step, b1_v_vec(b, 2), e),
    ensures
        point_ok(m, b1_args(step), b1_v_vec(b, 2), pt),
        pt.len() == 3 && pt[0] == 0,
        view_scalar(b1_codecs(), m, b1_args(step), b1_v_vec(b, 2), pt) == Some(Scalar::NonFinite),
{
    let (args, v) = (b1_args(step), b1_v_vec(b, 2));
    lemma_elem_point(m, args, v, 0, 0, e);
    let pt = elem_point(m, args, v, 0, 0, e).unwrap();
    assert(at_ije(m, args, v, 0, 0, e, pt));
    lemma_b1_vec_point_coords(m, args, b, 2, pt);
    lemma_b1_v_vec(b, 2);
    assert(!zero_at(m, args, b1_port(v), pt));
    pt
}

// ---------------------------------------------------------------- Contract 6: the attention chain
/// The item inputs of a two-port contract, from its ports.
pub proof fn lemma_b1_two_port_inputs(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    k: KernelContract,
    a: Seq<Tensor>,
    b: Seq<Tensor>,
)
    requires
        k.inputs.len() == 2,
        port_tensors(cx, m, args, k.inputs[0], 0) == Some(a),
        port_tensors(cx, m, args, k.inputs[1], 0) == Some(b),
    ensures
        item_inputs(cx, m, args, k, 0) == Some(seq![a, b]),
{
    hide(port_tensors);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[p],
        0,
    )) is Some by {
        assert(p == 0 || p == 1);
    }
    assert(Seq::new(k.inputs.len(), |p: int| port_tensors(cx, m, args, k.inputs[p], 0).unwrap())
        =~= seq![a, b]);
}

/// The members of a port, when each is given.
pub proof fn lemma_b1_port_members(cx: CodecEnv, m: Mem, args: Args, p: Port, ms: Seq<Tensor>)
    requires
        member_count(m, args, p, 0) == ms.len(),
        forall|j: int|
            0 <= j < ms.len() ==> #[trigger] member_tensor(cx, m, args, p, 0, j) == Some(ms[j]),
    ensures
        port_tensors(cx, m, args, p, 0) == Some(ms),
{
    assert(Seq::new(ms.len(), |j: int| member_tensor(cx, m, args, p, 0, j).unwrap()) =~= ms);
}

/// The window port of the chain gives its `1 + pos` members.
pub proof fn lemma_b1_attn_window(m: Mem, step: nat, q: Tensor, ms: Seq<Tensor>)
    requires
        b1_attn_reads(m, step, q, ms),
    ensures
        port_tensors(b1_codecs(), m, b1_args(step), b1_kv_port(), 0) == Some(ms),
        member_tensor(b1_codecs(), m, b1_args(step), b1_port(b1_v_q(0, 2)), 0, 0) == Some(q),
{
    lemma_no_pin();
    let args = b1_args(step);
    reveal(b1_attn_reads);
    lemma_b1_eval_pos(step, seq![0int]);
    lemma_b1_eval_aff(m, args, seq![0int], b1_kv_members().linear);
    lemma_b1_port_members(b1_codecs(), m, args, b1_kv_port(), ms);
}

/// The chain's inputs.
pub proof fn lemma_b1_attn_inputs(m: Mem, step: nat, q: Tensor, ms: Seq<Tensor>)
    requires
        b1_attn_reads(m, step, q, ms),
    ensures
        item_inputs(b1_codecs(), m, b1_args(step), b1_k_attn(), 0) == Some(seq![seq![q], ms]),
{
    let (cx, args) = (b1_codecs(), b1_args(step));
    lemma_b1_k_attn();
    lemma_b1_attn_window(m, step, q, ms);
    lemma_b1_port_one(cx, m, args, b1_v_q(0, 2), q);
    lemma_b1_two_port_inputs(cx, m, args, b1_k_attn(), seq![q], ms);
}

/// The chain copies nothing.
pub proof fn lemma_b1_attn_plain(ev: UnitEvent)
    ensures
        copies_exact(b1_codecs(), b1_k_attn(), ev, 0),
{
    lemma_b1_k_attn();
    assert(copy_source(b1_k_attn(), 0) == -1);
}

/// The chain has one item, one body node and one output.
pub proof fn lemma_b1_attn_counts()
    ensures
        b1_k_attn().items == b1_one(),
        b1_k_attn().body.len() == 1,
        b1_k_attn().outputs.len() == 1,
{
    lemma_b1_k_attn();
}

/// The chain's one body fact.
pub proof fn lemma_b1_attn_body(eps: real, ev: UnitEvent, q: Tensor, ms: Seq<Tensor>, t: Tensor)
    requires
        t.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == t,
        b1_rel(eps, b1_op_attn(), seq![seq![q], ms], t),
    ensures
        b1_body_fact(b1_k_attn(), b1_sem(eps), ev, seq![seq![q], ms], 0, 0),
{
    let k = b1_k_attn();
    lemma_b1_k_attn();
    lemma_b1_policy_fields(eps);
    lemma_b1_const_eval(entry(ev), ev.args, seq![0int], 2);
    assert(body_ins(k, ev, seq![seq![q], ms], 0, 0) =~= seq![seq![q], ms]);
    reveal(b1_body_fact);
}

/// The chain's one output, stored and finite.
pub proof fn lemma_b1_attn_out(
    eps: real,
    ev: UnitEvent,
    step: nat,
    ins: Seq<Seq<Tensor>>,
    t: Tensor,
)
    requires
        ev.args == b1_args(step),
        ev.body_values[(0int, 0int)] == t,
        b1_holds_vec(exit(ev), step, b1_v_att(0, 2), t),
    ensures
        b1_out_fact(b1_k_attn(), b1_sem(eps), ev, ins, 0, 0),
        !output_nonfinite(b1_codecs(), b1_k_attn(), ev, 0),
{
    lemma_b1_k_attn();
    lemma_b1_vec_stored(b1_codecs(), exit(ev), ev.args, b1_b_att(0), 2, Operand::Body(0), t);
    reveal(b1_out_fact);
}

/// A non-finite element of the attention output faults the chain's item.
pub proof fn lemma_b1_attn_faulted(ev: UnitEvent, step: nat, e: int)
    requires
        ev.args == b1_args(step),
        b1_nonfinite_vec(exit(ev), step, b1_v_att(0, 2), e),
    ensures
        item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    lemma_b1_k_attn();
    let pt = lemma_b1_nonfinite_point(exit(ev), step, b1_b_att(0), e);
    assert(point_ok(exit(ev), ev.args, b1_k_attn().outputs[0].view, pt));
}

/// The clean attention item: its inputs decode, its body value is accepted, its output is stored
/// and finite.
// verus-lint: allow(spinoff-prover-cap): rlimit 606271 -> 339350 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_attn_item_ok(
    eps: real,
    ev: UnitEvent,
    step: nat,
    q: Tensor,
    ms: Seq<Tensor>,
    t: Tensor,
)
    requires
        ev.args == b1_args(step),
        b1_attn_reads(entry(ev), step, q, ms),
        t.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == t,
        b1_rel(eps, b1_op_attn(), seq![seq![q], ms], t),
        b1_holds_vec(exit(ev), step, b1_v_att(0, 2), t),
    ensures
        item_ok(b1_sem(eps), b1_k_attn(), ev, 0),
        item_inputs(b1_codecs(), entry(ev), ev.args, b1_k_attn(), 0) is Some,
        !output_nonfinite(b1_codecs(), b1_k_attn(), ev, 0),
{
    hide(b1_rel);
    hide(item_ok);
    hide(item_inputs);
    hide(output_nonfinite);
    hide(member_tensor);
    let (k, sem) = (b1_k_attn(), b1_sem(eps));
    let ins = seq![seq![q], ms];
    lemma_b1_attn_inputs(entry(ev), step, q, ms);
    lemma_b1_attn_body(eps, ev, q, ms, t);
    lemma_b1_attn_out(eps, ev, step, ins, t);
    lemma_b1_attn_counts();
    lemma_b1_item_ok(k, sem, ev, ins, 0);
}

/// A clean attn item meets its contract.
pub proof fn lemma_b1_attn_item_meets(eps: real, ev: UnitEvent)
    requires
        item_ok(b1_sem(eps), b1_k_attn(), ev, 0),
        item_inputs(b1_codecs(), entry(ev), ev.args, b1_k_attn(), 0) is Some,
        !output_nonfinite(b1_codecs(), b1_k_attn(), ev, 0),
    ensures
        b1_item_meets(b1_k_attn(), b1_sem(eps), ev, 0),
        !item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    lemma_b1_attn_plain(ev);
    lemma_b1_item_clean(b1_k_attn(), b1_sem(eps), ev, 0);
}

/// Request 1's case: finite inputs, the stored output is the body value, and it is the attention of
/// the inputs within the tolerance.
pub proof fn lemma_b1_meets_attn(
    eps: real,
    ev: UnitEvent,
    step: nat,
    q: Tensor,
    ms: Seq<Tensor>,
    t: Tensor,
)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_attn(), ev),
        b1_attn_reads(entry(ev), step, q, ms),
        t.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == t,
        b1_rel(eps, b1_op_attn(), seq![seq![q], ms], t),
        b1_holds_vec(exit(ev), step, b1_v_att(0, 2), t),
    ensures
        meets(b1_k_attn(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    hide(item_ok);
    hide(item_faulted);
    let (k, sem) = (b1_k_attn(), b1_sem(eps));
    lemma_b1_attn_item_ok(eps, ev, step, q, ms, t);
    lemma_b1_attn_counts();
    lemma_b1_attn_item_meets(eps, ev);
    lemma_b1_meets_one(k, sem, ev);
}

/// Request 0's case: a non-finite stored element, whatever the inputs. The contract is met and the
/// item faulted.
pub proof fn lemma_b1_meets_attn_fault(eps: real, ev: UnitEvent, step: nat, e: int)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_attn(), ev),
        b1_nonfinite_vec(exit(ev), step, b1_v_att(0, 2), e),
    ensures
        meets(b1_k_attn(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    let (k, sem) = (b1_k_attn(), b1_sem(eps));
    lemma_b1_attn_plain(ev);
    lemma_b1_attn_faulted(ev, step, e);
    lemma_b1_attn_counts();
    lemma_b1_item_fault(k, sem, ev, 0);
    lemma_b1_meets_one(k, sem, ev);
}

// ---------------------------------------------------------------- Contract 7: the fused add + relu
/// The fused unit's inputs.
pub proof fn lemma_b1_fused_inputs(m: Mem, step: nat, x: Tensor, a: Tensor)
    requires
        b1_holds_vec(m, step, b1_v_tok(0, 2), x),
        b1_holds_vec(m, step, b1_v_att(0, 2), a),
    ensures
        item_inputs(b1_codecs(), m, b1_args(step), b1_k_fused(), 0) == Some(seq![seq![x], seq![a]]),
{
    let (cx, args) = (b1_codecs(), b1_args(step));
    lemma_b1_k_fused();
    lemma_b1_port_one(cx, m, args, b1_v_tok(0, 2), x);
    lemma_b1_port_one(cx, m, args, b1_v_att(0, 2), a);
    lemma_b1_two_port_inputs(cx, m, args, b1_k_fused(), seq![x], seq![a]);
}

/// The fused unit copies nothing.
pub proof fn lemma_b1_fused_plain(ev: UnitEvent)
    ensures
        copies_exact(b1_codecs(), b1_k_fused(), ev, 0),
{
    lemma_b1_k_fused();
    assert(copy_source(b1_k_fused(), 0) == -1);
}

/// The fused unit has one item, two body nodes and one output.
pub proof fn lemma_b1_fused_counts()
    ensures
        b1_k_fused().items == b1_one(),
        b1_k_fused().body.len() == 2,
        b1_k_fused().outputs.len() == 1,
{
    lemma_b1_k_fused();
}

/// The unstored sum.
pub proof fn lemma_b1_fused_add_fact(eps: real, ev: UnitEvent, x: Tensor, a: Tensor, s: Tensor)
    requires
        s.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == s,
        b1_rel(eps, b1_op_add(), seq![seq![x], seq![a]], s),
    ensures
        b1_body_fact(b1_k_fused(), b1_sem(eps), ev, seq![seq![x], seq![a]], 0, 0),
{
    let ins = seq![seq![x], seq![a]];
    lemma_b1_k_fused();
    lemma_b1_policy_fields(eps);
    lemma_b1_const_eval(entry(ev), ev.args, seq![0int], 2);
    assert(body_ins(b1_k_fused(), ev, ins, 0, 0) =~= ins);
    reveal(b1_body_fact);
}

/// The relu of the sum.
pub proof fn lemma_b1_fused_relu_fact(
    eps: real,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    s: Tensor,
    t: Tensor,
)
    requires
        t.len() == 2,
        ev.body_values[(0int, 0int)] == s,
        ev.body_values.contains_key((0int, 1int)) && ev.body_values[(0int, 1int)] == t,
        b1_rel(eps, b1_op_relu(), seq![seq![s]], t),
    ensures
        b1_body_fact(b1_k_fused(), b1_sem(eps), ev, ins, 0, 1),
{
    lemma_b1_k_fused();
    lemma_b1_policy_fields(eps);
    lemma_b1_const_eval(entry(ev), ev.args, seq![0int], 2);
    assert(body_ins(b1_k_fused(), ev, ins, 0, 1) =~= seq![seq![s]]);
    reveal(b1_body_fact);
}

/// The fused unit's one output, stored and finite.
pub proof fn lemma_b1_fused_out(
    eps: real,
    ev: UnitEvent,
    step: nat,
    ins: Seq<Seq<Tensor>>,
    t: Tensor,
)
    requires
        ev.args == b1_args(step),
        ev.body_values[(0int, 1int)] == t,
        b1_holds_vec(exit(ev), step, b1_v_act(0, 2), t),
    ensures
        b1_out_fact(b1_k_fused(), b1_sem(eps), ev, ins, 0, 0),
        !output_nonfinite(b1_codecs(), b1_k_fused(), ev, 0),
{
    lemma_b1_k_fused();
    lemma_b1_vec_stored(b1_codecs(), exit(ev), ev.args, b1_b_act(0), 2, Operand::Body(1), t);
    reveal(b1_out_fact);
}

/// The clean fused item: its inputs decode, both body values are accepted, its output is stored and
/// finite.
// verus-lint: allow(spinoff-prover-cap): rlimit 792448 -> 351432 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_fused_item_ok(
    eps: real,
    ev: UnitEvent,
    step: nat,
    x: Tensor,
    a: Tensor,
    s: Tensor,
    t: Tensor,
)
    requires
        ev.args == b1_args(step),
        b1_holds_vec(entry(ev), step, b1_v_tok(0, 2), x),
        b1_holds_vec(entry(ev), step, b1_v_att(0, 2), a),
        s.len() == 2 && t.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == s,
        ev.body_values.contains_key((0int, 1int)) && ev.body_values[(0int, 1int)] == t,
        b1_rel(eps, b1_op_add(), seq![seq![x], seq![a]], s),
        b1_rel(eps, b1_op_relu(), seq![seq![s]], t),
        b1_holds_vec(exit(ev), step, b1_v_act(0, 2), t),
    ensures
        item_ok(b1_sem(eps), b1_k_fused(), ev, 0),
        item_inputs(b1_codecs(), entry(ev), ev.args, b1_k_fused(), 0) is Some,
        !output_nonfinite(b1_codecs(), b1_k_fused(), ev, 0),
{
    hide(b1_rel);
    hide(item_ok);
    hide(item_inputs);
    hide(output_nonfinite);
    hide(member_tensor);
    let (k, sem) = (b1_k_fused(), b1_sem(eps));
    let ins = seq![seq![x], seq![a]];
    lemma_b1_fused_inputs(entry(ev), step, x, a);
    lemma_b1_fused_add_fact(eps, ev, x, a, s);
    lemma_b1_fused_relu_fact(eps, ev, ins, s, t);
    lemma_b1_fused_out(eps, ev, step, ins, t);
    lemma_b1_fused_counts();
    assert forall|b: int| 0 <= b < k.body.len() implies #[trigger] b1_body_fact(
        k,
        sem,
        ev,
        ins,
        0,
        b,
    ) by {
        assert(b == 0 || b == 1);
    }
    lemma_b1_item_ok(k, sem, ev, ins, 0);
}

/// A clean fused item meets its contract.
pub proof fn lemma_b1_fused_item_meets(eps: real, ev: UnitEvent)
    requires
        item_ok(b1_sem(eps), b1_k_fused(), ev, 0),
        item_inputs(b1_codecs(), entry(ev), ev.args, b1_k_fused(), 0) is Some,
        !output_nonfinite(b1_codecs(), b1_k_fused(), ev, 0),
    ensures
        b1_item_meets(b1_k_fused(), b1_sem(eps), ev, 0),
        !item_faulted(b1_codecs(), b1_k_fused(), ev, 0),
{
    lemma_b1_fused_plain(ev);
    lemma_b1_item_clean(b1_k_fused(), b1_sem(eps), ev, 0);
}

/// Request 1's case: finite inputs, the unstored sum `s` and the stored `t` are the add and the
/// relu within the tolerance.
pub proof fn lemma_b1_meets_fused(
    eps: real,
    ev: UnitEvent,
    step: nat,
    x: Tensor,
    a: Tensor,
    s: Tensor,
    t: Tensor,
)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_fused(), ev),
        b1_holds_vec(entry(ev), step, b1_v_tok(0, 2), x),
        b1_holds_vec(entry(ev), step, b1_v_att(0, 2), a),
        s.len() == 2 && t.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == s,
        ev.body_values.contains_key((0int, 1int)) && ev.body_values[(0int, 1int)] == t,
        b1_rel(eps, b1_op_add(), seq![seq![x], seq![a]], s),
        b1_rel(eps, b1_op_relu(), seq![seq![s]], t),
        b1_holds_vec(exit(ev), step, b1_v_act(0, 2), t),
    ensures
        meets(b1_k_fused(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_fused(), ev, 0),
{
    hide(item_ok);
    hide(item_faulted);
    let (k, sem) = (b1_k_fused(), b1_sem(eps));
    lemma_b1_fused_item_ok(eps, ev, step, x, a, s, t);
    lemma_b1_fused_counts();
    lemma_b1_fused_item_meets(eps, ev);
    lemma_b1_meets_one(k, sem, ev);
}

/// Request 0's case: the attention output it reads has a non-finite element, so its inputs do not
/// decode. The contract is met and the item faulted, whatever the unit stored in `act`.
pub proof fn lemma_b1_meets_fused_fault(eps: real, ev: UnitEvent, step: nat, e: int)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_fused(), ev),
        b1_nonfinite_vec(entry(ev), step, b1_v_att(0, 2), e),
    ensures
        meets(b1_k_fused(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_fused(), ev, 0),
{
    let (k, sem, cx) = (b1_k_fused(), b1_sem(eps), b1_codecs());
    lemma_b1_k_fused();
    lemma_b1_fused_plain(ev);
    lemma_b1_port_nonfinite(entry(ev), step, b1_b_att(0), 2, e);
    assert(k.inputs[1] == b1_port(b1_v_att(0, 2)));
    assert(item_inputs(cx, entry(ev), ev.args, k, 0) is None);
    assert(b1_item_meets(k, sem, ev, 0)) by {
        reveal(b1_item_meets);
    }
    lemma_b1_meets_one(k, sem, ev);
}

// ---------------------------------------------------------------- From bytes, and the run's values
/// The chain's inputs from bytes: the query's two elements, the page-table row, and both window
/// pages.
pub proof fn lemma_b1_attn_reads_bytes(m: Mem, step: nat, q: Tensor, m0: Tensor, m1: Tensor)
    requires
        step == 2 || step == 3,
        q.len() == 2 && m0.len() == 2 && m1.len() == 2,
        forall|e: int|
            0 <= e < 2 ==> #[trigger] b1_vec_elem_is(m, step, b1_b_q(0), e, Scalar::Finite(q[e])),
        b1_pt_word_stored(m, 0, step, 0),
        b1_pt_word_stored(m, 0, step, 1),
        forall|e: int|
            0 <= e < 2 ==> #[trigger] b1_page_elem_is(
                m,
                step,
                b1_pt_page(step, 0),
                e,
                Scalar::Finite(m0[e]),
            ),
        forall|e: int|
            0 <= e < 2 ==> #[trigger] b1_page_elem_is(
                m,
                step,
                b1_pt_page(step, 1),
                e,
                Scalar::Finite(m1[e]),
            ),
    ensures
        b1_attn_reads(m, step, q, seq![m0, m1]),
{
    let ms = seq![m0, m1];
    assert(b1_b_q(0).0 < b1_nbuf());
    lemma_b1_vec_tensor(m, step, b1_b_q(0), 2, q);
    lemma_b1_window_tensor(m, step, 0, m0);
    lemma_b1_window_tensor(m, step, 1, m1);
    reveal(b1_attn_reads);
    assert forall|j: int| 0 <= j < ms.len() implies #[trigger] member_tensor(
        b1_codecs(),
        m,
        b1_args(step),
        b1_kv_port(),
        0,
        j,
    ) == Some(ms[j]) by {
        assert(j == 0 || j == 1);
    }
}

/// Two-element dot product.
pub proof fn lemma_b1_dot2(a: Tensor, b: Tensor)
    requires
        a.len() == 2 && b.len() == 2,
    ensures
        b1_dot(a, b) == a[0] * b[0] + a[1] * b[1],
{
    reveal_with_fuel(b1_dot, 3);
}

/// Attention over the two-member window.
pub proof fn lemma_b1_attn2(q: Tensor, m0: Tensor, m1: Tensor, i: int)
    requires
        q.len() == 2 && m0.len() == 2 && m1.len() == 2,
        0 <= i < 2,
    ensures
        b1_attn_at(q, seq![m0, m1], i) == (q[0] * m0[0] + q[1] * m0[1]) * m0[i] + (q[0] * m1[0]
            + q[1] * m1[1]) * m1[i],
{
    reveal_with_fuel(b1_attn_at, 3);
    lemma_b1_dot2(q, m0);
    lemma_b1_dot2(q, m1);
    let ms = seq![m0, m1];
    assert(ms.drop_last() =~= seq![m0]);
    assert(seq![m0].drop_last() =~= Seq::<Tensor>::empty());
    assert(ms.last() == m1 && seq![m0].last() == m0);
}

/// An output equal to the exact attention is accepted at every tolerance, 0 included.
pub proof fn lemma_b1_attn_rel(eps: real, q: Tensor, m0: Tensor, m1: Tensor, t: Tensor)
    requires
        eps >= 0real,
        q.len() == 2 && m0.len() == 2 && m1.len() == 2 && t.len() == 2,
        forall|i: int|
            0 <= i < 2 ==> #[trigger] t[i] == (q[0] * m0[0] + q[1] * m0[1]) * m0[i] + (q[0] * m1[0]
                + q[1] * m1[1]) * m1[i],
    ensures
        b1_rel(eps, b1_op_attn(), seq![seq![q], seq![m0, m1]], t),
{
    reveal(b1_exact);
    lemma_b1_attn2(q, m0, m1, 0);
    lemma_b1_attn2(q, m0, m1, 1);
    let e = Seq::new(2, |i: int| b1_attn_at(q, seq![m0, m1], i));
    assert(t =~= e);
}

/// Request 1's attention, and request 0's on the clean run.
pub proof fn lemma_b1_attn_values(eps: real)
    requires
        eps >= 0real,
    ensures
        b1_rel(
            eps,
            b1_op_attn(),
            seq![
                seq![seq![1real / 2real, 1real / 2real]],
                seq![seq![1real, 1real / 2real], seq![1real / 2real, 1real]],
            ],
            seq![9real / 8real, 9real / 8real],
        ),
        b1_rel(
            eps,
            b1_op_attn(),
            seq![
                seq![seq![1real, 1real / 4real]],
                seq![seq![1real, 1real / 2real], seq![1real, 1real / 2real]],
            ],
            seq![9real / 4real, 9real / 8real],
        ),
{
    let p = seq![1real, 1real / 2real];
    lemma_b1_attn_rel(
        eps,
        seq![1real / 2real, 1real / 2real],
        p,
        seq![1real / 2real, 1real],
        seq![9real / 8real, 9real / 8real],
    );
    lemma_b1_attn_rel(eps, seq![1real, 1real / 4real], p, p, seq![9real / 4real, 9real / 8real]);
}

} // verus!

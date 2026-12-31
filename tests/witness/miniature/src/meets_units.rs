//! `meets_units`: `meets` for every unit but the attention chain and the fused unit (module
//! `meets`), over the values the unit reads and stores. A clean item: finite inputs, the body value
//! related to them, every output holding it. A faulted item: some input element is not finite
//! (request 0's chain after its overflow).
//!
//! Most units are dense (`b1_dense_shape`): ports are dense vectors; the one body node (if any)
//! reads every port in order; every output is a dense vector storing the body value (or, for a
//! copy, port 0's member). `lemma_b1_meets_dense` and `lemma_b1_meets_dense_nan` prove `meets` for
//! any of them; one wrapper per unit kind.
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::layout::*;
use crate::meets::*;
use crate::meets_kit::*;
use crate::model::*;
use crate::plans::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::terms::*;
use crate::chains::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Dense units
/// The inputs of the one item: port `p` gives one member, `xs[p]`.
pub open spec fn b1_ins_of(xs: Seq<Tensor>) -> Seq<Seq<Tensor>> {
    Seq::new(xs.len(), |p: int| seq![xs[p]])
}

/// The body node reads every port, in order.
pub open spec fn b1_all_inputs(n: nat) -> Seq<Operand> {
    Seq::new(n, |p: int| Operand::Input(p as nat))
}

/// The dense shape (module doc): ports read buffers `ib` (lengths `xs`), outputs write buffers
/// `ob`, each of `len` elements; a copy (no body) stores port 0. Opaque: one shape lemma per unit
/// kind.
#[verifier::opaque]
pub open spec fn b1_dense_shape(
    k: KernelContract,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    len: nat,
) -> bool {
    &&& k.items == b1_one()
    &&& k.inputs.len() == ib.len() && xs.len() == ib.len() && ib.len() <= 2
    &&& forall|p: int|
        0 <= p < ib.len() ==> #[trigger] k.inputs[p] == b1_port(b1_v_vec(ib[p], xs[p].len()))
            && ib[p].0 < b1_nbuf()
    &&& k.body.len() <= 1
    &&& k.body.len() == 1 ==> k.body[0].args == b1_all_inputs(ib.len()) && k.body[0].len == aff(
        lin(len as int, Seq::empty()),
        Seq::empty(),
    )
    &&& k.body.len() == 0 ==> ib.len() == 1 && xs[0].len() == len
    &&& k.outputs.len() == ob.len() && 1 <= ob.len() <= 2
    &&& forall|o: int|
        0 <= o < ob.len() ==> #[trigger] k.outputs[o] == out(
            b1_v_vec(ob[o], len),
            if k.body.len() == 1 {
                Operand::Body(0)
            } else {
                Operand::Input(0)
            },
        ) && ob[o].0 < b1_nbuf()
}

/// Every port buffer `ib[p]` holds `xs[p]` in `m` at step `step`.
#[verifier::opaque]
pub open spec fn b1_holds_all(m: Mem, step: nat, ib: Seq<BufferId>, xs: Seq<Tensor>) -> bool {
    &&& ib.len() == xs.len()
    &&& forall|p: int|
        0 <= p < ib.len() ==> #[trigger] member_tensor(
            b1_codecs(),
            m,
            b1_args(step),
            b1_port(b1_v_vec(ib[p], xs[p].len())),
            0,
            0,
        ) == Some(xs[p])
}

/// Every output buffer `ob[o]` holds `t` in `m` at step `step`.
#[verifier::opaque]
pub open spec fn b1_holds_out(m: Mem, step: nat, ob: Seq<BufferId>, t: Tensor) -> bool {
    forall|o: int|
        0 <= o < ob.len() ==> #[trigger] member_tensor(
            b1_codecs(),
            m,
            b1_args(step),
            b1_port(b1_v_vec(ob[o], t.len())),
            0,
            0,
        ) == Some(t)
}

pub proof fn lemma_b1_holds_one_source(m: Mem, step: nat, b0: BufferId, x0: Tensor)
    requires
        b1_holds_vec(m, step, b1_v_vec(b0, x0.len()), x0),
    ensures
        b1_holds_all(m, step, seq![b0], seq![x0]),
{
    reveal(b1_holds_all);
    let (bs, xs) = (seq![b0], seq![x0]);
    assert forall|p: int| 0 <= p < 1 implies #[trigger] member_tensor(
        b1_codecs(),
        m,
        b1_args(step),
        b1_port(b1_v_vec(bs[p], xs[p].len())),
        0,
        0,
    ) == Some(xs[p]) by {
        assert(p == 0);
    }
}

pub proof fn lemma_b1_holds_two_sources(
    m: Mem,
    step: nat,
    b0: BufferId,
    x0: Tensor,
    b1: BufferId,
    x1: Tensor,
)
    requires
        b1_holds_vec(m, step, b1_v_vec(b0, x0.len()), x0),
        b1_holds_vec(m, step, b1_v_vec(b1, x1.len()), x1),
    ensures
        b1_holds_all(m, step, seq![b0, b1], seq![x0, x1]),
{
    reveal(b1_holds_all);
    let (bs, xs) = (seq![b0, b1], seq![x0, x1]);
    assert forall|p: int| 0 <= p < 2 implies #[trigger] member_tensor(
        b1_codecs(),
        m,
        b1_args(step),
        b1_port(b1_v_vec(bs[p], xs[p].len())),
        0,
        0,
    ) == Some(xs[p]) by {
        assert(p == 0 || p == 1);
    }
}

pub proof fn lemma_b1_holds_one_output(m: Mem, step: nat, b0: BufferId, t: Tensor)
    requires
        b1_holds_vec(m, step, b1_v_vec(b0, t.len()), t),
    ensures
        b1_holds_out(m, step, seq![b0], t),
{
    reveal(b1_holds_out);
    let bs = seq![b0];
    assert forall|o: int| 0 <= o < 1 implies #[trigger] member_tensor(
        b1_codecs(),
        m,
        b1_args(step),
        b1_port(b1_v_vec(bs[o], t.len())),
        0,
        0,
    ) == Some(t) by {
        assert(o == 0);
    }
}

pub proof fn lemma_b1_holds_no_source(m: Mem, step: nat)
    ensures
        b1_holds_all(m, step, Seq::<BufferId>::empty(), Seq::<Tensor>::empty()),
{
    reveal(b1_holds_all);
}

pub proof fn lemma_b1_holds_two_outputs(m: Mem, step: nat, b0: BufferId, b1: BufferId, t: Tensor)
    requires
        b1_holds_vec(m, step, b1_v_vec(b0, t.len()), t),
        b1_holds_vec(m, step, b1_v_vec(b1, t.len()), t),
    ensures
        b1_holds_out(m, step, seq![b0, b1], t),
{
    reveal(b1_holds_out);
    let bs = seq![b0, b1];
    assert forall|o: int| 0 <= o < 2 implies #[trigger] member_tensor(
        b1_codecs(),
        m,
        b1_args(step),
        b1_port(b1_v_vec(bs[o], t.len())),
        0,
        0,
    ) == Some(t) by {
        assert(o == 0 || o == 1);
    }
}

/// The ports give `ins`.
pub proof fn lemma_b1_dense_inputs(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    k: KernelContract,
    ib: Seq<BufferId>,
    xs: Seq<Tensor>,
)
    requires
        k.inputs.len() == ib.len() && xs.len() == ib.len(),
        forall|p: int|
            0 <= p < ib.len() ==> #[trigger] k.inputs[p] == b1_port(b1_v_vec(ib[p], xs[p].len())),
        forall|p: int|
            0 <= p < ib.len() ==> #[trigger] member_tensor(
                cx,
                m,
                args,
                b1_port(b1_v_vec(ib[p], xs[p].len())),
                0,
                0,
            ) == Some(xs[p]),
    ensures
        item_inputs(cx, m, args, k, 0) == Some(b1_ins_of(xs)),
{
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[p],
        0,
    ) == Some(seq![xs[p]]) by {
        lemma_b1_port_one(cx, m, args, b1_v_vec(ib[p], xs[p].len()), xs[p]);
    }
    assert(Seq::new(k.inputs.len(), |p: int| port_tensors(cx, m, args, k.inputs[p], 0).unwrap())
        =~= b1_ins_of(xs));
}

/// What every clause lemma of a clean dense item assumes.
#[verifier::opaque]
pub open spec fn b1_dense_clean(
    eps: real,
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    t: Tensor,
) -> bool {
    &&& ev.args == b1_args(step)
    &&& b1_dense_shape(k, ib, ob, xs, t.len())
    &&& b1_holds_all(entry(ev), step, ib, xs)
    &&& (k.body.len() == 1 ==> ev.body_values.contains_key((0int, 0int)) && ev.body_values[(
        0int,
        0int,
    )] == t && b1_rel(eps, k.body[0].op, b1_ins_of(xs), t))
    &&& (k.body.len() == 0 ==> t == xs[0])
    &&& b1_holds_out(exit(ev), step, ob, t)
}

/// A clean dense item did not fault: its inputs are finite and so is every output.
pub proof fn lemma_b1_dense_not_faulted(
    eps: real,
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    t: Tensor,
)
    requires
        b1_dense_clean(eps, k, ev, step, ib, ob, xs, t),
    ensures
        item_inputs(b1_codecs(), entry(ev), ev.args, k, 0) == Some(b1_ins_of(xs)),
        !item_faulted(b1_codecs(), k, ev, 0),
{
    reveal(b1_dense_clean);
    reveal(b1_dense_shape);
    reveal(b1_holds_all);
    reveal(b1_holds_out);
    let (cx, args) = (b1_codecs(), ev.args);
    lemma_b1_dense_inputs(cx, entry(ev), args, k, ib, xs);
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(
            exit(ev),
            args,
            k.outputs[o].view,
            pt,
        ) implies view_scalar(cx, exit(ev), args, k.outputs[o].view, pt) != Some(
        Scalar::NonFinite,
    ) by {
        lemma_b1_vec_stored(cx, exit(ev), args, ob[o], t.len(), k.outputs[o].source, t);
    }
    assert(!output_nonfinite(cx, k, ev, 0));
}

/// A clean dense item is correct: its body value is related to its inputs and every output stores
/// it.
pub proof fn lemma_b1_dense_item_ok(
    eps: real,
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    t: Tensor,
)
    requires
        b1_dense_clean(eps, k, ev, step, ib, ob, xs, t),
        item_inputs(b1_codecs(), entry(ev), ev.args, k, 0) == Some(b1_ins_of(xs)),
    ensures
        item_ok(b1_sem(eps), k, ev, 0),
{
    reveal(b1_dense_clean);
    reveal(b1_dense_shape);
    reveal(b1_holds_out);
    let (sem, cx, args) = (b1_sem(eps), b1_codecs(), ev.args);
    let ins = b1_ins_of(xs);
    lemma_b1_policy_fields(eps);
    if k.body.len() == 1 {
        assert(body_ins(k, ev, ins, 0, 0) =~= ins);
        lemma_b1_const_eval(entry(ev), args, seq![0int], t.len() as int);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ev),
        args,
        k.outputs[o],
        0,
        operand_vals(k, ev, ins, 0, k.outputs[o].source),
    ) by {
        assert(operand_vals(k, ev, ins, 0, k.outputs[o].source) == seq![t]);
        lemma_b1_vec_stored(cx, exit(ev), args, ob[o], t.len(), k.outputs[o].source, t);
    }
}

/// A clean dense copy copies its port exactly (and a unit with a body copies nothing).
pub proof fn lemma_b1_dense_copies(
    eps: real,
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    t: Tensor,
)
    requires
        b1_dense_clean(eps, k, ev, step, ib, ob, xs, t),
    ensures
        copies_exact(b1_codecs(), k, ev, 0),
{
    reveal(b1_dense_clean);
    reveal(b1_dense_shape);
    reveal(b1_holds_all);
    reveal(b1_holds_out);
    let (cx, args) = (b1_codecs(), ev.args);
    assert forall|o: int, pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) && pt.len() >= 3 && pt[0] == 0 && 0 <= pt[1] < member_count(
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            0,
        ) && member_tensor(
            cx,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            0,
            pt[1],
        ) is Some implies {
        let tt = member_tensor(
            cx,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            0,
            pt[1],
        ).unwrap();
        &&& 0 <= pt[2] < tt.len()
        &&& view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(
            Scalar::Finite(tt[pt[2]]),
        )
    } by {
        lemma_b1_vec_stored(cx, exit(ev), args, ob[o], t.len(), k.outputs[o].source, t);
        lemma_b1_elem_at_point(cx, exit(ev), args, ob[o], t.len(), pt);
        lemma_b1_const_eval(entry(ev), args, seq![0int], 1);
        assert(pt[1] == 0);
    }
}

/// `meets` for a clean item of a dense unit: the ports hold `xs` at entry; the body value `t` (if
/// there is a body) is related to them; every output holds `t` at exit (for a copy, `t` is
/// `xs[0]`).
pub proof fn lemma_b1_meets_dense(
    eps: real,
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    t: Tensor,
)
    requires
        ev.args == b1_args(step),
        b1_dense_shape(k, ib, ob, xs, t.len()),
        b1_events_ok(k, ev),
        b1_holds_all(entry(ev), step, ib, xs),
        k.body.len() == 1 ==> ev.body_values.contains_key((0int, 0int)) && ev.body_values[(
            0int,
            0int,
        )] == t && b1_rel(eps, k.body[0].op, b1_ins_of(xs), t),
        k.body.len() == 0 ==> t == xs[0],
        b1_holds_out(exit(ev), step, ob, t),
    ensures
        meets(k, b1_sem(eps), ev),
        !item_faulted(b1_codecs(), k, ev, 0),
{
    reveal(b1_dense_clean);
    assert(b1_dense_clean(eps, k, ev, step, ib, ob, xs, t));
    lemma_b1_dense_not_faulted(eps, k, ev, step, ib, ob, xs, t);
    lemma_b1_dense_item_ok(eps, k, ev, step, ib, ob, xs, t);
    lemma_b1_dense_copies(eps, k, ev, step, ib, ob, xs, t);
    reveal(b1_dense_shape);
    assert(b1_item_meets(k, b1_sem(eps), ev, 0)) by {
        reveal(b1_item_meets);
    }
    lemma_b1_meets_one(k, b1_sem(eps), ev);
}

/// A dense item whose port `p` reads a non-finite element has no inputs, so it faulted.
pub proof fn lemma_b1_dense_nan_faulted(
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    len: nat,
    p: int,
    e: int,
)
    requires
        ev.args == b1_args(step),
        b1_dense_shape(k, ib, ob, xs, len),
        0 <= p < ib.len(),
        e < xs[p].len(),
        b1_nonfinite_vec(entry(ev), step, b1_v_vec(ib[p], xs[p].len()), e),
    ensures
        item_inputs(b1_codecs(), entry(ev), ev.args, k, 0) is None,
        item_faulted(b1_codecs(), k, ev, 0),
{
    reveal(b1_dense_shape);
    let (cx, args) = (b1_codecs(), ev.args);
    lemma_b1_port_nonfinite(entry(ev), step, ib[p], xs[p].len(), e);
    assert(port_tensors(cx, entry(ev), args, k.inputs[p], 0) is None);
}

/// The dense shape's output sources and the copy's one port.
pub proof fn lemma_b1_dense_sources(
    k: KernelContract,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    len: nat,
)
    requires
        b1_dense_shape(k, ib, ob, xs, len),
    ensures
        k.body.len() == 1 ==> forall|o: int|
            0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source == Operand::Body(0),
        k.body.len() == 0 ==> ib.len() == 1 && k.inputs.len() == 1 && k.inputs[0] == b1_port(
            b1_v_vec(ib[0], xs[0].len()),
        ) && forall|o: int|
            0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source == Operand::Input(0),
        k.body.len() <= 1,
{
    reveal(b1_dense_shape);
}

/// A unit whose every output stores a body value copies nothing.
pub proof fn lemma_b1_no_copy(cx: CodecEnv, k: KernelContract, ev: UnitEvent, i: int)
    requires
        forall|o: int|
            0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source == Operand::Body(0),
    ensures
        copies_exact(cx, k, ev, i),
{
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] copy_source(k, o) == -1 by {
        assert(k.outputs[o].source == Operand::Body(0));
    }
}

/// A copy whose one port member is not a tensor copies nothing it must preserve.
pub proof fn lemma_b1_copy_from_nan(cx: CodecEnv, k: KernelContract, ev: UnitEvent)
    requires
        k.inputs.len() == 1,
        forall|o: int|
            0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source == Operand::Input(0),
        member_count(entry(ev), ev.args, k.inputs[0], 0) == 1,
        member_tensor(cx, entry(ev), ev.args, k.inputs[0], 0, 0) is None,
    ensures
        copies_exact(cx, k, ev, 0),
{
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] copy_source(k, o) == 0 by {
        assert(k.outputs[o].source == Operand::Input(0));
    }
}

/// Such an item's copy, if any, reads a member that is not a tensor, so `copies_exact` holds
/// vacuously.
pub proof fn lemma_b1_dense_nan_copies(
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    len: nat,
    p: int,
    e: int,
)
    requires
        ev.args == b1_args(step),
        b1_dense_shape(k, ib, ob, xs, len),
        0 <= p < ib.len(),
        e < xs[p].len(),
        b1_nonfinite_vec(entry(ev), step, b1_v_vec(ib[p], xs[p].len()), e),
    ensures
        copies_exact(b1_codecs(), k, ev, 0),
{
    let (cx, args) = (b1_codecs(), ev.args);
    lemma_b1_dense_sources(k, ib, ob, xs, len);
    if k.body.len() == 1 {
        lemma_b1_no_copy(cx, k, ev, 0);
    } else {
        assert(p == 0);
        lemma_b1_port_nonfinite(entry(ev), step, ib[0], xs[0].len(), e);
        lemma_b1_const_eval(entry(ev), args, seq![0int], 1);
        assert(member_tensor(cx, entry(ev), args, k.inputs[0], 0, 0) is None);
        lemma_b1_copy_from_nan(cx, k, ev);
    }
}

/// `meets` for a faulted item of a dense unit: port `p` reads a non-finite element at entry, so the
/// item has no inputs; the unit may store anything.
pub proof fn lemma_b1_meets_dense_nan(
    eps: real,
    k: KernelContract,
    ev: UnitEvent,
    step: nat,
    ib: Seq<BufferId>,
    ob: Seq<BufferId>,
    xs: Seq<Tensor>,
    len: nat,
    p: int,
    e: int,
)
    requires
        ev.args == b1_args(step),
        b1_dense_shape(k, ib, ob, xs, len),
        b1_events_ok(k, ev),
        0 <= p < ib.len(),
        e < xs[p].len(),
        b1_nonfinite_vec(entry(ev), step, b1_v_vec(ib[p], xs[p].len()), e),
    ensures
        meets(k, b1_sem(eps), ev),
        item_faulted(b1_codecs(), k, ev, 0),
{
    lemma_b1_dense_nan_faulted(k, ev, step, ib, ob, xs, len, p, e);
    lemma_b1_dense_nan_copies(k, ev, step, ib, ob, xs, len, p, e);
    reveal(b1_dense_shape);
    assert(b1_item_meets(k, b1_sem(eps), ev, 0)) by {
        reveal(b1_item_meets);
    }
    lemma_b1_meets_one(k, b1_sem(eps), ev);
}

// ---------------------------------------------------------------- Shapes
pub proof fn lemma_b1_shape_norm(r: nat, tok: Tensor, w: Tensor)
    requires
        r < 2,
        tok.len() == 2 && w.len() == 2,
    ensures
        b1_dense_shape(
            b1_k_norm(r),
            seq![b1_b_tok(r), b1_b_w_norm(r)],
            seq![b1_b_x(r)],
            seq![tok, w],
            2,
        ),
{
    reveal(b1_dense_shape);
    lemma_b1_k_norm(r);
    assert(b1_all_inputs(2) =~= seq![Operand::Input(0), Operand::Input(1)]);
    let k = b1_k_norm(r);
    let (ib, xs) = (seq![b1_b_tok(r), b1_b_w_norm(r)], seq![tok, w]);
    assert forall|p: int| 0 <= p < ib.len() implies #[trigger] k.inputs[p] == b1_port(
        b1_v_vec(ib[p], xs[p].len()),
    ) && ib[p].0 < b1_nbuf() by {
        assert(p == 0 || p == 1);
    }
}

pub proof fn lemma_b1_shape_mlp_part(r: nat, act: Tensor, w: Tensor)
    requires
        r < 2,
        act.len() == 2 && w.len() == 4,
    ensures
        b1_dense_shape(
            b1_k_mlp_part(r),
            seq![b1_b_act(r), b1_b_w_mlp(r)],
            seq![b1_b_ar(r)],
            seq![act, w],
            2,
        ),
{
    reveal(b1_dense_shape);
    lemma_b1_k_mlp_part(r);
    assert(b1_all_inputs(2) =~= seq![Operand::Input(0), Operand::Input(1)]);
    let k = b1_k_mlp_part(r);
    let (ib, xs) = (seq![b1_b_act(r), b1_b_w_mlp(r)], seq![act, w]);
    assert forall|p: int| 0 <= p < ib.len() implies #[trigger] k.inputs[p] == b1_port(
        b1_v_vec(ib[p], xs[p].len()),
    ) && ib[p].0 < b1_nbuf() by {
        assert(p == 0 || p == 1);
    }
}

pub proof fn lemma_b1_shape_logits(mlp: Tensor, w: Tensor)
    requires
        mlp.len() == 2 && w.len() == 4,
    ensures
        b1_dense_shape(
            b1_k_logits(),
            seq![b1_b_ar(0), b1_b_w_head(0)],
            seq![b1_b_log(0)],
            seq![mlp, w],
            2,
        ),
{
    reveal(b1_dense_shape);
    lemma_b1_k_logits();
    assert(b1_all_inputs(2) =~= seq![Operand::Input(0), Operand::Input(1)]);
    let k = b1_k_logits();
    let (ib, xs) = (seq![b1_b_ar(0), b1_b_w_head(0)], seq![mlp, w]);
    assert forall|p: int| 0 <= p < ib.len() implies #[trigger] k.inputs[p] == b1_port(
        b1_v_vec(ib[p], xs[p].len()),
    ) && ib[p].0 < b1_nbuf() by {
        assert(p == 0 || p == 1);
    }
}

pub proof fn lemma_b1_shape_copy_act(act: Tensor)
    requires
        act.len() == 2,
    ensures
        b1_dense_shape(b1_k_copy_act(), seq![b1_b_act(0)], seq![b1_b_act(1)], seq![act], 2),
{
    reveal(b1_copy);
    reveal(b1_dense_shape);
    lemma_b1_k_copy_act();
}

pub proof fn lemma_b1_shape_readback(x: Tensor)
    requires
        x.len() == 1,
    ensures
        b1_dense_shape(b1_k_readback(), seq![b1_b_next(0)], seq![b1_b_next_host()], seq![x], 1),
{
    reveal(b1_dense_shape);
    lemma_b1_k_readback();
}

pub proof fn lemma_b1_shape_q(x: Tensor, t: Tensor)
    requires
        x.len() == 2 && t.len() == 2,
    ensures
        b1_dense_shape(b1_k_q(), seq![b1_b_x(1), b1_b_table(1)], seq![b1_b_q(1)], seq![x, t], 2),
{
    reveal(b1_dense_shape);
    lemma_b1_k_q();
    assert(b1_all_inputs(2) =~= seq![Operand::Input(0), Operand::Input(1)]);
    let k = b1_k_q();
    let (ib, xs) = (seq![b1_b_x(1), b1_b_table(1)], seq![x, t]);
    assert forall|p: int| 0 <= p < ib.len() implies #[trigger] k.inputs[p] == b1_port(
        b1_v_vec(ib[p], xs[p].len()),
    ) && ib[p].0 < b1_nbuf() by {
        assert(p == 0 || p == 1);
    }
}

pub proof fn lemma_b1_shape_allreduce(a0: Tensor, a1: Tensor)
    requires
        a0.len() == 2 && a1.len() == 2,
    ensures
        b1_dense_shape(
            b1_k_allreduce(),
            seq![b1_b_ar(0), b1_b_ar(1)],
            seq![b1_b_ar(0), b1_b_ar(1)],
            seq![a0, a1],
            2,
        ),
{
    reveal(b1_dense_shape);
    reveal(b1_k_allreduce);
    assert(b1_all_inputs(2) =~= seq![Operand::Input(0), Operand::Input(1)]);
    let k = b1_k_allreduce();
    let (ib, ob, xs) = (seq![b1_b_ar(0), b1_b_ar(1)], seq![b1_b_ar(0), b1_b_ar(1)], seq![a0, a1]);
    assert forall|p: int| 0 <= p < ib.len() implies #[trigger] k.inputs[p] == b1_port(
        b1_v_vec(ib[p], xs[p].len()),
    ) && ib[p].0 < b1_nbuf() by {
        assert(p == 0 || p == 1);
    }
    assert forall|o: int| 0 <= o < ob.len() implies #[trigger] k.outputs[o] == out(
        b1_v_vec(ob[o], 2),
        Operand::Body(0),
    ) && ob[o].0 < b1_nbuf() by {
        assert(o == 0 || o == 1);
    }
}

pub proof fn lemma_b1_shape_next(l: Tensor)
    requires
        l.len() == 2,
    ensures
        b1_dense_shape(b1_k_next(), seq![b1_b_log(0)], seq![b1_b_next(0)], seq![l], 1),
{
    reveal(b1_dense_shape);
    lemma_b1_k_next();
    assert(b1_all_inputs(1) =~= seq![Operand::Input(0)]);
}

pub proof fn lemma_b1_shape_table()
    ensures
        b1_dense_shape(
            b1_k_table(),
            Seq::<BufferId>::empty(),
            seq![b1_b_table(1)],
            Seq::<Tensor>::empty(),
            2,
        ),
{
    reveal(b1_dense_shape);
    lemma_b1_k_table();
    assert(b1_all_inputs(0) =~= Seq::<Operand>::empty());
}

pub proof fn lemma_b1_shape_copy_q(q: Tensor)
    requires
        q.len() == 2,
    ensures
        b1_dense_shape(b1_k_copy_q(), seq![b1_b_q(1)], seq![b1_b_q(0)], seq![q], 2),
{
    reveal(b1_copy);
    reveal(b1_dense_shape);
    lemma_b1_k_copy_q();
}

// ---------------------------------------------------------------- One wrapper per unit kind (clean
// items)
/// Norm copy `r` (contract `1 + r`): `x = tok * w_norm`.
pub proof fn lemma_b1_meets_norm(
    eps: real,
    ev: UnitEvent,
    step: nat,
    r: nat,
    tok: Tensor,
    w: Tensor,
    x: Tensor,
)
    requires
        ev.args == b1_args(step),
        r < 2,
        b1_events_ok(b1_k_norm(r), ev),
        tok.len() == 2 && w.len() == 2 && x.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_tok(r, 2), tok),
        b1_holds_vec(entry(ev), step, b1_v_w_norm(r, 2), w),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == x,
        b1_rel(eps, b1_op_mul(), seq![seq![tok], seq![w]], x),
        b1_holds_vec(exit(ev), step, b1_v_x(r, 2), x),
    ensures
        meets(b1_k_norm(r), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_norm(r), ev, 0),
{
    let k = b1_k_norm(r);
    let (ib, ob, xs) = (seq![b1_b_tok(r), b1_b_w_norm(r)], seq![b1_b_x(r)], seq![tok, w]);
    lemma_b1_k_norm(r);
    lemma_b1_shape_norm(r, tok, w);
    assert(b1_ins_of(xs) =~= seq![seq![tok], seq![w]]);
    lemma_b1_holds_two_sources(entry(ev), step, ib[0], tok, ib[1], w);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], x);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, x);
}

/// `mlp`'s part `r` (contract `9 + r`): the matvec over reduction index `r`.
pub proof fn lemma_b1_meets_mlp_part(
    eps: real,
    ev: UnitEvent,
    step: nat,
    r: nat,
    act: Tensor,
    w: Tensor,
    y: Tensor,
)
    requires
        ev.args == b1_args(step),
        r < 2,
        b1_events_ok(b1_k_mlp_part(r), ev),
        act.len() == 2 && w.len() == 4 && y.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_act(r, 2), act),
        b1_holds_vec(entry(ev), step, b1_v_w_mlp(r, 4), w),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == y,
        b1_rel(eps, b1_op_mlp_part(r), seq![seq![act], seq![w]], y),
        b1_holds_vec(exit(ev), step, b1_v_ar(r, 2), y),
    ensures
        meets(b1_k_mlp_part(r), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_mlp_part(r), ev, 0),
{
    let k = b1_k_mlp_part(r);
    let (ib, ob, xs) = (seq![b1_b_act(r), b1_b_w_mlp(r)], seq![b1_b_ar(r)], seq![act, w]);
    lemma_b1_k_mlp_part(r);
    lemma_b1_shape_mlp_part(r, act, w);
    assert(b1_ins_of(xs) =~= seq![seq![act], seq![w]]);
    lemma_b1_holds_two_sources(entry(ev), step, ib[0], act, ib[1], w);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], y);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, y);
}

/// The logits (contract 12).
pub proof fn lemma_b1_meets_logits(
    eps: real,
    ev: UnitEvent,
    step: nat,
    mlp: Tensor,
    w: Tensor,
    l: Tensor,
)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_logits(), ev),
        mlp.len() == 2 && w.len() == 4 && l.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_ar(0, 2), mlp),
        b1_holds_vec(entry(ev), step, b1_v_w_head(0, 4), w),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == l,
        b1_rel(eps, b1_op_matvec(), seq![seq![mlp], seq![w]], l),
        b1_holds_vec(exit(ev), step, b1_v_log(0, 2), l),
    ensures
        meets(b1_k_logits(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_logits(), ev, 0),
{
    let k = b1_k_logits();
    let (ib, ob, xs) = (seq![b1_b_ar(0), b1_b_w_head(0)], seq![b1_b_log(0)], seq![mlp, w]);
    lemma_b1_k_logits();
    lemma_b1_shape_logits(mlp, w);
    assert(b1_ins_of(xs) =~= seq![seq![mlp], seq![w]]);
    lemma_b1_holds_two_sources(entry(ev), step, ib[0], mlp, ib[1], w);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], l);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, l);
}

/// The copy of `act` to rank 1 (contract 8).
pub proof fn lemma_b1_meets_copy_act(eps: real, ev: UnitEvent, step: nat, act: Tensor)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_copy_act(), ev),
        act.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_act(0, 2), act),
        b1_holds_vec(exit(ev), step, b1_v_act(1, 2), act),
    ensures
        meets(b1_k_copy_act(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_copy_act(), ev, 0),
{
    reveal(b1_copy);
    let k = b1_k_copy_act();
    let (ib, ob, xs) = (seq![b1_b_act(0)], seq![b1_b_act(1)], seq![act]);
    lemma_b1_k_copy_act();
    lemma_b1_shape_copy_act(act);
    lemma_b1_holds_one_source(entry(ev), step, ib[0], act);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], act);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, act);
}

/// The readback (contract 15): the host's copy of the next token holds the GPU's.
pub proof fn lemma_b1_meets_readback(eps: real, ev: UnitEvent, step: nat, x: Tensor)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_readback(), ev),
        x.len() == 1,
        b1_holds_vec(entry(ev), step, b1_v_next(0, 1), x),
        b1_holds_vec(exit(ev), step, b1_v_next_host(), x),
    ensures
        meets(b1_k_readback(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_readback(), ev, 0),
{
    let k = b1_k_readback();
    let (ib, ob, xs) = (seq![b1_b_next(0)], seq![b1_b_next_host()], seq![x]);
    lemma_b1_k_readback();
    lemma_b1_shape_readback(x);
    lemma_b1_holds_one_source(entry(ev), step, ib[0], x);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], x);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, x);
}

/// The readback when the next token is not finite.
pub proof fn lemma_b1_meets_readback_nan(eps: real, ev: UnitEvent, step: nat, x: Tensor)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_readback(), ev),
        x.len() == 1,
        b1_nonfinite_vec(entry(ev), step, b1_v_next(0, 1), 0),
    ensures
        meets(b1_k_readback(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_readback(), ev, 0),
{
    lemma_b1_shape_readback(x);
    lemma_b1_meets_dense_nan(
        eps,
        b1_k_readback(),
        ev,
        step,
        seq![b1_b_next(0)],
        seq![b1_b_next_host()],
        seq![x],
        1,
        0,
        0,
    );
}

/// `q` (contract 4): `q = x1 * table`.
pub proof fn lemma_b1_meets_q(eps: real, ev: UnitEvent, step: nat, x: Tensor, t: Tensor, q: Tensor)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_q(), ev),
        x.len() == 2 && t.len() == 2 && q.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_x(1, 2), x),
        b1_holds_vec(entry(ev), step, b1_v_table(1, 2), t),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == q,
        b1_rel(eps, b1_op_mul(), seq![seq![x], seq![t]], q),
        b1_holds_vec(exit(ev), step, b1_v_q(1, 2), q),
    ensures
        meets(b1_k_q(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_q(), ev, 0),
{
    let k = b1_k_q();
    let (ib, ob, xs) = (seq![b1_b_x(1), b1_b_table(1)], seq![b1_b_q(1)], seq![x, t]);
    lemma_b1_k_q();
    lemma_b1_shape_q(x, t);
    assert(b1_ins_of(xs) =~= seq![seq![x], seq![t]]);
    lemma_b1_holds_two_sources(entry(ev), step, ib[0], x, ib[1], t);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], q);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, q);
}

/// The joint AllReduce (contract 11): `mlp = part0 + part1`, stored on both ranks.
pub proof fn lemma_b1_meets_allreduce(
    eps: real,
    ev: UnitEvent,
    step: nat,
    a0: Tensor,
    a1: Tensor,
    y: Tensor,
)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_allreduce(), ev),
        a0.len() == 2 && a1.len() == 2 && y.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_ar(0, 2), a0),
        b1_holds_vec(entry(ev), step, b1_v_ar(1, 2), a1),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == y,
        b1_rel(eps, b1_op_add(), seq![seq![a0], seq![a1]], y),
        b1_holds_vec(exit(ev), step, b1_v_ar(0, 2), y),
        b1_holds_vec(exit(ev), step, b1_v_ar(1, 2), y),
    ensures
        meets(b1_k_allreduce(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_allreduce(), ev, 0),
{
    // Hidden: 134,736 with it, 144,639 without (dearest of four seeds).
    hide(b1_rel);
    let k = b1_k_allreduce();
    let (ib, ob, xs) = (seq![b1_b_ar(0), b1_b_ar(1)], seq![b1_b_ar(0), b1_b_ar(1)], seq![a0, a1]);
    reveal(b1_k_allreduce);
    lemma_b1_shape_allreduce(a0, a1);
    assert(b1_ins_of(xs) =~= seq![seq![a0], seq![a1]]);
    lemma_b1_holds_two_sources(entry(ev), step, ib[0], a0, ib[1], a1);
    lemma_b1_holds_two_outputs(exit(ev), step, ob[0], ob[1], y);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, y);
}

/// The argmax (contract 13).
pub proof fn lemma_b1_meets_next(eps: real, ev: UnitEvent, step: nat, l: Tensor, nx: Tensor)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_next(), ev),
        l.len() == 2 && nx.len() == 1,
        b1_holds_vec(entry(ev), step, b1_v_log(0, 2), l),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == nx,
        b1_rel(eps, b1_op_argmax(), seq![seq![l]], nx),
        b1_holds_vec(exit(ev), step, b1_v_next(0, 1), nx),
    ensures
        meets(b1_k_next(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_next(), ev, 0),
{
    let k = b1_k_next();
    let (ib, ob, xs) = (seq![b1_b_log(0)], seq![b1_b_next(0)], seq![l]);
    lemma_b1_k_next();
    lemma_b1_shape_next(l);
    assert(b1_ins_of(xs) =~= seq![seq![l]]);
    lemma_b1_holds_one_source(entry(ev), step, ib[0], l);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], nx);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, nx);
}

/// The table (contract 0, the load step): no input; the stored table is related to the exact one.
pub proof fn lemma_b1_meets_table(eps: real, ev: UnitEvent, step: nat, t: Tensor)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_table(), ev),
        t.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == t,
        b1_rel(eps, b1_op_table(), Seq::<Seq<Tensor>>::empty(), t),
        b1_holds_vec(exit(ev), step, b1_v_table(1, 2), t),
    ensures
        meets(b1_k_table(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_table(), ev, 0),
{
    let k = b1_k_table();
    let (ib, ob, xs) = (Seq::<BufferId>::empty(), seq![b1_b_table(1)], Seq::<Tensor>::empty());
    lemma_b1_k_table();
    lemma_b1_shape_table();
    assert(b1_ins_of(xs) =~= Seq::<Seq<Tensor>>::empty());
    lemma_b1_holds_no_source(entry(ev), step);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], t);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, t);
}

/// The copy of `q` to rank 0 (contract 5).
pub proof fn lemma_b1_meets_copy_q(eps: real, ev: UnitEvent, step: nat, q: Tensor)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_copy_q(), ev),
        q.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_q(1, 2), q),
        b1_holds_vec(exit(ev), step, b1_v_q(0, 2), q),
    ensures
        meets(b1_k_copy_q(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_copy_q(), ev, 0),
{
    reveal(b1_copy);
    let k = b1_k_copy_q();
    let (ib, ob, xs) = (seq![b1_b_q(1)], seq![b1_b_q(0)], seq![q]);
    lemma_b1_k_copy_q();
    lemma_b1_shape_copy_q(q);
    lemma_b1_holds_one_source(entry(ev), step, ib[0], q);
    lemma_b1_holds_one_output(exit(ev), step, ob[0], q);
    lemma_b1_meets_dense(eps, k, ev, step, ib, ob, xs, q);
}

// ---------------------------------------------------------------- Request 0's chain after its
// overflow (faulted items)
/// The copy of `act` when `act` holds a non-finite element (request 0).
pub proof fn lemma_b1_meets_copy_act_nan(eps: real, ev: UnitEvent, step: nat, act: Tensor, e: int)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_copy_act(), ev),
        act.len() == 2,
        b1_nonfinite_vec(entry(ev), step, b1_v_act(0, 2), e),
    ensures
        meets(b1_k_copy_act(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_copy_act(), ev, 0),
{
    lemma_b1_shape_copy_act(act);
    lemma_b1_meets_dense_nan(
        eps,
        b1_k_copy_act(),
        ev,
        step,
        seq![b1_b_act(0)],
        seq![b1_b_act(1)],
        seq![act],
        2,
        0,
        e,
    );
}

/// `mlp`'s part `r` when `act` holds a non-finite element.
pub proof fn lemma_b1_meets_mlp_part_nan(
    eps: real,
    ev: UnitEvent,
    step: nat,
    r: nat,
    act: Tensor,
    w: Tensor,
    e: int,
)
    requires
        r < 2,
        ev.args == b1_args(step),
        b1_events_ok(b1_k_mlp_part(r), ev),
        act.len() == 2 && w.len() == 4,
        b1_nonfinite_vec(entry(ev), step, b1_v_act(r, 2), e),
    ensures
        meets(b1_k_mlp_part(r), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_mlp_part(r), ev, 0),
{
    lemma_b1_shape_mlp_part(r, act, w);
    lemma_b1_meets_dense_nan(
        eps,
        b1_k_mlp_part(r),
        ev,
        step,
        seq![b1_b_act(r), b1_b_w_mlp(r)],
        seq![b1_b_ar(r)],
        seq![act, w],
        2,
        0,
        e,
    );
}

/// The AllReduce when rank `p`'s partial holds a non-finite element.
pub proof fn lemma_b1_meets_allreduce_nan(
    eps: real,
    ev: UnitEvent,
    step: nat,
    a0: Tensor,
    a1: Tensor,
    p: int,
    e: int,
)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_allreduce(), ev),
        a0.len() == 2 && a1.len() == 2,
        p == 0 || p == 1,
        b1_nonfinite_vec(entry(ev), step, b1_v_ar(p as nat, 2), e),
    ensures
        meets(b1_k_allreduce(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_allreduce(), ev, 0),
{
    lemma_b1_shape_allreduce(a0, a1);
    let ib = seq![b1_b_ar(0), b1_b_ar(1)];
    if p == 0 {
        assert(ib[p] == b1_b_ar(0));
    } else {
        assert(ib[p] == b1_b_ar(1));
    }
    lemma_b1_meets_dense_nan(eps, b1_k_allreduce(), ev, step, ib, ib, seq![a0, a1], 2, p, e);
}

/// The logits when `mlp` holds a non-finite element.
pub proof fn lemma_b1_meets_logits_nan(
    eps: real,
    ev: UnitEvent,
    step: nat,
    mlp: Tensor,
    w: Tensor,
    e: int,
)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_logits(), ev),
        mlp.len() == 2 && w.len() == 4,
        b1_nonfinite_vec(entry(ev), step, b1_v_ar(0, 2), e),
    ensures
        meets(b1_k_logits(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_logits(), ev, 0),
{
    lemma_b1_shape_logits(mlp, w);
    lemma_b1_meets_dense_nan(
        eps,
        b1_k_logits(),
        ev,
        step,
        seq![b1_b_ar(0), b1_b_w_head(0)],
        seq![b1_b_log(0)],
        seq![mlp, w],
        2,
        0,
        e,
    );
}

/// The argmax when the logits hold a non-finite element.
pub proof fn lemma_b1_meets_next_nan(eps: real, ev: UnitEvent, step: nat, l: Tensor, e: int)
    requires
        ev.args == b1_args(step),
        b1_events_ok(b1_k_next(), ev),
        l.len() == 2,
        b1_nonfinite_vec(entry(ev), step, b1_v_log(0, 2), e),
    ensures
        meets(b1_k_next(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_next(), ev, 0),
{
    lemma_b1_shape_next(l);
    lemma_b1_meets_dense_nan(
        eps,
        b1_k_next(),
        ev,
        step,
        seq![b1_b_log(0)],
        seq![b1_b_next(0)],
        seq![l],
        1,
        0,
        e,
    );
}

// ---------------------------------------------------------------- kv (paged output) and the
// page-table write
/// The `kv` contract's item-level fields (no events: the item proofs never read them).
pub proof fn lemma_b1_kv_fields()
    ensures
        b1_k_kv().items == b1_one(),
        b1_k_kv().inputs.len() == 2,
        b1_k_kv().inputs[0] == b1_port(b1_v_x(0, 2)),
        b1_k_kv().inputs[1] == b1_port(b1_v_w_attn(0, 4)),
        b1_k_kv().body.len() == 1,
        b1_k_kv().body[0] == b1_body(b1_op_matvec(), seq![Operand::Input(0), Operand::Input(1)], 2),
        b1_k_kv().outputs.len() == 1,
        b1_k_kv().outputs[0] == (out(b1_v_kv_write(0, 2), Operand::Body(0))),
{
    lemma_b1_k_kv();
}

/// The inputs of an item with two ports are what the two give.
proof fn lemma_two_ports(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    k: KernelContract,
    a: Seq<Tensor>,
    b: Seq<Tensor>,
)
    requires
        k.inputs.len() == 2 && port_tensors(cx, m, args, k.inputs[0], 0) == Some(a) && port_tensors(
            cx,
            m,
            args,
            k.inputs[1],
            0,
        ) == Some(b),
    ensures
        item_inputs(cx, m, args, k, 0) == Some(seq![a, b]),
{
    let ins = seq![a, b];
    assert forall|p: int| 0 <= p < 2 implies #[trigger] port_tensors(cx, m, args, k.inputs[p], 0)
        == Some(ins[p]) by {
        assert(p == 0 || p == 1);
    }
    assert(item_inputs(cx, m, args, k, 0)->0 =~= ins);
}

/// A vector that the memory holds is the one tensor of its port.
proof fn lemma_b1_held_port(ev: UnitEvent, step: nat, v: View, x: Tensor)
    requires
        ev.args == b1_args(step) && b1_holds_vec(entry(ev), step, v, x),
    ensures
        port_tensors(b1_codecs(), entry(ev), ev.args, b1_port(v), 0) == Some(seq![x]),
{
    lemma_b1_port_one(b1_codecs(), entry(ev), ev.args, v, x);
}

/// `kv`'s ports give `[[x], [w]]`.
pub proof fn lemma_b1_kv_inputs(ev: UnitEvent, step: nat, x: Tensor, w: Tensor)
    requires
        ev.args == b1_args(step),
        b1_holds_vec(entry(ev), step, b1_v_x(0, 2), x),
        b1_holds_vec(entry(ev), step, b1_v_w_attn(0, 4), w),
    ensures
        item_inputs(b1_codecs(), entry(ev), ev.args, b1_k_kv(), 0) == Some(seq![seq![x], seq![w]]),
{
    lemma_b1_kv_fields();
    lemma_b1_held_port(ev, step, b1_v_x(0, 2), x);
    lemma_b1_held_port(ev, step, b1_v_w_attn(0, 4), w);
    lemma_two_ports(b1_codecs(), entry(ev), ev.args, b1_k_kv(), seq![x], seq![w]);
}

/// The KV write output stores `kvv` and holds no non-finite element.
#[verifier::opaque]
pub open spec fn b1_kv_out_ok(ev: UnitEvent, kvv: Tensor) -> bool {
    &&& output_stored(
        b1_codecs(),
        exit(ev),
        ev.args,
        out(b1_v_kv_write(0, 2), Operand::Body(0)),
        0,
        seq![kvv],
    )
    &&& forall|pt: Point| #[trigger]
        point_ok(exit(ev), ev.args, b1_v_kv_write(0, 2), pt) ==> view_scalar(
            b1_codecs(),
            exit(ev),
            ev.args,
            b1_v_kv_write(0, 2),
            pt,
        ) != Some(Scalar::NonFinite)
}

/// `kv`'s clean item did not fault.
pub proof fn lemma_b1_kv_not_faulted(ev: UnitEvent, x: Tensor, w: Tensor, kvv: Tensor)
    requires
        item_inputs(b1_codecs(), entry(ev), ev.args, b1_k_kv(), 0) == Some(seq![seq![x], seq![w]]),
        b1_kv_out_ok(ev, kvv),
    ensures
        !item_faulted(b1_codecs(), b1_k_kv(), ev, 0),
{
    reveal(b1_kv_out_ok);
    let (k, cx) = (b1_k_kv(), b1_codecs());
    lemma_b1_kv_fields();
    assert(!output_nonfinite(cx, k, ev, 0));
}

/// `kv`'s item inputs.
pub open spec fn b1_kv_ins(x: Tensor, w: Tensor) -> Seq<Seq<Tensor>> {
    seq![seq![x], seq![w]]
}

/// `kv`'s body clause of `item_ok`.
pub proof fn lemma_b1_kv_body(eps: real, ev: UnitEvent, ins: Seq<Seq<Tensor>>, kvv: Tensor)
    requires
        kvv.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == kvv,
        b1_rel(eps, b1_op_matvec(), ins, kvv),
        ins.len() == 2,
    ensures
        forall|b: int|
            0 <= b < b1_k_kv().body.len() ==> #[trigger] ev.body_values.contains_key((0, b))
                && body_len(entry(ev), ev.args, b1_k_kv(), 0, b) == Some(
                ev.body_values[(0, b)].len() as int,
            ) && (b1_sem(eps).policy.rel)(
                b1_k_kv().body[b].op,
                body_ins(b1_k_kv(), ev, ins, 0, b),
                ev.body_values[(0, b)],
            ),
{
    let k = b1_k_kv();
    lemma_b1_kv_fields();
    lemma_b1_policy_fields(eps);
    assert(body_ins(k, ev, ins, 0, 0) =~= ins);
    lemma_b1_const_eval(entry(ev), ev.args, seq![0int], 2);
}

/// `kv`'s output clause of `item_ok` (the stored output is only passed along: hidden).
pub proof fn lemma_b1_kv_outs(ev: UnitEvent, ins: Seq<Seq<Tensor>>, kvv: Tensor)
    requires
        ev.body_values[(0int, 0int)] == kvv,
        output_stored(
            b1_codecs(),
            exit(ev),
            ev.args,
            out(b1_v_kv_write(0, 2), Operand::Body(0)),
            0,
            seq![kvv],
        ),
    ensures
        forall|o: int|
            0 <= o < b1_k_kv().outputs.len() ==> output_stored(
                b1_codecs(),
                exit(ev),
                ev.args,
                #[trigger] b1_k_kv().outputs[o],
                0,
                operand_vals(b1_k_kv(), ev, ins, 0, b1_k_kv().outputs[o].source),
            ),
{
    let k = b1_k_kv();
    lemma_b1_kv_fields();
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        b1_codecs(),
        exit(ev),
        ev.args,
        #[trigger] k.outputs[o],
        0,
        operand_vals(k, ev, ins, 0, k.outputs[o].source),
    ) by {
        assert(o == 0);
        assert(operand_vals(k, ev, ins, 0, k.outputs[o].source) == seq![kvv]);
    }
}

/// `kv`'s clean item is correct.
pub proof fn lemma_b1_kv_item_ok(eps: real, ev: UnitEvent, x: Tensor, w: Tensor, kvv: Tensor)
    requires
        item_inputs(b1_codecs(), entry(ev), ev.args, b1_k_kv(), 0) == Some(b1_kv_ins(x, w)),
        kvv.len() == 2,
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == kvv,
        b1_rel(eps, b1_op_matvec(), b1_kv_ins(x, w), kvv),
        output_stored(
            b1_codecs(),
            exit(ev),
            ev.args,
            out(b1_v_kv_write(0, 2), Operand::Body(0)),
            0,
            seq![kvv],
        ),
    ensures
        item_ok(b1_sem(eps), b1_k_kv(), ev, 0),
{
    lemma_b1_kv_body(eps, ev, b1_kv_ins(x, w), kvv);
    lemma_b1_kv_outs(ev, b1_kv_ins(x, w), kvv);
}

/// `meets` for `kv` (contract 3), clean item: the step's own KV page holds the matvec of norm copy
/// 0 and `w_attn`.
pub proof fn lemma_b1_meets_kv(
    eps: real,
    ev: UnitEvent,
    step: nat,
    x: Tensor,
    w: Tensor,
    kvv: Tensor,
)
    requires
        1 <= step <= 3,
        ev.args == b1_args(step),
        b1_events_ok(b1_k_kv(), ev),
        x.len() == 2 && w.len() == 4 && kvv.len() == 2,
        b1_holds_vec(entry(ev), step, b1_v_x(0, 2), x),
        b1_holds_vec(entry(ev), step, b1_v_w_attn(0, 4), w),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == kvv,
        b1_rel(eps, b1_op_matvec(), seq![seq![x], seq![w]], kvv),
        b1_pt_row_stored(exit(ev), 0, step),
        forall|e: int|
            0 <= e < 2 ==> #[trigger] b1_page_elem_is(
                exit(ev),
                step,
                b1_pt_page(step, b1_pos(step)),
                e,
                Scalar::Finite(kvv[e]),
            ),
    ensures
        meets(b1_k_kv(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_kv(), ev, 0),
{
    reveal(b1_kv_out_ok);
    lemma_b1_kvw_stored(exit(ev), step, Operand::Body(0), kvv);
    assert(b1_kv_out_ok(ev, kvv));
    lemma_b1_kv_inputs(ev, step, x, w);
    lemma_b1_kv_not_faulted(ev, x, w, kvv);
    assert(b1_kv_ins(x, w) == seq![seq![x], seq![w]]);
    lemma_b1_kv_item_ok(eps, ev, x, w, kvv);
    lemma_b1_kv_fields();
    lemma_b1_no_copy(b1_codecs(), b1_k_kv(), ev, 0);
    assert(b1_item_meets(b1_k_kv(), b1_sem(eps), ev, 0)) by {
        reveal(b1_item_meets);
    }
    lemma_b1_meets_one(b1_k_kv(), b1_sem(eps), ev);
}

/// `meets` for the page-table write (contract 14): no port, output or body, so its one item is
/// correct and never faults; only its event (the page-table row and its integer postcondition)
/// matters.
pub proof fn lemma_b1_meets_pt(eps: real, ev: UnitEvent)
    requires
        b1_events_ok(b1_k_pt(), ev),
    ensures
        meets(b1_k_pt(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_pt(), ev, 0),
{
    let (k, sem, cx, args) = (b1_k_pt(), b1_sem(eps), b1_codecs(), ev.args);
    lemma_b1_k_pt();
    assert(Seq::new(
        k.inputs.len(),
        |p: int| port_tensors(cx, entry(ev), args, k.inputs[p], 0).unwrap(),
    ) =~= Seq::<Seq<Tensor>>::empty());
    assert(item_inputs(cx, entry(ev), args, k, 0) == Some(Seq::<Seq<Tensor>>::empty()));
    assert(!output_nonfinite(cx, k, ev, 0));
    assert(item_ok(sem, k, ev, 0));
    assert(copies_exact(cx, k, ev, 0));
    assert(b1_item_meets(k, sem, ev, 0)) by {
        reveal(b1_item_meets);
    }
    lemma_b1_meets_one(k, sem, ev);
}

/// `meets` for the host's read of the token (contract 16): no port, output or body, so its one item
/// is correct and never faults; only its event matters.
pub proof fn lemma_b1_meets_host_read(eps: real, ev: UnitEvent)
    requires
        b1_events_ok(b1_k_host_read(), ev),
    ensures
        meets(b1_k_host_read(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_host_read(), ev, 0),
{
    let (k, sem, cx, args) = (b1_k_host_read(), b1_sem(eps), b1_codecs(), ev.args);
    lemma_b1_k_host_read();
    assert(Seq::new(
        k.inputs.len(),
        |p: int| port_tensors(cx, entry(ev), args, k.inputs[p], 0).unwrap(),
    ) =~= Seq::<Seq<Tensor>>::empty());
    assert(item_inputs(cx, entry(ev), args, k, 0) == Some(Seq::<Seq<Tensor>>::empty()));
    assert(!output_nonfinite(cx, k, ev, 0));
    assert(item_ok(sem, k, ev, 0));
    assert(copies_exact(cx, k, ev, 0));
    assert(b1_item_meets(k, sem, ev, 0)) by {
        reveal(b1_item_meets);
    }
    lemma_b1_meets_one(k, sem, ev);
}

} // verus!

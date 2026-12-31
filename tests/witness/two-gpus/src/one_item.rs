//! A contract of one item, with one member a port, meets its contract (`meets`) on an execution
//! whose memories decode to given tensors.
//!
//! Two kinds of unit: one body node over the ports, stored in every output (`lemma_compute_meets`),
//! and no body, the output a copy of the port (`lemma_copy_meets`). A view is described by what its
//! points decode to (`row_stores`), which a view family gets from bytes (`row_decodes`). Values are
//! parameters: nothing here names a run.
use crate::local::*;
use crate::terms::*;
use crate::unit::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a view holds
/// The view's one member of item 0 is the tensor `x`.
pub open spec fn row_reads(cx: CodecEnv, m: Mem, args: Args, v: View, x: Tensor) -> bool {
    member_tensor(cx, m, args, port(v, one_member()), 0, 0) == Some(x)
}

/// A port without zero points reads its view, whatever its member count and mirror say.
pub proof fn lemma_plain_port(cx: CodecEnv, m: Mem, args: Args, p: Port)
    requires
        p.zero.len() == 0,
    ensures
        member_tensor(cx, m, args, p, 0, 0) == member_tensor(
            cx,
            m,
            args,
            port(p.view, one_member()),
            0,
            0,
        ),
{
    let q = port(p.view, one_member());
    assert forall|e: int|
        #![trigger elem_at(cx, m, args, p, 0, 0, e)]
        #![trigger elem_at(cx, m, args, q, 0, 0, e)]
        elem_at(cx, m, args, p, 0, 0, e) == elem_at(cx, m, args, q, 0, 0, e) by {}
    let n = member_len(args, p.view, 0, 0);
    if n >= 0 {
        assert(Seq::new(n as nat, |e: int| finite_val(elem_at(cx, m, args, p, 0, 0, e)))
            =~= Seq::new(n as nat, |e: int| finite_val(elem_at(cx, m, args, q, 0, 0, e))));
    }
}

/// Every point of item 0 decodes to its element of `x`.
#[verifier::opaque]
pub open spec fn row_stores(cx: CodecEnv, m: Mem, args: Args, v: View, x: Tensor) -> bool {
    forall|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && pt.len() >= 1 && pt[0] == 0 ==> pt.len() >= 3 && pt[1] == 0 && 0
            <= pt[2] < x.len() && view_scalar(cx, m, args, v, pt) == Some(Scalar::Finite(x[pt[2]]))
}

/// A view whose item 0 is covered, and whose points decode to `x`, reads as `x`.
pub proof fn lemma_row_reads(cx: CodecEnv, m: Mem, args: Args, v: View, x: Tensor)
    requires
        row_stores(cx, m, args, v, x),
        member_len(args, v, 0, 0) == x.len(),
        row_covered(m, args, v, 0),
        bounds_in_order(v),
    ensures
        row_reads(cx, m, args, v, x),
{
    reveal(row_stores);
    assert forall|e: int| 0 <= e < x.len() implies #[trigger] elem_at(
        cx,
        m,
        args,
        port(v, one_member()),
        0,
        0,
        e,
    ) == Some(Scalar::Finite(x[e])) by {
        assert(has_point(m, args, v, 0, 0, e));
        lemma_elem_point(m, args, v, 0, 0, e);
        let pt = elem_point(m, args, v, 0, 0, e).unwrap();
        assert(point_ok(m, args, v, pt));
    }
    assert(Seq::new(
        x.len(),
        |e: int| finite_val(elem_at(cx, m, args, port(v, one_member()), 0, 0, e)),
    ) =~= x);
}

// ---------------------------------------------------------------- Events
/// The events of `ev` are `k`'s, each physically safe.
#[verifier::opaque]
pub open spec fn events_safe(k: KernelContract, ev: UnitEvent) -> bool {
    &&& ev.events.len() == k.events.len()
    &&& forall|j: int|
        0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j])
}

// ---------------------------------------------------------------- The one item
/// One item, one member a port, no zero points and no pinned coordinate.
#[verifier::opaque]
pub open spec fn one_item(k: KernelContract, ev: UnitEvent) -> bool {
    &&& item_count(entry(ev), ev.args, k) == 1
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).members == one_member()
            && k.inputs[p].pin.get() is None && k.inputs[p].zero.len() == 0
}

/// Port `p` reads `xs[p]`, for every port.
#[verifier::opaque]
pub open spec fn ports_read(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    xs: Seq<Tensor>,
) -> bool {
    &&& xs.len() == k.inputs.len()
    &&& forall|p: int|
        0 <= p < xs.len() ==> row_reads(
            cx,
            entry(ev),
            ev.args,
            (#[trigger] k.inputs[p]).view,
            xs[p],
        )
}

/// One member a port: the item's inputs.
pub open spec fn one_member_each(xs: Seq<Tensor>) -> Seq<Seq<Tensor>> {
    Seq::new(xs.len(), |p: int| seq![xs[p]])
}

/// A one-member port gives its member.
pub proof fn lemma_one_member_port(cx: CodecEnv, m: Mem, args: Args, p: Port, x: Tensor)
    requires
        p.members == one_member(),
        p.pin.get() is None,
        p.zero.len() == 0,
        row_reads(cx, m, args, p.view, x),
    ensures
        member_count(m, args, p, 0) == 1,
        port_tensors(cx, m, args, p, 0) == Some(seq![x]),
{
    hide(member_tensor);
    lemma_plain_port(cx, m, args, p);
    lemma_lin_const(args, seq![0int], 1);
    lemma_aff_without_words(m, args, seq![0int], lin(1, seq![]));
    assert(member_count(m, args, p, 0) == 1);
    assert forall|j: int| 0 <= j < 1 implies (#[trigger] member_tensor(
        cx,
        m,
        args,
        p,
        0,
        j,
    )) is Some by {
        assert(j == 0);
    }
    assert(Seq::new(1, |j: int| member_tensor(cx, m, args, p, 0, j).unwrap()) =~= seq![x]);
}

/// The item's inputs, from its ports.
pub proof fn lemma_one_item_inputs(cx: CodecEnv, k: KernelContract, ev: UnitEvent, xs: Seq<Tensor>)
    requires
        one_item(k, ev),
        ports_read(cx, k, ev, xs),
    ensures
        item_inputs(cx, entry(ev), ev.args, k, 0) == Some(one_member_each(xs)),
{
    reveal(one_item);
    reveal(ports_read);
    let (m, args) = (entry(ev), ev.args);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[p],
        0,
    ) == Some(seq![xs[p]]) by {
        assert(row_reads(cx, m, args, k.inputs[p].view, xs[p]));
        lemma_one_member_port(cx, m, args, k.inputs[p], xs[p]);
    }
    assert(Seq::new(k.inputs.len(), |p: int| port_tensors(cx, m, args, k.inputs[p], 0).unwrap())
        =~= one_member_each(xs));
}

/// Every output's points decode to `ys[o]`.
#[verifier::opaque]
pub open spec fn outputs_store(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    ys: Seq<Tensor>,
) -> bool {
    &&& ys.len() == k.outputs.len()
    &&& forall|o: int|
        0 <= o < ys.len() ==> row_stores(
            cx,
            exit(ev),
            ev.args,
            (#[trigger] k.outputs[o]).view,
            ys[o],
        )
}

/// Finite inputs and finite outputs: the item did not fault.
pub proof fn lemma_one_item_clean(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    xs: Seq<Tensor>,
    ys: Seq<Tensor>,
)
    requires
        one_item(k, ev),
        ports_read(cx, k, ev, xs),
        outputs_store(cx, k, ev, ys),
    ensures
        !item_faulted(cx, k, ev, 0),
{
    lemma_one_item_inputs(cx, k, ev, xs);
    reveal(one_item);
    assert(!output_nonfinite(cx, k, ev, 0)) by {
        reveal(outputs_store);
        reveal(row_stores);
        assert forall|o: int, pt: Point|
            0 <= o < k.outputs.len() && #[trigger] point_ok(
                exit(ev),
                ev.args,
                k.outputs[o].view,
                pt,
            ) && pt.len() >= 1 && pt[0] == 0 implies view_scalar(
            cx,
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) != Some(Scalar::NonFinite) by {
            assert(row_stores(cx, exit(ev), ev.args, k.outputs[o].view, ys[o]));
        }
    }
}

/// An output whose points decode to `y` stores it.
pub proof fn lemma_row_stored(cx: CodecEnv, m: Mem, args: Args, o: Output, y: Tensor)
    requires
        row_stores(cx, m, args, o.view, y),
    ensures
        output_stored(cx, m, args, o, 0, seq![y]),
{
    reveal(row_stores);
}

/// What `meets` asks of item 0, when it did not fault.
#[verifier::opaque]
pub open spec fn item_right(k: KernelContract, sem: Sem, ev: UnitEvent) -> bool {
    &&& !item_faulted(sem.codecs, k, ev, 0)
    &&& item_ok(sem, k, ev, 0)
    &&& copies_exact(sem.codecs, k, ev, 0)
}

/// No item of the unit faulted.
#[verifier::opaque]
pub open spec fn no_item_faulted(cx: CodecEnv, k: KernelContract, ev: UnitEvent) -> bool {
    forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_faulted(cx, k, ev, i)
}

/// The one item and the events are the contract.
pub proof fn lemma_one_item_meets(k: KernelContract, sem: Sem, ev: UnitEvent)
    requires
        events_safe(k, ev),
        one_item(k, ev),
        item_right(k, sem, ev),
    ensures
        meets(k, sem, ev),
        no_item_faulted(sem.codecs, k, ev),
{
    hide(event_ok);
    hide(item_faulted);
    hide(item_ok);
    hide(copies_exact);
    reveal(events_safe);
    reveal(one_item);
    reveal(no_item_faulted);
    reveal(item_right);
}

// ---------------------------------------------------------------- One body node
/// The contract's one body node reads the ports in order and is stored in every output.
#[verifier::opaque]
pub open spec fn computes_in_order(k: KernelContract) -> bool {
    &&& k.body.len() == 1
    &&& k.body[0].args.len() == k.inputs.len()
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> #[trigger] k.body[0].args[p] == Operand::Input(p as nat)
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source == Operand::Body(0)
}

/// The body value of item 0 is `y`, of the declared length, and the relation accepts it on the
/// inputs `xs`.
#[verifier::opaque]
pub open spec fn body_value_is(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    xs: Seq<Tensor>,
    y: Tensor,
) -> bool {
    &&& ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == y
    &&& body_len(entry(ev), ev.args, k, 0, 0) == Some(y.len() as int)
    &&& (sem.policy.rel)(k.body[0].op, one_member_each(xs), y)
}

/// The item of a computing unit is `item_ok`.
pub proof fn lemma_compute_item_ok(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    xs: Seq<Tensor>,
    y: Tensor,
)
    requires
        one_item(k, ev),
        computes_in_order(k),
        ports_read(sem.codecs, k, ev, xs),
        body_value_is(k, sem, ev, xs, y),
        outputs_store(sem.codecs, k, ev, Seq::new(k.outputs.len(), |o: int| y)),
    ensures
        item_ok(sem, k, ev, 0),
{
    let cx = sem.codecs;
    lemma_one_item_inputs(cx, k, ev, xs);
    let ins = one_member_each(xs);
    reveal(computes_in_order);
    reveal(body_value_is);
    assert(xs.len() == k.inputs.len()) by {
        reveal(ports_read);
    }
    assert(body_ins(k, ev, ins, 0, 0) =~= ins) by {
        assert forall|p: int| 0 <= p < ins.len() implies #[trigger] body_ins(k, ev, ins, 0, 0)[p]
            == ins[p] by {
            assert(k.body[0].args[p] == Operand::Input(p as nat));
        }
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ev),
        ev.args,
        #[trigger] k.outputs[o],
        0,
        operand_vals(k, ev, ins, 0, k.outputs[o].source),
    ) by {
        reveal(outputs_store);
        let ys = Seq::new(k.outputs.len(), |o: int| y);
        assert(row_stores(cx, exit(ev), ev.args, k.outputs[o].view, ys[o]));
        lemma_row_stored(cx, exit(ev), ev.args, k.outputs[o], y);
        assert(k.outputs[o].source == Operand::Body(0));
    }
}

/// **A computing unit meets its contract** when its ports decode to `xs`, every output stores `y`,
/// and the relation accepts `y` on `xs`.
pub proof fn lemma_compute_meets(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    xs: Seq<Tensor>,
    y: Tensor,
)
    requires
        events_safe(k, ev),
        one_item(k, ev),
        computes_in_order(k),
        ports_read(sem.codecs, k, ev, xs),
        body_value_is(k, sem, ev, xs, y),
        outputs_store(sem.codecs, k, ev, Seq::new(k.outputs.len(), |o: int| y)),
    ensures
        meets(k, sem, ev),
        no_item_faulted(sem.codecs, k, ev),
{
    lemma_compute_item_ok(k, sem, ev, xs, y);
    lemma_one_item_clean(sem.codecs, k, ev, xs, Seq::new(k.outputs.len(), |o: int| y));
    assert(copies_exact(sem.codecs, k, ev, 0)) by {
        reveal(computes_in_order);
        assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] copy_source(k, o)
            == -1 by {
            assert(k.outputs[o].source == Operand::Body(0));
        }
    }
    reveal(item_right);
    lemma_one_item_meets(k, sem, ev);
}

// ---------------------------------------------------------------- One copied port
/// No body: the one output is a copy of the one port.
#[verifier::opaque]
pub open spec fn copies_port(k: KernelContract) -> bool {
    &&& k.body.len() == 0
    &&& k.inputs.len() == 1 && k.outputs.len() == 1
    &&& k.outputs[0].source == Operand::Input(0)
}

/// The one member of a plain port.
pub proof fn lemma_one_member(cx: CodecEnv, m: Mem, args: Args, p: Port, x: Tensor)
    requires
        p.members == one_member(),
        p.pin.get() is None,
        p.zero.len() == 0,
        row_reads(cx, m, args, p.view, x),
    ensures
        member_count(m, args, p, 0) == 1,
        member_tensor(cx, m, args, p, 0, 0) == Some(x),
{
    lemma_plain_port(cx, m, args, p);
    lemma_one_member_port(cx, m, args, p, x);
}

/// The copied port has one member, `x`.
proof fn lemma_copied_member(k: KernelContract, cx: CodecEnv, ev: UnitEvent, x: Tensor)
    requires
        one_item(k, ev),
        copies_port(k),
        row_reads(cx, entry(ev), ev.args, k.inputs[0].view, x),
    ensures
        k.outputs.len() == 1,
        copy_source(k, 0) == 0,
        member_count(entry(ev), ev.args, k.inputs[0], 0) == 1,
        member_tensor(cx, entry(ev), ev.args, k.inputs[0], 0, 0) == Some(x),
{
    reveal(one_item);
    reveal(copies_port);
    lemma_one_member(cx, entry(ev), ev.args, k.inputs[0], x);
}

/// The copied points hold the port's elements.
pub proof fn lemma_copy_exact(k: KernelContract, cx: CodecEnv, ev: UnitEvent, x: Tensor)
    requires
        one_item(k, ev),
        copies_port(k),
        row_reads(cx, entry(ev), ev.args, k.inputs[0].view, x),
        row_stores(cx, exit(ev), ev.args, k.outputs[0].view, x),
    ensures
        copies_exact(cx, k, ev, 0),
{
    hide(member_tensor);
    hide(member_count);
    hide(view_scalar);
    hide(point_ok);
    lemma_copied_member(k, cx, ev, x);
    assert forall|pt: Point| #[trigger]
        point_ok(exit(ev), ev.args, k.outputs[0].view, pt) && pt.len() >= 3 && pt[0] == 0 && 0
            <= pt[1] < 1 implies 0 <= pt[2] < x.len() && view_scalar(
        cx,
        exit(ev),
        ev.args,
        k.outputs[0].view,
        pt,
    ) == Some(Scalar::Finite(x[pt[2]])) by {
        reveal(row_stores);
    }
}

/// **A one-port copy meets its contract** when the port decodes to `x` and the output stores `x`.
pub proof fn lemma_copy_meets(k: KernelContract, sem: Sem, ev: UnitEvent, x: Tensor)
    requires
        events_safe(k, ev),
        one_item(k, ev),
        copies_port(k),
        row_reads(sem.codecs, entry(ev), ev.args, k.inputs[0].view, x),
        row_stores(sem.codecs, exit(ev), ev.args, k.outputs[0].view, x),
    ensures
        meets(k, sem, ev),
        no_item_faulted(sem.codecs, k, ev),
{
    // Hidden: 415,023 with it, 608,292 without (dearest of four seeds).
    hide(member_tensor);
    let cx = sem.codecs;
    lemma_copy_exact(k, cx, ev, x);
    reveal(copies_port);
    assert(ports_read(cx, k, ev, seq![x])) by {
        reveal(ports_read);
    }
    assert(outputs_store(cx, k, ev, seq![x])) by {
        reveal(outputs_store);
    }
    lemma_one_item_clean(cx, k, ev, seq![x], seq![x]);
    lemma_one_item_inputs(cx, k, ev, seq![x]);
    lemma_row_stored(cx, exit(ev), ev.args, k.outputs[0], x);
    assert(one_member_each(seq![x])[0] == seq![x]);
    assert(item_ok(sem, k, ev, 0));
    reveal(item_right);
    lemma_one_item_meets(k, sem, ev);
}

// ---------------------------------------------------------------- Several events, spare ports
/// Event `j` touched only what its views cover, and the integer facts it promises hold after it.
#[verifier::opaque]
pub open spec fn event_confined(k: KernelContract, ev: UnitEvent, j: int) -> bool {
    let (e, se) = (k.events[j], ev.events[j]);
    &&& ints_hold(e.int_post, se.m1, ev.args)
    &&& se.loads.subset_of(views_footprint(se.m0, ev.args, e.reads))
    &&& se.stores.subset_of(views_write_bytes(se.m0, ev.args, e.writes))
    &&& same_outside(se.m0, se.m1, se.stores)
}

/// A unit whose every event touched only its views is safe.
pub proof fn lemma_events_safe(k: KernelContract, ev: UnitEvent)
    requires
        ev.events.len() == k.events.len(),
        forall|j: int| 0 <= j < k.events.len() ==> #[trigger] event_confined(k, ev, j),
    ensures
        events_safe(k, ev),
{
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(event_confined(k, ev, j));
        reveal(event_confined);
    }
    reveal(events_safe);
}

/// The contract's one body node reads the ports `ps`, in that order, and is stored in every output.
/// The other ports are read by no operand (a mirror of one of `ps`).
#[verifier::opaque]
pub open spec fn computes_picked(k: KernelContract, ps: Seq<nat>) -> bool {
    &&& k.body.len() == 1
    &&& k.body[0].args.len() == ps.len()
    &&& forall|a: int|
        0 <= a < ps.len() ==> #[trigger] k.body[0].args[a] == Operand::Input(ps[a]) && ps[a]
            < k.inputs.len()
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source == Operand::Body(0)
}

/// The tensors the operands read, of the ports' `xs`.
pub open spec fn picked(xs: Seq<Tensor>, ps: Seq<nat>) -> Seq<Tensor> {
    Seq::new(ps.len(), |a: int| xs[ps[a] as int])
}

/// The item of a unit that reads some of its ports is `item_ok`.
pub proof fn lemma_picked_item_ok(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    ps: Seq<nat>,
    xs: Seq<Tensor>,
    y: Tensor,
)
    requires
        one_item(k, ev),
        computes_picked(k, ps),
        ports_read(sem.codecs, k, ev, xs),
        body_value_is(k, sem, ev, picked(xs, ps), y),
        outputs_store(sem.codecs, k, ev, Seq::new(k.outputs.len(), |o: int| y)),
    ensures
        item_ok(sem, k, ev, 0),
{
    let cx = sem.codecs;
    lemma_one_item_inputs(cx, k, ev, xs);
    let (ins, got) = (one_member_each(xs), one_member_each(picked(xs, ps)));
    reveal(computes_picked);
    reveal(body_value_is);
    assert(xs.len() == k.inputs.len()) by {
        reveal(ports_read);
    }
    assert(body_ins(k, ev, ins, 0, 0) =~= got) by {
        assert forall|a: int| 0 <= a < got.len() implies #[trigger] body_ins(k, ev, ins, 0, 0)[a]
            == got[a] by {
            assert(k.body[0].args[a] == Operand::Input(ps[a]));
        }
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ev),
        ev.args,
        #[trigger] k.outputs[o],
        0,
        operand_vals(k, ev, ins, 0, k.outputs[o].source),
    ) by {
        reveal(outputs_store);
        let ys = Seq::new(k.outputs.len(), |o: int| y);
        assert(row_stores(cx, exit(ev), ev.args, k.outputs[o].view, ys[o]));
        lemma_row_stored(cx, exit(ev), ev.args, k.outputs[o], y);
        assert(k.outputs[o].source == Operand::Body(0));
    }
}

/// **A computing unit with spare ports meets its contract**: as `lemma_compute_meets`, with the
/// body reading the ports `ps`.
pub proof fn lemma_compute_picked_meets(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    ps: Seq<nat>,
    xs: Seq<Tensor>,
    y: Tensor,
)
    requires
        events_safe(k, ev),
        one_item(k, ev),
        computes_picked(k, ps),
        ports_read(sem.codecs, k, ev, xs),
        body_value_is(k, sem, ev, picked(xs, ps), y),
        outputs_store(sem.codecs, k, ev, Seq::new(k.outputs.len(), |o: int| y)),
    ensures
        meets(k, sem, ev),
        no_item_faulted(sem.codecs, k, ev),
{
    lemma_picked_item_ok(k, sem, ev, ps, xs, y);
    lemma_one_item_clean(sem.codecs, k, ev, xs, Seq::new(k.outputs.len(), |o: int| y));
    assert(copies_exact(sem.codecs, k, ev, 0)) by {
        reveal(computes_picked);
        assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] copy_source(k, o)
            == -1 by {
            assert(k.outputs[o].source == Operand::Body(0));
        }
    }
    reveal(item_right);
    lemma_one_item_meets(k, sem, ev);
}

// ---------------------------------------------------------------- Bytes
/// The `w` bytes at `a` are initialized and decode to `v`.
#[verifier::opaque]
pub open spec fn cell_decodes(
    cx: CodecEnv,
    codec: CodecId,
    m: Mem,
    a: Addr,
    w: nat,
    v: Scalar,
) -> bool {
    &&& forall|b: int| 0 <= b < w ==> #[trigger] m.bytes.contains_key(addr_plus(a, b))
    &&& (cx.decode)(codec, 0, seq![Seq::new(w, |b: int| m.bytes[addr_plus(a, b)])]) == v
}

/// A one-cell view on lane 0 decodes what its cell's bytes do, at any width.
pub proof fn lemma_cell_decodes(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: View,
    pt: Point,
    a: Addr,
    x: Scalar,
)
    requires
        v.cells.len() == 1,
        v.lane == lin(0, seq![]),
        cell_addr(m, args, pt, v.cells[0]) == Some(a),
        cell_decodes(cx, v.codec, m, a, v.cells[0].dtype.width, x),
    ensures
        view_scalar(cx, m, args, v, pt) == Some(x),
{
    reveal(cell_decodes);
    lemma_lin_const(args, pt, 0);
    let bs = Seq::new(v.cells[0].dtype.width, |b: int| m.bytes[addr_plus(a, b)]);
    assert(cell_value(m, args, pt, v.cells[0]) == Some(bs));
    assert(Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap()) =~= seq![
        bs,
    ]);
}

/// The row's `w`-byte cells, one after another from the address `a`, are initialized and decode to
/// `x`.
#[verifier::opaque]
pub open spec fn row_decodes(
    cx: CodecEnv,
    codec: CodecId,
    m: Mem,
    a: Addr,
    w: nat,
    x: Tensor,
) -> bool {
    forall|e: int|
        0 <= e < x.len() ==> #[trigger] cell_decodes(
            cx,
            codec,
            m,
            addr_plus(a, w * e),
            w,
            Scalar::Finite(x[e]),
        )
}

} // verus!

//! **What a contract reads of its buffers' devices is all that its meaning depends on.** A result
//! is given for the GPU's bytes alone, and has to be right in every memory that has them.
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::frame_proof::{
    lemma_affine_agree, lemma_cells_at_agree, lemma_guards_agree, lemma_read_agree,
};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Every byte of the devices `near`.
pub open spec fn bytes_on(near: ISet<DeviceId>) -> ISet<Addr> {
    ISet::new(|x: Addr| near.contains(x.device))
}

/// Buffer `b`, if it has a place, is on one of the devices `near`.
pub open spec fn buffer_on(args: Args, near: ISet<DeviceId>, b: BufferId) -> bool {
    args.base.contains_key(b) ==> near.contains(args.base[b].device)
}

/// Every word of the term is on `near`.
pub open spec fn affine_on(args: Args, near: ISet<DeviceId>, a: Affine) -> bool {
    forall|k: int|
        0 <= k < a.words.len() ==> buffer_on(args, near, (#[trigger] a.words[k]).1.buffer)
}

/// Every word of the terms is on `near`.
pub open spec fn affines_on(args: Args, near: ISet<DeviceId>, gs: Seq<Affine>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> affine_on(args, near, #[trigger] gs[k])
}

/// Every cell, and every word that places one, is on `near`.
pub open spec fn cells_on(args: Args, near: ISet<DeviceId>, cs: Seq<Cell>) -> bool {
    forall|k: int|
        0 <= k < cs.len() ==> buffer_on(args, near, (#[trigger] cs[k]).buffer) && affine_on(
            args,
            near,
            cs[k].offset,
        )
}

/// All that a view reads or writes is on `near`.
#[verifier::opaque]
pub open spec fn view_on(args: Args, near: ISet<DeviceId>, v: View) -> bool {
    affines_on(args, near, v.guards) && cells_on(args, near, v.cells) && cells_on(
        args,
        near,
        v.write_units,
    )
}

/// All that says where a view's elements are is on `near`: the words of its guards and of its
/// cells' offsets. The elements themselves may be elsewhere.
#[verifier::opaque]
pub open spec fn view_found_on(args: Args, near: ISet<DeviceId>, v: View) -> bool {
    affines_on(args, near, v.guards) && offsets_on(args, near, v.cells) && offsets_on(
        args,
        near,
        v.write_units,
    )
}

/// Every word of the cells' offsets is on `near`.
pub open spec fn offsets_on(args: Args, near: ISet<DeviceId>, cs: Seq<Cell>) -> bool {
    forall|k: int| 0 <= k < cs.len() ==> affine_on(args, near, (#[trigger] cs[k]).offset)
}

/// A view that is on `near` is found there.
pub proof fn lemma_found(args: Args, near: ISet<DeviceId>, v: View)
    requires
        view_on(args, near, v),
    ensures
        view_found_on(args, near, v),
{
    reveal(view_on);
    reveal(view_found_on);
}

/// All that a term of an item with this pin reads is on `near`.
#[verifier::opaque]
pub open spec fn term_on(args: Args, near: ISet<DeviceId>, pin: PinRef, a: Affine) -> bool {
    affine_on(args, near, a) && (pin.get() matches Some(p) ==> affines_on(args, near, p.guards))
}

/// All that a port reads is on `near`.
#[verifier::opaque]
pub open spec fn port_on(args: Args, near: ISet<DeviceId>, p: Port) -> bool {
    view_on(args, near, p.view) && affines_on(args, near, p.zero) && term_on(
        args,
        near,
        p.pin,
        p.members,
    )
}

/// The two memories have the same bytes on `near`.
pub open spec fn alike(g: Mem, m: Mem, near: ISet<DeviceId>) -> bool {
    agree_on(g, m, bytes_on(near))
}

// ---------------------------------------------------------------- Terms and places
/// A term has one value in both.
pub proof fn lemma_affine_alike(
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    pt: Point,
    a: Affine,
)
    requires
        alike(g, m, near) && affine_on(args, near, a),
    ensures
        eval_affine(g, args, pt, a) == eval_affine(m, args, pt, a),
{
    assert forall|x: Addr| #[trigger] affine_reads(args, pt, a).contains(x) implies bytes_on(
        near,
    ).contains(x) by {
        let k = choose|k: int|
            0 <= k < a.words.len() && #[trigger] word_bytes(args, pt, a.words[k].1).contains(x);
        assert(buffer_on(args, near, a.words[k].1.buffer));
    }
    lemma_affine_agree(g, m, args, pt, a);
}

/// Guards hold in both or in neither.
pub proof fn lemma_guards_alike(
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    pt: Point,
    gs: Seq<Affine>,
)
    requires
        alike(g, m, near) && affines_on(args, near, gs),
    ensures
        guards_hold(g, args, pt, gs) == guards_hold(m, args, pt, gs),
{
    assert forall|x: Addr| #[trigger] guards_reads(args, pt, gs).contains(x) implies bytes_on(
        near,
    ).contains(x) by {
        let k = choose|k: int|
            0 <= k < gs.len() && #[trigger] affine_reads(args, pt, gs[k]).contains(x);
        assert(affine_on(args, near, gs[k]));
        let j = choose|j: int|
            0 <= j < gs[k].words.len() && #[trigger] word_bytes(
                args,
                pt,
                gs[k].words[j].1,
            ).contains(x);
        assert(buffer_on(args, near, gs[k].words[j].1.buffer));
    }
    lemma_guards_agree(g, m, args, pt, gs);
}

/// A cell stands at one place in both, and holds the same.
pub proof fn lemma_cell_alike(
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    pt: Point,
    cs: Seq<Cell>,
    k: int,
)
    requires
        alike(g, m, near) && cells_on(args, near, cs) && 0 <= k < cs.len(),
    ensures
        cell_addr(g, args, pt, cs[k]) == cell_addr(m, args, pt, cs[k]),
        cell_bytes(g, args, pt, cs[k]) == cell_bytes(m, args, pt, cs[k]),
        cell_value(g, args, pt, cs[k]) == cell_value(m, args, pt, cs[k]),
{
    let c = cs[k];
    assert(buffer_on(args, near, c.buffer) && affine_on(args, near, c.offset));
    lemma_affine_alike(g, m, args, near, pt, c.offset);
    if let Some(a) = cell_addr(g, args, pt, c) {
        assert forall|x: Addr| #[trigger] byte_range(a, c.dtype.width).contains(x) implies bytes_on(
            near,
        ).contains(x) by {}
        lemma_read_agree(g, m, a, c.dtype.width);
    }
}

/// A point counts in both or in neither.
pub proof fn lemma_point_alike(g: Mem, m: Mem, args: Args, near: ISet<DeviceId>, v: View, pt: Point)
    requires
        alike(g, m, near) && view_found_on(args, near, v),
    ensures
        point_ok(g, args, v, pt) == point_ok(m, args, v, pt),
{
    reveal(view_found_on);
    lemma_guards_alike(g, m, args, near, pt, v.guards);
}

/// The element at a point is one in both.
pub proof fn lemma_scalar_alike(
    cx: CodecEnv,
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    v: View,
    pt: Point,
)
    requires
        alike(g, m, near) && view_on(args, near, v),
    ensures
        view_scalar(cx, g, args, v, pt) == view_scalar(cx, m, args, v, pt),
{
    reveal(view_on);
    assert forall|k: int| 0 <= k < v.cells.len() implies #[trigger] cell_value(
        g,
        args,
        pt,
        v.cells[k],
    ) == cell_value(m, args, pt, v.cells[k]) by {
        lemma_cell_alike(g, m, args, near, pt, v.cells, k);
    }
    assert forall|k: int| 0 <= k < v.cells.len() implies #[trigger] cell_value(
        m,
        args,
        pt,
        v.cells[k],
    ) == cell_value(g, args, pt, v.cells[k]) by {
        lemma_cell_alike(g, m, args, near, pt, v.cells, k);
    }
    if view_scalar(cx, g, args, v, pt) is Some {
        assert(Seq::new(v.cells.len(), |k: int| cell_value(g, args, pt, v.cells[k]).unwrap())
            =~= Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap()));
    }
}

/// The bytes that a view touches are the same in both.
pub proof fn lemma_footprint_alike(g: Mem, m: Mem, args: Args, near: ISet<DeviceId>, v: View)
    requires
        alike(g, m, near) && view_found_on(args, near, v),
    ensures
        view_footprint(g, args, v) == view_footprint(m, args, v),
        view_write_bytes(g, args, v) == view_write_bytes(m, args, v),
{
    reveal(view_found_on);
    assert forall|pt: Point| #[trigger]
        cells_bytes(g, args, pt, v.cells) == cells_bytes(m, args, pt, v.cells) by {
        lemma_cells_alike(g, m, args, near, pt, v.cells);
    }
    assert forall|pt: Point| #[trigger]
        cells_bytes(g, args, pt, v.write_units) == cells_bytes(m, args, pt, v.write_units) by {
        lemma_cells_alike(g, m, args, near, pt, v.write_units);
    }
    assert forall|pt: Point| #[trigger]
        guards_hold(g, args, pt, v.guards) == guards_hold(m, args, pt, v.guards) by {
        lemma_guards_alike(g, m, args, near, pt, v.guards);
    }
    assert forall|x: Addr| view_write_bytes(g, args, v).contains(x) implies view_write_bytes(
        m,
        args,
        v,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(g, args, v, pt) && cells_bytes(g, args, pt, v.write_units).contains(x);
        assert(guards_hold(g, args, pt, v.guards));
        assert(point_ok(m, args, v, pt));
    }
    assert forall|x: Addr| view_write_bytes(m, args, v).contains(x) implies view_write_bytes(
        g,
        args,
        v,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        assert(guards_hold(g, args, pt, v.guards) == guards_hold(m, args, pt, v.guards));
        assert(cells_bytes(g, args, pt, v.write_units) == cells_bytes(m, args, pt, v.write_units));
        assert(point_ok(g, args, v, pt));
    }
    assert(view_footprint(g, args, v) =~= view_footprint(m, args, v));
    assert(view_write_bytes(g, args, v) =~= view_write_bytes(m, args, v));
}

/// So are those of a list of cells at a point.
proof fn lemma_cells_alike(
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    pt: Point,
    cs: Seq<Cell>,
)
    requires
        alike(g, m, near) && offsets_on(args, near, cs),
    ensures
        cells_bytes(g, args, pt, cs) == cells_bytes(m, args, pt, cs),
{
    assert forall|x: Addr| #[trigger] cells_reads(args, pt, cs).contains(x) implies bytes_on(
        near,
    ).contains(x) by {
        let k = choose|k: int|
            0 <= k < cs.len() && #[trigger] affine_reads(args, pt, cs[k].offset).contains(x);
        assert(affine_on(args, near, cs[k].offset));
        let j = choose|j: int|
            0 <= j < cs[k].offset.words.len() && #[trigger] word_bytes(
                args,
                pt,
                cs[k].offset.words[j].1,
            ).contains(x);
        assert(buffer_on(args, near, cs[k].offset.words[j].1.buffer));
    }
    lemma_cells_at_agree(g, m, args, pt, cs);
}

// ---------------------------------------------------------------- An item's inputs
/// The point at which an element is read is one in both.
proof fn lemma_first_alike(g: Mem, m: Mem, args: Args, near: ISet<DeviceId>, v: View, head: Point)
    requires
        alike(g, m, near) && view_found_on(args, near, v),
    ensures
        first_point(g, args, v, head) == first_point(m, args, v, head),
    decreases v.rank - head.len(), 1nat, 0nat,
{
    if head.len() >= v.rank {
        lemma_point_alike(g, m, args, near, v, head);
    } else if let Some(n) = eval_linear(args, head, v.bounds[head.len() as int]) {
        let n = if n > 0 {
            n as nat
        } else {
            0
        };
        lemma_below_alike(g, m, args, near, v, head, n);
    }
}

/// The same, with the next coordinate below `n`.
proof fn lemma_below_alike(
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    v: View,
    head: Point,
    n: nat,
)
    requires
        alike(g, m, near) && view_found_on(args, near, v),
    ensures
        first_below(g, args, v, head, n) == first_below(m, args, v, head, n),
    decreases v.rank - head.len(), 0nat, n,
{
    if n > 0 && head.len() < v.rank {
        lemma_below_alike(g, m, args, near, v, head, (n - 1) as nat);
        lemma_first_alike(g, m, args, near, v, head.push(n - 1));
    }
}

/// An element of a port is one in both.
pub proof fn lemma_elem_alike(
    cx: CodecEnv,
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    p: Port,
    at: (int, int, int),
)
    requires
        alike(g, m, near) && port_on(args, near, p),
    ensures
        elem_point(g, args, p.view, at.0, at.1, at.2) == elem_point(
            m,
            args,
            p.view,
            at.0,
            at.1,
            at.2,
        ),
        elem_at(cx, g, args, p, at.0, at.1, at.2) == elem_at(cx, m, args, p, at.0, at.1, at.2),
{
    reveal(port_on);
    reveal(elem_point);
    lemma_found(args, near, p.view);
    lemma_first_alike(g, m, args, near, p.view, seq![at.0, at.1, at.2]);
    if let Some(pt) = elem_point(g, args, p.view, at.0, at.1, at.2) {
        lemma_guards_alike(g, m, args, near, pt, p.zero);
        lemma_scalar_alike(cx, g, m, args, near, p.view, pt);
    }
}

/// The hits of a pin are the same in both.
proof fn lemma_hits_alike(g: Mem, m: Mem, args: Args, near: ISet<DeviceId>, p: Pin, i: int, n: nat)
    requires
        alike(g, m, near) && affines_on(args, near, p.guards),
    ensures
        pin_hits(g, args, p, i, n) == pin_hits(m, args, p, i, n),
    decreases n,
{
    if n > 0 {
        lemma_hits_alike(g, m, args, near, p, i, (n - 1) as nat);
        lemma_guards_alike(g, m, args, near, pin_point(i, 0, n - 1), p.guards);
    }
}

/// A term of an item is one in both.
pub proof fn lemma_term_alike(
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    pin: PinRef,
    q: Point,
    a: Affine,
)
    requires
        alike(g, m, near) && term_on(args, near, pin, a),
    ensures
        pin_eval(g, args, pin, q, a) == pin_eval(m, args, pin, q, a),
{
    reveal(term_on);
    match pin.get() {
        None => lemma_affine_alike(g, m, args, near, q, a),
        Some(p) => {
            reveal(pinned_at);
            lemma_hits_alike(g, m, args, near, p, q[0], pin_count(args, p));
            if let Some(x) = pinned_at(m, args, p, q[0]) {
                let j = if q.len() >= 2 {
                    q[1]
                } else {
                    0
                };
                lemma_affine_alike(g, m, args, near, pin_point(q[0], j, x), a);
            }
        },
    }
}

/// A member's tensor is one in both.
proof fn lemma_member_alike(
    cx: CodecEnv,
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    p: Port,
    i: int,
    j: int,
)
    requires
        alike(g, m, near) && port_on(args, near, p),
    ensures
        member_tensor(cx, g, args, p, i, j) == member_tensor(cx, m, args, p, i, j),
{
    let n = member_len(args, p.view, i, j);
    assert forall|e: int| #[trigger]
        elem_at(cx, g, args, p, i, j, e) == elem_at(cx, m, args, p, i, j, e) by {
        lemma_elem_alike(cx, g, m, args, near, p, (i, j, e));
    }
    assert forall|e: int| #[trigger]
        elem_at(cx, m, args, p, i, j, e) == elem_at(cx, g, args, p, i, j, e) by {
        lemma_elem_alike(cx, g, m, args, near, p, (i, j, e));
    }
    if n >= 0 {
        assert(Seq::new(n as nat, |e: int| finite_val(elem_at(cx, g, args, p, i, j, e)))
            =~= Seq::new(n as nat, |e: int| finite_val(elem_at(cx, m, args, p, i, j, e))));
    }
}

/// A port's tensors for an item are the same in both.
pub proof fn lemma_port_alike(
    cx: CodecEnv,
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    p: Port,
    i: int,
)
    requires
        alike(g, m, near) && port_on(args, near, p),
    ensures
        member_count(g, args, p, i) == member_count(m, args, p, i),
        forall|j: int| #[trigger]
            member_tensor(cx, g, args, p, i, j) == member_tensor(cx, m, args, p, i, j),
        port_tensors(cx, g, args, p, i) == port_tensors(cx, m, args, p, i),
{
    assert(term_on(args, near, p.pin, p.members)) by {
        reveal(port_on);
    }
    lemma_term_alike(g, m, args, near, p.pin, seq![i], p.members);
    let n = member_count(g, args, p, i);
    assert forall|j: int| #[trigger]
        member_tensor(cx, g, args, p, i, j) == member_tensor(cx, m, args, p, i, j) by {
        lemma_member_alike(cx, g, m, args, near, p, i, j);
    }
    assert forall|j: int| #[trigger]
        member_tensor(cx, m, args, p, i, j) == member_tensor(cx, g, args, p, i, j) by {
        lemma_member_alike(cx, g, m, args, near, p, i, j);
    }
    if n >= 0 {
        assert(Seq::new(n as nat, |j: int| member_tensor(cx, g, args, p, i, j).unwrap())
            =~= Seq::new(n as nat, |j: int| member_tensor(cx, m, args, p, i, j).unwrap()));
    }
}

/// **An item's inputs are the same in both memories.**
pub proof fn lemma_inputs_alike(
    cx: CodecEnv,
    g: Mem,
    m: Mem,
    args: Args,
    near: ISet<DeviceId>,
    k: KernelContract,
    i: int,
)
    requires
        alike(g, m, near),
        forall|p: int| 0 <= p < k.inputs.len() ==> port_on(args, near, #[trigger] k.inputs[p]),
    ensures
        item_inputs(cx, g, args, k, i) == item_inputs(cx, m, args, k, i),
{
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_tensors(
        cx,
        g,
        args,
        k.inputs[p],
        i,
    ) == port_tensors(cx, m, args, k.inputs[p], i) by {
        lemma_port_alike(cx, g, m, args, near, k.inputs[p], i);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[p],
        i,
    ) == port_tensors(cx, g, args, k.inputs[p], i) by {
        lemma_port_alike(cx, g, m, args, near, k.inputs[p], i);
    }
    if item_inputs(cx, g, args, k, i) is Some {
        assert(Seq::new(k.inputs.len(), |p: int| port_tensors(cx, g, args, k.inputs[p], i).unwrap())
            =~= Seq::new(
            k.inputs.len(),
            |p: int| port_tensors(cx, m, args, k.inputs[p], i).unwrap(),
        ));
    }
}

} // verus!

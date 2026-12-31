//! **What an item's inputs say of the bytes in memory**, one layer at a time: of the item its
//! ports, of a port its first member, of a member an element, and of an element the cell that holds
//! it (`lemma_read_at`).
use super::met::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The view has the point `pt`, whose one cell means the number `x`.
#[verifier::opaque]
pub open spec fn reads_number(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: View,
    pt: Point,
    x: real,
) -> bool {
    &&& point_ok(m, args, v, pt)
    &&& cell_value(m, args, pt, v.cells[0]) matches Some(b) && (cx.decode)(v.codec, 0, seq![b])
        == Scalar::Finite(x)
}

/// The inputs of item `i` as numbers. Opaque, so that who speaks of them does not open three nested
/// layers of members and elements.
#[verifier::opaque]
pub open spec fn inputs_of(cx: CodecEnv, m: Mem, args: Args, k: KernelContract, i: int) -> Option<
    Seq<Seq<Tensor>>,
> {
    item_inputs(cx, m, args, k, i)
}

/// Each element of the port is one whole cell at the point of its item, member and place, and none
/// is zero without a read.
pub open spec fn plain_port(q: Port) -> bool {
    q.view.rank == 3 && q.zero.len() == 0 && plain_read(q.view)
}

/// A port of an item whose inputs are numbers.
proof fn lemma_port_of(cx: CodecEnv, m: Mem, args: Args, k: KernelContract, i: int, p: int)
    requires
        item_inputs(cx, m, args, k, i) is Some && 0 <= p < k.inputs.len(),
    ensures
        port_tensors(cx, m, args, k.inputs[p], i) == Some(item_inputs(cx, m, args, k, i)->0[p]),
{
    assert(port_tensors(cx, m, args, k.inputs[p], i) is Some);
}

/// Its first member.
proof fn lemma_member_of(cx: CodecEnv, m: Mem, args: Args, q: Port, i: int, ts: Seq<Tensor>)
    requires
        port_tensors(cx, m, args, q, i) == Some(ts) && ts.len() >= 1,
    ensures
        member_tensor(cx, m, args, q, i, 0) == Some(ts[0]),
{
    assert(member_tensor(cx, m, args, q, i, 0) is Some);
}

/// An element of it.
proof fn lemma_elem_of(cx: CodecEnv, m: Mem, args: Args, q: Port, i: int, t: Tensor, e: int)
    requires
        member_tensor(cx, m, args, q, i, 0) == Some(t) && 0 <= e < t.len(),
    ensures
        elem_at(cx, m, args, q, i, 0, e) == Some(Scalar::Finite(t[e])),
{
    assert(elem_at(cx, m, args, q, i, 0, e) matches Some(Scalar::Finite(_)));
}

/// The cell that holds it.
proof fn lemma_cell_of(cx: CodecEnv, m: Mem, args: Args, q: Port, i: int, e: int, x: real)
    requires
        elem_at(cx, m, args, q, i, 0, e) == Some(Scalar::Finite(x)) && plain_port(q),
    ensures
        reads_number(cx, m, args, q.view, seq![i, 0int, e], x),
{
    lemma_elem_point(m, args, q.view, i, 0, e);
    let r = elem_point(m, args, q.view, i, 0, e)->0;
    assert(r =~= seq![i, 0int, e]);
    assert(cell_value(m, args, r, q.view.cells[0]) is Some);
    lemma_one_cell(cx, m, args, q.view, r, cell_value(m, args, r, q.view.cells[0])->0);
    reveal(reads_number);
}

/// **Element `e` of the first member of port `p` is what the cell at the point (`i`, 0, `e`)
/// means.**
pub proof fn lemma_read_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    k: KernelContract,
    i: int,
    p: int,
    e: int,
)
    requires
        inputs_of(cx, m, args, k, i) is Some && 0 <= p < k.inputs.len() && plain_port(k.inputs[p]),
        inputs_of(cx, m, args, k, i)->0[p].len() >= 1,
        0 <= e < inputs_of(cx, m, args, k, i)->0[p][0].len(),
    ensures
        reads_number(
            cx,
            m,
            args,
            k.inputs[p].view,
            seq![i, 0int, e],
            inputs_of(cx, m, args, k, i)->0[p][0][e],
        ),
{
    reveal(inputs_of);
    let (q, ts) = (k.inputs[p], inputs_of(cx, m, args, k, i)->0[p]);
    lemma_port_of(cx, m, args, k, i, p);
    lemma_member_of(cx, m, args, q, i, ts);
    lemma_elem_of(cx, m, args, q, i, ts[0], e);
    lemma_cell_of(cx, m, args, q, i, e, ts[0][e]);
}

/// How many members a port has whose count is the number 1 and that has no pin.
pub proof fn lemma_one_member(m: Mem, args: Args, q: Port, i: int)
    requires
        q.pin.get() is None && q.members == super::check::const_affine(1),
    ensures
        member_count(m, args, q, i) == 1,
{
    reveal_with_fuel(sum_words, 1);
    coral_plan_analysis::ranges::lemma_const_at(args, seq![i], 1);
}

} // verus!

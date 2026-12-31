//! **A copy of one block of bytes to another place, written down** (`lemma_block_good`): byte for
//! byte what the GPU holds, whatever the bytes are, numbers or not. It asks one thing of a contract
//! (`moves_block`): each output lies in the one block just where its port lies in the other. So
//! whoever finds a value in the one finds it in the other. A copy of a page has this form
//! (`copied_out`), and so has the copy of a step's words (`brought`).
use super::met::*;
use coral_runtime_session::execution_state::serial::build::*;
use coral_runtime_session::execution_state::serial::can::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::apply;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The form
/// Both cells stand `at` bytes into their blocks, which begin at `ab.0` and `ab.1`, and in the
/// blocks' `n` bytes, whatever the memory holds.
pub open spec fn stands_at(
    (c, e): (Cell, Cell),
    args: Args,
    pt: Point,
    ab: (Addr, Addr),
    n: nat,
    at: int,
) -> bool {
    &&& 0 <= at && at + c.dtype.width <= n
    &&& forall|m: Mem| #[trigger] cell_addr(m, args, pt, c) == Some(addr_plus(ab.0, at))
    &&& forall|m: Mem| #[trigger] cell_addr(m, args, pt, e) == Some(addr_plus(ab.1, at))
}

/// Point `pt` of the output is an element of a member that the port has.
pub open spec fn in_member(q: Port, args: Args, m: Mem, pt: Point) -> bool {
    0 <= pt[1] < member_count(m, args, q, pt[0]) && 0 <= pt[2] < member_len(
        args,
        q.view,
        pt[0],
        pt[1],
    )
}

/// **Output `x` has each of its elements in the block at `ab.1` just where port `q` has it in the
/// block at `ab.0`.** The port may have fewer elements than the output has places: of a place
/// without one the contract says nothing.
#[verifier::opaque]
pub open spec fn same_places(q: Port, x: Output, args: Args, ab: (Addr, Addr), n: nat) -> bool {
    let (v, u) = (q.view, x.view);
    &&& plain_read(v) && plain_read(u) && v.codec == u.codec && v.cells[0].dtype == u.cells[0].dtype
    &&& v.rank == 3 && u.rank == 3 && q.zero.len() == 0
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, 3, u.bounds) ==> (exists|at: int| #[trigger]
            stands_at((v.cells[0], u.cells[0]), args, pt, ab, n, at)) && forall|m: Mem| #[trigger]
            in_member(q, args, m, pt)
}

/// **The contract copies the `n` bytes at `ab.0` to `ab.1`**: its one event may write them all, and
/// each output is one port, moved with the block.
#[verifier::opaque]
pub open spec fn moves_block(k: KernelContract, args: Args, ab: (Addr, Addr), n: nat) -> bool {
    let e = k.events[0];
    &&& k.events.len() == 1 && e.launches.len() <= 1 && e.int_post.len() == 0 && k.body.len() == 0
    &&& forall|m: Mem|
        byte_range(ab.1, n).subset_of(#[trigger] views_write_bytes(m, args, e.writes))
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Input && 0 <= copy_source(
            k,
            o,
        ) < k.inputs.len() && same_places(k.inputs[copy_source(k, o)], k.outputs[o], args, ab, n)
}

// ---------------------------------------------------------------- The copy
/// **The copy, from memory `m`**: byte `d` of the one block goes to byte `d` of the other, for each
/// of the `n`. Where the first block has no byte yet, a 0 is written.
pub open spec fn block_copy(ab: (Addr, Addr), m: Mem, n: nat) -> EventExecution {
    let byte = |x: Addr|
        {
            let y = addr_plus(ab.0, x.offset - ab.1.offset);
            if m.bytes.contains_key(y) {
                m.bytes[y]
            } else {
                0u8
            }
        };
    EventExecution {
        m0: m,
        m1: Mem { bytes: IMap::new(|x: Addr| byte_range(ab.1, n).contains(x), byte) },
        loads: ISet::empty(),
        stores: byte_range(ab.1, n),
    }
}

/// The copy was written down from `mm.0`, and `mm.1` has the same bytes on the devices `near`,
/// where the first block is.
pub open spec fn same_there(near: ISet<DeviceId>, a: Addr, mm: (Mem, Mem)) -> bool {
    near.contains(a.device) && agree_on(mm.0, mm.1, ISet::new(|x: Addr| near.contains(x.device)))
}

/// **Byte `i` of the block arrives as it was.**
pub proof fn lemma_byte_moved(
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
    i: int,
)
    requires
        same_there(near, ab.0, (m0, m)) && 0 <= i < n && m.bytes.contains_key(addr_plus(ab.0, i)),
    ensures
        ({
            let m1 = apply(m, block_copy(ab, m0, n));
            m1.bytes.contains_key(addr_plus(ab.1, i)) && m1.bytes[addr_plus(ab.1, i)]
                == m.bytes[addr_plus(ab.0, i)]
        }),
{
    let (y, z) = (addr_plus(ab.0, i), addr_plus(ab.1, i));
    assert(byte_range(ab.1, n).contains(z));
    assert(addr_plus(ab.0, z.offset - ab.1.offset) == y);
    assert(ISet::new(|x: Addr| near.contains(x.device)).contains(y));
}

/// The bytes that both cells have at the place `at` of their blocks are the same after the copy.
proof fn lemma_bytes_moved(
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
    (at, width): (int, nat),
)
    requires
        same_there(near, ab.0, (m0, m)) && 0 <= at && at + width <= n,
        read_bytes(m, addr_plus(ab.0, at), width) is Some,
    ensures
        read_bytes(apply(m, block_copy(ab, m0, n)), addr_plus(ab.1, at), width) == read_bytes(
            m,
            addr_plus(ab.0, at),
            width,
        ),
{
    let m1 = apply(m, block_copy(ab, m0, n));
    let (from, to) = (addr_plus(ab.0, at), addr_plus(ab.1, at));
    assert forall|i: int| #![trigger addr_plus(to, i)] 0 <= i < width implies m1.bytes.contains_key(
        addr_plus(to, i),
    ) && m1.bytes[addr_plus(to, i)] == m.bytes[addr_plus(from, i)] by {
        assert(m.bytes.contains_key(addr_plus(from, i)));
        assert(addr_plus(from, i) == addr_plus(ab.0, at + i) && addr_plus(to, i) == addr_plus(
            ab.1,
            at + i,
        ));
        lemma_byte_moved(ab, n, near, (m0, m), at + i);
    }
    assert(Seq::new(width, |i: int| m1.bytes[addr_plus(to, i)]) =~= Seq::new(
        width,
        |i: int| m.bytes[addr_plus(from, i)],
    ));
}

/// What the contract says of output `o`.
proof fn lemma_output(k: KernelContract, args: Args, ab: (Addr, Addr), n: nat, o: int)
    requires
        moves_block(k, args, ab, n) && 0 <= o < k.outputs.len(),
    ensures
        k.outputs[o].source is Input && 0 <= copy_source(k, o) < k.inputs.len() && same_places(
            k.inputs[copy_source(k, o)],
            k.outputs[o],
            args,
            ab,
            n,
        ),
        k.outputs[o].view.rank == 3,
{
    reveal(moves_block);
    reveal(same_places);
}

/// **Each element is afterwards in the block as the port had it**, if the port had it at all.
proof fn lemma_element(
    cx: CodecEnv,
    (q, x): (Port, Output),
    args: Args,
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
    pt: Point,
)
    requires
        same_places(q, x, args, ab, n) && same_there(near, ab.0, (m0, m)),
        in_box(args, pt, 3, x.view.bounds) && view_scalar(cx, m, args, q.view, pt) is Some,
    ensures
        view_scalar(cx, apply(m, block_copy(ab, m0, n)), args, x.view, pt) == view_scalar(
            cx,
            m,
            args,
            q.view,
            pt,
        ),
{
    let m1 = apply(m, block_copy(ab, m0, n));
    let (c, e) = (q.view.cells[0], x.view.cells[0]);
    assert(plain_read(q.view) && plain_read(x.view) && q.view.codec == x.view.codec && c.dtype
        == e.dtype && exists|at: int| #[trigger] stands_at((c, e), args, pt, ab, n, at)) by {
        reveal(same_places);
    }
    let at = choose|at: int| #[trigger] stands_at((c, e), args, pt, ab, n, at);
    assert(cell_addr(m, args, pt, c) == Some(addr_plus(ab.0, at)));
    assert(cell_addr(m1, args, pt, e) == Some(addr_plus(ab.1, at)));
    assert(cell_value(m, args, pt, c) is Some);
    let b = cell_value(m, args, pt, c)->0;
    lemma_bytes_moved(ab, n, near, (m0, m), (at, c.dtype.width));
    lemma_one_cell(cx, m, args, q.view, pt, b);
    lemma_one_cell(cx, m1, args, x.view, pt, b);
}

/// A port's element, if it has one there, is the one at the point of its three numbers.
proof fn lemma_at_its_point(cx: CodecEnv, q: Port, m: Mem, args: Args, pt: Point)
    requires
        q.view.rank == 3 && q.zero.len() == 0 && pt.len() == 3,
        elem_at(cx, m, args, q, pt[0], pt[1], pt[2]) is Some,
    ensures
        elem_at(cx, m, args, q, pt[0], pt[1], pt[2]) == view_scalar(cx, m, args, q.view, pt),
{
    lemma_elem_point(m, args, q.view, pt[0], pt[1], pt[2]);
    let p = elem_point(m, args, q.view, pt[0], pt[1], pt[2])->0;
    assert(p =~= pt);
}

/// **A value whose member the port has is in the block afterwards.**
proof fn lemma_value(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
    o: int,
    pt: Point,
)
    requires
        moves_block(k, args, ab, n) && same_there(near, ab.0, (m0, m)),
        0 <= o < k.outputs.len() && in_box(
            args,
            pt,
            k.outputs[o].view.rank,
            k.outputs[o].view.bounds,
        ),
        member_tensor(cx, m, args, k.inputs[copy_source(k, o)], pt[0], pt[1]) is Some,
    ensures
        ({
            let q = k.inputs[copy_source(k, o)];
            let t = member_tensor(cx, m, args, q, pt[0], pt[1])->0;
            &&& 0 <= pt[1] < member_count(m, args, q, pt[0]) && 0 <= pt[2] < t.len()
            &&& view_scalar(cx, apply(m, block_copy(ab, m0, n)), args, k.outputs[o].view, pt)
                == Some(Scalar::Finite(t[pt[2]]))
        }),
{
    lemma_output(k, args, ab, n, o);
    let (q, x) = (k.inputs[copy_source(k, o)], k.outputs[o]);
    assert(in_member(q, args, m, pt) && q.view.rank == 3 && q.zero.len() == 0) by {
        reveal(same_places);
    }
    assert(elem_at(cx, m, args, q, pt[0], pt[1], pt[2]) matches Some(Scalar::Finite(_)));
    lemma_at_its_point(cx, q, m, args, pt);
    lemma_element(cx, (q, x), args, ab, n, near, (m0, m), pt);
}

/// The unit that the copy is, from memory `m`.
spec fn copy_unit(args: Args, ab: (Addr, Addr), (m0, m): (Mem, Mem), n: nat) -> UnitEvent {
    unit_from(1, block_copy(ab, m0, n), args, IMap::empty(), m)
}

/// It has one event, from `m` to what the copy makes of it.
proof fn lemma_copy_unit(args: Args, ab: (Addr, Addr), (m0, m): (Mem, Mem), n: nat)
    ensures
        ({
            let ue = copy_unit(args, ab, (m0, m), n);
            let x = block_copy(ab, m0, n);
            &&& ue.events.len() == 1 && ue.args == args && ue.events[0] == done_from(x, m)
            &&& entry(ue) == m && exit(ue) == apply(m, x)
        }),
{
}

/// Each item's copies are exact.
proof fn lemma_exact(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
    i: int,
)
    requires
        moves_block(k, args, ab, n) && same_there(near, ab.0, (m0, m)),
    ensures
        copies_exact(cx, k, copy_unit(args, ab, (m0, m), n), i),
{
    let ue = copy_unit(args, ab, (m0, m), n);
    lemma_copy_unit(args, ab, (m0, m), n);
    assert forall|o: int, pt: Point|
        #![trigger point_ok(exit(ue), ue.args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ue),
            ue.args,
            k.outputs[o].view,
            pt,
        ) && pt.len() >= 3 && pt[0] == i && 0 <= pt[1] < member_count(
            entry(ue),
            ue.args,
            k.inputs[copy_source(k, o)],
            i,
        ) && member_tensor(
            cx,
            entry(ue),
            ue.args,
            k.inputs[copy_source(k, o)],
            i,
            pt[1],
        ) is Some implies ({
        let t = member_tensor(
            cx,
            entry(ue),
            ue.args,
            k.inputs[copy_source(k, o)],
            i,
            pt[1],
        ).unwrap();
        &&& 0 <= pt[2] < t.len()
        &&& view_scalar(cx, exit(ue), ue.args, k.outputs[o].view, pt) == Some(
            Scalar::Finite(t[pt[2]]),
        )
    }) by {
        lemma_value(cx, k, args, ab, n, near, (m0, m), o, pt);
    }
}

/// An item whose inputs are numbers is right.
proof fn lemma_item(
    sem: Sem,
    k: KernelContract,
    args: Args,
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
    i: int,
)
    requires
        moves_block(k, args, ab, n) && same_there(near, ab.0, (m0, m)),
        k.body.len() == 0 && item_inputs(sem.codecs, m, args, k, i) is Some,
    ensures
        item_ok(sem, k, copy_unit(args, ab, (m0, m), n), i),
{
    let (ue, cx) = (copy_unit(args, ab, (m0, m), n), sem.codecs);
    lemma_copy_unit(args, ab, (m0, m), n);
    let ins = item_inputs(cx, m, args, k, i)->0;
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ue),
        args,
        #[trigger] k.outputs[o],
        i,
        operand_vals(k, ue, ins, i, k.outputs[o].source),
    ) by {
        lemma_output(k, args, ab, n, o);
        let q = k.inputs[copy_source(k, o)];
        assert(port_tensors(cx, m, args, q, i) is Some);
        assert forall|pt: Point| #[trigger]
            point_ok(exit(ue), args, k.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i implies (
        {
            let vals = ins[copy_source(k, o)];
            &&& 0 <= pt[1] < vals.len() && 0 <= pt[2] < vals[pt[1]].len()
            &&& view_scalar(cx, exit(ue), args, k.outputs[o].view, pt) == Some(
                Scalar::Finite(vals[pt[1]][pt[2]]),
            )
        }) by {
            assert(in_member(q, args, m, pt)) by {
                reveal(same_places);
            }
            assert(member_tensor(cx, m, args, q, i, pt[1]) is Some);
            lemma_value(cx, k, args, ab, n, near, (m0, m), o, pt);
        }
    }
}

/// The copy's event keeps to its contract.
proof fn lemma_event_kept(
    k: KernelContract,
    args: Args,
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
)
    requires
        moves_block(k, args, ab, n) && same_there(near, ab.0, (m0, m)),
    ensures
        k.events.len() == 1 && k.body.len() == 0,
        event_ok(k.events[0], args, done_from(block_copy(ab, m0, n), m)),
        inside(k.events[0], args, done_from(block_copy(ab, m0, n), m)),
{
    let x = block_copy(ab, m0, n);
    reveal(moves_block);
    assert(x.stores.subset_of(views_write_bytes(m, args, k.events[0].writes)));
    assert(same_outside(m, apply(m, x), x.stores));
    reveal(inside);
}

/// **The copy is right from every memory with the bytes on `near` from which it was written down.**
pub proof fn lemma_block_good(
    sem: Sem,
    k: KernelContract,
    args: Args,
    ab: (Addr, Addr),
    n: nat,
    near: ISet<DeviceId>,
    (m0, m): (Mem, Mem),
)
    requires
        moves_block(k, args, ab, n) && same_there(near, ab.0, (m0, m)),
    ensures
        one_is_good(sem, k, args, block_copy(ab, m0, n), IMap::empty(), m),
{
    let ue = copy_unit(args, ab, (m0, m), n);
    let cx = sem.codecs;
    lemma_event_kept(k, args, ab, n, near, (m0, m));
    lemma_copy_unit(args, ab, (m0, m), n);
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ue.args,
        ue.events[j],
    ) by {
        assert(j == 0);
    }
    // Two statements, each found by its own words: one of both would not be found where only the
    // copies are asked for.
    assert forall|i: int| 0 <= i < item_count(m, args, k) implies copies_exact(cx, k, ue, i) by {
        lemma_exact(cx, k, args, ab, n, near, (m0, m), i);
    }
    assert forall|i: int|
        0 <= i < item_count(m, args, k) && !item_faulted(cx, k, ue, i) implies #[trigger] item_ok(
        sem,
        k,
        ue,
        i,
    ) by {
        lemma_item(sem, k, args, ab, n, near, (m0, m), i);
    }
    assert(meets(k, sem, ue));
    assert forall|j: int| 0 <= j < k.events.len() implies inside(
        k.events[j],
        args,
        #[trigger] ue.events[j],
    ) by {
        assert(j == 0);
    }
    reveal(one_is_good);
}

} // verus!

//! **Item isolation under a kernel that computes from its item's own inputs** (`own_gives`).
//!
//! The two trusted halves of item isolation (`kernel_items_isolated`, `kernel_results_allowed`)
//! speak of `pinned_gives`, which nothing defines. Here it is read as one concrete `Gives`: the
//! values of an item and of the items that it goes on from each meet their operator's relation on
//! that item's own inputs, read from the call's memory (`own_gives`). Under that reading:
//!
//! | | Lemma | What it says |
//! |---|---|---|
//! | I1 | `lemma_same_inputs` | a memory that is the same for item `i` (`same_for_item`) has the same chain and, for each item of it, the same inputs; for every set of placing ports |
//! | I2 | `lemma_own_gives_stays` | so `own_gives` keeps the items of a call apart (`stays`) |
//! | I2 | `lemma_isolated_by_own_inputs` | under that reading of `pinned_gives` both trusted halves hold |
//!
//! What it is worth: the two premises can hold together, under a reading of `pinned_gives` that
//! refuses something. It is a reduction to that reading, no word on the bytes of a GPU program,
//! and nothing on kernels that round beyond their relation.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "specifications and proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    first_item_of_chain, gives_some, in_item_chain, kernel_items_isolated, kernel_results_allowed,
    pinned_gives, same_for_item, stays, CallItem, Gives, LaunchDigests,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    all_ports, item_continues_previous, item_index_words, item_index_words_all, needs, own_cells,
    own_index_words, port_cells,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    at_ije, carry_eval, elem_at, elem_point, first_below, first_point, item_count, item_inputs,
    member_count, member_tensor, port_scalar, port_tensors, KernelContract, Operand, Port,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    affine_reads, agree_on, byte_range, cell_addr, cell_bytes, cell_value, cells_bytes,
    cells_reads, guards_reads, in_box, pin_count, pin_eval, pin_hits, pin_point, pin_reads,
    pinned_at, point_ok, view_scalar, Addr, Affine, Args, Mem, Pin, PinRef, Point, View,
};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::mention;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::frame_proof::{
    lemma_affine_agree, lemma_cells_at_agree, lemma_guards_agree, lemma_read_agree,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, OperatorSemantics, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    contract_items_isolated, gave_at, item_vals, kernel_may_compute, launch_digests_of, placing_of,
    run_can_call,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    body_ins, entry, item_ok, operand_vals, ContractId, UnitEvent,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unit_engine_built;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{item_chain_whole, item_whole, operand_there};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The reading
/// The tensors of operand `o` of item `j`, from the item's own inputs `ins` and the values `vals`:
/// as `kernel_contract::operand_vals` reads them from a call, with the values in place of the
/// call's body values.
#[verifier::opaque]
pub open spec fn own_operand(
    c: KernelContract,
    args: Args,
    m: Mem,
    ins: Seq<Seq<Tensor>>,
    vals: IMap<(int, int), Tensor>,
    j: int,
    o: Operand,
) -> Seq<Tensor> {
    match o {
        Operand::Input(p) => ins[p as int],
        Operand::Body(b) => seq![vals[(j, b as int)]],
        Operand::Carry { init, body, cont } => if carry_eval(
            m,
            args,
            c,
            init,
            cont,
            j,
        ) matches Some(v) && v >= 0 {
            seq![vals[(j - 1, body as int)]]
        } else {
            ins[init as int]
        },
    }
}

/// Body node `b` of item `j` has a value in `vals`, and it meets its operator's relation on the
/// item's own inputs: the exact result, or one that the relation accepts. Nothing where the item
/// has an input that is no finite number (`item_inputs` is `None`).
#[verifier::opaque]
pub open spec fn own_value(
    cx: CodecEnv,
    p: OperatorSemantics,
    c: KernelContract,
    args: Args,
    m: Mem,
    vals: IMap<(int, int), Tensor>,
    jb: (int, int),
) -> bool {
    let (j, b) = jb;
    &&& vals.contains_key((j, b))
    &&& item_inputs(cx, m, args, c, j) matches Some(ins) && {
        let os = c.body[b].args.map_values(|o: Operand| own_operand(c, args, m, ins, vals, j, o));
        (p.exact)(c.body[b].op, os) == Some(vals[(j, b)]) || (p.rel)(c.body[b].op, os, vals[(j, b)])
    }
}

/// **A kernel that computes from its item's own inputs**: what it may give for item `i` are values
/// of the item and of each item that it goes on from, each meeting its operator's relation on that
/// item's own inputs read from `m`, and no other keys.
#[verifier::opaque]
pub open spec fn own_gives(cx: CodecEnv, p: OperatorSemantics) -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        {
            &&& 0 <= i < item_count(m, args, c)
            &&& forall|k: (int, int)| #[trigger]
                vals.contains_key(k) ==> in_item_chain(c, args, m, i, k.0) && 0 <= k.1
                    < c.body.len()
            &&& forall|j: int, b: int|
                in_item_chain(c, args, m, i, j) && 0 <= b < c.body.len() ==> #[trigger] own_value(
                    cx,
                    p,
                    c,
                    args,
                    m,
                    vals,
                    (j, b),
                )
        }
}

// ---------------------------------------------------------------- I1
/// **Every carry operand names a port of the contract.** A carry that names none would read its
/// pin from outside the contract's ports, and so from outside what an item needs.
#[verifier::opaque]
pub open spec fn carries_named(c: KernelContract) -> bool {
    forall|b: int, a: int|
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
            ==> match #[trigger] c.body[b].args[a] {
            Operand::Carry { init, .. } => init < c.inputs.len(),
            _ => true,
        }
}

/// The values below `n` where a pin's guards hold lie below `n`.
proof fn lemma_hits_below(m: Mem, args: Args, p: Pin, i: int, n: nat)
    ensures
        forall|k: int|
            0 <= k < pin_hits(m, args, p, i, n).len() ==> 0 <= #[trigger] pin_hits(
                m,
                args,
                p,
                i,
                n,
            )[k] < n,
    decreases n,
{
    if n > 0 {
        lemma_hits_below(m, args, p, i, (n - 1) as nat);
        let (h, g) = (pin_hits(m, args, p, i, n), pin_hits(m, args, p, i, (n - 1) as nat));
        assert forall|k: int| 0 <= k < h.len() implies 0 <= #[trigger] h[k] < n by {
            if h != g {
                assert(h == g.push(n - 1));
                if k < g.len() {
                    assert(h[k] == g[k]);
                }
            }
        }
    }
}

/// Two memories that agree on a set agree on every part of it.
proof fn lemma_agree_within(m: Mem, m2: Mem, s: ISet<Addr>, t: ISet<Addr>)
    requires
        agree_on(m, m2, t),
        forall|x: Addr| #[trigger] s.contains(x) ==> t.contains(x),
    ensures
        agree_on(m, m2, s),
{
    assert forall|x: Addr| #[trigger] s.contains(x) implies (m.bytes.contains_key(x)
        <==> m2.bytes.contains_key(x)) && (m.bytes.contains_key(x) ==> m.bytes[x]
        == m2.bytes[x]) by {
        assert(t.contains(x));
    }
}

/// Two memories that agree on the guards of a pin at every value below `n` find the same values.
proof fn lemma_hits_same(m: Mem, m2: Mem, args: Args, p: Pin, i: int, n: nat)
    requires
        forall|q: int|
            0 <= q < n ==> agree_on(
                m,
                m2,
                #[trigger] guards_reads(args, pin_point(i, 0, q), p.guards),
            ),
    ensures
        pin_hits(m, args, p, i, n) == pin_hits(m2, args, p, i, n),
    decreases n,
{
    if n > 0 {
        lemma_hits_same(m, m2, args, p, i, (n - 1) as nat);
        lemma_guards_agree(m, m2, args, pin_point(i, 0, n - 1), p.guards);
    }
}

/// A term read at a value of the pin in range is one that the pin reads.
proof fn lemma_in_pin_reads(args: Args, pin: PinRef, p: Pin, i: int, a: Affine, q: int, y: Addr)
    requires
        pin.get() == Some(p),
        0 <= q < pin_count(args, p),
        affine_reads(args, pin_point(i, 0, q), a).contains(y),
    ensures
        pin_reads(args, pin, i, a).contains(y),
{
    assert(mention(guards_reads(args, pin_point(i, 0, q), p.guards).contains(y)));
}

/// **A count or a term read through a pin is the same in two memories that agree on what it
/// reads** (`pin_reads`).
proof fn lemma_pin_same(m: Mem, m2: Mem, args: Args, pin: PinRef, i: int, a: Affine)
    requires
        agree_on(m, m2, pin_reads(args, pin, i, a)),
    ensures
        pin_eval(m, args, pin, seq![i], a) == pin_eval(m2, args, pin, seq![i], a),
{
    let r = pin_reads(args, pin, i, a);
    match pin.get() {
        None => {
            lemma_affine_agree(m, m2, args, seq![i], a);
        },
        Some(p) => {
            let n = pin_count(args, p);
            assert forall|q: int| 0 <= q < n implies agree_on(
                m,
                m2,
                #[trigger] guards_reads(args, pin_point(i, 0, q), p.guards),
            ) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pin_point(i, 0, q), p.guards).contains(x) implies r.contains(
                    x,
                ) by {
                    assert(guards_reads(args, pin_point(i, 0, q), p.guards).contains(x)
                        || affine_reads(args, pin_point(i, 0, q), a).contains(x));
                }
                lemma_agree_within(m, m2, guards_reads(args, pin_point(i, 0, q), p.guards), r);
            }
            lemma_hits_same(m, m2, args, p, i, n);
            lemma_hits_below(m, args, p, i, n);
            reveal(pinned_at);
            assert(pinned_at(m, args, p, i) == pinned_at(m2, args, p, i));
            if let Some(x) = pinned_at(m, args, p, i) {
                assert(0 <= x < n);
                assert forall|y: Addr| #[trigger]
                    affine_reads(args, pin_point(i, 0, x), a).contains(y) implies r.contains(y) by {
                    lemma_in_pin_reads(args, pin, p, i, a, x, y);
                }
                lemma_agree_within(m, m2, affine_reads(args, pin_point(i, 0, x), a), r);
                lemma_affine_agree(m, m2, args, pin_point(i, 0, x), a);
                assert(seq![i][0] == i && seq![i].len() == 1);
            }
        },
    }
}

/// What item `j` reads at the points of view `v`: its guards' words, wherever the point lies in
/// the box.
#[verifier::opaque]
pub open spec fn guards_at_item(args: Args, v: View, j: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, v.rank, v.bounds) && pt.len() >= 1 && pt[0] == j && guards_reads(
                    args,
                    pt,
                    v.guards,
                ).contains(x),
    )
}

/// **The first point that starts with `head` is the same** in two memories that agree on the
/// guards of item `head[0]`'s points (and so is the first one below `n`).
proof fn lemma_first_same(m: Mem, m2: Mem, args: Args, v: View, head: Point)
    requires
        head.len() >= 1,
        agree_on(m, m2, guards_at_item(args, v, head[0])),
    ensures
        first_point(m, args, v, head) == first_point(m2, args, v, head),
    decreases v.rank - head.len(), 1nat, 0nat,
{
    reveal(guards_at_item);
    if head.len() >= v.rank {
        if in_box(args, head, v.rank, v.bounds) {
            assert forall|x: Addr| #[trigger]
                guards_reads(args, head, v.guards).contains(x) implies guards_at_item(
                args,
                v,
                head[0],
            ).contains(x) by {}
            lemma_guards_agree(m, m2, args, head, v.guards);
        }
    } else {
        match coral_spec::execution::memory::eval_linear(args, head, v.bounds[head.len() as int]) {
            Some(n) => {
                lemma_below_same(
                    m,
                    m2,
                    args,
                    v,
                    head,
                    if n > 0 {
                        n as nat
                    } else {
                        0
                    },
                );
            },
            None => {},
        }
    }
}

/// The same of the first point below `n`.
proof fn lemma_below_same(m: Mem, m2: Mem, args: Args, v: View, head: Point, n: nat)
    requires
        head.len() >= 1,
        agree_on(m, m2, guards_at_item(args, v, head[0])),
    ensures
        first_below(m, args, v, head, n) == first_below(m2, args, v, head, n),
    decreases v.rank - head.len(), 0nat, n,
{
    if n > 0 && head.len() < v.rank {
        lemma_below_same(m, m2, args, v, head, (n - 1) as nat);
        assert(head.push(n - 1)[0] == head[0]);
        lemma_first_same(m, m2, args, v, head.push(n - 1));
    }
}

/// **The element of port `p` at a point is the same** in two memories that agree on its zero
/// guards, on its cell offsets and on the bytes of its cells there.
proof fn lemma_scalar_same(cx: CodecEnv, m: Mem, m2: Mem, args: Args, p: Port, pt: Point)
    requires
        agree_on(m, m2, guards_reads(args, pt, p.zero)),
        agree_on(m, m2, cells_reads(args, pt, p.view.cells)),
        agree_on(m, m2, cells_bytes(m, args, pt, p.view.cells)),
    ensures
        port_scalar(cx, m, args, p, pt) == port_scalar(cx, m2, args, p, pt),
{
    lemma_guards_agree(m, m2, args, pt, p.zero);
    lemma_cells_at_agree(m, m2, args, pt, p.view.cells);
    let v = p.view;
    assert forall|k: int| 0 <= k < v.cells.len() implies #[trigger] cell_value(
        m,
        args,
        pt,
        v.cells[k],
    ) == cell_value(m2, args, pt, v.cells[k]) by {
        if let Some(a) = cell_addr(m, args, pt, v.cells[k]) {
            let w = v.cells[k].dtype.width;
            assert forall|x: Addr| #[trigger] byte_range(a, w).contains(x) implies cells_bytes(
                m,
                args,
                pt,
                v.cells,
            ).contains(x) by {
                assert(cell_bytes(m, args, pt, v.cells[k]).contains(x));
            }
            lemma_agree_within(m, m2, byte_range(a, w), cells_bytes(m, args, pt, v.cells));
            lemma_read_agree(m, m2, a, w);
        }
    }
    let all0 = forall|k: int|
        0 <= k < v.cells.len() ==> (#[trigger] cell_value(m, args, pt, v.cells[k])) is Some;
    let all1 = forall|k: int|
        0 <= k < v.cells.len() ==> (#[trigger] cell_value(m2, args, pt, v.cells[k])) is Some;
    assert(all0 == all1) by {
        if all0 {
            assert forall|k: int| 0 <= k < v.cells.len() implies (#[trigger] cell_value(
                m2,
                args,
                pt,
                v.cells[k],
            )) is Some by {
                assert(cell_value(m, args, pt, v.cells[k]) is Some);
            }
        }
        if all1 {
            assert forall|k: int| 0 <= k < v.cells.len() implies (#[trigger] cell_value(
                m,
                args,
                pt,
                v.cells[k],
            )) is Some by {
                assert(cell_value(m2, args, pt, v.cells[k]) is Some);
            }
        }
    }
    assert(Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap())
        =~= Seq::new(v.cells.len(), |k: int| cell_value(m2, args, pt, v.cells[k]).unwrap()));
    assert(view_scalar(cx, m, args, v, pt) == view_scalar(cx, m2, args, v, pt));
}

/// **Two memories agree on what item `j` reads at port `p`**: its member count, the guards, zero
/// guards and cell offsets at each point of the item in the box, and the bytes of its cells at
/// each point of it.
#[verifier::opaque]
pub open spec fn port_agrees(m: Mem, m2: Mem, args: Args, p: Port, j: int) -> bool {
    &&& agree_on(m, m2, pin_reads(args, p.pin, j, p.members))
    &&& agree_on(m, m2, guards_at_item(args, p.view, j))
    &&& forall|pt: Point|
        in_box(args, pt, p.view.rank, p.view.bounds) && pt.len() >= 1 && pt[0] == j ==> agree_on(
            m,
            m2,
            #[trigger] guards_reads(args, pt, p.zero),
        ) && agree_on(m, m2, cells_reads(args, pt, p.view.cells))
    &&& forall|pt: Point|
        point_ok(m, args, p.view, pt) && pt.len() >= 1 && pt[0] == j ==> agree_on(
            m,
            m2,
            #[trigger] cells_bytes(m, args, pt, p.view.cells),
        )
}

/// **Element `(j, jj, e)` of port `p` is the same** in two memories that agree on what item `j`
/// reads there.
proof fn lemma_elem_same(
    cx: CodecEnv,
    m: Mem,
    m2: Mem,
    args: Args,
    p: Port,
    (j, jj, e): (int, int, int),
)
    requires
        port_agrees(m, m2, args, p, j),
    ensures
        elem_at(cx, m, args, p, j, jj, e) == elem_at(cx, m2, args, p, j, jj, e),
{
    reveal(port_agrees);
    reveal(elem_point);
    assert(seq![j, jj, e][0] == j);
    lemma_first_same(m, m2, args, p.view, seq![j, jj, e]);
    lemma_elem_point(m, args, p.view, j, jj, e);
    if let Some(pt) = elem_point(m, args, p.view, j, jj, e) {
        assert(at_ije(m, args, p.view, j, jj, e, pt));
        assert(in_box(args, pt, p.view.rank, p.view.bounds));
        assert(agree_on(m, m2, guards_reads(args, pt, p.zero)));
        assert(agree_on(m, m2, cells_bytes(m, args, pt, p.view.cells)));
        lemma_scalar_same(cx, m, m2, args, p, pt);
    }
}

/// **Member `jj` of item `j` at port `p` is the same** in two memories that agree on what item `j`
/// reads there.
proof fn lemma_member_same(cx: CodecEnv, m: Mem, m2: Mem, args: Args, p: Port, j: int, jj: int)
    requires
        port_agrees(m, m2, args, p, j),
    ensures
        member_tensor(cx, m, args, p, j, jj) == member_tensor(cx, m2, args, p, j, jj),
{
    let len = coral_spec::execution::kernel_contract::member_len(args, p.view, j, jj);
    assert forall|e: int| 0 <= e < len implies #[trigger] elem_at(cx, m, args, p, j, jj, e)
        == elem_at(cx, m2, args, p, j, jj, e) by {
        lemma_elem_same(cx, m, m2, args, p, (j, jj, e));
    }
    let ok0 = forall|e: int|
        0 <= e < len ==> (#[trigger] elem_at(cx, m, args, p, j, jj, e)) matches Some(
            coral_spec::model::eval::Scalar::Finite(_),
        );
    let ok1 = forall|e: int|
        0 <= e < len ==> (#[trigger] elem_at(cx, m2, args, p, j, jj, e)) matches Some(
            coral_spec::model::eval::Scalar::Finite(_),
        );
    assert(ok0 == ok1) by {
        if ok0 {
            assert forall|e: int| 0 <= e < len implies (#[trigger] elem_at(
                cx,
                m2,
                args,
                p,
                j,
                jj,
                e,
            )) matches Some(coral_spec::model::eval::Scalar::Finite(_)) by {
                assert(elem_at(cx, m, args, p, j, jj, e) == elem_at(cx, m2, args, p, j, jj, e));
            }
        }
        if ok1 {
            assert forall|e: int| 0 <= e < len implies (#[trigger] elem_at(
                cx,
                m,
                args,
                p,
                j,
                jj,
                e,
            )) matches Some(coral_spec::model::eval::Scalar::Finite(_)) by {
                assert(elem_at(cx, m, args, p, j, jj, e) == elem_at(cx, m2, args, p, j, jj, e));
            }
        }
    }
    if len >= 0 {
        assert(Seq::new(
            len as nat,
            |e: int|
                coral_spec::execution::kernel_contract::finite_val(
                    elem_at(cx, m, args, p, j, jj, e),
                ),
        ) =~= Seq::new(
            len as nat,
            |e: int|
                coral_spec::execution::kernel_contract::finite_val(
                    elem_at(cx, m2, args, p, j, jj, e),
                ),
        ));
    }
}

/// **The members of item `j` at port `p` are the same** in two memories that agree on what the
/// item reads there.
proof fn lemma_port_same(cx: CodecEnv, m: Mem, m2: Mem, args: Args, p: Port, j: int)
    requires
        port_agrees(m, m2, args, p, j),
    ensures
        port_tensors(cx, m, args, p, j) == port_tensors(cx, m2, args, p, j),
{
    assert(agree_on(m, m2, pin_reads(args, p.pin, j, p.members))) by {
        reveal(port_agrees);
    }
    lemma_pin_same(m, m2, args, p.pin, j, p.members);
    let n = member_count(m, args, p, j);
    assert(n == member_count(m2, args, p, j));
    assert forall|jj: int| 0 <= jj < n implies #[trigger] member_tensor(cx, m, args, p, j, jj)
        == member_tensor(cx, m2, args, p, j, jj) by {
        lemma_member_same(cx, m, m2, args, p, j, jj);
    }
    let ok0 = forall|jj: int|
        0 <= jj < n ==> (#[trigger] member_tensor(cx, m, args, p, j, jj)) is Some;
    let ok1 = forall|jj: int|
        0 <= jj < n ==> (#[trigger] member_tensor(cx, m2, args, p, j, jj)) is Some;
    assert(ok0 == ok1) by {
        if ok0 {
            assert forall|jj: int| 0 <= jj < n implies (#[trigger] member_tensor(
                cx,
                m2,
                args,
                p,
                j,
                jj,
            )) is Some by {
                assert(member_tensor(cx, m, args, p, j, jj) is Some);
            }
        }
        if ok1 {
            assert forall|jj: int| 0 <= jj < n implies (#[trigger] member_tensor(
                cx,
                m,
                args,
                p,
                j,
                jj,
            )) is Some by {
                assert(member_tensor(cx, m2, args, p, j, jj) is Some);
            }
        }
    }
    if n >= 0 {
        assert(Seq::new(n as nat, |jj: int| member_tensor(cx, m, args, p, j, jj).unwrap())
            =~= Seq::new(n as nat, |jj: int| member_tensor(cx, m2, args, p, j, jj).unwrap()));
    }
}

/// What item `j` reads: its index words and the bytes of its cells.
#[verifier::opaque]
pub open spec fn item_reads_all(c: KernelContract, args: Args, m: Mem, j: int) -> ISet<Addr> {
    item_index_words_all(c, args, j).union(port_cells(c, args, m, all_ports(c), j))
}

/// **The members of item `j` at port `q` are the same** in two memories that agree on what the
/// item reads.
proof fn lemma_port_of_item(
    cx: CodecEnv,
    c: KernelContract,
    args: Args,
    m: Mem,
    m2: Mem,
    j: int,
    q: int,
)
    requires
        agree_on(m, m2, item_reads_all(c, args, m, j)),
        0 <= q < c.inputs.len(),
    ensures
        port_tensors(cx, m, args, c.inputs[q], j) == port_tensors(cx, m2, args, c.inputs[q], j),
{
    reveal(item_index_words_all);
    reveal(item_index_words);
    reveal(port_cells);
    reveal(item_reads_all);
    reveal(guards_at_item);
    let s = item_reads_all(c, args, m, j);
    let p = c.inputs[q];
    assert forall|x: Addr| #[trigger]
        pin_reads(args, p.pin, j, p.members).contains(x) implies s.contains(x) by {
        assert(pin_reads(args, c.inputs[q].pin, j, c.inputs[q].members).contains(x));
        assert(item_index_words_all(c, args, j).contains(x));
    }
    lemma_agree_within(m, m2, pin_reads(args, p.pin, j, p.members), s);
    assert forall|x: Addr| #[trigger]
        guards_at_item(args, p.view, j).contains(x) implies s.contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, p.view.rank, p.view.bounds) && pt.len() >= 1 && pt[0] == j
                && guards_reads(args, pt, p.view.guards).contains(x);
        assert(in_box(args, pt, c.inputs[q].view.rank, c.inputs[q].view.bounds));
        assert(item_index_words(args, c.inputs[q].view, j).contains(x));
        assert(item_index_words_all(c, args, j).contains(x));
    }
    lemma_agree_within(m, m2, guards_at_item(args, p.view, j), s);
    assert forall|pt: Point|
        in_box(args, pt, p.view.rank, p.view.bounds) && pt.len() >= 1 && pt[0]
            == j implies agree_on(m, m2, #[trigger] guards_reads(args, pt, p.zero)) && agree_on(
        m,
        m2,
        cells_reads(args, pt, p.view.cells),
    ) by {
        assert(in_box(args, pt, c.inputs[q].view.rank, c.inputs[q].view.bounds));
        assert forall|x: Addr| #[trigger]
            guards_reads(args, pt, p.zero).contains(x) implies s.contains(x) by {
            assert(guards_reads(args, pt, c.inputs[q].zero).contains(x));
            assert(item_index_words_all(c, args, j).contains(x));
        }
        lemma_agree_within(m, m2, guards_reads(args, pt, p.zero), s);
        assert forall|x: Addr| #[trigger]
            cells_reads(args, pt, p.view.cells).contains(x) implies s.contains(x) by {
            assert(item_index_words(args, c.inputs[q].view, j).contains(x));
            assert(item_index_words_all(c, args, j).contains(x));
        }
        lemma_agree_within(m, m2, cells_reads(args, pt, p.view.cells), s);
    }
    assert forall|pt: Point|
        point_ok(m, args, p.view, pt) && pt.len() >= 1 && pt[0] == j implies agree_on(
        m,
        m2,
        #[trigger] cells_bytes(m, args, pt, p.view.cells),
    ) by {
        assert forall|x: Addr| #[trigger]
            cells_bytes(m, args, pt, p.view.cells).contains(x) implies s.contains(x) by {
            assert(all_ports(c).contains(q));
            assert(point_ok(m, args, c.inputs[q].view, pt));
            assert(cells_bytes(m, args, pt, c.inputs[q].view.cells).contains(x));
            assert(port_cells(c, args, m, all_ports(c), j).contains(x));
        }
        lemma_agree_within(m, m2, cells_bytes(m, args, pt, p.view.cells), s);
    }
    assert(port_agrees(m, m2, args, p, j)) by {
        reveal(port_agrees);
    }
    lemma_port_same(cx, m, m2, args, p, j);
}

/// **The inputs of item `j` are the same** in two memories that agree on what the item reads.
proof fn lemma_item_inputs_same(
    cx: CodecEnv,
    c: KernelContract,
    args: Args,
    m: Mem,
    m2: Mem,
    j: int,
)
    requires
        agree_on(m, m2, item_reads_all(c, args, m, j)),
    ensures
        item_inputs(cx, m, args, c, j) == item_inputs(cx, m2, args, c, j),
{
    assert forall|q: int| 0 <= q < c.inputs.len() implies #[trigger] port_tensors(
        cx,
        m,
        args,
        c.inputs[q],
        j,
    ) == port_tensors(cx, m2, args, c.inputs[q], j) by {
        lemma_port_of_item(cx, c, args, m, m2, j, q);
    }
    let n = c.inputs.len();
    let ok0 = forall|q: int|
        0 <= q < n ==> (#[trigger] port_tensors(cx, m, args, c.inputs[q], j)) is Some;
    let ok1 = forall|q: int|
        0 <= q < n ==> (#[trigger] port_tensors(cx, m2, args, c.inputs[q], j)) is Some;
    assert(ok0 == ok1) by {
        if ok0 {
            assert forall|q: int| 0 <= q < n implies (#[trigger] port_tensors(
                cx,
                m2,
                args,
                c.inputs[q],
                j,
            )) is Some by {
                assert(port_tensors(cx, m, args, c.inputs[q], j) is Some);
            }
        }
        if ok1 {
            assert forall|q: int| 0 <= q < n implies (#[trigger] port_tensors(
                cx,
                m,
                args,
                c.inputs[q],
                j,
            )) is Some by {
                assert(port_tensors(cx, m2, args, c.inputs[q], j) is Some);
            }
        }
    }
    assert(Seq::new(n, |q: int| port_tensors(cx, m, args, c.inputs[q], j).unwrap()) =~= Seq::new(
        n,
        |q: int| port_tensors(cx, m2, args, c.inputs[q], j).unwrap(),
    ));
}

/// **Whether item `j` goes on from the item before is the same** in two memories that agree on its
/// index words, for a contract whose carries name ports.
proof fn lemma_continues_same(c: KernelContract, args: Args, m: Mem, m2: Mem, j: int)
    requires
        carries_named(c),
        agree_on(m, m2, item_index_words_all(c, args, j)),
    ensures
        item_continues_previous(c, args, m, j) == item_continues_previous(c, args, m2, j),
        forall|b: int, a: int|
            0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
                ==> match #[trigger] c.body[b].args[a] {
                Operand::Carry { init, cont, .. } => carry_eval(m, args, c, init, cont, j)
                    == carry_eval(m2, args, c, init, cont, j),
                _ => true,
            },
{
    reveal(item_continues_previous);
    reveal(item_index_words_all);
    reveal(carry_eval);
    reveal(carries_named);
    assert forall|b: int, a: int| 0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() implies (
    match #[trigger] c.body[b].args[a] {
        Operand::Carry { init, cont, .. } => carry_eval(m, args, c, init, cont, j) == carry_eval(
            m2,
            args,
            c,
            init,
            cont,
            j,
        ),
        _ => true,
    }) by {
        if let Operand::Carry { init, cont, .. } = c.body[b].args[a] {
            assert(init < c.inputs.len());
            assert forall|x: Addr| #[trigger]
                pin_reads(args, c.inputs[init as int].pin, j, cont).contains(
                    x,
                ) implies item_index_words_all(c, args, j).contains(x) by {
                assert(coral_spec::execution::kernel_contract::operand_words(
                    args,
                    c,
                    c.body[b].args[a],
                    j,
                ).contains(x));
            }
            lemma_pin_same(m, m2, args, c.inputs[init as int].pin, j, cont);
        }
    }
}

/// **The chain of item `i` is the same in `m2`**, if each item of it reads the same there.
proof fn lemma_chain_same(c: KernelContract, args: Args, m: Mem, m2: Mem, i: int)
    requires
        carries_named(c),
        forall|j: int|
            in_item_chain(c, args, m, i, j) ==> agree_on(
                m,
                m2,
                #[trigger] item_index_words_all(c, args, j),
            ),
    ensures
        first_item_of_chain(c, args, m2, i) == first_item_of_chain(c, args, m, i),
    decreases i,
{
    assert(in_item_chain(c, args, m, i, i)) by {
        lemma_first_below(c, args, m, i);
    }
    lemma_continues_same(c, args, m, m2, i);
    if i > 0 && item_continues_previous(c, args, m, i) {
        assert forall|j: int| in_item_chain(c, args, m, i - 1, j) implies in_item_chain(
            c,
            args,
            m,
            i,
            j,
        ) by {}
        lemma_chain_same(c, args, m, m2, i - 1);
    }
}

/// The first item of a chain is no later than its last.
proof fn lemma_first_below(c: KernelContract, args: Args, m: Mem, i: int)
    ensures
        first_item_of_chain(c, args, m, i) <= i,
    decreases i,
{
    if i > 0 && item_continues_previous(c, args, m, i) {
        lemma_first_below(c, args, m, i - 1);
    }
}

/// **I1: a memory that is the same for item `i` has the same chain, and each item of it the same
/// inputs.** Every byte that `item_inputs` reads lies in what the item needs (`needs`): the member
/// counts, the points and their guards, the zero guards and the cells. It holds for every set of
/// placing ports `places`. The contract's carries name its ports: a carry that names none reads a
/// pin from outside every port.
pub proof fn lemma_same_inputs(
    cx: CodecEnv,
    c: KernelContract,
    args: Args,
    m: Mem,
    m2: Mem,
    places: ISet<int>,
    i: int,
)
    requires
        same_for_item(cx, c, args, m, m2, places, i),
        carries_named(c),
    ensures
        first_item_of_chain(c, args, m2, i) == first_item_of_chain(c, args, m, i),
        forall|j: int|
            in_item_chain(c, args, m, i, j) ==> #[trigger] item_inputs(cx, m2, args, c, j)
                == item_inputs(cx, m, args, c, j),
        forall|j: int, b: int, a: int|
            #![trigger in_item_chain(c, args, m, i, j), c.body[b].args[a]]
            in_item_chain(c, args, m, i, j) && 0 <= b < c.body.len() && 0 <= a
                < c.body[b].args.len() ==> match c.body[b].args[a] {
                Operand::Carry { init, cont, .. } => carry_eval(m2, args, c, init, cont, j)
                    == carry_eval(m, args, c, init, cont, j),
                _ => true,
            },
{
    reveal(same_for_item);
    reveal(needs);
    reveal(own_cells);
    reveal(own_index_words);
    reveal(item_reads_all);
    let s = needs(c, args, m, places, i);
    assert forall|j: int| in_item_chain(c, args, m, i, j) implies agree_on(
        m,
        m2,
        #[trigger] item_reads_all(c, args, m, j),
    ) by {
        assert forall|x: Addr| #[trigger]
            item_reads_all(c, args, m, j).contains(x) implies s.contains(x) by {
            if item_index_words_all(c, args, j).contains(x) {
                assert(own_index_words(c, args, m, i).contains(x));
            } else {
                assert(port_cells(c, args, m, all_ports(c), j).contains(x));
                assert(own_cells(c, args, m, i).contains(x));
            }
        }
        lemma_agree_within(m, m2, item_reads_all(c, args, m, j), s);
    }
    assert forall|j: int| in_item_chain(c, args, m, i, j) implies agree_on(
        m,
        m2,
        #[trigger] item_index_words_all(c, args, j),
    ) by {
        assert(agree_on(m, m2, item_reads_all(c, args, m, j)));
        assert forall|x: Addr| #[trigger]
            item_index_words_all(c, args, j).contains(x) implies item_reads_all(
            c,
            args,
            m,
            j,
        ).contains(x) by {}
        lemma_agree_within(m, m2, item_index_words_all(c, args, j), item_reads_all(c, args, m, j));
    }
    lemma_chain_same(c, args, m, m2, i);
    assert forall|j: int, b: int, a: int|
        #![trigger in_item_chain(c, args, m, i, j), c.body[b].args[a]]
        in_item_chain(c, args, m, i, j) && 0 <= b < c.body.len() && 0 <= a
            < c.body[b].args.len() implies match c.body[b].args[a] {
        Operand::Carry { init, cont, .. } => carry_eval(m2, args, c, init, cont, j) == carry_eval(
            m,
            args,
            c,
            init,
            cont,
            j,
        ),
        _ => true,
    } by {
        assert(agree_on(m, m2, item_index_words_all(c, args, j)));
        lemma_continues_same(c, args, m, m2, j);
    }
    assert forall|j: int| in_item_chain(c, args, m, i, j) implies #[trigger] item_inputs(
        cx,
        m2,
        args,
        c,
        j,
    ) == item_inputs(cx, m, args, c, j) by {
        assert(agree_on(m, m2, item_reads_all(c, args, m, j)));
        lemma_item_inputs_same(cx, c, args, m, m2, j);
    }
}

// ---------------------------------------------------------------- I2
/// **Body node `b` of item `j` meets its relation in `m2` as in `m`**, where the item has the same
/// inputs and reads its carries alike.
proof fn lemma_own_value_same(
    cx: CodecEnv,
    p: OperatorSemantics,
    c: KernelContract,
    args: Args,
    ms: (Mem, Mem),
    vals: IMap<(int, int), Tensor>,
    jb: (int, int),
)
    requires
        0 <= jb.1 < c.body.len(),
        own_value(cx, p, c, args, ms.0, vals, (jb.0, jb.1)),
        item_inputs(cx, ms.1, args, c, jb.0) == item_inputs(cx, ms.0, args, c, jb.0),
        forall|b: int, a: int|
            0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
                ==> match #[trigger] c.body[b].args[a] {
                Operand::Carry { init, cont, .. } => carry_eval(ms.0, args, c, init, cont, jb.0)
                    == carry_eval(ms.1, args, c, init, cont, jb.0),
                _ => true,
            },
    ensures
        own_value(cx, p, c, args, ms.1, vals, (jb.0, jb.1)),
{
    let (m, m2, j, b) = (ms.0, ms.1, jb.0, jb.1);
    reveal(own_value);
    reveal(own_operand);
    let ins = item_inputs(cx, m, args, c, j)->Some_0;
    let os = c.body[b].args.map_values(|o: Operand| own_operand(c, args, m, ins, vals, j, o));
    let os2 = c.body[b].args.map_values(|o: Operand| own_operand(c, args, m2, ins, vals, j, o));
    assert forall|a: int| 0 <= a < c.body[b].args.len() implies os2[a] == os[a] by {
        let _ = c.body[b].args[a];
    }
    assert(os2 =~= os);
}

/// **I2: a kernel that computes from its item's own inputs keeps the items of a call apart.** The
/// contract's carries name its ports (`carries_named`), as `binding_ok` asks of every unit.
pub proof fn lemma_own_gives_stays(
    cx: CodecEnv,
    p: OperatorSemantics,
    places: ISet<int>,
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        r.c.events.len() > 0,
        coral_spec::execution::run::calls_ran::entry_int_pre_holds(r.c, r.args, r.m),
        carries_named(r.c),
        own_gives(cx, p)(r.c, r.args, r.m, r.i, vals),
    ensures
        stays(cx, own_gives(cx, p), places, r, vals),
{
    reveal(stays);
    let (c, args, m, i) = (r.c, r.args, r.m, r.i);
    assert forall|m2: Mem| #[trigger]
        same_for_item(cx, c, args, m, m2, places, i) && gives_some(
            own_gives(cx, p),
            c,
            args,
            m2,
            i,
        ) implies own_gives(cx, p)(c, args, m2, i, vals) by {
        reveal(own_gives);
        lemma_same_inputs(cx, c, args, m, m2, places, i);
        assert(item_count(m2, args, c) == item_count(m, args, c)) by {
            reveal(same_for_item);
        }
        assert forall|j: int, b: int|
            in_item_chain(c, args, m2, i, j) && 0 <= b < c.body.len() implies #[trigger] own_value(
            cx,
            p,
            c,
            args,
            m2,
            vals,
            (j, b),
        ) by {
            assert(in_item_chain(c, args, m, i, j));
            assert(own_value(cx, p, c, args, m, vals, (j, b)));
            lemma_own_value_same(cx, p, c, args, (m, m2), vals, (j, b));
        }
        assert forall|k: (int, int)| #[trigger] vals.contains_key(k) implies in_item_chain(
            c,
            args,
            m2,
            i,
            k.0,
        ) && 0 <= k.1 < c.body.len() by {
            assert(in_item_chain(c, args, m, i, k.0));
        }
    }
}

/// Operator `op` accepts its exact result alone: what its relation takes is the exact result.
#[verifier::opaque]
pub open spec fn exact_only(p: OperatorSemantics, op: OpId) -> bool {
    forall|os: Seq<Seq<Tensor>>, y: Tensor| #[trigger]
        (p.rel)(op, os, y) ==> (p.exact)(op, os) == Some(y)
}

/// The inputs of the one body node of item `i`, all taken from ports.
#[verifier::opaque]
pub open spec fn port_operands(c: KernelContract, ins: Seq<Seq<Tensor>>) -> Seq<Seq<Tensor>> {
    c.body[0].args.map_values(|o: Operand| ins[o->Input_0 as int])
}

/// The operands of the one body node of an item read ports alone, whatever the values `vals`.
proof fn lemma_operands_from_ports(
    c: KernelContract,
    args: Args,
    m: Mem,
    ins: Seq<Seq<Tensor>>,
    vals: IMap<(int, int), Tensor>,
    i: int,
)
    requires
        c.body.len() == 1,
        forall|a: int| 0 <= a < c.body[0].args.len() ==> (#[trigger] c.body[0].args[a]) is Input,
    ensures
        c.body[0].args.map_values(|o: Operand| own_operand(c, args, m, ins, vals, i, o))
            == port_operands(c, ins),
{
    reveal(own_operand);
    reveal(port_operands);
    assert(c.body[0].args.map_values(|o: Operand| own_operand(c, args, m, ins, vals, i, o))
        =~= port_operands(c, ins));
}

/// The one body node of item `r.i` of an exact operator meets its relation with value `v` exactly
/// when `v` is its exact result `x`.
proof fn lemma_exact_value(cx: CodecEnv, p: OperatorSemantics, r: CallItem, x: Tensor, v: Tensor)
    requires
        r.c.body.len() == 1 && exact_only(p, r.c.body[0].op),
        forall|a: int|
            0 <= a < r.c.body[0].args.len() ==> (#[trigger] r.c.body[0].args[a]) is Input,
        item_inputs(cx, r.m, r.args, r.c, r.i) matches Some(ins) && (p.exact)(
            r.c.body[0].op,
            port_operands(r.c, ins),
        ) == Some(x),
    ensures
        own_value(cx, p, r.c, r.args, r.m, IMap::empty().insert((r.i, 0), v), (r.i, 0)) <==> v == x,
{
    reveal(own_value);
    reveal(exact_only);
    let ins = item_inputs(cx, r.m, r.args, r.c, r.i)->Some_0;
    let vals = IMap::empty().insert((r.i, 0), v);
    lemma_operands_from_ports(r.c, r.args, r.m, ins, vals, r.i);
}

/// **The reading refuses something**: a call of an exact operator, whose one body node reads ports
/// alone and whose live item `r.i` goes on from no item, may give for the item its exact result
/// `x`, and no other value `y`. So `own_gives` does not take everything
/// (`control_gives_everything`).
pub proof fn lemma_own_gives_refuses(
    cx: CodecEnv,
    p: OperatorSemantics,
    r: CallItem,
    x: Tensor,
    y: Tensor,
)
    requires
        r.c.body.len() == 1 && exact_only(p, r.c.body[0].op),
        forall|a: int|
            0 <= a < r.c.body[0].args.len() ==> (#[trigger] r.c.body[0].args[a]) is Input,
        0 <= r.i < item_count(r.m, r.args, r.c),
        !(r.i > 0 && item_continues_previous(r.c, r.args, r.m, r.i)),
        item_inputs(cx, r.m, r.args, r.c, r.i) matches Some(ins) && (p.exact)(
            r.c.body[0].op,
            port_operands(r.c, ins),
        ) == Some(x),
        y != x,
    ensures
        own_gives(cx, p)(r.c, r.args, r.m, r.i, IMap::empty().insert((r.i, 0), x)),
        !own_gives(cx, p)(r.c, r.args, r.m, r.i, IMap::empty().insert((r.i, 0), y)),
{
    lemma_gives_exact(cx, p, r, x);
    lemma_refuses_other(cx, p, r, x, y);
}

/// The item's chain is the item alone.
proof fn lemma_alone_in_chain(r: CallItem)
    requires
        0 <= r.i,
        !(r.i > 0 && item_continues_previous(r.c, r.args, r.m, r.i)),
    ensures
        forall|j: int| #[trigger] in_item_chain(r.c, r.args, r.m, r.i, j) <==> j == r.i,
{
    assert(first_item_of_chain(r.c, r.args, r.m, r.i) == r.i);
}

/// `lemma_own_gives_refuses`, its first half: the exact result is given.
proof fn lemma_gives_exact(cx: CodecEnv, p: OperatorSemantics, r: CallItem, x: Tensor)
    requires
        r.c.body.len() == 1 && exact_only(p, r.c.body[0].op),
        forall|a: int|
            0 <= a < r.c.body[0].args.len() ==> (#[trigger] r.c.body[0].args[a]) is Input,
        0 <= r.i < item_count(r.m, r.args, r.c),
        !(r.i > 0 && item_continues_previous(r.c, r.args, r.m, r.i)),
        item_inputs(cx, r.m, r.args, r.c, r.i) matches Some(ins) && (p.exact)(
            r.c.body[0].op,
            port_operands(r.c, ins),
        ) == Some(x),
    ensures
        own_gives(cx, p)(r.c, r.args, r.m, r.i, IMap::empty().insert((r.i, 0), x)),
{
    let vals = IMap::empty().insert((r.i, 0), x);
    lemma_alone_in_chain(r);
    lemma_exact_value(cx, p, r, x, x);
    assert(own_value(cx, p, r.c, r.args, r.m, vals, (r.i, 0)));
    reveal(own_gives);
    assert forall|k: (int, int)| #[trigger] vals.contains_key(k) implies in_item_chain(
        r.c,
        r.args,
        r.m,
        r.i,
        k.0,
    ) && 0 <= k.1 < r.c.body.len() by {
        assert(k == (r.i, 0int));
    }
    assert forall|j: int, b: int|
        in_item_chain(r.c, r.args, r.m, r.i, j) && 0 <= b
            < r.c.body.len() implies #[trigger] own_value(
        cx,
        p,
        r.c,
        r.args,
        r.m,
        vals,
        (j, b),
    ) by {
        assert(j == r.i && b == 0);
    }
}

/// `lemma_own_gives_refuses`, its second half: another value is refused.
proof fn lemma_refuses_other(cx: CodecEnv, p: OperatorSemantics, r: CallItem, x: Tensor, y: Tensor)
    requires
        r.c.body.len() == 1 && exact_only(p, r.c.body[0].op),
        forall|a: int|
            0 <= a < r.c.body[0].args.len() ==> (#[trigger] r.c.body[0].args[a]) is Input,
        0 <= r.i,
        item_inputs(cx, r.m, r.args, r.c, r.i) matches Some(ins) && (p.exact)(
            r.c.body[0].op,
            port_operands(r.c, ins),
        ) == Some(x),
        y != x,
    ensures
        !own_gives(cx, p)(r.c, r.args, r.m, r.i, IMap::empty().insert((r.i, 0), y)),
{
    reveal(own_gives);
    lemma_exact_value(cx, p, r, x, y);
    assert(in_item_chain(r.c, r.args, r.m, r.i, r.i)) by {
        lemma_first_below(r.c, r.args, r.m, r.i);
    }
}

// ---------------------------------------------------------------- Both halves
/// **No kernel of the read run missed**, item by item: at each live item of a kernel's call that
/// computes something and is whole with the items that it goes on from, each of these items is
/// correct (`item_ok`) and its operands are there (`operand_there`). `run_taint` empty is not
/// enough for it: an item whose key names no step puts no value into that set, and an item whose
/// copies of one input disagree is neither missed nor faulted, yet it need not be correct.
#[verifier::opaque]
pub open spec fn no_kernel_miss(t: SessionTrace, w: Served) -> bool {
    forall|at: (int, int, int)| #[trigger] right_at(t, w, at)
}

/// What `no_kernel_miss` says of item `at.2` of unit `at.1` of invocation `at.0` of the read run.
#[verifier::opaque]
pub open spec fn right_at(t: SessionTrace, w: Served, at: (int, int, int)) -> bool {
    let (k, u, i) = at;
    let r = read_run(t, w).r;
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
        t.opened.d,
        r,
        k,
        u,
    ) && c.body.len() > 0 && 0 <= i < item_count(entry(ev), ev.args, c) && item_chain_whole(
        t.opened.sem.codecs,
        c,
        ev,
        i,
    ) ==> forall|j: int|
        #![trigger item_ok(t.opened.sem, c, ev, j)]
        in_item_chain(c, ev.args, entry(ev), i, j) ==> item_ok(t.opened.sem, c, ev, j) && forall|
            b: int,
            a: int,
        |
            0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() ==> #[trigger] operand_there(
                t.opened.sem.codecs,
                c,
                ev,
                j,
                c.body[b].args[a],
            )
}

/// **Every declared contract's carries name its ports** (`carries_named`). `binding_ok` gives it at
/// a launch that a run makes, but `stays` asks it at every memory and every arguments, so it stands
/// here as a premise; a deployment shows it by a check over its contracts.
#[verifier::opaque]
pub open spec fn declared_carries_named(t: SessionTrace) -> bool {
    forall|at: (nat, ContractId)| #[trigger]
        t.opened.declared.contains(at) ==> carries_named(t.opened.d.contracts[at.1])
}

/// The first item of the chain of an item of `i`'s chain is `i`'s.
proof fn lemma_same_first(c: KernelContract, args: Args, m: Mem, i: int, j: int)
    requires
        in_item_chain(c, args, m, i, j),
    ensures
        first_item_of_chain(c, args, m, j) == first_item_of_chain(c, args, m, i),
    decreases i - j,
{
    if i > j {
        assert(first_item_of_chain(c, args, m, i) != i);
        assert(i > 0 && item_continues_previous(c, args, m, i));
        lemma_same_first(c, args, m, i - 1, j);
    }
}

/// Item `j` of `i`'s chain, which takes a value from the item before, has that item in the chain.
proof fn lemma_before_in_chain(c: KernelContract, args: Args, m: Mem, i: int, j: int)
    requires
        in_item_chain(c, args, m, i, j),
        j > 0 && item_continues_previous(c, args, m, j),
    ensures
        in_item_chain(c, args, m, i, j - 1),
{
    lemma_same_first(c, args, m, i, j);
    lemma_first_below(c, args, m, j - 1);
}

/// **The kernels' half**: a declared contract, as a plan runs it, keeps the items of a call apart.
proof fn lemma_items_isolated(t: SessionTrace)
    requires
        forall|code: LaunchDigests| #[trigger]
            pinned_gives(code) == own_gives(t.opened.sem.codecs, t.opened.sem.policy),
        declared_carries_named(t),
    ensures
        kernel_items_isolated(t),
{
    let (cx, p) = (t.opened.sem.codecs, t.opened.sem.policy);
    reveal(kernel_items_isolated);
    assert forall|at: (nat, ContractId)| #[trigger]
        t.opened.declared.contains(at) implies contract_items_isolated(t, at) by {
        reveal(contract_items_isolated);
        let c = t.opened.d.contracts[at.1];
        assert(carries_named(c)) by {
            reveal(declared_carries_named);
        }
        assert(pinned_gives(launch_digests_of(c)) == own_gives(cx, p));
        assert forall|args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>| #[trigger]
            kernel_may_compute(c, args, m, i, vals) && run_can_call(
                t.opened.d,
                at,
                args,
                m,
                i,
            ) implies stays(
            cx,
            pinned_gives(launch_digests_of(c)),
            placing_of(t.opened, at),
            CallItem { c, args, m, i },
            vals,
        ) by {
            reveal(kernel_may_compute);
            reveal(run_can_call);
            lemma_own_gives_stays(
                cx,
                p,
                placing_of(t.opened, at),
                CallItem { c, args, m, i },
                vals,
            );
        }
    }
}

/// Operand `ba.1` of body node `ba.0` of item `j` reads in the own reading what it reads in the
/// call, where the item is whole, its operand is there, and the values are those of `i`'s chain.
proof fn lemma_operand_own(
    cx: CodecEnv,
    c: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    j: int,
    ba: (int, int),
)
    requires
        0 <= ba.0 < c.body.len() && 0 <= ba.1 < c.body[ba.0].args.len(),
        in_item_chain(c, ev.args, entry(ev), i, j),
        item_whole(cx, c, ev, j),
        item_chain_whole(cx, c, ev, i),
        operand_there(cx, c, ev, j, c.body[ba.0].args[ba.1]),
    ensures
        own_operand(c, ev.args, entry(ev), ins, item_vals(c, ev, i), j, c.body[ba.0].args[ba.1])
            == operand_vals(c, ev, ins, j, c.body[ba.0].args[ba.1]),
{
    reveal(own_operand);
    reveal(operand_there);
    reveal(item_whole);
    let (b, a) = ba;
    let m = entry(ev);
    match c.body[b].args[a] {
        Operand::Body(b2) => {
            assert(in_item_chain(c, ev.args, m, i, j));
        },
        Operand::Carry { init, body, cont } => {
            if carry_eval(m, ev.args, c, init, cont, j) matches Some(v) && v >= 0 {
                assert(item_continues_previous(c, ev.args, m, j)) by {
                    reveal(item_continues_previous);
                    assert(match c.body[b].args[a] {
                        Operand::Carry { init, cont, .. } => carry_eval(
                            m,
                            ev.args,
                            c,
                            init,
                            cont,
                            j,
                        ) matches Some(v) && v >= 0,
                        Operand::Input(_) | Operand::Body(_) => false,
                    });
                }
                lemma_before_in_chain(c, ev.args, m, i, j);
                assert(item_whole(cx, c, ev, j - 1));
            }
        },
        Operand::Input(_) => {},
    }
}

/// **The run's half**: each whole item of a kernel's call gave what the own reading allows.
proof fn lemma_results_allowed(t: SessionTrace, w: Served)
    requires
        forall|code: LaunchDigests| #[trigger]
            pinned_gives(code) == own_gives(t.opened.sem.codecs, t.opened.sem.policy),
        no_kernel_miss(t, w),
    ensures
        kernel_results_allowed(t, w),
{
    reveal(kernel_results_allowed);
    assert forall|at: (int, int, int)| #[trigger] gave_at(t, w, at) by {
        lemma_gave_at(t, w, at);
    }
}

/// `lemma_results_allowed` at one item.
proof fn lemma_gave_at(t: SessionTrace, w: Served, at: (int, int, int))
    requires
        forall|code: LaunchDigests| #[trigger]
            pinned_gives(code) == own_gives(t.opened.sem.codecs, t.opened.sem.policy),
        no_kernel_miss(t, w),
    ensures
        gave_at(t, w, at),
{
    reveal(gave_at);
    let (k, u, i) = at;
    let r = read_run(t, w).r;
    let (cx, p, sem) = (t.opened.sem.codecs, t.opened.sem.policy, t.opened.sem);
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    if 0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
        t.opened.d,
        r,
        k,
        u,
    ) && 0 <= i < item_count(entry(ev), ev.args, c) && item_chain_whole(cx, c, ev, i) {
        if c.body.len() == 0 {
            reveal(kernel_may_compute);
            reveal(own_gives);
            assert(pinned_gives(launch_digests_of(c)) == own_gives(cx, p));
            return;
        }
        assert(right_at(t, w, at)) by {
            reveal(no_kernel_miss);
        }
        reveal(right_at);
        reveal(kernel_may_compute);
        assert(pinned_gives(launch_digests_of(c)) == own_gives(cx, p));
        let vals = item_vals(c, ev, i);
        reveal(own_gives);
        assert forall|j: int, b: int|
            in_item_chain(c, ev.args, entry(ev), i, j) && 0 <= b
                < c.body.len() implies #[trigger] own_value(
            cx,
            p,
            c,
            ev.args,
            entry(ev),
            vals,
            (j, b),
        ) by {
            reveal(own_value);
            reveal(item_chain_whole);
            assert(item_ok(sem, c, ev, j));
            assert(item_whole(cx, c, ev, j));
            let ins = item_inputs(cx, entry(ev), ev.args, c, j)->Some_0;
            let os = c.body[b].args.map_values(
                |o: Operand| own_operand(c, ev.args, entry(ev), ins, vals, j, o),
            );
            assert forall|a: int| 0 <= a < c.body[b].args.len() implies os[a] == body_ins(
                c,
                ev,
                ins,
                j,
                b,
            )[a] by {
                assert(operand_there(cx, c, ev, j, c.body[b].args[a]));
                lemma_operand_own(cx, c, ev, ins, i, j, (b, a));
            }
            assert(os =~= body_ins(c, ev, ins, j, b));
            assert(vals.contains_key((j, b)) && vals[(j, b)] == ev.body_values[(j, b)]);
        }
    }
}

/// **I2: under that reading both trusted halves hold**, of a run in which no kernel missed
/// (`no_kernel_miss`) and whose declared contracts' carries name their ports
/// (`declared_carries_named`). Of a run with a miss it says nothing: there the run's half need not
/// hold under this reading, and the cases that `run_taint` does not see are named at
/// `no_kernel_miss`. That the reading refuses something is `lemma_own_gives_refuses`.
pub proof fn lemma_isolated_by_own_inputs(t: SessionTrace, w: Served)
    requires
        forall|code: LaunchDigests| #[trigger]
            pinned_gives(code) == own_gives(t.opened.sem.codecs, t.opened.sem.policy),
        release_claim(t) && run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ),
        declared_carries_named(t),
        no_kernel_miss(t, w),
    ensures
        kernel_items_isolated(t) && kernel_results_allowed(t, w),
{
    lemma_items_isolated(t);
    lemma_results_allowed(t, w);
}

} // verus!

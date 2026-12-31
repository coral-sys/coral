//! How the tables that hold tokens are found: the weight by its port, the units that read it, and
//! the copies of its rows.
#[cfg(verus_keep_ghost)]
use crate::first_positions::copies_alone;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{is_write, kind_at, written_buffer};
#[cfg(verus_keep_ghost)]
use super::{copied_in, looked_up, place_of, port_of, takes_token, unit_listed, weight_cell};
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::steps::count;
use coral_plan_ir::data::*;
use super::RowsPlace;
use vstd::prelude::*;

verus! {

/// A weight that a node takes beside the token is one of its arguments.
pub(super) proof fn lemma_weight_port(
    d: DeploymentData,
    input: NodeIx,
    at: (int, int, int),
    weight: int,
) -> (y: int)
    requires
        takes_token(d, input, at, weight),
    ensures
        ({
            let u = d.plans@[at.0].units@[at.1];
            let k = d.contracts@[u.contract.0 as int];
            0 <= y < k.body@[at.2].args@.len() && port_of(k, u, at.2, y) == Some(weight) && kind_at(
                d,
                u.binding.inputs@[weight].node,
            ) == Some(OpKindData::Weight)
        }),
{
    reveal(takes_token);
    let u = d.plans@[at.0].units@[at.1];
    let k = d.contracts@[u.contract.0 as int];
    choose|y: int|
        0 <= y < k.body@[at.2].args@.len() && #[trigger] port_of(k, u, at.2, y) == Some(weight)
            && kind_at(d, u.binding.inputs@[weight].node) == Some(OpKindData::Weight)
}

/// The weight cell that lies in a place which a step looks up by its token.
pub(super) proof fn lemma_weight_there(d: DeploymentData, input: NodeIx, h: RowsPlace) -> (r: (
    (int, int, int),
    int,
    int,
))
    requires
        looked_up(d, input, h),
    ensures
        weight_cell(d, input, r.0, r.1, r.2, h) && 0 <= r.0.0 < d.plans@.len(),
{
    reveal(looked_up);
    reveal(takes_token);
    choose|at: (int, int, int), i: int, c: int| #[trigger] weight_cell(d, input, at, i, c, h)
}

/// The write of a copy that fills the allocation.
pub(super) proof fn lemma_copy_there(d: DeploymentData, q: int, al: u64) -> (w: (
    int,
    int,
    int,
    int,
))
    requires
        copied_in(d, q, al),
    ensures
        is_write(d, q, w) && written_buffer(d, q, w) < d.plans@[q].frame.buffers@.len()
            && d.plans@[q].frame.buffers@[written_buffer(d, q, w) as int].alloc == al
            && copies_alone(d, q, w.0),
{
    reveal(copied_in);
    choose|w: (int, int, int, int)| #[trigger]
        is_write(d, q, w) && written_buffer(d, q, w) < d.plans@[q].frame.buffers@.len()
            && d.plans@[q].frame.buffers@[written_buffer(d, q, w) as int].alloc == al
            && copies_alone(d, q, w.0)
}

/// Whether the list has the number.
pub(super) fn listed(list: &Vec<u64>, al: u64) -> (r: bool)
    ensures
        r == list@.contains(al),
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            i <= list@.len() && forall|k: int| 0 <= k < i ==> list@[k] != al,
        decreases list@.len() - i,
    {
        if list[i] == al {
            assert(list@[i as int] == al);
            return true;
        }
        i += 1;
    }
    false
}

/// Puts the number on the list, if it is not there yet.
pub(super) fn list_one(list: &mut Vec<u64>, al: u64)
    ensures
        final(list)@.contains(al) && forall|x: u64| #[trigger]
            old(list)@.contains(x) ==> final(list)@.contains(x),
        forall|x: u64| #[trigger] final(list)@.contains(x) ==> old(list)@.contains(x) || x == al,
{
    if listed(list, al) {
        return;
    }
    let ghost had = list@;
    list.push(al);
    proof {
        assert(list@[had.len() as int] == al);
        assert forall|x: u64| #[trigger] had.contains(x) implies list@.contains(x) by {
            let k = had.index_of(x);
            assert(list@[k] == x);
        }
        assert forall|x: u64| #[trigger] list@.contains(x) implies had.contains(x) || x == al by {
            let k = list@.index_of(x);
            if k < had.len() {
                assert(had[k] == x);
            }
        }
    }
}

/// Puts the place on the list, if it is not there yet.
pub(super) fn list_place(list: &mut Vec<RowsPlace>, h: RowsPlace)
    ensures
        final(list)@.contains(h) && forall|x: RowsPlace| #[trigger]
            old(list)@.contains(x) ==> final(list)@.contains(x),
        forall|x: RowsPlace| #[trigger]
            final(list)@.contains(x) ==> old(list)@.contains(x) || x == h,
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            i <= list@.len() && *list == *old(list),
        decreases list@.len() - i,
    {
        let x = list[i];
        if x.plan == h.plan && x.alloc == h.alloc && x.first == h.first && x.count == h.count {
            assert(list@[i as int] == h);
            return;
        }
        i += 1;
    }
    let ghost had = list@;
    list.push(h);
    proof {
        assert(list@[had.len() as int] == h);
        assert forall|x: RowsPlace| #[trigger] had.contains(x) implies list@.contains(x) by {
            let k = had.index_of(x);
            assert(list@[k] == x);
        }
        assert forall|x: RowsPlace| #[trigger] list@.contains(x) implies had.contains(x) || x
            == h by {
            let k = list@.index_of(x);
            if k < had.len() {
                assert(had[k] == x);
            }
        }
    }
}

/// Whether the node is a weight of the reference graph.
pub(super) fn is_weight(d: &DeploymentData, n: &NodeIdData) -> (r: bool)
    ensures
        r == (kind_at(*d, *n) == Some(OpKindData::Weight)),
{
    let g = &d.reference_graph;
    if n.sub != 0 || n.base.0 >= g.nodes.len() as u64 {
        return false;
    }
    let op = g.nodes[n.base.0 as usize].op;
    op < g.kinds.len() as u64 && matches!(g.kinds[op as usize], OpKindData::Weight)
}

/// `port_of`, read.
pub(super) fn find_token_port(k: &ContractData, u: &UnitData, b: usize, x: usize) -> (r: Option<
    usize,
>)
    requires
        b < k.body@.len() && x < k.body@[b as int].args@.len(),
    ensures
        r matches Some(i) ==> port_of(*k, *u, b as int, x as int) == Some(i as int) && i
            < u.binding.inputs@.len() && i < k.inputs@.len(),
        r is None ==> port_of(*k, *u, b as int, x as int) is None,
{
    match &k.body[b].args[x] {
        OperandData::Input(i) => if *i < u.binding.inputs.len() as u64 && *i
            < k.inputs.len() as u64 {
            Some(*i as usize)
        } else {
            None
        },
        _ => None,
    }
}

/// Some argument of body node `b` is the port of the leaf `input`.
pub(super) fn has_token(k: &ContractData, u: &UnitData, b: usize, input: NodeIx) -> (r: bool)
    requires
        b < k.body@.len(),
    ensures
        r == exists|x: int|
            0 <= x < k.body@[b as int].args@.len() && (#[trigger] port_of(
                *k,
                *u,
                b as int,
                x,
            ) matches Some(i) && u.binding.inputs@[i].node.base == input
                && u.binding.inputs@[i].node.sub == 0),
{
    let n = k.body[b].args.len();
    let mut x: usize = 0;
    while x < n
        invariant
            b < k.body@.len() && n == k.body@[b as int].args@.len() && x <= n,
            forall|y: int|
                0 <= y < x ==> !(#[trigger] port_of(*k, *u, b as int, y) matches Some(i)
                    && u.binding.inputs@[i].node.base == input && u.binding.inputs@[i].node.sub
                    == 0),
        decreases n - x,
    {
        if let Some(i) = find_token_port(k, u, b, x) {
            let t = &u.binding.inputs[i].node;
            if t.base.0 == input.0 && t.sub == 0 {
                assert(t.base == input);
                assert(port_of(*k, *u, b as int, x as int) == Some(i as int));
                return true;
            }
        }
        x += 1;
    }
    false
}

/// Lists what the body nodes of one unit take beside the token.
pub(super) fn list_unit(
    d: &DeploymentData,
    input: NodeIx,
    p: usize,
    u: usize,
    l: &mut Vec<RowsPlace>,
)
    requires
        p < d.plans@.len() && u < d.plans@[p as int].units@.len()
            && d.plans@[p as int].units@[u as int].contract.0 < d.contracts@.len(),
    ensures
        forall|x: RowsPlace| #[trigger] old(l)@.contains(x) ==> final(l)@.contains(x),
        unit_listed(
            *d,
            input,
            p as int,
            u as int,
            d.contracts@[d.plans@[p as int].units@[u as int].contract.0 as int].body@.len() as int,
            final(l)@,
        ),
        forall|x: RowsPlace| #[trigger]
            final(l)@.contains(x) ==> old(l)@.contains(x) || looked_up(*d, input, x),
{
    let (f, un) = (&d.plans[p].frame, &d.plans[p].units[u]);
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(un.contract.0 < n);
    let k = &d.contracts[un.contract.0 as usize];
    let ghost l0 = l@;
    let mut b: usize = 0;
    proof {
        reveal(unit_listed);
    }
    while b < k.body.len()
        invariant
            p < d.plans@.len() && u < d.plans@[p as int].units@.len() && *un
                == d.plans@[p as int].units@[u as int] && un.contract.0 < d.contracts@.len() && *k
                == d.contracts@[un.contract.0 as int],
            *f == d.plans@[p as int].frame && b <= k.body@.len() && unit_listed(
                *d,
                input,
                p as int,
                u as int,
                b as int,
                l@,
            ) && forall|x: RowsPlace| #[trigger] l0.contains(x) ==> l@.contains(x),
            l0 == old(l)@ && forall|x: RowsPlace| #[trigger]
                l@.contains(x) ==> l0.contains(x) || looked_up(*d, input, x),
        decreases k.body@.len() - b,
    {
        let ghost l1 = l@;
        if has_token(k, un, b, input) {
            let mut y: usize = 0;
            while y < k.body[b].args.len()
                invariant
                    *un == d.plans@[p as int].units@[u as int] && *k
                        == d.contracts@[un.contract.0 as int] && *f == d.plans@[p as int].frame && b
                        < k.body@.len() && y <= k.body@[b as int].args@.len(),
                    forall|x: RowsPlace| #[trigger] l1.contains(x) ==> l@.contains(x),
                    p < d.plans@.len() && u < d.plans@[p as int].units@.len() && un.contract.0
                        < d.contracts@.len(),
                    exists|x: int|
                        0 <= x < k.body@[b as int].args@.len() && (#[trigger] port_of(
                            *k,
                            *un,
                            b as int,
                            x,
                        ) matches Some(i) && un.binding.inputs@[i].node.base == input
                            && un.binding.inputs@[i].node.sub == 0),
                    forall|x: RowsPlace| #[trigger]
                        l@.contains(x) ==> l0.contains(x) || looked_up(*d, input, x),
                    forall|z: int, i: int, c: int|
                        #![trigger port_of(*k, *un, b as int, z), k.inputs@[i].view.cells@[c]]
                        0 <= z < y && port_of(*k, *un, b as int, z) == Some(i) && kind_at(
                            *d,
                            un.binding.inputs@[i].node,
                        ) == Some(OpKindData::Weight) && 0 <= c < k.inputs@[i].view.cells@.len()
                            && k.inputs@[i].view.cells@[c].buffer.0 < f.buffers@.len()
                            ==> l@.contains(
                            place_of(p, f.buffers@[k.inputs@[i].view.cells@[c].buffer.0 as int]),
                        ),
                decreases k.body@[b as int].args@.len() - y,
            {
                if let Some(i) = find_token_port(k, un, b, y) {
                    if is_weight(d, &un.binding.inputs[i].node) {
                        let cs = &k.inputs[i].view.cells;
                        assert(takes_token(*d, input, (p as int, u as int, b as int), i as int))
                            by {
                            reveal(takes_token);
                            assert(port_of(*k, *un, b as int, y as int) == Some(i as int));
                        }
                        let ghost l2 = l@;
                        let ghost at = b;
                        let mut c: usize = 0;
                        while c < cs.len()
                            invariant
                                i < k.inputs@.len() && *cs == k.inputs@[i as int].view.cells && c
                                    <= cs@.len() && *f == d.plans@[p as int].frame,
                                forall|x: RowsPlace| #[trigger] l2.contains(x) ==> l@.contains(x),
                                p < d.plans@.len() && at == b && takes_token(
                                    *d,
                                    input,
                                    (p as int, u as int, b as int),
                                    i as int,
                                ) && *k
                                    == d.contracts@[d.plans@[p as int].units@[u as int].contract.0 as int],
                                forall|x: RowsPlace| #[trigger]
                                    l@.contains(x) ==> l0.contains(x) || looked_up(*d, input, x),
                                forall|e: int|
                                    0 <= e < c && (#[trigger] cs@[e]).buffer.0 < f.buffers@.len()
                                        ==> l@.contains(
                                        place_of(p, f.buffers@[cs@[e].buffer.0 as int]),
                                    ),
                            decreases cs@.len() - c,
                        {
                            let x = cs[c].buffer.0;
                            if x < f.buffers.len() as u64 {
                                let b = &f.buffers[x as usize];
                                let h = RowsPlace {
                                    plan: p,
                                    alloc: b.alloc,
                                    first: b.first,
                                    count: b.count,
                                };
                                assert(looked_up(*d, input, h)) by {
                                    reveal(looked_up);
                                    assert(weight_cell(
                                        *d,
                                        input,
                                        (p as int, u as int, at as int),
                                        i as int,
                                        c as int,
                                        h,
                                    ));
                                }
                                list_place(l, h);
                            }
                            c += 1;
                        }
                    }
                }
                y += 1;
            }
        }
        proof {
            assert(unit_listed(*d, input, p as int, u as int, b + 1, l@)) by {
                reveal(unit_listed);
                assert forall|n: int, i: int, c: int, h: RowsPlace|
                    0 <= n < b + 1 && #[trigger] weight_cell(
                        *d,
                        input,
                        (p as int, u as int, n),
                        i,
                        c,
                        h,
                    ) implies l@.contains(h) by {
                    if n < b {
                        assert(l1.contains(h));
                    } else {
                        reveal(takes_token);
                        let y = lemma_weight_port(*d, input, (p as int, u as int, n), i);
                        assert(port_of(*k, *un, b as int, y) == Some(i)
                            && k.inputs@[i].view.cells@[c].buffer.0 < f.buffers@.len());
                        assert(h == place_of(
                            p,
                            f.buffers@[k.inputs@[i].view.cells@[c].buffer.0 as int],
                        ));
                    }
                }
            }
        }
        b += 1;
    }
}

} // verus!

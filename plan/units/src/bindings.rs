//! The data half of `binding_ok`: what a unit's contract and binding decide with no arguments,
//! names or memory. This file holds the part that needs no graph:
//!
//! - `shape_ok`: the binding lists one entry per body node, port and output, no body node twice;
//!   item keys read the item coordinate only; every target names the element coordinate; each
//!   output stores what its source names; every port feeds something; every port and output view
//!   has the (item, member, element) shape.
//! - `events_ok`: every event launches something, and a joint event runs at most one launch on each
//!   rank and device.
//!
//! `bind_graph` holds the part against the optimized graph (ops, kinds, operands). Each check has
//! an executable twin: `check_event_shapes` returns exactly the spec's answer, and
//! `check_binding_shape` accepts only what `shape_ok` allows. `unit` has the facts that hold for
//! every argument in the plan's frame.
//!
//! What names and the step graph decide (`members_exact`, `instantiated`, distinct item steps) is
//! `invocation_names_ok`'s, a premise of the core's bindings clause, so no check here reads which
//! step a key names: a weight port named by its token instead of the load step passes. The value
//! check refuses it (`check_values`: no certificate turns one key into the other).
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_plan_ir::terms::*;
use crate::carry_forms::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The binding has the contract's form: the clauses of `binding_ok` that need no graph (module
/// doc). An operand that reads the item before it has the one form of `carry_forms`.
#[verifier::opaque]
pub open spec fn shape_ok(k: KernelContract, b: Binding) -> bool {
    let Binding { body_nodes, item_group, item_index, inputs, outputs } = b;
    &&& body_nodes.len() == k.body.len() && inputs.len() == k.inputs.len() && outputs.len()
        == k.outputs.len()
    &&& body_nodes.no_duplicates()
    &&& affine_dims_below(item_group, 1) && affine_dims_below(item_index, 1)
    &&& forall|p: int| 0 <= p < inputs.len() ==> (#[trigger] inputs[p]).element == elem_affine()
    &&& forall|o: int| 0 <= o < outputs.len() ==> #[trigger] output_follows(k, b, o)
    &&& views_shaped(k)
    &&& ports_used(k)
    &&& carries_ok(k)
}

/// One launch of a joint event per rank, and per device.
#[verifier::opaque]
pub open spec fn launches_apart(ls: Seq<Launch>) -> bool {
    forall|x: int, y: int|
        0 <= x < y < ls.len() ==> (#[trigger] ls[x]).rank != (#[trigger] ls[y]).rank && ls[x].device
            != ls[y].device
}

/// The event launches something, and at most once on each rank and device.
// verus-lint: allow(no-new-open-spec): two clauses that name the opaque one
pub open spec fn event_shape_ok(e: AtomicEvent) -> bool {
    e.launches.len() >= 1 && launches_apart(e.launches)
}

/// The unit has an event, and every event is `event_shape_ok`.
#[verifier::opaque]
pub open spec fn events_ok(k: KernelContract) -> bool {
    k.events.len() >= 1 && forall|j: int|
        0 <= j < k.events.len() ==> #[trigger] event_shape_ok(k.events[j])
}

/// The clauses of `binding_ok` that `shape_ok` gives, in `binding_ok`'s own form.
pub proof fn lemma_shape_ok(k: KernelContract, b: Binding)
    requires
        shape_ok(k, b),
    ensures
        b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len() && b.outputs.len()
            == k.outputs.len(),
        b.body_nodes.no_duplicates(),
        affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1),
        forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] b.inputs[p].element == elem_affine(),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o),
        views_shaped(k),
        ports_used(k),
        carries_ok(k),
{
    reveal(shape_ok);
}

// ---------------------------------------------------------------- Executable
/// The two ids name one node.
pub fn node_eq(a: &NodeIdData, b: &NodeIdData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    a.base.0 == b.base.0 && a.sub == b.sub
}

/// Quadratic in one kernel's body nodes, not in the plan's units.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn nodes_distinct(ns: &Vec<NodeIdData>, steps: &mut u64) -> (r: bool)
    ensures
        r == ns@.map_values(|n: NodeIdData| n.den()).no_duplicates(),
{
    let ghost d = ns@.map_values(|n: NodeIdData| n.den());
    let mut i: usize = 0;
    while i < ns.len()
        invariant
            i <= ns@.len(),
            d == ns@.map_values(|n: NodeIdData| n.den()),
            forall|x: int, y: int| 0 <= x < y < i ==> d[x] != d[y],
        decreases ns@.len() - i,
    {
        *steps = steps.saturating_add(1);
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < ns@.len(),
                d == ns@.map_values(|n: NodeIdData| n.den()),
                forall|x: int| 0 <= x < j ==> d[x] != d[i as int],
            decreases i - j,
        {
            *steps = steps.saturating_add(1);
            if node_eq(&ns[j], &ns[i]) {
                assert(d[j as int] == d[i as int]);
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    assert(d.no_duplicates()) by {
        assert forall|x: int, y: int| 0 <= x < d.len() && 0 <= y < d.len() && x != y implies d[x]
            != d[y] by {
            if x < y {
            } else {
                assert(d[y] != d[x]);
            }
        }
    }
    true
}

fn view_shaped(v: &ViewData) -> (r: bool)
    ensures
        r == (v.den().rank >= 3 && v.den().bounds.len() == v.den().rank),
{
    proof {
        reveal(ViewData::den);
    }
    v.rank >= 3 && v.bounds.len() as u64 == v.rank
}

/// Each bound after the element's reads only the coordinates before its own
/// (`execution::kernel_contract::bounds_in_order`).
fn check_bounds_in_order(v: &ViewData, steps: &mut u64) -> (r: bool)
    requires
        v.den().bounds.len() == v.den().rank,
    ensures
        r == bounds_in_order(v.den()),
{
    proof {
        reveal(ViewData::den);
        reveal(bounds_in_order);
    }
    let mut d: usize = 3;
    while d < v.bounds.len()
        invariant
            3 <= d,
            v.den().bounds.len() == v.den().rank == v.bounds@.len(),
            forall|x: int|
                3 <= x < d && x < v.bounds@.len() ==> linear_dims_below(
                    #[trigger] v.den().bounds[x],
                    x as nat,
                ),
        decreases v.bounds@.len() - d,
    {
        proof {
            reveal(ViewData::den);
            reveal(bounds_in_order);
        }
        *steps = steps.saturating_add(1);
        assert(v.den().bounds[d as int] == v.bounds@[d as int].den());
        if !linear_below(&v.bounds[d], d as u64) {
            return false;
        }
        d += 1;
    }
    true
}

/// `output_follows` at output `o`.
fn output_ok(k: &ContractData, b: &BindingData, o: usize) -> (r: bool)
    requires
        b.body_nodes@.len() == k.body@.len(),
        b.inputs@.len() == k.inputs@.len(),
        b.outputs@.len() == k.outputs@.len(),
        o < k.outputs@.len(),
    ensures
        r == output_follows(k.den(), b.den(), o as int),
{
    proof {
        reveal(ContractData::den);
    }
    let ghost (dk, db) = (k.den(), b.den());
    let t = &b.outputs[o];
    assert(db.outputs[o as int] == t.den());
    assert(dk.outputs[o as int] == k.outputs@[o as int].den());
    if !is_elem(&t.element) {
        return false;
    }
    match k.outputs[o].source {
        OperandData::Body(bi) => {
            if bi >= k.body.len() as u64 {
                return false;
            }
            assert(db.body_nodes[bi as int] == b.body_nodes@[bi as int].den());
            node_eq(&t.node, &b.body_nodes[bi as usize]) && affine_eq(&t.group, &b.item_group)
                && affine_eq(&t.index, &b.item_index)
        },
        OperandData::Input(p) => {
            if p >= k.inputs.len() as u64 {
                return false;
            }
            let s = &b.inputs[p as usize];
            assert(db.inputs[p as int] == s.den());
            node_eq(&t.node, &s.node) && affine_eq(&t.group, &s.group) && affine_eq(
                &t.index,
                &s.index,
            )
        },
        OperandData::Carry { .. } => false,
    }
}

/// The operand takes values of port `p`.
spec fn reads_port(o: Operand, p: nat) -> bool {
    o == Operand::Input(p) || (o matches Operand::Carry { init, .. } && init == p)
}

/// Some body node reads port `p`.
fn check_body_reads_port(k: &ContractData, p: usize, steps: &mut u64) -> (r: bool)
    ensures
        r == exists|b: int, a: int|
            0 <= b < k.den().body.len() && 0 <= a < k.den().body[b].args.len() && reads_port(
                #[trigger] k.den().body[b].args[a],
                p as nat,
            ),
{
    proof {
        reveal(ContractData::den);
    }
    let ghost dk = k.den();
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len(),
            dk == k.den(),
            forall|x: int, a: int|
                0 <= x < bi && 0 <= a < dk.body[x].args.len() ==> !reads_port(
                    #[trigger] dk.body[x].args[a],
                    p as nat,
                ),
        decreases k.body@.len() - bi,
    {
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        let args = &k.body[bi].args;
        assert(dk.body[bi as int] == k.body@[bi as int].den());
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len(),
                bi < k.body@.len(),
                dk == k.den(),
                dk.body[bi as int] == k.body@[bi as int].den(),
                args == &k.body@[bi as int].args,
                forall|y: int|
                    0 <= y < a ==> !reads_port(#[trigger] dk.body[bi as int].args[y], p as nat),
            decreases args@.len() - a,
        {
            proof {
                reveal(ContractData::den);
            }
            *steps = steps.saturating_add(1);
            assert(dk.body[bi as int].args[a as int] == args@[a as int].den());
            let port = match &args[a] {
                OperandData::Input(q) => Some(*q),
                OperandData::Body(_) => None,
                OperandData::Carry { init, .. } => Some(*init),
            };
            if let Some(q) = port {
                if q == p as u64 {
                    assert(reads_port(dk.body[bi as int].args[a as int], p as nat));
                    return true;
                }
            }
            a += 1;
        }
        bi += 1;
    }
    false
}

/// Some output copies port `p`.
fn check_output_copies_port(k: &ContractData, p: usize, steps: &mut u64) -> (r: bool)
    ensures
        r == exists|o: int|
            0 <= o < k.den().outputs.len() && #[trigger] k.den().outputs[o].source
                == Operand::Input(p as nat),
{
    proof {
        reveal(ContractData::den);
    }
    let ghost dk = k.den();
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            dk == k.den(),
            forall|x: int|
                0 <= x < o ==> #[trigger] dk.outputs[x].source != Operand::Input(p as nat),
        decreases k.outputs@.len() - o,
    {
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        assert(dk.outputs[o as int] == k.outputs@[o as int].den());
        if let OperandData::Input(q) = k.outputs[o].source {
            if q == p as u64 {
                assert(dk.outputs[o as int].source == Operand::Input(p as nat));
                return true;
            }
        }
        o += 1;
    }
    false
}

/// Port `p` feeds a body operand or a copy output, or mirrors a port that does.
fn check_port_used(k: &ContractData, p: usize, steps: &mut u64) -> (r: bool)
    requires
        p < k.inputs@.len(),
    ensures
        r == port_used(k.den(), p as int),
{
    proof {
        reveal(port_used);
        reveal(ContractData::den);
    }
    assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
    k.inputs[p].mirror.is_some() || check_body_reads_port(k, p, steps) || check_output_copies_port(
        k,
        p,
        steps,
    )
}

/// The clauses of `shape_ok` at port `p`.
#[verifier::opaque]
pub open spec fn port_ok(k: KernelContract, b: Binding, p: int) -> bool {
    &&& b.inputs[p].element == elem_affine()
    &&& k.inputs[p].view.rank >= 3 && k.inputs[p].view.bounds.len() == k.inputs[p].view.rank
        && bounds_in_order(k.inputs[p].view)
    &&& port_used(k, p)
}

/// The clauses of `shape_ok` at output `o`.
#[verifier::opaque]
pub open spec fn out_ok(k: KernelContract, b: Binding, o: int) -> bool {
    &&& output_follows(k, b, o)
    &&& k.outputs[o].view.rank >= 3 && k.outputs[o].view.bounds.len() == k.outputs[o].view.rank
}

fn check_port_shape(k: &ContractData, b: &BindingData, p: usize, steps: &mut u64) -> (r: bool)
    requires
        b.inputs@.len() == k.inputs@.len(),
        p < k.inputs@.len(),
    ensures
        r == port_ok(k.den(), b.den(), p as int),
{
    proof {
        reveal(port_ok);
    }
    ;
    proof {
        reveal(ViewData::den);
        reveal(ContractData::den);
    }
    assert(b.den().inputs[p as int] == b.inputs@[p as int].den());
    assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
    let used = check_port_used(k, p, steps);
    is_elem(&b.inputs[p].element) && view_shaped(&k.inputs[p].view) && check_bounds_in_order(
        &k.inputs[p].view,
        steps,
    ) && used
}

fn check_port_shapes(k: &ContractData, b: &BindingData, steps: &mut u64) -> (r: bool)
    requires
        b.inputs@.len() == k.inputs@.len(),
    ensures
        r == (forall|p: int| 0 <= p < k.inputs@.len() ==> #[trigger] port_ok(k.den(), b.den(), p)),
{
    proof {
        reveal(ContractData::den);
    }
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            b.inputs@.len() == k.inputs@.len(),
            forall|x: int| 0 <= x < p ==> #[trigger] port_ok(k.den(), b.den(), x),
        decreases k.inputs@.len() - p,
    {
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        if !check_port_shape(k, b, p, steps) {
            assert(!port_ok(k.den(), b.den(), p as int));
            return false;
        }
        p += 1;
    }
    true
}

fn check_output_shape(k: &ContractData, b: &BindingData, o: usize) -> (r: bool)
    requires
        b.body_nodes@.len() == k.body@.len(),
        b.inputs@.len() == k.inputs@.len(),
        b.outputs@.len() == k.outputs@.len(),
        o < k.outputs@.len(),
    ensures
        r == out_ok(k.den(), b.den(), o as int),
{
    proof {
        reveal(out_ok);
    }
    ;
    proof {
        reveal(ViewData::den);
        reveal(ContractData::den);
    }
    assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
    output_ok(k, b, o) && view_shaped(&k.outputs[o].view)
}

fn check_output_shapes(k: &ContractData, b: &BindingData, steps: &mut u64) -> (r: bool)
    requires
        b.body_nodes@.len() == k.body@.len(),
        b.inputs@.len() == k.inputs@.len(),
        b.outputs@.len() == k.outputs@.len(),
    ensures
        r == (forall|o: int| 0 <= o < k.outputs@.len() ==> #[trigger] out_ok(k.den(), b.den(), o)),
{
    proof {
        reveal(ContractData::den);
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            b.body_nodes@.len() == k.body@.len(),
            b.inputs@.len() == k.inputs@.len(),
            b.outputs@.len() == k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> #[trigger] out_ok(k.den(), b.den(), x),
        decreases k.outputs@.len() - o,
    {
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        if !check_output_shape(k, b, o) {
            assert(!out_ok(k.den(), b.den(), o as int));
            return false;
        }
        o += 1;
    }
    true
}

/// `shape_ok` is its clauses one port and one output at a time.
proof fn lemma_shape_split(k: KernelContract, b: Binding)
    ensures
        shape_ok(k, b) == {
            &&& b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len()
                && b.outputs.len() == k.outputs.len()
            &&& b.body_nodes.no_duplicates()
            &&& affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1)
            &&& forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] port_ok(k, b, p)
            &&& forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] out_ok(k, b, o)
            &&& carries_ok(k)
        },
{
    reveal(out_ok);
    reveal(port_ok);
    reveal(shape_ok);
    reveal(ports_used);
    reveal(views_shaped);
    let ports = forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] port_ok(k, b, p);
    let outs = forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] out_ok(k, b, o);
    if ports && outs {
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).view.rank
            >= 3 && k.inputs[p].view.bounds.len() == k.inputs[p].view.rank && bounds_in_order(
            k.inputs[p].view,
        ) by {
            assert(port_ok(k, b, p));
        }
        assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_used(k, p) by {
            assert(port_ok(k, b, p));
        }
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] b.inputs[p]).element
            == elem_affine() by {
            assert(port_ok(k, b, p));
        }
        assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] output_follows(
            k,
            b,
            o,
        ) by {
            assert(out_ok(k, b, o));
        }
        assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).view.rank
            >= 3 && k.outputs[o].view.bounds.len() == k.outputs[o].view.rank by {
            assert(out_ok(k, b, o));
        }
    }
}

/// `shape_ok`, soundly.
pub fn check_binding_shape(k: &ContractData, b: &BindingData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> shape_ok(k.den(), b.den()),
{
    proof {
        reveal(ContractData::den);
    }
    proof {
        lemma_shape_split(k.den(), b.den());
        assert(b.den().body_nodes.len() == b.body_nodes@.len() && k.den().body.len()
            == k.body@.len());
        assert(b.den().inputs.len() == b.inputs@.len() && k.den().inputs.len() == k.inputs@.len());
        assert(b.den().outputs.len() == b.outputs@.len() && k.den().outputs.len()
            == k.outputs@.len());
    }
    if b.body_nodes.len() != k.body.len() || b.inputs.len() != k.inputs.len() || b.outputs.len()
        != k.outputs.len() {
        return false;
    }
    check_carries(k, steps) && nodes_distinct(&b.body_nodes, steps) && affine_below(
        &b.item_group,
        1,
    ) && affine_below(&b.item_index, 1) && check_port_shapes(k, b, steps) && check_output_shapes(
        k,
        b,
        steps,
    )
}

/// `event_shape_ok`, computed. Quadratic in one event's launches (the ranks of a joint step), not
/// in the plan's units.
fn check_event_shape(e: &EventData, steps: &mut u64) -> (r: bool)
    ensures
        r == event_shape_ok(e.den()),
{
    proof {
        reveal(launches_apart);
    }
    ;
    proof {
        reveal(EventData::den);
        reveal(LaunchData::den);
    }
    let ghost d = e.den().launches;
    assert(d.len() == e.launches@.len());
    if e.launches.is_empty() {
        return false;
    }
    let mut y: usize = 0;
    while y < e.launches.len()
        invariant
            y <= e.launches@.len(),
            d == e.den().launches,
            d.len() == e.launches@.len(),
            forall|x: int, z: int|
                0 <= x < z < y ==> (#[trigger] d[x]).rank != (#[trigger] d[z]).rank && d[x].device
                    != d[z].device,
        decreases e.launches@.len() - y,
    {
        proof {
            reveal(launches_apart);
        }
        ;
        proof {
            reveal(EventData::den);
            reveal(LaunchData::den);
        }
        *steps = steps.saturating_add(1);
        // Every field by name: one added later does not compile until this check has looked at it.
        let LaunchData {
            kernel: _,
            rank: r,
            device: v,
            digest: _,
            grid: _,
            block: _,
            peer: _,
            args: _,
            comm: _,
        } = &e.launches[y];
        let (ry, dy) = (*r, *v);
        assert(d[y as int] == e.launches@[y as int].den());
        let mut x: usize = 0;
        while x < y
            invariant
                x <= y < e.launches@.len(),
                d == e.den().launches,
                d.len() == e.launches@.len(),
                d[y as int].rank == RankId(ry as nat),
                d[y as int].device == DeviceId(dy as nat),
                forall|w: int|
                    0 <= w < x ==> (#[trigger] d[w]).rank != d[y as int].rank && d[w].device
                        != d[y as int].device,
            decreases y - x,
        {
            proof {
                reveal(launches_apart);
            }
            ;
            proof {
                reveal(EventData::den);
                reveal(LaunchData::den);
            }
            *steps = steps.saturating_add(1);
            let (rx, dx) = (e.launches[x].rank, e.launches[x].device);
            assert(d[x as int] == e.launches@[x as int].den());
            let same = rx == ry || dx == dy;
            if same {
                assert(!launches_apart(d));
                return false;
            }
            x += 1;
        }
        y += 1;
    }
    true
}

/// `events_ok`, computed.
pub fn check_event_shapes(k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r == events_ok(k.den()),
{
    proof {
        reveal(events_ok);
    }
    ;
    proof {
        reveal(ContractData::den);
    }
    let ghost dk = k.den();
    assert(dk.events.len() == k.events@.len());
    if k.events.is_empty() {
        return false;
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            dk == k.den(),
            forall|x: int| 0 <= x < j ==> #[trigger] event_shape_ok(dk.events[x]),
        decreases k.events@.len() - j,
    {
        proof {
            reveal(events_ok);
        }
        ;
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        assert(dk.events[j as int] == k.events@[j as int].den());
        if !check_event_shape(&k.events[j], steps) {
            assert(!event_shape_ok(dk.events[j as int]));
            return false;
        }
        j += 1;
    }
    true
}

} // verus!

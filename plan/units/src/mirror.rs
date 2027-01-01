//! The mirror clause of `binding_ok` (`mirrors_ok`): a kernel that runs on every GPU and computes
//! one value reads each input once a GPU. GPU 0's port is the ordinary one; each other GPU's port
//! is its mirror, a copy of the same value in that GPU's memory. The two-GPU sampler is such a
//! unit: the certificate allows no copies of a discrete node, so the token is one value computed on
//! both.
//!
//! Every body node has to rest on the copied port, for a value that is a fault constrains no byte
//! and its copies may differ. The value of a leaf, a weight or what a client sent, is never a
//! fault, so of a mirror that names one it is not asked: a kernel that makes two results need not
//! read every weight for both, and one that turns part of a row by its position need not read the
//! position for the rest.
//!
//! `check_mirrors` decides the clause from the contract, the binding and the graph's kinds. It
//! costs one pass over the body a mirror. What a mirror reads (its view, its lengths, its place in
//! the graph) is checked like any port's, by the unit check.
use crate::bind_graph::*;
use crate::port_points::pins_same;
use coral_graph_ir::data::*;
use coral_graph_rewrites::derived::*;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The mirror names a port at or after its own place.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_EARLIER: &'static str = "a mirror names no earlier port";

/// See `NOT_EARLIER`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OF_MIRROR: &'static str = "a mirror names a port that is itself a mirror";

/// See `NOT_EARLIER`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const MEMBERS: &'static str = "a mirror and its port have different member counts";

/// See `NOT_EARLIER`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const ZERO: &'static str = "a mirror or its port takes zeros without a read";

/// See `NOT_EARLIER`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NAMES: &'static str = "a mirror and its port name different values";

/// See `NOT_EARLIER`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_READ: &'static str =
    "a body node does not rest on the mirrored port, so its copies may differ";

/// The two names are one, the pin with them: a mirror of a pinned port finds its members in the
/// words of the port that it copies.
fn name_same(a: &TargetData, b: &TargetData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    pins_same(&a.pin, &b.pin) && a.node.base.0 == b.node.base.0 && a.node.sub == b.node.sub
        && affine_eq(&a.group, &b.group) && affine_eq(&a.index, &b.index) && affine_eq(
        &a.element,
        &b.element,
    )
}

/// Body node `bi` rests on port `q`, when every earlier one does: some operand is the port, or an
/// earlier node.
fn node_rests(k: &ContractData, bi: usize, q: u64, steps: &mut u64) -> (r: bool)
    requires
        bi < k.body@.len(),
        forall|x: int| 0 <= x < bi ==> #[trigger] body_reads(k.den(), x, q as nat),
    ensures
        r == body_reads(k.den(), bi as int, q as nat),
{
    let ghost dk = k.den();
    let args = &k.body[bi].args;
    proof {
        reveal(ContractData::den);
        reveal_with_fuel(body_reads, 2);
        assert(dk.body[bi as int] == k.body@[bi as int].den());
    }
    let mut a: usize = 0;
    while a < args.len()
        invariant
            a <= args@.len(),
            bi < dk.body.len(),
            dk == k.den(),
            args@.len() == dk.body[bi as int].args.len(),
            forall|y: int|
                0 <= y < args@.len() ==> #[trigger] dk.body[bi as int].args[y] == args@[y].den(),
            forall|x: int| 0 <= x < bi ==> #[trigger] body_reads(dk, x, q as nat),
            forall|y: int|
                0 <= y < a ==> match #[trigger] dk.body[bi as int].args[y] {
                    Operand::Input(p) => p != q,
                    Operand::Body(c) => c >= bi,
                    Operand::Carry { .. } => true,
                    Operand::Extended { init, .. } => init != q,
                },
        decreases args@.len() - a,
    {
        *steps = steps.saturating_add(1);
        let hit = match args[a] {
            OperandData::Input(p) => p == q,
            OperandData::Body(c) => c < bi as u64,
            OperandData::Carry { .. } => false,
            OperandData::Extended { init, .. } => init == q,
        };
        assert(dk.body[bi as int].args[a as int] == args@[a as int].den());
        if hit {
            proof {
                if let Operand::Body(c) = dk.body[bi as int].args[a as int] {
                    assert(body_reads(dk, c as int, q as nat));
                }
                assert(body_reads(dk, bi as int, q as nat));
            }
            return true;
        }
        a += 1;
    }
    false
}

/// The first body node that does not rest on port `q`.
fn first_apart(k: &ContractData, q: u64, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r is None ==> forall|bi: int|
            0 <= bi < k.den().body.len() ==> #[trigger] body_reads(k.den(), bi, q as nat),
{
    proof {
        reveal(ContractData::den);
    }
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len() == k.den().body.len(),
            forall|x: int| 0 <= x < bi ==> #[trigger] body_reads(k.den(), x, q as nat),
        decreases k.body@.len() - bi,
    {
        *steps = steps.saturating_add(1);
        if !node_rests(k, bi, q, steps) {
            return Some(bi);
        }
        bi += 1;
    }
    None
}

/// Whether `t` names a value of a leaf: its node is in the graph, and a weight or an input from the
/// client. Such a value is never a fault, so its copies agree whether a node reads them or not.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_names_leaf(ns: &NodesData, kinds: &Vec<OpKindData>, t: &TargetData) -> (r: bool)
    ensures
        r ==> names_leaf(ns.den(), kinds_den(kinds@), t.den()),
{
    let n = match node_at(ns, &t.node) {
        Some(n) => n,
        None => return false,
    };
    if n.op >= kinds.len() as u64 {
        return false;
    }
    assert(kinds_den(kinds@)[n.den().op] == kinds@[n.op as int].den());
    matches!(kinds[n.op as usize], OpKindData::Weight | OpKindData::ClientInput)
}

/// Why port `p` is not a mirror of port `q`, and the body node at fault if there is one.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn mirror_fault(
    ns: &NodesData,
    kinds: &Vec<OpKindData>,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    q: u64,
    steps: &mut u64,
) -> (r: Result<(), (&'static str, Vec<i64>)>)
    requires
        b.inputs@.len() == k.inputs@.len(),
        p < k.inputs@.len(),
        k.inputs@[p as int].mirror == Some(q),
    ensures
        r is Ok ==> mirror_ok(ns.den(), kinds_den(kinds@), k.den(), b.den(), p as int),
{
    if q >= p as u64 {
        return Err((NOT_EARLIER, Vec::new()));
    }
    let i = q as usize;
    let (x, y) = (&k.inputs[i], &k.inputs[p]);
    if x.mirror.is_some() {
        return Err((OF_MIRROR, Vec::new()));
    }
    if !affine_eq(&x.members, &y.members) {
        return Err((MEMBERS, Vec::new()));
    }
    if !x.zero.is_empty() || !y.zero.is_empty() {
        return Err((ZERO, Vec::new()));
    }
    if !name_same(&b.inputs[i], &b.inputs[p]) {
        return Err((NAMES, Vec::new()));
    }
    *steps = steps.saturating_add(1);
    if !check_names_leaf(ns, kinds, &b.inputs[p]) {
        if let Some(bi) = first_apart(k, q, steps) {
            return Err((NOT_READ, vec![bi as i64]));
        }
    }
    proof {
        reveal(ContractData::den);
        let (dk, db) = (k.den(), b.den());
        assert(dk.inputs[p as int] == y.den() && dk.inputs[q as int] == x.den());
        assert(db.inputs[p as int] == b.inputs@[p as int].den() && db.inputs[q as int]
            == b.inputs@[q as int].den());
    }
    Ok(())
}

/// **Every mirror port copies an earlier ordinary port** (`mirrors_ok`): the same member count, the
/// same name, no zeros, and every body node rests on the copied port, or the name is a leaf's. `ns`
/// and `kinds` are the graph's nodes and operator kinds. A refusal names the mirror's port; for
/// `NOT_READ` its value is the body node.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub fn check_mirrors(
    ns: &NodesData,
    kinds: &Vec<OpKindData>,
    k: &ContractData,
    b: &BindingData,
    at: Site,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        b.inputs@.len() == k.inputs@.len(),
    ensures
        r is Ok ==> mirrors_ok(ns.den(), kinds_den(kinds@), k.den(), b.den()),
{
    proof {
        reveal(ContractData::den);
    }
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            b.inputs@.len() == k.inputs@.len(),
            k.den().inputs.len() == k.inputs@.len(),
            forall|x: int|
                0 <= x < k.inputs@.len() ==> #[trigger] k.den().inputs[x] == k.inputs@[x].den(),
            forall|x: int|
                0 <= x < p ==> #[trigger] mirror_ok(
                    ns.den(),
                    kinds_den(kinds@),
                    k.den(),
                    b.den(),
                    x,
                ),
        decreases k.inputs@.len() - p,
    {
        *steps = steps.saturating_add(1);
        assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
        if let Some(q) = k.inputs[p].mirror {
            if let Err((cause, values)) = mirror_fault(ns, kinds, k, b, p, q, steps) {
                return Err(
                    Refusal::Failed {
                        rule: Rule::Bindings,
                        cause,
                        site: Site { port: Some(p as u64), ..at },
                        values,
                    },
                );
            }
        }
        p += 1;
    }
    Ok(())
}

} // verus!

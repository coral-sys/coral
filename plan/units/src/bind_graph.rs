//! A unit's binding against the optimized graph: each body node is a computed node of the optimized
//! graph with the same op and as many operands, and each operand follows the optimized graph's edge
//! (`execution::kernel_contract::operand_follows`): an earlier body node read at the current step,
//! the port bound to the edge's source, or a body node of the item before, read one step back,
//! whose value the port it starts from also has.
//!
//! The optimized graph comes as data (`derived::NodesData`, which `derive_expansions` computes), so
//! a lookup is one index.
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use crate::bindings::*;
use crate::carry_forms::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The optimized graph's node `n`, if the table has it.
pub fn node_at<'a>(ns: &'a NodesData, n: &NodeIdData) -> (r: Option<&'a NodeData>)
    ensures
        r is Some == ns.den().contains_key(n.den()),
        r matches Some(x) ==> x.den() == ns.den()[n.den()],
{
    if n.base.0 >= ns.expansions.len() as u64 {
        return None;
    }
    match ns.expansions[n.base.0 as usize].subs.get(n.sub) {
        Some(Some(x)) => Some(x),
        _ => None,
    }
}

// ---------------------------------------------------------------- Statements
/// `execution::kernel_contract::operand_follows`, over the node map alone.
#[verifier::opaque]
pub open spec fn operand_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    k: KernelContract,
    b: Binding,
    bi: int,
    a: int,
) -> bool {
    let gi = ns[b.body_nodes[bi]].inputs[a];
    match k.body[bi].args[a] {
        Operand::Body(c) => c < bi && gi.source == b.body_nodes[c as int] && gi.window.lo == 0
            && gi.window.hi == Some(1nat) && gi.window.pick is Each,
        Operand::Input(p) => p < k.inputs.len() && gi.source == b.inputs[p as int].node,
        Operand::Carry { init, body, cont } => carry_follows(gi, k, b, init, body, cont),
        Operand::Extended { .. } => extended_follows(gi, k, b, bi, k.body[bi].args[a]),
    }
}

/// Body node `bi` is a computed node of the optimized graph with the kernel's op and operands.
#[verifier::opaque]
pub open spec fn body_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
    bi: int,
) -> bool {
    let n = b.body_nodes[bi];
    &&& ns.contains_key(n)
    &&& ns[n].op == k.body[bi].op
    &&& kinds.contains_key(k.body[bi].op)
    &&& (kinds[k.body[bi].op] is Continuous || kinds[k.body[bi].op] is Discrete)
    &&& ns[n].inputs.len() == k.body[bi].args.len()
    &&& forall|a: int| 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_ok(ns, k, b, bi, a)
}

#[verifier::opaque]
pub open spec fn graph_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
) -> bool {
    forall|bi: int| 0 <= bi < k.body.len() ==> #[trigger] body_ok(ns, kinds, k, b, bi)
}

/// Operands follow the optimized graph's edges, in `binding_ok`'s own form (its other clauses about
/// body nodes are `body_ok`'s).
pub proof fn lemma_graph_ok(g: OperatorGraph, k: KernelContract, b: Binding)
    requires
        graph_ok(g.nodes, g.kinds, k, b),
    ensures
        forall|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_follows(
                g,
                k,
                b,
                bi,
                a,
            ),
{
    reveal(operand_follows);
    reveal(body_ok);
    reveal(graph_ok);
    reveal(operand_ok);
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        g,
        k,
        b,
        bi,
        a,
    ) by {
        assert(body_ok(g.nodes, g.kinds, k, b, bi));
        assert(operand_ok(g.nodes, k, b, bi, a));
    }
}

/// The operand is the value of body node `bi`, of this item or of one before.
closed spec fn reads_node(a: Operand, bi: nat) -> bool {
    match a {
        Operand::Body(c) => c == bi,
        Operand::Carry { body, .. } => body == bi,
        Operand::Extended { body, .. } => body == bi,
        Operand::Input(_) => false,
    }
}

/// A body node of the contract reads body node `bi`.
closed spec fn read_inside(k: KernelContract, bi: nat) -> bool {
    exists|c: int, a: int|
        0 <= c < k.body.len() && 0 <= a < k.body[c].args.len() && #[trigger] reads_node(
            k.body[c].args[a],
            bi,
        )
}

/// Body node `bi` makes no choice, or an output of the contract is its own value: of every item, if
/// another body node reads the choice.
closed spec fn choice_shown(kinds: IMap<OpId, OpKind>, k: KernelContract, bi: int) -> bool {
    kinds[k.body[bi].op] is Discrete ==> exists|o: int|
        0 <= o < k.outputs.len() && (#[trigger] k.outputs[o]).source == Operand::Body(bi as nat)
            && (k.outputs[o].live.len() == 0 || !read_inside(k, bi as nat))
}

/// **Every choice that the contract's body makes is one of its outputs** (a sampled word, the
/// experts that a router takes): so whoever reads the choice, another unit or another GPU, reads
/// the one that was made. A choice inside a sum that alone is stored would hide behind it. So would
/// the choice of an item that leaves the output out (`live`) while the sum of that item is made
/// with it: where the contract itself reads the choice, every item stores it. An output that some
/// items leave out counts only for a choice that no body node reads, such as a word: those items
/// say nothing of theirs.
#[verifier::opaque]
pub closed spec fn choices_shown(kinds: IMap<OpId, OpKind>, k: KernelContract) -> bool {
    forall|bi: int| 0 <= bi < k.body.len() ==> #[trigger] choice_shown(kinds, k, bi)
}

// ---------------------------------------------------------------- Executable
// verus-lint: allow(no-new-open-spec): a map compared whole
pub open spec fn kinds_den(ks: Seq<OpKindData>) -> IMap<OpId, OpKind> {
    IMap::new(|o: OpId| o.0 < ks.len(), |o: OpId| ks[o.0 as int].den())
}

/// `operand_ok` at operand `a` of body node `bi`, whose optimized-graph node is `n`.
fn check_operand(
    k: &ContractData,
    b: &BindingData,
    bi: usize,
    a: usize,
    n: &NodeData,
    ns: Ghost<IMap<GraphNodeId, GraphNode>>,
) -> (r: bool)
    requires
        b.body_nodes@.len() == k.body@.len(),
        b.inputs@.len() == k.inputs@.len(),
        bi < k.body@.len(),
        a < k.body@[bi as int].args@.len(),
        n.inputs@.len() == k.body@[bi as int].args@.len(),
        n.den() == ns@[b.den().body_nodes[bi as int]],
    ensures
        r ==> operand_ok(ns@, k.den(), b.den(), bi as int, a as int),
{
    proof {
        reveal(operand_follows);
    }
    proof {
        reveal(operand_ok);
    }
    proof {
        reveal(ContractData::den);
    }
    let ghost (dk, db) = (k.den(), b.den());
    let gi = &n.inputs[a];
    assert(ns@[db.body_nodes[bi as int]].inputs[a as int] == gi.den());
    assert(dk.body[bi as int] == k.body@[bi as int].den());
    assert(dk.body[bi as int].args[a as int] == k.body@[bi as int].args@[a as int].den());
    match k.body[bi].args[a] {
        OperandData::Body(c) => {
            if c >= bi as u64 {
                return false;
            }
            assert(db.body_nodes[c as int] == b.body_nodes@[c as int].den());
            let now = gi.lo == 0 && (match gi.hi {
                Some(h) => h == 1,
                None => false,
            });
            now && gi.pick.is_each() && node_eq(&gi.source, &b.body_nodes[c as usize])
        },
        OperandData::Input(p) => {
            if p >= k.inputs.len() as u64 {
                return false;
            }
            assert(db.inputs[p as int] == b.inputs@[p as int].den());
            node_eq(&gi.source, &b.inputs[p as usize].node)
        },
        OperandData::Carry { init, body, .. } => {
            if init >= k.inputs.len() as u64 || body >= k.body.len() as u64 || !check_carry(
                k,
                &k.body[bi].args[a],
            ) {
                return false;
            }
            proof {
                reveal(carry_ok);
                reveal(carry_follows);
            }
            assert(db.inputs[init as int] == b.inputs@[init as int].den());
            assert(db.body_nodes[body as int] == b.body_nodes@[body as int].den());
            let back = gi.lo == 1 && (match gi.hi {
                Some(h) => h == 2,
                None => false,
            });
            back && gi.pick.is_each() && node_eq(&gi.source, &b.body_nodes[body as usize])
                && node_eq(&gi.source, &b.inputs[init as usize].node)
        },
        OperandData::Extended { init, body, ref own, .. } => {
            if init >= k.inputs.len() as u64 || body >= bi as u64 || !check_carry(
                k,
                &k.body[bi].args[a],
            ) {
                return false;
            }
            proof {
                reveal(carry_ok);
                reveal(extended_follows);
            }
            assert(db.inputs[init as int] == b.inputs@[init as int].den());
            assert(db.body_nodes[body as int] == b.body_nodes@[body as int].den());
            let steps = match gi.pick {
                PickData::Each => own.every == 1,
                PickData::Group => gi.lo == 0 && own.every == 1,
                PickData::Ends(block) => block >= 1 && own.every == block,
            };
            steps && node_eq(&gi.source, &b.body_nodes[body as usize]) && node_eq(
                &gi.source,
                &b.inputs[init as usize].node,
            )
        },
    }
}

/// `body_ok` at body node `bi`.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_body_node(
    ns: &NodesData,
    kinds: &Vec<OpKindData>,
    k: &ContractData,
    b: &BindingData,
    bi: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        b.body_nodes@.len() == k.body@.len(),
        b.inputs@.len() == k.inputs@.len(),
        bi < k.body@.len(),
    ensures
        r ==> body_ok(ns.den(), kinds_den(kinds@), k.den(), b.den(), bi as int),
{
    proof {
        reveal(body_ok);
    }
    proof {
        reveal(ContractData::den);
    }
    let ghost (dk, db) = (k.den(), b.den());
    let kb = &k.body[bi];
    assert(db.body_nodes[bi as int] == b.body_nodes@[bi as int].den());
    assert(dk.body[bi as int] == kb.den());
    let n = match node_at(ns, &b.body_nodes[bi]) {
        Some(n) => n,
        None => return false,
    };
    if n.op != kb.op || kb.op >= kinds.len() as u64 {
        return false;
    }
    assert(kinds_den(kinds@)[dk.body[bi as int].op] == kinds@[kb.op as int].den());
    match kinds[kb.op as usize] {
        OpKindData::Continuous | OpKindData::Discrete => {},
        _ => return false,
    }
    assert(n.den().inputs.len() == n.inputs@.len() && dk.body[bi as int].args.len()
        == kb.args@.len());
    if n.inputs.len() != kb.args.len() {
        return false;
    }
    let mut a: usize = 0;
    while a < kb.args.len()
        invariant
            a <= kb.args@.len(),
            b.body_nodes@.len() == k.body@.len(),
            b.inputs@.len() == k.inputs@.len(),
            bi < k.body@.len(),
            *kb == k.body@[bi as int],
            n.inputs@.len() == kb.args@.len(),
            n.den() == ns.den()[b.den().body_nodes[bi as int]],
            dk == k.den(),
            db == b.den(),
            dk.body[bi as int].args.len() == kb.args@.len(),
            forall|x: int| 0 <= x < a ==> #[trigger] operand_ok(ns.den(), dk, db, bi as int, x),
        decreases kb.args@.len() - a,
    {
        proof {
            reveal(body_ok);
        }
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        if !check_operand(k, b, bi, a, n, Ghost(ns.den())) {
            return false;
        }
        a += 1;
    }
    true
}

/// Whether a body node of `k` reads body node `bi`. A `false` is proved.
fn is_read(k: &ContractData, bi: usize, steps: &mut u64) -> (r: bool)
    ensures
        !r ==> !read_inside(k.den(), bi as nat),
{
    proof {
        reveal(ContractData::den);
    }
    let mut c: usize = 0;
    while c < k.body.len()
        invariant
            c <= k.body@.len(),
            k.den().body.len() == k.body@.len(),
            forall|x: int|
                0 <= x < k.body@.len() ==> (#[trigger] k.den().body[x]) == k.body@[x].den(),
            forall|x: int, a: int|
                0 <= x < c && 0 <= a < k.den().body[x].args.len() ==> !#[trigger] reads_node(
                    k.den().body[x].args[a],
                    bi as nat,
                ),
        decreases k.body@.len() - c,
    {
        let args = &k.body[c].args;
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len(),
                0 <= c < k.body@.len(),
                args@ == k.body@[c as int].args@,
                k.den().body[c as int].args == args@.map_values(|o: OperandData| o.den()),
                forall|b: int|
                    0 <= b < a ==> !#[trigger] reads_node(
                        k.den().body[c as int].args[b],
                        bi as nat,
                    ),
            decreases args@.len() - a,
        {
            *steps = steps.saturating_add(1);
            assert(k.den().body[c as int].args[a as int] == args@[a as int].den());
            let reads = match &args[a] {
                OperandData::Body(b) => *b == bi as u64,
                OperandData::Carry { body, .. } => *body == bi as u64,
                OperandData::Extended { body, .. } => *body == bi as u64,
                OperandData::Input(_) => false,
            };
            if reads {
                return true;
            }
            a += 1;
        }
        c += 1;
    }
    false
}

/// Whether an output of `k` is body node `bi`'s own value, and with `whole` one that every item
/// stores.
fn is_output(k: &ContractData, bi: usize, whole: bool, steps: &mut u64) -> (r: bool)
    ensures
        r ==> exists|o: int|
            0 <= o < k.den().outputs.len() && (#[trigger] k.den().outputs[o]).source
                == Operand::Body(bi as nat) && (whole ==> k.den().outputs[o].live.len() == 0),
{
    proof {
        reveal(ContractData::den);
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
        decreases k.outputs@.len() - o,
    {
        *steps = steps.saturating_add(1);
        if let OperandData::Body(c) = k.outputs[o].source {
            if c == bi as u64 && (!whole || k.outputs[o].live.is_empty()) {
                proof {
                    reveal(ContractData::den);
                    assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
                }
                return true;
            }
        }
        o += 1;
    }
    false
}

/// `choices_shown`, soundly.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub fn check_choices_shown(kinds: &Vec<OpKindData>, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> choices_shown(kinds_den(kinds@), k.den()),
{
    proof {
        reveal(choices_shown);
        reveal(ContractData::den);
    }
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len(),
            k.den().body.len() == k.body@.len(),
            forall|x: int|
                0 <= x < k.body@.len() ==> (#[trigger] k.den().body[x]) == k.body@[x].den(),
            forall|x: int| 0 <= x < bi ==> #[trigger] choice_shown(kinds_den(kinds@), k.den(), x),
        decreases k.body@.len() - bi,
    {
        let op = k.body[bi].op;
        if op >= kinds.len() as u64 {
            return false;
        }
        assert(k.den().body[bi as int].op == OpId(op as nat));
        assert(kinds_den(kinds@)[OpId(op as nat)] == kinds@[op as int].den());
        if matches!(kinds[op as usize], OpKindData::Discrete) {
            let read = is_read(k, bi, steps);
            if !is_output(k, bi, read, steps) {
                return false;
            }
        }
        assert(choice_shown(kinds_den(kinds@), k.den(), bi as int));
        bi += 1;
    }
    true
}

/// `graph_ok`, soundly, for a binding whose lists have the contract's lengths
/// (`check_binding_shape`).
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub fn check_graph_binding(
    ns: &NodesData,
    kinds: &Vec<OpKindData>,
    k: &ContractData,
    b: &BindingData,
    steps: &mut u64,
) -> (r: bool)
    requires
        b.body_nodes@.len() == k.body@.len(),
        b.inputs@.len() == k.inputs@.len(),
    ensures
        r ==> graph_ok(ns.den(), kinds_den(kinds@), k.den(), b.den()),
{
    proof {
        reveal(graph_ok);
    }
    proof {
        reveal(ContractData::den);
    }
    let ghost (dk, db) = (k.den(), b.den());
    assert(dk.body.len() == k.body@.len());
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len(),
            b.body_nodes@.len() == k.body@.len(),
            b.inputs@.len() == k.inputs@.len(),
            dk == k.den(),
            db == b.den(),
            dk.body.len() == k.body@.len(),
            forall|x: int|
                0 <= x < bi ==> #[trigger] body_ok(ns.den(), kinds_den(kinds@), dk, db, x),
        decreases k.body@.len() - bi,
    {
        proof {
            reveal(graph_ok);
        }
        proof {
            reveal(ContractData::den);
        }
        *steps = steps.saturating_add(1);
        if !check_body_node(ns, kinds, k, b, bi, steps) {
            return false;
        }
        bi += 1;
    }
    true
}

} // verus!

//! A unit with one atomic event, one body node and any number of outputs of it: a joint collective
//! (one output a rank) or a plain kernel (one output). `lemma_joint_binding` proves its
//! `binding_ok` once, from facts about each view and each name (`joint_ok`).
//!
//! Every port has one member an item and every output stores the one body value whole. The item
//! count and the views may read index words, if no write of the unit touches one (`joint_frame`).
#[cfg(verus_keep_ghost)]
use crate::local::{
    one_member, points_within, row_covered, target_no_index_words, view_flat, view_shaped,
};
#[cfg(verus_keep_ghost)]
use crate::unit::{lemma_aff_without_words, lemma_lin_const};
#[cfg(verus_keep_ghost)]
use crate::plain::*;
use crate::binding_clauses::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

/// The kernel: `items` items (a parameter, or a word an earlier unit wrote), under the integer
/// facts `int_pre` (for example that the word fits the buffers), each computing `op` over one
/// member of every view of `ins`, `len` elements, into every view of `outs`.
pub struct Joint {
    pub launches: Seq<Launch>,
    pub op: OpId,
    pub items: Affine,
    pub len: Linear,
    pub int_pre: Seq<MemAssert>,
    pub ins: Seq<View>,
    pub outs: Seq<View>,
    /// Bytes the kernel also reads and writes that carry no value of the model (listed for the
    /// footprint only; nothing is claimed about what they hold).
    pub side_reads: Seq<View>,
    pub side_writes: Seq<View>,
}

/// Its names: the body value's node and item key, and each port's.
pub struct JointNames {
    pub ins: Seq<TargetName>,
    pub out: TargetName,
}

/// Opaque: `lemma_joint_contract` states its fields.
#[verifier::opaque]
pub open spec fn joint_contract(l: Joint) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: l.launches,
                preds: seq![],
                reads: l.ins + l.side_reads,
                writes: l.outs + l.side_writes,
                int_pre: l.int_pre,
                int_post: seq![],
            },
        ],
        items: l.items,
        inputs: Seq::new(l.ins.len(), |p: int| port(l.ins[p], one_member())),
        body: seq![
            BodyNode {
                op: l.op,
                args: Seq::new(l.ins.len(), |p: int| Operand::Input(p as nat)),
                len: aff(l.len, seq![]),
            },
        ],
        outputs: Seq::new(l.outs.len(), |o: int| out(l.outs[o], Operand::Body(0))),
    }
}

pub proof fn lemma_joint_contract(l: Joint)
    ensures
        joint_contract(l).events.len() == 1,
        joint_contract(l).events[0].int_pre == l.int_pre,
        joint_contract(l).events[0].writes == l.outs + l.side_writes,
        joint_contract(l).events[0].reads == l.ins + l.side_reads,
        joint_contract(l).events[0].preds.len() == 0,
        joint_contract(l).items == l.items,
        joint_contract(l).inputs.len() == l.ins.len(),
        joint_contract(l).body.len() == 1,
        joint_contract(l).body[0].op == l.op,
        joint_contract(l).body[0].len == aff(l.len, seq![]),
        joint_contract(l).body[0].args.len() == l.ins.len(),
        joint_contract(l).outputs.len() == l.outs.len(),
        plain_ports(joint_contract(l)),
{
    lemma_no_pin();
    reveal(joint_contract);
}

/// Port `p` reads view `p`, and is operand `p`.
pub proof fn lemma_joint_port(l: Joint, p: int)
    requires
        0 <= p < l.ins.len(),
    ensures
        joint_contract(l).inputs[p].view == l.ins[p],
        joint_contract(l).inputs[p].members == one_member(),
        joint_contract(l).inputs[p].mirror is None,
        joint_contract(l).inputs[p].pin.get() is None,
        joint_contract(l).body[0].args[p] == Operand::Input(p as nat),
{
    lemma_no_pin();
    reveal(joint_contract);
}

/// Output `o` stores the body value through view `o`.
pub proof fn lemma_joint_output(l: Joint, o: int)
    requires
        0 <= o < l.outs.len(),
    ensures
        joint_contract(l).outputs[o].view == l.outs[o],
        joint_contract(l).outputs[o].source == Operand::Body(0),
        joint_contract(l).outputs[o].live.len() == 0,
        joint_contract(l).outputs[o].pin.get() is None,
        joint_contract(l).outputs[o] == out(l.outs[o], Operand::Body(0)),
{
    lemma_no_pin();
    reveal(joint_contract);
}

/// The binding with `n` outputs. Opaque: `lemma_joint_bound` states its fields.
#[verifier::opaque]
pub open spec fn joint_binding(ln: JointNames, n: nat) -> Binding {
    Binding {
        body_nodes: seq![ln.out.node],
        item_group: ln.out.group,
        item_index: ln.out.index,
        inputs: ln.ins,
        outputs: Seq::new(n, |o: int| ln.out),
    }
}

pub proof fn lemma_joint_bound(ln: JointNames, n: nat)
    ensures
        joint_binding(ln, n).body_nodes == seq![ln.out.node],
        joint_binding(ln, n).item_group == ln.out.group,
        joint_binding(ln, n).item_index == ln.out.index,
        joint_binding(ln, n).inputs == ln.ins,
        joint_binding(ln, n).outputs == Seq::new(n, |o: int| ln.out),
{
    reveal(joint_binding);
}

// ---------------------------------------------------------------- What an instance shows
/// The graph's node is the kernel's op, reading the ports' nodes in order, through well-shaped
/// views.
pub open spec fn joint_node(g: OperatorGraph, l: Joint, ln: JointNames) -> bool {
    &&& ln.ins.len() == l.ins.len()
    &&& g.padding.pad is None
    &&& g.nodes.contains_key(ln.out.node)
    &&& g.nodes[ln.out.node].op == l.op
    &&& g.kinds.contains_key(l.op) && (g.kinds[l.op] is Continuous || g.kinds[l.op] is Discrete)
    &&& g.nodes[ln.out.node].inputs.len() == l.ins.len()
    &&& forall|p: int|
        0 <= p < ln.ins.len() ==> g.nodes[ln.out.node].inputs[p].source == (
        #[trigger] ln.ins[p]).node && ln.ins[p].element == elem_affine()
            && ln.ins[p].pin.get() is None
    &&& ln.out.pin.get() is None
    &&& forall|p: int| 0 <= p < l.ins.len() ==> view_flat(#[trigger] l.ins[p])
    &&& forall|o: int| 0 <= o < l.outs.len() ==> view_shaped(#[trigger] l.outs[o])
    &&& ln.out.element == elem_affine()
    &&& affine_dims_below(ln.out.group, 1) && affine_dims_below(ln.out.index, 1)
}

/// View `v`'s one member of item `i` is `n` elements, each with a point.
pub open spec fn joint_stored(args: Args, m: Mem, v: View, i: int, n: nat) -> bool {
    member_len(args, v, i, 0) == n && member_len_defined(args, v, i, 0) && row_covered(
        m,
        args,
        v,
        i,
    )
}

/// Item `i` names a value of the graph, `len` elements long, and every output stores it whole.
/// Opaque: `lemma_ok_item` states it in the contract's terms.
#[verifier::opaque]
pub open spec fn joint_item(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
) -> bool {
    match item_step(m, args, names, joint_binding(ln, l.outs.len()), i) {
        Some(s) => {
            let id = ValueId { step: s, node: ln.out.node };
            &&& instantiated(w.operator_graph, w.step_graph, id)
            &&& eval_linear(args, seq![i], l.len) == Some((w.operator_graph.lens)(id) as int)
            &&& forall|o: int|
                0 <= o < l.outs.len() ==> joint_stored(
                    args,
                    m,
                    #[trigger] l.outs[o],
                    i,
                    (w.operator_graph.lens)(id),
                )
        },
        None => false,
    }
}

/// Port `p` of item `i` reads the one value of the graph input's window, whole. Opaque:
/// `lemma_ok_port` states it in the contract's terms.
#[verifier::opaque]
pub open spec fn joint_port(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    i: int,
) -> bool {
    match item_step(m, args, names, joint_binding(ln, l.outs.len()), i) {
        Some(s) => {
            let ws = window_steps(
                w.step_graph,
                s,
                w.operator_graph.nodes[ln.out.node].inputs[p].window,
            );
            let id = ValueId { step: ws[0], node: ln.ins[p].node };
            &&& ws.len() == 1
            &&& member_id(m, args, names, ln.ins[p], i, 0) == Some(id)
            &&& member_len(args, l.ins[p], i, 0) == (w.operator_graph.lens)(id)
            &&& 0 < (w.operator_graph.lens)(id)
            &&& member_len_defined(args, l.ins[p], i, 0)
            &&& row_covered(m, args, l.ins[p], i)
        },
        None => false,
    }
}

/// View `v` owns distinct bytes, all defined, at points of `b` items only.
pub open spec fn joint_owned(args: Args, m: Mem, v: View, b: nat) -> bool {
    points_within(m, args, v, b) && view_injective(m, args, v) && view_defined(m, args, v)
}

/// The kernel runs `b` items, and each output owns its bytes, apart from every other output's.
pub open spec fn joint_out(l: Joint, args: Args, m: Mem, b: nat) -> bool {
    &&& eval_affine(m, args, Seq::empty(), l.items) == Some(b as int)
    &&& forall|o: int| 0 <= o < l.outs.len() ==> joint_owned(args, m, #[trigger] l.outs[o], b)
    &&& forall|o1: int, o2: int|
        0 <= o1 < l.outs.len() && 0 <= o2 < l.outs.len() && o1 != o2 ==> views_separate(
            m,
            args,
            #[trigger] l.outs[o1],
            #[trigger] l.outs[o2],
        )
}

/// Everything `binding_ok` needs of an instance with `b` items. Opaque: `lemma_joint_intro` builds
/// it.
#[verifier::opaque]
pub open spec fn joint_ok(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
) -> bool {
    &&& joint_node(w.operator_graph, l, ln)
    &&& joint_out(l, args, m, b)
    &&& forall|i: int| 0 <= i < b ==> #[trigger] joint_item(w, l, ln, args, names, m, i)
    &&& forall|p: int, i: int|
        0 <= p < l.ins.len() && 0 <= i < b ==> #[trigger] joint_port(w, l, ln, args, names, m, p, i)
    &&& forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 ==> #[trigger] item_step(
            m,
            args,
            names,
            joint_binding(ln, l.outs.len()),
            i1,
        ) != #[trigger] item_step(m, args, names, joint_binding(ln, l.outs.len()), i2)
}

proof fn lemma_joint_counts(m: Mem, args: Args, l: Joint, b: nat)
    requires
        joint_out(l, args, m, b),
    ensures
        item_count(m, args, joint_contract(l)) == b,
        eval_affine(m, args, Seq::empty(), joint_contract(l).items) == Some(b as int),
{
    lemma_joint_contract(l);
}

proof fn lemma_joint_members(m: Mem, args: Args, l: Joint, p: int, i: int)
    requires
        0 <= p < l.ins.len(),
    ensures
        member_count(m, args, joint_contract(l).inputs[p], i) == 1,
        members_defined(m, args, joint_contract(l).inputs[p], i),
{
    lemma_joint_port(l, p);
    lemma_lin_const(args, seq![i], 1);
    lemma_aff_without_words(m, args, seq![i], lin(1, seq![]));
}

/// Builds `joint_port` from the port's one window step `s0`.
pub proof fn lemma_joint_port_intro(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    i: int,
    s: StepId,
    s0: StepId,
)
    requires
        item_step(m, args, names, joint_binding(ln, l.outs.len()), i) == Some(s),
        window_steps(w.step_graph, s, w.operator_graph.nodes[ln.out.node].inputs[p].window) == seq![
            s0,
        ],
        member_id(m, args, names, ln.ins[p], i, 0) == Some(
            ValueId { step: s0, node: ln.ins[p].node },
        ),
        member_len(args, l.ins[p], i, 0) == (w.operator_graph.lens)(
            ValueId { step: s0, node: ln.ins[p].node },
        ),
        0 < (w.operator_graph.lens)(ValueId { step: s0, node: ln.ins[p].node }),
        member_len_defined(args, l.ins[p], i, 0),
        row_covered(m, args, l.ins[p], i),
    ensures
        joint_port(w, l, ln, args, names, m, p, i),
{
    reveal(joint_port);
}

/// Builds `joint_ok` from its parts.
pub proof fn lemma_joint_intro(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_node(w.operator_graph, l, ln),
        joint_out(l, args, m, b),
        forall|i: int| 0 <= i < b ==> #[trigger] joint_item(w, l, ln, args, names, m, i),
        forall|p: int, i: int|
            0 <= p < l.ins.len() && 0 <= i < b ==> #[trigger] joint_port(
                w,
                l,
                ln,
                args,
                names,
                m,
                p,
                i,
            ),
        forall|i1: int, i2: int|
            0 <= i1 < b && 0 <= i2 < b && i1 != i2 ==> #[trigger] item_step(
                m,
                args,
                names,
                joint_binding(ln, l.outs.len()),
                i1,
            ) != #[trigger] item_step(m, args, names, joint_binding(ln, l.outs.len()), i2),
    ensures
        joint_ok(w, l, ln, args, names, m, b),
{
    reveal(joint_ok);
}

proof fn lemma_ok_parts(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        joint_node(w.operator_graph, l, ln),
        joint_out(l, args, m, b),
{
    reveal(joint_ok);
}

/// The contract's item count is `b`.
proof fn lemma_ok_count(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        item_count(m, args, joint_contract(l)) == b,
        eval_affine(m, args, Seq::empty(), joint_contract(l).items) == Some(b as int),
{
    lemma_ok_parts(w, l, ln, args, names, m, b);
    lemma_joint_counts(m, args, l, b);
    lemma_joint_contract(l);
}

proof fn lemma_ok_distinct(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i1: int,
    i2: int,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
        0 <= i1 < b,
        0 <= i2 < b,
        i1 != i2,
    ensures
        item_step(m, args, names, joint_binding(ln, l.outs.len()), i1) != item_step(
            m,
            args,
            names,
            joint_binding(ln, l.outs.len()),
            i2,
        ),
{
    reveal(joint_ok);
}

/// Item `i`'s value in the contract's terms: a value of the graph, as long as the body declares.
proof fn lemma_ok_item(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i: int,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
        0 <= i < b,
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            let id = body_value_id(m, args, names, bd, i, 0).unwrap();
            &&& body_value_id(m, args, names, bd, i, 0) == Some(id)
            &&& instantiated(w.operator_graph, w.step_graph, id)
            &&& body_len(m, args, k, i, 0) == Some((w.operator_graph.lens)(id) as int)
        }),
{
    assert(joint_item(w, l, ln, args, names, m, i)) by {
        reveal(joint_ok);
    }
    reveal(joint_item);
    lemma_joint_contract(l);
    lemma_joint_bound(ln, l.outs.len());
    lemma_aff_without_words(m, args, seq![i], l.len);
}

/// Output `o`'s one member of item `i`, in the contract's terms: the item's value, whole.
proof fn lemma_ok_out(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    o: int,
    i: int,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
        0 <= o < l.outs.len(),
        0 <= i < b,
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            let id = body_value_id(m, args, names, bd, i, 0).unwrap();
            &&& output_member_ids(m, args, names, k, bd, o, i) == seq![Some(id)]
            &&& member_len(args, k.outputs[o].view, i, 0) == (w.operator_graph.lens)(id)
            &&& member_len_defined(args, k.outputs[o].view, i, 0)
            &&& row_covered(m, args, k.outputs[o].view, i)
        }),
{
    assert(joint_item(w, l, ln, args, names, m, i)) by {
        reveal(joint_ok);
    }
    reveal(joint_item);
    lemma_joint_output(l, o);
    lemma_joint_bound(ln, l.outs.len());
}

/// Port `p`'s one member for item `i`, in the contract's terms: a whole value.
proof fn lemma_ok_port(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    p: int,
    i: int,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
        0 <= p < l.ins.len(),
        0 <= i < b,
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            let id = member_id(m, args, names, bd.inputs[p], i, 0).unwrap();
            &&& member_count(m, args, k.inputs[p], i) == 1
            &&& members_defined(m, args, k.inputs[p], i)
            &&& member_id(m, args, names, bd.inputs[p], i, 0) == Some(id)
            &&& member_len(args, k.inputs[p].view, i, 0) == (w.operator_graph.lens)(id)
            &&& 0 < (w.operator_graph.lens)(id)
            &&& member_len_defined(args, k.inputs[p].view, i, 0)
            &&& row_covered(m, args, k.inputs[p].view, i)
        }),
{
    assert(joint_port(w, l, ln, args, names, m, p, i)) by {
        reveal(joint_ok);
    }
    reveal(joint_port);
    lemma_joint_bound(ln, l.outs.len());
    lemma_joint_members(m, args, l, p, i);
    lemma_joint_port(l, p);
}

// ---------------------------------------------------------------- binding_ok's clauses, as it
// states them
/// The clauses over the graph.
proof fn lemma_joint_graph(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        ({
            let (k, b) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            &&& b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len()
                && b.outputs.len() == k.outputs.len()
            &&& b.body_nodes.no_duplicates()
            &&& affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1)
            &&& forall|bi: int|
                0 <= bi < k.body.len() ==> {
                    &&& w.operator_graph.nodes.contains_key(#[trigger] b.body_nodes[bi])
                    &&& w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op
                    &&& w.operator_graph.kinds.contains_key(k.body[bi].op)
                    &&& (w.operator_graph.kinds[k.body[bi].op] is Continuous
                        || w.operator_graph.kinds[k.body[bi].op] is Discrete)
                    &&& w.operator_graph.nodes[b.body_nodes[bi]].inputs.len()
                        == k.body[bi].args.len()
                }
            &&& forall|bi: int, a: int|
                0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
                    ==> #[trigger] operand_follows(w.operator_graph, k, b, bi, a)
            &&& forall|p: int|
                0 <= p < k.inputs.len() ==> #[trigger] b.inputs[p].element == elem_affine()
            &&& forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o)
        }),
{
    reveal(operand_follows);
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_ok_parts(w, l, ln, args, names, m, b);
    lemma_joint_contract(l);
    lemma_joint_bound(ln, l.outs.len());
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        w.operator_graph,
        k,
        bd,
        bi,
        a,
    ) by {
        lemma_joint_port(l, a);
        assert(ln.ins[a].element == elem_affine());
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] output_follows(k, bd, o) by {
        lemma_joint_output(l, o);
    }
}

/// Port `a`'s one member for item `i` is the one step of the graph input's window.
proof fn lemma_ok_window(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i: int,
    a: int,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
        0 <= a < l.ins.len(),
        0 <= i < b,
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            let s = item_step(m, args, names, bd, i).unwrap();
            let gi = w.operator_graph.nodes[bd.body_nodes[0]].inputs[a];
            let ws = window_steps(w.step_graph, s, gi.window);
            &&& item_step(m, args, names, bd, i) == Some(s)
            &&& k.body[0].args[a] == Operand::Input(a as nat)
            &&& ws.len() == 1
            &&& member_id(m, args, names, bd.inputs[a], i, 0) == Some(
                ValueId { step: ws[0], node: gi.source },
            )
        }),
{
    lemma_ok_parts(w, l, ln, args, names, m, b);
    assert(w.operator_graph.nodes[ln.out.node].inputs[a].source == ln.ins[a].node) by {
        assert(ln.ins[a].element == elem_affine());
    }
    assert(joint_port(w, l, ln, args, names, m, a, i)) by {
        reveal(joint_ok);
    }
    reveal(joint_port);
    lemma_joint_bound(ln, l.outs.len());
    lemma_joint_port(l, a);
}

/// Operand `a` of item `i` is exactly the graph input's window.
// verus-lint: allow(spinoff-prover-cap): rlimit 1434k -> 334k with the spinoff; without its hides it costs 1705k
#[verifier::spinoff_prover]
proof fn lemma_joint_exact(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i: int,
    a: int,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
        0 <= a < l.ins.len(),
        0 <= i < b,
    ensures
        members_exact(
            w,
            joint_contract(l),
            joint_binding(ln, l.outs.len()),
            args,
            names,
            m,
            i,
            0,
            a,
        ),
{
    hide(window_steps);
    hide(member_count);
    hide(member_id);
    hide(item_step);
    lemma_ok_window(w, l, ln, args, names, m, b, i, a);
    lemma_joint_members(m, args, l, a, i);
}

/// The clauses over items.
proof fn lemma_joint_items(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            &&& forall|i: int, bi: int, a: int|
                0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
                    < k.body[bi].args.len() ==> #[trigger] members_exact(
                    w,
                    k,
                    bd,
                    args,
                    names,
                    m,
                    i,
                    bi,
                    a,
                )
            &&& forall|i: int, bi: int|
                #![trigger body_value_id(m, args, names, bd, i, bi)]
                0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() ==> match body_value_id(
                    m,
                    args,
                    names,
                    bd,
                    i,
                    bi,
                ) {
                    Some(id) => instantiated(w.operator_graph, w.step_graph, id),
                    None => false,
                }
            &&& forall|i1: int, i2: int|
                0 <= i1 < item_count(m, args, k) && 0 <= i2 < item_count(m, args, k) && i1 != i2
                    ==> #[trigger] item_step(m, args, names, bd, i1) != #[trigger] item_step(
                    m,
                    args,
                    names,
                    bd,
                    i2,
                )
        }),
{
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    assert forall|i: int, bi: int, a: int|
        0 <= i < b && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] members_exact(
        w,
        k,
        bd,
        args,
        names,
        m,
        i,
        bi,
        a,
    ) by {
        lemma_joint_exact(w, l, ln, args, names, m, b, i, a);
    }
    assert forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, bd, i, bi)]
        0 <= i < b && 0 <= bi < k.body.len() implies match body_value_id(
        m,
        args,
        names,
        bd,
        i,
        bi,
    ) {
        Some(id) => instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    } by {
        lemma_ok_item(w, l, ln, args, names, m, b, i);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(m, args, names, bd, i1)
        != #[trigger] item_step(m, args, names, bd, i2) by {
        lemma_ok_distinct(w, l, ln, args, names, m, b, i1, i2);
    }
}

/// Each port has its one member.
proof fn lemma_joint_defined_members(m: Mem, args: Args, l: Joint, b: nat)
    ensures
        forall|i: int, p: int|
            0 <= i < b && 0 <= p < joint_contract(l).inputs.len() ==> #[trigger] members_defined(
                m,
                args,
                joint_contract(l).inputs[p],
                i,
            ),
{
    lemma_joint_contract(l);
    assert forall|i: int, p: int|
        0 <= i < b && 0 <= p < joint_contract(l).inputs.len() implies #[trigger] members_defined(
        m,
        args,
        joint_contract(l).inputs[p],
        i,
    ) by {
        lemma_joint_members(m, args, l, p, i);
    }
}

/// Each port's member has a defined length.
proof fn lemma_joint_defined_lens(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        forall|i: int, p: int, j: int|
            0 <= i < b && 0 <= p < joint_contract(l).inputs.len() && 0 <= j < member_count(
                m,
                args,
                joint_contract(l).inputs[p],
                i,
            ) ==> #[trigger] member_len_defined(args, joint_contract(l).inputs[p].view, i, j),
{
    lemma_joint_contract(l);
    assert forall|i: int, p: int, j: int|
        0 <= i < b && 0 <= p < joint_contract(l).inputs.len() && 0 <= j < member_count(
            m,
            args,
            joint_contract(l).inputs[p],
            i,
        ) implies #[trigger] member_len_defined(args, joint_contract(l).inputs[p].view, i, j) by {
        lemma_ok_port(w, l, ln, args, names, m, b, p, i);
    }
}

/// Every count the contract evaluates is defined.
proof fn lemma_joint_defined(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        counts_defined(joint_contract(l), args, m),
{
    let k = joint_contract(l);
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    lemma_joint_defined_members(m, args, l, b);
    lemma_joint_defined_lens(w, l, ln, args, names, m, b);
    assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).live.len()
        == 0 by {
        lemma_joint_output(l, o);
    }
    lemma_counts_defined(k, args, m, b as int);
}

/// Every input member has its value's length, over zero.
proof fn lemma_joint_port_lens(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        forall|i: int, p: int, j: int|
            #![trigger member_id(m, args, names, joint_binding(ln, l.outs.len()).inputs[p], i, j)]
            0 <= i < b && 0 <= p < l.ins.len() && 0 <= j < member_count(
                m,
                args,
                joint_contract(l).inputs[p],
                i,
            ) ==> match member_id(m, args, names, joint_binding(ln, l.outs.len()).inputs[p], i, j) {
                Some(id) => member_len(args, joint_contract(l).inputs[p].view, i, j) == (
                w.operator_graph.lens)(id) && member_len(
                    args,
                    joint_contract(l).inputs[p].view,
                    i,
                    j,
                ) > 0,
                None => false,
            },
{
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, bd.inputs[p], i, j)]
        0 <= i < b && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, names, bd.inputs[p], i, j) {
        Some(id) => member_len(args, k.inputs[p].view, i, j) == (w.operator_graph.lens)(id)
            && member_len(args, k.inputs[p].view, i, j) > 0,
        None => false,
    } by {
        lemma_ok_port(w, l, ln, args, names, m, b, p, i);
        assert(j == 0);
    }
}

/// Coverage, for the ports.
proof fn lemma_joint_cover_ports(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        cover_ports(w, joint_contract(l), joint_binding(ln, l.outs.len()), args, names, m),
{
    hide(member_id);
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    assert forall|i: int, p: int, j: int, e: int|
        0 <= i < b && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i) && 0
            <= e < member_len(args, k.inputs[p].view, i, j) implies #[trigger] has_point(
        m,
        args,
        k.inputs[p].view,
        i,
        j,
        e,
    ) by {
        lemma_ok_port(w, l, ln, args, names, m, b, p, i);
    }
    lemma_joint_port_lens(w, l, ln, args, names, m, b);
}

/// Coverage, for the elements the outputs have.
proof fn lemma_joint_cover_out(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            &&& forall|o: int, i: int, j: int, e: int|
                0 <= o < k.outputs.len() && k.outputs[o].source is Body && 0 <= i < item_count(
                    m,
                    args,
                    k,
                ) && 0 <= j < output_member_ids(m, args, names, k, bd, o, i).len() && 0 <= e
                    < member_len(args, k.outputs[o].view, i, j) ==> #[trigger] has_point(
                    m,
                    args,
                    k.outputs[o].view,
                    i,
                    j,
                    e,
                )
        }),
{
    hide(eval_linear);
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    assert forall|o: int, i: int, j: int, e: int|
        0 <= o < k.outputs.len() && 0 <= i < b && 0 <= j < output_member_ids(
            m,
            args,
            names,
            k,
            bd,
            o,
            i,
        ).len() && 0 <= e < member_len(args, k.outputs[o].view, i, j) implies #[trigger] has_point(
        m,
        args,
        k.outputs[o].view,
        i,
        j,
        e,
    ) by {
        lemma_ok_out(w, l, ln, args, names, m, b, o, i);
    }
}

/// Coverage, for the body.
proof fn lemma_joint_cover_body(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        cover_body(w, joint_contract(l), joint_binding(ln, l.outs.len()), args, names, m),
{
    hide(body_value_id);
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, bd, i, bi)]
        0 <= i < b && 0 <= bi < k.body.len() implies match body_value_id(
        m,
        args,
        names,
        bd,
        i,
        bi,
    ) {
        Some(id) => body_len(m, args, k, i, bi) == Some((w.operator_graph.lens)(id) as int),
        None => false,
    } by {
        lemma_ok_item(w, l, ln, args, names, m, b, i);
    }
}

/// An output point is in the one member of one of the items.
proof fn lemma_ok_point(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    o: int,
    pt: Point,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
        0 <= o < l.outs.len(),
        point_ok(m, args, joint_contract(l).outputs[o].view, pt),
    ensures
        pt.len() >= 2,
        0 <= pt[0] < b,
        pt[1] == 0,
        output_member_ids(
            m,
            args,
            names,
            joint_contract(l),
            joint_binding(ln, l.outs.len()),
            o,
            pt[0],
        ).len() == 1,
{
    lemma_joint_output(l, o);
    assert(joint_owned(args, m, l.outs[o], b)) by {
        lemma_ok_parts(w, l, ln, args, names, m, b);
    }
    assert(point_ok(m, args, l.outs[o], pt));
    lemma_ok_out(w, l, ln, args, names, m, b, o, pt[0]);
}

/// Coverage, for the points the output has.
proof fn lemma_joint_cover_points(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            forall|o: int, pt: Point|
                0 <= o < k.outputs.len() && #[trigger] point_ok(m, args, k.outputs[o].view, pt)
                    ==> pt.len() >= 2 && 0 <= pt[0] < item_count(m, args, k) && 0 <= pt[1]
                    < output_member_ids(m, args, names, k, bd, o, pt[0]).len()
        }),
{
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(
            m,
            args,
            k.outputs[o].view,
            pt,
        ) implies pt.len() >= 2 && 0 <= pt[0] < b && 0 <= pt[1] < output_member_ids(
        m,
        args,
        names,
        k,
        bd,
        o,
        pt[0],
    ).len() by {
        lemma_ok_point(w, l, ln, args, names, m, b, o, pt);
    }
}

/// Coverage, for the output members' element counts.
proof fn lemma_joint_cover_lens(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            forall|o: int, i: int, j: int|
                0 <= o < k.outputs.len() && 0 <= i < item_count(m, args, k) && 0 <= j
                    < output_member_ids(m, args, names, k, bd, o, i).len()
                    ==> #[trigger] member_len_defined(args, k.outputs[o].view, i, j)
        }),
{
    hide(eval_linear);
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    assert forall|o: int, i: int, j: int|
        0 <= o < k.outputs.len() && 0 <= i < b && 0 <= j < output_member_ids(
            m,
            args,
            names,
            k,
            bd,
            o,
            i,
        ).len() implies #[trigger] member_len_defined(args, k.outputs[o].view, i, j) by {
        lemma_ok_out(w, l, ln, args, names, m, b, o, i);
    }
}

/// No port, output or name of the unit is pinned.
proof fn lemma_joint_no_pins(g: OperatorGraph, l: Joint, ln: JointNames, args: Args, m: Mem)
    requires
        joint_node(g, l, ln),
    ensures
        pins_ok(joint_contract(l), joint_binding(ln, l.outs.len()), args, m),
{
    let (k, b) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_joint_bound(ln, l.outs.len());
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).pin.get() is None
        && b.inputs[p].pin.get() is None by {
        lemma_joint_port(l, p);
        assert(ln.ins[p].pin.get() is None);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies (
    #[trigger] k.outputs[o]).pin.get() is None && b.outputs[o].pin.get() is None
        && k.outputs[o].source is Body by {
        lemma_joint_output(l, o);
    }
    lemma_no_pins(k, b, args, m);
}

/// Every port's element is one point: the views have rank 3.
proof fn lemma_joint_single(g: OperatorGraph, l: Joint, ln: JointNames, args: Args, m: Mem)
    requires
        joint_node(g, l, ln),
    ensures
        ports_single(joint_contract(l), args, m),
{
    let k = joint_contract(l);
    lemma_joint_contract(l);
    assert forall|p: int| 0 <= p < k.inputs.len() implies view_single(
        (#[trigger] k.inputs[p]).view,
        args,
        m,
    ) by {
        lemma_joint_port(l, p);
        assert(view_flat(l.ins[p]));
        lemma_view_single_plain(l.ins[p], args, m);
    }
    lemma_ports_single_each(k, args, m);
}

/// The views are well shaped, and every port feeds the body.
proof fn lemma_joint_shape(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        views_shaped(joint_contract(l)),
        ports_used(joint_contract(l)),
        live_shaped(joint_contract(l)),
        mirrors_ok(
            w.operator_graph.nodes,
            w.operator_graph.kinds,
            joint_contract(l),
            joint_binding(ln, l.outs.len()),
        ),
        pins_ok(joint_contract(l), joint_binding(ln, l.outs.len()), args, m),
        zero_points_ok(w, joint_contract(l), joint_binding(ln, l.outs.len()), args, names, m),
        w.operator_graph.padding.pad is None,
        ports_single(joint_contract(l), args, m),
{
    let k = joint_contract(l);
    lemma_ok_parts(w, l, ln, args, names, m, b);
    lemma_joint_contract(l);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (
    #[trigger] k.inputs[p]).mirror is None by {
        lemma_joint_port(l, p);
    }
    lemma_no_mirrors(k, joint_binding(ln, l.outs.len()));
    lemma_joint_single(w.operator_graph, l, ln, args, m);
    lemma_plain_points(w, k, joint_binding(ln, l.outs.len()), args, names, m);
    lemma_joint_no_pins(w.operator_graph, l, ln, args, m);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).view.rank >= 3
        && k.inputs[p].view.bounds.len() == k.inputs[p].view.rank && bounds_in_order(
        k.inputs[p].view,
    ) by {
        lemma_joint_port(l, p);
        assert(view_flat(l.ins[p]));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).view.rank >= 3
        && k.outputs[o].view.bounds.len() == k.outputs[o].view.rank by {
        lemma_joint_output(l, o);
        assert(view_shaped(l.outs[o]));
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_used(k, p) by {
        lemma_joint_port(l, p);
        assert(k.body[0].args[p] == Operand::Input(p as nat));
    }
    assert forall|o: int, q: int|
        #![trigger k.outputs[o].live[q]]
        0 <= o < k.outputs.len() && 0 <= q < k.outputs[o].live.len() implies {
        &&& affine_dims_below(k.outputs[o].live[q], 1)
        &&& q < k.outputs[o].view.guards.len()
        &&& k.outputs[o].view.guards[q] == k.outputs[o].live[q]
    } by {
        lemma_joint_output(l, o);
    }
}

/// Coverage, for the output's members.
proof fn lemma_joint_cover_ids(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        ({
            let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
            forall|o: int, i: int|
                #![trigger output_member_ids(m, args, names, k, bd, o, i)]
                0 <= o < k.outputs.len() && 0 <= i < item_count(m, args, k) ==> {
                    &&& forall|j: int|
                        #![trigger output_member_ids(m, args, names, k, bd, o, i)[j]]
                        0 <= j < output_member_ids(m, args, names, k, bd, o, i).len()
                            ==> match output_member_ids(m, args, names, k, bd, o, i)[j] {
                            Some(id) => member_len(args, k.outputs[o].view, i, j) == (
                            w.operator_graph.lens)(id),
                            None => false,
                        }
                }
        }),
{
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    lemma_joint_contract(l);
    lemma_ok_count(w, l, ln, args, names, m, b);
    assert forall|o: int, i: int|
        #![trigger output_member_ids(m, args, names, k, bd, o, i)]
        0 <= o < k.outputs.len() && 0 <= i < b implies {
        &&& forall|j: int|
            #![trigger output_member_ids(m, args, names, k, bd, o, i)[j]]
            0 <= j < output_member_ids(m, args, names, k, bd, o, i).len()
                ==> match output_member_ids(m, args, names, k, bd, o, i)[j] {
                Some(id) => member_len(args, k.outputs[o].view, i, j) == (w.operator_graph.lens)(
                    id,
                ),
                None => false,
            }
    } by {
        lemma_ok_out(w, l, ln, args, names, m, b, o, i);
    }
}

/// Coverage, for the outputs.
proof fn lemma_joint_cover_outputs(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        cover_outputs(w, joint_contract(l), joint_binding(ln, l.outs.len()), args, names, m),
{
    hide(output_member_ids);
    lemma_joint_cover_out(w, l, ln, args, names, m, b);
    lemma_joint_cover_points(w, l, ln, args, names, m, b);
    lemma_joint_cover_lens(w, l, ln, args, names, m, b);
    lemma_joint_cover_ids(w, l, ln, args, names, m, b);
}

proof fn lemma_joint_coverage(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        coverage_ok(w, joint_contract(l), joint_binding(ln, l.outs.len()), args, names, m),
{
    lemma_joint_shape(w, l, ln, args, names, m, b);
    lemma_joint_defined(w, l, ln, args, names, m, b);
    lemma_joint_cover_ports(w, l, ln, args, names, m, b);
    lemma_joint_cover_body(w, l, ln, args, names, m, b);
    lemma_joint_cover_outputs(w, l, ln, args, names, m, b);
}

/// The clauses over the outputs.
proof fn lemma_joint_outputs(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        ({
            let k = joint_contract(l);
            &&& forall|o: int|
                0 <= o < k.outputs.len() ==> view_injective(m, args, #[trigger] k.outputs[o].view)
                    && view_defined(m, args, k.outputs[o].view)
            &&& forall|o1: int, o2: int|
                0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2
                    ==> views_separate(
                    m,
                    args,
                    (#[trigger] k.outputs[o1]).view,
                    (#[trigger] k.outputs[o2]).view,
                )
        }),
{
    lemma_ok_parts(w, l, ln, args, names, m, b);
    lemma_joint_contract(l);
    let k = joint_contract(l);
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_injective(
        m,
        args,
        #[trigger] k.outputs[o].view,
    ) && view_defined(m, args, k.outputs[o].view) by {
        lemma_joint_output(l, o);
        assert(joint_owned(args, m, l.outs[o], b));
    }
    assert forall|o1: int, o2: int|
        0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2 implies views_separate(
        m,
        args,
        (#[trigger] k.outputs[o1]).view,
        (#[trigger] k.outputs[o2]).view,
    ) by {
        lemma_joint_output(l, o1);
        lemma_joint_output(l, o2);
        assert(views_separate(m, args, l.outs[o1], l.outs[o2]));
    }
}

/// **The unit's binding is valid** when its views and names fit the graph.
pub proof fn lemma_joint_binding(
    w: EvaluationContext,
    l: Joint,
    ln: JointNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        joint_ok(w, l, ln, args, names, m, b),
    ensures
        binding_ok(w, joint_contract(l), joint_binding(ln, l.outs.len()), args, names, m),
{
    let (k, bd) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    let n = item_count(m, args, k);
    lemma_joint_shape(w, l, ln, args, names, m, b);
    assert(clause_graph(w, k, bd, args, names, m, n)) by {
        lemma_joint_graph(w, l, ln, args, names, m, b);
        lemma_clause_graph(w, k, bd, args, names, m, n);
    }
    assert(clause_members(w, k, bd, args, names, m, n) && clause_steps(w, k, bd, args, names, m, n))
        by {
        lemma_joint_items(w, l, ln, args, names, m, b);
        reveal(clause_members);
        reveal(clause_steps);
    }
    assert(clause_outputs(w, k, bd, args, names, m, n)) by {
        lemma_joint_outputs(w, l, ln, args, names, m, b);
        reveal(clause_outputs);
    }
    lemma_joint_graph(w, l, ln, args, names, m, b);
    lemma_joint_coverage(w, l, ln, args, names, m, b);
    lemma_binding_from_clauses(w, k, bd, args, names, m, n);
}

// ---------------------------------------------------------------- The step
/// Every index word the unit evaluates (its views', its item count's) lies outside its own writes.
/// The item key reads none.
pub open spec fn joint_frame(m: Mem, args: Args, l: Joint, ln: JointNames) -> bool {
    let writes = views_write_bytes(m, args, l.outs + l.side_writes);
    &&& ln.ins.len() == l.ins.len()
    &&& forall|p: int|
        0 <= p < l.ins.len() ==> view_words(args, #[trigger] l.ins[p], ln.ins[p]).disjoint(writes)
    &&& forall|o: int|
        0 <= o < l.outs.len() ==> view_words(args, #[trigger] l.outs[o], ln.out).disjoint(writes)
    &&& affine_reads(args, Seq::empty(), l.items).disjoint(writes)
    &&& target_no_index_words(ln.out)
}

/// A unit that evaluates no index word.
pub open spec fn joint_no_index_words(args: Args, l: Joint, ln: JointNames) -> bool {
    &&& ln.ins.len() == l.ins.len()
    &&& forall|p: int|
        0 <= p < l.ins.len() ==> view_words(args, #[trigger] l.ins[p], ln.ins[p]) == ISet::<
            Addr,
        >::empty()
    &&& forall|o: int|
        0 <= o < l.outs.len() ==> view_words(args, #[trigger] l.outs[o], ln.out) == ISet::<
            Addr,
        >::empty()
    &&& l.items.words.len() == 0
    &&& target_no_index_words(ln.out)
}

pub proof fn lemma_joint_no_index_words(m: Mem, args: Args, l: Joint, ln: JointNames)
    requires
        joint_no_index_words(args, l, ln),
    ensures
        joint_frame(m, args, l, ln),
{
    assert(affine_reads(args, Seq::empty(), l.items) =~= ISet::empty());
}

/// Apart from its views' words, the unit reads only its item count's words.
proof fn lemma_joint_count_words(m: Mem, args: Args, l: Joint, ln: JointNames)
    requires
        target_no_index_words(ln.out),
    ensures
        unit_index_words(m, args, joint_contract(l), joint_binding(ln, l.outs.len()))
            == affine_reads(args, Seq::empty(), l.items),
{
    let k = joint_contract(l);
    lemma_joint_contract(l);
    lemma_joint_bound(ln, l.outs.len());
    assert forall|p: int, i: int| 0 <= p < k.inputs.len() implies #[trigger] pin_reads(
        args,
        k.inputs[p].pin,
        i,
        k.inputs[p].members,
    ) == ISet::<Addr>::empty() by {
        lemma_joint_port(l, p);
        assert(item_reads(args, one_member(), i) =~= ISet::empty());
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).live.len()
        == 0 by {
        lemma_joint_output(l, o);
    }
    lemma_plain_words(k, args);
    assert(unit_index_words(m, args, k, joint_binding(ln, l.outs.len())) =~= affine_reads(
        args,
        Seq::empty(),
        l.items,
    ));
}

/// The unit's writes move no index word it evaluates.
// verus-lint: allow(spinoff-prover-cap): rlimit 935k -> 330k with the spinoff; without its hides it costs 2253k
#[verifier::spinoff_prover]
pub proof fn lemma_joint_words(l: Joint, ln: JointNames, ev: UnitEvent)
    requires
        joint_frame(entry(ev), ev.args, l, ln),
    ensures
        words_stable(joint_contract(l), joint_binding(ln, l.outs.len()), ev),
{
    hide(view_words);
    hide(views_write_bytes);
    hide(unit_index_words);
    let (k, b) = (joint_contract(l), joint_binding(ln, l.outs.len()));
    let writes = views_write_bytes(entry(ev), ev.args, l.outs + l.side_writes);
    lemma_joint_contract(l);
    lemma_joint_bound(ln, l.outs.len());
    lemma_joint_count_words(entry(ev), ev.args, l, ln);
    assert forall|p: int| 0 <= p < k.inputs.len() implies view_words(
        ev.args,
        (#[trigger] k.inputs[p]).view,
        b.inputs[p],
    ).disjoint(writes) by {
        lemma_joint_port(l, p);
        assert(view_words(ev.args, l.ins[p], ln.ins[p]).disjoint(writes));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_words(
        ev.args,
        (#[trigger] k.outputs[o]).view,
        b.outputs[o],
    ).disjoint(writes) by {
        lemma_joint_output(l, o);
        assert(view_words(ev.args, l.outs[o], ln.out).disjoint(writes));
    }
}

} // verus!

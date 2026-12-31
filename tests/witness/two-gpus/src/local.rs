//! A unit with one launch, one body node and one output: the `joint` unit an instance states with
//! less text. The norm copies, the two parts of the sum, the final norms, the shares and the host's
//! cuts of the weights are instances.
//!
//! Every port has one member an item, and no view, name or count reads an index word.
use crate::joint::*;
#[cfg(verus_keep_ghost)]
use crate::unit::lemma_aff_without_words;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
#[cfg(verus_keep_ghost)]
use crate::units::param;
use vstd::prelude::*;

verus! {

/// The kernel: `items` items, each computing `op` over one member of every view of `ins`, `len`
/// elements into `out`.
pub struct Local {
    pub launch: Launch,
    pub op: OpId,
    pub items: Linear,
    pub len: Linear,
    pub ins: Seq<View>,
    pub out: View,
    /// Bytes the kernel also reads and writes that carry no value of the model (footprint only).
    pub side_reads: Seq<View>,
    pub side_writes: Seq<View>,
}

/// Its names: the output's node and item key, and each port's.
pub struct LocalNames {
    pub ins: Seq<TargetName>,
    pub out: TargetName,
}

/// A launch of `kernel` on rank `r`, on device `d`. Its code is made up (`digest_of`) and it has no
/// grid or block.
pub open spec fn launch(kernel: nat, r: nat, d: nat) -> Launch {
    Launch {
        kernel: KernelId(kernel),
        rank: RankId(r),
        device: DeviceId(d),
        digest: digest_of(kernel),
        grid: seq![],
        block: seq![],
        peer: None,
        slots: seq![],
        comm: None,
    }
}

/// The host: device 2, after the two GPUs.
pub open spec fn host_id() -> DeviceId {
    DeviceId(2)
}

/// An argument that points at the first byte of buffer `b`.
pub open spec fn ptr_to(b: BufferId) -> ArgSlot {
    ArgSlot::Ptr { buffer: b, offset: aff(lin(0, seq![]), seq![]) }
}

/// `l`, handed a pointer to each buffer of `bs`.
pub open spec fn handed(l: Launch, bs: Seq<BufferId>) -> Launch {
    Launch { slots: Seq::new(bs.len(), |i: int| ptr_to(bs[i])), ..l }
}

/// Rank `r`'s launch of `kernel` on its own GPU, over the buffers `bs`.
pub open spec fn rank_launch(kernel: nat, r: nat, bs: Seq<BufferId>) -> Launch {
    handed(launch(kernel, r, r), bs)
}

/// Rank `r`'s part of a collective over the two GPUs, on their one communicator.
pub open spec fn group_launch(kernel: nat, r: nat, bs: Seq<BufferId>) -> Launch {
    Launch { comm: Some(CommId(0)), ..rank_launch(kernel, r, bs) }
}

/// The code of kernel `kernel`'s launches, as a plan names it: 32 bytes, each the kernel's number.
// verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
pub open spec fn digest_of(kernel: nat) -> Seq<u8> {
    Seq::new(32, |i: int| kernel as u8)
}

/// The code of the GPUs' own copy call: every upload and readback has it.
// verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
pub open spec fn vendor_code() -> Seq<u8> {
    Seq::new(32, |i: int| 255u8)
}

/// `l`, which a GPU makes with the vendor's copy call, with the thread `peer` of the host.
pub open spec fn with_peer(l: Launch, peer: DeviceId) -> Launch {
    Launch { peer: Some(peer), digest: vendor_code(), ..l }
}

/// How many bytes a copy moves: a number of eight bytes, after the copy's two pointers.
pub open spec fn byte_count(bytes: Linear) -> ArgSlot {
    ArgSlot::Scalar { value: aff(bytes, seq![]), width: 8 }
}

/// `l`, handed what a copy call takes: a pointer to `from`, one to `to`, and how many bytes to
/// move.
pub open spec fn copying(l: Launch, from: BufferId, to: BufferId, bytes: Linear) -> Launch {
    Launch { slots: seq![ptr_to(from), ptr_to(to), byte_count(bytes)], ..l }
}

/// A copy from host memory to rank `r`'s GPU, as many bytes as the parameter `bytes` says.
pub open spec fn upload_launch(
    kernel: nat,
    r: nat,
    from: BufferId,
    to: BufferId,
    bytes: ParamId,
) -> Launch {
    with_peer(copying(launch(kernel, r, r), from, to, param(bytes)), host_id())
}

/// One member an item.
pub open spec fn one_member() -> Affine {
    aff(lin(1, seq![]), seq![])
}

/// The kernel as a `Joint` with one launch and one output.
pub open spec fn joint_of(l: Local) -> Joint {
    Joint {
        launches: seq![l.launch],
        op: l.op,
        items: aff(l.items, seq![]),
        len: l.len,
        int_pre: seq![],
        ins: l.ins,
        outs: seq![l.out],
        side_reads: l.side_reads,
        side_writes: l.side_writes,
    }
}

pub open spec fn joint_names(ln: LocalNames) -> JointNames {
    JointNames { ins: ln.ins, out: ln.out }
}

/// Opaque: `lemma_local_contract` states its fields.
#[verifier::opaque]
pub open spec fn local_contract(l: Local) -> KernelContract {
    joint_contract(joint_of(l))
}

pub proof fn lemma_local_contract(l: Local)
    ensures
        local_contract(l).events.len() == 1,
        local_contract(l).events[0].int_pre.len() == 0,
        local_contract(l).events[0].writes == seq![l.out] + l.side_writes,
        local_contract(l).events[0].reads == l.ins + l.side_reads,
        local_contract(l).items == aff(l.items, seq![]),
        local_contract(l).inputs.len() == l.ins.len(),
        local_contract(l).body.len() == 1,
        local_contract(l).body[0].op == l.op,
        local_contract(l).body[0].len == aff(l.len, seq![]),
        local_contract(l).body[0].args.len() == l.ins.len(),
        local_contract(l).outputs.len() == 1,
        local_contract(l).outputs[0] == out(l.out, Operand::Body(0)),
        crate::plain::plain_ports(local_contract(l)),
{
    reveal(local_contract);
    lemma_joint_contract(joint_of(l));
    lemma_joint_output(joint_of(l), 0);
}

/// Port `p` reads view `p`, and is operand `p`.
pub proof fn lemma_local_port(l: Local, p: int)
    requires
        0 <= p < l.ins.len(),
    ensures
        local_contract(l).inputs[p].view == l.ins[p],
        local_contract(l).inputs[p].members == one_member(),
        local_contract(l).body[0].args[p] == Operand::Input(p as nat),
{
    reveal(local_contract);
    lemma_joint_port(joint_of(l), p);
}

/// Opaque: `lemma_local_bound` states its fields.
#[verifier::opaque]
pub open spec fn local_binding(ln: LocalNames) -> Binding {
    joint_binding(joint_names(ln), 1)
}

pub proof fn lemma_local_bound(ln: LocalNames)
    ensures
        local_binding(ln).body_nodes == seq![ln.out.node],
        local_binding(ln).item_group == ln.out.group,
        local_binding(ln).item_index == ln.out.index,
        local_binding(ln).inputs == ln.ins,
        local_binding(ln).outputs == seq![ln.out],
{
    reveal(local_binding);
    lemma_joint_bound(joint_names(ln), 1);
    assert(local_binding(ln).outputs =~= seq![ln.out]);
}

// ---------------------------------------------------------------- What an instance shows
/// A port or output view has the (item, member, element) shape.
pub open spec fn view_shaped(v: View) -> bool {
    v.rank >= 3 && v.bounds.len() == v.rank && bounds_in_order(v)
}

/// The shape with no other coordinate, so an element is one point.
pub open spec fn view_flat(v: View) -> bool {
    v.rank == 3 && v.bounds.len() == 3
}

/// The graph's node is the kernel's op, reading the ports' nodes in order, through well-shaped
/// views.
pub open spec fn local_node(g: OperatorGraph, l: Local, ln: LocalNames) -> bool {
    &&& g.padding.pad is None
    &&& ln.ins.len() == l.ins.len()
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
    &&& view_shaped(l.out)
    &&& ln.out.element == elem_affine()
    &&& affine_dims_below(ln.out.group, 1) && affine_dims_below(ln.out.index, 1)
}

/// Item `i` names a value of the graph, `len` elements long, and the output stores it whole.
/// Opaque: `lemma_ok_item` states it in the contract's terms.
#[verifier::opaque]
pub open spec fn local_item(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
) -> bool {
    match item_step(m, args, names, local_binding(ln), i) {
        Some(s) => {
            let id = ValueId { step: s, node: ln.out.node };
            &&& instantiated(w.operator_graph, w.step_graph, id)
            &&& eval_linear(args, seq![i], l.len) == Some((w.operator_graph.lens)(id) as int)
            &&& member_len(args, l.out, i, 0) == (w.operator_graph.lens)(id)
            &&& member_len_defined(args, l.out, i, 0)
            &&& row_covered(m, args, l.out, i)
        },
        None => false,
    }
}

/// Member 0 of item `i` has a point at every element.
pub open spec fn row_covered(m: Mem, args: Args, v: View, i: int) -> bool {
    forall|e: int| 0 <= e < member_len(args, v, i, 0) ==> #[trigger] has_point(m, args, v, i, 0, e)
}

/// Port `p` of item `i` reads the one value of the graph input's window, whole. Opaque:
/// `lemma_ok_port` states it in the contract's terms.
#[verifier::opaque]
pub open spec fn local_port(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    i: int,
) -> bool {
    match item_step(m, args, names, local_binding(ln), i) {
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

/// Every point of `v` is in member 0 of one of `b` items.
pub open spec fn points_within(m: Mem, args: Args, v: View, b: nat) -> bool {
    forall|pt: Point| #[trigger]
        point_ok(m, args, v, pt) ==> pt.len() >= 2 && 0 <= pt[0] < b && pt[1] == 0
}

/// The kernel runs `b` items, and the output owns distinct bytes, all defined, at points of those
/// items only.
pub open spec fn local_out(l: Local, args: Args, m: Mem, b: nat) -> bool {
    &&& eval_linear(args, Seq::empty(), l.items) == Some(b as int)
    &&& points_within(m, args, l.out, b)
    &&& view_injective(m, args, l.out)
    &&& view_defined(m, args, l.out)
}

/// Everything `binding_ok` needs of an instance with `b` items. Opaque: `lemma_local_intro` builds
/// it.
#[verifier::opaque]
pub open spec fn local_ok(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
) -> bool {
    &&& local_node(w.operator_graph, l, ln)
    &&& local_out(l, args, m, b)
    &&& forall|i: int| 0 <= i < b ==> #[trigger] local_item(w, l, ln, args, names, m, i)
    &&& forall|p: int, i: int|
        0 <= p < l.ins.len() && 0 <= i < b ==> #[trigger] local_port(w, l, ln, args, names, m, p, i)
    &&& forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 ==> #[trigger] item_step(
            m,
            args,
            names,
            local_binding(ln),
            i1,
        ) != #[trigger] item_step(m, args, names, local_binding(ln), i2)
}

/// Builds `local_port` from the port's one window step `s0`.
pub proof fn lemma_port_intro(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    i: int,
    s: StepId,
    s0: StepId,
)
    requires
        item_step(m, args, names, local_binding(ln), i) == Some(s),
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
        local_port(w, l, ln, args, names, m, p, i),
{
    reveal(local_port);
}

/// Builds `local_ok` from its parts.
pub proof fn lemma_local_intro(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        local_node(w.operator_graph, l, ln),
        local_out(l, args, m, b),
        forall|i: int| 0 <= i < b ==> #[trigger] local_item(w, l, ln, args, names, m, i),
        forall|p: int, i: int|
            0 <= p < l.ins.len() && 0 <= i < b ==> #[trigger] local_port(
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
                local_binding(ln),
                i1,
            ) != #[trigger] item_step(m, args, names, local_binding(ln), i2),
    ensures
        local_ok(w, l, ln, args, names, m, b),
{
    reveal(local_ok);
}

/// Its contract and binding are its `Joint`'s.
pub proof fn lemma_local_of(l: Local, ln: LocalNames)
    ensures
        local_contract(l) == joint_contract(joint_of(l)),
        local_binding(ln) == joint_binding(joint_names(ln), 1),
{
    reveal(local_contract);
    reveal(local_binding);
}

proof fn lemma_local_joint_item(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
)
    requires
        local_item(w, l, ln, args, names, m, i),
    ensures
        joint_item(w, joint_of(l), joint_names(ln), args, names, m, i),
{
    reveal(local_item);
    reveal(joint_item);
    lemma_local_of(l, ln);
}

proof fn lemma_local_joint_port(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    i: int,
)
    requires
        local_port(w, l, ln, args, names, m, p, i),
    ensures
        joint_port(w, joint_of(l), joint_names(ln), args, names, m, p, i),
{
    reveal(local_port);
    reveal(joint_port);
    lemma_local_of(l, ln);
}

proof fn lemma_local_joint_node(g: OperatorGraph, l: Local, ln: LocalNames)
    requires
        local_node(g, l, ln),
    ensures
        joint_node(g, joint_of(l), joint_names(ln)),
{
    let jn = joint_names(ln);
    assert forall|p: int| 0 <= p < jn.ins.len() implies g.nodes[jn.out.node].inputs[p].source == (
    #[trigger] jn.ins[p]).node && jn.ins[p].element == elem_affine()
        && jn.ins[p].pin.get() is None by {
        assert(ln.ins[p].element == elem_affine());
    }
}

proof fn lemma_local_joint_out(l: Local, args: Args, m: Mem, b: nat)
    requires
        local_out(l, args, m, b),
    ensures
        joint_out(joint_of(l), args, m, b),
{
    lemma_aff_without_words(m, args, Seq::empty(), l.items);
}

/// The instance's facts are those of its `Joint`.
proof fn lemma_local_joint(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        local_ok(w, l, ln, args, names, m, b),
    ensures
        joint_ok(w, joint_of(l), joint_names(ln), args, names, m, b),
{
    let (j, jn) = (joint_of(l), joint_names(ln));
    lemma_local_of(l, ln);
    reveal(local_ok);
    lemma_local_joint_node(w.operator_graph, l, ln);
    lemma_local_joint_out(l, args, m, b);
    assert forall|i: int| 0 <= i < b implies #[trigger] joint_item(w, j, jn, args, names, m, i) by {
        lemma_local_joint_item(w, l, ln, args, names, m, i);
    }
    assert forall|p: int, i: int| 0 <= p < j.ins.len() && 0 <= i < b implies #[trigger] joint_port(
        w,
        j,
        jn,
        args,
        names,
        m,
        p,
        i,
    ) by {
        lemma_local_joint_port(w, l, ln, args, names, m, p, i);
    }
    lemma_joint_intro(w, j, jn, args, names, m, b);
}

/// **A one-output unit's binding is valid** when its views and names fit the graph.
pub proof fn lemma_local_binding(
    w: EvaluationContext,
    l: Local,
    ln: LocalNames,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        local_ok(w, l, ln, args, names, m, b),
    ensures
        binding_ok(w, local_contract(l), local_binding(ln), args, names, m),
{
    lemma_local_joint(w, l, ln, args, names, m, b);
    lemma_local_of(l, ln);
    lemma_joint_binding(w, joint_of(l), joint_names(ln), args, names, m, b);
}

// ---------------------------------------------------------------- The step
pub open spec fn cells_no_index_words(cs: Seq<Cell>) -> bool {
    forall|k: int| 0 <= k < cs.len() ==> (#[trigger] cs[k]).offset.words.len() == 0
}

/// A view without guards or index words.
pub open spec fn view_no_index_words(v: View) -> bool {
    v.guards.len() == 0 && cells_no_index_words(v.cells) && cells_no_index_words(v.write_units)
}

/// A name without index words.
pub open spec fn target_no_index_words(t: TargetName) -> bool {
    t.group.words.len() == 0 && t.index.words.len() == 0 && t.element.words.len() == 0
}

pub open spec fn local_no_index_words(l: Local, ln: LocalNames) -> bool {
    &&& ln.ins.len() == l.ins.len()
    &&& forall|p: int| 0 <= p < l.ins.len() ==> view_no_index_words(#[trigger] l.ins[p])
    &&& forall|p: int| 0 <= p < ln.ins.len() ==> target_no_index_words(#[trigger] ln.ins[p])
    &&& view_no_index_words(l.out) && target_no_index_words(ln.out)
}

/// Such a view and name read no index word.
pub proof fn lemma_view_reads_no_index_words(args: Args, v: View, t: TargetName)
    requires
        view_no_index_words(v),
        target_no_index_words(t),
    ensures
        view_words(args, v, t) == ISet::<Addr>::empty(),
{
    assert(view_words(args, v, t) =~= ISet::empty());
}

/// The unit on stream `st`.
pub open spec fn local_unit(c: ContractId, ln: LocalNames, st: nat) -> Unit {
    Unit { contract: c, binding: local_binding(ln), stream: st }
}

} // verus!

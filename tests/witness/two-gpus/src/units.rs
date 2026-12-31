//! The joint in-place all-reduce: one atomic event with a launch on each rank. Each rank's buffer
//! holds its part of the sum at entry and the full sum at exit. Ports decode at entry and outputs
//! at exit, so writing in place needs no special case: the output views are the input views.
//!
//! A batch of `p_b()` items (one step each) of `p_n()` elements, 2 bytes an element, rows `p_row()`
//! bytes apart (a runtime stride).
use crate::joint::*;
#[cfg(verus_keep_ghost)]
use crate::local::group_launch;
use crate::model::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

pub open spec fn p_b() -> ParamId {
    ParamId(10)
}

pub open spec fn p_n() -> ParamId {
    ParamId(11)
}

pub open spec fn p_row() -> ParamId {
    ParamId(12)
}

/// Bytes an element takes.
pub open spec fn elem_bytes() -> nat {
    2
}

/// Rank `r`'s sum buffer.
pub open spec fn b_acc(r: nat) -> BufferId {
    BufferId(10 + r)
}

pub open spec fn param(p: ParamId) -> Linear {
    lin(0, seq![(1int, Var::Param(p))])
}

/// The byte offset of element `pt[2]` of item `pt[0]`.
pub open spec fn row_offset() -> Linear {
    Linear {
        constant: 0,
        terms: seq![(elem_bytes() as int, dim(2))],
        stride_terms: seq![(DimId(0), p_row())],
    }
}

/// One element of rank `r`'s buffer.
pub open spec fn row_cell(r: nat) -> Cell {
    Cell {
        buffer: b_acc(r),
        offset: aff(row_offset(), seq![]),
        dtype: DType { width: elem_bytes() },
    }
}

/// Rank `r`'s row view: point `(item, 0, element)`. Opaque: `lemma_row_view` states its fields.
#[verifier::opaque]
pub open spec fn row_view(r: nat, codec: CodecId) -> View {
    View {
        rank: 3,
        bounds: seq![param(p_b()), lin(1, seq![]), param(p_n())],
        guards: seq![],
        cells: seq![row_cell(r)],
        write_units: seq![row_cell(r)],
        codec,
        lane: lin(0, seq![]),
    }
}

pub proof fn lemma_row_view(r: nat, codec: CodecId)
    ensures
        row_view(r, codec).rank == 3,
        row_view(r, codec).bounds.len() == 3,
        row_view(r, codec).bounds[0] == param(p_b()),
        row_view(r, codec).bounds[1] == lin(1, seq![]),
        row_view(r, codec).bounds[2] == param(p_n()),
        row_view(r, codec).guards.len() == 0,
        row_view(r, codec).cells.len() == 1,
        row_view(r, codec).cells[0] == row_cell(r),
        row_view(r, codec).write_units.len() == 1,
        row_view(r, codec).write_units[0] == row_cell(r),
        row_view(r, codec).codec == codec,
        row_view(r, codec).lane == lin(0, seq![]),
{
    reveal(row_view);
}

/// Item `i`'s key is `(-2, i)`. Opaque: `lemma_item_target` states its fields.
#[verifier::opaque]
pub open spec fn item_target(n: GraphNodeId) -> TargetName {
    target(
        n,
        aff(lin(-2, seq![]), seq![]),
        aff(lin(0, seq![(1int, dim(0))]), seq![]),
        elem_affine(),
    )
}

pub proof fn lemma_item_target(n: GraphNodeId)
    ensures
        item_target(n).node == n,
        item_target(n).group == aff(lin(-2, seq![]), seq![]),
        item_target(n).index == aff(lin(0, seq![(1int, dim(0))]), seq![]),
        item_target(n).element == elem_affine(),
        item_target(n).pin.get() is None,
{
    lemma_no_pin();
    reveal(item_target);
}

pub open spec fn reduce_event(codec: CodecId) -> AtomicEvent {
    AtomicEvent {
        launches: seq![group_launch(0, 0, seq![b_acc(0)]), group_launch(0, 1, seq![b_acc(1)])],
        preds: seq![],
        reads: seq![row_view(0, codec), row_view(1, codec)],
        writes: seq![row_view(0, codec), row_view(1, codec)],
        int_pre: seq![],
        int_post: seq![],
    }
}

/// The all-reduce: one body node, the sum of the two ranks' inputs, stored on both ranks in place.
/// Opaque: `lemma_reduce_fields` states its fields.
#[verifier::opaque]
pub open spec fn reduce_joint(codec: CodecId) -> Joint {
    Joint {
        launches: seq![group_launch(0, 0, seq![b_acc(0)]), group_launch(0, 1, seq![b_acc(1)])],
        op: op_add(),
        items: aff(param(p_b()), seq![]),
        len: param(p_n()),
        int_pre: seq![],
        ins: seq![row_view(0, codec), row_view(1, codec)],
        outs: seq![row_view(0, codec), row_view(1, codec)],
        side_reads: seq![],
        side_writes: seq![],
    }
}

/// Opaque: `lemma_reduce_contract` states its fields.
#[verifier::opaque]
pub open spec fn reduce_contract(codec: CodecId) -> KernelContract {
    joint_contract(reduce_joint(codec))
}

pub proof fn lemma_reduce_contract(codec: CodecId)
    ensures
        reduce_contract(codec).events.len() == 1,
        reduce_contract(codec).events[0] == reduce_event(codec),
        reduce_contract(codec).items == aff(param(p_b()), seq![]),
        reduce_contract(codec).inputs.len() == 2,
        reduce_contract(codec).inputs[0] == (port(row_view(0, codec), aff(lin(1, seq![]), seq![]))),
        reduce_contract(codec).inputs[1] == (port(row_view(1, codec), aff(lin(1, seq![]), seq![]))),
        reduce_contract(codec).body.len() == 1,
        reduce_contract(codec).body[0].op == op_add(),
        reduce_contract(codec).body[0].len == aff(param(p_n()), seq![]),
        reduce_contract(codec).body[0].args.len() == 2,
        reduce_contract(codec).body[0].args[0] == Operand::Input(0),
        reduce_contract(codec).body[0].args[1] == Operand::Input(1),
        reduce_contract(codec).outputs.len() == 2,
        reduce_contract(codec).outputs[0] == out(row_view(0, codec), Operand::Body(0)),
        reduce_contract(codec).outputs[1] == out(row_view(1, codec), Operand::Body(0)),
{
    reveal(reduce_contract);
    reveal(reduce_joint);
    reveal(joint_contract);
}

/// The binding's names for rank `r`: its part in, the sum out.
pub proof fn lemma_reduce_names(r: int)
    requires
        0 <= r < 2,
    ensures
        reduce_binding().inputs.len() == 2,
        reduce_binding().inputs[r] == item_target(n_part(r as nat)),
        reduce_binding().outputs.len() == 2,
        reduce_binding().outputs[r] == item_target(n_sum()),
{
    reveal(reduce_binding);
    reveal(reduce_names);
    reveal(joint_binding);
}

/// The parts in, the sum out.
/// Opaque: `lemma_reduce_fields` states its fields.
#[verifier::opaque]
pub open spec fn reduce_names() -> JointNames {
    JointNames {
        ins: seq![item_target(n_part(0)), item_target(n_part(1))],
        out: item_target(n_sum()),
    }
}

/// Opaque: `lemma_reduce_bound` states its fields.
#[verifier::opaque]
pub open spec fn reduce_binding() -> Binding {
    joint_binding(reduce_names(), 2)
}

pub proof fn lemma_reduce_bound()
    ensures
        reduce_binding().body_nodes == seq![n_sum()],
        reduce_binding().item_group == item_target(n_sum()).group,
        reduce_binding().item_index == item_target(n_sum()).index,
        reduce_binding().inputs.len() == 2,
        reduce_binding().inputs[0] == item_target(n_part(0)),
        reduce_binding().inputs[1] == item_target(n_part(1)),
        reduce_binding().outputs.len() == 2,
        reduce_binding().outputs[0] == item_target(n_sum()),
        reduce_binding().outputs[1] == item_target(n_sum()),
{
    lemma_item_target(n_sum());
    reveal(reduce_binding);
    reveal(reduce_names);
    reveal(joint_binding);
}

pub proof fn lemma_reduce_fields(codec: CodecId)
    ensures
        reduce_joint(codec).op == op_add(),
        reduce_joint(codec).items == aff(param(p_b()), seq![]),
        reduce_joint(codec).len == param(p_n()),
        reduce_joint(codec).int_pre.len() == 0,
        reduce_joint(codec).ins.len() == 2,
        reduce_joint(codec).ins[0] == row_view(0, codec),
        reduce_joint(codec).ins[1] == row_view(1, codec),
        reduce_joint(codec).outs.len() == 2,
        reduce_joint(codec).outs[0] == row_view(0, codec),
        reduce_joint(codec).outs[1] == row_view(1, codec),
        reduce_names().ins.len() == 2,
        reduce_names().ins[0] == item_target(n_part(0)),
        reduce_names().ins[1] == item_target(n_part(1)),
        reduce_names().out == item_target(n_sum()),
{
    reveal(reduce_joint);
    reveal(reduce_names);
}

/// The all-reduce's contract and binding are its `Joint`'s.
pub proof fn lemma_reduce_joint(codec: CodecId)
    ensures
        reduce_contract(codec) == joint_contract(reduce_joint(codec)),
        reduce_binding() == joint_binding(reduce_names(), 2),
{
    reveal(reduce_contract);
    reveal(reduce_binding);
}

pub open spec fn reduce_unit(c: ContractId) -> Unit {
    Unit { contract: c, binding: reduce_binding(), stream: 0 }
}

/// The launch arguments: `b` items of `n` elements, rows packed, and the two ranks' buffers placed
/// on different devices.
pub open spec fn args_ok(args: Args, b: nat, n: nat) -> bool {
    &&& args.ints.contains_key(p_b()) && args.ints[p_b()] == b
    &&& args.ints.contains_key(p_n()) && args.ints[p_n()] == n
    &&& args.ints.contains_key(p_row()) && args.ints[p_row()] == elem_bytes() * n
    &&& args.base.contains_key(b_acc(0)) && args.base.contains_key(b_acc(1))
    &&& args.base[b_acc(0)].device != args.base[b_acc(1)].device
}

/// The batch's items name distinct steps of the one stage, and a sum and its parts have `n`
/// elements, at least one.
pub open spec fn batch_ok(w: EvaluationContext, names: Names, b: nat, n: nat) -> bool {
    &&& 0 < n
    &&& forall|i: int|
        0 <= i < b ==> {
            &&& #[trigger] names.contains_key(ItemKey { group: -2, index: i })
            &&& names[ItemKey { group: -2, index: i }].0 < w.step_graph.steps.len()
            &&& w.step_graph.steps[names[ItemKey { group: -2, index: i }].0 as int].stage
                == split_stage()
            &&& (w.operator_graph.lens)(sum_id(names, i)) == n
            &&& (w.operator_graph.lens)(part_value(names, i, 0)) == n
            &&& (w.operator_graph.lens)(part_value(names, i, 1)) == n
        }
    &&& forall|i: int, j: int|
        0 <= i < b && 0 <= j < b && i != j ==> #[trigger] names[ItemKey { group: -2, index: i }]
            != #[trigger] names[ItemKey { group: -2, index: j }]
}

/// The point of element `e` of item `i` in a row view.
pub open spec fn row_pt(i: int, e: int) -> Point {
    seq![i, 0, e]
}

/// Item `i`'s sum.
pub open spec fn sum_id(names: Names, i: int) -> ValueId {
    ValueId { step: names[ItemKey { group: -2, index: i }], node: n_sum() }
}

/// Item `i`'s part of the sum on rank `r`.
pub open spec fn part_value(names: Names, i: int, r: nat) -> ValueId {
    ValueId { step: names[ItemKey { group: -2, index: i }], node: n_part(r) }
}

} // verus!

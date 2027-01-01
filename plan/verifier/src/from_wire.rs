//! The plan that a builder proposes (`coral_plan_schema::data::DeploymentWire`) turned into the
//! checked `DeploymentData`, with a proof that nothing changed: [`deployment_of`] promises
//! `plan_is`.
//!
//! A plan is a proposal, and `verify_deployment` checks the converted value from scratch, so the
//! claim does not rest on this file. The promise says that the plan which was judged is the one
//! that the builder wrote.
//!
//! What "the same" says, and how a new field is added, is as in `model_wire`, whose relations and
//! conversions of the graph and of what it is made of are used here: each relation takes both
//! values apart with every field named and no `..`, and whoever adds a field also writes its
//! equation. The type specifications are the transparent form, which states nothing. Nothing in
//! this file is trusted.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use crate::model_wire::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::data::*;
use coral_plan_schema::declared::{DeclaredBuffer, DeclaredParam, DeclaredWire};
use coral_plan_schema::ids::*;
use coral_plan_schema::origin::{DeclarationOriginWire, JoinOriginWire, OriginPlaceWire, UnitPartWire};
use coral_plan_devices::contract_bytes::placed::{JoinOrigin, OriginData, RolePlace, UnitPart};
use vstd::prelude::*;
use coral_spec::model::value::WordKindData;

verus! {

/// Plain data of a declaration.
#[verifier::external_type_specification]
pub struct ExDeclaredWire(DeclaredWire);

/// Plain data of a declaration.
#[verifier::external_type_specification]
pub struct ExDeclaredBuffer(DeclaredBuffer);

/// Plain data of a declaration.
#[verifier::external_type_specification]
pub struct ExDeclaredParam(DeclaredParam);

/// Plain data of a declaration.
#[verifier::external_type_specification]
pub struct ExBinaryUse(BinaryUse);

// ---------------------------------------------------------------- The plain types, as Verus reads
// them
/// The fields of `UnitIxWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExUnitIxWire(UnitIxWire);

/// The fields of `BufferIxWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExBufferIxWire(BufferIxWire);

/// The fields of `ContractIxWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExContractIxWire(ContractIxWire);

/// The fields of `ParamIxWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExParamIxWire(ParamIxWire);

/// The fields of `StreamIxWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExStreamIxWire(StreamIxWire);

/// The fields of `UseWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExUseWire(UseWire);

/// The fields of `DeclarationOriginWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOriginWire(DeclarationOriginWire);

/// The fields of `JoinOriginWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExJoinOriginWire(JoinOriginWire);

/// The fields of `UnitPartWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExUnitPartWire(UnitPartWire);

/// The fields of `OriginPlaceWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOriginPlaceWire(OriginPlaceWire);

/// The cases of `RewriteWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExRewriteWire(RewriteWire);

/// The cases of `VarWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExVarWire(VarWire);

/// The fields of `LinearWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExLinearWire(LinearWire);

/// The cases of `WordKindWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExWordKindWire(WordKindWire);

/// The fields of `WordWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExWordWire(WordWire);

/// The fields of `AffineWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExAffineWire(AffineWire);

/// The fields of `CellWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExCellWire(CellWire);

/// The fields of `ViewWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExViewWire(ViewWire);

/// The fields of `PinWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPinWire(PinWire);

/// The fields of `TargetWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExTargetWire(TargetWire);

/// The fields of `FamilyWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExFamilyWire(FamilyWire);

/// The cases of `AssertWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExAssertWire(AssertWire);

/// The cases of `ArgWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExArgWire(ArgWire);

/// The fields of `LaunchWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExLaunchWire(LaunchWire);

/// The fields of `EventWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExEventWire(EventWire);

/// The fields of `OwnItemsWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOwnItemsWire(OwnItemsWire);

/// The cases of `OperandWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOperandWire(OperandWire);

/// The fields of `PortWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPortWire(PortWire);

/// The fields of `BodyNodeWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExBodyNodeWire(BodyNodeWire);

/// The fields of `OutputWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOutputWire(OutputWire);

/// The fields of `ContractWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExContractWire(ContractWire);

/// The fields of `BindingWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExBindingWire(BindingWire);

/// The cases of `SrcWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExSrcWire(SrcWire);

/// The fields of `EventSrcsWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExEventSrcsWire(EventSrcsWire);

/// The fields of `UnitWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExUnitWire(UnitWire);

/// The fields of `AllocWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExAllocWire(AllocWire);

/// The fields of `BufferWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExBufferWire(BufferWire);

/// The fields of `FrameWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExFrameWire(FrameWire);

/// The cases of `ValSrcWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExValSrcWire(ValSrcWire);

/// The fields of `HintWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExHintWire(HintWire);

/// The fields of `ReindexWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExReindexWire(ReindexWire);

/// The fields of `AliasWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExAliasWire(AliasWire);

/// The fields of `LiveWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExLiveWire(LiveWire);

/// The fields of `PieceWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPieceWire(PieceWire);

/// The cases of `ProofHintWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExProofHintWire(ProofHintWire);

/// The fields of `PlanWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPlanWire(PlanWire);

/// The cases of `DeviceKindWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExDeviceKindWire(DeviceKindWire);

/// The fields of `DeviceWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExDeviceWire(DeviceWire);

/// The fields of `PolicyWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPolicyWire(PolicyWire);

/// The fields of `DeploymentWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExDeploymentWire(DeploymentWire);

// ---------------------------------------------------------------- What "the same" says
/// The same optional value: none on both sides, or two values that `same` relates.
#[verifier::opaque]
pub open spec fn same_option<A, B>(
    w: Option<A>,
    m: Option<B>,
    same: spec_fn(A, B) -> bool,
) -> bool {
    match w {
        Some(a) => m matches Some(b) && same(a, b),
        None => m is None,
    }
}

/// The same unit index.
#[verifier::opaque]
pub open spec fn same_unit_ix(w: UnitIxWire, m: UnitIx) -> bool {
    let UnitIxWire(ix) = w;
    let UnitIx(m_ix) = m;
    ix == m_ix
}

/// The same buffer index.
#[verifier::opaque]
pub open spec fn same_buffer_ix(w: BufferIxWire, m: BufferIx) -> bool {
    let BufferIxWire(ix) = w;
    let BufferIx(m_ix) = m;
    ix == m_ix
}

/// The same contract index.
#[verifier::opaque]
pub open spec fn same_contract_ix(w: ContractIxWire, m: ContractIx) -> bool {
    let ContractIxWire(ix) = w;
    let ContractIx(m_ix) = m;
    ix == m_ix
}

/// The same parameter index.
#[verifier::opaque]
pub open spec fn same_param_ix(w: ParamIxWire, m: ParamIx) -> bool {
    let ParamIxWire(ix) = w;
    let ParamIx(m_ix) = m;
    ix == m_ix
}

/// The same stream index.
#[verifier::opaque]
pub open spec fn same_stream_ix(w: StreamIxWire, m: StreamIx) -> bool {
    let StreamIxWire(ix) = w;
    let StreamIx(m_ix) = m;
    ix == m_ix
}

/// The same use of a copy.
#[verifier::opaque]
pub open spec fn same_use(w: UseWire, m: UseData) -> bool {
    let UseWire { consumer, input, copy } = w;
    let UseData { consumer: m_consumer, input: m_input, copy: m_copy } = m;
    &&& same_node_id(consumer, m_consumer)
    &&& input == m_input
    &&& copy == m_copy
}

/// The same rewrite of a node.
#[verifier::opaque]
pub open spec fn same_rewrite(w: RewriteWire, m: RewriteData) -> bool {
    match w {
        RewriteWire::Identity => m is Identity,
        RewriteWire::Partition { axis, extent, parts } => {
            &&& m matches RewriteData::Partition { axis: m_axis, extent: m_extent, parts: m_parts }
            &&& same_axis(axis, m_axis)
            &&& extent == m_extent
            &&& same_list(
                parts@,
                m_parts@,
                |a: IntervalsWire, b: IntervalsData| same_intervals(a, b),
            )
        },
        RewriteWire::Replicate { copies, uses } => {
            &&& m matches RewriteData::Replicate { copies: m_copies, uses: m_uses }
            &&& copies == m_copies
            &&& same_list(uses@, m_uses@, |a: UseWire, b: UseData| same_use(a, b))
        },
        RewriteWire::ProvedLaw { law, added } => {
            &&& m matches RewriteData::ProvedLaw { law: m_law, added: m_added }
            &&& law == m_law
            &&& added == m_added
        },
    }
}

/// The same variable.
#[verifier::opaque]
pub open spec fn same_var(w: VarWire, m: VarData) -> bool {
    match w {
        VarWire::Dim(x) => m matches VarData::Dim(m_x) && x == m_x,
        VarWire::Param(x) => m matches VarData::Param(m_x) && same_param_ix(x, m_x),
        VarWire::ItemDiv(x) => m matches VarData::ItemDiv(m_x) && x == m_x,
        VarWire::ItemMod(x) => m matches VarData::ItemMod(m_x) && x == m_x,
    }
}

/// The same term: a factor and its variable.
#[verifier::opaque]
pub open spec fn same_term(w: (i64, VarWire), m: (i64, VarData)) -> bool {
    &&& w.0 == m.0
    &&& same_var(w.1, m.1)
}

/// The same linear form.
#[verifier::opaque]
pub open spec fn same_linear(w: LinearWire, m: LinearData) -> bool {
    let LinearWire { constant, terms, stride_terms } = w;
    let LinearData { constant: m_constant, terms: m_terms, stride_terms: m_stride_terms } = m;
    &&& constant == m_constant
    &&& same_list(terms@, m_terms@, |a: (i64, VarWire), b: (i64, VarData)| same_term(a, b))
    &&& stride_terms@ == m_stride_terms@
}

/// The same kind of word.
#[verifier::opaque]
pub open spec fn same_word_kind(w: WordKindWire, m: WordKindData) -> bool {
    match w {
        WordKindWire::U8 => m is U8,
        WordKindWire::U32 => m is U32,
        WordKindWire::I32 => m is I32,
        WordKindWire::U64 => m is U64,
        WordKindWire::I64 => m is I64,
    }
}

/// The same word of a buffer.
#[verifier::opaque]
pub open spec fn same_word(w: WordWire, m: WordData) -> bool {
    let WordWire { buffer, index, kind } = w;
    let WordData { buffer: m_buffer, index: m_index, kind: m_kind } = m;
    &&& same_buffer_ix(buffer, m_buffer)
    &&& same_linear(index, m_index)
    &&& same_word_kind(kind, m_kind)
}

/// The same term over a word: a factor and the word.
#[verifier::opaque]
pub open spec fn same_word_term(w: (i64, WordWire), m: (i64, WordData)) -> bool {
    &&& w.0 == m.0
    &&& same_word(w.1, m.1)
}

/// The same affine form.
#[verifier::opaque]
pub open spec fn same_affine(w: AffineWire, m: AffineData) -> bool {
    let AffineWire { linear, words } = w;
    let AffineData { linear: m_linear, words: m_words } = m;
    &&& same_linear(linear, m_linear)
    &&& same_list(words@, m_words@, |a: (i64, WordWire), b: (i64, WordData)| same_word_term(a, b))
}

/// The same cell.
#[verifier::opaque]
pub open spec fn same_cell(w: CellWire, m: CellData) -> bool {
    let CellWire { buffer, offset, width } = w;
    let CellData { buffer: m_buffer, offset: m_offset, width: m_width } = m;
    &&& same_buffer_ix(buffer, m_buffer)
    &&& same_affine(offset, m_offset)
    &&& width == m_width
}

/// The same view.
#[verifier::opaque]
pub open spec fn same_view(w: ViewWire, m: ViewData) -> bool {
    let ViewWire { rank, bounds, guards, cells, write_units, codec, lane } = w;
    let ViewData {
        rank: m_rank,
        bounds: m_bounds,
        guards: m_guards,
        cells: m_cells,
        write_units: m_write_units,
        codec: m_codec,
        lane: m_lane,
    } = m;
    &&& rank == m_rank
    &&& same_list(bounds@, m_bounds@, |a: LinearWire, b: LinearData| same_linear(a, b))
    &&& same_list(guards@, m_guards@, |a: AffineWire, b: AffineData| same_affine(a, b))
    &&& same_list(cells@, m_cells@, |a: CellWire, b: CellData| same_cell(a, b))
    &&& same_list(write_units@, m_write_units@, |a: CellWire, b: CellData| same_cell(a, b))
    &&& codec == m_codec
    &&& same_linear(lane, m_lane)
}

/// The same pin.
#[verifier::opaque]
pub open spec fn same_pin(w: PinWire, m: PinData) -> bool {
    let PinWire { guards, count } = w;
    let PinData { guards: m_guards, count: m_count } = m;
    &&& same_list(guards@, m_guards@, |a: AffineWire, b: AffineData| same_affine(a, b))
    &&& same_linear(count, m_count)
}

/// The same target.
#[verifier::opaque]
pub open spec fn same_target(w: TargetWire, m: TargetData) -> bool {
    let TargetWire { node, group, index, element, pin } = w;
    let TargetData {
        node: m_node,
        group: m_group,
        index: m_index,
        element: m_element,
        pin: m_pin,
    } = m;
    &&& same_node_id(node, m_node)
    &&& same_affine(group, m_group)
    &&& same_affine(index, m_index)
    &&& same_affine(element, m_element)
    &&& same_option(pin, m_pin, |a: PinWire, b: PinData| same_pin(a, b))
}

/// The same family of values.
#[verifier::opaque]
pub open spec fn same_family(w: FamilyWire, m: FamilyData) -> bool {
    let FamilyWire { rank, bounds, guards, value } = w;
    let FamilyData { rank: m_rank, bounds: m_bounds, guards: m_guards, value: m_value } = m;
    &&& rank == m_rank
    &&& same_list(bounds@, m_bounds@, |a: LinearWire, b: LinearData| same_linear(a, b))
    &&& same_list(guards@, m_guards@, |a: AffineWire, b: AffineData| same_affine(a, b))
    &&& same_affine(value, m_value)
}

/// The same fact.
#[verifier::opaque]
pub open spec fn same_assert(w: AssertWire, m: AssertData) -> bool {
    match w {
        AssertWire::Stores { view, target } => {
            &&& m matches AssertData::Stores { view: m_view, target: m_target }
            &&& same_view(view, m_view)
            &&& same_target(target, m_target)
        },
        AssertWire::AllHold { rank, bounds, guards, conclusion } => {
            &&& m matches AssertData::AllHold {
                rank: m_rank,
                bounds: m_bounds,
                guards: m_guards,
                conclusion: m_conclusion,
            }
            &&& rank == m_rank
            &&& same_list(bounds@, m_bounds@, |a: LinearWire, b: LinearData| same_linear(a, b))
            &&& same_list(guards@, m_guards@, |a: AffineWire, b: AffineData| same_affine(a, b))
            &&& same_affine(conclusion, m_conclusion)
        },
        AssertWire::Distinct { rank, bounds, guards, value } => {
            &&& m matches AssertData::Distinct {
                rank: m_rank,
                bounds: m_bounds,
                guards: m_guards,
                value: m_value,
            }
            &&& rank == m_rank
            &&& same_list(bounds@, m_bounds@, |a: LinearWire, b: LinearData| same_linear(a, b))
            &&& same_list(guards@, m_guards@, |a: AffineWire, b: AffineData| same_affine(a, b))
            &&& same_affine(value, m_value)
        },
        AssertWire::Apart { left, right } => {
            &&& m matches AssertData::Apart { left: m_left, right: m_right }
            &&& same_family(left, m_left)
            &&& same_family(right, m_right)
        },
    }
}

/// The same argument of a launch.
#[verifier::opaque]
pub open spec fn same_arg(w: ArgWire, m: ArgData) -> bool {
    match w {
        ArgWire::Ptr { buffer, offset } => {
            &&& m matches ArgData::Ptr { buffer: m_buffer, offset: m_offset }
            &&& same_buffer_ix(buffer, m_buffer)
            &&& same_affine(offset, m_offset)
        },
        ArgWire::Scalar { value, width } => {
            &&& m matches ArgData::Scalar { value: m_value, width: m_width }
            &&& same_affine(value, m_value)
            &&& width == m_width
        },
        ArgWire::Null => m is Null,
    }
}

/// The same launch.
#[verifier::opaque]
pub open spec fn same_launch(w: LaunchWire, m: LaunchData) -> bool {
    let LaunchWire { kernel, rank, device, digest, grid, block, peer, args, comm } = w;
    let LaunchData {
        kernel: m_kernel,
        rank: m_rank,
        device: m_device,
        digest: m_digest,
        grid: m_grid,
        block: m_block,
        peer: m_peer,
        args: m_args,
        comm: m_comm,
    } = m;
    &&& kernel == m_kernel
    &&& rank == m_rank
    &&& device == m_device
    &&& digest@ == m_digest@
    &&& same_list(grid@, m_grid@, |a: AffineWire, b: AffineData| same_affine(a, b))
    &&& same_list(block@, m_block@, |a: AffineWire, b: AffineData| same_affine(a, b))
    &&& peer == m_peer
    &&& same_list(args@, m_args@, |a: ArgWire, b: ArgData| same_arg(a, b))
    &&& comm == m_comm
}

/// The same event.
#[verifier::opaque]
pub open spec fn same_event(w: EventWire, m: EventData) -> bool {
    let EventWire { launches, preds, reads, writes, int_pre, int_post } = w;
    let EventData {
        launches: m_launches,
        preds: m_preds,
        reads: m_reads,
        writes: m_writes,
        int_pre: m_int_pre,
        int_post: m_int_post,
    } = m;
    &&& same_list(launches@, m_launches@, |a: LaunchWire, b: LaunchData| same_launch(a, b))
    &&& preds@ == m_preds@
    &&& same_list(reads@, m_reads@, |a: ViewWire, b: ViewData| same_view(a, b))
    &&& same_list(writes@, m_writes@, |a: ViewWire, b: ViewData| same_view(a, b))
    &&& same_list(int_pre@, m_int_pre@, |a: AssertWire, b: AssertData| same_assert(a, b))
    &&& same_list(int_post@, m_int_post@, |a: AssertWire, b: AssertData| same_assert(a, b))
}

/// The same items of an extended operand.
#[verifier::opaque]
pub open spec fn same_own_items(w: OwnItemsWire, m: OwnItemsData) -> bool {
    let OwnItemsWire { last, every } = w;
    let OwnItemsData { last: m_last, every: m_every } = m;
    same_affine(last, m_last) && every == m_every
}

/// The same operand.
#[verifier::opaque]
pub open spec fn same_operand(w: OperandWire, m: OperandData) -> bool {
    match w {
        OperandWire::Input(x) => m matches OperandData::Input(m_x) && x == m_x,
        OperandWire::Body(x) => m matches OperandData::Body(m_x) && x == m_x,
        OperandWire::Carry { init, body, cont } => m matches OperandData::Carry {
            init: m_init,
            body: m_body,
            cont: m_cont,
        } && init == m_init && body == m_body && same_affine(cont, m_cont),
        OperandWire::Extended { init, body, count, own } => m matches OperandData::Extended {
            init: m_init,
            body: m_body,
            count: m_count,
            own: m_own,
        } && init == m_init && body == m_body && same_affine(count, m_count) && same_own_items(
            own,
            m_own,
        ),
    }
}

/// The same input of a contract.
#[verifier::opaque]
pub open spec fn same_port(w: PortWire, m: PortData) -> bool {
    let PortWire { view, members, zero, mirror, pin } = w;
    let PortData { view: m_view, members: m_members, zero: m_zero, mirror: m_mirror, pin: m_pin } =
        m;
    &&& same_view(view, m_view)
    &&& same_affine(members, m_members)
    &&& same_list(zero@, m_zero@, |a: AffineWire, b: AffineData| same_affine(a, b))
    &&& mirror == m_mirror
    &&& same_option(pin, m_pin, |a: PinWire, b: PinData| same_pin(a, b))
}

/// The same node of a contract's body.
#[verifier::opaque]
pub open spec fn same_body_node(w: BodyNodeWire, m: BodyNodeData) -> bool {
    let BodyNodeWire { op, args, len } = w;
    let BodyNodeData { op: m_op, args: m_args, len: m_len } = m;
    &&& op == m_op
    &&& same_list(args@, m_args@, |a: OperandWire, b: OperandData| same_operand(a, b))
    &&& same_affine(len, m_len)
}

/// The same output of a contract.
#[verifier::opaque]
pub open spec fn same_output(w: OutputWire, m: OutputData) -> bool {
    let OutputWire { view, source, live, pin } = w;
    let OutputData { view: m_view, source: m_source, live: m_live, pin: m_pin } = m;
    &&& same_view(view, m_view)
    &&& same_operand(source, m_source)
    &&& same_list(live@, m_live@, |a: AffineWire, b: AffineData| same_affine(a, b))
    &&& same_option(pin, m_pin, |a: PinWire, b: PinData| same_pin(a, b))
}

/// The same contract.
#[verifier::opaque]
pub open spec fn same_contract(w: ContractWire, m: ContractData) -> bool {
    let ContractWire { events, items, inputs, body, outputs } = w;
    let ContractData {
        events: m_events,
        items: m_items,
        inputs: m_inputs,
        body: m_body,
        outputs: m_outputs,
    } = m;
    &&& same_list(events@, m_events@, |a: EventWire, b: EventData| same_event(a, b))
    &&& same_affine(items, m_items)
    &&& same_list(inputs@, m_inputs@, |a: PortWire, b: PortData| same_port(a, b))
    &&& same_list(body@, m_body@, |a: BodyNodeWire, b: BodyNodeData| same_body_node(a, b))
    &&& same_list(outputs@, m_outputs@, |a: OutputWire, b: OutputData| same_output(a, b))
}

/// The same binding of a unit.
#[verifier::opaque]
pub open spec fn same_binding(w: BindingWire, m: BindingData) -> bool {
    let BindingWire { body_nodes, item_group, item_index, inputs, outputs } = w;
    let BindingData {
        body_nodes: m_body_nodes,
        item_group: m_item_group,
        item_index: m_item_index,
        inputs: m_inputs,
        outputs: m_outputs,
    } = m;
    &&& same_list(body_nodes@, m_body_nodes@, |a: NodeIdWire, b: NodeIdData| same_node_id(a, b))
    &&& same_affine(item_group, m_item_group)
    &&& same_affine(item_index, m_item_index)
    &&& same_list(inputs@, m_inputs@, |a: TargetWire, b: TargetData| same_target(a, b))
    &&& same_list(outputs@, m_outputs@, |a: TargetWire, b: TargetData| same_target(a, b))
}

/// The same source of a fact.
#[verifier::opaque]
pub open spec fn same_src(w: SrcWire, m: SrcData) -> bool {
    match w {
        SrcWire::Entry(x) => m matches SrcData::Entry(m_x) && x == m_x,
        SrcWire::Args => m is Args,
        SrcWire::Post { unit, event, index } => {
            &&& m matches SrcData::Post { unit: m_unit, event: m_event, index: m_index }
            &&& unit == m_unit
            &&& event == m_event
            &&& index == m_index
        },
    }
}

/// The same sources of an event's facts.
#[verifier::opaque]
pub open spec fn same_event_srcs(w: EventSrcsWire, m: EventFactSourcesData) -> bool {
    let EventSrcsWire { srcs } = w;
    let EventFactSourcesData { srcs: m_srcs } = m;
    same_list(srcs@, m_srcs@, |a: SrcWire, b: SrcData| same_src(a, b))
}

/// The same unit.
#[verifier::opaque]
pub open spec fn same_unit(w: UnitWire, m: UnitData) -> bool {
    let UnitWire { contract, binding, stream, waits, int_srcs } = w;
    let UnitData {
        contract: m_contract,
        binding: m_binding,
        stream: m_stream,
        waits: m_waits,
        int_srcs: m_int_srcs,
    } = m;
    &&& same_contract_ix(contract, m_contract)
    &&& same_binding(binding, m_binding)
    &&& same_stream_ix(stream, m_stream)
    &&& same_list(waits@, m_waits@, |a: UnitIxWire, b: UnitIx| same_unit_ix(a, b))
    &&& same_list(
        int_srcs@,
        m_int_srcs@,
        |a: EventSrcsWire, b: EventFactSourcesData| same_event_srcs(a, b),
    )
}

/// The same allocation.
#[verifier::opaque]
pub open spec fn same_alloc(w: AllocWire, m: AllocData) -> bool {
    let AllocWire { device, tiles } = w;
    let AllocData { device: m_device, tiles: m_tiles } = m;
    &&& device == m_device
    &&& same_list(tiles@, m_tiles@, |a: LinearWire, b: LinearData| same_linear(a, b))
}

/// The same buffer.
#[verifier::opaque]
pub open spec fn same_buffer(w: BufferWire, m: BufferData) -> bool {
    let BufferWire { alloc, first, count } = w;
    let BufferData { alloc: m_alloc, first: m_first, count: m_count } = m;
    &&& alloc == m_alloc
    &&& first == m_first
    &&& count == m_count
}

/// The same frame.
#[verifier::opaque]
pub open spec fn same_frame(w: FrameWire, m: FrameData) -> bool {
    let FrameWire { params, allocs, buffers } = w;
    let FrameData { params: m_params, allocs: m_allocs, buffers: m_buffers } = m;
    &&& params@ == m_params@
    &&& same_list(allocs@, m_allocs@, |a: AllocWire, b: AllocData| same_alloc(a, b))
    &&& same_list(buffers@, m_buffers@, |a: BufferWire, b: BufferData| same_buffer(a, b))
}

/// The same source of a value.
#[verifier::opaque]
pub open spec fn same_val_src(w: ValSrcWire, m: ValSrcData) -> bool {
    match w {
        ValSrcWire::Entry(x) => m matches ValSrcData::Entry(m_x) && x == m_x,
        ValSrcWire::Out { unit, output } => {
            &&& m matches ValSrcData::Out { unit: m_unit, output: m_output }
            &&& same_unit_ix(unit, m_unit)
            &&& output == m_output
        },
    }
}

/// The same hint.
#[verifier::opaque]
pub open spec fn same_hint(w: HintWire, m: MultipliersData) -> bool {
    let HintWire { pairs } = w;
    let MultipliersData { pairs: m_pairs } = m;
    pairs@ == m_pairs@
}

/// The same change of index.
#[verifier::opaque]
pub open spec fn same_reindex(w: ReindexWire, m: ReindexData) -> bool {
    let ReindexWire { sig, hints } = w;
    let ReindexData { sig: m_sig, hints: m_hints } = m;
    &&& same_list(sig@, m_sig@, |a: LinearWire, b: LinearData| same_linear(a, b))
    &&& same_list(hints@, m_hints@, |a: HintWire, b: MultipliersData| same_hint(a, b))
}

/// The same alias.
#[verifier::opaque]
pub open spec fn same_alias(w: AliasWire, m: EqualBlockWordData) -> bool {
    let AliasWire { index, bound, hints, pairs } = w;
    let EqualBlockWordData { index: m_index, bound: m_bound, hints: m_hints, pairs: m_pairs } = m;
    &&& same_linear(index, m_index)
    &&& bound == m_bound
    &&& same_list(hints@, m_hints@, |a: HintWire, b: MultipliersData| same_hint(a, b))
    &&& pairs@ == m_pairs@
}

/// The same live fact.
#[verifier::opaque]
pub open spec fn same_live(w: LiveWire, m: FactInstanceData) -> bool {
    let LiveWire { fact, map } = w;
    let FactInstanceData { fact: m_fact, map: m_map } = m;
    &&& fact == m_fact
    &&& same_reindex(map, m_map)
}

/// The same piece of a read's value.
#[verifier::opaque]
pub open spec fn same_piece(w: PieceWire, m: PieceData) -> bool {
    let PieceWire { src, reindex, facts, live, alias } = w;
    let PieceData { src: m_src, reindex: m_reindex, facts: m_facts, live: m_live, alias: m_alias } =
        m;
    &&& same_val_src(src, m_src)
    &&& same_reindex(reindex, m_reindex)
    &&& same_list(facts@, m_facts@, |a: SrcWire, b: SrcData| same_src(a, b))
    &&& same_list(live@, m_live@, |a: LiveWire, b: FactInstanceData| same_live(a, b))
    &&& same_list(alias@, m_alias@, |a: AliasWire, b: EqualBlockWordData| same_alias(a, b))
}

/// The same proof hint.
#[verifier::opaque]
pub open spec fn same_proof_hint(w: ProofHintWire, m: ProofHint) -> bool {
    match w {
        ProofHintWire::Pieces { unit, port, guards, pieces } => {
            &&& m matches ProofHint::Pieces {
                unit: m_unit,
                port: m_port,
                guards: m_guards,
                pieces: m_pieces,
            }
            &&& same_option(unit, m_unit, |a: UnitIxWire, b: UnitIx| same_unit_ix(a, b))
            &&& port == m_port
            &&& same_list(guards@, m_guards@, |a: AffineWire, b: AffineData| same_affine(a, b))
            &&& same_list(pieces@, m_pieces@, |a: PieceWire, b: PieceData| same_piece(a, b))
        },
    }
}

/// The same list of captured parameters.
#[verifier::opaque]
pub open spec fn same_captured(w: Vec<ParamIxWire>, m: Vec<ParamIx>) -> bool {
    same_list(w@, m@, |a: ParamIxWire, b: ParamIx| same_param_ix(a, b))
}

/// The same step plan.
#[verifier::opaque]
pub open spec fn same_plan(w: PlanWire, m: PlanData) -> bool {
    let PlanWire { units, streams, entry, exit, exit_srcs, frame, captured, hints } = w;
    let PlanData {
        units: m_units,
        streams: m_streams,
        entry: m_entry,
        exit: m_exit,
        exit_srcs: m_exit_srcs,
        frame: m_frame,
        captured: m_captured,
        hints: m_hints,
    } = m;
    &&& same_list(units@, m_units@, |a: UnitWire, b: UnitData| same_unit(a, b))
    &&& streams == m_streams
    &&& same_list(entry@, m_entry@, |a: AssertWire, b: AssertData| same_assert(a, b))
    &&& same_list(exit@, m_exit@, |a: AssertWire, b: AssertData| same_assert(a, b))
    &&& same_list(exit_srcs@, m_exit_srcs@, |a: SrcWire, b: SrcData| same_src(a, b))
    &&& same_frame(frame, m_frame)
    &&& same_option(
        captured,
        m_captured,
        |a: Vec<ParamIxWire>, b: Vec<ParamIx>| same_captured(a, b),
    )
    &&& same_list(hints@, m_hints@, |a: ProofHintWire, b: ProofHint| same_proof_hint(a, b))
}

/// The same kind of device.
#[verifier::opaque]
pub open spec fn same_device_kind(w: DeviceKindWire, m: DeviceKindData) -> bool {
    match w {
        DeviceKindWire::Host => m is Host,
        DeviceKindWire::Device { backend } => {
            &&& m matches DeviceKindData::Device { backend: m_backend }
            &&& backend@ == m_backend@
        },
    }
}

/// The same device.
#[verifier::opaque]
pub open spec fn same_device(w: DeviceWire, m: DeviceData) -> bool {
    let DeviceWire { node, kind, ordinal } = w;
    let DeviceData { node: m_node, kind: m_kind, ordinal: m_ordinal } = m;
    &&& node == m_node
    &&& same_device_kind(kind, m_kind)
    &&& ordinal == m_ordinal
}

/// The same policy.
#[verifier::opaque]
pub open spec fn same_policy(w: PolicyWire, m: PolicyData) -> bool {
    let PolicyWire { ops, codecs, decode, laws, parts } = w;
    let PolicyData {
        ops: m_ops,
        codecs: m_codecs,
        decode: m_decode,
        laws: m_laws,
        parts: m_parts,
    } = m;
    &&& same_list(
        ops@,
        m_ops@,
        |a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b),
    )
    &&& same_list(
        codecs@,
        m_codecs@,
        |a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b),
    )
    &&& same_list(
        decode@,
        m_decode@,
        |a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b),
    )
    &&& same_list(
        laws@,
        m_laws@,
        |a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b),
    )
    &&& same_list(
        parts@,
        m_parts@,
        |a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b),
    )
}

/// **The same plan**: `m` is what the plain `w` says, field by field. A plan is still a proposal,
/// and `verify_deployment` judges `m` from scratch; this says that what it judged is what the
/// builder wrote.
#[verifier::opaque]
pub open spec fn plan_is(w: DeploymentWire, m: DeploymentData) -> bool {
    let DeploymentWire { policy, devices, reference_graph: g1, cert, contracts, plans } = w;
    let DeploymentData {
        policy: m_policy,
        devices: m_devices,
        reference_graph: m_reference_graph,
        cert: m_cert,
        contracts: m_contracts,
        plans: m_plans,
    } = m;
    &&& same_policy(policy, m_policy)
    &&& same_list(devices@, m_devices@, |a: DeviceWire, b: DeviceData| same_device(a, b))
    &&& same_graph(g1, m_reference_graph)
    &&& same_list(cert@, m_cert@, |a: RewriteWire, b: RewriteData| same_rewrite(a, b))
    &&& same_list(contracts@, m_contracts@, |a: ContractWire, b: ContractData| same_contract(a, b))
    &&& same_list(plans@, m_plans@, |a: PlanWire, b: PlanData| same_plan(a, b))
}

// ---------------------------------------------------------------- The conversion
/// An optional value: `one` turns a value into one that `same` relates to it.
fn option_of<A, B, F: Fn(A) -> B>(w: Option<A>, one: F, same: Ghost<spec_fn(A, B) -> bool>) -> (m:
    Option<B>)
    requires
        forall|a: A| #[trigger] one.requires((a,)),
        forall|a: A, b: B| #[trigger] one.ensures((a,), b) ==> same@(a, b),
    ensures
        same_option(w, m, same@),
{
    reveal(same_option);
    w.map(one)
}

fn unit_ix_of(w: UnitIxWire) -> (m: UnitIx)
    ensures
        same_unit_ix(w, m),
{
    reveal(same_unit_ix);
    let UnitIxWire(ix) = w;
    UnitIx(ix)
}

fn buffer_ix_of(w: BufferIxWire) -> (m: BufferIx)
    ensures
        same_buffer_ix(w, m),
{
    reveal(same_buffer_ix);
    let BufferIxWire(ix) = w;
    BufferIx(ix)
}

fn contract_ix_of(w: ContractIxWire) -> (m: ContractIx)
    ensures
        same_contract_ix(w, m),
{
    reveal(same_contract_ix);
    let ContractIxWire(ix) = w;
    ContractIx(ix)
}

fn param_ix_of(w: ParamIxWire) -> (m: ParamIx)
    ensures
        same_param_ix(w, m),
{
    reveal(same_param_ix);
    let ParamIxWire(ix) = w;
    ParamIx(ix)
}

fn stream_ix_of(w: StreamIxWire) -> (m: StreamIx)
    ensures
        same_stream_ix(w, m),
{
    reveal(same_stream_ix);
    let StreamIxWire(ix) = w;
    StreamIx(ix)
}

fn use_of(w: UseWire) -> (m: UseData)
    ensures
        same_use(w, m),
{
    reveal(same_use);
    let UseWire { consumer, input, copy } = w;
    UseData { consumer: node_id_of(consumer), input, copy }
}

fn rewrite_of(w: RewriteWire) -> (m: RewriteData)
    ensures
        same_rewrite(w, m),
{
    reveal(same_rewrite);
    match w {
        RewriteWire::Identity => RewriteData::Identity,
        RewriteWire::Partition { axis, extent, parts } => RewriteData::Partition {
            axis: axis_of(axis),
            extent,
            parts: list_of(
                parts,
                intervals_of,
                Ghost(|a: IntervalsWire, b: IntervalsData| same_intervals(a, b)),
            ),
        },
        RewriteWire::Replicate { copies, uses } => RewriteData::Replicate {
            copies,
            uses: list_of(uses, use_of, Ghost(|a: UseWire, b: UseData| same_use(a, b))),
        },
        RewriteWire::ProvedLaw { law, added } => RewriteData::ProvedLaw { law, added },
    }
}

fn var_of(w: VarWire) -> (m: VarData)
    ensures
        same_var(w, m),
{
    reveal(same_var);
    match w {
        VarWire::Dim(x) => VarData::Dim(x),
        VarWire::Param(x) => VarData::Param(param_ix_of(x)),
        VarWire::ItemDiv(x) => VarData::ItemDiv(x),
        VarWire::ItemMod(x) => VarData::ItemMod(x),
    }
}

fn term_of(w: (i64, VarWire)) -> (m: (i64, VarData))
    ensures
        same_term(w, m),
{
    reveal(same_term);
    let (factor, of) = w;
    (factor, var_of(of))
}

fn linear_of(w: LinearWire) -> (m: LinearData)
    ensures
        same_linear(w, m),
{
    reveal(same_linear);
    let LinearWire { constant, terms, stride_terms } = w;
    LinearData {
        constant,
        terms: list_of(
            terms,
            term_of,
            Ghost(|a: (i64, VarWire), b: (i64, VarData)| same_term(a, b)),
        ),
        stride_terms,
    }
}

fn word_kind_of(w: WordKindWire) -> (m: WordKindData)
    ensures
        same_word_kind(w, m),
{
    reveal(same_word_kind);
    match w {
        WordKindWire::U8 => WordKindData::U8,
        WordKindWire::U32 => WordKindData::U32,
        WordKindWire::I32 => WordKindData::I32,
        WordKindWire::U64 => WordKindData::U64,
        WordKindWire::I64 => WordKindData::I64,
    }
}

fn word_of(w: WordWire) -> (m: WordData)
    ensures
        same_word(w, m),
{
    reveal(same_word);
    let WordWire { buffer, index, kind } = w;
    WordData { buffer: buffer_ix_of(buffer), index: linear_of(index), kind: word_kind_of(kind) }
}

fn word_term_of(w: (i64, WordWire)) -> (m: (i64, WordData))
    ensures
        same_word_term(w, m),
{
    reveal(same_word_term);
    let (factor, of) = w;
    (factor, word_of(of))
}

fn affine_of(w: AffineWire) -> (m: AffineData)
    ensures
        same_affine(w, m),
{
    reveal(same_affine);
    let AffineWire { linear, words } = w;
    AffineData {
        linear: linear_of(linear),
        words: list_of(
            words,
            word_term_of,
            Ghost(|a: (i64, WordWire), b: (i64, WordData)| same_word_term(a, b)),
        ),
    }
}

fn cell_of(w: CellWire) -> (m: CellData)
    ensures
        same_cell(w, m),
{
    reveal(same_cell);
    let CellWire { buffer, offset, width } = w;
    CellData { buffer: buffer_ix_of(buffer), offset: affine_of(offset), width }
}

/// A view.
pub fn view_of(w: ViewWire) -> (m: ViewData)
    ensures
        same_view(w, m),
{
    reveal(same_view);
    let ViewWire { rank, bounds, guards, cells, write_units, codec, lane } = w;
    ViewData {
        rank,
        bounds: list_of(bounds, linear_of, Ghost(|a: LinearWire, b: LinearData| same_linear(a, b))),
        guards: list_of(guards, affine_of, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        cells: list_of(cells, cell_of, Ghost(|a: CellWire, b: CellData| same_cell(a, b))),
        write_units: list_of(
            write_units,
            cell_of,
            Ghost(|a: CellWire, b: CellData| same_cell(a, b)),
        ),
        codec,
        lane: linear_of(lane),
    }
}

fn pin_of(w: PinWire) -> (m: PinData)
    ensures
        same_pin(w, m),
{
    reveal(same_pin);
    let PinWire { guards, count } = w;
    PinData {
        guards: list_of(guards, affine_of, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        count: linear_of(count),
    }
}

fn target_of(w: TargetWire) -> (m: TargetData)
    ensures
        same_target(w, m),
{
    reveal(same_target);
    let TargetWire { node, group, index, element, pin } = w;
    TargetData {
        node: node_id_of(node),
        group: affine_of(group),
        index: affine_of(index),
        element: affine_of(element),
        pin: option_of(pin, pin_of, Ghost(|a: PinWire, b: PinData| same_pin(a, b))),
    }
}

fn family_of(w: FamilyWire) -> (m: FamilyData)
    ensures
        same_family(w, m),
{
    reveal(same_family);
    let FamilyWire { rank, bounds, guards, value } = w;
    FamilyData {
        rank,
        bounds: list_of(bounds, linear_of, Ghost(|a: LinearWire, b: LinearData| same_linear(a, b))),
        guards: list_of(guards, affine_of, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        value: affine_of(value),
    }
}

fn assert_of(w: AssertWire) -> (m: AssertData)
    ensures
        same_assert(w, m),
{
    reveal(same_assert);
    match w {
        AssertWire::Stores { view, target } => AssertData::Stores {
            view: view_of(view),
            target: target_of(target),
        },
        AssertWire::AllHold { rank, bounds, guards, conclusion } => AssertData::AllHold {
            rank,
            bounds: list_of(
                bounds,
                linear_of,
                Ghost(|a: LinearWire, b: LinearData| same_linear(a, b)),
            ),
            guards: list_of(
                guards,
                affine_of,
                Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
            ),
            conclusion: affine_of(conclusion),
        },
        AssertWire::Distinct { rank, bounds, guards, value } => AssertData::Distinct {
            rank,
            bounds: list_of(
                bounds,
                linear_of,
                Ghost(|a: LinearWire, b: LinearData| same_linear(a, b)),
            ),
            guards: list_of(
                guards,
                affine_of,
                Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
            ),
            value: affine_of(value),
        },
        AssertWire::Apart { left, right } => AssertData::Apart {
            left: family_of(left),
            right: family_of(right),
        },
    }
}

fn arg_of(w: ArgWire) -> (m: ArgData)
    ensures
        same_arg(w, m),
{
    reveal(same_arg);
    match w {
        ArgWire::Ptr { buffer, offset } => ArgData::Ptr {
            buffer: buffer_ix_of(buffer),
            offset: affine_of(offset),
        },
        ArgWire::Scalar { value, width } => ArgData::Scalar { value: affine_of(value), width },
        ArgWire::Null => ArgData::Null,
    }
}

fn launch_of(w: LaunchWire) -> (m: LaunchData)
    ensures
        same_launch(w, m),
{
    let at = w.device;
    launch_on(w, at)
}

/// `w` on the device `at`.
pub(crate) fn launch_on(w: LaunchWire, at: u64) -> (m: LaunchData)
    ensures
        same_launch(LaunchWire { device: at, ..w }, m),
{
    reveal(same_launch);
    let LaunchWire { kernel, rank, device: _, digest, grid, block, peer, args, comm } = w;
    LaunchData {
        kernel,
        rank,
        device: at,
        digest,
        grid: list_of(grid, affine_of, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        block: list_of(block, affine_of, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        peer,
        args: list_of(args, arg_of, Ghost(|a: ArgWire, b: ArgData| same_arg(a, b))),
        comm,
    }
}

pub(crate) fn event_of(w: EventWire) -> (m: EventData)
    ensures
        same_event(w, m),
{
    reveal(same_event);
    let EventWire { launches, preds, reads, writes, int_pre, int_post } = w;
    EventData {
        launches: list_of(
            launches,
            launch_of,
            Ghost(|a: LaunchWire, b: LaunchData| same_launch(a, b)),
        ),
        preds,
        reads: list_of(reads, view_of, Ghost(|a: ViewWire, b: ViewData| same_view(a, b))),
        writes: list_of(writes, view_of, Ghost(|a: ViewWire, b: ViewData| same_view(a, b))),
        int_pre: list_of(
            int_pre,
            assert_of,
            Ghost(|a: AssertWire, b: AssertData| same_assert(a, b)),
        ),
        int_post: list_of(
            int_post,
            assert_of,
            Ghost(|a: AssertWire, b: AssertData| same_assert(a, b)),
        ),
    }
}

fn own_items_of(w: OwnItemsWire) -> (m: OwnItemsData)
    ensures
        same_own_items(w, m),
{
    reveal(same_own_items);
    let OwnItemsWire { last, every } = w;
    OwnItemsData { last: affine_of(last), every }
}

fn operand_of(w: OperandWire) -> (m: OperandData)
    ensures
        same_operand(w, m),
{
    reveal(same_operand);
    match w {
        OperandWire::Input(x) => OperandData::Input(x),
        OperandWire::Body(x) => OperandData::Body(x),
        OperandWire::Carry { init, body, cont } => OperandData::Carry {
            init,
            body,
            cont: affine_of(cont),
        },
        OperandWire::Extended { init, body, count, own } => OperandData::Extended {
            init,
            body,
            count: affine_of(count),
            own: own_items_of(own),
        },
    }
}

fn port_of(w: PortWire) -> (m: PortData)
    ensures
        same_port(w, m),
{
    reveal(same_port);
    let PortWire { view, members, zero, mirror, pin } = w;
    PortData {
        view: view_of(view),
        members: affine_of(members),
        zero: list_of(zero, affine_of, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        mirror,
        pin: option_of(pin, pin_of, Ghost(|a: PinWire, b: PinData| same_pin(a, b))),
    }
}

fn body_node_of(w: BodyNodeWire) -> (m: BodyNodeData)
    ensures
        same_body_node(w, m),
{
    reveal(same_body_node);
    let BodyNodeWire { op, args, len } = w;
    BodyNodeData {
        op,
        args: list_of(args, operand_of, Ghost(|a: OperandWire, b: OperandData| same_operand(a, b))),
        len: affine_of(len),
    }
}

fn output_of(w: OutputWire) -> (m: OutputData)
    ensures
        same_output(w, m),
{
    reveal(same_output);
    let OutputWire { view, source, live, pin } = w;
    OutputData {
        view: view_of(view),
        source: operand_of(source),
        live: list_of(live, affine_of, Ghost(|a: AffineWire, b: AffineData| same_affine(a, b))),
        pin: option_of(pin, pin_of, Ghost(|a: PinWire, b: PinData| same_pin(a, b))),
    }
}

/// **The contract as the check reads it**, with nothing changed: of a plan, or of what a card
/// declares.
pub fn contract_of(w: ContractWire) -> (m: ContractData)
    ensures
        same_contract(w, m),
{
    reveal(same_contract);
    let ContractWire { events, items, inputs, body, outputs } = w;
    ContractData {
        events: list_of(events, event_of, Ghost(|a: EventWire, b: EventData| same_event(a, b))),
        items: affine_of(items),
        inputs: list_of(inputs, port_of, Ghost(|a: PortWire, b: PortData| same_port(a, b))),
        body: list_of(
            body,
            body_node_of,
            Ghost(|a: BodyNodeWire, b: BodyNodeData| same_body_node(a, b)),
        ),
        outputs: list_of(
            outputs,
            output_of,
            Ghost(|a: OutputWire, b: OutputData| same_output(a, b)),
        ),
    }
}

fn binding_of(w: BindingWire) -> (m: BindingData)
    ensures
        same_binding(w, m),
{
    reveal(same_binding);
    let BindingWire { body_nodes, item_group, item_index, inputs, outputs } = w;
    BindingData {
        body_nodes: list_of(
            body_nodes,
            node_id_of,
            Ghost(|a: NodeIdWire, b: NodeIdData| same_node_id(a, b)),
        ),
        item_group: affine_of(item_group),
        item_index: affine_of(item_index),
        inputs: list_of(inputs, target_of, Ghost(|a: TargetWire, b: TargetData| same_target(a, b))),
        outputs: list_of(
            outputs,
            target_of,
            Ghost(|a: TargetWire, b: TargetData| same_target(a, b)),
        ),
    }
}

fn src_of(w: SrcWire) -> (m: SrcData)
    ensures
        same_src(w, m),
{
    reveal(same_src);
    match w {
        SrcWire::Entry(x) => SrcData::Entry(x),
        SrcWire::Args => SrcData::Args,
        SrcWire::Post { unit, event, index } => SrcData::Post { unit, event, index },
    }
}

fn event_srcs_of(w: EventSrcsWire) -> (m: EventFactSourcesData)
    ensures
        same_event_srcs(w, m),
{
    reveal(same_event_srcs);
    let EventSrcsWire { srcs } = w;
    EventFactSourcesData {
        srcs: list_of(srcs, src_of, Ghost(|a: SrcWire, b: SrcData| same_src(a, b))),
    }
}

fn unit_of(w: UnitWire) -> (m: UnitData)
    ensures
        same_unit(w, m),
{
    reveal(same_unit);
    let UnitWire { contract, binding, stream, waits, int_srcs } = w;
    UnitData {
        contract: contract_ix_of(contract),
        binding: binding_of(binding),
        stream: stream_ix_of(stream),
        waits: list_of(waits, unit_ix_of, Ghost(|a: UnitIxWire, b: UnitIx| same_unit_ix(a, b))),
        int_srcs: list_of(
            int_srcs,
            event_srcs_of,
            Ghost(|a: EventSrcsWire, b: EventFactSourcesData| same_event_srcs(a, b)),
        ),
    }
}

fn alloc_of(w: AllocWire) -> (m: AllocData)
    ensures
        same_alloc(w, m),
{
    reveal(same_alloc);
    let AllocWire { device, tiles } = w;
    AllocData {
        device,
        tiles: list_of(tiles, linear_of, Ghost(|a: LinearWire, b: LinearData| same_linear(a, b))),
    }
}

fn buffer_of(w: BufferWire) -> (m: BufferData)
    ensures
        same_buffer(w, m),
{
    reveal(same_buffer);
    let BufferWire { alloc, first, count } = w;
    BufferData { alloc, first, count }
}

fn frame_of(w: FrameWire) -> (m: FrameData)
    ensures
        same_frame(w, m),
{
    reveal(same_frame);
    let FrameWire { params, allocs, buffers } = w;
    FrameData {
        params,
        allocs: list_of(allocs, alloc_of, Ghost(|a: AllocWire, b: AllocData| same_alloc(a, b))),
        buffers: list_of(
            buffers,
            buffer_of,
            Ghost(|a: BufferWire, b: BufferData| same_buffer(a, b)),
        ),
    }
}

fn val_src_of(w: ValSrcWire) -> (m: ValSrcData)
    ensures
        same_val_src(w, m),
{
    reveal(same_val_src);
    match w {
        ValSrcWire::Entry(x) => ValSrcData::Entry(x),
        ValSrcWire::Out { unit, output } => ValSrcData::Out { unit: unit_ix_of(unit), output },
    }
}

fn hint_of(w: HintWire) -> (m: MultipliersData)
    ensures
        same_hint(w, m),
{
    reveal(same_hint);
    let HintWire { pairs } = w;
    MultipliersData { pairs }
}

fn reindex_of(w: ReindexWire) -> (m: ReindexData)
    ensures
        same_reindex(w, m),
{
    reveal(same_reindex);
    let ReindexWire { sig, hints } = w;
    ReindexData {
        sig: list_of(sig, linear_of, Ghost(|a: LinearWire, b: LinearData| same_linear(a, b))),
        hints: list_of(hints, hint_of, Ghost(|a: HintWire, b: MultipliersData| same_hint(a, b))),
    }
}

fn alias_of(w: AliasWire) -> (m: EqualBlockWordData)
    ensures
        same_alias(w, m),
{
    reveal(same_alias);
    let AliasWire { index, bound, hints, pairs } = w;
    EqualBlockWordData {
        index: linear_of(index),
        bound,
        hints: list_of(hints, hint_of, Ghost(|a: HintWire, b: MultipliersData| same_hint(a, b))),
        pairs,
    }
}

fn live_of(w: LiveWire) -> (m: FactInstanceData)
    ensures
        same_live(w, m),
{
    reveal(same_live);
    let LiveWire { fact, map } = w;
    FactInstanceData { fact, map: reindex_of(map) }
}

fn piece_of(w: PieceWire) -> (m: PieceData)
    ensures
        same_piece(w, m),
{
    reveal(same_piece);
    let PieceWire { src, reindex, facts, live, alias } = w;
    PieceData {
        src: val_src_of(src),
        reindex: reindex_of(reindex),
        facts: list_of(facts, src_of, Ghost(|a: SrcWire, b: SrcData| same_src(a, b))),
        live: list_of(live, live_of, Ghost(|a: LiveWire, b: FactInstanceData| same_live(a, b))),
        alias: list_of(
            alias,
            alias_of,
            Ghost(|a: AliasWire, b: EqualBlockWordData| same_alias(a, b)),
        ),
    }
}

fn proof_hint_of(w: ProofHintWire) -> (m: ProofHint)
    ensures
        same_proof_hint(w, m),
{
    reveal(same_proof_hint);
    match w {
        ProofHintWire::Pieces { unit, port, guards, pieces } => ProofHint::Pieces {
            unit: option_of(unit, unit_ix_of, Ghost(|a: UnitIxWire, b: UnitIx| same_unit_ix(a, b))),
            port,
            guards: list_of(
                guards,
                affine_of,
                Ghost(|a: AffineWire, b: AffineData| same_affine(a, b)),
            ),
            pieces: list_of(pieces, piece_of, Ghost(|a: PieceWire, b: PieceData| same_piece(a, b))),
        },
    }
}

fn captured_of(w: Vec<ParamIxWire>) -> (m: Vec<ParamIx>)
    ensures
        same_captured(w, m),
{
    reveal(same_captured);
    list_of(w, param_ix_of, Ghost(|a: ParamIxWire, b: ParamIx| same_param_ix(a, b)))
}

fn plan_of(w: PlanWire) -> (m: PlanData)
    ensures
        same_plan(w, m),
{
    reveal(same_plan);
    let PlanWire { units, streams, entry, exit, exit_srcs, frame, captured, hints } = w;
    PlanData {
        units: list_of(units, unit_of, Ghost(|a: UnitWire, b: UnitData| same_unit(a, b))),
        streams,
        entry: list_of(entry, assert_of, Ghost(|a: AssertWire, b: AssertData| same_assert(a, b))),
        exit: list_of(exit, assert_of, Ghost(|a: AssertWire, b: AssertData| same_assert(a, b))),
        exit_srcs: list_of(exit_srcs, src_of, Ghost(|a: SrcWire, b: SrcData| same_src(a, b))),
        frame: frame_of(frame),
        captured: option_of(
            captured,
            captured_of,
            Ghost(|a: Vec<ParamIxWire>, b: Vec<ParamIx>| same_captured(a, b)),
        ),
        hints: list_of(
            hints,
            proof_hint_of,
            Ghost(|a: ProofHintWire, b: ProofHint| same_proof_hint(a, b)),
        ),
    }
}

fn device_kind_of(w: DeviceKindWire) -> (m: DeviceKindData)
    ensures
        same_device_kind(w, m),
{
    reveal(same_device_kind);
    match w {
        DeviceKindWire::Host => DeviceKindData::Host,
        DeviceKindWire::Device { backend } => DeviceKindData::Device { backend },
    }
}

fn device_of(w: DeviceWire) -> (m: DeviceData)
    ensures
        same_device(w, m),
{
    reveal(same_device);
    let DeviceWire { node, kind, ordinal } = w;
    DeviceData { node, kind: device_kind_of(kind), ordinal }
}

fn policy_of(w: PolicyWire) -> (m: PolicyData)
    ensures
        same_policy(w, m),
{
    reveal(same_policy);
    let PolicyWire { ops, codecs, decode, laws, parts } = w;
    PolicyData {
        ops: list_of(
            ops,
            registered_spec_of,
            Ghost(|a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b)),
        ),
        codecs: list_of(
            codecs,
            registered_spec_of,
            Ghost(|a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b)),
        ),
        decode: list_of(
            decode,
            registered_spec_of,
            Ghost(|a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b)),
        ),
        laws: list_of(
            laws,
            registered_spec_of,
            Ghost(|a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b)),
        ),
        parts: list_of(
            parts,
            registered_spec_of,
            Ghost(|a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b)),
        ),
    }
}

/// The plan as the checks read it, proved the same field by field. The texts and the lists of
/// numbers move.
pub fn deployment_of(plan: DeploymentWire) -> (r: DeploymentData)
    ensures
        plan_is(plan, r),
{
    reveal(plan_is);
    let DeploymentWire { policy, devices, reference_graph: g1, cert, contracts, plans } = plan;
    DeploymentData {
        policy: policy_of(policy),
        devices: list_of(
            devices,
            device_of,
            Ghost(|a: DeviceWire, b: DeviceData| same_device(a, b)),
        ),
        reference_graph: graph_of(g1),
        cert: list_of(cert, rewrite_of, Ghost(|a: RewriteWire, b: RewriteData| same_rewrite(a, b))),
        contracts: list_of(
            contracts,
            contract_of,
            Ghost(|a: ContractWire, b: ContractData| same_contract(a, b)),
        ),
        plans: list_of(plans, plan_of, Ghost(|a: PlanWire, b: PlanData| same_plan(a, b))),
    }
}

fn place_of(w: OriginPlaceWire) -> RolePlace {
    let OriginPlaceWire { buffer, offset: at } = w;
    RolePlace { buffer: buffer_ix_of(buffer), at: linear_of(at) }
}

/// The origin of a unit: of a kernel, or of the parts that it was made of.
fn origin_of(mut w: DeclarationOriginWire) -> OriginData {
    let join = w.join.take();
    let mut origin = kernel_origin_of(w);
    if let Some(JoinOriginWire { was, parts }) = join {
        let mut all: Vec<UnitPart> = Vec::new();
        for UnitPartWire { contract, origin } in parts {
            all.push(
                UnitPart { contract: contract_of(contract), origin: kernel_origin_of(origin) },
            );
        }
        origin.join = Some(JoinOrigin { was: frame_of(was), parts: all });
    }
    origin
}

fn kernel_origin_of(w: DeclarationOriginWire) -> OriginData {
    let DeclarationOriginWire {
        name,
        variant,
        sizes: args,
        places,
        params,
        ops,
        codecs,
        rank_devices: cards,
        states_values: values,
        join: _,
    } = w;
    let mut at: Vec<RolePlace> = Vec::new();
    for p in places {
        at.push(place_of(p));
    }
    let mut own: Vec<ParamIx> = Vec::new();
    for p in params {
        own.push(param_ix_of(p));
    }
    OriginData {
        name,
        variant,
        args,
        places: at,
        params: own,
        ops,
        codecs,
        cards,
        values,
        join: None,
    }
}

/// The origins as the check reads them. Nothing is promised of them: each is a hint, and the check
/// asks the declaration itself with it.
pub fn origins_of(origins: Vec<Option<DeclarationOriginWire>>) -> Vec<Option<OriginData>> {
    let mut all: Vec<Option<OriginData>> = Vec::new();
    for o in origins {
        all.push(o.map(origin_of));
    }
    all
}

} // verus!

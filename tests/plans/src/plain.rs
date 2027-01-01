//! **The plain copy of a plan and of a reference model** ([`Plain`]), for tests that compare a
//! checked value with what a builder wrote. By its own list of every type's fields: it takes the
//! checked value apart with no `..`, so a field that only one side has does not compile.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::model::{
    LeafCodecData, ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData,
};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::model::{
    LeafCodecWire, ModelWire, WeightScalesWire, CheckpointTensorWire, WeightSourceWire,
};
use coral_spec::model::value::WordKindData;

/// The plain copy of a value of the plan data.
pub trait Plain {
    /// Its plain type.
    type Wire;

    /// The copy.
    fn plain(&self) -> Self::Wire;
}

macro_rules! shared {
    ($($t:ty),*) => { $(
        impl Plain for $t {
            type Wire = $t;

            fn plain(&self) -> $t {
                self.clone()
            }
        }
    )* };
}

macro_rules! numbers {
    ($($w:ident => $d:ident,)*) => { $(
        impl Plain for $d {
            type Wire = $w;

            fn plain(&self) -> $w {
                let $d(number) = self;
                $w(*number)
            }
        }
    )* };
}

macro_rules! structs {
    ($($w:ident => $d:ident { $($f:ident),* })*) => { $(
        impl Plain for $d {
            type Wire = $w;

            fn plain(&self) -> $w {
                let $d { $($f),* } = self;
                $w { $($f: $f.plain()),* }
            }
        }
    )* };
}

macro_rules! enums {
    ($($w:ident => $d:ident { $($c:ident $(($x:ident))? $({ $($f:ident),* })?,)* })*) => { $(
        impl Plain for $d {
            type Wire = $w;

            fn plain(&self) -> $w {
                match self {
                    $($d::$c $(($x))? $({ $($f),* })? => $w::$c $(($x.plain()))? $({ $($f: $f.plain()),* })?,)*
                }
            }
        }
    )* };
}

impl<T: Plain> Plain for Vec<T> {
    type Wire = Vec<T::Wire>;

    fn plain(&self) -> Vec<T::Wire> {
        self.iter().map(T::plain).collect()
    }
}

impl<T: Plain> Plain for Option<T> {
    type Wire = Option<T::Wire>;

    fn plain(&self) -> Option<T::Wire> {
        self.as_ref().map(T::plain)
    }
}

impl<A: Plain, B: Plain> Plain for (A, B) {
    type Wire = (A::Wire, B::Wire);

    fn plain(&self) -> (A::Wire, B::Wire) {
        (self.0.plain(), self.1.plain())
    }
}

shared!(u8, u32, u64, i64, String);

numbers! {
    NodeIxWire => NodeIx,
    UnitIxWire => UnitIx,
    BufferIxWire => BufferIx,
    ContractIxWire => ContractIx,
    ParamIxWire => ParamIx,
    StreamIxWire => StreamIx,
}

impl Plain for GraphData {
    type Wire = GraphWire;

    fn plain(&self) -> GraphWire {
        let GraphData {
            nodes,
            kinds,
            laws,
            parts,
            stages,
            lens,
            padding,
        } = self;
        GraphWire {
            nodes: nodes.plain(),
            kinds: kinds.plain(),
            laws: laws.plain(),
            parts: parts.plain(),
            stages: stages.plain(),
            lens: lens.plain(),
            hist: padding.plain(),
        }
    }
}

structs! {
    NodeIdWire => NodeIdData { base, sub }
    InputWire => InputData { source, edge, lo, hi, pick }
    NodeWire => NodeData { op, inputs }
    LenRuleWire => LenRuleData { konst, coeff, of }
    LawUseWire => LawUseData { law, node, nodes, lens }
    IntervalsWire => IntervalsData { ranges }
    OpListWire => OpListData { ops }
    PartUseWire => PartUseData { op, axis, extent, parts, ops, combine, in_axes, in_slices, out_slices }
    StageWire => StageData { nodes, outputs }
    PadEdgeWire => PadEdgeData { base, steps }
    HistoryWire => PaddingSpecData { pad, padded }
    UseWire => UseData { consumer, input, copy }
    LinearWire => LinearData { constant, terms, stride_terms }
    WordWire => WordData { buffer, index, kind }
    AffineWire => AffineData { linear, words }
    OwnItemsWire => OwnItemsData { last, every }
    CellWire => CellData { buffer, offset, width }
    ViewWire => ViewData { rank, bounds, guards, cells, write_units, codec, lane }
    PinWire => PinData { guards, count }
    TargetWire => TargetData { node, group, index, element, pin }
    FamilyWire => FamilyData { rank, bounds, guards, value }
    LaunchWire => LaunchData { kernel, rank, device, digest, grid, block, peer, args, comm }
    EventWire => EventData { launches, preds, reads, writes, int_pre, int_post }
    PortWire => PortData { view, members, zero, mirror, pin }
    BodyNodeWire => BodyNodeData { op, args, len }
    OutputWire => OutputData { view, source, live, pin }
    ContractWire => ContractData { events, items, inputs, body, outputs }
    BindingWire => BindingData { body_nodes, item_group, item_index, inputs, outputs }
    EventSrcsWire => EventFactSourcesData { srcs }
    UnitWire => UnitData { contract, binding, stream, waits, int_srcs }
    AllocWire => AllocData { device, tiles }
    BufferWire => BufferData { alloc, first, count }
    FrameWire => FrameData { params, allocs, buffers }
    HintWire => MultipliersData { pairs }
    ReindexWire => ReindexData { sig, hints }
    AliasWire => EqualBlockWordData { index, bound, hints, pairs }
    LiveWire => FactInstanceData { fact, map }
    PieceWire => PieceData { src, reindex, facts, live, alias }
    PlanWire => PlanData { units, streams, entry, exit, exit_srcs, frame, captured, hints }
    DeviceWire => DeviceData { node, kind, ordinal }
    RegisteredSpecWire => RegisteredSpec { id, attributes }
    PolicyWire => PolicyData { ops, codecs, decode, laws, parts }
    CheckpointTensorWire => CheckpointTensorData { name, shape }
    WeightScalesWire => WeightScalesData { tensors, dtype, block_rows, block_cols }
    WeightSourceWire => WeightSourceData { node, tensors, dtype, codec, scales }
    LeafCodecWire => LeafCodecData { node, codec }
    ModelWire => ModelData { graph, ops, decode, weights, leaves }
    DeploymentWire => DeploymentData { policy, devices, reference_graph, cert, contracts, plans }
}

enums! {
    PickWire => PickData { Each, Group, Ends(size), }
    OpKindWire => OpKindData {
        ClientInput,
        Weight,
        Continuous,
        Discrete,
    }
    AxisWire => AxisData {
        Output,
        Reduction,
        Expert,
    }
    RewriteWire => RewriteData {
        Identity,
        Partition { axis, extent, parts },
        Replicate { copies, uses },
        ProvedLaw { law, added },
    }
    VarWire => VarData {
        Dim(x),
        Param(x),
        ItemDiv(x),
        ItemMod(x),
    }
    WordKindWire => WordKindData {
        U8,
        U32,
        I32,
        U64,
        I64,
    }
    AssertWire => AssertData {
        Stores { view, target },
        AllHold { rank, bounds, guards, conclusion },
        Distinct { rank, bounds, guards, value },
        Apart { left, right },
    }
    ArgWire => ArgData {
        Ptr { buffer, offset },
        Scalar { value, width },
        Null,
    }
    OperandWire => OperandData {
        Input(x),
        Body(x),
        Carry { init, body, cont },
        Extended { init, body, count, own },
    }
    SrcWire => SrcData {
        Entry(x),
        Args,
        Post { unit, event, index },
    }
    ValSrcWire => ValSrcData {
        Entry(x),
        Out { unit, output },
    }
    ProofHintWire => ProofHint {
        Pieces { unit, port, guards, pieces },
    }
    DeviceKindWire => DeviceKindData {
        Host,
        Device { backend },
    }
}

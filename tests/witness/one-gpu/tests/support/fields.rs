//! **Plan data, field by field, as lines of text**: two values are the same data exactly when their
//! lines are. Each struct is taken apart whole, so a new field does not compile until it has its
//! line here.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::model::*;
use coral_spec::model::value::WordKindData;

/// Something with lines.
pub trait Fields {
    /// Adds this value's lines, each beginning with `at`.
    fn add(&self, at: &str, out: &mut Vec<String>);
}

/// The lines of `x`.
pub fn lines<T: Fields>(x: &T) -> Vec<String> {
    let mut out = vec![];
    x.add("", &mut out);
    out
}

/// The first lines in which `a` and `b` differ, with both sides' text, up to 12. None: they have
/// the same lines. After a list that is longer on one side the others say little.
pub fn differences<T: Fields>(a: &T, b: &T) -> Vec<(Option<String>, Option<String>)> {
    let (a, b) = (lines(a), lines(b));
    let both = (0..a.len().max(b.len())).map(|i| (a.get(i).cloned(), b.get(i).cloned()));
    both.filter(|(x, y)| x != y).take(12).collect()
}

macro_rules! plain {
    ($($t:ty),*) => { $(impl Fields for $t {
        fn add(&self, at: &str, out: &mut Vec<String>) {
            out.push(format!("{at} = {self:?}"));
        }
    })* };
}

macro_rules! number {
    ($($t:ident),*) => { $(impl Fields for $t {
        fn add(&self, at: &str, out: &mut Vec<String>) {
            self.0.add(at, out);
        }
    })* };
}

macro_rules! fields {
    ($($t:ident { $($f:ident),* })*) => { $(impl Fields for $t {
        fn add(&self, at: &str, out: &mut Vec<String>) {
            let $t { $($f),* } = self;
            $($f.add(&format!("{at}.{}", stringify!($f)), out);)*
        }
    })* };
}

macro_rules! cases {
    ($($t:ident { $($v:ident $(($x:ident))? $({ $($f:ident),* })?),* })*) => { $(impl Fields for $t {
        fn add(&self, at: &str, out: &mut Vec<String>) {
            match self {
                $($t::$v $(($x))? $({ $($f),* })? => {
                    let at = format!("{at}:{}", stringify!($v));
                    out.push(at.clone());
                    $($x.add(&at, out);)?
                    $($($f.add(&format!("{at}.{}", stringify!($f)), out);)*)?
                })*
            }
        }
    })* };
}

plain!(u64, i64, u32, u8, String);
number!(NodeIx, UnitIx, BufferIx, ContractIx, ParamIx, StreamIx);

impl<T: Fields> Fields for Vec<T> {
    fn add(&self, at: &str, out: &mut Vec<String>) {
        out.push(format!("{at}.len = {}", self.len()));
        self.iter()
            .enumerate()
            .for_each(|(i, x)| x.add(&format!("{at}[{i}]"), out));
    }
}

impl<T: Fields> Fields for Option<T> {
    fn add(&self, at: &str, out: &mut Vec<String>) {
        match self {
            None => out.push(format!("{at} = none")),
            Some(x) => x.add(&format!("{at}?"), out),
        }
    }
}

impl<A: Fields, B: Fields> Fields for (A, B) {
    fn add(&self, at: &str, out: &mut Vec<String>) {
        self.0.add(&format!("{at}.0"), out);
        self.1.add(&format!("{at}.1"), out);
    }
}

fields! {
    NodeIdData { base, sub }
    InputData { source, edge, lo, hi, pick }
    NodeData { op, inputs }
    LenRuleData { konst, coeff, of }
    LawUseData { law, node, nodes, lens }
    IntervalsData { ranges }
    OpListData { ops }
    PartUseData { op, axis, extent, parts, ops, combine, in_axes, in_slices, out_slices }
    StageData { nodes, outputs }
    GraphData { nodes, kinds, laws, parts, stages, lens, padding }
    PadEdgeData { base, steps }
    PaddingSpecData { pad, padded }
    UseData { consumer, input, copy }
    LinearData { constant, terms, stride_terms }
    WordData { buffer, index, kind }
    AffineData { linear, words }
    OwnItemsData { last, every }
    CellData { buffer, offset, width }
    ViewData { rank, bounds, guards, cells, write_units, codec, lane }
    PinData { guards, count }
    TargetData { node, group, index, element, pin }
    FamilyData { rank, bounds, guards, value }
    LaunchData { kernel, rank, device, digest, grid, block, peer, args, comm }
    EventData { launches, preds, reads, writes, int_pre, int_post }
    PortData { view, members, zero, mirror, pin }
    BodyNodeData { op, args, len }
    OutputData { view, source, live, pin }
    ContractData { events, items, inputs, body, outputs }
    BindingData { body_nodes, item_group, item_index, inputs, outputs }
    EventFactSourcesData { srcs }
    UnitData { contract, binding, stream, waits, int_srcs }
    AllocData { device, tiles }
    BufferData { alloc, first, count }
    FrameData { params, allocs, buffers }
    MultipliersData { pairs }
    ReindexData { sig, hints }
    EqualBlockWordData { index, bound, hints, pairs }
    FactInstanceData { fact, map }
    PieceData { src, reindex, facts, live, alias }
    PlanData { units, streams, entry, exit, exit_srcs, frame, captured, hints }
    DeviceData { node, kind, ordinal }
    RegisteredSpec { id, attributes }
    PolicyData { ops, codecs, decode, laws, parts }
    DeploymentData { policy, devices, reference_graph, cert, contracts, plans }
    CheckpointTensorData { name, shape }
    WeightScalesData { tensors, dtype, block_rows, block_cols }
    WeightSourceData { node, tensors, dtype, codec, scales }
    LeafCodecData { node, codec }
    ModelData { graph, ops, decode, weights, leaves }
}

cases! {
    PickData { Each, Group, Ends(n) }
    OpKindData { ClientInput, Weight, Continuous, Discrete }
    AxisData { Output, Reduction, Expert }
    RewriteData { Identity, Partition { axis, extent, parts }, Replicate { copies, uses }, ProvedLaw { law, added } }
    VarData { Dim(k), Param(p), ItemDiv(n), ItemMod(n) }
    WordKindData { U8, U32, I32, U64, I64 }
    AssertData {
        Stores { view, target },
        AllHold { rank, bounds, guards, conclusion },
        Distinct { rank, bounds, guards, value },
        Apart { left, right }
    }
    ArgData { Ptr { buffer, offset }, Scalar { value, width }, Null }
    OperandData { Input(n), Body(n), Carry { init, body, cont }, Extended { init, body, count, own } }
    SrcData { Entry(n), Args, Post { unit, event, index } }
    ValSrcData { Entry(n), Out { unit, output } }
    ProofHint { Pieces { unit, port, guards, pieces } }
    DeviceKindData { Host, Device { backend } }
}

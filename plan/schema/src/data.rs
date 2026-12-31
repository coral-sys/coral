//! The plan: [`DeploymentWire`] and everything in it. A plan is a proposal: the plan verifier
//! checks it from scratch.
use crate::ids::*;
// A plan holds contracts, so who writes a plan has their types from here.
pub use crate::contract_data::*;

/// Copy of `PickData`: which steps of its range an input reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PickWire {
    /// As `Each` of `PickData`: each step of the range.
    Each,
    /// As `Group` of `PickData`: each step of the range, and all of the reader's own group.
    Group,
    /// As `Ends` of `PickData`: of the steps in the range, those that end a block of so many,
    /// counted from the root.
    Ends(u64),
}

/// Copy of `InputData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InputWire {
    /// As `source` of `InputData`.
    pub source: NodeIdWire,
    /// As `edge` of `InputData`.
    pub edge: u64,
    /// As `lo` of `InputData`.
    pub lo: u64,
    /// As `hi` of `InputData`.
    pub hi: Option<u64>,
    /// As `pick` of `InputData`.
    pub pick: PickWire,
}

/// Copy of `NodeData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NodeWire {
    /// As `op` of `NodeData`.
    pub op: u64,
    /// As `inputs` of `NodeData`.
    pub inputs: Vec<InputWire>,
}

/// Copy of `OpKindData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum OpKindWire {
    /// As `ClientInput` of `OpKindData`.
    ClientInput,
    /// As `Weight` of `OpKindData`.
    Weight,
    /// As `Continuous` of `OpKindData`.
    Continuous,
    /// As `Discrete` of `OpKindData`.
    Discrete,
}

/// Copy of `LenRuleData`: the length of an added node's value: `konst + coeff *` the length of
/// `of`'s.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LenRuleWire {
    /// As `konst` of `LenRuleData`.
    pub konst: u64,
    /// As `coeff` of `LenRuleData`.
    pub coeff: u64,
    /// As `of` of `LenRuleData`.
    pub of: NodeIdWire,
}

/// Copy of `LawUseData`: law `law` applied at reference graph node `node` gives the nodes `nodes`,
/// with a length rule for each added one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LawUseWire {
    /// As `law` of `LawUseData`.
    pub law: u64,
    /// As `node` of `LawUseData`.
    pub node: u64,
    /// As `nodes` of `LawUseData`.
    pub nodes: Vec<(NodeIdWire, NodeWire)>,
    /// As `lens` of `LawUseData`.
    pub lens: Vec<(NodeIdWire, LenRuleWire)>,
}

/// Copy of `IntervalsData`: one part of a partition: the indices of half-open intervals `[lo, hi)`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IntervalsWire {
    /// The intervals, as `(lo, hi)` pairs.
    pub ranges: Vec<(u64, u64)>,
}

/// Copy of `OpListData`: a list of op ids (a partition's slice ops, one per part).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OpListWire {
    /// The op ids, in part order.
    pub ops: Vec<u64>,
}

/// Copy of `PartUseData`: splitting op `op` along `axis` over `0..extent` into `parts` uses the
/// part ops `ops`, the combine op `combine`, and the slice ops of the inputs read sliced and of the
/// output.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PartUseWire {
    /// As `op` of `PartUseData`.
    pub op: u64,
    /// As `axis` of `PartUseData`.
    pub axis: AxisWire,
    /// As `extent` of `PartUseData`.
    pub extent: u64,
    /// As `parts` of `PartUseData`.
    pub parts: Vec<IntervalsWire>,
    /// As `ops` of `PartUseData`.
    pub ops: Vec<u64>,
    /// As `combine` of `PartUseData`.
    pub combine: u64,
    /// As `in_axes` of `PartUseData`.
    pub in_axes: Vec<Option<AxisWire>>,
    /// As `in_slices` of `PartUseData`.
    pub in_slices: Vec<Option<OpListWire>>,
    /// As `out_slices` of `PartUseData`.
    pub out_slices: Option<OpListWire>,
}

/// Copy of `StageData`: the nodes that a step of one stage computes, and which of them it puts out.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StageWire {
    /// As `nodes` of `StageData`.
    pub nodes: Vec<u64>,
    /// As `outputs` of `StageData`.
    pub outputs: Vec<u64>,
}

/// Copy of `GraphData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GraphWire {
    /// As `nodes` of `GraphData`.
    pub nodes: Vec<NodeWire>,
    /// As `kinds` of `GraphData`.
    pub kinds: Vec<OpKindWire>,
    /// As `laws` of `GraphData`.
    pub laws: Vec<LawUseWire>,
    /// As `parts` of `GraphData`.
    pub parts: Vec<PartUseWire>,
    /// As `stages` of `GraphData`.
    pub stages: Vec<StageWire>,
    /// The element count of node `base`'s value, the same at every step.
    pub lens: Vec<u64>,
    /// The padding that the reference graph declares (core `graph::History`); a model with no
    /// padded window leaves it empty.
    pub hist: HistoryWire,
}

/// Copy of `PadEdgeData`: a padded edge: its base edge and how many padding steps a window on it
/// may reach (core `graph::PadEdge`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PadEdgeWire {
    /// As `base` of `PadEdgeData`.
    pub base: u64,
    /// As `steps` of `PadEdgeData`.
    pub steps: u64,
}

/// Copy of `PaddingSpecData`: the padding of the reference graph: the stage of the padding steps,
/// and the padded edges by edge id (core `graph::History`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HistoryWire {
    /// As `pad` of `PaddingSpecData`.
    pub pad: Option<u64>,
    /// (edge, padded edge) pairs; a repeated edge takes its last entry.
    pub padded: Vec<(u64, PadEdgeWire)>,
}

/// Copy of `AxisData`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AxisWire {
    /// As `Output` of `AxisData`.
    Output,
    /// As `Reduction` of `AxisData`.
    Reduction,
    /// As `Expert` of `AxisData`.
    Expert,
}

/// Copy of `UseData`: input `input` of node `consumer` reads copy `copy`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UseWire {
    /// As `consumer` of `UseData`.
    pub consumer: NodeIdWire,
    /// As `input` of `UseData`.
    pub input: u64,
    /// As `copy` of `UseData`.
    pub copy: u64,
}

/// Copy of `RewriteData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RewriteWire {
    /// As `Identity` of `RewriteData`.
    Identity,
    /// As `Partition` of `RewriteData`.
    Partition {
        /// As `axis` of `RewriteData::Partition`.
        axis: AxisWire,
        /// As `extent` of `RewriteData::Partition`.
        extent: u64,
        /// As `parts` of `RewriteData::Partition`.
        parts: Vec<IntervalsWire>,
    },
    /// As `Replicate` of `RewriteData`.
    Replicate {
        /// As `copies` of `RewriteData::Replicate`.
        copies: u64,
        /// As `uses` of `RewriteData::Replicate`.
        uses: Vec<UseWire>,
    },
    /// As `ProvedLaw` of `RewriteData`.
    ProvedLaw {
        /// As `law` of `RewriteData::ProvedLaw`.
        law: u64,
        /// As `added` of `RewriteData::ProvedLaw`.
        added: u64,
    },
}

/// The number of the pinned coordinate in [`VarWire::Dim`], where there is one: it comes after the
/// item, the member and the element. In the facts about a table of requests it is coordinate 0.
pub const PINNED_DIM: u64 = 3;

/// Copy of `BindingData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BindingWire {
    /// As `body_nodes` of `BindingData`.
    pub body_nodes: Vec<NodeIdWire>,
    /// As `item_group` of `BindingData`.
    pub item_group: AffineWire,
    /// As `item_index` of `BindingData`.
    pub item_index: AffineWire,
    /// As `inputs` of `BindingData`.
    pub inputs: Vec<TargetWire>,
    /// As `outputs` of `BindingData`.
    pub outputs: Vec<TargetWire>,
}

/// Copy of `SrcData`: where an integer fact comes from: item `Entry(x)` of the plan's entry,
/// `int_post[index]` of event `event` of unit `unit`, or the frame's parameter ranges (`Args`). A
/// hint for the reaching check, never part of the denoted plan: a wrong slot is refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SrcWire {
    /// As `Entry` of `SrcData`.
    Entry(u64),
    /// The core's `Args` case: the fact holds at every argument the frame admits (`int_args`). Not
    /// allowed for an exit fact.
    Args,
    /// As `Post` of `SrcData`.
    Post {
        /// As `unit` of `SrcData::Post`.
        unit: u64,
        /// As `event` of `SrcData::Post`.
        event: u64,
        /// As `index` of `SrcData::Post`.
        index: u64,
    },
}

/// Copy of `EventFactSourcesData`: the sources of one event's integer preconditions, in `int_pre`
/// order (a hint, as `UnitWire::int_srcs`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EventSrcsWire {
    /// One source per `int_pre` fact.
    pub srcs: Vec<SrcWire>,
}

/// Copy of `UnitData`: a unit, the device stream it is submitted to, and the earlier units of other
/// streams it waits for (`waits` enters the plan's `sync`, not the unit). `int_srcs[j].srcs[i]` is
/// the source of `int_pre[i]` of the contract's event `j`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnitWire {
    /// As `contract` of `UnitData`.
    pub contract: ContractIxWire,
    /// As `binding` of `UnitData`.
    pub binding: BindingWire,
    /// As `stream` of `UnitData`.
    pub stream: StreamIxWire,
    /// As `waits` of `UnitData`.
    pub waits: Vec<UnitIxWire>,
    /// As `int_srcs` of `UnitData`.
    pub int_srcs: Vec<EventSrcsWire>,
}

/// Copy of `AllocData`: an allocation: its device and the sizes of its tiles (consecutive byte
/// ranges, tile 0 first).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AllocWire {
    /// As `device` of `AllocData`.
    pub device: u64,
    /// As `tiles` of `AllocData`.
    pub tiles: Vec<LinearWire>,
}

/// Copy of `BufferData`: a buffer: tiles `first..first + count` of allocation `alloc`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BufferWire {
    /// As `alloc` of `BufferData`.
    pub alloc: u64,
    /// As `first` of `BufferData`.
    pub first: u64,
    /// As `count` of `BufferData`.
    pub count: u64,
}

/// Copy of `FrameData`: what a plan assumes of a step's arguments. `params[p]` is the closed range
/// of parameter `p`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FrameWire {
    /// As `params` of `FrameData`.
    pub params: Vec<(i64, i64)>,
    /// As `allocs` of `FrameData`.
    pub allocs: Vec<AllocWire>,
    /// As `buffers` of `FrameData`.
    pub buffers: Vec<BufferWire>,
}

/// Copy of `ValSrcData`: where a value comes from: entry assertion `x` of the plan, or output
/// `output` of unit `unit`. A hint, never part of the denoted plan.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ValSrcWire {
    /// Entry assertion `x` of the plan.
    Entry(u64),
    /// Output `output` of unit `unit`.
    Out {
        /// The writing unit.
        unit: UnitIxWire,
        /// Its output.
        output: u64,
    },
}

/// Copy of `MultipliersData`: one multiplier list of a reindex certificate: `(multiplier, fact)`
/// pairs, each multiplier at least 0, that add the facts up to one goal inequality.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HintWire {
    /// The pairs.
    pub pairs: Vec<(i64, u64)>,
}

/// Copy of `ReindexData`: a reindex certificate: one term per source coordinate over the reader's
/// coordinates and parameters (`sig`), and one multiplier list per source bound and guard
/// (`hints`). Untrusted: `reach_reindex::check_reindex` verifies it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReindexWire {
    /// The term of each source coordinate.
    pub sig: Vec<LinearWire>,
    /// One multiplier list per goal, in the order `reach_reindex` numbers them.
    pub hints: Vec<HintWire>,
}

/// Copy of `EqualBlockWordData`: a slice word read in another block than its source word, through
/// equal blocks (`reindex_words::chain_ok`): the atom's index (`index`, exactly the slice word's
/// index term), a constant bound `bound` with `0 <= index < bound` over the slice's box (`hints`:
/// goals 0 and 1, facts numbered as for the slice without its guards: box facts, then the
/// parameters' ranges), and per step from the slice's buffer to the source's, the two carried facts
/// that say the blocks are equal (indices into the piece's carried facts: `x - y >= 0`, then
/// `y - x >= 0`). Untrusted: `reindex_words_x::check_words_reindex` verifies it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AliasWire {
    /// The atom's index.
    pub index: LinearWire,
    /// Its bound over the slice's box.
    pub bound: u64,
    /// The two box hints.
    pub hints: Vec<HintWire>,
    /// The steps' fact pairs.
    pub pairs: Vec<(u64, u64)>,
}

/// Copy of `FactInstanceData`: a carried fact's point as terms over a slice's point (`map.sig`, one
/// term per fact coordinate), with hints that the point lies in the fact's box (`map.hints`: goals
/// `2k` and `2k + 1` for fact coordinate `k`; facts numbered as for the slice without its guards,
/// so its box facts and then the parameters' ranges). Untrusted: `words_live::check_guards_live`
/// verifies it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LiveWire {
    /// The fact, an index into the piece's carried facts.
    pub fact: u64,
    /// The point map and its box hints.
    pub map: ReindexWire,
}

/// Copy of `PieceData`: one piece of a read: its source and the certificate that the source's
/// `Stores` gives the piece.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PieceWire {
    /// The source.
    pub src: ValSrcWire,
    /// The certificate.
    pub reindex: ReindexWire,
    /// The integer facts the piece carries from where they hold to the reader (each an entry fact
    /// of the plan, or a fact an earlier unit's last event leaves behind). The certificate may use
    /// them; the check asks that no unit between writes what they read.
    pub facts: Vec<SrcWire>,
    /// For a slice that reads index words: where each of its guard words is a word of a carried
    /// fact (`words_live::check_guards_live`).
    pub live: Vec<LiveWire>,
    /// For a source word in another block than its slice word: the equal-block chain that joins
    /// them (`reindex_alias_x::check_aliases`).
    pub alias: Vec<AliasWire>,
}

/// Copy of `ProofHint`: a proof hint a check reads. Every kind is untrusted: a missing or a wrong
/// hint is a refusal by name, never an acceptance.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ProofHintWire {
    /// Input port `port` of unit `unit` (or, with `unit` `None`, the `Stores` exit fact `port`) is
    /// read in pieces (Rule::ReachingDefs, value half): one piece over the whole read, or several,
    /// cut off one after the other: the first where the first guard is at least 0, the others in
    /// the same way where it is negative.
    Pieces {
        /// The reading unit, or `None` for an exit fact.
        unit: Option<UnitIxWire>,
        /// The input port, or the exit fact's index.
        port: u64,
        /// The guards, one fewer than the pieces.
        guards: Vec<AffineWire>,
        /// The pieces, at least one.
        pieces: Vec<PieceWire>,
    },
}

/// Copy of `PlanData`: `exit_srcs[i]` is the source of the integer fact `exit[i]` (a hint, as
/// `UnitWire::int_srcs`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlanWire {
    /// As `units` of `PlanData`.
    pub units: Vec<UnitWire>,
    /// As `streams` of `PlanData`.
    pub streams: u64,
    /// As `entry` of `PlanData`.
    pub entry: Vec<AssertWire>,
    /// As `exit` of `PlanData`.
    pub exit: Vec<AssertWire>,
    /// As `exit_srcs` of `PlanData`.
    pub exit_srcs: Vec<SrcWire>,
    /// As `frame` of `PlanData`.
    pub frame: FrameWire,
    /// `Some(fixed)`: the plan may be captured and replayed for every batch of its class, and
    /// `fixed` lists the only parameters its launch arguments, grids and blocks may read (they read
    /// no memory word); the live counts are not among them. `None`: the plan is not captured.
    /// Rule::Capture checks it; a forgotten parameter is refused.
    pub captured: Option<Vec<ParamIxWire>>,
    /// Proof hints for the checks (no part of what the plan means; see `ProofHintWire`).
    pub hints: Vec<ProofHintWire>,
}

/// Copy of `DeviceKindData`: what kind of device a device id names.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DeviceKindWire {
    /// The host: it submits work and owns host memory. It runs no kernel; a launch names it only as
    /// the host end of a copy.
    Host,
    /// A device that runs kernels. A CPU plan has a `Host` and a separate CPU device.
    Device {
        /// The exact code-object target: `hip:gfx90a`, `cuda:sm_90`, `cpu:<fixed id>`, or an
        /// outside backend's id.
        backend: String,
    },
}

/// Copy of `DeviceData`: one device of the deployment: the node (machine) it is on, its kind, and
/// its ordinal among that node's devices of that kind and backend. Index `i` of
/// `DeploymentWire::devices` is `DeviceId(i)`; no code assumes that device 0 is the host.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeviceWire {
    /// The node (machine).
    pub node: u64,
    /// The host or a device with its backend id.
    pub kind: DeviceKindWire,
    /// Its ordinal among the node's devices of that kind and backend.
    pub ordinal: u64,
}

/// Copy of `RegisteredSpec`: a registered spec: its id (`org.name/kind`) and its attributes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RegisteredSpecWire {
    /// The spec's registered id.
    pub id: String,
    /// Its attributes: numbers whose meaning the operator, codec or rule says.
    pub attributes: Vec<u64>,
}

/// Copy of `PolicyData`: what the data's numbers name: `ops[i]` is op `OpId(i)`, `codecs[i]` codec
/// `CodecId(i)`, `laws[i]` the law that justifies row `i` of `GraphWire::laws` and `parts[i]` the
/// one for row `i` of `GraphWire::parts` (their words are the op specs the law relates), and
/// `decode` the step rules the deployment serves. Each list has the length of what it names, and
/// the `Library` refuses an id it does not know by name; nothing falls back to a default.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PolicyWire {
    /// One row per op id.
    pub ops: Vec<RegisteredSpecWire>,
    /// One row per codec id.
    pub codecs: Vec<RegisteredSpecWire>,
    /// The step rules this deployment serves.
    pub decode: Vec<RegisteredSpecWire>,
    /// One row per law-table row.
    pub laws: Vec<RegisteredSpecWire>,
    /// One row per partition-table row.
    pub parts: Vec<RegisteredSpecWire>,
}

/// Copy of `DeploymentData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeploymentWire {
    /// What each op, codec, law and partition row of the data is, and the step rules: the data's
    /// numbers mean nothing without it.
    pub policy: PolicyWire,
    /// The devices: `devices[i]` is `DeviceId(i)` (the host and the GPUs).
    pub devices: Vec<DeviceWire>,
    /// As `reference_graph` of `DeploymentData`.
    pub reference_graph: GraphWire,
    /// As `cert` of `DeploymentData`.
    pub cert: Vec<RewriteWire>,
    /// As `contracts` of `DeploymentData`.
    pub contracts: Vec<ContractWire>,
    /// As `plans` of `DeploymentData`.
    pub plans: Vec<PlanWire>,
}

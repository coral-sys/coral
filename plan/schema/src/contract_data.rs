//! A kernel's contract as plain data: [`ContractWire`] and everything in it. A card declares its
//! kernels in these types ([`crate::declared::DeclaredWire`]), and a plan's contracts have the same
//! ([`crate::data`]).
use crate::ids::*;

/// Copy of `NodeIdData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct NodeIdWire {
    /// As `base` of `NodeIdData`.
    pub base: NodeIxWire,
    /// As `sub` of `NodeIdData`.
    pub sub: u64,
}

/// Copy of `VarData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum VarWire {
    /// As `Dim` of `VarData`.
    Dim(u64),
    /// As `Param` of `VarData`.
    Param(ParamIxWire),
    /// As `ItemDiv` of `VarData`: the item divided by a plan constant.
    ItemDiv(u64),
    /// As `ItemMod` of `VarData`.
    ItemMod(u64),
}

/// Copy of `LinearData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct LinearWire {
    /// As `constant` of `LinearData`.
    pub constant: i64,
    /// As `terms` of `LinearData`.
    pub terms: Vec<(i64, VarWire)>,
    /// As `stride_terms` of `LinearData`.
    pub stride_terms: Vec<(u64, u64)>,
}

/// Copy of `WordKindData`: the integer type of an index word.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum WordKindWire {
    /// As `U8` of `WordKindData`.
    U8,
    /// As `U32` of `WordKindData`.
    U32,
    /// As `I32` of `WordKindData`.
    I32,
    /// As `U64` of `WordKindData`.
    U64,
    /// As `I64` of `WordKindData`.
    I64,
}

impl WordKindWire {
    /// The word's bytes.
    pub fn width(self) -> u64 {
        match self {
            WordKindWire::U8 => 1,
            WordKindWire::U32 | WordKindWire::I32 => 4,
            WordKindWire::U64 | WordKindWire::I64 => 8,
        }
    }
}

/// Copy of `WordData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct WordWire {
    /// As `buffer` of `WordData`.
    pub buffer: BufferIxWire,
    /// As `index` of `WordData`.
    pub index: LinearWire,
    /// As `kind` of `WordData`.
    pub kind: WordKindWire,
}

/// Copy of `AffineData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct AffineWire {
    /// As `linear` of `AffineData`.
    pub linear: LinearWire,
    /// As `words` of `AffineData`.
    pub words: Vec<(i64, WordWire)>,
}

/// Copy of `CellData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct CellWire {
    /// As `buffer` of `CellData`.
    pub buffer: BufferIxWire,
    /// As `offset` of `CellData`.
    pub offset: AffineWire,
    /// As `width` of `CellData`.
    pub width: u64,
}

/// Copy of `ViewData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct ViewWire {
    /// As `rank` of `ViewData`.
    pub rank: u64,
    /// As `bounds` of `ViewData`.
    pub bounds: Vec<LinearWire>,
    /// As `guards` of `ViewData`.
    pub guards: Vec<AffineWire>,
    /// As `cells` of `ViewData`.
    pub cells: Vec<CellWire>,
    /// As `write_units` of `ViewData`.
    pub write_units: Vec<CellWire>,
    /// As `codec` of `ViewData`.
    pub codec: u64,
    /// As `lane` of `ViewData`.
    pub lane: LinearWire,
}

/// Copy of `PinData`: a pinned coordinate: the guards that tie it to the others, and its count
/// (core `memory::Pin`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct PinWire {
    /// As `guards` of `PinData`.
    pub guards: Vec<AffineWire>,
    /// As `count` of `PinData`.
    pub count: LinearWire,
}

/// Copy of `TargetData`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct TargetWire {
    /// As `node` of `TargetData`.
    pub node: NodeIdWire,
    /// As `group` of `TargetData`.
    pub group: AffineWire,
    /// As `index` of `TargetData`.
    pub index: AffineWire,
    /// As `element` of `TargetData`.
    pub element: AffineWire,
    /// The pinned coordinate the key reads, if any (core `memory::Pin`).
    pub pin: Option<PinWire>,
}

/// Copy of `AssertData`.
#[allow(
    clippy::large_enum_variant,
    reason = "the same shape as the checked crates' type; read once at start-up"
)]
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum AssertWire {
    /// As `Stores` of `AssertData`.
    Stores {
        /// As `view` of `AssertData::Stores`.
        view: ViewWire,
        /// As `target` of `AssertData::Stores`.
        target: TargetWire,
    },
    /// As `AllHold` of `AssertData`.
    AllHold {
        /// As `rank` of `AssertData::AllHold`.
        rank: u64,
        /// As `bounds` of `AssertData::AllHold`.
        bounds: Vec<LinearWire>,
        /// As `guards` of `AssertData::AllHold`.
        guards: Vec<AffineWire>,
        /// As `conclusion` of `AssertData::AllHold`.
        conclusion: AffineWire,
    },
    /// As `Distinct` of `AssertData`.
    Distinct {
        /// As `rank` of `AssertData::Distinct`.
        rank: u64,
        /// As `bounds` of `AssertData::Distinct`.
        bounds: Vec<LinearWire>,
        /// As `guards` of `AssertData::Distinct`.
        guards: Vec<AffineWire>,
        /// As `value` of `AssertData::Distinct`.
        value: AffineWire,
    },
    /// As `Apart` of `AssertData`.
    Apart {
        /// As `left` of `AssertData::Apart`.
        left: FamilyWire,
        /// As `right` of `AssertData::Apart`.
        right: FamilyWire,
    },
}

/// Copy of `FamilyData`: one side of an `Apart` fact.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct FamilyWire {
    /// As `rank` of `FamilyData`.
    pub rank: u64,
    /// As `bounds` of `FamilyData`.
    pub bounds: Vec<LinearWire>,
    /// As `guards` of `FamilyData`.
    pub guards: Vec<AffineWire>,
    /// As `value` of `FamilyData`.
    pub value: AffineWire,
}

/// Copy of `LaunchData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LaunchWire {
    /// As `kernel` of `LaunchData`.
    pub kernel: u64,
    /// As `rank` of `LaunchData`.
    pub rank: u64,
    /// As `device` of `LaunchData`.
    pub device: u64,
    /// As `digest` of `LaunchData`.
    pub digest: Vec<u8>,
    /// As `grid` of `LaunchData`.
    pub grid: Vec<AffineWire>,
    /// As `block` of `LaunchData`.
    pub block: Vec<AffineWire>,
    /// A copy's other device (the host for an upload or a read-back); `None` for a kernel.
    pub peer: Option<u64>,
    /// The kernel's arguments, slot by slot, in the order the kernel declares them.
    pub args: Vec<ArgWire>,
    /// The communicator of a collective; `None` for every other launch.
    pub comm: Option<u64>,
}

/// Copy of `ArgData`: one argument slot of a launch.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ArgWire {
    /// A pointer into a buffer: the buffer and the byte offset from its base.
    Ptr {
        /// The buffer the pointer points into.
        buffer: BufferIxWire,
        /// The offset from the buffer's base, in bytes (as `CellWire::offset`); the device address
        /// is base + offset.
        offset: AffineWire,
    },
    /// A scalar passed by value.
    Scalar {
        /// Its value.
        value: AffineWire,
        /// Its width in bytes.
        width: u64,
    },
    /// A pointer slot the kernel declares but does not use; it is passed as 0, so a real pointer
    /// there is refused.
    Null,
}

/// Copy of `EventData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EventWire {
    /// As `launches` of `EventData`.
    pub launches: Vec<LaunchWire>,
    /// As `preds` of `EventData`.
    pub preds: Vec<u64>,
    /// As `reads` of `EventData`.
    pub reads: Vec<ViewWire>,
    /// As `writes` of `EventData`.
    pub writes: Vec<ViewWire>,
    /// As `int_pre` of `EventData`.
    pub int_pre: Vec<AssertWire>,
    /// As `int_post` of `EventData`.
    pub int_post: Vec<AssertWire>,
}

/// Copy of `OwnItemsData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OwnItemsWire {
    /// As `last` of `OwnItemsData`.
    pub last: AffineWire,
    /// As `every` of `OwnItemsData`.
    pub every: u64,
}

impl OwnItemsWire {
    /// The items one after the other up to the reader, as a request's rows of text stand in a step.
    pub fn up_to_reader() -> Self {
        let own = LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(0))],
            stride_terms: vec![],
        };
        OwnItemsWire {
            last: AffineWire {
                linear: own,
                words: vec![],
            },
            every: 1,
        }
    }
}

/// Copy of `OperandData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum OperandWire {
    /// As `Input` of `OperandData`.
    Input(u64),
    /// As `Body` of `OperandData`.
    Body(u64),
    /// As `Carry` of `OperandData`.
    Carry {
        /// As `init` of `Carry`.
        init: u64,
        /// As `body` of `Carry`.
        body: u64,
        /// As `cont` of `Carry`.
        cont: AffineWire,
    },
    /// As `Extended` of `OperandData`.
    Extended {
        /// As `init` of `Extended`.
        init: u64,
        /// As `body` of `Extended`.
        body: u64,
        /// As `count` of `Extended`.
        count: AffineWire,
        /// As `own` of `Extended`.
        own: OwnItemsWire,
    },
}

/// Copy of `PortData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PortWire {
    /// As `view` of `PortData`.
    pub view: ViewWire,
    /// As `members` of `PortData`.
    pub members: AffineWire,
    /// The zero-point guards: where every one holds, the element is 0 and the kernel reads no cell;
    /// empty for an ordinary port (core `Port::zero`; a binding allows them only on padding-step
    /// members).
    pub zero: Vec<AffineWire>,
    /// A mirror port: the index of the earlier port whose values this one reads from another copy
    /// (a replicated kernel reads one copy a rank; core `Port::mirror`).
    pub mirror: Option<u64>,
    /// The pinned coordinate (the view's coordinate 3), if any: its guards and count (core
    /// `memory::Pin`).
    pub pin: Option<PinWire>,
}

/// Copy of `BodyNodeData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BodyNodeWire {
    /// As `op` of `BodyNodeData`.
    pub op: u64,
    /// As `args` of `BodyNodeData`.
    pub args: Vec<OperandWire>,
    /// As `len` of `BodyNodeData`.
    pub len: AffineWire,
}

/// Copy of `OutputData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OutputWire {
    /// As `view` of `OutputData`.
    pub view: ViewWire,
    /// As `source` of `OutputData`.
    pub source: OperandWire,
    /// The item stores this output only where every term is non-negative; empty for an output every
    /// item stores.
    pub live: Vec<AffineWire>,
    /// The pinned coordinate, if any (core `memory::Pin`).
    pub pin: Option<PinWire>,
}

/// Copy of `ContractData`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ContractWire {
    /// As `events` of `ContractData`.
    pub events: Vec<EventWire>,
    /// As `items` of `ContractData`.
    pub items: AffineWire,
    /// As `inputs` of `ContractData`.
    pub inputs: Vec<PortWire>,
    /// As `body` of `ContractData`.
    pub body: Vec<BodyNodeWire>,
    /// As `outputs` of `ContractData`.
    pub outputs: Vec<OutputWire>,
}

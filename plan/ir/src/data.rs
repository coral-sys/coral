//! The plan data (`DeploymentData` and its parts): plain first-order data a builder writes, and the
//! `Deployment` it denotes. The graph in it and the certificate of its rewrites are data of
//! `graph/ir`. Every struct `FooData` has `den(self)`, the core type `Foo` it stands for; `den`
//! destructures the whole record with no `..`, so a field added later fails to compile until `den`
//! handles it. Every index is a newtype (`ids`). Builder input is untrusted: `verify_plan` refuses
//! counts, overflow, duplicate ids and dangling indices itself.
//!
//! Representation choices:
//! - A real is a fraction of two integers; a zero denominator is refused.
//! - `sync` is not listed as a closed relation (quadratic in the units). A unit names its stream
//!   and the units of other streams it waits for; units of one stream run in submission order. The
//!   closure is what `den` returns.
//! - Parameter, allocation and buffer ids are indices of the frame's lists.
use crate::ids::*;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::plugin::specs::GraphSpecs;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Index terms, views, assertions
/// Plan data for the core's `Var` (`den`).
#[derive(Clone)]
pub enum VarData {
    /// The core's `Dim` case (`den`).
    Dim(u64),
    /// The core's `Param` case (`den`).
    Param(ParamIx),
    /// The item divided by a plan constant, rounded down. The core's `ItemDiv` case (`den`).
    ItemDiv(u64),
    /// The remainder of that division. The core's `ItemMod` case (`den`).
    ItemMod(u64),
}

impl VarData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Var {
        match self {
            VarData::Dim(d) => Var::Dim(DimId(d as nat)),
            VarData::Param(p) => Var::Param(ParamId(p.0 as nat)),
            VarData::ItemDiv(m) => Var::ItemDiv(m as nat),
            VarData::ItemMod(m) => Var::ItemMod(m as nat),
        }
    }
}

/// Plan data for the core's `Linear` (`den`).
#[derive(Clone)]
pub struct LinearData {
    /// Denotes the core field `constant` (`den`).
    pub constant: i64,
    /// Denotes the core field `terms` (`den`).
    pub terms: Vec<(i64, VarData)>,
    /// Denotes the core field `stride_terms` (`den`).
    pub stride_terms: Vec<(u64, u64)>,
}

impl LinearData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Linear {
        let LinearData { constant, terms, stride_terms } = self;
        Linear {
            constant: constant as int,
            terms: terms@.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())),
            stride_terms: stride_terms@.map_values(
                |t: (u64, u64)| (DimId(t.0 as nat), ParamId(t.1 as nat)),
            ),
        }
    }
}

/// The linear terms that a list denotes, in its order.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn linears_den(s: Seq<LinearData>) -> Seq<Linear> {
    s.map_values(|l: LinearData| l.den())
}

/// The bytes of a word of kind `k`.
pub fn kind_width(k: &WordKindData) -> (w: u64)
    ensures
        w == word_width(k.den()),
        w == 1 || w == 4 || w == 8,
{
    match k {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

/// Plan data for the core's `Word` (`den`).
#[derive(Clone)]
pub struct WordData {
    /// Denotes the core field `buffer` (`den`).
    pub buffer: BufferIx,
    /// Denotes the core field `index` (`den`).
    pub index: LinearData,
    /// Denotes the core field `kind` (`den`).
    pub kind: WordKindData,
}

impl WordData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Word {
        let WordData { buffer, index, kind } = self;
        Word { buffer: BufferId(buffer.0 as nat), index: index.den(), kind: kind.den() }
    }
}

/// Plan data for the core's `Affine` (`den`).
#[derive(Clone)]
pub struct AffineData {
    /// Denotes the core field `linear` (`den`).
    pub linear: LinearData,
    /// Denotes the core field `words` (`den`).
    pub words: Vec<(i64, WordData)>,
}

impl AffineData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Affine {
        let AffineData { linear, words } = self;
        Affine {
            linear: linear.den(),
            words: words@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())),
        }
    }
}

/// The affine terms that a list denotes, in its order.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn affines_den(s: Seq<AffineData>) -> Seq<Affine> {
    s.map_values(|a: AffineData| a.den())
}

/// Plan data for the core's `Cell` (`den`).
#[derive(Clone)]
pub struct CellData {
    /// Denotes the core field `buffer` (`den`).
    pub buffer: BufferIx,
    /// Denotes the core field `offset` (`den`).
    pub offset: AffineData,
    /// Denotes the core field `width` (`den`).
    pub width: u64,
}

impl CellData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Cell {
        let CellData { buffer, offset, width } = self;
        Cell {
            buffer: BufferId(buffer.0 as nat),
            offset: offset.den(),
            dtype: DType { width: width as nat },
        }
    }
}

/// The cells that a list denotes, in its order.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn cells_den(s: Seq<CellData>) -> Seq<Cell> {
    s.map_values(|c: CellData| c.den())
}

/// Plan data for the core's `View` (`den`).
#[derive(Clone)]
pub struct ViewData {
    /// Denotes the core field `rank` (`den`).
    pub rank: u64,
    /// Denotes the core field `bounds` (`den`).
    pub bounds: Vec<LinearData>,
    /// Denotes the core field `guards` (`den`).
    pub guards: Vec<AffineData>,
    /// Denotes the core field `cells` (`den`).
    pub cells: Vec<CellData>,
    /// Denotes the core field `write_units` (`den`).
    pub write_units: Vec<CellData>,
    /// Denotes the core field `codec` (`den`).
    pub codec: u64,
    /// Denotes the core field `lane` (`den`).
    pub lane: LinearData,
}

impl ViewData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> View {
        let ViewData { rank, bounds, guards, cells, write_units, codec, lane } = self;
        View {
            rank: rank as nat,
            bounds: linears_den(bounds@),
            guards: affines_den(guards@),
            cells: cells_den(cells@),
            write_units: cells_den(write_units@),
            codec: CodecId(codec as nat),
            lane: lane.den(),
        }
    }
}

/// The views that a list denotes, in its order.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn views_den(s: Seq<ViewData>) -> Seq<View> {
    s.map_values(|v: ViewData| v.den())
}

/// A pinned coordinate: the guards that tie it to the others, and its count (core
/// `execution::memory::Pin`).
#[derive(Clone)]
pub struct PinData {
    /// Denotes the core field `guards` (`den`).
    pub guards: Vec<AffineData>,
    /// Denotes the core field `count` (`den`).
    pub count: LinearData,
}

impl PinData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Pin {
        let PinData { guards, count } = self;
        Pin { guards: affines_den(guards@), count: count.den() }
    }
}

/// An optional pin's denotation.
// verus-lint: allow(no-new-open-spec): part of den (an optional pin), unfolded with it
pub open spec fn opt_pin(o: Option<PinData>) -> PinRef {
    match o {
        Some(p) => pinned(p.den()),
        None => no_pin(),
    }
}

/// Plan data for the core's `TargetName` (`den`).
#[derive(Clone)]
pub struct TargetData {
    /// Denotes the core field `node` (`den`).
    pub node: NodeIdData,
    /// Denotes the core field `group` (`den`).
    pub group: AffineData,
    /// Denotes the core field `index` (`den`).
    pub index: AffineData,
    /// Denotes the core field `element` (`den`).
    pub element: AffineData,
    /// The pinned coordinate the key reads, if any (core `execution::memory::Pin`).
    pub pin: Option<PinData>,
}

impl TargetData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> TargetName {
        let TargetData { node, group, index, element, pin } = self;
        TargetName {
            node: node.den(),
            group: group.den(),
            index: index.den(),
            element: element.den(),
            pin: opt_pin(pin),
        }
    }
}

/// Plan data for the core's `MemAssert` (`den`).
#[allow(clippy::large_enum_variant, reason = "read once at start-up; a Box would complicate every den proof")]
#[derive(Clone)]
pub enum AssertData {
    /// The core's `Stores` case (`den`).
    Stores {
        /// Denotes the core field `view` (`den`).
        view: ViewData,
        /// Denotes the core field `target` (`den`).
        target: TargetData,
    },
    /// The core's `AllHold` case (`den`).
    AllHold {
        /// Denotes the core field `rank` (`den`).
        rank: u64,
        /// Denotes the core field `bounds` (`den`).
        bounds: Vec<LinearData>,
        /// Denotes the core field `guards` (`den`).
        guards: Vec<AffineData>,
        /// Denotes the core field `conclusion` (`den`).
        conclusion: AffineData,
    },
    /// The core's `Distinct` case (`den`).
    Distinct {
        /// Denotes the core field `rank` (`den`).
        rank: u64,
        /// Denotes the core field `bounds` (`den`).
        bounds: Vec<LinearData>,
        /// Denotes the core field `guards` (`den`).
        guards: Vec<AffineData>,
        /// Denotes the core field `value` (`den`).
        value: AffineData,
    },
    /// The core's `Apart` case (`den`).
    Apart {
        /// Denotes the core field `left` (`den`).
        left: FamilyData,
        /// Denotes the core field `right` (`den`).
        right: FamilyData,
    },
}

/// Plan data for the core's `Family` (`den`), one side of an `Apart` fact.
#[derive(Clone)]
pub struct FamilyData {
    /// Denotes the core field `rank` (`den`).
    pub rank: u64,
    /// Denotes the core field `bounds` (`den`).
    pub bounds: Vec<LinearData>,
    /// Denotes the core field `guards` (`den`).
    pub guards: Vec<AffineData>,
    /// Denotes the core field `value` (`den`).
    pub value: AffineData,
}

impl FamilyData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Family {
        let FamilyData { rank, bounds, guards, value } = self;
        Family {
            rank: rank as nat,
            bounds: linears_den(bounds@),
            guards: affines_den(guards@),
            value: value.den(),
        }
    }
}

impl AssertData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> MemAssert {
        match self {
            AssertData::Stores { view, target } => MemAssert::Stores {
                view: view.den(),
                target: target.den(),
            },
            AssertData::AllHold { rank, bounds, guards, conclusion } => MemAssert::AllHold {
                rank: rank as nat,
                bounds: linears_den(bounds@),
                guards: affines_den(guards@),
                conclusion: conclusion.den(),
            },
            AssertData::Distinct { rank, bounds, guards, value } => MemAssert::Distinct {
                rank: rank as nat,
                bounds: linears_den(bounds@),
                guards: affines_den(guards@),
                value: value.den(),
            },
            AssertData::Apart { left, right } => MemAssert::Apart {
                left: left.den(),
                right: right.den(),
            },
        }
    }
}

/// The assertions that a list denotes, in its order.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn asserts_den(s: Seq<AssertData>) -> Seq<MemAssert> {
    s.map_values(|a: AssertData| a.den())
}

// ---------------------------------------------------------------- Kernel contracts
/// Plan data for the core's `Launch` (`den`).
#[derive(Clone)]
pub struct LaunchData {
    /// Denotes the core field `kernel` (`den`).
    pub kernel: u64,
    /// Denotes the core field `rank` (`den`).
    pub rank: u64,
    /// Denotes the core field `device` (`den`).
    pub device: u64,
    /// Denotes the core field `digest` (`den`).
    pub digest: Vec<u8>,
    /// Denotes the core field `grid` (`den`).
    pub grid: Vec<AffineData>,
    /// Denotes the core field `block` (`den`).
    pub block: Vec<AffineData>,
    /// A copy's other device (the host for an upload or a read-back); `None` for a kernel. Denotes
    /// the core field `peer` (`den`).
    pub peer: Option<u64>,
    /// The kernel's arguments, slot by slot, in the order the kernel declares them. Denotes the
    /// core field `slots` (`den`).
    pub args: Vec<ArgData>,
    /// The communicator of a collective; `None` for every other launch. Denotes the core field
    /// `comm` (`den`).
    pub comm: Option<u64>,
}

/// One argument slot of a launch. A struct passed by value is its fields, a slot each, and a tensor
/// map is the pointer that it is made from; the backend packs them.
#[derive(Clone)]
pub enum ArgData {
    /// A pointer into a buffer: the buffer and the byte offset from its base.
    Ptr {
        /// The buffer the pointer points into.
        buffer: BufferIx,
        /// The offset from the buffer's base, in bytes (as `CellData::offset`); the device address
        /// is base + offset.
        offset: AffineData,
    },
    /// A scalar passed by value.
    Scalar {
        /// Its value.
        value: AffineData,
        /// Its width in bytes.
        width: u64,
    },
    /// A pointer slot the kernel declares but does not use; it is passed as 0, so a real pointer
    /// there is refused.
    Null,
}

impl ArgData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> ArgSlot {
        match self {
            ArgData::Ptr { buffer, offset } => ArgSlot::Ptr {
                buffer: BufferId(buffer.0 as nat),
                offset: offset.den(),
            },
            ArgData::Scalar { value, width } => ArgSlot::Scalar {
                value: value.den(),
                width: width as nat,
            },
            ArgData::Null => ArgSlot::Null,
        }
    }
}

impl LaunchData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> Launch {
        let LaunchData { kernel, rank, device, digest, grid, block, peer, args, comm } = self;
        Launch {
            kernel: KernelId(kernel as nat),
            rank: RankId(rank as nat),
            device: DeviceId(device as nat),
            digest: digest@,
            grid: affines_den(grid@),
            block: affines_den(block@),
            peer: match peer {
                Some(p) => Some(DeviceId(p as nat)),
                None => None,
            },
            slots: args@.map_values(|a: ArgData| a.den()),
            comm: match comm {
                Some(c) => Some(CommId(c as nat)),
                None => None,
            },
        }
    }
}

/// Plan data for the core's `AtomicEvent` (`den`).
#[derive(Clone)]
pub struct EventData {
    /// Denotes the core field `launches` (`den`).
    pub launches: Vec<LaunchData>,
    /// Denotes the core field `preds` (`den`).
    pub preds: Vec<u64>,
    /// Denotes the core field `reads` (`den`).
    pub reads: Vec<ViewData>,
    /// Denotes the core field `writes` (`den`).
    pub writes: Vec<ViewData>,
    /// Denotes the core field `int_pre` (`den`).
    pub int_pre: Vec<AssertData>,
    /// Denotes the core field `int_post` (`den`).
    pub int_post: Vec<AssertData>,
}

impl EventData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> AtomicEvent {
        let EventData { launches, preds, reads, writes, int_pre, int_post } = self;
        AtomicEvent {
            launches: launches@.map_values(|l: LaunchData| l.den()),
            preds: preds@.map_values(|p: u64| EventId(p as nat)),
            reads: views_den(reads@),
            writes: views_den(writes@),
            int_pre: asserts_den(int_pre@),
            int_post: asserts_den(int_post@),
        }
    }
}

/// `num / den * 2^exp2`: exact for the largest finite value of every number format (about `2^128`
/// for a bf16).
#[derive(Clone)]
pub struct RealData {
    /// The numerator.
    pub num: i64,
    /// The denominator; zero is refused.
    pub den: u64,
    /// The power of two the fraction is scaled by.
    pub exp2: u32,
}

impl RealData {
    /// The real number this data denotes.
    // verus-lint: allow(no-new-open-spec): the number a format's largest value denotes, which its codec's proof unfolds
    pub open spec fn val(self) -> real {
        let RealData { num, den, exp2 } = self;
        num as real / den as real * pow2(exp2 as nat) as real
    }
}

/// Plan data for the core's `OwnItems` (`den`).
#[derive(Clone)]
pub struct OwnItemsData {
    /// Denotes the core field `last` (`den`): the item of the last member.
    pub last: AffineData,
    /// Denotes the core field `every` (`den`): how many items each member stands behind the one
    /// before it.
    pub every: u64,
}

impl OwnItemsData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> OwnItems {
        let OwnItemsData { last, every } = self;
        OwnItems { last: last.den(), every: every as nat }
    }

    /// The items one after the other up to the reader, as a request's rows of text stand in a step.
    pub fn up_to_reader() -> (r: Self)
        ensures
            r.den() == up_to_reader(),
    {
        let own = LinearData {
            constant: 0,
            terms: vec![(1, VarData::Dim(0))],
            stride_terms: Vec::new(),
        };
        let r = OwnItemsData { last: AffineData { linear: own, words: Vec::new() }, every: 1 };
        proof {
            r.lemma_up_to_reader();
        }
        r
    }

    /// The data are those of `up_to_reader`.
    spec fn is_up_to_reader(self) -> bool {
        &&& self.every == 1 && self.last.words@.len() == 0
        &&& self.last.linear.constant == 0 && self.last.linear.stride_terms@.len() == 0
        &&& self.last.linear.terms@.len() == 1 && self.last.linear.terms@[0] == (
            1i64,
            VarData::Dim(0),
        )
    }

    proof fn lemma_up_to_reader(self)
        requires
            self.is_up_to_reader(),
        ensures
            self.den() == up_to_reader(),
    {
        reveal(up_to_reader);
        let (d, u) = (self.last.den(), up_to_reader().last);
        assert(d.words =~= u.words);
        assert(d.linear.terms =~= u.linear.terms);
        assert(d.linear.stride_terms =~= u.linear.stride_terms);
    }

    /// Whether the items are those of [`Self::up_to_reader`].
    pub fn check_up_to_reader(&self) -> (r: bool)
        ensures
            r ==> self.den() == up_to_reader(),
    {
        let l = &self.last.linear;
        let ok = self.every == 1 && self.last.words.is_empty() && l.constant == 0
            && l.stride_terms.is_empty() && l.terms.len() == 1 && l.terms[0].0 == 1
            && matches!(
            l.terms[0].1,
            VarData::Dim(0)
        );
        proof {
            if ok {
                self.lemma_up_to_reader();
            }
        }
        ok
    }
}

/// Plan data for the core's `Operand` (`den`).
#[derive(Clone)]
pub enum OperandData {
    /// The core's `Input` case (`den`).
    Input(u64),
    /// The core's `Body` case (`den`).
    Body(u64),
    /// The core's `Carry` case (`den`).
    Carry {
        /// The port that holds the value from before the launch.
        init: u64,
        /// The body node, read at the item before.
        body: u64,
        /// `>= 0` where the item goes on from the item before it.
        cont: AffineData,
    },
    /// The core's `Extended` case (`den`).
    Extended {
        /// The port that holds the first members.
        init: u64,
        /// The body node of the further members.
        body: u64,
        /// The number of members, those of the port among them.
        count: AffineData,
        /// Which items computed the further members.
        own: OwnItemsData,
    },
}

impl OperandData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Operand {
        match self {
            Self::Input(p) => Operand::Input(p as nat),
            Self::Body(b) => Operand::Body(b as nat),
            Self::Carry { init, body, cont } => carry_den(init, body, cont),
            Self::Extended { init, body, count, own } => extended_den(init, body, count, own),
        }
    }
}

/// The core's `Carry` of these numbers and this term.
// verus-lint: allow(no-new-open-spec): a part of `OperandData::den`, which every check's soundness lemma unfolds
pub open spec fn carry_den(init: u64, body: u64, cont: AffineData) -> Operand {
    Operand::Carry { init: init as nat, body: body as nat, cont: cont.den() }
}

/// The core's `Extended` of these numbers and this term.
// verus-lint: allow(no-new-open-spec): a part of `OperandData::den`, which every check's soundness lemma unfolds
pub open spec fn extended_den(
    init: u64,
    body: u64,
    count: AffineData,
    own: OwnItemsData,
) -> Operand {
    Operand::Extended { init: init as nat, body: body as nat, count: count.den(), own: own.den() }
}

/// Plan data for the core's `Port` (`den`).
#[derive(Clone)]
pub struct PortData {
    /// Denotes the core field `view` (`den`).
    pub view: ViewData,
    /// Denotes the core field `members` (`den`).
    pub members: AffineData,
    /// The zero-point guards: where every one holds, the element is 0 and the kernel reads no cell;
    /// empty for an ordinary port (core `Port::zero`; a binding allows them only on padding-step
    /// members).
    pub zero: Vec<AffineData>,
    /// A mirror port: the index of the earlier port whose values this one reads from another copy
    /// (a replicated kernel reads one copy a rank; core `Port::mirror`).
    pub mirror: Option<u64>,
    /// The pinned coordinate (the view's coordinate 3), if any: its guards and count (core
    /// `execution::memory::Pin`).
    pub pin: Option<PinData>,
}

impl PortData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Port {
        let PortData { view, members, zero, mirror, pin } = self;
        Port {
            view: view.den(),
            members: members.den(),
            zero: affines_den(zero@),
            mirror: opt_nat(mirror),
            pin: opt_pin(pin),
        }
    }
}

/// Plan data for the core's `BodyNode` (`den`).
#[derive(Clone)]
pub struct BodyNodeData {
    /// Denotes the core field `op` (`den`).
    pub op: u64,
    /// Denotes the core field `args` (`den`).
    pub args: Vec<OperandData>,
    /// Denotes the core field `len` (`den`).
    pub len: AffineData,
}

impl BodyNodeData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> BodyNode {
        let BodyNodeData { op, args, len } = self;
        BodyNode {
            op: OpId(op as nat),
            args: args@.map_values(|o: OperandData| o.den()),
            len: len.den(),
        }
    }
}

/// Plan data for the core's `Output` (`den`).
#[derive(Clone)]
pub struct OutputData {
    /// Denotes the core field `view` (`den`).
    pub view: ViewData,
    /// Denotes the core field `source` (`den`).
    pub source: OperandData,
    /// The item stores this output only where every term is non-negative; empty for an output every
    /// item stores.
    pub live: Vec<AffineData>,
    /// The pinned coordinate, if any (core `execution::memory::Pin`).
    pub pin: Option<PinData>,
}

impl OutputData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Output {
        let OutputData { view, source, live, pin } = self;
        Output {
            view: view.den(),
            source: source.den(),
            live: affines_den(live@),
            pin: opt_pin(pin),
        }
    }
}

/// Plan data for the core's `KernelContract` (`den`).
#[derive(Clone)]
pub struct ContractData {
    /// Denotes the core field `events` (`den`).
    pub events: Vec<EventData>,
    /// Denotes the core field `items` (`den`).
    pub items: AffineData,
    /// Denotes the core field `inputs` (`den`).
    pub inputs: Vec<PortData>,
    /// Denotes the core field `body` (`den`).
    pub body: Vec<BodyNodeData>,
    /// Denotes the core field `outputs` (`den`).
    pub outputs: Vec<OutputData>,
}

impl ContractData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> KernelContract {
        let ContractData { events, items, inputs, body, outputs } = self;
        KernelContract {
            events: events@.map_values(|e: EventData| e.den()),
            items: items.den(),
            inputs: inputs@.map_values(|p: PortData| p.den()),
            body: body@.map_values(|b: BodyNodeData| b.den()),
            outputs: outputs@.map_values(|o: OutputData| o.den()),
        }
    }
}

// ---------------------------------------------------------------- Plans
/// Plan data for the core's `Binding` (`den`).
#[derive(Clone)]
pub struct BindingData {
    /// Denotes the core field `body_nodes` (`den`).
    pub body_nodes: Vec<NodeIdData>,
    /// Denotes the core field `item_group` (`den`).
    pub item_group: AffineData,
    /// Denotes the core field `item_index` (`den`).
    pub item_index: AffineData,
    /// Denotes the core field `inputs` (`den`).
    pub inputs: Vec<TargetData>,
    /// Denotes the core field `outputs` (`den`).
    pub outputs: Vec<TargetData>,
}

impl BindingData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Binding {
        let BindingData { body_nodes, item_group, item_index, inputs, outputs } = self;
        Binding {
            body_nodes: body_nodes@.map_values(|n: NodeIdData| n.den()),
            item_group: item_group.den(),
            item_index: item_index.den(),
            inputs: inputs@.map_values(|t: TargetData| t.den()),
            outputs: outputs@.map_values(|t: TargetData| t.den()),
        }
    }
}

/// Where an integer fact comes from: item `Entry(x)` of the plan's entry, `int_post[index]` of
/// event `event` of unit `unit`, or the frame's parameter ranges (`Args`). A hint for the reaching
/// check, never part of the denoted plan: a wrong slot is refused.
#[derive(Clone)]
pub enum SrcData {
    /// This fact of the plan's entry.
    Entry(u64),
    /// The parameter ranges: the fact holds at every argument the frame admits (`int_args`). Not
    /// allowed for an exit fact.
    Args,
    /// A fact that an event of a unit leaves behind.
    Post {
        /// The unit.
        unit: u64,
        /// The event of its contract.
        event: u64,
        /// The fact's place in the event's `int_post`.
        index: u64,
    },
}

/// The sources of one event's integer preconditions, in `int_pre` order (a hint, as
/// `UnitData::int_srcs`).
#[derive(Clone)]
pub struct EventFactSourcesData {
    /// One source per `int_pre` fact.
    pub srcs: Vec<SrcData>,
}

/// A unit, the device stream it is submitted to, and the earlier units of other streams it waits
/// for (`waits` enters the plan's `sync`, not the unit). `int_srcs[j].srcs[i]` is the source of
/// `int_pre[i]` of the contract's event `j`.
#[derive(Clone)]
pub struct UnitData {
    /// Denotes the core field `contract` (`den`).
    pub contract: ContractIx,
    /// Denotes the core field `binding` (`den`).
    pub binding: BindingData,
    /// Denotes the core field `stream` (`den`).
    pub stream: StreamIx,
    /// The earlier units it waits for. They enter the core field `sync` of the plan (`sync_den`),
    /// not the unit's `den`.
    pub waits: Vec<UnitIx>,
    /// The sources of its integer preconditions, one entry per event. A hint, outside `den`.
    pub int_srcs: Vec<EventFactSourcesData>,
}

impl UnitData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Unit {
        // Not in den: `waits` enters through the plan's order (`PlanData::den` reads it via
        // `waits_for`); `int_srcs` are proof hints (which event's facts give each integer premise),
        // checked by Rule::ReachingDefs.
        let UnitData { contract, binding, stream, waits: _, int_srcs: _ } = self;
        Unit {
            contract: ContractId(contract.0 as nat),
            binding: binding.den(),
            stream: stream.0 as nat,
        }
    }
}

/// An allocation: its device and the sizes of its tiles (consecutive byte ranges, tile 0 first).
#[derive(Clone)]
pub struct AllocData {
    /// Denotes the core field `device` (`den`).
    pub device: u64,
    /// Denotes the core field `tiles` (`den`).
    pub tiles: Vec<LinearData>,
}

impl AllocData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> AllocFrame {
        let AllocData { device, tiles } = self;
        AllocFrame { device: DeviceId(device as nat), tiles: linears_den(tiles@) }
    }
}

/// A buffer: tiles `first..first + count` of allocation `alloc`.
#[derive(Clone)]
pub struct BufferData {
    /// Denotes the core field `alloc` (`den`).
    pub alloc: u64,
    /// Denotes the core field `first` (`den`).
    pub first: u64,
    /// Denotes the core field `count` (`den`).
    pub count: u64,
}

impl BufferData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> BufferFrame {
        let BufferData { alloc, first, count } = self;
        BufferFrame { alloc: AllocId(alloc as nat), first: first as nat, count: count as nat }
    }
}

/// What a plan assumes of a step's arguments. `params[p]` is the closed range of parameter `p`.
#[derive(Clone)]
pub struct FrameData {
    /// Denotes the core field `params` (`den`).
    pub params: Vec<(i64, i64)>,
    /// Denotes the core field `allocs` (`den`).
    pub allocs: Vec<AllocData>,
    /// Denotes the core field `buffers` (`den`).
    pub buffers: Vec<BufferData>,
}

impl FrameData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> ArgFrame {
        let FrameData { params, allocs, buffers } = self;
        ArgFrame {
            params: IMap::new(
                |p: ParamId| p.0 < params@.len(),
                |p: ParamId|
                    ParamRange {
                        lo: params@[p.0 as int].0 as int,
                        hi: params@[p.0 as int].1 as int,
                    },
            ),
            allocs: IMap::new(
                |a: AllocId| a.0 < allocs@.len(),
                |a: AllocId| allocs@[a.0 as int].den(),
            ),
            buffers: IMap::new(
                |b: BufferId| b.0 < buffers@.len(),
                |b: BufferId| buffers@[b.0 as int].den(),
            ),
        }
    }
}

// ---------------------------------------------------------------- Proof hints
/// Where a value comes from: entry assertion `x` of the plan, or output `output` of unit `unit`. A
/// hint, never part of the denoted plan.
#[derive(Clone)]
pub enum ValSrcData {
    /// Entry assertion `x` of the plan.
    Entry(u64),
    /// Output `output` of unit `unit`.
    Out {
        /// The writing unit.
        unit: UnitIx,
        /// Its output.
        output: u64,
    },
}

/// One multiplier list of a reindex certificate: `(multiplier, fact)` pairs, each multiplier at
/// least 0, that add the facts up to one goal inequality.
#[derive(Clone)]
pub struct MultipliersData {
    /// The pairs.
    pub pairs: Vec<(i64, u64)>,
}

/// A reindex certificate: one term per source coordinate over the reader's coordinates and
/// parameters (`sig`), and one multiplier list per source bound and guard (`hints`). Untrusted:
/// `reach_reindex::check_reindex` verifies it.
#[derive(Clone)]
pub struct ReindexData {
    /// The term of each source coordinate.
    pub sig: Vec<LinearData>,
    /// One multiplier list per goal, in the order `reach_reindex` numbers them.
    pub hints: Vec<MultipliersData>,
}

/// A slice word read in another block than its source word, through equal blocks
/// (`reindex_words::chain_ok`): the atom's index (`index`, exactly the slice word's index term), a
/// constant bound `bound` with `0 <= index < bound` over the slice's box (`hints`: goals 0 and 1,
/// facts numbered as for the slice without its guards: box facts, then the parameters' ranges), and
/// per step from the slice's buffer to the source's, the two carried facts that say the blocks are
/// equal (indices into the piece's carried facts: `x - y >= 0`, then `y - x >= 0`). Untrusted:
/// `reindex_words_x::check_words_reindex` verifies it.
#[derive(Clone)]
pub struct EqualBlockWordData {
    /// The atom's index.
    pub index: LinearData,
    /// Its bound over the slice's box.
    pub bound: u64,
    /// The two box hints.
    pub hints: Vec<MultipliersData>,
    /// The steps' fact pairs.
    pub pairs: Vec<(u64, u64)>,
}

/// A carried fact's point as terms over a slice's point (`map.sig`, one term per fact coordinate),
/// with hints that the point lies in the fact's box (`map.hints`: goals `2k` and `2k + 1` for fact
/// coordinate `k`; facts numbered as for the slice without its guards, so its box facts and then
/// the parameters' ranges). Untrusted: `words_live::check_guards_live` verifies it.
#[derive(Clone)]
pub struct FactInstanceData {
    /// The fact, an index into the piece's carried facts.
    pub fact: u64,
    /// The point map and its box hints.
    pub map: ReindexData,
}

/// One piece of a read: its source and the certificate that the source's `Stores` gives the piece.
#[derive(Clone)]
pub struct PieceData {
    /// The source.
    pub src: ValSrcData,
    /// The certificate.
    pub reindex: ReindexData,
    /// The integer facts the piece carries from where they hold to the reader (each an entry fact
    /// of the plan, or a fact an earlier unit's last event leaves behind). The certificate may use
    /// them; the check asks that no unit between writes what they read.
    pub facts: Vec<SrcData>,
    /// For a slice that reads index words: where each of its guard words is a word of a carried
    /// fact (`words_live::check_guards_live`).
    pub live: Vec<FactInstanceData>,
    /// For a source word in another block than its slice word: the equal-block chain that joins
    /// them (`reindex_alias_x::check_aliases`).
    pub alias: Vec<EqualBlockWordData>,
}

/// A proof hint a check reads. Every kind is untrusted: a missing or a wrong hint is a refusal by
/// name, never an acceptance.
#[derive(Clone)]
pub enum ProofHint {
    /// Input port `port` of unit `unit` (or, with `unit` `None`, the `Stores` exit fact `port`) is
    /// read in pieces (Rule::ReachingDefs, value half): one piece over the whole read, or several,
    /// cut off one after the other: the first where the first guard is at least 0, the others in
    /// the same way where it is negative.
    Pieces {
        /// The reading unit, or `None` for an exit fact.
        unit: Option<UnitIx>,
        /// The input port, or the exit fact's index.
        port: u64,
        /// The guards, one fewer than the pieces.
        guards: Vec<AffineData>,
        /// The pieces, at least one.
        pieces: Vec<PieceData>,
    },
}

/// `exit_srcs[i]` is the source of the integer fact `exit[i]` (a hint, as `UnitData::int_srcs`).
#[derive(Clone)]
pub struct PlanData {
    /// Denotes the core field `units` (`den`).
    pub units: Vec<UnitData>,
    /// Denotes the core field `streams` (`den`).
    pub streams: u64,
    /// Denotes the core field `entry` (`den`).
    pub entry: Vec<AssertData>,
    /// Denotes the core field `exit` (`den`).
    pub exit: Vec<AssertData>,
    /// The sources of the integer facts in `exit`. A hint, outside `den`.
    pub exit_srcs: Vec<SrcData>,
    /// Denotes the core field `frame` (`den`).
    pub frame: FrameData,
    /// `Some(fixed)`: the plan may be captured and replayed for every batch of its class. `fixed`
    /// lists the only parameters that its launch arguments, grids and blocks may read, and they
    /// read no memory word. A launch that reads a listed parameter, for example a live count, goes
    /// into no graph: the session launches it by itself, with each record's own number. `None`: the
    /// plan is not captured. Rule::Capture checks the list, and refuses a plan that leaves out a
    /// parameter it reads.
    pub captured: Option<Vec<ParamIx>>,
    /// Proof hints for the checks (outside `den`; see `ProofHint`).
    pub hints: Vec<ProofHint>,
}

/// Unit `v` lists `u` among its waits.
// verus-lint: allow(no-new-open-spec): the plan's happens-before as den builds it; the order lemmas unfold it
#[verifier::opaque]
pub open spec fn waits_for(units: Seq<UnitData>, v: nat, u: nat) -> bool {
    exists|i: int|
        0 <= i < units[v as int].waits@.len() && #[trigger] units[v as int].waits@[i].0 == u
}

/// Unit `u` directly precedes unit `v`: earlier on the same stream, or `v` waits for it.
// verus-lint: allow(no-new-open-spec): the plan's happens-before as den builds it; the order lemmas unfold it
pub open spec fn direct(units: Seq<UnitData>, u: nat, v: nat) -> bool {
    &&& v < units.len()
    &&& {
        ||| u < v && units[u as int].stream == units[v as int].stream
        ||| waits_for(units, v, u)
    }
}

/// A chain of `n + 1` direct steps leads from `u` to `v`.
// verus-lint: allow(no-new-open-spec): the plan's happens-before as den builds it; the order lemmas unfold it
#[verifier::opaque]
pub open spec fn path(units: Seq<UnitData>, u: nat, v: nat, n: nat) -> bool
    decreases n,
{
    if n == 0 {
        direct(units, u, v)
    } else {
        exists|x: nat| #[trigger] direct(units, u, x) && path(units, x, v, (n - 1) as nat)
    }
}

/// Unit `u` finishes before unit `v` starts: the transitive closure of `direct`.
// verus-lint: allow(no-new-open-spec): the plan's happens-before as den builds it; the order lemmas unfold it
#[verifier::opaque]
pub open spec fn ordered(units: Seq<UnitData>, u: nat, v: nat) -> bool {
    exists|n: nat| #[trigger] path(units, u, v, n)
}

/// The plan's order as the core's `sync`: the pairs `(u, v)` where unit `u` finishes before unit
/// `v` starts (`ordered`).
// verus-lint: allow(no-new-open-spec): the plan's happens-before as den builds it; the order lemmas unfold it
pub open spec fn sync_den(units: Seq<UnitData>) -> ISet<(nat, nat)> {
    ISet::new(|e: (nat, nat)| ordered(units, e.0, e.1))
}

impl PlanData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> ExecutionPlan {
        // Not in den: `exit_srcs` and `hints` are proof hints; `captured` is checked by
        // Rule::Capture.
        let PlanData { units, streams, entry, exit, exit_srcs: _, frame, captured: _, hints: _ } =
            self;
        ExecutionPlan {
            units: units@.map_values(|u: UnitData| u.den()),
            streams: streams as nat,
            sync: sync_den(units@),
            entry: asserts_den(entry@),
            exit: asserts_den(exit@),
            frame: frame.den(),
        }
    }
}

/// What kind of device a device id names.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DeviceKindData {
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

/// One device of the deployment: the node (address space) it is in, its kind, and its ordinal among
/// that node's devices of that kind and backend. Index `i` of `DeploymentData::devices` is
/// `DeviceId(i)`; no code assumes that device 0 is the host.
#[derive(Clone)]
pub struct DeviceData {
    /// The node: one process with one range of addresses (core `DeviceInfo::node`).
    pub node: u64,
    /// The host or a device with its backend id.
    pub kind: DeviceKindData,
    /// Its ordinal among the node's devices of that kind and backend.
    pub ordinal: u64,
}

impl DeviceKindData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> DeviceKind {
        match self {
            DeviceKindData::Host => DeviceKind::Host,
            DeviceKindData::Device { backend } => DeviceKind::Device { backend: backend@ },
        }
    }
}

impl DeviceData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> DeviceInfo {
        let DeviceData { node, kind, ordinal } = self;
        DeviceInfo { node: node as nat, kind: kind.den(), ordinal: ordinal as nat }
    }
}

/// What the data's numbers name: `ops[i]` is op `OpId(i)`, `codecs[i]` codec `CodecId(i)`,
/// `laws[i]` the law that justifies row `i` of `GraphData::laws` and `parts[i]` the one for row `i`
/// of `GraphData::parts` (their words are the numbers of the ops the law relates), and `decode` the
/// step rules the deployment serves. Each list has the length of what it names, and the `Library`
/// refuses an id it does not know by name; nothing falls back to a default.
#[derive(Clone)]
pub struct PolicyData {
    /// One row per op id.
    pub ops: Vec<RegisteredSpec>,
    /// One row per codec id.
    pub codecs: Vec<RegisteredSpec>,
    /// The step rules this deployment serves.
    pub decode: Vec<RegisteredSpec>,
    /// One row per law-table row.
    pub laws: Vec<RegisteredSpec>,
    /// One row per partition-table row.
    pub parts: Vec<RegisteredSpec>,
}

/// Plan data for the core's `Deployment` (`den`).
#[derive(Clone)]
pub struct DeploymentData {
    /// What each op, codec, law and partition row of the data is, and the step rule: read by the
    /// `Library`, not by `den` (the data's numbers mean nothing without it).
    pub policy: PolicyData,
    /// The devices: `devices[i]` is `DeviceId(i)` (the host and the GPUs). Denotes the
    /// core field `devices` (`den`).
    pub devices: Vec<DeviceData>,
    /// Denotes the core field `reference_graph` (`den`).
    pub reference_graph: GraphData,
    /// Denotes the core field `cert` (`den`).
    pub cert: Vec<RewriteData>,
    /// Denotes the core field `contracts` (`den`).
    pub contracts: Vec<ContractData>,
    /// Denotes the core field `plans` (`den`).
    pub plans: Vec<PlanData>,
}

impl PolicyData {
    /// The rows that the checks of a graph read: what its operators are, and which law justifies
    /// each row of its two tables.
    pub fn graph_specs(&self) -> (r: GraphSpecs<'_>)
        ensures
            r.ops@ == self.ops@,
            r.laws@ == self.laws@,
            r.parts@ == self.parts@,
    {
        GraphSpecs {
            ops: self.ops.as_slice(),
            laws: self.laws.as_slice(),
            parts: self.parts.as_slice(),
        }
    }
}

impl DeploymentData {
    /// The deployment this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Deployment {
        // Not in den: `policy` is the libraries' input (a verified result's `pe()` is `L::env(d)`).
        // `raw()` carries it.
        let DeploymentData { policy: _, devices, reference_graph: g1, cert, contracts, plans } =
            self;
        Deployment {
            devices: devices@.map_values(|x: DeviceData| x.den()),
            reference_graph: g1.den(),
            cert: cert_den(cert@),
            contracts: IMap::new(
                |c: ContractId| c.0 < contracts@.len(),
                |c: ContractId| contracts@[c.0 as int].den(),
            ),
            plans: plans@.map_values(|p: PlanData| p.den()),
        }
    }
}

// ---------------------------------------------------------------- Facts every check uses
/// Every unit waits only for earlier units.
// verus-lint: allow(no-new-open-spec): the condition the plan's sync points forward on (lemma_sync_forward); checks state it
#[verifier::opaque]
pub open spec fn waits_back(units: Seq<UnitData>) -> bool {
    forall|v: int, i: int|
        0 <= v < units.len() && 0 <= i < units[v].waits@.len() ==> #[trigger] units[v].waits@[i].0
            < v
}

/// A chain of direct steps leads to a later unit of the plan, when every unit waits only for
/// earlier ones.
pub proof fn lemma_path_forward(units: Seq<UnitData>, u: nat, v: nat, n: nat)
    requires
        waits_back(units),
        path(units, u, v, n),
    ensures
        u < v < units.len(),
    decreases n,
{
    reveal(path);
    reveal(waits_back);
    reveal(waits_for);
    if n > 0 {
        assert forall|x: nat| #[trigger]
            direct(units, u, x) && path(units, x, v, (n - 1) as nat) implies u < v
            < units.len() by {
            lemma_path_forward(units, x, v, (n - 1) as nat);
        }
    }
}

/// A plan's `sync` points forward (`execution::run::hb_forward` asks this) exactly when its units
/// wait only for earlier ones.
pub proof fn lemma_sync_forward(units: Seq<UnitData>)
    ensures
        waits_back(units) <==> forall|u: nat, v: nat| #[trigger]
            sync_den(units).contains((u, v)) ==> u < v,
{
    reveal(ordered);
    reveal(path);
    reveal(waits_back);
    reveal(waits_for);
    if waits_back(units) {
        assert forall|u: nat, v: nat| #[trigger] sync_den(units).contains((u, v)) implies u < v by {
            assert forall|n: nat| #[trigger] path(units, u, v, n) implies u < v by {
                lemma_path_forward(units, u, v, n);
            }
        }
    }
    if forall|u: nat, v: nat| #[trigger] sync_den(units).contains((u, v)) ==> u < v {
        assert forall|v: int, i: int|
            0 <= v < units.len() && 0 <= i
                < units[v].waits@.len() implies #[trigger] units[v].waits@[i].0 < v by {
            let u = units[v].waits@[i].0 as nat;
            assert(waits_for(units, v as nat, u));
            assert(path(units, u, v as nat, 0));
            assert(sync_den(units).contains((u, v as nat)));
        }
    }
}

/// Two chains of direct steps join into one.
pub proof fn lemma_path_join(units: Seq<UnitData>, u: nat, x: nat, v: nat, n: nat, k: nat)
    requires
        path(units, u, x, n),
        path(units, x, v, k),
    ensures
        path(units, u, v, n + k + 1),
    decreases n,
{
    reveal(path);
    if n == 0 {
        assert(direct(units, u, x) && path(units, x, v, k));
    } else {
        assert((n - 1) as nat + k + 1 == (n + k + 1 - 1) as nat);
        assert forall|y: nat| #[trigger]
            direct(units, u, y) && path(units, y, x, (n - 1) as nat) implies path(
            units,
            u,
            v,
            n + k + 1,
        ) by {
            lemma_path_join(units, y, x, v, (n - 1) as nat, k);
            assert(direct(units, u, y) && path(units, y, v, (n + k + 1 - 1) as nat));
        }
    }
}

/// `ordered` is transitive, so the denoted `sync` is transitively closed, as `ExecutionPlan` asks.
pub proof fn lemma_ordered_trans(units: Seq<UnitData>, u: nat, x: nat, v: nat)
    requires
        ordered(units, u, x),
        ordered(units, x, v),
    ensures
        ordered(units, u, v),
{
    reveal(ordered);
    assert forall|n: nat, k: nat| #[trigger]
        path(units, u, x, n) && #[trigger] path(units, x, v, k) implies ordered(units, u, v) by {
        lemma_path_join(units, u, x, v, n, k);
    }
}

} // verus!

//! **The contract that a unit's plain data writes down** (`read_contract`): the core's words for
//! what the emitter reads of a plan. The plan that the start judges is the same data in checked
//! types, and denotes the same contract: `coral-backend-compiled-texts` proves it of every type
//! here (its module `reading`).
//!
//! Each function takes its type apart with every field named and no `..`, so a new field is an
//! error here until somebody says what it means.
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, OpId};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// A variable.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_var(w: VarWire) -> Var {
    match w {
        VarWire::Dim(d) => Var::Dim(DimId(d as nat)),
        VarWire::Param(p) => Var::Param(ParamId(p.0 as nat)),
        VarWire::ItemDiv(n) => Var::ItemDiv(n as nat),
        VarWire::ItemMod(n) => Var::ItemMod(n as nat),
    }
}

/// A sum of variables.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_linear(w: LinearWire) -> Linear {
    let LinearWire { constant, terms, stride_terms } = w;
    Linear {
        constant: constant as int,
        terms: terms@.map_values(|t: (i64, VarWire)| (t.0 as int, read_var(t.1))),
        stride_terms: stride_terms@.map_values(
            |t: (u64, u64)| (DimId(t.0 as nat), ParamId(t.1 as nat)),
        ),
    }
}

/// A list of sums.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_linears(w: Seq<LinearWire>) -> Seq<Linear> {
    w.map_values(|x: LinearWire| read_linear(x))
}

/// How a word is read.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_word_kind(w: WordKindWire) -> WordKind {
    match w {
        WordKindWire::U8 => WordKind::U8,
        WordKindWire::U32 => WordKind::U32,
        WordKindWire::I32 => WordKind::I32,
        WordKindWire::U64 => WordKind::U64,
        WordKindWire::I64 => WordKind::I64,
    }
}

/// A word of a table.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_word(w: WordWire) -> Word {
    let WordWire { buffer, index, kind } = w;
    Word {
        buffer: BufferId(buffer.0 as nat),
        index: read_linear(index),
        kind: read_word_kind(kind),
    }
}

/// A sum that reads words too.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_affine(w: AffineWire) -> Affine {
    let AffineWire { linear, words } = w;
    Affine {
        linear: read_linear(linear),
        words: words@.map_values(|t: (i64, WordWire)| (t.0 as int, read_word(t.1))),
    }
}

/// A list of such sums.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_affines(w: Seq<AffineWire>) -> Seq<Affine> {
    w.map_values(|x: AffineWire| read_affine(x))
}

/// A cell.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_cell(w: CellWire) -> Cell {
    let CellWire { buffer, offset, width } = w;
    Cell {
        buffer: BufferId(buffer.0 as nat),
        offset: read_affine(offset),
        dtype: DType { width: width as nat },
    }
}

/// A list of cells.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_cells(w: Seq<CellWire>) -> Seq<Cell> {
    w.map_values(|x: CellWire| read_cell(x))
}

/// A view.
#[verifier::opaque]
pub open spec fn read_view(w: ViewWire) -> View {
    let ViewWire { rank, bounds, guards, cells, write_units, codec, lane } = w;
    View {
        rank: rank as nat,
        bounds: read_linears(bounds@),
        guards: read_affines(guards@),
        cells: read_cells(cells@),
        write_units: read_cells(write_units@),
        codec: CodecId(codec as nat),
        lane: read_linear(lane),
    }
}

/// A list of views.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_views(w: Seq<ViewWire>) -> Seq<View> {
    w.map_values(|x: ViewWire| read_view(x))
}

/// A pinned coordinate.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_pin(w: Option<PinWire>) -> PinRef {
    match w {
        Some(PinWire { guards, count }) => pinned(
            Pin { guards: read_affines(guards@), count: read_linear(count) },
        ),
        None => no_pin(),
    }
}

/// A name of the graph.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_target(w: TargetWire) -> TargetName {
    let TargetWire { node: NodeIdWire { base, sub }, group, index, element, pin } = w;
    TargetName {
        node: GraphNodeId { base: base.0 as nat, sub: sub as nat },
        group: read_affine(group),
        index: read_affine(index),
        element: read_affine(element),
        pin: read_pin(pin),
    }
}

/// One side of a fact that two families are apart.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_family(w: FamilyWire) -> Family {
    let FamilyWire { rank, bounds, guards, value } = w;
    Family {
        rank: rank as nat,
        bounds: read_linears(bounds@),
        guards: read_affines(guards@),
        value: read_affine(value),
    }
}

/// A fact about memory.
#[verifier::opaque]
pub open spec fn read_assert(w: AssertWire) -> MemAssert {
    match w {
        AssertWire::Stores { view, target } => MemAssert::Stores {
            view: read_view(view),
            target: read_target(target),
        },
        AssertWire::AllHold { rank, bounds, guards, conclusion } => MemAssert::AllHold {
            rank: rank as nat,
            bounds: read_linears(bounds@),
            guards: read_affines(guards@),
            conclusion: read_affine(conclusion),
        },
        AssertWire::Distinct { rank, bounds, guards, value } => MemAssert::Distinct {
            rank: rank as nat,
            bounds: read_linears(bounds@),
            guards: read_affines(guards@),
            value: read_affine(value),
        },
        AssertWire::Apart { left, right } => MemAssert::Apart {
            left: read_family(left),
            right: read_family(right),
        },
    }
}

/// A list of facts.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_asserts(w: Seq<AssertWire>) -> Seq<MemAssert> {
    w.map_values(|x: AssertWire| read_assert(x))
}

/// An argument of a launch.
#[verifier::opaque]
pub open spec fn read_arg(w: ArgWire) -> ArgSlot {
    match w {
        ArgWire::Ptr { buffer, offset } => ArgSlot::Ptr {
            buffer: BufferId(buffer.0 as nat),
            offset: read_affine(offset),
        },
        ArgWire::Scalar { value, width } => ArgSlot::Scalar {
            value: read_affine(value),
            width: width as nat,
        },
        ArgWire::Null => ArgSlot::Null,
    }
}

/// A launch.
#[verifier::opaque]
pub open spec fn read_launch(w: LaunchWire) -> Launch {
    let LaunchWire { kernel, rank, device, digest, grid, block, peer, args, comm } = w;
    Launch {
        kernel: KernelId(kernel as nat),
        rank: RankId(rank as nat),
        device: DeviceId(device as nat),
        digest: digest@,
        grid: read_affines(grid@),
        block: read_affines(block@),
        peer: match peer {
            Some(p) => Some(DeviceId(p as nat)),
            None => None,
        },
        slots: args@.map_values(|a: ArgWire| read_arg(a)),
        comm: match comm {
            Some(c) => Some(CommId(c as nat)),
            None => None,
        },
    }
}

/// An event.
#[verifier::opaque]
pub open spec fn read_event(w: EventWire) -> AtomicEvent {
    let EventWire { launches, preds, reads, writes, int_pre, int_post } = w;
    AtomicEvent {
        launches: launches@.map_values(|l: LaunchWire| read_launch(l)),
        preds: preds@.map_values(|p: u64| EventId(p as nat)),
        reads: read_views(reads@),
        writes: read_views(writes@),
        int_pre: read_asserts(int_pre@),
        int_post: read_asserts(int_post@),
    }
}

/// Which items an operand goes on with.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_own_items(w: OwnItemsWire) -> OwnItems {
    let OwnItemsWire { last, every } = w;
    OwnItems { last: read_affine(last), every: every as nat }
}

/// An operand of the body.
#[verifier::opaque]
pub open spec fn read_operand(w: OperandWire) -> Operand {
    match w {
        OperandWire::Input(p) => Operand::Input(p as nat),
        OperandWire::Body(b) => Operand::Body(b as nat),
        OperandWire::Carry { init, body, cont } => Operand::Carry {
            init: init as nat,
            body: body as nat,
            cont: read_affine(cont),
        },
        OperandWire::Extended { init, body, count, own } => Operand::Extended {
            init: init as nat,
            body: body as nat,
            count: read_affine(count),
            own: read_own_items(own),
        },
    }
}

/// A port.
#[verifier::opaque]
pub open spec fn read_port(w: PortWire) -> Port {
    let PortWire { view, members, zero, mirror, pin } = w;
    Port {
        view: read_view(view),
        members: read_affine(members),
        zero: read_affines(zero@),
        mirror: match mirror {
            Some(p) => Some(p as nat),
            None => None,
        },
        pin: read_pin(pin),
    }
}

/// A node of the body.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_body_node(w: BodyNodeWire) -> BodyNode {
    let BodyNodeWire { op, args, len } = w;
    BodyNode {
        op: OpId(op as nat),
        args: args@.map_values(|a: OperandWire| read_operand(a)),
        len: read_affine(len),
    }
}

/// An output.
// verus-lint: allow(no-new-open-spec): the meaning of a contract's plain data, which each check's proof unfolds
pub open spec fn read_output(w: OutputWire) -> Output {
    let OutputWire { view, source, live, pin } = w;
    Output {
        view: read_view(view),
        source: read_operand(source),
        live: read_affines(live@),
        pin: read_pin(pin),
    }
}

/// **The contract.**
#[verifier::opaque]
pub open spec fn read_contract(w: ContractWire) -> KernelContract {
    let ContractWire { events, items, inputs, body, outputs } = w;
    KernelContract {
        events: events@.map_values(|e: EventWire| read_event(e)),
        items: read_affine(items),
        inputs: inputs@.map_values(|p: PortWire| read_port(p)),
        body: body@.map_values(|b: BodyNodeWire| read_body_node(b)),
        outputs: outputs@.map_values(|x: OutputWire| read_output(x)),
    }
}

} // verus!

//! The deployment: three device rows, seven contracts and three plans, in the form that
//! `std/planners/block-diffusion` builds them.
//!
//! Row 0 is the host that submits and the GPU's home, row 1 the GPU, row 2 a second host row that
//! only reads: a row that reads outputs may not be a GPU's home.
//!
//! | Plan | Units | Buffers after W (0), P (1), B (2) |
//! |---|---|---|
//! | 0 input | fill; upload to P | 3 inbox, 4 slot |
//! | 1 round | the kernel; copy of B to the host; host read | 3 outbox |
//! | 2 load | fill; upload to W | 3 weight source, 4 slot |
//!
//! W is the weight, P the request's prompt and B its block. P and B are parts of 256 bytes, one a
//! request, named by the request slot; there is one request slot. The kernel computes the ids, the
//! logits and the block in one launch; it reads B only if there is a round before, and writes the
//! new block in its place.
use crate::model::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::graph::node;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Index terms
/// `c` plus the sum of `ts`.
pub open spec fn lin(c: int, ts: Seq<(int, Var)>) -> Linear {
    Linear { constant: c, terms: ts, stride_terms: seq![] }
}

/// `l`, which reads no word of memory.
pub open spec fn plain(l: Linear) -> Affine {
    Affine { linear: l, words: seq![] }
}

/// The number `c`.
pub open spec fn num(c: int) -> Linear {
    lin(c, seq![])
}

/// Coordinate `k` of a point.
pub open spec fn dim(k: nat) -> Var {
    Var::Dim(DimId(k))
}

/// Parameter `p`.
pub open spec fn par(p: nat) -> Linear {
    lin(0, seq![(1int, Var::Param(ParamId(p)))])
}

/// The rounds of the record: 1.
pub open spec fn p_rows() -> nat {
    0
}

/// The request's prompt tokens.
pub open spec fn p_words() -> nat {
    1
}

/// The rounds before this one that it follows: 0 or 1.
pub open spec fn p_before() -> nat {
    2
}

/// The request's slot.
pub open spec fn p_buffer_part() -> nat {
    3
}

/// Where a value starts in its buffer.
#[derive(Clone, Copy)]
pub enum BlockPart {
    /// At the first byte.
    Whole,
    /// At the request's part: 256 bytes for each slot.
    RequestPart,
    /// At the first byte, written as the request slot's part moved back by as much: a copy's target
    /// is its source moved by one shift.
    Moved,
}

/// The terms of that place.
pub open spec fn part_terms(part: BlockPart) -> Seq<(int, Var)> {
    let buffer_part = Var::Param(ParamId(p_buffer_part()));
    match part {
        BlockPart::Whole => seq![],
        BlockPart::RequestPart => seq![(256int, buffer_part)],
        BlockPart::Moved => seq![(256int, buffer_part), (-256int, buffer_part)],
    }
}

// ---------------------------------------------------------------- Values in buffers
/// How the numbers of a value lie, four bytes each.
#[derive(Clone, Copy)]
pub enum BlockForm {
    /// The weight: one array, as a checkpoint's loader reads it, in the format `real32`.
    Weight,
    /// The prompt: one word a member, member after member.
    Words,
    /// The block: a row of two words an item, row after row, as an output is read.
    Rows,
}

/// The terms of a number's place in its value.
pub open spec fn form_terms(form: BlockForm) -> Seq<(int, Var)> {
    match form {
        BlockForm::Weight => seq![(4int, dim(2))],
        BlockForm::Words => seq![(4int, dim(1)), (4int, dim(2))],
        BlockForm::Rows => seq![(8int, dim(0)), (4int, dim(2))],
    }
}

/// A value in buffer `b`: `bounds` are its items, the members of an item and the numbers of a
/// member.
pub open spec fn words_view(
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
) -> View {
    View {
        rank: 3,
        bounds: seq![bounds.0, bounds.1, num(bounds.2)],
        guards: seq![],
        cells: seq![
            Cell {
                buffer: BufferId(b),
                offset: plain(lin(0, form_terms(form) + part_terms(part))),
                dtype: DType { width: 4 },
            },
        ],
        write_units: seq![],
        codec: if form is Weight {
            real32()
        } else {
            word32()
        },
        lane: num(0),
    }
}

/// The element that coordinate 2 names, of the value of node `n` that key `(g, x)` names.
pub open spec fn named(n: nat, g: int, x: Linear) -> TargetName {
    target(node(n), plain(num(g)), plain(x), elem_affine())
}

/// The value of a round: its key counts the record's rounds.
pub open spec fn round_index() -> Linear {
    lin(0, seq![(1int, dim(0))])
}

/// The weight in buffer `b`, as `items` items.
pub open spec fn weight_fact(b: nat, items: Linear) -> MemAssert {
    MemAssert::Stores {
        view: words_view(b, (items, num(1), 6), BlockForm::Weight, BlockPart::Whole),
        target: named(2, -1, num(0)),
    }
}

/// The request's prompt in buffer `b`.
pub open spec fn prompt_fact(b: nat, part: BlockPart) -> MemAssert {
    MemAssert::Stores {
        view: words_view(b, (par(p_rows()), par(p_words()), 1), BlockForm::Words, part),
        target: named(0, 0, lin(0, seq![(1int, dim(1))])),
    }
}

/// The block that this round left, in buffer `b`.
pub open spec fn block_fact(b: nat, part: BlockPart) -> MemAssert {
    MemAssert::Stores {
        view: words_view(b, (par(p_rows()), num(1), 2), BlockForm::Rows, part),
        target: named(4, -2, round_index()),
    }
}

/// The block that the round before left, if there is one.
pub open spec fn before_fact() -> MemAssert {
    MemAssert::Stores {
        view: words_view(
            2,
            (par(p_rows()), par(p_before()), 2),
            BlockForm::Rows,
            BlockPart::RequestPart,
        ),
        target: named(4, -3, round_index()),
    }
}

/// The same view, written: its cells are its write units.
pub open spec fn as_written(v: View) -> View {
    View { write_units: v.cells, ..v }
}

// ---------------------------------------------------------------- Contracts
/// The start of the value in buffer `b`.
pub open spec fn ptr_to(b: nat, part: BlockPart) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(b), offset: plain(lin(0, part_terms(part))) }
}

/// The byte `b`, 32 times.
#[verifier::opaque]
// verus-lint: allow(bytes): the digest that names a call's code
pub open spec fn repeated(b: u8) -> Seq<u8> {
    seq![
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
        b,
    ]
}

/// The digest of the round's launch, as a plan names it: 32 made-up bytes. No code has it.
#[verifier::opaque]
// verus-lint: allow(bytes): the digest that names a call's code
pub open spec fn round_digest() -> Seq<u8> {
    seq![
        0xc9u8,
        0x1bu8,
        0x62u8,
        0x4au8,
        0x12u8,
        0x1du8,
        0x4fu8,
        0x6cu8,
        0xd8u8,
        0xb8u8,
        0x93u8,
        0xbcu8,
        0xf6u8,
        0x30u8,
        0xcfu8,
        0x60u8,
        0xb7u8,
        0x7cu8,
        0x03u8,
        0x14u8,
        0x47u8,
        0x14u8,
        0x34u8,
        0xc5u8,
        0xbbu8,
        0x23u8,
        0x66u8,
        0xf4u8,
        0xdbu8,
        0x5du8,
        0x11u8,
        0xf1u8,
    ]
}

/// The digest of kernel `k`: 0 the host's copy, 1 the GPU's, 2 the round, 3 the host's read. The
/// copies and the read have those of the simulated CPU backend.
// verus-lint: allow(bytes): the digest that names a call's code
pub open spec fn digest_of(k: nat) -> Seq<u8> {
    if k == 0 {
        repeated(0xc1)
    } else if k == 1 {
        repeated(0xc0)
    } else if k == 2 {
        round_digest()
    } else {
        repeated(0xc2)
    }
}

/// The grid and the block of kernel `k`: one thread for the round, since no device launches a
/// kernel without three dimensions; none for a copy or the host's work.
pub open spec fn dims_of(k: nat) -> Seq<Affine> {
    if k == 2 {
        seq![plain(num(1)), plain(num(1)), plain(num(1))]
    } else {
        seq![]
    }
}

/// Every dimension that `l` states is one.
pub open spec fn dims_one(l: Launch) -> bool {
    &&& forall|g: int| 0 <= g < l.grid.len() ==> #[trigger] l.grid[g] == plain(num(1))
    &&& forall|g: int| 0 <= g < l.block.len() ==> #[trigger] l.block[g] == plain(num(1))
}

/// A launch on row `d` with the arguments `slots`.
pub open spec fn launch(
    kernel: nat,
    d: nat,
    peer: Option<DeviceId>,
    slots: Seq<ArgSlot>,
) -> Launch {
    Launch {
        kernel: KernelId(kernel),
        rank: RankId(0),
        device: DeviceId(d),
        digest: digest_of(kernel),
        grid: dims_of(kernel),
        block: dims_of(kernel),
        peer,
        slots,
        comm: None,
    }
}

/// `n` bytes of buffer `b`, one byte a point.
pub open spec fn flat(b: nat, part: BlockPart, n: int, written: bool) -> View {
    let cell = Cell {
        buffer: BufferId(b),
        offset: plain(lin(0, seq![(1int, dim(0))] + part_terms(part))),
        dtype: DType { width: 1 },
    };
    View {
        rank: 1,
        bounds: seq![num(n)],
        guards: seq![],
        cells: seq![cell],
        write_units: if written {
            seq![cell]
        } else {
            seq![]
        },
        codec: word32(),
        lane: num(0),
    }
}

/// One side of a copy: the buffer, and where the value starts in it.
pub type CopyEnd = (nat, BlockPart);

/// The launch of a copy of `n` bytes: from, to, how many.
pub open spec fn copy_launch(
    by: (nat, nat, Option<DeviceId>),
    src: CopyEnd,
    dst: CopyEnd,
    n: int,
) -> Launch {
    launch(
        by.0,
        by.1,
        by.2,
        seq![
            ptr_to(src.0, src.1),
            ptr_to(dst.0, dst.1),
            ArgSlot::Scalar { value: plain(num(n)), width: 8 },
        ],
    )
}

/// The copy of `n` bytes from `src` to `dst` by launch `(kernel, row, peer)`: the value of `from`,
/// stored as `to`.
pub open spec fn copy_contract(
    by: (nat, nat, Option<DeviceId>),
    src: CopyEnd,
    dst: CopyEnd,
    n: int,
    from: MemAssert,
    to: MemAssert,
) -> KernelContract {
    let v = from->Stores_view;
    KernelContract {
        events: seq![
            event_of_call(
                copy_launch(by, src, dst, n),
                seq![flat(src.0, src.1, n, false)],
                seq![flat(dst.0, dst.1, n, true)],
            ),
        ],
        items: plain(v.bounds[0]),
        inputs: seq![port(v, plain(v.bounds[1]))],
        body: seq![],
        outputs: seq![
            Output {
                view: to->Stores_view,
                source: Operand::Input(0),
                live: seq![],
                pin: no_pin(),
            },
        ],
    }
}

/// The names of a copy of the value that `t` names, whose items the key `(g, x)` names.
pub open spec fn copy_binding(t: MemAssert, g: int, x: Linear) -> Binding {
    Binding {
        body_nodes: seq![],
        item_group: plain(num(g)),
        item_index: plain(x),
        inputs: seq![t->Stores_target],
        outputs: seq![t->Stores_target],
    }
}

/// The launch of a round.
pub open spec fn round_launch() -> Launch {
    launch(
        2,
        1,
        None,
        seq![
            ptr_to(0, BlockPart::Whole),
            ptr_to(1, BlockPart::RequestPart),
            ptr_to(2, BlockPart::RequestPart),
            ArgSlot::Scalar { value: plain(par(p_words())), width: 4 },
            ArgSlot::Scalar { value: plain(par(p_before())), width: 4 },
        ],
    )
}

/// What a round reads: the prompt, the block of the round before, the weight.
pub open spec fn round_reads() -> Seq<View> {
    seq![
        prompt_fact(1, BlockPart::RequestPart)->Stores_view,
        before_fact()->Stores_view,
        weight_fact(0, par(p_rows()))->Stores_view,
    ]
}

/// What it writes: its block.
pub open spec fn round_writes() -> View {
    as_written(block_fact(2, BlockPart::RequestPart)->Stores_view)
}

/// One event of one launch, with no order inside its unit and no fact about integers.
pub open spec fn event_of_call(l: Launch, reads: Seq<View>, writes: Seq<View>) -> AtomicEvent {
    AtomicEvent {
        launches: seq![l],
        preds: seq![],
        reads,
        writes,
        int_pre: seq![],
        int_post: seq![],
    }
}

/// `c + k * p` is at least 0, for parameter `p`.
pub open spec fn param_bound(c: int, k: int, p: nat) -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: seq![],
        guards: seq![],
        conclusion: plain(lin(c, seq![(k, Var::Param(ParamId(p)))])),
    }
}

/// What the round's kernel relies on: each parameter lies in the range that the round's plan gives
/// it.
#[verifier::opaque]
pub open spec fn round_bounds() -> Seq<MemAssert> {
    seq![
        param_bound(1, -1, p_rows()),
        param_bound(-1, 1, p_rows()),
        param_bound(1, -1, p_words()),
        param_bound(-1, 1, p_words()),
        param_bound(1, -1, p_before()),
        param_bound(0, 1, p_before()),
        param_bound(0, -1, p_buffer_part()),
        param_bound(0, 1, p_buffer_part()),
    ]
}

/// The one event of a round.
pub open spec fn round_event() -> AtomicEvent {
    AtomicEvent {
        int_pre: round_bounds(),
        ..event_of_call(round_launch(), round_reads(), seq![round_writes()])
    }
}

/// The ops of a round: the ids, the logits, the block.
pub open spec fn round_body() -> Seq<BodyNode> {
    seq![
        BodyNode {
            op: OpId(1),
            args: seq![Operand::Input(0), Operand::Input(1)],
            len: plain(num(3)),
        },
        BodyNode {
            op: OpId(3),
            args: seq![Operand::Body(0), Operand::Input(2)],
            len: plain(num(6)),
        },
        BodyNode {
            op: OpId(4),
            args: seq![Operand::Body(1), Operand::Body(0)],
            len: plain(num(2)),
        },
    ]
}

/// The kernel of a round: the ids, the logits and the block in one launch.
pub open spec fn round_contract() -> KernelContract {
    KernelContract {
        events: seq![round_event()],
        items: plain(par(p_rows())),
        inputs: seq![
            port(prompt_fact(1, BlockPart::RequestPart)->Stores_view, plain(par(p_words()))),
            port(before_fact()->Stores_view, plain(par(p_before()))),
            port(weight_fact(0, par(p_rows()))->Stores_view, plain(num(1))),
        ],
        body: round_body(),
        outputs: seq![
            Output { view: round_writes(), source: Operand::Body(2), live: seq![], pin: no_pin() },
        ],
    }
}

/// Its names.
pub open spec fn round_binding() -> Binding {
    Binding {
        body_nodes: seq![node(1), node(3), node(4)],
        item_group: plain(num(-2)),
        item_index: plain(round_index()),
        inputs: seq![
            prompt_fact(1, BlockPart::RequestPart)->Stores_target,
            before_fact()->Stores_target,
            weight_fact(0, par(p_rows()))->Stores_target,
        ],
        outputs: seq![block_fact(2, BlockPart::RequestPart)->Stores_target],
    }
}

/// The host's read of the block that the copy brought: it computes and stores nothing.
pub open spec fn read_contract() -> KernelContract {
    KernelContract {
        events: seq![
            event_of_call(
                launch(3, 2, None, seq![]),
                seq![flat(3, BlockPart::Moved, 8, false)],
                seq![],
            ),
        ],
        items: plain(num(1)),
        inputs: seq![],
        body: seq![],
        outputs: seq![],
    }
}

/// Its names: it has none to give.
pub open spec fn read_binding() -> Binding {
    Binding {
        body_nodes: seq![],
        item_group: plain(num(0)),
        item_index: plain(num(0)),
        inputs: seq![],
        outputs: seq![],
    }
}

/// A copy: who makes it (kernel, row, peer), from where, to where, and how many bytes.
pub ghost struct CopyOf {
    /// The kernel, its row, and the other row that it touches.
    pub by: (nat, nat, Option<DeviceId>),
    /// The source.
    pub src: CopyEnd,
    /// The target.
    pub dst: CopyEnd,
    /// The bytes.
    pub n: int,
    /// The value where it is.
    pub from: MemAssert,
    /// The value where it goes.
    pub to: MemAssert,
}

/// The copy that contract `c` is: every one but the round's (2) and the host's read (4). Kernel 0
/// is the host's copy, 1 the GPU's.
pub open spec fn copy_at(c: nat) -> CopyOf {
    let host = (0nat, 0nat, None::<DeviceId>);
    let gpu = |peer: nat| (1nat, 1nat, Some(DeviceId(peer)));
    let (slot, inbox) = ((4nat, BlockPart::Whole), (3nat, BlockPart::Whole));
    if c == 0 {
        CopyOf {
            by: host,
            src: inbox,
            dst: slot,
            n: 4,
            from: prompt_fact(3, BlockPart::Whole),
            to: prompt_fact(4, BlockPart::Whole),
        }
    } else if c == 1 {
        CopyOf {
            by: gpu(0),
            src: slot,
            dst: (1, BlockPart::RequestPart),
            n: 4,
            from: prompt_fact(4, BlockPart::Whole),
            to: prompt_fact(1, BlockPart::RequestPart),
        }
    } else if c == 3 {
        CopyOf {
            by: gpu(2),
            src: (2, BlockPart::RequestPart),
            dst: (3, BlockPart::Moved),
            n: 8,
            from: block_fact(2, BlockPart::RequestPart),
            to: block_fact(3, BlockPart::Moved),
        }
    } else if c == 5 {
        CopyOf {
            by: host,
            src: inbox,
            dst: slot,
            n: 24,
            from: weight_fact(3, num(1)),
            to: weight_fact(4, num(1)),
        }
    } else {
        CopyOf {
            by: gpu(0),
            src: slot,
            dst: (0, BlockPart::Whole),
            n: 24,
            from: weight_fact(4, num(1)),
            to: weight_fact(0, num(1)),
        }
    }
}

/// Its contract.
pub open spec fn contract_of_copy(x: CopyOf) -> KernelContract {
    copy_contract(x.by, x.src, x.dst, x.n, x.from, x.to)
}

/// The contract of number `c`: the units of plan 0, then of plan 1, then of plan 2.
pub open spec fn contract_at(c: nat) -> KernelContract {
    if c == 2 {
        round_contract()
    } else if c == 4 {
        read_contract()
    } else {
        contract_of_copy(copy_at(c))
    }
}

// ---------------------------------------------------------------- Plans
/// Buffer `b` of plan `q`: its row and its bytes.
pub open spec fn buffer_at(q: nat, b: nat) -> (nat, int) {
    if b == 0 {
        (1, 24)
    } else if b < 3 {
        (1, 256)
    } else if q == 1 {
        (2, 8)
    } else if q == 0 {
        (0, 4)
    } else {
        (0, 24)
    }
}

/// How many buffers plan `q` has: each is an allocation of its own.
pub open spec fn buffers_of(q: nat) -> nat {
    if q == 1 {
        4
    } else {
        5
    }
}

/// The values that parameter `p` of plan `q` may have.
pub open spec fn range_at(q: nat, p: nat) -> ParamRange {
    if p == p_before() {
        ParamRange {
            lo: 0,
            hi: if q == 1 {
                1
            } else {
                0
            },
        }
    } else if p == p_buffer_part() {
        ParamRange { lo: 0, hi: 0 }
    } else {
        ParamRange { lo: 1, hi: 1 }
    }
}

/// How many parameters plan `q` has.
pub open spec fn params_of(q: nat) -> nat {
    if q == 2 {
        1
    } else {
        4
    }
}

/// The frame of plan `q`.
pub open spec fn frame_at(q: nat) -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| p.0 < params_of(q), |p: ParamId| range_at(q, p.0)),
        allocs: IMap::new(
            |a: AllocId| a.0 < buffers_of(q),
            |a: AllocId|
                AllocFrame {
                    device: DeviceId(buffer_at(q, a.0).0),
                    tiles: seq![num(buffer_at(q, a.0).1)],
                },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < buffers_of(q),
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// Plan 0: a request's prompt comes in.
pub open spec fn input_plan() -> ExecutionPlan {
    let key = |t: MemAssert| copy_binding(t, 0, round_index());
    ExecutionPlan {
        units: seq![
            Unit {
                contract: ContractId(0),
                binding: key(prompt_fact(3, BlockPart::Whole)),
                stream: 0,
            },
            Unit {
                contract: ContractId(1),
                binding: key(prompt_fact(4, BlockPart::Whole)),
                stream: 0,
            },
        ],
        streams: 1,
        sync: ISet::new(|e: (nat, nat)| e == (0nat, 1nat)),
        entry: seq![prompt_fact(3, BlockPart::Whole)],
        exit: seq![prompt_fact(1, BlockPart::RequestPart)],
        frame: frame_at(0),
    }
}

/// Plan 1: a round, and its block to the host.
pub open spec fn round_plan() -> ExecutionPlan {
    ExecutionPlan {
        units: seq![
            Unit { contract: ContractId(2), binding: round_binding(), stream: 0 },
            Unit {
                contract: ContractId(3),
                binding: copy_binding(block_fact(2, BlockPart::RequestPart), -2, round_index()),
                stream: 0,
            },
            Unit { contract: ContractId(4), binding: read_binding(), stream: 1 },
        ],
        streams: 2,
        sync: ISet::new(|e: (nat, nat)| e.0 < e.1 && e.1 < 3),
        entry: seq![
            prompt_fact(1, BlockPart::RequestPart),
            before_fact(),
            weight_fact(0, par(p_rows())),
        ],
        exit: seq![
            prompt_fact(1, BlockPart::RequestPart),
            weight_fact(0, par(p_rows())),
            block_fact(2, BlockPart::RequestPart),
            block_fact(3, BlockPart::Moved),
        ],
        frame: frame_at(1),
    }
}

/// Plan 2: the weight comes in.
pub open spec fn load_plan() -> ExecutionPlan {
    let key = |t: MemAssert| copy_binding(t, -1, num(0));
    ExecutionPlan {
        units: seq![
            Unit { contract: ContractId(5), binding: key(weight_fact(3, num(1))), stream: 1 },
            Unit { contract: ContractId(6), binding: key(weight_fact(4, num(1))), stream: 0 },
        ],
        streams: 2,
        sync: ISet::new(|e: (nat, nat)| e == (0nat, 1nat)),
        entry: seq![weight_fact(3, num(1))],
        exit: seq![weight_fact(0, num(1))],
        frame: frame_at(2),
    }
}

/// The deployment. Opaque: read through `lemma_block_deployment`.
#[verifier::opaque]
pub open spec fn block_d() -> Deployment {
    Deployment {
        reference_graph: block_reference_graph(),
        cert: block_cert(),
        contracts: IMap::new(|c: ContractId| c.0 < 7, |c: ContractId| contract_at(c.0)),
        plans: seq![input_plan(), round_plan(), load_plan()],
        devices: seq![
            DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
            DeviceInfo {
                node: 0,
                kind: DeviceKind::Device { backend: seq!['c', 'p', 'u'] },
                ordinal: 0,
            },
            DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 1 },
        ],
    }
}

pub proof fn lemma_block_deployment()
    ensures
        block_d().reference_graph == block_reference_graph() && block_d().cert == block_cert(),
        block_d().plans == seq![input_plan(), round_plan(), load_plan()],
        forall|c: ContractId| #[trigger] block_d().contracts.contains_key(c) <==> c.0 < 7,
        forall|c: ContractId| c.0 < 7 ==> #[trigger] block_d().contracts[c] == contract_at(c.0),
        block_d().devices.len() == 3,
        block_d().devices[0].kind is Host && !(block_d().devices[1].kind is Host)
            && block_d().devices[2].kind is Host,
{
    reveal(block_d);
}

/// The contracts of the units, plan by plan.
pub proof fn lemma_units()
    ensures
        input_plan().units.len() == 2 && forall|u: int|
            0 <= u < 2 ==> (#[trigger] input_plan().units[u]).contract == ContractId(u as nat),
        round_plan().units.len() == 3 && forall|u: int|
            0 <= u < 3 ==> (#[trigger] round_plan().units[u]).contract == ContractId(
                (2 + u) as nat,
            ),
        load_plan().units.len() == 2 && forall|u: int|
            0 <= u < 2 ==> (#[trigger] load_plan().units[u]).contract == ContractId((5 + u) as nat),
        forall|u: nat, v: nat| #[trigger] input_plan().sync.contains((u, v)) ==> u < v < 2,
        forall|u: nat, v: nat| #[trigger] round_plan().sync.contains((u, v)) ==> u < v < 3,
        forall|u: nat, v: nat| #[trigger] load_plan().sync.contains((u, v)) ==> u < v < 2,
{
}

} // verus!

//! **What the deployment is to the core**: `one_d()`, written out. `data::deployment` returns plan
//! data, and proves that the data denotes this value (`data`), so the deployment that the real
//! checks accept and the one that the proofs speak of cannot differ.
//!
//! Two plans, eight contracts:
//!
//! | Plan | Unit | Contract | Event |
//! |---|---|---|---|
//! | 0 | 0 | 0 | the host fills the slot (1) with the table from its source (2) |
//! | 0 | 1 | 1 | the GPU copies the slot to the table (0) |
//! | 1 | 0 | 2 | the host fills the slot (1) with a row's client values from the inbox (2) |
//! | 1 | 1 | 3 | the GPU copies the slot to its block (3) |
//! | 1 | 2 | 4 | the lookup: the token's row of the table, to the logits (6) |
//! | 1 | 3 | 5 | the sampler over the logits, to the token (4) |
//! | 1 | 4 | 6 | the GPU copies the sampled token to the outbox (5) |
//! | 1 | 5 | 7 | the reading host reads the outbox |
use super::data::ValuePlace;
#[cfg(verus_keep_ghost)]
use super::data::{I64, U32};
#[cfg(verus_keep_ghost)]
use super::size::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
pub use super::views::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Terms
/// The number `c`.
pub open spec fn num(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// `c + k * v`.
pub open spec fn term(c: int, k: int, v: Var) -> Linear {
    Linear { constant: c, terms: seq![(k, v)], stride_terms: Seq::empty() }
}

/// `c + k0 * v0 + k1 * v1`.
pub open spec fn terms(c: int, k0: int, v0: Var, k1: int, v1: Var) -> Linear {
    Linear { constant: c, terms: seq![(k0, v0), (k1, v1)], stride_terms: Seq::empty() }
}

/// `l`, with no word of memory.
pub open spec fn plain(l: Linear) -> Affine {
    Affine { linear: l, words: Seq::empty() }
}

/// Coordinate `k`.
pub open spec fn dim(k: nat) -> Var {
    Var::Dim(DimId(k))
}

/// The token plan's row count.
pub open spec fn row_count() -> Linear {
    term(0, 1, Var::Param(ParamId(0)))
}

/// Node `n`.
pub open spec fn node_id(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

// ---------------------------------------------------------------- Views
/// The cells of a block of numbers of `width` bytes in `buffer`.
pub open spec fn block_cell(buffer: nat, width: nat) -> Cell {
    Cell {
        buffer: BufferId(buffer),
        offset: plain(term(0, width as int, dim(0))),
        dtype: DType { width },
    }
}

/// The token's place in `buffer`.
pub open spec fn token_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: TOKEN_AT, stride: 4, count: 1, width: 4, codec: U32 }
}

/// The position's.
pub open spec fn position_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: 0, stride: 8, count: 1, width: 8, codec: I64 }
}

/// The settings'.
pub open spec fn settings_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: SETTINGS_AT, stride: 28, count: 7, width: 4, codec: U32 }
}

/// The table's: every row reads the same.
pub open spec fn table_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: 0, stride: 0, count: 4, width: 4, codec: U32 }
}

/// The sampled token's.
pub open spec fn picked_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: 0, stride: 8, count: 1, width: 8, codec: I64 }
}

/// The logits' place in `buffer`: two words a row.
pub open spec fn logits_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: 0, stride: 8, count: 2, width: 4, codec: U32 }
}

/// The cell of the value at `p`: coordinate 0 is the item, 2 the number.
pub open spec fn value_cell(p: ValuePlace) -> Cell {
    let at = if p.stride == 0 {
        term(p.first as int, p.width as int, dim(2))
    } else {
        terms(p.first as int, p.stride as int, dim(0), p.width as int, dim(2))
    };
    Cell {
        buffer: BufferId(p.buffer as nat),
        offset: plain(at),
        dtype: DType { width: p.width as nat },
    }
}

// ---------------------------------------------------------------- Names
/// Node `n` at the step of token row `coordinate 0`.
pub open spec fn row_name(n: nat) -> TargetName {
    TargetName {
        node: node_id(n),
        group: plain(num(-2)),
        index: plain(term(0, 1, dim(0))),
        element: plain(term(0, 1, dim(2))),
        pin: no_pin(),
    }
}

/// Node `n` at the load step.
pub open spec fn load_name(n: nat) -> TargetName {
    TargetName {
        node: node_id(n),
        group: plain(num(-1)),
        index: plain(num(0)),
        element: plain(term(0, 1, dim(2))),
        pin: no_pin(),
    }
}

// ---------------------------------------------------------------- Contracts
/// The digest of every launch whose code has the digest `b`, 32 times.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn code(b: u8) -> Seq<u8> {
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

/// The digest of the lookup's launch.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn look_code() -> Seq<u8> {
    seq![
        0xd6u8,
        0xe9u8,
        0x7du8,
        0x53u8,
        0x14u8,
        0x10u8,
        0x4eu8,
        0x1cu8,
        0x20u8,
        0x21u8,
        0x06u8,
        0xe7u8,
        0x6bu8,
        0x33u8,
        0x5fu8,
        0x02u8,
        0x7bu8,
        0x2du8,
        0x27u8,
        0x9du8,
        0x74u8,
        0x0du8,
        0xd1u8,
        0x82u8,
        0xdcu8,
        0x02u8,
        0x66u8,
        0x26u8,
        0x06u8,
        0x5au8,
        0x6du8,
        0xc6u8,
    ]
}

/// The digest of the sampler's launch, made the same way of 32 bytes `d1`.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn pick_code() -> Seq<u8> {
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

/// The first byte of `buffer`.
pub open spec fn start_of(buffer: nat) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(buffer), offset: plain(num(0)) }
}

/// What a copy's call receives: source, destination, bytes.
pub open spec fn copy_slots(from: nat, to: nat, bytes: int) -> Seq<ArgSlot> {
    seq![start_of(from), start_of(to), ArgSlot::Scalar { value: plain(num(bytes)), width: 8 }]
}

/// The event of launch `l` that reads the block `read` and writes the block `write`.
pub open spec fn copy_of_block(l: Launch, read: View, write: View) -> AtomicEvent {
    AtomicEvent {
        launches: seq![l],
        preds: Seq::empty(),
        reads: seq![read],
        writes: seq![write],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// What the lookup's call gets: the table, the block and the logits, each by its first byte. No
/// number: the row count is a number of the record, and a launch that reads one is not kept in a
/// captured graph.
pub open spec fn look_slots() -> Seq<ArgSlot> {
    seq![start_of(0), start_of(3), start_of(6)]
}

/// What the sampler's call gets: the logits, the block and the token.
pub open spec fn pick_slots() -> Seq<ArgSlot> {
    seq![start_of(6), start_of(3), start_of(4)]
}

/// The lookup's event: table and block to the logits.
pub open spec fn look_event() -> AtomicEvent {
    kernel_event(
        2,
        look_code(),
        look_slots(),
        seq![block_view(0, 4, 4, 0, false), block_view(3, BLOCK_WORDS as int, 4, 0, false)],
        block_view(6, 2 * ROWS, 4, 0, true),
    )
}

/// The sampler's event: logits and block to the token.
pub open spec fn pick_event() -> AtomicEvent {
    kernel_event(
        4,
        pick_code(),
        pick_slots(),
        seq![block_view(6, 2 * ROWS, 4, 0, false), block_view(3, BLOCK_WORDS as int, 4, 0, false)],
        block_view(4, ROWS as int, 8, 1, true),
    )
}

/// The first kernel: the token's row of the table. Its ports: token, table.
pub open spec fn look_contract() -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![look_event()],
        items: plain(n),
        inputs: seq![port_at(token_place(3), n), port_at(table_place(0), n)],
        body: seq![
            BodyNode {
                op: OpId(4),
                args: seq![Operand::Input(0), Operand::Input(1)],
                len: plain(num(2)),
            },
        ],
        outputs: seq![
            Output {
                view: value_view(logits_place(6), n, true),
                source: Operand::Body(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
    }
}

/// The contracts, by number.
pub open spec fn one_contracts() -> Seq<KernelContract> {
    seq![
        table_contract(fill(4), 2, 1),
        table_contract(upload(0, 4), 1, 0),
        client_contract(fill(BLOCK_WORDS as int), 2, 1),
        client_contract(upload(3, BLOCK_WORDS as int), 1, 3),
        look_contract(),
        pick_contract(),
        back_contract(),
        read_contract(),
    ]
}

/// The contracts, one by one.
pub proof fn lemma_contract_list()
    ensures
        one_contracts().len() == 8,
        one_contracts()[0] == table_contract(fill(4), 2, 1) && one_contracts()[1] == table_contract(
            upload(0, 4),
            1,
            0,
        ),
        one_contracts()[2] == client_contract(fill(BLOCK_WORDS as int), 2, 1) && one_contracts()[3]
            == client_contract(upload(3, BLOCK_WORDS as int), 1, 3),
        one_contracts()[4] == look_contract() && one_contracts()[5] == pick_contract(),
        one_contracts()[6] == back_contract() && one_contracts()[7] == read_contract(),
{
    // Hidden: 307,556 with it, 340,865 without (dearest of four seeds).
    hide(fill);
    hide(upload);
    hide(table_contract);
    hide(client_contract);
    hide(look_contract);
    hide(pick_contract);
    hide(back_contract);
    hide(read_contract);
}

// ---------------------------------------------------------------- Plans
/// The one item of a copy of the table is the load step.
pub open spec fn table_names() -> Binding {
    Binding {
        body_nodes: Seq::empty(),
        item_group: plain(num(-1)),
        item_index: plain(num(0)),
        inputs: seq![load_name(3)],
        outputs: seq![load_name(3)],
    }
}

/// Item `t` is the step of token row `t`.
pub open spec fn row_names(
    body_nodes: Seq<GraphNodeId>,
    inputs: Seq<TargetName>,
    outputs: Seq<TargetName>,
) -> Binding {
    Binding {
        body_nodes,
        item_group: plain(num(-2)),
        item_index: plain(term(0, 1, dim(0))),
        inputs,
        outputs,
    }
}

/// Position, token, settings.
pub open spec fn client_names() -> Binding {
    row_names(
        Seq::empty(),
        seq![row_name(1), row_name(0), row_name(2)],
        seq![row_name(1), row_name(0), row_name(2)],
    )
}

/// The lookup's names.
pub open spec fn look_names() -> Binding {
    row_names(seq![node_id(4)], seq![row_name(0), load_name(3)], seq![row_name(4)])
}

/// The sampler's names.
pub open spec fn pick_names() -> Binding {
    row_names(seq![node_id(5)], seq![row_name(4), row_name(2), row_name(1)], seq![row_name(5)])
}

/// The copy of the sampled token.
pub open spec fn back_names() -> Binding {
    row_names(Seq::empty(), seq![row_name(5)], seq![row_name(5)])
}

/// The read has no port and no output.
pub open spec fn read_names() -> Binding {
    Binding {
        body_nodes: Seq::empty(),
        item_group: plain(num(0)),
        item_index: plain(num(0)),
        inputs: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// The unit of contract `contract` on `stream`.
pub open spec fn unit_of_contract(contract: nat, binding: Binding, stream: nat) -> Unit {
    Unit { contract: ContractId(contract), binding, stream }
}

/// One allocation of `bytes` bytes on `device`.
pub open spec fn alloc_of(device: nat, bytes: int) -> AllocFrame {
    AllocFrame { device: DeviceId(device), tiles: seq![num(bytes)] }
}

/// Every unit of a plan of `n` units runs after all the ones before it.
pub open spec fn one_by_one(n: nat) -> ISet<(nat, nat)> {
    ISet::new(|e: (nat, nat)| e.0 < e.1 < n)
}

/// The load plan.
pub open spec fn load_execution_plan() -> ExecutionPlan {
    ExecutionPlan {
        units: seq![unit_of_contract(0, table_names(), 1), unit_of_contract(1, table_names(), 0)],
        streams: 2,
        sync: one_by_one(2),
        entry: seq![states(table_place(2), num(1), load_name(3))],
        exit: seq![states(table_place(0), num(1), load_name(3))],
        frame: frame_of(Seq::empty(), seq![alloc_of(1, 16), alloc_of(0, 16), alloc_of(0, 16)]),
    }
}

/// What holds before a token record: the table is there, and the inbox has the rows' client values.
pub open spec fn token_facts() -> Seq<MemAssert> {
    let n = row_count();
    seq![
        states(table_place(0), num(1), load_name(3)),
        states(position_place(2), n, row_name(1)),
        states(token_place(2), n, row_name(0)),
        states(settings_place(2), n, row_name(2)),
    ]
}

/// The token plan.
pub open spec fn token_execution_plan() -> ExecutionPlan {
    let n = row_count();
    ExecutionPlan {
        units: token_steps(),
        streams: 3,
        sync: one_by_one(6),
        entry: token_facts(),
        exit: seq![
            states(table_place(0), num(1), load_name(3)),
            states(picked_place(5), n, row_name(5)),
        ],
        frame: frame_of(
            seq![ParamRange { lo: 1, hi: ROWS as int }],
            seq![
                alloc_of(1, 16),
                alloc_of(0, 4 * BLOCK_WORDS),
                alloc_of(0, 4 * BLOCK_WORDS),
                alloc_of(1, 4 * BLOCK_WORDS),
                alloc_of(1, 8 * ROWS),
                alloc_of(2, 8 * ROWS),
                alloc_of(1, 8 * ROWS),
            ],
        ),
    }
}

// ---------------------------------------------------------------- The graph
/// A read of node `n` over edge `edge`, `lo` steps back.
pub open spec fn reads_node(n: nat, edge: nat, lo: nat) -> Input {
    Input {
        source: node_id(n),
        window: DepWindow { edge: EdgeId(edge), lo, hi: Some((lo + 1) as nat), pick: Pick::Each },
    }
}

/// The nodes: token, position, settings, table, the token's row of the table, the sampled token.
pub open spec fn one_nodes() -> Seq<GraphNode> {
    seq![
        GraphNode { op: OpId(0), inputs: Seq::empty() },
        GraphNode { op: OpId(1), inputs: Seq::empty() },
        GraphNode { op: OpId(2), inputs: Seq::empty() },
        GraphNode { op: OpId(3), inputs: Seq::empty() },
        GraphNode { op: OpId(4), inputs: seq![reads_node(0, 0, 0), reads_node(3, 1, 1)] },
        GraphNode {
            op: OpId(5),
            inputs: seq![reads_node(4, 0, 0), reads_node(2, 0, 0), reads_node(1, 0, 0)],
        },
    ]
}

/// The kinds of the ops.
pub open spec fn one_kinds() -> Seq<OpKind> {
    seq![
        OpKind::ClientInput,
        OpKind::ClientInput,
        OpKind::ClientInput,
        OpKind::Weight,
        OpKind::Continuous,
        OpKind::Discrete,
    ]
}

/// The nodes of stage `s`: 0 gives a token, 1 only takes one in, 2 loads.
pub open spec fn one_stage(s: nat) -> ISet<GraphNodeId> {
    ISet::new(
        |n: GraphNodeId|
            n.sub == 0 && if s == 0 {
                n.base < 6 && n.base != 3
            } else if s == 1 {
                n.base < 2
            } else {
                n.base == 3
            },
    )
}

/// How many numbers node `n` has.
pub open spec fn one_len(n: nat) -> nat {
    if n == 2 {
        7
    } else if n == 3 {
        4
    } else if n == 4 {
        2
    } else if n < 6 {
        1
    } else {
        0
    }
}

/// The graph. No law is used, and no history is padded.
pub open spec fn one_graph() -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < 6,
            |n: GraphNodeId| one_nodes()[n.base as int],
        ),
        kinds: IMap::new(|o: OpId| o.0 < 6, |o: OpId| one_kinds()[o.0 as int]),
        laws: LawEnv {
            apply: |l: LawId, g: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| None,
            partition: |op: OpId, axis: PartitionAxis, extent: nat, ps: Seq<ISet<nat>>| None,
        },
        stages: IMap::new(|s: StageId| s.0 < 3, |s: StageId| one_stage(s.0)),
        outputs: IMap::new(|s: StageId| s.0 == 0, |s: StageId| seq![node_id(5)]),
        lens: |v: ValueId| one_len(v.node.base),
        padding: PaddingSpec { pad: None, padded: IMap::empty() },
    }
}

/// The rows of the device table: the host that submits, the GPU, the host that reads.
pub open spec fn one_devices() -> Seq<DeviceInfo> {
    seq![
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
        DeviceInfo { node: 0, kind: DeviceKind::Device { backend: "cpu"@ }, ordinal: 0 },
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 1 },
    ]
}

/// Every rewrite is the identity.
pub open spec fn one_cert() -> RewriteCert {
    RewriteCert {
        rewrites: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < 6,
            |n: GraphNodeId| Rewrite::Identity,
        ),
    }
}

/// The plan that loads the weight.
pub open spec fn load_no() -> nat {
    0
}

} // verus!

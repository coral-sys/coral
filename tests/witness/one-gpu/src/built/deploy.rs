//! **What the deployment is to the core**: `one_d()`, written out, as the servers' own builder
//! makes it (`tests/plans`, `tiny::embed::built`, for two tokens). `data::deployment` returns plan
//! data that denotes it, and `tests/built_data.rs` holds that data against the builder's.
//!
//! Two plans, eight contracts:
//!
//! | Plan | Unit | Contract | Event |
//! |---|---|---|---|
//! | 0 | 0 | 4 | the host fills the slot (2) with a row's client values from the inbox (3), and says that both have the same words |
//! | 0 | 1 | 5 | the GPU copies the slot to its block (1), and says the same |
//! | 0 | 2 | 0 | the lookup: the token's row of the table (0), to the logits (4) |
//! | 0 | 3 | 1 | the sampler over the logits, to the token (5) |
//! | 0 | 4 | 2 | the GPU copies the sampled token to the outbox (6) |
//! | 0 | 5 | 3 | the reading host reads the outbox |
//! | 1 | 0 | 6 | the host fills the slot (2) with the table from its source (1), byte by byte |
//! | 1 | 1 | 7 | the GPU copies the slot to the table (0) |
//!
//! **What the token example's has not**: a kernel gets a pointer to each value, some of them into
//! the block, and the numbers of its op after them; it reads the cells of its values and not the
//! whole block; and the logits and the token lie in one allocation, the token after a gap.
use super::data::ValuePlace;
#[cfg(verus_keep_ghost)]
use super::plan_numbers::*;
#[cfg(verus_keep_ghost)]
use super::size::*;
#[cfg(verus_keep_ghost)]
pub(crate) use crate::deploy::{
    alloc_of, back_names, block_cell, code, copy_of_block, copy_slots, dim, load_name, look_names,
    node_id, num, one_by_one, one_cert, one_devices, one_graph, one_kinds, one_len, one_nodes,
    one_stage, pick_names, plain, read_names, reads_node, row_name, row_names, start_of,
    table_names, term, terms, unit_of_contract, value_cell,
};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::fed::feed::{copied_words, stating};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::views::{bare_launch, block_view, copy_of, port_at, states, value_view};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Formats
/// The number formats, by their rows: `f32`.
pub const F32: u64 = 0;

/// `i32`, the client's token.
pub const I32: u64 = 1;

/// `i64`, a position and the sampled token.
pub const I64: u64 = 2;

/// `u32`, the settings.
pub const U32: u64 = 3;

// ---------------------------------------------------------------- Places
/// The token plan's row count.
pub open spec fn row_count() -> Linear {
    term(0, 1, Var::Param(rows_param()))
}

/// The token's place in `buffer`.
pub open spec fn token_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: TOKEN_AT, stride: 4, count: 1, width: 4, codec: I32 }
}

/// The settings'.
pub open spec fn settings_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: SETTINGS_AT, stride: 28, count: 7, width: 4, codec: U32 }
}

/// The position's.
pub open spec fn position_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: POSITION_AT, stride: 8, count: 1, width: 8, codec: I64 }
}

/// The table's: every row reads the same.
pub open spec fn table_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: 0, stride: 0, count: 4, width: 4, codec: F32 }
}

/// The logits': two numbers a row.
pub open spec fn logits_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: 0, stride: 8, count: 2, width: 4, codec: F32 }
}

/// The sampled token's.
pub open spec fn picked_place(buffer: u64) -> ValuePlace {
    ValuePlace { buffer, first: 0, stride: 8, count: 1, width: 8, codec: I64 }
}

// ---------------------------------------------------------------- Copies
/// The host's fill of the table's slot, and the GPU's copy of it: 16 bytes, one by one.
pub open spec fn table_fill() -> AtomicEvent {
    copy_of_block(
        bare_launch(1, 0, code(0xc1), None, copy_slots(TABLE_SOURCE as nat, SLOT as nat, 16)),
        block_view(TABLE_SOURCE as nat, 16, 1, 0, false),
        block_view(SLOT as nat, 16, 1, 0, true),
    )
}

/// The GPU's copy of the slot to the table.
pub open spec fn table_upload() -> AtomicEvent {
    copy_of_block(
        bare_launch(0, 1, code(0xc0), Some(DeviceId(0)), copy_slots(SLOT as nat, TABLE as nat, 16)),
        block_view(SLOT as nat, 16, 1, 0, false),
        block_view(TABLE as nat, 16, 1, 0, true),
    )
}

/// The host's fill of a record's slot from its inbox: 192 words, which are the inbox's.
pub open spec fn block_fill() -> AtomicEvent {
    stating(
        copy_of_block(
            bare_launch(
                3,
                0,
                code(0xc1),
                None,
                copy_slots(SOURCE as nat, SLOT as nat, 4 * BLOCK_WORDS),
            ),
            block_view(SOURCE as nat, BLOCK_WORDS as int, 4, 0, false),
            block_view(SLOT as nat, BLOCK_WORDS as int, 4, 0, true),
        ),
        copied_words(SLOT, SOURCE, BLOCK_WORDS as int),
    )
}

/// The GPU's copy of the slot to its block: 192 words, which are the slot's.
pub open spec fn block_upload() -> AtomicEvent {
    stating(
        copy_of_block(
            bare_launch(
                2,
                1,
                code(0xc0),
                Some(DeviceId(0)),
                copy_slots(SLOT as nat, BLOCK as nat, 4 * BLOCK_WORDS),
            ),
            block_view(SLOT as nat, BLOCK_WORDS as int, 4, 0, false),
            block_view(BLOCK as nat, BLOCK_WORDS as int, 4, 0, true),
        ),
        copied_words(BLOCK, SLOT, BLOCK_WORDS as int),
    )
}

/// A copy of the table: `written` says whether its views are written ones, which the fill's are.
pub open spec fn table_contract(
    event: AtomicEvent,
    from: u64,
    to: u64,
    written: bool,
) -> KernelContract {
    let one = num(1);
    KernelContract {
        events: seq![event],
        items: plain(one),
        inputs: seq![
            Port {
                view: value_view(table_place(from), one, written),
                ..port_at(table_place(from), one)
            },
        ],
        body: Seq::empty(),
        outputs: seq![
            Output {
                view: value_view(table_place(to), one, written),
                ..copy_of(table_place(to), one, 0)
            },
        ],
    }
}

/// A copy of a row's client values: token, settings, position.
pub open spec fn client_contract(event: AtomicEvent, from: u64, to: u64) -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![event],
        items: plain(n),
        inputs: seq![
            port_at(token_place(from), n),
            port_at(settings_place(from), n),
            port_at(position_place(from), n),
        ],
        body: Seq::empty(),
        outputs: seq![
            copy_of(token_place(to), n, 0),
            copy_of(settings_place(to), n, 1),
            copy_of(position_place(to), n, 2),
        ],
    }
}

// ---------------------------------------------------------------- Kernels
/// Byte `at` of `buffer`.
pub open spec fn start_in(buffer: nat, at: int) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(buffer), offset: plain(num(at)) }
}

/// The number `n`, in 8 bytes.
pub open spec fn number_slot(n: int) -> ArgSlot {
    ArgSlot::Scalar { value: plain(num(n)), width: 8 }
}

/// What the lookup's call gets: the token, the table, the logits; the table's rows and their
/// length; the bytes of a token.
pub open spec fn look_slots() -> Seq<ArgSlot> {
    seq![
        start_in(BLOCK as nat, TOKEN_AT as int),
        start_of(TABLE as nat),
        start_of(LOGITS as nat),
        number_slot(2),
        number_slot(2),
        number_slot(4),
    ]
}

/// What the sampler's call gets: the logits, the settings, the position, the token; how many tokens
/// there are.
pub open spec fn pick_slots() -> Seq<ArgSlot> {
    seq![
        start_of(LOGITS as nat),
        start_in(BLOCK as nat, SETTINGS_AT as int),
        start_in(BLOCK as nat, POSITION_AT as int),
        start_of(PICKED as nat),
        number_slot(2),
    ]
}

/// The code of the lookup's launch: the digest of `coral-cpu-kernels`' build of it.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn look_code() -> Seq<u8> {
    seq![
        0x62u8,
        0xd1u8,
        0xf3u8,
        0xe4u8,
        0x5du8,
        0xfeu8,
        0x8cu8,
        0x9fu8,
        0x78u8,
        0xe9u8,
        0x10u8,
        0x9du8,
        0xc9u8,
        0x0bu8,
        0xcdu8,
        0xe8u8,
        0xc2u8,
        0xe8u8,
        0xdau8,
        0x75u8,
        0xc1u8,
        0xa5u8,
        0x82u8,
        0x8du8,
        0x47u8,
        0xdau8,
        0x44u8,
        0x09u8,
        0x46u8,
        0x08u8,
        0xa0u8,
        0x4cu8,
    ]
}

/// The code of the sampler's launch.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn pick_code() -> Seq<u8> {
    seq![
        0xf2u8,
        0x57u8,
        0xc3u8,
        0xbcu8,
        0x7fu8,
        0xb3u8,
        0x3du8,
        0xe4u8,
        0xcau8,
        0x05u8,
        0x12u8,
        0x66u8,
        0xd5u8,
        0x67u8,
        0x27u8,
        0x75u8,
        0xc3u8,
        0x2fu8,
        0x96u8,
        0x8cu8,
        0x66u8,
        0x49u8,
        0x3cu8,
        0x30u8,
        0x64u8,
        0x08u8,
        0xe7u8,
        0x76u8,
        0xd3u8,
        0xfdu8,
        0x39u8,
        0x6au8,
    ]
}

/// A kernel's event: one launch on the GPU, of one thread, that reads and writes the cells of a
/// full record's values.
// verus-lint: allow(bytes): the digest that names a call\'s code
pub open spec fn kernel_event(
    kernel: nat,
    digest: Seq<u8>,
    slots: Seq<ArgSlot>,
    reads: Seq<View>,
    write: View,
) -> AtomicEvent {
    let one = plain(num(1));
    AtomicEvent {
        launches: seq![
            Launch {
                grid: seq![one, one, one],
                block: seq![one, one, one],
                ..bare_launch(kernel, 1, digest, None, slots)
            },
        ],
        preds: Seq::empty(),
        reads,
        writes: seq![write],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// The cells of the value at `p` in a full record.
pub open spec fn full(p: ValuePlace) -> View {
    value_view(p, num(ROWS as int), true)
}

/// The lookup's event: token and table to the logits.
pub open spec fn look_event() -> AtomicEvent {
    kernel_event(
        0,
        look_code(),
        look_slots(),
        seq![full(token_place(BLOCK)), full(table_place(TABLE))],
        full(logits_place(LOGITS)),
    )
}

/// The sampler's event: position, logits and settings to the token. An event's reads are a set, and
/// the builder's catalog lists the shortest first.
pub open spec fn pick_event() -> AtomicEvent {
    kernel_event(
        1,
        pick_code(),
        pick_slots(),
        seq![full(position_place(BLOCK)), full(logits_place(LOGITS)), full(settings_place(BLOCK))],
        full(picked_place(PICKED)),
    )
}

/// The first kernel: the token's row of the table. Its ports: token, table.
pub open spec fn look_contract() -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![look_event()],
        items: plain(n),
        inputs: seq![port_at(token_place(BLOCK), n), port_at(table_place(TABLE), n)],
        body: seq![
            BodyNode {
                op: OpId(4),
                args: seq![Operand::Input(0), Operand::Input(1)],
                len: plain(num(2)),
            },
        ],
        outputs: seq![
            Output {
                view: value_view(logits_place(LOGITS), n, true),
                source: Operand::Body(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
    }
}

/// The second: the sampler over that row. Its ports: logits, settings, position.
pub open spec fn pick_contract() -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![pick_event()],
        items: plain(n),
        inputs: seq![
            port_at(logits_place(LOGITS), n),
            port_at(settings_place(BLOCK), n),
            port_at(position_place(BLOCK), n),
        ],
        body: seq![
            BodyNode {
                op: OpId(5),
                args: seq![Operand::Input(0), Operand::Input(1), Operand::Input(2)],
                len: plain(num(1)),
            },
        ],
        outputs: seq![
            Output {
                view: value_view(picked_place(PICKED), n, true),
                source: Operand::Body(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
    }
}

/// The GPU's copy of the sampled token to the outbox: two words. Its views are the sampler's own,
/// moved, so they are written ones.
pub open spec fn back_contract() -> KernelContract {
    let n = row_count();
    KernelContract {
        events: seq![
            copy_of_block(
                bare_launch(
                    2,
                    1,
                    code(0xc0),
                    Some(DeviceId(2)),
                    copy_slots(PICKED as nat, OUTBOX as nat, 8),
                ),
                block_view(PICKED as nat, 2, 4, 0, false),
                block_view(OUTBOX as nat, 2, 4, 0, true),
            ),
        ],
        items: plain(n),
        inputs: seq![
            Port {
                view: value_view(picked_place(PICKED), n, true),
                ..port_at(picked_place(PICKED), n)
            },
        ],
        body: Seq::empty(),
        outputs: seq![
            Output {
                view: value_view(picked_place(OUTBOX), n, true),
                ..copy_of(picked_place(OUTBOX), n, 0)
            },
        ],
    }
}

/// The reading host's read of the outbox.
pub open spec fn read_contract() -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![bare_launch(4, 2, code(0xc2), None, Seq::empty())],
                preds: Seq::empty(),
                reads: seq![block_view(OUTBOX as nat, 2, 4, 0, false)],
                writes: Seq::empty(),
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: plain(num(1)),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// The contracts, by number.
pub open spec fn one_contracts() -> Seq<KernelContract> {
    seq![
        look_contract(),
        pick_contract(),
        back_contract(),
        read_contract(),
        client_contract(block_fill(), SOURCE, SLOT),
        client_contract(block_upload(), SLOT, BLOCK),
        table_contract(table_fill(), TABLE_SOURCE, SLOT, true),
        table_contract(table_upload(), SLOT, TABLE, false),
    ]
}

/// The contracts, one by one.
pub proof fn lemma_contract_list()
    ensures
        one_contracts().len() == 8,
        one_contracts()[0] == look_contract() && one_contracts()[1] == pick_contract(),
        one_contracts()[2] == back_contract() && one_contracts()[3] == read_contract(),
        one_contracts()[4] == client_contract(block_fill(), SOURCE, SLOT) && one_contracts()[5]
            == client_contract(block_upload(), SLOT, BLOCK),
        one_contracts()[6] == table_contract(table_fill(), TABLE_SOURCE, SLOT, true)
            && one_contracts()[7] == table_contract(table_upload(), SLOT, TABLE, false),
{
}

// ---------------------------------------------------------------- Plans
/// Token, settings, position.
pub open spec fn client_names() -> Binding {
    row_names(
        Seq::empty(),
        seq![row_name(0), row_name(2), row_name(1)],
        seq![row_name(0), row_name(2), row_name(1)],
    )
}

/// A plan's parameters: pages, rows, requests, outputs, slots. The model keeps nothing, so there
/// are no pages.
pub open spec fn sizes(rows: ParamRange, requests: ParamRange, outputs: ParamRange) -> Seq<
    ParamRange,
> {
    seq![ParamRange { lo: 0, hi: 0 }, rows, requests, outputs, ParamRange { lo: 1, hi: 1 }]
}

/// A frame with these parameters, allocations and buffers.
pub open spec fn frame_with(
    params: Seq<ParamRange>,
    allocs: Seq<AllocFrame>,
    buffers: Seq<BufferFrame>,
) -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| p.0 < params.len(), |p: ParamId| params[p.0 as int]),
        allocs: IMap::new(|a: AllocId| a.0 < allocs.len(), |a: AllocId| allocs[a.0 as int]),
        buffers: IMap::new(|b: BufferId| b.0 < buffers.len(), |b: BufferId| buffers[b.0 as int]),
    }
}

/// `count` tiles of allocation `alloc` from tile `first`.
pub open spec fn tiles_of(alloc: nat, first: nat, count: nat) -> BufferFrame {
    BufferFrame { alloc: AllocId(alloc), first, count }
}

/// A block of client values on `device`: a tile a value.
pub open spec fn block_alloc(device: nat) -> AllocFrame {
    AllocFrame { device: DeviceId(device), tiles: seq![num(256), num(256), num(256)] }
}

/// What a record alone needs on the GPU: the logits, a gap, and the token at byte 256.
pub open spec fn shared_alloc() -> AllocFrame {
    AllocFrame { device: DeviceId(1), tiles: seq![num(8), num(248), num(8)] }
}

/// The load plan's memory: table, source, slot.
pub open spec fn load_memory() -> ArgFrame {
    let none = ParamRange { lo: 0, hi: 0 };
    frame_with(
        sizes(none, none, none),
        seq![alloc_of(1, 16), alloc_of(0, 16), alloc_of(0, 16)],
        seq![tiles_of(0, 0, 1), tiles_of(1, 0, 1), tiles_of(2, 0, 1)],
    )
}

/// The token plan's: table, block, slot, inbox, logits, token, outbox.
pub open spec fn token_memory() -> ArgFrame {
    let one = ParamRange { lo: 1, hi: 1 };
    frame_with(
        sizes(one, one, one),
        seq![
            alloc_of(1, 16),
            block_alloc(1),
            block_alloc(0),
            block_alloc(0),
            alloc_of(2, 8),
            shared_alloc(),
        ],
        seq![
            tiles_of(0, 0, 1),
            tiles_of(1, 0, 3),
            tiles_of(2, 0, 3),
            tiles_of(3, 0, 3),
            tiles_of(5, 0, 1),
            tiles_of(5, 2, 1),
            tiles_of(4, 0, 1),
        ],
    )
}

/// The value at `p` for each of `items` items is `name`, said by the view that wrote it.
pub open spec fn wrote(p: ValuePlace, items: Linear, name: TargetName) -> MemAssert {
    MemAssert::Stores { view: value_view(p, items, true), target: name }
}

/// The load plan.
pub open spec fn load_execution_plan() -> ExecutionPlan {
    ExecutionPlan {
        units: seq![unit_of_contract(6, table_names(), 1), unit_of_contract(7, table_names(), 0)],
        streams: 2,
        sync: one_by_one(2),
        entry: seq![wrote(table_place(TABLE_SOURCE), num(1), load_name(3))],
        exit: seq![states(table_place(TABLE), num(1), load_name(3))],
        frame: load_memory(),
    }
}

/// What holds before a token record: the table is there, and the inbox has the row's client values.
pub open spec fn token_facts() -> Seq<MemAssert> {
    let n = row_count();
    seq![
        states(table_place(TABLE), num(1), load_name(3)),
        states(token_place(SOURCE), n, row_name(0)),
        states(settings_place(SOURCE), n, row_name(2)),
        states(position_place(SOURCE), n, row_name(1)),
    ]
}

/// The token plan's units.
pub open spec fn token_steps() -> Seq<Unit> {
    seq![
        unit_of_contract(4, client_names(), 1),
        unit_of_contract(5, client_names(), 0),
        unit_of_contract(0, look_names(), 0),
        unit_of_contract(1, pick_names(), 0),
        unit_of_contract(2, back_names(), 0),
        unit_of_contract(3, read_names(), 2),
    ]
}

/// The token plan.
pub open spec fn token_execution_plan() -> ExecutionPlan {
    ExecutionPlan {
        units: token_steps(),
        streams: 3,
        sync: one_by_one(6),
        entry: token_facts(),
        exit: seq![
            states(table_place(TABLE), num(1), load_name(3)),
            wrote(picked_place(OUTBOX), row_count(), row_name(5)),
        ],
        frame: token_memory(),
    }
}

/// **The deployment.** Its graph runs as it is.
pub open spec fn one_d() -> Deployment {
    Deployment {
        devices: one_devices(),
        reference_graph: one_graph(),
        cert: one_cert(),
        contracts: IMap::new(|c: ContractId| c.0 < 8, |c: ContractId| one_contracts()[c.0 as int]),
        plans: seq![token_execution_plan(), load_execution_plan()],
    }
}

/// The plan that loads the weight.
pub open spec fn load_no() -> nat {
    LOAD_PLAN as nat
}

/// It starts from stored values alone.
pub proof fn lemma_load_entry()
    ensures
        load_no() < one_d().plans.len(),
        forall|x: int|
            0 <= x < one_d().plans[load_no() as int].entry.len() ==> (
            #[trigger] one_d().plans[load_no() as int].entry[x]) is Stores,
{
    assert(one_d().plans[LOAD_PLAN as int] == load_execution_plan());
}

} // verus!

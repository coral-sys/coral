//! **The deployment as plan data**: what the servers' own builder makes of the smallest token model
//! over two tokens. Each function says which value of `deploy` its data denotes, up to the whole:
//! `deployment` returns data that denotes `one_d()`.
//!
//! No proof says that the builder makes this data: `tests/built_data.rs` calls it and compares the
//! two, field by field. The nodes of the graph are the token example's; the table and the logits
//! are `f32`, the token `i32`, the settings `u32`, the position and the sampled token `i64`.
use super::deploy::{F32, I32, I64, U32};
use super::plan_numbers::*;
pub use super::policy::*;
use super::size::*;
pub(crate) use crate::data::{
    aff, alloc, back_binding, copy_args, copy_event, decode, devices, digest, eight, graph, lin,
    linear_one_term, look_binding, node, of_load, of_row, one_thread, ops, pick_binding, pointer,
    read_binding, row, row_binding, six, table_binding, unchanged, unit, Four, ValuePlace, GPU,
    HOST, READER,
};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::data::{
    args_denotation, lemma_one_by_one, lemma_token_order, names_denotation, nodes_denotation,
    peer_denotation,
};
use crate::fed::feed::{and_copied, states_also};
use crate::plan_parts::{flat, launch, stored};
#[cfg(verus_keep_ghost)]
use {
    coral_graph_ir::plugin::op::attr_words, coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*, coral_spec::model::graph::*,
    coral_spec::execution::memory::View, coral_spec::execution::memory::*, super::deploy::*,
    vstd::view::View as _,
};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::model::{LeafCodecData, ModelData, CheckpointTensorData, WeightSourceData};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Places
/// The plan's row count.
fn rows() -> (r: LinearData)
    ensures
        r.den() == row_count(),
{
    linear_one_term(0, 1, VarData::Param(ParamIx(ROWS_PARAM)))
}

/// The token's place in `buffer`.
fn token_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == token_place(buffer),
{
    ValuePlace { buffer, first: TOKEN_AT, stride: 4, count: 1, width: 4, codec: I32 }
}

/// The settings'.
fn settings_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == settings_place(buffer),
{
    ValuePlace { buffer, first: SETTINGS_AT, stride: 28, count: 7, width: 4, codec: U32 }
}

/// The position's.
fn position_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == position_place(buffer),
{
    ValuePlace { buffer, first: POSITION_AT, stride: 8, count: 1, width: 8, codec: I64 }
}

/// The table's: every row reads the same.
fn table_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == table_place(buffer),
{
    ValuePlace { buffer, first: 0, stride: 0, count: 4, width: 4, codec: F32 }
}

/// The logits'.
fn logits_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == logits_place(buffer),
{
    ValuePlace { buffer, first: 0, stride: 8, count: 2, width: 4, codec: F32 }
}

/// The sampled token's.
fn picked_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == picked_place(buffer),
{
    ValuePlace { buffer, first: 0, stride: 8, count: 1, width: 8, codec: I64 }
}

/// The value at `p` for each of `items` items is `target`; said by the view that wrote it, if
/// `written`.
fn stores_assert(p: &ValuePlace, items: LinearData, target: TargetData, written: bool) -> (r:
    AssertData)
    requires
        p.width <= 8,
    ensures
        r.den() == (MemAssert::Stores {
            view: value_view(*p, items.den(), written),
            target: target.den(),
        }),
{
    let r = AssertData::Stores { view: stored(p, items, written), target };
    proof {
        reveal(AssertData::den);
    }
    r
}

/// The port that reads the value at `p`.
fn port(p: &ValuePlace, items: LinearData, written: bool) -> (r: PortData)
    requires
        p.width <= 8,
    ensures
        r.den() == (Port {
            view: value_view(*p, items.den(), written),
            ..port_at(*p, items.den())
        }),
{
    let r = PortData {
        view: stored(p, items, written),
        members: aff(lin(1)),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    proof {
        assert(r.den().zero =~= Seq::empty());
    }
    r
}

/// What a copy leaves at `p`: its port `from`, moved.
fn copied(p: &ValuePlace, items: LinearData, from: u64, written: bool) -> (r: OutputData)
    requires
        p.width <= 8,
    ensures
        r.den() == (Output {
            view: value_view(*p, items.den(), written),
            ..copy_of(*p, items.den(), from as nat)
        }),
{
    let r = OutputData {
        view: stored(p, items, written),
        source: OperandData::Input(from),
        live: vec![],
        pin: None,
    };
    proof {
        assert(r.den().live =~= Seq::empty());
    }
    r
}

// ---------------------------------------------------------------- Copies
/// The host's fill of the table's slot.
fn fill_table() -> (r: EventData)
    ensures
        r.den() == table_fill(),
{
    copy_event(
        launch(1, HOST, digest(0xc1), None, copy_args(TABLE_SOURCE, SLOT, 16)),
        flat(TABLE_SOURCE, 16, 1, 0, false),
        flat(SLOT, 16, 1, 0, true),
    )
}

/// The GPU's copy of it to the table.
fn upload_table() -> (r: EventData)
    ensures
        r.den() == table_upload(),
{
    copy_event(
        launch(0, GPU, digest(0xc0), Some(HOST), copy_args(SLOT, TABLE, 16)),
        flat(SLOT, 16, 1, 0, false),
        flat(TABLE, 16, 1, 0, true),
    )
}

/// The host's fill of a record's slot.
fn fill_block() -> (r: EventData)
    ensures
        r.den() == block_fill(),
{
    let e = copy_event(
        launch(3, HOST, digest(0xc1), None, copy_args(SOURCE, SLOT, 4 * BLOCK_WORDS)),
        flat(SOURCE, BLOCK_WORDS, 4, 0, false),
        flat(SLOT, BLOCK_WORDS, 4, 0, true),
    );
    let posts = and_copied(vec![], SLOT, SOURCE, BLOCK_WORDS);
    proof {
        assert(asserts_den(posts@) =~= copied_words(SLOT, SOURCE, BLOCK_WORDS as int));
    }
    states_also(e, posts)
}

/// The GPU's copy of it to the block.
fn upload_block() -> (r: EventData)
    ensures
        r.den() == block_upload(),
{
    let e = copy_event(
        launch(2, GPU, digest(0xc0), Some(HOST), copy_args(SLOT, BLOCK, 4 * BLOCK_WORDS)),
        flat(SLOT, BLOCK_WORDS, 4, 0, false),
        flat(BLOCK, BLOCK_WORDS, 4, 0, true),
    );
    let posts = and_copied(vec![], BLOCK, SLOT, BLOCK_WORDS);
    proof {
        assert(asserts_den(posts@) =~= copied_words(BLOCK, SLOT, BLOCK_WORDS as int));
    }
    states_also(e, posts)
}

/// One copy of the table from buffer `from` to `to`.
fn table_copy(event: EventData, from: u64, to: u64, written: bool) -> (r: ContractData)
    ensures
        r.den() == table_contract(event.den(), from, to, written),
{
    let r = ContractData {
        events: vec![event],
        items: aff(lin(1)),
        inputs: vec![port(&table_at(from), lin(1), written)],
        body: vec![],
        outputs: vec![copied(&table_at(to), lin(1), 0, written)],
    };
    proof {
        reveal(ContractData::den);
        let k = table_contract(event.den(), from, to, written);
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

/// One copy of a record's client values from buffer `from` to `to`: token, settings, position.
fn client_copy(event: EventData, from: u64, to: u64) -> (r: ContractData)
    ensures
        r.den() == client_contract(event.den(), from, to),
{
    let r = ContractData {
        events: vec![event],
        items: aff(rows()),
        inputs:
            vec![port(&token_at(from), rows(), false), port(&settings_at(from), rows(), false), port(&position_at(from), rows(), false)],
        body: vec![],
        outputs:
            vec![copied(&token_at(to), rows(), 0, false), copied(&settings_at(to), rows(), 1, false), copied(&position_at(to), rows(), 2, false)],
    };
    proof {
        reveal(ContractData::den);
        let k = client_contract(event.den(), from, to);
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

// ---------------------------------------------------------------- Kernels
/// Byte `at` of `buffer`, as a launch gets it.
fn pointer_in(buffer: u64, at: i64) -> (r: ArgData)
    ensures
        r.den() == start_in(buffer as nat, at as int),
{
    ArgData::Ptr { buffer: BufferIx(buffer), offset: aff(lin(at)) }
}

/// The number `n`, as a launch gets it.
fn number(n: i64) -> (r: ArgData)
    ensures
        r.den() == number_slot(n as int),
{
    ArgData::Scalar { value: aff(lin(n)), width: 8 }
}

/// What the lookup's call gets.
fn look_args() -> (r: Vec<ArgData>)
    ensures
        args_denotation(r@) == look_slots(),
{
    let r =
        vec![pointer_in(BLOCK, TOKEN_AT), pointer(TABLE), pointer(LOGITS), number(2), number(2), number(4)];
    proof {
        assert(args_denotation(r@) =~= look_slots());
    }
    r
}

/// What the sampler's call gets.
fn pick_args() -> (r: Vec<ArgData>)
    ensures
        args_denotation(r@) == pick_slots(),
{
    let r =
        vec![pointer(LOGITS), pointer_in(BLOCK, SETTINGS_AT), pointer_in(BLOCK, POSITION_AT), pointer(PICKED), number(2)];
    proof {
        assert(args_denotation(r@) =~= pick_slots());
    }
    r
}

/// The lookup's code.
fn look_digest() -> (r: Vec<u8>)
    ensures
        r@ == look_code(),
{
    let r =
        vec![
        0x62, 0xd1, 0xf3, 0xe4, 0x5d, 0xfe, 0x8c, 0x9f, 0x78, 0xe9, 0x10, 0x9d, 0xc9, 0x0b, 0xcd, 0xe8, 0xc2, 0xe8, 0xda, 0x75, 0xc1, 0xa5, 0x82,
        0x8d, 0x47, 0xda, 0x44, 0x09, 0x46, 0x08, 0xa0, 0x4c,
    ];
    proof {
        assert(r@ =~= look_code());
    }
    r
}

/// The sampler's.
fn pick_digest() -> (r: Vec<u8>)
    ensures
        r@ == pick_code(),
{
    let r =
        vec![
        0xf2, 0x57, 0xc3, 0xbc, 0x7f, 0xb3, 0x3d, 0xe4, 0xca, 0x05, 0x12, 0x66, 0xd5, 0x67, 0x27, 0x75, 0xc3, 0x2f, 0x96, 0x8c, 0x66, 0x49, 0x3c,
        0x30, 0x64, 0x08, 0xe7, 0x76, 0xd3, 0xfd, 0x39, 0x6a,
    ];
    proof {
        assert(r@ =~= pick_code());
    }
    r
}

/// The cells of the value at `p` in a full record.
fn all_of(p: &ValuePlace) -> (r: ViewData)
    requires
        p.width <= 8,
    ensures
        r.den() == full(*p),
{
    stored(p, lin(ROWS), true)
}

/// The meaning of a list of views.
pub open spec fn views_den(vs: Seq<ViewData>) -> Seq<View> {
    vs.map_values(|v: ViewData| v.den())
}

/// A kernel's event: one launch on the GPU, of one thread.
fn run_kernel(
    kernel: u64,
    digest: Vec<u8>,
    args: Vec<ArgData>,
    reads: Vec<ViewData>,
    write: ViewData,
) -> (r: EventData)
    ensures
        r.den() == kernel_event(
            kernel as nat,
            digest@,
            args_denotation(args@),
            views_den(reads@),
            write.den(),
        ),
{
    let ghost e = kernel_event(
        kernel as nat,
        digest@,
        args_denotation(args@),
        views_den(reads@),
        write.den(),
    );
    let l = LaunchData {
        kernel,
        rank: 0,
        device: GPU,
        digest,
        grid: one_thread(),
        block: one_thread(),
        peer: None,
        comm: None,
        args,
    };
    let r = EventData {
        launches: vec![l],
        preds: vec![],
        reads,
        writes: vec![write],
        int_pre: vec![],
        int_post: vec![],
    };
    proof {
        reveal(EventData::den);
        reveal(LaunchData::den);
        assert(r.den().launches[0].slots =~= e.launches[0].slots);
        assert(r.den().launches[0] == e.launches[0]);
        assert(r.den().launches =~= e.launches);
        assert(r.den().preds =~= e.preds);
        assert(r.den().reads =~= e.reads);
        assert(r.den().writes =~= e.writes);
        assert(r.den().int_pre =~= e.int_pre);
        assert(r.den().int_post =~= e.int_post);
    }
    r
}

/// A kernel of one op, `op` over all of its ports, whose value lies at `to`, `len` numbers long.
fn one_op_kernel(
    event: EventData,
    inputs: Vec<PortData>,
    op: u64,
    args: Vec<OperandData>,
    len: i64,
    to: &ValuePlace,
) -> (r: ContractData)
    requires
        to.width <= 8,
    ensures
        r.den() == (KernelContract {
            events: seq![event.den()],
            items: plain(row_count()),
            inputs: inputs@.map_values(|p: PortData| p.den()),
            body: seq![
                BodyNode {
                    op: OpId(op as nat),
                    args: args@.map_values(|a: OperandData| a.den()),
                    len: plain(num(len as int)),
                },
            ],
            outputs: seq![
                Output {
                    view: value_view(*to, row_count(), true),
                    source: Operand::Body(0),
                    live: Seq::empty(),
                    pin: no_pin(),
                },
            ],
        }),
{
    let r = ContractData {
        events: vec![event],
        items: aff(rows()),
        inputs,
        body: vec![BodyNodeData { op, args, len: aff(lin(len)) }],
        outputs:
            vec![OutputData { view: stored(to, rows(), true), source: OperandData::Body(0), live: vec![], pin: None }],
    };
    proof {
        reveal(ContractData::den);
        assert(r.den().events =~= seq![event.den()]);
        assert(r.den().body[0].args =~= args@.map_values(|a: OperandData| a.den()));
        assert(r.den().body =~= seq![
            BodyNode {
                op: OpId(op as nat),
                args: args@.map_values(|a: OperandData| a.den()),
                len: plain(num(len as int)),
            },
        ]);
        let o = Output {
            view: value_view(*to, row_count(), true),
            source: Operand::Body(0),
            live: Seq::empty(),
            pin: no_pin(),
        };
        assert(r.den().outputs[0].live =~= o.live);
        assert(r.den().outputs =~= seq![o]);
    }
    r
}

/// The first kernel: the token's row of the table.
fn look() -> (r: ContractData)
    ensures
        r.den() == look_contract(),
{
    let reads = vec![all_of(&token_at(BLOCK)), all_of(&table_at(TABLE))];
    proof {
        assert(views_den(reads@) =~= look_event().reads);
    }
    let event = run_kernel(0, look_digest(), look_args(), reads, all_of(&logits_at(LOGITS)));
    let inputs = vec![port(&token_at(BLOCK), rows(), false), port(&table_at(TABLE), rows(), false)];
    let args = vec![OperandData::Input(0), OperandData::Input(1)];
    proof {
        assert(inputs@.map_values(|p: PortData| p.den()) =~= look_contract().inputs);
        assert(args@.map_values(|a: OperandData| a.den()) =~= look_contract().body[0].args);
    }
    one_op_kernel(event, inputs, 4, args, 2, &logits_at(LOGITS))
}

/// The second: the sampler over that row.
fn pick() -> (r: ContractData)
    ensures
        r.den() == pick_contract(),
{
    let reads =
        vec![all_of(&position_at(BLOCK)), all_of(&logits_at(LOGITS)), all_of(&settings_at(BLOCK))];
    proof {
        assert(views_den(reads@) =~= pick_event().reads);
    }
    let event = run_kernel(1, pick_digest(), pick_args(), reads, all_of(&picked_at(PICKED)));
    let inputs =
        vec![port(&logits_at(LOGITS), rows(), false), port(&settings_at(BLOCK), rows(), false), port(&position_at(BLOCK), rows(), false)];
    let args = vec![OperandData::Input(0), OperandData::Input(1), OperandData::Input(2)];
    proof {
        assert(inputs@.map_values(|p: PortData| p.den()) =~= pick_contract().inputs);
        assert(args@.map_values(|a: OperandData| a.den()) =~= pick_contract().body[0].args);
    }
    one_op_kernel(event, inputs, 5, args, 1, &picked_at(PICKED))
}

/// The GPU's copy of the sampled token to the reading host.
fn copy_back() -> (r: ContractData)
    ensures
        r.den() == back_contract(),
{
    let r = ContractData {
        events:
            vec![
            copy_event(
                launch(2, GPU, digest(0xc0), Some(READER), copy_args(PICKED, OUTBOX, 8)),
                flat(PICKED, 2, 4, 0, false),
                flat(OUTBOX, 2, 4, 0, true),
            ),
        ],
        items: aff(rows()),
        inputs: vec![port(&picked_at(PICKED), rows(), true)],
        body: vec![],
        outputs: vec![copied(&picked_at(OUTBOX), rows(), 0, true)],
    };
    proof {
        reveal(ContractData::den);
        let k = back_contract();
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

/// The reading host's event: it reads the outbox, by a launch without arguments.
fn read_event() -> (r: EventData)
    ensures
        r.den() == read_contract().events[0],
{
    let r = EventData {
        launches: vec![launch(4, READER, digest(0xc2), None, vec![])],
        preds: vec![],
        reads: vec![flat(OUTBOX, 2, 4, 0, false)],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    proof {
        reveal(EventData::den);
        let (e, k) = (r.den(), read_contract().events[0]);
        assert(e.launches[0].slots =~= k.launches[0].slots) by {
            reveal(LaunchData::den);
        }
        assert(e.launches =~= k.launches);
        assert(e.preds =~= k.preds);
        assert(e.reads =~= k.reads);
        assert(e.writes =~= k.writes);
        assert(e.int_pre =~= k.int_pre);
        assert(e.int_post =~= k.int_post);
    }
    r
}

/// The reading host's read of the outbox.
fn host_read() -> (r: ContractData)
    ensures
        r.den() == read_contract(),
{
    let r = ContractData {
        events: vec![read_event()],
        items: aff(lin(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    proof {
        reveal(ContractData::den);
        let k = read_contract();
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

/// The copies to the GPU: of a record's client values, then of the table.
fn to_gpu() -> (r: Four)
    ensures
        r.0.den() == client_contract(block_fill(), SOURCE, SLOT) && r.1.den() == client_contract(
            block_upload(),
            SLOT,
            BLOCK,
        ),
        r.2.den() == table_contract(table_fill(), TABLE_SOURCE, SLOT, true) && r.3.den()
            == table_contract(table_upload(), SLOT, TABLE, false),
{
    (
        client_copy(fill_block(), SOURCE, SLOT),
        client_copy(upload_block(), SLOT, BLOCK),
        table_copy(fill_table(), TABLE_SOURCE, SLOT, true),
        table_copy(upload_table(), SLOT, TABLE, false),
    )
}

/// The four contracts of the units that compute, copy back and read are the deployment's.
#[verifier::opaque]
spec fn kernels_are(a: Four) -> bool {
    a.0.den() == look_contract() && a.1.den() == pick_contract() && a.2.den() == back_contract()
        && a.3.den() == read_contract()
}

/// The four that move the inputs and the table.
#[verifier::opaque]
spec fn copies_are(b: Four) -> bool {
    &&& b.0.den() == client_contract(block_fill(), SOURCE, SLOT) && b.1.den() == client_contract(
        block_upload(),
        SLOT,
        BLOCK,
    )
    &&& b.2.den() == table_contract(table_fill(), TABLE_SOURCE, SLOT, true) && b.3.den()
        == table_contract(table_upload(), SLOT, TABLE, false)
}

/// The first four.
fn kernel_contracts() -> (a: Four)
    ensures
        kernels_are(a),
{
    let a = (look(), pick(), copy_back(), host_read());
    proof {
        reveal(kernels_are);
    }
    a
}

/// The last four.
fn copy_contracts() -> (b: Four)
    ensures
        copies_are(b),
{
    let b = to_gpu();
    proof {
        reveal(copies_are);
    }
    b
}

/// The eight, in order, are the deployment's.
proof fn lemma_contracts(a: Four, b: Four)
    requires
        kernels_are(a) && copies_are(b),
    ensures
        seq![a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3].map_values(|k: ContractData| k.den())
            == one_contracts(),
{
    reveal(kernels_are);
    reveal(copies_are);
    lemma_contract_list();
    assert(seq![a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3].map_values(|k: ContractData| k.den())
        =~= one_contracts());
}

/// The contracts, by number.
fn contracts() -> (r: Vec<ContractData>)
    ensures
        r@.map_values(|k: ContractData| k.den()) == one_contracts(),
        r@.len() == 8,
{
    hide(one_contracts);
    let (a, b) = (kernel_contracts(), copy_contracts());
    proof {
        lemma_contracts(a, b);
    }
    eight(a, b)
}

// ---------------------------------------------------------------- Units
/// Token, settings, position.
fn client_values() -> (r: Vec<TargetData>)
    ensures
        names_denotation(r@) == seq![row_name(0), row_name(2), row_name(1)],
{
    let r = vec![of_row(0), of_row(2), of_row(1)];
    proof {
        assert(names_denotation(r@) =~= seq![row_name(0), row_name(2), row_name(1)]);
    }
    r
}

/// A copy of the client's values.
fn client_binding() -> (r: BindingData)
    ensures
        r.den() == client_names(),
{
    let r = row_binding(vec![], client_values(), client_values());
    proof {
        assert(r.den().body_nodes =~= Seq::empty());
    }
    r
}

/// Unit 0: the host fills the slot with the row's client values.
fn take_in() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(4, client_names(), 1) && r.stream.0 == 1 && r.waits@.len() == 0,
{
    unit(4, client_binding(), 1, vec![], vec![])
}

/// Unit 1: the GPU copies the slot to its block, after the fill.
fn upload_in() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(5, client_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 1
            && r.waits@[0].0 == 0,
{
    unit(5, client_binding(), 0, vec![UnitIx(0)], vec![])
}

/// Unit 2: the lookup.
fn look_up() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(0, look_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 0,
{
    unit(0, look_binding(), 0, vec![], vec![])
}

/// Unit 3: the sampler.
fn pick_out() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(1, pick_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 0,
{
    unit(1, pick_binding(), 0, vec![], vec![])
}

/// Unit 4: the GPU copies the token to the outbox.
fn copy_out() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(2, back_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 0,
{
    unit(2, back_binding(), 0, vec![], vec![])
}

/// Unit 5: the reading host reads it, after the copy.
fn read_out() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(3, read_names(), 2) && r.stream.0 == 2 && r.waits@.len() == 1
            && r.waits@[0].0 == 4,
{
    unit(3, read_binding(), 2, vec![UnitIx(4)], vec![])
}

/// The six units, in order, are the token plan's.
proof fn lemma_token_units(us: Seq<UnitData>)
    requires
        us.len() == 6,
        us[0].den() == unit_of_contract(4, client_names(), 1),
        us[1].den() == unit_of_contract(5, client_names(), 0),
        us[2].den() == unit_of_contract(0, look_names(), 0),
        us[3].den() == unit_of_contract(1, pick_names(), 0),
        us[4].den() == unit_of_contract(2, back_names(), 0),
        us[5].den() == unit_of_contract(3, read_names(), 2),
    ensures
        us.map_values(|u: UnitData| u.den()) == token_steps(),
{
    assert(us.map_values(|u: UnitData| u.den()) =~= token_steps());
}

/// The token plan's units, each after the one before: by the GPU's stream, or because it waits.
fn token_units() -> (r: Vec<UnitData>)
    ensures
        r@.map_values(|u: UnitData| u.den()) == token_steps() && r@.len() == 6 && waits_back(r@)
            && forall|v: nat| 0 < v < 6 ==> #[trigger] direct(r@, (v - 1) as nat, v),
{
    let (u0, u1, u2) = (take_in(), upload_in(), look_up());
    let (u3, u4, u5) = (pick_out(), copy_out(), read_out());
    proof {
        lemma_token_units(seq![u0, u1, u2, u3, u4, u5]);
        lemma_token_order(seq![u0, u1, u2, u3, u4, u5]);
    }
    six(u0, u1, u2, u3, u4, u5)
}

// ---------------------------------------------------------------- Memory
/// `count` tiles of allocation `alloc` from tile `first`.
fn tiles(alloc: u64, first: u64, count: u64) -> (r: BufferData)
    ensures
        r.den() == tiles_of(alloc as nat, first as nat, count as nat),
{
    BufferData { alloc, first, count }
}

/// Three tiles on `device`.
fn three_tiles(device: u64, a: i64, b: i64, c: i64) -> (r: AllocData)
    ensures
        r.den() == (AllocFrame {
            device: DeviceId(device as nat),
            tiles: seq![num(a as int), num(b as int), num(c as int)],
        }),
{
    let r = AllocData { device, tiles: vec![lin(a), lin(b), lin(c)] };
    proof {
        assert(r.den().tiles =~= seq![num(a as int), num(b as int), num(c as int)]);
    }
    r
}

/// The load plan's memory: table, source, slot.
fn load_frame() -> (r: FrameData)
    ensures
        r.den() == load_memory(),
{
    let r = FrameData {
        params: vec![(0, 0), (0, 0), (0, 0), (0, 0), (1, 1)],
        allocs: vec![alloc(GPU, 16), alloc(HOST, 16), alloc(HOST, 16)],
        buffers: vec![tiles(0, 0, 1), tiles(1, 0, 1), tiles(2, 0, 1)],
    };
    proof {
        reveal(FrameData::den);
        let f = load_memory();
        assert(r.den().params =~= f.params);
        assert(r.den().allocs =~= f.allocs);
        assert(r.den().buffers =~= f.buffers);
    }
    r
}

/// The token plan's: table, block, slot, inbox, logits, token, outbox.
fn token_frame() -> (r: FrameData)
    ensures
        r.den() == token_memory(),
{
    let r = FrameData {
        params: vec![(0, 0), (1, 1), (1, 1), (1, 1), (1, 1)],
        allocs:
            vec![
            alloc(GPU, 16),
            three_tiles(GPU, 256, 256, 256),
            three_tiles(HOST, 256, 256, 256),
            three_tiles(HOST, 256, 256, 256),
            alloc(READER, 8),
            three_tiles(GPU, 8, 248, 8),
        ],
        buffers:
            vec![tiles(0, 0, 1), tiles(1, 0, 3), tiles(2, 0, 3), tiles(3, 0, 3), tiles(5, 0, 1), tiles(5, 2, 1), tiles(4, 0, 1)],
    };
    proof {
        reveal(FrameData::den);
        let f = token_memory();
        assert(r.den().params =~= f.params);
        assert(r.den().allocs =~= f.allocs);
        assert(r.den().buffers =~= f.buffers);
    }
    r
}

// ---------------------------------------------------------------- Plans
/// What holds before a token record.
fn token_entry() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == token_facts(),
{
    let r =
        vec![
        stores_assert(&table_at(TABLE), lin(1), of_load(3), false),
        stores_assert(&token_at(SOURCE), rows(), of_row(0), false),
        stores_assert(&settings_at(SOURCE), rows(), of_row(2), false),
        stores_assert(&position_at(SOURCE), rows(), of_row(1), false),
    ];
    proof {
        assert(asserts_den(r@) =~= token_facts());
    }
    r
}

/// What holds after it: the table is still there, and the outbox has the sampled token.
fn token_exit() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == token_execution_plan().exit,
{
    let r =
        vec![stores_assert(&table_at(TABLE), lin(1), of_load(3), false), stores_assert(&picked_at(OUTBOX), rows(), of_row(5), true)];
    proof {
        assert(asserts_den(r@) =~= token_execution_plan().exit);
    }
    r
}

/// The lookup's read of the table for its one row is the one item that the load stored: coordinates
/// 0 and 1 are 0 there, the number is the read's own. A plan's meaning does not read it.
fn table_hint() -> ProofHint {
    let hints =
        vec![
        MultipliersData { pairs: vec![] },
        MultipliersData { pairs: vec![] },
        MultipliersData { pairs: vec![] },
        MultipliersData { pairs: vec![] },
        MultipliersData { pairs: vec![(1, 4)] },
        MultipliersData { pairs: vec![(1, 5)] },
    ];
    let sig = vec![lin(0), lin(0), linear_one_term(0, 1, VarData::Dim(2))];
    ProofHint::Pieces {
        unit: Some(UnitIx(2)),
        port: 1,
        guards: vec![],
        pieces:
            vec![
            PieceData { src: ValSrcData::Entry(0), reindex: ReindexData { sig, hints }, facts: vec![], live: vec![], alias: vec![] },
        ],
    }
}

/// Plan 0: one token row a record.
fn token_plan() -> (r: PlanData)
    ensures
        r.den() == token_execution_plan(),
{
    let r = PlanData {
        units: token_units(),
        streams: 3,
        entry: token_entry(),
        exit: token_exit(),
        exit_srcs: vec![SrcData::Entry(0), SrcData::Entry(0)],
        frame: token_frame(),
        captured: Some(vec![ParamIx(0)]),
        hints: vec![table_hint()],
    };
    proof {
        let g = token_execution_plan();
        lemma_one_by_one(r.units@);
        reveal(PlanData::den);
        assert(r.den().units =~= g.units);
        assert(r.den().sync =~= g.sync);
        assert(r.den().entry =~= g.entry);
        assert(r.den().exit =~= g.exit);
    }
    r
}

/// The load plan's units: the fill, and the upload that waits for it.
fn load_units() -> (r: Vec<UnitData>)
    ensures
        r@.map_values(|u: UnitData| u.den()) == load_execution_plan().units && r@.len() == 2
            && waits_back(r@) && direct(r@, 0, 1),
{
    let r =
        vec![unit(6, table_binding(), 1, vec![], vec![]), unit(7, table_binding(), 0, vec![UnitIx(0)], vec![])];
    proof {
        assert(r@.map_values(|u: UnitData| u.den()) =~= load_execution_plan().units);
        assert(r@[1].waits@[0].0 == 0);
        assert(waits_back(r@)) by {
            reveal(waits_back);
        }
        assert(direct(r@, 0, 1)) by {
            reveal(waits_for);
        }
    }
    r
}

/// Plan 1: the host fills the slot with the table, and the GPU copies it.
fn load_plan() -> (r: PlanData)
    ensures
        r.den() == load_execution_plan(),
{
    let r = PlanData {
        units: load_units(),
        streams: 2,
        entry: vec![stores_assert(&table_at(TABLE_SOURCE), lin(1), of_load(3), true)],
        exit: vec![stores_assert(&table_at(TABLE), lin(1), of_load(3), false)],
        exit_srcs: vec![SrcData::Entry(0)],
        frame: load_frame(),
        captured: None,
        hints: vec![],
    };
    proof {
        let g = load_execution_plan();
        lemma_one_by_one(r.units@);
        reveal(PlanData::den);
        assert(r.den().units =~= g.units);
        assert(r.den().sync =~= g.sync);
        assert(r.den().entry =~= g.entry);
        assert(r.den().exit =~= g.exit);
    }
    r
}

// ---------------------------------------------------------------- The whole
/// The policy's rows.
fn policy() -> (r: PolicyData)
    ensures
        rows_right(r),
{
    let r = PolicyData {
        ops: ops(),
        codecs:
            vec![row("coral/f32", vec![]), row("coral/i32", vec![]), row("coral/i64", vec![]), row("coral/u32", vec![])],
        decode: decode(),
        laws: vec![],
        parts: vec![],
    };
    proof {
        assert forall|i: int| 0 <= i < 4 implies attr_words(#[trigger] r.codecs@[i].attributes@)
            =~= Seq::<nat>::empty() by {}
        assert(r.codecs@[0].attributes@.len() == 0 && r.codecs@[1].attributes@.len() == 0
            && r.codecs@[2].attributes@.len() == 0 && r.codecs@[3].attributes@.len() == 0);
    }
    r
}

/// The model that the plan verifier compares the deployment with.
pub fn model() -> ModelData {
    ModelData {
        graph: graph(),
        ops: ops(),
        decode: decode(),
        weights:
            vec![
            WeightSourceData {
                node: NodeIx(3),
                tensors: vec![CheckpointTensorData { name: "table.weight".to_string(), shape: vec![2, 2] }],
                dtype: "F32".to_string(),
                codec: row("coral/f32", vec![]),
                scales: None,
            },
        ],
        leaves:
            vec![
            LeafCodecData { node: NodeIx(0), codec: row("coral/i32", vec![]) },
            LeafCodecData { node: NodeIx(1), codec: row("coral/i64", vec![]) },
            LeafCodecData { node: NodeIx(2), codec: row("coral/u32", vec![]) },
            LeafCodecData { node: NodeIx(5), codec: row("coral/i64", vec![]) },
        ],
    }
}

/// The deployment's parts, put together.
proof fn lemma_deployment(r: DeploymentData)
    requires
        r.devices@.map_values(|x: DeviceData| x.den()) == one_devices(),
        r.reference_graph.den() == one_graph(),
        cert_den(r.cert@) == one_cert(),
        r.contracts@.map_values(|k: ContractData| k.den()) == one_contracts(),
        r.contracts@.len() == 8,
        r.plans@.len() == 2 && r.plans@[0].den() == token_execution_plan() && r.plans@[1].den()
            == load_execution_plan(),
    ensures
        r.den() == one_d(),
{
    hide(one_devices);
    hide(one_graph);
    hide(one_cert);
    hide(one_contracts);
    hide(load_execution_plan);
    hide(token_execution_plan);
    let ks = r.contracts@.map_values(|k: ContractData| k.den());
    assert forall|i: int| 0 <= i < 8 implies (#[trigger] r.contracts@[i]).den()
        == one_contracts()[i] by {
        assert(ks[i] == r.contracts@[i].den());
    }
    assert(r.den().contracts =~= one_d().contracts);
    assert(r.den().plans =~= one_d().plans);
}

/// **The deployment**: plan data that denotes `one_d()`, with the rows that `env` reads.
pub fn deployment() -> (r: DeploymentData)
    ensures
        r.den() == one_d(),
        rows_right(r.policy),
{
    let r = DeploymentData {
        policy: policy(),
        devices: devices(),
        reference_graph: graph(),
        cert: unchanged(),
        contracts: contracts(),
        plans: vec![token_plan(), load_plan()],
    };
    proof {
        lemma_deployment(r);
    }
    r
}

} // verus!

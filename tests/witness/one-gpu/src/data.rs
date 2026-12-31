//! **The deployment as plan data**: a table with one row of logits for each of two tokens, and the
//! sampler, on one GPU.
//!
//! | Row | What |
//! |---|---|
//! | 0 | the host that submits: it fills the staging slots |
//! | 1 | the GPU |
//! | 2 | the host that only reads the outputs |
//!
//! | Node | Op | Numbers | Format |
//! |---|---|---|---|
//! | 0 | the token | 1 | u32 |
//! | 1 | the position | 1 | i64 |
//! | 2 | the sampling settings | 7 | u32 |
//! | 3 | the table, a weight | 4 | u32 |
//! | 4 | the token's row of the table (the logits) | 2 | u32 |
//! | 5 | the sampled token | 1 | i64 |
//!
//! Plan 0 loads the table, plan 1 runs one token row a record. Buffer 0 is the table in both. Each
//! function says which value of `deploy` its data denotes, up to the whole: `deployment` returns
//! data that denotes `one_d()`.
#[cfg(verus_keep_ghost)]
use {
    coral_graph_ir::plugin::op::attr_words, coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*, coral_spec::model::graph::*,
    coral_spec::execution::memory::*, super::deploy::*, vstd::view::View as _,
};
use super::size::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::model::{LeafCodecData, ModelData, WeightSourceData};
pub use super::plan_numbers::*;
pub use super::plan_parts::*;
pub use super::plan_parts::{port, stores_assert}; // the core has functions of the same names
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Numbers
/// The rows of the device table.
pub const HOST: u64 = 0;

/// The GPU.
pub const GPU: u64 = 1;

/// The host that reads.
pub const READER: u64 = 2;

/// The number formats: `u32`, then `i64`.
pub const U32: u64 = 0;

/// The format of a position and of the sampled token.
pub const I64: u64 = 1;

/// The table's bytes.
pub const TABLE_BYTES: u64 = 16;

/// The bytes of a record's client values: the positions at 0, the tokens at `TOKEN_AT`, the
/// settings at `SETTINGS_AT`.
pub const BLOCK_BYTES: u64 = 4 * BLOCK_WORDS as u64;

/// The bytes of a record's sampled tokens, and of its logits.
pub const OUT_BYTES: u64 = 8 * ROWS as u64;

// ---------------------------------------------------------------- Terms
/// The number `c`.
pub fn lin(c: i64) -> (r: LinearData)
    ensures
        r.den() == num(c as int),
{
    let r = LinearData { constant: c, terms: vec![], stride_terms: vec![] };
    proof {
        assert(r.den().terms =~= num(c as int).terms);
        assert(r.den().stride_terms =~= num(c as int).stride_terms);
    }
    r
}

/// `c + k * v`.
pub fn linear_one_term(c: i64, k: i64, v: VarData) -> (r: LinearData)
    ensures
        r.den() == term(c as int, k as int, v.den()),
{
    let r = LinearData { constant: c, terms: vec![(k, v)], stride_terms: vec![] };
    proof {
        assert(r.den().terms =~= seq![(k as int, v.den())]);
        assert(r.den().stride_terms =~= Seq::empty());
    }
    r
}

/// `c + k0 * v0 + k1 * v1`.
pub(crate) fn linear_two_terms(c: i64, k0: i64, v0: VarData, k1: i64, v1: VarData) -> (r:
    LinearData)
    ensures
        r.den() == terms(c as int, k0 as int, v0.den(), k1 as int, v1.den()),
{
    let r = LinearData { constant: c, terms: vec![(k0, v0), (k1, v1)], stride_terms: vec![] };
    proof {
        assert(r.den().terms =~= seq![(k0 as int, v0.den()), (k1 as int, v1.den())]);
        assert(r.den().stride_terms =~= Seq::empty());
    }
    r
}

/// `linear`, with no word of memory.
pub fn aff(linear: LinearData) -> (r: AffineData)
    ensures
        r.den() == plain(linear.den()),
{
    let r = AffineData { linear, words: vec![] };
    proof {
        assert(r.den().words =~= Seq::empty());
    }
    r
}

/// The plan's row count, its parameter 0.
pub fn rows() -> (r: LinearData)
    ensures
        r.den() == row_count(),
{
    linear_one_term(0, 1, VarData::Param(ParamIx(ROWS_PARAM)))
}

/// Node `base` of the graph.
pub fn node(base: u64) -> (r: NodeIdData)
    ensures
        r.den() == node_id(base as nat),
{
    NodeIdData { base: NodeIx(base), sub: 0 }
}

// ---------------------------------------------------------------- Views
/// The cells of a block of numbers of `width` bytes in `buffer`.
pub(crate) fn flat_cell(buffer: u64, width: u64) -> (r: CellData)
    requires
        width <= 8,
    ensures
        r.den() == block_cell(buffer as nat, width as nat),
{
    CellData {
        buffer: BufferIx(buffer),
        offset: aff(linear_one_term(0, width as i64, VarData::Dim(0))),
        width,
    }
}

// ---------------------------------------------------------------- Where a value lies
/// Where a value lies: `count` numbers of `width` bytes from byte `first` of `buffer`, one such run
/// every `stride` bytes for each row.
pub struct ValuePlace {
    /// The buffer.
    pub buffer: u64,
    /// The first byte.
    pub first: i64,
    /// The bytes from a row's numbers to the next row's.
    pub stride: i64,
    /// The numbers of a row.
    pub count: i64,
    /// The bytes of a number.
    pub width: u64,
    /// The numbers' format.
    pub codec: u64,
}

/// The token's place in `buffer`.
pub fn token_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == token_place(buffer),
{
    ValuePlace { buffer, first: TOKEN_AT, stride: 4, count: 1, width: 4, codec: U32 }
}

/// The position's place in `buffer`.
pub fn position_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == position_place(buffer),
{
    ValuePlace { buffer, first: 0, stride: 8, count: 1, width: 8, codec: I64 }
}

/// The settings' place in `buffer`.
pub fn settings_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == settings_place(buffer),
{
    ValuePlace { buffer, first: SETTINGS_AT, stride: 28, count: 7, width: 4, codec: U32 }
}

/// The table's place in `buffer`: every row reads the same.
pub(crate) fn table_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == table_place(buffer),
{
    ValuePlace { buffer, first: 0, stride: 0, count: 4, width: 4, codec: U32 }
}

/// The sampled token's place in `buffer`.
pub fn picked_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == picked_place(buffer),
{
    ValuePlace { buffer, first: 0, stride: 8, count: 1, width: 8, codec: I64 }
}

/// The logits' place in `buffer`.
pub fn logits_at(buffer: u64) -> (r: ValuePlace)
    ensures
        r == logits_place(buffer),
{
    ValuePlace { buffer, first: 0, stride: 8, count: 2, width: 4, codec: U32 }
}

/// The cell of the value at `p`.
pub(crate) fn cell_at(p: &ValuePlace) -> (r: CellData)
    requires
        p.width <= 8,
    ensures
        r.den() == value_cell(*p),
{
    let at = if p.stride == 0 {
        linear_one_term(p.first, p.width as i64, VarData::Dim(2))
    } else {
        linear_two_terms(p.first, p.stride, VarData::Dim(0), p.width as i64, VarData::Dim(2))
    };
    CellData { buffer: BufferIx(p.buffer), offset: aff(at), width: p.width }
}

// ---------------------------------------------------------------- Names
/// Node `n` at the step of token row `t`.
pub fn of_row(n: u64) -> (r: TargetData)
    ensures
        r.den() == row_name(n as nat),
{
    TargetData {
        node: node(n),
        group: aff(lin(-2)),
        index: aff(linear_one_term(0, 1, VarData::Dim(0))),
        element: aff(linear_one_term(0, 1, VarData::Dim(2))),
        pin: None,
    }
}

/// Node `n` at the load step.
pub(crate) fn of_load(n: u64) -> (r: TargetData)
    ensures
        r.den() == load_name(n as nat),
{
    TargetData {
        node: node(n),
        group: aff(lin(-1)),
        index: aff(lin(0)),
        element: aff(linear_one_term(0, 1, VarData::Dim(2))),
        pin: None,
    }
}

// ---------------------------------------------------------------- Contracts
/// 32 bytes of `b`: the code digests of the copies and the host's work.
pub fn digest(b: u8) -> (r: Vec<u8>)
    ensures
        r@ == code(b),
{
    let r =
        vec![b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b];
    proof {
        assert(r@ =~= code(b));
    }
    r
}

/// The digest of the lookup's launch: of 32 bytes `d0` as its code and of the launch key that a
/// made-up kernel would have. No such kernel exists.
pub fn look_digest() -> (r: Vec<u8>)
    ensures
        r@ == look_code(),
{
    let r =
        vec![
        0xd6, 0xe9, 0x7d, 0x53, 0x14, 0x10, 0x4e, 0x1c, 0x20, 0x21, 0x06, 0xe7, 0x6b, 0x33, 0x5f, 0x02, 0x7b, 0x2d, 0x27, 0x9d, 0x74, 0x0d, 0xd1,
        0x82, 0xdc, 0x02, 0x66, 0x26, 0x06, 0x5a, 0x6d, 0xc6,
    ];
    proof {
        assert(r@ =~= look_code());
    }
    r
}

/// The digest of the sampler's launch, made the same way of 32 bytes `d1`.
pub fn pick_digest() -> (r: Vec<u8>)
    ensures
        r@ == pick_code(),
{
    let r =
        vec![
        0xc9, 0x1b, 0x62, 0x4a, 0x12, 0x1d, 0x4f, 0x6c, 0xd8, 0xb8, 0x93, 0xbc, 0xf6, 0x30, 0xcf, 0x60, 0xb7, 0x7c, 0x03, 0x14, 0x47, 0x14, 0x34,
        0xc5, 0xbb, 0x23, 0x66, 0xf4, 0xdb, 0x5d, 0x11, 0xf1,
    ];
    proof {
        assert(r@ =~= pick_code());
    }
    r
}

/// The first byte of `buffer`, as a launch gets it.
pub fn pointer(buffer: u64) -> (r: ArgData)
    ensures
        r.den() == start_of(buffer as nat),
{
    ArgData::Ptr { buffer: BufferIx(buffer), offset: aff(lin(0)) }
}

/// The meaning of a launch's arguments.
pub open spec fn args_denotation(args: Seq<ArgData>) -> Seq<ArgSlot> {
    args.map_values(|a: ArgData| a.den())
}

/// The peer that `p` names.
pub open spec fn peer_denotation(p: Option<u64>) -> Option<DeviceId> {
    match p {
        Some(x) => Some(DeviceId(x as nat)),
        None => None,
    }
}

/// What a copy's call gets: source, destination, bytes.
pub fn copy_args(from: u64, to: u64, bytes: i64) -> (r: Vec<ArgData>)
    ensures
        args_denotation(r@) == copy_slots(from as nat, to as nat, bytes as int),
{
    let r = vec![pointer(from), pointer(to), ArgData::Scalar { value: aff(lin(bytes)), width: 8 }];
    proof {
        assert(args_denotation(r@) =~= copy_slots(from as nat, to as nat, bytes as int));
    }
    r
}

/// The event of launch `l` that reads the block `read` and writes the block `write`.
pub fn copy_event(l: LaunchData, read: ViewData, write: ViewData) -> (r: EventData)
    ensures
        r.den() == copy_of_block(l.den(), read.den(), write.den()),
{
    let r = EventData {
        launches: vec![l],
        preds: vec![],
        reads: vec![read],
        writes: vec![write],
        int_pre: vec![],
        int_post: vec![],
    };
    proof {
        reveal(EventData::den);
        let e = copy_of_block(l.den(), read.den(), write.den());
        assert(r.den().launches =~= e.launches);
        assert(r.den().preds =~= e.preds);
        assert(r.den().reads =~= e.reads);
        assert(r.den().writes =~= e.writes);
        assert(r.den().int_pre =~= e.int_pre);
        assert(r.den().int_post =~= e.int_post);
    }
    r
}

/// The host's fill of the slot, `words` words of 4 bytes.
fn fill_event(words: i64) -> (r: EventData)
    requires
        0 <= words <= BLOCK_WORDS,
    ensures
        r.den() == fill(words as int),
{
    copy_event(
        launch(0, HOST, digest(0xc1), None, copy_args(SOURCE, SLOT, 4 * words)),
        block(SOURCE, words, false),
        block(SLOT, words, true),
    )
}

/// The GPU's copy of the slot to `to`.
fn upload_event(to: u64, words: i64) -> (r: EventData)
    requires
        0 <= words <= BLOCK_WORDS,
    ensures
        r.den() == upload(to as nat, words as int),
{
    copy_event(
        launch(1, GPU, digest(0xc0), Some(HOST), copy_args(SLOT, to, 4 * words)),
        block(SLOT, words, false),
        block(to, words, true),
    )
}

/// The shape of one thread.
pub fn one_thread() -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == seq![plain(num(1)), plain(num(1)), plain(num(1))],
{
    let r = vec![aff(lin(1)), aff(lin(1)), aff(lin(1))];
    proof {
        assert(affines_den(r@) =~= seq![plain(num(1)), plain(num(1)), plain(num(1))]);
    }
    r
}

/// What a kernel's call gets: the first byte of three buffers.
pub(crate) fn three_pointers(a: u64, b: u64, c: u64) -> (r: Vec<ArgData>)
    ensures
        args_denotation(r@) == seq![start_of(a as nat), start_of(b as nat), start_of(c as nat)],
{
    let r = vec![pointer(a), pointer(b), pointer(c)];
    proof {
        assert(args_denotation(r@) =~= seq![
            start_of(a as nat),
            start_of(b as nat),
            start_of(c as nat),
        ]);
    }
    r
}

/// A kernel's event: one launch on the GPU, of one thread, that reads two views and writes one.
fn run_kernel(
    kernel: u64,
    digest: Vec<u8>,
    args: Vec<ArgData>,
    read: (ViewData, ViewData),
    write: ViewData,
) -> (r: EventData)
    ensures
        r.den() == kernel_event(
            kernel as nat,
            digest@,
            args_denotation(args@),
            seq![read.0.den(), read.1.den()],
            write.den(),
        ),
{
    let ghost e = kernel_event(
        kernel as nat,
        digest@,
        args_denotation(args@),
        seq![read.0.den(), read.1.den()],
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
        reads: vec![read.0, read.1],
        writes: vec![write],
        int_pre: vec![row_bound(ROWS, -1), row_bound(-1, 1)],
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

/// The first kernel: the token's row of the table.
fn look() -> (r: ContractData)
    ensures
        r.den() == look_contract(),
{
    let event = run_kernel(
        2,
        look_digest(),
        three_pointers(TABLE, BLOCK, LOGITS),
        (block(TABLE, 4, false), block(BLOCK, BLOCK_WORDS, false)),
        block(LOGITS, 2 * ROWS, true),
    );
    let inputs = vec![port(&token_at(BLOCK), rows()), port(&table_at(TABLE), rows())];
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
    let event = run_kernel(
        4,
        pick_digest(),
        three_pointers(LOGITS, BLOCK, PICKED),
        (block(LOGITS, 2 * ROWS, false), block(BLOCK, BLOCK_WORDS, false)),
        flat(PICKED, ROWS, 8, I64, true),
    );
    let inputs =
        vec![port(&logits_at(LOGITS), rows()), port(&settings_at(BLOCK), rows()), port(&position_at(BLOCK), rows())];
    let args = vec![OperandData::Input(0), OperandData::Input(1), OperandData::Input(2)];
    proof {
        assert(inputs@.map_values(|p: PortData| p.den()) =~= pick_contract().inputs);
        assert(args@.map_values(|a: OperandData| a.den()) =~= pick_contract().body[0].args);
    }
    one_op_kernel(event, inputs, 5, args, 1, &picked_at(PICKED))
}

// ---------------------------------------------------------------- Units and plans
/// A unit on `stream` that waits for `waits`, and where each integer fact that it asks for comes
/// from.
pub fn unit(
    contract: u64,
    binding: BindingData,
    stream: u64,
    waits: Vec<UnitIx>,
    srcs: Vec<SrcData>,
) -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(contract as nat, binding.den(), stream as nat) && r.stream.0
            == stream && r.waits@ == waits@,
{
    UnitData {
        contract: ContractIx(contract),
        binding,
        stream: StreamIx(stream),
        waits,
        int_srcs: vec![EventFactSourcesData { srcs }],
    }
}

/// A copy of the table: its item is the load step.
pub(crate) fn table_binding() -> (r: BindingData)
    ensures
        r.den() == table_names(),
{
    let r = BindingData {
        body_nodes: vec![],
        item_group: aff(lin(-1)),
        item_index: aff(lin(0)),
        inputs: vec![of_load(3)],
        outputs: vec![of_load(3)],
    };
    proof {
        let b = table_names();
        assert(r.den().body_nodes =~= b.body_nodes);
        assert(r.den().inputs =~= b.inputs);
        assert(r.den().outputs =~= b.outputs);
    }
    r
}

/// The meaning of a unit's names.
pub open spec fn names_denotation(ts: Seq<TargetData>) -> Seq<TargetName> {
    ts.map_values(|t: TargetData| t.den())
}

/// The meaning of the nodes that a unit computes.
pub open spec fn nodes_denotation(ns: Seq<NodeIdData>) -> Seq<GraphNodeId> {
    ns.map_values(|n: NodeIdData| n.den())
}

/// A unit whose item `t` is the step of token row `t`.
pub fn row_binding(
    body_nodes: Vec<NodeIdData>,
    inputs: Vec<TargetData>,
    outputs: Vec<TargetData>,
) -> (r: BindingData)
    ensures
        r.den() == row_names(
            nodes_denotation(body_nodes@),
            names_denotation(inputs@),
            names_denotation(outputs@),
        ),
{
    BindingData {
        body_nodes,
        item_group: aff(lin(-2)),
        item_index: aff(linear_one_term(0, 1, VarData::Dim(0))),
        inputs,
        outputs,
    }
}

/// The client's values: position, token, settings.
pub fn client_values() -> (r: Vec<TargetData>)
    ensures
        names_denotation(r@) == seq![row_name(1), row_name(0), row_name(2)],
{
    let r = vec![of_row(1), of_row(0), of_row(2)];
    proof {
        assert(names_denotation(r@) =~= seq![row_name(1), row_name(0), row_name(2)]);
    }
    r
}

/// A copy of the client's values.
pub fn client_binding() -> (r: BindingData)
    ensures
        r.den() == client_names(),
{
    let r = row_binding(vec![], client_values(), client_values());
    proof {
        assert(r.den().body_nodes =~= Seq::empty());
    }
    r
}

/// The lookup's names.
pub(crate) fn look_binding() -> (r: BindingData)
    ensures
        r.den() == look_names(),
{
    let r = row_binding(vec![node(4)], vec![of_row(0), of_load(3)], vec![of_row(4)]);
    proof {
        assert(r.den().body_nodes =~= seq![node_id(4)]);
        assert(r.den().inputs =~= seq![row_name(0), load_name(3)]);
        assert(r.den().outputs =~= seq![row_name(4)]);
    }
    r
}

/// The sampler's names.
pub(crate) fn pick_binding() -> (r: BindingData)
    ensures
        r.den() == pick_names(),
{
    let r = row_binding(vec![node(5)], vec![of_row(4), of_row(2), of_row(1)], vec![of_row(5)]);
    proof {
        assert(r.den().body_nodes =~= seq![node_id(5)]);
        assert(r.den().inputs =~= seq![row_name(4), row_name(2), row_name(1)]);
        assert(r.den().outputs =~= seq![row_name(5)]);
    }
    r
}

/// The copy of the sampled token.
pub(crate) fn back_binding() -> (r: BindingData)
    ensures
        r.den() == back_names(),
{
    let r = row_binding(vec![], vec![of_row(5)], vec![of_row(5)]);
    proof {
        assert(r.den().body_nodes =~= Seq::empty());
        assert(r.den().inputs =~= seq![row_name(5)]);
        assert(r.den().outputs =~= seq![row_name(5)]);
    }
    r
}

/// The host's read: no port, no output.
pub fn read_binding() -> (r: BindingData)
    ensures
        r.den() == read_names(),
{
    let r = BindingData {
        body_nodes: vec![],
        item_group: aff(lin(0)),
        item_index: aff(lin(0)),
        inputs: vec![],
        outputs: vec![],
    };
    proof {
        let b = read_names();
        assert(r.den().body_nodes =~= b.body_nodes);
        assert(r.den().inputs =~= b.inputs);
        assert(r.den().outputs =~= b.outputs);
    }
    r
}

/// One allocation of `bytes` bytes on `device`.
pub fn alloc(device: u64, bytes: u64) -> (r: AllocData)
    requires
        bytes <= 80,
    ensures
        r.den() == alloc_of(device as nat, bytes as int),
{
    let r = AllocData { device, tiles: vec![lin(bytes as i64)] };
    proof {
        assert(r.den().tiles =~= seq![num(bytes as int)]);
    }
    r
}

/// The load plan's memory: table, slot, source.
pub(crate) fn load_frame() -> (r: FrameData)
    ensures
        r.den() == load_execution_plan().frame,
{
    let r = FrameData {
        params: vec![],
        allocs: vec![alloc(GPU, TABLE_BYTES), alloc(HOST, TABLE_BYTES), alloc(HOST, TABLE_BYTES)],
        buffers: vec![whole(0), whole(1), whole(2)],
    };
    proof {
        reveal(FrameData::den);
        let f = load_execution_plan().frame;
        assert(r.den().params =~= f.params);
        assert(r.den().allocs =~= f.allocs);
        assert(r.den().buffers =~= f.buffers);
    }
    r
}

/// The token plan's memory: table, slot, inbox, block, sampled token, outbox, logits. Its parameter
/// is the row count.
fn token_frame() -> (r: FrameData)
    ensures
        r.den() == token_execution_plan().frame,
{
    let r = FrameData {
        params: vec![(1, ROWS)],
        allocs:
            vec![
            alloc(GPU, TABLE_BYTES),
            alloc(HOST, BLOCK_BYTES),
            alloc(HOST, BLOCK_BYTES),
            alloc(GPU, BLOCK_BYTES),
            alloc(GPU, OUT_BYTES),
            alloc(READER, OUT_BYTES),
            alloc(GPU, OUT_BYTES),
        ],
        buffers: vec![whole(0), whole(1), whole(2), whole(3), whole(4), whole(5), whole(6)],
    };
    proof {
        reveal(FrameData::den);
        let f = token_execution_plan().frame;
        assert(r.den().params =~= f.params);
        assert(r.den().allocs =~= f.allocs);
        assert(r.den().buffers =~= f.buffers);
    }
    r
}

/// Units that each have a direct edge from the one before, and wait only for earlier ones, run one
/// by one.
pub(crate) proof fn lemma_one_by_one(us: Seq<UnitData>)
    requires
        waits_back(us),
        forall|v: nat| 0 < v < us.len() ==> #[trigger] direct(us, (v - 1) as nat, v),
    ensures
        sync_den(us) =~= one_by_one(us.len()),
{
    assert forall|u: nat, v: nat| #[trigger] ordered(us, u, v) <==> u < v < us.len() by {
        reveal(ordered);
        if ordered(us, u, v) {
            let n = choose|n: nat| #[trigger] path(us, u, v, n);
            lemma_path_forward(us, u, v, n);
        }
        if u < v < us.len() {
            lemma_path_to(us, u, v);
        }
    }
}

/// A path goes forward and ends at a unit.
pub(crate) proof fn lemma_path_forward(us: Seq<UnitData>, u: nat, v: nat, n: nat)
    requires
        waits_back(us),
        path(us, u, v, n),
    ensures
        u < v < us.len(),
    decreases n,
{
    reveal(path);
    reveal(waits_back);
    reveal(waits_for);
    if n > 0 {
        let x = choose|x: nat| #[trigger] direct(us, u, x) && path(us, x, v, (n - 1) as nat);
        lemma_path_forward(us, x, v, (n - 1) as nat);
        lemma_path_forward_one(us, u, x);
    } else {
        lemma_path_forward_one(us, u, v);
    }
}

/// So does a direct edge.
pub(crate) proof fn lemma_path_forward_one(us: Seq<UnitData>, u: nat, v: nat)
    requires
        waits_back(us),
        direct(us, u, v),
    ensures
        u < v < us.len(),
{
    reveal(waits_back);
    reveal(waits_for);
}

/// A chain of direct edges from `u` to `v`.
pub(crate) proof fn lemma_path_to(us: Seq<UnitData>, u: nat, v: nat)
    requires
        u < v < us.len(),
        forall|v: nat| 0 < v < us.len() ==> #[trigger] direct(us, (v - 1) as nat, v),
    ensures
        path(us, u, v, (v - u - 1) as nat),
    decreases v - u,
{
    reveal(path);
    assert(direct(us, ((u + 1) - 1) as nat, u + 1));
    if u + 1 < v {
        lemma_path_to(us, u + 1, v);
        assert(direct(us, u, u + 1) && path(us, u + 1, v, (v - u - 2) as nat));
    }
}

/// Six units as a list.
pub(crate) fn six(
    u0: UnitData,
    u1: UnitData,
    u2: UnitData,
    u3: UnitData,
    u4: UnitData,
    u5: UnitData,
) -> (r: Vec<UnitData>)
    ensures
        r@ == seq![u0, u1, u2, u3, u4, u5],
{
    vec![u0, u1, u2, u3, u4, u5]
}

/// Unit 0: the host fills the slot from the inbox.
pub(crate) fn take_in() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(2, client_names(), 1) && r.stream.0 == 1 && r.waits@.len() == 0,
{
    unit(2, client_binding(), 1, vec![], vec![])
}

/// Unit 1: the GPU copies the slot to its block, after the fill.
pub(crate) fn upload_in() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(3, client_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 1
            && r.waits@[0].0 == 0,
{
    unit(3, client_binding(), 0, vec![UnitIx(0)], vec![])
}

/// Unit 2: the lookup. Its two integer facts are of the arguments.
pub(crate) fn look_up() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(4, look_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 0,
{
    unit(4, look_binding(), 0, vec![], vec![SrcData::Args, SrcData::Args])
}

/// Unit 3: the sampler. So are its.
pub(crate) fn pick_out() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(5, pick_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 0,
{
    unit(5, pick_binding(), 0, vec![], vec![SrcData::Args, SrcData::Args])
}

/// Unit 4: the GPU copies the sampled token to the outbox.
pub(crate) fn copy_out() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(6, back_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 0,
{
    unit(6, back_binding(), 0, vec![], vec![])
}

/// Unit 5: the reading host reads the outbox, after the copy.
pub(crate) fn read_out() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(7, read_names(), 2) && r.stream.0 == 2 && r.waits@.len() == 1
            && r.waits@[0].0 == 4,
{
    unit(7, read_binding(), 2, vec![UnitIx(4)], vec![])
}

/// Each of the six runs after the one before: by the GPU's stream, or because it waits.
pub(crate) proof fn lemma_token_order(us: Seq<UnitData>)
    requires
        us.len() == 6,
        us[0].waits@.len() == 0 && us[1].waits@.len() == 1 && us[1].waits@[0].0 == 0,
        us[2].waits@.len() == 0 && us[3].waits@.len() == 0 && us[4].waits@.len() == 0,
        us[5].waits@.len() == 1 && us[5].waits@[0].0 == 4,
        us[1].stream.0 == 0 && us[2].stream.0 == 0 && us[3].stream.0 == 0 && us[4].stream.0 == 0,
    ensures
        waits_back(us),
        forall|v: nat| 0 < v < 6 ==> #[trigger] direct(us, (v - 1) as nat, v),
{
    assert(waits_back(us)) by {
        reveal(waits_back);
    }
    assert forall|v: nat| 0 < v < 6 implies #[trigger] direct(us, (v - 1) as nat, v) by {
        reveal(waits_for);
        assert(us[1].waits@[0].0 == 0 && us[5].waits@[0].0 == 4);
        assert(v == 1 || v == 2 || v == 3 || v == 4 || v == 5);
    }
}

/// What holds before a token record: the table is there, and the inbox has the row's client values.
fn token_entry() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == token_facts(),
{
    let r =
        vec![
        stores_assert(&table_at(TABLE), lin(1), of_load(3)),
        stores_assert(&position_at(SOURCE), rows(), of_row(1)),
        stores_assert(&token_at(SOURCE), rows(), of_row(0)),
        stores_assert(&settings_at(SOURCE), rows(), of_row(2)),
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
        vec![stores_assert(&table_at(TABLE), lin(1), of_load(3)), stores_assert(&picked_at(OUTBOX), rows(), of_row(5))];
    proof {
        assert(asserts_den(r@) =~= token_execution_plan().exit);
    }
    r
}

/// Plan 1: one token row a record. Fill, upload, the lookup, the sampler, the copy to the reading
/// host, its read.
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
        captured: Some(vec![]),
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

// ---------------------------------------------------------------- The model
/// A read of node `source` over edge `edge`, `lo` steps back.
pub fn reads(source: u64, edge: u64, lo: u64) -> (r: InputData)
    requires
        lo <= 1,
    ensures
        r.den() == reads_node(source as nat, edge as nat, lo as nat),
{
    InputData { source: node(source), edge, lo, hi: Some(lo + 1), pick: PickData::Each }
}

/// The meaning of the graph's nodes.
pub open spec fn graph_nodes(ns: Seq<NodeData>) -> Seq<GraphNode> {
    ns.map_values(|n: NodeData| n.den())
}

/// A node of op `op` that reads `inputs`.
pub fn op_node(op: u64, inputs: Vec<InputData>) -> (r: NodeData)
    ensures
        r.den() == (GraphNode {
            op: OpId(op as nat),
            inputs: inputs@.map_values(|i: InputData| i.den()),
        }),
{
    NodeData { op, inputs }
}

/// The nodes.
fn nodes() -> (r: Vec<NodeData>)
    ensures
        graph_nodes(r@) == one_nodes(),
{
    let r =
        vec![
        op_node(0, vec![]),
        op_node(1, vec![]),
        op_node(2, vec![]),
        op_node(3, vec![]),
        op_node(4, vec![reads(0, 0, 0), reads(3, 1, 1)]),
        op_node(5, vec![reads(4, 0, 0), reads(2, 0, 0), reads(1, 0, 0)]),
    ];
    proof {
        let ns = graph_nodes(r@);
        assert(ns[0].inputs =~= Seq::empty() && ns[1].inputs =~= Seq::empty() && ns[2].inputs
            =~= Seq::empty() && ns[3].inputs =~= Seq::empty());
        assert(ns[4].inputs =~= one_nodes()[4].inputs);
        assert(ns[5].inputs =~= one_nodes()[5].inputs);
        assert(ns =~= one_nodes());
    }
    r
}

/// The graph: edge 0 is a request's chain, edge 1 goes to the load step. Stage 0 gives a token,
/// stage 1 only takes one in, stage 2 loads.
pub fn graph() -> (r: GraphData)
    ensures
        r.den() == one_graph(),
{
    let r = GraphData {
        nodes: nodes(),
        kinds:
            vec![
            OpKindData::ClientInput,
            OpKindData::ClientInput,
            OpKindData::ClientInput,
            OpKindData::Weight,
            OpKindData::Continuous,
            OpKindData::Discrete,
        ],
        laws: vec![],
        parts: vec![],
        stages:
            vec![
            StageData { nodes: vec![0, 1, 2, 4, 5], outputs: vec![5] },
            StageData { nodes: vec![0, 1], outputs: vec![] },
            StageData { nodes: vec![3], outputs: vec![] },
        ],
        lens: vec![1, 1, 7, 4, 2, 1],
        padding: PaddingSpecData { pad: None, padded: vec![] },
    };
    proof {
        assert(r.stages@[0].nodes@ =~= seq![0u64, 1, 2, 4, 5] && r.stages@[0].outputs@ =~= seq![
            5u64,
        ]);
        assert(r.stages@[1].nodes@ =~= seq![0u64, 1] && r.stages@[2].nodes@ =~= seq![3u64]);
        assert(r.lens@ =~= seq![1u64, 1, 7, 4, 2, 1]);
        lemma_graph(r);
    }
    r
}

/// The stage of plan data `s` has the nodes that it lists.
proof fn lemma_stage(r: GraphData, s: nat)
    requires
        r.stages@.len() == 3,
        r.stages@[0].nodes@ == seq![0u64, 1, 2, 4, 5],
        r.stages@[1].nodes@ == seq![0u64, 1],
        r.stages@[2].nodes@ == seq![3u64],
        s < 3,
    ensures
        r.den().stages[StageId(s)] =~= one_stage(s),
{
    reveal(GraphData::den);
    let ns = r.stages@[s as int].nodes@;
    assert forall|n: GraphNodeId| one_stage(s).contains(n) implies r.den().stages[StageId(
        s,
    )].contains(n) by {
        let i = if s == 2 {
            0int
        } else if n.base < 3 {
            n.base as int
        } else {
            n.base - 1
        };
        assert(n == reference_node_id(ns[i]));
    }
}

/// The graph's meaning, field by field.
proof fn lemma_graph(r: GraphData)
    requires
        graph_nodes(r.nodes@) == one_nodes(),
        r.kinds@.len() == 6,
        forall|i: int| 0 <= i < 6 ==> (#[trigger] r.kinds@[i]).den() == one_kinds()[i],
        r.laws@.len() == 0 && r.parts@.len() == 0,
        r.stages@.len() == 3,
        r.stages@[0].nodes@ == seq![0u64, 1, 2, 4, 5] && r.stages@[0].outputs@ == seq![5u64],
        r.stages@[1].nodes@ == seq![0u64, 1] && r.stages@[1].outputs@.len() == 0,
        r.stages@[2].nodes@ == seq![3u64] && r.stages@[2].outputs@.len() == 0,
        r.lens@ == seq![1u64, 1, 7, 4, 2, 1],
        r.padding.pad is None && r.padding.padded@.len() == 0,
    ensures
        r.den() == one_graph(),
{
    reveal(GraphData::den);
    let (a, g) = (r.den(), one_graph());
    assert(r.nodes@.len() == graph_nodes(r.nodes@).len());
    assert forall|i: int| 0 <= i < 6 implies (#[trigger] r.nodes@[i]).den() == one_nodes()[i] by {
        assert(graph_nodes(r.nodes@)[i] == r.nodes@[i].den());
    }
    assert(a.nodes =~= g.nodes);
    assert(a.kinds =~= g.kinds);
    assert(a.laws == g.laws) by {
        lemma_no_laws(r.nodes@, r.laws@, r.parts@);
    }
    assert(a.stages =~= g.stages) by {
        lemma_stage(r, 0);
        lemma_stage(r, 1);
        lemma_stage(r, 2);
    }
    assert(r.stages@[0].outputs@.map_values(|b: u64| reference_node_id(b)) =~= seq![node_id(5)]);
    assert(a.outputs =~= g.outputs);
    assert(a.lens == g.lens) by {
        assert(a.lens =~= g.lens);
    }
    assert(a.padding.padded =~= g.padding.padded);
}

/// The row of `id` with the words `words`.
pub fn row(id: &str, words: Vec<u64>) -> (r: RegisteredSpec)
    ensures
        r.id@ == id@ && r.attributes@ == words@,
{
    RegisteredSpec { id: id.to_string(), attributes: words }
}

/// The meaning of each op, by its number.
pub fn ops() -> (r: Vec<RegisteredSpec>)
    ensures
        r@.len() == 6 && forall|i: int| 0 <= i < 6 ==> row_is(#[trigger] r@[i], one_op(i as nat)),
{
    let r =
        vec![
        row("coral/input", vec![0]),
        row("coral/input", vec![1]),
        row("coral/input", vec![2]),
        row("coral/weight", vec![0, 4]),
        row("coral/lookup", vec![1, 2, 2]),
        row("coral/sample", vec![2]),
    ];
    proof {
        assert forall|i: int| 0 <= i < 6 implies row_is(#[trigger] r@[i], one_op(i as nat)) by {
            assert(attr_words(r@[i].attributes@) =~= one_op(i as nat).1);
        }
    }
    r
}

/// The step rule, `rule_name` over two tokens: the chain edge is 0; the input is node 0, of stage 1
/// or, last, 0; each token is fed to the next step; the output is node 5, the position node 1, the
/// settings node 2; the load edge 1 and its stage 2; no edge that a device feeds.
pub fn decode() -> (r: Vec<RegisteredSpec>)
    ensures
        r@.len() == 1 && row_is(r@[0], (rule_name(), one_words())),
{
    let own: Vec<u64> = vec![0, 0, 0, 0, 1, 0, 0, 1, 5, 1, 2, 1, 2, 0, 0, 0, 2];
    assert(attr_words(own@) =~= rule_words());
    let r = vec![row(rule_id(), with_more_words(own))];
    proof {
        assert(attr_words(r@[0].attributes@) =~= one_words());
    }
    r
}

/// Six rewrites that change nothing.
pub(crate) fn unchanged() -> (r: Vec<RewriteData>)
    ensures
        cert_den(r@) == one_cert(),
{
    let r =
        vec![
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Identity,
    ];
    proof {
        reveal(RewriteData::den);
        assert(cert_den(r@).rewrites =~= one_cert().rewrites);
    }
    r
}

/// The fill and the upload of the table, then of a record's client values.
fn to_gpu() -> (r: (ContractData, ContractData, ContractData, ContractData))
    ensures
        r.0.den() == table_contract(fill(4), 2, 1) && r.1.den() == table_contract(
            upload(0, 4),
            1,
            0,
        ),
        r.2.den() == client_contract(fill(BLOCK_WORDS as int), 2, 1) && r.3.den()
            == client_contract(upload(3, BLOCK_WORDS as int), 1, 3),
{
    (
        table_copy(fill_event(4), SOURCE, SLOT),
        table_copy(upload_event(TABLE, 4), SLOT, TABLE),
        client_copy(fill_event(BLOCK_WORDS), SOURCE, SLOT),
        client_copy(upload_event(BLOCK, BLOCK_WORDS), SLOT, BLOCK),
    )
}

/// Two tuples of four contracts as one list.
pub(crate) fn eight(a: Four, b: Four) -> (r: Vec<ContractData>)
    ensures
        r@ == seq![a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3],
{
    vec![a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3]
}

/// Four contracts.
pub(crate) type Four = (ContractData, ContractData, ContractData, ContractData);

/// The contracts, by number.
fn contracts() -> (r: Vec<ContractData>)
    ensures
        r@.map_values(|k: ContractData| k.den()) == one_contracts(),
        r@.len() == 8,
{
    // Hidden: 306,726 with it, 327,096 without (dearest of four seeds).
    hide(one_contracts);
    let (k0, k1, k2, k3) = to_gpu();
    let (k4, k5, k6, k7) = (look(), pick(), copy_back(), host_read());
    let r = eight((k0, k1, k2, k3), (k4, k5, k6, k7));
    proof {
        lemma_contract_list();
        lemma_all_mean(r@, one_contracts());
    }
    r
}

/// Eight contracts of plan data that mean the ones of `cs`, one by one, mean `cs`.
pub(crate) proof fn lemma_all_mean(ks: Seq<ContractData>, cs: Seq<KernelContract>)
    requires
        ks.len() == 8 && cs.len() == 8,
        ks[0].den() == cs[0] && ks[1].den() == cs[1] && ks[2].den() == cs[2] && ks[3].den()
            == cs[3],
        ks[4].den() == cs[4] && ks[5].den() == cs[5] && ks[6].den() == cs[6] && ks[7].den()
            == cs[7],
    ensures
        ks.map_values(|k: ContractData| k.den()) == cs,
{
    assert(ks.map_values(|k: ContractData| k.den()) =~= cs);
}

/// The host that submits, the GPU, the host that reads.
pub(crate) fn devices() -> (r: Vec<DeviceData>)
    ensures
        r@.map_values(|x: DeviceData| x.den()) == one_devices(),
{
    let r =
        vec![
        DeviceData { node: 0, kind: DeviceKindData::Host, ordinal: 0 },
        DeviceData { node: 0, kind: DeviceKindData::Device { backend: "cpu".to_string() }, ordinal: 0 },
        DeviceData { node: 0, kind: DeviceKindData::Host, ordinal: 1 },
    ];
    proof {
        assert(r@.map_values(|x: DeviceData| x.den()) =~= one_devices());
    }
    r
}

/// The op rows, the format rows and the decode row of `p`.
pub open spec fn rows_right(p: PolicyData) -> bool {
    &&& p.ops@.len() == 6 && forall|i: int|
        0 <= i < 6 ==> row_is(#[trigger] p.ops@[i], one_op(i as nat))
    &&& p.codecs@.len() == 2 && row_is(p.codecs@[0], ("coral/u32"@, Seq::empty())) && row_is(
        p.codecs@[1],
        ("coral/i64"@, Seq::empty()),
    )
    &&& p.decode@.len() == 1 && row_is(p.decode@[0], (rule_name(), one_words()))
}

/// Row `r` has this id and these words.
pub open spec fn row_is(r: RegisteredSpec, x: (Seq<char>, Seq<nat>)) -> bool {
    r.id@ == x.0 && attr_words(r.attributes@) == x.1
}

/// The id and the words of op `i`.
pub open spec fn one_op(i: nat) -> (Seq<char>, Seq<nat>) {
    if i < 3 {
        ("coral/input"@, seq![i])
    } else if i == 3 {
        ("coral/weight"@, seq![0, 4])
    } else if i == 4 {
        ("coral/lookup"@, seq![1, 2, 2])
    } else {
        ("coral/sample"@, seq![2])
    }
}

/// The words of the step rule up to the vocabulary.
pub open spec fn rule_words() -> Seq<nat> {
    seq![0, 0, 0, 0, 1, 0, 0, 1, 5, 1, 2, 1, 2, 0, 0, 0, 2]
}

/// The words of the step rule.
pub open spec fn one_words() -> Seq<nat> {
    rule_words() + more_words()
}

/// The deployment's parts, put together.
proof fn lemma_deployment(r: DeploymentData)
    requires
        r.devices@.map_values(|x: DeviceData| x.den()) == one_devices(),
        r.reference_graph.den() == one_graph(),
        cert_den(r.cert@) == one_cert(),
        r.contracts@.map_values(|k: ContractData| k.den()) == one_contracts(),
        r.contracts@.len() == 8,
        r.plans@.len() == 2 && r.plans@[0].den() == load_execution_plan() && r.plans@[1].den()
            == token_execution_plan(),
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
        plans: vec![load_plan(), token_plan()],
    };
    proof {
        lemma_deployment(r);
    }
    r
}

} // verus!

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
//! | 4 | the token's row of the table | 2 | never stored |
//! | 5 | the sampled token | 1 | i64 |
//! | 6 | the token that the step computes on: node 0's, or the sampled token of the step before where only the GPU has it | 1 | never stored |
//!
//! Plan 0 loads the table, plan 1 runs one token row a record. Buffer 0 is the table in both. Each
//! function says which value of `deploy` its data denotes, up to the whole: `deployment` returns
//! data that denotes `one_d()`.
pub(crate) use crate::data::{
    BLOCK, Four, GPU, HOST, I64, LOAD_PLAN, LOGITS, OUTBOX, PICKED, READER, SLOT, SOURCE, TABLE,
    TABLE_BYTES, U32, ValuePlace, aff, back_binding, client_binding, client_values, copy_args,
    copy_event, copy_out, devices, digest, eight, flat_cell, lin, linear_one_term,
    linear_two_terms, logits_at, look_digest, node, of_load, of_row, one_thread, op_node,
    pick_binding, pick_digest, pick_out, picked_at, pointer, position_at, read_binding, read_out,
    reads, row, row_binding, rows, settings_at, six, table_at, table_binding, take_in,
    three_pointers, token_at, unit, upload_in,
};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::data::{
    args_denotation, graph_nodes, lemma_all_mean, lemma_one_by_one, lemma_path_forward,
    lemma_path_forward_one, lemma_path_to, lemma_token_order, names_denotation, nodes_denotation,
    peer_denotation, row_is,
};
#[cfg(verus_keep_ghost)]
use {
    coral_graph_ir::plugin::op::attr_words, coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*, coral_spec::model::graph::*,
    coral_spec::execution::memory::*, super::deploy::*, vstd::view::View as _,
};
use super::feed::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::model::{LeafCodecData, ModelData, WeightSourceData};
pub use super::plan_parts::*;
pub use super::plan_parts::{port, stores_assert}; // the core has functions of the same names
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Numbers
/// The bytes of a row's block: the position at 0, the token at 8, the settings at 12, and the
/// feed's two words at 40.
pub const BLOCK_BYTES: u64 = 48;

// ---------------------------------------------------------------- Contracts
/// The host's fill of the slot, `words` words of 4 bytes.
fn fill_event(words: i64) -> (r: EventData)
    requires
        0 <= words <= 12,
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
        0 <= words <= 12,
    ensures
        r.den() == upload(to as nat, words as int),
{
    copy_event(
        launch(1, GPU, digest(0xc0), Some(HOST), copy_args(SLOT, to, 4 * words)),
        block(SLOT, words, false),
        block(to, words, true),
    )
}

/// Four pointer arguments, to the starts of buffers `a` to `d`.
fn four_pointers(a: u64, b: u64, c: u64, d: u64) -> (r: Vec<ArgData>)
    ensures
        args_denotation(r@) == seq![
            start_of(a as nat),
            start_of(b as nat),
            start_of(c as nat),
            start_of(d as nat),
        ],
{
    let r = vec![pointer(a), pointer(b), pointer(c), pointer(d)];
    proof {
        assert(args_denotation(r@) =~= seq![
            start_of(a as nat),
            start_of(b as nat),
            start_of(c as nat),
            start_of(d as nat),
        ]);
    }
    r
}

/// A kernel's event: one launch on the GPU, of one thread, that reads the views `reads` and writes
/// one. It relies on `more` beside its rows' bounds.
fn run_kernel(
    kernel: u64,
    digest: Vec<u8>,
    args: Vec<ArgData>,
    reads: Vec<ViewData>,
    write: ViewData,
    more: Vec<AssertData>,
) -> (r: EventData)
    ensures
        r.den() == (AtomicEvent {
            int_pre: seq![rows_bounded(1, -1), rows_bounded(-1, 1)] + asserts_den(more@),
            ..kernel_event(
                kernel as nat,
                digest@,
                args_denotation(args@),
                views_den(reads@),
                write.den(),
            )
        }),
{
    let ghost e = AtomicEvent {
        int_pre: seq![rows_bounded(1, -1), rows_bounded(-1, 1)] + asserts_den(more@),
        ..kernel_event(
            kernel as nat,
            digest@,
            args_denotation(args@),
            views_den(reads@),
            write.den(),
        )
    };
    let mut more = more;
    let mut int_pre = vec![row_bound(1, -1), row_bound(-1, 1)];
    let ghost (two, rest) = (int_pre@, more@);
    int_pre.append(&mut more);
    proof {
        assert(asserts_den(int_pre@) =~= seq![rows_bounded(1, -1), rows_bounded(-1, 1)]
            + asserts_den(rest));
    }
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
        int_pre,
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

/// The lookup's call: it reads the table, the block and the kept output.
fn look_call() -> (r: EventData)
    ensures
        r.den() == look_event(),
{
    let reads = vec![block(TABLE, 4, false), block(BLOCK, 12, false), build_kept_entry_view()];
    proof {
        assert(views_den(reads@) =~= seq![
            block_view(0, 4, 4, 0, false),
            block_view(3, 12, 4, 0, false),
            kept_entry_view(),
        ]);
    }
    run_kernel(
        2,
        look_digest(),
        four_pointers(TABLE, BLOCK, LOGITS, PICKED),
        reads,
        block(LOGITS, 2, true),
        relied(),
    )
}

/// The first kernel: the word that the step computes on, and that token's row of the table.
fn look() -> (r: ContractData)
    ensures
        r.den() == look_contract(),
{
    let event = look_call();
    let r = ContractData {
        events: vec![event],
        items: aff(rows()),
        inputs: vec![port(&token_at(BLOCK), rows()), port(&table_at(TABLE), rows()), port_kept()],
        body:
            vec![
            BodyNodeData { op: 6, args: vec![OperandData::Input(0), OperandData::Input(2)], len: aff(lin(1)) },
            BodyNodeData { op: 4, args: vec![OperandData::Body(0), OperandData::Input(1)], len: aff(lin(2)) },
        ],
        outputs:
            vec![OutputData { view: stored(&logits_at(LOGITS), rows(), true), source: OperandData::Body(1), live: vec![], pin: None }],
    };
    proof {
        reveal(ContractData::den);
        let k = look_contract();
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body[0].args =~= k.body[0].args && r.den().body[1].args =~= k.body[1].args);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs[0].live =~= k.outputs[0].live);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

/// The cell of the value at `p`.
pub(crate) fn cell_at(p: &ValuePlace) -> (r: CellData)
    requires
        p.width <= 8,
    ensures
        r.den() == value_cell(*p),
{
    if p.stride != 0 && p.count == 1 {
        let at = linear_one_term(p.first, p.stride, VarData::Dim(0));
        CellData { buffer: BufferIx(p.buffer), offset: aff(at), width: p.width }
    } else {
        crate::data::cell_at(p)
    }
}

/// The second kernel: the sampler over that row.
fn pick() -> (r: ContractData)
    ensures
        r.den() == pick_contract(),
{
    let reads = vec![block(LOGITS, 2, false), block(BLOCK, 12, false)];
    let more: Vec<AssertData> = vec![];
    proof {
        assert(views_den(reads@) =~= seq![
            block_view(6, 2, 4, 0, false),
            block_view(3, 12, 4, 0, false),
        ]);
        assert(asserts_den(more@) =~= Seq::empty());
        assert(seq![rows_bounded(1, -1), rows_bounded(-1, 1)] + Seq::<MemAssert>::empty() =~= seq![
            rows_bounded(1, -1),
            rows_bounded(-1, 1),
        ]);
    }
    let event = run_kernel(
        4,
        pick_digest(),
        three_pointers(LOGITS, BLOCK, PICKED),
        reads,
        flat(PICKED, 1, 8, I64, true),
        more,
    );
    let event = states_also(event, token_said());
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
/// The lookup's names.
fn look_binding() -> (r: BindingData)
    ensures
        r.den() == look_names(),
{
    let r = row_binding(
        vec![node(6), node(4)],
        vec![of_row(0), of_load(3), of_kept()],
        vec![of_row(4)],
    );
    proof {
        assert(r.den().body_nodes =~= seq![node_id(6), node_id(4)]);
        assert(r.den().inputs =~= seq![
            row_name(0),
            load_name(3),
            kept_name(of_word(num(0), 1, 11)),
        ]);
        assert(r.den().outputs =~= seq![row_name(4)]);
    }
    r
}

/// One allocation of `bytes` bytes on `device`.
pub fn alloc(device: u64, bytes: u64) -> (r: AllocData)
    requires
        bytes <= 48,
    ensures
        r.den() == alloc_of(device as nat, bytes as int),
{
    let r = AllocData { device, tiles: vec![lin(bytes as i64)] };
    proof {
        assert(r.den().tiles =~= seq![num(bytes as int)]);
    }
    r
}

/// The load plan's memory: table, slot, source, and the block and the kept token, which it does not
/// touch.
pub(crate) fn load_frame() -> (r: FrameData)
    ensures
        r.den() == load_execution_plan().frame,
{
    let r = FrameData {
        params: vec![],
        allocs:
            vec![alloc(GPU, TABLE_BYTES), alloc(HOST, TABLE_BYTES), alloc(HOST, TABLE_BYTES), alloc(GPU, BLOCK_BYTES), alloc(GPU, 8)],
        buffers: vec![whole(0), whole(1), whole(2), whole(3), whole(4)],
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

/// The token plan's memory: table, slot, inbox, block, sampled token, outbox, logits. Its
/// parameters are the row count and how many outputs the last record left.
fn token_frame() -> (r: FrameData)
    ensures
        r.den() == token_execution_plan().frame,
{
    let r = FrameData {
        params: vec![(1, 1), (0, 1)],
        allocs:
            vec![
            alloc(GPU, TABLE_BYTES),
            alloc(HOST, BLOCK_BYTES),
            alloc(HOST, BLOCK_BYTES),
            alloc(GPU, BLOCK_BYTES),
            alloc(GPU, 8),
            alloc(READER, 8),
            alloc(GPU, 8),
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

/// Unit 2: the lookup. Four of its integer facts are of the arguments, and six of the block's last
/// two words, from the upload.
pub(crate) fn look_up() -> (r: UnitData)
    ensures
        r.den() == unit_of_contract(4, look_names(), 0) && r.stream.0 == 0 && r.waits@.len() == 0,
{
    unit(4, look_binding(), 0, vec![], sources())
}

/// What a token record finds in its inbox: the row's position, token and settings.
fn inbox_entry() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == seq![
            states(position_place(2), row_count(), row_name(1)),
            states(token_place(2), row_count(), row_name(0)),
            states(settings_place(2), row_count(), row_name(2)),
        ],
{
    let r =
        vec![
        stores_assert(&position_at(SOURCE), rows(), of_row(1)),
        stores_assert(&token_at(SOURCE), rows(), of_row(0)),
        stores_assert(&settings_at(SOURCE), rows(), of_row(2)),
    ];
    proof {
        assert(asserts_den(r@) =~= seq![
            states(position_place(2), row_count(), row_name(1)),
            states(token_place(2), row_count(), row_name(0)),
            states(settings_place(2), row_count(), row_name(2)),
        ]);
    }
    r
}

/// What holds before a token record: the table is there, the inbox has the row's client values, and
/// the kept buffer has what the last record left.
fn token_entry() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == token_execution_plan().entry,
{
    let mut r = vec![stores_assert(&table_at(TABLE), lin(1), of_load(3))];
    let mut inbox = inbox_entry();
    let ghost (first, three) = (r@, inbox@);
    r.append(&mut inbox);
    r.push(found());
    proof {
        assert(asserts_den(r@) =~= asserts_den(first) + asserts_den(three) + seq![kept_entry()]);
        assert(asserts_den(first) =~= seq![states(table_place(0), num(1), load_name(3))]);
        assert(asserts_den(r@) =~= token_execution_plan().entry);
    }
    r
}

/// What holds after it: the table is still there, and the outbox and the kept buffer have the
/// sampled token.
fn token_exit() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == token_execution_plan().exit,
{
    let r =
        vec![
        stores_assert(&table_at(TABLE), lin(1), of_load(3)),
        stores_assert(&picked_at(OUTBOX), rows(), of_row(5)),
        stores_assert(&picked_at(PICKED), rows(), of_row(5)),
    ];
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
        exit_srcs: vec![SrcData::Entry(0), SrcData::Entry(0), SrcData::Entry(0)],
        frame: token_frame(),
        captured: Some(vec![]),
        hints: vec![table_hint(), kept_hint()],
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
        op_node(4, vec![reads(6, 0, 0), reads(3, 1, 1)]),
        op_node(5, vec![reads(4, 0, 0), reads(2, 0, 0), reads(1, 0, 0)]),
        op_node(6, vec![reads(0, 0, 0), reads(5, 2, 1)]),
    ];
    proof {
        let ns = graph_nodes(r@);
        assert(ns[0].inputs =~= Seq::empty() && ns[1].inputs =~= Seq::empty() && ns[2].inputs
            =~= Seq::empty() && ns[3].inputs =~= Seq::empty());
        assert(ns[4].inputs =~= one_nodes()[4].inputs);
        assert(ns[5].inputs =~= one_nodes()[5].inputs);
        assert(ns[6].inputs =~= one_nodes()[6].inputs);
        assert(ns =~= one_nodes());
    }
    r
}

/// The graph: edge 0 is a request's chain, edge 1 goes to the load step, edge 2 is the feed's.
/// Stage 0 gives a token, stage 1 only takes one in, stage 2 loads.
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
            OpKindData::Continuous,
        ],
        laws: vec![],
        parts: vec![],
        stages:
            vec![
            StageData { nodes: vec![0, 1, 2, 4, 5, 6], outputs: vec![5] },
            StageData { nodes: vec![0, 1], outputs: vec![] },
            StageData { nodes: vec![3], outputs: vec![] },
        ],
        lens: vec![1, 1, 7, 4, 2, 1, 1],
        padding: PaddingSpecData { pad: None, padded: vec![] },
    };
    proof {
        assert(r.stages@[0].nodes@ =~= seq![0u64, 1, 2, 4, 5, 6] && r.stages@[0].outputs@ =~= seq![
            5u64,
        ]);
        assert(r.stages@[1].nodes@ =~= seq![0u64, 1] && r.stages@[2].nodes@ =~= seq![3u64]);
        assert(r.lens@ =~= seq![1u64, 1, 7, 4, 2, 1, 1]);
        lemma_graph(r);
    }
    r
}

/// The stage of plan data `s` has the nodes that it lists.
proof fn lemma_stage(r: GraphData, s: nat)
    requires
        r.stages@.len() == 3,
        r.stages@[0].nodes@ == seq![0u64, 1, 2, 4, 5, 6],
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
        r.kinds@.len() == 7,
        forall|i: int| 0 <= i < 7 ==> (#[trigger] r.kinds@[i]).den() == one_kinds()[i],
        r.laws@.len() == 0 && r.parts@.len() == 0,
        r.stages@.len() == 3,
        r.stages@[0].nodes@ == seq![0u64, 1, 2, 4, 5, 6] && r.stages@[0].outputs@ == seq![5u64],
        r.stages@[1].nodes@ == seq![0u64, 1] && r.stages@[1].outputs@.len() == 0,
        r.stages@[2].nodes@ == seq![3u64] && r.stages@[2].outputs@.len() == 0,
        r.lens@ == seq![1u64, 1, 7, 4, 2, 1, 1],
        r.padding.pad is None && r.padding.padded@.len() == 0,
    ensures
        r.den() == one_graph(),
{
    reveal(GraphData::den);
    let (a, g) = (r.den(), one_graph());
    assert(r.nodes@.len() == graph_nodes(r.nodes@).len());
    assert forall|i: int| 0 <= i < 7 implies (#[trigger] r.nodes@[i]).den() == one_nodes()[i] by {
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

/// The meaning of each op, by its number.
pub fn ops() -> (r: Vec<RegisteredSpec>)
    ensures
        r@.len() == 7 && forall|i: int| 0 <= i < 7 ==> row_is(#[trigger] r@[i], one_op(i as nat)),
{
    let r =
        vec![
        row("coral/input", vec![0]),
        row("coral/input", vec![1]),
        row("coral/input", vec![2]),
        row("coral/weight", vec![0, 4]),
        row("coral/lookup", vec![1, 2, 2]),
        row("coral/sample", vec![2]),
        row("coral/feed-word", vec![2]),
    ];
    proof {
        assert forall|i: int| 0 <= i < 7 implies row_is(#[trigger] r@[i], one_op(i as nat)) by {
            assert(attr_words(r@[i].attributes@) =~= one_op(i as nat).1);
        }
    }
    r
}

/// The step rule, `coral/sample-one` over two tokens: the chain edge is 0; the input is node 0, of
/// stage 1 or, last, 0; each token is fed to the next step; the output is node 5, the position node
/// 1, the settings node 2; the load edge 1 and its stage 2; the feed edge 2, over which node 6
/// takes the last step's token.
pub fn decode() -> (r: Vec<RegisteredSpec>)
    ensures
        r@.len() == 1 && row_is(r@[0], ("coral/sample-one"@, one_words())),
{
    let r = vec![row("coral/sample-one", vec![0, 0, 0, 0, 1, 0, 0, 1, 5, 1, 2, 1, 2, 1, 2, 6, 2])];
    proof {
        assert(attr_words(r@[0].attributes@) =~= one_words());
    }
    r
}

/// Seven rewrites that change nothing.
fn unchanged() -> (r: Vec<RewriteData>)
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
        r.2.den() == client_contract(block_fill(), 2, 1) && r.3.den() == client_contract(
            block_upload(),
            1,
            3,
        ),
{
    let none: Vec<AssertData> = vec![];
    proof {
        assert(asserts_den(none@) + copied_words(1, 2, 12) =~= copied_words(1, 2, 12));
    }
    (
        table_copy(fill_event(4), SOURCE, SLOT),
        table_copy(upload_event(TABLE, 4), SLOT, TABLE),
        client_copy(states_also(fill_event(12), and_copied(none, SLOT, SOURCE, 12)), SOURCE, SLOT),
        client_copy(
            states_also(upload_event(BLOCK, 12), and_copied(facts(), BLOCK, SLOT, 12)),
            SLOT,
            BLOCK,
        ),
    )
}

/// The contracts, by number.
fn contracts() -> (r: Vec<ContractData>)
    ensures
        r@.map_values(|k: ContractData| k.den()) == one_contracts(),
        r@.len() == 8,
{
    let (k0, k1, k2, k3) = to_gpu();
    let (k4, k5, k6, k7) = (look(), pick(), copy_back(), host_read());
    let r = eight((k0, k1, k2, k3), (k4, k5, k6, k7));
    proof {
        lemma_contract_list();
        lemma_all_mean(r@, one_contracts());
    }
    r
}

/// The op rows, the format rows and the decode row of `p`.
pub open spec fn rows_right(p: PolicyData) -> bool {
    &&& p.ops@.len() == 7 && forall|i: int|
        0 <= i < 7 ==> row_is(#[trigger] p.ops@[i], one_op(i as nat))
    &&& p.codecs@.len() == 2 && row_is(p.codecs@[0], ("coral/u32"@, Seq::empty())) && row_is(
        p.codecs@[1],
        ("coral/i64"@, Seq::empty()),
    )
    &&& p.decode@.len() == 1 && row_is(p.decode@[0], ("coral/sample-one"@, one_words()))
}

/// The id and the words of op `i`.
pub open spec fn one_op(i: nat) -> (Seq<char>, Seq<nat>) {
    if i < 3 {
        ("coral/input"@, seq![i])
    } else if i == 3 {
        ("coral/weight"@, seq![0, 4])
    } else if i == 4 {
        ("coral/lookup"@, seq![1, 2, 2])
    } else if i == 5 {
        ("coral/sample"@, seq![2])
    } else {
        ("coral/feed-word"@, seq![2])
    }
}

/// The words of the step rule.
pub open spec fn one_words() -> Seq<nat> {
    seq![0, 0, 0, 0, 1, 0, 0, 1, 5, 1, 2, 1, 2, 1, 2, 6, 2]
}

/// Plan data whose parts mean those of `d`, which has the contracts `cs` and the plans `a` and `b`,
/// means `d`.
proof fn lemma_put_together(
    r: DeploymentData,
    d: Deployment,
    cs: Seq<KernelContract>,
    a: ExecutionPlan,
    b: ExecutionPlan,
)
    requires
        r.devices@.map_values(|x: DeviceData| x.den()) == d.devices && r.reference_graph.den()
            == d.reference_graph && cert_den(r.cert@) == d.cert,
        r.contracts@.map_values(|k: ContractData| k.den()) == cs && r.contracts@.len() == 8,
        d.contracts == IMap::new(|c: ContractId| c.0 < 8, |c: ContractId| cs[c.0 as int]),
        r.plans@.len() == 2 && r.plans@[0].den() == a && r.plans@[1].den() == b && d.plans == seq![
            a,
            b,
        ],
    ensures
        r.den() == d,
{
    let ks = r.contracts@.map_values(|k: ContractData| k.den());
    assert forall|i: int| 0 <= i < 8 implies (#[trigger] r.contracts@[i]).den() == cs[i] by {
        assert(ks[i] == r.contracts@[i].den());
    }
    assert(r.den().contracts =~= d.contracts);
    assert(r.den().plans =~= d.plans);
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
        lemma_put_together(
            r,
            one_d(),
            one_contracts(),
            load_execution_plan(),
            token_execution_plan(),
        );
    }
    r
}

} // verus!

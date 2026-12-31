//! **The parts of the plan data that are the same wherever a step's word comes from**: the copies
//! of the table and of a record's block, the host's read, the load's plan, and what the model asks.
//! One text for each example whose `data` says how long a block is and what the lookup reads.
use super::data::*;
use super::plan_numbers::{ROWS_PARAM, TABLE_SOURCE};
use super::size::*;
#[cfg(verus_keep_ghost)]
use {
    coral_graph_ir::plugin::op::attr_words, coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*, coral_spec::model::graph::*,
    coral_spec::execution::memory::*, super::deploy::*, vstd::view::View as _,
};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::model::{LeafCodecData, ModelData, CheckpointTensorData, WeightSourceData};
use vstd::prelude::*;

verus! {

/// The first `count` numbers of `width` bytes of `buffer`, as one block; written when `write`.
pub fn flat(buffer: u64, count: i64, width: u64, codec: u64, write: bool) -> (r: ViewData)
    requires
        width <= 8,
    ensures
        r.den() == block_view(buffer as nat, count as int, width as nat, codec as nat, write),
{
    let units = if write {
        vec![flat_cell(buffer, width)]
    } else {
        vec![]
    };
    let r = ViewData {
        rank: 1,
        bounds: vec![lin(count)],
        guards: vec![],
        cells: vec![flat_cell(buffer, width)],
        write_units: units,
        codec,
        lane: lin(0),
    };
    proof {
        reveal(ViewData::den);
        let v = block_view(buffer as nat, count as int, width as nat, codec as nat, write);
        assert(r.den().bounds =~= v.bounds);
        assert(r.den().guards =~= v.guards);
        assert(r.den().cells =~= v.cells);
        assert(r.den().write_units =~= v.write_units);
    }
    r
}

/// The first `words` words of 4 bytes of `buffer`, as one block.
pub fn block(buffer: u64, words: i64, write: bool) -> (r: ViewData)
    ensures
        r.den() == block_view(buffer as nat, words as int, 4, 0, write),
{
    flat(buffer, words, 4, U32, write)
}

/// The value at `p` for each of `items` items, one member an item; written when `write`.
pub fn stored(p: &ValuePlace, items: LinearData, write: bool) -> (r: ViewData)
    requires
        p.width <= 8,
    ensures
        r.den() == value_view(*p, items.den(), write),
{
    let units = if write {
        vec![cell_at(p)]
    } else {
        vec![]
    };
    let r = ViewData {
        rank: 3,
        bounds: vec![items, lin(1), lin(p.count)],
        guards: vec![],
        cells: vec![cell_at(p)],
        write_units: units,
        codec: p.codec,
        lane: lin(0),
    };
    proof {
        reveal(ViewData::den);
        let v = value_view(*p, items.den(), write);
        assert(r.den().bounds =~= v.bounds);
        assert(r.den().guards =~= v.guards);
        assert(r.den().cells =~= v.cells);
        assert(r.den().write_units =~= v.write_units);
    }
    r
}

/// The value at `p` for each of `items` items is `target`.
pub fn stores_assert(p: &ValuePlace, items: LinearData, target: TargetData) -> (r: AssertData)
    requires
        p.width <= 8,
    ensures
        r.den() == states(*p, items.den(), target.den()),
{
    let r = AssertData::Stores { view: stored(p, items, false), target };
    proof {
        reveal(AssertData::den);
    }
    r
}

/// The port that reads the value at `p`.
pub fn port(p: &ValuePlace, items: LinearData) -> (r: PortData)
    requires
        p.width <= 8,
    ensures
        r.den() == port_at(*p, items.den()),
{
    let r = PortData {
        view: stored(p, items, false),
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

/// What a copy leaves at `p`: its port `from`, moved. The event's write says which bytes are
/// written.
pub fn copied(p: &ValuePlace, items: LinearData, from: u64) -> (r: OutputData)
    requires
        p.width <= 8,
    ensures
        r.den() == copy_of(*p, items.den(), from as nat),
{
    let r = OutputData {
        view: stored(p, items, false),
        source: OperandData::Input(from),
        live: vec![],
        pin: None,
    };
    proof {
        assert(r.den().live =~= Seq::empty());
    }
    r
}

/// A launch of `kernel` on row `device`, without a shape.
pub fn launch(
    kernel: u64,
    device: u64,
    digest: Vec<u8>,
    peer: Option<u64>,
    args: Vec<ArgData>,
) -> (r: LaunchData)
    ensures
        r.den() == bare_launch(
            kernel as nat,
            device as nat,
            digest@,
            peer_denotation(peer),
            args_denotation(args@),
        ),
{
    let r = LaunchData {
        kernel,
        rank: 0,
        device,
        digest,
        grid: vec![],
        block: vec![],
        peer,
        comm: None,
        args,
    };
    proof {
        reveal(LaunchData::den);
        assert(r.den().grid =~= Seq::empty());
        assert(r.den().block =~= Seq::empty());
    }
    r
}

/// One copy of the table from buffer `from` to `to`.
pub(crate) fn table_copy(event: EventData, from: u64, to: u64) -> (r: ContractData)
    ensures
        r.den() == table_contract(event.den(), from, to),
{
    let r = ContractData {
        events: vec![event],
        items: aff(lin(1)),
        inputs: vec![port(&table_at(from), lin(1))],
        body: vec![],
        outputs: vec![copied(&table_at(to), lin(1), 0)],
    };
    proof {
        reveal(ContractData::den);
        let k = table_contract(event.den(), from, to);
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

/// One copy of a record's client values from buffer `from` to `to`: position, token, settings.
pub fn client_copy(event: EventData, from: u64, to: u64) -> (r: ContractData)
    ensures
        r.den() == client_contract(event.den(), from, to),
{
    let r = ContractData {
        events: vec![event],
        items: aff(rows()),
        inputs:
            vec![port(&position_at(from), rows()), port(&token_at(from), rows()), port(&settings_at(from), rows())],
        body: vec![],
        outputs:
            vec![copied(&position_at(to), rows(), 0), copied(&token_at(to), rows(), 1), copied(&settings_at(to), rows(), 2)],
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

/// What the kernel relies on: `c + k * rows` is at least 0. Two such facts say the smallest and the
/// largest record.
pub fn row_bound(c: i64, k: i64) -> (r: AssertData)
    ensures
        r.den() == rows_bounded(c as int, k as int),
{
    let r = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(linear_one_term(c, k, VarData::Param(ParamIx(ROWS_PARAM)))),
    };
    proof {
        reveal(AssertData::den);
        assert(r.den()->AllHold_bounds =~= Seq::empty());
        assert(r.den()->AllHold_guards =~= Seq::empty());
    }
    r
}

/// A kernel of one op, `op` over all of its ports, whose value lies at `to`, `len` numbers long.
pub(crate) fn one_op_kernel(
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

/// The GPU's copy of the sampled token to the reading host.
pub(crate) fn copy_back() -> (r: ContractData)
    ensures
        r.den() == back_contract(),
{
    let r = ContractData {
        events:
            vec![
            copy_event(
                launch(1, GPU, digest(0xc0), Some(READER), copy_args(PICKED, OUTBOX, 8 * ROWS)),
                flat(PICKED, ROWS, 8, I64, false),
                flat(OUTBOX, ROWS, 8, I64, true),
            ),
        ],
        items: aff(rows()),
        inputs: vec![port(&picked_at(PICKED), rows())],
        body: vec![],
        outputs: vec![copied(&picked_at(OUTBOX), rows(), 0)],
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

/// The reading host's read of the outbox.
pub(crate) fn host_read() -> (r: ContractData)
    ensures
        r.den() == read_contract(),
{
    let r = ContractData {
        events:
            vec![
            EventData {
                launches: vec![launch(3, READER, digest(0xc2), None, vec![])],
                preds: vec![],
                reads: vec![flat(OUTBOX, ROWS, 8, I64, false)],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            },
        ],
        items: aff(lin(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        let k = read_contract();
        let e = r.den().events[0];
        assert(e.launches[0].slots =~= k.events[0].launches[0].slots) by {
            reveal(LaunchData::den);
        }
        assert(e.launches =~= k.events[0].launches);
        assert(e.preds =~= k.events[0].preds);
        assert(e.reads =~= k.events[0].reads);
        assert(e.writes =~= k.events[0].writes);
        assert(e.int_pre =~= k.events[0].int_pre);
        assert(e.int_post =~= k.events[0].int_post);
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

/// A buffer that is allocation `alloc`, whole.
pub fn whole(alloc: u64) -> (r: BufferData)
    ensures
        r == (BufferData { alloc, first: 0, count: 1 }),
{
    BufferData { alloc, first: 0, count: 1 }
}

/// Plan 0: the host fills the slot with the table, and the GPU copies it.
pub(crate) fn load_plan() -> (r: PlanData)
    ensures
        r.den() == load_execution_plan(),
{
    let r = PlanData {
        units:
            vec![unit(0, table_binding(), 1, vec![], vec![]), unit(1, table_binding(), 0, vec![UnitIx(0)], vec![])],
        streams: 2,
        entry: vec![stores_assert(&table_at(TABLE_SOURCE), lin(1), of_load(3))],
        exit: vec![stores_assert(&table_at(TABLE), lin(1), of_load(3))],
        exit_srcs: vec![SrcData::Entry(0)],
        frame: load_frame(),
        captured: None,
        hints: vec![],
    };
    proof {
        let g = load_execution_plan();
        let us = r.units@;
        assert(us[1].waits@[0].0 == 0);
        assert(waits_back(us)) by {
            reveal(waits_back);
        }
        assert(direct(us, 0, 1)) by {
            reveal(waits_for);
        }
        lemma_one_by_one(us);
        reveal(PlanData::den);
        assert(r.den().units =~= g.units);
        assert(r.den().sync =~= g.sync);
        assert(r.den().entry =~= g.entry);
        assert(r.den().exit =~= g.exit);
    }
    r
}

/// The kernel's read of the table for row `t` is the one item that the load stored: coordinate 0
/// there is 0, the others are the read's own. A plan's meaning does not read it.
pub(crate) fn table_hint() -> ProofHint {
    let hints =
        vec![
        MultipliersData { pairs: vec![] },
        MultipliersData { pairs: vec![] },
        MultipliersData { pairs: vec![(1, 2)] },
        MultipliersData { pairs: vec![(1, 3)] },
        MultipliersData { pairs: vec![(1, 4)] },
        MultipliersData { pairs: vec![(1, 5)] },
    ];
    let sig =
        vec![lin(0), linear_one_term(0, 1, VarData::Dim(1)), linear_one_term(0, 1, VarData::Dim(2))];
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

/// The token plan's units.
pub(crate) fn token_units() -> (r: Vec<UnitData>)
    ensures
        r@.map_values(|u: UnitData| u.den()) == token_steps() && r@.len() == 6 && waits_back(r@)
            && forall|v: nat| 0 < v < 6 ==> #[trigger] direct(r@, (v - 1) as nat, v),
{
    let (u0, u1, u2) = (take_in(), upload_in(), look_up());
    let (u3, u4, u5) = (pick_out(), copy_out(), read_out());
    proof {
        lemma_token_steps(u0, u1, u2, u3, u4, u5);
        lemma_token_order(seq![u0, u1, u2, u3, u4, u5]);
    }
    six(u0, u1, u2, u3, u4, u5)
}

/// The six units, in order, are the token plan's.
pub(crate) proof fn lemma_token_steps(
    u0: UnitData,
    u1: UnitData,
    u2: UnitData,
    u3: UnitData,
    u4: UnitData,
    u5: UnitData,
)
    requires
        u0.den() == unit_of_contract(2, client_names(), 1),
        u1.den() == unit_of_contract(3, client_names(), 0),
        u2.den() == unit_of_contract(4, look_names(), 0),
        u3.den() == unit_of_contract(5, pick_names(), 0),
        u4.den() == unit_of_contract(6, back_names(), 0),
        u5.den() == unit_of_contract(7, read_names(), 2),
    ensures
        seq![u0, u1, u2, u3, u4, u5].map_values(|u: UnitData| u.den()) == token_steps(),
{
    assert(seq![u0, u1, u2, u3, u4, u5].map_values(|u: UnitData| u.den()) =~= token_steps());
}

/// Tables without a law name none.
pub(crate) proof fn lemma_no_laws(ns: Seq<NodeData>, laws: Seq<LawUseData>, parts: Seq<PartUseData>)
    requires
        laws.len() == 0 && parts.len() == 0,
    ensures
        laws_den(laws, parts, ns) == one_graph().laws,
{
    reveal(laws_den);
    let (a, b) = (laws_den(laws, parts, ns), one_graph().laws);
    assert(a.apply =~= b.apply);
    assert(a.partition =~= b.partition);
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
                tensors: vec![CheckpointTensorData { name: "table".to_string(), shape: vec![2, 2] }],
                dtype: "U32".to_string(),
                codec: row("coral/u32", vec![]),
                scales: None,
            },
        ],
        leaves:
            vec![
            LeafCodecData { node: NodeIx(0), codec: row("coral/u32", vec![]) },
            LeafCodecData { node: NodeIx(1), codec: row("coral/i64", vec![]) },
            LeafCodecData { node: NodeIx(2), codec: row("coral/u32", vec![]) },
            LeafCodecData { node: NodeIx(5), codec: row("coral/i64", vec![]) },
        ],
    }
}

/// The policy's rows.
pub(crate) fn policy() -> (r: PolicyData)
    ensures
        rows_right(r),
{
    let r = PolicyData {
        ops: ops(),
        codecs: vec![row("coral/u32", vec![]), row("coral/i64", vec![])],
        decode: decode(),
        laws: vec![],
        parts: vec![],
    };
    proof {
        assert(attr_words(r.codecs@[0].attributes@) =~= Seq::empty() && attr_words(
            r.codecs@[1].attributes@,
        ) =~= Seq::empty());
    }
    r
}

} // verus!

//! **The deployment as plan data** (`deployment`), and the model that it is compared with
//! (`model`): the values of `plans` and `model`, as vectors that the plan verifier and the
//! session's startup read. Its contracts are in `parts`. `deployment` proves which value its data
//! denotes; `model` proves nothing of its own: the plan verifier compares it with the deployment
//! (`model_matches`, in `opens::startup_is`).
use super::parts::*;
#[cfg(verus_keep_ghost)]
use {
    crate::model::*, crate::rule_from_list::*, coral_decode_rules::block::graph::*,
    coral_graph_ir::plugin::list::Named, coral_graph_ir::plugin::op::attr_words,
    coral_spec::execution::plan_verifier::*, coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*, coral_spec::model::graph::*, coral_spec::optimization::rewrite::*,
    coral_spec::execution::memory::*, vstd::view::View as _,
};
use crate::plans::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::model::{LeafCodecData, ModelData, CheckpointTensorData, WeightSourceData};
use coral_spec::execution::memory::MemAssert;
use vstd::prelude::*;

verus! {

/// The plan that loads the weight.
pub const LOAD_PLAN: usize = 2;

// ---------------------------------------------------------------- Units
/// The value that `view` names is `target`.
fn stores_assert(view: ViewData, target: TargetData) -> (r: AssertData)
    ensures
        r.den() == (MemAssert::Stores { view: view.den(), target: target.den() }),
{
    let r = AssertData::Stores { view, target };
    proof {
        reveal(AssertData::den);
    }
    r
}

/// The binding of a copy of the value `target`, whose items the key `(g, x)` names.
fn copy_names(from: TargetData, to: TargetData, g: i64, x: LinearData, t: Ghost<MemAssert>) -> (r:
    BindingData)
    requires
        from.den() == t@->Stores_target && to.den() == t@->Stores_target,
    ensures
        r.den() == copy_binding(t@, g as int, x.den()),
{
    let r = BindingData {
        body_nodes: vec![],
        item_group: no_words(number(g)),
        item_index: no_words(x),
        inputs: vec![from],
        outputs: vec![to],
    };
    proof {
        let b = copy_binding(t@, g as int, x.den());
        assert(r.den().body_nodes =~= b.body_nodes);
        assert(r.den().inputs =~= b.inputs);
        assert(r.den().outputs =~= b.outputs);
    }
    r
}

/// The names of a round.
fn round_names() -> (r: BindingData)
    ensures
        r.den() == round_binding(),
{
    let at = |n: u64| -> (r: NodeIdData)
        ensures
            r.den() == node(n as nat),
        { NodeIdData { base: NodeIx(n), sub: 0 } };
    let r = BindingData {
        body_nodes: vec![at(1), at(3), at(4)],
        item_group: no_words(number(-2)),
        item_index: no_words(coord(0)),
        inputs: vec![prompt_name(), before_name(), weight_name()],
        outputs: vec![block_name()],
    };
    proof {
        let b = round_binding();
        assert(prompt_fact(1, BlockPart::RequestPart)->Stores_target == r.inputs@[0].den());
        assert(weight_fact(0, par(p_rows()))->Stores_target == r.inputs@[2].den());
        assert(block_fact(2, BlockPart::RequestPart)->Stores_target == r.outputs@[0].den());
        assert(r.den().body_nodes =~= b.body_nodes);
        assert(r.den().inputs =~= b.inputs);
        assert(r.den().outputs =~= b.outputs);
    }
    r
}

/// The host's read gives no names.
fn read_names() -> (r: BindingData)
    ensures
        r.den() == read_binding(),
{
    let r = BindingData {
        body_nodes: vec![],
        item_group: no_words(number(0)),
        item_index: no_words(number(0)),
        inputs: vec![],
        outputs: vec![],
    };
    proof {
        let b = read_binding();
        assert(r.den().body_nodes =~= b.body_nodes);
        assert(r.den().inputs =~= b.inputs);
        assert(r.den().outputs =~= b.outputs);
    }
    r
}

/// A unit of contract `c` on `stream` that waits for `waits`; `srcs` say where each integer fact
/// that it asks for comes from.
fn unit(c: u64, binding: BindingData, stream: u64, waits: Vec<UnitIx>, srcs: Vec<SrcData>) -> (r:
    UnitData)
    ensures
        r.den() == (Unit {
            contract: ContractId(c as nat),
            binding: binding.den(),
            stream: stream as nat,
        }),
        r.stream.0 == stream && r.waits@ == waits@,
{
    UnitData {
        contract: ContractIx(c),
        binding,
        stream: StreamIx(stream),
        waits,
        int_srcs: vec![EventFactSourcesData { srcs }],
    }
}

// ---------------------------------------------------------------- Order
/// Units that each come right after the one before, and wait only for earlier ones, run one by one.
proof fn lemma_one_by_one(us: Seq<UnitData>)
    requires
        waits_back(us),
        us.len() <= 3,
        forall|v: nat| 0 < v < us.len() ==> #[trigger] direct(us, (v - 1) as nat, v),
    ensures
        forall|u: nat, v: nat| #[trigger] sync_den(us).contains((u, v)) <==> u < v < us.len(),
{
    assert forall|u: nat, v: nat| #[trigger] ordered(us, u, v) <==> u < v < us.len() by {
        if ordered(us, u, v) {
            reveal(ordered);
            let n = choose|n: nat| #[trigger] path(us, u, v, n);
            lemma_path_forward(us, u, v, n);
        }
        assert forall|w: nat| 0 < w < us.len() implies #[trigger] ordered(
            us,
            (w - 1) as nat,
            w,
        ) by {
            reveal(ordered);
            reveal(path);
            assert(direct(us, (w - 1) as nat, w));
            assert(path(us, (w - 1) as nat, w, 0));
        }
        if u < v < us.len() {
            assert(ordered(us, ((u + 1) - 1) as nat, u + 1));
            if v == u + 2 {
                assert(ordered(us, (v - 1) as nat, v));
                lemma_ordered_trans(us, u, u + 1, v);
            }
        }
    }
}

// ---------------------------------------------------------------- Frames
/// The memory and the parameters of plan `q`.
fn frame(q: u64) -> (r: FrameData)
    requires
        q < 3,
    ensures
        r.den() == frame_at(q as nat),
{
    let one = |device: u64, bytes: i64| -> (r: AllocData)
        ensures
            r.den().device == DeviceId(device as nat) && r.den().tiles =~= seq![num(bytes as int)],
        {
            let r = AllocData { device, tiles: vec![number(bytes)] };
            assert(r.den().tiles =~= seq![num(bytes as int)]);
            r
        };
    let mut allocs = vec![one(1, 24), one(1, 256), one(1, 256)];
    let all = |alloc: u64| -> (r: BufferData)
        ensures
            r == (BufferData { alloc, first: 0, count: 1 }),
        { BufferData { alloc, first: 0, count: 1 } };
    let mut buffers = vec![all(0), all(1), all(2), all(3)];
    let params = if q == 0 {
        vec![(1, 1), (1, 1), (0, 0), (0, 0)]
    } else if q == 1 {
        vec![(1, 1), (1, 1), (0, 1), (0, 0)]
    } else {
        vec![(1, 1)]
    };
    if q == 1 {
        allocs.push(one(2, 8));
    } else {
        let n = if q == 0 {
            4
        } else {
            24
        };
        allocs.push(one(0, n));
        allocs.push(one(0, n));
        buffers.push(all(4));
    }
    let r = FrameData { params, allocs, buffers };
    proof {
        reveal(FrameData::den);
        let f = frame_at(q as nat);
        assert(r.den().params =~= f.params);
        assert(r.den().allocs =~= f.allocs);
        assert(r.den().buffers =~= f.buffers);
    }
    r
}

// ---------------------------------------------------------------- Plans
/// The units of plan 0: the fill of the staging slot, and the upload.
fn input_units() -> (r: Vec<UnitData>)
    ensures
        r@.map_values(|u: UnitData| u.den()) == input_plan().units,
        forall|u: nat, v: nat| #[trigger] sync_den(r@).contains((u, v)) <==> u < v < 2,
{
    let whole = BlockPart::Whole;
    let fill = copy_names(prompt_name(), prompt_name(), 0, coord(0), Ghost(prompt_fact(3, whole)));
    let upload = copy_names(
        prompt_name(),
        prompt_name(),
        0,
        coord(0),
        Ghost(prompt_fact(4, whole)),
    );
    let r = vec![unit(0, fill, 0, vec![], vec![]), unit(1, upload, 0, vec![], vec![])];
    proof {
        reveal(waits_back);
        lemma_one_by_one(r@);
        assert(r@.map_values(|u: UnitData| u.den()) =~= input_plan().units);
    }
    r
}

/// Plan 0: the prompt into the staging slot, and on to the GPU.
fn input_data() -> (r: PlanData)
    ensures
        r.den() == input_plan(),
{
    let (whole, buffer_part) = (BlockPart::Whole, BlockPart::RequestPart);
    let entry = vec![stores_assert(prompt_in(3, whole), prompt_name())];
    let exit = vec![stores_assert(prompt_in(1, buffer_part), prompt_name())];
    let r = PlanData {
        units: input_units(),
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![SrcData::Entry(0)],
        frame: frame(0),
        captured: None,
        hints: vec![],
    };
    proof {
        reveal(PlanData::den);
        let g = input_plan();
        assert(prompt_fact(3, whole) == r.entry@[0].den());
        assert(prompt_fact(1, buffer_part) == r.exit@[0].den());
        assert(r.den().sync =~= g.sync);
        assert(r.den().entry =~= g.entry);
        assert(r.den().exit =~= g.exit);
    }
    r
}

/// Says of each of the round's eight bounds that it follows from the plan's own ranges. The plan
/// verifier checks that.
fn args_eight() -> Vec<SrcData> {
    vec![SrcData::Args, SrcData::Args, SrcData::Args, SrcData::Args, SrcData::Args, SrcData::Args, SrcData::Args, SrcData::Args]
}

/// The units of a round: the kernel, the copy of its block to the host, the host's read.
fn round_units() -> (r: Vec<UnitData>)
    ensures
        r@.map_values(|u: UnitData| u.den()) == round_plan().units,
        forall|u: nat, v: nat| #[trigger] sync_den(r@).contains((u, v)) <==> u < v < 3,
{
    let kernel = unit(2, round_names(), 0, vec![], args_eight());
    let back = unit(
        3,
        copy_names(
            block_name(),
            block_name(),
            -2,
            coord(0),
            Ghost(block_fact(2, BlockPart::RequestPart)),
        ),
        0,
        vec![],
        vec![],
    );
    let read = unit(4, read_names(), 1, vec![UnitIx(1)], vec![]);
    let r = vec![kernel, back, read];
    proof {
        assert(r@.map_values(|u: UnitData| u.den()) =~= round_plan().units);
        assert(r@[2].waits@[0].0 == 1);
        assert(waits_back(r@)) by {
            reveal(waits_back);
        }
        assert forall|v: nat| 0 < v < 3 implies #[trigger] direct(r@, (v - 1) as nat, v) by {
            reveal(waits_for);
        }
        lemma_one_by_one(r@);
    }
    r
}

/// Plan 1: a round, and its block to the host.
fn round_data() -> (r: PlanData)
    ensures
        r.den() == round_plan(),
{
    let (buffer_part, moved) = (BlockPart::RequestPart, BlockPart::Moved);
    let entry =
        vec![stores_assert(prompt_in(1, buffer_part), prompt_name()), stores_assert(before_in(), before_name()), stores_assert(weight_in(0, param(0)), weight_name())];
    let exit =
        vec![
        stores_assert(prompt_in(1, buffer_part), prompt_name()),
        stores_assert(weight_in(0, param(0)), weight_name()),
        stores_assert(block_in(2, buffer_part, false), block_name()),
        stores_assert(block_in(3, moved, false), block_name()),
    ];
    let exit_srcs =
        vec![SrcData::Entry(0), SrcData::Entry(0), SrcData::Entry(0), SrcData::Entry(0)];
    let r = PlanData {
        units: round_units(),
        streams: 2,
        entry,
        exit,
        exit_srcs,
        frame: frame(1),
        captured: None,
        hints: vec![],
    };
    proof {
        reveal(PlanData::den);
        let g = round_plan();
        assert(prompt_fact(1, buffer_part) == r.entry@[0].den());
        assert(prompt_fact(1, buffer_part) == r.exit@[0].den());
        assert(weight_fact(0, par(p_rows())) == r.entry@[2].den());
        assert(weight_fact(0, par(p_rows())) == r.exit@[1].den());
        assert(block_fact(2, buffer_part) == r.exit@[2].den());
        assert(block_fact(3, moved) == r.exit@[3].den());
        assert(r.den().sync =~= g.sync);
        assert(r.den().entry =~= g.entry);
        assert(r.den().exit =~= g.exit);
    }
    r
}

/// Plan 2: the weight into the staging slot, and on to the GPU.
fn load_data() -> (r: PlanData)
    ensures
        r.den() == load_plan(),
{
    let fill = copy_names(
        weight_name(),
        weight_name(),
        -1,
        number(0),
        Ghost(weight_fact(3, num(1))),
    );
    let upload = copy_names(
        weight_name(),
        weight_name(),
        -1,
        number(0),
        Ghost(weight_fact(4, num(1))),
    );
    let units = vec![unit(5, fill, 1, vec![], vec![]), unit(6, upload, 0, vec![UnitIx(0)], vec![])];
    let (entry, exit) = (
        vec![stores_assert(weight_in(3, number(1)), weight_name())],
        vec![stores_assert(weight_in(0, number(1)), weight_name())],
    );
    let r = PlanData {
        units,
        streams: 2,
        entry,
        exit,
        exit_srcs: vec![SrcData::Entry(0)],
        frame: frame(2),
        captured: None,
        hints: vec![],
    };
    proof {
        reveal(PlanData::den);
        let us = r.units@;
        assert(us[1].waits@[0].0 == 0);
        assert(waits_back(us)) by {
            reveal(waits_back);
        }
        assert(direct(us, 0, 1)) by {
            reveal(waits_for);
        }
        lemma_one_by_one(us);
        let g = load_plan();
        assert(weight_fact(3, num(1)) == r.entry@[0].den());
        assert(weight_fact(0, num(1)) == r.exit@[0].den());
        assert(r.den().units =~= g.units);
        assert(r.den().sync =~= g.sync);
        assert(r.den().entry =~= g.entry);
        assert(r.den().exit =~= g.exit);
    }
    r
}

// ---------------------------------------------------------------- The graph
/// A read of node `source` over edge `edge`, from `lo` steps back to before `hi`.
fn input(source: u64, edge: u64, lo: u64, hi: Option<u64>) -> (r: InputData)
    ensures
        r.den() == (Input {
            source: node(source as nat),
            window: DepWindow {
                edge: EdgeId(edge as nat),
                lo: lo as nat,
                hi: opt_nat(hi),
                pick: Pick::Each,
            },
        }),
{
    InputData {
        source: NodeIdData { base: NodeIx(source), sub: 0 },
        edge,
        lo,
        hi,
        pick: PickData::Each,
    }
}

/// Node `i`.
fn node_data(i: u64) -> (r: NodeData)
    ensures
        r.den() == node_at(i as nat),
{
    let inputs = if i == 1 {
        vec![input(0, 2, 1, None), input(4, 0, 1, Some(2))]
    } else if i == 3 {
        vec![input(1, 0, 0, Some(1)), input(2, 1, 1, Some(2))]
    } else if i == 4 {
        vec![input(3, 0, 0, Some(1)), input(1, 0, 0, Some(1))]
    } else {
        vec![]
    };
    let r = NodeData { op: i, inputs };
    proof {
        assert(r.den().inputs =~= node_at(i as nat).inputs);
    }
    r
}

/// **The reference graph.**
fn graph() -> (r: GraphData)
    ensures
        r.den() == block_reference_graph(),
{
    let r = GraphData {
        nodes: vec![node_data(0), node_data(1), node_data(2), node_data(3), node_data(4)],
        kinds:
            vec![OpKindData::ClientInput, OpKindData::Continuous, OpKindData::Weight, OpKindData::Continuous, OpKindData::Discrete],
        laws: vec![],
        parts: vec![],
        stages:
            vec![
            StageData { nodes: vec![0], outputs: vec![] },
            StageData { nodes: vec![1, 3, 4], outputs: vec![4] },
            StageData { nodes: vec![2], outputs: vec![] },
        ],
        lens: vec![1, 3, 6, 6, 2],
        padding: PaddingSpecData { pad: None, padded: vec![] },
    };
    proof {
        lemma_graph(r);
    }
    r
}

/// Stage `s` has the nodes that the data lists.
proof fn lemma_stage(r: GraphData, s: nat)
    requires
        s < 3 && r.stages@.len() == 3,
        r.stages@[0].nodes@ =~= seq![0u64] && r.stages@[1].nodes@ =~= seq![1u64, 3, 4]
            && r.stages@[2].nodes@ =~= seq![2u64],
    ensures
        r.den().stages[StageId(s)] =~= block_reference_graph().stages[StageId(s)],
{
    reveal(GraphData::den);
    let ns = r.stages@[s as int].nodes@;
    assert forall|n: GraphNodeId|
        block_reference_graph().stages[StageId(s)].contains(n) implies r.den().stages[StageId(
        s,
    )].contains(n) by {
        let i = if n.base == 3 {
            1int
        } else if n.base == 4 {
            2
        } else {
            0
        };
        assert(n == reference_node_id(ns[i]));
    }
}

/// The graph's meaning, table by table.
proof fn lemma_graph(r: GraphData)
    requires
        r.nodes@.len() == 5 && forall|i: int|
            0 <= i < 5 ==> (#[trigger] r.nodes@[i]).den() == node_at(i as nat),
        r.kinds@.len() == 5 && forall|i: int|
            0 <= i < 5 ==> (#[trigger] r.kinds@[i]).den() == kind_at(i as nat),
        r.laws@.len() == 0 && r.parts@.len() == 0,
        r.stages@.len() == 3,
        r.stages@[0].nodes@ =~= seq![0u64] && r.stages@[1].nodes@ =~= seq![1u64, 3, 4]
            && r.stages@[2].nodes@ =~= seq![2u64],
        r.stages@[0].outputs@.len() == 0 && r.stages@[1].outputs@ =~= seq![4u64]
            && r.stages@[2].outputs@.len() == 0,
        r.lens@ =~= seq![1u64, 3, 6, 6, 2],
        r.padding.pad is None && r.padding.padded@.len() == 0,
    ensures
        r.den() == block_reference_graph(),
{
    reveal(GraphData::den);
    let (a, g) = (r.den(), block_reference_graph());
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
    assert(r.stages@[1].outputs@.map_values(|b: u64| reference_node_id(b)) =~= seq![node(4)]);
    assert(a.outputs =~= g.outputs);
    assert(a.lens =~= g.lens);
    assert(a.padding.padded =~= g.padding.padded);
}

/// Tables without a law name none.
pub proof fn lemma_no_laws(ns: Seq<NodeData>, laws: Seq<LawUseData>, parts: Seq<PartUseData>)
    requires
        laws.len() == 0 && parts.len() == 0,
    ensures
        laws_den(laws, parts, ns) == no_laws(),
{
    reveal(laws_den);
    let (a, b) = (laws_den(laws, parts, ns), no_laws());
    assert(a.apply =~= b.apply);
    assert(a.partition =~= b.partition);
}

// ---------------------------------------------------------------- The rows
/// The row of `id` with the words `words`.
fn row(id: &str, words: Vec<u64>) -> (r: RegisteredSpec)
    ensures
        r.id@ == id@ && r.attributes@ == words@,
{
    RegisteredSpec { id: id.to_string(), attributes: words }
}

/// The ops' rows.
fn ops() -> (r: Vec<RegisteredSpec>)
    ensures
        op_specs(r@),
{
    let r =
        vec![
        row("coral-witness/toy-op", vec![0]),
        row("coral/block-ids", vec![1, 2, 2, 3]),
        row("coral-witness/toy-op", vec![1]),
        row("coral-witness/toy-op", vec![2]),
        row("coral/unmask", vec![3, 2, 3, 2, 1, 2]),
    ];
    proof {
        assert(attr_words(r@[0].attributes@) =~= seq![0nat] && attr_words(r@[2].attributes@)
            =~= seq![1nat] && attr_words(r@[3].attributes@) =~= seq![2nat]);
        assert(attr_words(r@[1].attributes@) =~= ids_attr_words() && attr_words(r@[4].attributes@)
            =~= unmask_words());
    }
    r
}

/// The rows of the round's ops, the ids, the logits and the block, and those of its formats, each
/// with its number.
pub(super) fn round_rows() -> (
    RegisteredSpec,
    RegisteredSpec,
    RegisteredSpec,
    Vec<(u64, RegisteredSpec)>,
) {
    let formats = vec![(0, row("coral/u32", vec![])), (1, row("coral/f32", vec![]))];
    (
        row("coral/block-ids", vec![1, 2, 2, 3]),
        row("coral-witness/toy-op", vec![2]),
        row("coral/unmask", vec![3, 2, 3, 2, 1, 2]),
        formats,
    )
}

/// Row `r` is the rule's.
pub open spec fn rule_spec(r: RegisteredSpec) -> bool {
    r.id@ == "coral/block-refine"@ && attr_words(r.attributes@) == block_words()
}

/// The rule's row.
fn decode() -> (r: Vec<RegisteredSpec>)
    ensures
        r@.len() == 1 && rule_spec(r@[0]),
{
    let r = vec![row("coral/block-refine", vec![1, 1, 3, 2, 3, 2, 0, 1, 4, 1, 2])];
    proof {
        assert(attr_words(r@[0].attributes@) =~= block_words());
    }
    r
}

/// The two number formats' rows.
pub open spec fn codec_specs(specs: Seq<RegisteredSpec>) -> bool {
    &&& specs.len() == 2 && specs[0].id@ == "coral/u32"@ && specs[1].id@ == "coral/f32"@
    &&& attr_words(specs[0].attributes@) == Seq::<nat>::empty() && attr_words(specs[1].attributes@)
        == Seq::<nat>::empty()
}

/// **The op rows, the format rows and the rule's row of `p` are the deployment's.**
pub open spec fn rows_right(p: PolicyData) -> bool {
    op_specs(p.ops@) && codec_specs(p.codecs@) && p.decode@.len() == 1 && rule_spec(p.decode@[0])
}

/// The rows.
fn policy() -> (r: PolicyData)
    ensures
        rows_right(r),
{
    let codecs = vec![row("coral/u32", vec![]), row("coral/f32", vec![])];
    proof {
        assert(attr_words(codecs@[0].attributes@) =~= Seq::empty() && attr_words(
            codecs@[1].attributes@,
        ) =~= Seq::empty());
    }
    PolicyData { ops: ops(), codecs, decode: decode(), laws: vec![], parts: vec![] }
}

/// The model that the plan verifier compares the deployment with.
pub fn model() -> ModelData {
    let leaf = |n: u64| LeafCodecData { node: NodeIx(n), codec: row("coral/u32", vec![]) };
    let weight = WeightSourceData {
        node: NodeIx(2),
        tensors: vec![CheckpointTensorData { name: "w".to_string(), shape: vec![6] }],
        dtype: "F32".to_string(),
        codec: row("coral/f32", vec![]),
        scales: None,
    };
    ModelData {
        graph: graph(),
        ops: ops(),
        decode: decode(),
        weights: vec![weight],
        leaves: vec![leaf(0), leaf(4)],
    }
}

// ---------------------------------------------------------------- The deployment
/// Five nodes that no rewrite touches.
fn unchanged() -> (r: Vec<RewriteData>)
    ensures
        cert_den(r@) == block_cert(),
{
    let r =
        vec![RewriteData::Identity, RewriteData::Identity, RewriteData::Identity, RewriteData::Identity, RewriteData::Identity];
    proof {
        reveal(RewriteData::den);
        assert(cert_den(r@).rewrites =~= block_cert().rewrites);
    }
    r
}

/// The host that submits, the GPU, the host that reads.
fn devices() -> (r: Vec<DeviceData>)
    ensures
        r@.map_values(|x: DeviceData| x.den()) == block_d().devices,
{
    let r =
        vec![
        DeviceData { node: 0, kind: DeviceKindData::Host, ordinal: 0 },
        DeviceData { node: 0, kind: DeviceKindData::Device { backend: "cpu".to_string() }, ordinal: 0 },
        DeviceData { node: 0, kind: DeviceKindData::Host, ordinal: 1 },
    ];
    proof {
        reveal(block_d);
        reveal_strlit("cpu");
        assert("cpu"@ =~= seq!['c', 'p', 'u']);
        assert(r@.map_values(|x: DeviceData| x.den()) =~= block_d().devices);
    }
    r
}

/// The deployment's parts, put together.
proof fn lemma_deployment(r: DeploymentData)
    requires
        r.devices@.map_values(|x: DeviceData| x.den()) == block_d().devices,
        r.reference_graph.den() == block_reference_graph() && cert_den(r.cert@) == block_cert(),
        r.contracts@.len() == 7 && forall|c: int|
            0 <= c < 7 ==> (#[trigger] r.contracts@[c]).den() == contract_at(c as nat),
        r.plans@.len() == 3 && r.plans@[0].den() == input_plan() && r.plans@[1].den()
            == round_plan() && r.plans@[2].den() == load_plan(),
    ensures
        r.den() == block_d(),
{
    lemma_block_deployment();
    let (a, d) = (r.den(), block_d());
    assert(a.contracts =~= d.contracts) by {
        assert forall|c: ContractId| c.0 < 7 implies #[trigger] a.contracts[c]
            == d.contracts[c] by {
            assert(r.contracts@[c.0 as int].den() == contract_at(c.0));
        }
    }
    assert(a.plans =~= d.plans);
}

/// **The deployment**: plan data that denotes `block_d()`, with the rows that `env` reads.
pub fn deployment() -> (r: DeploymentData)
    ensures
        r.den() == block_d(),
        rows_right(r.policy),
{
    let r = DeploymentData {
        policy: policy(),
        devices: devices(),
        reference_graph: graph(),
        cert: unchanged(),
        contracts: contracts(),
        plans: vec![input_data(), round_data(), load_data()],
    };
    proof {
        lemma_deployment(r);
    }
    r
}

} // verus!

//! **The deployment as data**: three plans, seven units, one contract for each. Unit `c` of the
//! seven is run once in the whole run, so its number is also that of its contract and of its
//! operation.
//!
//! | `c` | Plan, unit | What it does | Reads | Writes |
//! |---|---|---|---|---|
//! | 0 | 0, 0 | the load: moves the weights into place | 0 | 1 |
//! | 1 | 1, 0 | the picture's own step: its two rows, from its numbers and the weights | 2, 1 | 3 |
//! | 2 | 2, 0 | the hidden number of each row of the prompt: a row that stands for the picture's row `k` reads that row, a word reads the weights | 4, 3, 1 | 5 |
//! | 3 | 2, 1 | the sum over all that is computed together with the row: both rows of the picture for each of them, a word alone | 5 | 6 |
//! | 4 | 2, 2 | the token: of the sums of the whole prompt | 6 | 7 |
//! | 5 | 2, 3 | the copy of the token to the host | 7 | 8 |
//! | 6 | 2, 4 | the host's read of it | 8 | |
//!
//! Buffers: 0 the weights as they came, 1 the weights, 2 the picture's numbers, 3 its rows, 4 the
//! prompt's words, 5 the hidden numbers, 6 the sums, 7 the token, 8 the token on the host. Each
//! number is one byte. Each buffer has an allocation of its own, and all three plans have the same
//! frame.
//!
//! The graph: node 0 the word and node 1 the picture come from outside, node 2 is the weight, node
//! 3 the picture's rows, 4 the hidden number, 5 the sum, 6 the token. Edge 0 is the input chain and
//! that of the groups, edge 1 goes to the load step, edge 2 to the step of the picture. Stage 0
//! gives a token, stage 1 takes a row in, stage 2 loads, stage 3 computes a picture's rows.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::{*, View};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms
/// The term with value `c`.
pub open spec fn constant_linear(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// A term that loads no word.
pub open spec fn flat(l: Linear) -> Affine {
    Affine { linear: l, words: Seq::empty() }
}

/// A place counted from an item, half its number, a member and an element.
pub ghost struct ItemCount {
    /// Where the count begins.
    pub at: int,
    /// How far an item is from the one before.
    pub item: int,
    /// How far two items are from the two before: it counts `item / 2`.
    pub half: int,
    /// How far a member is from the one before.
    pub member: int,
    /// How far an element is from the one before.
    pub elem: int,
}

/// `ItemCount` by its five numbers.
pub open spec fn cnt(at: int, item: int, half: int, member: int, elem: int) -> ItemCount {
    ItemCount { at, item, half, member, elem }
}

/// `k * x`, spelled out for the two factors that need no arithmetic.
pub open spec fn times(k: int, x: int) -> int {
    if k == 0 {
        0
    } else if k == 1 {
        x
    } else {
        k * x
    }
}

/// The count at item `i`, member `j`, element `e`.
pub open spec fn count_at(c: ItemCount, i: int, j: int, e: int) -> int {
    c.at + times(c.item, i) + times(c.half, i / 2) + times(c.member, j) + times(c.elem, e)
}

/// The same as a term of a point.
pub open spec fn cell_term(c: ItemCount) -> Linear {
    Linear {
        constant: c.at,
        terms: seq![
            (c.item, Var::Dim(DimId(0))),
            (c.half, Var::ItemDiv(2)),
            (c.member, Var::Dim(DimId(1))),
            (c.elem, Var::Dim(DimId(2))),
        ],
        stride_terms: Seq::empty(),
    }
}

/// The count of an item and a member, as a term.
pub open spec fn row_term(c: ItemCount) -> Linear {
    Linear {
        constant: c.at,
        terms: seq![
            (c.item, Var::Dim(DimId(0))),
            (c.half, Var::ItemDiv(2)),
            (c.member, Var::Dim(DimId(1))),
        ],
        stride_terms: Seq::empty(),
    }
}

/// The count of an item alone, as a term.
pub open spec fn item_term(c: ItemCount) -> Linear {
    Linear { constant: c.at, terms: seq![(c.item, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

// ---------------------------------------------------------------- Where a value stands
/// A value's numbers in one buffer, and whose they are: item `i` has `members_at(i)` members of
/// `elems` numbers each.
pub ghost struct TensorPlace {
    /// The buffer.
    pub buf: nat,
    /// How many items.
    pub items: int,
    /// How many members the first two items have.
    pub members: int,
    /// How many fewer each two items have than the two before.
    pub fewer: int,
    /// How many numbers a member has.
    pub elems: int,
    /// The byte of a number.
    pub cell: ItemCount,
    /// The node.
    pub node: nat,
    /// The group of the keys that name the steps.
    pub group: int,
    /// The index of the key.
    pub row: ItemCount,
    /// The key hangs on the item alone, and is written so.
    pub by_item: bool,
    /// The place is written, else read.
    pub written: bool,
}

/// How many members item `i` has.
pub open spec fn members_at(p: TensorPlace, i: int) -> int {
    p.members - times(p.fewer, i / 2)
}

/// The same as a term.
pub open spec fn members_term(p: TensorPlace) -> Linear {
    Linear {
        constant: p.members,
        terms: seq![(-p.fewer, Var::ItemDiv(2))],
        stride_terms: Seq::empty(),
    }
}

/// The cell of a number.
pub open spec fn cell_of(p: TensorPlace) -> Cell {
    Cell { buffer: BufferId(p.buf), offset: flat(cell_term(p.cell)), dtype: DType { width: 1 } }
}

/// The place as a view.
pub open spec fn view_of(p: TensorPlace) -> View {
    View {
        rank: 3,
        bounds: seq![constant_linear(p.items), members_term(p), constant_linear(p.elems)],
        guards: Seq::empty(),
        cells: seq![cell_of(p)],
        write_units: if p.written {
            seq![cell_of(p)]
        } else {
            Seq::empty()
        },
        codec: CodecId(0),
        lane: constant_linear(0),
    }
}

/// Node `n` of the model.
pub open spec fn node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// Whose numbers they are.
pub open spec fn target_of(p: TensorPlace) -> TargetName {
    target(
        node(p.node),
        flat(constant_linear(p.group)),
        flat(
            if p.by_item {
                item_term(p.row)
            } else {
                row_term(p.row)
            },
        ),
        elem_affine(),
    )
}

/// The fact that the place holds the values it names.
pub open spec fn stores(p: TensorPlace) -> MemAssert {
    MemAssert::Stores { view: view_of(p), target: target_of(p) }
}

/// One item with one member, whose `elems` numbers stand from the buffer's first byte on; its step
/// has the key `(group, 0)`.
pub open spec fn whole(buf: nat, elems: int, n: nat, group: int) -> TensorPlace {
    TensorPlace {
        buf,
        items: 1,
        members: 1,
        fewer: 0,
        elems,
        cell: cnt(0, 0, 0, 0, 1),
        node: n,
        group,
        row: cnt(0, 0, 0, 0, 0),
        by_item: true,
        written: false,
    }
}

/// One number for each of the three rows of the prompt.
pub open spec fn by_row(buf: nat, n: nat) -> TensorPlace {
    TensorPlace {
        buf,
        items: 3,
        members: 1,
        fewer: 0,
        elems: 1,
        cell: cnt(0, 1, 0, 0, 0),
        node: n,
        group: -2,
        row: cnt(0, 1, 0, 0, 0),
        by_item: true,
        written: false,
    }
}

/// The token, of the prompt's last row.
pub open spec fn token_place(buf: nat) -> TensorPlace {
    TensorPlace {
        buf,
        items: 1,
        members: 1,
        fewer: 0,
        elems: 1,
        cell: cnt(0, 0, 0, 0, 0),
        node: 6,
        group: -2,
        row: cnt(2, 0, 0, 0, 0),
        by_item: true,
        written: false,
    }
}

/// What unit `c` reads as input `p`.
pub open spec fn input_at(c: nat, p: nat) -> TensorPlace {
    if c == 0 {
        whole(0, 2, 2, -1)
    } else if c == 1 {
        if p == 0 {
            whole(2, 2, 1, -5)
        } else {
            whole(1, 2, 2, -1)
        }
    } else if c == 2 {
        if p == 0 {
            by_row(4, 0)
        } else if p == 1 {
            // The picture's rows, for each of the first two rows of the prompt; the third has no
            // picture.
            TensorPlace { items: 3, fewer: 1, ..whole(3, 2, 3, -5) }
        } else {
            TensorPlace { items: 3, ..whole(1, 2, 2, -1) }
        }
    } else if c == 3 {
        // Rows 0 and 1 read rows 0 and 1; row 2 reads itself.
        TensorPlace {
            members: 2,
            fewer: 1,
            cell: cnt(0, 0, 2, 1, 0),
            row: cnt(0, 0, 2, 1, 0),
            by_item: false,
            ..by_row(5, 4)
        }
    } else if c == 4 {
        TensorPlace {
            items: 1,
            members: 3,
            cell: cnt(0, 0, 0, 1, 0),
            row: cnt(0, 0, 0, 1, 0),
            by_item: false,
            ..by_row(6, 5)
        }
    } else {
        token_place(7)
    }
}

/// What unit `c` writes.
pub open spec fn output_at(c: nat) -> TensorPlace {
    let p = if c == 0 {
        whole(1, 2, 2, -1)
    } else if c == 1 {
        whole(3, 2, 3, -5)
    } else if c == 2 {
        by_row(5, 4)
    } else if c == 3 {
        by_row(6, 5)
    } else if c == 4 {
        token_place(7)
    } else {
        token_place(8)
    };
    TensorPlace { written: true, ..p }
}

/// How many units there are.
pub open spec fn n_calls() -> nat {
    7
}

/// How many inputs unit `c` has.
pub open spec fn n_in(c: nat) -> nat {
    if c == 1 {
        2
    } else if c == 2 {
        3
    } else if c == 6 {
        0
    } else {
        1
    }
}

/// How many items.
pub open spec fn n_items(c: nat) -> int {
    if c == 2 || c == 3 {
        3
    } else if c == 6 {
        0
    } else {
        1
    }
}

/// Unit `c` computes: it is no copy and no read.
pub open spec fn computes(c: nat) -> bool {
    1 <= c <= 4
}

// ---------------------------------------------------------------- Contracts
/// How many places unit `c` reads.
pub open spec fn n_reads(c: nat) -> nat {
    if c == 6 {
        1
    } else {
        n_in(c)
    }
}

/// The place that unit `c` reads as its port `p`: its input, or for the host's read the token on
/// the host.
pub open spec fn read_at(c: nat, p: nat) -> TensorPlace {
    if c == 6 {
        token_place(8)
    } else {
        input_at(c, p)
    }
}

/// The GPU.
pub open spec fn gpu() -> DeviceId {
    DeviceId(0)
}

/// The host.
pub open spec fn host() -> DeviceId {
    DeviceId(1)
}

/// The row that unit `c` runs on.
pub open spec fn row_of(c: nat) -> DeviceId {
    if c == 6 {
        host()
    } else {
        gpu()
    }
}

/// Buffer `s` that a call of unit `c` is handed.
pub open spec fn handed(c: nat, s: nat) -> nat {
    if s < n_in(c) {
        input_at(c, s).buf
    } else {
        output_at(c).buf
    }
}

/// The arguments of the call: a pointer to each buffer, and for the copy its length.
pub open spec fn slots_of(c: nat) -> Seq<ArgSlot> {
    if c == 6 {
        Seq::empty()
    } else {
        let ptrs = Seq::new(
            n_in(c) + 1,
            |s: int|
                ArgSlot::Ptr {
                    buffer: BufferId(handed(c, s as nat)),
                    offset: flat(constant_linear(0)),
                },
        );
        if c == 5 {
            ptrs.push(ArgSlot::Scalar { value: flat(constant_linear(1)), width: 8 })
        } else {
            ptrs
        }
    }
}

/// The call of unit `c`.
pub open spec fn launch_of(c: nat) -> Launch {
    Launch {
        kernel: KernelId(c),
        rank: RankId(0),
        device: row_of(c),
        digest: seq![c as u8],
        grid: Seq::empty(),
        block: Seq::empty(),
        peer: if c == 5 {
            Some(host())
        } else {
            None
        },
        slots: slots_of(c),
        comm: None,
    }
}

/// The one event of unit `c`.
pub open spec fn call(c: nat) -> AtomicEvent {
    AtomicEvent {
        launches: seq![launch_of(c)],
        preds: Seq::empty(),
        reads: Seq::new(n_reads(c), |p: int| view_of(read_at(c, p as nat))),
        writes: if c < 6 {
            seq![view_of(output_at(c))]
        } else {
            Seq::empty()
        },
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// The contract of unit `c`.
pub open spec fn contract(c: nat) -> KernelContract {
    KernelContract {
        events: seq![call(c)],
        items: flat(constant_linear(n_items(c))),
        inputs: Seq::new(
            n_in(c),
            |p: int|
                port(view_of(input_at(c, p as nat)), flat(members_term(input_at(c, p as nat)))),
        ),
        body: if computes(c) {
            seq![
                BodyNode {
                    op: OpId(c + 2),
                    args: Seq::new(n_in(c), |p: int| Operand::Input(p as nat)),
                    len: flat(constant_linear(output_at(c).elems)),
                },
            ]
        } else {
            Seq::empty()
        },
        outputs: if c < 6 {
            seq![
                out(
                    view_of(output_at(c)),
                    if computes(c) {
                        Operand::Body(0)
                    } else {
                        Operand::Input(0)
                    },
                ),
            ]
        } else {
            Seq::empty()
        },
    }
}

/// Which values of the graph unit `c` computes and reads.
pub open spec fn binding(c: nat) -> Binding {
    Binding {
        body_nodes: if computes(c) {
            seq![node(c + 2)]
        } else {
            Seq::empty()
        },
        item_group: flat(constant_linear(output_at(c).group)),
        item_index: flat(item_term(output_at(c).row)),
        inputs: Seq::new(n_in(c), |p: int| target_of(input_at(c, p as nat))),
        outputs: if c < 6 {
            seq![target_of(output_at(c))]
        } else {
            Seq::empty()
        },
    }
}

// ---------------------------------------------------------------- Plans
/// How many buffers.
pub open spec fn n_buffers() -> nat {
    9
}

/// The bytes of buffer `b`.
pub open spec fn size(b: nat) -> nat {
    if b < 4 {
        2
    } else if b < 7 {
        3
    } else {
        1
    }
}

/// Buffer `b`'s row.
pub open spec fn home(b: nat) -> DeviceId {
    if b == 8 {
        host()
    } else {
        gpu()
    }
}

/// The frame of every plan: nine allocations with one buffer each, and no parameter.
pub open spec fn frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < n_buffers(),
            |a: AllocId|
                AllocFrame { device: home(a.0), tiles: seq![constant_linear(size(a.0) as int)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < n_buffers(),
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// How many plans.
pub open spec fn n_plans() -> nat {
    3
}

/// How many units plan `q` has.
pub open spec fn n_units(q: nat) -> nat {
    if q < 2 {
        1
    } else {
        5
    }
}

/// Unit `u` of plan `q`, as one of the seven.
pub open spec fn call_no(q: nat, u: nat) -> nat {
    q + u
}

/// How many facts hold before plan `q`.
pub open spec fn n_entry(q: nat) -> nat {
    q + 1
}

/// Fact `x` before plan `q`: the weights as they came; the weights and the picture's numbers; the
/// weights, the picture's rows and the prompt's words.
pub open spec fn entry_at(q: nat, x: nat) -> TensorPlace {
    if q == 0 {
        input_at(0, 0)
    } else if x < q {
        output_at(x)
    } else {
        input_at(q, 0)
    }
}

/// How many facts hold after plan `q`.
pub open spec fn n_exit(q: nat) -> nat {
    if q == 1 {
        2
    } else {
        1
    }
}

/// Fact `x` after plan `q`: the weights; the weights and the picture's rows; the token on the host.
pub open spec fn exit_at(q: nat, x: nat) -> TensorPlace {
    if q == 2 {
        output_at(5)
    } else {
        output_at(x)
    }
}

/// Plan `q`.
pub open spec fn plan(q: nat) -> ExecutionPlan {
    ExecutionPlan {
        units: Seq::new(
            n_units(q),
            |u: int|
                Unit {
                    contract: ContractId(call_no(q, u as nat)),
                    binding: binding(call_no(q, u as nat)),
                    stream: 0,
                },
        ),
        streams: 1,
        sync: ISet::new(|p: (nat, nat)| p.0 < p.1 < n_units(q)),
        entry: Seq::new(n_entry(q), |x: int| stores(entry_at(q, x as nat))),
        exit: Seq::new(n_exit(q), |x: int| stores(exit_at(q, x as nat))),
        frame: frame(),
    }
}

// ---------------------------------------------------------------- The graph
/// A read of node `n` at the step itself.
pub open spec fn here(n: nat) -> Input {
    Input {
        source: node(n),
        window: DepWindow { edge: EdgeId(0), lo: 0, hi: Some(1), pick: Pick::Each },
    }
}

/// A read of node `n` one step back on edge `e`.
pub open spec fn back(n: nat, e: nat) -> Input {
    Input {
        source: node(n),
        window: DepWindow { edge: EdgeId(e), lo: 1, hi: Some(2), pick: Pick::Each },
    }
}

/// What node `n` reads. The sum reads all that is computed together with its step, later steps too;
/// the token reads the whole input chain.
pub open spec fn node_inputs(n: nat) -> Seq<Input> {
    if n == 3 {
        seq![here(1), back(2, 1)]
    } else if n == 4 {
        seq![here(0), back(3, 2), back(2, 1)]
    } else if n == 5 {
        seq![
            Input {
                source: node(4),
                window: DepWindow { edge: EdgeId(0), lo: 0, hi: Some(1), pick: Pick::Group },
            },
        ]
    } else if n == 6 {
        seq![
            Input {
                source: node(5),
                window: DepWindow { edge: EdgeId(0), lo: 0, hi: None, pick: Pick::Each },
            },
        ]
    } else {
        Seq::empty()
    }
}

/// The kind of op `n`, which is node `n`'s.
pub open spec fn kind_at(n: nat) -> OpKind {
    if n < 2 {
        OpKind::ClientInput
    } else if n == 2 {
        OpKind::Weight
    } else if n < 6 {
        OpKind::Continuous
    } else {
        OpKind::Discrete
    }
}

/// Node `n` is computed or taken in at stage `s`.
pub open spec fn in_stage(s: nat, n: nat) -> bool {
    if s == 0 {
        n == 0 || n == 4 || n == 5 || n == 6
    } else if s == 1 {
        n == 0 || n == 4 || n == 5
    } else if s == 2 {
        n == 2
    } else {
        n == 1 || n == 3
    }
}

/// How many numbers a value of node `n` has.
pub open spec fn len_of(n: nat) -> nat {
    if n == 1 || n == 2 || n == 3 {
        2
    } else {
        1
    }
}

/// The model.
pub open spec fn graph() -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < 7,
            |n: GraphNodeId| GraphNode { op: OpId(n.base), inputs: node_inputs(n.base) },
        ),
        kinds: IMap::new(|o: OpId| o.0 < 7, |o: OpId| kind_at(o.0)),
        laws: LawEnv {
            apply: |l: LawId, g: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| None,
            partition: |op: OpId, axis: PartitionAxis, extent: nat, ps: Seq<ISet<nat>>| None,
        },
        stages: IMap::new(
            |s: StageId| s.0 < 4,
            |s: StageId| ISet::new(|n: GraphNodeId| n.sub == 0 && in_stage(s.0, n.base)),
        ),
        outputs: IMap::new(|s: StageId| s.0 == 0, |s: StageId| seq![node(6)]),
        lens: |v: ValueId| len_of(v.node.base),
        padding: PaddingSpec { pad: None, padded: IMap::empty() },
    }
}

/// No node is rewritten.
pub open spec fn cert() -> RewriteCert {
    RewriteCert { rewrites: IMap::empty() }
}

/// One GPU and one host row, on one machine.
pub open spec fn devices() -> Seq<DeviceInfo> {
    seq![
        DeviceInfo { node: 0, kind: DeviceKind::Device { backend: seq!['g'] }, ordinal: 0 },
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
    ]
}

/// **The deployment.**
pub open spec fn deployment() -> Deployment {
    Deployment {
        reference_graph: graph(),
        cert: cert(),
        contracts: IMap::new(|c: ContractId| c.0 < n_calls(), |c: ContractId| contract(c.0)),
        plans: Seq::new(n_plans(), |q: int| plan(q as nat)),
        devices: devices(),
    }
}

/// What the plans have in common, and the two rows: for a proof that keeps the deployment closed.
pub proof fn lemma_plans()
    ensures
        deployment().plans.len() == n_plans() && deployment().devices == devices(),
        forall|x: DeviceId| #[trigger] is_host(deployment().devices, x) <==> x == host(),
        forall|q: int|
            0 <= q < n_plans() ==> {
                let p = #[trigger] deployment().plans[q];
                p == plan(q as nat) && p.frame == frame() && p.units.len() == n_units(q as nat)
                    && p.exit.len() == n_exit(q as nat) && p.entry.len() == n_entry(q as nat)
            },
{
}

/// Unit `u` of plan `q` runs the contract of its number.
pub proof fn lemma_unit(q: nat, u: int)
    requires
        q < n_plans(),
        0 <= u < n_units(q),
    ensures
        deployment().plans.len() == n_plans() && deployment().plans[q as int] == plan(q),
        plan_unit(deployment(), q, u).binding == binding(call_no(q, u as nat)),
        contract_of(deployment(), q, u) == contract(call_no(q, u as nat)),
        call_no(q, u as nat) < n_calls(),
{
}

} // verus!

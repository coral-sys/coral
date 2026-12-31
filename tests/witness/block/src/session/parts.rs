//! **The deployment's contracts as plan data.** Each function says which value of `plans` its data
//! denotes; `contracts` returns, for each number `c`, data that denotes `contract_at(c)`.
#[cfg(verus_keep_ghost)]
use {
    crate::model::*, coral_decode_rules::block::graph::node,
    coral_spec::execution::plan_verifier::*, coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*, coral_spec::model::graph::*, coral_spec::execution::memory::*,
    vstd::view::View as _,
};
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Index terms
/// The meaning of a sum's terms.
pub open spec fn terms_denotation(ts: Seq<(i64, VarData)>) -> Seq<(int, Var)> {
    ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den()))
}

/// The sum of `terms`.
pub fn sum(terms: Vec<(i64, VarData)>) -> (r: LinearData)
    ensures
        r.den() == lin(0, terms_denotation(terms@)),
{
    let r = LinearData { constant: 0, terms, stride_terms: vec![] };
    proof {
        assert(r.den().terms =~= terms_denotation(terms@));
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// The number `c`.
pub fn number(c: i64) -> (r: LinearData)
    ensures
        r.den() == num(c as int),
{
    let r = LinearData { constant: c, terms: vec![], stride_terms: vec![] };
    proof {
        assert(r.den().terms =~= seq![]);
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// `linear`, with no word of memory.
pub fn no_words(linear: LinearData) -> (r: AffineData)
    ensures
        r.den() == plain(linear.den()),
{
    let r = AffineData { linear, words: vec![] };
    proof {
        assert(r.den().words =~= seq![]);
    }
    r
}

/// Parameter `p`.
pub fn param(p: u64) -> (r: LinearData)
    ensures
        r.den() == par(p as nat),
{
    let r = sum(vec![(1, VarData::Param(ParamIx(p)))]);
    proof {
        assert(r.den().terms =~= par(p as nat).terms);
    }
    r
}

/// Coordinate `k` of a point.
pub fn coord(k: u64) -> (r: LinearData)
    ensures
        r.den() == lin(0, seq![(1int, dim(k as nat))]),
{
    let r = sum(vec![(1, VarData::Dim(k))]);
    proof {
        assert(r.den().terms =~= seq![(1int, dim(k as nat))]);
    }
    r
}

/// The terms of a place in a buffer: `terms`, then where the value starts.
fn placed(terms: Vec<(i64, VarData)>, part: BlockPart) -> (r: Vec<(i64, VarData)>)
    ensures
        terms_denotation(r@) == terms_denotation(terms@) + part_terms(part),
{
    let mut r = terms;
    match part {
        BlockPart::Whole => {},
        BlockPart::RequestPart => r.push((256, VarData::Param(ParamIx(3)))),
        BlockPart::Moved => {
            r.push((256, VarData::Param(ParamIx(3))));
            r.push((-256, VarData::Param(ParamIx(3))));
        },
    }
    proof {
        assert(terms_denotation(r@) =~= terms_denotation(terms@) + part_terms(part));
    }
    r
}

/// The terms of a number's place in its value.
fn formed(form: BlockForm) -> (r: Vec<(i64, VarData)>)
    ensures
        terms_denotation(r@) == form_terms(form),
{
    let r = match form {
        BlockForm::Weight => vec![(4, VarData::Dim(2))],
        BlockForm::Words => vec![(4, VarData::Dim(1)), (4, VarData::Dim(2))],
        BlockForm::Rows => vec![(8, VarData::Dim(0)), (4, VarData::Dim(2))],
    };
    proof {
        assert(terms_denotation(r@) =~= form_terms(form));
    }
    r
}

// ---------------------------------------------------------------- Views
/// The cell of a value's number.
fn word_cell(b: u64, form: BlockForm, part: BlockPart) -> (r: CellData)
    ensures
        r.den() == (Cell {
            buffer: BufferId(b as nat),
            offset: plain(lin(0, form_terms(form) + part_terms(part))),
            dtype: DType { width: 4 },
        }),
{
    CellData { buffer: BufferIx(b), offset: no_words(sum(placed(formed(form), part))), width: 4 }
}

/// A value's view, written when `write`.
pub open spec fn value_view(
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    write: bool,
) -> View {
    if write {
        as_written(words_view(b, bounds, form, part))
    } else {
        words_view(b, bounds, form, part)
    }
}

/// A value in buffer `b`: its items, the members of an item, the numbers of a member.
fn value(
    b: u64,
    bounds: (LinearData, LinearData, i64),
    form: BlockForm,
    part: BlockPart,
    write: bool,
) -> (r: ViewData)
    ensures
        r.den() == value_view(
            b as nat,
            (bounds.0.den(), bounds.1.den(), bounds.2 as int),
            form,
            part,
            write,
        ),
{
    let ghost v = value_view(
        b as nat,
        (bounds.0.den(), bounds.1.den(), bounds.2 as int),
        form,
        part,
        write,
    );
    let codec = match form {
        BlockForm::Weight => 1,
        _ => 0,
    };
    let write_units = if write {
        vec![word_cell(b, form, part)]
    } else {
        vec![]
    };
    let r = ViewData {
        rank: 3,
        bounds: vec![bounds.0, bounds.1, number(bounds.2)],
        guards: vec![],
        cells: vec![word_cell(b, form, part)],
        write_units,
        codec,
        lane: number(0),
    };
    proof {
        reveal(ViewData::den);
        assert(r.den().bounds =~= v.bounds);
        assert(r.den().guards =~= v.guards);
        assert(r.den().cells =~= v.cells);
        assert(r.den().write_units =~= v.write_units);
    }
    r
}

/// The weight in buffer `b`, as `items` items.
pub fn weight_in(b: u64, items: LinearData) -> (r: ViewData)
    ensures
        r.den() == weight_fact(b as nat, items.den())->Stores_view,
{
    value(b, (items, number(1), 6), BlockForm::Weight, BlockPart::Whole, false)
}

/// The prompt in buffer `b`.
pub fn prompt_in(b: u64, part: BlockPart) -> (r: ViewData)
    ensures
        r.den() == prompt_fact(b as nat, part)->Stores_view,
{
    value(b, (param(0), param(1), 1), BlockForm::Words, part, false)
}

/// The round's block in buffer `b`; written when `write`.
pub fn block_in(b: u64, part: BlockPart, write: bool) -> (r: ViewData)
    ensures
        r.den() == (if write {
            as_written(block_fact(b as nat, part)->Stores_view)
        } else {
            block_fact(b as nat, part)->Stores_view
        }),
{
    value(b, (param(0), number(1), 2), BlockForm::Rows, part, write)
}

/// The block of the round before.
pub fn before_in() -> (r: ViewData)
    ensures
        r.den() == before_fact()->Stores_view,
{
    value(2, (param(0), param(2), 2), BlockForm::Rows, BlockPart::RequestPart, false)
}

/// `n` bytes of buffer `b`, one byte a point.
fn bytes_of(b: u64, part: BlockPart, n: i64, write: bool) -> (r: ViewData)
    ensures
        r.den() == flat(b as nat, part, n as int, write),
{
    let write_units = if write {
        vec![byte_cell(b, part)]
    } else {
        vec![]
    };
    let r = ViewData {
        rank: 1,
        bounds: vec![number(n)],
        guards: vec![],
        cells: vec![byte_cell(b, part)],
        write_units,
        codec: 0,
        lane: number(0),
    };
    proof {
        reveal(ViewData::den);
        let v = flat(b as nat, part, n as int, write);
        assert(r.den().bounds =~= v.bounds);
        assert(r.den().guards =~= v.guards);
        assert(r.den().cells =~= v.cells);
        assert(r.den().write_units =~= v.write_units);
    }
    r
}

/// The cell of a byte.
fn byte_cell(b: u64, part: BlockPart) -> (r: CellData)
    ensures
        r.den() == (Cell {
            buffer: BufferId(b as nat),
            offset: plain(lin(0, seq![(1int, dim(0))] + part_terms(part))),
            dtype: DType { width: 1 },
        }),
{
    let first = vec![(1, VarData::Dim(0))];
    proof {
        assert(terms_denotation(first@) =~= seq![(1int, dim(0))]);
    }
    CellData { buffer: BufferIx(b), offset: no_words(sum(placed(first, part))), width: 1 }
}

// ---------------------------------------------------------------- Names
/// The value of node `n` that key `(g, x)` names.
fn name(n: u64, g: i64, x: LinearData) -> (r: TargetData)
    ensures
        r.den() == named(n as nat, g as int, x.den()),
{
    let r = TargetData {
        node: NodeIdData { base: NodeIx(n), sub: 0 },
        group: no_words(number(g)),
        index: no_words(x),
        element: no_words(coord(2)),
        pin: None,
    };
    proof {
        assert(r.den().element == elem_affine());
    }
    r
}

/// The weight's name.
pub fn weight_name() -> (r: TargetData)
    ensures
        forall|b: nat, items: Linear| r.den() == (#[trigger] weight_fact(b, items))->Stores_target,
{
    name(2, -1, number(0))
}

/// The prompt's name.
pub fn prompt_name() -> (r: TargetData)
    ensures
        forall|b: nat, part: BlockPart| r.den() == (#[trigger] prompt_fact(b, part))->Stores_target,
{
    name(0, 0, coord(1))
}

/// The name of the round's block.
pub fn block_name() -> (r: TargetData)
    ensures
        forall|b: nat, part: BlockPart| r.den() == (#[trigger] block_fact(b, part))->Stores_target,
{
    name(4, -2, coord(0))
}

/// The name of the block before.
pub fn before_name() -> (r: TargetData)
    ensures
        r.den() == before_fact()->Stores_target,
{
    name(4, -3, coord(0))
}

// ---------------------------------------------------------------- Launches and events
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

/// 32 bytes of `b`.
fn same_bytes(b: u8) -> (r: Vec<u8>)
    ensures
        r@ == repeated(b),
{
    let r =
        vec![b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b, b];
    proof {
        reveal(repeated);
        assert(r@ =~= repeated(b));
    }
    r
}

/// The digest of kernel `k`.
fn digest(k: u64) -> (r: Vec<u8>)
    requires
        k < 4,
    ensures
        r@ == digest_of(k as nat),
{
    if k == 0 {
        same_bytes(0xc1)
    } else if k == 1 {
        same_bytes(0xc0)
    } else if k == 3 {
        same_bytes(0xc2)
    } else {
        let r =
            vec![
            0xc9, 0x1b, 0x62, 0x4a, 0x12, 0x1d, 0x4f, 0x6c, 0xd8, 0xb8, 0x93, 0xbc, 0xf6, 0x30, 0xcf, 0x60, 0xb7, 0x7c, 0x03, 0x14, 0x47, 0x14,
            0x34, 0xc5, 0xbb, 0x23, 0x66, 0xf4, 0xdb, 0x5d, 0x11, 0xf1,
        ];
        proof {
            reveal(round_digest);
            assert(r@ =~= digest_of(2));
        }
        r
    }
}

/// The grid or the block of kernel `k`.
fn dims(k: u64) -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == dims_of(k as nat),
{
    let r = if k == 2 {
        vec![no_words(number(1)), no_words(number(1)), no_words(number(1))]
    } else {
        vec![]
    };
    proof {
        assert(affines_den(r@) =~= dims_of(k as nat));
    }
    r
}

/// A launch of kernel `k` on row `d`.
fn start(k: u64, d: u64, peer: Option<u64>, args: Vec<ArgData>) -> (r: LaunchData)
    requires
        k < 4,
    ensures
        r.den() == launch(k as nat, d as nat, peer_denotation(peer), args_denotation(args@)),
{
    let r = LaunchData {
        kernel: k,
        rank: 0,
        device: d,
        digest: digest(k),
        grid: dims(k),
        block: dims(k),
        peer,
        comm: None,
        args,
    };
    proof {
        reveal(LaunchData::den);
    }
    r
}

/// The start of the value in buffer `b`.
fn pointer(b: u64, part: BlockPart) -> (r: ArgData)
    ensures
        r.den() == ptr_to(b as nat, part),
{
    let none = vec![];
    proof {
        assert(terms_denotation(none@) + part_terms(part) =~= part_terms(part));
    }
    ArgData::Ptr { buffer: BufferIx(b), offset: no_words(sum(placed(none, part))) }
}

/// `c + k * p` is at least 0, for parameter `p`.
fn bound(c: i64, k: i64, p: u64) -> (r: AssertData)
    ensures
        r.den() == param_bound(c as int, k as int, p as nat),
{
    let linear = LinearData {
        constant: c,
        terms: vec![(k, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    };
    proof {
        let l = lin(c as int, seq![(k as int, Var::Param(ParamId(p as nat)))]);
        assert(linear.den().terms =~= l.terms);
        assert(linear.den().stride_terms =~= l.stride_terms);
    }
    let r = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: no_words(linear),
    };
    proof {
        reveal(AssertData::den);
        assert(r.den()->AllHold_bounds =~= seq![]);
        assert(r.den()->AllHold_guards =~= seq![]);
    }
    r
}

/// One launch's event.
fn event(
    l: LaunchData,
    reads: Vec<ViewData>,
    writes: Vec<ViewData>,
    int_pre: Vec<AssertData>,
) -> (r: EventData)
    ensures
        r.den() == (AtomicEvent {
            int_pre: asserts_den(int_pre@),
            ..event_of_call(l.den(), views_den(reads@), views_den(writes@))
        }),
{
    let r = EventData {
        launches: vec![l],
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    };
    proof {
        reveal(EventData::den);
        let e = event_of_call(l.den(), views_den(reads@), views_den(writes@));
        assert(r.den().launches =~= e.launches);
        assert(r.den().preds =~= e.preds);
        assert(r.den().reads =~= e.reads);
        assert(r.den().writes =~= e.writes);
        assert(r.den().int_post =~= e.int_post);
    }
    r
}

// ---------------------------------------------------------------- Contracts
/// A port that reads `view`.
fn read_port(view: ViewData, members: LinearData) -> (r: PortData)
    ensures
        r.den() == port(view.den(), plain(members.den())),
{
    let r = PortData { view, members: no_words(members), zero: vec![], mirror: None, pin: None };
    proof {
        assert(r.den().zero =~= seq![]);
    }
    r
}

/// The event of a copy.
fn copy_event(
    by: (u64, u64, Option<u64>),
    src: (u64, BlockPart),
    dst: (u64, BlockPart),
    n: i64,
) -> (r: EventData)
    requires
        by.0 < 4,
    ensures
        r.den() == event_of_call(
            copy_launch(
                (by.0 as nat, by.1 as nat, peer_denotation(by.2)),
                (src.0 as nat, src.1),
                (dst.0 as nat, dst.1),
                n as int,
            ),
            seq![flat(src.0 as nat, src.1, n as int, false)],
            seq![flat(dst.0 as nat, dst.1, n as int, true)],
        ),
{
    let args =
        vec![pointer(src.0, src.1), pointer(dst.0, dst.1), ArgData::Scalar { value: no_words(number(n)), width: 8 }];
    let (from, to) = (
        vec![bytes_of(src.0, src.1, n, false)],
        vec![bytes_of(dst.0, dst.1, n, true)],
    );
    proof {
        let l = copy_launch(
            (by.0 as nat, by.1 as nat, peer_denotation(by.2)),
            (src.0 as nat, src.1),
            (dst.0 as nat, dst.1),
            n as int,
        );
        assert(args_denotation(args@) =~= l.slots);
        assert(views_den(from@) =~= seq![flat(src.0 as nat, src.1, n as int, false)]);
        assert(views_den(to@) =~= seq![flat(dst.0 as nat, dst.1, n as int, true)]);
    }
    let none = vec![];
    proof {
        assert(asserts_den(none@) =~= seq![]);
    }
    event(start(by.0, by.1, by.2, args), from, to, none)
}

/// The contract of a copy: `x` is what it copies, `bounds` the first two bounds of the value,
/// `from` and `to` where it is and goes.
fn copy(
    event: EventData,
    bounds: (LinearData, LinearData),
    from: ViewData,
    to: ViewData,
    x: Ghost<CopyOf>,
) -> (r: ContractData)
    requires
        event.den() == contract_of_copy(x@).events[0],
        from.den() == x@.from->Stores_view && to.den() == x@.to->Stores_view,
        bounds.0.den() == from.den().bounds[0] && bounds.1.den() == from.den().bounds[1],
    ensures
        r.den() == contract_of_copy(x@),
{
    let r = ContractData {
        events: vec![event],
        items: no_words(bounds.0),
        inputs: vec![read_port(from, bounds.1)],
        body: vec![],
        outputs:
            vec![OutputData { view: to, source: OperandData::Input(0), live: vec![], pin: None }],
    };
    proof {
        reveal(ContractData::den);
        let k = contract_of_copy(x@);
        assert(r.den().events =~= k.events);
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().body =~= k.body);
        assert(r.den().outputs[0].live =~= k.outputs[0].live);
        assert(r.den().outputs =~= k.outputs);
    }
    r
}

/// Contract `c`, a copy of the prompt: into the staging slot, or on to the GPU.
fn prompt_copy(c: u64) -> (r: ContractData)
    requires
        c == 0 || c == 1,
    ensures
        r.den() == contract_at(c as nat),
{
    let whole = BlockPart::Whole;
    if c == 0 {
        copy(
            copy_event((0, 0, None), (3, whole), (4, whole), 4),
            (param(0), param(1)),
            prompt_in(3, whole),
            prompt_in(4, whole),
            Ghost(copy_at(0)),
        )
    } else {
        let buffer_part = BlockPart::RequestPart;
        copy(
            copy_event((1, 1, Some(0)), (4, whole), (1, buffer_part), 4),
            (param(0), param(1)),
            prompt_in(4, whole),
            prompt_in(1, buffer_part),
            Ghost(copy_at(1)),
        )
    }
}

/// Contract `c`, a copy of the weight: into the staging slot, or on to the GPU.
fn weight_copy(c: u64) -> (r: ContractData)
    requires
        c == 5 || c == 6,
    ensures
        r.den() == contract_at(c as nat),
{
    let whole = BlockPart::Whole;
    let (one, ones) = (number(1), (number(1), number(1)));
    if c == 5 {
        copy(
            copy_event((0, 0, None), (3, whole), (4, whole), 24),
            ones,
            weight_in(3, one),
            weight_in(4, number(1)),
            Ghost(copy_at(5)),
        )
    } else {
        copy(
            copy_event((1, 1, Some(0)), (4, whole), (0, whole), 24),
            ones,
            weight_in(4, one),
            weight_in(0, number(1)),
            Ghost(copy_at(6)),
        )
    }
}

/// Contract 3: the block to the host.
fn copy_back() -> (r: ContractData)
    ensures
        r.den() == contract_at(3),
{
    let (buffer_part, moved) = (BlockPart::RequestPart, BlockPart::Moved);
    let e = copy_event((1, 1, Some(2)), (2, buffer_part), (3, moved), 8);
    copy(
        e,
        (param(0), number(1)),
        block_in(2, buffer_part, false),
        block_in(3, moved, false),
        Ghost(copy_at(3)),
    )
}

/// The arguments of a round's launch.
fn round_slots() -> (r: Vec<ArgData>)
    ensures
        args_denotation(r@) == round_launch().slots,
{
    let buffer_part = BlockPart::RequestPart;
    let r =
        vec![
        pointer(0, BlockPart::Whole),
        pointer(1, buffer_part),
        pointer(2, buffer_part),
        ArgData::Scalar { value: no_words(param(1)), width: 4 },
        ArgData::Scalar { value: no_words(param(2)), width: 4 },
    ];
    proof {
        assert(args_denotation(r@) =~= round_launch().slots);
    }
    r
}

/// What the round's kernel relies on: the range of each parameter.
fn ranges() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == round_bounds(),
{
    let r =
        vec![bound(1, -1, 0), bound(-1, 1, 0), bound(1, -1, 1), bound(-1, 1, 1), bound(1, -1, 2), bound(0, 1, 2), bound(0, -1, 3), bound(0, 1, 3)];
    proof {
        reveal(round_bounds);
        assert(asserts_den(r@) =~= round_bounds());
    }
    r
}

/// The event of a round on device `on`.
fn round_call(on: u64) -> (r: EventData)
    ensures
        on == 1 ==> r.den() == round_event(),
{
    let buffer_part = BlockPart::RequestPart;
    let (from, to) = (
        vec![prompt_in(1, buffer_part), before_in(), weight_in(0, param(0))],
        vec![block_in(2, buffer_part, true)],
    );
    proof {
        assert(views_den(from@) =~= round_reads());
        assert(views_den(to@) =~= seq![round_writes()]);
    }
    event(start(2, on, None, round_slots()), from, to, ranges())
}

/// An op of the round's kernel.
fn body_op(op: u64, args: Vec<OperandData>, len: i64) -> (r: BodyNodeData)
    ensures
        r.den() == (BodyNode {
            op: OpId(op as nat),
            args: args@.map_values(|a: OperandData| a.den()),
            len: plain(num(len as int)),
        }),
{
    BodyNodeData { op, args, len: no_words(number(len)) }
}

/// The three ops of the round's kernel: the ids, the logits and the block, by the numbers that
/// `ops` gives them.
fn round_ops(ops: (u64, u64, u64)) -> (r: Vec<BodyNodeData>)
    ensures
        ops == (1u64, 3u64, 4u64) ==> r@.map_values(|n: BodyNodeData| n.den()) == round_body(),
{
    let r =
        vec![
        body_op(ops.0, vec![OperandData::Input(0), OperandData::Input(1)], 3),
        body_op(ops.1, vec![OperandData::Body(0), OperandData::Input(2)], 6),
        body_op(ops.2, vec![OperandData::Body(1), OperandData::Body(0)], 2),
    ];
    proof {
        let (a, b) = (r@.map_values(|n: BodyNodeData| n.den()), round_body());
        assert(a[0].args =~= b[0].args && a[1].args =~= b[1].args && a[2].args =~= b[2].args);
        if ops == (1u64, 3u64, 4u64) {
            assert(a =~= b);
        }
    }
    r
}

/// The kernel of a round on device `on`, its ops by the numbers `ops`. On device 1 with ops 1, 3
/// and 4 it is contract 2 of the deployment; `kernels` declares the kernel with numbers of its own.
pub(super) fn round(on: u64, ops: (u64, u64, u64)) -> (r: ContractData)
    ensures
        on == 1 && ops == (1u64, 3u64, 4u64) ==> r.den() == contract_at(2),
{
    let buffer_part = BlockPart::RequestPart;
    let r = ContractData {
        events: vec![round_call(on)],
        items: no_words(param(0)),
        inputs:
            vec![read_port(prompt_in(1, buffer_part), param(1)), read_port(before_in(), param(2)), read_port(weight_in(0, param(0)), number(1))],
        body: round_ops(ops),
        outputs:
            vec![OutputData { view: block_in(2, buffer_part, true), source: OperandData::Body(2), live: vec![], pin: None }],
    };
    proof {
        reveal(ContractData::den);
        let k = round_contract();
        assert(r.den().inputs =~= k.inputs);
        assert(r.den().outputs[0].live =~= k.outputs[0].live);
        assert(r.den().outputs =~= k.outputs);
        if on == 1 {
            assert(r.den().events =~= k.events);
        }
    }
    r
}

/// Contract 4: the host's read of the block.
fn host_read() -> (r: ContractData)
    ensures
        r.den() == contract_at(4),
{
    let (args, from, to, none) = (
        vec![],
        vec![bytes_of(3, BlockPart::Moved, 8, false)],
        vec![],
        vec![],
    );
    proof {
        assert(args_denotation(args@) =~= seq![]);
        assert(views_den(from@) =~= seq![flat(3, BlockPart::Moved, 8, false)]);
        assert(views_den(to@) =~= seq![]);
        assert(asserts_den(none@) =~= seq![]);
    }
    let r = ContractData {
        events: vec![event(start(3, 2, None, args), from, to, none)],
        items: no_words(number(1)),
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

/// **The contracts, by number.**
pub fn contracts() -> (r: Vec<ContractData>)
    ensures
        r@.len() == 7 && forall|c: int|
            0 <= c < 7 ==> (#[trigger] r@[c]).den() == contract_at(c as nat),
{
    hide(contract_at);
    vec![prompt_copy(0), prompt_copy(1), round(1, (1, 3, 4)), copy_back(), host_read(), weight_copy(5), weight_copy(6)]
}

} // verus!

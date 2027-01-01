//! **The statement is not empty** (`meaning::unit::meets_unit`): one small unit that a right
//! program meets, and wrong programs that do not, each for its own fault.
//!
//! All use one unit: two numbers go in, one comes out, each a byte of its own, on one device. The
//! operator is a parameter. A byte stands for the number that it is, less 128, so there are
//! negative ones.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::ArrayIn, outputs::as_port, ports::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{no_codecs, CodecEnv, CodecId, OperatorSemantics, Scalar, Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

pub mod across;
pub mod before_window;
pub mod beyond;
pub mod bytes;
pub mod clamps;
pub mod drawn;
pub mod experts;
pub mod feed;
pub mod floats;
pub mod given_bits;
pub mod grouped_says;
pub mod integers;
pub mod key_flag;
pub mod left_out;
pub mod moves;
pub mod nones;
pub mod old_form;
pub mod not_held;
pub mod operators;
pub mod picked;
pub mod pinned;
pub mod port;
pub mod promise;
pub mod read_as;
pub mod requests;
pub mod right;
pub mod rounding;
pub mod row_store_says;
pub mod sorts;
pub mod store_once;
pub mod tiled_call;
pub mod two_kernels;
pub mod windowed_says;
pub mod windowed_stores_says;
pub mod words;
pub mod wrong;

verus! {

/// What a run has of its own, whose sorts leave each line as it is. Where no program of a case
/// sorts, its run has this all the same.
pub(crate) open spec fn as_they_are() -> RunsOwn {
    RunsOwn {
        orders: |at: int, c: int, i: HloIndex, n: nat| Seq::new(n, |j: int| j),
        integers: |at: int, c: int, i: HloIndex| 0,
        numbers: |at: int, c: int, i: HloIndex| 0real,
    }
}

/// A run can have it.
pub(crate) proof fn lemma_as_they_are()
    ensures
        is_own(as_they_are()),
{
    reveal(is_order);
    reveal(are_orders);
}

/// A term that is the number `n` (`lemma_just`).
#[verifier::opaque]
pub(crate) open spec fn just(n: int) -> Linear {
    Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// The same, as a term that may read memory.
pub(crate) open spec fn just_term(n: int) -> Affine {
    Affine { linear: just(n), words: Seq::empty() }
}

/// The first byte of buffer `b`, as item 0's one element. `lemma_spot` says what a contract reads
/// by it.
#[verifier::opaque]
pub(crate) open spec fn spot(b: nat) -> View {
    let cell = Cell { buffer: BufferId(b), offset: just_term(0), dtype: DType { width: 1 } };
    View {
        rank: 3,
        bounds: seq![just(1), just(1), just(1)],
        guards: Seq::empty(),
        cells: seq![cell],
        write_units: seq![cell],
        codec: CodecId(0),
        lane: just(0),
    }
}

/// The one point of a `spot`.
pub(crate) open spec fn the_point() -> Point {
    seq![0, 0, 0]
}

/// That byte as a port with one member.
pub(crate) open spec fn spot_port(b: nat) -> Port {
    port(spot(b), just_term(1))
}

/// The launch: a pointer to each of the buffers 0, 1 and 2. `lemma_pointers` says where they point.
#[verifier::opaque]
pub(crate) open spec fn small_launch() -> Launch {
    let slot = |b: nat| ArgSlot::Ptr { buffer: BufferId(b), offset: just_term(0) };
    Launch {
        kernel: KernelId(0),
        rank: RankId(0),
        device: DeviceId(0),
        digest: Seq::empty(),
        grid: Seq::empty(),
        block: Seq::empty(),
        peer: None,
        slots: seq![slot(0), slot(1), slot(2)],
        comm: None,
    }
}

/// An event of that launch with these views.
pub(crate) open spec fn event_with(reads: Seq<View>, writes: Seq<View>) -> AtomicEvent {
    AtomicEvent {
        launches: seq![small_launch()],
        preds: Seq::empty(),
        reads,
        writes,
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// The one operator, of both inputs.
pub(crate) open spec fn small_node() -> BodyNode {
    BodyNode { op: OpId(0), args: seq![Operand::Input(0), Operand::Input(1)], len: just_term(1) }
}

/// The one output, at the first byte of buffer `b`.
pub(crate) open spec fn left_at(b: nat, source: Operand) -> Output {
    Output { view: spot(b), source, live: Seq::empty(), pin: no_pin() }
}

/// `n` and `k` times the launch's own number, how many rows are live.
pub(crate) open spec fn with_live(n: int, k: int) -> Affine {
    Affine {
        linear: Linear {
            constant: n,
            terms: seq![(k, Var::Param(ParamId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The fact that `a` is not negative.
pub(crate) open spec fn not_negative(a: Affine) -> MemAssert {
    MemAssert::AllHold { rank: 0, bounds: Seq::empty(), guards: Seq::empty(), conclusion: a }
}

/// What the unit asks of that number: 0 or 1. The arrays have one row.
#[verifier::opaque]
pub(crate) open spec fn live_facts() -> Seq<MemAssert> {
    seq![not_negative(with_live(0, 1)), not_negative(with_live(1, -1))]
}

/// How many rows a launch says are live, if it says so.
pub(crate) open spec fn live_in(args: Args) -> Option<int> {
    if args.ints.contains_key(ParamId(0)) {
        Some(args.ints[ParamId(0)])
    } else {
        None
    }
}

/// The unit: buffers 0 and 1 in, buffer 2 out, an item a live row, one operator. `lemma_small_unit`
/// says its parts.
#[verifier::opaque]
pub(crate) open spec fn small_unit() -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                int_pre: live_facts(),
                ..event_with(seq![spot(0), spot(1)], seq![spot(2)])
            },
        ],
        items: with_live(0, 1),
        inputs: seq![spot_port(0), spot_port(1)],
        body: seq![small_node()],
        outputs: seq![left_at(2, Operand::Body(0))],
    }
}

/// The parts of the unit.
pub(crate) proof fn lemma_small_unit()
    ensures
        ({
            let k = small_unit();
            &&& one_launch(k) && launch_of(k) == small_launch()
            &&& k.events[0].writes == seq![spot(2)] && k.events[0].int_pre == live_facts()
                && k.events[0].int_post.len() == 0
            &&& k.items == with_live(0, 1) && k.inputs == seq![spot_port(0), spot_port(1)]
            &&& k.body == seq![small_node()] && k.outputs == seq![left_at(2, Operand::Body(0))]
        }),
{
    reveal(small_unit);
}

/// Buffer `b`.
pub(crate) open spec fn buffer(b: int) -> BufferId {
    BufferId(b as nat)
}

/// A byte's number.
pub(crate) open spec fn number_of(b: u8) -> real {
    b as real - 128real
}

/// Bytes as `number_of` reads them.
pub(crate) open spec fn small_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>| Scalar::Finite(number_of(bs[0][0])),
        float: ISet::empty(),
    }
}

/// The unit's operator is `f` of its two numbers, and nothing else is accepted.
pub(crate) open spec fn small_sem(f: spec_fn(real, real) -> real) -> Sem {
    let exact = |op: OpId, ins: Seq<Seq<Tensor>>| Some(seq![f(ins[0][0][0], ins[1][0][0])]);
    Sem {
        policy: OperatorSemantics {
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| exact(op, ins) == Some(t),
            exact,
        },
        codecs: small_codecs(),
    }
}

/// Floats are read by the one codec there is.
pub(crate) open spec fn small_reading() -> ByteReading {
    ByteReading {
        codecs: small_codecs(),
        codec: |e: Element| CodecId(0),
        kernels: |k, xs, n| |c: int, i: HloIndex| HloNum::Unknown,
    }
}

/// One float of one byte, as a value of rows.
pub(crate) open spec fn one_float() -> Ty {
    Ty { element: Element::F8E4M3Fn, shape: seq![1u64, 1u64] }
}

/// A program on `chips` chips that takes the two numbers, on the chips `first` and `second`, and
/// leaves `out` where `left` says.
pub(crate) open spec fn small_program(
    chips: nat,
    first: ChipPlace,
    second: ChipPlace,
    out: HloMeaning,
    left: ChipPlace,
) -> Program {
    Program {
        chips,
        takes: seq![
            ProgramTaken { array: Array { ty: one_float(), place: first }, slot: 0 },
            ProgramTaken { array: Array { ty: one_float(), place: second }, slot: 1 },
        ],
        outputs: seq![out],
        gives: seq![
            ProgramGiven {
                array: Array { ty: one_float(), place: left },
                into: ResultPlace::Fresh(2),
            },
        ],
    }
}

// ---------------------------------------------------------------- What the unit's words evaluate
// to
/// Numbers are numbers.
pub(crate) proof fn lemma_just(m: Mem, args: Args, pt: Point, n: int)
    ensures
        eval_linear(args, pt, just(n)) == Some(n),
        eval_affine(m, args, pt, just_term(n)) == Some(n),
{
    reveal(just);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// Pointer `b` of the launch is the first byte of buffer `b`.
pub(crate) proof fn lemma_pointers(m: Mem, args: Args, b: int)
    requires
        0 <= b < 3,
    ensures
        pointed(small_launch(), args, m, b) == if args.base.contains_key(buffer(b)) {
            Some(args.base[buffer(b)])
        } else {
            None
        },
{
    reveal(small_launch);
    reveal(pointed);
    lemma_just(m, args, Seq::empty(), 0);
    assert(small_launch().slots[b] == ArgSlot::Ptr { buffer: buffer(b), offset: just_term(0) });
    let a = args.base[buffer(b)];
    assert(addr_plus(a, 0) == a);
}

/// The one cell of a `spot`.
spec fn spot_cell(b: nat) -> Cell {
    Cell { buffer: BufferId(b), offset: just_term(0), dtype: DType { width: 1 } }
}

/// The parts of a `spot`.
proof fn lemma_spot_parts(b: nat)
    ensures
        ({
            let v = spot(b);
            &&& v.rank == 3 && v.guards.len() == 0 && v.bounds.len() == 3
            &&& v.bounds[0] == just(1) && v.bounds[1] == just(1) && v.bounds[2] == just(1)
            &&& v.cells.len() == 1 && v.cells[0] == spot_cell(b)
            &&& v.write_units.len() == 1 && v.write_units[0] == spot_cell(b)
            &&& v.codec == CodecId(0) && v.lane == just(0)
        }),
{
    reveal(spot);
}

/// Where each of three bounds is 1, a view without conditions has the point of zeros alone.
proof fn lemma_point_of_zeros(m: Mem, args: Args, v: View, pt: Point)
    requires
        v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0,
        eval_linear(args, pt, v.bounds[0]) == Some(1int),
        eval_linear(args, pt, v.bounds[1]) == Some(1int),
        eval_linear(args, pt, v.bounds[2]) == Some(1int),
    ensures
        point_ok(m, args, v, pt) <==> pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && pt[2] == 0,
{
    if pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && pt[2] == 0 {
        assert forall|k: int| 0 <= k < 3 implies match #[trigger] eval_linear(
            args,
            pt,
            v.bounds[k],
        ) {
            Some(b) => 0 <= pt[k] < b,
            None => false,
        } by {
            assert(k == 0 || k == 1 || k == 2);
        }
    }
}

/// Which points a `spot` has, for one.
proof fn lemma_spot_point(m: Mem, args: Args, b: nat, pt: Point)
    ensures
        point_ok(m, args, spot(b), pt) <==> pt == the_point(),
{
    lemma_spot_parts(b);
    lemma_just(m, args, pt, 1);
    lemma_point_of_zeros(m, args, spot(b), pt);
    if pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && pt[2] == 0 {
        assert(pt =~= the_point());
    }
}

/// A `spot` has one point.
proof fn lemma_spot_points(m: Mem, args: Args, b: nat)
    ensures
        forall|pt: Point| #[trigger] point_ok(m, args, spot(b), pt) <==> pt == the_point(),
{
    assert forall|pt: Point| #[trigger] point_ok(m, args, spot(b), pt) <==> pt == the_point() by {
        lemma_spot_point(m, args, b, pt);
    }
}

/// The byte at the base of buffer `b`, as a contract reads it.
pub(crate) open spec fn read_at(cx: CodecEnv, m: Mem, args: Args, b: nat) -> Option<Scalar> {
    match read_bytes(m, args.base[BufferId(b)], 1) {
        Some(bs) => Some((cx.decode)(CodecId(0), 0, seq![bs])),
        None => None,
    }
}

/// Its cell begins there.
proof fn lemma_spot_cell(m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        spot(b).cells.len() == 1 && spot(b).write_units.len() == 1,
        spot(b).cells[0] == spot(b).write_units[0],
        spot(b).cells[0].dtype.width == 1,
        cell_addr(m, args, the_point(), spot(b).cells[0]) == Some(args.base[BufferId(b)]),
{
    lemma_spot_parts(b);
    lemma_just(m, args, the_point(), 0);
    let base = args.base[BufferId(b)];
    assert(addr_plus(base, 0) == base);
}

/// What a contract reads at the point.
proof fn lemma_spot_scalar(cx: CodecEnv, m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        view_scalar(cx, m, args, spot(b), the_point()) == read_at(cx, m, args, b),
{
    let (v, pt) = (spot(b), the_point());
    lemma_spot_cell(m, args, b);
    assert(v.codec == CodecId(0) && eval_linear(args, pt, v.lane) == Some(0int)) by {
        lemma_spot_parts(b);
        lemma_just(m, args, pt, 0);
    }
    lemma_one_cell(cx, m, args, v, pt);
}

/// What a write there may store.
proof fn lemma_spot_bytes(m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        cells_bytes(m, args, the_point(), spot(b).write_units) == byte_range(
            args.base[BufferId(b)],
            1,
        ),
{
    let (v, pt, bytes) = (spot(b), the_point(), byte_range(args.base[BufferId(b)], 1));
    lemma_spot_cell(m, args, b);
    assert(cell_bytes(m, args, pt, v.write_units[0]) == bytes);
    assert(cells_bytes(m, args, pt, v.write_units) =~= bytes);
}

/// A `spot` has one point, and there the byte at the buffer's base.
pub(crate) proof fn lemma_spot(cx: CodecEnv, m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        forall|pt: Point| #[trigger] point_ok(m, args, spot(b), pt) <==> pt == the_point(),
        view_scalar(cx, m, args, spot(b), the_point()) == read_at(cx, m, args, b),
        cells_bytes(m, args, the_point(), spot(b).write_units) == byte_range(
            args.base[BufferId(b)],
            1,
        ),
{
    lemma_spot_points(m, args, b);
    lemma_spot_scalar(cx, m, args, b);
    lemma_spot_bytes(m, args, b);
}

/// The run of one number that a `spot` is.
pub(crate) open spec fn spot_run(b: nat) -> RowRun {
    RowRun {
        array: ArrayIn { buffer: BufferId(b), start: 0, element: Element::F8E4M3Fn },
        row: 0,
        first: 0,
        width: 1,
        count: 1,
        shared: true,
    }
}

/// A `spot` reads that run: a row of one number has a place without the element's coordinate.
pub(crate) proof fn lemma_spot_stands(b: nat)
    ensures
        stands_in(as_port(spot(b)), small_reading(), spot_run(b)),
{
    let (p, v, at) = (as_port(spot(b)), spot(b), spot_run(b));
    lemma_spot_parts(b);
    assert(p.members == just_term(1)) by {
        reveal(just);
    }
    assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
        lemma_no_pin();
        lemma_just(m, args, seq![i], 1);
    }
    let nothing = Mem { bytes: IMap::empty() };
    assert forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[1]) == Some(1int) by {
        lemma_just(nothing, args, pt, 1);
    }
    assert forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(1int) by {
        lemma_just(nothing, args, pt, 1);
    }
    assert forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.lane) == Some(0int) by {
        lemma_just(nothing, args, pt, 0);
    }
    assert forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.count implies #[trigger] eval_affine(m, args, point_of(i, e), v.cells[0].offset)
        == Some(at.array.start + number_at(at, i, e) * width(at.array.element)) by {
        assert(number_at(at, i, e) == 0);
        lemma_just(m, args, point_of(i, e), 0);
    }
    reveal(stands_in);
}

/// What an event that writes the first byte of buffer `b` alone may store.
pub(crate) proof fn lemma_may_store(m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        views_write_bytes(m, args, seq![spot(b)]) == byte_range(args.base[BufferId(b)], 1),
{
    let (vs, bytes) = (seq![spot(b)], byte_range(args.base[BufferId(b)], 1));
    lemma_spot_points(m, args, b);
    lemma_spot_bytes(m, args, b);
    let one = view_write_bytes(m, args, spot(b));
    assert(one =~= bytes) by {
        assert(point_ok(m, args, spot(b), the_point()));
    }
    assert(vs[0] == spot(b));
    assert(views_write_bytes(m, args, vs) =~= bytes);
}

/// The one element of a `spot`'s port is that byte.
proof fn lemma_port_element(cx: CodecEnv, m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        elem_at(cx, m, args, spot_port(b), 0, 0, 0) == read_at(cx, m, args, b),
{
    let p = spot_port(b);
    lemma_spot_points(m, args, b);
    lemma_spot_scalar(cx, m, args, b);
    assert(elem_point(m, args, p.view, 0, 0, 0) == Some(the_point())) by {
        assert(spot(b).rank == 3) by {
            lemma_spot_parts(b);
        }
        assert(point_ok(m, args, spot(b), seq![0, 0, 0]));
        reveal(elem_point);
        reveal_with_fuel(first_point, 1);
    }
    assert(!zero_at(m, args, p, the_point()));
}

/// The port has one member for item 0, of one number.
proof fn lemma_port_counts(m: Mem, args: Args, b: nat)
    ensures
        member_count(m, args, spot_port(b), 0) == 1,
        member_len(args, spot_port(b).view, 0, 0) == 1,
{
    let p = spot_port(b);
    assert(member_count(m, args, p, 0) == 1) by {
        lemma_no_pin();
        lemma_just(m, args, seq![0int], 1);
    }
    assert(member_len(args, p.view, 0, 0) == 1) by {
        lemma_spot_parts(b);
        lemma_just(m, args, seq![0int, 0int], 1);
    }
}

/// A member of one element is that element, where it is a number.
proof fn lemma_one_element_member(cx: CodecEnv, m: Mem, args: Args, p: Port)
    requires
        member_len(args, p.view, 0, 0) == 1,
    ensures
        member_tensor(cx, m, args, p, 0, 0) == match elem_at(cx, m, args, p, 0, 0, 0) {
            Some(Scalar::Finite(r)) => Some(seq![r]),
            _ => None,
        },
{
    let t = member_tensor(cx, m, args, p, 0, 0);
    match elem_at(cx, m, args, p, 0, 0, 0) {
        Some(Scalar::Finite(r)) => {
            assert(t->0 =~= seq![r]);
        },
        _ => {
            assert(t is None);
        },
    }
}

/// **The port has one member for item 0, of one number**, where the byte is one.
pub(crate) proof fn lemma_port_member(cx: CodecEnv, m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        member_count(m, args, spot_port(b), 0) == 1,
        member_tensor(cx, m, args, spot_port(b), 0, 0) == match read_at(cx, m, args, b) {
            Some(Scalar::Finite(r)) => Some(seq![r]),
            _ => None,
        },
{
    lemma_port_counts(m, args, b);
    lemma_port_element(cx, m, args, b);
    lemma_one_element_member(cx, m, args, spot_port(b));
}

/// The port's tensors of item 0: the one, if it is there.
proof fn lemma_port_all(cx: CodecEnv, m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        port_tensors(cx, m, args, spot_port(b), 0) == match read_at(cx, m, args, b) {
            Some(Scalar::Finite(r)) => Some(seq![seq![r]]),
            _ => None,
        },
{
    lemma_port_member(cx, m, args, b);
    let p = spot_port(b);
    let one = member_tensor(cx, m, args, p, 0, 0);
    let all = port_tensors(cx, m, args, p, 0);
    if one is Some {
        assert(all->0 =~= seq![one->0]);
    } else {
        assert(all is None);
    }
}

/// The port's tensors as the case's codec reads them.
proof fn lemma_port_number(m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        port_tensors(small_codecs(), m, args, spot_port(b), 0) == match read_bytes(
            m,
            args.base[BufferId(b)],
            1,
        ) {
            Some(x) => Some(seq![seq![number_of(x[0])]]),
            None => None,
        },
{
    let cx = small_codecs();
    lemma_port_all(cx, m, args, b);
    if let Some(x) = read_bytes(m, args.base[BufferId(b)], 1) {
        assert((cx.decode)(CodecId(0), 0, seq![x]) == Scalar::Finite(number_of(x[0])));
        assert(read_at(cx, m, args, b) == Some(Scalar::Finite(number_of(x[0]))));
    }
}

/// The inputs of a contract with two ports.
proof fn lemma_two_inputs(cx: CodecEnv, m: Mem, args: Args, k: KernelContract, i: int)
    requires
        k.inputs.len() == 2,
    ensures
        ({
            let all = item_inputs(cx, m, args, k, i);
            let first = port_tensors(cx, m, args, k.inputs[0], i);
            let second = port_tensors(cx, m, args, k.inputs[1], i);
            &&& all is Some <==> first is Some && second is Some
            &&& all is Some ==> all->0.len() == 2 && all->0[0] == first->0 && all->0[1] == second->0
        }),
{
    let all = item_inputs(cx, m, args, k, i);
    let first = port_tensors(cx, m, args, k.inputs[0], i);
    let second = port_tensors(cx, m, args, k.inputs[1], i);
    if first is Some && second is Some {
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] port_tensors(
            cx,
            m,
            args,
            k.inputs[p],
            i,
        )) is Some by {
            assert(p == 0 || p == 1);
        }
    }
}

/// The numbers `a` and `b` as the inputs of an item: two ports of one tensor of one number.
#[verifier::opaque]
pub(crate) open spec fn two_numbers(a: real, b: real) -> Seq<Seq<Tensor>> {
    seq![seq![seq![a]], seq![seq![b]]]
}

/// Two ports of such numbers are that.
proof fn lemma_are_two(s: Seq<Seq<Tensor>>, a: real, b: real)
    requires
        s.len() == 2 && s[0] == seq![seq![a]] && s[1] == seq![seq![b]],
    ensures
        s == two_numbers(a, b),
{
    reveal(two_numbers);
    assert(s =~= seq![seq![seq![a]], seq![seq![b]]]);
}

/// The operator's two operands are the item's inputs.
pub(crate) proof fn lemma_operands(ev: UnitEvent, a: real, b: real)
    ensures
        body_ins(small_unit(), ev, two_numbers(a, b), 0, 0) == two_numbers(a, b),
{
    let (k, ins) = (small_unit(), two_numbers(a, b));
    assert(k.body[0].args == seq![Operand::Input(0), Operand::Input(1)]) by {
        lemma_small_unit();
    }
    assert(ins.len() == 2) by {
        reveal(two_numbers);
    }
    assert(body_ins(k, ev, ins, 0, 0) =~= ins);
}

/// The exact operator of two numbers.
pub(crate) proof fn lemma_exact(f: spec_fn(real, real) -> real, op: OpId, a: real, b: real)
    ensures
        forall|t: Tensor| #[trigger]
            (exact_policy(small_sem(f).policy).rel)(op, two_numbers(a, b), t) <==> t == seq![
                f(a, b),
            ],
        (exact_policy(small_sem(f).policy).exact)(op, two_numbers(a, b)) is Some,
{
    reveal(two_numbers);
}

/// An output of one number `q` is stored where the byte stands for it.
pub(crate) proof fn lemma_stored_number(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    b: nat,
    source: Operand,
    q: real,
    vals: Seq<Tensor>,
)
    requires
        args.base.contains_key(BufferId(b)),
        vals.len() == 1 && vals[0] == seq![q],
    ensures
        output_stored(cx, m, args, left_at(b, source), 0, vals) <==> read_at(cx, m, args, b)
            == Some(Scalar::Finite(q)),
{
    lemma_spot(cx, m, args, b);
    let out = left_at(b, source);
    assert(point_ok(m, args, out.view, the_point()));
}

/// The unit has one item, and its node one number.
pub(crate) proof fn lemma_small_counts(m: Mem, args: Args)
    ensures
        live_in(args) matches Some(n) ==> item_count(m, args, small_unit()) == n,
        body_len(m, args, small_unit(), 0, 0) == Some(1int),
{
    lemma_small_unit();
    lemma_with_live(m, args, 0, 1);
    lemma_just(m, args, seq![0int], 1);
}

/// The unit's facts hold of a launch with no live row, or one.
pub(crate) proof fn lemma_small_facts(m: Mem, args: Args)
    ensures
        ints_hold(small_unit().events[0].int_pre, m, args) <==> (live_in(args) matches Some(n) && 0
            <= n <= 1),
{
    lemma_small_unit();
    lemma_with_live(m, args, 0, 1);
    lemma_with_live(m, args, 1, -1);
    lemma_not_negative(m, args, with_live(0, 1));
    lemma_not_negative(m, args, with_live(1, -1));
    let facts = live_facts();
    assert(facts.len() == 2 && facts[0] == not_negative(with_live(0, 1)) && facts[1]
        == not_negative(with_live(1, -1))) by {
        reveal(live_facts);
    }
    if ints_hold(facts, m, args) {
        assert(!(facts[0] is Stores) && !(facts[1] is Stores));
    }
}

/// The value of such a term.
proof fn lemma_with_live(m: Mem, args: Args, n: int, k: int)
    ensures
        eval_affine(m, args, Seq::empty(), with_live(n, k)) == match live_in(args) {
            Some(x) => Some(n + k * x),
            None => None,
        },
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// Such a fact holds just where its term has a value that is not negative.
proof fn lemma_not_negative(m: Mem, args: Args, a: Affine)
    ensures
        holds(no_codecs(), m, args, IMap::empty(), not_negative(a), IMap::empty()) <==> (
        eval_affine(m, args, Seq::empty(), a) matches Some(x) && x >= 0),
{
    let none = Seq::<Linear>::empty();
    assert(in_box(args, Seq::empty(), 0, none));
    assert forall|pt: Point| #[trigger] in_box(args, pt, 0, none) implies pt == Seq::<
        int,
    >::empty() by {
        assert(pt =~= Seq::<int>::empty());
    }
}

/// The unit's inputs are numbers just when both bytes are there, and then they are those.
pub(crate) proof fn lemma_small_inputs(m: Mem, args: Args)
    requires
        args.base.contains_key(BufferId(0)),
        args.base.contains_key(BufferId(1)),
    ensures
        item_inputs(small_codecs(), m, args, small_unit(), 0) == match (
            read_bytes(m, args.base[BufferId(0)], 1),
            read_bytes(m, args.base[BufferId(1)], 1),
        ) {
            (Some(x), Some(y)) => Some(two_numbers(number_of(x[0]), number_of(y[0]))),
            _ => None,
        },
{
    let (cx, k) = (small_codecs(), small_unit());
    assert(k.inputs.len() == 2 && k.inputs[0] == spot_port(0) && k.inputs[1] == spot_port(1)) by {
        lemma_small_unit();
    }
    lemma_two_inputs(cx, m, args, k, 0);
    lemma_port_number(m, args, 0);
    lemma_port_number(m, args, 1);
    let all = item_inputs(cx, m, args, k, 0);
    let first = read_bytes(m, args.base[BufferId(0)], 1);
    let second = read_bytes(m, args.base[BufferId(1)], 1);
    if first is Some && second is Some {
        lemma_are_two(all->0, number_of(first->0[0]), number_of(second->0[0]));
    } else {
        assert(all is None);
    }
}

} // verus!

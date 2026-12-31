//! **A run that cuts a weight of codes and scales meets its contract.** The weight is codes, a byte
//! a number, with the scales behind them, one for a block of numbers. The contract is a slice's
//! (`host_slice_spec`): the same launch and the same operator. Its views are others: a number is
//! decoded from two cells, its code and the scale of its block, at the places that the serving
//! plan's own view gives them (`coded_view`).
//!
//! The codes are one cut and the scales another (`crate::scaled`). So a number of the part reads
//! the same five bytes that it reads in the whole, and is the same number in any format.
use crate::scaled::ScaleBlocks;
use crate::slice::HostSlice;
use super::HostSliceSpec;
use coral_spec::model::eval::CodecId;
use coral_spec::execution::memory::BufferId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::{
        constant_affine, element_point, host_slice_spec, lemma_meets_one, lemma_shape, lemma_value,
        constant_linear, op_is_slice, part_of,
    },
    crate::scaled::{lemma_scale_taken, part_line, scale_of, scales_cut},
    crate::slice::{lemma_cuts_inside, lemma_part_byte, slice_byte, slice_elem},
    coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::{CodecEnv, Scalar, Sem, Tensor},
    coral_spec::execution::memory::{*, View},
    coral_spec::execution::run::event_writes_buffer,
    vstd::arithmetic::{
        div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse},
        mul::{
            lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
            lemma_mul_is_distributive_add, lemma_mul_unary_negation,
        },
    },
};

verus! {

/// **One unit, as its contract names it**: a slice of the codes, the blocks, the slice of the
/// scales, and the lines of the whole and of the part.
pub ghost struct ScaledSpec {
    /// The cut of the codes, with the plan's names of a slice.
    pub cut: HostSliceSpec,
    /// Which numbers share a scale, in the whole.
    pub blocks: ScaleBlocks,
    /// The cut of the scales.
    pub scales: HostSlice,
    /// The lines of the whole.
    pub whole_rows: nat,
    /// The lines of the part.
    pub part_rows: nat,
    /// The numbers of a line of the part.
    pub part_line: nat,
}

/// **Codes with their scales behind them**: `rows` lines of `line` numbers from byte `base` of
/// `buffer`, and a scale of four bytes for each block.
pub ghost struct Coded {
    /// The buffer.
    pub buffer: BufferId,
    /// The first code's byte in it.
    pub base: nat,
    /// The lines.
    pub rows: nat,
    /// The numbers of a line.
    pub line: nat,
    /// The size of a block; its own `line` is not read.
    pub blocks: ScaleBlocks,
    /// The number format.
    pub codec: CodecId,
}

/// The whole weight, as codes with their scales behind them.
// verus-lint: allow(no-new-open-spec): six fields, each as it is
pub open spec fn whole_coded(u: ScaledSpec) -> Coded {
    Coded {
        buffer: u.cut.src,
        base: u.cut.src_at,
        rows: u.whole_rows,
        line: u.blocks.line as nat,
        blocks: u.blocks,
        codec: u.cut.codec,
    }
}

/// The part, as codes with their scales behind them.
// verus-lint: allow(no-new-open-spec): six fields, each as it is
pub open spec fn part_coded(u: ScaledSpec) -> Coded {
    Coded {
        buffer: u.cut.dst,
        base: u.cut.dst_at,
        rows: u.part_rows,
        line: u.part_line,
        blocks: u.blocks,
        codec: u.cut.codec,
    }
}

/// `x - size * p - i`, where coordinate `p + 1` is `i`; or the same with each sign turned. Both are
/// not negative exactly where `x` is `size * p + i`.
spec fn step(x: nat, size: nat, p: nat, up: bool) -> Affine {
    let k = if up {
        1int
    } else {
        -1int
    };
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![
                (k, Var::Dim(DimId(x))),
                (
                    if up {
                        -(size as int)
                    } else {
                        size as int
                    },
                    Var::Dim(DimId(p)),
                ),
                (-k, Var::Dim(DimId((p + 1) as nat))),
            ],
            stride_terms: seq![],
        },
        words: seq![],
    }
}

/// The cell of a code: byte `base` and the number of the element.
spec fn code_cell(c: Coded) -> Cell {
    Cell {
        buffer: c.buffer,
        offset: Affine {
            linear: Linear {
                constant: c.base as int,
                terms: seq![(1int, Var::Dim(DimId(2)))],
                stride_terms: seq![],
            },
            words: seq![],
        },
        dtype: DType { width: 1 },
    }
}

/// The cell of a scale: behind all codes, row by row of blocks.
spec fn scale_cell(c: Coded) -> Cell {
    Cell {
        buffer: c.buffer,
        offset: Affine {
            linear: Linear {
                constant: (c.base + c.rows * c.line) as int,
                terms: seq![
                    (4 * (c.line / c.blocks.along as nat) as int, Var::Dim(DimId(5))),
                    (4int, Var::Dim(DimId(7))),
                ],
                stride_terms: seq![],
            },
            words: seq![],
        },
        dtype: DType { width: 4 },
    }
}

/// The bounds of the nine coordinates.
#[verifier::opaque]
spec fn coded_bounds(c: Coded) -> Seq<Linear> {
    let (down, along) = (c.blocks.down as nat, c.blocks.along as nat);
    seq![
        constant_linear(1),
        constant_linear(1),
        constant_linear((c.rows * c.line) as int),
        constant_linear(c.rows as int),
        constant_linear(c.line as int),
        constant_linear((c.rows / down) as int),
        constant_linear(down as int),
        constant_linear((c.line / along) as int),
        constant_linear(along as int),
    ]
}

/// The guards that take the number apart, its line and its place in it.
#[verifier::opaque]
spec fn coded_guards(c: Coded) -> Seq<Affine> {
    let (down, along) = (c.blocks.down as nat, c.blocks.along as nat);
    seq![
        step(2, c.line, 3, true),
        step(2, c.line, 3, false),
        step(3, down, 5, true),
        step(3, down, 5, false),
        step(4, along, 7, true),
        step(4, along, 7, false),
    ]
}

/// **The view of codes and scales**, term for term as a kernel's contract has it: coordinate 2 is
/// the number, 3 and 4 its line and its place in it, 5 and 7 the block of each, 6 and 8 the places
/// in the block.
pub closed spec fn coded_view(c: Coded) -> View {
    View {
        rank: 9,
        bounds: coded_bounds(c),
        guards: coded_guards(c),
        cells: seq![code_cell(c), scale_cell(c)],
        write_units: seq![],
        codec: c.codec,
        lane: constant_linear(0),
    }
}

/// **The same as the unit stores it**: each number owns the byte of its code. The scale is one cell
/// for all numbers of a block, so none owns it; the event says that write.
pub closed spec fn stored_view(c: Coded) -> View {
    View { write_units: seq![code_cell(c)], ..coded_view(c) }
}

/// The bytes that a view owns change neither its points nor what is read there.
proof fn lemma_stored_view(cx: CodecEnv, m: Mem, args: Args, c: Coded, pt: Point)
    ensures
        point_ok(m, args, stored_view(c), pt) == point_ok(m, args, coded_view(c), pt),
        view_scalar(cx, m, args, stored_view(c), pt) == view_scalar(cx, m, args, coded_view(c), pt),
{
}

/// Byte `pt[0]` of the block of bytes that begins at byte `at` of `b`.
spec fn byte_cell(b: BufferId, at: nat) -> Cell {
    Cell {
        buffer: b,
        offset: Affine {
            linear: Linear {
                constant: at as int,
                terms: seq![(1int, Var::Dim(DimId(0)))],
                stride_terms: seq![],
            },
            words: seq![],
        },
        dtype: DType { width: 1 },
    }
}

/// `n` bytes from byte `at` of buffer `b`, as an event reads or writes them.
pub closed spec fn bytes_view(b: BufferId, at: nat, n: nat, written: bool) -> View {
    View {
        rank: 1,
        bounds: seq![constant_linear(n as int)],
        guards: seq![],
        cells: seq![byte_cell(b, at)],
        write_units: if written {
            seq![byte_cell(b, at)]
        } else {
            seq![]
        },
        codec: CodecId(0),
        lane: constant_linear(0),
    }
}

/// The bytes of the whole: its codes and its scales.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn whole_bytes(u: ScaledSpec) -> nat {
    u.cut.slice.src_len() + u.scales.src_len()
}

/// The bytes of the part.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn part_bytes(u: ScaledSpec) -> nat {
    u.cut.slice.len() + u.scales.len()
}

/// **The contract of unit `u`**: the slice's launch and operator, each event view one block of
/// bytes, and the whole and the part as codes and scales.
#[verifier::opaque]
pub closed spec fn host_scaled_spec(u: ScaledSpec) -> KernelContract {
    let cut = host_slice_spec(u.cut);
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: cut.events[0].launches,
                preds: seq![],
                reads: seq![bytes_view(u.cut.src, u.cut.src_at, whole_bytes(u), false)],
                writes: seq![bytes_view(u.cut.dst, u.cut.dst_at, part_bytes(u), true)],
                int_pre: seq![],
                int_post: seq![],
            },
        ],
        items: constant_affine(1),
        inputs: seq![port(coded_view(whole_coded(u)), constant_affine(1))],
        body: cut.body,
        outputs: seq![
            Output {
                view: stored_view(part_coded(u)),
                source: Operand::Body(0),
                live: seq![],
                pin: no_pin(),
            },
        ],
    }
}

/// **The numbers of the unit fit each other**: the codes are a byte each, the scales' cut belongs
/// to the codes', and the whole and the part are whole lines and whole blocks.
#[verifier::opaque]
pub open spec fn scaled_ok(u: ScaledSpec) -> bool {
    let (s, b) = (u.cut.slice, u.blocks);
    &&& u.cut.op is Some && s.wf() && s.width == 1
    &&& scales_cut(s, b, u.scales) && u.scales.width == 4
    &&& u.whole_rows * b.line as nat == s.whole() && u.whole_rows % b.down as nat == 0
    &&& u.part_line == part_line(s, b) && u.part_rows * u.part_line == s.part()
    &&& u.part_rows % b.down as nat == 0 && u.part_line % b.along as nat == 0
}

/// **The cut `s` moved bytes**: from address `a` of memory `m0` to address `d` of memory `m1`, all
/// of them there.
#[verifier::opaque]
pub open spec fn moved(m0: Mem, m1: Mem, a: Addr, d: Addr, s: HostSlice) -> bool {
    &&& forall|i: int| 0 <= i < s.src_len() ==> #[trigger] m0.bytes.contains_key(addr_plus(a, i))
    &&& forall|y: int|
        0 <= y < s.len() ==> #[trigger] m1.bytes.contains_key(addr_plus(d, y))
            && m1.bytes[addr_plus(d, y)] == m0.bytes[addr_plus(a, slice_byte(s, y))]
}

/// The whole's first byte.
// verus-lint: allow(no-new-open-spec): one address
pub open spec fn src_first(u: ScaledSpec, args: Args) -> Addr {
    addr_plus(args.base[u.cut.src], u.cut.src_at as int)
}

/// The part's first byte.
// verus-lint: allow(no-new-open-spec): one address
pub open spec fn dst_first(u: ScaledSpec, args: Args) -> Addr {
    addr_plus(args.base[u.cut.dst], u.cut.dst_at as int)
}

/// The body value that a run of `u` has: the slice of the decoded weight.
pub closed spec fn host_scaled_body(sem: Sem, u: ScaledSpec, m0: Mem, args: Args) -> IMap<
    (int, int),
    Tensor,
> {
    match item_inputs(sem.codecs, m0, args, host_scaled_spec(u), 0) {
        Some(ins) => IMap::empty().insert((0int, 0int), part_of(u.cut.slice, ins[0][0])),
        None => IMap::empty(),
    }
}

/// **A run of unit `u`**: one event that loaded the whole alone and stored the part alone; the
/// codes are one cut and the scales, behind them on both sides, the other.
#[verifier::opaque]
pub open spec fn host_scaled_run(sem: Sem, u: ScaledSpec, ev: UnitEvent) -> bool {
    let (s, e, a, d) = (u.cut.slice, ev.events[0], src_first(u, ev.args), dst_first(u, ev.args));
    &&& ev.events.len() == 1
    &&& ev.args.base.contains_key(u.cut.src) && ev.args.base.contains_key(u.cut.dst)
    &&& moved(e.m0, e.m1, a, d, s)
    &&& moved(e.m0, e.m1, addr_plus(a, s.src_len() as int), addr_plus(d, s.len() as int), u.scales)
    &&& e.loads.subset_of(byte_range(a, whole_bytes(u)))
    &&& e.stores.subset_of(byte_range(d, part_bytes(u)))
    &&& same_outside(e.m0, e.m1, e.stores)
    &&& ev.body_values == host_scaled_body(sem, u, e.m0, ev.args)
}

// ---------------------------------------------------------------- The points of the view
/// How far coordinate `x` is from `size * p + i`, where coordinate `p + 1` is `i`.
spec fn off(pt: Point, x: nat, size: nat, p: nat) -> int {
    pt[x as int] - size * pt[p as int] - pt[p as int + 1]
}

/// The value of a guard: how far `x` is from the split, or the same with its sign turned.
proof fn lemma_step(m: Mem, args: Args, pt: Point, x: nat, size: nat, p: nat, up: bool)
    requires
        x < pt.len(),
        p + 1 < pt.len(),
    ensures
        eval_affine(m, args, pt, step(x, size, p, up)) == Some(
            if up {
                off(pt, x, size, p)
            } else {
                -off(pt, x, size, p)
            },
        ),
{
    reveal_with_fuel(sum_terms, 4);
    let a = step(x, size, p, up);
    let (t, q, i) = (a.linear.terms, pt[p as int], pt[p as int + 1]);
    let first = pt[x as int];
    lemma_mul_unary_negation(size as int, q);
    lemma_mul_basics(first);
    lemma_mul_basics(i);
    lemma_mul_unary_negation(1, first);
    lemma_mul_unary_negation(1, i);
    if up {
        assert(t[0] == (1int, Var::Dim(DimId(x))) && t[1] == (-(size as int), Var::Dim(DimId(p)))
            && t[2] == (-1int, Var::Dim(DimId((p + 1) as nat))));
        assert(sum_terms(args, pt, t, 1) == Some(pt[x as int]));
        assert(sum_terms(args, pt, t, 2) == Some(pt[x as int] - size * q));
        assert(sum_terms(args, pt, t, 3) == Some(pt[x as int] - size * q - i));
    } else {
        assert(t[0] == (-1int, Var::Dim(DimId(x))) && t[1] == (size as int, Var::Dim(DimId(p)))
            && t[2] == (1int, Var::Dim(DimId((p + 1) as nat))));
        assert(sum_terms(args, pt, t, 1) == Some(-pt[x as int]));
        assert(sum_terms(args, pt, t, 2) == Some(-pt[x as int] + size * q));
        assert(sum_terms(args, pt, t, 3) == Some(-pt[x as int] + size * q + i));
    }
}

/// **The guards hold where each of the three splits is exact.**
proof fn lemma_guards(m: Mem, args: Args, c: Coded, pt: Point)
    requires
        pt.len() == 9,
    ensures
        guards_hold(m, args, pt, coded_guards(c)) <==> off(pt, 2, c.line, 3) == 0 && off(
            pt,
            3,
            c.blocks.down as nat,
            5,
        ) == 0 && off(pt, 4, c.blocks.along as nat, 7) == 0,
{
    hide(step);
    hide(off);
    hide(eval_affine);
    let gs = coded_guards(c);
    let (down, along) = (c.blocks.down as nat, c.blocks.along as nat);
    assert(gs.len() == 6 && gs[0] == step(2, c.line, 3, true) && gs[1] == step(2, c.line, 3, false)
        && gs[2] == step(3, down, 5, true) && gs[3] == step(3, down, 5, false) && gs[4] == step(
        4,
        along,
        7,
        true,
    ) && gs[5] == step(4, along, 7, false)) by {
        reveal(coded_guards);
    }
    lemma_step(m, args, pt, 2, c.line, 3, true);
    lemma_step(m, args, pt, 2, c.line, 3, false);
    lemma_step(m, args, pt, 3, down, 5, true);
    lemma_step(m, args, pt, 3, down, 5, false);
    lemma_step(m, args, pt, 4, along, 7, true);
    lemma_step(m, args, pt, 4, along, 7, false);
    let (x, y, z) = (off(pt, 2, c.line, 3), off(pt, 3, down, 5), off(pt, 4, along, 7));
    assert(eval_affine(m, args, pt, gs[0]) == Some(x) && eval_affine(m, args, pt, gs[1]) == Some(
        -x,
    ));
    assert(eval_affine(m, args, pt, gs[2]) == Some(y) && eval_affine(m, args, pt, gs[3]) == Some(
        -y,
    ));
    assert(eval_affine(m, args, pt, gs[4]) == Some(z) && eval_affine(m, args, pt, gs[5]) == Some(
        -z,
    ));
}

/// The bounds are numbers.
proof fn lemma_bounds(c: Coded)
    ensures
        ({
            let (bs, down, along) = (coded_bounds(c), c.blocks.down as nat, c.blocks.along as nat);
            &&& bs.len() == 9 && bs[0] == constant_linear(1) && bs[1] == constant_linear(1) && bs[2]
                == constant_linear((c.rows * c.line) as int) && bs[3] == constant_linear(
                c.rows as int,
            )
            &&& bs[4] == constant_linear(c.line as int) && bs[5] == constant_linear(
                (c.rows / down) as int,
            ) && bs[6] == constant_linear(down as int)
            &&& bs[7] == constant_linear((c.line / along) as int) && bs[8] == constant_linear(
                along as int,
            )
        }),
        forall|k: int|
            0 <= k < 9 ==> #[trigger] coded_bounds(c)[k] == constant_linear(
                coded_bounds(c)[k].constant,
            ),
{
    reveal(coded_bounds);
    let bs = coded_bounds(c);
    assert forall|k: int| 0 <= k < 9 implies #[trigger] bs[k] == constant_linear(
        bs[k].constant,
    ) by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5 || k == 6 || k == 7 || k
            == 8);
    }
}

/// A point lies in the box where each coordinate is below its number.
proof fn lemma_box(args: Args, c: Coded, pt: Point)
    ensures
        in_box(args, pt, 9, coded_bounds(c)) <==> pt.len() == 9 && forall|k: int|
            0 <= k < 9 ==> 0 <= #[trigger] pt[k] < coded_bounds(c)[k].constant,
{
    lemma_bounds(c);
    let bs = coded_bounds(c);
    assert forall|k: int| 0 <= k < 9 implies #[trigger] eval_linear(args, pt, bs[k]) == Some(
        bs[k].constant,
    ) by {
        assert(bs[k] == constant_linear(bs[k].constant));
    }
    if in_box(args, pt, 9, bs) {
        assert forall|k: int| 0 <= k < 9 implies 0 <= #[trigger] pt[k] < bs[k].constant by {
            assert(eval_linear(args, pt, bs[k]) == Some(bs[k].constant));
        }
    }
}

/// `x` is `size * p + i`, so `p` is `x / size`.
proof fn lemma_split_by(x: int, size: int, p: int, i: int)
    requires
        x - size * p - i == 0,
        0 <= i < size,
    ensures
        p == x / size,
        i == x % size,
{
    lemma_mul_is_commutative(size, p);
    lemma_fundamental_div_mod_converse(x, size, p, i);
}

/// **A point of the view is one number and its block**: the coordinates that the cells read are
/// those of number `pt[2]`.
proof fn lemma_coded_point(m: Mem, args: Args, c: Coded, pt: Point)
    requires
        point_ok(m, args, coded_view(c), pt),
    ensures
        pt.len() == 9 && pt[0] == 0 && pt[1] == 0,
        0 <= pt[2] < c.rows * c.line,
        pt[5] == pt[2] / c.line as int / c.blocks.down as int,
        pt[7] == pt[2] % c.line as int / c.blocks.along as int,
{
    lemma_box(args, c, pt);
    lemma_bounds(c);
    lemma_guards(m, args, c, pt);
    assert(0 <= pt[0] < 1 && 0 <= pt[1] < 1 && 0 <= pt[2] && 0 <= pt[4] && 0 <= pt[6] && 0
        <= pt[8]);
    lemma_split_by(pt[2], c.line as int, pt[3], pt[4]);
    lemma_split_by(pt[3], c.blocks.down as int, pt[5], pt[6]);
    lemma_split_by(pt[4], c.blocks.along as int, pt[7], pt[8]);
}

/// The point of number `e`.
spec fn number_point(c: Coded, e: int) -> Point {
    let (row, at, down, along) = (
        e / c.line as int,
        e % c.line as int,
        c.blocks.down as int,
        c.blocks.along as int,
    );
    seq![0int, 0int, e, row, at, row / down, row % down, at / along, at % along]
}

/// A number below whole blocks lies in one of them.
proof fn lemma_in_blocks(x: int, n: nat, size: nat)
    requires
        0 <= x < n,
        size >= 1,
        n % size == 0,
    ensures
        0 <= x / size as int && x / (size as int) < n / size,
        0 <= x % size as int && x % (size as int) < size,
        x == size * (x / size as int) + x % size as int,
{
    lemma_fundamental_div_mod(n as int, size as int);
    lemma_mul_is_commutative(size as int, (n / size) as int);
    coral_math::index::lemma_index_digits(x as nat, n / size, size);
    lemma_mul_is_commutative(size as int, x / size as int);
}

/// `number_point` is a point of the view.
proof fn lemma_number_point(m: Mem, args: Args, c: Coded, e: int)
    requires
        0 <= e < c.rows * c.line,
        c.blocks.down >= 1 && c.blocks.along >= 1,
        c.rows % c.blocks.down as nat == 0 && c.line % c.blocks.along as nat == 0,
    ensures
        point_ok(m, args, coded_view(c), number_point(c, e)),
{
    let (pt, down, along) = (number_point(c, e), c.blocks.down as nat, c.blocks.along as nat);
    coral_math::index::lemma_index_digits(e as nat, c.rows, c.line);
    lemma_mul_is_commutative(c.line as int, e / c.line as int);
    lemma_in_blocks(e / c.line as int, c.rows, down);
    lemma_in_blocks(e % c.line as int, c.line, along);
    lemma_bounds(c);
    let bs = coded_bounds(c);
    assert forall|k: int| 0 <= k < 9 implies 0 <= #[trigger] pt[k] < bs[k].constant by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5 || k == 6 || k == 7 || k
            == 8);
    }
    lemma_box(args, c, pt);
    lemma_guards(m, args, c, pt);
}

/// **Number `e` is read somewhere**: the view has a point for it.
proof fn lemma_coded_there(m: Mem, args: Args, c: Coded, e: int)
    requires
        0 <= e < c.rows * c.line,
        c.blocks.down >= 1 && c.blocks.along >= 1,
        c.rows % c.blocks.down as nat == 0 && c.line % c.blocks.along as nat == 0,
    ensures
        elem_point(m, args, coded_view(c), 0, 0, e) matches Some(pt) && point_ok(
            m,
            args,
            coded_view(c),
            pt,
        ) && pt[2] == e,
{
    let (v, pt) = (coded_view(c), number_point(c, e));
    lemma_number_point(m, args, c, e);
    assert(at_ije(m, args, v, 0, 0, e, pt));
    lemma_bounds(c);
    assert forall|d: int| 3 <= d < v.rank implies linear_dims_below(
        #[trigger] v.bounds[d],
        d as nat,
    ) by {
        assert(coded_bounds(c)[d] == constant_linear(coded_bounds(c)[d].constant));
    }
    assert(bounds_in_order(v));
    lemma_elem_point(m, args, v, 0, 0, e);
}

// ---------------------------------------------------------------- What a number is read from
/// **What number `e` reads as**: the code's byte and the four of its block's scale, decoded
/// together.
spec fn scalar_at(sem: Sem, m: Mem, args: Args, c: Coded, e: int) -> Option<Scalar> {
    let first = addr_plus(args.base[c.buffer], c.base as int);
    let code = read_bytes(m, addr_plus(first, e), 1);
    let scale = read_bytes(
        m,
        addr_plus(addr_plus(first, (c.rows * c.line) as int), 4 * scale_of(c.line, c.blocks, e)),
        4,
    );
    if code is Some && scale is Some {
        Some((sem.codecs.decode)(c.codec, 0, seq![code.unwrap(), scale.unwrap()]))
    } else {
        None
    }
}

/// Where the code's cell lies.
proof fn lemma_code_at(m: Mem, args: Args, c: Coded, pt: Point)
    requires
        args.base.contains_key(c.buffer),
        pt.len() == 9,
    ensures
        cell_addr(m, args, pt, code_cell(c)) == Some(
            addr_plus(addr_plus(args.base[c.buffer], c.base as int), pt[2]),
        ),
{
    reveal_with_fuel(sum_terms, 2);
    let a = code_cell(c);
    assert(a.offset.linear.terms[0] == (1int, Var::Dim(DimId(2))));
    assert(sum_terms(args, pt, a.offset.linear.terms, 1) == Some(pt[2]));
    assert(eval_affine(m, args, pt, a.offset) == Some(c.base + pt[2]));
}

/// Where the scale's cell lies: at scale `x * side + z`, with `x` and `z` the two block
/// coordinates.
proof fn lemma_scale_at(m: Mem, args: Args, c: Coded, pt: Point)
    requires
        args.base.contains_key(c.buffer),
        pt.len() == 9,
    ensures
        cell_addr(m, args, pt, scale_cell(c)) == Some(
            addr_plus(
                addr_plus(addr_plus(args.base[c.buffer], c.base as int), (c.rows * c.line) as int),
                4 * (pt[5] * (c.line / c.blocks.along as nat) as int + pt[7]),
            ),
        ),
{
    reveal_with_fuel(sum_terms, 3);
    let b = scale_cell(c);
    let (side, x, z, t) = (
        (c.line / c.blocks.along as nat) as int,
        pt[5],
        pt[7],
        b.offset.linear.terms,
    );
    assert(t[0] == (4 * side, Var::Dim(DimId(5))) && t[1] == (4int, Var::Dim(DimId(7))));
    assert(sum_terms(args, pt, t, 1) == Some(4 * side * x));
    assert(sum_terms(args, pt, t, 2) == Some(4 * side * x + 4 * z));
    lemma_mul_is_associative(4, side, x);
    lemma_mul_is_commutative(side, x);
    lemma_mul_is_distributive_add(4, x * side, z);
    assert(eval_affine(m, args, pt, b.offset) == Some(
        (c.base + c.rows * c.line) as int + 4 * (x * side + z),
    ));
}

/// The two cells of a point are those of its number.
proof fn lemma_point_cells(m: Mem, args: Args, c: Coded, pt: Point)
    requires
        args.base.contains_key(c.buffer),
        point_ok(m, args, coded_view(c), pt),
    ensures
        ({
            let first = addr_plus(args.base[c.buffer], c.base as int);
            &&& cell_addr(m, args, pt, code_cell(c)) == Some(addr_plus(first, pt[2]))
            &&& cell_addr(m, args, pt, scale_cell(c)) == Some(
                addr_plus(
                    addr_plus(first, (c.rows * c.line) as int),
                    4 * scale_of(c.line, c.blocks, pt[2]),
                ),
            )
        }),
{
    lemma_coded_point(m, args, c, pt);
    lemma_code_at(m, args, c, pt);
    lemma_scale_at(m, args, c, pt);
}

/// **A view of two cells reads as the two decoded together**, at a point where its lane is the
/// first.
proof fn lemma_two_cells(cx: CodecEnv, m: Mem, args: Args, v: View, pt: Point)
    requires
        v.cells.len() == 2,
        eval_linear(args, pt, v.lane) == Some(0int),
    ensures
        view_scalar(cx, m, args, v, pt) == match (
            cell_value(m, args, pt, v.cells[0]),
            cell_value(m, args, pt, v.cells[1]),
        ) {
            (Some(code), Some(scale)) => Some((cx.decode)(v.codec, 0, seq![code, scale])),
            _ => None,
        },
{
    // Hidden: 488,059 with it, 552,675 without (dearest of four seeds).
    hide(cell_value);
    hide(eval_linear);
    let (code, scale) = (cell_value(m, args, pt, v.cells[0]), cell_value(m, args, pt, v.cells[1]));
    if code is Some && scale is Some {
        assert forall|k: int| 0 <= k < v.cells.len() implies (#[trigger] cell_value(
            m,
            args,
            pt,
            v.cells[k],
        )) is Some by {
            assert(k == 0 || k == 1);
        }
        assert(Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap())
            =~= seq![code.unwrap(), scale.unwrap()]);
    }
}

/// The view's two cells and its lane, which is the first at each point.
proof fn lemma_coded_cells(args: Args, c: Coded, pt: Point)
    ensures
        coded_view(c).cells.len() == 2 && coded_view(c).cells[0] == code_cell(c) && coded_view(
            c,
        ).cells[1] == scale_cell(c),
        coded_view(c).codec == c.codec,
        eval_linear(args, pt, coded_view(c).lane) == Some(0int),
{
}

/// **At each of its points a number reads as `scalar_at` says.**
proof fn lemma_point_scalar(sem: Sem, m: Mem, args: Args, c: Coded, pt: Point)
    requires
        args.base.contains_key(c.buffer),
        point_ok(m, args, coded_view(c), pt),
    ensures
        view_scalar(sem.codecs, m, args, coded_view(c), pt) == scalar_at(sem, m, args, c, pt[2]),
{
    lemma_point_cells(m, args, c, pt);
    lemma_coded_cells(args, c, pt);
    lemma_two_cells(sem.codecs, m, args, coded_view(c), pt);
    assert(code_cell(c).dtype.width == 1 && scale_cell(c).dtype.width == 4);
}

/// **Element `e` of a cut has the bytes of the element that it is in the whole.**
proof fn lemma_moved_elem(m0: Mem, m1: Mem, a: Addr, d: Addr, s: HostSlice, e: int)
    requires
        s.wf(),
        moved(m0, m1, a, d, s),
        0 <= e < s.part(),
    ensures
        read_bytes(m1, addr_plus(d, s.width * e), s.width as nat) is Some,
        read_bytes(m1, addr_plus(d, s.width * e), s.width as nat) == read_bytes(
            m0,
            addr_plus(a, s.width * slice_elem(s, e)),
            s.width as nat,
        ),
{
    reveal(moved);
    let (w, g) = (s.width as nat, slice_elem(s, e));
    let (to, from) = (addr_plus(d, w * e), addr_plus(a, w * g));
    lemma_mul_is_commutative(w as int, e);
    lemma_mul_is_commutative(w as int, g);
    assert forall|k: int| 0 <= k < w implies {
        &&& #[trigger] m1.bytes.contains_key(addr_plus(to, k)) && m0.bytes.contains_key(
            addr_plus(from, k),
        )
        &&& m1.bytes[addr_plus(to, k)] == m0.bytes[addr_plus(from, k)]
    } by {
        lemma_part_byte(s, e, k);
        assert(addr_plus(to, k) == addr_plus(d, e * w + k));
        assert(addr_plus(from, k) == addr_plus(a, g * w + k));
        assert(m1.bytes.contains_key(addr_plus(d, e * w + k)));
        assert(m0.bytes.contains_key(addr_plus(a, g * w + k)));
    }
    assert forall|k: int| 0 <= k < w implies #[trigger] m0.bytes.contains_key(
        addr_plus(from, k),
    ) by {
        assert(m1.bytes.contains_key(addr_plus(to, k)));
    }
    assert forall|k: int| 0 <= k < w implies #[trigger] m1.bytes[addr_plus(to, k)]
        == m0.bytes[addr_plus(from, k)] by {
        assert(m1.bytes.contains_key(addr_plus(to, k)));
    }
    assert(Seq::new(w, |k: int| m1.bytes[addr_plus(to, k)]) =~= Seq::new(
        w,
        |k: int| m0.bytes[addr_plus(from, k)],
    ));
}

/// The sizes of the unit, in one place.
proof fn lemma_sizes(u: ScaledSpec)
    requires
        scaled_ok(u),
    ensures
        ({
            let (s, w, p) = (u.cut.slice, whole_coded(u), part_coded(u));
            &&& s.wf() && s.width == 1 && u.scales.wf() && u.scales.width == 4 && u.cut.op is Some
            &&& w.rows * w.line == s.whole() && s.src_len() == s.whole()
            &&& p.rows * p.line == s.part() && s.len() == s.part() && s.part() >= 1
            &&& u.blocks.down >= 1 && u.blocks.along >= 1 && w.rows % u.blocks.down as nat == 0
                && w.line % u.blocks.along as nat == 0
        }),
{
    reveal(scaled_ok);
    reveal(scales_cut);
    reveal(HostSlice::len);
    reveal(HostSlice::src_len);
    let s = u.cut.slice;
    lemma_mul_basics(s.whole() as int);
    lemma_mul_basics(s.part() as int);
    lemma_cuts_inside(s);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(s.rows as int, s.kept() as int);
}

/// **Number `e` of the part reads at exit as the number that it is in the whole reads at entry.**
proof fn lemma_same_number(sem: Sem, u: ScaledSpec, ev: UnitEvent, e: int)
    requires
        scaled_ok(u),
        host_scaled_run(sem, u, ev),
        0 <= e < u.cut.slice.part(),
    ensures
        0 <= slice_elem(u.cut.slice, e) < u.cut.slice.whole(),
        scalar_at(sem, ev.events[0].m1, ev.args, part_coded(u), e) == scalar_at(
            sem,
            ev.events[0].m0,
            ev.args,
            whole_coded(u),
            slice_elem(u.cut.slice, e),
        ),
{
    reveal(host_scaled_run);
    lemma_sizes(u);
    let (s, t, args, m0, m1) = (u.cut.slice, u.scales, ev.args, ev.events[0].m0, ev.events[0].m1);
    let (a, d, g) = (src_first(u, args), dst_first(u, args), slice_elem(s, e));
    lemma_part_byte(s, e, 0);
    lemma_moved_elem(m0, m1, a, d, s, e);
    lemma_mul_basics(e);
    lemma_mul_basics(g);
    assert(part_line(s, u.blocks) == u.part_line && scales_cut(s, u.blocks, t)) by {
        reveal(scaled_ok);
    }
    lemma_scale_taken(s, u.blocks, t, e);
    lemma_moved_elem(
        m0,
        m1,
        addr_plus(a, s.src_len() as int),
        addr_plus(d, s.len() as int),
        t,
        scale_of(u.part_line, u.blocks, e),
    );
}

// ---------------------------------------------------------------- The contract
/// The contract's shape.
proof fn lemma_scaled_shape(u: ScaledSpec)
    requires
        u.cut.op is Some,
    ensures
        ({
            let k = host_scaled_spec(u);
            &&& k.events.len() == 1 && k.events[0].launches == host_slice_spec(
                u.cut,
            ).events[0].launches
            &&& k.events[0].reads == seq![
                bytes_view(u.cut.src, u.cut.src_at, whole_bytes(u), false),
            ]
            &&& k.events[0].writes == seq![bytes_view(u.cut.dst, u.cut.dst_at, part_bytes(u), true)]
            &&& k.events[0].int_pre == Seq::<MemAssert>::empty() && k.events[0].int_post == Seq::<
                MemAssert,
            >::empty()
            &&& k.items == constant_affine(1)
            &&& k.inputs == seq![port(coded_view(whole_coded(u)), constant_affine(1))]
            &&& k.body == seq![
                BodyNode {
                    op: u.cut.op.unwrap(),
                    args: seq![Operand::Input(0)],
                    len: constant_affine(u.cut.slice.part() as int),
                },
            ]
            &&& k.outputs == seq![
                Output {
                    view: stored_view(part_coded(u)),
                    source: Operand::Body(0),
                    live: seq![],
                    pin: no_pin(),
                },
            ]
        }),
{
    reveal(host_scaled_spec);
    lemma_shape(u.cut);
}

/// The one event's launch is the slice's.
pub proof fn lemma_scaled_launch(u: ScaledSpec)
    ensures
        host_scaled_spec(u).events.len() == 1,
        host_scaled_spec(u).events[0].launches == host_slice_spec(u.cut).events[0].launches,
{
    reveal(host_scaled_spec);
}

/// The cell of byte `pt[0]`.
proof fn lemma_byte_cell(m: Mem, args: Args, b: BufferId, at: nat, pt: Point)
    requires
        args.base.contains_key(b),
        pt.len() == 1,
    ensures
        cell_bytes(m, args, pt, byte_cell(b, at)) == byte_range(
            addr_plus(addr_plus(args.base[b], at as int), pt[0]),
            1,
        ),
{
    reveal_with_fuel(sum_terms, 2);
    let c = byte_cell(b, at);
    lemma_mul_basics(pt[0]);
    assert(sum_terms(args, pt, c.offset.linear.terms, 1) == Some(pt[0]));
    assert(eval_affine(m, args, pt, c.offset) == Some(at + pt[0]));
    assert(addr_plus(args.base[b], at + pt[0]) == addr_plus(
        addr_plus(args.base[b], at as int),
        pt[0],
    ));
}

/// **A block of bytes covers its bytes, and written it is them.**
proof fn lemma_bytes_view(m: Mem, args: Args, b: BufferId, at: nat, n: nat, written: bool)
    requires
        args.base.contains_key(b),
    ensures
        byte_range(addr_plus(args.base[b], at as int), n).subset_of(
            view_footprint(m, args, bytes_view(b, at, n, written)),
        ),
        written ==> view_write_bytes(m, args, bytes_view(b, at, n, written)) == byte_range(
            addr_plus(args.base[b], at as int),
            n,
        ),
{
    let (v, a) = (bytes_view(b, at, n, written), addr_plus(args.base[b], at as int));
    let r = byte_range(a, n);
    assert forall|x: Addr| #[trigger] r.contains(x) implies view_footprint(m, args, v).contains(x)
        && (written ==> view_write_bytes(m, args, v).contains(x)) by {
        let pt = seq![x.offset - a.offset];
        assert(eval_linear(args, pt, v.bounds[0]) == Some(n as int));
        assert(in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards));
        assert(point_ok(m, args, v, pt));
        lemma_byte_cell(m, args, b, at, pt);
        assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
        assert(cells_bytes(m, args, pt, v.cells).contains(x));
        if written {
            assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
            assert(cells_bytes(m, args, pt, v.write_units).contains(x));
        }
    }
    if written {
        assert forall|x: Addr| #[trigger]
            view_write_bytes(m, args, v).contains(x) implies r.contains(x) by {
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
            assert(eval_linear(args, pt, v.bounds[0]) == Some(n as int));
            lemma_byte_cell(m, args, b, at, pt);
            let k = choose|k: int|
                0 <= k < v.write_units.len() && #[trigger] cell_bytes(
                    m,
                    args,
                    pt,
                    v.write_units[k],
                ).contains(x);
            assert(v.write_units[k] == byte_cell(b, at));
        }
        assert(view_write_bytes(m, args, v) =~= r);
    }
}

/// **What the unit reads and may store, at any memory**: all of the whole, and exactly the part.
pub proof fn lemma_scaled_fits(u: ScaledSpec, args: Args, m: Mem)
    requires
        u.cut.op is Some,
        args.base.contains_key(u.cut.src) && args.base.contains_key(u.cut.dst),
    ensures
        host_scaled_spec(u).events.len() == 1,
        host_scaled_spec(u).events[0].int_pre.len() == 0 && host_scaled_spec(
            u,
        ).events[0].int_post.len() == 0,
        byte_range(src_first(u, args), whole_bytes(u)).subset_of(
            views_footprint(m, args, host_scaled_spec(u).events[0].reads),
        ),
        byte_range(dst_first(u, args), part_bytes(u)) == views_write_bytes(
            m,
            args,
            host_scaled_spec(u).events[0].writes,
        ),
        forall|b: BufferId| #[trigger]
            event_writes_buffer(host_scaled_spec(u).events[0], b) ==> b == u.cut.dst,
{
    lemma_scaled_shape(u);
    let e = host_scaled_spec(u).events[0];
    let (vin, vout) = (
        bytes_view(u.cut.src, u.cut.src_at, whole_bytes(u), false),
        bytes_view(u.cut.dst, u.cut.dst_at, part_bytes(u), true),
    );
    lemma_bytes_view(m, args, u.cut.src, u.cut.src_at, whole_bytes(u), false);
    lemma_bytes_view(m, args, u.cut.dst, u.cut.dst_at, part_bytes(u), true);
    assert forall|x: Addr| #[trigger]
        view_footprint(m, args, vin).contains(x) implies views_footprint(m, args, e.reads).contains(
        x,
    ) by {
        assert(e.reads[0] == vin);
    }
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, e.writes).contains(x) == view_write_bytes(
            m,
            args,
            vout,
        ).contains(x) by {
        assert(e.writes[0] == vout);
    }
    assert(views_write_bytes(m, args, e.writes) =~= view_write_bytes(m, args, vout));
    assert forall|b: BufferId| #[trigger] event_writes_buffer(e, b) implies b == u.cut.dst by {
        reveal(event_writes_buffer);
        let k = choose|k: int|
            0 <= k < e.writes.len() && coral_spec::execution::plan_verifier::cells_in(
                #[trigger] e.writes[k].write_units,
                b,
            );
        assert(e.writes[k] == vout);
        assert(vout.write_units =~= seq![byte_cell(u.cut.dst, u.cut.dst_at)]);
    }
}

// ---------------------------------------------------------------- The value
/// The weight's port has one member, of all its numbers.
proof fn lemma_one_member(m: Mem, args: Args, c: Coded)
    ensures
        member_count(m, args, port(coded_view(c), constant_affine(1)), 0) == 1,
        member_len(args, coded_view(c), 0, 0) == c.rows * c.line,
{
    lemma_no_pin();
    lemma_bounds(c);
    let bs = coded_bounds(c);
    assert(eval_linear(args, seq![0int, 0int], bs[2]) == Some((c.rows * c.line) as int));
}

/// One member that decodes is all that the port gives.
proof fn lemma_only_member(sem: Sem, m: Mem, args: Args, p: Port) -> (t: Tensor)
    requires
        member_count(m, args, p, 0) == 1,
        port_tensors(sem.codecs, m, args, p, 0) is Some,
    ensures
        member_tensor(sem.codecs, m, args, p, 0, 0) == Some(t),
        port_tensors(sem.codecs, m, args, p, 0) == Some(seq![t]),
        t.len() == member_len(args, p.view, 0, 0),
{
    assert(member_tensor(sem.codecs, m, args, p, 0, 0) is Some);
    let t = member_tensor(sem.codecs, m, args, p, 0, 0).unwrap();
    assert(port_tensors(sem.codecs, m, args, p, 0).unwrap() =~= seq![t]);
    t
}

/// Number `e` of the weight, when it decodes to the tensor `t`.
proof fn lemma_whole_number(sem: Sem, u: ScaledSpec, ev: UnitEvent, t: Tensor, e: int)
    requires
        scaled_ok(u),
        ev.args.base.contains_key(u.cut.src),
        member_tensor(
            sem.codecs,
            entry(ev),
            ev.args,
            port(coded_view(whole_coded(u)), constant_affine(1)),
            0,
            0,
        ) == Some(t),
        0 <= e < t.len(),
        t.len() == u.cut.slice.whole(),
    ensures
        scalar_at(sem, entry(ev), ev.args, whole_coded(u), e) == Some(Scalar::Finite(t[e])),
{
    lemma_sizes(u);
    let (args, m0, c) = (ev.args, entry(ev), whole_coded(u));
    let p = port(coded_view(c), constant_affine(1));
    lemma_coded_there(m0, args, c, e);
    let pt = elem_point(m0, args, p.view, 0, 0, e).unwrap();
    lemma_point_scalar(sem, m0, args, c, pt);
    assert(!zero_at(m0, args, p, pt));
    lemma_one_member(m0, args, c);
    assert(elem_at(sem.codecs, m0, args, p, 0, 0, e) matches Some(Scalar::Finite(_)));
}

/// **The weight's decoded tensor**: when the item's input decodes, it is one tensor, and each of
/// its numbers is what is read there.
proof fn lemma_whole_numbers(sem: Sem, u: ScaledSpec, ev: UnitEvent) -> (t: Tensor)
    requires
        scaled_ok(u),
        ev.args.base.contains_key(u.cut.src),
        item_inputs(sem.codecs, entry(ev), ev.args, host_scaled_spec(u), 0) is Some,
    ensures
        item_inputs(sem.codecs, entry(ev), ev.args, host_scaled_spec(u), 0) == Some(seq![seq![t]]),
        t.len() == u.cut.slice.whole(),
        forall|e: int|
            0 <= e < t.len() ==> #[trigger] scalar_at(sem, entry(ev), ev.args, whole_coded(u), e)
                == Some(Scalar::Finite(t[e])),
{
    let (k, args, m0, c) = (host_scaled_spec(u), ev.args, entry(ev), whole_coded(u));
    let p = port(coded_view(c), constant_affine(1));
    assert(k.inputs == seq![p]) by {
        lemma_sizes(u);
        lemma_scaled_shape(u);
    }
    assert(c.rows * c.line == u.cut.slice.whole()) by {
        lemma_sizes(u);
    }
    lemma_one_member(m0, args, c);
    let ins = item_inputs(sem.codecs, m0, args, k, 0).unwrap();
    assert(port_tensors(sem.codecs, m0, args, k.inputs[0], 0) is Some);
    let t = lemma_only_member(sem, m0, args, p);
    assert(ins =~= seq![seq![t]]);
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] scalar_at(
        sem,
        m0,
        args,
        whole_coded(u),
        e,
    ) == Some(Scalar::Finite(t[e])) by {
        lemma_whole_number(sem, u, ev, t, e);
    }
    t
}

/// **A point of the part at exit holds the slice's number there.**
proof fn lemma_part_point(sem: Sem, u: ScaledSpec, ev: UnitEvent, t: Tensor, pt: Point)
    requires
        scaled_ok(u),
        host_scaled_run(sem, u, ev),
        t.len() == u.cut.slice.whole(),
        forall|e: int|
            0 <= e < t.len() ==> #[trigger] scalar_at(sem, entry(ev), ev.args, whole_coded(u), e)
                == Some(Scalar::Finite(t[e])),
        point_ok(exit(ev), ev.args, coded_view(part_coded(u)), pt),
    ensures
        pt.len() == 9 && pt[1] == 0,
        0 <= pt[2] < part_of(u.cut.slice, t).len(),
        view_scalar(sem.codecs, exit(ev), ev.args, coded_view(part_coded(u)), pt) == Some(
            Scalar::Finite(part_of(u.cut.slice, t)[pt[2]]),
        ),
{
    lemma_sizes(u);
    assert(ev.events.len() == 1 && ev.args.base.contains_key(u.cut.dst)) by {
        reveal(host_scaled_run);
    }
    lemma_coded_point(exit(ev), ev.args, part_coded(u), pt);
    lemma_point_scalar(sem, exit(ev), ev.args, part_coded(u), pt);
    lemma_value(u.cut.slice, t, pt[2]);
    lemma_same_number(sem, u, ev, pt[2]);
    let g = slice_elem(u.cut.slice, pt[2]);
    assert(exit(ev) == ev.events[0].m1 && entry(ev) == ev.events[0].m0);
    assert(scalar_at(sem, entry(ev), ev.args, whole_coded(u), g) == Some(Scalar::Finite(t[g])));
}

/// The one item is correct when its input decodes.
proof fn lemma_scaled_item(sem: Sem, u: ScaledSpec, ev: UnitEvent)
    requires
        scaled_ok(u),
        op_is_slice(sem, u.cut),
        host_scaled_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_scaled_spec(u), 0) is Some,
    ensures
        item_ok(sem, host_scaled_spec(u), ev, 0),
{
    lemma_sizes(u);
    lemma_scaled_shape(u);
    let (s, k, args) = (u.cut.slice, host_scaled_spec(u), ev.args);
    assert(ev.events.len() == 1 && args.base.contains_key(u.cut.src) && ev.body_values
        == host_scaled_body(sem, u, ev.events[0].m0, args)) by {
        reveal(host_scaled_run);
    }
    let t = lemma_whole_numbers(sem, u, ev);
    let (ins, val) = (seq![seq![t]], part_of(s, t));
    lemma_value(s, t, 0);
    assert(ev.body_values == IMap::empty().insert((0int, 0int), val));
    assert(body_ins(k, ev, ins, 0, 0) =~= ins);
    assert((sem.policy.rel)(u.cut.op.unwrap(), ins, val)) by {
        reveal(op_is_slice);
    }
    assert(body_len(entry(ev), args, k, 0, 0) == Some(s.part() as int));
    let out = k.outputs[0];
    assert(operand_vals(k, ev, ins, 0, out.source) == seq![val]);
    assert forall|pt: Point| #[trigger]
        point_ok(exit(ev), args, out.view, pt) && pt.len() >= 3 && pt[0] == 0 implies {
        &&& 0 <= pt[1] < seq![val].len()
        &&& 0 <= pt[2] < seq![val][pt[1]].len()
        &&& view_scalar(sem.codecs, exit(ev), args, out.view, pt) == Some(
            Scalar::Finite(seq![val][pt[1]][pt[2]]),
        )
    } by {
        lemma_stored_view(sem.codecs, exit(ev), args, part_coded(u), pt);
        lemma_part_point(sem, u, ev, t, pt);
    }
    assert(output_stored(
        sem.codecs,
        exit(ev),
        args,
        out,
        0,
        operand_vals(k, ev, ins, 0, out.source),
    ));
}

/// The event loaded and stored only what its views name.
proof fn lemma_scaled_event(sem: Sem, u: ScaledSpec, ev: UnitEvent)
    requires
        u.cut.op is Some,
        host_scaled_run(sem, u, ev),
    ensures
        event_ok(host_scaled_spec(u).events[0], ev.args, ev.events[0]),
{
    reveal(host_scaled_run);
    let (e, k) = (ev.events[0], host_scaled_spec(u).events[0]);
    lemma_scaled_fits(u, ev.args, e.m0);
    assert(e.loads.subset_of(views_footprint(e.m0, ev.args, k.reads)));
    assert(e.stores.subset_of(views_write_bytes(e.m0, ev.args, k.writes)));
}

/// **A run of the unit meets its contract**, which has one item.
pub proof fn lemma_host_scaled_meets(sem: Sem, u: ScaledSpec, ev: UnitEvent)
    requires
        scaled_ok(u),
        op_is_slice(sem, u.cut),
        host_scaled_run(sem, u, ev),
    ensures
        meets(host_scaled_spec(u), sem, ev),
        item_count(entry(ev), ev.args, host_scaled_spec(u)) == 1,
{
    let k = host_scaled_spec(u);
    lemma_sizes(u);
    lemma_scaled_shape(u);
    assert(ev.events.len() == 1) by {
        reveal(host_scaled_run);
    }
    lemma_scaled_event(sem, u, ev);
    if item_inputs(sem.codecs, entry(ev), ev.args, k, 0) is Some {
        lemma_scaled_item(sem, u, ev);
    }
    assert(copies_exact(sem.codecs, k, ev, 0));
    lemma_meets_one(sem, k, ev);
}

/// **A cut of numbers stores numbers**: each of them is one of the weight's.
pub proof fn lemma_host_scaled_numbers(sem: Sem, u: ScaledSpec, ev: UnitEvent)
    requires
        scaled_ok(u),
        host_scaled_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_scaled_spec(u), 0) is Some,
    ensures
        !output_nonfinite(sem.codecs, host_scaled_spec(u), ev, 0),
{
    lemma_sizes(u);
    lemma_scaled_shape(u);
    let k = host_scaled_spec(u);
    assert(ev.args.base.contains_key(u.cut.src)) by {
        reveal(host_scaled_run);
    }
    let t = lemma_whole_numbers(sem, u, ev);
    if output_nonfinite(sem.codecs, k, ev, 0) {
        let (o, pt) = choose|o: int, pt: Point|
            0 <= o < k.outputs.len() && #[trigger] point_ok(
                exit(ev),
                ev.args,
                k.outputs[o].view,
                pt,
            ) && pt.len() >= 1 && pt[0] == 0 && view_scalar(
                sem.codecs,
                exit(ev),
                ev.args,
                k.outputs[o].view,
                pt,
            ) == Some(Scalar::NonFinite);
        assert(k.outputs[o].view == stored_view(part_coded(u)));
        lemma_stored_view(sem.codecs, exit(ev), ev.args, part_coded(u), pt);
        lemma_part_point(sem, u, ev, t, pt);
        assert(false);
    }
}

} // verus!
pub mod data;

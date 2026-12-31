//! A flat block of a buffer: what a copy call moves, and what the host reads back. The call names a
//! first byte and a length, so the event reads and writes one coordinate of cells, while the copy's
//! port and output keep the views of the value that lies in those bytes.
//!
//! A block counts bytes by its buffer's size, or is one cell of eight bytes (`block_size`).
use crate::buffers::*;
use crate::terms::*;
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use crate::units::param;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_factor_one, lemma_factor_zero};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_commutative;
use vstd::prelude::*;

verus! {

/// A block of buffer `buffer`: `count` cells of `width` bytes, from its first byte on.
pub struct Block {
    pub buffer: BufferId,
    pub width: nat,
    pub count: Linear,
}

/// All of buffer `b`, byte by byte: its size is the parameter `bytes`.
pub open spec fn whole_of(b: BufferId, bytes: ParamId) -> Block {
    Block { buffer: b, width: 1, count: param(bytes) }
}

/// The first word of buffer `b`, of eight bytes.
pub open spec fn word_of(b: BufferId) -> Block {
    Block { buffer: b, width: 8, count: lin(1, seq![]) }
}

/// Cell `dim 0` of a block.
pub open spec fn block_cell(b: Block) -> Cell {
    Cell {
        buffer: b.buffer,
        offset: aff(lin(0, seq![(b.width as int, dim(0))]), seq![]),
        dtype: DType { width: b.width },
    }
}

/// The block as an event reads it. Opaque: `lemma_block_view` states its fields.
#[verifier::opaque]
pub open spec fn block_read(b: Block) -> View {
    View {
        rank: 1,
        bounds: seq![b.count],
        guards: seq![],
        cells: seq![block_cell(b)],
        write_units: seq![],
        codec: CodecId(0),
        lane: lin(0, seq![]),
    }
}

/// The block as an event writes it: the same view, whose cells it stores.
#[verifier::opaque]
pub open spec fn block_write(b: Block) -> View {
    View { write_units: seq![block_cell(b)], ..block_read(b) }
}

/// The block's fields, read or written.
pub open spec fn block_fields(v: View, b: Block) -> bool {
    &&& v.rank == 1 && v.bounds == seq![b.count] && v.guards.len() == 0
    &&& v.cells == seq![block_cell(b)] && v.lane == lin(0, seq![])
}

pub proof fn lemma_block_view(b: Block)
    ensures
        block_fields(block_read(b), b),
        block_read(b).write_units.len() == 0,
        block_fields(block_write(b), b),
        block_write(b).write_units == seq![block_cell(b)],
        index_free(block_read(b)),
        index_free(block_write(b)),
{
    reveal(block_read);
    reveal(block_write);
}

/// The block has `n` bytes at arguments `args`: one byte a cell, or one cell of eight bytes.
pub open spec fn block_size(args: Args, b: Block, n: nat) -> bool {
    &&& args.base.contains_key(b.buffer)
    &&& b.width == 1 && (forall|pt: Point| #[trigger]
        eval_linear(args, pt, b.count) == Some(n as int)) || b.width == 8 && n == 8 && (forall|
        pt: Point,
    | #[trigger]
        eval_linear(args, pt, b.count) == Some(1int))
}

/// A block that counts its bytes by a parameter.
pub proof fn lemma_block_param(args: Args, b: BufferId, p: ParamId)
    requires
        args.base.contains_key(b),
        args.ints.contains_key(p),
        args.ints[p] >= 0,
    ensures
        block_size(args, whole_of(b, p), args.ints[p] as nat),
{
    assert forall|pt: Point| #[trigger] eval_linear(args, pt, param(p)) == Some(args.ints[p]) by {
        lemma_lin_var(args, pt, Var::Param(p), args.ints[p]);
    }
}

/// A block of one cell of eight bytes.
pub proof fn lemma_block_word(args: Args, b: BufferId)
    requires
        args.base.contains_key(b),
    ensures
        block_size(args, word_of(b), 8),
{
    assert forall|pt: Point| #[trigger] eval_linear(args, pt, lin(1, seq![])) == Some(1int) by {
        lemma_lin_const(args, pt, 1);
    }
}

/// Cell `pt[0]` is at byte `width * pt[0]`, and the box is one coordinate below the count.
proof fn lemma_block_cell(m: Mem, args: Args, b: Block, n: nat, pt: Point)
    requires
        block_size(args, b, n),
    ensures
        pt.len() == 1 ==> cell_addr(m, args, pt, block_cell(b)) == Some(
            addr_plus(args.base[b.buffer], b.width * pt[0]),
        ),
        in_box(args, pt, 1, seq![b.count]) <==> pt.len() == 1 && 0 <= pt[0] < (if b.width == 1 {
            n as int
        } else {
            1int
        }),
{
    let l = block_cell(b).offset.linear;
    let bounds = seq![b.count];
    assert(eval_linear(args, pt, bounds[0]) == Some(
        if b.width == 1 {
            n as int
        } else {
            1int
        },
    ));
    if pt.len() == 1 {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        assert(l.terms[0] == (b.width as int, dim(0)));
        assert(sum_terms(args, pt, l.terms, 1) == Some(0 + b.width * pt[0]));
        lemma_aff_without_words(m, args, pt, l);
    }
}

/// **A block covers its `n` bytes**, read and written, at any memory.
pub proof fn lemma_block_covers(m: Mem, args: Args, b: Block, n: nat, x: Addr)
    requires
        block_size(args, b, n),
        byte_range(args.base[b.buffer], n).contains(x),
    ensures
        view_footprint(m, args, block_read(b)).contains(x),
        view_write_bytes(m, args, block_write(b)).contains(x),
{
    let d = x.offset - args.base[b.buffer].offset;
    let pt = seq![
        if b.width == 1 {
            d
        } else {
            0int
        },
    ];
    lemma_block_view(b);
    lemma_block_cell(m, args, b, n, pt);
    let (r, w) = (block_read(b), block_write(b));
    let at = pt[0];
    if b.width == 1 {
        lemma_factor_one(b.width as int, at);
    } else {
        lemma_factor_zero(at, b.width as int);
    }
    assert(cell_bytes(m, args, pt, r.cells[0]).contains(x) && cell_bytes(
        m,
        args,
        pt,
        w.write_units[0],
    ).contains(x));
    assert(cells_bytes(m, args, pt, r.cells).contains(x) && cells_bytes(
        m,
        args,
        pt,
        w.write_units,
    ).contains(x));
    assert(in_box(args, pt, r.rank, r.bounds) && guards_hold(m, args, pt, r.guards));
    assert(point_ok(m, args, w, pt));
}

/// Such a view is defined, and its bytes lie in the block.
proof fn lemma_block_fields_inside(args: Args, v: View, b: Block, n: nat, size: nat)
    requires
        block_size(args, b, n),
        n <= size,
        block_fields(v, b),
        index_free(v),
        v.write_units.len() == 0 || v.write_units == seq![block_cell(b)],
    ensures
        view_inside(args, v, byte_range(args.base[b.buffer], size)),
{
    let r = byte_range(args.base[b.buffer], size);
    assert forall|m: Mem, pt: Point, x: Addr|
        #![trigger point_ok(m, args, v, pt), r.contains(x)]
        point_ok(m, args, v, pt) && (cells_bytes(m, args, pt, v.cells).contains(x) || cells_bytes(
            m,
            args,
            pt,
            v.write_units,
        ).contains(x)) implies r.contains(x) by {
        lemma_block_cell(m, args, b, n, pt);
        assert(cell_bytes(m, args, pt, block_cell(b)).contains(x));
        if b.width == 1 {
            lemma_once(b.width as int, pt[0]);
        } else {
            lemma_mul_is_commutative(b.width as int, pt[0]);
            lemma_same_times(pt[0], 0, b.width as int);
            assert(b.width * pt[0] == 0);
        }
    }
    assert forall|m: Mem| #[trigger] view_defined(m, args, v) by {
        assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies {
            &&& guards_defined(m, args, pt, v.guards)
            &&& eval_linear(args, pt, v.lane) is Some
            &&& forall|k: int|
                0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
            &&& forall|k: int|
                0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                    m,
                    args,
                    pt,
                    v.write_units[k],
                )) is Some
        } by {
            lemma_lin_const(args, pt, 0);
            lemma_block_cell(m, args, b, n, pt);
        }
    }
    lemma_view_inside(args, v, r);
}

/// **A block of `n` bytes lies in the first `size >= n` bytes of its buffer.**
pub proof fn lemma_block_inside(args: Args, b: Block, n: nat, size: nat)
    requires
        block_size(args, b, n),
        n <= size,
    ensures
        view_inside(args, block_read(b), byte_range(args.base[b.buffer], size)),
        view_inside(args, block_write(b), byte_range(args.base[b.buffer], size)),
{
    lemma_block_view(b);
    lemma_block_fields_inside(args, block_read(b), b, n, size);
    lemma_block_fields_inside(args, block_write(b), b, n, size);
}

} // verus!

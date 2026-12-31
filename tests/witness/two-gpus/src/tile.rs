//! A dense view of the rows of one buffer: item `i`, element `e` is the `width` bytes at
//! `width * e + i * stride`. A stride of zero gives every item the same row, which is how a batch
//! reads one weight slice.
use crate::local::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

/// Rows of `len` elements of `width` bytes in `buffer`, `stride` bytes apart; `items` rows, or one.
pub struct Tile {
    pub buffer: BufferId,
    pub width: nat,
    pub items: Option<ParamId>,
    pub stride: ParamId,
    pub len: ParamId,
}

pub open spec fn tile_items(t: Tile) -> Linear {
    match t.items {
        Some(p) => param(p),
        None => lin(1, seq![]),
    }
}

pub open spec fn tile_cell(t: Tile) -> Cell {
    Cell {
        buffer: t.buffer,
        offset: aff(
            Linear {
                constant: 0,
                terms: seq![(t.width as int, dim(2))],
                stride_terms: seq![(DimId(0), t.stride)],
            },
            seq![],
        ),
        dtype: DType { width: t.width },
    }
}

/// Opaque: `lemma_tile_view` states its fields.
#[verifier::opaque]
pub open spec fn tile_view(t: Tile, codec: CodecId) -> View {
    View {
        rank: 3,
        bounds: seq![tile_items(t), lin(1, seq![]), param(t.len)],
        guards: seq![],
        cells: seq![tile_cell(t)],
        write_units: seq![tile_cell(t)],
        codec,
        lane: lin(0, seq![]),
    }
}

pub proof fn lemma_tile_view(t: Tile, codec: CodecId)
    ensures
        tile_view(t, codec).rank == 3,
        tile_view(t, codec).bounds.len() == 3,
        tile_view(t, codec).bounds[0] == tile_items(t),
        tile_view(t, codec).bounds[1] == lin(1, seq![]),
        tile_view(t, codec).bounds[2] == param(t.len),
        tile_view(t, codec).guards.len() == 0,
        tile_view(t, codec).cells.len() == 1,
        tile_view(t, codec).cells[0] == tile_cell(t),
        tile_view(t, codec).write_units.len() == 1,
        tile_view(t, codec).write_units[0] == tile_cell(t),
        tile_view(t, codec).codec == codec,
        tile_view(t, codec).lane == lin(0, seq![]),
{
    reveal(tile_view);
}

/// The tile's arguments: `b` rows of `n` elements.
pub open spec fn tile_ok(args: Args, t: Tile, b: nat, n: nat) -> bool {
    &&& match t.items {
        Some(p) => args.ints.contains_key(p) && args.ints[p] == b,
        None => b == 1,
    }
    &&& args.ints.contains_key(t.stride)
    &&& args.ints.contains_key(t.len) && args.ints[t.len] == n
    &&& args.base.contains_key(t.buffer)
}

/// The rows do not overlap.
pub open spec fn tile_packed(args: Args, t: Tile, b: nat, n: nat) -> bool {
    tile_ok(args, t, b, n) && (b == 1 || args.ints[t.stride] == t.width * n)
}

pub proof fn lemma_tile_items(args: Args, pt: Point, t: Tile, b: nat, n: nat)
    requires
        tile_ok(args, t, b, n),
    ensures
        eval_linear(args, pt, tile_items(t)) == Some(b as int),
{
    match t.items {
        Some(p) => lemma_lin_var(args, pt, Var::Param(p), b as int),
        None => lemma_lin_const(args, pt, 1),
    }
}

pub proof fn lemma_tile_point(
    m: Mem,
    args: Args,
    t: Tile,
    codec: CodecId,
    b: nat,
    n: nat,
    pt: Point,
)
    requires
        tile_ok(args, t, b, n),
    ensures
        point_ok(m, args, tile_view(t, codec), pt) <==> row_point(b, n, pt),
{
    hide(in_box);
    let v = tile_view(t, codec);
    lemma_tile_view(t, codec);
    lemma_tile_items(args, pt, t, b, n);
    lemma_lin_const(args, pt, 1);
    lemma_lin_var(args, pt, Var::Param(t.len), n as int);
    lemma_box3(args, pt, v.bounds, b as int, 1, n as int);
}

pub proof fn lemma_tile_cell(m: Mem, args: Args, t: Tile, b: nat, n: nat, pt: Point)
    requires
        tile_ok(args, t, b, n),
        pt.len() == 3,
    ensures
        cell_addr(m, args, pt, tile_cell(t)) == Some(
            addr_plus(args.base[t.buffer], t.width * pt[2] + pt[0] * args.ints[t.stride]),
        ),
{
    let l = tile_cell(t).offset.linear;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 2);
    assert(l.terms[0] == (t.width as int, dim(2)));
    assert(l.stride_terms[0] == (DimId(0), t.stride));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + t.width * pt[2]));
    assert(sum_strides(args, pt, l.stride_terms, 1) == Some(0 + pt[0] * args.ints[t.stride]));
    lemma_aff_without_words(m, args, pt, l);
}

/// Two points of a packed tile own disjoint bytes.
proof fn lemma_tile_pair(m: Mem, args: Args, t: Tile, b: nat, n: nat, p1: Point, p2: Point)
    requires
        tile_packed(args, t, b, n),
        row_point(b, n, p1),
        row_point(b, n, p2),
        p1 != p2,
    ensures
        cell_bytes(m, args, p1, tile_cell(t)).disjoint(cell_bytes(m, args, p2, tile_cell(t))),
{
    lemma_tile_cell(m, args, t, b, n, p1);
    lemma_tile_cell(m, args, t, b, n, p2);
    if p1[0] == p2[0] && p1[2] == p2[2] {
        assert(p1 =~= p2);
    }
    lemma_rows_apart(t.width, n as int, p1[0], p1[2], p2[0], p2[2]);
    if b == 1 {
        // One row: both points are in row 0, whatever the stride is.
        assert(p1[0] == 0 && p2[0] == 0);
        assert(0 * args.ints[t.stride] == 0 && 0 * (t.width * n) == 0);
    }
}

proof fn lemma_tile_units(
    m: Mem,
    args: Args,
    t: Tile,
    codec: CodecId,
    b: nat,
    n: nat,
    p1: Point,
    p2: Point,
    k1: int,
    k2: int,
)
    requires
        tile_packed(args, t, b, n),
        point_ok(m, args, tile_view(t, codec), p1),
        point_ok(m, args, tile_view(t, codec), p2),
        p1 != p2 || k1 != k2,
        0 <= k1 < tile_view(t, codec).write_units.len(),
        0 <= k2 < tile_view(t, codec).write_units.len(),
    ensures
        units_separate(m, args, tile_view(t, codec), p1, k1, tile_view(t, codec), p2, k2),
{
    hide(cell_bytes);
    hide(cell_addr);
    hide(eval_linear);
    hide(point_ok);
    lemma_tile_point(m, args, t, codec, b, n, p1);
    lemma_tile_point(m, args, t, codec, b, n, p2);
    lemma_tile_view(t, codec);
    lemma_tile_pair(m, args, t, b, n, p1, p2);
}

/// A packed tile owns distinct bytes at distinct points.
pub proof fn lemma_tile_injective(m: Mem, args: Args, t: Tile, codec: CodecId, b: nat, n: nat)
    requires
        tile_packed(args, t, b, n),
    ensures
        view_injective(m, args, tile_view(t, codec)),
{
    let v = tile_view(t, codec);
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, v.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() implies units_separate(
        m,
        args,
        v,
        p1,
        k1,
        v,
        p2,
        k2,
    ) by {
        lemma_tile_units(m, args, t, codec, b, n, p1, p2, k1, k2);
    }
}

proof fn lemma_tile_defined_at(
    m: Mem,
    args: Args,
    t: Tile,
    codec: CodecId,
    b: nat,
    n: nat,
    pt: Point,
)
    requires
        tile_ok(args, t, b, n),
        pt.len() == 3,
    ensures
        eval_linear(args, pt, tile_view(t, codec).lane) is Some,
        cell_addr(m, args, pt, tile_cell(t)) is Some,
{
    lemma_tile_view(t, codec);
    lemma_lin_const(args, pt, 0);
    lemma_tile_cell(m, args, t, b, n, pt);
}

/// Every index a tile evaluates is defined.
pub proof fn lemma_tile_defined(m: Mem, args: Args, t: Tile, codec: CodecId, b: nat, n: nat)
    requires
        tile_ok(args, t, b, n),
    ensures
        view_defined(m, args, tile_view(t, codec)),
{
    let v = tile_view(t, codec);
    lemma_tile_view(t, codec);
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
        lemma_tile_defined_at(m, args, t, codec, b, n, pt);
    }
}

/// Item `i`'s one member is `n` elements, each with a point.
pub proof fn lemma_tile_row(m: Mem, args: Args, t: Tile, codec: CodecId, b: nat, n: nat, i: int)
    requires
        tile_ok(args, t, b, n),
        0 <= i < b,
    ensures
        member_len(args, tile_view(t, codec), i, 0) == n,
        member_len_defined(args, tile_view(t, codec), i, 0),
        row_covered(m, args, tile_view(t, codec), i),
{
    let v = tile_view(t, codec);
    lemma_tile_view(t, codec);
    lemma_lin_const(args, seq![i], 1);
    lemma_lin_var(args, seq![i, 0], Var::Param(t.len), n as int);
    assert forall|e: int| 0 <= e < n implies #[trigger] has_point(m, args, v, i, 0, e) by {
        lemma_tile_point(m, args, t, codec, b, n, row_pt(i, e));
        assert(at_ije(m, args, v, i, 0, e, row_pt(i, e)));
    }
}

/// A tile's points are elements of its `b` rows.
pub proof fn lemma_tile_within(m: Mem, args: Args, t: Tile, codec: CodecId, b: nat, n: nat)
    requires
        tile_ok(args, t, b, n),
    ensures
        points_within(m, args, tile_view(t, codec), b),
{
    assert forall|pt: Point| #[trigger] point_ok(m, args, tile_view(t, codec), pt) implies pt.len()
        >= 2 && 0 <= pt[0] < b && pt[1] == 0 by {
        lemma_tile_point(m, args, t, codec, b, n, pt);
    }
}

/// A tile reads no index word.
pub proof fn lemma_tile_no_index_words(t: Tile, codec: CodecId)
    ensures
        view_no_index_words(tile_view(t, codec)),
        view_flat(tile_view(t, codec)),
{
    lemma_tile_view(t, codec);
}

} // verus!

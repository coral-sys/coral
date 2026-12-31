//! **What a place of `data` is in memory**: which points its view has, which byte a point names,
//! which bytes the view covers, and that it covers its buffer. All of it is for any arguments that
//! give the buffers a place, since the seal asks it of every record that the plans admit.
use crate::data::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms
/// `times` is the product.
pub proof fn lemma_times(k: int, x: int)
    ensures
        times(k, x) == k * x,
{
    vstd::arithmetic::mul::lemma_mul_basics(x);
}

/// A term of one number.
pub proof fn lemma_constant_linear_value(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, constant_linear(c)) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// An affine term without words is its linear part, at every memory.
pub proof fn lemma_flat(m: Mem, args: Args, pt: Point, l: Linear)
    ensures
        eval_affine(m, args, pt, flat(l)) == eval_linear(args, pt, l),
        affine_reads(args, pt, flat(l)) == ISet::<Addr>::empty(),
{
    reveal_with_fuel(sum_words, 1);
}

/// The byte of a point.
pub proof fn lemma_cell_term(args: Args, c: ItemCount, i: int, j: int, e: int)
    ensures
        eval_linear(args, seq![i, j, e], cell_term(c)) == Some(count_at(c, i, j, e)),
{
    reveal_with_fuel(sum_terms, 5);
    reveal_with_fuel(sum_strides, 1);
    lemma_times(c.item, i);
    lemma_times(c.half, i / 2);
    lemma_times(c.member, j);
    lemma_times(c.elem, e);
}

/// The index of a key, at any point that begins with the item and the member.
pub proof fn lemma_row_term(args: Args, c: ItemCount, pt: Point)
    requires
        pt.len() >= 2,
    ensures
        eval_linear(args, pt, row_term(c)) == Some(
            c.at + times(c.item, pt[0]) + times(c.half, pt[0] / 2) + times(c.member, pt[1]),
        ),
{
    reveal_with_fuel(sum_terms, 4);
    reveal_with_fuel(sum_strides, 1);
    lemma_times(c.item, pt[0]);
    lemma_times(c.half, pt[0] / 2);
    lemma_times(c.member, pt[1]);
}

/// The index of a key that hangs on the item alone.
pub proof fn lemma_item_term(args: Args, c: ItemCount, pt: Point)
    requires
        pt.len() >= 1,
    ensures
        eval_linear(args, pt, item_term(c)) == Some(c.at + times(c.item, pt[0])),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    lemma_times(c.item, pt[0]);
}

/// How many members an item has.
pub proof fn lemma_members(args: Args, p: TensorPlace, pt: Point)
    requires
        pt.len() >= 1,
    ensures
        eval_linear(args, pt, members_term(p)) == Some(members_at(p, pt[0])),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    lemma_times(p.fewer, pt[0] / 2);
    vstd::arithmetic::mul::lemma_mul_unary_negation(p.fewer, pt[0] / 2);
}

/// The index of the key of place `p` at item `i`, member `j`.
pub open spec fn key_at(p: TensorPlace, i: int, j: int) -> int {
    if p.by_item {
        p.row.at + times(p.row.item, i)
    } else {
        p.row.at + times(p.row.item, i) + times(p.row.half, i / 2) + times(p.row.member, j)
    }
}

/// The key that a target names.
pub proof fn lemma_key(m: Mem, args: Args, p: TensorPlace, pt: Point)
    requires
        pt.len() >= 2,
    ensures
        eval_affine(m, args, pt, target_of(p).group) == Some(p.group),
        eval_affine(m, args, pt, target_of(p).index) == Some(key_at(p, pt[0], pt[1])),
{
    lemma_constant_linear_value(args, pt, p.group);
    lemma_flat(m, args, pt, constant_linear(p.group));
    lemma_flat(m, args, pt, item_term(p.row));
    lemma_flat(m, args, pt, row_term(p.row));
    lemma_row_term(args, p.row, pt);
    lemma_item_term(args, p.row, pt);
}

/// The element that a target names is the point's.
pub proof fn lemma_element(m: Mem, args: Args, p: TensorPlace, i: int, j: int, e: int)
    ensures
        eval_affine(m, args, seq![i, j, e], target_of(p).element) == Some(e),
{
    let l = elem_affine().linear;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    lemma_times(1, e);
    lemma_flat(m, args, seq![i, j, e], l);
}

// ---------------------------------------------------------------- Points and bytes
/// Item `i`, member `j`, element `e` is a number of the place.
pub open spec fn has(p: TensorPlace, i: int, j: int, e: int) -> bool {
    0 <= i < p.items && 0 <= j < members_at(p, i) && 0 <= e < p.elems
}

/// The arguments give each buffer a place.
pub open spec fn placed(args: Args) -> bool {
    forall|b: BufferId| b.0 < n_buffers() ==> #[trigger] args.base.contains_key(b)
}

/// Byte `o` of buffer `b`.
pub open spec fn byte_at(args: Args, b: nat, o: int) -> Addr {
    addr_plus(args.base[BufferId(b)], o)
}

/// The bytes of buffer `b`.
pub open spec fn bytes_of(args: Args, b: nat) -> ISet<Addr> {
    byte_range(args.base[BufferId(b)], size(b))
}

/// The points of a view.
pub proof fn lemma_box(args: Args, p: TensorPlace, pt: Point)
    ensures
        in_box(args, pt, view_of(p).rank, view_of(p).bounds) <==> pt.len() == 3 && has(
            p,
            pt[0],
            pt[1],
            pt[2],
        ),
{
    if pt.len() == 3 {
        lemma_constant_linear_value(args, pt, p.items);
        lemma_constant_linear_value(args, pt, p.elems);
        lemma_members(args, p, pt);
    }
}

/// The same for a view's points, which no guard drops.
pub proof fn lemma_point(m: Mem, args: Args, p: TensorPlace, pt: Point)
    ensures
        point_ok(m, args, view_of(p), pt) <==> pt.len() == 3 && has(p, pt[0], pt[1], pt[2]),
        guards_hold(m, args, pt, view_of(p).guards) && guards_defined(
            m,
            args,
            pt,
            view_of(p).guards,
        ),
{
    lemma_box(args, p, pt);
}

/// The byte that a point names.
pub proof fn lemma_cell(m: Mem, args: Args, p: TensorPlace, pt: Point)
    requires
        placed(args) && p.buf < n_buffers() && pt.len() == 3,
    ensures
        cell_addr(m, args, pt, cell_of(p)) == Some(
            byte_at(args, p.buf, count_at(p.cell, pt[0], pt[1], pt[2])),
        ),
        affine_reads(args, pt, cell_of(p).offset) == ISet::<Addr>::empty(),
{
    assert(pt =~= seq![pt[0], pt[1], pt[2]]);
    lemma_cell_term(args, p.cell, pt[0], pt[1], pt[2]);
    lemma_flat(m, args, pt, cell_term(p.cell));
    assert(args.base.contains_key(BufferId(p.buf)));
}

/// Every number of the place is a byte of its buffer.
pub open spec fn inside(p: TensorPlace) -> bool {
    p.buf < n_buffers() && forall|i: int, j: int, e: int| #[trigger]
        has(p, i, j, e) ==> 0 <= count_at(p.cell, i, j, e) < size(p.buf)
}

/// The number that stands at byte `o`.
pub open spec fn number_at(p: TensorPlace, o: int) -> (int, int, int) {
    if p.cell.item == 1 {
        (o, 0, 0)
    } else if p.cell.member == 1 {
        if p.cell.half == 2 {
            (
                if o == 2 {
                    2int
                } else {
                    0
                },
                if o == 2 {
                    0int
                } else {
                    o
                },
                0,
            )
        } else {
            (0, o, 0)
        }
    } else {
        (0, 0, o)
    }
}

/// And every byte of the buffer is a number of the place.
pub open spec fn covers(p: TensorPlace) -> bool {
    forall|o: int|
        0 <= o < size(p.buf) ==> {
            let n = #[trigger] number_at(p, o);
            has(p, n.0, n.1, n.2) && count_at(p.cell, n.0, n.1, n.2) == o
        }
}

/// The places of the units, all of them inside their buffers and covering them.
pub proof fn lemma_places(c: nat, p: nat)
    requires
        c < n_calls(),
    ensures
        p < n_reads(c) ==> inside(read_at(c, p)) && covers(read_at(c, p)) && !read_at(c, p).written,
        c < 6 ==> inside(output_at(c)) && covers(output_at(c)) && output_at(c).written,
{
    if p < n_reads(c) {
        let x = read_at(c, p);
        assert forall|i: int, j: int, e: int| #[trigger] has(x, i, j, e) implies 0 <= count_at(
            x.cell,
            i,
            j,
            e,
        ) < size(x.buf) by {}
    }
}

/// A point of a view names one byte of the buffer, which is all that its cells are, and it loads no
/// word.
proof fn lemma_point_byte(m: Mem, args: Args, p: TensorPlace, pt: Point, x: Addr)
    requires
        placed(args) && inside(p) && in_box(args, pt, view_of(p).rank, view_of(p).bounds),
    ensures
        cells_bytes(m, args, pt, view_of(p).cells).contains(x) <==> cell_addr(
            m,
            args,
            pt,
            cell_of(p),
        ) == Some(x),
        cells_bytes(m, args, pt, view_of(p).write_units).contains(x) <==> p.written && cell_addr(
            m,
            args,
            pt,
            cell_of(p),
        ) == Some(x),
        cell_addr(m, args, pt, cell_of(p)) == Some(x) ==> bytes_of(args, p.buf).contains(x),
        !guards_reads(args, pt, view_of(p).guards).contains(x) && !cells_reads(
            args,
            pt,
            view_of(p).cells,
        ).contains(x) && !cells_reads(args, pt, view_of(p).write_units).contains(x),
{
    let v = view_of(p);
    lemma_box(args, p, pt);
    lemma_cell(m, args, p, pt);
    assert(has(p, pt[0], pt[1], pt[2]));
    assert(v.cells[0] == cell_of(p));
    if cell_addr(m, args, pt, cell_of(p)) == Some(x) {
        assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
        assert(p.written ==> cell_bytes(m, args, pt, v.write_units[0]).contains(x));
    }
}

/// The point that names byte `x` of the buffer.
proof fn lemma_byte_point(m: Mem, args: Args, p: TensorPlace, x: Addr) -> (pt: Point)
    requires
        placed(args) && inside(p) && covers(p) && bytes_of(args, p.buf).contains(x),
    ensures
        in_box(args, pt, view_of(p).rank, view_of(p).bounds) && cell_addr(m, args, pt, cell_of(p))
            == Some(x),
{
    let o = x.offset - args.base[BufferId(p.buf)].offset;
    let n = number_at(p, o);
    let pt = seq![n.0, n.1, n.2];
    lemma_box(args, p, pt);
    lemma_cell(m, args, p, pt);
    pt
}

/// What a view reads is its buffer.
proof fn lemma_view_reads(m: Mem, args: Args, p: TensorPlace, x: Addr)
    requires
        placed(args) && inside(p) && covers(p),
    ensures
        view_footprint(m, args, view_of(p)).contains(x) <==> bytes_of(args, p.buf).contains(x),
{
    let v = view_of(p);
    if view_footprint(m, args, v).contains(x) {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                args,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
                m,
                args,
                pt,
                v.cells,
            ).contains(x)));
        lemma_point_byte(m, args, p, pt, x);
    }
    if bytes_of(args, p.buf).contains(x) {
        let pt = lemma_byte_point(m, args, p, x);
        lemma_point_byte(m, args, p, pt, x);
        lemma_point(m, args, p, pt);
    }
}

/// And so is what it writes, if it writes.
proof fn lemma_view_writes(m: Mem, args: Args, p: TensorPlace, x: Addr)
    requires
        placed(args) && inside(p) && covers(p),
    ensures
        view_write_bytes(m, args, view_of(p)).contains(x) <==> p.written && bytes_of(
            args,
            p.buf,
        ).contains(x),
{
    let v = view_of(p);
    if view_write_bytes(m, args, v).contains(x) {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        lemma_point_byte(m, args, p, pt, x);
    }
    if p.written && bytes_of(args, p.buf).contains(x) {
        let pt = lemma_byte_point(m, args, p, x);
        lemma_point_byte(m, args, p, pt, x);
        lemma_point(m, args, p, pt);
    }
}

/// **What a view reads and writes is its buffer**, at every memory, and it loads no word.
pub proof fn lemma_view_bytes(m: Mem, args: Args, p: TensorPlace)
    requires
        placed(args) && inside(p) && covers(p),
    ensures
        view_footprint(m, args, view_of(p)) == bytes_of(args, p.buf),
        view_write_bytes(m, args, view_of(p)) == if p.written {
            bytes_of(args, p.buf)
        } else {
            ISet::<Addr>::empty()
        },
        view_index_words(args, view_of(p)) == ISet::<Addr>::empty(),
        view_defined(m, args, view_of(p)),
{
    let v = view_of(p);
    assert forall|x: Addr| #[trigger]
        view_footprint(m, args, v).contains(x) <==> bytes_of(args, p.buf).contains(x) by {
        lemma_view_reads(m, args, p, x);
    }
    assert forall|x: Addr| #[trigger]
        view_write_bytes(m, args, v).contains(x) <==> p.written && bytes_of(args, p.buf).contains(
            x,
        ) by {
        lemma_view_writes(m, args, p, x);
    }
    lemma_index_words(args, p);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies eval_linear(
        args,
        pt,
        v.lane,
    ) is Some && cell_addr(m, args, pt, cell_of(p)) is Some by {
        lemma_box(args, p, pt);
        lemma_cell(m, args, p, pt);
        lemma_constant_linear_value(args, pt, 0);
    }
}

/// A write view of a place loads no word.
proof fn lemma_index_words(args: Args, p: TensorPlace)
    ensures
        view_index_words(args, view_of(p)) == ISet::<Addr>::empty(),
{
    let v = view_of(p);
    assert forall|pt: Point, x: Addr|
        !(#[trigger] guards_reads(args, pt, v.guards).contains(x)) && !(#[trigger] cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x)) && !(#[trigger] cells_reads(args, pt, v.cells).contains(x)) by {
        lemma_flat(arbitrary(), args, pt, cell_term(p.cell));
    }
}

/// What a fact about a place reads is the buffer.
pub proof fn lemma_fact_bytes(m: Mem, args: Args, p: TensorPlace)
    requires
        placed(args) && inside(p),
    ensures
        footprint(m, args, stores(p)).subset_of(bytes_of(args, p.buf)),
{
    let v = view_of(p);
    let t = target_of(p);
    assert forall|x: Addr| #[trigger] footprint(m, args, stores(p)).contains(x) implies bytes_of(
        args,
        p.buf,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x) || (
            guards_hold(m, args, pt, v.guards) && (cells_reads(args, pt, v.cells).contains(x)
                || target_reads(args, pt, t).contains(x) || cells_bytes(
                m,
                args,
                pt,
                v.cells,
            ).contains(x))));
        lemma_box(args, p, pt);
        lemma_cell(m, args, p, pt);
        lemma_flat(m, args, pt, constant_linear(p.group));
        lemma_flat(m, args, pt, item_term(p.row));
        lemma_flat(m, args, pt, row_term(p.row));
    }
}

// ---------------------------------------------------------------- The frame
/// **The buffers of a record whose arguments a plan admits**: each has a place, on its own row, its
/// bytes are `bytes_of`, and no two share one.
pub proof fn lemma_frame_bytes(q: nat, args: Args)
    requires
        args_ok(deployment(), q, args),
    ensures
        q < n_plans() && placed(args),
        forall|b: BufferId|
            b.0 < n_buffers() ==> #[trigger] buffer_bytes(args, frame(), b) == bytes_of(args, b.0)
                && args.base[b].device == home(b.0),
        forall|b: BufferId, b2: BufferId|
            b.0 < n_buffers() && b2.0 < n_buffers() && b != b2 ==> (#[trigger] bytes_of(
                args,
                b.0,
            )).disjoint(#[trigger] bytes_of(args, b2.0)),
{
    let f = frame();
    assert(deployment().plans[q as int].frame == f);
    assert forall|b: BufferId| b.0 < n_buffers() implies #[trigger] buffer_bytes(args, f, b)
        == bytes_of(args, b.0) && args.base[b].device == home(b.0) && f.buffers.contains_key(b) by {
        assert(f.buffers.contains_key(b));
        lemma_span(args, b.0);
    }
    assert forall|b: BufferId| b.0 < n_buffers() implies #[trigger] args.base.contains_key(b) by {
        assert(f.buffers.contains_key(b));
    }
    assert forall|b: BufferId, b2: BufferId|
        b.0 < n_buffers() && b2.0 < n_buffers() && b != b2 implies (#[trigger] bytes_of(
        args,
        b.0,
    )).disjoint(#[trigger] bytes_of(args, b2.0)) by {
        assert(f.buffers.contains_key(b) && f.buffers.contains_key(b2));
        assert(f.buffers[b].alloc != f.buffers[b2].alloc);
        assert(buffer_bytes(args, f, b).disjoint(buffer_bytes(args, f, b2)));
        assert(BufferId(b.0) == b && BufferId(b2.0) == b2);
    }
}

/// A buffer is all of its allocation.
pub proof fn lemma_span(args: Args, b: nat)
    requires
        b < n_buffers(),
    ensures
        frame().buffers.contains_key(BufferId(b)),
        buffer_span(args, frame(), frame().buffers[BufferId(b)]) == Some((0int, size(b) as int)),
{
    reveal_with_fuel(tile_offset, 2);
    lemma_constant_linear_value(args, Seq::empty(), size(b) as int);
    let bf = frame().buffers[BufferId(b)];
    let tiles = frame().allocs[bf.alloc].tiles;
}

} // verus!

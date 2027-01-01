//! The small parts that every case is built from: memory given byte by byte, a contract of one
//! launch that reads and writes whole pieces of buffers, and what such a piece covers.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The one device of every case.
pub(crate) open spec fn chip() -> DeviceId {
    DeviceId(1)
}

/// The host.
pub(crate) open spec fn host() -> DeviceId {
    DeviceId(0)
}

/// Byte `offset` of the device.
pub(crate) open spec fn byte(offset: int) -> Addr {
    Addr { device: chip(), offset }
}

/// The linear term with value `c`.
pub(crate) open spec fn linear(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// The affine term with value `c`.
pub(crate) open spec fn constant(c: int) -> Affine {
    Affine { linear: linear(c), words: Seq::empty() }
}

/// The `len` bytes from byte `from` of buffer `b` on.
pub(crate) open spec fn piece_cells(b: nat, from: int, len: nat) -> Seq<Cell> {
    seq![Cell { buffer: BufferId(b), offset: constant(from), dtype: DType { width: len } }]
}

/// A view of one point that reads `cells` and writes `units`.
pub(crate) open spec fn at_origin(cells: Seq<Cell>, units: Seq<Cell>) -> View {
    View {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        cells,
        write_units: units,
        codec: CodecId(0),
        lane: linear(0),
    }
}

/// The piece, read.
pub(crate) open spec fn read(b: nat, from: int, len: nat) -> View {
    at_origin(piece_cells(b, from, len), Seq::empty())
}

/// The piece, written.
pub(crate) open spec fn written(b: nat, from: int, len: nat) -> View {
    at_origin(Seq::empty(), piece_cells(b, from, len))
}

/// The one point of a view of rank 0.
pub(crate) open spec fn origin() -> Point {
    Seq::empty()
}

/// A constant term has its value at every point.
pub(crate) proof fn lemma_constant(m: Mem, a: Args, pt: Point, c: int)
    ensures
        eval_affine(m, a, pt, constant(c)) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// A written piece covers its own bytes and no other.
pub(crate) proof fn lemma_piece_writes(m: Mem, a: Args, b: nat, from: int, len: nat)
    requires
        a.base.contains_key(BufferId(b)),
    ensures
        view_write_bytes(m, a, written(b, from, len)) == byte_range(
            addr_plus(a.base[BufferId(b)], from),
            len,
        ),
{
    let v = written(b, from, len);
    let bytes = byte_range(addr_plus(a.base[BufferId(b)], from), len);
    lemma_constant(m, a, origin(), from);
    assert(cell_bytes(m, a, origin(), v.write_units[0]) == bytes);
    assert forall|x: Addr| view_write_bytes(m, a, v).contains(x) <==> bytes.contains(x) by {
        if view_write_bytes(m, a, v).contains(x) {
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, a, v, pt) && cells_bytes(m, a, pt, v.write_units).contains(x);
            assert(pt =~= origin());
        }
        if bytes.contains(x) {
            assert(point_ok(m, a, v, origin()));
            assert(cells_bytes(m, a, origin(), v.write_units).contains(x));
        }
    }
    assert(view_write_bytes(m, a, v) =~= bytes);
}

/// A read piece covers its own bytes and no other, and its address needs no word; so does a written
/// one.
pub(crate) proof fn lemma_piece_reads(m: Mem, a: Args, b: nat, from: int, len: nat)
    requires
        a.base.contains_key(BufferId(b)),
    ensures
        view_footprint(m, a, read(b, from, len)) == byte_range(
            addr_plus(a.base[BufferId(b)], from),
            len,
        ),
        view_defined(m, a, read(b, from, len)) && view_defined(m, a, written(b, from, len)),
{
    let v = read(b, from, len);
    let bytes = byte_range(addr_plus(a.base[BufferId(b)], from), len);
    lemma_constant(m, a, origin(), from);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(a, origin(), v.lane) is Some);
    assert(cell_bytes(m, a, origin(), v.cells[0]) == bytes);
    assert(v.cells[0].offset.words.len() == 0);
    assert forall|pt: Point| in_box(a, pt, 0, Seq::empty()) implies pt == origin() by {
        assert(pt =~= origin());
    }
    assert forall|x: Addr| view_footprint(m, a, v).contains(x) <==> bytes.contains(x) by {
        if bytes.contains(x) {
            assert(in_box(a, origin(), v.rank, v.bounds));
            assert(cells_bytes(m, a, origin(), v.cells).contains(x));
        }
    }
    assert(view_footprint(m, a, v) =~= bytes);
    let w = written(b, from, len);
    assert(cell_addr(m, a, origin(), w.write_units[0]) is Some);
}

/// A launch of program `program`, whose digest is that one byte: a pointer to each of the first
/// `slots` buffers.
pub(crate) open spec fn launch(program: u8, slots: nat) -> Launch {
    Launch {
        kernel: KernelId(0),
        rank: RankId(0),
        device: chip(),
        digest: seq![program],
        grid: Seq::empty(),
        block: Seq::empty(),
        peer: None,
        slots: Seq::new(
            slots,
            |b: int| ArgSlot::Ptr { buffer: BufferId(b as nat), offset: constant(0) },
        ),
        comm: None,
    }
}

/// The one event of a launch that reads and writes these views, and asks and gives no integer fact.
pub(crate) open spec fn event(
    program: u8,
    slots: nat,
    reads: Seq<View>,
    writes: Seq<View>,
) -> AtomicEvent {
    AtomicEvent {
        launches: seq![launch(program, slots)],
        preds: Seq::empty(),
        reads,
        writes,
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// The contract of that one event. It claims bytes only, no values.
pub(crate) open spec fn contract(e: AtomicEvent) -> KernelContract {
    KernelContract {
        events: seq![e],
        items: constant(0),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// One written view covers what it covers alone.
pub(crate) proof fn lemma_one_write(m: Mem, a: Args, v: View)
    ensures
        views_write_bytes(m, a, seq![v]) == view_write_bytes(m, a, v),
{
    assert forall|x: Addr|
        views_write_bytes(m, a, seq![v]).contains(x) <==> view_write_bytes(m, a, v).contains(x) by {
        assert(seq![v][0] == v);
        if view_write_bytes(m, a, v).contains(x) {
            assert(view_write_bytes(m, a, seq![v][0]).contains(x));
        }
    }
    assert(views_write_bytes(m, a, seq![v]) =~= view_write_bytes(m, a, v));
}

/// One read view covers what it covers alone.
pub(crate) proof fn lemma_one_read(m: Mem, a: Args, v: View)
    ensures
        views_footprint(m, a, seq![v]) == view_footprint(m, a, v),
{
    assert forall|x: Addr|
        views_footprint(m, a, seq![v]).contains(x) <==> view_footprint(m, a, v).contains(x) by {
        assert(seq![v][0] == v);
        if view_footprint(m, a, v).contains(x) {
            assert(view_footprint(m, a, seq![v][0]).contains(x));
        }
    }
    assert(views_footprint(m, a, seq![v]) =~= view_footprint(m, a, v));
}

/// Two read views cover what one of them covers.
pub(crate) proof fn lemma_two_reads(m: Mem, a: Args, v: View, w: View)
    ensures
        views_footprint(m, a, seq![v, w]) == view_footprint(m, a, v).union(view_footprint(m, a, w)),
{
    let vs = seq![v, w];
    assert(vs[0] == v && vs[1] == w);
    assert forall|x: Addr|
        views_footprint(m, a, vs).contains(x) <==> view_footprint(m, a, v).union(
            view_footprint(m, a, w),
        ).contains(x) by {
        if view_footprint(m, a, v).contains(x) {
            assert(view_footprint(m, a, vs[0]).contains(x));
        }
        if view_footprint(m, a, w).contains(x) {
            assert(view_footprint(m, a, vs[1]).contains(x));
        }
    }
    assert(views_footprint(m, a, vs) =~= view_footprint(m, a, v).union(view_footprint(m, a, w)));
}

/// Two written views cover what one of them covers.
pub(crate) proof fn lemma_two_writes(m: Mem, a: Args, v: View, w: View)
    ensures
        views_write_bytes(m, a, seq![v, w]) == view_write_bytes(m, a, v).union(
            view_write_bytes(m, a, w),
        ),
{
    let vs = seq![v, w];
    assert(vs[0] == v && vs[1] == w);
    assert forall|x: Addr|
        views_write_bytes(m, a, vs).contains(x) <==> view_write_bytes(m, a, v).union(
            view_write_bytes(m, a, w),
        ).contains(x) by {
        if view_write_bytes(m, a, v).contains(x) {
            assert(view_write_bytes(m, a, vs[0]).contains(x));
        }
        if view_write_bytes(m, a, w).contains(x) {
            assert(view_write_bytes(m, a, vs[1]).contains(x));
        }
    }
    assert(views_write_bytes(m, a, vs) =~= view_write_bytes(m, a, v).union(
        view_write_bytes(m, a, w),
    ));
}

} // verus!

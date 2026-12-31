//! From the run (`serve_run`) to what the units' lemmas ask: a buffer's bytes in a state decode to
//! its values (`lemma_serving_state_row`), a whole buffer lies in its view's footprint
//! (`lemma_serving_state_tile_bytes`, `lemma_serving_state_rm_bytes`), and an event of the run
//! touches what its contract covers (`lemma_serving_state_touched`).
use crate::block::*;
use crate::deploy::*;
use crate::head_units::*;
use crate::head_view::*;
use crate::serve_meets_head::*;
use crate::one_item::*;
#[cfg(verus_keep_ghost)]
use crate::unit::lemma_same_times;
#[cfg(verus_keep_ghost)]
use crate::ranks::row_elem_bytes;
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::tile::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Buffer `k`'s elements in state `i`, as reals. Opaque: a lemma that reads values reveals it.
#[verifier::opaque]
pub open spec fn sr_vals(i: nat, k: nat) -> Tensor {
    Seq::new(wit_elems(k), |e: int| wit_val(i, k, e as nat) as real)
}

/// Buffer `k`'s slot in state `i` holds its values (whichever buffer id a record places there).
pub proof fn lemma_serving_state_slot(i: nat, k: nat)
    requires
        is_witness_buffer(k),
        !is_int_buf(k),
    ensures
        row_decodes(
            wit_codecs(),
            wit_codec(),
            wit_mem(i),
            run_addr(k),
            elem_bytes(),
            sr_vals(i, k),
        ),
{
    reveal(row_decodes);
    reveal(sr_vals);
    let (m, a, x) = (wit_mem(i), run_addr(k), sr_vals(i, k));
    assert forall|e: int| 0 <= e < x.len() implies #[trigger] cell_decodes(
        wit_codecs(),
        wit_codec(),
        m,
        addr_plus(a, elem_bytes() * e),
        elem_bytes(),
        Scalar::Finite(x[e]),
    ) by {
        let v = wit_val(i, k, e as nat);
        lemma_witness_cell(i, k, e as nat);
        lemma_witness_val_range(i, k, e as nat);
        lemma_witness_decode_value(v);
        let b = addr_plus(a, elem_bytes() * e);
        assert(b == (Addr { device: run_device(k), offset: (256 * k + 2 * e) as int }));
        assert(addr_plus(b, 0) == b);
        assert(addr_plus(b, 1) == (Addr {
            device: run_device(k),
            offset: (256 * k + 2 * e + 1) as int,
        }));
        assert(Seq::new(elem_bytes(), |c: int| m.bytes[addr_plus(b, c)]) =~= seq![
            lo_byte(v),
            hi_byte(v),
        ]);
        reveal(cell_decodes);
    }
}

/// Buffer `k` in state `i` holds the values of record `rec`'s slot for it, at the record's base for
/// it.
pub proof fn lemma_serving_state_row(rec: nat, i: nat, k: nat)
    requires
        rec_buffer(rec, BufferId(k)),
        !is_int_buf(k),
    ensures
        row_decodes(
            wit_codecs(),
            wit_codec(),
            wit_mem(i),
            run_args(rec).base[BufferId(k)],
            elem_bytes(),
            sr_vals(i, rec_slot(rec, k)),
        ),
{
    lemma_run_base(rec);
    lemma_rec_slot(rec, k);
    lemma_serving_state_slot(i, rec_slot(rec, k));
}

// ---------------------------------------------------------------- Whole buffers and views
/// Every byte of a tile's buffer is in the tile's footprint and among the bytes it may write.
pub proof fn lemma_serving_state_tile_bytes(rec: nat, m: Mem, t: Tile, codec: CodecId, x: Addr)
    requires
        tile_ok(run_args(rec), t, 1, wit_elems(t.buffer.0)),
        t.width == elem_bytes() || t.width == row_elem_bytes(),
        run_size(t.buffer.0) == t.width * wit_elems(t.buffer.0),
        run_buffer(t.buffer),
        in_buf(x, rec_slot(rec, t.buffer.0)),
    ensures
        view_footprint(m, run_args(rec), tile_view(t, codec)).contains(x),
        view_write_bytes(m, run_args(rec), tile_view(t, codec)).contains(x),
{
    let (k, args, v) = (rec_slot(rec, t.buffer.0), run_args(rec), tile_view(t, codec));
    lemma_run_base(rec);
    lemma_rec_slot(rec, t.buffer.0);
    assert(args.base[t.buffer] == run_addr(k));
    let o = x.offset - 256 * k;
    let e = if t.width == 2 {
        o / 2
    } else {
        o / 4
    };
    if t.width == 2 {
        lemma_same_times(t.width as int, 2, e);
        assert(2 * e <= o < 2 * e + 2);
    } else {
        lemma_same_times(t.width as int, 4, e);
        assert(4 * e <= o < 4 * e + 4);
    }
    let pt: Point = seq![0int, 0int, e];
    lemma_tile_view(t, codec);
    lemma_tile_point(m, args, t, codec, 1, wit_elems(k), pt);
    lemma_tile_cell(m, args, t, 1, wit_elems(k), pt);
    assert(0 * args.ints[t.stride] == 0);
    assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
    assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
    assert(cells_bytes(m, args, pt, v.cells).contains(x) && cells_bytes(
        m,
        args,
        pt,
        v.write_units,
    ).contains(x));
    assert(point_ok(m, args, v, pt));
}

/// The rank-major cell of element `e` at the witness's arguments: bytes `2 * e` and `2 * e + 1` of
/// the gather buffer.
pub proof fn lemma_serving_state_rm_cell(rec: nat, m: Mem, q: nat, e: int)
    requires
        rec >= 1,
        q < 2,
        0 <= e < 2,
    ensures
        cell_addr(m, run_args(rec), rm_pt(1, 0, e), rm_cell(q)) == Some(
            addr_plus(run_addr(b_gather(q).0), 2 * e),
        ),
{
    let pt = rm_pt(1, 0, e);
    lemma_head_tiles(rec, q);
    lemma_run_base(rec);
    assert(run_buffer(b_gather(q)));
    lemma_rank_major_cell(m, run_args(rec), q, 1, 1, 1, pt);
    assert(elem_bytes() * 1 * (1 - 1) == 0);
    assert(pt[3] * 0 == 0);
    assert(pt[0] * (elem_bytes() * 1) == 0);
}

/// The same for a gather buffer and its rank-major view.
pub proof fn lemma_serving_state_rm_bytes(rec: nat, m: Mem, q: nat, codec: CodecId, x: Addr)
    requires
        rec >= 1,
        q < 2,
        in_buf(x, b_gather(q).0),
    ensures
        view_footprint(m, run_args(rec), rm_view(q, codec)).contains(x),
        view_write_bytes(m, run_args(rec), rm_view(q, codec)).contains(x),
{
    let (args, v) = (run_args(rec), rm_view(q, codec));
    let e = (x.offset - 256 * b_gather(q).0) / 2;
    let pt = rm_pt(1, 0, e);
    lemma_head_tiles(rec, q);
    lemma_rank_major_pt(1, 1, 0, e);
    lemma_rank_major_view(q, codec);
    lemma_rank_major_point(m, args, q, codec, 1, 1, 1, pt);
    lemma_serving_state_rm_cell(rec, m, q, e);
    assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
    assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
    assert(cells_bytes(m, args, pt, v.cells).contains(x) && cells_bytes(
        m,
        args,
        pt,
        v.write_units,
    ).contains(x));
    assert(point_ok(m, args, v, pt));
}

/// Some read view of `e` covers all of buffer `k`.
#[verifier::opaque]
pub open spec fn sr_reads(rec: nat, e: AtomicEvent, m: Mem, k: nat) -> bool {
    forall|x: Addr| #[trigger]
        in_buf(x, k) ==> views_footprint(m, run_args(rec), e.reads).contains(x)
}

/// Some written view of `e` covers all of buffer `k`.
#[verifier::opaque]
pub open spec fn sr_writes(rec: nat, e: AtomicEvent, m: Mem, k: nat) -> bool {
    forall|x: Addr| #[trigger]
        in_buf(x, k) ==> views_write_bytes(m, run_args(rec), e.writes).contains(x)
}

/// **A block as long as slot `k` is exactly slot `k`'s bytes**, read and written, at any memory.
pub proof fn lemma_run_block(rec: nat, m: Mem, b: Block, k: nat)
    requires
        block_size(run_args(rec), b, run_size(k) as nat),
        run_args(rec).base[b.buffer] == run_addr(k),
        is_witness_buffer(k),
    ensures
        forall|x: Addr| #[trigger]
            view_footprint(m, run_args(rec), block_read(b)).contains(x) <==> in_buf(x, k),
        forall|x: Addr| #[trigger]
            view_write_bytes(m, run_args(rec), block_write(b)).contains(x) <==> in_buf(x, k),
{
    let (args, n) = (run_args(rec), run_size(k) as nat);
    lemma_block_inside(args, b, n, n);
    crate::buffers::lemma_inside_loads(m, args, block_read(b), byte_range(run_addr(k), n));
    crate::buffers::lemma_inside_writes(m, args, block_write(b), byte_range(run_addr(k), n));
    assert forall|x: Addr| byte_range(run_addr(k), n).contains(x) <==> #[trigger] in_buf(x, k) by {}
    assert forall|x: Addr| #[trigger] in_buf(x, k) implies view_footprint(
        m,
        args,
        block_read(b),
    ).contains(x) && view_write_bytes(m, args, block_write(b)).contains(x) by {
        lemma_block_covers(m, args, b, n, x);
    }
}

/// An event that reads the block `from` and writes the block `to` covers the two slots.
pub proof fn lemma_serving_state_blocks(
    rec: nat,
    e: AtomicEvent,
    m: Mem,
    at: (Block, Block),
    k: (nat, nat),
)
    requires
        e.reads == seq![block_read(at.0)],
        e.writes == seq![block_write(at.1)],
        block_size(run_args(rec), at.0, run_size(k.0) as nat) && run_args(rec).base[at.0.buffer]
            == run_addr(k.0) && is_witness_buffer(k.0),
        block_size(run_args(rec), at.1, run_size(k.1) as nat) && run_args(rec).base[at.1.buffer]
            == run_addr(k.1) && is_witness_buffer(k.1),
    ensures
        sr_reads(rec, e, m, k.0),
        sr_writes(rec, e, m, k.1),
{
    lemma_run_block(rec, m, at.0, k.0);
    lemma_run_block(rec, m, at.1, k.1);
    assert forall|x: Addr| #[trigger] in_buf(x, k.0) implies views_footprint(
        m,
        run_args(rec),
        e.reads,
    ).contains(x) by {
        assert(view_footprint(m, run_args(rec), e.reads[0]).contains(x));
    }
    assert forall|x: Addr| #[trigger] in_buf(x, k.1) implies views_write_bytes(
        m,
        run_args(rec),
        e.writes,
    ).contains(x) by {
        assert(view_write_bytes(m, run_args(rec), e.writes[0]).contains(x));
    }
    reveal(sr_reads);
    reveal(sr_writes);
}

/// Read view `p` of `e` is the tile `t`, so `e` covers `t`'s buffer.
pub proof fn lemma_serving_state_reads_tile(
    rec: nat,
    e: AtomicEvent,
    m: Mem,
    p: int,
    t: Tile,
    codec: CodecId,
)
    requires
        0 <= p < e.reads.len(),
        e.reads[p] == tile_view(t, codec),
        tile_ok(run_args(rec), t, 1, wit_elems(t.buffer.0)),
        t.width == elem_bytes() || t.width == row_elem_bytes(),
        run_size(t.buffer.0) == t.width * wit_elems(t.buffer.0),
        run_buffer(t.buffer),
    ensures
        sr_reads(rec, e, m, rec_slot(rec, t.buffer.0)),
{
    reveal(sr_reads);
    assert forall|x: Addr| #[trigger] in_buf(x, rec_slot(rec, t.buffer.0)) implies views_footprint(
        m,
        run_args(rec),
        e.reads,
    ).contains(x) by {
        lemma_serving_state_tile_bytes(rec, m, t, codec, x);
        assert(view_footprint(m, run_args(rec), e.reads[p]).contains(x));
    }
}

/// Written view `p` of `e` is the tile `t`.
pub proof fn lemma_serving_state_writes_tile(
    rec: nat,
    e: AtomicEvent,
    m: Mem,
    p: int,
    t: Tile,
    codec: CodecId,
)
    requires
        0 <= p < e.writes.len(),
        e.writes[p] == tile_view(t, codec),
        tile_ok(run_args(rec), t, 1, wit_elems(t.buffer.0)),
        t.width == elem_bytes() || t.width == row_elem_bytes(),
        run_size(t.buffer.0) == t.width * wit_elems(t.buffer.0),
        run_buffer(t.buffer),
    ensures
        sr_writes(rec, e, m, rec_slot(rec, t.buffer.0)),
{
    reveal(sr_writes);
    assert forall|x: Addr| #[trigger]
        in_buf(x, rec_slot(rec, t.buffer.0)) implies views_write_bytes(
        m,
        run_args(rec),
        e.writes,
    ).contains(x) by {
        lemma_serving_state_tile_bytes(rec, m, t, codec, x);
        assert(view_write_bytes(m, run_args(rec), e.writes[p]).contains(x));
    }
}

/// Read view `p` of `e` is rank `q`'s rank-major view.
pub proof fn lemma_serving_state_reads_rm(
    rec: nat,
    e: AtomicEvent,
    m: Mem,
    p: int,
    q: nat,
    codec: CodecId,
)
    requires
        rec >= 1,
        q < 2,
        0 <= p < e.reads.len(),
        e.reads[p] == rm_view(q, codec),
    ensures
        sr_reads(rec, e, m, b_gather(q).0),
{
    reveal(sr_reads);
    assert forall|x: Addr| #[trigger] in_buf(x, b_gather(q).0) implies views_footprint(
        m,
        run_args(rec),
        e.reads,
    ).contains(x) by {
        lemma_serving_state_rm_bytes(rec, m, q, codec, x);
        assert(view_footprint(m, run_args(rec), e.reads[p]).contains(x));
    }
}

/// Written view `p` of `e` is rank `q`'s rank-major view.
pub proof fn lemma_serving_state_writes_rm(
    rec: nat,
    e: AtomicEvent,
    m: Mem,
    p: int,
    q: nat,
    codec: CodecId,
)
    requires
        rec >= 1,
        q < 2,
        0 <= p < e.writes.len(),
        e.writes[p] == rm_view(q, codec),
    ensures
        sr_writes(rec, e, m, b_gather(q).0),
{
    reveal(sr_writes);
    assert forall|x: Addr| #[trigger] in_buf(x, b_gather(q).0) implies views_write_bytes(
        m,
        run_args(rec),
        e.writes,
    ).contains(x) by {
        lemma_serving_state_rm_bytes(rec, m, q, codec, x);
        assert(view_write_bytes(m, run_args(rec), e.writes[p]).contains(x));
    }
}

/// **A one-event unit of the run touched only what its contract covers**: its event's read views
/// cover every buffer the run says event `j` reads, and its written views every buffer the run says
/// it writes.
pub proof fn lemma_serving_state_touched(k: KernelContract, r: nat, u: nat)
    requires
        r < 3,
        u < wit_n_units(r),
        wit_n_events(r, u) == 1,
        forall|b: nat| #[trigger]
            reads_at(op_index(r, u, 0), b) ==> sr_reads(
                r,
                k.events[0],
                wit_mem(op_index(r, u, 0)),
                b,
            ),
        forall|b: nat| #[trigger]
            writes_at(op_index(r, u, 0), b) ==> sr_writes(
                r,
                k.events[0],
                wit_mem(op_index(r, u, 0)),
                b,
            ),
    ensures
        wh_touched(r, k, wit_unit(r, u)),
{
    let j = op_index(r, u, 0);
    let (ev, se, m) = (wit_unit(r, u), wit_event(j), wit_mem(j));
    lemma_op_index(r, u, 0);
    lemma_witness_unit(r, u);
    lemma_witness_mem_step(j);
    assert(ev.events[0] == se);
    assert forall|x: Addr| #[trigger] se.loads.contains(x) implies views_footprint(
        m,
        run_args(r),
        k.events[0].reads,
    ).contains(x) by {
        let b = choose|b: nat| reads_at(j, b) && #[trigger] in_buf(x, b);
        assert(sr_reads(r, k.events[0], m, b));
        reveal(sr_reads);
    }
    assert forall|x: Addr| #[trigger] se.stores.contains(x) implies views_write_bytes(
        m,
        run_args(r),
        k.events[0].writes,
    ).contains(x) by {
        let b = choose|b: nat| writes_at(j, b) && #[trigger] in_buf(x, b);
        assert(sr_writes(r, k.events[0], m, b));
        reveal(sr_writes);
    }
    reveal(wh_touched);
}

} // verus!

//! The copies of each serving record meet their contracts on the run (`serve_run`): twelve bring
//! the row, the words and the position from the record's inbox block into each rank's staging and
//! from there onto the rank, and the last takes rank 0's token back to the host.
//!
//! `ingress_meets` asks three things of an execution: the source holds a value before, the
//! destination holds it after, and the event touched only the two views and left its promised fact
//! true. The run gives them byte by byte: a buffer's cells decode to its values (`lemma_run_row`),
//! and a buffer's bytes are exactly those of the view over it (`lemma_way_block`).
use crate::block::*;
use crate::copy::*;
use crate::deploy::*;
use crate::ingress_copy::*;
use crate::ingress_meets::*;
use crate::one_item::*;
use crate::packed_rows::*;
use crate::ranks::*;
use crate::sampler::*;
#[cfg(verus_keep_ghost)]
use crate::serve_meets_head::wh_touched;
use crate::serve_meets_run::*;
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::table::*;
use crate::terms::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A buffer's cells
/// The run's codecs, by name.
pub open spec fn run_codecs() -> SampleCodecs {
    sample_codecs(wit_codec())
}

/// The codec of buffer `k`'s cells.
pub open spec fn cell_codec(k: nat) -> CodecId {
    if cell_width(k) == 2 {
        CodecId(0)
    } else if cell_width(k) == 4 {
        CodecId(1)
    } else {
        CodecId(2)
    }
}

/// Byte `b` of an integer cell that holds `v`: the low byte first, then zeros.
pub open spec fn int_byte(v: nat, b: int) -> u8 {
    if b == 0 {
        v as u8
    } else {
        0u8
    }
}

/// Such a cell of four or eight bytes encodes `v`.
pub proof fn lemma_int_cell_word(v: nat)
    requires
        v < 128,
    ensures
        decode_word(WordKind::U32, Seq::new(4, |c: int| int_byte(v, c))) == v,
        decode_word(WordKind::I64, Seq::new(8, |c: int| int_byte(v, c))) == v,
{
    let (a, b) = (Seq::new(4, |c: int| int_byte(v, c)), Seq::new(8, |c: int| int_byte(v, c)));
    let (lo, hi) = (b.subrange(0, 4), b.subrange(4, 8));
    assert(a[0] == v as u8 && a[1] == 0 && a[2] == 0 && a[3] == 0);
    assert(lo[0] == v as u8 && lo[1] == 0 && lo[2] == 0 && lo[3] == 0);
    assert(hi[0] == 0 && hi[1] == 0 && hi[2] == 0 && hi[3] == 0);
}

/// Cell `e` of an integer buffer `k` in state `i`.
pub proof fn lemma_run_int_bytes(i: nat, k: nat, e: nat)
    requires
        is_witness_buffer(k),
        is_int_buf(k),
        e < wit_elems(k),
    ensures
        ({
            let a = addr_plus(run_addr(k), cell_width(k) * (e as int));
            &&& forall|b: int|
                0 <= b < cell_width(k) ==> #[trigger] wit_mem(i).bytes.contains_key(addr_plus(a, b))
            &&& Seq::new(cell_width(k), |b: int| wit_mem(i).bytes[addr_plus(a, b)]) =~= Seq::new(
                cell_width(k),
                |c: int| int_byte(wit_val(i, k, e), c),
            )
        }),
{
    let (m, w, a) = (wit_mem(i), cell_width(k), addr_plus(run_addr(k), cell_width(k) * (e as int)));
    assert forall|b: int| 0 <= b < w implies #[trigger] m.bytes.contains_key(addr_plus(a, b))
        && m.bytes[addr_plus(a, b)] == Seq::new(w, |c: int| int_byte(wit_val(i, k, e), c))[b] by {
        lemma_witness_int_cell(i, k, e, b as nat);
        assert(addr_plus(a, b) == (Addr {
            device: run_device(k),
            offset: (256 * k + w * e + b) as int,
        }));
    }
    let (got, want) = (
        Seq::new(w, |b: int| m.bytes[addr_plus(a, b)]),
        Seq::new(w, |c: int| int_byte(wit_val(i, k, e), c)),
    );
    assert forall|b: int| 0 <= b < w implies got[b] == want[b] by {
        assert(m.bytes.contains_key(addr_plus(a, b)));
    }
    assert(got =~= want);
}

/// Cell `e` of buffer `k` in state `i` decodes to its value.
proof fn lemma_run_cell(i: nat, k: nat, e: nat)
    requires
        is_witness_buffer(k),
        e < wit_elems(k),
    ensures
        cell_decodes(
            wit_codecs(),
            cell_codec(k),
            wit_mem(i),
            addr_plus(run_addr(k), cell_width(k) * (e as int)),
            cell_width(k),
            Scalar::Finite(wit_val(i, k, e) as real),
        ),
{
    let (m, w, v, a) = (
        wit_mem(i),
        cell_width(k),
        wit_val(i, k, e),
        addr_plus(run_addr(k), cell_width(k) * (e as int)),
    );
    lemma_witness_val_range(i, k, e);
    if is_int_buf(k) {
        lemma_run_int_bytes(i, k, e);
        lemma_int_cell_word(v);
        lemma_witness_decode(cell_codec(k), 0, seq![Seq::new(w, |c: int| int_byte(v, c))]);
    } else {
        lemma_witness_cell(i, k, e);
        lemma_witness_decode_value(v);
        assert(addr_plus(a, 0) == (Addr {
            device: run_device(k),
            offset: (256 * k + 2 * e) as int,
        }));
        assert(addr_plus(a, 1) == (Addr {
            device: run_device(k),
            offset: (256 * k + 2 * e + 1) as int,
        }));
        assert(Seq::new(2, |c: int| m.bytes[addr_plus(a, c)]) =~= seq![lo_byte(v), hi_byte(v)]);
    }
    reveal(cell_decodes);
}

/// **Buffer `k` in state `i` holds its values**, whatever its cells are.
pub proof fn lemma_run_row(i: nat, k: nat)
    requires
        is_witness_buffer(k),
    ensures
        row_decodes(
            wit_codecs(),
            cell_codec(k),
            wit_mem(i),
            run_addr(k),
            cell_width(k),
            sr_vals(i, k),
        ),
{
    reveal(row_decodes);
    reveal(sr_vals);
    let (w, a, x) = (cell_width(k), run_addr(k), sr_vals(i, k));
    assert forall|e: int| 0 <= e < x.len() implies #[trigger] cell_decodes(
        wit_codecs(),
        cell_codec(k),
        wit_mem(i),
        addr_plus(a, w * e),
        w,
        Scalar::Finite(x[e]),
    ) by {
        lemma_run_cell(i, k, e as nat);
    }
}

// ---------------------------------------------------------------- The buffers on a value's way in
/// Buffer `b` is on value `v`'s way in, on some rank; or it holds the token, whose table has the
/// position's form, on rank 0 (42) or on the host (86).
pub open spec fn on_way(v: nat, b: BufferId) -> bool {
    ||| b.0 == 80 + v || b.0 == 74 + 2 * v || b.0 == 75 + 2 * v || b.0 == landing(v, 0) || b.0
        == landing(v, 1)
    ||| v == 2 && (b.0 == 42 || b.0 == 86)
}

/// Where record `rec` puts buffer `b`.
pub open spec fn slot(rec: nat, b: BufferId) -> nat {
    rec_slot(rec, b.0)
}

/// The buffer is one cell of two, four or eight bytes, or seven of four.
pub open spec fn way_size(k: nat) -> bool {
    ||| cell_width(k) == 2 && wit_elems(k) == 1 && run_size(k) == 2
    ||| cell_width(k) == 4 && wit_elems(k) == 1 && run_size(k) == 4
    ||| cell_width(k) == 4 && wit_elems(k) == 7 && run_size(k) == 28
    ||| cell_width(k) == 8 && wit_elems(k) == 1 && run_size(k) == 8
}

/// Such a buffer is placed for one row, at its slot, with value `v`'s cells.
pub proof fn lemma_way_placed(rec: nat, v: nat, b: BufferId)
    requires
        rec >= 1,
        v < 3,
        on_way(v, b),
    ensures
        is_witness_buffer(slot(rec, b)),
        run_args(rec).base.contains_key(b) && run_args(rec).base[b] == run_addr(slot(rec, b)),
        tile_ok(run_args(rec), t_row(b), 1, 1),
        table_ok(run_args(rec), b, 1),
        cell_width(slot(rec, b)) == feed_width(client_of(v)),
        cell_codec(slot(rec, b)) == feed_codec(client_of(v), run_codecs()),
        wit_elems(slot(rec, b)) == feed(client_of(v), 1, run_codecs()).len,
        way_size(slot(rec, b)),
{
    lemma_run_args(rec, b);
    lemma_run_ints(rec);
    lemma_way_cells(rec, v, b);
}

/// Its cells are value `v`'s.
proof fn lemma_way_cells(rec: nat, v: nat, b: BufferId)
    requires
        v < 3,
        on_way(v, b),
    ensures
        cell_width(slot(rec, b)) == feed_width(client_of(v)),
        cell_codec(slot(rec, b)) == feed_codec(client_of(v), run_codecs()),
        wit_elems(slot(rec, b)) == feed(client_of(v), 1, run_codecs()).len,
        way_size(slot(rec, b)),
{
    lemma_witness_sample_codecs();
    assert(v == 0 || v == 1 || v == 2);
}

/// The buffer holds its slot's values.
proof fn lemma_way_held(rec: nat, i: nat, v: nat, b: BufferId)
    requires
        rec >= 1,
        v < 3,
        on_way(v, b),
    ensures
        feed_held(
            wit_codecs(),
            client_of(v),
            run_codecs(),
            wit_mem(i),
            run_args(rec),
            b,
            sr_vals(i, slot(rec, b)),
        ),
        sr_vals(i, slot(rec, b)).len() == feed(client_of(v), 1, run_codecs()).len,
{
    lemma_way_placed(rec, v, b);
    lemma_run_row(i, slot(rec, b));
    reveal(sr_vals);
}

/// All of a client value's buffers are placed.
proof fn lemma_run_feeds_placed(rec: nat)
    requires
        rec >= 1,
    ensures
        feeds_placed(run_args(rec), 1, 1),
{
    lemma_run_base(rec);
    lemma_run_ints(rec);
    reveal(feeds_placed);
}

// ---------------------------------------------------------------- What an event touches
/// **A block over a buffer on the way in is that whole buffer.**
pub proof fn lemma_way_block(rec: nat, v: nat, b: BufferId)
    requires
        rec >= 1,
        v < 3,
        on_way(v, b),
    ensures
        block_size(
            run_args(rec),
            whole_of(b, feed_bytes(client_of(v))),
            run_size(slot(rec, b)) as nat,
        ),
        run_args(rec).base[b] == run_addr(slot(rec, b)),
        is_witness_buffer(slot(rec, b)),
{
    lemma_way_placed(rec, v, b);
    lemma_run_ints(rec);
    lemma_block_param(run_args(rec), b, feed_bytes(client_of(v)));
    assert(run_args(rec).ints[feed_bytes(client_of(v))] == run_size(slot(rec, b)));
}

// ---------------------------------------------------------------- The position's fact
/// The position buffer `b` holds no negative word, in any state of the run.
proof fn lemma_run_long_fact(rec: nat, i: nat, b: BufferId)
    requires
        rec >= 1,
        on_way(2, b),
    ensures
        ints_hold(seq![long_fact(b)], wit_mem(i), run_args(rec)),
{
    let (k, m) = (slot(rec, b), wit_mem(i));
    let v = wit_val(i, k, 0);
    lemma_way_placed(rec, 2, b);
    lemma_witness_val_range(i, k, 0);
    lemma_run_int_bytes(i, k, 0);
    lemma_int_cell_word(v);
    let a = run_addr(k);
    assert(addr_plus(a, 8 * 0int) == a);
    assert(read_bytes(m, a, 8) == Some(Seq::new(8, |c: int| int_byte(v, c))));
    lemma_long_fact_holds(m, run_args(rec), b, Seq::new(8, |c: int| int_byte(v, c)));
}

// ---------------------------------------------------------------- One copy of the run
/// A copy of the run, as data: its record, its unit, the value it moves and the two buffers.
pub struct Move {
    /// The serving record, 1 or 2.
    pub rec: nat,
    /// The unit of the serving plan.
    pub u: nat,
    /// The client value (`client_of`).
    pub v: nat,
    /// Where it reads the value.
    pub src: BufferId,
    /// Where it stores the value.
    pub dst: BufferId,
}

/// Unit `u` reads and writes these buffers and no others.
pub open spec fn move_ok(w: Move) -> bool {
    &&& (w.rec == 1 || w.rec == 2) && (w.u < 12 || w.u == 25) && w.v < 3
    &&& on_way(w.v, w.src) && on_way(w.v, w.dst)
    &&& reads_only(w) && writes_only(w)
}

/// The run says that the copy's event reads its source and nothing else.
#[verifier::opaque]
pub open spec fn reads_only(w: Move) -> bool {
    forall|b: nat| #[trigger] reads_at(op_index(w.rec, w.u, 0), b) ==> b == slot(w.rec, w.src)
}

/// The run says that the copy's event writes its destination and nothing else.
#[verifier::opaque]
pub open spec fn writes_only(w: Move) -> bool {
    forall|b: nat| #[trigger] writes_at(op_index(w.rec, w.u, 0), b) ==> b == slot(w.rec, w.dst)
}

/// The host copy of value `v` into rank `r`'s staging is unit `4 v + r`.
pub open spec fn host_move(rec: nat, v: nat, r: nat) -> Move {
    Move { rec, u: 4 * v + r, v, src: BufferId(80 + v), dst: BufferId(74 + 2 * v + r) }
}

/// Rank `r`'s copy of value `v` from its staging is unit `4 v + 2 + r`.
pub open spec fn rank_move(rec: nat, v: nat, r: nat) -> Move {
    Move { rec, u: 4 * v + 2 + r, v, src: BufferId(74 + 2 * v + r), dst: BufferId(landing(v, r)) }
}

/// Place `l` of a serving record's twelve copies writes one buffer: the staging, or where the value
/// lands on the rank.
proof fn lemma_copy_writes(l: nat, b: nat)
    requires
        l < 12,
        serve_writes(l, b),
    ensures
        b == if host_place(l as int) {
            (74 + lane(l as int)) as nat
        } else {
            landing(l / 4, l % 2)
        },
{
}

/// A host copy reads its source only.
proof fn lemma_host_reads(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        reads_only(host_move(rec, v, r)),
{
    reveal(reads_only);
    assert(v == 0 || v == 1 || v == 2);
    assert(r == 0 || r == 1);
    assert(op_place(op_index(rec, (4 * v + r) as nat, 0)) == 4 * v + r);
}

/// A host copy writes its destination only.
proof fn lemma_host_writes(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        writes_only(host_move(rec, v, r)),
{
    reveal(writes_only);
    assert(v == 0 || v == 1 || v == 2);
    assert(r == 0 || r == 1);
    assert(op_place(op_index(rec, (4 * v + r) as nat, 0)) == 4 * v + r);
}

/// A host copy is a copy of the run.
proof fn lemma_host_move_ok(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        move_ok(host_move(rec, v, r)),
{
    lemma_host_reads(rec, v, r);
    lemma_host_writes(rec, v, r);
    assert(r == 0 || r == 1);
}

/// A rank's copy reads its source only.
proof fn lemma_rank_reads(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        reads_only(rank_move(rec, v, r)),
{
    reveal(reads_only);
    assert(v == 0 || v == 1 || v == 2);
    assert(r == 0 || r == 1);
    assert(op_place(op_index(rec, (4 * v + 2 + r) as nat, 0)) == 4 * v + 2 + r);
}

/// A rank's copy writes its destination only.
proof fn lemma_rank_writes(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        writes_only(rank_move(rec, v, r)),
{
    reveal(writes_only);
    let l = (4 * v + 2 + r) as nat;
    let j = op_index(rec, l, 0);
    assert(op_place(j) == l && j >= 8);
    assert(l / 4 == v && l % 2 == r && !host_place(l as int));
    assert forall|b: nat| #[trigger] writes_at(j, b) implies b == rec_slot(rec, landing(v, r)) by {
        lemma_copy_writes(l, b);
    }
}

/// A rank's copy is a copy of the run.
proof fn lemma_rank_move_ok(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        move_ok(rank_move(rec, v, r)),
{
    lemma_rank_reads(rec, v, r);
    lemma_rank_writes(rec, v, r);
    assert(r == 0 || r == 1);
}

/// A host copy leaves in the destination what the source held.
proof fn lemma_host_moved(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        moved(host_move(rec, v, r)),
{
    let w = host_move(rec, v, r);
    let j = op_index(rec, w.u, 0);
    let (a, b) = (slot(rec, w.src), slot(rec, w.dst));
    assert(v == 0 || v == 1 || v == 2);
    assert(r == 0 || r == 1);
    reveal(sr_vals);
    assert(wit_elems(a) == wit_elems(b));
    assert forall|e: nat| e < wit_elems(a) implies wit_val(j, a, e) == #[trigger] wit_val(
        j + 1,
        b,
        e,
    ) by {}
    assert(sr_vals(j, a) =~= sr_vals(j + 1, b)) by {
        assert forall|e: int| 0 <= e < wit_elems(a) implies sr_vals(j, a)[e] == sr_vals(
            j + 1,
            b,
        )[e] by {
            assert(wit_val(j, a, e as nat) == wit_val(j + 1, b, e as nat));
        }
    }
}

/// A rank's copy leaves in the destination what the source held.
proof fn lemma_rank_moved(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        moved(rank_move(rec, v, r)),
{
    let w = rank_move(rec, v, r);
    let j = op_index(rec, w.u, 0);
    let (a, b) = (slot(rec, w.src), slot(rec, w.dst));
    assert(v == 0 || v == 1 || v == 2);
    assert(r == 0 || r == 1);
    reveal(sr_vals);
    assert(wit_elems(a) == wit_elems(b));
    assert forall|e: nat| e < wit_elems(a) implies wit_val(j, a, e) == #[trigger] wit_val(
        j + 1,
        b,
        e,
    ) by {}
    assert(sr_vals(j, a) =~= sr_vals(j + 1, b)) by {
        assert forall|e: int| 0 <= e < wit_elems(a) implies sr_vals(j, a)[e] == sr_vals(
            j + 1,
            b,
        )[e] by {
            assert(wit_val(j, a, e as nat) == wit_val(j + 1, b, e as nat));
        }
    }
}

/// The value is the same on both sides.
pub open spec fn moved(w: Move) -> bool {
    let j = op_index(w.rec, w.u, 0);
    sr_vals(j, slot(w.rec, w.src)) == sr_vals(j + 1, slot(w.rec, w.dst))
}

/// **The copy's event is confined to its two blocks `at` and leaves its promised fact true.**
proof fn lemma_move_confined(w: Move, k: KernelContract, at: (Block, Block))
    requires
        move_ok(w),
        k.events.len() == 1,
        k.events[0].reads == seq![block_read(at.0)],
        k.events[0].writes == seq![block_write(at.1)],
        at.0.buffer == w.src && block_size(
            run_args(w.rec),
            at.0,
            run_size(slot(w.rec, w.src)) as nat,
        ),
        at.1.buffer == w.dst && block_size(
            run_args(w.rec),
            at.1,
            run_size(slot(w.rec, w.dst)) as nat,
        ),
        k.events[0].int_post.len() == 0 || w.v == 2 && k.events[0].int_post == seq![
            long_fact(w.dst),
        ],
    ensures
        event_confined(k, wit_unit(w.rec, w.u), 0),
{
    let (j, ev) = (op_index(w.rec, w.u, 0), wit_unit(w.rec, w.u));
    reveal(reads_only);
    reveal(writes_only);
    lemma_way_placed(w.rec, w.v, w.src);
    lemma_way_placed(w.rec, w.v, w.dst);
    lemma_serving_state_blocks(
        w.rec,
        k.events[0],
        wit_mem(j),
        at,
        (slot(w.rec, w.src), slot(w.rec, w.dst)),
    );
    lemma_serving_state_touched(k, w.rec, w.u);
    lemma_witness_unit(w.rec, w.u);
    lemma_witness_unit_ends(w.rec, w.u);
    if w.v == 2 {
        lemma_run_long_fact(w.rec, j + 1, w.dst);
    }
    reveal(wh_touched);
    reveal(event_confined);
}

/// What the run supplies to `ingress_meets` for the copy `w`.
proof fn lemma_move_supplies(w: Move)
    requires
        move_ok(w),
        moved(w),
    ensures
        ({
            let (ev, j) = (wit_unit(w.rec, w.u), op_index(w.rec, w.u, 0));
            let x = sr_vals(j, slot(w.rec, w.src));
            &&& ev.args == run_args(w.rec) && ev.events.len() == 1
            &&& feeds_placed(ev.args, 1, 1)
            &&& x.len() == feed(client_of(w.v), 1, run_codecs()).len
            &&& feed_held(wit_codecs(), client_of(w.v), run_codecs(), entry(ev), ev.args, w.src, x)
            &&& feed_held(wit_codecs(), client_of(w.v), run_codecs(), exit(ev), ev.args, w.dst, x)
        }),
{
    let j = op_index(w.rec, w.u, 0);
    lemma_witness_unit(w.rec, w.u);
    lemma_witness_unit_ends(w.rec, w.u);
    lemma_run_feeds_placed(w.rec);
    lemma_way_held(w.rec, j, w.v, w.src);
    lemma_way_held(w.rec, j + 1, w.v, w.dst);
}

/// The copies' contracts do not read the row's length.
proof fn lemma_ingress_any_length(v: Client, r: nat, h: nat, c: SampleCodecs)
    ensures
        inbox_contract(v, r, h, c) == inbox_contract(v, r, 0, c),
        stage_contract(v, r, h, c) == stage_contract(v, r, 0, c),
{
    let (f, g) = (feed(v, h, c), feed(v, 0, c));
    assert((f.stage)(r) == (g.stage)(r) && (f.on_rank)(r) == (g.on_rank)(r));
    assert(inbox_copy(f, r) == inbox_copy(g, r));
    assert(stage_copy(f, r) == stage_copy(g, r));
}

/// The two blocks that the copy `w` of a client value moves: both buffers, whole.
pub open spec fn way_blocks(w: Move) -> (Block, Block) {
    (whole_of(w.src, feed_bytes(client_of(w.v))), whole_of(w.dst, feed_bytes(client_of(w.v))))
}

/// What `inbox_contract` says its event does.
proof fn lemma_host_event(rec: nat, v: nat, r: nat)
    requires
        v < 3,
        r < 2,
    ensures
        ({
            let (k, w) = (inbox_contract(client_of(v), r, 1, run_codecs()), host_move(rec, v, r));
            &&& b_inbox(client_of(v)) == w.src && b_stage(client_of(v), r) == w.dst
            &&& k.events.len() == 1
            &&& k.events[0].reads == seq![block_read(way_blocks(w).0)]
            &&& k.events[0].writes == seq![block_write(way_blocks(w).1)]
            &&& k.events[0].int_post.len() == 0
        }),
{
    assert(v == 0 || v == 1 || v == 2);
    reveal(copy_contract);
}

/// What `stage_contract` says its event does.
proof fn lemma_rank_event(rec: nat, v: nat, r: nat)
    requires
        v < 3,
        r < 2,
    ensures
        ({
            let (k, w) = (stage_contract(client_of(v), r, 1, run_codecs()), rank_move(rec, v, r));
            &&& b_stage(client_of(v), r) == w.src && b_rank(client_of(v), r) == w.dst
            &&& k.events.len() == 1
            &&& k.events[0].reads == seq![block_read(way_blocks(w).0)]
            &&& k.events[0].writes == seq![block_write(way_blocks(w).1)]
            &&& k.events[0].int_post == (if v == 2 {
                seq![long_fact(w.dst)]
            } else {
                Seq::empty()
            })
        }),
{
    let (cv, c) = (client_of(v), run_codecs());
    assert(v == 0 || v == 1 || v == 2);
    lemma_fact_copy(stage_copy(feed(cv, 1, c), r), feed_facts(cv, b_rank(cv, r)));
}

/// **The host's copy of value `v` into rank `r`'s staging meets its contract in serving record
/// `rec`** (unit `4 v + r`).
pub proof fn lemma_witness_inbox_meets(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        meets(
            inbox_contract(client_of(v), r, 0, run_codecs()),
            wit_sem(),
            wit_unit(rec, 4 * v + r),
        ),
        no_item_faulted(
            wit_codecs(),
            inbox_contract(client_of(v), r, 0, run_codecs()),
            wit_unit(rec, 4 * v + r),
        ),
{
    let (w, cv, c) = (host_move(rec, v, r), client_of(v), run_codecs());
    let k = inbox_contract(cv, r, 1, c);
    lemma_host_move_ok(rec, v, r);
    lemma_host_moved(rec, v, r);
    lemma_host_event(rec, v, r);
    lemma_way_block(rec, v, w.src);
    lemma_way_block(rec, v, w.dst);
    lemma_move_confined(w, k, way_blocks(w));
    lemma_move_supplies(w);
    lemma_inbox_meets(
        cv,
        r,
        1,
        c,
        wit_sem(),
        wit_unit(rec, w.u),
        sr_vals(op_index(rec, w.u, 0), slot(rec, w.src)),
    );
    lemma_ingress_any_length(cv, r, 1, c);
}

/// **Rank `r`'s copy of value `v` from its staging meets its contract in serving record `rec`**
/// (unit `4 v + 2 + r`).
pub proof fn lemma_witness_stage_meets(rec: nat, v: nat, r: nat)
    requires
        rec == 1 || rec == 2,
        v < 3,
        r < 2,
    ensures
        meets(
            stage_contract(client_of(v), r, 0, run_codecs()),
            wit_sem(),
            wit_unit(rec, 4 * v + 2 + r),
        ),
        no_item_faulted(
            wit_codecs(),
            stage_contract(client_of(v), r, 0, run_codecs()),
            wit_unit(rec, 4 * v + 2 + r),
        ),
{
    let (w, cv, c) = (rank_move(rec, v, r), client_of(v), run_codecs());
    let k = stage_contract(cv, r, 1, c);
    lemma_rank_move_ok(rec, v, r);
    lemma_rank_moved(rec, v, r);
    lemma_rank_event(rec, v, r);
    lemma_way_block(rec, v, w.src);
    lemma_way_block(rec, v, w.dst);
    lemma_move_confined(w, k, way_blocks(w));
    lemma_move_supplies(w);
    lemma_stage_meets(
        cv,
        r,
        1,
        c,
        wit_sem(),
        wit_unit(rec, w.u),
        sr_vals(op_index(rec, w.u, 0), slot(rec, w.src)),
    );
    lemma_ingress_any_length(cv, r, 1, c);
}

// ---------------------------------------------------------------- The token's way back
/// The token readback is unit 25: rank 0's token table to the host's.
pub open spec fn token_move(rec: nat) -> Move {
    Move { rec, u: 25, v: 2, src: BufferId(42), dst: BufferId(86) }
}

/// It is a copy of the run, and moves the token.
proof fn lemma_token_move(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        move_ok(token_move(rec)),
        moved(token_move(rec)),
{
    let w = token_move(rec);
    let j = op_index(rec, 25, 0);
    assert(op_place(j) == 26);
    assert(reads_only(w)) by {
        reveal(reads_only);
    }
    assert(writes_only(w)) by {
        reveal(writes_only);
    }
    reveal(sr_vals);
    assert(wit_val(j, 42, 0) == wit_val(j + 1, 86, 0));
    assert(sr_vals(j, 42) =~= sr_vals(j + 1, 86));
}

/// What its contract says its event does.
proof fn lemma_token_event(rec: nat)
    ensures
        ({
            let (k, w) = (copy_contract(readback_copy(wit_codec())), token_move(rec));
            &&& k.events.len() == 1 && k.events[0].int_post.len() == 0
            &&& k.events[0].reads == seq![block_read(word_of(w.src))]
            &&& k.events[0].writes == seq![block_write(word_of(w.dst))]
        }),
{
    reveal(copy_contract);
}

/// **The token readback meets its contract in serving record `rec`** (unit 25).
pub proof fn lemma_witness_readback_meets(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        meets(copy_contract(readback_copy(wit_codec())), wit_sem(), wit_unit(rec, 25)),
        no_item_faulted(wit_codecs(), copy_contract(readback_copy(wit_codec())), wit_unit(rec, 25)),
{
    let (w, c, cy) = (token_move(rec), run_codecs(), readback_copy(wit_codec()));
    let (ev, x) = (wit_unit(rec, 25), sr_vals(op_index(rec, 25, 0), 42));
    lemma_token_move(rec);
    lemma_token_event(rec);
    lemma_way_placed(rec, 2, w.src);
    lemma_way_placed(rec, 2, w.dst);
    lemma_block_word(run_args(rec), w.src);
    lemma_block_word(run_args(rec), w.dst);
    lemma_move_confined(w, copy_contract(cy), (word_of(w.src), word_of(w.dst)));
    lemma_move_supplies(w);
    lemma_feed_at_holds(wit_codecs(), Client::Pos, c, entry(ev), ev.args, w.src, x);
    lemma_feed_at_holds(wit_codecs(), Client::Pos, c, exit(ev), ev.args, w.dst, x);
    lemma_lin_var(ev.args, Seq::empty(), Var::Param(p_b()), 1);
    lemma_plain_copy_meets(cy, wit_sem(), ev, x);
}

} // verus!

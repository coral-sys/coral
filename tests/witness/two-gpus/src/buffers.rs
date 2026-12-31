//! Buffer-level framing, shared by the startup-check witnesses: a view's bytes lie in its buffer's
//! byte range, and a unit changes only the ranges its outputs lie in. So a stored value survives
//! every unit that does not write its buffer.
use crate::head_units::*;
use crate::head_view::*;
use crate::local::*;
use crate::tile::*;
use crate::table::*;
use crate::sampler::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Views inside a range
/// Every byte `v` may write or load, and every byte a fact stored through `v` depends on, is in
/// `r`, and every index word of `v` has a value, at any memory.
#[verifier::opaque]
pub open spec fn view_inside(args: Args, v: View, r: ISet<Addr>) -> bool {
    &&& forall|m: Mem| #[trigger] view_defined(m, args, v)
    &&& forall|m: Mem, x: Addr| #[trigger]
        view_write_bytes(m, args, v).contains(x) ==> r.contains(x)
    &&& forall|m: Mem, x: Addr| #[trigger] view_footprint(m, args, v).contains(x) ==> r.contains(x)
    &&& forall|m: Mem, t: TargetName, x: Addr|
        target_no_index_words(t) && #[trigger] footprint(
            m,
            args,
            MemAssert::Stores { view: v, target: t },
        ).contains(x) ==> r.contains(x)
}

/// The writes of a view inside `r` are in `r`.
pub proof fn lemma_inside_writes(m: Mem, args: Args, v: View, r: ISet<Addr>)
    requires
        view_inside(args, v, r),
    ensures
        view_write_bytes(m, args, v).subset_of(r),
{
    reveal(view_inside);
}

/// The loads of a view inside `r` are in `r`.
pub proof fn lemma_inside_loads(m: Mem, args: Args, v: View, r: ISet<Addr>)
    requires
        view_inside(args, v, r),
    ensures
        view_footprint(m, args, v).subset_of(r),
{
    reveal(view_inside);
}

/// A view inside `r` is defined.
pub proof fn lemma_inside_defined(m: Mem, args: Args, v: View, r: ISet<Addr>)
    requires
        view_inside(args, v, r),
    ensures
        view_defined(m, args, v),
{
    reveal(view_inside);
}

/// A fact stored through a view inside `r` depends on `r` only.
pub proof fn lemma_inside_footprint(m: Mem, args: Args, v: View, t: TargetName, r: ISet<Addr>)
    requires
        view_inside(args, v, r),
        target_no_index_words(t),
    ensures
        footprint(m, args, MemAssert::Stores { view: v, target: t }).subset_of(r),
{
    reveal(view_inside);
}

/// A view that reads no index word is inside `r` when the bytes of its cells and write units are,
/// at every point.
pub open spec fn cells_inside(args: Args, v: View, r: ISet<Addr>) -> bool {
    forall|m: Mem, pt: Point, x: Addr|
        #![trigger point_ok(m, args, v, pt), r.contains(x)]
        point_ok(m, args, v, pt) && (cells_bytes(m, args, pt, v.cells).contains(x) || cells_bytes(
            m,
            args,
            pt,
            v.write_units,
        ).contains(x)) ==> r.contains(x)
}

/// No guard, cell or write unit of `v` reads an index word.
pub open spec fn index_free(v: View) -> bool {
    &&& cells_no_index_words(v.cells)
    &&& cells_no_index_words(v.write_units)
    &&& cells_guards_no_index_words(v.guards)
}

pub open spec fn cells_guards_no_index_words(gs: Seq<Affine>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> (#[trigger] gs[k]).words.len() == 0
}

pub proof fn lemma_view_inside(args: Args, v: View, r: ISet<Addr>)
    requires
        index_free(v),
        cells_inside(args, v, r),
        forall|m: Mem| #[trigger] view_defined(m, args, v),
    ensures
        view_inside(args, v, r),
{
    reveal(view_inside);
    assert forall|m: Mem, x: Addr| #[trigger]
        view_write_bytes(m, args, v).contains(x) implies r.contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        assert(point_ok(m, args, v, pt));
    }
    assert forall|m: Mem, x: Addr| #[trigger]
        view_footprint(m, args, v).contains(x) implies r.contains(x) by {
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
        assert(!guards_reads(args, pt, v.guards).contains(x));
        assert(!cells_reads(args, pt, v.cells).contains(x));
        assert(!cells_reads(args, pt, v.write_units).contains(x));
        assert(point_ok(m, args, v, pt));
    }
    assert forall|m: Mem, t: TargetName, x: Addr|
        target_no_index_words(t) && #[trigger] footprint(
            m,
            args,
            MemAssert::Stores { view: v, target: t },
        ).contains(x) implies r.contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x) || (
            guards_hold(m, args, pt, v.guards) && (cells_reads(args, pt, v.cells).contains(x)
                || target_reads(args, pt, t).contains(x) || cells_bytes(
                m,
                args,
                pt,
                v.cells,
            ).contains(x))));
        assert(!guards_reads(args, pt, v.guards).contains(x));
        assert(!cells_reads(args, pt, v.cells).contains(x));
        assert(!target_reads(args, pt, t).contains(x));
        assert(point_ok(m, args, v, pt));
    }
}

// ---------------------------------------------------------------- The three kinds of view
/// A tile's `b` rows of `n` elements end within `size` bytes.
pub open spec fn tile_fits(args: Args, t: Tile, b: nat, n: nat, size: nat) -> bool {
    &&& tile_ok(args, t, b, n)
    &&& 0 <= args.ints[t.stride]
    &&& b >= 1 && n >= 1 ==> (b - 1) * args.ints[t.stride] + t.width * n <= size
}

/// The byte range a tile of `size` bytes occupies.
pub open spec fn tile_range(args: Args, t: Tile, size: nat) -> ISet<Addr> {
    byte_range(args.base[t.buffer], size)
}

/// A tile lies in its byte range.
pub proof fn lemma_tile_inside(args: Args, t: Tile, codec: CodecId, b: nat, n: nat, size: nat)
    requires
        tile_fits(args, t, b, n, size),
    ensures
        view_inside(args, tile_view(t, codec), tile_range(args, t, size)),
{
    let v = tile_view(t, codec);
    let r = tile_range(args, t, size);
    lemma_tile_view(t, codec);
    assert forall|m: Mem, pt: Point, x: Addr|
        #![trigger point_ok(m, args, v, pt), r.contains(x)]
        point_ok(m, args, v, pt) && (cells_bytes(m, args, pt, v.cells).contains(x) || cells_bytes(
            m,
            args,
            pt,
            v.write_units,
        ).contains(x)) implies r.contains(x) by {
        lemma_tile_point(m, args, t, codec, b, n, pt);
        lemma_tile_cell(m, args, t, b, n, pt);
        // Row `pt[0]` of `b` starts within `(b - 1) * stride` bytes.
        lemma_mul_nonnegative(pt[0], args.ints[t.stride]);
        lemma_mul_inequality(pt[0], b - 1, args.ints[t.stride]);
        // Element `pt[2]` ends within the row's `width * n` bytes.
        let (e, w) = (pt[2], t.width as int);
        lemma_mul_nonnegative(w, e);
        lemma_mul_inequality(e + 1, n as int, w);
        lemma_mul_is_distributive_add_other_way(w, e, 1);
        lemma_mul_is_commutative(w, e);
        lemma_mul_is_commutative(w, n as int);
        assert(cell_bytes(m, args, pt, tile_cell(t)).contains(x));
    }
    assert forall|m: Mem| #[trigger] view_defined(m, args, v) by {
        lemma_tile_defined(m, args, t, codec, b, n);
    }
    lemma_view_inside(args, v, r);
}

/// A packed table of `b` rows lies in the first `b * width * n` bytes of its buffer.
pub proof fn lemma_table_inside(
    args: Args,
    t: BufferId,
    width: nat,
    n: nat,
    codec: CodecId,
    b: nat,
    size: nat,
)
    requires
        table_ok(args, t, b),
        1 <= width,
        b * (width * n) <= size,
    ensures
        view_inside(args, table_view(t, width, n, codec), byte_range(args.base[t], size)),
{
    let v = table_view(t, width, n, codec);
    let r = byte_range(args.base[t], size);
    lemma_table_view(t, width, n, codec);
    assert forall|m: Mem, pt: Point, x: Addr|
        #![trigger point_ok(m, args, v, pt), r.contains(x)]
        point_ok(m, args, v, pt) && (cells_bytes(m, args, pt, v.cells).contains(x) || cells_bytes(
            m,
            args,
            pt,
            v.write_units,
        ).contains(x)) implies r.contains(x) by {
        lemma_table_point(m, args, t, width, n, codec, b, pt);
        lemma_table_cell(m, args, t, width, n, pt);
        // Element `pt[2]` of row `pt[0]` ends within the first `b` rows of `width * n` bytes.
        let (i, e, w) = (pt[0], pt[2], (width * n) as int);
        lemma_mul_nonnegative(width as int, e);
        lemma_mul_nonnegative(width as int, n as int);
        lemma_mul_nonnegative(w, i);
        lemma_mul_inequality(e + 1, n as int, width as int);
        lemma_mul_is_distributive_add_other_way(width as int, e, 1);
        lemma_mul_inequality(i + 1, b as int, w);
        lemma_mul_is_distributive_add_other_way(w, i, 1);
        lemma_mul_is_commutative(w, i);
        lemma_mul_is_commutative(w, b as int);
        lemma_mul_is_commutative(width as int, e);
        lemma_mul_is_commutative(width as int, n as int);
        assert(cell_bytes(m, args, pt, table_cell(t, width, n)).contains(x));
    }
    assert forall|m: Mem| #[trigger] view_defined(m, args, v) by {
        lemma_table_owned(m, args, t, width, n, codec, b);
    }
    lemma_view_inside(args, v, r);
}

/// The accumulator rows are a tile.
pub open spec fn t_acc(r: nat) -> Tile {
    Tile { buffer: b_acc(r), width: elem_bytes(), items: Some(p_b()), stride: p_row(), len: p_n() }
}

pub proof fn lemma_row_is_tile(r: nat, codec: CodecId)
    ensures
        row_view(r, codec) == tile_view(t_acc(r), codec),
{
    reveal(row_view);
    reveal(tile_view);
}

/// The byte range of rank `q`'s gather buffer.
pub open spec fn rm_range(args: Args, q: nat, size: nat) -> ISet<Addr> {
    byte_range(args.base[b_gather(q)], size)
}

/// The rank-major logits lie in the gather buffer's byte range.
pub proof fn lemma_rank_major_inside(
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
    size: nat,
)
    requires
        rm_ok(args, q, b, s, cap),
        elem_bytes() * s * cap * 2 <= size,
    ensures
        view_inside(args, rm_view(q, codec), rm_range(args, q, size)),
{
    let v = rm_view(q, codec);
    let r = rm_range(args, q, size);
    lemma_rank_major_view(q, codec);
    assert forall|m: Mem, pt: Point, x: Addr|
        #![trigger point_ok(m, args, v, pt), r.contains(x)]
        point_ok(m, args, v, pt) && (cells_bytes(m, args, pt, v.cells).contains(x) || cells_bytes(
            m,
            args,
            pt,
            v.write_units,
        ).contains(x)) implies r.contains(x) by {
        lemma_rank_major_point(m, args, q, codec, b, s, cap, pt);
        lemma_rank_major_cell(m, args, q, b, s, cap, pt);
        // Column `pt[2] - k * s` of row `pt[0]` of block `k = pt[3]` lies inside the two blocks of
        // `s * cap` elements.
        let (i, k, w) = (pt[0], pt[3], (elem_bytes() * s) as int);
        lemma_mul_nonnegative(i, w);
        lemma_mul_inequality(i, cap - 1, w);
        lemma_mul_is_commutative(cap - 1, w);
        lemma_mul_is_distributive_sub(w, cap as int, 1);
        lemma_mul_nonnegative(w, cap - 1);
        lemma_mul_basics(w * (cap - 1));
        lemma_mul_basics(s as int);
        lemma_mul_is_associative(elem_bytes() as int, s as int, cap as int);
        if k == 0 {
            assert(k * (s as int) == 0 * (s as int) && k * (w * (cap - 1)) == 0 * (w * (cap - 1)));
        } else {
            assert(k * (s as int) == 1 * (s as int) && k * (w * (cap - 1)) == 1 * (w * (cap - 1)));
        }
        assert(cell_bytes(m, args, pt, rm_cell(q)).contains(x));
    }
    assert(v.guards[0].words.len() == 0 && v.guards[1].words.len() == 0);
    assert forall|m: Mem| #[trigger] view_defined(m, args, v) by {
        lemma_rank_major_defined(m, args, q, codec, b, s, cap);
    }
    lemma_view_inside(args, v, r);
}

// ---------------------------------------------------------------- A unit's writes
/// Every event of contract `k` stores only into `w` (under its integer precondition, as `event_ok`
/// says).
pub open spec fn writes_inside(args: Args, k: KernelContract, w: ISet<Addr>) -> bool {
    &&& k.events.len() >= 1
    &&& forall|j: int, o: int|
        0 <= j < k.events.len() && 0 <= o < k.events[j].writes.len() ==> view_inside(
            args,
            #[trigger] k.events[j].writes[o],
            w,
        )
}

/// The unit's events met the physical half of their contract, each with its integer precondition at
/// its entry memory.
pub open spec fn events_ran(k: KernelContract, ev: UnitEvent) -> bool {
    &&& ev.events.len() == k.events.len()
    &&& event_chain_ok(ev)
    &&& forall|j: int|
        0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j])
    &&& forall|j: int|
        0 <= j < k.events.len() ==> ints_hold(
            #[trigger] k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        )
}

/// Event `j` of a unit whose writes lie in `w` changes nothing outside `w`.
pub proof fn lemma_event_changes(k: KernelContract, ev: UnitEvent, w: ISet<Addr>, j: int)
    requires
        writes_inside(ev.args, k, w),
        events_ran(k, ev),
        0 <= j < k.events.len(),
    ensures
        agree_on(ev.events[j].m0, ev.events[j].m1, w.complement()),
{
    let (e, se) = (k.events[j], ev.events[j]);
    assert(event_ok(k.events[j], ev.args, ev.events[j]));
    assert(ints_hold(k.events[j].int_pre, se.m0, ev.args));
    assert forall|x: Addr| se.stores.contains(x) implies w.contains(x) by {
        assert(views_write_bytes(se.m0, ev.args, e.writes).contains(x));
        let o = choose|o: int|
            0 <= o < e.writes.len() && #[trigger] view_write_bytes(
                se.m0,
                ev.args,
                e.writes[o],
            ).contains(x);
        assert(view_inside(ev.args, k.events[j].writes[o], w));
        lemma_inside_writes(se.m0, ev.args, e.writes[o], w);
    }
    assert(agree_on(se.m0, se.m1, se.stores.complement()));
    assert forall|x: Addr| #[trigger]
        w.complement().contains(x) implies se.stores.complement().contains(x) by {}
}

/// Events `0..=j` of the unit leave everything outside `w` alone.
proof fn lemma_events_change(k: KernelContract, ev: UnitEvent, w: ISet<Addr>, j: int)
    requires
        writes_inside(ev.args, k, w),
        events_ran(k, ev),
        0 <= j < k.events.len(),
    ensures
        agree_on(ev.events[0].m0, ev.events[j].m1, w.complement()),
    decreases j,
{
    lemma_event_changes(k, ev, w, j);
    if j > 0 {
        lemma_events_change(k, ev, w, j - 1);
        assert(ev.events[j - 1].m1 == ev.events[j].m0);
    }
}

/// A unit whose events store only into `w` changes nothing outside `w`.
pub proof fn lemma_unit_changes(k: KernelContract, ev: UnitEvent, w: ISet<Addr>)
    requires
        writes_inside(ev.args, k, w),
        events_ran(k, ev),
    ensures
        agree_on(entry(ev), exit(ev), w.complement()),
{
    lemma_events_change(k, ev, w, k.events.len() - 1);
    assert(entry(ev) == ev.events[0].m0 && exit(ev) == ev.events[k.events.len() - 1].m1);
}

// ---------------------------------------------------------------- Across a step's units
/// The memory before unit `u` of a record, and after its last unit.
pub open spec fn mem_before(st: PlanInvocation, u: int) -> Mem {
    if u < st.units.len() {
        entry(st.units[u])
    } else {
        invocation_exit(st)
    }
}

/// Units `lo..hi` leave the bytes of `f` alone.
pub proof fn lemma_units_agree(d: Deployment, st: PlanInvocation, f: ISet<Addr>, lo: int, hi: int)
    requires
        invocation_shape_ok(d, st),
        0 <= lo <= hi <= st.units.len(),
        forall|u: int|
            lo <= u < hi ==> agree_on(entry(#[trigger] st.units[u]), exit(st.units[u]), f),
    ensures
        agree_on(mem_before(st, lo), mem_before(st, hi), f),
    decreases hi - lo,
{
    if lo < hi {
        lemma_units_agree(d, st, f, lo, hi - 1);
        let u = hi - 1;
        assert(agree_on(entry(st.units[u]), exit(st.units[u]), f));
        if hi < st.units.len() {
            assert(exit(st.units[u]) == entry(st.units[u + 1]));
        }
    }
}

/// A step of a deployment, with the codecs and the valuation that read its values.
pub struct StepAt {
    pub cx: CodecEnv,
    pub d: Deployment,
    pub st: PlanInvocation,
    pub env: Env,
}

/// **A stored fact survives units that do not write its buffer.** The fact lies in `r`, and every
/// unit of `lo..hi` leaves `r` alone.
pub proof fn lemma_stores_carried(
    sa: StepAt,
    v: View,
    t: TargetName,
    r: ISet<Addr>,
    lo: int,
    hi: int,
)
    requires
        invocation_shape_ok(sa.d, sa.st),
        0 <= lo <= hi <= sa.st.units.len(),
        view_inside(sa.st.args, v, r),
        target_no_index_words(t),
        forall|u: int|
            lo <= u < hi ==> agree_on(entry(#[trigger] sa.st.units[u]), exit(sa.st.units[u]), r),
        holds(
            sa.cx,
            mem_before(sa.st, lo),
            sa.st.args,
            sa.st.names,
            MemAssert::Stores { view: v, target: t },
            sa.env,
        ),
    ensures
        holds(
            sa.cx,
            mem_before(sa.st, hi),
            sa.st.args,
            sa.st.names,
            MemAssert::Stores { view: v, target: t },
            sa.env,
        ),
{
    let (cx, d, st, env) = (sa.cx, sa.d, sa.st, sa.env);
    let a = MemAssert::Stores { view: v, target: t };
    let (m0, m1) = (mem_before(st, lo), mem_before(st, hi));
    lemma_units_agree(d, st, r, lo, hi);
    lemma_inside_footprint(m0, st.args, v, t, r);
    assert(agree_on(m0, m1, footprint(m0, st.args, a)));
    lemma_frame(cx, m0, m1, st.args, st.names, a, env);
}

} // verus!

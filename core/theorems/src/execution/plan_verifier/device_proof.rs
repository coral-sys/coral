//! Proof of `crate::execution::plan_verifier::lemma_event_on_devices`: a byte a view loads or
//! stores lies in a buffer the view names, and a buffer's bytes are on the device its base has,
//! which `args_ok` ties to the frame.
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use vstd::prelude::*;

verus! {

/// A byte an affine term's words cover is on the device of a buffer the term loads.
proof fn lemma_word_device(args: Args, pt: Point, a: Affine, x: Addr) -> (b: BufferId)
    requires
        affine_reads(args, pt, a).contains(x),
    ensures
        affine_uses_buffer(a, b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
{
    let k = choose|k: int|
        0 <= k < a.words.len() && #[trigger] word_bytes(args, pt, a.words[k].1).contains(x);
    let b = a.words[k].1.buffer;
    assert(affine_uses_buffer(a, b));
    b
}

/// A view that reads an index word at any point loads an index word of some buffer.
pub proof fn lemma_index_word_loaded(args: Args, v: View, x: Addr)
    requires
        view_index_words(args, v).contains(x),
    ensures
        exists|b: BufferId| view_loads(v, b),
{
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
            || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x));
    let b = if guards_reads(args, pt, v.guards).contains(x) {
        let k = choose|k: int|
            0 <= k < v.guards.len() && #[trigger] affine_reads(args, pt, v.guards[k]).contains(x);
        lemma_word_device(args, pt, v.guards[k], x)
    } else if cells_reads(args, pt, v.cells).contains(x) {
        let k = choose|k: int|
            0 <= k < v.cells.len() && #[trigger] affine_reads(args, pt, v.cells[k].offset).contains(
                x,
            );
        lemma_word_device(args, pt, v.cells[k].offset, x)
    } else {
        let k = choose|k: int|
            0 <= k < v.write_units.len() && #[trigger] affine_reads(
                args,
                pt,
                v.write_units[k].offset,
            ).contains(x);
        lemma_word_device(args, pt, v.write_units[k].offset, x)
    };
    assert(view_loads(v, b));
}

/// A byte of the cells, or of a word an offset loads, is on the device of a buffer the cells touch.
proof fn lemma_cell_device(m: Mem, args: Args, pt: Point, cs: Seq<Cell>, x: Addr) -> (b: BufferId)
    requires
        cells_reads(args, pt, cs).contains(x) || cells_bytes(m, args, pt, cs).contains(x),
    ensures
        cells_touch(cs, b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
{
    if cells_reads(args, pt, cs).contains(x) {
        let k = choose|k: int|
            0 <= k < cs.len() && #[trigger] affine_reads(args, pt, cs[k].offset).contains(x);
        let b = lemma_word_device(args, pt, cs[k].offset, x);
        assert(cs[k].buffer == cs[k].buffer);
        b
    } else {
        let k = choose|k: int|
            0 <= k < cs.len() && #[trigger] cell_bytes(m, args, pt, cs[k]).contains(x);
        assert(cs[k].buffer == cs[k].buffer);
        cs[k].buffer
    }
}

/// A byte a view loads or stores is on the device of a buffer it touches.
proof fn lemma_view_device(m: Mem, args: Args, v: View, x: Addr) -> (b: BufferId)
    requires
        view_footprint(m, args, v).contains(x) || view_write_bytes(m, args, v).contains(x),
    ensures
        view_touches(v, b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
{
    if view_write_bytes(m, args, v).contains(x) {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        lemma_cell_device(m, args, pt, v.write_units, x)
    } else {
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
        if guards_reads(args, pt, v.guards).contains(x) {
            let k = choose|k: int|
                0 <= k < v.guards.len() && #[trigger] affine_reads(args, pt, v.guards[k]).contains(
                    x,
                );
            let b = lemma_word_device(args, pt, v.guards[k], x);
            assert(affine_uses_buffer(v.guards[k], b));
            b
        } else if cells_reads(args, pt, v.write_units).contains(x) {
            lemma_cell_device(m, args, pt, v.write_units, x)
        } else {
            lemma_cell_device(m, args, pt, v.cells, x)
        }
    }
}

pub(super) proof fn lemma_event_devices(
    d: Deployment,
    q: nat,
    args: Args,
    e: AtomicEvent,
    se: EventExecution,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        event_on_devices(d.plans[q as int].frame, e),
        event_ok(e, args, se),
        ints_hold(e.int_pre, se.m0, args),
    ensures
        se.loads.contains(x) || se.stores.contains(x) ==> may_touch(e, x.device),
{
    let f = d.plans[q as int].frame;
    if se.loads.contains(x) {
        assert(views_footprint(se.m0, args, e.reads).contains(x));
        let k = choose|k: int|
            0 <= k < e.reads.len() && #[trigger] view_footprint(se.m0, args, e.reads[k]).contains(
                x,
            );
        let b = lemma_view_device(se.m0, args, e.reads[k], x);
        assert(view_touches(e.reads[k], b));
        assert(event_touches(e, b));
        assert(f.buffers.contains_key(b));
    }
    if se.stores.contains(x) {
        assert(views_write_bytes(se.m0, args, e.writes).contains(x));
        let k = choose|k: int|
            0 <= k < e.writes.len() && #[trigger] view_write_bytes(
                se.m0,
                args,
                e.writes[k],
            ).contains(x);
        let b = lemma_view_device(se.m0, args, e.writes[k], x);
        assert(view_touches(e.writes[k], b));
        assert(event_touches(e, b));
        assert(f.buffers.contains_key(b));
    }
}

/// A byte a view's index words cover is on the device of a buffer the view touches.
proof fn lemma_index_word_device(m: Mem, args: Args, v: View, x: Addr) -> (b: BufferId)
    requires
        view_index_words(args, v).contains(x),
    ensures
        view_touches(v, b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
{
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
            || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x));
    if guards_reads(args, pt, v.guards).contains(x) {
        let k = choose|k: int|
            0 <= k < v.guards.len() && #[trigger] affine_reads(args, pt, v.guards[k]).contains(x);
        let b = lemma_word_device(args, pt, v.guards[k], x);
        assert(affine_uses_buffer(v.guards[k], b));
        b
    } else if cells_reads(args, pt, v.write_units).contains(x) {
        lemma_cell_device(m, args, pt, v.write_units, x)
    } else {
        lemma_cell_device(m, args, pt, v.cells, x)
    }
}

/// A byte the guards of a family or fact read at `pt` is on the device of a buffer one of them
/// loads.
proof fn lemma_guards_device(args: Args, pt: Point, gs: Seq<Affine>, x: Addr) -> (b: BufferId)
    requires
        guards_reads(args, pt, gs).contains(x),
    ensures
        exists|k: int| 0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
{
    let k = choose|k: int|
        0 <= k < gs.len() && #[trigger] affine_reads(args, pt, gs[k]).contains(x);
    let b = lemma_word_device(args, pt, gs[k], x);
    assert(affine_uses_buffer(gs[k], b));
    b
}

/// A byte an integer fact's footprint covers, at any memory, is on the device of a buffer the fact
/// loads.
pub(super) proof fn lemma_fact_device(m: Mem, args: Args, a: MemAssert, x: Addr) -> (b: BufferId)
    requires
        footprint(m, args, a).contains(x),
    ensures
        fact_loads(a, b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
{
    match a {
        MemAssert::Stores { view, target } => {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, view.rank, view.bounds) && (guards_reads(
                    args,
                    pt,
                    view.guards,
                ).contains(x) || (guards_hold(m, args, pt, view.guards) && (cells_reads(
                    args,
                    pt,
                    view.cells,
                ).contains(x) || target_reads(args, pt, target).contains(x) || cells_bytes(
                    m,
                    args,
                    pt,
                    view.cells,
                ).contains(x))));
            if guards_reads(args, pt, view.guards).contains(x) {
                lemma_guards_device(args, pt, view.guards, x)
            } else if target_reads(args, pt, target).contains(x) {
                if affine_reads(args, pt, target.group).contains(x) {
                    lemma_word_device(args, pt, target.group, x)
                } else if affine_reads(args, pt, target.index).contains(x) {
                    lemma_word_device(args, pt, target.index, x)
                } else {
                    lemma_word_device(args, pt, target.element, x)
                }
            } else {
                lemma_cell_device(m, args, pt, view.cells, x)
            }
        },
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) && (guards_reads(args, pt, guards).contains(x) || (
                guards_hold(m, args, pt, guards) && affine_reads(args, pt, conclusion).contains(
                    x,
                )));
            if guards_reads(args, pt, guards).contains(x) {
                lemma_guards_device(args, pt, guards, x)
            } else {
                lemma_word_device(args, pt, conclusion, x)
            }
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) && (guards_reads(args, pt, guards).contains(x) || (
                guards_hold(m, args, pt, guards) && affine_reads(args, pt, value).contains(x)));
            if guards_reads(args, pt, guards).contains(x) {
                lemma_guards_device(args, pt, guards, x)
            } else {
                lemma_word_device(args, pt, value, x)
            }
        },
        MemAssert::Apart { left, right } => {
            if exists|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) && (guards_reads(
                    args,
                    pt,
                    left.guards,
                ).contains(x) || (guards_hold(m, args, pt, left.guards) && affine_reads(
                    args,
                    pt,
                    left.value,
                ).contains(x))) {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, left.rank, left.bounds) && (guards_reads(
                        args,
                        pt,
                        left.guards,
                    ).contains(x) || (guards_hold(m, args, pt, left.guards) && affine_reads(
                        args,
                        pt,
                        left.value,
                    ).contains(x)));
                if guards_reads(args, pt, left.guards).contains(x) {
                    lemma_guards_device(args, pt, left.guards, x)
                } else {
                    lemma_word_device(args, pt, left.value, x)
                }
            } else {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, right.rank, right.bounds) && (guards_reads(
                        args,
                        pt,
                        right.guards,
                    ).contains(x) || (guards_hold(m, args, pt, right.guards) && affine_reads(
                        args,
                        pt,
                        right.value,
                    ).contains(x)));
                if guards_reads(args, pt, right.guards).contains(x) {
                    lemma_guards_device(args, pt, right.guards, x)
                } else {
                    lemma_word_device(args, pt, right.value, x)
                }
            }
        },
    }
}

/// The frame half: a buffer the event touches or states a fact about is on a device it may touch.
proof fn lemma_buffer_touch(d: Deployment, q: nat, args: Args, e: AtomicEvent, b: BufferId, x: Addr)
    requires
        args_ok(d, q, args),
        event_on_devices(d.plans[q as int].frame, e),
        event_touches(e, b) || event_states(e, b),
        args.base.contains_key(b),
        x.device == args.base[b].device,
    ensures
        may_touch(e, x.device),
{
    let f = d.plans[q as int].frame;
    assert(f.buffers.contains_key(b));
}

pub(super) proof fn lemma_contract_bytes_devices(
    d: Deployment,
    q: nat,
    args: Args,
    e: AtomicEvent,
    m: Mem,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        event_on_devices(d.plans[q as int].frame, e),
    ensures
        views_footprint(m, args, e.reads).contains(x) || views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) || views_index_words(args, e.writes).contains(x) || asserts_footprint(
            m,
            args,
            e.int_pre,
        ).contains(x) || asserts_footprint(m, args, e.int_post).contains(x) ==> may_touch(
            e,
            x.device,
        ),
{
    if views_footprint(m, args, e.reads).contains(x) {
        let k = choose|k: int|
            0 <= k < e.reads.len() && #[trigger] view_footprint(m, args, e.reads[k]).contains(x);
        let b = lemma_view_device(m, args, e.reads[k], x);
        assert(event_touches(e, b));
        lemma_buffer_touch(d, q, args, e, b, x);
    } else if views_write_bytes(m, args, e.writes).contains(x) {
        let k = choose|k: int|
            0 <= k < e.writes.len() && #[trigger] view_write_bytes(m, args, e.writes[k]).contains(
                x,
            );
        let b = lemma_view_device(m, args, e.writes[k], x);
        assert(event_touches(e, b));
        lemma_buffer_touch(d, q, args, e, b, x);
    } else if views_index_words(args, e.writes).contains(x) {
        let k = choose|k: int|
            0 <= k < e.writes.len() && #[trigger] view_index_words(args, e.writes[k]).contains(x);
        let b = lemma_index_word_device(m, args, e.writes[k], x);
        assert(event_touches(e, b));
        lemma_buffer_touch(d, q, args, e, b, x);
    } else if asserts_footprint(m, args, e.int_pre).contains(x) {
        let k = choose|k: int|
            0 <= k < e.int_pre.len() && #[trigger] footprint(m, args, e.int_pre[k]).contains(x);
        let b = lemma_fact_device(m, args, e.int_pre[k], x);
        assert(event_states(e, b));
        lemma_buffer_touch(d, q, args, e, b, x);
    } else if asserts_footprint(m, args, e.int_post).contains(x) {
        let k = choose|k: int|
            0 <= k < e.int_post.len() && #[trigger] footprint(m, args, e.int_post[k]).contains(x);
        let b = lemma_fact_device(m, args, e.int_post[k], x);
        assert(event_states(e, b));
        lemma_buffer_touch(d, q, args, e, b, x);
    }
}

} // verus!

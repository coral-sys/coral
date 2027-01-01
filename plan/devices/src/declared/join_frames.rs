//! The buffers of a merged unit: those of the plan against those that its parts were written for,
//! whether they lie apart, and what the target is asked.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::buffer_lists::*;
#[cfg(verus_keep_ghost)]
use super::joined::*;
use super::*;
use crate::contract_bytes::placed::OriginData;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::bytes_apart::bufs_apart;
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// Whether `f` has buffer `b`, whole.
fn check_has_buffer(f: &FrameData, b: usize) -> (r: bool)
    ensures
        r ==> has_buffer(*f, b as int),
{
    if b >= f.buffers.len() {
        return false;
    }
    let at = &f.buffers[b];
    if at.alloc >= f.allocs.len() as u64 {
        return false;
    }
    match at.first.checked_add(at.count) {
        Some(end) => end <= f.allocs[at.alloc as usize].tiles.len() as u64,
        None => false,
    }
}

/// Whether buffer `b` is in both frames, on one device and as long.
fn check_same_buffer(now: &FrameData, was: &FrameData, b: usize) -> (r: bool)
    ensures
        r ==> {
            &&& has_buffer(*now, b as int) && has_buffer(*was, b as int)
            &&& now.allocs@[now.buffers@[b as int].alloc as int].device
                == was.allocs@[was.buffers@[b as int].alloc as int].device
            &&& tiles_of(*now, b as int) == tiles_of(*was, b as int)
        },
{
    if !check_has_buffer(now, b) || !check_has_buffer(was, b) {
        return false;
    }
    // Their lengths are numbers of the machine, so no index below is cut.

    let (_, _) = (now.allocs.len(), was.allocs.len());
    let (x, y) = (&now.buffers[b], &was.buffers[b]);
    let (p, q) = (&now.allocs[x.alloc as usize], &was.allocs[y.alloc as usize]);
    if p.device != q.device || x.count != y.count {
        return false;
    }
    let (m, n) = (p.tiles.len(), q.tiles.len());
    assert(*p == now.allocs@[now.buffers@[b as int].alloc as int]);
    assert(*q == was.allocs@[was.buffers@[b as int].alloc as int]);
    let mut i: u64 = 0;
    while i < x.count
        invariant
            i <= x.count && x.count == y.count,
            x.first + x.count <= p.tiles@.len() && y.first + y.count <= q.tiles@.len(),
            m == p.tiles@.len() && n == q.tiles@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] p.tiles@[x.first + j]).den() == q.tiles@[y.first
                    + j].den(),
        decreases x.count - i,
    {
        if !linear_eq(&p.tiles[(x.first + i) as usize], &q.tiles[(y.first + i) as usize]) {
            return false;
        }
        i += 1;
    }
    proof {
        let (s, t) = (tiles_of(*now, b as int), tiles_of(*was, b as int));
        assert forall|j: int| 0 <= j < s.len() implies s[j] == t[j] by {
            assert(p.tiles@[x.first + j].den() == q.tiles@[y.first + j].den());
        }
        assert(s =~= t);
    }
    true
}

/// `frame_within`, decided one way.
pub(super) fn check_frame_within(now: &FrameData, was: &FrameData) -> (r: bool)
    ensures
        r ==> frame_within(*now, *was),
{
    if now.params.len() != was.params.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < now.params.len()
        invariant
            i <= now.params@.len() && now.params@.len() == was.params@.len(),
            forall|j: int|
                0 <= j < i ==> was.params@[j].0 <= (#[trigger] now.params@[j]).0 && now.params@[j].1
                    <= was.params@[j].1,
        decreases now.params@.len() - i,
    {
        if now.params[i].0 < was.params[i].0 || now.params[i].1 > was.params[i].1 {
            return false;
        }
        i += 1;
    }
    let mut b: usize = 0;
    while b < now.buffers.len()
        invariant
            b <= now.buffers@.len(),
            forall|j: int|
                0 <= j < b ==> {
                    &&& #[trigger] has_buffer(*now, j) && has_buffer(*was, j)
                    &&& now.allocs@[now.buffers@[j].alloc as int].device
                        == was.allocs@[was.buffers@[j].alloc as int].device
                    &&& tiles_of(*now, j) == tiles_of(*was, j)
                },
        decreases now.buffers@.len() - b,
    {
        if !check_same_buffer(now, was, b) {
            return false;
        }
        proof {
            let c = b as int;
            assert(has_buffer(*now, c) && has_buffer(*was, c));
            assert(tiles_of(*now, c) == tiles_of(*was, c));
        }
        b += 1;
    }
    true
}

// ---------------------------------------------------------------- Apart
/// `bufs_apart`, decided.
fn check_bufs_apart(f: &FrameData, x: BufferIx, y: BufferIx) -> (r: bool)
    ensures
        r ==> bufs_apart(*f, x, y),
{
    proof {
        reveal(bufs_apart);
    }
    x.0 < f.buffers.len() as u64 && y.0 < f.buffers.len() as u64 && check_tiles_apart(f, x.0, y.0)
}

/// A view that touches `b` lies there or goes by a word of it.
proof fn lemma_touches(v: View, b: BufferId)
    requires
        view_touches(v, b),
    ensures
        lies_in(v, b) || view_loads(v, b),
{
    if cells_touch(v.cells, b) {
        let k = choose|k: int|
            0 <= k < v.cells.len() && ((#[trigger] v.cells[k]).buffer == b || affine_uses_buffer(
                v.cells[k].offset,
                b,
            ));
        assert(v.cells[k].buffer == b || affine_uses_buffer(v.cells[k].offset, b));
    } else if cells_touch(v.write_units, b) {
        let k = choose|k: int|
            0 <= k < v.write_units.len() && ((#[trigger] v.write_units[k]).buffer == b
                || affine_uses_buffer(v.write_units[k].offset, b));
        assert(v.write_units[k].buffer == b || affine_uses_buffer(v.write_units[k].offset, b));
    }
}

/// Every buffer that one of `all` touches, put into `to`.
fn put_touched(all: &Vec<ViewData>, to: &mut Vec<u64>)
    ensures
        more(old(to)@, final(to)@),
        forall|i: int, b: BufferId|
            0 <= i < all@.len() && #[trigger] view_touches(views_den(all@)[i], b) ==> lists(
                final(to)@,
                b,
            ),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len() && more(old(to)@, to@),
            forall|j: int, b: BufferId|
                0 <= j < i && #[trigger] view_touches(views_den(all@)[j], b) ==> lists(to@, b),
        decreases all@.len() - i,
    {
        let ghost was = to@;
        put_places(&all[i], to);
        let ghost places = to@;
        put_view_words(&all[i], to);
        proof {
            let v = all@[i as int].den();
            assert(views_den(all@)[i as int] == v);
            assert forall|b: BufferId| #[trigger] lists(was, b) implies lists(to@, b) by {
                assert(lists(places, b));
            }
            assert forall|b: BufferId| #[trigger]
                view_touches(views_den(all@)[i as int], b) implies lists(to@, b) by {
                lemma_touches(v, b);
                assert(lies_in(v, b) ==> lists(places, b));
            }
            assert forall|b: BufferId| #[trigger] lists(old(to)@, b) implies lists(to@, b) by {
                assert(lists(was, b));
            }
        }
        i += 1;
    }
}

/// `buffers_apart`, decided one way, of a contract of one event.
pub(super) fn check_buffers_apart(f: &FrameData, k: &ContractData) -> (r: bool)
    ensures
        r ==> buffers_apart(*f, *k),
{
    if k.events.len() != 1 {
        return false;
    }
    let e = &k.events[0];
    let mut all: Vec<u64> = Vec::new();
    put_touched(&e.reads, &mut all);
    put_touched(&e.writes, &mut all);
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|x: int, y: int|
                #![trigger all@[x], all@[y]]
                0 <= x < i && 0 <= y < all@.len() && all@[x] != all@[y] ==> bufs_apart(
                    *f,
                    BufferIx(all@[x]),
                    BufferIx(all@[y]),
                ),
        decreases all@.len() - i,
    {
        let mut n: usize = 0;
        while n < all.len()
            invariant
                i < all@.len() && n <= all@.len(),
                forall|y: int|
                    0 <= y < n && all@[i as int] != #[trigger] all@[y] ==> bufs_apart(
                        *f,
                        BufferIx(all@[i as int]),
                        BufferIx(all@[y]),
                    ),
            decreases all@.len() - n,
        {
            if all[i] != all[n] && !check_bufs_apart(f, BufferIx(all[i]), BufferIx(all[n])) {
                return false;
            }
            n += 1;
        }
        i += 1;
    }
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        assert(k.den().events[0] == e.den());
        assert forall|j: int, a: BufferIx, b: BufferIx|
            #![trigger event_touches(k.den().events[j], BufferId(a.0 as nat)), event_touches(k.den().events[j], BufferId(b.0 as nat))]
            0 <= j < k.events@.len() && a != b && event_touches(
                k.den().events[j],
                BufferId(a.0 as nat),
            ) && event_touches(k.den().events[j], BufferId(b.0 as nat)) implies bufs_apart(
            *f,
            a,
            b,
        ) by {
            assert(lists(all@, BufferId(a.0 as nat)) && lists(all@, BufferId(b.0 as nat)));
            let x = lemma_listed(all@, BufferId(a.0 as nat));
            let y = lemma_listed(all@, BufferId(b.0 as nat));
            assert(BufferIx(all@[x]) == a && BufferIx(all@[y]) == b);
        }
    }
    true
}

// ---------------------------------------------------------------- What the target is asked
/// The numbers of the buffers of all parts, in the order in which the parts name them.
pub(super) struct Wiring {
    pub(super) names: Vec<u64>,
}

impl Wiring {
    /// No two are alike.
    pub(super) open spec fn right(self) -> bool {
        self.names@.no_duplicates()
    }

    /// The number of the plan's buffer `b` among them, a new one if it has none yet.
    fn number(&mut self, b: u64) -> (r: u64)
        requires
            old(self).right(),
        ensures
            final(self).right() && old(self).names@.is_prefix_of(final(self).names@),
            r < final(self).names@.len() && final(self).names@[r as int] == b,
    {
        let mut i: usize = 0;
        while i < self.names.len()
            invariant
                i <= self.names@.len() && *self == *old(self) && self.right(),
                forall|j: int| 0 <= j < i ==> self.names@[j] != b,
            decreases self.names@.len() - i,
        {
            if self.names[i] == b {
                return i as u64;
            }
            i += 1;
        }
        self.names.push(b);
        i as u64
    }
}

/// What the target is asked of a part with origin `o`; `None` if one of its places hangs on a
/// parameter.
pub(super) fn ask_of(o: &OriginData, all: &mut Wiring) -> (r: Option<PartAsked>)
    requires
        old(all).right(),
    ensures
        final(all).right() && old(all).names@.is_prefix_of(final(all).names@),
        r matches Some(q) ==> asks_for(q, *o, final(all).names@),
{
    let mut params: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < o.params.len()
        invariant
            i <= o.params@.len() && params@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] params@[j] == o.params@[j].0,
        decreases o.params@.len() - i,
    {
        params.push(o.params[i].0);
        i += 1;
    }
    assert(params@ =~= o.params@.map_values(|x: ParamIx| x.0));
    let mut args: Vec<i64> = Vec::new();
    i = 0;
    while i < o.args.len()
        invariant
            i <= o.args@.len() && args@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] args@[j] == o.args@[j],
        decreases o.args@.len() - i,
    {
        args.push(o.args[i]);
        i += 1;
    }
    assert(args@ =~= o.args@);
    let mut wires: Vec<(u64, i64)> = Vec::new();
    i = 0;
    while i < o.places.len()
        invariant
            all.right() && old(all).names@.is_prefix_of(all.names@),
            i <= o.places@.len() && wires@.len() == i,
            forall|j: int|
                0 <= j < i ==> {
                    let (wire, place) = (#[trigger] wires@[j], o.places@[j]);
                    &&& wire.0 < all.names@.len() && all.names@[wire.0 as int] == place.buffer.0
                    &&& wire.1 == place.at.constant && place.at.terms@.len() == 0
                },
        decreases o.places@.len() - i,
    {
        let place = &o.places[i];
        if !place.at.terms.is_empty() {
            return None;
        }
        let w = all.number(place.buffer.0);
        wires.push((w, place.at.constant));
        i += 1;
    }
    let name = o.name.clone();
    Some(PartAsked { name, row: o.variant, args, wires, params })
}

/// Of each buffer that is named, whether a plan of `buffers` buffers has it not.
pub(super) fn inside_of(all: &Wiring, buffers: u64) -> (r: Vec<bool>)
    ensures
        r@.len() == all.names@.len() && forall|w: int|
            0 <= w < all.names@.len() ==> r@[w] == (#[trigger] all.names@[w] >= buffers),
{
    let mut r: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < all.names.len()
        invariant
            i <= all.names@.len() && r@.len() == i,
            forall|w: int| 0 <= w < i ==> r@[w] == (#[trigger] all.names@[w] >= buffers),
        decreases all.names@.len() - i,
    {
        r.push(all.names[i] >= buffers);
        i += 1;
    }
    r
}

} // verus!

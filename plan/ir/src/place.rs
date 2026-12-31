//! Tiles are storage: buffers on disjoint tile runs of a plan's frame occupy disjoint bytes, for
//! every argument the frame admits. This is what lets the conflict check compare tile numbers and
//! never addresses.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use crate::data::*;
use crate::ids::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Buffer `b` names an allocation and a tile run inside it.
// verus-lint: allow(no-new-open-spec): three field tests that index the frame's lists; every listing lemma unfolds them
pub open spec fn buffer_wf(f: FrameData, b: int) -> bool {
    &&& 0 <= b < f.buffers@.len()
    &&& f.buffers@[b].alloc < f.allocs@.len()
    &&& f.buffers@[b].first + f.buffers@[b].count
        <= f.allocs@[f.buffers@[b].alloc as int].tiles@.len()
}

/// Buffer `b`'s run is inside its allocation, computed.
pub fn buffer_ok(f: &FrameData, b: usize) -> (ok: bool)
    ensures
        ok == buffer_wf(*f, b as int),
{
    if b >= f.buffers.len() {
        return false;
    }
    let x = &f.buffers[b];
    if x.alloc >= f.allocs.len() as u64 {
        return false;
    }
    let n = f.allocs[x.alloc as usize].tiles.len() as u64;
    x.first <= n && x.count <= n - x.first
}

/// Buffers `b1` and `b2` share no tile: other allocations, or tile runs that do not overlap.
// verus-lint: allow(no-new-open-spec): three comparisons of tile numbers; the disjointness proof unfolds them
pub open spec fn tiles_apart(f: ArgFrame, b1: BufferId, b2: BufferId) -> bool {
    let (x, y) = (f.buffers[b1], f.buffers[b2]);
    x.alloc != y.alloc || x.first + x.count <= y.first || y.first + y.count <= x.first
}

/// Tile offsets grow with the tile number.
pub proof fn lemma_tile_offset_mono(args: Args, tiles: Seq<Linear>, j: nat, k: nat)
    requires
        j <= k,
        tile_offset(args, tiles, k) is Some,
    ensures
        tile_offset(args, tiles, j) is Some,
        tile_offset(args, tiles, j)->Some_0 <= tile_offset(args, tiles, k)->Some_0,
    decreases k,
{
    reveal(tile_offset);
    if j < k {
        lemma_tile_offset_mono(args, tiles, j, (k - 1) as nat);
    }
}

/// **Buffers on disjoint tile runs occupy disjoint bytes**, whatever arguments the frame admits.
pub proof fn lemma_tiles_disjoint(d: Deployment, q: nat, args: Args, b1: BufferId, b2: BufferId)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame.buffers.contains_key(b1),
        d.plans[q as int].frame.buffers.contains_key(b2),
        tiles_apart(d.plans[q as int].frame, b1, b2),
    ensures
        buffer_bytes(args, d.plans[q as int].frame, b1).disjoint(
            buffer_bytes(args, d.plans[q as int].frame, b2),
        ),
{
    reveal(args_ok);
    let f = d.plans[q as int].frame;
    let (x, y) = (f.buffers[b1], f.buffers[b2]);
    if x.alloc == y.alloc {
        let tiles = f.allocs[x.alloc].tiles;
        let (s1, s2) = (buffer_span(args, f, x)->Some_0, buffer_span(args, f, y)->Some_0);
        lemma_tile_offset_mono(args, tiles, x.first, x.first + x.count);
        lemma_tile_offset_mono(args, tiles, y.first, y.first + y.count);
        if x.first + x.count <= y.first {
            lemma_tile_offset_mono(args, tiles, x.first + x.count, y.first);
        } else {
            lemma_tile_offset_mono(args, tiles, y.first + y.count, x.first);
        }
        assert(args.base[b1].offset - s1.0 == args.base[b2].offset - s2.0);
        assert(s1.1 <= s2.0 || s2.1 <= s1.0);
    }
}

} // verus!

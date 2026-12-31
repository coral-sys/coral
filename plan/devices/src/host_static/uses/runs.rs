//! **A plan can run at all** (`can_run`): some arguments fit its frame. Verified startup asks it of
//! a plan whose readbacks fill a slot that another plan sends, since of a plan that no arguments
//! fit nothing is known of its buffers' sizes.
//!
//! The check: no parameter's range is empty, every buffer lies inside its allocation, and every
//! tile has a size, 0 or more, at all values of the parameters. The proof takes each parameter at
//! its lowest, and lays the allocations one after the other, as far apart as the largest is long.
use super::*;
use coral_plan_ir::place::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::frame_sizes::lemma_offset_ints;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_distributive_add_other_way};

verus! {

/// What the check shows of the frame.
#[verifier::opaque]
spec fn sized(f: FrameData) -> bool {
    &&& forall|p: int| 0 <= p < f.params@.len() ==> (#[trigger] f.params@[p]).0 <= f.params@[p].1
    &&& forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buffer_wf(f, b)
    &&& forall|a: int| 0 <= a < f.allocs@.len() ==> tiles_sized(f, #[trigger] f.allocs@[a])
}

/// Every tile of the allocation has a size of 0 or more, whatever the parameters.
#[verifier::opaque]
spec fn tiles_sized(f: FrameData, a: AllocData) -> bool {
    forall|k: int|
        0 <= k < a.tiles@.len() ==> always_in(f, (#[trigger] a.tiles@[k]).den(), 0, i64::MAX as int)
}

/// Each parameter at its lowest, and the bases `base`.
spec fn lowest(f: FrameData, base: IMap<BufferId, Addr>) -> Args {
    Args {
        ints: IMap::new(
            |p: ParamId| p.0 < f.params@.len(),
            |p: ParamId| f.params@[p.0 as int].0 as int,
        ),
        base,
    }
}

/// Where tile `k` of allocation `a` starts, with the parameters at their lowest. The bases do not
/// matter (`lemma_offset_ints`).
spec fn start_of(f: FrameData, a: int, k: nat) -> int {
    tile_offset(lowest(f, IMap::empty()), linears_den(f.allocs@[a].tiles@), k)->Some_0
}

/// The bases when allocation `a` starts at `a * far`.
spec fn laid(f: FrameData, far: int) -> IMap<BufferId, Addr> {
    IMap::new(
        |b: BufferId| b.0 < f.buffers@.len(),
        |b: BufferId|
            {
                let x = f.buffers@[b.0 as int];
                Addr {
                    device: DeviceId(f.allocs@[x.alloc as int].device as nat),
                    offset: x.alloc as int * far + start_of(f, x.alloc as int, x.first as nat),
                }
            },
    )
}

/// The tiles start one after the other.
proof fn lemma_starts(f: FrameData, a: int, j: nat, k: nat)
    requires
        sized(f),
        0 <= a < f.allocs@.len(),
        j <= k <= f.allocs@[a].tiles@.len(),
    ensures
        tile_offset(lowest(f, IMap::empty()), linears_den(f.allocs@[a].tiles@), k) is Some,
        0 <= start_of(f, a, j) <= start_of(f, a, k),
    decreases k,
{
    if k > 0 {
        lemma_starts(
            f,
            a,
            if j < k {
                j
            } else {
                (k - 1) as nat
            },
            (k - 1) as nat,
        );
        let y = lowest(f, IMap::empty());
        let t = f.allocs@[a].tiles@[k - 1];
        assert(linears_den(f.allocs@[a].tiles@)[k - 1] == t.den());
        assert(always_in(f, t.den(), 0, i64::MAX as int)) by {
            reveal(sized);
            assert(tiles_sized(f, f.allocs@[a]));
            reveal(tiles_sized);
        }
        assert(params_in(y, f.params@)) by {
            reveal(sized);
            reveal(params_in);
        }
        reveal(always_in);
        assert(eval_linear(y, Seq::empty(), t.den()) is Some);
    }
}

/// A length that none of the first `n` allocations passes.
proof fn lemma_longest(f: FrameData, n: nat) -> (far: int)
    requires
        sized(f),
        n <= f.allocs@.len(),
    ensures
        0 <= far,
        forall|a: int| 0 <= a < n ==> start_of(f, a, #[trigger] f.allocs@[a].tiles@.len()) <= far,
    decreases n,
{
    if n == 0 {
        0
    } else {
        let far = lemma_longest(f, (n - 1) as nat);
        let last = start_of(f, n - 1, f.allocs@[n - 1].tiles@.len());
        if last > far {
            last
        } else {
            far
        }
    }
}

/// Buffer `b` of the frame, laid out: its span, its bytes and its allocation's row.
proof fn lemma_laid(d: DeploymentData, q: int, far: int, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        sized(d.plans@[q].frame),
        forall|a: int|
            0 <= a < d.plans@[q].frame.allocs@.len() ==> start_of(
                d.plans@[q].frame,
                a,
                #[trigger] d.plans@[q].frame.allocs@[a].tiles@.len(),
            ) <= far,
        b.0 < d.plans@[q].frame.buffers@.len(),
    ensures
        ({
            let (f, g) = (d.plans@[q].frame, d.den().plans[q].frame);
            let (x, args) = (f.buffers@[b.0 as int], lowest(f, laid(f, far)));
            let (s0, s1) = (
                start_of(f, x.alloc as int, x.first as nat),
                start_of(f, x.alloc as int, (x.first + x.count) as nat),
            );
            &&& g.buffers[b] == x.den() && g.allocs.contains_key(x.den().alloc) && x.alloc
                < f.allocs@.len()
            &&& x.first + x.count <= g.allocs[x.den().alloc].tiles.len()
                && g.allocs[x.den().alloc].device == DeviceId(
                f.allocs@[x.alloc as int].device as nat,
            )
            &&& buffer_span(args, g, g.buffers[b]) == Some((s0, s1)) && 0 <= s0 <= s1 <= far
        }),
{
    let (f, g) = (d.plans@[q].frame, d.den().plans[q].frame);
    let x = f.buffers@[b.0 as int];
    let a = x.alloc as int;
    lemma_plan_den(d.plans@[q]);
    assert(buffer_wf(f, b.0 as int)) by {
        reveal(sized);
    }
    assert(g.buffers[b] == x.den() && g.allocs.contains_key(AllocId(x.alloc as nat))
        && g.allocs[AllocId(x.alloc as nat)] == f.allocs@[a].den()) by {
        reveal(FrameData::den);
    }
    let end = (x.first + x.count) as nat;
    let ts = linears_den(f.allocs@[a].tiles@);
    lemma_starts(f, a, x.first as nat, x.first as nat);
    lemma_starts(f, a, x.first as nat, end);
    lemma_starts(f, a, end, f.allocs@[a].tiles@.len());
    lemma_offset_ints(lowest(f, laid(f, far)), lowest(f, IMap::empty()), ts, x.first as nat);
    lemma_offset_ints(lowest(f, laid(f, far)), lowest(f, IMap::empty()), ts, end);
}

/// What `args_ok` asks of one buffer.
proof fn lemma_buffer_fits(d: DeploymentData, q: int, far: int, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        sized(d.plans@[q].frame),
        forall|a: int|
            0 <= a < d.plans@[q].frame.allocs@.len() ==> start_of(
                d.plans@[q].frame,
                a,
                #[trigger] d.plans@[q].frame.allocs@[a].tiles@.len(),
            ) <= far,
        d.den().plans[q].frame.buffers.contains_key(b),
    ensures
        ({
            let g = d.den().plans[q].frame;
            let args = lowest(d.plans@[q].frame, laid(d.plans@[q].frame, far));
            &&& g.allocs.contains_key(g.buffers[b].alloc)
            &&& g.buffers[b].first + g.buffers[b].count <= g.allocs[g.buffers[b].alloc].tiles.len()
            &&& args.base.contains_key(b) && args.base[b].device
                == g.allocs[g.buffers[b].alloc].device
            &&& buffer_span(args, g, g.buffers[b]) matches Some(s) && 0 <= s.0 <= s.1 <= far
                && args.base[b].offset == g.buffers[b].alloc.0 * far + s.0
        }),
{
    lemma_plan_den(d.plans@[q]);
    assert(b.0 < d.plans@[q].frame.buffers@.len()) by {
        reveal(FrameData::den);
    }
    lemma_laid(d, q, far, b);
}

/// Two buffers of two allocations share no byte, from where they lie.
proof fn lemma_pair_apart(args: Args, g: ArgFrame, far: int, b1: BufferId, b2: BufferId)
    requires
        g.buffers[b1].alloc.0 < g.buffers[b2].alloc.0,
        buffer_span(args, g, g.buffers[b1]) matches Some(s) && 0 <= s.0 <= s.1 <= far
            && args.base[b1].offset == g.buffers[b1].alloc.0 * far + s.0,
        buffer_span(args, g, g.buffers[b2]) matches Some(s) && 0 <= s.0 <= s.1 <= far
            && args.base[b2].offset == g.buffers[b2].alloc.0 * far + s.0,
    ensures
        buffer_bytes(args, g, b1).disjoint(buffer_bytes(args, g, b2)),
{
    let (a1, a2) = (g.buffers[b1].alloc.0 as int, g.buffers[b2].alloc.0 as int);
    lemma_mul_inequality(a1 + 1, a2, far);
    lemma_mul_is_distributive_add_other_way(far, a1, 1);
}

/// So do any two of different allocations.
proof fn lemma_pairs_apart(args: Args, g: ArgFrame, far: int)
    requires
        forall|b: BufferId| #[trigger]
            g.buffers.contains_key(b) ==> (buffer_span(args, g, g.buffers[b]) matches Some(s) && 0
                <= s.0 <= s.1 <= far && args.base[b].offset == g.buffers[b].alloc.0 * far + s.0),
    ensures
        forall|b1: BufferId, b2: BufferId| #[trigger]
            g.buffers.contains_key(b1) && #[trigger] g.buffers.contains_key(b2)
                && g.buffers[b1].alloc != g.buffers[b2].alloc ==> buffer_bytes(
                args,
                g,
                b1,
            ).disjoint(buffer_bytes(args, g, b2)),
{
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        g.buffers.contains_key(b1) && #[trigger] g.buffers.contains_key(b2) && g.buffers[b1].alloc
            != g.buffers[b2].alloc implies buffer_bytes(args, g, b1).disjoint(
        buffer_bytes(args, g, b2),
    ) by {
        if g.buffers[b1].alloc.0 < g.buffers[b2].alloc.0 {
            lemma_pair_apart(args, g, far, b1, b2);
        } else {
            lemma_pair_apart(args, g, far, b2, b1);
        }
    }
}

/// Each parameter at its lowest is in its range.
proof fn lemma_params_fit(d: DeploymentData, q: int, base: IMap<BufferId, Addr>)
    requires
        0 <= q < d.plans@.len(),
        sized(d.plans@[q].frame),
    ensures
        ({
            let g = d.den().plans[q].frame;
            let args = lowest(d.plans@[q].frame, base);
            forall|p: ParamId| #[trigger]
                g.params.contains_key(p) ==> args.ints.contains_key(p) && g.params[p].lo
                    <= args.ints[p] <= g.params[p].hi
        }),
{
    lemma_plan_den(d.plans@[q]);
    reveal(FrameData::den);
    reveal(sized);
    let f = d.plans@[q].frame;
    assert forall|p: ParamId| #[trigger]
        f.den().params.contains_key(p) implies f.params@[p.0 as int].0
        <= f.params@[p.0 as int].1 by {}
}

proof fn lemma_can_run(d: DeploymentData, q: int)
    requires
        0 <= q < d.plans@.len(),
        sized(d.plans@[q].frame),
    ensures
        can_run(d.den(), q as nat),
{
    let (f, g) = (d.plans@[q].frame, d.den().plans[q].frame);
    let far = lemma_longest(f, f.allocs@.len());
    let args = lowest(f, laid(f, far));
    lemma_params_fit(d, q, laid(f, far));
    lemma_fits_all(d, q, far, args);
    reveal(can_run);
}

/// The arguments fit, once each buffer does.
proof fn lemma_fits_all(d: DeploymentData, q: int, far: int, args: Args)
    requires
        0 <= q < d.plans@.len(),
        sized(d.plans@[q].frame),
        forall|a: int|
            0 <= a < d.plans@[q].frame.allocs@.len() ==> start_of(
                d.plans@[q].frame,
                a,
                #[trigger] d.plans@[q].frame.allocs@[a].tiles@.len(),
            ) <= far,
        args == lowest(d.plans@[q].frame, laid(d.plans@[q].frame, far)),
        forall|p: ParamId| #[trigger]
            d.den().plans[q].frame.params.contains_key(p) ==> args.ints.contains_key(p)
                && d.den().plans[q].frame.params[p].lo <= args.ints[p]
                <= d.den().plans[q].frame.params[p].hi,
    ensures
        args_ok(d.den(), q as nat, args),
{
    let g = d.den().plans[q].frame;
    assert forall|b: BufferId| #[trigger] g.buffers.contains_key(b) implies {
        &&& g.allocs.contains_key(g.buffers[b].alloc)
        &&& g.buffers[b].first + g.buffers[b].count <= g.allocs[g.buffers[b].alloc].tiles.len()
        &&& args.base.contains_key(b) && args.base[b].device == g.allocs[g.buffers[b].alloc].device
        &&& buffer_span(args, g, g.buffers[b]) matches Some(s) && 0 <= s.0 <= s.1 <= far
            && args.base[b].offset == g.buffers[b].alloc.0 * far + s.0
    } by {
        lemma_buffer_fits(d, q, far, b);
    }
    lemma_pairs_apart(args, g, far);
}

/// Plan `q` can run: some arguments fit it.
pub(super) fn check_can_run(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> can_run(d.den(), q as nat),
{
    let f = &d.plans[q].frame;
    let mut p: usize = 0;
    while p < f.params.len()
        invariant
            p <= f.params@.len(),
            forall|i: int| 0 <= i < p ==> (#[trigger] f.params@[i]).0 <= f.params@[i].1,
        decreases f.params@.len() - p,
    {
        *steps = steps.saturating_add(1);
        if f.params[p].0 > f.params[p].1 {
            return false;
        }
        p += 1;
    }
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            b <= f.buffers@.len(),
            forall|i: int| 0 <= i < b ==> #[trigger] buffer_wf(*f, i),
        decreases f.buffers@.len() - b,
    {
        *steps = steps.saturating_add(1);
        if !buffer_ok(f, b) {
            return false;
        }
        b += 1;
    }
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            a <= f.allocs@.len(),
            forall|i: int| 0 <= i < a ==> tiles_sized(*f, #[trigger] f.allocs@[i]),
        decreases f.allocs@.len() - a,
    {
        if !check_tiles_sized(f, &f.allocs[a], steps) {
            return false;
        }
        a += 1;
    }
    proof {
        reveal(sized);
        lemma_can_run(*d, q as int);
    }
    true
}

fn check_tiles_sized(f: &FrameData, a: &AllocData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> tiles_sized(*f, *a),
{
    let mut k: usize = 0;
    while k < a.tiles.len()
        invariant
            k <= a.tiles@.len(),
            forall|i: int|
                0 <= i < k ==> always_in(*f, (#[trigger] a.tiles@[i]).den(), 0, i64::MAX as int),
        decreases a.tiles@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_always_in_range(f, &a.tiles[k], 0, i64::MAX) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(tiles_sized);
    }
    true
}

} // verus!

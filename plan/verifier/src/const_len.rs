//! **A buffer of constant length** (`const_len`): its tiles in the frame are constants without a
//! variable, and their sum is its length. Such a buffer has that many bytes under every argument
//! that the plan admits (`lemma_const_bytes`), and `find_const_len` decides it. A staged copy's
//! inbox, slot and device buffer are of this kind (`staged_copy`).
use coral_plan_ir::data::FrameData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::data::{linears_den, DeploymentData, LinearData, PlanData},
    coral_spec::execution::memory::{
        byte_range, eval_linear, sum_strides, sum_terms, Args, BufferId,
    },
    coral_spec::execution::plan_verifier::{
        args_ok, buffer_bytes, buffer_span, tile_offset, AllocId,
    },
};

verus! {

/// The total of tiles `lo .. hi` of `ts`, if each is a constant without a variable, at least 0.
pub closed spec fn tiles_total(ts: Seq<LinearData>, lo: int, hi: int) -> Option<int>
    decreases hi - lo,
{
    if lo >= hi {
        Some(0)
    } else if 0 <= lo < ts.len() && ts[lo].terms@.len() == 0 && ts[lo].stride_terms@.len() == 0
        && ts[lo].constant >= 0 {
        match tiles_total(ts, lo + 1, hi) {
            Some(n) => Some(ts[lo].constant + n),
            None => None,
        }
    } else {
        None
    }
}

/// **Buffer `b` of frame `f` is `n` bytes long, a constant**: its tiles are constants and `n` is
/// their sum.
#[verifier::opaque]
pub open spec fn const_len(f: FrameData, b: int, n: int) -> bool {
    let x = f.buffers@[b];
    &&& 0 <= b < f.buffers@.len()
    &&& x.alloc < f.allocs@.len()
    &&& x.first + x.count <= f.allocs@[x.alloc as int].tiles@.len()
    &&& tiles_total(f.allocs@[x.alloc as int].tiles@, x.first as int, x.first + x.count) == Some(n)
}

/// A buffer that is an allocation of one constant tile is as long as that tile.
pub proof fn lemma_one_tile(f: FrameData, b: int)
    requires
        0 <= b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len() && f.buffers@[b].first
            == 0 && f.buffers@[b].count == 1,
        ({
            let ts = f.allocs@[f.buffers@[b].alloc as int].tiles@;
            ts.len() == 1 && ts[0].terms@.len() == 0 && ts[0].stride_terms@.len() == 0 && 0
                <= ts[0].constant
        }),
    ensures
        const_len(f, b, f.allocs@[f.buffers@[b].alloc as int].tiles@[0].constant as int),
{
    reveal(const_len);
    reveal_with_fuel(tiles_total, 2);
}

/// Tiles `x.0 .. x.0 + x.1` are constants with total `n`: they end `n` bytes after their start,
/// under any arguments.
proof fn lemma_tiles_total(args: Args, ts: Seq<LinearData>, x: (nat, nat), n: int)
    requires
        x.0 + x.1 <= ts.len(),
        tiles_total(ts, x.0 as int, (x.0 + x.1) as int) == Some(n),
        tile_offset(args, linears_den(ts), x.0) is Some,
    ensures
        n >= 0,
        tile_offset(args, linears_den(ts), x.0 + x.1) == Some(
            tile_offset(args, linears_den(ts), x.0)->Some_0 + n,
        ),
    decreases x.1,
{
    if x.1 > 0 {
        let t = ts[x.0 as int];
        let l = linears_den(ts)[x.0 as int];
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
        assert(l == t.den() && l.terms.len() == 0 && l.stride_terms.len() == 0);
        assert(eval_linear(args, Seq::empty(), l) == Some(t.constant as int));
        assert(tile_offset(args, linears_den(ts), x.0 + 1) == Some(
            tile_offset(args, linears_den(ts), x.0)->Some_0 + t.constant,
        ));
        let rest = (x.0 + 1, (x.1 - 1) as nat);
        assert(tiles_total(ts, rest.0 as int, (rest.0 + rest.1) as int) == Some(n - t.constant));
        lemma_tiles_total(args, ts, rest, n - t.constant);
    }
}

/// **A buffer of constant length has that many bytes**, under any arguments that the plan's frame
/// admits.
pub proof fn lemma_const_bytes(d: DeploymentData, q: nat, args: Args, b: u64, n: int)
    requires
        q < d.plans@.len(),
        args_ok(d.den(), q, args),
        const_len(d.plans@[q as int].frame, b as int, n),
    ensures
        n >= 0,
        args.base.contains_key(BufferId(b as nat)),
        buffer_bytes(args, d.den().plans[q as int].frame, BufferId(b as nat)) == byte_range(
            args.base[BufferId(b as nat)],
            n as nat,
        ),
{
    reveal(const_len);
    reveal(FrameData::den);
    reveal(PlanData::den);
    let f = d.plans@[q as int].frame;
    let x = f.buffers@[b as int];
    let ts = f.allocs@[x.alloc as int].tiles@;
    assert(d.den().plans[q as int].frame == f.den());
    assert(f.den().buffers.contains_key(BufferId(b as nat)) && f.den().buffers[BufferId(b as nat)]
        == x.den());
    assert(f.den().allocs[AllocId(x.alloc as nat)].tiles == linears_den(ts));
    assert(buffer_span(args, f.den(), x.den()) is Some);
    lemma_tiles_total(args, ts, (x.first as nat, x.count as nat), n);
}

/// The constant length of buffer `b`, if its tiles are constants. The path's startup asks for it
/// for every slot.
pub fn find_const_len(f: &FrameData, b: usize) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> const_len(*f, b as int, n as int),
{
    if b >= f.buffers.len() {
        return None;
    }
    let x = &f.buffers[b];
    if x.alloc >= f.allocs.len() as u64 {
        return None;
    }
    let ts = &f.allocs[x.alloc as usize].tiles;
    if x.first > ts.len() as u64 || x.count > ts.len() as u64 - x.first {
        return None;
    }
    let (lo, hi) = (x.first as usize, (x.first + x.count) as usize);
    let mut n: usize = 0;
    let mut k: usize = hi;
    while k > lo
        invariant
            lo <= k <= hi <= ts@.len(),
            tiles_total(ts@, k as int, hi as int) == Some(n as int),
        decreases k - lo,
    {
        let t = &ts[k - 1];
        if !t.terms.is_empty() || !t.stride_terms.is_empty() || t.constant < 0 || t.constant as u64
            > (usize::MAX - n) as u64 {
            return None;
        }
        n += t.constant as usize;
        k -= 1;
    }
    proof {
        reveal(const_len);
    }
    Some(n)
}

} // verus!

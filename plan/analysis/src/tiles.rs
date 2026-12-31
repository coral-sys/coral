//! Tile numbers: the tiles of a plan's frame are numbered through all allocations
//! (`first_tile_index` + tile), and a list of tile numbers names a buffer when it holds every tile
//! of the buffer's run (`run_listed`, filled by `list_run`). The ordering check (`order`) compares
//! these numbers; `place` turns disjoint runs into disjoint bytes. Two buffers of one allocation
//! start a fixed number of bytes apart where the tiles in front of both have constant sizes
//! (`shift_ok`, computed by `find_buffer_shift`).
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::order::*;
use coral_plan_ir::place::*;
use coral_graph_ir::steps::add_steps;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The number of tiles in allocations `0..a`: the number of allocation `a`'s first tile.
// verus-lint: allow(no-new-open-spec): the tile numbering through the frame; every listing lemma unfolds it
pub open spec fn first_tile_index(allocs: Seq<AllocData>, a: nat) -> nat
    decreases a,
{
    if a == 0 {
        0
    } else {
        first_tile_index(allocs, (a - 1) as nat) + allocs[a - 1].tiles@.len()
    }
}

/// The number of tile `k` of the allocation buffer `b` lives in.
// verus-lint: allow(no-new-open-spec): the tile numbering through the frame; every listing lemma unfolds it
pub open spec fn tile_no(f: FrameData, b: int, k: int) -> int {
    first_tile_index(f.allocs@, f.buffers@[b].alloc as nat) + k
}

/// `ts` lists every tile of buffer `b`.
#[verifier::opaque]
pub open spec fn run_listed(f: FrameData, ts: Seq<usize>, b: int) -> bool {
    forall|k: int|
        f.buffers@[b].first <= k < f.buffers@[b].first + f.buffers@[b].count ==> has(
            ts,
            #[trigger] tile_no(f, b, k),
        )
}

/// An empty run occupies no byte.
pub proof fn lemma_empty_run(args: Args, f: ArgFrame, b: BufferId)
    requires
        f.buffers[b].count == 0,
    ensures
        buffer_bytes(args, f, b) =~= ISet::<Addr>::empty(),
{
}

/// The first tile number of every allocation, and the number of tiles; `None` if it does not fit a
/// machine word.
pub fn tile_bases(f: &FrameData) -> (r: Option<(Vec<usize>, usize)>)
    ensures
        r matches Some(x) ==> x.0@.len() == f.allocs@.len() && x.1 == first_tile_index(
            f.allocs@,
            f.allocs@.len(),
        ) && forall|a: int|
            0 <= a < f.allocs@.len() ==> #[trigger] x.0@[a] == first_tile_index(
                f.allocs@,
                a as nat,
            ),
{
    let mut bs: Vec<usize> = Vec::new();
    let mut n: usize = 0;
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            a <= f.allocs@.len(),
            bs@.len() == a,
            n == first_tile_index(f.allocs@, a as nat),
            forall|k: int|
                0 <= k < a ==> #[trigger] bs@[k] == first_tile_index(f.allocs@, k as nat),
        decreases f.allocs@.len() - a,
    {
        bs.push(n);
        let c = f.allocs[a].tiles.len();
        if c > usize::MAX - n {
            return None;
        }
        n += c;
        a += 1;
    }
    Some((bs, n))
}

pub(crate) proof fn lemma_tile_base_mono(allocs: Seq<AllocData>, a: nat, b: nat)
    requires
        a <= b,
    ensures
        first_tile_index(allocs, a) <= first_tile_index(allocs, b),
    decreases b,
{
    if a < b {
        lemma_tile_base_mono(allocs, a, (b - 1) as nat);
    }
}

/// Whether the `count` numbers from `start` on stand in the list, one behind the other.
fn run_there(ts: &Vec<usize>, start: usize, count: usize, Ghost(nt): Ghost<int>) -> (r: bool)
    requires
        nt <= usize::MAX && forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
    ensures
        r ==> forall|j: int| 0 <= j < count ==> has(ts@, #[trigger] (start + j)),
{
    let n = ts.len();
    let mut i: usize = 0;
    while i < n && count <= n - i
        invariant
            n == ts@.len() && i <= n,
            nt <= usize::MAX && forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
        decreases n - i,
    {
        if ts[i] == start {
            let mut k: usize = 1;
            while k < count && ts[i + k] == ts[i + k - 1] + 1
                invariant
                    1 <= k && n == ts@.len() && i < n && count <= n - i && ts@[i as int] == start,
                    nt <= usize::MAX && forall|i: int|
                        0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
                    k <= count || count == 0,
                    forall|j: int| 0 <= j < k ==> #[trigger] ts@[i + j] == start + j,
                decreases n - k,
            {
                assert(ts@[i + (k - 1)] == start + (k - 1));
                k += 1;
            }
            if k >= count {
                proof {
                    reveal(has);
                    assert forall|j: int| 0 <= j < count implies has(
                        ts@,
                        #[trigger] (start + j),
                    ) by {
                        assert(ts@[i + j] == start + j);
                    }
                }
                return true;
            }
        }
        i += 1;
    }
    false
}

/// **Add buffer `b`'s tiles to a unit's list**, unless they stand there: the facts of a unit read
/// the same few tables many times. The list then names the whole run, keeps what it had, and every
/// number is below the tile count.
pub fn list_run(
    f: &FrameData,
    bs: &Vec<usize>,
    nt: usize,
    b: usize,
    ts: &mut Vec<usize>,
    steps: &mut u64,
)
    requires
        buffer_wf(*f, b as int),
        bs@.len() == f.allocs@.len(),
        nt == first_tile_index(f.allocs@, f.allocs@.len()),
        forall|a: int|
            0 <= a < bs@.len() ==> #[trigger] bs@[a] == first_tile_index(f.allocs@, a as nat),
        forall|i: int| 0 <= i < old(ts)@.len() ==> #[trigger] old(ts)@[i] < nt,
    ensures
        run_listed(*f, final(ts)@, b as int),
        forall|i: int| 0 <= i < final(ts)@.len() ==> #[trigger] final(ts)@[i] < nt,
        old(ts)@.is_prefix_of(final(ts)@),
{
    proof {
        reveal(has);
        reveal(run_listed);
    }
    let x = &f.buffers[b];
    let base = bs[x.alloc as usize];
    let ghost al = x.alloc as nat;
    let na = f.allocs.len();
    proof {
        assert(al < na);
        assert(bs@[al as int] == first_tile_index(f.allocs@, al));
        lemma_tile_base_mono(f.allocs@, al + 1, f.allocs@.len());
        assert(first_tile_index(f.allocs@, al + 1) == first_tile_index(f.allocs@, al)
            + f.allocs@[al as int].tiles@.len());
    }
    *steps = add_steps(*steps, ts.len() as u64);
    if run_there(ts, base + x.first as usize, x.count as usize, Ghost(nt as int)) {
        proof {
            assert forall|j: int| x.first <= j < x.first + x.count implies has(
                ts@,
                #[trigger] tile_no(*f, b as int, j),
            ) by {
                let start = base + x.first;
                assert(has(ts@, start + (j - x.first)));
                assert(tile_no(*f, b as int, j) == start + (j - x.first));
            }
        }
        return;
    }
    let mut k: u64 = 0;
    while k < x.count
        invariant
            buffer_wf(*f, b as int),
            *x == f.buffers@[b as int],
            k <= x.count,
            base == first_tile_index(f.allocs@, x.alloc as nat),
            base + f.allocs@[x.alloc as int].tiles@.len() <= nt,
            forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
            old(ts)@.is_prefix_of(ts@),
            forall|j: int|
                x.first <= j < x.first + k ==> has(ts@, #[trigger] tile_no(*f, b as int, j)),
        decreases x.count - k,
    {
        proof {
            reveal(has);
            reveal(run_listed);
        }
        *steps = add_steps(*steps, 1);
        let ghost t0 = ts@;
        let t = base + (x.first + k) as usize;
        ts.push(t);
        proof {
            assert forall|j: int| x.first <= j < x.first + k + 1 implies has(
                ts@,
                #[trigger] tile_no(*f, b as int, j),
            ) by {
                lemma_has_push(t0, t, tile_no(*f, b as int, j));
            }
        }
        k += 1;
    }
}

// ---------------------------------------------------------------- How far apart two buffers of one
// allocation start
/// The first `k` tiles have constant sizes.
#[verifier::opaque]
pub open spec fn tiles_const(ts: Seq<Linear>, k: nat) -> bool {
    forall|i: int|
        0 <= i < k ==> (#[trigger] ts[i]).terms.len() == 0 && ts[i].stride_terms.len() == 0
}

/// The sizes of the first `k` tiles, summed.
// verus-lint: allow(no-new-open-spec): one sum, unfolded where the shift is computed
pub open spec fn tiles_sum(ts: Seq<Linear>, k: nat) -> int
    decreases k,
{
    if k == 0 {
        0
    } else {
        tiles_sum(ts, (k - 1) as nat) + ts[k - 1].constant
    }
}

/// Buffers `b1` and `b2` lie in one allocation whose tiles up to theirs have constant sizes, and
/// `b1` starts `s` bytes past `b2`.
#[verifier::opaque]
pub open spec fn shift_ok(f: FrameData, b1: BufferIx, b2: BufferIx, s: int) -> bool {
    let (x1, x2) = (f.buffers@[b1.0 as int], f.buffers@[b2.0 as int]);
    let ts = linears_den(f.allocs@[x1.alloc as int].tiles@);
    &&& b1.0 < f.buffers@.len() && b2.0 < f.buffers@.len()
    &&& x1.alloc == x2.alloc && x1.alloc < f.allocs@.len()
    &&& tiles_const(ts, x1.first as nat) && tiles_const(ts, x2.first as nat)
    &&& s == tiles_sum(ts, x1.first as nat) - tiles_sum(ts, x2.first as nat)
}

/// A tile run of constant sizes starts at their sum.
pub proof fn lemma_tile_offset(args: Args, ts: Seq<Linear>, k: nat)
    requires
        k <= ts.len(),
        tiles_const(ts, k),
        tile_offset(args, ts, k) is Some,
    ensures
        tile_offset(args, ts, k) == Some(tiles_sum(ts, k)),
    decreases k,
{
    reveal(tiles_const);
    if k > 0 {
        let l = ts[k - 1];
        assert(eval_linear(args, Seq::empty(), l) == Some(l.constant)) by {
            reveal(sum_terms);
            reveal(sum_strides);
        }
        lemma_tile_offset(args, ts, (k - 1) as nat);
    }
}

/// `shift_ok` in the frame's meaning: both buffers are the frame's, in one allocation, whose tiles
/// up to theirs are constants summing to their offsets, `s` apart.
pub proof fn lemma_shift_den(f: FrameData, b1: BufferIx, b2: BufferIx, s: int)
    requires
        shift_ok(f, b1, b2, s),
    ensures
        ({
            let fd = f.den();
            let (x1, x2) = (BufferId(b1.0 as nat), BufferId(b2.0 as nat));
            let ts = fd.allocs[fd.buffers[x1].alloc].tiles;
            &&& fd.buffers.contains_key(x1) && fd.buffers.contains_key(x2)
            &&& fd.buffers[x1].alloc == fd.buffers[x2].alloc
            &&& tiles_const(ts, fd.buffers[x1].first) && tiles_const(ts, fd.buffers[x2].first)
            &&& s == tiles_sum(ts, fd.buffers[x1].first) - tiles_sum(ts, fd.buffers[x2].first)
        }),
{
    reveal(shift_ok);
    reveal(FrameData::den);
    let (x1, x2) = (BufferId(b1.0 as nat), BufferId(b2.0 as nat));
    let fd = f.den();
    assert(fd.buffers.contains_key(x1) && fd.buffers.contains_key(x2));
    let (f1, f2) = (fd.buffers[x1], fd.buffers[x2]);
    assert(f1 == f.buffers@[b1.0 as int].den() && f2 == f.buffers@[b2.0 as int].den());
    assert(fd.allocs[f1.alloc].tiles == linears_den(
        f.allocs@[f.buffers@[b1.0 as int].alloc as int].tiles@,
    ));
}

/// **The two buffers' bases differ by the shift**: `args_ok` puts the buffers of one allocation at
/// their tile offsets from one base.
pub proof fn lemma_shift(at: (Deployment, nat, Args, FrameData), b1: BufferIx, b2: BufferIx, s: int)
    requires
        args_ok(at.0, at.1, at.2),
        at.0.plans[at.1 as int].frame == at.3.den(),
        shift_ok(at.3, b1, b2, s),
    ensures
        ({
            let (x1, x2) = (BufferId(b1.0 as nat), BufferId(b2.0 as nat));
            at.2.base.contains_key(x1) && at.2.base.contains_key(x2) && at.2.base[x1] == addr_plus(
                at.2.base[x2],
                s,
            )
        }),
{
    let (d, q, args, f) = at;
    lemma_shift_den(f, b1, b2, s);
    let (x1, x2) = (BufferId(b1.0 as nat), BufferId(b2.0 as nat));
    let fd = f.den();
    let (f1, f2) = (fd.buffers[x1], fd.buffers[x2]);
    let ts = fd.allocs[f1.alloc].tiles;
    assert(buffer_span(args, fd, f1) is Some && buffer_span(args, fd, f2) is Some);
    lemma_tile_offset(args, ts, f1.first);
    lemma_tile_offset(args, ts, f2.first);
    assert(args.base[x1].offset - buffer_span(args, fd, f1).unwrap().0 == args.base[x2].offset
        - buffer_span(args, fd, f2).unwrap().0);
}

/// The sizes of tiles `0..n` of `ts`, summed, when each is a constant and every partial sum fits an
/// `i64`.
fn sum_tiles_below(ts: &[LinearData], n: usize) -> (r: Option<i64>)
    requires
        n <= ts@.len(),
    ensures
        r matches Some(s) ==> tiles_const(linears_den(ts@), n as nat) && s == tiles_sum(
            linears_den(ts@),
            n as nat,
        ),
{
    proof {
        reveal(tiles_const);
    }
    let ghost tsd = linears_den(ts@);
    let mut s: i64 = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n <= ts@.len(),
            tsd == linears_den(ts@),
            tiles_const(tsd, i as nat),
            s == tiles_sum(tsd, i as nat),
        decreases n - i,
    {
        proof {
            reveal(tiles_const);
        }
        let l = &ts[i];
        if l.terms.len() != 0 || l.stride_terms.len() != 0 {
            return None;
        }
        proof {
            assert(tsd[i as int] == l.den());
        }
        let t = s as i128 + l.constant as i128;
        if t < i64::MIN as i128 || t > i64::MAX as i128 {
            return None;
        }
        s = t as i64;
        i += 1;
    }
    Some(s)
}

/// `shift_ok`, computed: where buffer `b1` starts past buffer `b2`, when both lie in one allocation
/// whose tiles up to theirs have constant sizes.
pub fn find_buffer_shift(f: &FrameData, b1: BufferIx, b2: BufferIx) -> (r: Option<i64>)
    ensures
        r matches Some(s) ==> shift_ok(*f, b1, b2, s as int),
{
    if b1.0 >= f.buffers.len() as u64 || b2.0 >= f.buffers.len() as u64 {
        return None;
    }
    let (x1, x2) = (&f.buffers[b1.0 as usize], &f.buffers[b2.0 as usize]);
    if x1.alloc != x2.alloc || x1.alloc >= f.allocs.len() as u64 {
        return None;
    }
    let ts = &f.allocs[x1.alloc as usize].tiles;
    if x1.first > ts.len() as u64 || x2.first > ts.len() as u64 {
        return None;
    }
    let (s1, s2) = match (
        sum_tiles_below(ts.as_slice(), x1.first as usize),
        sum_tiles_below(ts.as_slice(), x2.first as usize),
    ) {
        (Some(s1), Some(s2)) => (s1, s2),
        _ => {
            return None;
        },
    };
    let d = s1 as i128 - s2 as i128;
    if d < i64::MIN as i128 || d > i64::MAX as i128 {
        return None;
    }
    proof {
        reveal(shift_ok);
    }
    Some(d as i64)
}

} // verus!

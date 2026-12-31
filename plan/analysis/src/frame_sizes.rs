//! The byte size of every allocation and the span of every buffer of a plan's frame
//! ([`frame_sizes`]), from the integer parameters alone, so a caller sizes its memory before any
//! base address exists.
#![allow(
    clippy::question_mark,
    clippy::len_zero,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::args::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::launch_refusal::ArgsRefusal;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The sizes a frame gives its memory: `spans[b]` is the start and end of buffer `b` in bytes from
/// its allocation's start, `alloc_bytes[a]` is the size of allocation `a`.
#[derive(PartialEq, Eq, Debug)]
pub struct FrameSizes {
    /// Each buffer's start and end.
    pub spans: Vec<(i64, i64)>,
    /// Each allocation's size.
    pub alloc_bytes: Vec<i64>,
}

/// `s` holds the sizes of every allocation and buffer of `f` under `args`, and every buffer lies in
/// its allocation.
// verus-lint: allow(no-new-open-spec): what frame_sizes promises, which callers read as stated
#[verifier::opaque]
pub open spec fn sizes_of(f: FrameData, args: Args, s: FrameSizes) -> bool {
    &&& s.alloc_bytes@.len() == f.allocs@.len() && s.spans@.len() == f.buffers@.len()
    &&& forall|a: int|
        #![trigger s.alloc_bytes@[a]]
        0 <= a < f.allocs@.len() ==> tile_offset(
            args,
            linears_den(f.allocs@[a].tiles@),
            f.allocs@[a].tiles@.len(),
        ) == Some(s.alloc_bytes@[a] as int)
    &&& forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] span_ok(f, args, s, b)
}

/// Buffer `b`'s span is right, and inside its allocation.
// verus-lint: allow(no-new-open-spec): one buffer's part of sizes_of, its trigger
pub open spec fn span_ok(f: FrameData, args: Args, s: FrameSizes, b: int) -> bool {
    let x = f.buffers@[b];
    &&& x.alloc < f.allocs@.len() && x.first + x.count <= f.allocs@[x.alloc as int].tiles@.len()
    &&& buffer_span(args, f.den(), x.den()) == Some((s.spans@[b].0 as int, s.spans@[b].1 as int))
    &&& 0 <= s.spans@[b].0 <= s.spans@[b].1 <= s.alloc_bytes@[x.alloc as int]
}

/// `o[k]` is the offset of tile `k`, for every `k` up to the number of tiles; the offsets grow.
spec fn offsets_ok(args: Args, tiles: Seq<Linear>, o: Seq<i64>) -> bool {
    &&& o.len() == tiles.len() + 1
    &&& forall|k: int|
        0 <= k < o.len() ==> tile_offset(args, tiles, k as nat) == Some(#[trigger] o[k] as int)
    &&& forall|j: int, k: int| 0 <= j <= k < o.len() ==> 0 <= #[trigger] o[j] <= #[trigger] o[k]
}

/// One allocation's tile offsets, then its size.
struct TileOffsets {
    at: Vec<i64>,
}

fn tile_offsets(Ghost(args): Ghost<Args>, ints: &[i64], tiles: &[LinearData], alloc: u64) -> (r:
    Result<Vec<i64>, ArgsRefusal>)
    requires
        args.ints == ints_den(ints@),
    ensures
        r matches Ok(o) ==> offsets_ok(args, linears_den(tiles@), o@),
{
    proof {
        reveal(tile_offset);
    }
    let ghost ts = linears_den(tiles@);
    let none: Vec<i64> = Vec::new();
    assert(pt_den(none@) =~= Seq::<int>::empty());
    let mut o: Vec<i64> = Vec::new();
    let mut last: i64 = 0;
    o.push(0);
    let mut i: usize = 0;
    while i < tiles.len()
        invariant
            i <= tiles@.len(),
            args.ints == ints_den(ints@),
            ts == linears_den(tiles@),
            pt_den(none@) == Seq::<int>::empty(),
            o@.len() == i + 1,
            last == o@[i as int],
            forall|k: int|
                0 <= k <= i ==> tile_offset(args, ts, k as nat) == Some(#[trigger] o@[k] as int),
            forall|j: int, k: int| 0 <= j <= k <= i ==> 0 <= #[trigger] o@[j] <= #[trigger] o@[k],
        decreases tiles@.len() - i,
    {
        proof {
            reveal(tile_offset);
        }
        let n = match linear_ints(Ghost(args), ints, none.as_slice(), &tiles[i]) {
            Some(n) => n,
            None => return Err(ArgsRefusal::TileValue { alloc, tile: i as u64 }),
        };
        if n < 0 {
            return Err(ArgsRefusal::TileNegative { alloc, tile: i as u64 });
        }
        assert(ts[i as int] == tiles@[i as int].den());
        last =
        match last.checked_add(n) {
            Some(x) => x,
            None => return Err(ArgsRefusal::TileSum { alloc, tile: i as u64 }),
        };
        assert(tile_offset(args, ts, (i + 1) as nat) == Some(last as int));
        o.push(last);
        i += 1;
    }
    Ok(o)
}

/// Every allocation's tile offsets.
fn all_offsets(Ghost(g): Ghost<Args>, f: &FrameData, ints: &[i64]) -> (r: Result<
    Vec<TileOffsets>,
    ArgsRefusal,
>)
    requires
        g.ints == ints_den(ints@),
    ensures
        r matches Ok(os) ==> os@.len() == f.allocs@.len() && forall|i: int|
            0 <= i < os@.len() ==> offsets_ok(
                g,
                linears_den(f.allocs@[i].tiles@),
                #[trigger] os@[i].at@,
            ),
{
    let mut os: Vec<TileOffsets> = Vec::new();
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            a <= f.allocs@.len(),
            g.ints == ints_den(ints@),
            os@.len() == a,
            forall|i: int|
                0 <= i < a ==> offsets_ok(
                    g,
                    linears_den(f.allocs@[i].tiles@),
                    #[trigger] os@[i].at@,
                ),
        decreases f.allocs@.len() - a,
    {
        let o = match tile_offsets(Ghost(g), ints, f.allocs[a].tiles.as_slice(), a as u64) {
            Ok(o) => o,
            Err(e) => return Err(e),
        };
        os.push(TileOffsets { at: o });
        a += 1;
    }
    Ok(os)
}

/// Buffer `b`'s tiles are its allocation's, and `x` is where they start and end.
spec fn span_at(f: FrameData, os: Seq<TileOffsets>, b: int, x: (i64, i64)) -> bool {
    let u = f.buffers@[b];
    &&& u.alloc < os.len()
    &&& u.first + u.count < os[u.alloc as int].at@.len()
    &&& x.0 == os[u.alloc as int].at@[u.first as int] && x.1 == os[u.alloc as int].at@[u.first
        + u.count]
}

fn span_of(Ghost(g): Ghost<Args>, f: &FrameData, os: &[TileOffsets], b: usize) -> (r: Result<
    (i64, i64),
    ArgsRefusal,
>)
    requires
        b < f.buffers@.len(),
        os@.len() == f.allocs@.len(),
        forall|i: int|
            0 <= i < os@.len() ==> offsets_ok(
                g,
                linears_den(f.allocs@[i].tiles@),
                #[trigger] os@[i].at@,
            ),
    ensures
        r matches Ok(x) ==> span_at(*f, os@, b as int, x),
{
    let x = &f.buffers[b];
    if x.alloc >= os.len() as u64 {
        return Err(ArgsRefusal::BufferAlloc(BufferIx(b as u64)));
    }
    let al = x.alloc as usize;
    let nt = f.allocs[al].tiles.len() as u64;
    if x.first > nt || x.count > nt - x.first {
        return Err(ArgsRefusal::BufferTiles(BufferIx(b as u64)));
    }
    assert(offsets_ok(g, linears_den(f.allocs@[al as int].tiles@), os@[al as int].at@));
    let o = &os[al].at;
    Ok((o[x.first as usize], o[(x.first + x.count) as usize]))
}

/// Sizes read off the tile offsets are the frame's.
proof fn lemma_sizes(f: FrameData, g: Args, os: Seq<TileOffsets>, s: FrameSizes)
    requires
        os.len() == f.allocs@.len(),
        s.alloc_bytes@.len() == os.len(),
        s.spans@.len() == f.buffers@.len(),
        forall|i: int|
            0 <= i < os.len() ==> offsets_ok(
                g,
                linears_den(f.allocs@[i].tiles@),
                #[trigger] os[i].at@,
            ),
        forall|i: int|
            0 <= i < os.len() ==> #[trigger] s.alloc_bytes@[i]
                == os[i].at@[f.allocs@[i].tiles@.len() as int],
        forall|b: int| 0 <= b < f.buffers@.len() ==> span_at(f, os, b, #[trigger] s.spans@[b]),
    ensures
        sizes_of(f, g, s),
{
    reveal(sizes_of);
    assert forall|a: int|
        #![trigger s.alloc_bytes@[a]]
        0 <= a < f.allocs@.len() implies tile_offset(
        g,
        linears_den(f.allocs@[a].tiles@),
        f.allocs@[a].tiles@.len(),
    ) == Some(s.alloc_bytes@[a] as int) by {
        assert(offsets_ok(g, linears_den(f.allocs@[a].tiles@), os[a].at@));
    }
    assert forall|b: int| 0 <= b < f.buffers@.len() implies #[trigger] span_ok(f, g, s, b) by {
        reveal(FrameData::den);
        assert(span_at(f, os, b, s.spans@[b]));
        let a = f.buffers@[b].alloc as int;
        assert(offsets_ok(g, linears_den(f.allocs@[a].tiles@), os[a].at@));
        assert(s.alloc_bytes@[a] == os[a].at@[f.allocs@[a].tiles@.len() as int]);
        assert(f.den().allocs[AllocId(a as nat)] == f.allocs@[a].den());
    }
}

/// **The size of every allocation and the span of every buffer**, from the integer parameters
/// alone.
pub fn frame_sizes(f: &FrameData, ints: &[i64]) -> (r: Result<FrameSizes, ArgsRefusal>)
    ensures
        r matches Ok(s) ==> forall|args: Args|
            args.ints == ints_den(ints@) ==> #[trigger] sizes_of(*f, args, s),
{
    // Tile sizes read parameters only, so one argument record with these parameters stands for all
    // of them.
    let ghost g = Args { ints: ints_den(ints@), base: IMap::empty() };
    let os = match all_offsets(Ghost(g), f, ints) {
        Ok(os) => os,
        Err(e) => return Err(e),
    };
    let mut alloc_bytes: Vec<i64> = Vec::new();
    let mut a: usize = 0;
    while a < os.len()
        invariant
            a <= os@.len(),
            os@.len() == f.allocs@.len(),
            forall|i: int|
                0 <= i < os@.len() ==> offsets_ok(
                    g,
                    linears_den(f.allocs@[i].tiles@),
                    #[trigger] os@[i].at@,
                ),
            alloc_bytes@.len() == a,
            forall|i: int|
                0 <= i < a ==> #[trigger] alloc_bytes@[i]
                    == os@[i].at@[f.allocs@[i].tiles@.len() as int],
        decreases os@.len() - a,
    {
        assert(offsets_ok(g, linears_den(f.allocs@[a as int].tiles@), os@[a as int].at@));
        alloc_bytes.push(os[a].at[f.allocs[a].tiles.len()]);
        a += 1;
    }
    let mut spans: Vec<(i64, i64)> = Vec::new();
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            b <= f.buffers@.len(),
            os@.len() == f.allocs@.len(),
            forall|i: int|
                0 <= i < os@.len() ==> offsets_ok(
                    g,
                    linears_den(f.allocs@[i].tiles@),
                    #[trigger] os@[i].at@,
                ),
            spans@.len() == b,
            forall|i: int| 0 <= i < b ==> span_at(*f, os@, i, #[trigger] spans@[i]),
        decreases f.buffers@.len() - b,
    {
        match span_of(Ghost(g), f, os.as_slice(), b) {
            Ok(x) => spans.push(x),
            Err(e) => return Err(e),
        }
        b += 1;
    }
    let s = FrameSizes { spans, alloc_bytes };
    proof {
        lemma_sizes(*f, g, os@, s);
        assert forall|args: Args| args.ints == ints_den(ints@) implies #[trigger] sizes_of(
            *f,
            args,
            s,
        ) by {
            lemma_sizes_ints(*f, g, args, s);
        }
    }
    Ok(s)
}

/// A term's value reads only the parameters.
proof fn lemma_linear_ints(a1: Args, a2: Args, pt: Point, l: Linear)
    requires
        a1.ints == a2.ints,
    ensures
        eval_linear(a1, pt, l) == eval_linear(a2, pt, l),
{
    lemma_terms_ints(a1, a2, pt, l.terms, l.terms.len());
    lemma_strides_ints(a1, a2, pt, l.stride_terms, l.stride_terms.len());
}

proof fn lemma_terms_ints(a1: Args, a2: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        a1.ints == a2.ints,
    ensures
        sum_terms(a1, pt, ts, n) == sum_terms(a2, pt, ts, n),
    decreases n,
{
    reveal(sum_terms);
    reveal(var_val);
    if n > 0 {
        lemma_terms_ints(a1, a2, pt, ts, (n - 1) as nat);
    }
}

proof fn lemma_strides_ints(a1: Args, a2: Args, pt: Point, ss: Seq<(DimId, ParamId)>, n: nat)
    requires
        a1.ints == a2.ints,
    ensures
        sum_strides(a1, pt, ss, n) == sum_strides(a2, pt, ss, n),
    decreases n,
{
    reveal(sum_strides);
    reveal(var_val);
    if n > 0 {
        lemma_strides_ints(a1, a2, pt, ss, (n - 1) as nat);
    }
}

/// Where a tile starts reads only the parameters.
pub proof fn lemma_offset_ints(a1: Args, a2: Args, ts: Seq<Linear>, k: nat)
    requires
        a1.ints == a2.ints,
    ensures
        tile_offset(a1, ts, k) == tile_offset(a2, ts, k),
    decreases k,
{
    reveal(tile_offset);
    if k > 0 {
        lemma_offset_ints(a1, a2, ts, (k - 1) as nat);
        lemma_linear_ints(a1, a2, Seq::empty(), ts[k - 1]);
    }
}

proof fn lemma_sizes_ints(f: FrameData, a1: Args, a2: Args, s: FrameSizes)
    requires
        a1.ints == a2.ints,
        sizes_of(f, a1, s),
    ensures
        sizes_of(f, a2, s),
{
    reveal(sizes_of);
    reveal(FrameData::den);
    assert forall|a: int|
        #![trigger s.alloc_bytes@[a]]
        0 <= a < f.allocs@.len() implies tile_offset(
        a2,
        linears_den(f.allocs@[a].tiles@),
        f.allocs@[a].tiles@.len(),
    ) == Some(s.alloc_bytes@[a] as int) by {
        lemma_offset_ints(a1, a2, linears_den(f.allocs@[a].tiles@), f.allocs@[a].tiles@.len());
    }
    assert forall|b: int| 0 <= b < f.buffers@.len() implies #[trigger] span_ok(f, a2, s, b) by {
        assert(span_ok(f, a1, s, b));
        let x = f.buffers@[b].den();
        let ts = f.den().allocs[x.alloc].tiles;
        lemma_offset_ints(a1, a2, ts, x.first);
        lemma_offset_ints(a1, a2, ts, x.first + x.count);
    }
}

} // verus!

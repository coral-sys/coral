//! From tile lists to bytes: where two access lists do not clash on a tile, no byte is in both when
//! one of them writes (`lemma_no_clash_bytes`), for every argument the frame admits. The ordering
//! checks (`order`, `events`) guarantee that unordered pairs do not clash; `place` turns disjoint
//! tile runs into disjoint bytes.
use coral_plan_ir::data::*;
use coral_plan_analysis::order::*;
use coral_plan_ir::place::*;
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::touch::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Unit `u` lists buffer `b` among what it touches.
// verus-lint: allow(no-new-open-spec): one buffer listed as read or written, unfolded by the meeting lemmas
pub open spec fn touch_listed(f: FrameData, a: Seq<Access>, u: int, b: int) -> bool {
    run_listed(f, a[u].reads@, b) || run_listed(f, a[u].writes@, b)
}

/// Units `u` and `v` list buffers `b1` and `b2`, one of them as written.
// verus-lint: allow(no-new-open-spec): two listed buffers meet, one written; unfolded by the meeting lemmas
pub open spec fn meet(f: FrameData, a: Seq<Access>, u: int, v: int, b1: int, b2: int) -> bool {
    (run_listed(f, a[u].writes@, b1) && touch_listed(f, a, v, b2)) || (touch_listed(f, a, u, b1)
        && run_listed(f, a[v].writes@, b2))
}

/// Listed runs that do not clash are apart, or one of them is empty.
pub proof fn lemma_no_clash_apart(f: FrameData, a: Seq<Access>, u: int, v: int, b1: int, b2: int)
    requires
        0 <= b1 < f.buffers@.len(),
        0 <= b2 < f.buffers@.len(),
        meet(f, a, u, v, b1, b2),
        forall|t: int| !#[trigger] clash(a, u, v, t),
    ensures
        tiles_apart(f.den(), BufferId(b1 as nat), BufferId(b2 as nat)) || f.buffers@[b1].count == 0
            || f.buffers@[b2].count == 0,
{
    reveal(run_listed);
    reveal(has);
    reveal(FrameData::den);
    let (x, y) = (f.buffers@[b1], f.buffers@[b2]);
    assert(f.den().buffers[BufferId(b1 as nat)] == x.den());
    assert(f.den().buffers[BufferId(b2 as nat)] == y.den());
    if x.alloc == y.alloc && x.count > 0 && y.count > 0 && x.first < y.first + y.count && y.first
        < x.first + x.count {
        let k = if x.first < y.first {
            y.first as int
        } else {
            x.first as int
        };
        assert(tile_no(f, b1, k) == tile_no(f, b2, k));
        assert(!clash(a, u, v, tile_no(f, b1, k)));
    }
}

/// **Where two lists do not clash, no byte is in both**, one of the two as written.
pub proof fn lemma_no_clash_bytes(
    d: Deployment,
    q: nat,
    args: Args,
    f: FrameData,
    a: Seq<Access>,
    u: int,
    v: int,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        forall|t: int| !#[trigger] clash(a, u, v, t),
    ensures
        forall|x: Addr|
            !(#[trigger] in_run(args, f, a[u].writes@, x) && (in_run(args, f, a[v].reads@, x)
                || in_run(args, f, a[v].writes@, x))),
        forall|x: Addr|
            !((in_run(args, f, a[u].reads@, x) || in_run(args, f, a[u].writes@, x))
                && #[trigger] in_run(args, f, a[v].writes@, x)),
{
    reveal(args_ok);
    reveal(in_run);
    reveal(run_listed);
    reveal(FrameData::den);
    let g = f.den();
    let (ur, uw, vr, vw) = (a[u].reads@, a[u].writes@, a[v].reads@, a[v].writes@);
    assert forall|l1: Seq<usize>, l2: Seq<usize>, x: Addr|
        ((l1 == uw && (l2 == vr || l2 == vw)) || ((l1 == ur || l1 == uw) && l2 == vw))
            && #[trigger] in_run(args, f, l1, x) && #[trigger] in_run(
            args,
            f,
            l2,
            x,
        ) implies false by {
        let b1 = choose|b: int|
            0 <= b < f.buffers@.len() && #[trigger] run_listed(f, l1, b) && buffer_bytes(
                args,
                g,
                BufferId(b as nat),
            ).contains(x);
        let b2 = choose|b: int|
            0 <= b < f.buffers@.len() && #[trigger] run_listed(f, l2, b) && buffer_bytes(
                args,
                g,
                BufferId(b as nat),
            ).contains(x);
        assert(meet(f, a, u, v, b1, b2));
        lemma_no_clash_apart(f, a, u, v, b1, b2);
        let (i1, i2) = (BufferId(b1 as nat), BufferId(b2 as nat));
        assert(g.buffers.contains_key(i1) && g.buffers.contains_key(i2));
        assert(g.buffers[i1] == f.buffers@[b1].den() && g.buffers[i2] == f.buffers@[b2].den());
        if g.buffers[i1].count == 0 {
            lemma_empty_run(args, g, i1);
        } else if g.buffers[i2].count == 0 {
            lemma_empty_run(args, g, i2);
        } else {
            lemma_tiles_disjoint(d, q, args, i1, i2);
        }
    }
}

} // verus!

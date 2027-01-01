//! Rule::ReachingDefs, value half, in linear time: the writers of each frame tile, so that a read
//! checks only the units between its source and itself that write a tile its buffers occupy
//! (`check_span`), not every unit between (`values_given::check_every_unit`).
//!
//! One pass per plan (`build_index`) lists, per tile, the units whose write views store into it, in
//! unit order. A unit with a write view that its event's own start facts do not keep in its
//! buffers, or a write unit on a buffer of no tile, cannot be judged by tiles, so it goes on a list
//! (`always`) that every read checks. A write whose place a word names (a page's, a state's) is
//! asked for its facts once, here, and not for each read. A read lists the tiles of its places
//! (`read_places`). A unit that writes none of them stores into buffers on tiles apart from every
//! buffer of the read, so it spares it (`lemma_unit_skipped`); the units that do write one are
//! asked event by event (`values_given::check_unit_spares_read`). Tiles, not buffer ids: two
//! buffers with different ids can share tiles.
//!
//! One walk serves a read whose cells load no word (`check_units_disjoint`) and one that is read
//! under its carried facts (`check_units_disjoint_given`); the integer facts that reads carry are
//! walked by the index too, up to the first unit that writes one of their words (`find_fact_end`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
use coral_plan_analysis::bytes_apart::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use coral_plan_ir::place::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{
    int_pass::apart,
    touch::{assert_fits, cells_listed},
};
use coral_plan_analysis::tiles::*;
use crate::fact_spans::*;
use crate::values_disjoint::*;
#[cfg(verus_keep_ghost)]
use crate::reach_values::vals_quiet_given;
use crate::values_facts::*;
use crate::values_src::*;
use crate::values_given::*;
use coral_plan_analysis::read_places::*;
use crate::kept_links::EndLinks;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_analysis::write_spares::*;
use coral_spec::execution::plan_verifier::*;
use coral_collections::nested_lists::NestedLists;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the index says
/// `s` grows strictly.
spec fn sorted_lt(s: Seq<usize>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i] < s[j]
}

/// Unit `u` is an entry of `s`.
spec fn in_seq(s: Seq<usize>, u: int) -> bool {
    exists|i: int| 0 <= i < s.len() && s[i] as int == u
}

/// Write view `w` of an event whose start facts are `own` stays in its buffers where they hold, and
/// every buffer it stores into has a tile.
spec fn view_plain(f: FrameData, w: ViewData, own: Seq<AssertData>) -> bool {
    &&& view_fits_pre(f, w, own)
    &&& forall|x: int|
        0 <= x < w.write_units@.len() ==> f.buffers@[(
        #[trigger] w.write_units@[x]).buffer.0 as int].count > 0
}

/// Every tile of every buffer write view `w` stores into is in `ts`.
spec fn view_listed(f: FrameData, w: ViewData, ts: Seq<usize>) -> bool {
    forall|x: int|
        0 <= x < w.write_units@.len() ==> run_listed(
            f,
            ts,
            (#[trigger] w.write_units@[x]).buffer.0 as int,
        )
}

/// Every write view of contract `k` is plain.
spec fn unit_plain(f: FrameData, k: ContractData) -> bool {
    forall|j: int, w: int|
        0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() ==> view_plain(
            f,
            #[trigger] k.events@[j].writes@[w],
            k.events@[j].int_pre@,
        )
}

/// Every write view of contract `k` is listed in `ts`.
spec fn unit_listed(f: FrameData, k: ContractData, ts: Seq<usize>) -> bool {
    forall|j: int, w: int|
        0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() ==> view_listed(
            f,
            #[trigger] k.events@[j].writes@[w],
            ts,
        )
}

/// The writers of each tile of a plan's frame, and the units no tile judges.
pub struct WriterIndex {
    /// `writers[t]`: the units that write tile `t`, in unit order.
    pub writers: NestedLists<usize>,
    /// The units whose write views are not all plain, in unit order.
    pub always: Vec<usize>,
    /// The tile numbering: `bases[a]` is allocation `a`'s first tile.
    pub bases: Vec<usize>,
    /// The number of tiles.
    pub tile_count: usize,
    /// What the overlap rule has answered so far, for this plan and the others of the start.
    pub answers: Arc<SharedAnswers>,
    /// Which name links hold at the plan's end, as far as they were asked.
    pub links: EndLinks,
}

/// The tiles `ts` (a superset of those unit `u` writes) all list `u`.
spec fn tiles_list(ix: WriterIndex, u: int, ts: Seq<usize>) -> bool {
    forall|i: int|
        0 <= i < ts.len() ==> (#[trigger] ts[i]) < ix.tile_count && in_seq(
            ix.writers@[ts[i] as int],
            u,
        )
}

/// Unit `u` (contract `k`) is plain, and some list of the tiles it writes all list it.
spec fn unit_ready(f: FrameData, k: ContractData, ix: WriterIndex, u: int) -> bool {
    &&& unit_plain(f, k)
    &&& exists|ts: Seq<usize>| #[trigger] unit_listed(f, k, ts) && tiles_list(ix, u, ts)
}

/// Unit `u` is on the list every read checks, or ready.
spec fn unit_known(f: FrameData, k: ContractData, ix: WriterIndex, u: int) -> bool {
    in_seq(ix.always@, u) || unit_ready(f, k, ix, u)
}

/// The numbering is `tiles::tile_bases`'.
spec fn tiling(f: FrameData, bs: Seq<usize>, nt: usize) -> bool {
    &&& bs.len() == f.allocs@.len()
    &&& nt == first_tile_index(f.allocs@, f.allocs@.len())
    &&& forall|a: int|
        0 <= a < bs.len() ==> #[trigger] bs[a] == first_tile_index(f.allocs@, a as nat)
}

/// **The index of plan `q`'s units `0..n`.**
pub closed spec fn index_upto(d: DeploymentData, q: int, ix: WriterIndex, n: int) -> bool {
    let f = d.plans@[q].frame;
    &&& tiling(f, ix.bases@, ix.tile_count)
    &&& ix.writers@.len() == ix.tile_count
    &&& forall|t: int| 0 <= t < ix.tile_count ==> sorted_lt(#[trigger] ix.writers@[t])
    &&& forall|t: int, i: int|
        0 <= t < ix.tile_count && 0 <= i < ix.writers@[t].len() ==> (#[trigger] ix.writers@[t][i])
            < n
    &&& sorted_lt(ix.always@)
    &&& forall|i: int| 0 <= i < ix.always@.len() ==> (#[trigger] ix.always@[i]) < n
    &&& forall|u: int| 0 <= u < n ==> #[trigger] unit_known(f, unit_contract(d, q, u), ix, u)
}

/// The index of every unit of plan `q`.
pub closed spec fn index_ok(d: DeploymentData, q: int, ix: WriterIndex) -> bool {
    index_upto(d, q, ix, d.plans@[q].units@.len() as int) && ix.links.of(d, q)
}

/// The kept links of plan `q`'s index are about plan `q`'s end.
pub(crate) proof fn lemma_index_links(d: DeploymentData, q: int, ix: WriterIndex)
    requires
        index_ok(d, q, ix),
    ensures
        ix.links.of(d, q),
{
}

// ---------------------------------------------------------------- Why a skipped unit is disjoint
// from the read
/// Two buffers of tiles whose tile lists share no number are on apart tiles.
proof fn lemma_runs_apart(f: FrameData, bx: BufferIx, by: BufferIx, s: Seq<usize>, r: Seq<usize>)
    requires
        buffer_wf(f, bx.0 as int),
        buffer_wf(f, by.0 as int),
        f.buffers@[bx.0 as int].count > 0,
        f.buffers@[by.0 as int].count > 0,
        run_listed(f, s, bx.0 as int),
        run_listed(f, r, by.0 as int),
        forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < r.len() ==> s[i] != r[j],
    ensures
        bufs_apart(f, bx, by),
{
    let (x, y) = (bx.0 as int, by.0 as int);
    reveal(run_listed);
    reveal(bufs_apart);
    reveal(FrameData::den);
    reveal(coral_plan_analysis::order::has);
    let (dx, dy) = (f.buffers@[x], f.buffers@[y]);
    let g = f.den();
    assert(g.buffers.contains_key(BufferId(bx.0 as nat)) && g.buffers.contains_key(
        BufferId(by.0 as nat),
    ));
    assert(g.buffers[BufferId(bx.0 as nat)] == dx.den());
    assert(g.buffers[BufferId(by.0 as nat)] == dy.den());
    if dx.alloc == dy.alloc && dx.first < dy.first + dy.count && dy.first < dx.first + dx.count {
        let k = if dx.first < dy.first {
            dy.first as int
        } else {
            dx.first as int
        };
        assert(tile_no(f, x, k) == tile_no(f, y, k));
        assert(coral_plan_analysis::order::has(s, tile_no(f, x, k)));
        assert(coral_plan_analysis::order::has(r, tile_no(f, y, k)));
        let i = choose|i: int| 0 <= i < s.len() && #[trigger] s[i] == tile_no(f, x, k);
        let j = choose|j: int| 0 <= j < r.len() && #[trigger] r[j] == tile_no(f, y, k);
        assert(s[i] == r[j]);
    }
}

// ---------------------------------------------------------------- Building the index
/// A view that stays in its buffers where facts hold stores into buffers of the frame.
proof fn lemma_stores_buffer(f: FrameData, w: ViewData, own: Seq<AssertData>, x: int)
    requires
        view_fits_pre(f, w, own),
        0 <= x < w.write_units@.len(),
    ensures
        buffer_wf(f, w.write_units@[x].buffer.0 as int),
{
    reveal(view_fits_pre);
    reveal(cells_fit_pre);
    assert(cell_fits(f, w.write_units@[x], linears_den(w.bounds@), w, own));
}

/// Write view `w` of an event with the start facts `own` is plain, computed.
fn check_view_plain(f: &FrameData, w: &ViewData, own: &Vec<AssertData>, steps: &mut u64) -> (r:
    bool)
    ensures
        r ==> view_plain(*f, *w, own@),
{
    if !check_view_fits_given_facts(f, w, own, steps) {
        return false;
    }
    let nb = f.buffers.len();
    let mut x: usize = 0;
    while x < w.write_units.len()
        invariant
            x <= w.write_units@.len(),
            nb == f.buffers@.len(),
            view_fits_pre(*f, *w, own@),
            forall|x2: int|
                0 <= x2 < x ==> f.buffers@[(#[trigger] w.write_units@[x2]).buffer.0 as int].count
                    > 0,
        decreases w.write_units@.len() - x,
    {
        proof {
            lemma_stores_buffer(*f, *w, own@, x as int);
            assert(buffer_wf(*f, w.write_units@[x as int].buffer.0 as int));
        }
        let b = w.write_units[x].buffer.0;
        assert(b < nb as u64);
        if f.buffers[b as usize].count == 0 {
            return false;
        }
        x += 1;
    }
    true
}

/// Contract `k`'s write views are all plain, computed.
fn check_unit_plain(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> unit_plain(*f, *k),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|j2: int, w: int|
                0 <= j2 < j && 0 <= w < k.events@[j2].writes@.len() ==> view_plain(
                    *f,
                    #[trigger] k.events@[j2].writes@[w],
                    k.events@[j2].int_pre@,
                ),
        decreases k.events@.len() - j,
    {
        let ws = &k.events[j].writes;
        let mut w: usize = 0;
        while w < ws.len()
            invariant
                j < k.events@.len(),
                *ws == k.events@[j as int].writes,
                w <= ws@.len(),
                forall|j2: int, w2: int|
                    0 <= j2 < j && 0 <= w2 < k.events@[j2].writes@.len() ==> view_plain(
                        *f,
                        #[trigger] k.events@[j2].writes@[w2],
                        k.events@[j2].int_pre@,
                    ),
                forall|w2: int|
                    0 <= w2 < w ==> view_plain(
                        *f,
                        #[trigger] ws@[w2],
                        k.events@[j as int].int_pre@,
                    ),
            decreases ws@.len() - w,
        {
            if !check_view_plain(f, &ws[w], &k.events[j].int_pre, steps) {
                return false;
            }
            w += 1;
        }
        j += 1;
    }
    true
}

/// The tiles plain contract `k` writes, listed in `ts`.
fn list_unit(
    f: &FrameData,
    bs: &Vec<usize>,
    nt: usize,
    k: &ContractData,
    ts: &mut Vec<usize>,
    steps: &mut u64,
)
    requires
        tiling(*f, bs@, nt),
        unit_plain(*f, *k),
        old(ts)@.len() == 0,
    ensures
        unit_listed(*f, *k, final(ts)@),
        forall|i: int| 0 <= i < final(ts)@.len() ==> #[trigger] final(ts)@[i] < nt,
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            tiling(*f, bs@, nt),
            unit_plain(*f, *k),
            forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
            forall|j2: int, w: int|
                0 <= j2 < j && 0 <= w < k.events@[j2].writes@.len() ==> view_listed(
                    *f,
                    #[trigger] k.events@[j2].writes@[w],
                    ts@,
                ),
        decreases k.events@.len() - j,
    {
        let ws = &k.events[j].writes;
        let mut w: usize = 0;
        while w < ws.len()
            invariant
                j < k.events@.len(),
                *ws == k.events@[j as int].writes,
                w <= ws@.len(),
                tiling(*f, bs@, nt),
                unit_plain(*f, *k),
                forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
                forall|j2: int, w2: int|
                    0 <= j2 < j && 0 <= w2 < k.events@[j2].writes@.len() ==> view_listed(
                        *f,
                        #[trigger] k.events@[j2].writes@[w2],
                        ts@,
                    ),
                forall|w2: int| 0 <= w2 < w ==> view_listed(*f, #[trigger] ws@[w2], ts@),
            decreases ws@.len() - w,
        {
            let wv = &ws[w];
            proof {
                assert(view_plain(
                    *f,
                    k.events@[j as int].writes@[w as int],
                    k.events@[j as int].int_pre@,
                ));
            }
            let mut x: usize = 0;
            while x < wv.write_units.len()
                invariant
                    j < k.events@.len(),
                    *ws == k.events@[j as int].writes,
                    w < ws@.len(),
                    *wv == ws@[w as int],
                    x <= wv.write_units@.len(),
                    tiling(*f, bs@, nt),
                    view_plain(*f, *wv, k.events@[j as int].int_pre@),
                    forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < nt,
                    forall|j2: int, w2: int|
                        0 <= j2 < j && 0 <= w2 < k.events@[j2].writes@.len() ==> view_listed(
                            *f,
                            #[trigger] k.events@[j2].writes@[w2],
                            ts@,
                        ),
                    forall|w2: int| 0 <= w2 < w ==> view_listed(*f, #[trigger] ws@[w2], ts@),
                    forall|x2: int|
                        0 <= x2 < x ==> run_listed(
                            *f,
                            ts@,
                            (#[trigger] wv.write_units@[x2]).buffer.0 as int,
                        ),
                decreases wv.write_units@.len() - x,
            {
                let ghost t0 = ts@;
                proof {
                    lemma_stores_buffer(*f, *wv, k.events@[j as int].int_pre@, x as int);
                    assert(buffer_wf(*f, wv.write_units@[x as int].buffer.0 as int));
                }
                let b = wv.write_units[x].buffer.0;
                assert(b < f.buffers.len() as u64);
                list_run(f, bs, nt, b as usize, ts, steps);
                proof {
                    lemma_listed_grow_all(*f, *k, (j as int, w as int), *wv, x as int, t0, ts@);
                }
                x += 1;
            }
            w += 1;
        }
        j += 1;
    }
}

/// A list that grows keeps every run it listed.
proof fn lemma_listed_grow_all(
    f: FrameData,
    k: ContractData,
    jw: (int, int),
    wv: ViewData,
    x: int,
    t0: Seq<usize>,
    t1: Seq<usize>,
)
    requires
        t0.is_prefix_of(t1),
    ensures
        forall|j2: int, w2: int|
            0 <= j2 < jw.0 && 0 <= w2 < k.events@[j2].writes@.len() && view_listed(
                f,
                #[trigger] k.events@[j2].writes@[w2],
                t0,
            ) ==> view_listed(f, k.events@[j2].writes@[w2], t1),
        forall|w2: int|
            0 <= w2 < jw.1 && view_listed(f, #[trigger] k.events@[jw.0].writes@[w2], t0)
                ==> view_listed(f, k.events@[jw.0].writes@[w2], t1),
        forall|x2: int|
            0 <= x2 < x && run_listed(f, t0, (#[trigger] wv.write_units@[x2]).buffer.0 as int)
                ==> run_listed(f, t1, wv.write_units@[x2].buffer.0 as int),
{
    assert forall|b: int| run_listed(f, t0, b) implies #[trigger] run_listed(f, t1, b) by {
        reveal(run_listed);
        reveal(coral_plan_analysis::order::has);
        assert forall|kk: int|
            f.buffers@[b].first <= kk < f.buffers@[b].first
                + f.buffers@[b].count implies coral_plan_analysis::order::has(
            t1,
            #[trigger] tile_no(f, b, kk),
        ) by {
            assert(coral_plan_analysis::order::has(t0, tile_no(f, b, kk)));
            let i = choose|i: int| 0 <= i < t0.len() && #[trigger] t0[i] == tile_no(f, b, kk);
            assert(t1[i] == t0[i]);
        }
    }
    assert forall|vv: ViewData| view_listed(f, vv, t0) implies #[trigger] view_listed(
        f,
        vv,
        t1,
    ) by {
        assert forall|x2: int| 0 <= x2 < vv.write_units@.len() implies run_listed(
            f,
            t1,
            (#[trigger] vv.write_units@[x2]).buffer.0 as int,
        ) by {
            assert(run_listed(f, t0, vv.write_units@[x2].buffer.0 as int));
        }
    }
}

/// Plan `q`'s index of units `0..u` grows by plain unit `u`: every tile it writes lists it.
fn index_plain_unit(d: &DeploymentData, q: usize, ix: &mut WriterIndex, u: usize, steps: &mut u64)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        u < d.plans@[q as int].units@.len(),
        index_upto(*d, q as int, *old(ix), u as int),
        unit_plain(d.plans@[q as int].frame, unit_contract(*d, q as int, u as int)),
    ensures
        index_upto(*d, q as int, *final(ix), u as int + 1),
        final(ix).links == old(ix).links,
{
    proof {
        reveal(index_upto);
    }
    let f = &d.plans[q].frame;
    let n = d.plans[q].units.len();
    let k = contract_at(d, q, u);
    let mut ts: Vec<usize> = Vec::new();
    list_unit(f, &ix.bases, ix.tile_count, k, &mut ts, steps);
    let ghost ix0 = *ix;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            q < d.plans@.len(),
            *f == d.plans@[q as int].frame,
            u < n,
            n == d.plans@[q as int].units@.len(),
            *k == unit_contract(*d, q as int, u as int),
            unit_plain(*f, *k),
            unit_listed(*f, *k, ts@),
            forall|i2: int| 0 <= i2 < ts@.len() ==> #[trigger] ts@[i2] < ix.tile_count,
            i <= ts@.len(),
            index_step(*d, q as int, ix0, *ix, u as int, ts@, i as int),
            ix.links == old(ix).links,
        decreases ts@.len() - i,
    {
        let t = ts[i];
        proof {
            reveal(index_upto);
        }
        let last = match ix.writers.list(t) {
            Some(row) => if row.len() > 0 {
                Some(row[row.len() - 1])
            } else {
                None
            },
            None => None,
        };
        if last != Some(u) {
            let ghost ix1 = *ix;
            let pushed = ix.writers.push(t, u);
            assert(pushed is Ok);
            proof {
                lemma_push_writer(*d, q as int, ix0, ix1, *ix, (u as int, ts@, i as int));
            }
        } else {
            proof {
                lemma_writer_there(*d, q as int, ix0, *ix, u as int, ts@, i as int);
            }
        }
        count(steps, 1);
        i += 1;
    }
    proof {
        lemma_index_close(*d, q as int, ix0, *ix, u as int, ts@);
    }
}

/// **The writers of each tile of plan `q`**, or `None` when the frame's tiles cannot be numbered.
pub fn build_index(
    d: &DeploymentData,
    q: usize,
    answers: &Arc<SharedAnswers>,
    steps: &mut u64,
) -> (r: Option<WriterIndex>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
    ensures
        r matches Some(ix) ==> index_ok(*d, q as int, ix),
{
    let f = &d.plans[q].frame;
    let (bases, nt) = match tile_bases(f) {
        Some(x) => x,
        None => {
            return None;
        },
    };
    let n = d.plans[q].units.len();
    let mut ix = WriterIndex {
        writers: NestedLists::with_lists(nt),
        always: Vec::new(),
        bases,
        tile_count: nt,
        answers: Arc::clone(answers),
        links: EndLinks::new(Ghost(*d), Ghost(q as int)),
    };
    proof {
        reveal(index_upto);
    }
    let mut u: usize = 0;
    while u < n
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *f == d.plans@[q as int].frame,
            n == d.plans@[q as int].units@.len(),
            u <= n,
            index_upto(*d, q as int, ix, u as int),
            ix.links.of(*d, q as int),
        decreases n - u,
    {
        proof {
            reveal(index_upto);
        }
        let k = contract_at(d, q, u);
        count(steps, 1);
        if !check_unit_plain(f, k, steps) {
            let ghost ix0 = ix;
            ix.always.push(u);
            proof {
                lemma_push_always(*d, q as int, ix0, ix, u as int);
            }
        } else {
            index_plain_unit(d, q, &mut ix, u, steps);
        }
        u += 1;
    }
    Some(ix)
}

/// The index part way through unit `u`'s tiles `ts[..i]`: every tile before `i` lists `u` last, the
/// others are as before.
spec fn index_step(
    d: DeploymentData,
    q: int,
    ix0: WriterIndex,
    ix: WriterIndex,
    u: int,
    ts: Seq<usize>,
    i: int,
) -> bool {
    &&& index_upto(d, q, ix0, u)
    &&& ix.bases == ix0.bases && ix.tile_count == ix0.tile_count && ix.always == ix0.always
    &&& ix.writers@.len() == ix0.writers@.len()
    &&& forall|t: int| 0 <= t < ix.tile_count ==> sorted_lt(#[trigger] ix.writers@[t])
    &&& forall|t: int, i2: int|
        0 <= t < ix.tile_count && 0 <= i2 < ix.writers@[t].len() ==> (#[trigger] ix.writers@[t][i2])
            <= u
    &&& forall|t: int|
        0 <= t < ix.tile_count ==> (#[trigger] ix.writers@[t]) == ix0.writers@[t] || ix.writers@[t]
            == ix0.writers@[t].push(u as usize)
    &&& forall|i2: int| 0 <= i2 < i ==> in_seq(ix.writers@[ts[i2] as int], u)
}

proof fn lemma_push_always(d: DeploymentData, q: int, ix0: WriterIndex, ix: WriterIndex, u: int)
    requires
        index_upto(d, q, ix0, u),
        0 <= u,
        ix.writers == ix0.writers && ix.bases == ix0.bases && ix.tile_count == ix0.tile_count,
        ix.always@ == ix0.always@.push(u as usize),
        (u as usize) as int == u,
    ensures
        index_upto(d, q, ix, u + 1),
{
    let f = d.plans@[q].frame;
    let l = ix0.always@.len() as int;
    assert(ix.always@[l] == u as usize);
    assert(sorted_lt(ix.always@)) by {
        assert forall|i: int, j: int| 0 <= i < j < ix.always@.len() implies ix.always@[i]
            < ix.always@[j] by {
            if j == l {
                assert(ix0.always@[i] < u);
            } else {
                assert(ix0.always@[i] < ix0.always@[j]);
            }
        }
    }
    assert forall|w: int| 0 <= w < u + 1 implies #[trigger] unit_known(
        f,
        unit_contract(d, q, w),
        ix,
        w,
    ) by {
        if w == u {
            assert(ix.always@[l] as int == u);
        } else {
            assert(unit_known(f, unit_contract(d, q, w), ix0, w));
            if in_seq(ix0.always@, w) {
                let i = choose|i: int| 0 <= i < ix0.always@.len() && ix0.always@[i] as int == w;
                assert(ix.always@[i] == ix0.always@[i]);
            } else {
                let k = unit_contract(d, q, w);
                let ts = choose|ts: Seq<usize>| #[trigger]
                    unit_listed(f, k, ts) && tiles_list(ix0, w, ts);
                assert(tiles_list(ix, w, ts));
                assert(unit_ready(f, k, ix, w));
            }
        }
    }
}

proof fn lemma_push_writer(
    d: DeploymentData,
    q: int,
    ix0: WriterIndex,
    ix1: WriterIndex,
    ix: WriterIndex,
    at: (int, Seq<usize>, int),
)
    requires
        index_step(d, q, ix0, ix1, at.0, at.1, at.2),
        0 <= at.2 < at.1.len(),
        at.1[at.2] < ix1.tile_count,
        (at.0 as usize) as int == at.0,
        ix1.writers@[at.1[at.2] as int].len() == 0 || ix1.writers@[at.1[at.2] as int].last()
            != at.0 as usize,
        ix.writers@ == ix1.writers@.update(
            at.1[at.2] as int,
            ix1.writers@[at.1[at.2] as int].push(at.0 as usize),
        ),
        ix.bases == ix1.bases && ix.tile_count == ix1.tile_count && ix.always == ix1.always,
    ensures
        index_step(d, q, ix0, ix, at.0, at.1, at.2 + 1),
{
    let (u, ts, i) = at;
    let t = ts[i] as int;
    // Row t is still its old row: a row that gained u ends with u.
    assert(ix1.writers@[t] == ix0.writers@[t]) by {
        if ix1.writers@[t] != ix0.writers@[t] {
            assert(ix1.writers@[t] == ix0.writers@[t].push(u as usize));
            assert(ix1.writers@[t].last() == u as usize);
        }
    }
    // Every entry of the old row is a unit before u.
    assert forall|a: int| 0 <= a < ix0.writers@[t].len() implies ix0.writers@[t][a] < u by {
        assert(ix0.writers@[t][a] < u);
    }
    let row = ix.writers@[t];
    assert(row == ix0.writers@[t].push(u as usize));
    assert(sorted_lt(row)) by {
        assert forall|a: int, b: int| 0 <= a < b < row.len() implies row[a] < row[b] by {
            if b == row.len() - 1 {
                assert(row[a] == ix0.writers@[t][a]);
            } else {
                assert(ix0.writers@[t][a] < ix0.writers@[t][b]);
            }
        }
    }
    assert(in_seq(row, u)) by {
        assert(row[row.len() - 1] as int == u);
    }
    assert forall|i2: int| 0 <= i2 < i + 1 implies in_seq(ix.writers@[ts[i2] as int], u) by {
        if ts[i2] as int != t {
            assert(ix.writers@[ts[i2] as int] == ix1.writers@[ts[i2] as int]);
        }
    }
    assert forall|t2: int| 0 <= t2 < ix.tile_count implies (#[trigger] ix.writers@[t2])
        == ix0.writers@[t2] || ix.writers@[t2] == ix0.writers@[t2].push(u as usize) by {
        if t2 != t {
            assert(ix.writers@[t2] == ix1.writers@[t2]);
        }
    }
    assert forall|t2: int, a: int|
        0 <= t2 < ix.tile_count && 0 <= a < ix.writers@[t2].len() implies (
    #[trigger] ix.writers@[t2][a]) <= u by {
        if t2 != t {
            assert(ix.writers@[t2] == ix1.writers@[t2]);
        }
    }
}

proof fn lemma_writer_there(
    d: DeploymentData,
    q: int,
    ix0: WriterIndex,
    ix: WriterIndex,
    u: int,
    ts: Seq<usize>,
    i: int,
)
    requires
        index_step(d, q, ix0, ix, u, ts, i),
        0 <= i < ts.len(),
        ts[i] < ix.tile_count,
        (u as usize) as int == u,
        ix.writers@[ts[i] as int].len() > 0,
        ix.writers@[ts[i] as int].last() == u as usize,
    ensures
        index_step(d, q, ix0, ix, u, ts, i + 1),
{
    let t = ts[i] as int;
    assert(ix.writers@[t][ix.writers@[t].len() - 1] as int == u);
}

proof fn lemma_index_close(
    d: DeploymentData,
    q: int,
    ix0: WriterIndex,
    ix: WriterIndex,
    u: int,
    ts: Seq<usize>,
)
    requires
        index_step(d, q, ix0, ix, u, ts, ts.len() as int),
        0 <= u < d.plans@[q].units@.len(),
        unit_plain(d.plans@[q].frame, unit_contract(d, q, u)),
        unit_listed(d.plans@[q].frame, unit_contract(d, q, u), ts),
        forall|i: int| 0 <= i < ts.len() ==> #[trigger] ts[i] < ix.tile_count,
    ensures
        index_upto(d, q, ix, u + 1),
{
    let f = d.plans@[q].frame;
    assert forall|t: int, i: int| 0 <= t < ix.tile_count && 0 <= i < ix.writers@[t].len() implies (
    #[trigger] ix.writers@[t][i]) < u + 1 by {
        assert(ix.writers@[t][i] <= u);
    }
    assert forall|i: int| 0 <= i < ix.always@.len() implies (#[trigger] ix.always@[i]) < u + 1 by {
        assert(ix0.always@[i] < u);
    }
    assert forall|w: int| 0 <= w < u + 1 implies #[trigger] unit_known(
        f,
        unit_contract(d, q, w),
        ix,
        w,
    ) by {
        let k = unit_contract(d, q, w);
        if w == u {
            assert(tiles_list(ix, u, ts));
            assert(unit_ready(f, k, ix, w));
        } else {
            assert(unit_known(f, k, ix0, w));
            if !in_seq(ix0.always@, w) {
                let tw = choose|tw: Seq<usize>| #[trigger]
                    unit_listed(f, k, tw) && tiles_list(ix0, w, tw);
                assert forall|i: int| 0 <= i < tw.len() implies (#[trigger] tw[i]) < ix.tile_count
                    && in_seq(ix.writers@[tw[i] as int], w) by {
                    let t = tw[i] as int;
                    let p = choose|p: int|
                        0 <= p < ix0.writers@[t].len() && ix0.writers@[t][p] as int == w;
                    assert(ix.writers@[t] == ix0.writers@[t] || ix.writers@[t]
                        == ix0.writers@[t].push(u as usize));
                    assert(ix.writers@[t][p] == ix0.writers@[t][p]);
                }
                assert(tiles_list(ix, w, tw));
                assert(unit_ready(f, k, ix, w));
            }
        }
    }
}

// ---------------------------------------------------------------- Checking a span
/// The first index of sorted `s` whose entry is at least `x`.
fn lower_bound(s: &[usize], x: usize) -> (i: usize)
    requires
        sorted_lt(s@),
    ensures
        i <= s@.len(),
        forall|j: int| 0 <= j < i ==> s@[j] < x,
        forall|j: int| i <= j < s@.len() ==> s@[j] >= x,
{
    let mut lo: usize = 0;
    let mut hi: usize = s.len();
    while lo < hi
        invariant
            lo <= hi <= s@.len(),
            sorted_lt(s@),
            forall|j: int| 0 <= j < lo ==> s@[j] < x,
            forall|j: int| hi <= j < s@.len() ==> s@[j] >= x,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if s[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// A list that grows keeps every run it listed.
proof fn lemma_runs_grow(f: FrameData, t0: Seq<usize>, t1: Seq<usize>)
    requires
        t0.is_prefix_of(t1),
    ensures
        forall|b: int| #[trigger] run_listed(f, t0, b) ==> run_listed(f, t1, b),
{
    assert forall|b: int| run_listed(f, t0, b) implies #[trigger] run_listed(f, t1, b) by {
        reveal(run_listed);
        reveal(coral_plan_analysis::order::has);
        assert forall|kk: int|
            f.buffers@[b].first <= kk < f.buffers@[b].first
                + f.buffers@[b].count implies coral_plan_analysis::order::has(
            t1,
            #[trigger] tile_no(f, b, kk),
        ) by {
            assert(coral_plan_analysis::order::has(t0, tile_no(f, b, kk)));
            let i = choose|i: int| 0 <= i < t0.len() && #[trigger] t0[i] == tile_no(f, b, kk);
            assert(t1[i] == t0[i]);
        }
    }
}

/// Unit `u` of plan `q` is on the always list or ready.
proof fn lemma_known(d: DeploymentData, q: int, ix: WriterIndex, u: int)
    requires
        index_ok(d, q, ix),
        0 <= u < d.plans@[q].units@.len(),
    ensures
        unit_known(d.plans@[q].frame, unit_contract(d, q, u), ix, u),
{
    reveal(index_upto);
}

// ---------------------------------------------------------------- Where a read's source may be
/// The outputs and the `Stores` entry facts of a plan, by the base of the node they store:
/// `outs[n]` lists `(unit, output)` in unit order, `entries[n]` the entry facts' indices. A lookup
/// aid only: every candidate is checked as a source before it is used (`values_src::find_out_any`,
/// `find_entry_any`), so a wrong or missing candidate can only make the check refuse a read, never
/// accept a wrong source. A node without a row is searched for the long way.
pub struct SourceIndex {
    /// The outputs storing node `n`, by unit.
    pub outs: NestedLists<(usize, usize)>,
    /// The `Stores` entry facts storing node `n`.
    pub entries: NestedLists<usize>,
}

/// What every read of a plan is checked with: both indexes, the writers of each tile and where each
/// node's value is stored, the derived graph's nodes, and the spans of the facts that pieces carry.
pub struct PlanIndex<'a> {
    /// The writers of each tile, when the frame's tiles are numbered.
    pub writers: Option<WriterIndex>,
    /// Where each node's value is stored, when the node numbers are few enough to index.
    pub sources: Option<SourceIndex>,
    /// The derived graph's nodes (`own_name_end::check_name_link` reads their windows).
    pub nodes: &'a NodesData,
    /// How long each fact that a piece carries stays as it was.
    pub spans: FactSpans,
}

/// The source index of plan `q`, or `None` when a node number is too large to index (more than four
/// times the plan's outputs and entry facts, plus 1024): the reads then look the long way.
pub fn build_sources(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Option<SourceIndex>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
{
    let p = &d.plans[q];
    let n = p.units.len();
    // The largest node number and the number of rows to index.
    let mut most: u64 = 0;
    let mut items: u64 = p.entry.len() as u64;
    let mut u: usize = 0;
    while u < n
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *p == d.plans@[q as int],
            n == p.units@.len(),
            u <= n,
        decreases n - u,
    {
        let b = &p.units[u].binding;
        let mut o: usize = 0;
        while o < b.outputs.len()
            invariant
                o <= b.outputs@.len(),
            decreases b.outputs@.len() - o,
        {
            let base = b.outputs[o].node.base.0;
            if base > most {
                most = base;
            }
            o += 1;
        }
        items = add_steps(items, b.outputs.len() as u64);
        count(steps, add_steps(b.outputs.len() as u64, 1));
        u += 1;
    }
    let mut x: usize = 0;
    while x < p.entry.len()
        invariant
            x <= p.entry@.len(),
        decreases p.entry@.len() - x,
    {
        if let AssertData::Stores { view: _, target } = &p.entry[x] {
            if target.node.base.0 > most {
                most = target.node.base.0;
            }
        }
        x += 1;
    }
    let cap = add_steps(mul_steps(items, 4), 1024);
    if most >= cap || most >= usize::MAX as u64 {
        return None;
    }
    let rows = (most + 1) as usize;
    count(steps, rows as u64);
    let mut ix = SourceIndex {
        outs: NestedLists::with_lists(rows),
        entries: NestedLists::with_lists(rows),
    };
    let mut u: usize = 0;
    while u < n
        invariant
            *p == d.plans@[q as int],
            n == p.units@.len(),
            u <= n,
            ix.outs@.len() == rows,
            ix.entries@.len() == rows,
        decreases n - u,
    {
        let b = &p.units[u].binding;
        let mut o: usize = 0;
        while o < b.outputs.len()
            invariant
                o <= b.outputs@.len(),
                ix.outs@.len() == rows,
                ix.entries@.len() == rows,
            decreases b.outputs@.len() - o,
        {
            let base = b.outputs[o].node.base.0;
            if base < rows as u64 {
                let pushed = ix.outs.push(base as usize, (u, o));
                assert(pushed is Ok);
            }
            o += 1;
        }
        u += 1;
    }
    let mut x: usize = 0;
    while x < p.entry.len()
        invariant
            x <= p.entry@.len(),
            ix.outs@.len() == rows,
            ix.entries@.len() == rows,
        decreases p.entry@.len() - x,
    {
        if let AssertData::Stores { view: _, target } = &p.entry[x] {
            let base = target.node.base.0;
            if base < rows as u64 {
                let pushed = ix.entries.push(base as usize, x);
                assert(pushed is Ok);
            }
        }
        x += 1;
    }
    count(steps, add_steps(items, 1));
    Some(ix)
}

/// **Both indexes of plan `q`, and its carried facts' spans.**
pub fn build_plan_index<'a>(
    d: &DeploymentData,
    ns: &'a NodesData,
    q: usize,
    answers: &Arc<SharedAnswers>,
    steps: &mut u64,
) -> (r: PlanIndex<'a>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
    ensures
        r.writers matches Some(x) ==> index_ok(*d, q as int, x),
        r.nodes == ns,
        spans_ok(*d, q as int, r.spans),
{
    let writers = build_index(d, q, answers, steps);
    let spans = build_fact_spans(d, q, &writers, steps);
    PlanIndex { writers, sources: build_sources(d, q, steps), nodes: ns, spans }
}

// ---------------------------------------------------------------- One read, by the writers of its
// tiles
/// Buffer `b` is a buffer of tiles, all of them in `rt`.
spec fn buf_listed(f: FrameData, rt: Seq<usize>, b: int) -> bool {
    buffer_wf(f, b) && f.buffers@[b].count > 0 && run_listed(f, rt, b)
}

/// A prefix of a prefix is a prefix.
proof fn lemma_prefix_trans(a: Seq<usize>, b: Seq<usize>, c: Seq<usize>)
    requires
        a.is_prefix_of(b),
        b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert(a =~= c.subrange(0, a.len() as int)) by {
        assert forall|i: int| 0 <= i < a.len() implies a[i] == c[i] by {
            assert(a[i] == b[i]);
            assert(b[i] == c[i]);
        }
    }
}

/// Lists buffer `b`'s tiles, if it is a buffer of tiles.
fn list_buf(f: &FrameData, ix: &WriterIndex, b: u64, rt: &mut Vec<usize>, steps: &mut u64) -> (ok:
    bool)
    requires
        tiling(*f, ix.bases@, ix.tile_count),
        forall|i: int| 0 <= i < old(rt)@.len() ==> #[trigger] old(rt)@[i] < ix.tile_count,
    ensures
        forall|i: int| 0 <= i < final(rt)@.len() ==> #[trigger] final(rt)@[i] < ix.tile_count,
        old(rt)@.is_prefix_of(final(rt)@),
        ok ==> buf_listed(*f, final(rt)@, b as int),
{
    if b >= f.buffers.len() as u64 || !buffer_ok(f, b as usize) || f.buffers[b as usize].count
        == 0 {
        proof {
            assert(rt@.subrange(0, rt@.len() as int) =~= rt@);
        }
        return false;
    }
    proof {
        reveal(index_upto);
    }
    list_run(f, &ix.bases, ix.tile_count, b as usize, rt, steps);
    true
}

/// Every write view of event `e` stays in its buffers where the event's own start facts hold, and
/// lies on tiles that `ws` lists.
#[verifier::opaque]
pub open spec fn writes_listed(f: FrameData, e: EventData, ws: Seq<usize>) -> bool {
    forall|w: int|
        0 <= w < e.writes@.len() ==> view_fits_pre(f, #[trigger] e.writes@[w], e.int_pre@)
            && cells_listed(f, ws, e.writes@[w].write_units@)
}

/// Event `j` of contract `k` writes on listed tiles, none of which is in `ts`.
#[verifier::opaque]
pub open spec fn event_skips(f: FrameData, k: ContractData, j: int, ts: Seq<usize>) -> bool {
    exists|ws: Seq<usize>| #[trigger] writes_listed(f, k.events@[j], ws) && apart(ws, ts)
}

/// No unit from `c` on writes a tile of `ts`: the index judges each of them, and lists none as a
/// writer of one.
proof fn lemma_units_skip(d: DeploymentData, q: int, ix: WriterIndex, c: int, ts: Seq<usize>)
    requires
        index_ok(d, q, ix),
        0 <= c,
        forall|i: int| 0 <= i < ix.always@.len() ==> (#[trigger] ix.always@[i]) < c,
        forall|i: int| 0 <= i < ts.len() ==> (#[trigger] ts[i]) < ix.tile_count,
        forall|i: int, a: int|
            0 <= i < ts.len() && 0 <= a < ix.writers@[ts[i] as int].len() ==> (
            #[trigger] ix.writers@[ts[i] as int][a]) < c,
    ensures
        forall|u: int, j: int|
            c <= u < d.plans@[q].units@.len() && 0 <= j < unit_contract(d, q, u).events@.len()
                ==> #[trigger] event_skips(d.plans@[q].frame, unit_contract(d, q, u), j, ts),
{
    let f = d.plans@[q].frame;
    assert forall|u: int, j: int|
        c <= u < d.plans@[q].units@.len() && 0 <= j < unit_contract(
            d,
            q,
            u,
        ).events@.len() implies #[trigger] event_skips(f, unit_contract(d, q, u), j, ts) by {
        let k = unit_contract(d, q, u);
        lemma_known(d, q, ix, u);
        assert(!in_seq(ix.always@, u));
        assert(unit_ready(f, k, ix, u));
        let ws = choose|ws: Seq<usize>| #[trigger] unit_listed(f, k, ws) && tiles_list(ix, u, ws);
        assert(apart(ws, ts)) by {
            reveal(apart);
            assert forall|i: int, n: int|
                0 <= i < ws.len() && 0 <= n < ts.len() implies #[trigger] ws[i]
                != #[trigger] ts[n] by {
                if ws[i] == ts[n] {
                    assert(in_seq(ix.writers@[ws[i] as int], u));
                    let a = choose|a: int|
                        0 <= a < ix.writers@[ws[i] as int].len()
                            && ix.writers@[ws[i] as int][a] as int == u;
                    assert(ix.writers@[ts[n] as int][a] < c);
                }
            }
        }
        assert(writes_listed(f, k.events@[j], ws)) by {
            reveal(writes_listed);
            reveal(cells_listed);
            assert forall|w: int| 0 <= w < k.events@[j].writes@.len() implies view_fits_pre(
                f,
                #[trigger] k.events@[j].writes@[w],
                k.events@[j].int_pre@,
            ) && cells_listed(f, ws, k.events@[j].writes@[w].write_units@) by {
                assert(view_plain(f, k.events@[j].writes@[w], k.events@[j].int_pre@));
                assert(view_listed(f, k.events@[j].writes@[w], ws));
            }
        }
        reveal(event_skips);
    }
}

/// **Whether no unit from `c` on writes a tile of `ts`**, by the index alone. False where it lists
/// a writer behind `c`, and where a unit from `c` on is one that no tile judges: then the caller
/// looks at the units themselves.
pub fn units_skip_x(
    d: &DeploymentData,
    q: usize,
    ix: &WriterIndex,
    c: usize,
    ts: &[usize],
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        index_ok(*d, q as int, *ix),
    ensures
        r ==> forall|u: int, j: int|
            c <= u < d.plans@[q as int].units@.len() && 0 <= j < unit_contract(
                *d,
                q as int,
                u,
            ).events@.len() ==> #[trigger] event_skips(
                d.plans@[q as int].frame,
                unit_contract(*d, q as int, u),
                j,
                ts@,
            ),
{
    proof {
        reveal(index_upto);
    }
    if !all_below(ix.always.as_slice(), c) {
        return false;
    }
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            index_ok(*d, q as int, *ix),
            i <= ts@.len(),
            forall|n: int| 0 <= n < i ==> (#[trigger] ts@[n]) < ix.tile_count,
            forall|n: int, a: int|
                0 <= n < i && 0 <= a < ix.writers@[ts@[n] as int].len() ==> (
                #[trigger] ix.writers@[ts@[n] as int][a]) < c,
        decreases ts@.len() - i,
    {
        proof {
            reveal(index_upto);
        }
        count(steps, 1);
        match ix.writers.list(ts[i]) {
            Some(row) => {
                if !all_below(row, c) {
                    return false;
                }
            },
            None => {
                return false;
            },
        }
        i += 1;
    }
    proof {
        lemma_units_skip(*d, q as int, *ix, c as int, ts@);
    }
    true
}

/// Whether every entry of the rising list `s` is below `c`: its last one says it.
fn all_below(s: &[usize], c: usize) -> (r: bool)
    requires
        sorted_lt(s@),
    ensures
        r ==> forall|i: int| 0 <= i < s@.len() ==> (#[trigger] s@[i]) < c,
{
    s.len() == 0 || s[s.len() - 1] < c
}

/// Every place lies in a buffer of tiles, all of them in `rt`.
pub closed spec fn places_listed(f: FrameData, rt: Seq<usize>, rs: Seq<ReadPlace>) -> bool {
    forall|i: int| 0 <= i < rs.len() ==> buf_listed(f, rt, (#[trigger] rs[i]).buf.0 as int)
}

/// The tiles of the buffers of the places, or `None` when one of these has no tile.
fn read_tiles(f: &FrameData, ix: &WriterIndex, rs: &Vec<ReadRef<'_>>, steps: &mut u64) -> (r:
    Option<Vec<usize>>)
    requires
        tiling(*f, ix.bases@, ix.tile_count),
    ensures
        r matches Some(rt) ==> places_listed(*f, rt@, places_den(rs@)) && forall|i: int|
            0 <= i < rt@.len() ==> #[trigger] rt@[i] < ix.tile_count,
{
    let mut rt: Vec<usize> = Vec::new();
    let mut n: usize = 0;
    while n < rs.len()
        invariant
            tiling(*f, ix.bases@, ix.tile_count),
            forall|i: int| 0 <= i < rt@.len() ==> #[trigger] rt@[i] < ix.tile_count,
            n <= rs@.len(),
            forall|i: int|
                0 <= i < n ==> buf_listed(*f, rt@, (#[trigger] places_den(rs@)[i]).buf.0 as int),
        decreases rs@.len() - n,
    {
        let ghost t0 = rt@;
        if !list_buf(f, ix, rs[n].buffer().0, &mut rt, steps) {
            return None;
        }
        proof {
            lemma_runs_grow(*f, t0, rt@);
            lemma_place_at(rs@, n as int);
        }
        n += 1;
    }
    proof {
        reveal(places_den);
    }
    Some(rt)
}

/// **A plain unit that writes no tile of the places spares them**: its own facts keep its writes in
/// their buffers.
proof fn lemma_unit_skipped(
    d: DeploymentData,
    q: int,
    u: int,
    ts: Seq<usize>,
    rt: Seq<usize>,
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
)
    requires
        unit_plain(d.plans@[q].frame, unit_contract(d, q, u)),
        unit_listed(d.plans@[q].frame, unit_contract(d, q, u), ts),
        places_listed(d.plans@[q].frame, rt, rs),
        forall|i: int, j: int| 0 <= i < ts.len() && 0 <= j < rt.len() ==> ts[i] != rt[j],
    ensures
        unit_spares(d, q, u, rs, fs),
{
    let (f, k) = (d.plans@[q].frame, unit_contract(d, q, u));
    reveal(unit_spares);
    assert forall|j: int| 0 <= j < k.events@.len() implies event_spares_given(
        f,
        #[trigger] k.events@[j],
        rs,
        fs,
        u,
    ) by {
        let e = k.events@[j];
        assert(event_on_other_tiles(f, e, rs)) by {
            reveal(event_on_other_tiles);
            assert forall|w: int, x: int, i: int|
                0 <= w < e.writes@.len() && 0 <= x < e.writes@[w].write_units@.len() && 0 <= i
                    < rs.len() implies tiles_spared(
                f,
                #[trigger] unit_of(e, w, x),
                (#[trigger] rs[i]).buf,
            ) by {
                let wv = e.writes@[w];
                assert(view_plain(f, k.events@[j].writes@[w], e.int_pre@));
                assert(view_listed(f, k.events@[j].writes@[w], ts));
                lemma_stores_buffer(f, wv, e.int_pre@, x);
                assert(buf_listed(f, rt, rs[i].buf.0 as int));
                lemma_runs_apart(f, wv.write_units@[x].buffer, rs[i].buf, ts, rt);
                reveal(tiles_spared);
            }
        }
        lemma_other_tiles_given(f, e, rs, fs, u);
    }
}

/// Every unit of the rising list `s` in `at.1..at.2` spares the read, where each entry in front of
/// `at.0` lies before the span or does, and the one at `at.0` lies behind it.
proof fn lemma_listed_spare(
    d: DeploymentData,
    q: int,
    s: Seq<usize>,
    at: (int, int, int),
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
)
    requires
        sorted_lt(s),
        0 <= at.0 <= s.len(),
        at.0 < s.len() ==> s[at.0] >= at.2,
        forall|j: int|
            0 <= j < at.0 ==> (#[trigger] s[j]) < at.1 || unit_spares(d, q, s[j] as int, rs, fs),
    ensures
        forall|u: int| #[trigger] in_seq(s, u) && at.1 <= u < at.2 ==> unit_spares(d, q, u, rs, fs),
{
    assert forall|u: int| #[trigger] in_seq(s, u) && at.1 <= u < at.2 implies unit_spares(
        d,
        q,
        u,
        rs,
        fs,
    ) by {
        let j = choose|j: int| 0 <= j < s.len() && s[j] as int == u;
        assert(s[j] as int == u);
        if at.0 < j {
            assert(s[at.0] < s[j]);
        }
    }
}

/// Every unit of plan `q` stores inside its buffers alone.
#[verifier::opaque]
spec fn plan_stays(d: DeploymentData, q: int) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> unit_stays(
            d.plans@[q].frame,
            #[trigger] unit_contract(d, q, u),
        )
}

/// **`plan_stays`, from the index alone**: it was asked of each unit when the index was built, and
/// a unit that did not pass stands in `always`. A read then asks no write of it again.
fn check_all_stay(d: Ghost<DeploymentData>, q: Ghost<int>, ix: &WriterIndex) -> (r: bool)
    requires
        index_ok(d@, q@, *ix),
    ensures
        r ==> plan_stays(d@, q@),
{
    let none = ix.always.is_empty();
    proof {
        if none {
            let f = d@.plans@[q@].frame;
            reveal(plan_stays);
            assert forall|u: int| 0 <= u < d@.plans@[q@].units@.len() implies unit_stays(
                f,
                #[trigger] unit_contract(d@, q@, u),
            ) by {
                let k = unit_contract(d@, q@, u);
                lemma_known(d@, q@, *ix, u);
                assert(!in_seq(ix.always@, u));
                reveal(unit_stays);
                assert forall|j: int| 0 <= j < k.events@.len() implies writes_stay(
                    f,
                    #[trigger] k.events@[j],
                ) by {
                    reveal(writes_stay);
                    let e = k.events@[j];
                    assert forall|w: int| 0 <= w < e.writes@.len() implies view_fits_pre(
                        f,
                        #[trigger] e.writes@[w],
                        e.int_pre@,
                    ) by {
                        assert(view_plain(f, k.events@[j].writes@[w], k.events@[j].int_pre@));
                    }
                }
            }
        }
    }
    none
}

/// Every unit of the rising list `of.0` that lies in `span` spares the read, or the first one that
/// does not, with its refusal. `of.1` says that `plan_stays` is shown already.
fn check_listed(
    d: &DeploymentData,
    q: usize,
    of: (&[usize], bool),
    span: (usize, usize),
    rd: &ReadGiven<'_>,
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), (usize, Refusal)>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        span.1 <= d.plans@[q as int].units@.len(),
        sorted_lt(of.0@),
        rd.ok(),
        of.1 ==> plan_stays(*d, q as int),
    ensures
        r matches Err((w, _)) ==> w < span.1,
        forall|u: int| #[trigger]
            in_seq(of.0@, u) && span.0 <= u < (match r {
                Ok(()) => span.1,
                Err((w, _)) => w,
            }) ==> unit_spares(*d, q as int, u, rd.rs(), rd.sources@),
{
    let (s, stay) = of;
    let (lo, c) = span;
    let mut i = lower_bound(s, lo);
    count(steps, 1);
    let ghost i0 = i as int;
    while i < s.len() && s[i] < c
        invariant
            (lo, c) == span,
            (s, stay) == of,
            q < d.plans@.len() && contracts_named(*d, q as int),
            c <= d.plans@[q as int].units@.len(),
            sorted_lt(s@),
            rd.ok(),
            stay ==> plan_stays(*d, q as int),
            0 <= i0 <= i <= s@.len(),
            forall|j: int| 0 <= j < i0 ==> s@[j] < lo,
            forall|j: int|
                i0 <= j < i ==> unit_spares(
                    *d,
                    q as int,
                    (#[trigger] s@[j]) as int,
                    rd.rs(),
                    rd.sources@,
                ),
        decreases s@.len() - i,
    {
        let u = s[i];
        proof {
            reveal(plan_stays);
        }
        if let Err(why) = check_unit_spares_read(d, q, u, stay, rd, at, steps) {
            proof {
                lemma_listed_spare(
                    *d,
                    q as int,
                    s@,
                    (i as int, lo as int, u as int),
                    rd.rs(),
                    rd.sources@,
                );
            }
            return Err((u, why));
        }
        i += 1;
    }
    proof {
        lemma_listed_spare(*d, q as int, s@, (i as int, lo as int, c as int), rd.rs(), rd.sources@);
    }
    Ok(())
}

/// Each unit of the span spares the read: checked, or skipped because no tile of the read is one
/// that it writes.
proof fn lemma_span_spares(
    d: DeploymentData,
    q: int,
    ix: WriterIndex,
    span: (int, int),
    rt: Seq<usize>,
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
)
    requires
        index_ok(d, q, ix),
        0 <= span.0 && span.1 <= d.plans@[q].units@.len(),
        places_listed(d.plans@[q].frame, rt, rs),
        forall|i: int| 0 <= i < rt.len() ==> #[trigger] rt[i] < ix.tile_count,
        forall|u: int| #[trigger]
            in_seq(ix.always@, u) && span.0 <= u < span.1 ==> unit_spares(d, q, u, rs, fs),
        forall|i: int, u: int|
            0 <= i < rt.len() && #[trigger] in_seq(ix.writers@[#[trigger] rt[i] as int], u)
                && span.0 <= u < span.1 ==> unit_spares(d, q, u, rs, fs),
    ensures
        units_spare(d, q, span, rs, fs),
{
    reveal(units_spare);
    let f = d.plans@[q].frame;
    assert forall|u: int| span.0 <= u < span.1 implies #[trigger] unit_spares(d, q, u, rs, fs) by {
        let k = unit_contract(d, q, u);
        lemma_known(d, q, ix, u);
        if !in_seq(ix.always@, u) {
            let ts = choose|ts: Seq<usize>| #[trigger]
                unit_listed(f, k, ts) && tiles_list(ix, u, ts);
            if exists|i: int, r: int| 0 <= i < ts.len() && 0 <= r < rt.len() && ts[i] == rt[r] {
                let (i, r) = choose|i: int, r: int|
                    0 <= i < ts.len() && 0 <= r < rt.len() && ts[i] == rt[r];
                assert(in_seq(ix.writers@[ts[i] as int], u));
                assert(in_seq(ix.writers@[rt[r] as int], u));
            } else {
                lemma_unit_skipped(d, q, u, ts, rt, rs, fs);
            }
        }
    }
}

/// `units_spare` by the index: only the units that write a tile of the read are asked, and those
/// that no tile judges. False when a buffer of the read has no tile.
fn check_span(
    d: &DeploymentData,
    q: usize,
    ix: &WriterIndex,
    span: (usize, usize),
    rd: &ReadGiven<'_>,
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<bool, Refusal>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        index_ok(*d, q as int, *ix),
        span.1 <= d.plans@[q as int].units@.len(),
        rd.ok(),
    ensures
        r matches Ok(true) ==> units_spare(
            *d,
            q as int,
            (span.0 as int, span.1 as int),
            rd.rs(),
            rd.sources@,
        ),
{
    let f = &d.plans[q].frame;
    proof {
        reveal(index_upto);
    }
    let rt = match read_tiles(f, ix, rd.places, steps) {
        Some(rt) => rt,
        None => return Ok(false),
    };
    if let Err((_, why)) = check_listed(d, q, (ix.always.as_slice(), false), span, rd, at, steps) {
        return Err(why);
    }
    let stay = check_all_stay(Ghost(*d), Ghost(q as int), ix);
    let mut i: usize = 0;
    while i < rt.len()
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int),
            index_ok(*d, q as int, *ix),
            stay ==> plan_stays(*d, q as int),
            span.1 <= d.plans@[q as int].units@.len(),
            rd.ok(),
            forall|n: int| 0 <= n < rt@.len() ==> #[trigger] rt@[n] < ix.tile_count,
            i <= rt@.len(),
            forall|n: int, u: int|
                0 <= n < i && #[trigger] in_seq(ix.writers@[#[trigger] rt@[n] as int], u) && span.0
                    <= u < span.1 ==> unit_spares(*d, q as int, u, rd.rs(), rd.sources@),
        decreases rt@.len() - i,
    {
        proof {
            reveal(index_upto);
        }
        let row = match ix.writers.list(rt[i]) {
            Some(row) => row,
            None => return Ok(false),
        };
        if let Err((_, why)) = check_listed(d, q, (row, stay), span, rd, at, steps) {
            return Err(why);
        }
        i += 1;
    }
    proof {
        lemma_span_spares(
            *d,
            q as int,
            *ix,
            (span.0 as int, span.1 as int),
            rt@,
            rd.rs(),
            rd.sources@,
        );
    }
    Ok(true)
}

/// **`units_spare`, soundly**: by the index where the plan's tiles are numbered and the read's
/// buffers all have one, else unit by unit.
fn check_units_spare(
    d: &DeploymentData,
    q: usize,
    ix: &Option<WriterIndex>,
    span: (usize, usize),
    rd: &ReadGiven<'_>,
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        span.1 <= d.plans@[q as int].units@.len(),
        rd.ok(),
    ensures
        r is Ok ==> units_spare(*d, q as int, (span.0 as int, span.1 as int), rd.rs(), rd.sources@),
{
    let indexed = match ix {
        Some(x) => check_span(d, q, x, span, rd, at, steps)?,
        None => false,
    };
    if indexed {
        return Ok(());
    }
    check_every_unit(d, q, span, rd, at, steps)
}

/// **Every event of units `span` misses the value `(v, t)`, whose cells load no word**
/// (`units_disjoint`).
pub fn check_units_disjoint(
    d: &DeploymentData,
    q: usize,
    ix: &Option<WriterIndex>,
    span: (usize, usize),
    vt: (&ViewData, &TargetData),
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        span.1 <= d.plans@[q as int].units@.len(),
        view_fits(d.plans@[q as int].frame, *vt.0),
        name_fits(d.plans@[q as int].frame, *vt.0, *vt.1),
    ensures
        r is Ok ==> units_disjoint(*d, q as int, span.0 as int, span.1 as int, *vt.0, *vt.1),
{
    let places = fixed_reads_of_value(Ghost(d.plans@[q as int].frame), vt.0, vt.1);
    let (none, from): (Vec<AssertData>, Vec<i64>) = (Vec::new(), Vec::new());
    let facts = CarriedFactsData { facts: &none, live_from: &from };
    let ghost no_source = Seq::<(MemAssert, IntFactSource)>::empty();
    let own = SharedAnswers::new();
    let answers = match ix {
        Some(x) => &x.answers,
        None => &own,
    };
    let rd = ReadGiven { places: &places, facts: &facts, answers, sources: Ghost(no_source) };
    assert(rd.ok()) by {
        reveal(carried_ok);
    }
    check_units_spare(d, q, ix, span, &rd, at, steps)?;
    proof {
        lemma_units_spare_always(
            *d,
            q as int,
            (span.0 as int, span.1 as int),
            rd.rs(),
            MemAssert::Stores { view: vt.0.den(), target: vt.1.den() },
        );
        reveal(units_disjoint);
        reveal(event_misses);
    }
    Ok(())
}

/// **Every event of units `span` leaves the value `(v, t)` alone where the carried facts live at
/// its unit hold** (`vals_quiet_given`); these keep its cells in their buffers too.
pub fn check_units_disjoint_given(
    d: &DeploymentData,
    q: usize,
    ix: &Option<WriterIndex>,
    span: (usize, usize),
    vt: (&ViewData, &TargetData),
    cf: (&CarriedFactsData<'_>, Ghost<Seq<(MemAssert, IntFactSource)>>),
    at: ((Option<usize>, usize), &mut u64),
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        span.1 <= d.plans@[q as int].units@.len(),
        name_fits(d.plans@[q as int].frame, *vt.0, *vt.1),
        carried_ok(*cf.0, cf.1@),
    ensures
        r is Ok ==> forall|args: Args| #[trigger]
            args_ok(d.den(), q as nat, args) ==> vals_quiet_given(
                d.den(),
                q as nat,
                args,
                span.0 as int,
                span.1 as int,
                MemAssert::Stores { view: vt.0.den(), target: vt.1.den() },
                cf.1@,
            ),
{
    let (at, steps) = at;
    let f = &d.plans[q].frame;
    let fit = facts_from(cf.0, Ghost(cf.1@), span.0);
    if !check_view_fits_given_facts(f, vt.0, &fit, steps) {
        return Err(refuse_outside(q, at));
    }
    let places = reads_of_value(Ghost(*f), vt.0, vt.1, Ghost(fit@), false);
    let own = SharedAnswers::new();
    let answers = match ix {
        Some(x) => &x.answers,
        None => &own,
    };
    let rd = ReadGiven { places: &places, facts: cf.0, answers, sources: Ghost(cf.1@) };
    check_units_spare(d, q, ix, span, &rd, at, steps)?;
    proof {
        lemma_units_spare_given(
            *d,
            q as nat,
            (span.0 as int, span.1 as int),
            rd.rs(),
            cf.1@,
            (MemAssert::Stores { view: vt.0.den(), target: vt.1.den() }, fit@),
        );
    }
    Ok(())
}

/// The first unit from `span.0` on that a list of the index names as a writer of a tile of the
/// read, or as one that no tile judges, and that does not spare it; `span.1` when all do, and none
/// when a buffer of the read has no tile.
fn find_writer(
    d: &DeploymentData,
    q: usize,
    ix: &WriterIndex,
    span: (usize, usize),
    rd: &ReadGiven<'_>,
    steps: &mut u64,
) -> (r: Option<usize>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        index_ok(*d, q as int, *ix),
        span.1 <= d.plans@[q as int].units@.len(),
        rd.ok(),
    ensures
        r matches Some(hi) ==> units_spare(
            *d,
            q as int,
            (span.0 as int, hi as int),
            rd.rs(),
            rd.sources@,
        ),
{
    let (lo, c) = span;
    let f = &d.plans[q].frame;
    proof {
        reveal(index_upto);
    }
    let rt = read_tiles(f, ix, rd.places, steps)?;
    let at = (None, 0);
    let mut hi = c;
    if let Err((w, _)) = check_listed(
        d,
        q,
        (ix.always.as_slice(), false),
        (lo, hi),
        rd,
        at,
        steps,
    ) {
        hi = w;
    }
    let stay = check_all_stay(Ghost(*d), Ghost(q as int), ix);
    let mut i: usize = 0;
    while i < rt.len()
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int),
            index_ok(*d, q as int, *ix),
            stay ==> plan_stays(*d, q as int),
            hi <= d.plans@[q as int].units@.len(),
            rd.ok(),
            forall|n: int| 0 <= n < rt@.len() ==> #[trigger] rt@[n] < ix.tile_count,
            i <= rt@.len(),
            forall|u: int| #[trigger]
                in_seq(ix.always@, u) && lo <= u < hi ==> unit_spares(
                    *d,
                    q as int,
                    u,
                    rd.rs(),
                    rd.sources@,
                ),
            forall|n: int, u: int|
                0 <= n < i && #[trigger] in_seq(ix.writers@[#[trigger] rt@[n] as int], u) && lo <= u
                    < hi ==> unit_spares(*d, q as int, u, rd.rs(), rd.sources@),
        decreases rt@.len() - i,
    {
        proof {
            reveal(index_upto);
        }
        let row = ix.writers.list(rt[i])?;
        if let Err((w, _)) = check_listed(d, q, (row, stay), (lo, hi), rd, at, steps) {
            hi = w;
        }
        i += 1;
    }
    proof {
        lemma_span_spares(*d, q as int, *ix, (lo as int, hi as int), rt@, rd.rs(), rd.sources@);
    }
    Some(hi)
}

/// **How far the integer fact `x` stays as it was**: from `span.0` up to the unit that is given,
/// `span.1` at the most, no event writes a word that it reads. By the index where the fact's
/// buffers have tiles, else unit by unit.
pub fn find_fact_end(
    d: &DeploymentData,
    q: usize,
    ix: &Option<WriterIndex>,
    span: (usize, usize),
    x: &AssertData,
    steps: &mut u64,
) -> (hi: usize)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        span.1 <= d.plans@[q as int].units@.len(),
        assert_fits(d.plans@[q as int].frame, *x),
    ensures
        units_fact_disjoint(*d, q as int, span.0 as int, hi as int, *x),
{
    if let Some(ix) = ix {
        let places = reads_of_fact(Ghost(d.plans@[q as int].frame), x, true);
        let (none, from): (Vec<AssertData>, Vec<i64>) = (Vec::new(), Vec::new());
        let facts = CarriedFactsData { facts: &none, live_from: &from };
        let ghost no_source = Seq::<(MemAssert, IntFactSource)>::empty();
        let rd = ReadGiven {
            places: &places,
            facts: &facts,
            answers: &ix.answers,
            sources: Ghost(no_source),
        };
        assert(rd.ok()) by {
            reveal(carried_ok);
        }
        if let Some(hi) = find_writer(d, q, ix, span, &rd, steps) {
            proof {
                lemma_units_spare_always(
                    *d,
                    q as int,
                    (span.0 as int, hi as int),
                    rd.rs(),
                    x.den(),
                );
                reveal(units_fact_disjoint);
            }
            return hi;
        }
    }
    match check_fact_between(d, q, span, x, steps) {
        Ok(()) => span.1,
        Err((u, _)) => u,
    }
}

} // verus!

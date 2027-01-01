//! **Which cache a fact is about** (`cache_at`), **and which events may store into which cache**
//! (`cache_writers`).
//!
//! With several stores of cells an event that stores into a cache has to name its rows by the lists
//! of that cache's own store: `kept_cache_writes::event_writes_at_slots` says only that a fact of
//! the write's own names them. Whoever compares the facts with the store asks here which events
//! that concerns.
//!
//! "May" is by tiles, as in `kept_cache_writes`: an event that writes no tile of the cache's buffer
//! stores no byte there (`event_off_cache`), and every other one is listed. Two buffers over one
//! another in one allocation count for each other. So two stores inside one allocation are asked
//! more than their rows need.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::kept_cache_writes::{
    cache_of, cache_tiles, cache_refusal, CacheTiles, PagedCacheLayoutData, CAUSE_CACHE_TILES,
};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{
    caches_in, lemma_one_cache, stores_cached_positions, runs_listed, PagedCacheLayout,
};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::buffer_wf;
use coral_plan_ir::place::buffer_ok;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::{listing_of, tile_count};
use coral_plan_analysis::int_pass::*;
use coral_plan_analysis::lists::*;
use coral_plan_analysis::order::Access;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::lemma_quiet_misses_buffer;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::*;
use coral_plan_analysis::tiles::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::{event_fits, event_listed};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The cache of a fact
/// The cache of `cs` whose rows fact `a` stores, and no other of the list is it. **`None` says
/// nothing**: the fact has not the paged form, or a form that this does not read, its cache is not
/// on the list, or the list has it twice. Whoever asks refuses there.
pub fn cache_at(a: &AssertData, cs: &[PagedCacheLayoutData]) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < cs@.len() && stores_cached_positions(a.den(), cs@[i as int].den())
            && forall|k: int|
            0 <= k < cs@.len() && stores_cached_positions(a.den(), (#[trigger] cs@[k]).den()) ==> k
                == i,
{
    let c = cache_of(a)?;
    let mut found: Option<usize> = None;
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len() && stores_cached_positions(a.den(), c.den()),
            found matches Some(i) ==> i < k && cs@[i as int].den() == c.den(),
            forall|x: int|
                0 <= x < k && (#[trigger] cs@[x]).den() == c.den() ==> found == Some(x as usize),
        decreases cs@.len() - k,
    {
        if cs[k].same(&c) {
            if found.is_some() {
                return None;
            }
            found = Some(k);
        }
        k += 1;
    }
    proof {
        if let Some(i) = found {
            assert forall|x: int|
                0 <= x < cs@.len() && stores_cached_positions(
                    a.den(),
                    (#[trigger] cs@[x]).den(),
                ) implies x == i by {
                lemma_one_cache(a.den(), cs@[x].den(), c.den());
            }
        }
    }
    found
}

// ---------------------------------------------------------------- The writers
/// **Event `e` of plan `q` stores no byte of the buffer of cache `c`**, under admitted arguments,
/// where its integer facts hold.
#[verifier::opaque]
pub open spec fn event_off_cache(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
) -> bool {
    forall|args: Args, m: Mem, y: Addr|
        args_ok(d, q, args) && ints_hold(e.int_pre, m, args) && #[trigger] buffer_bytes(
            args,
            d.plans[q as int].frame,
            c.layout.pool,
        ).contains(y) ==> !(#[trigger] views_write_bytes(m, args, e.writes).contains(y))
}

/// **An event that may store into a cache**, by three places: the unit in its plan, the event in
/// the unit, the cache in the list that was asked about.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CacheWriter {
    /// The unit.
    pub unit: usize,
    /// The event of the unit.
    pub event: usize,
    /// The cache.
    pub cache: usize,
}

/// Event `o` is one of plan `q`'s, and its views lie in their buffers.
#[verifier::opaque]
pub open spec fn event_there(d: DeploymentData, q: int, o: (int, int)) -> bool {
    let (p, n) = (d.plans@[q], d.plans@[q].units@[o.0].contract.0);
    &&& 0 <= o.0 < p.units@.len() && n < d.contracts@.len()
    &&& 0 <= o.1 < d.contracts@[n as int].events@.len() && event_fits(
        p.frame,
        d.contracts@[n as int].events@[o.1],
    )
}

/// So is each on the list, and its cache one of `n`.
#[verifier::opaque]
pub open spec fn all_there(d: DeploymentData, q: int, n: int, ws: Seq<CacheWriter>) -> bool {
    forall|m: int|
        0 <= m < ws.len() ==> (#[trigger] ws[m]).cache < n && event_there(
            d,
            q,
            (ws[m].unit as int, ws[m].event as int),
        )
}

/// The list `ws` has event `j` of unit `u` as one that may store into cache `i`.
pub closed spec fn may_write(ws: Seq<CacheWriter>, u: int, j: int, i: int) -> bool {
    exists|m: int|
        0 <= m < ws.len() && (#[trigger] ws[m]).unit == u && ws[m].event == j && ws[m].cache == i
}

/// The entry that names an event and a cache.
pub proof fn lemma_writer_at(ws: Seq<CacheWriter>, u: int, j: int, i: int) -> (m: int)
    requires
        may_write(ws, u, j, i),
    ensures
        0 <= m < ws.len() && ws[m].unit == u && ws[m].event == j && ws[m].cache == i,
{
    choose|m: int|
        0 <= m < ws.len() && (#[trigger] ws[m]).unit == u && ws[m].event == j && ws[m].cache == i
}

/// Each event of unit `u` leaves every cache alone that `ws` does not name for it.
#[verifier::opaque]
pub open spec fn unit_writers(
    dx: DeploymentData,
    q: int,
    u: int,
    cs: Seq<PagedCacheLayoutData>,
    ws: Seq<CacheWriter>,
) -> bool {
    forall|j: int, i: int|
        #![trigger may_write(ws, u, j, i)]
        0 <= j < contract_of(dx.den(), q as nat, u).events.len() && 0 <= i < cs.len() && !may_write(
            ws,
            u,
            j,
            i,
        ) ==> event_off_cache(
            dx.den(),
            q as nat,
            contract_of(dx.den(), q as nat, u).events[j],
            cs[i].den(),
        )
}

/// **Each event of plan `q` leaves every cache of `cs` alone that `ws` does not name for it.**
#[verifier::opaque]
pub open spec fn plan_writers(
    dx: DeploymentData,
    q: int,
    cs: Seq<PagedCacheLayoutData>,
    ws: Seq<CacheWriter>,
) -> bool {
    forall|u: int| 0 <= u < dx.plans@[q].units@.len() ==> #[trigger] unit_writers(dx, q, u, cs, ws)
}

/// An event leaves each cache alone that the list does not name for it.
pub proof fn lemma_off_cache(
    dx: DeploymentData,
    q: int,
    cs: Seq<PagedCacheLayoutData>,
    ws: Seq<CacheWriter>,
    u: int,
    j: int,
    i: int,
)
    requires
        plan_writers(dx, q, cs, ws),
        0 <= u < dx.plans@[q].units@.len() && 0 <= j < contract_of(
            dx.den(),
            q as nat,
            u,
        ).events.len() && 0 <= i < cs.len(),
        !may_write(ws, u, j, i),
    ensures
        event_off_cache(
            dx.den(),
            q as nat,
            contract_of(dx.den(), q as nat, u).events[j],
            cs[i].den(),
        ),
{
    reveal(plan_writers);
    assert(unit_writers(dx, q, u, cs, ws));
    reveal(unit_writers);
}

/// `b` is `a` and maybe entries after it.
spec fn grown(a: Seq<CacheWriter>, b: Seq<CacheWriter>) -> bool {
    a.len() <= b.len() && forall|m: int| 0 <= m < a.len() ==> #[trigger] b[m] == a[m]
}

/// What a list names, a longer one names too.
proof fn lemma_named_more(a: Seq<CacheWriter>, b: Seq<CacheWriter>)
    requires
        grown(a, b),
    ensures
        forall|u: int, j: int, i: int|
            #![trigger may_write(b, u, j, i)]
            may_write(a, u, j, i) ==> may_write(b, u, j, i),
{
    assert forall|u: int, j: int, i: int| may_write(a, u, j, i) implies #[trigger] may_write(
        b,
        u,
        j,
        i,
    ) by {
        let m = choose|m: int|
            0 <= m < a.len() && (#[trigger] a[m]).unit == u && a[m].event == j && a[m].cache == i;
        assert(b[m] == a[m]);
    }
}

/// Event `e`, at unit `u` and place `j`, leaves each cache alone that `ws` does not name for it.
/// The two numbers stand by themselves: the solver does not find this fact by a part of a pair.
#[verifier::opaque]
spec fn event_apart(
    dx: DeploymentData,
    q: int,
    e: EventData,
    cs: Seq<PagedCacheLayoutData>,
    ws: Seq<CacheWriter>,
    u: int,
    j: int,
) -> bool {
    forall|i: int|
        0 <= i < cs.len() && !#[trigger] may_write(ws, u, j, i) ==> event_off_cache(
            dx.den(),
            q as nat,
            e.den(),
            cs[i].den(),
        )
}

/// Each of the first `n` events `es` of unit `qu.1` of plan `qu.0` leaves every cache alone that
/// `ws` does not name for it.
#[verifier::opaque]
spec fn events_apart(
    dx: DeploymentData,
    qu: (int, int),
    es: Seq<EventData>,
    cs: Seq<PagedCacheLayoutData>,
    ws: Seq<CacheWriter>,
    n: int,
) -> bool {
    forall|x: int| 0 <= x < n ==> event_apart(dx, qu.0, #[trigger] es[x], cs, ws, qu.1, x)
}

/// The same of one event more, by a list that has grown for it.
proof fn lemma_one_event_more(
    dx: DeploymentData,
    qu: (int, int),
    es: Seq<EventData>,
    cs: Seq<PagedCacheLayoutData>,
    w: (Seq<CacheWriter>, Seq<CacheWriter>),
    n: int,
)
    requires
        events_apart(dx, qu, es, cs, w.0, n),
        grown(w.0, w.1),
        event_apart(dx, qu.0, es[n], cs, w.1, qu.1, n),
    ensures
        events_apart(dx, qu, es, cs, w.1, n + 1),
{
    lemma_named_more(w.0, w.1);
    reveal(events_apart);
    assert forall|x: int| 0 <= x < n + 1 implies event_apart(
        dx,
        qu.0,
        #[trigger] es[x],
        cs,
        w.1,
        qu.1,
        x,
    ) by {
        if x < n {
            assert(event_apart(dx, qu.0, es[x], cs, w.0, qu.1, x));
            reveal(event_apart);
        }
    }
}

/// What `events_apart` says of event `at.0` and cache `at.1`.
proof fn lemma_off_before(
    dx: DeploymentData,
    qu: (int, int),
    es: Seq<EventData>,
    cs: Seq<PagedCacheLayoutData>,
    ws: Seq<CacheWriter>,
    n: int,
    at: (int, int),
)
    requires
        events_apart(dx, qu, es, cs, ws, n),
        0 <= at.0 < n && 0 <= at.1 < cs.len() && !may_write(ws, qu.1, at.0, at.1),
    ensures
        event_off_cache(dx.den(), qu.0 as nat, es[at.0].den(), cs[at.1].den()),
{
    reveal(events_apart);
    assert(event_apart(dx, qu.0, es[at.0], cs, ws, qu.1, at.0));
    reveal(event_apart);
}

/// What a list says of a unit, a longer one says too.
proof fn lemma_unit_more(
    dx: DeploymentData,
    q: int,
    u: int,
    cs: Seq<PagedCacheLayoutData>,
    a: Seq<CacheWriter>,
    b: Seq<CacheWriter>,
)
    requires
        grown(a, b),
        unit_writers(dx, q, u, cs, a),
    ensures
        unit_writers(dx, q, u, cs, b),
{
    lemma_named_more(a, b);
    reveal(unit_writers);
    assert forall|j: int, i: int|
        #![trigger may_write(b, u, j, i)]
        0 <= j < contract_of(dx.den(), q as nat, u).events.len() && 0 <= i < cs.len() && !may_write(
            b,
            u,
            j,
            i,
        ) implies event_off_cache(
        dx.den(),
        q as nat,
        contract_of(dx.den(), q as nat, u).events[j],
        cs[i].den(),
    ) by {
        assert(!may_write(a, u, j, i));
    }
}

/// An event that writes no tile of `ts` leaves each cache alone whose tiles `ts` lists.
proof fn lemma_off(
    dx: DeploymentData,
    q: int,
    e: EventData,
    acc: Access,
    ts: Seq<usize>,
    c: PagedCacheLayoutData,
)
    requires
        0 <= q < dx.plans@.len() && q < dx.den().plans.len() && dx.den().plans[q].frame
            == dx.plans@[q].frame.den(),
        c.layout.pool.0 < dx.plans@[q].frame.buffers@.len() && run_listed(
            dx.plans@[q].frame,
            ts,
            c.layout.pool.0 as int,
        ),
        event_listed(dx.plans@[q].frame, acc, e) && event_fits(dx.plans@[q].frame, e) && apart(
            acc.writes@,
            ts,
        ),
    ensures
        event_off_cache(dx.den(), q as nat, e.den(), c.den()),
{
    reveal(event_off_cache);
    let (d, ed) = (dx.den(), e.den());
    assert forall|args: Args, m: Mem, y: Addr|
        args_ok(d, q as nat, args) && ints_hold(ed.int_pre, m, args) && #[trigger] buffer_bytes(
            args,
            d.plans[q].frame,
            c.den().layout.pool,
        ).contains(y) implies !(#[trigger] views_write_bytes(m, args, ed.writes).contains(y)) by {
        lemma_quiet_misses_buffer(dx, q, e, ts, c.layout.pool.0 as int, args, m);
    }
}

/// The tiles of one buffer.
struct BufferTiles(Vec<usize>);

/// `runs` has for each cache of `cs` the tiles of its buffer.
#[verifier::opaque]
spec fn each_listed(f: FrameData, runs: Seq<BufferTiles>, cs: Seq<PagedCacheLayoutData>) -> bool {
    runs.len() == cs.len() && forall|i: int|
        0 <= i < runs.len() ==> run_listed(f, (#[trigger] runs[i]).0@, cs[i].layout.pool.0 as int)
}

/// The tiles of each cache's buffer, listed once for all events of a plan.
fn runs_of(f: &FrameData, t: &Tiles, cs: &Vec<PagedCacheLayoutData>, steps: &mut u64) -> (r: Vec<
    BufferTiles,
>)
    requires
        caches_in(*f, cs@) && tiles_ok(*f, *t),
    ensures
        each_listed(*f, r@, cs@),
{
    let mut runs: Vec<BufferTiles> = Vec::with_capacity(cs.len());
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            caches_in(*f, cs@) && tiles_ok(*f, *t),
            i <= cs@.len() && runs@.len() == i,
            forall|x: int|
                0 <= x < i ==> run_listed(
                    *f,
                    (#[trigger] runs@[x]).0@,
                    cs@[x].layout.pool.0 as int,
                ),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        assert(buffer_wf(*f, c.layout.pool.0 as int)) by {
            reveal(caches_in);
        }
        // The length, a machine word, bounds the buffer's number, so the cast keeps it.
        let (b, nb) = (c.layout.pool.0, f.buffers.len());
        assert(b < nb as u64);
        let mut ts: Vec<usize> = Vec::new();
        proof {
            reveal(tiles_ok);
        }
        list_run(f, &t.bases, t.nt, b as usize, &mut ts, steps);
        runs.push(BufferTiles(ts));
        i += 1;
    }
    proof {
        reveal(each_listed);
    }
    runs
}

/// Names in `ws` the caches that event `e` may store into: those with a tile that it writes. `at`:
/// the event's plan, unit and place; `ta`: each cache's tiles, and the event's.
fn event_writers(
    d: &DeploymentData,
    at: (usize, usize, usize),
    e: &EventData,
    cs: &Vec<PagedCacheLayoutData>,
    ta: (&Vec<BufferTiles>, &Access),
    ws: &mut Vec<CacheWriter>,
    steps: &mut u64,
)
    requires
        at.0 < d.plans@.len() && at.0 < d.den().plans.len() && d.den().plans[at.0 as int].frame
            == d.plans@[at.0 as int].frame.den(),
        caches_in(d.plans@[at.0 as int].frame, cs@) && each_listed(
            d.plans@[at.0 as int].frame,
            ta.0@,
            cs@,
        ),
        event_listed(d.plans@[at.0 as int].frame, *ta.1, *e) && event_fits(
            d.plans@[at.0 as int].frame,
            *e,
        ),
        event_there(*d, at.0 as int, (at.1 as int, at.2 as int)) && all_there(
            *d,
            at.0 as int,
            cs@.len() as int,
            old(ws)@,
        ),
    ensures
        grown(old(ws)@, final(ws)@) && all_there(*d, at.0 as int, cs@.len() as int, final(ws)@),
        event_apart(*d, at.0 as int, *e, cs@, final(ws)@, at.1 as int, at.2 as int),
{
    let (q, u, j) = at;
    let ghost f = d.plans@[q as int].frame;
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            q < d.plans@.len() && q < d.den().plans.len() && d.den().plans[q as int].frame
                == d.plans@[q as int].frame.den(),
            f == d.plans@[q as int].frame && caches_in(f, cs@) && each_listed(f, ta.0@, cs@),
            event_listed(f, *ta.1, *e) && event_fits(f, *e),
            i <= cs@.len() && grown(old(ws)@, ws@),
            event_there(*d, q as int, (u as int, j as int)) && all_there(
                *d,
                q as int,
                cs@.len() as int,
                ws@,
            ),
            forall|x: int|
                0 <= x < i && !#[trigger] may_write(ws@, u as int, j as int, x) ==> event_off_cache(
                    d.den(),
                    q as nat,
                    e.den(),
                    cs@[x].den(),
                ),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        assert(buffer_wf(f, c.layout.pool.0 as int)) by {
            reveal(caches_in);
        }
        proof {
            reveal(each_listed);
        }
        count(steps, 1);
        let ghost before = ws@;
        if check_tile_lists_apart(&ta.1.writes, &ta.0[i].0, steps) {
            proof {
                lemma_off(*d, q as int, *e, *ta.1, ta.0@[i as int].0@, *c);
            }
        } else {
            ws.push(CacheWriter { unit: u, event: j, cache: i });
            proof {
                reveal(all_there);
                assert(grown(before, ws@));
                assert(grown(old(ws)@, ws@));
                lemma_named_more(before, ws@);
                assert(ws@[before.len() as int].cache == i);
                assert(may_write(ws@, u as int, j as int, i as int));
                assert forall|x: int|
                    0 <= x < i && !#[trigger] may_write(
                        ws@,
                        u as int,
                        j as int,
                        x,
                    ) implies event_off_cache(d.den(), q as nat, e.den(), cs@[x].den()) by {
                    assert(!may_write(before, u as int, j as int, x));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(event_apart);
    }
}

/// Names in `ws` those of every event of unit `qu.1`. `tt.1` has the tiles of all the caches, so an
/// event that touches none is done at once; `tt.2` has those of each. `false`: the tiles of an
/// event cannot be listed.
fn add_unit_writers(
    d: &DeploymentData,
    qu: (usize, usize),
    cs: &Vec<PagedCacheLayoutData>,
    tt: (&Tiles, &CacheTiles, &Vec<BufferTiles>),
    lists: &EventTiles,
    ws: &mut Vec<CacheWriter>,
    steps: &mut u64,
) -> (r: bool)
    requires
        den_ok(*d, qu.0 as int) && qu.1 < d.plans@[qu.0 as int].units@.len(),
        lists.are_of(d.plans@[qu.0 as int], d.contracts@) && tt.0.nt == tile_count(
            d.plans@[qu.0 as int].frame,
        ),
        caches_in(d.plans@[qu.0 as int].frame, cs@) && tiles_ok(d.plans@[qu.0 as int].frame, *tt.0),
        tt.1.wf(tt.0.nt) && runs_listed(d.plans@[qu.0 as int].frame, tt.1.ts@, cs@) && each_listed(
            d.plans@[qu.0 as int].frame,
            tt.2@,
            cs@,
        ),
        all_there(*d, qu.0 as int, cs@.len() as int, old(ws)@),
    ensures
        grown(old(ws)@, final(ws)@) && all_there(*d, qu.0 as int, cs@.len() as int, final(ws)@),
        r ==> unit_writers(*d, qu.0 as int, qu.1 as int, cs@, final(ws)@),
{
    proof {
        reveal(den_ok);
    }
    let (q, u) = qu;
    let f = &d.plans[q].frame;
    let (at, nk) = (d.plans[q].units[u].contract.0, d.contracts.len());
    assert(at < nk as u64);
    let k = &d.contracts[at as usize];
    proof {
        lemma_den_terms(*d, q as int, u as int, 0);
    }
    let mut j: usize = 0;
    proof {
        reveal(events_apart);
    }
    while j < k.events.len()
        invariant
            q == qu.0 && u == qu.1,
            den_ok(*d, q as int) && q < d.plans@.len(),
            lists.are_of(d.plans@[q as int], d.contracts@) && tt.0.nt == tile_count(*f),
            q < d.den().plans.len() && d.den().plans[q as int].frame
                == d.plans@[q as int].frame.den(),
            *f == d.plans@[q as int].frame && caches_in(*f, cs@) && tiles_ok(*f, *tt.0),
            tt.1.wf(tt.0.nt) && runs_listed(*f, tt.1.ts@, cs@) && each_listed(*f, tt.2@, cs@),
            *k == d.contracts@[at as int] && at == d.plans@[q as int].units@[u as int].contract.0
                && at < d.contracts@.len() && u < d.plans@[q as int].units@.len(),
            j <= k.events@.len() && grown(old(ws)@, ws@) && all_there(
                *d,
                q as int,
                cs@.len() as int,
                ws@,
            ),
            events_apart(*d, (q as int, u as int), k.events@, cs@, ws@, j as int),
        decreases k.events@.len() - j,
    {
        let e = &k.events[j];
        let acc = match lists.get((u, j), Ghost(d.plans@[q as int]), Ghost(d.contracts@)) {
            Some(acc) => acc,
            None => return false,
        };
        let ghost before = ws@;
        if tt.1.misses(&acc.writes, tt.0.nt, steps) {
            proof {
                assert forall|i: int| 0 <= i < cs@.len() implies event_off_cache(
                    d.den(),
                    q as nat,
                    e.den(),
                    (#[trigger] cs@[i]).den(),
                ) by {
                    reveal(caches_in);
                    reveal(runs_listed);
                    lemma_off(*d, q as int, *e, *acc, tt.1.ts@, cs@[i]);
                }
                assert(event_apart(*d, q as int, *e, cs@, ws@, u as int, j as int)) by {
                    reveal(event_apart);
                }
            }
        } else {
            assert(event_there(*d, q as int, (u as int, j as int))) by {
                reveal(event_there);
            }
            let at = (q, u, j);
            event_writers(d, at, e, cs, (tt.2, acc), ws, steps);
            assert(at.0 == q && at.1 == u && at.2 == j);
        }
        proof {
            assert(event_apart(*d, q as int, k.events@[j as int], cs@, ws@, u as int, j as int));
            lemma_one_event_more(*d, (q as int, u as int), k.events@, cs@, (before, ws@), j as int);
        }
        j += 1;
    }
    proof {
        reveal(unit_writers);
        assert forall|x: int, i: int|
            #![trigger may_write(ws@, u as int, x, i)]
            0 <= x < contract_of(d.den(), q as nat, u as int).events.len() && 0 <= i < cs@.len()
                && !may_write(ws@, u as int, x, i) implies event_off_cache(
            d.den(),
            q as nat,
            contract_of(d.den(), q as nat, u as int).events[x],
            cs@[i].den(),
        ) by {
            lemma_den_terms(*d, q as int, u as int, x);
            lemma_off_before(*d, (q as int, u as int), k.events@, cs@, ws@, j as int, (x, i));
        }
    }
    true
}

/// **Which events of plan `q` may store into which caches of `cs`**, unit by unit, event by event.
/// Refused if the plan lacks the buffer of a cache or its tiles cannot be listed: nobody could say
/// then what an event leaves alone.
pub fn cache_writers(
    d: &DeploymentData,
    q: usize,
    cs: &Vec<PagedCacheLayoutData>,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<Vec<CacheWriter>, Refusal>)
    requires
        den_ok(*d, q as int) && lists.are_of(d.plans@[q as int], d.contracts@),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r matches Ok(ws) ==> plan_writers(*d, q as int, cs@, ws@) && all_there(
            *d,
            q as int,
            cs@.len() as int,
            ws@,
        ),
{
    proof {
        reveal(den_ok);
    }
    let p = &d.plans[q];
    let f = &p.frame;
    let t = lists.tiles(Ghost(*p), Ghost(d.contracts@));
    let ts = match cache_tiles(f, t, cs, steps) {
        Ok(ts) => CacheTiles::new(ts, t.nt),
        Err(b) => return Err(cache_refusal(CAUSE_CACHE_TILES, (q, None), b, Vec::new())),
    };
    let runs = runs_of(f, t, cs, steps);
    let mut ws: Vec<CacheWriter> = Vec::new();
    assert(all_there(*d, q as int, cs@.len() as int, ws@)) by {
        reveal(all_there);
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            den_ok(*d, q as int) && *p == d.plans@[q as int] && *f == p.frame,
            lists.are_of(*p, d.contracts@) && t.nt == tile_count(*f),
            caches_in(*f, cs@) && tiles_ok(*f, *t) && ts.wf(t.nt) && runs_listed(*f, ts.ts@, cs@)
                && each_listed(*f, runs@, cs@),
            u <= p.units@.len() && all_there(*d, q as int, cs@.len() as int, ws@),
            forall|x: int| 0 <= x < u ==> #[trigger] unit_writers(*d, q as int, x, cs@, ws@),
        decreases p.units@.len() - u,
    {
        let ghost before = ws@;
        if !add_unit_writers(d, (q, u), cs, (t, &ts, &runs), lists, &mut ws, steps) {
            return Err(cache_refusal(CAUSE_CACHE_TILES, (q, Some(u)), 0, Vec::new()));
        }
        proof {
            assert forall|x: int| 0 <= x < u + 1 implies #[trigger] unit_writers(
                *d,
                q as int,
                x,
                cs@,
                ws@,
            ) by {
                if x < u {
                    assert(unit_writers(*d, q as int, x, cs@, before));
                    lemma_unit_more(*d, q as int, x, cs@, before, ws@);
                }
            }
        }
        u += 1;
    }
    proof {
        reveal(plan_writers);
    }
    Ok(ws)
}

// ---------------------------------------------------------------- A check of each writer
/// Where an event is in its plan: its unit, and its place there.
pub type EventAt = (usize, usize);

/// The plan's frame, as the checks of its events need it.
#[verifier::opaque]
pub(crate) open spec fn at_plan(d: DeploymentData, p: int) -> bool {
    0 <= p < d.plans@.len() && p < d.den().plans.len() && d.den().plans[p].frame
        == d.plans@[p].frame.den()
}

/// An event of a plan that may store into a value.
pub(crate) struct Writer<'a> {
    /// The plan.
    pub(crate) plan: usize,
    /// Where the event is.
    pub(crate) at: EventAt,
    /// The event.
    pub(crate) event: &'a EventData,
    /// The value's cells.
    pub(crate) cells: &'a PagedCacheLayoutData,
    /// Its place among the values asked about.
    pub(crate) value: usize,
}

impl Writer<'_> {
    /// The plan has the event and the buffer of the cells, and the event's views lie in their
    /// buffers.
    #[verifier::opaque]
    pub(crate) open spec fn is_there(self, d: DeploymentData, t: Tiles) -> bool {
        let f = d.plans@[self.plan as int].frame;
        &&& at_plan(d, self.plan as int) && tiles_ok(f, t) && event_fits(f, *self.event)
            && buffer_wf(f, self.cells.layout.pool.0 as int)
        &&& self.event.den() == contract_of(
            d.den(),
            self.plan as nat,
            self.at.0 as int,
        ).events[self.at.1 as int]
    }
}

/// What a check asks of the events that may store into its values.
pub(crate) trait AsksWriters {
    /// Event `o` of plan `p` is as the check asks, for value `i` with the cells `c`.
    spec fn right(
        &self,
        d: Deployment,
        p: int,
        o: (int, int),
        c: PagedCacheLayoutData,
        i: int,
    ) -> bool;

    /// Value `i` with these cells is one of the check's.
    spec fn has(&self, c: PagedCacheLayoutData, i: int) -> bool;

    /// An event that stores nothing in the value's buffer is.
    proof fn lemma_off(&self, d: Deployment, p: int, o: (int, int), c: PagedCacheLayoutData, i: int)
        requires
            event_off_cache(d, p as nat, contract_of(d, p as nat, o.0).events[o.1], c.den()),
        ensures
            self.right(d, p, o, c, i),
    ;

    /// `right`, decided of one that may.
    fn check(&self, d: &DeploymentData, w: &Writer<'_>, t: &Tiles, steps: &mut u64) -> (r: bool)
        requires
            w.is_there(*d, *t) && w.plan < d.plans@.len() && self.has(*w.cells, w.value as int),
        ensures
            r ==> self.right(
                d.den(),
                w.plan as int,
                (w.at.0 as int, w.at.1 as int),
                *w.cells,
                w.value as int,
            ),
    ;
}

/// Every event of plan `p` is as `k` asks for value `i`.
#[verifier::opaque]
pub(crate) open spec fn each_right<K: AsksWriters>(
    k: K,
    d: Deployment,
    p: int,
    c: PagedCacheLayoutData,
    i: int,
) -> bool {
    forall|u: int, j: int|
        0 <= u < d.plans[p].units.len() && 0 <= j < contract_of(d, p as nat, u).events.len()
            ==> #[trigger] k.right(d, p, (u, j), c, i)
}

/// Entry `m` of the list has been asked.
spec fn asked<K: AsksWriters>(
    k: K,
    d: Deployment,
    p: int,
    cs: Seq<PagedCacheLayoutData>,
    w: CacheWriter,
) -> bool {
    w.cache < cs.len() && k.right(
        d,
        p,
        (w.unit as int, w.event as int),
        cs[w.cache as int],
        w.cache as int,
    )
}

/// The plan's events for value `i`: those that the list names were asked, the others store nothing
/// there.
proof fn lemma_each_right<K: AsksWriters>(
    k: K,
    d: DeploymentData,
    p: int,
    cs: Seq<PagedCacheLayoutData>,
    ws: Seq<CacheWriter>,
    i: int,
)
    requires
        0 <= p < d.plans@.len() && 0 <= i < cs.len() && plan_writers(d, p, cs, ws),
        forall|m: int| 0 <= m < ws.len() ==> asked(k, d.den(), p, cs, #[trigger] ws[m]),
    ensures
        each_right(k, d.den(), p, cs[i], i),
{
    let dn = d.den();
    assert(dn.plans[p].units.len() == d.plans@[p].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert forall|u: int, j: int|
        0 <= u < dn.plans[p].units.len() && 0 <= j < contract_of(
            dn,
            p as nat,
            u,
        ).events.len() implies #[trigger] k.right(dn, p, (u, j), cs[i], i) by {
        if may_write(ws, u, j, i) {
            let m = lemma_writer_at(ws, u, j, i);
            assert(asked(k, dn, p, cs, ws[m]));
        } else {
            lemma_off_cache(d, p, cs, ws, u, j, i);
            k.lemma_off(dn, p, (u, j), cs[i], i);
        }
    }
    reveal(each_right);
}

/// Why a walk stops.
pub(crate) enum WriterFault {
    /// The plan has not all the buffers, or its tiles cannot be listed.
    Plan(Refusal),
    /// This event is not as the check asks, for the value at this place.
    Event(EventAt, usize),
}

/// The event, if it is one.
pub(crate) fn faulty_event(x: WriterFault) -> (r: Option<EventAt>) {
    match x {
        WriterFault::Plan(_) => None,
        WriterFault::Event(at, _) => Some(at),
    }
}

/// **Every event of plan `p` is as `k` asks, for each value of `cs`**: each that may store there is
/// asked.
pub(crate) fn check_writers<K: AsksWriters>(
    k: &K,
    d: &DeploymentData,
    p: usize,
    cs: &Vec<PagedCacheLayoutData>,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), WriterFault>)
    requires
        den_ok(*d, p as int) && lists.are_of(d.plans@[p as int], d.contracts@),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf() && k.has(cs@[i], i),
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < cs@.len() ==> each_right(*k, d.den(), p as int, #[trigger] cs@[i], i),
{
    proof {
        reveal(den_ok);
        reveal(tiles_ok);
        assert(at_plan(*d, p as int)) by {
            reveal(at_plan);
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
    }
    let ws = match cache_writers(d, p, cs, lists, steps) {
        Ok(ws) => ws,
        Err(x) => return Err(WriterFault::Plan(x)),
    };
    let (us, f) = (&d.plans[p].units, &d.plans[p].frame);
    let t = lists.tiles(Ghost(d.plans@[p as int]), Ghost(d.contracts@));
    let mut m: usize = 0;
    while m < ws.len()
        invariant
            den_ok(*d, p as int) && at_plan(*d, p as int) && p < d.plans@.len() && *f
                == d.plans@[p as int].frame && *us == d.plans@[p as int].units && tiles_ok(*f, *t),
            forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf() && k.has(cs@[i], i),
            m <= ws@.len() && forall|x: int|
                0 <= x < m ==> asked(*k, d.den(), p as int, cs@, #[trigger] ws@[x]),
            all_there(*d, p as int, cs@.len() as int, ws@),
        decreases ws@.len() - m,
    {
        let w = &ws[m];
        let at = (w.unit, w.event);
        proof {
            reveal(all_there);
            assert(event_there(
                *d,
                p as int,
                (ws@[m as int].unit as int, ws@[m as int].event as int),
            ));
            reveal(event_there);
        }
        let (n, nk) = (us[w.unit].contract.0, d.contracts.len());
        assert(n < nk as u64);
        let (es, c) = (&d.contracts[n as usize].events, &cs[w.cache]);
        let b = c.layout.pool.0;
        if b >= f.buffers.len() as u64 || !buffer_ok(f, b as usize) {
            return Err(WriterFault::Event(at, w.cache));
        }
        let x = Writer { plan: p, at, event: &es[w.event], cells: c, value: w.cache };
        proof {
            lemma_den_terms(*d, p as int, w.unit as int, w.event as int);
            assert(cs@[w.cache as int].wf() && k.has(*x.cells, x.value as int));
            assert(x.event.den() == contract_of(
                d.den(),
                p as nat,
                w.unit as int,
            ).events[w.event as int]);
            reveal(Writer::is_there);
        }
        if !k.check(d, &x, t, steps) {
            return Err(WriterFault::Event(at, w.cache));
        }
        m += 1;
    }
    proof {
        assert forall|i: int| 0 <= i < cs@.len() implies each_right(
            *k,
            d.den(),
            p as int,
            #[trigger] cs@[i],
            i,
        ) by {
            lemma_each_right(*k, *d, p as int, cs@, ws@, i);
        }
    }
    Ok(())
}

} // verus!

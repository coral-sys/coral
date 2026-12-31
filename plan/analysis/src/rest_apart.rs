//! **What an event consults beside its cells in one buffer lies in other tiles**
//! (`event_rest_apart`): the cells of its other reads, the index words of every view, and the words
//! of its integer facts.
//!
//! The rule about two concurrent calls reads all that a contract consults. What an event loads of a
//! page pool is told by its views on the pool (`coral-plan-dataflow`, `pool_reads`); this says that
//! nothing else of it is there. By tiles, as the order check has it: a buffer that shares a tile
//! with the pool counts as the pool, also where the bytes lie apart. Each view and each fact is
//! asked by itself, with a list of its own.
//!
//! **What it leaves out**: the bytes that the event's writes may store. Of a pool they are told row
//! by row (`kept_cache_writes` in `coral-plan-dataflow`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::inside::view_fits_pre;
use crate::int_pass::*;
use crate::lists::*;
#[cfg(verus_keep_ghost)]
use crate::order::has;
use crate::reach_sound::*;
use crate::tiles::*;
use crate::touch::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::place::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// Every cell of the view is of buffer `b`.
#[verifier::opaque]
pub open spec fn cells_all_in(v: ViewData, b: BufferIx) -> bool {
    forall|k: int| 0 <= k < v.cells@.len() ==> (#[trigger] v.cells@[k]).buffer.0 == b.0
}

/// The read has its cells in buffer `b` and its index words in tiles apart from `run`, or it lies
/// in such tiles whole.
#[verifier::opaque]
pub open spec fn read_apart(f: FrameData, v: ViewData, run: Seq<usize>, b: BufferIx) -> bool {
    exists|ts: Seq<usize>| #[trigger]
        apart(ts, run) && (read_listed(f, ts, v) || index_listed(f, ts, v) && cells_all_in(v, b))
}

/// The index words of the view lie in tiles apart from `run`.
#[verifier::opaque]
pub open spec fn words_apart(f: FrameData, v: ViewData, run: Seq<usize>) -> bool {
    exists|ts: Seq<usize>| #[trigger] apart(ts, run) && index_listed(f, ts, v)
}

/// The words that the integer fact loads lie in tiles apart from `run`.
#[verifier::opaque]
pub open spec fn fact_apart(f: FrameData, a: AssertData, run: Seq<usize>) -> bool {
    exists|ts: Seq<usize>| #[trigger] apart(ts, run) && assert_listed(f, ts, a)
}

/// **All that the event consults, but for cells in buffer `b` and for what it writes, lies in tiles
/// apart from `run`.**
#[verifier::opaque]
pub open spec fn event_rest_apart(
    f: FrameData,
    e: EventData,
    run: Seq<usize>,
    b: BufferIx,
) -> bool {
    &&& event_fits(f, e)
    &&& forall|k: int| 0 <= k < e.reads@.len() ==> read_apart(f, #[trigger] e.reads@[k], run, b)
    &&& forall|k: int| 0 <= k < e.writes@.len() ==> words_apart(f, #[trigger] e.writes@[k], run)
    &&& forall|k: int| 0 <= k < e.int_pre@.len() ==> fact_apart(f, #[trigger] e.int_pre@[k], run)
    &&& forall|k: int| 0 <= k < e.int_post@.len() ==> fact_apart(f, #[trigger] e.int_post@[k], run)
}

// ---------------------------------------------------------------- What it gives
/// Point `pt` of read `k` has its cells in buffer `b` and loads byte `x` by them.
// verus-lint: allow(no-new-open-spec): the core's words for the cells of one point
pub open spec fn loads_in(
    m: Mem,
    args: Args,
    reads: Seq<ViewData>,
    b: BufferIx,
    k: int,
    pt: Point,
    x: Addr,
) -> bool {
    0 <= k < reads.len() && cells_all_in(reads[k], b) && point_ok(m, args, reads[k].den(), pt)
        && cells_bytes(m, args, pt, reads[k].den().cells).contains(x)
}

/// What stands beside an event: its plan, its arguments, and the buffer with a list of its tiles.
pub ghost struct AroundEvent {
    /// The deployment.
    pub d: Deployment,
    /// The plan.
    pub q: nat,
    /// The arguments.
    pub args: Args,
    /// The plan's frame.
    pub f: FrameData,
    /// The buffer.
    pub b: BufferIx,
    /// A list of its tiles.
    pub run: Seq<usize>,
}

impl AroundEvent {
    /// The arguments fit the plan, and byte `x` is one of the buffer.
    // verus-lint: allow(no-new-open-spec): four facts of one place
    pub open spec fn has(self, x: Addr) -> bool {
        &&& args_ok(self.d, self.q, self.args) && self.d.plans[self.q as int].frame == self.f.den()
        &&& self.b.0 < self.f.buffers@.len() && run_listed(self.f, self.run, self.b.0 as int)
        &&& buffer_bytes(self.args, self.f.den(), BufferId(self.b.0 as nat)).contains(x)
    }
}

/// A byte of the buffer lies in no tile of a list that is apart from the buffer's.
proof fn lemma_not_in_run(o: AroundEvent, ts: Seq<usize>, x: Addr)
    requires
        o.has(x) && apart(ts, o.run),
    ensures
        !in_run(o.args, o.f, ts, x) && ready(o.args, o.f),
{
    crate::inside::lemma_frame_params(o.d, o.q, o.args, o.f);
    assert(ready(o.args, o.f)) by {
        reveal(ready);
    }
    assert(in_run(o.args, o.f, o.run, x)) by {
        reveal(in_run);
        assert(run_listed(o.f, o.run, o.b.0 as int));
    }
    lemma_lists_apart(o.d, o.q, o.args, o.f, ts, o.run, x);
}

/// A byte of the buffer that a read loads is one of its cells there: `pt` is a point whose cells
/// have it.
proof fn lemma_read_rest(o: AroundEvent, m: Mem, e: EventData, k: int, x: Addr) -> (pt: Point)
    requires
        o.has(x) && event_rest_apart(o.f, e, o.run, o.b) && ints_hold(e.den().int_pre, m, o.args),
        0 <= k < e.reads@.len() && view_footprint(m, o.args, e.reads@[k].den()).contains(x),
    ensures
        loads_in(m, o.args, e.reads@, o.b, k, pt, x),
{
    reveal(event_rest_apart);
    let (v, args) = (e.reads@[k], o.args);
    assert(read_apart(o.f, v, o.run, o.b));
    reveal(read_apart);
    let ts = choose|ts: Seq<usize>| #[trigger]
        apart(ts, o.run) && (read_listed(o.f, ts, v) || index_listed(o.f, ts, v) && cells_all_in(
            v,
            o.b,
        ));
    lemma_not_in_run(o, ts, x);
    assert(view_fits_pre(o.f, v, e.int_pre@)) by {
        reveal(event_fits);
    }
    assert(e.den().int_pre == asserts_den(e.int_pre@)) by {
        reveal(EventData::den);
    }
    if read_listed(o.f, ts, v) {
        lemma_read_view_pre(m, args, o.f, ts, v, e.int_pre@, x);
    }
    let w = v.den();
    if view_index_words(args, w).contains(x) {
        lemma_view_words_pre(args, o.f, ts, v, e.int_pre@, x);
    }
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, w.rank, w.bounds) && (guards_reads(args, pt, w.guards).contains(x)
            || cells_reads(args, pt, w.cells).contains(x) || cells_reads(
            args,
            pt,
            w.write_units,
        ).contains(x) || (guards_hold(m, args, pt, w.guards) && cells_bytes(
            m,
            args,
            pt,
            w.cells,
        ).contains(x)));
    assert(!guards_reads(args, pt, w.guards).contains(x) && !cells_reads(
        args,
        pt,
        w.cells,
    ).contains(x) && !cells_reads(args, pt, w.write_units).contains(x));
    pt
}

/// No byte of the buffer is in a word that a fact of the list loads.
proof fn lemma_facts_rest(o: AroundEvent, m: Mem, s: Seq<AssertData>, x: Addr)
    requires
        o.has(x),
        forall|k: int|
            0 <= k < s.len() ==> assert_fits(o.f, #[trigger] s[k]) && fact_apart(o.f, s[k], o.run),
    ensures
        !asserts_footprint(m, o.args, asserts_den(s)).contains(x),
{
    if asserts_footprint(m, o.args, asserts_den(s)).contains(x) {
        let k = choose|k: int|
            0 <= k < asserts_den(s).len() && #[trigger] footprint(
                m,
                o.args,
                asserts_den(s)[k],
            ).contains(x);
        assert(asserts_den(s)[k] == s[k].den());
        assert(assert_fits(o.f, s[k]) && fact_apart(o.f, s[k], o.run));
        reveal(fact_apart);
        let ts = choose|ts: Seq<usize>| #[trigger] apart(ts, o.run) && assert_listed(o.f, ts, s[k]);
        lemma_not_in_run(o, ts, x);
        lemma_assert_bytes(m, o.args, o.f, ts, s[k], x);
    }
}

/// **A byte of the buffer that the event consults is one of a cell that a read of it loads there,
/// or one that it may store.** `m` and `m1`: the memories where the event starts and ends.
pub proof fn lemma_rest_apart(o: AroundEvent, m: (Mem, Mem), e: EventData, x: Addr) -> (r: Option<
    (int, Point),
>)
    requires
        o.has(x) && event_rest_apart(o.f, e, o.run, o.b) && ints_hold(e.den().int_pre, m.0, o.args),
        ({
            let c = e.den();
            views_footprint(m.0, o.args, c.reads).union(
                views_write_bytes(m.0, o.args, c.writes),
            ).union(views_index_words(o.args, c.writes)).union(
                asserts_footprint(m.0, o.args, c.int_pre),
            ).union(asserts_footprint(m.1, o.args, c.int_post)).contains(x)
        }),
    ensures
        match r {
            Some(k) => loads_in(m.0, o.args, e.reads@, o.b, k.0, k.1, x),
            None => views_write_bytes(m.0, o.args, e.den().writes).contains(x),
        },
{
    let (c, args) = (e.den(), o.args);
    assert(c.reads == views_den(e.reads@) && c.writes == views_den(e.writes@) && c.int_pre
        == asserts_den(e.int_pre@) && c.int_post == asserts_den(e.int_post@)) by {
        reveal(EventData::den);
    }
    assert(event_fits(o.f, e) && (forall|k: int|
        0 <= k < e.int_pre@.len() ==> assert_fits(o.f, #[trigger] e.int_pre@[k]) && fact_apart(
            o.f,
            e.int_pre@[k],
            o.run,
        )) && (forall|k: int|
        0 <= k < e.int_post@.len() ==> assert_fits(o.f, #[trigger] e.int_post@[k]) && fact_apart(
            o.f,
            e.int_post@[k],
            o.run,
        ))) by {
        reveal(event_rest_apart);
        reveal(event_fits);
    }
    lemma_facts_rest(o, m.0, e.int_pre@, x);
    lemma_facts_rest(o, m.1, e.int_post@, x);
    if views_write_bytes(m.0, args, c.writes).contains(x) {
        return None;
    }
    if views_index_words(args, c.writes).contains(x) {
        let k = choose|k: int|
            0 <= k < c.writes.len() && #[trigger] view_index_words(args, c.writes[k]).contains(x);
        let v = e.writes@[k];
        assert(c.writes[k] == v.den());
        assert(words_apart(o.f, v, o.run) && view_fits_pre(o.f, v, e.int_pre@)) by {
            reveal(event_rest_apart);
            reveal(event_fits);
        }
        reveal(words_apart);
        let ts = choose|ts: Seq<usize>| #[trigger] apart(ts, o.run) && index_listed(o.f, ts, v);
        lemma_not_in_run(o, ts, x);
        lemma_view_words_pre(args, o.f, ts, v, e.int_pre@, x);
    }
    let k = choose|k: int|
        0 <= k < c.reads.len() && #[trigger] view_footprint(m.0, args, c.reads[k]).contains(x);
    assert(c.reads[k] == e.reads@[k].den());
    let pt = lemma_read_rest(o, m.0, e, k, x);
    Some((k, pt))
}

// ---------------------------------------------------------------- Whose tiles they are
/// The mark of a tile that no buffer asked for has.
pub const NOBODY: u64 = u64::MAX;

/// Each tile of `run` is marked as buffer `b`'s.
#[verifier::opaque]
pub open spec fn marked(ms: Seq<u64>, run: Seq<usize>, b: BufferIx) -> bool {
    b.0 != NOBODY && forall|k: int|
        0 <= k < run.len() ==> (#[trigger] run[k]) < ms.len() && ms[run[k] as int] == b.0
}

/// Every tile of buffer `b` is marked as the buffer's.
#[verifier::opaque]
pub open spec fn buffer_marked(f: FrameData, ms: Seq<u64>, b: BufferIx) -> bool {
    b.0 < f.buffers@.len() && exists|run: Seq<usize>| #[trigger]
        run_listed(f, run, b.0 as int) && marked(ms, run, b)
}

/// Marks the tiles of `run` as buffer `b`'s. `false`: one of them is another's.
fn mark_run(ms: &mut Vec<u64>, run: &Vec<usize>, b: BufferIx) -> (ok: bool)
    requires
        b.0 != NOBODY && tiles_below(run@, old(ms)@.len() as int),
    ensures
        final(ms)@.len() == old(ms)@.len(),
        ok ==> marked(final(ms)@, run@, b),
        ok ==> forall|r: Seq<usize>, c: BufferIx| #[trigger]
            marked(old(ms)@, r, c) ==> marked(final(ms)@, r, c),
{
    proof {
        reveal(tiles_below);
        reveal(marked);
    }
    let mut k: usize = 0;
    while k < run.len()
        invariant
            k <= run@.len() && b.0 != NOBODY && ms@.len() == old(ms)@.len(),
            forall|j: int| 0 <= j < run@.len() ==> #[trigger] run@[j] < ms@.len(),
            forall|j: int| 0 <= j < k ==> ms@[(#[trigger] run@[j]) as int] == b.0,
            forall|x: int|
                0 <= x < ms@.len() && old(ms)@[x] != NOBODY ==> #[trigger] ms@[x] == old(ms)@[x],
        decreases run@.len() - k,
    {
        let x = run[k];
        if ms[x] != NOBODY && ms[x] != b.0 {
            return false;
        }
        ms.set(x, b.0);
        k += 1;
    }
    true
}

/// **Marks the tiles of every buffer of `bs`.** `None`: a buffer does not lie in its allocation, or
/// two of them share a tile.
pub fn mark_buffers(f: &FrameData, t: &Tiles, bs: &Vec<BufferIx>, steps: &mut u64) -> (r: Option<
    Vec<u64>,
>)
    requires
        tiles_ok(*f, *t),
    ensures
        r matches Some(ms) ==> forall|i: int|
            0 <= i < bs@.len() ==> buffer_marked(*f, ms@, #[trigger] bs@[i]),
{
    let mut ms: Vec<u64> = Vec::with_capacity(t.nt);
    while ms.len() < t.nt
        invariant
            ms@.len() <= t.nt,
        decreases t.nt - ms@.len(),
    {
        ms.push(NOBODY);
    }
    let mut i: usize = 0;
    while i < bs.len()
        invariant
            tiles_ok(*f, *t) && ms@.len() == t.nt && i <= bs@.len(),
            forall|k: int| 0 <= k < i ==> buffer_marked(*f, ms@, #[trigger] bs@[k]),
        decreases bs@.len() - i,
    {
        let b = bs[i];
        // The number of buffers is a machine word and bounds the buffer's, so the cast keeps it.
        let nb = f.buffers.len();
        if b.0 >= nb as u64 || !buffer_ok(f, b.0 as usize) {
            return None;
        }
        let mut run: Vec<usize> = Vec::new();
        proof {
            reveal(tiles_ok);
            reveal(tiles_below);
            reveal(buffer_marked);
        }
        list_run(f, &t.bases, t.nt, b.0 as usize, &mut run, steps);
        if !mark_run(&mut ms, &run, b) {
            return None;
        }
        i += 1;
    }
    Some(ms)
}

// ---------------------------------------------------------------- Deciding it
/// No tile of `ts` is marked, except as the buffer `own`'s: the list is apart from the tiles of
/// every other marked buffer.
fn check_unmarked(ts: &Vec<usize>, ms: &Vec<u64>, own: Option<u64>) -> (ok: bool)
    ensures
        ok ==> forall|run: Seq<usize>, b: BufferIx| #[trigger]
            marked(ms@, run, b) && own != Some(b.0) ==> apart(ts@, run),
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|a: int|
                0 <= a < i ==> (#[trigger] ts@[a]) < ms@.len() && (ms@[ts@[a] as int] == NOBODY
                    || own == Some(ms@[ts@[a] as int])),
        decreases ts@.len() - i,
    {
        if ts[i] >= ms.len() {
            return false;
        }
        let m = ms[ts[i]];
        let fine = m == NOBODY || match own {
            Some(o) => o == m,
            None => false,
        };
        if !fine {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(apart);
        reveal(marked);
    }
    true
}

/// The buffer that every cell of the view is of. `None`: there is none.
fn buffer_of_all(v: &ViewData) -> (r: Option<u64>)
    ensures
        r matches Some(b) ==> cells_all_in(*v, BufferIx(b)),
{
    if v.cells.is_empty() {
        return None;
    }
    let b = v.cells[0].buffer.0;
    let mut k: usize = 0;
    while k < v.cells.len()
        invariant
            k <= v.cells@.len(),
            forall|j: int| 0 <= j < k ==> (#[trigger] v.cells@[j]).buffer.0 == b,
        decreases v.cells@.len() - k,
    {
        if v.cells[k].buffer.0 != b {
            return None;
        }
        k += 1;
    }
    proof {
        reveal(cells_all_in);
    }
    Some(b)
}

/// `words_apart` from the tiles of every marked buffer, decided.
fn check_words_unmarked(
    f: &FrameData,
    t: &Tiles,
    v: &ViewData,
    ms: &Vec<u64>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
    ensures
        ok ==> forall|run: Seq<usize>, b: BufferIx| #[trigger]
            marked(ms@, run, b) ==> words_apart(*f, *v, run),
{
    let mut ts: Vec<usize> = Vec::new();
    proof {
        reveal(tiles_below);
        reveal(words_apart);
    }
    list_index(f, t, v, &mut ts, steps) && check_unmarked(&ts, ms, None)
}

/// `read_apart` from the tiles of every marked buffer, decided.
fn check_read_unmarked(
    f: &FrameData,
    t: &Tiles,
    v: &ViewData,
    ms: &Vec<u64>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
    ensures
        ok ==> forall|run: Seq<usize>, b: BufferIx| #[trigger]
            marked(ms@, run, b) ==> read_apart(*f, *v, run, b),
{
    let own = buffer_of_all(v);
    let mut k: usize = 0;
    while k < v.cells.len()
        invariant
            k <= v.cells@.len(),
            forall|j: int| 0 <= j < k ==> buffer_wf(*f, (#[trigger] v.cells@[j]).buffer.0 as int),
        decreases v.cells@.len() - k,
    {
        // The length, a machine word, bounds the buffer's number, so the cast keeps it.
        let (b, nb) = (v.cells[k].buffer.0, f.buffers.len());
        if b >= nb as u64 || !buffer_ok(f, b as usize) {
            return false;
        }
        k += 1;
    }
    let (mut ts, mut cs): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    proof {
        reveal(tiles_below);
    }
    if !list_index(f, t, v, &mut ts, steps) || !check_unmarked(&ts, ms, None) {
        return false;
    }
    list_cells(f, t, &v.cells, &mut cs, steps);
    if !check_unmarked(&cs, ms, own) {
        return false;
    }
    proof {
        assert forall|run: Seq<usize>, b: BufferIx| #[trigger]
            marked(ms@, run, b) implies read_apart(*f, *v, run, b) by {
            reveal(read_apart);
            assert(apart(ts@, run));
            if own == Some(b.0) {
                assert(BufferIx(b.0) == b);
            } else {
                lemma_two_lists(*f, *v, ts@, cs@, run);
            }
        }
    }
    true
}

/// Index words by one list and cells by another, both apart from `run`: one list for both.
proof fn lemma_two_lists(f: FrameData, v: ViewData, ts: Seq<usize>, cs: Seq<usize>, run: Seq<usize>)
    requires
        apart(ts, run) && apart(cs, run) && index_listed(f, ts, v) && cells_listed(f, cs, v.cells@),
    ensures
        apart(ts + cs, run) && read_listed(f, ts + cs, v),
{
    let all = ts + cs;
    assert(apart(all, run)) by {
        reveal(apart);
        assert forall|i: int, k: int|
            0 <= i < all.len() && 0 <= k < run.len() implies #[trigger] all[i]
            != #[trigger] run[k] by {
            if i < ts.len() {
                assert(all[i] == ts[i]);
            } else {
                assert(all[i] == cs[i - ts.len()]);
            }
        }
    }
    assert forall|b: int|
        run_listed(f, ts, b) || run_listed(f, cs, b) implies #[trigger] run_listed(f, all, b) by {
        reveal(run_listed);
        assert forall|k: int|
            f.buffers@[b].first <= k < f.buffers@[b].first + f.buffers@[b].count implies has(
            all,
            #[trigger] tile_no(f, b, k),
        ) by {
            reveal(has);
            if run_listed(f, ts, b) {
                assert(has(ts, tile_no(f, b, k)));
                let i = choose|i: int| 0 <= i < ts.len() && #[trigger] ts[i] == tile_no(f, b, k);
                assert(all[i] == ts[i]);
            } else {
                assert(has(cs, tile_no(f, b, k)));
                let i = choose|i: int| 0 <= i < cs.len() && #[trigger] cs[i] == tile_no(f, b, k);
                assert(all[ts.len() + i] == cs[i]);
            }
        }
    }
    assert(index_listed(f, all, v)) by {
        reveal(affines_listed);
        reveal(offsets_listed);
        reveal(words_listed);
    }
    assert(cells_listed(f, all, v.cells@)) by {
        reveal(cells_listed);
    }
}

/// `fact_apart` from the tiles of every marked buffer, decided for each fact.
fn check_facts_unmarked(
    f: &FrameData,
    t: &Tiles,
    s: &Vec<AssertData>,
    ms: &Vec<u64>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
    ensures
        ok ==> forall|run: Seq<usize>, b: BufferIx, k: int|
            0 <= k < s@.len() && #[trigger] marked(ms@, run, b) ==> fact_apart(
                *f,
                #[trigger] s@[k],
                run,
            ),
{
    let mut k: usize = 0;
    while k < s.len()
        invariant
            tiles_ok(*f, *t) && k <= s@.len(),
            forall|run: Seq<usize>, b: BufferIx, j: int|
                0 <= j < k && #[trigger] marked(ms@, run, b) ==> fact_apart(
                    *f,
                    #[trigger] s@[j],
                    run,
                ),
        decreases s@.len() - k,
    {
        let mut ts: Vec<usize> = Vec::new();
        proof {
            reveal(tiles_below);
        }
        if !list_assert(f, t, &s[k], &mut ts, steps) || !check_unmarked(&ts, ms, None) {
            return false;
        }
        proof {
            reveal(fact_apart);
        }
        k += 1;
    }
    true
}

/// **`event_rest_apart` for every marked buffer at once**, decided. `ms`: whose each tile is, as
/// `mark_buffers` says. The event's lists are made once, whatever the number of buffers.
pub fn check_event_rest_apart(
    f: &FrameData,
    t: &Tiles,
    e: &EventData,
    ms: &Vec<u64>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
    ensures
        ok ==> forall|run: Seq<usize>, b: BufferIx| #[trigger]
            marked(ms@, run, b) ==> event_rest_apart(*f, *e, run, b),
{
    if event_lists(f, t, e, steps).is_none() {
        return false;
    }
    let mut k: usize = 0;
    while k < e.reads.len()
        invariant
            tiles_ok(*f, *t) && k <= e.reads@.len(),
            forall|run: Seq<usize>, b: BufferIx, j: int|
                0 <= j < k && #[trigger] marked(ms@, run, b) ==> read_apart(
                    *f,
                    #[trigger] e.reads@[j],
                    run,
                    b,
                ),
        decreases e.reads@.len() - k,
    {
        if !check_read_unmarked(f, t, &e.reads[k], ms, steps) {
            return false;
        }
        k += 1;
    }
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            tiles_ok(*f, *t) && k <= e.writes@.len(),
            forall|run: Seq<usize>, b: BufferIx, j: int|
                0 <= j < k && #[trigger] marked(ms@, run, b) ==> words_apart(
                    *f,
                    #[trigger] e.writes@[j],
                    run,
                ),
        decreases e.writes@.len() - k,
    {
        if !check_words_unmarked(f, t, &e.writes[k], ms, steps) {
            return false;
        }
        k += 1;
    }
    let ok = check_facts_unmarked(f, t, &e.int_pre, ms, steps) && check_facts_unmarked(
        f,
        t,
        &e.int_post,
        ms,
        steps,
    );
    proof {
        reveal(event_rest_apart);
    }
    ok
}

} // verus!

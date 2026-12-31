//! **Two events with no tile in common share no byte that one of them writes**
//! (`lemma_no_shared_tile`): the core orders two launches of one card only when they meet by a
//! tile, by a fact or as collectives (`events_meet`), so the pairs that it leaves alone must be
//! harmless, and this says so.
//!
//! The core's word names the buffers that an event accesses; the check's lists name tiles, and may
//! name more than the event needs. So a list is cut to the tiles of the event's own buffers
//! (`tiles_in`). It still names all that the event touches (`lemma_own_names_all`), so the bytes
//! are in it, and two cut lists have a common tile only where two of the buffers do
//! (`lemma_own_apart`).
#[cfg(verus_keep_ghost)]
use crate::int_pass::apart;
#[cfg(verus_keep_ghost)]
use crate::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use crate::order::has;
#[cfg(verus_keep_ghost)]
use crate::reach_sound::lemma_lists_apart;
use crate::tiles::*;
use crate::touch::*;
use coral_plan_ir::data::*;
use coral_plan_ir::place::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- A list cut to some buffers
/// Some buffers of a plan, as the core names them.
pub type Buffers = spec_fn(BufferId) -> bool;

/// Tile `t` is one of a buffer of `of`.
#[verifier::opaque]
pub open spec fn tile_of(f: FrameData, of: Buffers, t: int) -> bool {
    exists|b: BufferId, k: int| #[trigger]
        of(b) && f.buffers@[b.0 as int].first <= k < f.buffers@[b.0 as int].first
            + f.buffers@[b.0 as int].count && t == #[trigger] tile_no(f, b.0 as int, k)
}

/// The question that a list is cut by.
// verus-lint: allow(no-new-open-spec): tile_of as a test of a list's numbers
pub open spec fn keeps_tile(f: FrameData, of: Buffers) -> spec_fn(usize) -> bool {
    |t: usize| tile_of(f, of, t as int)
}

/// The tiles of `ts` that are of a buffer of `of`.
#[verifier::opaque]
pub open spec fn tiles_in(f: FrameData, of: Buffers, ts: Seq<usize>) -> Seq<usize> {
    ts.filter(keeps_tile(f, of))
}

/// The buffers that event `e` accesses.
// verus-lint: allow(no-new-open-spec): the core's event_accesses as a set of buffers
pub open spec fn accessed(e: AtomicEvent) -> Buffers {
    |b: BufferId| event_accesses(e, b)
}

/// The buffers that event `e` stores into.
// verus-lint: allow(no-new-open-spec): the core's event_writes_buffer as a set of buffers
pub open spec fn written(e: AtomicEvent) -> Buffers {
    |b: BufferId| event_writes_buffer(e, b)
}

/// The buffers that a fact reads a word of.
// verus-lint: allow(no-new-open-spec): the core's fact_loads as a set of buffers
pub open spec fn loaded(a: MemAssert) -> Buffers {
    |b: BufferId| fact_loads(a, b)
}

/// A buffer of `of` that the list names whole is named whole by the cut list.
proof fn lemma_own_run(f: FrameData, of: Buffers, ts: Seq<usize>, b: BufferId)
    requires
        of(b),
        run_listed(f, ts, b.0 as int),
    ensures
        run_listed(f, tiles_in(f, of, ts), b.0 as int),
{
    reveal(run_listed);
    reveal(has);
    reveal(tiles_in);
    let i = b.0 as int;
    let p = keeps_tile(f, of);
    assert forall|k: int|
        f.buffers@[i].first <= k < f.buffers@[i].first + f.buffers@[i].count implies has(
        tiles_in(f, of, ts),
        #[trigger] tile_no(f, i, k),
    ) by {
        assert(has(ts, tile_no(f, i, k)));
        let n = choose|n: int| 0 <= n < ts.len() && #[trigger] ts[n] == tile_no(f, i, k);
        assert(tile_of(f, of, ts[n] as int)) by {
            reveal(tile_of);
            assert(of(b) && ts[n] == tile_no(f, b.0 as int, k));
        }
        assert(p(ts[n]));
        ts.lemma_filter_contains(p, n);
        assert(ts.filter(p).contains(ts[n]));
        let m = choose|m: int| 0 <= m < ts.filter(p).len() && ts.filter(p)[m] == ts[n];
        assert(tiles_in(f, of, ts)[m] == tile_no(f, i, k));
    }
}

proof fn lemma_own_words(f: FrameData, of: Buffers, ts: Seq<usize>, a: AffineData)
    requires
        words_listed(f, ts, a),
        forall|b: BufferId| #[trigger] affine_uses_buffer(a.den(), b) ==> of(b),
    ensures
        words_listed(f, tiles_in(f, of, ts), a),
{
    reveal(words_listed);
    assert forall|k: int| 0 <= k < a.words@.len() implies run_listed(
        f,
        tiles_in(f, of, ts),
        (#[trigger] a.words@[k]).1.buffer.0 as int,
    ) by {
        let b = BufferId(a.words@[k].1.buffer.0 as nat);
        assert(a.den().words[k].1.buffer == b);
        assert(affine_uses_buffer(a.den(), b));
        lemma_own_run(f, of, ts, b);
    }
}

proof fn lemma_own_affines(f: FrameData, of: Buffers, ts: Seq<usize>, gs: Seq<AffineData>)
    requires
        affines_listed(f, ts, gs),
        forall|k: int, b: BufferId|
            0 <= k < gs.len() && #[trigger] affine_uses_buffer(affines_den(gs)[k], b) ==> of(b),
    ensures
        affines_listed(f, tiles_in(f, of, ts), gs),
{
    reveal(affines_listed);
    assert forall|k: int| 0 <= k < gs.len() implies words_listed(
        f,
        tiles_in(f, of, ts),
        #[trigger] gs[k],
    ) by {
        assert(affines_den(gs)[k] == gs[k].den());
        assert forall|b: BufferId| #[trigger] affine_uses_buffer(gs[k].den(), b) implies of(b) by {
            assert(affine_uses_buffer(affines_den(gs)[k], b));
        }
        lemma_own_words(f, of, ts, gs[k]);
    }
}

pub(crate) proof fn lemma_own_cells(f: FrameData, of: Buffers, ts: Seq<usize>, cs: Seq<CellData>)
    requires
        cells_listed(f, ts, cs),
        forall|b: BufferId| #[trigger] cells_in(cells_den(cs), b) ==> of(b),
    ensures
        cells_listed(f, tiles_in(f, of, ts), cs),
{
    reveal(cells_listed);
    assert forall|k: int| 0 <= k < cs.len() implies run_listed(
        f,
        tiles_in(f, of, ts),
        (#[trigger] cs[k]).buffer.0 as int,
    ) by {
        let b = BufferId(cs[k].buffer.0 as nat);
        assert(cells_den(cs)[k].buffer == b);
        assert(cells_in(cells_den(cs), b));
        lemma_own_run(f, of, ts, b);
    }
}

proof fn lemma_own_offsets(f: FrameData, of: Buffers, ts: Seq<usize>, cs: Seq<CellData>)
    requires
        offsets_listed(f, ts, cs),
        forall|k: int, b: BufferId|
            0 <= k < cs.len() && #[trigger] affine_uses_buffer(cells_den(cs)[k].offset, b) ==> of(
                b,
            ),
    ensures
        offsets_listed(f, tiles_in(f, of, ts), cs),
{
    reveal(offsets_listed);
    assert forall|k: int| 0 <= k < cs.len() implies words_listed(
        f,
        tiles_in(f, of, ts),
        (#[trigger] cs[k]).offset,
    ) by {
        assert(cells_den(cs)[k].offset == cs[k].offset.den());
        assert forall|b: BufferId| #[trigger] affine_uses_buffer(cs[k].offset.den(), b) implies of(
            b,
        ) by {
            assert(affine_uses_buffer(cells_den(cs)[k].offset, b));
        }
        lemma_own_words(f, of, ts, cs[k].offset);
    }
}

/// The words that a view's guards and offsets load.
proof fn lemma_own_index(f: FrameData, of: Buffers, ts: Seq<usize>, v: ViewData)
    requires
        index_listed(f, ts, v),
        forall|b: BufferId| #[trigger] view_loads(v.den(), b) ==> of(b),
    ensures
        index_listed(f, tiles_in(f, of, ts), v),
{
    reveal(ViewData::den);
    let w = v.den();
    assert forall|k: int, b: BufferId|
        0 <= k < v.guards@.len() && #[trigger] affine_uses_buffer(
            affines_den(v.guards@)[k],
            b,
        ) implies of(b) by {
        assert(affine_uses_buffer(w.guards[k], b));
        assert(view_loads(w, b));
    }
    lemma_own_affines(f, of, ts, v.guards@);
    assert forall|k: int, b: BufferId|
        0 <= k < v.cells@.len() && #[trigger] affine_uses_buffer(
            cells_den(v.cells@)[k].offset,
            b,
        ) implies of(b) by {
        assert(affine_uses_buffer(w.cells[k].offset, b));
        assert(view_loads(w, b));
    }
    lemma_own_offsets(f, of, ts, v.cells@);
    assert forall|k: int, b: BufferId|
        0 <= k < v.write_units@.len() && #[trigger] affine_uses_buffer(
            cells_den(v.write_units@)[k].offset,
            b,
        ) implies of(b) by {
        assert(affine_uses_buffer(w.write_units[k].offset, b));
        assert(view_loads(w, b));
    }
    lemma_own_offsets(f, of, ts, v.write_units@);
}

proof fn lemma_own_family(
    f: FrameData,
    of: Buffers,
    ts: Seq<usize>,
    gs: Seq<AffineData>,
    v: AffineData,
)
    requires
        affines_listed(f, ts, gs) && words_listed(f, ts, v),
        forall|b: BufferId| #[trigger] affine_uses_buffer(v.den(), b) ==> of(b),
        forall|k: int, b: BufferId|
            0 <= k < gs.len() && #[trigger] affine_uses_buffer(affines_den(gs)[k], b) ==> of(b),
    ensures
        affines_listed(f, tiles_in(f, of, ts), gs) && words_listed(f, tiles_in(f, of, ts), v),
{
    lemma_own_affines(f, of, ts, gs);
    lemma_own_words(f, of, ts, v);
}

/// The words that a fact reads.
pub(crate) proof fn lemma_own_fact(f: FrameData, of: Buffers, ts: Seq<usize>, a: AssertData)
    requires
        assert_listed(f, ts, a),
        forall|b: BufferId| #[trigger] fact_loads(a.den(), b) ==> of(b),
    ensures
        assert_listed(f, tiles_in(f, of, ts), a),
{
    reveal(AssertData::den);
    let d = a.den();
    match a {
        AssertData::Stores { .. } => {},
        AssertData::AllHold { guards, conclusion, .. } => {
            assert forall|k: int, b: BufferId|
                0 <= k < guards@.len() && #[trigger] affine_uses_buffer(
                    affines_den(guards@)[k],
                    b,
                ) implies of(b) by {
                assert(affine_uses_buffer(d->AllHold_guards[k], b));
                assert(fact_loads(d, b));
            }
            assert forall|b: BufferId| #[trigger]
                affine_uses_buffer(conclusion.den(), b) implies of(b) by {
                assert(fact_loads(d, b));
            }
            lemma_own_family(f, of, ts, guards@, conclusion);
        },
        AssertData::Distinct { guards, value, .. } => {
            assert forall|k: int, b: BufferId|
                0 <= k < guards@.len() && #[trigger] affine_uses_buffer(
                    affines_den(guards@)[k],
                    b,
                ) implies of(b) by {
                assert(affine_uses_buffer(d->Distinct_guards[k], b));
                assert(fact_loads(d, b));
            }
            assert forall|b: BufferId| #[trigger] affine_uses_buffer(value.den(), b) implies of(
                b,
            ) by {
                assert(fact_loads(d, b));
            }
            lemma_own_family(f, of, ts, guards@, value);
        },
        AssertData::Apart { left, right } => {
            assert(d == (MemAssert::Apart { left: left.den(), right: right.den() }));
            assert forall|k: int, b: BufferId|
                0 <= k < left.guards@.len() && #[trigger] affine_uses_buffer(
                    affines_den(left.guards@)[k],
                    b,
                ) implies of(b) by {
                assert(affine_uses_buffer(left.den().guards[k], b));
                assert(fact_loads(d, b));
            }
            assert forall|k: int, b: BufferId|
                0 <= k < right.guards@.len() && #[trigger] affine_uses_buffer(
                    affines_den(right.guards@)[k],
                    b,
                ) implies of(b) by {
                assert(affine_uses_buffer(right.den().guards[k], b));
                assert(fact_loads(d, b));
            }
            assert forall|b: BufferId| #[trigger]
                affine_uses_buffer(left.value.den(), b) implies of(b) by {
                assert(fact_loads(d, b));
            }
            assert forall|b: BufferId| #[trigger]
                affine_uses_buffer(right.value.den(), b) implies of(b) by {
                assert(fact_loads(d, b));
            }
            lemma_own_family(f, of, ts, left.guards@, left.value);
            lemma_own_family(f, of, ts, right.guards@, right.value);
        },
    }
}

/// The facts of an event, before or behind it.
proof fn lemma_own_facts(f: FrameData, of: Buffers, ts: Seq<usize>, s: Seq<AssertData>)
    requires
        asserts_listed(f, ts, s),
        forall|k: int, b: BufferId|
            0 <= k < s.len() && #[trigger] fact_loads(asserts_den(s)[k], b) ==> of(b),
    ensures
        asserts_listed(f, tiles_in(f, of, ts), s),
{
    reveal(asserts_listed);
    assert forall|k: int| 0 <= k < s.len() implies assert_listed(
        f,
        tiles_in(f, of, ts),
        #[trigger] s[k],
    ) by {
        assert(asserts_den(s)[k] == s[k].den());
        assert forall|b: BufferId| #[trigger] fact_loads(s[k].den(), b) implies of(b) by {
            assert(fact_loads(asserts_den(s)[k], b));
        }
        lemma_own_fact(f, of, ts, s[k]);
    }
}

/// The two lists of an event, cut to the buffers that it accesses and to those that it stores into.
// verus-lint: allow(no-new-open-spec): the pair of cut lists that the byte lemmas take
pub open spec fn own_lists(f: FrameData, e: EventData, l: (Seq<usize>, Seq<usize>)) -> (
    Seq<usize>,
    Seq<usize>,
) {
    (tiles_in(f, accessed(e.den()), l.0), tiles_in(f, written(e.den()), l.1))
}

/// **What is cut away of an event's lists the event does not touch.**
proof fn lemma_own_names_all(f: FrameData, e: EventData, l: (Seq<usize>, Seq<usize>))
    requires
        names_all(f, l.0, l.1, e),
    ensures
        names_all(f, own_lists(f, e, l).0, own_lists(f, e, l).1, e),
{
    reveal(names_all);
    coral_plan_ir::facts::lemma_event_den(e);
    let c = e.den();
    let (r, w) = (accessed(c), written(c));
    let o = own_lists(f, e, l);
    assert forall|k: int| 0 <= k < e.reads@.len() implies read_listed(
        f,
        o.0,
        #[trigger] e.reads@[k],
    ) by {
        let v = e.reads@[k];
        assert(c.reads[k] == v.den());
        assert forall|b: BufferId| #[trigger] view_loads(v.den(), b) implies r(b) by {
            reveal(event_accesses);
            assert(view_loads(c.reads[k], b));
        }
        lemma_own_index(f, r, l.0, v);
        assert forall|b: BufferId| #[trigger] cells_in(cells_den(v.cells@), b) implies r(b) by {
            reveal(event_accesses);
            reveal(ViewData::den);
            assert(cells_in(c.reads[k].cells, b));
        }
        lemma_own_cells(f, r, l.0, v.cells@);
    }
    assert forall|k: int| 0 <= k < e.writes@.len() implies write_listed(
        f,
        o.0,
        o.1,
        #[trigger] e.writes@[k],
    ) by {
        let v = e.writes@[k];
        assert(c.writes[k] == v.den());
        assert forall|b: BufferId| #[trigger] view_loads(v.den(), b) implies r(b) by {
            reveal(event_accesses);
            assert(view_loads(c.writes[k], b));
        }
        lemma_own_index(f, r, l.0, v);
        lemma_own_written(f, e, l.1, k);
    }
    assert forall|k: int, b: BufferId|
        0 <= k < e.int_pre@.len() && #[trigger] fact_loads(asserts_den(e.int_pre@)[k], b) implies r(
        b,
    ) by {
        reveal(event_accesses);
        assert(fact_loads(c.int_pre[k], b));
        assert(event_states(c, b));
    }
    lemma_own_facts(f, r, l.0, e.int_pre@);
    assert forall|k: int, b: BufferId|
        0 <= k < e.int_post@.len() && #[trigger] fact_loads(
            asserts_den(e.int_post@)[k],
            b,
        ) implies r(b) by {
        reveal(event_accesses);
        assert(fact_loads(c.int_post[k], b));
        assert(event_states(c, b));
    }
    lemma_own_facts(f, r, l.0, e.int_post@);
}

/// The cells that write view `k` stores into stay named.
pub(crate) proof fn lemma_own_written(f: FrameData, e: EventData, ts: Seq<usize>, k: int)
    requires
        0 <= k < e.writes@.len(),
        cells_listed(f, ts, e.writes@[k].write_units@),
    ensures
        cells_listed(f, tiles_in(f, written(e.den()), ts), e.writes@[k].write_units@),
{
    coral_plan_ir::facts::lemma_event_den(e);
    let (c, v) = (e.den(), e.writes@[k]);
    assert(c.writes[k] == v.den());
    assert forall|b: BufferId| #[trigger] cells_in(cells_den(v.write_units@), b) implies written(c)(
        b,
    ) by {
        reveal(event_writes_buffer);
        reveal(ViewData::den);
        assert(cells_in(c.writes[k].write_units, b));
    }
    lemma_own_cells(f, written(c), ts, v.write_units@);
}

// ---------------------------------------------------------------- Two cut lists
/// Two tiles with one number are one tile of one allocation.
proof fn lemma_tile_no_once(f: FrameData, b1: int, k1: int, b2: int, k2: int)
    requires
        buffer_wf(f, b1) && buffer_wf(f, b2),
        f.buffers@[b1].first <= k1 < f.buffers@[b1].first + f.buffers@[b1].count,
        f.buffers@[b2].first <= k2 < f.buffers@[b2].first + f.buffers@[b2].count,
        tile_no(f, b1, k1) == tile_no(f, b2, k2),
    ensures
        f.buffers@[b1].alloc == f.buffers@[b2].alloc && k1 == k2,
{
    let (a1, a2) = (f.buffers@[b1].alloc as nat, f.buffers@[b2].alloc as nat);
    if a1 < a2 {
        lemma_tile_base_mono(f.allocs@, a1 + 1, a2);
    } else if a2 < a1 {
        lemma_tile_base_mono(f.allocs@, a2 + 1, a1);
    }
}

/// A buffer of the plan's frame lies in its allocation.
proof fn lemma_frame_buffer_wf(d: Deployment, q: nat, args: Args, f: FrameData, b: BufferId)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        f.den().buffers.contains_key(b),
    ensures
        buffer_wf(f, b.0 as int),
        f.den().buffers[b] == f.buffers@[b.0 as int].den(),
{
    reveal(FrameData::den);
    let g = f.den();
    assert(g.allocs.contains_key(g.buffers[b].alloc));
}

/// **Where no buffer of `of1` has a tile in common with one of `of2`, no byte is in both cut
/// lists.**
pub(crate) proof fn lemma_own_apart(
    at: (Deployment, nat, Args, FrameData),
    of1: Buffers,
    of2: Buffers,
    ts1: Seq<usize>,
    ts2: Seq<usize>,
)
    requires
        args_ok(at.0, at.1, at.2),
        at.0.plans[at.1 as int].frame == at.3.den(),
        forall|b: BufferId| #[trigger] of1(b) ==> at.3.den().buffers.contains_key(b),
        forall|b: BufferId| #[trigger] of2(b) ==> at.3.den().buffers.contains_key(b),
        forall|b1: BufferId, b2: BufferId| #[trigger]
            of1(b1) && #[trigger] of2(b2) ==> !tiles_meet(at.3.den(), b1, b2),
    ensures
        apart(tiles_in(at.3, of1, ts1), tiles_in(at.3, of2, ts2)),
{
    reveal(apart);
    reveal(tiles_in);
    let (d, q, args, f) = at;
    let (p1, p2) = (keeps_tile(f, of1), keeps_tile(f, of2));
    let (o1, o2) = (tiles_in(f, of1, ts1), tiles_in(f, of2, ts2));
    assert forall|i: int, k: int| 0 <= i < o1.len() && 0 <= k < o2.len() implies #[trigger] o1[i]
        != #[trigger] o2[k] by {
        if o1[i] == o2[k] {
            ts1.lemma_filter_pred(p1, i);
            ts2.lemma_filter_pred(p2, k);
            reveal(tile_of);
            let (b1, k1) = choose|b: BufferId, n: int| #[trigger]
                of1(b) && f.buffers@[b.0 as int].first <= n < f.buffers@[b.0 as int].first
                    + f.buffers@[b.0 as int].count && o1[i] == #[trigger] tile_no(f, b.0 as int, n);
            let (b2, k2) = choose|b: BufferId, n: int| #[trigger]
                of2(b) && f.buffers@[b.0 as int].first <= n < f.buffers@[b.0 as int].first
                    + f.buffers@[b.0 as int].count && o2[k] == #[trigger] tile_no(f, b.0 as int, n);
            lemma_frame_buffer_wf(d, q, args, f, b1);
            lemma_frame_buffer_wf(d, q, args, f, b2);
            lemma_tile_no_once(f, b1.0 as int, k1, b2.0 as int, k2);
            assert(tiles_meet(f.den(), b1, b2)) by {
                reveal(tiles_meet);
            }
        }
    }
}

/// **Two buffers of a plan with a byte in common have a tile in common**, for buffers on disjoint
/// runs of tiles have disjoint bytes and an empty one has none.
pub proof fn lemma_byte_tiles_meet(
    d: Deployment,
    q: nat,
    args: Args,
    b1: BufferId,
    b2: BufferId,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame.buffers.contains_key(b1),
        d.plans[q as int].frame.buffers.contains_key(b2),
        buffer_bytes(args, d.plans[q as int].frame, b1).contains(x),
        buffer_bytes(args, d.plans[q as int].frame, b2).contains(x),
    ensures
        tiles_meet(d.plans[q as int].frame, b1, b2),
{
    reveal(tiles_meet);
    let f = d.plans[q as int].frame;
    if f.buffers[b1].count == 0 {
        lemma_empty_run(args, f, b1);
    } else if f.buffers[b2].count == 0 {
        lemma_empty_run(args, f, b2);
    } else if !tiles_meet(f, b1, b2) {
        lemma_tiles_disjoint(d, q, args, b1, b2);
    }
}

// ---------------------------------------------------------------- Two events
/// Every buffer that the event accesses is in the frame.
#[verifier::opaque]
pub open spec fn accesses_in(f: ArgFrame, e: AtomicEvent) -> bool {
    forall|b: BufferId| #[trigger] event_accesses(e, b) ==> f.buffers.contains_key(b)
}

/// An event that names only buffers on its own cards names only buffers of the frame.
pub proof fn lemma_accesses_in(f: ArgFrame, e: AtomicEvent)
    requires
        event_on_devices(f, e),
    ensures
        accesses_in(f, e),
{
    reveal(accesses_in);
    assert forall|b: BufferId| #[trigger] event_accesses(e, b) implies f.buffers.contains_key(
        b,
    ) by {
        coral_theorems::execution::plan_verifier::lemma_access_touches(e, b);
        assert(event_touches(e, b) || event_states(e, b));
    }
}

/// What an event stores into it accesses.
pub proof fn lemma_written_accessed(e: AtomicEvent, b: BufferId)
    requires
        event_writes_buffer(e, b),
    ensures
        event_accesses(e, b),
{
    reveal(event_writes_buffer);
    reveal(event_accesses);
}

/// No buffer that `a` stores into has a tile in common with one that `b` accesses, said of the two
/// sets of buffers.
pub(crate) proof fn lemma_no_store_met(f: ArgFrame, a: AtomicEvent, b: AtomicEvent, of: Buffers)
    requires
        !stores_where_read(f, a, b),
        accesses_in(f, a) && accesses_in(f, b),
        forall|y: BufferId| #[trigger] of(y) ==> event_accesses(b, y),
    ensures
        forall|x: BufferId| #[trigger] written(a)(x) ==> f.buffers.contains_key(x),
        forall|y: BufferId| #[trigger] of(y) ==> f.buffers.contains_key(y),
        forall|x: BufferId, y: BufferId| #[trigger]
            written(a)(x) && #[trigger] of(y) ==> !tiles_meet(f, x, y),
{
    reveal(accesses_in);
    assert forall|x: BufferId| #[trigger] written(a)(x) implies f.buffers.contains_key(x) by {
        lemma_written_accessed(a, x);
    }
    assert forall|x: BufferId, y: BufferId| #[trigger]
        written(a)(x) && #[trigger] of(y) implies !tiles_meet(f, x, y) by {
        reveal(stores_where_read);
        assert(event_writes_buffer(a, x) && event_accesses(b, y));
    }
}

/// An event of the plan's data that a pair is asked for: it, and lists that name all it touches.
pub ghost struct ListedEvent {
    /// The event.
    pub e: EventData,
    /// The tiles listed as read, and those listed as written.
    pub l: (Seq<usize>, Seq<usize>),
}

/// The event's views and facts are inside their buffers, which are in the frame, and the lists name
/// all it touches.
// verus-lint: allow(no-new-open-spec): the three premises on one event of a pair
pub open spec fn listed_ok(f: FrameData, x: ListedEvent) -> bool {
    event_fits(f, x.e) && names_all(f, x.l.0, x.l.1, x.e) && accesses_in(f.den(), x.e.den())
}

/// **Two events of which the first stores into no tile that the second accesses share no byte that
/// the first writes**: where the first's places are settled, it writes none of the second's tables
/// at any memory, and nothing that the second loads or stores where its own places are settled.
pub proof fn lemma_no_shared_tile(
    at: (Deployment, nat, Args, FrameData),
    x: ListedEvent,
    y: ListedEvent,
    ms: (Mem, Mem),
    z: Addr,
)
    requires
        args_ok(at.0, at.1, at.2),
        at.0.plans[at.1 as int].frame == at.3.den(),
        listed_ok(at.3, x) && listed_ok(at.3, y),
        !stores_where_read(at.3.den(), x.e.den(), y.e.den()),
        settled(ms.0, at.2, x.e.den()),
        views_write_bytes(ms.0, at.2, x.e.den().writes).contains(z),
    ensures
        !event_tables(ms.1, at.2, y.e.den()).contains(z),
        settled(ms.1, at.2, y.e.den()) ==> !views_footprint(ms.1, at.2, y.e.den().reads).contains(z)
            && !views_write_bytes(ms.1, at.2, y.e.den().writes).contains(z),
{
    let (d, q, args, f) = at;
    let (a, b) = (x.e.den(), y.e.den());
    let (ox, oy) = (own_lists(f, x.e, x.l), own_lists(f, y.e, y.l));
    lemma_frame_params(d, q, args, f);
    assert(ready(args, f)) by {
        reveal(ready);
    }
    lemma_own_names_all(f, x.e, x.l);
    lemma_own_names_all(f, y.e, y.l);
    lemma_writes_run(ms.0, args, f, ox, x.e, z);
    lemma_no_store_met(f.den(), a, b, accessed(b));
    lemma_own_apart(at, written(a), accessed(b), x.l.1, y.l.0);
    lemma_lists_apart(d, q, args, f, ox.1, oy.0, z);
    assert forall|w: BufferId| #[trigger] written(b)(w) implies event_accesses(b, w) by {
        lemma_written_accessed(b, w);
    }
    lemma_no_store_met(f.den(), a, b, written(b));
    lemma_own_apart(at, written(a), written(b), x.l.1, y.l.1);
    lemma_lists_apart(d, q, args, f, ox.1, oy.1, z);
    if event_tables(ms.1, args, b).contains(z) {
        lemma_tables_run(ms.1, args, f, oy, y.e, z);
    }
    if settled(ms.1, args, b) {
        if views_footprint(ms.1, args, b.reads).contains(z) {
            lemma_reads_run(ms.1, args, f, oy, y.e, z);
        }
        if views_write_bytes(ms.1, args, b.writes).contains(z) {
            lemma_writes_run(ms.1, args, f, oy, y.e, z);
        }
    }
}

} // verus!

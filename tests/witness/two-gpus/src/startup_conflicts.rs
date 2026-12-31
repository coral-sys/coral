//! **The two-GPU deployment meets the core's conflict check** (`plan_accesses_safe`), for every
//! argument its frames admit.
//!
//! - C1 (`c1_text`): every event of every plan stays in the plan's frame (`frame_bytes`), at any
//!   memory;
//! - C2 (`c2_text`): two events the plan leaves unordered never meet: what one may write is
//!   disjoint from all the other may touch (its integer facts' footprint, its write views' index
//!   words, its read views' footprint, its write units), at any two memories.
//!
//! The proof (`lemma_split_conflicts`) is by buffers: each unit's views lie in the bytes of the
//! buffers a table names (`writes_buf`, `touch_buf`), different buffers are different allocations
//! so their bytes are disjoint (`args_ok`), and for every pair of units a plan leaves unordered the
//! one's written buffers are not among the other's (`lemma_table`). Two events that share a buffer
//! one of them writes meet (`meet_table`), so a sync edge between events that do not meet, which
//! orders nothing, never hides a shared buffer.
//!
//! `placed` says that every view of every unit lies in its table buffers' bytes: each buffer's size
//! covers its tile (`buffers::lemma_tile_inside`, `buffers::lemma_rank_major_inside`).
mod placed;

use crate::buffers::*;
use crate::deploy::*;
use crate::full::*;
use crate::startup_frames::*;
use crate::ingress_copy::*;
use crate::meet_table::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
pub(crate) use placed::lemma_split_placed;

verus! {

// ---------------------------------------------------------------- The two rules by name
/// Event `j` of unit `u` of plan `q`.
pub open spec fn event_of(d: Deployment, q: nat, u: int, j: int) -> AtomicEvent {
    contract_of(d, q, u).events[j]
}

/// All an event may touch at memory `m`: its integer facts' footprint (both before and after it),
/// its write views' index words, its read views' footprint and its write units.
pub open spec fn touched(m: Mem, args: Args, e: AtomicEvent) -> ISet<Addr> {
    asserts_footprint(m, args, e.int_pre).union(views_index_words(args, e.writes)).union(
        views_footprint(m, args, e.reads),
    ).union(views_write_bytes(m, args, e.writes)).union(asserts_footprint(m, args, e.int_post))
}

/// Event `(u, j)` of plan `q` exists.
pub open spec fn is_ev(d: Deployment, q: nat, u: int, j: int) -> bool {
    q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(
        d,
        q,
        u,
    ).events.len()
}

/// **C1**: every event stays in its plan's frame, at any memory.
pub open spec fn c1_text(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int, args: Args, m: Mem|
        #![trigger touched(m, args, event_of(d, q, u, j)), args_ok(d, q, args)]
        is_ev(d, q, u, j) && args_ok(d, q, args) ==> touched(
            m,
            args,
            event_of(d, q, u, j),
        ).subset_of(frame_bytes(d, q, args))
}

/// Two events of plan `q` it leaves unordered: no edge either way between two events that meet
/// (`events_meet`), where an edge is a declared predecessor in one unit and a sync edge between two
/// (the plan's sync is transitively closed).
pub open spec fn unordered_ev(d: Deployment, q: nat, u: int, j: int, v: int, k: int) -> bool {
    if u == v {
        &&& j != k
        &&& !(event_of(d, q, u, k).preds.contains(EventId(j as nat)) && events_meet(
            d.plans[q as int].frame,
            event_of(d, q, u, j),
            event_of(d, q, u, k),
        ))
        &&& !(event_of(d, q, u, j).preds.contains(EventId(k as nat)) && events_meet(
            d.plans[q as int].frame,
            event_of(d, q, u, k),
            event_of(d, q, u, j),
        ))
    } else {
        &&& !(d.plans[q as int].sync.contains((u as nat, v as nat)) && events_meet(
            d.plans[q as int].frame,
            event_of(d, q, u, j),
            event_of(d, q, v, k),
        ))
        &&& !(d.plans[q as int].sync.contains((v as nat, u as nat)) && events_meet(
            d.plans[q as int].frame,
            event_of(d, q, v, k),
            event_of(d, q, u, j),
        ))
    }
}

/// **C2**: what an event may write is disjoint from all an event it is unordered with may touch, at
/// any two memories.
pub open spec fn c2_text(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int, v: int, k: int, args: Args, m1: Mem, m2: Mem|
        #![trigger views_write_bytes(m1, args, event_of(d, q, u, j).writes), touched(m2, args, event_of(d, q, v, k))]
        is_ev(d, q, u, j) && is_ev(d, q, v, k) && args_ok(d, q, args) && unordered_ev(
            d,
            q,
            u,
            j,
            v,
            k,
        ) ==> views_write_bytes(m1, args, event_of(d, q, u, j).writes).disjoint(
            touched(m2, args, event_of(d, q, v, k)),
        )
}

pub open spec fn conflicts_text(d: Deployment) -> bool {
    c1_text(d) && c2_text(d)
}

// ---------------------------------------------------------------- The table: the buffers each
// event writes and touches
/// How many events unit `u` of plan `q` has: the served sampler (serving unit 24) one a rank, every
/// other unit one.
pub open spec fn event_count(q: nat, u: int) -> int {
    if q == 1 && u == 24 {
        2
    } else {
        1
    }
}

/// The buffers event `j` of unit `u` of plan `q` writes (load plan 0: the host's cuts into 70..73
/// and the copies to the ranks; serving plan 1: norms, parts, all-reduce, final norms, shares,
/// gather, permutes, and the sampler's launch on rank `j`).
pub open spec fn writes_buf(q: nat, u: int, j: int, k: nat) -> bool {
    if q == 0 {
        (0 <= u < 8 && host_place(u) && k == 70 + lane(u)) || (u == 2 && k == 24) || (u == 3 && k
            == 25) || (u == 6 && k == 30) || (u == 7 && k == 31)
    } else if u < 12 {
        copy_writes_buf(u, k)
    } else if u < 25 {
        body_writes_buf(u - 12, j, k)
    } else {
        u == 25 && k == 86
    }
}

/// The serving copies: the host's copy `4 v + r` writes rank `r`'s staging of value `v` (74 + 2 v +
/// r); rank `r`'s copy, `4 v + 2 + r`, writes its own input rows (20 + r), words (44 + r) or
/// position (46 + r).
pub open spec fn copy_writes_buf(u: int, k: nat) -> bool {
    ||| (0 <= u < 12 && host_place(u) && k == 74 + lane(u))
    ||| ((u == 2 || u == 3) && k == 18 + u)
    ||| ((u == 6 || u == 7) && k == 38 + u)
    ||| ((u == 10 || u == 11) && k == 36 + u)
}

/// What the copies read: the host's copies the inbox (80 + v), each rank's copy its staging (74 + 2
/// v + r).
pub open spec fn copy_reads_buf(u: int, k: nat) -> bool {
    ||| ((u == 0 || u == 1) && k == 80)
    ||| ((u == 4 || u == 5) && k == 81)
    ||| ((u == 8 || u == 9) && k == 82)
    ||| (0 <= u < 12 && !host_place(u) && k == 74 + lane(u))
}

/// The body and head units `b` (unit 12 + b): norms, parts, all-reduce, final norms, shares,
/// gather, permutes, and the sampler's launch on rank `j`.
pub open spec fn body_writes_buf(u: int, j: int, k: nat) -> bool {
    ||| (u == 0 && (k == 22 || k == 64 || k == 66)) || (u == 1 && (k == 23 || k == 65 || k == 67))
    ||| (u == 2 && k == 10) || (u == 3 && k == 11)
    ||| (u == 4 && (k == 10 || k == 11))
    ||| (u == 5 && k == 50) || (u == 6 && k == 51)
    ||| (u == 7 && k == 34) || (u == 8 && k == 35)
    ||| (u == 9 && (k == 36 || k == 37))
    ||| (u == 10 && k == 40) || (u == 11 && k == 41)
    ||| (u == 12 && (j == 0 || j == 1) && k == 42 + j)
}

pub open spec fn body_reads_buf(u: int, j: int, k: nat) -> bool {
    ||| (u == 0 && (k == 20 || k == 60 || k == 62)) || (u == 1 && (k == 21 || k == 61 || k == 63))
    ||| (u == 2 && (k == 24 || k == 22)) || (u == 3 && (k == 25 || k == 23))
    ||| (u == 5 && k == 10) || (u == 6 && k == 11)
    ||| (u == 7 && (k == 30 || k == 50)) || (u == 8 && (k == 31 || k == 51))
    ||| (u == 9 && (k == 34 || k == 35))
    ||| (u == 10 && k == 36) || (u == 11 && k == 37)
    ||| (u == 12 && (j == 0 || j == 1) && (k == 40 + j || k == 44 + j || k == 46 + j))
}

/// The buffers event `j` of unit `u` of plan `q` reads, besides those it writes.
pub open spec fn reads_buf(q: nat, u: int, j: int, k: nat) -> bool {
    if q == 0 {
        ((u == 0 || u == 1) && k == 26) || ((u == 4 || u == 5) && k == 32) || (0 <= u < 8
            && !host_place(u) && k == 70 + lane(u))
    } else if u < 12 {
        copy_reads_buf(u, k)
    } else if u < 25 {
        body_reads_buf(u - 12, j, k)
    } else {
        (u == 25 && k == 42) || (u == 26 && k == 86)
    }
}

pub open spec fn touch_buf(q: nat, u: int, j: int, k: nat) -> bool {
    writes_buf(q, u, j, k) || reads_buf(q, u, j, k)
}

/// The bytes of the buffers event `(u, j)` writes (touches), in plan `q`'s frame under `args`.
pub open spec fn write_bytes_of(d: Deployment, q: nat, u: int, j: int, args: Args) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: nat|
                writes_buf(q, u, j, k) && #[trigger] buffer_bytes(
                    args,
                    d.plans[q as int].frame,
                    BufferId(k),
                ).contains(x),
    )
}

pub open spec fn touch_bytes_of(d: Deployment, q: nat, u: int, j: int, args: Args) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: nat|
                touch_buf(q, u, j, k) && #[trigger] buffer_bytes(
                    args,
                    d.plans[q as int].frame,
                    BufferId(k),
                ).contains(x),
    )
}

/// Every pair of events a plan leaves unordered: the one's written buffers are not among the
/// other's.
proof fn lemma_table(q: nat, u: int, j: int, v: int, k: int, b: nat)
    requires
        q < 2,
        q == 0 ==> 0 <= u < 8 && 0 <= v < 8,
        q == 1 ==> 0 <= u < 27 && 0 <= v < 27,
        0 <= j < event_count(q, u),
        0 <= k < event_count(q, v),
        u == v ==> j != k,
        u != v && q == 0 ==> !load_sync().contains((u as nat, v as nat)) && !load_sync().contains(
            (v as nat, u as nat),
        ),
        u != v && q == 1 ==> !serve_sync().contains((u as nat, v as nat)) && !serve_sync().contains(
            (v as nat, u as nat),
        ),
        writes_buf(q, u, j, b),
    ensures
        !touch_buf(q, v, k, b),
{
    if q == 1 && u != v {
        if u >= 25 || v >= 25 {
            // No such pair is unordered.
            lemma_readback_ordered(u, v);
        } else if u < 12 && v < 12 {
            lemma_table_copies(q, u, j, v, k, b);
        } else if u < 12 || v < 12 {
            lemma_table_copy_body(q, u, j, v, k, b);
        } else {
            lemma_table_body(q, u, j, v, k, b);
        }
    }
}

/// The readback (unit 25) and the host's read (unit 26) are each ordered with every unit: the
/// plan's sync holds the pair, the smaller unit first.
proof fn lemma_readback_ordered(u: int, v: int)
    requires
        0 <= u < 27 && 0 <= v < 27,
        u != v && (u >= 25 || v >= 25),
    ensures
        serve_sync().contains((u as nat, v as nat)) || serve_sync().contains((v as nat, u as nat)),
{
    // The readback follows the sampler, and so every unit before it; the read follows the readback.
    let (x, y) = if u > v {
        (v, u)
    } else {
        (u, v)
    };
    assert(serve_sync().contains((x as nat, y as nat))) by {
        if x < 24 {
            if x >= 12 {
                assert(body_sync().contains(((x - 12) as nat, 12nat)));
            } else if !host_place(x) {
                assert(body_sync().contains(((x % 2) as nat, 12nat)));
            }
            assert(serve_edge((x as nat, 24nat)));
        }
    }
}

/// Two unordered copies write and touch different buffers.
proof fn lemma_table_copies(q: nat, u: int, j: int, v: int, k: int, b: nat)
    requires
        q < 2,
        q == 0 ==> 0 <= u < 8 && 0 <= v < 8,
        q == 1 ==> 0 <= u < 27 && 0 <= v < 27,
        0 <= j < event_count(q, u),
        0 <= k < event_count(q, v),
        u == v ==> j != k,
        u != v && q == 0 ==> !load_sync().contains((u as nat, v as nat)) && !load_sync().contains(
            (v as nat, u as nat),
        ),
        u != v && q == 1 ==> !serve_sync().contains((u as nat, v as nat)) && !serve_sync().contains(
            (v as nat, u as nat),
        ),
        writes_buf(q, u, j, b),
        q == 1 && u != v && u < 12 && v < 12,
    ensures
        !touch_buf(q, v, k, b),
{
    // Two copies: the host's run in host order; each rank's run in its stream order; ranks' copies
    // apart.
    assert(host_place(u) || host_place(v) || u % 2 != v % 2) by {
        if !host_place(u) && !host_place(v) && u % 2 == v % 2 {
            if u < v {
                assert(serve_sync().contains((u as nat, v as nat)));
            } else {
                assert(serve_sync().contains((v as nat, u as nat)));
            }
        }
    }
    // A copy and a fill after it are of two values, so of two buffers.
    if host_place(u) && u < v {
        assert(serve_sync().contains((u as nat, v as nat)));
    } else if host_place(v) && v < u {
        assert(serve_sync().contains((v as nat, u as nat)));
    }
}

/// An unordered copy and body unit write and touch different buffers.
proof fn lemma_table_copy_body(q: nat, u: int, j: int, v: int, k: int, b: nat)
    requires
        q < 2,
        q == 0 ==> 0 <= u < 8 && 0 <= v < 8,
        q == 1 ==> 0 <= u < 27 && 0 <= v < 27,
        0 <= j < event_count(q, u),
        0 <= k < event_count(q, v),
        u == v ==> j != k,
        u != v && q == 0 ==> !load_sync().contains((u as nat, v as nat)) && !load_sync().contains(
            (v as nat, u as nat),
        ),
        u != v && q == 1 ==> !serve_sync().contains((u as nat, v as nat)) && !serve_sync().contains(
            (v as nat, u as nat),
        ),
        writes_buf(q, u, j, b),
        q == 1 && u != v && u < 25 && v < 25 && (u < 12 || v < 12) && !(u < 12 && v < 12),
    ensures
        !touch_buf(q, v, k, b),
{
    // A copy and a body unit: the host's copies come before every unit after them; rank r's copy
    // comes before rank r's norm and every unit after it. Left unordered: rank r's copies and the
    // other rank's norm and part.
    let (c, w) = if u < 12 {
        (u, v)
    } else {
        (v, u)
    };
    assert(!host_place(c)) by {
        if host_place(c) {
            assert(serve_sync().contains((c as nat, w as nat)));
        }
    }
    let r = (c % 2) as nat;
    let bw = (w - 12) as nat;
    assert(bw == 1 - r || bw == 3 - r) by {
        if !(bw == 1 - r || bw == 3 - r) {
            if bw != r {
                assert(bw >= 2);
                assert(serve_level(r) == 0);
                assert(serve_level(bw) > 0);
                assert(body_sync().contains((r, bw)));
            }
            assert(serve_sync().contains((c as nat, w as nat)));
        }
    }
}

/// Two unordered body units write and touch different buffers.
proof fn lemma_table_body(q: nat, u: int, j: int, v: int, k: int, b: nat)
    requires
        q < 2,
        q == 0 ==> 0 <= u < 8 && 0 <= v < 8,
        q == 1 ==> 0 <= u < 27 && 0 <= v < 27,
        0 <= j < event_count(q, u),
        0 <= k < event_count(q, v),
        u == v ==> j != k,
        u != v && q == 0 ==> !load_sync().contains((u as nat, v as nat)) && !load_sync().contains(
            (v as nat, u as nat),
        ),
        u != v && q == 1 ==> !serve_sync().contains((u as nat, v as nat)) && !serve_sync().contains(
            (v as nat, u as nat),
        ),
        writes_buf(q, u, j, b),
        q == 1 && u != v && u < 25 && v < 25 && u >= 12 && v >= 12,
    ensures
        !touch_buf(q, v, k, b),
{
    // Two body units: units of one level, a norm and the other rank's part, a final norm and the
    // other rank's share.
    let (bu, bv) = ((u - 12) as nat, (v - 12) as nat);
    assert(serve_level(bu) == serve_level(bv) || (bu, bv) == (0nat, 3nat) || (bu, bv) == (
        3nat,
        0nat,
    ) || (bu, bv) == (1nat, 2nat) || (bu, bv) == (2nat, 1nat) || (bu, bv) == (5nat, 8nat) || (
        bu,
        bv,
    ) == (8nat, 5nat) || (bu, bv) == (6nat, 7nat) || (bu, bv) == (7nat, 6nat)) by {
        let ex = |a: nat, b: nat|
            (a, b) == (0nat, 3nat) || (a, b) == (1nat, 2nat) || (a, b) == (5nat, 8nat) || (a, b)
                == (6nat, 7nat);
        if serve_level(bu) < serve_level(bv) && !ex(bu, bv) {
            assert(body_sync().contains((bu, bv)));
            assert(serve_sync().contains((u as nat, v as nat)));
        } else if serve_level(bv) < serve_level(bu) && !ex(bv, bu) {
            assert(body_sync().contains((bv, bu)));
            assert(serve_sync().contains((v as nat, u as nat)));
        }
    }
}

/// Every buffer the table names is one of plan `q`'s frame's buffers.
pub(crate) proof fn lemma_table_frame(z: RunShape, codec: CodecId, q: nat, u: int, j: int, k: nat)
    requires
        q < 2,
        touch_buf(q, u, j, k),
    ensures
        (if q == 0 {
            load_frame(z)
        } else {
            serve_frame(z)
        }).buffers.contains_key(BufferId(k)),
        (if q == 0 {
            load_frame(z)
        } else {
            serve_frame(z)
        }).buffers[BufferId(k)] == own_buffer(k),
{
    lemma_load_frame(z);
    lemma_serve_frame(z);
}

// ---------------------------------------------------------------- The placement premise
/// Every view of every event of plan `q` lies in its table buffers' bytes: read views and integer
/// facts in what it touches, write views in what it writes (what each buffer's size covering its
/// tile gives).
pub open spec fn placed(d: Deployment, q: nat, args: Args) -> bool {
    &&& forall|u: int, j: int, o: int|
        #![trigger event_of(d, q, u, j).reads[o]]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= o < event_of(d, q, u, j).reads.len() ==> view_inside(
            args,
            event_of(d, q, u, j).reads[o],
            touch_bytes_of(d, q, u, j, args),
        )
    &&& forall|u: int, j: int, o: int|
        #![trigger event_of(d, q, u, j).writes[o]]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= o < event_of(d, q, u, j).writes.len() ==> view_inside(
            args,
            event_of(d, q, u, j).writes[o],
            write_bytes_of(d, q, u, j, args),
        )
    &&& forall|u: int, j: int, f: int, m: Mem|
        #![trigger footprint(m, args, event_of(d, q, u, j).int_pre[f])]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= f < event_of(d, q, u, j).int_pre.len() ==> footprint(
            m,
            args,
            event_of(d, q, u, j).int_pre[f],
        ).subset_of(touch_bytes_of(d, q, u, j, args))
    &&& forall|u: int, j: int, g: int, m: Mem|
        #![trigger footprint(m, args, event_of(d, q, u, j).int_post[g])]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len() && 0
            <= g < event_of(d, q, u, j).int_post.len() ==> footprint(
            m,
            args,
            event_of(d, q, u, j).int_post[g],
        ).subset_of(touch_bytes_of(d, q, u, j, args))
}

// ---------------------------------------------------------------- Facts of d_split
/// Which units run the contracts with integer facts, and where a unit's events are listed.
proof fn lemma_split_unit_contract(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    u: int,
)
    requires
        q < 2,
        0 <= u < d_split(g1, p, z, codec).plans[q as int].units.len(),
    ensures
        ({
            let d = d_split(g1, p, z, codec);
            let c = d.plans[q as int].units[u].contract;
            &&& split_contracts(codec).contains_key(c)
            &&& contract_of(d, q, u) == split_contracts(codec)[c]
            &&& c == c_sample() <==> (q == 1 && u == 24)
            &&& (c == c_stage(2, 0) || c == c_stage(2, 1)) <==> (q == 1 && (u == 10 || u == 11))
            &&& (c == c_inbox(2, 0) || c == c_inbox(2, 1)) <==> (q == 1 && (u == 8 || u == 9))
            &&& q == 1 && (u == 8 || u == 9) ==> 53 + c.0 == 70 + u
            &&& q == 1 && (u == 10 || u == 11) ==> 15 + c.0 == 36 + u
        }),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_have_contracts(g1, p, z, codec);
    lemma_split_plans(g1, p, z, codec);
    assert(d.contracts.contains_key(d.plans[q as int].units[u].contract));
    if q == 0 {
        lemma_load_plan(codec);
    } else {
        lemma_serve_units(codec);
        lemma_serve_copies(codec);
    }
}

/// Every unit of both plans runs `event_count` events.
pub proof fn lemma_split_unit_events(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    u: int,
)
    requires
        q < 2,
        0 <= u < d_split(g1, p, z, codec).plans[q as int].units.len(),
    ensures
        contract_of(d_split(g1, p, z, codec), q, u).events.len() == event_count(q, u),
        !(q == 1 && u == 24) ==> event_of(d_split(g1, p, z, codec), q, u, 0).int_pre.len() == 0,
        forall|j: int|
            0 <= j < event_count(q, u) && !(q == 1 && (u == 10 || u == 11)) ==> (
            #[trigger] event_of(d_split(g1, p, z, codec), q, u, j)).int_post.len() == 0,
        q == 1 && (u == 10 || u == 11) ==> event_of(d_split(g1, p, z, codec), q, u, 0).int_post
            == seq![long_fact(BufferId((36 + u) as nat))],
        forall|j: int|
            0 <= j < event_count(q, u) && q == 1 && (u == 10 || u == 11 || u == 24) ==> (
            #[trigger] event_of(d_split(g1, p, z, codec), q, u, j)).launches.len() == 1,
{
    let d = d_split(g1, p, z, codec);
    lemma_split_unit_contract(g1, p, z, codec, q, u);
    let c = d.plans[q as int].units[u].contract;
    lemma_split_events(codec, c);
    assert forall|j: int| 0 <= j < event_count(q, u) && !(q == 1 && (u == 10 || u == 11)) implies (
    #[trigger] event_of(d, q, u, j)).int_post.len() == 0 by {
        assert(event_of(d, q, u, j) == split_contracts(codec)[c].events[j]);
    }
    assert forall|j: int|
        0 <= j < event_count(q, u) && q == 1 && (u == 10 || u == 11 || u == 24) implies (
    #[trigger] event_of(d, q, u, j)).launches.len() == 1 by {
        assert(event_of(d, q, u, j) == split_contracts(codec)[c].events[j]);
    }
}

/// What contract `c`'s events ask, promise and launch, by kind. Opaque: `lemma_split_events` states
/// it.
#[verifier::opaque]
pub open spec fn split_events_are(codec: CodecId, c: ContractId) -> bool {
    &&& (split_contracts(codec)[c].events.len() == (if c == c_sample() {
        2int
    } else {
        1int
    }))
    &&& (c != c_sample() ==> split_contracts(codec)[c].events[0].int_pre.len() == 0)
    &&& (forall|j: int|
        0 <= j < split_contracts(codec)[c].events.len() && c != c_stage(2, 0) && c != c_stage(2, 1)
            ==> (#[trigger] split_contracts(codec)[c].events[j]).int_post.len() == 0)
    &&& (c == c_stage(2, 0) || c == c_stage(2, 1) ==> split_contracts(codec)[c].events[0].int_post
        == seq![long_fact(BufferId((15 + c.0) as nat))])
    &&& (c == c_stage(2, 0) || c == c_stage(2, 1) ==> split_contracts(
        codec,
    )[c].events[0].launches.len() == 1)
    &&& (c == c_sample() ==> split_contracts(codec)[c].events[0].launches.len() == 1
        && split_contracts(codec)[c].events[1].launches.len() == 1)
}

/// The twelve ingress copies.
proof fn lemma_split_events_ingress(codec: CodecId, c: ContractId)
    requires
        21 <= c.0 < 33,
    ensures
        split_events_are(codec, c),
{
    reveal(split_events_are);
    reveal(split_contracts);
    assert(split_contracts(codec)[c] == ingress_contract(c.0, codec));
    lemma_ingress_events(codec, c.0);
}

/// The sampler.
proof fn lemma_split_events_sample(codec: CodecId, c: ContractId)
    requires
        c == c_sample(),
    ensures
        split_events_are(codec, c),
{
    reveal(split_events_are);
    reveal(split_contracts);
    assert(split_contracts(codec)[c] == head_contract(c.0, codec));
    crate::sampler::lemma_sampler_contract(crate::sampler::sample_codecs(codec));
}

/// The host's read is one event with no integer fact.
proof fn lemma_split_events_read(codec: CodecId, c: ContractId)
    requires
        c.0 == 34,
    ensures
        split_events_are(codec, c),
{
    reveal(split_events_are);
    crate::deploy::lemma_split_contract_at(codec, c);
    assert(split_contracts(codec)[c] == read_contract(codec));
}

/// Every other contract is one event with no integer fact.
proof fn lemma_split_events_plain(codec: CodecId, c: ContractId)
    requires
        c.0 < 21 && c != c_sample() || c.0 == 33,
    ensures
        split_events_are(codec, c),
{
    reveal(split_events_are);
    reveal(split_contracts);
    lemma_one_event_contracts(codec);
    if c.0 == 33 {
        lemma_copy_event(readback_copy(codec));
    } else if c.0 < 7 {
        assert(split_contracts(codec)[c] == body_contract(c.0, codec));
    } else {
        assert(split_contracts(codec)[c] == head_contract(c.0, codec));
    }
}

/// The thirty-five contracts: the sampler (14) has two events, every other one; only the sampler
/// has an integer precondition.
proof fn lemma_split_events(codec: CodecId, c: ContractId)
    requires
        split_contracts(codec).contains_key(c),
    ensures
        split_contracts(codec)[c].events.len() == (if c == c_sample() {
            2int
        } else {
            1int
        }),
        c != c_sample() ==> split_contracts(codec)[c].events[0].int_pre.len() == 0,
        forall|j: int|
            0 <= j < split_contracts(codec)[c].events.len() && c != c_stage(2, 0) && c != c_stage(
                2,
                1,
            ) ==> (#[trigger] split_contracts(codec)[c].events[j]).int_post.len() == 0,
        c == c_stage(2, 0) || c == c_stage(2, 1) ==> split_contracts(codec)[c].events[0].int_post
            == seq![long_fact(BufferId((15 + c.0) as nat))],
        c == c_stage(2, 0) || c == c_stage(2, 1) ==> split_contracts(
            codec,
        )[c].events[0].launches.len() == 1,
        c == c_sample() ==> split_contracts(codec)[c].events[0].launches.len() == 1
            && split_contracts(codec)[c].events[1].launches.len() == 1,
{
    assert(c.0 < 35) by {
        reveal(split_contracts);
    }
    if c == c_sample() {
        lemma_split_events_sample(codec, c);
    } else if 21 <= c.0 < 33 {
        lemma_split_events_ingress(codec, c);
    } else if c.0 == 34 {
        lemma_split_events_read(codec, c);
    } else {
        lemma_split_events_plain(codec, c);
    }
    reveal(split_events_are);
}

/// The twelve client-input copies are one event each; only the ranks' position copies (31, 32)
/// promise a fact.
proof fn lemma_ingress_events(codec: CodecId, k: nat)
    requires
        21 <= k < 33,
    ensures
        ingress_contract(k, codec).events.len() == 1,
        ingress_contract(k, codec).events[0].int_pre.len() == 0,
        k != 31 && k != 32 ==> ingress_contract(k, codec).events[0].int_post.len() == 0,
        k == 31 || k == 32 ==> ingress_contract(k, codec).events[0].int_post == seq![
            long_fact(BufferId((15 + k) as nat)),
        ],
        ingress_contract(k, codec).events[0].launches.len() == 1,
{
    reveal(fact_copy);
    reveal(crate::copy::copy_contract);
    let j = if k < 27 {
        (k - 21) as nat
    } else {
        (k - 27) as nat
    };
    if j < 2 {
    } else if j < 4 {
    } else {
    }
}

/// `k` is one event with no integer fact before or after it.
spec fn plain_event(k: KernelContract) -> bool {
    k.events.len() == 1 && k.events[0].int_pre.len() == 0 && k.events[0].int_post.len() == 0
}

proof fn lemma_local_event(l: crate::local::Local)
    ensures
        plain_event(crate::local::local_contract(l)),
{
    reveal(crate::local::local_contract);
    reveal(crate::joint::joint_contract);
}

proof fn lemma_copy_event(c: crate::copy::Copy)
    ensures
        plain_event(crate::copy::copy_contract(c)),
{
    reveal(crate::copy::copy_contract);
}

/// The one-event contracts that are neither a local unit nor a weight's copy, one lemma call each.
proof fn lemma_shared_events(codec: CodecId)
    ensures
        plain_event(crate::units::reduce_contract(codec)),
        plain_event(crate::head_units::gather_contract(codec)),
        plain_event(crate::head_units::permute_contract(0, codec)),
        plain_event(crate::head_units::permute_contract(1, codec)),
{
    crate::units::lemma_reduce_contract(codec);
    crate::head_units::lemma_gather_contract(codec);
    crate::head_units::lemma_permute_contract(0, codec);
    crate::head_units::lemma_permute_contract(1, codec);
}

/// Every contract but the sampler is one event with no integer precondition.
proof fn lemma_one_event_contracts(codec: CodecId)
    ensures
        forall|k: nat| k < 7 ==> plain_event(#[trigger] body_contract(k, codec)),
        forall|k: nat| 7 <= k < 21 && k != 14 ==> plain_event(#[trigger] head_contract(k, codec)),
{
    assert forall|l: crate::local::Local|
        plain_event(#[trigger] crate::local::local_contract(l)) by {
        lemma_local_event(l);
    }
    assert forall|c: crate::copy::Copy| plain_event(#[trigger] crate::copy::copy_contract(c)) by {
        lemma_copy_event(c);
    }
    lemma_shared_events(codec);
    assert forall|k: nat| k < 7 implies plain_event(#[trigger] body_contract(k, codec)) by {}
    assert forall|k: nat| 7 <= k < 21 && k != 14 implies plain_event(
        #[trigger] head_contract(k, codec),
    ) by {}
}

/// Different buffers of a plan's frame are disjoint: each is its own allocation.
proof fn lemma_bufs_disjoint(
    d: Deployment,
    q: nat,
    args: Args,
    k1: nat,
    k2: nat,
    x: Addr,
    sr: SplitRun,
)
    requires
        d == d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
        q < 2,
        args_ok(d, q, args),
        d.plans[q as int].frame.buffers.contains_key(BufferId(k1)),
        d.plans[q as int].frame.buffers.contains_key(BufferId(k2)),
        d.plans[q as int].frame.buffers[BufferId(k1)] == own_buffer(k1),
        d.plans[q as int].frame.buffers[BufferId(k2)] == own_buffer(k2),
        buffer_bytes(args, d.plans[q as int].frame, BufferId(k1)).contains(x),
        buffer_bytes(args, d.plans[q as int].frame, BufferId(k2)).contains(x),
    ensures
        k1 == k2,
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let f = d.plans[q as int].frame;
    if k1 != k2 {
        assert(f.buffers[BufferId(k1)].alloc != f.buffers[BufferId(k2)].alloc);
        assert(buffer_bytes(args, f, BufferId(k1)).disjoint(buffer_bytes(args, f, BufferId(k2))));
    }
}

/// The load plan's sync edges.
proof fn lemma_load_plan_sync(codec: CodecId)
    ensures
        load_plan(codec).sync == load_sync(),
{
    reveal(load_plan);
}

/// The load plan's frame, units and sync.
proof fn lemma_split_load(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        d_split(g1, p, z, codec).plans.len() == 2,
        d_split(g1, p, z, codec).plans[0].frame == load_frame(z),
        d_split(g1, p, z, codec).plans[0].units.len() == 8,
        d_split(g1, p, z, codec).plans[0].sync == load_sync(),
{
    lemma_load_plan(codec);
    lemma_load_plan_sync(codec);
}

/// The serving plan's frame, units and sync.
proof fn lemma_split_serve(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        d_split(g1, p, z, codec).plans[1].frame == serve_frame(z),
        d_split(g1, p, z, codec).plans[1].units.len() == 27,
        d_split(g1, p, z, codec).plans[1].sync == serve_sync(),
{
    reveal(serve_plan);
    lemma_serve_units(codec);
}

/// The plans of d_split, and their frames and sync.
pub(crate) proof fn lemma_split_plans(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        d_split(g1, p, z, codec).plans.len() == 2,
        d_split(g1, p, z, codec).plans[0].frame == load_frame(z),
        d_split(g1, p, z, codec).plans[1].frame == serve_frame(z),
        d_split(g1, p, z, codec).plans[0].units.len() == 8,
        d_split(g1, p, z, codec).plans[1].units.len() == 27,
        d_split(g1, p, z, codec).plans[0].sync == load_sync(),
        d_split(g1, p, z, codec).plans[1].sync == serve_sync(),
{
    lemma_split_load(g1, p, z, codec);
    lemma_split_serve(g1, p, z, codec);
}

// ---------------------------------------------------------------- From views to buffers
/// A write view's index words are part of its footprint.
proof fn lemma_index_in_footprint(m: Mem, args: Args, v: View, x: Addr)
    requires
        view_index_words(args, v).contains(x),
    ensures
        view_footprint(m, args, v).contains(x),
{
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
            || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x));
    assert(in_box(args, pt, v.rank, v.bounds));
}

/// What event `(u, j)` may write lies in its written buffers' bytes.
pub(crate) proof fn lemma_unit_writes(
    d: Deployment,
    q: nat,
    u: int,
    j: int,
    args: Args,
    m: Mem,
    x: Addr,
)
    requires
        0 <= u < d.plans[q as int].units.len(),
        0 <= j < contract_of(d, q, u).events.len(),
        placed(d, q, args),
        views_write_bytes(m, args, event_of(d, q, u, j).writes).contains(x),
    ensures
        write_bytes_of(d, q, u, j, args).contains(x),
{
    let e = event_of(d, q, u, j);
    let o = choose|o: int|
        0 <= o < e.writes.len() && #[trigger] view_write_bytes(m, args, e.writes[o]).contains(x);
    assert(view_inside(args, event_of(d, q, u, j).writes[o], write_bytes_of(d, q, u, j, args)));
    lemma_inside_writes(m, args, e.writes[o], write_bytes_of(d, q, u, j, args));
}

/// A write view's index word lies in its written buffers' bytes.
proof fn lemma_unit_index(d: Deployment, q: nat, u: int, j: int, args: Args, m: Mem, x: Addr)
    requires
        0 <= u < d.plans[q as int].units.len(),
        0 <= j < contract_of(d, q, u).events.len(),
        placed(d, q, args),
        views_index_words(args, event_of(d, q, u, j).writes).contains(x),
    ensures
        write_bytes_of(d, q, u, j, args).contains(x),
{
    let e = event_of(d, q, u, j);
    let o = choose|o: int|
        0 <= o < e.writes.len() && #[trigger] view_index_words(args, e.writes[o]).contains(x);
    assert(view_inside(args, event_of(d, q, u, j).writes[o], write_bytes_of(d, q, u, j, args)));
    lemma_index_in_footprint(m, args, e.writes[o], x);
    lemma_inside_loads(m, args, e.writes[o], write_bytes_of(d, q, u, j, args));
}

/// A read view's footprint lies in its touched buffers' bytes.
proof fn lemma_unit_reads(d: Deployment, q: nat, u: int, j: int, args: Args, m: Mem, x: Addr)
    requires
        0 <= u < d.plans[q as int].units.len(),
        0 <= j < contract_of(d, q, u).events.len(),
        placed(d, q, args),
        views_footprint(m, args, event_of(d, q, u, j).reads).contains(x),
    ensures
        touch_bytes_of(d, q, u, j, args).contains(x),
{
    let e = event_of(d, q, u, j);
    let o = choose|o: int|
        0 <= o < e.reads.len() && #[trigger] view_footprint(m, args, e.reads[o]).contains(x);
    assert(view_inside(args, event_of(d, q, u, j).reads[o], touch_bytes_of(d, q, u, j, args)));
    lemma_inside_loads(m, args, e.reads[o], touch_bytes_of(d, q, u, j, args));
}

/// What event `(u, j)` touches lies in its touched buffers' bytes.
pub(crate) proof fn lemma_unit_bytes(
    d: Deployment,
    q: nat,
    u: int,
    j: int,
    args: Args,
    m: Mem,
    x: Addr,
)
    requires
        0 <= u < d.plans[q as int].units.len(),
        0 <= j < contract_of(d, q, u).events.len(),
        placed(d, q, args),
        touched(m, args, event_of(d, q, u, j)).contains(x),
    ensures
        touch_bytes_of(d, q, u, j, args).contains(x),
{
    let e = event_of(d, q, u, j);
    if asserts_footprint(m, args, e.int_pre).contains(x) {
        let f = choose|f: int|
            0 <= f < e.int_pre.len() && #[trigger] footprint(m, args, e.int_pre[f]).contains(x);
        assert(footprint(m, args, event_of(d, q, u, j).int_pre[f]).subset_of(
            touch_bytes_of(d, q, u, j, args),
        ));
    } else if asserts_footprint(m, args, e.int_post).contains(x) {
        let g = choose|g: int|
            0 <= g < e.int_post.len() && #[trigger] footprint(m, args, e.int_post[g]).contains(x);
        assert(footprint(m, args, event_of(d, q, u, j).int_post[g]).subset_of(
            touch_bytes_of(d, q, u, j, args),
        ));
    } else if views_footprint(m, args, e.reads).contains(x) {
        lemma_unit_reads(d, q, u, j, args, m, x);
    } else {
        if views_index_words(args, e.writes).contains(x) {
            lemma_unit_index(d, q, u, j, args, m, x);
        } else {
            lemma_unit_writes(d, q, u, j, args, m, x);
        }
        let k = choose|k: nat|
            writes_buf(q, u, j, k) && #[trigger] buffer_bytes(
                args,
                d.plans[q as int].frame,
                BufferId(k),
            ).contains(x);
        assert(touch_buf(q, u, j, k));
    }
}

// ---------------------------------------------------------------- The witness
/// **`conflicts_text` holds of the two-GPU run's deployment**, given that every view lies in its
/// table buffers' bytes.
pub proof fn lemma_split_conflicts(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        forall|q: nat, args: Args|
            q < 2 && #[trigger] args_ok(d_split(g1, p, z, codec), q, args) ==> placed(
                d_split(g1, p, z, codec),
                q,
                args,
            ),
    ensures
        conflicts_text(d_split(g1, p, z, codec)),
{
    lemma_split_c1(g1, p, z, codec);
    lemma_split_c2(g1, p, z, codec);
}

proof fn lemma_split_c1(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        forall|q: nat, args: Args|
            q < 2 && #[trigger] args_ok(d_split(g1, p, z, codec), q, args) ==> placed(
                d_split(g1, p, z, codec),
                q,
                args,
            ),
    ensures
        c1_text(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_plans(g1, p, z, codec);
    assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
        is_ev(d, q, u, j) && args_ok(d, q, args) implies #[trigger] touched(
        m,
        args,
        event_of(d, q, u, j),
    ).subset_of(frame_bytes(d, q, args)) by {
        lemma_split_unit_events(g1, p, z, codec, q, u);
        assert forall|x: Addr|
            touched(m, args, event_of(d, q, u, j)).contains(x) implies frame_bytes(
            d,
            q,
            args,
        ).contains(x) by {
            lemma_unit_bytes(d, q, u, j, args, m, x);
            let k = choose|k: nat|
                touch_buf(q, u, j, k) && #[trigger] buffer_bytes(
                    args,
                    d.plans[q as int].frame,
                    BufferId(k),
                ).contains(x);
            lemma_table_frame(z, codec, q, u, j, k);
            assert(d.plans[q as int].frame.buffers.contains_key(BufferId(k)));
        }
    }
}

proof fn lemma_split_c2(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        forall|q: nat, args: Args|
            q < 2 && #[trigger] args_ok(d_split(g1, p, z, codec), q, args) ==> placed(
                d_split(g1, p, z, codec),
                q,
                args,
            ),
    ensures
        c2_text(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_plans(g1, p, z, codec);
    assert forall|q: nat, u: int, j: int, v: int, k: int, args: Args, m1: Mem, m2: Mem|
        is_ev(d, q, u, j) && is_ev(d, q, v, k) && args_ok(d, q, args) && unordered_ev(
            d,
            q,
            u,
            j,
            v,
            k,
        ) implies #[trigger] views_write_bytes(m1, args, event_of(d, q, u, j).writes).disjoint(
        #[trigger] touched(m2, args, event_of(d, q, v, k)),
    ) by {
        lemma_split_unit_events(g1, p, z, codec, q, u);
        lemma_split_unit_events(g1, p, z, codec, q, v);
        assert forall|x: Addr|
            !(views_write_bytes(m1, args, event_of(d, q, u, j).writes).contains(x) && touched(
                m2,
                args,
                event_of(d, q, v, k),
            ).contains(x)) by {
            if views_write_bytes(m1, args, event_of(d, q, u, j).writes).contains(x) && touched(
                m2,
                args,
                event_of(d, q, v, k),
            ).contains(x) {
                lemma_unit_writes(d, q, u, j, args, m1, x);
                lemma_unit_bytes(d, q, v, k, args, m2, x);
                let k1 = choose|k1: nat|
                    writes_buf(q, u, j, k1) && #[trigger] buffer_bytes(
                        args,
                        d.plans[q as int].frame,
                        BufferId(k1),
                    ).contains(x);
                let k2 = choose|k2: nat|
                    touch_buf(q, v, k, k2) && #[trigger] buffer_bytes(
                        args,
                        d.plans[q as int].frame,
                        BufferId(k2),
                    ).contains(x);
                lemma_table_frame(z, codec, q, u, j, k1);
                lemma_table_frame(z, codec, q, v, k, k2);
                lemma_bufs_disjoint(
                    d,
                    q,
                    args,
                    k1,
                    k2,
                    x,
                    SplitRun { reference_graph: g1, p, z, codec },
                );
                if u != v {
                    lemma_shared_buf_meets(
                        SplitRun { reference_graph: g1, p, z, codec },
                        q,
                        u,
                        j,
                        v,
                        k,
                        k1,
                    );
                }
                lemma_table(q, u, j, v, k, k1);
            }
        }
    }
}

/// How many of unit `u`'s event views are its ports, and its outputs: none of a copy's, whose event
/// moves its side views.
pub open spec fn seen_ports(f: crate::flow::FlowUnit) -> (int, int) {
    if f.split is Moved {
        (0, 0)
    } else {
        (f.ports.len() as int, f.outs.len() as int)
    }
}

/// **The witness**: the two-GPU run's deployment meets `conflicts_text` for every shape `z` with
/// `shape_ok(z)`. No other premise: the pinned frames keep every view in its buffer
/// (`startup_frames::lemma_frame_regions`).
pub proof fn lemma_split_conflicts_shape(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
)
    requires
        shape_ok(z),
    ensures
        conflicts_text(d_split(g1, p, z, codec)),
{
    assert forall|q: nat, args: Args|
        q < 2 && #[trigger] args_ok(d_split(g1, p, z, codec), q, args) implies placed(
        d_split(g1, p, z, codec),
        q,
        args,
    ) by {
        lemma_split_placed(g1, p, z, codec, q, args);
    }
    lemma_split_conflicts(g1, p, z, codec);
}

// ---------------------------------------------------------------- The core's plan_accesses_safe
/// An event's tables, its `int_post` footprint, its reads' footprint and its write bytes lie in
/// what it touches.
proof fn lemma_in_touched(m: Mem, args: Args, e: AtomicEvent)
    ensures
        pre_tables(m, args, e).subset_of(touched(m, args, e)),
        asserts_footprint(m, args, e.int_post).subset_of(touched(m, args, e)),
        views_footprint(m, args, e.reads).subset_of(touched(m, args, e)),
        views_write_bytes(m, args, e.writes).subset_of(touched(m, args, e)),
{
    assert forall|x: Addr| views_index_words(args, e.reads).contains(x) implies views_footprint(
        m,
        args,
        e.reads,
    ).contains(x) by {
        let o = choose|o: int|
            0 <= o < e.reads.len() && #[trigger] view_index_words(args, e.reads[o]).contains(x);
        lemma_index_in_footprint(m, args, e.reads[o], x);
    }
}

/// Every view of a placed event is defined, at any memory.
proof fn lemma_event_defined(d: Deployment, q: nat, u: int, j: int, args: Args, m: Mem)
    requires
        placed(d, q, args),
        0 <= u < d.plans[q as int].units.len(),
        0 <= j < contract_of(d, q, u).events.len(),
    ensures
        views_defined(m, args, event_of(d, q, u, j).reads),
        views_defined(m, args, event_of(d, q, u, j).writes),
{
    let e = event_of(d, q, u, j);
    assert forall|o: int| 0 <= o < e.reads.len() implies view_defined(
        m,
        args,
        #[trigger] e.reads[o],
    ) by {
        assert(view_inside(args, event_of(d, q, u, j).reads[o], touch_bytes_of(d, q, u, j, args)));
        lemma_inside_defined(m, args, e.reads[o], touch_bytes_of(d, q, u, j, args));
    }
    assert forall|o: int| 0 <= o < e.writes.len() implies view_defined(
        m,
        args,
        #[trigger] e.writes[o],
    ) by {
        assert(view_inside(args, event_of(d, q, u, j).writes[o], write_bytes_of(d, q, u, j, args)));
        lemma_inside_defined(m, args, e.writes[o], write_bytes_of(d, q, u, j, args));
    }
}

/// **In the two-GPU run's deployment** every event stays in its frame (`c1_text`) and its views are
/// defined (the pinned frames place each view, and a placed view is defined).
proof fn lemma_split_c1_ok(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        events_within_buffers(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_conflicts_shape(g1, p, z, codec);
    lemma_split_plans(g1, p, z, codec);
    assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
            && args_ok(d, q, args) && ints_hold(
            contract_of(d, q, u).events[j].int_pre,
            m,
            args,
        ) implies #[trigger] event_within_buffers(d, q, u, j, args, m) by {
        let e = event_of(d, q, u, j);
        assert(is_ev(d, q, u, j));
        assert(touched(m, args, event_of(d, q, u, j)).subset_of(frame_bytes(d, q, args)));
        lemma_in_touched(m, args, e);
        lemma_split_placed(g1, p, z, codec, q, args);
        lemma_event_defined(d, q, u, j, args, m);
    }
}

/// **In the two-GPU run's deployment** what an event writes misses every table and `int_post` byte
/// of an event it is unordered with (both lie in what that event touches, which `c2_text` keeps
/// apart).
proof fn lemma_split_c2a_ok(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        unordered_spare_index_words(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_conflicts_shape(g1, p, z, codec);
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) implies #[trigger] spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2) by {
        assert(is_ev(d, q, u, j) && is_ev(d, q, u2, j2) && unordered_ev(d, q, u, j, u2, j2));
        assert(views_write_bytes(m1, args, event_of(d, q, u, j).writes).disjoint(
            touched(m2, args, event_of(d, q, u2, j2)),
        ));
        lemma_in_touched(m2, args, event_of(d, q, u2, j2));
    }
}

/// **In the two-GPU run's deployment** what an event writes misses all an unordered event reads and
/// writes.
proof fn lemma_split_c2b_ok(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        unordered_writes_disjoint(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_conflicts_shape(g1, p, z, codec);
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) && facts_place(
            contract_of(d, q, u2).events[j2],
            m2,
            args,
        ) implies #[trigger] writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2) by {
        assert(is_ev(d, q, u, j) && is_ev(d, q, u2, j2) && unordered_ev(d, q, u, j, u2, j2));
        assert(views_write_bytes(m1, args, event_of(d, q, u, j).writes).disjoint(
            touched(m2, args, event_of(d, q, u2, j2)),
        ));
        lemma_in_touched(m2, args, event_of(d, q, u2, j2));
    }
}

/// **The core's `plan_accesses_safe` holds of the two-GPU run's deployment** for every shape with
/// `shape_ok`; no other premise.
pub proof fn lemma_split_conflicts_ok(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        plan_accesses_safe(d_split(g1, p, z, codec)),
{
    lemma_split_c1_ok(g1, p, z, codec);
    lemma_split_c2a_ok(g1, p, z, codec);
    lemma_split_c2b_ok(g1, p, z, codec);
    reveal(plan_accesses_safe);
}

// ---------------------------------------------------------------- writes_apart
/// A buffer a unit writes, touches or states a fact on is in its plan's frame
/// (`events_touch_own_devices`; an event that states a fact has one launch).
proof fn lemma_touch_in_frame(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    u: int,
    b: BufferId,
)
    requires
        q < 2,
        0 <= u < d_split(g1, p, z, codec).plans[q as int].units.len(),
        events_write(contract_of(d_split(g1, p, z, codec), q, u), b) || unit_touches(
            contract_of(d_split(g1, p, z, codec), q, u),
            b,
        ),
    ensures
        d_split(g1, p, z, codec).plans[q as int].frame.buffers.contains_key(b),
{
    let d = d_split(g1, p, z, codec);
    let k = contract_of(d, q, u);
    let qi = q as int;
    crate::launches::lemma_split_launches(g1, p, z, codec);
    lemma_split_plans(g1, p, z, codec);
    lemma_split_unit_events(g1, p, z, codec, q, u);
    assert(contract_of(d, qi as nat, u) == k);
    if events_write(k, b) {
        let (j, r) = choose|j: int, r: int|
            0 <= j < k.events.len() && 0 <= r < k.events[j].writes.len() && cells_in(
                #[trigger] k.events[j].writes[r].write_units,
                b,
            );
        let c = choose|c: int|
            0 <= c < k.events[j].writes[r].write_units.len() && (
            #[trigger] k.events[j].writes[r].write_units[c]).buffer == b;
        assert(cells_touch(k.events[j].writes[r].write_units, b));
        assert(view_touches(k.events[j].writes[r], b));
        assert(event_touches(k.events[j], b));
        assert(event_on_devices(d.plans[qi].frame, contract_of(d, qi as nat, u).events[j]));
    } else {
        assert(unit_touches(k, b));
        reveal(unit_touches);
        let j = choose|j: int|
            0 <= j < k.events.len() && (event_touches(#[trigger] k.events[j], b) || event_states(
                k.events[j],
                b,
            ));
        assert(event_on_devices(d.plans[qi].frame, contract_of(d, qi as nat, u).events[j]));
        if !event_touches(k.events[j], b) {
            assert(k.events[j] == event_of(d, q, u, j));
            if !(q == 1 && (u == 10 || u == 11 || u == 24)) {
                assert(j == 0);
                assert(event_of(d, q, u, 0).int_pre.len() == 0);
                assert(event_of(d, q, u, 0).int_post.len() == 0);
                assert(false);
            }
            assert(k.events[j].launches.len() == 1);
        }
    }
}

/// **The two-GPU run's frames keep a unit's buffers apart**: at any arguments its frame admits, a
/// buffer a unit writes and a different one it touches share no byte (each is its own allocation).
pub proof fn lemma_split_writes_apart(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
)
    requires
        q < 2,
        args_ok(d_split(g1, p, z, codec), q, args),
    ensures
        writes_apart(d_split(g1, p, z, codec), q, args),
{
    let d = d_split(g1, p, z, codec);
    let f = d.plans[q as int].frame;
    lemma_split_plans(g1, p, z, codec);
    lemma_load_frame(z);
    lemma_serve_frame(z);
    assert forall|u: int, b1: BufferId, b2: BufferId|
        #![trigger events_write(contract_of(d, q, u), b1), unit_touches(contract_of(d, q, u), b2)]
        0 <= u < d.plans[q as int].units.len() && b1 != b2 && events_write(contract_of(d, q, u), b1)
            && unit_touches(contract_of(d, q, u), b2) implies buffer_bytes(args, f, b1).disjoint(
        buffer_bytes(args, f, b2),
    ) by {
        lemma_touch_in_frame(g1, p, z, codec, q, u, b1);
        lemma_touch_in_frame(g1, p, z, codec, q, u, b2);
        assert(f.buffers[b1] == own_buffer(b1.0) && f.buffers[b2] == own_buffer(b2.0));
        assert(f.buffers[b1].alloc != f.buffers[b2].alloc);
    }
    reveal(writes_apart);
}

} // verus!

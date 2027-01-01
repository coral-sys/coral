//! **What a channel delivered is in a record's memory at any point**, where an
//! event starts or ends, also one with no entry on the region's GPU.
//!
//! `log_left` speaks at entries of a GPU's log. A record's memory is spoken of at events: where a
//! unit starts (its first event's start) and where the record ends (its last event's end). A log
//! position `n` is the point of event `e` for byte `x` (`at_point`) when each entry before `n` that
//! may change `x` holds only events before the point, and each entry from `n` on that may change it
//! holds none. Where a record stands in a GPU's log (`record_pos`, staged-copies) is such an `n`
//! for each of its events when the record's own entries spare `x` (`lemma_record_point`).
//! `lemma_byte_at` lands a byte of `log_left(n)` in the memory at the point, and `lemma_region_at`
//! a whole channel. A region that the record's own copy writes, such as a device block of the
//! record, lands at the points after that copy (`lemma_record_region_after`): there the record
//! stands right after the copy's entry.
//!
//! This file sits under `logs_there` and takes `unfinished_physical`, like it: nothing that helps
//! to prove `unfinished_physical` may use it.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::{channel, content, lemma_left, Patch, StagedRegion};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::record_pos::record_pos;
use vstd::prelude::*;

verus! {

/// Occurrence `f` is before the point: before the start of `e`, or, at its end, `e` itself too.
// verus-lint: allow(no-new-open-spec): a landing's caller shows its writers are before the point
pub open spec fn before_point(f: EventRef, pt: (EventRef, bool)) -> bool {
    ref_lt(f, pt.0) || (pt.1 && f == pt.0)
}

/// The memory at the point: where `e` starts, or where it ends.
// verus-lint: allow(no-new-open-spec): a landing's caller reads the event's own memory from it
pub open spec fn mem_at_point(r: Run, pt: (EventRef, bool)) -> Mem {
    let (e, end) = pt;
    let ev = r.invocations[e.step as int].units[e.unit as int].events[e.local as int];
    if end {
        ev.m1
    } else {
        ev.m0
    }
}

/// **Log position `n` of GPU `g` is the point of `e` for byte `x`**: an entry before `n` that may
/// change `x` holds only occurrences before the point, and one from `n` on holds none.
pub closed spec fn at_point(
    d: Deployment,
    r: Run,
    g: DeviceId,
    n: int,
    pt: (EventRef, bool),
    x: Addr,
) -> bool {
    &&& r.logs.contains_key(g) && 0 <= n <= r.logs[g].len()
    &&& forall|t: int, f: EventRef|
        0 <= t < n && #[trigger] entry_has(r.logs[g][t], f) && !leaves(d, r, r.logs[g][t], x)
            ==> before_point(f, pt)
    &&& forall|t: int, f: EventRef|
        n <= t < r.logs[g].len() && #[trigger] entry_has(r.logs[g][t], f) && !leaves(
            d,
            r,
            r.logs[g][t],
            x,
        ) ==> !before_point(f, pt)
}

/// An entry of `g`'s log that stores `x`, between the last stager `nw` of `x` before `n` and the
/// point, cannot be: before `nw` the log order refuses it, at `nw` the entry holds `w` alone, after
/// it the entry leaves `x` (`lemma_last_stager`), and from `n` on `at_point` refuses it.
proof fn lemma_no_store_between(
    d: Deployment,
    r: Run,
    k: nat,
    nn: (int, int),
    pt: (EventRef, bool),
    x: Addr,
    f: EventRef,
)
    requires
        records_ctx(d, r, k),
        logs_ordered(r),
        at_point(d, r, x.device, nn.0, pt, x),
        0 <= nn.1 < nn.0,
        stages(r.logs[x.device][nn.1], x) && !off_step_stream(r.logs[x.device][nn.1]),
        forall|m: int| nn.1 < m < nn.0 ==> leaves(d, r, #[trigger] r.logs[x.device][m], x),
        !is_host(d.devices, x.device),
        f.step <= k,
        in_records(r, f),
        ref_lt(r.logs[x.device][nn.1]->Op_at, f),
        before_point(f, pt),
    ensures
        !event_rec(r, f).stores.contains(x),
{
    let g = x.device;
    let (n, nw) = nn;
    let w = r.logs[g][nw]->Op_at;
    if event_rec(r, f).stores.contains(x) {
        let t = lemma_store_logged(d, r, k, f, x);
        if off_step_stream(r.logs[g][t]) {
            lemma_copy_spares(d, r, k, (g, t, nw), x);
        }
        assert(!leaves(d, r, r.logs[g][t], x));
        assert(entry_has(r.logs[g][t], f));
        assert(t < n);
        assert(logged(r.logs, g, nw, w)) by {
            reveal(entry_has);
        }
        if t < nw {
            assert(ref_lt(f, w)) by {
                reveal(logs_ordered);
            }
        } else if t == nw {
            assert(f == w) by {
                reveal(entry_has);
            }
        }
    }
}

/// **A byte of what `g`'s log left at the point's position is in the memory at the point.**
proof fn lemma_byte_at(
    d: Deployment,
    r: Run,
    k: nat,
    g: DeviceId,
    n: int,
    pt: (EventRef, bool),
    x: Addr,
)
    requires
        records_ctx(d, r, k),
        pt.0.step <= k,
        in_records(r, pt.0),
        at_point(d, r, g, n, pt, x),
        log_left(d, r, g, n).bytes.contains_key(x),
    ensures
        mem_at_point(r, pt).bytes.contains_key(x),
        mem_at_point(r, pt).bytes[x] == log_left(d, r, g, n).bytes[x],
{
    let nw = lemma_last_stager(d, r, g, n, x);
    let w = r.logs[g][nw]->Op_at;
    assert(submitted_launches_ok(d, r) && logs_ordered(r)) by {
        reveal(records_ctx);
        lemma_submission_prefix_rules(d, r);
    }
    assert(entry_has(r.logs[g][nw], w)) by {
        reveal(entry_has);
    }
    assert(before_point(w, pt));
    assert(is_event(d, r, w));
    lemma_stager_ends(d, r, k, (g, nw), x);
    if pt.1 && w == pt.0 {
    } else {
        assert forall|f: EventRef| #[trigger]
            in_records(r, f) && ref_lt(w, f) && ref_lt(f, pt.0) implies !event_rec(
            r,
            f,
        ).stores.contains(x) by {
            lemma_no_store_between(d, r, k, (n, nw), pt, x, f);
        }
        lemma_byte_stands(d, r, k, w, pt.0, x);
        if pt.1 {
            lemma_no_store_between(d, r, k, (n, nw), pt, x, pt.0);
            let i = lemma_event_did(d, r, k, pt.0);
        }
    }
}

/// **The region that a channel delivered, up to the point's position, is in the memory at the
/// point**, read as bytes.
proof fn lemma_region_at(
    d: Deployment,
    r: Run,
    k: nat,
    g: StagedRegion,
    n: int,
    ps: Seq<Patch>,
    pt: (EventRef, bool),
)
    requires
        records_ctx(d, r, k),
        pt.0.step <= k,
        in_records(r, pt.0),
        channel(d, r, g, n, ps),
        content(ps, g.len) is Some,
        forall|j: int|
            0 <= j < g.len ==> at_point(d, r, g.gpu, n, pt, #[trigger] addr_plus(g.at, j)),
    ensures
        read_bytes(mem_at_point(r, pt), g.at, g.len) == content(ps, g.len),
{
    lemma_left(d, r, g, n, ps);
    let left = log_left(d, r, g.gpu, n);
    let m = mem_at_point(r, pt);
    let b = content(ps, g.len)->Some_0;
    assert(read_bytes(left, g.at, g.len) == Some(b));
    assert forall|j: int| 0 <= j < g.len implies #[trigger] m.bytes.contains_key(addr_plus(g.at, j))
        && m.bytes[addr_plus(g.at, j)] == b[j] by {
        assert(left.bytes.contains_key(addr_plus(g.at, j)));
        lemma_byte_at(d, r, k, g.gpu, n, pt, addr_plus(g.at, j));
    }
    let s = Seq::new(g.len, |j: int| m.bytes[addr_plus(g.at, j)]);
    assert(read_bytes(m, g.at, g.len) == Some(s));
    assert(b.len() == g.len);
    assert forall|j: int| 0 <= j < g.len implies #[trigger] s[j] == b[j] by {
        assert(m.bytes.contains_key(addr_plus(g.at, j)));
    }
    assert(s =~= b);
}

/// The finished records of a run meet what `logs_there` asks of them (`records_ctx`).
proof fn lemma_ctx(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        copy_peers_host(d) && copies_off_staged(d, r),
    ensures
        records_ctx(d, r, k),
{
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    lemma_records_chained(d, r, k);
    reveal(records_ctx);
}

/// **Where a unit starts, and where a record ends**, as points: unit `u` of record `q` starts where
/// its first event does, and the record ends where its last unit's last event does.
proof fn lemma_unit_points(d: Deployment, r: Run, k: nat, q: int, u: int)
    requires
        unfinished_physical(d, r, k),
        0 <= q <= k,
        0 <= u < r.invocations[q].units.len(),
    ensures
        in_records(r, EventRef { step: q as nat, unit: u as nat, local: 0 }),
        mem_at_point(r, (EventRef { step: q as nat, unit: u as nat, local: 0 }, false)) == entry(
            r.invocations[q].units[u],
        ),
        ({
            let l = (r.invocations[q].units.len() - 1) as nat;
            let z = EventRef {
                step: q as nat,
                unit: l,
                local: (r.invocations[q].units[l as int].events.len() - 1) as nat,
            };
            in_records(r, z) && mem_at_point(r, (z, true)) == invocation_exit(r.invocations[q])
        }),
{
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    lemma_records_chained(d, r, k);
    let l = r.invocations[q].units.len() - 1;
    lemma_unit_chained_ok(d, r, k, q, u);
    lemma_unit_chained_ok(d, r, k, q, l);
}

/// Unit `u` of record `q` has an event.
proof fn lemma_unit_chained_ok(d: Deployment, r: Run, k: nat, q: int, u: int)
    requires
        records_chained(d, r, k),
        0 <= q <= k,
        0 <= u < r.invocations[q].units.len(),
    ensures
        r.invocations[q].units[u].events.len() >= 1,
{
    lemma_unit_chained(d, r, k, q, u);
}

/// **Where record `k` stands is the point of each of its events for byte `x`**, at its start or
/// its end, when the record's entries spare `x`: an entry before it that may change `x` is of an
/// earlier record, one from it on of a later record. A copy-stream entry leaves every byte
/// (`leaves`).
proof fn lemma_record_point(
    d: Deployment,
    r: Run,
    g: DeviceId,
    n: int,
    k: nat,
    pt: (EventRef, bool),
    x: Addr,
)
    requires
        record_pos(r, g, n, k),
        pt.0.step == k,
        forall|t: int, f: EventRef|
            0 <= t < r.logs[g].len() && #[trigger] entry_has(r.logs[g][t], f) && f.step == k
                ==> leaves(d, r, r.logs[g][t], x),
    ensures
        at_point(d, r, g, n, pt, x),
{
    reveal(record_pos);
}

/// **A record whose entries on a region's GPU spare the region has, from a channel at where it
/// stands, the region's content at each of its points.** `n` is where record `pt.0.step`, one of
/// the first `k + 1`, stands on the region's GPU and the channel's position.
proof fn lemma_record_region(
    d: Deployment,
    r: Run,
    k: nat,
    g: StagedRegion,
    n: int,
    ps: Seq<Patch>,
    pt: (EventRef, bool),
)
    requires
        unfinished_physical(d, r, k),
        copy_peers_host(d) && copies_off_staged(d, r),
        pt.0.step <= k,
        in_records(r, pt.0),
        record_pos(r, g.gpu, n, pt.0.step),
        channel(d, r, g, n, ps),
        content(ps, g.len) is Some,
        forall|t: int, f: EventRef, j: int|
            0 <= t < r.logs[g.gpu].len() && #[trigger] entry_has(r.logs[g.gpu][t], f) && f.step
                == pt.0.step && 0 <= j < g.len ==> leaves(
                d,
                r,
                r.logs[g.gpu][t],
                #[trigger] addr_plus(g.at, j),
            ),
    ensures
        read_bytes(mem_at_point(r, pt), g.at, g.len) == content(ps, g.len),
{
    assert forall|j: int| 0 <= j < g.len implies at_point(
        d,
        r,
        g.gpu,
        n,
        pt,
        #[trigger] addr_plus(g.at, j),
    ) by {
        assert forall|t: int, f: EventRef|
            0 <= t < r.logs[g.gpu].len() && #[trigger] entry_has(r.logs[g.gpu][t], f) && f.step
                == pt.0.step implies leaves(d, r, r.logs[g.gpu][t], addr_plus(g.at, j)) by {}
        lemma_record_point(d, r, g.gpu, n, pt.0.step, pt, addr_plus(g.at, j));
    }
    lemma_ctx(d, r, k);
    lemma_region_at(d, r, k, g, n, ps, pt);
}

/// **The region at each unit start and at the end of record `qu.0`**, one of the first `k + 1`,
/// when every entry of the record on the region's GPU spares it: one place `n` serves all of them.
/// `qu.1`: the unit.
pub proof fn lemma_record_unit_region(
    d: Deployment,
    r: Run,
    k: nat,
    g: StagedRegion,
    n: int,
    ps: Seq<Patch>,
    qu: (nat, int),
)
    requires
        unfinished_physical(d, r, k),
        copy_peers_host(d) && copies_off_staged(d, r),
        qu.0 <= k && 0 <= qu.1 < r.invocations[qu.0 as int].units.len(),
        record_pos(r, g.gpu, n, qu.0),
        channel(d, r, g, n, ps),
        content(ps, g.len) is Some,
        forall|t: int, f: EventRef, j: int|
            0 <= t < r.logs[g.gpu].len() && #[trigger] entry_has(r.logs[g.gpu][t], f) && f.step
                == qu.0 && 0 <= j < g.len ==> leaves(
                d,
                r,
                r.logs[g.gpu][t],
                #[trigger] addr_plus(g.at, j),
            ),
    ensures
        read_bytes(entry(r.invocations[qu.0 as int].units[qu.1]), g.at, g.len) == content(
            ps,
            g.len,
        ),
        read_bytes(invocation_exit(r.invocations[qu.0 as int]), g.at, g.len) == content(ps, g.len),
{
    let (q, u) = qu;
    lemma_unit_points(d, r, k, q as int, u);
    let l = (r.invocations[q as int].units.len() - 1) as nat;
    let z = EventRef {
        step: q,
        unit: l,
        local: (r.invocations[q as int].units[l as int].events.len() - 1) as nat,
    };
    lemma_record_region(d, r, k, g, n, ps, (EventRef { step: q, unit: u as nat, local: 0 }, false));
    lemma_record_region(d, r, k, g, n, ps, (z, true));
}

/// **A region that one entry of record `pt.0.step` writes, the entry just before where the record
/// stands, has the channel's content at each point after that entry's occurrences**, when every
/// other entry of the record on the region's GPU spares it. `n` is where the record, one of the
/// first `k + 1`, stands on the region's GPU and the channel's position; entry `n - 1` holds only
/// occurrences before the point.
pub proof fn lemma_record_region_after(
    d: Deployment,
    r: Run,
    k: nat,
    g: StagedRegion,
    n: int,
    ps: Seq<Patch>,
    pt: (EventRef, bool),
)
    requires
        unfinished_physical(d, r, k),
        copy_peers_host(d) && copies_off_staged(d, r),
        pt.0.step <= k,
        in_records(r, pt.0),
        0 < n && record_pos(r, g.gpu, n, pt.0.step),
        channel(d, r, g, n, ps),
        content(ps, g.len) is Some,
        forall|f: EventRef| #[trigger] entry_has(r.logs[g.gpu][n - 1], f) ==> before_point(f, pt),
        forall|t: int, f: EventRef, j: int|
            0 <= t < r.logs[g.gpu].len() && t != n - 1 && #[trigger] entry_has(r.logs[g.gpu][t], f)
                && f.step == pt.0.step && 0 <= j < g.len ==> leaves(
                d,
                r,
                r.logs[g.gpu][t],
                #[trigger] addr_plus(g.at, j),
            ),
    ensures
        read_bytes(mem_at_point(r, pt), g.at, g.len) == content(ps, g.len),
{
    reveal(record_pos);
    assert forall|j: int| 0 <= j < g.len implies at_point(
        d,
        r,
        g.gpu,
        n,
        pt,
        #[trigger] addr_plus(g.at, j),
    ) by {
        let x = addr_plus(g.at, j);
        assert forall|t: int, f: EventRef|
            0 <= t < n && #[trigger] entry_has(r.logs[g.gpu][t], f) && !leaves(
                d,
                r,
                r.logs[g.gpu][t],
                x,
            ) implies before_point(f, pt) by {
            if t != n - 1 {
                assert(f.step != pt.0.step);
            }
        }
        assert forall|t: int, f: EventRef|
            n <= t < r.logs[g.gpu].len() && #[trigger] entry_has(r.logs[g.gpu][t], f) && !leaves(
                d,
                r,
                r.logs[g.gpu][t],
                x,
            ) implies !before_point(f, pt) by {
            assert(f.step != pt.0.step);
        }
    }
    lemma_ctx(d, r, k);
    lemma_region_at(d, r, k, g, n, ps, pt);
}

} // verus!

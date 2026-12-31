//! The host-buffer waits of a run (`host_buffer_waits`), from what the runner's calls did with each
//! slot and outbox. The runner names, for each occurrence it submits, the one slot or outbox that
//! it touches and whether it writes it (`Touch`). Two facts then give the rule:
//!
//! - `touches_cover`: every host byte that an op's contract touches is in its own slot or outbox,
//!   or is a byte that no op writes (an inbox or a weight), and two slots or outboxes are equal or
//!   apart. The record builder's binding (each staged or read-back buffer at its slot) and the
//!   plans' static facts on host buffers give it.
//! - `range_waits`: two occurrences of different records on one slot or outbox, one writing, are
//!   joined through the logs. The runner proves it of its list (`record::last_use::pairs`): the
//!   fill waits for the last upload from its slot, the upload for its fill, the readback for the
//!   last host read of its outbox, the host read for its readback; and the writes of one range are
//!   on one log.
//!
//! Both are stated over occurrences and logs, not trace ops, so the runner states them of what it
//! submitted.
#[cfg(verus_keep_ghost)]
use super::parts::{
    host_buffer_waits, host_clash, joined_by_logs, lemma_host_buffer_waits_intro,
    occurrence_seen_by_log,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::BufferId;
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use coral_spec::execution::run::EventRef;
use vstd::prelude::*;

verus! {

/// The slot or outbox an occurrence touches (its host range), and whether it writes it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: proofs name it only"))]
pub ghost struct Touch {
    /// The slot's or outbox's bytes.
    pub range: ISet<Addr>,
    /// The occurrence writes it.
    pub writes: bool,
}

/// What the runner says each occurrence touches. `None`: it touches no slot or outbox.
pub type Touches = spec_fn(EventRef) -> Option<Touch>;

/// **Every host byte a contract touches is in the op's own slot or outbox, or no op writes it**,
/// and two slots or outboxes are equal or apart.
// verus-lint: allow(no-new-open-spec): opaque: the binding's and the static facts' conclusion; a proof reveals it
#[verifier::opaque]
pub open spec fn touches_cover(d: Deployment, r: Run, t: Touches) -> bool {
    &&& forall|i: int, b: BufferId, w: bool, x: Addr|
        0 <= i < r.trace.ops.len() && #[trigger] op_host_buffer(d, r, i, b, w, x) ==> (t(
            op_ref(r.trace.ops[i]),
        ) is Some && t(op_ref(r.trace.ops[i]))->Some_0.range.contains(x) && (w ==> t(
            op_ref(r.trace.ops[i]),
        )->Some_0.writes)) || (!w && forall|j: int|
            0 <= j < r.trace.ops.len() && (#[trigger] t(op_ref(r.trace.ops[j]))) is Some ==> !t(
                op_ref(r.trace.ops[j]),
            )->Some_0.range.contains(x))
    &&& forall|e1: EventRef, e2: EventRef|
        (#[trigger] t(e1)) is Some && (#[trigger] t(e2)) is Some ==> same_or_apart(
            t(e1)->Some_0.range,
            t(e2)->Some_0.range,
        )
}

/// Two ranges are equal or share no byte.
// verus-lint: allow(no-new-open-spec): one equation, read as is by touches_cover
pub open spec fn same_or_apart(a: ISet<Addr>, b: ISet<Addr>) -> bool {
    let ok = a == b || a.disjoint(b);
    ok
}

/// Occurrences `e1` and `e2` are joined through the logs `logs` (`joined_by_logs`, for
/// occurrences).
// verus-lint: allow(no-new-open-spec): opaque: joined_by_logs for occurrences; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn joined_occurrences(
    logs: IMap<DeviceId, SubmitLog>,
    e1: EventRef,
    e2: EventRef,
) -> bool {
    ||| exists|dev: DeviceId, n1: int, n2: int| #[trigger]
        logged(logs, dev, n1, e1) && #[trigger] logged(logs, dev, n2, e2) && entry_stream(
            logs[dev][n1],
        ) == entry_stream(logs[dev][n2])
    ||| exists|a: DeviceId, na: int, ma: int, o: EventRef, c: DeviceId, nc: int| #[trigger]
        logged(logs, a, na, e1) && #[trigger] logged(logs, c, nc, e2) && #[trigger] logged(
            logs,
            a,
            ma,
            o,
        ) && ((na < ma && entry_stream(logs[a][na]) == entry_stream(logs[a][ma])) || o == e1)
            && #[trigger] occurrence_seen_by_log(logs, a, o, c, nc)
}

/// **Two occurrences of different records on one slot or outbox, one writing, are joined through
/// the logs.**
// verus-lint: allow(no-new-open-spec): opaque: the runner proves it of its list; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn range_waits(logs: IMap<DeviceId, SubmitLog>, t: Touches) -> bool {
    forall|e1: EventRef, e2: EventRef|
        e1.step < e2.step && (#[trigger] t(e1)) is Some && (#[trigger] t(e2)) is Some && t(
            e1,
        )->Some_0.range == t(e2)->Some_0.range && (t(e1)->Some_0.writes || t(e2)->Some_0.writes)
            ==> joined_occurrences(logs, e1, e2)
}

/// **All uses of one slot or outbox are on one queue**, each an `Op`. The copies between a page and
/// its place in host memory have host memory of their own, which no step uses, and no such copy
/// uses the slots and outboxes of the steps. So where two calls of one GPU share a host byte, their
/// queue orders them.
// verus-lint: allow(no-new-open-spec): opaque: the runner proves it of its list; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn range_one_queue(logs: IMap<DeviceId, SubmitLog>, t: Touches) -> bool {
    forall|x: DeviceId, n: int, e: EventRef, x2: DeviceId, n2: int, e2: EventRef| #[trigger]
        logged(logs, x, n, e) && #[trigger] logged(logs, x2, n2, e2) && t(e) is Some && t(
            e2,
        ) is Some && t(e)->Some_0.range == t(e2)->Some_0.range ==> logs[x][n] is Op && entry_stream(
            logs[x][n],
        ) == entry_stream(logs[x2][n2])
}

/// Entry `n` of log `x` is an `Op` that stages bytes (an upload from a slot).
// verus-lint: allow(no-new-open-spec): one conjunction over one entry, read as is by range_knew and the cover
pub open spec fn staged_in(logs: IMap<DeviceId, SubmitLog>, x: DeviceId, n: int) -> bool {
    logs[x][n] is Op && logs[x][n]->Op_staged is Some
}

/// Entry `n2` of log `x` knew the `Done` of occurrence `e` of log `dev`, or of a touched occurrence
/// of a later entry of that log on the same queue (in session `sid`). A later entry on the other
/// queue would say nothing, since it may end first.
// verus-lint: allow(no-new-open-spec): opaque: one existential; the runner's pairs and the slots lemma reveal it
#[verifier::opaque]
pub open spec fn knew_from(
    logs: IMap<DeviceId, SubmitLog>,
    sid: SessionId,
    t: Touches,
    x: DeviceId,
    n2: int,
    e: EventRef,
    dev: DeviceId,
) -> bool {
    exists|n: int, m: int, o: EventRef, num: nat|
        ((n < m && entry_stream(logs[dev][n]) == entry_stream(logs[dev][m])) || o == e)
            && #[trigger] logged(logs, dev, n, e) && #[trigger] logged(logs, dev, m, o) && t(
            o,
        ) is Some && #[trigger] entry_known(logs[x][n2]).contains(Know::Done(sid, num, o, dev))
}

/// Two touches of one range, where the later one must know the earlier one: one writes and one
/// reads, or both are staged reads (two uploads from one slot).
// verus-lint: allow(no-new-open-spec): one conjunction over two touches, read as is by range_knew
pub open spec fn must_know(u1: Touch, staged1: bool, u2: Touch, staged2: bool) -> bool {
    let both_uploads = !u1.writes && !u2.writes && staged1 && staged2;
    u1.range == u2.range && (u1.writes != u2.writes || both_uploads)
}

/// Two staged reads of one range must know each other: the slot's last upload is over before the
/// next one.
pub proof fn lemma_uploads_must_know(u1: Touch, u2: Touch)
    requires
        u1.range == u2.range,
        !u1.writes && !u2.writes,
    ensures
        must_know(u1, true, u2, true),
{
}

/// **Every touch knows, through the logs, the earlier touches of its range that it must know**
/// (`must_know`).
// verus-lint: allow(no-new-open-spec): opaque: the runner proves it of its list; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn range_knew(logs: IMap<DeviceId, SubmitLog>, sid: SessionId, t: Touches) -> bool {
    forall|a: DeviceId, na: int, x: DeviceId, n2: int, e1: EventRef, e2: EventRef| #[trigger]
        logged(logs, a, na, e1) && #[trigger] logged(logs, x, n2, e2) && ref_lt(e1, e2) && t(
            e1,
        ) is Some && t(e2) is Some && must_know(
            t(e1)->Some_0,
            staged_in(logs, a, na),
            t(e2)->Some_0,
            staged_in(logs, x, n2),
        ) ==> knew_from(logs, sid, t, x, n2, e1, a)
}

/// Joined occurrences of two trace ops are joined trace ops.
proof fn lemma_joined_ops(r: Run, i: int, i2: int)
    requires
        joined_occurrences(r.logs, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])),
    ensures
        joined_by_logs(r, i, i2),
{
    reveal(joined_occurrences);
    reveal(joined_by_logs);
}

/// **The host-buffer waits from the runner's touches** (`host_buffer_waits`).
pub proof fn lemma_buffer_waits(d: Deployment, r: Run, t: Touches)
    requires
        touches_cover(d, r, t),
        range_waits(r.logs, t),
    ensures
        host_buffer_waits(d, r),
{
    assert forall|i: int, i2: int| #[trigger] host_clash(d, r, i, i2) implies joined_by_logs(
        r,
        i,
        i2,
    ) by {
        reveal(host_clash);
        let (b, b2, w, w2, x) = choose|b: BufferId, b2: BufferId, w: bool, w2: bool, x: Addr|
            (w || w2) && #[trigger] op_host_buffer(d, r, i, b, w, x) && #[trigger] op_host_buffer(
                d,
                r,
                i2,
                b2,
                w2,
                x,
            );
        let (e1, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
        reveal(touches_cover);
        assert(op_host_buffer(d, r, i, b, w, x) && op_host_buffer(d, r, i2, b2, w2, x));
        // The writer's byte is in its range. So the other op's byte is not outside every range, and
        // is in that op's own range. The two ranges meet, so they are the same.
        if w {
            assert(t(e1) is Some && t(e1)->Some_0.range.contains(x));
            if !(t(e2) is Some && t(e2)->Some_0.range.contains(x)) {
                assert(t(op_ref(r.trace.ops[i])) is Some);
                assert(false);
            }
        } else {
            assert(t(e2) is Some && t(e2)->Some_0.range.contains(x));
            if !(t(e1) is Some && t(e1)->Some_0.range.contains(x)) {
                assert(t(op_ref(r.trace.ops[i2])) is Some);
                assert(false);
            }
        }
        let (u1, u2) = (t(e1)->Some_0, t(e2)->Some_0);
        assert(!u1.range.disjoint(u2.range));
        assert(u1.range == u2.range);
        reveal(range_waits);
        assert(joined_occurrences(r.logs, e1, e2));
        lemma_joined_ops(r, i, i2);
    }
    lemma_host_buffer_waits_intro(d, r);
}

// ---------------------------------------------------------------- The last uses of a slot or
// outbox
/// The last write and the last read of one slot or outbox so far: the log, the entry and the
/// occurrence.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: proofs name it only"))]
pub ghost struct LastSlotUses {
    /// The last write.
    pub write: Option<(DeviceId, int, EventRef)>,
    /// The last read.
    pub read: Option<(DeviceId, int, EventRef)>,
}

/// The uses of every slot and outbox, keyed by its bytes.
pub type SlotUses = IMap<ISet<Addr>, LastSlotUses>;

/// The uses of range `k`; empty when it has no entry.
// verus-lint: allow(no-new-open-spec): one lookup with a default, read as is by `one_entry`
pub open spec fn last_uses_of(uses: SlotUses, k: ISet<Addr>) -> LastSlotUses {
    if uses.contains_key(k) {
        uses[k]
    } else {
        LastSlotUses { write: None, read: None }
    }
}

/// The last use of one kind (`w`: writes).
// verus-lint: allow(no-new-open-spec): one field by kind, read as is by `one_entry`
pub open spec fn last_use(b: LastSlotUses, w: bool) -> Option<(DeviceId, int, EventRef)> {
    if w {
        b.write
    } else {
        b.read
    }
}

} // verus!

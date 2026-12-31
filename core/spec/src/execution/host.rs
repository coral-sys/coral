//! What host work did: each host entry's work, the two trusted lines of assumption
//! `run-host-truthful` about its order and what it did to memory, and what is assumed of an upload
//! that sends what an earlier readback left in a host slot (`kept_slots_truthful`).
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{Deployment, contract_of, is_host};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{AtomicEvent, ints_hold, views_footprint, views_write_bytes};
#[cfg(verus_keep_ghost)]
use crate::execution::memory::{Addr, Args, DeviceId, Mem, MemRange, same_outside};
#[cfg(verus_keep_ghost)]
use crate::execution::run::{
    DeviceOp, EventRef, Run, SlotWord, unordered_ops_apart_before, contract_writes, engine_duties,
    finished, hb, host_back_to_back, host_named, host_order_ok, host_waits_ran, is_event,
    kept_from, kept_upload, logged, op_ref, parts, entry_facts_hold_below, run_fences,
    sent_what_was_left, submissions_at_most_once, submitted_launches_ok,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use crate::execution::run::past_run::{part_before, past_run};
use vstd::prelude::*;

pub use ran::HostWorkEntry;

/// `HostWorkEntry` alone: Verus gives a variant that carries data accessors without documentation,
/// so the module allows that and holds nothing else.
mod ran {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::execution::memory::MemRange;
    use vstd::prelude::*;

    verus! {

/// What one host entry's work was, as `HostSide` keeps it beside its host's log: a unit that read
/// `from` at host range `src` and left `after` in its slot's range `dst`; a read of slot range
/// `src` that returned `bytes`; or a note that the host saw earlier work done, which is no work.
pub enum HostWorkEntry {
    /// A host unit (`HostSide::run_host_unit`).
    Unit {
        /// The source's host range.
        src: MemRange,
        /// The bytes the unit was given.
        from: Seq<u8>,
        /// Its slot's range.
        dst: MemRange,
        /// The bytes it left in its slot.
        after: Seq<u8>,
    },
    /// A host read (`HostSide::run_host_read`).
    Read {
        /// The read slot's range.
        src: MemRange,
        /// The bytes the read returned.
        bytes: Seq<u8>,
    },
    /// A note that the host saw earlier work done (`HostSide::saw`): no work, and no trace op is at
    /// it.
    Saw,
}

} // verus!
}

verus! {

/// What host op `o` did, its entry's work being `w`. Running or done, a unit loaded only its
/// source's bytes (a host kernel's `run` reads nothing of its slot's old bytes: each kernel's duty,
/// `HostKernel::run`) and stored only its slot's, changing nothing else; once it finished, it
/// counts as having stored its whole slot, which holds `after`, and, if `named`, its source held
/// `from` when it started. `host_memory_truthful` gives for `named` that the names are honest, that
/// no op which does not come after it has a contract write in its source, and that no source shares
/// a byte with a slot (`names_honest`, `source_contract_unwritten`, `sources_apart`). A read loaded
/// only its slot's bytes, stored nothing and left memory as it was; once it finished, it had loaded
/// every byte of its slot (`B::slot_read` returns them all), and the bytes it returned are its
/// slot's when it started. A unit's `dst` is the range it writes: `run_host_unit` records its
/// slot's range, which `binds` makes exactly the contract's write extent (the slice kernel asks
/// `dst.len() == slice.len()`), so a slot longer than its block is never run and "its whole slot"
/// never reaches past the contract's write views.
// verus-lint: allow(no-new-open-spec): the text of assumption `run-host-truthful`; the producer lemmas reveal it
#[verifier::opaque]
pub open spec fn host_work_did(w: HostWorkEntry, o: DeviceOp, named: bool) -> bool {
    match w {
        HostWorkEntry::Unit { src, from, dst, after } => o.event.loads.subset_of(src.addrs())
            && o.event.stores.subset_of(dst.addrs()) && same_outside(
            o.event.m0,
            o.event.m1,
            o.event.stores,
        ) && (finished(o) ==> o.event.stores == dst.addrs() && holds_at(o.event.m1, dst, after) && (
        named ==> holds_at(o.event.m0, src, from))),
        HostWorkEntry::Read { src, bytes } => o.event.loads.subset_of(src.addrs()) && o.event.stores
            == ISet::<Addr>::empty() && o.event.m1 == o.event.m0 && (finished(o) ==> o.event.loads
            == src.addrs() && holds_at(o.event.m0, src, bytes)),
        HostWorkEntry::Saw => true,
    }
}

/// A unit's bytes are as long as its source range (a read: always).
// verus-lint: allow(no-new-open-spec): a term of `names_honest` and `source_unwritten`, which the producer lemmas read whole
pub open spec fn unit_sized(w: HostWorkEntry) -> bool {
    match w {
        HostWorkEntry::Unit { src, from, .. } => from.len() == src.len,
        HostWorkEntry::Read { .. } | HostWorkEntry::Saw => true,
    }
}

/// The byte a unit's work was given at address `a`, when its source holds `a` (and its bytes are as
/// long as its range).
// verus-lint: allow(no-new-open-spec): a term of `names_honest` and `source_unwritten`, which the producer lemmas read whole
pub open spec fn source_byte(w: HostWorkEntry, a: Addr) -> Option<u8> {
    match w {
        HostWorkEntry::Unit { src, from, .. } => if from.len() == src.len && src.addrs().contains(
            a,
        ) {
            Some(from[a.offset - src.base()])
        } else {
            None
        },
        HostWorkEntry::Read { .. } | HostWorkEntry::Saw => None,
    }
}

/// The names of the host units' sources in `ran` are honest: each unit's bytes are as long as its
/// source range, and two units given bytes at one address were given the same byte there (a fresh
/// name for each inbox block, one name for a weight). Owed by the names the session picks.
#[verifier::opaque]
pub open spec fn names_honest(ran: IMap<(DeviceId, int), HostWorkEntry>) -> bool {
    &&& forall|k: (DeviceId, int)| #[trigger] ran.contains_key(k) ==> unit_sized(ran[k])
    &&& forall|k1: (DeviceId, int), k2: (DeviceId, int), a: Addr|
        ran.contains_key(k1) && ran.contains_key(k2) && #[trigger] source_byte(ran[k1], a) is Some
            && #[trigger] source_byte(ran[k2], a) is Some ==> source_byte(ran[k1], a)
            == source_byte(ran[k2], a)
}

/// No op that does not come after op `i` has a contract write in the source of unit `w`: no op
/// ordered before `i`, and none that nothing orders against it. It speaks of contracts, each at its
/// op's own past, and not of what the ops stored, since at op `i` nobody has shown yet that an
/// unordered op keeps to its contract. The session gives it for every op, also one whose entry
/// facts are false (`sources_kept`).
#[verifier::opaque]
pub open spec fn source_contract_unwritten(
    d: Deployment,
    r: Run,
    w: HostWorkEntry,
    i: int,
) -> bool {
    forall|j: int, a: Addr|
        0 <= j < r.trace.ops.len() && j != i && !hb(d, run_fences(r), r.trace, i, j)
            && #[trigger] source_byte(w, a) is Some ==> !(#[trigger] contract_writes(
            d,
            past_run(d, r),
            j,
        ).contains(a))
}

/// Address `a` lies in the slot host work `w` wrote (a unit's `dst`) or read (a read's `src`).
// verus-lint: allow(no-new-open-spec): a term of `sources_apart`, which the producer lemmas read whole
pub open spec fn in_slot(w: HostWorkEntry, a: Addr) -> bool {
    match w {
        HostWorkEntry::Unit { dst, .. } => dst.addrs().contains(a),
        HostWorkEntry::Read { src, .. } => src.addrs().contains(a),
        HostWorkEntry::Saw => false,
    }
}

/// No unit's source shares a byte with a slot host work wrote or read (a slot's bytes change; a
/// source's must not). A slot that no host work names is not seen here; that no source meets one is
/// the caller's to keep (`host_memory_truthful`).
#[verifier::opaque]
pub open spec fn sources_apart(ran: IMap<(DeviceId, int), HostWorkEntry>) -> bool {
    forall|k1: (DeviceId, int), k2: (DeviceId, int), a: Addr|
        ran.contains_key(k1) && ran.contains_key(k2) && #[trigger] source_byte(ran[k1], a) is Some
            ==> !#[trigger] in_slot(ran[k2], a)
}

/// Every host entry names an event of the plan whose one part is on that host: a host log never
/// names a GPU's event, nor one with parts on two hosts. From the submission rules
/// (`submitted_launches_ok`: an entry's event has a part on its host) and the static fact that a
/// host event has one launch.
#[verifier::opaque]
pub open spec fn host_entries_own(d: Deployment, r: Run) -> bool {
    forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) ==> is_event(d, r, e) && forall|
            y: DeviceId,
        | #[trigger]
            parts(d, r, e).contains(y) <==> y == h
}

/// Trusted, assumption `run-host-truthful`, the thread's half: what running host work through
/// `run_host` (from `HostSide::run_host_unit`, whose work is the host kernel's verified `run`, and
/// `HostSide::run_host_read`, whose work is `B::slot_read`) says of the order and the log of host
/// work, for `ran` the work `HostSide` keeps with each entry of its log, joined over the hosts by
/// `Sides::ran` (keyed by `(host, number in its log)`). It says nothing of memory, so no data race
/// can make it false, and `contracts_apart` is proved from it. What the work did to memory is
/// `host_memory_truthful`.
///
/// First, when no occurrence is logged twice on one host (`submissions_at_most_once`) and every
/// host entry names an event whose one part is its host (`host_entries_own`), both proved from the
/// logs and the plan without this assumption: `host_order_ok` (a host part reported done had
/// finished and comes before every op of the entry whose call held that `Done` and of every later
/// entry of that log; a host log runs in order) and `host_waits_ran` (an earlier entry of a host
/// log whose later entry's op is in the trace has its op in the trace before it, finished: an entry
/// is made only after the work before it returned, and work that unwinds ends the session). Second,
/// always: every op of the trace with a part on a host is an entry of that host's log that `ran`
/// names (host work runs only inside `HostSide`'s calls, and between calls every unit that started
/// has its entry). Third, when no occurrence is logged twice, every host entry names an event of
/// its own host alone, and every entry's device takes part in what it names
/// (`submitted_launches_ok`): one host entry ran one op, so no later op has the name of an op that
/// a host log names. The last two conditions are asked because `submissions_at_most_once` speaks of
/// one log: an occurrence in the logs of two hosts runs twice.
#[verifier::opaque]
pub open spec fn host_thread_logged(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& submissions_at_most_once(r) && host_entries_own(d, r) ==> host_order_ok(d, r)
        && host_waits_ran(d, r)
    &&& forall|h: DeviceId, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(h) ==> exists|n: int| #[trigger]
            logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n))
    &&& submissions_at_most_once(r) && host_entries_own(d, r) && submitted_launches_ok(d, r)
        ==> forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() && host_named(d, r, i) ==> op_ref(#[trigger] r.trace.ops[i])
            != op_ref(#[trigger] r.trace.ops[i2])
}

/// The work `w` keeps to the views of its event `e`, at arguments `a` and memory `m`, once the
/// event's integer precondition holds there: a unit's source lies in the bytes that the read views
/// name and its slot is exactly the bytes that the write views name; a read's slot lies in the read
/// views' bytes. A `Saw` names no range.
#[verifier::opaque]
pub open spec fn work_in_views(w: HostWorkEntry, e: AtomicEvent, a: Args, m: Mem) -> bool {
    ints_hold(e.int_pre, m, a) ==> match w {
        HostWorkEntry::Unit { src, dst, .. } => src.addrs().subset_of(
            views_footprint(m, a, e.reads),
        ) && dst.addrs() == views_write_bytes(m, a, e.writes),
        HostWorkEntry::Read { src, .. } => src.addrs().subset_of(views_footprint(m, a, e.reads)),
        HostWorkEntry::Saw => true,
    }
}

/// All work of the run's host entries keeps to the views of its own event, at every memory. So the
/// contracts, which are what `unordered_ops_apart_before` keeps apart, name every byte that host
/// work used. Asked at every memory, it reads none of the run's. Owed by the session: a unit runs
/// only where it binds (`HostKernel::lemma_fits`).
#[verifier::opaque]
pub open spec fn host_works_in_views(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) ==> forall|m: Mem| #[trigger]
            work_in_views(
                ran[(h, n)],
                contract_of(
                    d,
                    r.trace.ops[i].plan,
                    r.trace.ops[i].unit as int,
                ).events[r.trace.ops[i].local as int],
                r.invocations[r.trace.ops[i].step as int].args,
                m,
            )
}

/// Trusted, assumption `run-host-truthful`, the memory's half: what the host work `ran` did to
/// memory. Its conditions, none proved with this assumption; without any one but
/// `host_entries_own`, which follows from others of them, the assumption would be false of a run
/// that a machine can make (`tests/skeleton`, `host_race_controls` and `cut_assumption_controls`):
/// - what every assumption about bytes asks (`engine_duties`): the submission rules (every wait the
///   plan asks for is in the logs; happens-before counts the plan's edges, so without them two
///   calls may be ordered in the plan and not on the machine); right arguments of the invocations
///   (one byte has one name within a machine, so a call on a GPU does not reach a slot under a
///   GPU's address); sealed plans (a call touches only buffers of its plan, and two events of one
///   invocation that the plan leaves unordered do not meet, a part that runs before its op is in
///   the trace included); a GPU's copy stream that carries the driver's copies alone
///   (`at_most_two_streams`); and what a collective's launches need of the arguments alone;
/// - no two calls that race among those that had started before `n` (`unordered_ops_apart_before`,
///   read of each call on its own past, proved call by call from the rules, `host_thread_logged`
///   and the device assumptions, up to `n` without this assumption's word at `n`);
/// - a host buffer has one use (`host_buffers_have_one_use`): only a host's own code and a driver's
///   copies name one. Another thread's copy into a slot may have begun before the trace names it,
///   and `early_parts_apart` does not see it: it asks of halves of collectives and of a host's own
///   code (`runs_early`);
/// - every host entry names an event of its own host (`host_entries_own`; it follows from three of
///   the others);
/// - host work kept to its events' views (`host_works_in_views`), since
///   `unordered_ops_apart_before` speaks of contracts, not of the ranges that host work was given.
///
/// Then, if no call with a false integer fact started before op `n` (`entry_facts_hold_below` of
/// the past run), a host op `i` that had ended before `n` started and whose entry `ran` names did
/// what `host_work_did` says, on its own past: from the memory that the ops ordered before it left
/// (`past_run`). For `n` at the end of the trace that is every host op, finished or not. And if no
/// call of the whole run had a false fact, a host op changes the trace's memory only at its stores
/// (`host_back_to_back`). A call with a false fact may write outside its contract, so of what ran
/// beside or after one the assumption says nothing; and `i` itself is below `n`, so its own facts
/// held and its work kept to its views. A `Saw` entry (`HostSide::saw`) has no work, and no trace
/// op is at it: it names no event (`entry_has` is false for a `Saw`), so no op is `logged` at it,
/// which is proved, not part of this assumption.
///
/// This is said of logs written by our wrapper, which hands over only an all-reduce sum or an
/// all-gather of at least one element, so no half ends before all have started unless an abort ends
/// it. That "before" and "started" are read off the trace is a convention of how a run is written
/// down, said at `ops_name_events`.
///
/// A unit's source bytes at its start are where the words of an inbox block and the bytes of every
/// weight enter the model; that clause holds when the names are honest (`names_honest`), no op that
/// does not come after the unit has a contract write in its source (`source_contract_unwritten`),
/// and no source shares a byte with a slot host work wrote or read (`sources_apart`).
///
/// The slice a unit reads and the range named as its source are one value (`HostCall::from`). That
/// clause also rests on duties of the caller that are not in the predicate, since no log shows
/// them. From the trace's first memory until the unit starts, no host write outside `run_host`
/// reaches the source range (a slot given out again there; none is, once the session's arena is
/// frozen); the source shares no byte with a slot; and its range is a name, an inbox block's or a
/// weight's, which holds no byte of a slot or of another name. For a weight, `from` is the
/// checkpoint's whole bytes of it, at the address that the invocation's frame gives its host
/// buffer, the same for every unit that reads it.
#[verifier::opaque]
pub open spec fn host_memory_truthful(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    let p = past_run(d, r);
    engine_duties(d, r) && host_buffers_have_one_use(d) && host_entries_own(d, r)
        && host_works_in_views(d, r, ran) ==> {
        &&& entry_facts_hold_below(d, p, r.trace.ops.len() as int) && unordered_ops_apart_before(
            d,
            p,
            r.trace.ops.len() as int,
        ) ==> host_back_to_back(d, r)
        &&& forall|h: DeviceId, e: int, i: int, n: int|
            is_host(d.devices, h) && #[trigger] part_before(d, r, i, h, n)
                && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(d, p, n)
                && #[trigger] logged(r.logs, h, e, op_ref(r.trace.ops[i])) && ran.contains_key(
                (h, e),
            ) ==> host_work_did(
                ran[(h, e)],
                p.trace.ops[i],
                names_honest(ran) && source_contract_unwritten(d, r, ran[(h, e)], i)
                    && sources_apart(ran),
            )
    }
}

/// Trusted, assumption `record-op`, with what assumption `std/drivers/ffi` says of mapped memory
/// (**mapped-coherence**): **an upload of a slot that a readback filled sent the bytes which that
/// readback left there.** Its conditions are those of `host_memory_truthful`, none proved with this
/// assumption, and each is needed: a call that races, or host work outside its views could write
/// the slot in between.
///
/// Our half is `kept_from`, one of the submission rules that `engine_duties` asks, and it speaks of
/// the logs alone: the readback `i0` filled just this slot, the upload's call had seen its end and
/// copied just this slot, and no other call writes there from the one to the end of the other.
///
/// Then, if no call with a false integer fact started before op `n` (`entry_facts_hold_below` of
/// the past run) and no two calls race among those that had started before `n`
/// (`unordered_ops_apart_before`), an upload `i` that had ended before `n` started, and before
/// which the readback `i0` stands in the trace, sent what the readback left (`sent_what_was_left`),
/// read on the readback's own past (`past_run`). For `n` at the end of the trace that is every such
/// upload that has an op. A call with a false fact may write outside its contract, into the slot
/// too, so of what ran beside or after one the assumption says nothing. It says nothing of whose
/// value the bytes are, and nothing of an upload whose op is not in the trace.
#[verifier::opaque]
pub open spec fn kept_slots_truthful(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    let p = past_run(d, r);
    engine_duties(d, r) && host_buffers_have_one_use(d) && host_entries_own(d, r)
        && host_works_in_views(d, r, ran) ==> forall|
        i: int,
        i0: int,
        dev: DeviceId,
        k: int,
        k0: int,
        n: int,
    |
        #![trigger part_before(d, r, i, dev, n), kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))]
        part_before(d, r, i, dev, n) && entry_facts_hold_below(d, p, n)
            && unordered_ops_apart_before(d, p, n) && 0 <= i0 < i && kept_upload(
            d,
            r,
            dev,
            k,
            op_ref(r.trace.ops[i]),
        ) && kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))
            ==> sent_what_was_left(r.logs[dev][k], p.trace.ops[i0].event.m1)
}

/// Memory `m` holds bytes `b` at range `r`.
#[verifier::opaque]
// verus-lint: allow(bytes): repeats the core memory model's bytes (Mem.bytes)
pub open spec fn holds_at(m: Mem, r: MemRange, b: Seq<u8>) -> bool {
    &&& b.len() == r.len
    &&& forall|i: int|
        0 <= i < b.len() ==> m.bytes.contains_key(Addr { device: r.device(), offset: r.base() + i })
            && #[trigger] m.bytes[Addr { device: r.device(), offset: r.base() + i }] == b[i]
}

/// The word a pointer to `a` gives.
// verus-lint: allow(no-new-open-spec): the core word of a pointer, as the core's SlotWord states it
pub open spec fn ptr_word(a: Addr) -> SlotWord {
    SlotWord::Ptr(Some(a))
}

} // verus!

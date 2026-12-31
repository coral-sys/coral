//! **An upload's integer facts, checked before its record is submitted** (`entries_checked`). Two
//! proofs take this premise: that a finished upload meets its facts at the op's own memory
//! (`upload_ends_fit`), and that it does at the record's memory (`host_meets`).
//!
//! A staged upload is one copy call, from its slot to its destination, with the slot's bytes
//! (`copy_entry`). The record check runs before any memory of the run exists, so it speaks of every
//! memory that holds those bytes at the slot (`upload_checked`), and each of the two proofs applies
//! it to its own memory (`lemma_checked_after`).
//!
//! Some facts read more than the staged words: those of the cache write also read the block table,
//! which earlier records put on the GPU. So the check also uses what the GPU's own log says of its
//! memory before the entry (`log_left`): each byte that an upload staged and to which no entry
//! since then may have stored. This is read off the log, so nobody has to note a table, an update
//! or a GPU, and it covers a submission that failed half way like any other.
//!
//! One log is enough. An op that stores on a GPU has a part there, so its entry is in that GPU's
//! log. This is because an op stores inside its write views, and each buffer that they name lies on
//! a device of the event's own launches, also for a collective, or on a copy's peer
//! (`events_touch_own_devices`). That peer is a host (`copy_peers_host`: the plan verifier refuses
//! a copy between two GPUs). Host work stores in host memory.
//!
//! **A copy between a page and the host's memory may run on the copy stream**, a queue of its own
//! (`off_step_stream`). The log does not say when it ran, so `log_left` is read off the steps'
//! queue alone: such an entry adds nothing and removes nothing. That it really removes nothing is a
//! fact of the session: it stores into no byte that was sent to a step
//! (`concurrent_copies::copies_off_staged`, given by `upload_fit::off_staged`).
//!
//! The two proofs use the log's order differently. **At the record's memory** no order of the trace
//! is needed: a record's memory is made in the plans' order, each record starting where the one
//! before it ended, and a GPU's log lists its occurrences in that order (`logs_ordered`). So an
//! update that a later record already sent is not in it (`host_meets::planned::logs_there`). **At
//! the upload's own start** the order of the steps' entries must be the order in which the GPU ran
//! them. It is, since `off_step_stream` excludes every entry that is not on their one stream.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, staged_mem, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, unit_host_built, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes, AtomicEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
use vstd::prelude::*;

mod controls;
pub mod last_stager;

verus! {

/// Entry `s` is one copy call of `bytes` from `slot` to `dst`, with the bytes staged at `dst`.
// verus-lint: allow(no-new-open-spec): the entry's form, which `entry_says` gives and the proofs about host-built units read
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
pub open spec fn copy_entry(
    s: Submission,
    code: Seq<u8>,
    slot: DevRange,
    dst: DevRange,
    bytes: Seq<u8>,
) -> bool {
    &&& s is Op && s->Op_sent == seq![copy_sent(code, seq![(slot, dst)])] && s->Op_staged == Some(
        staged_mem(dst, bytes),
    )
    &&& bytes.len() == slot.len() && slot.len() == dst.len()
}

// ---------------------------------------------------------------- What a log says of its device's
// memory
/// The bytes to which occurrence `e` may store: those of its write views, from any memory that
/// meets its integer precondition. No memory of the run is named. The plan verifier says in these
/// terms that a plan's events do not write a buffer (`never_written`, `only_upload_writes`).
pub closed spec fn may_store(d: Deployment, r: Run, e: EventRef) -> ISet<Addr> {
    let args = r.invocations[e.step as int].args;
    ISet::new(
        |x: Addr|
            exists|m: Mem|
                ints_hold(event_of(d, r, e).int_pre, m, args) && #[trigger] views_write_bytes(
                    m,
                    args,
                    event_of(d, r, e).writes,
                ).contains(x),
    )
}

/// The bytes to which log entry `s` may store: those of each occurrence that it holds, one or a
/// whole replay. A `Saw` holds none.
pub closed spec fn entry_stores(d: Deployment, r: Run, s: Submission) -> ISet<Addr> {
    ISet::new(
        |x: Addr| exists|e: EventRef| #[trigger] entry_has(s, e) && may_store(d, r, e).contains(x),
    )
}

/// **What the first `n` entries of `dev`'s log left in its memory**, as far as the log tells: the
/// bytes that uploads staged there, each as the last one left it. A byte to which another entry may
/// have stored since is left out, so every byte in it is known. A byte staged on another device is
/// left out too, since what is stored there later is in that device's log. An entry on the copy
/// stream is skipped.
pub closed spec fn log_left(d: Deployment, r: Run, dev: DeviceId, n: int) -> Mem
    decreases n,
{
    if n <= 0 {
        Mem { bytes: IMap::empty() }
    } else {
        let (m, s) = (log_left(d, r, dev, n - 1), r.logs[dev][n - 1]);
        if off_step_stream(s) {
            m
        } else if s is Op && s->Op_staged is Some {
            Mem {
                bytes: m.bytes.union_prefer_right(
                    s->Op_staged->Some_0.bytes.restrict(ISet::new(|x: Addr| x.device == dev)),
                ),
            }
        } else {
            Mem { bytes: m.bytes.remove_keys(entry_stores(d, r, s)) }
        }
    }
}

/// A byte that the write views of `e` name, from a memory `m` that meets its integer precondition,
/// is one that `e` may store to.
pub(in crate::session) proof fn lemma_may_store(d: Deployment, r: Run, e: EventRef, m: Mem, x: Addr)
    requires
        ints_hold(event_of(d, r, e).int_pre, m, r.invocations[e.step as int].args),
        views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes).contains(
            x,
        ),
    ensures
        may_store(d, r, e).contains(x),
{
}

/// A log entry may store to what each occurrence that it holds may store to.
pub(in crate::session) proof fn lemma_entry_stores(
    d: Deployment,
    r: Run,
    s: Submission,
    e: EventRef,
    x: Addr,
)
    requires
        entry_has(s, e),
        may_store(d, r, e).contains(x),
    ensures
        entry_stores(d, r, s).contains(x),
{
}

/// Right after the entry of a step's upload, `log_left` has each byte that it staged on its own
/// GPU, with the staged value.
pub proof fn lemma_left_staged(d: Deployment, r: Run, dev: DeviceId, n: int, x: Addr)
    requires
        n >= 0,
        r.logs[dev][n] is Op && r.logs[dev][n]->Op_staged is Some && !off_step_stream(
            r.logs[dev][n],
        ),
        r.logs[dev][n]->Op_staged->Some_0.bytes.contains_key(x),
        x.device == dev,
    ensures
        log_left(d, r, dev, n + 1).bytes.contains_key(x),
        log_left(d, r, dev, n + 1).bytes[x] == r.logs[dev][n]->Op_staged->Some_0.bytes[x],
{
}

/// Memory `m` holds every byte of `held`.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): opaque; one comparison of two memories
pub open spec fn has_bytes(m: Mem, held: Mem) -> bool {
    agree_on(held, m, held.bytes.dom())
}

/// The first `n` entries of `dev`'s log are the same in both runs, and so are the plan and the
/// arguments of each record to which one of them belongs.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn log_stays(a: Run, b: Run, dev: DeviceId, n: int) -> bool {
    forall|m: int|
        0 <= m < n ==> (#[trigger] b.logs[dev][m]) == a.logs[dev][m] && forall|e: EventRef|
         #[trigger]
            entry_has(a.logs[dev][m], e) ==> b.invocations[e.step as int].plan
                == a.invocations[e.step as int].plan && b.invocations[e.step as int].args
                == a.invocations[e.step as int].args
}

/// If the first `n` entries are the same, so are the first `k`, for `k` up to `n`.
pub proof fn lemma_shorter_stays(a: Run, b: Run, dev: DeviceId, n: int, k: int)
    requires
        log_stays(a, b, dev, n),
        k <= n,
    ensures
        log_stays(a, b, dev, k),
{
    // Two facts, not one: `log_stays` is an equation and a forall, and a solver that opens the
    // forall first does not see the equation's term, at which the premise is used.
    assert forall|m: int| 0 <= m < k implies (#[trigger] b.logs[dev][m]) == a.logs[dev][m] by {}
    assert forall|m: int, e: EventRef|
        0 <= m < k && #[trigger] entry_has(
            a.logs[dev][m],
            e,
        ) implies b.invocations[e.step as int].plan == a.invocations[e.step as int].plan
        && b.invocations[e.step as int].args == a.invocations[e.step as int].args by {
        assert(b.logs[dev][m] == a.logs[dev][m]);
    }
}

/// If the first `n` entries are the same, they left the same bytes on the GPU (`log_left`).
pub proof fn lemma_left_stays(d: Deployment, a: Run, b: Run, dev: DeviceId, n: int)
    requires
        log_stays(a, b, dev, n),
    ensures
        log_left(d, b, dev, n) == log_left(d, a, dev, n),
    decreases n,
{
    if n > 0 {
        lemma_shorter_stays(a, b, dev, n, n - 1);
        lemma_left_stays(d, a, b, dev, n - 1);
        let s = a.logs[dev][n - 1];
        assert(b.logs[dev][n - 1] == s);
        assert forall|e: EventRef| #[trigger] entry_has(s, e) implies may_store(d, b, e)
            == may_store(d, a, e) by {
            assert(may_store(d, b, e) =~= may_store(d, a, e));
        }
        assert(entry_stores(d, b, s) =~= entry_stores(d, a, s));
    }
}

// ---------------------------------------------------------------- The check
/// From every memory `m0` that meets the facts before copy event `e`, holds `bytes` at `slot` and
/// holds the bytes `held`, every memory `m1` that holds the staged bytes at `dst` and equals `m0`
/// elsewhere meets the facts after it. No memory of the run is named.
///
/// `held` is what the device's log left before the upload (`log_left`). A byte of it outside `dst`
/// is in `m1` too, by `same_outside`. That a table's buffer lies outside `dst` follows from the
/// record's homes (`allocation_ranges_ok`: two buffers of two allocations share no byte).
// verus-lint: allow(no-new-open-spec): the record check's result; its giver and the proofs about host-built units state it
// verus-lint: allow(bytes): the bytes staged in the slot
#[verifier::opaque]
pub open spec fn upload_checked(
    e: AtomicEvent,
    args: Args,
    slot: DevRange,
    dst: DevRange,
    bytes: Seq<u8>,
    held: Mem,
) -> bool {
    forall|m0: Mem, m1: Mem|
        #![trigger ints_hold(e.int_pre, m0, args), ints_hold(e.int_post, m1, args)]
        ints_hold(e.int_pre, m0, args) && holds_at(m0, slot@, bytes) && has_bytes(m0, held)
            && same_outside(m0, m1, dst.addrs()) && holds_at(m1, dst@, bytes) ==> ints_hold(
            e.int_post,
            m1,
            args,
        )
}

/// Entry `n` of `dev`'s log: if it is an upload that no host runs, its facts were checked at
/// its record's plan and arguments, from its own slot and bytes and from what the entries before it
/// left on the device.
// verus-lint: allow(no-new-open-spec): one entry's part of `entries_checked`, which the session keeps beside `entry_says`
#[verifier::opaque]
pub open spec fn entry_checked(d: Deployment, r: Run, dev: DeviceId, n: int) -> bool {
    let s = r.logs[dev][n];
    let st = r.invocations[s->Op_at.step as int];
    forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
        copy_entry(s, code, slot, dst, bytes) && !unit_host_built(d, st.plan, s->Op_at.unit as int)
            ==> upload_checked(
            contract_of(d, st.plan, s->Op_at.unit as int).events[s->Op_at.local as int],
            st.args,
            slot,
            dst,
            bytes,
            log_left(d, r, dev, n),
        )
}

/// Every operation in the logs was checked (`entry_checked`). The record check passes before any
/// entry of the record is submitted, and the session keeps this for each logged entry. An entry's
/// check reads only the entries before it, so it still holds in a longer log.
// verus-lint: allow(no-new-open-spec): the proofs about host-built units take it as a premise
#[verifier::opaque]
pub open spec fn entries_checked(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && (#[trigger] r.logs[dev][n]) is Op
            ==> entry_checked(d, r, dev, n)
}

/// **What one upload's check gives at two memories of the run**: the facts after the copy hold at
/// `m1`. `m0` is the memory from which the upload starts. It must hold what the entries before the
/// upload left, and nothing is required of it about a later record's update of a table.
// verus-lint: allow(bytes): the copy's code and the bytes staged in the slot
pub proof fn lemma_checked_after(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    m0: Mem,
    m1: Mem,
)
    requires
        entries_checked(d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        copy_entry(r.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        ({
            let e = r.logs[at.0][at.1]->Op_at;
            let st = r.invocations[e.step as int];
            &&& !unit_host_built(d, st.plan, e.unit as int)
            &&& ints_hold(
                contract_of(d, st.plan, e.unit as int).events[e.local as int].int_pre,
                m0,
                st.args,
            )
        }),
        holds_at(m0, c.1@, c.3),
        has_bytes(m0, log_left(d, r, at.0, at.1)),
        same_outside(m0, m1, c.2.addrs()),
        holds_at(m1, c.2@, c.3),
    ensures
        ({
            let e = r.logs[at.0][at.1]->Op_at;
            let st = r.invocations[e.step as int];
            ints_hold(
                contract_of(d, st.plan, e.unit as int).events[e.local as int].int_post,
                m1,
                st.args,
            )
        }),
{
    reveal(entries_checked);
    reveal(entry_checked);
    reveal(upload_checked);
}

} // verus!

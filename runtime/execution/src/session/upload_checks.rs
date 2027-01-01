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
//! memory before the entry (`log_left`, in `coral-runtime-staged-copies`): each byte that an upload
//! staged and to which no entry since then may have stored. It is read off the steps' queue alone.
//! That a copy on the copy stream removes nothing is a fact of the session: it stores into no byte
//! that was sent to a step (`concurrent_copies::copies_off_staged`, given by
//! `upload_fit::off_staged`).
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
use coral_spec::execution::kernel_contract::{ints_hold, AtomicEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::log_left;
use vstd::prelude::*;

mod controls;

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

/// Memory `m` holds every byte of `held`.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): opaque; one comparison of two memories
pub open spec fn has_bytes(m: Mem, held: Mem) -> bool {
    agree_on(held, m, held.bytes.dom())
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

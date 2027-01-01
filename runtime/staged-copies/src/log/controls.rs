//! **What `log_left` keeps and what it drops**: the last upload of a byte counts, a byte to which a
//! later entry may store is not known, and an entry on the copy stream adds and removes nothing.
#[cfg(verus_keep_ghost)]
use {
    super::*, coral_runtime_runner::runner::order::two_queues::off_step_stream,
    coral_spec::execution::memory::*, coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// **The last upload of a byte counts**: `log_left` does not give what an earlier update left.
proof fn lemma_last_upload_counts(d: Deployment, r: Run, dev: DeviceId, x: Addr)
    requires
        r.logs[dev].len() == 2 && x.device == dev,
        r.logs[dev][0] is Op && r.logs[dev][1] is Op && !off_step_stream(r.logs[dev][0])
            && !off_step_stream(r.logs[dev][1]),
        r.logs[dev][0]->Op_staged is Some && r.logs[dev][0]->Op_staged->Some_0.bytes.contains_key(
            x,
        ),
        r.logs[dev][1]->Op_staged is Some && r.logs[dev][1]->Op_staged->Some_0.bytes.contains_key(
            x,
        ),
    ensures
        log_left(d, r, dev, 1).bytes[x] == r.logs[dev][0]->Op_staged->Some_0.bytes[x],
        log_left(d, r, dev, 2).bytes[x] == r.logs[dev][1]->Op_staged->Some_0.bytes[x],
{
    reveal_with_fuel(log_left, 3);
}

/// **A byte to which a later entry may store is not known**, and neither is a staged byte on
/// another device.
proof fn lemma_stored_byte_unknown(d: Deployment, r: Run, dev: DeviceId, x: Addr, y: Addr)
    requires
        r.logs[dev].len() == 2,
        r.logs[dev][0] is Op && r.logs[dev][0]->Op_staged is Some && !off_step_stream(
            r.logs[dev][1],
        ),
        !(r.logs[dev][1] is Op && r.logs[dev][1]->Op_staged is Some),
        entry_stores(d, r, r.logs[dev][1]).contains(x),
        y.device != dev,
    ensures
        !log_left(d, r, dev, 2).bytes.contains_key(x),
        !log_left(d, r, dev, 2).bytes.contains_key(y),
{
    reveal_with_fuel(log_left, 3);
}

/// **A restore submitted between a table's upload and its reader removes nothing** (the honest
/// run). Entry 0 is the table's upload, entry 1 is a copy on the copy stream, wherever it writes,
/// and the reader's check reads what the first two left. If entry 1 were on the steps' queue, the
/// byte would be gone if the copy may store to it (`lemma_stored_byte_unknown`).
proof fn lemma_copy_between_passed_over(d: Deployment, r: Run, dev: DeviceId, x: Addr)
    requires
        r.logs[dev].len() == 3 && x.device == dev,
        r.logs[dev][0] is Op && r.logs[dev][0]->Op_staged is Some && !off_step_stream(
            r.logs[dev][0],
        ),
        r.logs[dev][0]->Op_staged->Some_0.bytes.contains_key(x),
        off_step_stream(r.logs[dev][1]),
    ensures
        log_left(d, r, dev, 2).bytes.contains_key(x),
        log_left(d, r, dev, 2).bytes[x] == r.logs[dev][0]->Op_staged->Some_0.bytes[x],
{
    reveal_with_fuel(log_left, 3);
}

/// **`log_left` has no byte that a restore staged**, since nothing says when it was there.
proof fn lemma_copied_byte_unknown(d: Deployment, r: Run, dev: DeviceId, x: Addr)
    requires
        r.logs[dev].len() == 1 && off_step_stream(r.logs[dev][0]),
    ensures
        !log_left(d, r, dev, 1).bytes.contains_key(x),
{
    reveal_with_fuel(log_left, 2);
}

} // verus!

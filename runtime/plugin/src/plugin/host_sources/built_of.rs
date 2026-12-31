//! A [`HostAddresses`] as a ghost value, from its parts. It has one use: the check that a session's
//! open premises do not contradict each other needs a value to speak of. No code can run with it:
//! only `StartupArena::freeze` gives real names.
use super::*;

verus! {

/// The names that have these fields, which keep the type's invariant.
// verus-lint: allow(bytes): host bytes, as the core memory model's Mem.bytes holds them
pub proof fn lemma_host_names_of(
    start: int,
    next: u64,
    loaded: bool,
    sid: SessionId,
    names: Seq<(DevRange, Seq<u8>)>,
) -> (x: HostAddresses)
    requires
        1 <= start <= next,
        names_ok(names, start, next as int),
        names.len() == 0 ==> start == next,
    ensures
        x.wf(),
        x.start() == start,
        x.next() == next,
        x.loaded() == loaded,
        x.sid() == sid,
        x.names() == names,
{
    HostAddresses { start: start as u64, next, loaded, sid: Ghost(sid), log: Ghost(names) }
}

} // verus!

//! A [`SealedArena`] as a ghost value, from its parts. It has one use: the check that a session's
//! open premises do not contradict each other needs a value to speak of. No code can run with it:
//! only `StartupArena::freeze` makes a real one.
use super::*;

verus! {

/// The arena that has these fields, its members being `devs` and `hosts`, which keep the type's
/// invariant. It has nothing pinned.
pub proof fn lemma_sealed_arena_of<B: Backend>(
    given: Seq<DevRange>,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
    sid: SessionId,
    deployment: Deployment,
    uses_copy_stream: bool,
) -> (x: SealedArena)
    requires
        all_apart(given),
    ensures
        x.wf(),
        x.given() == given,
        x.sid() == sid,
        x.registered() == ISet::new(|r: u64| device_id_held(devs, hosts, r)),
        x.deployment() == deployment && x.uses_copy_stream() == uses_copy_stream,
{
    SealedArena {
        given: Ghost(given),
        members: Ghost(members(devs, hosts)),
        sid: Ghost(sid),
        registered: Ghost(ISet::new(|r: u64| device_id_held(devs, hosts, r))),
        deployment: Ghost(deployment),
        uses_copy_stream,
        pinned: Ghost(0),
        limit: Ghost(0),
    }
}

} // verus!

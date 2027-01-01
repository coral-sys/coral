//! A [`HostSide`] as a ghost value, from its parts. It has one use: the check that a session's open
//! premises do not contradict each other needs a value to speak of. No code can run with it.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;

verus! {

/// The side that has these fields.
pub proof fn lemma_host_side_of(log: Log, ran: Seq<HostWorkEntry>, host_id: u64) -> (x: HostSide)
    ensures
        x.log() == log.entries(),
        x.sid() == log.sid(),
        x.host() == log.dev(),
        x.ran() == ran,
        x.wf() == (log.wf() && ran.len() == log.entries().len() && host_id as nat == log.dev().0
            && (forall|n: int|
            0 <= n < ran.len() && n < log.entries().len() ==> ((#[trigger] ran[n]) is Saw
                <==> log.entries()[n] is Saw)) && (forall|n: int|
            0 <= n < ran.len() ==> slot_filled(#[trigger] ran[n])) && slots_here(ran, log.dev())),
{
    HostSide { log, ran: Ghost(ran), host_id }
}

} // verus!

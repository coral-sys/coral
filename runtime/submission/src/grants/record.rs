//! **The two functions that say what a driver or a library did for a device id** (trust assumption
//! `record-grant`). Each is called right beside the call it records. What Verus checks of them is
//! that one call writes one thing down and changes nothing else; that the driver did it is trusted
//! of the caller.
use super::{Gave, Grants};
use coral_spec::execution::kernel_contract::{CommId, RankId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
use vstd::prelude::*;

verus! {

/// The driver gave this device id's device `len` bytes, the first at `base`. Trust assumption `record-grant`: called right after the driver's allocation
/// answered, with its answer and the length it was asked for. It asks for the `Grants` as `&mut`, though it changes nothing: so only the handle that keeps
/// them can say it, and nobody who may look at them.
pub fn record_grant(g: &mut Grants, base: u64, len: u64) -> (t: Tracked<Gave>)
    ensures
        *final(g) == *old(g),
        t@.sid() == old(g).sid() && t@.dev() == old(g).dev() && t@.gave_base() == base
            && t@.gave_len() == len,
{
    Tracked(Gave { sid: g.sid@, dev: g.dev@, base: base as int, len: len as nat })
}

/// This device id's device joined communicator `comm`: rank `rank` of the `world` ranks that were
/// given the unique id `group`. Trust assumption `record-grant`: called right after the library's
/// start of the communicator answered, with what the library was told.
pub fn record_join(
    g: &mut Grants,
    comm: Ghost<CommId>,
    group: &[u8],
    rank: Ghost<RankId>,
    world: u64,
)
    requires
        !old(g).joins().contains_key(comm@),
    ensures
        final(g).joins() == old(g).joins().insert(
            comm@,
            CommPlace { group: group@, rank: rank@, world: world as nat },
        ),
        final(g).given() == old(g).given() && final(g).sid() == old(g).sid() && final(g).dev()
            == old(g).dev(),
{
    g.joins = Ghost(
        g.joins@.insert(comm@, CommPlace { group: group@, rank: rank@, world: world as nat }),
    );
}

} // verus!

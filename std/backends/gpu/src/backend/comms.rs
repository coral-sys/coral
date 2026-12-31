//! **A packed launch runs on the communicator it names.** `pack` asks [`comm_refusal`] about every
//! resolved call. It refuses a collective that names another communicator than the one this handle
//! joined, a collective that names none, and any other launch that names one. So the vendor call
//! gets the communicator that the packed call names.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::CommId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Sent;
use coral_runtime_plugin::plugin::joined::RankRefusal;
use coral_runtime_plugin::plugin::resolve::CommunicatorPlace;
use vstd::prelude::*;

pub mod bands;

verus! {

/// The number of the communicator that `SimtCore::attach_comm` joins. A handle joins at most one.
pub const JOINED_COMM: u64 = 0;

/// A launch of a kernel, a BLASLt pick or a copy that names a communicator.
pub const REFUSED_COMM_NOT_COLLECTIVE: i32 = -33;

/// A collective that names no communicator.
pub const REFUSED_COLLECTIVE_NO_COMM: i32 = -34;

/// A collective on a communicator that this handle has not joined, or that `end_comms` has ended.
pub const REFUSED_COMM_NOT_JOINED: i32 = -35;

/// A collective whose launch names another rank than the one this handle joined at.
pub const REFUSED_OTHER_RANK: i32 = -37;

/// A collective in an event that does not have exactly one launch for each rank of the group.
pub const REFUSED_NOT_ONE_A_RANK: i32 = -38;

/// A collective loaded for another group size than the one the library was opened for.
pub const REFUSED_OTHER_WORLD: i32 = -42;

/// The refusal code of `why`.
pub fn rank_kind(why: RankRefusal) -> (kind: i32)
    ensures
        -99 <= kind <= -1,
{
    match why {
        RankRefusal::NotJoined => REFUSED_COMM_NOT_JOINED,
        RankRefusal::OtherRank => REFUSED_OTHER_RANK,
        RankRefusal::NotOneARank => REFUSED_NOT_ONE_A_RANK,
    }
}

/// The communicators the calls `ss` ran on.
pub closed spec fn sent_comms(ss: Seq<Sent>) -> ISet<CommId> {
    ISet::new(
        |c: CommId|
            exists|i: int|
                0 <= i < ss.len() && (#[trigger] ss[i]).comm is Some && ss[i].comm->Some_0.comm
                    == c,
    )
}

/// **Why a launch that names `comm` is refused**, if it is: a collective (`coll`) runs on the
/// communicator `joined` and must name it, and no other launch names one.
pub fn comm_refusal(coll: bool, comm: Option<CommunicatorPlace>, joined: Option<u64>) -> (r: Option<
    i32,
>)
    ensures
        r is None <==> if coll {
            comm is Some && joined == Some(comm->Some_0.comm)
        } else {
            comm is None
        },
        r matches Some(kind) ==> -99 <= kind <= -1,
{
    match (coll, comm, joined) {
        (false, None, _) => None,
        (false, Some(_), _) => Some(REFUSED_COMM_NOT_COLLECTIVE),
        (true, None, _) => Some(REFUSED_COLLECTIVE_NO_COMM),
        (true, Some(c), Some(j)) if c.comm == j => None,
        (true, Some(_), _) => Some(REFUSED_COMM_NOT_JOINED),
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// **A launch runs only on the communicator it names**: a collective on the joined communicator
    /// passes and a kernel that names none passes. Negative controls: communicator 1 on a handle
    /// joined as 0, a collective before any join, one that names none, and a kernel launch that
    /// names one, even the joined one.
    #[test]
    fn a_launch_runs_only_on_the_communicator_it_names() {
        let joined = Some(JOINED_COMM);
        let on = |comm: u64| {
            Some(CommunicatorPlace {
                comm,
                rank: 0,
                world: 2,
            })
        };
        assert_eq!(comm_refusal(true, on(0), joined), None);
        assert_eq!(comm_refusal(false, None, joined), None);
        assert_eq!(comm_refusal(false, None, None), None);
        assert_eq!(
            comm_refusal(true, on(1), joined),
            Some(REFUSED_COMM_NOT_JOINED),
            "comm 1, joined as 0"
        );
        assert_eq!(
            comm_refusal(true, on(0), None),
            Some(REFUSED_COMM_NOT_JOINED),
            "nothing joined"
        );
        assert_eq!(
            comm_refusal(true, None, joined),
            Some(REFUSED_COLLECTIVE_NO_COMM)
        );
        assert_eq!(
            comm_refusal(false, on(0), joined),
            Some(REFUSED_COMM_NOT_COLLECTIVE)
        );
    }
}

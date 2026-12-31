//! The groups of devices that run the deployment's collectives: each communicator's devices are one
//! whole group, one device for each rank.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{CommId, ContractId, Launch};
use crate::execution::kernel_contract::RankId;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// A device's place in one communicator: what it was told at the join, beside the communicator's
/// number, which is the key of a device's joins.
pub ghost struct CommPlace {
    /// The group's unique id.
    // verus-lint: allow(bytes): a vendor's opaque id, compared and never read
    pub group: Seq<u8>,
    /// The device's rank.
    pub rank: RankId,
    /// The group's size.
    pub world: nat,
}

/// Launch `i` of `ls` is a collective's half on communicator `c`.
// verus-lint: allow(no-new-open-spec): the one atom of one_a_rank, its trigger
pub open spec fn is_launch_on(ls: Seq<Launch>, c: CommId, i: int) -> bool {
    0 <= i < ls.len() && ls[i].comm == Some(c)
}

/// Some launch of `ls` on communicator `c` is rank `r`'s.
#[verifier::opaque]
pub open spec fn has_rank(ls: Seq<Launch>, c: CommId, r: nat) -> bool {
    exists|i: int| #[trigger] is_launch_on(ls, c, i) && ls[i].rank.0 == r
}

/// The launches of `ls` on communicator `c` are one for each rank of a group of `world`.
#[verifier::opaque]
pub open spec fn one_a_rank(ls: Seq<Launch>, c: CommId, world: nat) -> bool {
    &&& forall|i: int| #[trigger] is_launch_on(ls, c, i) ==> ls[i].rank.0 < world
    &&& forall|i: int, j: int| #[trigger]
        is_launch_on(ls, c, i) && #[trigger] is_launch_on(ls, c, j) && i != j ==> ls[i].rank
            != ls[j].rank
    &&& forall|r: nat| r < world ==> #[trigger] has_rank(ls, c, r)
}

/// Handle `i` joined communicator `c`. `js[i]` is what handle `i` joined.
// verus-lint: allow(no-new-open-spec): the one atom of whole_group and groups_right, their trigger
pub open spec fn member(js: Seq<IMap<CommId, CommPlace>>, c: CommId, i: int) -> bool {
    0 <= i < js.len() && js[i].contains_key(c)
}

/// Some handle joined communicator `c` as rank `r`.
#[verifier::opaque]
pub open spec fn has_member(js: Seq<IMap<CommId, CommPlace>>, c: CommId, r: nat) -> bool {
    exists|i: int| #[trigger] member(js, c, i) && js[i][c].rank.0 == r
}

/// **The handles that joined communicator `c` are one whole group**: one unique id and one size,
/// and each rank below the size is one of them, once. True of a communicator that nobody joined.
#[verifier::opaque]
pub open spec fn whole_group(js: Seq<IMap<CommId, CommPlace>>, c: CommId) -> bool {
    &&& forall|i: int| #[trigger] member(js, c, i) ==> js[i][c].rank.0 < js[i][c].world
    &&& forall|i: int, j: int| #[trigger]
        member(js, c, i) && #[trigger] member(js, c, j) ==> js[i][c].group == js[j][c].group
            && js[i][c].world == js[j][c].world && (i != j ==> js[i][c].rank != js[j][c].rank)
    &&& forall|i: int, r: nat| #[trigger]
        member(js, c, i) && r < js[i][c].world ==> #[trigger] has_member(js, c, r)
}

/// No handle joined another communicator than `c` under the unique id `group`.
// verus-lint: allow(bytes): a vendor's opaque id, compared and never read
#[verifier::opaque]
pub open spec fn id_only_of(js: Seq<IMap<CommId, CommPlace>>, c: CommId, group: Seq<u8>) -> bool {
    forall|x: CommId, j: int| #[trigger] member(js, x, j) && x != c ==> js[j][x].group != group
}

/// **Each communicator that a handle joined is one whole group, and no two of them have one unique
/// id.** It is asked of a communicator that no collective uses too: a join waits for every rank of
/// its group.
#[verifier::opaque]
pub open spec fn groups_right(js: Seq<IMap<CommId, CommPlace>>) -> bool {
    &&& forall|c: CommId| #[trigger] whole_group(js, c)
    &&& forall|c: CommId, i: int| #[trigger] member(js, c, i) ==> id_only_of(js, c, js[i][c].group)
}

/// **Launch `l` of the event `ls` has its handle**, if it names a communicator: a handle of its
/// device, which joined that communicator at the launch's rank, and the event has one launch for
/// each rank of that communicator's group.
#[verifier::opaque]
pub open spec fn launch_has_joined_handle(
    ls: Seq<Launch>,
    l: int,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
) -> bool {
    ls[l].comm matches Some(c) ==> exists|i: int| #[trigger]
        member(js, c, i) && i < devs.len() && DeviceId(devs[i] as nat) == ls[l].device
            && js[i][c].rank == ls[l].rank && one_a_rank(ls, c, js[i][c].world)
}

/// **The handles are the groups that the deployment's collectives run on**: `js` has one entry for
/// each handle, the groups are whole ([`groups_right`]), and each launch of a collective has a
/// handle ([`launch_has_joined_handle`]). That no two handles are of one device is for
/// `device_handles_distinct` to say. The vendor's library joins the n-th calls that the devices of
/// a communicator make, so a collective that one of its ranks has no call of would be joined with a
/// call of another one.
#[verifier::opaque]
pub open spec fn handles_cover_collectives(
    d: Deployment,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
) -> bool {
    &&& devs.len() == js.len() && groups_right(js)
    &&& forall|c: ContractId, j: int, l: int|
        #![trigger launch_has_joined_handle(d.contracts[c].events[j].launches, l, devs, js)]
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= l
            < d.contracts[c].events[j].launches.len() ==> launch_has_joined_handle(
            d.contracts[c].events[j].launches,
            l,
            devs,
            js,
        )
}

} // verus!

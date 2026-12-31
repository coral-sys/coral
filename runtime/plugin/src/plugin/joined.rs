//! **Which rank of which group a device joined a communicator as**, and what rests on it. A
//! collective launch names its communicator and its rank, and an all-gather puts each rank's part
//! at that rank's place: two devices joined with their ranks swapped would run the same calls and
//! swap the parts. So a backend keeps what it gave the vendor at each join
//! ([`JoinedCommunicators`]), `Backend::pack` refuses a launch of another rank or communicator
//! ([`parts_refusal`]), and the opener checks what no single handle can see (`groups_refusal`): the
//! devices of each communicator are one whole group, no two communicators are one group, and each
//! collective has a launch for each rank.
//!
//! **The end.** Every abort begins before any wait: [`begin_all`] begins them, and only what it
//! gives ([`AllAbortsBegun`]) opens the communicators' tokens ([`SealedCommunicators`]).
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus has a specification for push"
)]
use super::backend::{Backend, FaultAt};
#[cfg(verus_keep_ghost)]
use super::backend::HandleView;
use coral_collections::same::same_bytes;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, EventData};
use coral_plan_ir::data::{DeploymentData, DeviceKindData, LaunchData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ContractId, Launch};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::RankId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::CommId;
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::launch_count_on;
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

pub use group_refusal::{CommsRefusal, GroupRefusal};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::{
    handles_cover_collectives, groups_right, is_launch_on, has_member, has_rank, id_only_of,
    member, one_a_rank, launch_has_joined_handle, whole_group, CommPlace,
};

/// Why the devices opened are not a deployment's, in a module of its own: Verus generates accessors
/// for the variant that carries data, which carry no documentation, so the module allows that and
/// holds nothing else.
mod group_refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why the devices opened are not the ones a deployment's collectives run on (`plugin::open`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupRefusal {
    /// Two handles are the deployment's one device.
    OpenedTwice {
        /// The first handle's place in the list.
        first: usize,
        /// The second handle's.
        second: usize,
    },
    /// A device of the deployment's table has no handle.
    NotOpened {
        /// Its device id.
        device_id: u64,
    },
    /// The communicators that the devices joined, or a collective's launch on one of them.
    Comms {
        /// Why.
        why: CommsRefusal,
    },
}

/// Why the handles opened are not the groups that a deployment's collectives run on
/// (`groups_refusal`), with the communicator's number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommsRefusal {
    /// There are not as many handles as devices.
    Handles,
    /// The handles that joined `comm` are not one whole group: they name two unique ids or two
    /// sizes, or a rank is there twice or not at all.
    NotWhole {
        /// The communicator.
        comm: u64,
    },
    /// Two communicators have one unique id.
    SharedId {
        /// The one.
        comm: u64,
        /// The other.
        other: u64,
    },
    /// A collective's launch is on a device that no handle is of.
    NoHandle {
        /// The launch's communicator.
        comm: u64,
        /// Its device.
        device: u64,
    },
    /// A collective's launch is on a communicator that its device did not join.
    NotJoined {
        /// The launch's communicator.
        comm: u64,
        /// Its device.
        device: u64,
    },
    /// A collective's launch names another rank than the one its device joined at.
    OtherRank {
        /// The launch's communicator.
        comm: u64,
        /// Its device.
        device: u64,
    },
    /// A collective does not have one launch for each rank of its communicator's group.
    IdleRank {
        /// The communicator.
        comm: u64,
    },
}

} // verus!
}

verus! {

/// A device's place in a communicator, as the vendor was told it at the join.
#[derive(Debug, PartialEq, Eq)]
pub struct Joined {
    /// The communicator's number: the contracts' `CommId`.
    pub comm: u64,
    /// The unique id every rank of the group was given.
    pub group: Vec<u8>,
    /// This device's rank, below `world`.
    pub rank: u64,
    /// The group's size.
    pub world: u64,
}

impl Joined {
    /// The same join.
    pub fn copy(&self) -> (r: Joined)
        ensures
            r.comm == self.comm && r.place() == self.place(),
    {
        Joined {
            comm: self.comm,
            group: slice_to_vec(self.group.as_slice()),
            rank: self.rank,
            world: self.world,
        }
    }
}

/// Why an event's launches are not one device's part of its groups ([`parts_refusal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankRefusal {
    /// A launch names a communicator this device has not joined.
    NotJoined,
    /// A launch names another rank than the one this device joined at.
    OtherRank,
    /// The event does not have one launch for each rank of the group.
    NotOneARank,
}

/// **Whether the event `ls` has one launch for each rank of `joined`'s group**.
fn check_one_launch_per_rank(ls: &[LaunchData], comm: u64, world: u64) -> (ok: bool)
    ensures
        ok ==> one_a_rank(
            ls@.map_values(|l: LaunchData| l.den()),
            CommId(comm as nat),
            world as nat,
        ),
        ok ==> launch_count_on(ls@.map_values(|l: LaunchData| l.den()), CommId(comm as nat))
            == world,
{
    let ghost d = ls@.map_values(|l: LaunchData| l.den());
    let ghost c = CommId(comm as nat);
    if world > ls.len() as u64 {
        return false;
    }
    let mut seen = unset(world);
    let mut i: usize = 0;
    let mut count: u64 = 0;
    proof {
        reveal_with_fuel(Seq::filter, 1);
        assert(d.take(0) =~= Seq::empty());
    }
    while i < ls.len()
        invariant
            i <= ls@.len(),
            d == ls@.map_values(|l: LaunchData| l.den()),
            c == CommId(comm as nat),
            count == launch_count_on(d.take(i as int), c),
            count <= i,
            world <= ls@.len(),
            ls@.len() == ls.len(),
            seen@.len() == world,
            forall|a: int| #[trigger]
                is_launch_on(d, c, a) && a < i ==> d[a].rank.0 < world && seen@[d[a].rank.0 as int],
            forall|a: int, b: int| #[trigger]
                is_launch_on(d, c, a) && #[trigger] is_launch_on(d, c, b) && a < i && b < i && a
                    != b ==> d[a].rank != d[b].rank,
            forall|q: int| 0 <= q < world && #[trigger] seen@[q] ==> has_rank(d, c, q as nat),
        decreases ls@.len() - i,
    {
        proof {
            reveal(LaunchData::den);
            assert(d[i as int] == ls@[i as int].den());
            assert(d.take(i + 1) =~= d.take(i as int).push(d[i as int]));
            d.take(i as int).lemma_filter_push(d[i as int], |l: Launch| l.comm == Some(c));
        }
        let ghost before = seen@;
        if let Some(n) = ls[i].comm {
            if n == comm {
                let rank = ls[i].rank;
                if rank >= world {
                    return false;
                }
                let at = rank as usize;
                assert(at as int == rank as int);
                if seen[at] {
                    return false;
                }
                seen.set(at, true);
                count += 1;
                proof {
                    reveal(has_rank);
                    assert(is_launch_on(d, c, i as int));
                    assert forall|q: int| 0 <= q < world && #[trigger] seen@[q] implies has_rank(
                        d,
                        c,
                        q as nat,
                    ) by {
                        if q == rank as int {
                            assert(is_launch_on(d, c, i as int) && d[i as int].rank.0 == q);
                        } else {
                            assert(before[q]);
                        }
                    }
                }
            }
        }
        i += 1;
    }
    if count != world {
        return false;
    }
    proof {
        assert(d.take(i as int) =~= d);
    }
    if !all_set(seen.as_slice()) {
        return false;
    }
    proof {
        reveal(one_a_rank);
        assert forall|q: nat| q < world implies #[trigger] has_rank(d, c, q) by {
            assert(seen@[q as int]);
        }
    }
    true
}

/// Every device of `d`'s table (an entry that is no host) is one of `devs`, and `devs` names none
/// twice.
#[verifier::opaque]
pub open spec fn opened_once(d: Deployment, devs: Seq<u64>) -> bool {
    &&& forall|x: int|
        0 <= x < d.devices.len() && !((#[trigger] d.devices[x]).kind is Host) ==> exists|i: int|
            0 <= i < devs.len() && #[trigger] devs[i] == x
    &&& forall|i: int, j: int| 0 <= i < j < devs.len() ==> #[trigger] devs[i] != #[trigger] devs[j]
}

/// Why `devs` are not each device of `d`'s table once, if they are not.
pub(super) fn opened_once_refusal(d: &DeploymentData, devs: &[u64]) -> (r: Option<GroupRefusal>)
    ensures
        r is None ==> opened_once(d.den(), devs@),
{
    let mut j: usize = 0;
    while j < devs.len()
        invariant
            j <= devs@.len(),
            forall|a: int, b: int| 0 <= a < b < j ==> #[trigger] devs@[a] != #[trigger] devs@[b],
        decreases devs@.len() - j,
    {
        let mut i: usize = 0;
        while i < j
            invariant
                i <= j < devs@.len(),
                forall|a: int| 0 <= a < i ==> #[trigger] devs@[a] != devs@[j as int],
            decreases j - i,
        {
            if devs[i] == devs[j] {
                return Some(GroupRefusal::OpenedTwice { first: i, second: j });
            }
            i += 1;
        }
        j += 1;
    }
    let mut x: usize = 0;
    while x < d.devices.len()
        invariant
            x <= d.devices@.len(),
            forall|y: int|
                0 <= y < x && !((#[trigger] d.devices@[y]).kind is Host) ==> exists|i: int|
                    0 <= i < devs@.len() && #[trigger] devs@[i] == y,
        decreases d.devices@.len() - x,
    {
        if let DeviceKindData::Device { .. } = &d.devices[x].kind {
            let mut i: usize = 0;
            while i < devs.len() && devs[i] != x as u64
                invariant
                    i <= devs@.len(),
                decreases devs@.len() - i,
            {
                i += 1;
            }
            if i == devs.len() {
                return Some(GroupRefusal::NotOpened { device_id: x as u64 });
            }
            assert(devs@[i as int] == x);
        }
        x += 1;
    }
    proof {
        reveal(opened_once);
        assert forall|y: int|
            0 <= y < d.den().devices.len() && !((
            #[trigger] d.den().devices[y]).kind is Host) implies exists|i: int|
            0 <= i < devs@.len() && #[trigger] devs@[i] == y by {
            assert(d.den().devices[y] == d.devices@[y].den());
            assert(!(d.devices@[y].kind is Host));
        }
    }
    None
}

impl Joined {
    /// The place that this join gave the device.
    // verus-lint: allow(no-new-open-spec): the denotation of one join; the backends and the opener unfold it
    pub open spec fn place(&self) -> CommPlace {
        CommPlace { group: self.group@, rank: RankId(self.rank as nat), world: self.world as nat }
    }
}

/// Entry `k` of `js` is of communicator `c`.
spec fn entry_of(js: Seq<Joined>, c: CommId, k: int) -> bool {
    0 <= k < js.len() && js[k].comm == c.0
}

/// The communicators' numbers rise along `js`, so none is there twice.
spec fn rising(js: Seq<Joined>) -> bool {
    forall|a: int, b: int|
        0 <= a < b < js.len() ==> (#[trigger] js[a]).comm < (#[trigger] js[b]).comm
}

/// `js` as a map from the communicator to the place in it.
#[verifier::opaque]
spec fn joins_den(js: Seq<Joined>) -> IMap<CommId, CommPlace>
    decreases js.len(),
{
    if js.len() == 0 {
        IMap::empty()
    } else {
        joins_den(js.drop_last()).insert(CommId(js.last().comm as nat), js.last().place())
    }
}

/// A rising list without its last join rises.
proof fn lemma_rising_shorter(js: Seq<Joined>)
    requires
        rising(js) && js.len() > 0,
    ensures
        rising(js.drop_last()),
{
    let less = js.drop_last();
    assert forall|a: int, b: int| 0 <= a < b < less.len() implies (#[trigger] less[a]).comm < (
    #[trigger] less[b]).comm by {
        assert(js[a].comm < js[b].comm);
    }
}

/// An entry of a rising list is what the map has at its number.
proof fn lemma_entry(js: Seq<Joined>, k: int)
    requires
        rising(js),
        0 <= k < js.len(),
    ensures
        joins_den(js).contains_key(CommId(js[k].comm as nat)),
        joins_den(js)[CommId(js[k].comm as nat)] == js[k].place(),
    decreases js.len(),
{
    reveal(joins_den);
    let last = js.len() - 1;
    if k < last {
        lemma_rising_shorter(js);
        lemma_entry(js.drop_last(), k);
        assert(js.drop_last()[k] == js[k]);
        assert(js[k].comm < js[last].comm);
    }
}

/// Each key of the map is an entry's number.
proof fn lemma_key_listed(js: Seq<Joined>, c: CommId) -> (k: int)
    requires
        rising(js),
        joins_den(js).contains_key(c),
    ensures
        entry_of(js, c, k),
        joins_den(js)[c] == js[k].place(),
    decreases js.len(),
{
    reveal(joins_den);
    if js.len() == 0 {
        0
    } else if c == CommId(js.last().comm as nat) {
        js.len() - 1
    } else {
        lemma_rising_shorter(js);
        let k = lemma_key_listed(js.drop_last(), c);
        assert(js.drop_last()[k] == js[k]);
        k
    }
}

/// A join with a number above every number of a rising list is one key more in the map.
proof fn lemma_pushed(was: Seq<Joined>, j: Joined)
    requires
        rising(was),
        was.len() > 0 ==> was[was.len() - 1].comm < j.comm,
    ensures
        rising(was.push(j)),
        !joins_den(was).contains_key(CommId(j.comm as nat)),
        joins_den(was.push(j)) == joins_den(was).insert(CommId(j.comm as nat), j.place()),
{
    let list = was.push(j);
    let last = was.len() - 1;
    assert forall|a: int, b: int| 0 <= a < b < list.len() implies (#[trigger] list[a]).comm < (
    #[trigger] list[b]).comm by {
        assert(list[a] == was[a]);
        if b < was.len() {
            assert(list[b] == was[b]);
        } else {
            assert(a < last ==> was[a].comm < was[last].comm);
            assert(was[last].comm < j.comm);
        }
    }
    if joins_den(was).contains_key(CommId(j.comm as nat)) {
        let k = lemma_key_listed(was, CommId(j.comm as nat));
        assert(list[k].comm < list[was.len() as int].comm);
    }
    assert(list.drop_last() =~= was);
    reveal(joins_den);
}

/// Two lists with the same places at the same numbers are one map.
proof fn lemma_same_places(a: Seq<Joined>, b: Seq<Joined>)
    requires
        a.len() == b.len(),
        forall|k: int|
            0 <= k < a.len() ==> (#[trigger] a[k]).comm == b[k].comm && a[k].place()
                == b[k].place(),
    ensures
        joins_den(a) == joins_den(b),
    decreases a.len(),
{
    reveal(joins_den);
    if a.len() > 0 {
        let (a1, b1) = (a.drop_last(), b.drop_last());
        assert forall|k: int| 0 <= k < a1.len() implies (#[trigger] a1[k]).comm == b1[k].comm
            && a1[k].place() == b1[k].place() by {
            assert(a1[k] == a[k] && b1[k] == b[k]);
        }
        lemma_same_places(a1, b1);
        assert(a[a.len() - 1].comm == b[a.len() - 1].comm);
    }
}

/// **The joins of one device**: its place in each communicator that it joined, by rising
/// communicator number. A device also joins in that order, so no two devices each wait at a join
/// for the other.
#[derive(Debug, PartialEq, Eq)]
pub struct JoinedCommunicators {
    list: Vec<Joined>,
}

impl JoinedCommunicators {
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        rising(self.list@)
    }

    /// The device's place in each communicator that it joined.
    pub closed spec fn view(&self) -> IMap<CommId, CommPlace> {
        joins_den(self.list@)
    }

    /// No join.
    pub fn none() -> (r: JoinedCommunicators)
        ensures
            r@ == IMap::<CommId, CommPlace>::empty(),
    {
        proof {
            reveal(joins_den);
        }
        JoinedCommunicators { list: Vec::new() }
    }

    /// The one join `j`.
    pub fn one(j: Joined) -> (r: JoinedCommunicators)
        ensures
            r@ == IMap::<CommId, CommPlace>::empty().insert(CommId(j.comm as nat), j.place()),
    {
        let mut list: Vec<Joined> = Vec::new();
        list.push(j);
        proof {
            reveal(joins_den);
            lemma_pushed(Seq::empty(), j);
            assert(list@ =~= Seq::<Joined>::empty().push(j));
        }
        JoinedCommunicators { list }
    }

    /// These joins and `j`. `None`: `j`'s number is not above every number here.
    pub fn with(self, j: Joined) -> (r: Option<JoinedCommunicators>)
        ensures
            r matches Some(x) ==> !self@.contains_key(CommId(j.comm as nat)) && x@ == self@.insert(
                CommId(j.comm as nat),
                j.place(),
            ),
    {
        proof {
            use_type_invariant(&self);
        }
        let ghost was = self.list@;
        let mut list = self.list;
        if !list.is_empty() && list[list.len() - 1].comm >= j.comm {
            return None;
        }
        list.push(j);
        proof {
            lemma_pushed(was, j);
        }
        Some(JoinedCommunicators { list })
    }

    /// The same joins.
    pub fn copy(&self) -> (r: JoinedCommunicators)
        ensures
            r@ == self@,
    {
        proof {
            use_type_invariant(self);
        }
        let mut list: Vec<Joined> = Vec::new();
        let mut k: usize = 0;
        while k < self.list.len()
            invariant
                k <= self.list@.len(),
                list@.len() == k,
                forall|a: int|
                    0 <= a < k ==> (#[trigger] list@[a]).comm == self.list@[a].comm
                        && list@[a].place() == self.list@[a].place(),
            decreases self.list@.len() - k,
        {
            list.push(self.list[k].copy());
            k += 1;
        }
        proof {
            assert forall|a: int, b: int| 0 <= a < b < list@.len() implies (
            #[trigger] list@[a]).comm < (#[trigger] list@[b]).comm by {
                assert(self.list@[a].comm < self.list@[b].comm);
            }
            lemma_same_places(list@, self.list@);
        }
        JoinedCommunicators { list }
    }

    /// The join of communicator `comm`, if there is one.
    pub fn get(&self, comm: u64) -> (r: Option<&Joined>)
        ensures
            r is Some <==> self@.contains_key(CommId(comm as nat)),
            r matches Some(j) ==> j.comm == comm && self@[CommId(comm as nat)] == j.place(),
    {
        proof {
            use_type_invariant(self);
        }
        let mut k: usize = 0;
        while k < self.list.len()
            invariant
                k <= self.list@.len(),
                rising(self.list@),
                forall|a: int| 0 <= a < k ==> (#[trigger] self.list@[a]).comm != comm,
            decreases self.list@.len() - k,
        {
            if self.list[k].comm == comm {
                proof {
                    lemma_entry(self.list@, k as int);
                }
                return Some(&self.list[k]);
            }
            k += 1;
        }
        proof {
            if self@.contains_key(CommId(comm as nat)) {
                let k = lemma_key_listed(self.list@, CommId(comm as nat));
                assert(self.list@[k].comm != comm);
            }
        }
        None
    }
}

/// `n` marks, none set.
fn unset(n: u64) -> (r: Vec<bool>)
    ensures
        r@.len() == n,
        forall|q: int| 0 <= q < n ==> !(#[trigger] r@[q]),
{
    let mut r: Vec<bool> = Vec::new();
    let mut i: u64 = 0;
    while i < n
        invariant
            i <= n,
            r@.len() == i,
            forall|q: int| 0 <= q < i ==> !(#[trigger] r@[q]),
        decreases n - i,
    {
        r.push(false);
        i += 1;
    }
    r
}

/// Whether every mark is set.
fn all_set(seen: &[bool]) -> (r: bool)
    ensures
        r ==> forall|q: int| 0 <= q < seen@.len() ==> #[trigger] seen@[q],
{
    let mut i: usize = 0;
    while i < seen.len()
        invariant
            i <= seen@.len(),
            forall|q: int| 0 <= q < i ==> #[trigger] seen@[q],
        decreases seen@.len() - i,
    {
        if !seen[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// If launch `i` of the event `ls` names a communicator, a device with the joins `joins` joined it,
/// at the rank that the launch names, and the event has one launch for each rank of that
/// communicator's group.
// verus-lint: allow(no-new-open-spec): the one conjunct of parts_right, whose reveal is to give it
pub open spec fn part_right(ls: Seq<Launch>, i: int, joins: IMap<CommId, CommPlace>) -> bool {
    ls[i].comm matches Some(c) ==> joins.contains_key(c) && ls[i].rank == joins[c].rank
        && launch_count_on(ls, c) == joins[c].world && one_a_rank(ls, c, joins[c].world)
}

/// **Every launch of the event `ls` that device `dev` runs on a communicator is that device's own
/// part of it** (`part_right`), on the communicator that the launch names.
#[verifier::opaque]
pub open spec fn parts_right(
    ls: Seq<Launch>,
    dev: DeviceId,
    joins: IMap<CommId, CommPlace>,
) -> bool {
    forall|i: int|
        0 <= i < ls.len() && (#[trigger] ls[i]).device == dev ==> part_right(ls, i, joins)
}

/// **Why event `launches` is refused on device `dev`, whose joins are `joins`**, with the launch's
/// index; `None` when every launch it runs on a communicator is its own part of that communicator's
/// group (`parts_right`).
pub fn parts_refusal(launches: &[LaunchData], dev: u64, joins: &JoinedCommunicators) -> (r: Option<
    (RankRefusal, usize),
>)
    ensures
        r is None ==> parts_right(
            launches@.map_values(|l: LaunchData| l.den()),
            DeviceId(dev as nat),
            joins@,
        ),
{
    let ghost d = launches@.map_values(|l: LaunchData| l.den());
    let ghost dv = DeviceId(dev as nat);
    let mut i: usize = 0;
    while i < launches.len()
        invariant
            i <= launches@.len(),
            d == launches@.map_values(|l: LaunchData| l.den()),
            dv == DeviceId(dev as nat),
            forall|a: int|
                0 <= a < i && (#[trigger] d[a]).device == dv ==> part_right(d, a, joins@),
        decreases launches@.len() - i,
    {
        proof {
            reveal(LaunchData::den);
            assert(d[i as int] == launches@[i as int].den());
        }
        if launches[i].device == dev {
            if let Some(c) = launches[i].comm {
                let j = match joins.get(c) {
                    Some(j) => j,
                    None => return Some((RankRefusal::NotJoined, i)),
                };
                if launches[i].rank != j.rank {
                    return Some((RankRefusal::OtherRank, i));
                }
                if !check_one_launch_per_rank(launches, c, j.world) {
                    return Some((RankRefusal::NotOneARank, i));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(parts_right);
    }
    None
}

/// **A collective makes a call on the device of every handle that joined its communicator**: event
/// `ls` has launch `l` on communicator `c`, and handle `i` joined `c`.
pub proof fn lemma_every_member_called(
    ls: Seq<Launch>,
    l: int,
    c: CommId,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
    i: int,
) -> (m: int)
    requires
        groups_right(js) && devs.len() == js.len(),
        forall|k: int| 0 <= k < ls.len() ==> #[trigger] launch_has_joined_handle(ls, k, devs, js),
        is_launch_on(ls, c, l),
        member(js, c, i),
    ensures
        is_launch_on(ls, c, m) && ls[m].device == DeviceId(devs[i] as nat) && ls[m].rank
            == js[i][c].rank,
{
    reveal(groups_right);
    reveal(launch_has_joined_handle);
    assert(whole_group(js, c));
    reveal(whole_group);
    assert(launch_has_joined_handle(ls, l, devs, js));
    let i0 = choose|i0: int| #[trigger]
        member(js, c, i0) && i0 < devs.len() && DeviceId(devs[i0] as nat) == ls[l].device
            && js[i0][c].rank == ls[l].rank && one_a_rank(ls, c, js[i0][c].world);
    assert(js[i][c].world == js[i0][c].world);
    let r = js[i][c].rank;
    assert(has_rank(ls, c, r.0)) by {
        reveal(one_a_rank);
    }
    reveal(has_rank);
    let m = choose|m: int| #[trigger] is_launch_on(ls, c, m) && ls[m].rank.0 == r.0;
    assert(launch_has_joined_handle(ls, m, devs, js));
    let i1 = choose|i1: int| #[trigger]
        member(js, c, i1) && i1 < devs.len() && DeviceId(devs[i1] as nat) == ls[m].device
            && js[i1][c].rank == ls[m].rank && one_a_rank(ls, c, js[i1][c].world);
    assert(js[i1][c].rank == js[i][c].rank);
    assert(i1 == i);
    m
}

/// The launches `ls`, for proofs.
spec fn launch_dens(ls: Seq<LaunchData>) -> Seq<Launch> {
    ls.map_values(|l: LaunchData| l.den())
}

/// What each of `js` says, for proofs.
spec fn dens_of(js: Seq<JoinedCommunicators>) -> Seq<IMap<CommId, CommPlace>> {
    js.map_values(|x: JoinedCommunicators| x@)
}

/// Whether the handles that joined communicator `comm` are one whole group (`whole_group`).
fn check_whole_group(js: &[JoinedCommunicators], comm: u64) -> (ok: bool)
    ensures
        ok ==> whole_group(dens_of(js@), CommId(comm as nat)),
{
    let ghost d = dens_of(js@);
    let ghost c = CommId(comm as nat);
    let mut first: Option<&Joined> = None;
    let mut seen: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < js.len()
        invariant
            i <= js@.len(),
            d == dens_of(js@),
            c == CommId(comm as nat),
            js@.len() == js.len() && seen@.len() <= js@.len(),
            first is None ==> forall|a: int| #[trigger] member(d, c, a) ==> a >= i,
            first matches Some(f) ==> seen@.len() == f.world && forall|a: int| #[trigger]
                member(d, c, a) && a < i ==> d[a][c].group == f.group@ && d[a][c].world == f.world
                    && d[a][c].rank.0 < f.world && seen@[d[a][c].rank.0 as int],
            forall|a: int, b: int| #[trigger]
                member(d, c, a) && #[trigger] member(d, c, b) && a < i && b < i && a != b
                    ==> d[a][c].rank != d[b][c].rank,
            forall|q: int|
                0 <= q < seen@.len() && #[trigger] seen@[q] ==> has_member(d, c, q as nat),
        decreases js@.len() - i,
    {
        assert(d[i as int] == js@[i as int]@);
        if let Some(j) = js[i].get(comm) {
            let f = match first {
                Some(f) => f,
                None => {
                    // A group larger than the handles has a rank that is none of them.
                    if j.world > js.len() as u64 {
                        return false;
                    }
                    seen = unset(j.world);
                    first = Some(j);
                    j
                },
            };
            if j.world != f.world || j.rank >= j.world || !same_bytes(
                j.group.as_slice(),
                f.group.as_slice(),
            ) {
                return false;
            }
            let at = j.rank as usize;
            assert(at as int == j.rank as int);
            if seen[at] {
                return false;
            }
            let ghost before = seen@;
            seen.set(at, true);
            proof {
                assert(member(d, c, i as int));
                assert forall|q: int|
                    0 <= q < seen@.len() && #[trigger] seen@[q] implies has_member(
                    d,
                    c,
                    q as nat,
                ) by {
                    if q == at as int {
                        reveal(has_member);
                        assert(member(d, c, i as int) && d[i as int][c].rank.0 == q);
                    } else {
                        assert(before[q]);
                    }
                }
            }
        }
        i += 1;
    }
    if !all_set(seen.as_slice()) {
        return false;
    }
    proof {
        reveal(whole_group);
        assert forall|a: int, r: nat| #[trigger]
            member(d, c, a) && r < d[a][c].world implies #[trigger] has_member(d, c, r) by {
            assert(seen@[r as int]);
        }
    }
    true
}

/// The number of a communicator in `of` other than `x`'s that has `x`'s unique id, if there is one.
fn shares_id(x: &Joined, of: &JoinedCommunicators) -> (r: Option<u64>)
    ensures
        r is None ==> forall|c: CommId| #[trigger]
            of@.contains_key(c) && c != CommId(x.comm as nat) ==> of@[c].group != x.group@,
{
    proof {
        use_type_invariant(of);
    }
    let mut k: usize = 0;
    while k < of.list.len()
        invariant
            k <= of.list@.len(),
            forall|a: int|
                0 <= a < k && (#[trigger] of.list@[a]).comm != x.comm ==> of.list@[a].group@
                    != x.group@,
        decreases of.list@.len() - k,
    {
        let y = &of.list[k];
        if y.comm != x.comm && same_bytes(y.group.as_slice(), x.group.as_slice()) {
            return Some(y.comm);
        }
        k += 1;
    }
    proof {
        assert forall|c: CommId| #[trigger]
            of@.contains_key(c) && c != CommId(x.comm as nat) implies of@[c].group != x.group@ by {
            let k = lemma_key_listed(of.list@, c);
            assert(of.list@[k].comm != x.comm);
        }
    }
    None
}

/// Why a communicator of `of` is not one whole group of its own among `js`, if one is not.
fn joins_refusal(js: &[JoinedCommunicators], of: &JoinedCommunicators) -> (r: Option<CommsRefusal>)
    ensures
        r is None ==> forall|c: CommId| #[trigger]
            of@.contains_key(c) ==> whole_group(dens_of(js@), c) && id_only_of(
                dens_of(js@),
                c,
                of@[c].group,
            ),
{
    let ghost d = dens_of(js@);
    proof {
        use_type_invariant(of);
    }
    let mut k: usize = 0;
    while k < of.list.len()
        invariant
            k <= of.list@.len(),
            d == dens_of(js@),
            forall|a: int|
                0 <= a < k ==> whole_group(d, CommId((#[trigger] of.list@[a]).comm as nat))
                    && id_only_of(d, CommId(of.list@[a].comm as nat), of.list@[a].group@),
        decreases of.list@.len() - k,
    {
        let x = &of.list[k];
        if !check_whole_group(js, x.comm) {
            return Some(CommsRefusal::NotWhole { comm: x.comm });
        }
        let mut j: usize = 0;
        while j < js.len()
            invariant
                j <= js@.len(),
                d == dens_of(js@),
                forall|a: int, c: CommId|
                    0 <= a < j && #[trigger] member(d, c, a) && c != CommId(x.comm as nat)
                        ==> d[a][c].group != x.group@,
            decreases js@.len() - j,
        {
            assert(d[j as int] == js@[j as int]@);
            if let Some(other) = shares_id(x, &js[j]) {
                return Some(CommsRefusal::SharedId { comm: x.comm, other });
            }
            j += 1;
        }
        proof {
            assert(id_only_of(d, CommId(x.comm as nat), x.group@)) by {
                reveal(id_only_of);
            }
        }
        k += 1;
    }
    proof {
        assert forall|c: CommId| #[trigger] of@.contains_key(c) implies whole_group(d, c)
            && id_only_of(d, c, of@[c].group) by {
            let k = lemma_key_listed(of.list@, c);
            assert(CommId(of.list@[k].comm as nat) == c);
        }
    }
    None
}

/// Why the joins `js` are not whole groups with ids of their own, if they are not (`groups_right`):
/// asked when devices open.
pub(super) fn whole_groups_refusal(js: &[JoinedCommunicators]) -> (r: Option<CommsRefusal>)
    ensures
        r is None ==> groups_right(js@.map_values(|x: JoinedCommunicators| x@)),
{
    let ghost d = dens_of(js@);
    let mut i: usize = 0;
    while i < js.len()
        invariant
            i <= js@.len(),
            d == dens_of(js@),
            forall|a: int, c: CommId|
                a < i && #[trigger] member(d, c, a) ==> whole_group(d, c) && id_only_of(
                    d,
                    c,
                    d[a][c].group,
                ),
        decreases js@.len() - i,
    {
        assert(d[i as int] == js@[i as int]@);
        if let Some(why) = joins_refusal(js, &js[i]) {
            return Some(why);
        }
        i += 1;
    }
    proof {
        reveal(groups_right);
        assert forall|c: CommId| #[trigger] whole_group(d, c) by {
            if !whole_group(d, c) {
                reveal(whole_group);
                assert(exists|a: int| member(d, c, a));
            }
        }
    }
    None
}

/// Handle `i` is launch `l`'s.
proof fn lemma_held_by(
    ls: Seq<Launch>,
    l: int,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
    c: CommId,
    i: int,
)
    requires
        0 <= l < ls.len() && ls[l].comm == Some(c) && member(js, c, i) && i < devs.len(),
        DeviceId(devs[i] as nat) == ls[l].device && js[i][c].rank == ls[l].rank,
        one_a_rank(ls, c, js[i][c].world),
    ensures
        launch_has_joined_handle(ls, l, devs, js),
{
    reveal(launch_has_joined_handle);
    // The communicator as launch_has_joined_handle names it, or the solver does not see that `i` is
    // a witness.
    let x = ls[l].comm->Some_0;
    assert(member(js, x, i) && js[i][x].rank == ls[l].rank && one_a_rank(ls, x, js[i][x].world));
}

/// Why launch `l` of an event has no handle (`launch_has_joined_handle`), if it has none.
fn part_refusal(ls: &[LaunchData], l: usize, devs: &[u64], js: &[JoinedCommunicators]) -> (r:
    Option<CommsRefusal>)
    requires
        l < ls@.len(),
    ensures
        r is None ==> launch_has_joined_handle(launch_dens(ls@), l as int, devs@, dens_of(js@)),
{
    let ghost d = dens_of(js@);
    let ghost lv = launch_dens(ls@);
    proof {
        reveal(launch_has_joined_handle);
        reveal(LaunchData::den);
        assert(lv[l as int] == ls@[l as int].den());
    }
    let device = ls[l].device;
    let comm = ls[l].comm?;
    let mut i: usize = 0;
    while i < devs.len() && i < js.len()
        invariant
            i <= devs@.len() && i <= js@.len(),
            l < ls@.len(),
            d == dens_of(js@),
            lv == launch_dens(ls@),
            lv[l as int] == ls@[l as int].den(),
            ls@[l as int].comm == Some(comm) && ls@[l as int].device == device,
        decreases devs@.len() - i,
    {
        if devs[i] == device {
            let j = match js[i].get(comm) {
                Some(j) => j,
                None => return Some(CommsRefusal::NotJoined { comm, device }),
            };
            if j.rank != ls[l].rank {
                return Some(CommsRefusal::OtherRank { comm, device });
            }
            if !check_one_launch_per_rank(ls, comm, j.world) {
                return Some(CommsRefusal::IdleRank { comm });
            }
            proof {
                reveal(LaunchData::den);
                assert(d[i as int] == js@[i as int]@);
                let c = CommId(comm as nat);
                assert(member(d, c, i as int) && d[i as int][c] == j.place());
                assert(lv[l as int].comm == Some(c) && lv[l as int].device == DeviceId(
                    devs[i as int] as nat,
                ));
                assert(d[i as int][c].rank == lv[l as int].rank);
                assert(one_a_rank(lv, c, d[i as int][c].world));
                lemma_held_by(lv, l as int, devs@, d, c, i as int);
            }
            return None;
        }
        i += 1;
    }
    Some(CommsRefusal::NoHandle { comm, device })
}

/// Every launch of event `e` has its handle.
spec fn event_parts_held(e: EventData, devs: Seq<u64>, js: Seq<IMap<CommId, CommPlace>>) -> bool {
    forall|l: int|
        0 <= l < e.launches@.len() ==> #[trigger] launch_has_joined_handle(
            launch_dens(e.launches@),
            l,
            devs,
            js,
        )
}

/// Every launch of contract `k` has its handle.
spec fn contract_parts_held(
    k: ContractData,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
) -> bool {
    forall|j: int| 0 <= j < k.events@.len() ==> event_parts_held(#[trigger] k.events@[j], devs, js)
}

/// The check over the data is the statement about the deployment.
proof fn lemma_groups_of(d: DeploymentData, devs: Seq<u64>, js: Seq<IMap<CommId, CommPlace>>)
    requires
        devs.len() == js.len() && groups_right(js),
        forall|c: int|
            0 <= c < d.contracts@.len() ==> contract_parts_held(
                #[trigger] d.contracts@[c],
                devs,
                js,
            ),
    ensures
        handles_cover_collectives(d.den(), devs, js),
{
    reveal(handles_cover_collectives);
    let dd = d.den();
    assert forall|c: ContractId, j: int, l: int|
        #![trigger launch_has_joined_handle(dd.contracts[c].events[j].launches, l, devs, js)]
        dd.contracts.contains_key(c) && 0 <= j < dd.contracts[c].events.len() && 0 <= l
            < dd.contracts[c].events[j].launches.len() implies launch_has_joined_handle(
        dd.contracts[c].events[j].launches,
        l,
        devs,
        js,
    ) by {
        let k = d.contracts@[c.0 as int];
        reveal(ContractData::den);
        assert(dd.contracts[c] == k.den());
        assert(dd.contracts[c].events[j] == k.events@[j].den());
        lemma_event_den(k.events@[j]);
        assert(event_parts_held(k.events@[j], devs, js));
        assert(dd.contracts[c].events[j].launches =~= launch_dens(k.events@[j].launches@));
    }
}

/// **Why handles of the devices `devs`, with the joins `js`, are not the groups that `d`'s
/// collectives run on**, if they are not (`handles_cover_collectives`).
pub(super) fn groups_refusal(d: &DeploymentData, devs: &[u64], js: &[JoinedCommunicators]) -> (r:
    Option<CommsRefusal>)
    ensures
        r is None ==> handles_cover_collectives(
            d.den(),
            devs@,
            js@.map_values(|x: JoinedCommunicators| x@),
        ),
{
    let ghost jv = dens_of(js@);
    if devs.len() != js.len() {
        return Some(CommsRefusal::Handles);
    }
    if let Some(why) = whole_groups_refusal(js) {
        return Some(why);
    }
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            jv == dens_of(js@),
            forall|i: int|
                0 <= i < c ==> contract_parts_held(#[trigger] d.contracts@[i], devs@, jv),
        decreases d.contracts@.len() - c,
    {
        let k = &d.contracts[c];
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                j <= k.events@.len(),
                jv == dens_of(js@),
                forall|i: int| 0 <= i < j ==> event_parts_held(#[trigger] k.events@[i], devs@, jv),
            decreases k.events@.len() - j,
        {
            let e = &k.events[j];
            let mut l: usize = 0;
            while l < e.launches.len()
                invariant
                    l <= e.launches@.len(),
                    jv == dens_of(js@),
                    forall|i: int|
                        0 <= i < l ==> #[trigger] launch_has_joined_handle(
                            launch_dens(e.launches@),
                            i,
                            devs@,
                            jv,
                        ),
                decreases e.launches@.len() - l,
            {
                if let Some(why) = part_refusal(e.launches.as_slice(), l, devs, js) {
                    return Some(why);
                }
                l += 1;
            }
            j += 1;
        }
        c += 1;
    }
    proof {
        lemma_groups_of(*d, devs@, jv);
    }
    None
}

// ---------------------------------------------------------------- The end of the communicators
/// Which handle a view is of: its session, its device and its number there.
// verus-lint: allow(no-new-open-spec): three fields side by side, compared with what a token names
pub open spec fn handle_id(v: HandleView) -> (SessionId, DeviceId, nat) {
    (v.sid, v.device, v.number)
}

/// Which handle each of `devs` is.
// verus-lint: allow(no-new-open-spec): one map over the handles
pub open spec fn handle_ids<B: Backend>(devs: Seq<B>) -> Seq<(SessionId, DeviceId, nat)> {
    devs.map_values(|b: B| handle_id(b.view()))
}

/// **One GPU's communicator tokens**, one for each communicator that its handle joined, all of them
/// the handle's own.
pub struct GpuCommunicators<B: Backend> {
    all: Vec<B::Comm>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read by specifications only"))]
    of: Ghost<(SessionId, DeviceId, nat)>,
}

impl<B: Backend> GpuCommunicators<B> {
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        forall|k: int| 0 <= k < self.all@.len() ==> B::comm_on(&#[trigger] self.all@[k]) == self.of@
    }

    /// The tokens.
    pub closed spec fn view(&self) -> Seq<B::Comm> {
        self.all@
    }

    /// The handle that they are of.
    pub closed spec fn of(&self) -> (SessionId, DeviceId, nat) {
        self.of@
    }

    /// The tokens `all` of handle `of`.
    pub fn new(all: Vec<B::Comm>, of: Ghost<(SessionId, DeviceId, nat)>) -> (r: Self)
        requires
            forall|k: int| 0 <= k < all@.len() ==> B::comm_on(&#[trigger] all@[k]) == of@,
        ensures
            r@ == all@ && r.of() == of@,
    {
        GpuCommunicators { all, of }
    }

    /// Whether the handle joined no communicator.
    pub fn is_empty(&self) -> (r: bool)
        ensures
            r == (self@.len() == 0),
    {
        self.all.is_empty()
    }

    /// The tokens, for the backend that ends them.
    pub fn into_all(self) -> (r: Vec<B::Comm>)
        ensures
            r@ == self@,
            forall|k: int| 0 <= k < r@.len() ==> B::comm_on(&#[trigger] r@[k]) == self.of(),
    {
        proof {
            use_type_invariant(&self);
        }
        self.all
    }
}

/// **The abort of every communicator of a list of handles of backend `B` has begun.** Only
/// [`begin_all`] makes one, so nobody can claim it of a list with a handle that was not asked:
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::joined::AllAbortsBegun;
/// use coral_runtime_plugin::plugin::backend::Backend;
/// fn forged<B: Backend>(x: AllAbortsBegun<B>) -> AllAbortsBegun<B> {
///     AllAbortsBegun { ..x }
/// }
/// ```
///
/// That a handle's `Backend::abort_comm` begins the abort of all its communicators is the backend's
/// word, tested and not proved.
pub struct AllAbortsBegun<B: Backend> {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read by specifications only"))]
    asked: Ghost<Seq<B>>,
}

impl<B: Backend> AllAbortsBegun<B> {
    /// The handles that were asked.
    pub closed spec fn of(&self) -> Seq<(SessionId, DeviceId, nat)> {
        handle_ids(self.asked@)
    }
}

/// **The communicator tokens of all GPUs of a session, under one seal.** The end of a communicator
/// may wait for its other ranks. If GPUs have several communicators, a wait before every abort has
/// begun can last for ever, with each rank waiting in another communicator. So the seal opens only
/// with an [`AllAbortsBegun`] of the same handles. Before that no loop has a token to wait with,
/// and after it every order is right:
///
/// ```compile_fail,E0616
/// use coral_runtime_plugin::plugin::joined::SealedCommunicators;
/// use coral_runtime_plugin::plugin::backend::Backend;
/// fn before_the_aborts<B: Backend>(all: SealedCommunicators<B>) -> usize {
///     all.rows.len()
/// }
/// ```
///
/// Aborts of another backend's handles do not open it, whatever numbers those handles say:
///
/// ```compile_fail,E0308
/// use coral_runtime_plugin::plugin::joined::{AllAbortsBegun, GpuCommunicators, SealedCommunicators};
/// use coral_runtime_plugin::plugin::backend::Backend;
/// fn another_backends<A: Backend, B: Backend>(all: SealedCommunicators<A>, begun: AllAbortsBegun<B>) -> Vec<GpuCommunicators<A>> {
///     all.open(begun)
/// }
/// ```
pub struct SealedCommunicators<B: Backend> {
    rows: Vec<GpuCommunicators<B>>,
}

impl<B: Backend> SealedCommunicators<B> {
    /// Each GPU's tokens.
    pub closed spec fn view(&self) -> Seq<GpuCommunicators<B>> {
        self.rows@
    }

    /// No GPU's.
    pub fn none() -> (r: Self)
        ensures
            r@ == Seq::<GpuCommunicators<B>>::empty(),
    {
        SealedCommunicators { rows: Vec::new() }
    }

    /// Puts one more GPU's tokens under the seal.
    pub fn push(&mut self, one: GpuCommunicators<B>)
        ensures
            final(self)@ == old(self)@.push(one),
    {
        self.rows.push(one);
    }

    /// Opens the seal: every abort has begun, on the very handles that the tokens are of.
    pub fn open(self, begun: AllAbortsBegun<B>) -> (r: Vec<GpuCommunicators<B>>)
        requires
            begun.of() == self@.map_values(|g: GpuCommunicators<B>| g.of()),
        ensures
            r@ == self@,
    {
        let _begun = begun;
        self.rows
    }
}

/// **Asks every handle of `devs` to begin the abort of all its communicators, and waits for none.**
/// Each is asked, also after one that failed, since a peer may wait for this one's half. Every
/// handle comes back, no longer usable. `Err`: the first fault. Then some abort may not have begun,
/// so there is no [`AllAbortsBegun`], and the caller gives the handles up.
pub fn begin_all<B: Backend>(devs: Vec<B>) -> (r: (Vec<B>, Result<AllAbortsBegun<B>, FaultAt>))
    requires
        forall|i: int| 0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf(),
    ensures
        r.0@.len() == devs@.len(),
        forall|i: int|
            0 <= i < devs@.len() ==> (#[trigger] r.0@[i]).wf() && r.0@[i].view() == (HandleView {
                usable: false,
                ..devs@[i].view()
            }),
        r.1 matches Ok(b) ==> b.of() == handle_ids(devs@),
{
    let ghost given = devs@;
    let mut devs = devs;
    let mut asked: Vec<B> = Vec::new();
    let mut first: Option<FaultAt> = None;
    // Each handle is noted when its own answer came back, so a loop that leaves one out has no
    // `AllAbortsBegun` to give.
    let ghost mut begun = Seq::<B>::empty();
    while !devs.is_empty()
        invariant
            given.len() == asked@.len() + devs@.len(),
            forall|i: int| 0 <= i < devs@.len() ==> #[trigger] devs@[i] == given[asked@.len() + i],
            forall|i: int| 0 <= i < given.len() ==> (#[trigger] given[i]).wf(),
            forall|i: int|
                0 <= i < asked@.len() ==> (#[trigger] asked@[i]).wf() && asked@[i].view() == (
                HandleView { usable: false, ..given[i].view() }),
            first is None ==> begun.len() == asked@.len() && forall|i: int|
                0 <= i < begun.len() ==> handle_id((#[trigger] begun[i]).view()) == handle_id(
                    given[i].view(),
                ),
        decreases devs@.len(),
    {
        assert(devs@[0] == given[asked@.len() as int]);
        let mut dev = devs.remove(0);
        match dev.abort_comm() {
            Ok(()) => {
                proof {
                    begun = begun.push(dev);
                }
            },
            Err(f) => {
                if first.is_none() {
                    first = Some(FaultAt { device: asked.len(), fault: f });
                }
            },
        }
        asked.push(dev);
    }
    match first {
        Some(f) => (asked, Err(f)),
        None => {
            assert(handle_ids(begun) =~= handle_ids(given));
            (asked, Ok(AllAbortsBegun { asked: Ghost(begun) }))
        },
    }
}

} // verus!
#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A launch of device `device` as rank `rank` on communicator `comm`.
    pub fn launch(device: u64, rank: u64, comm: Option<u64>) -> LaunchData {
        LaunchData {
            kernel: 0,
            rank,
            device,
            digest: vec![0; 32],
            grid: Vec::new(),
            block: Vec::new(),
            peer: None,
            args: Vec::new(),
            comm,
        }
    }

    /// A deployment whose one contract is one event of `ls`.
    fn deployment(ls: Vec<LaunchData>) -> DeploymentData {
        use super::super::open_check::tests::{contract_of, device_table};
        DeploymentData {
            contracts: vec![contract_of(ls)],
            ..device_table(&[])
        }
    }

    /// **Each device of the table is opened once**: a device opened twice and a device that nobody
    /// opened are named. Hosts need no handle.
    #[test]
    fn each_device_of_the_table_is_opened_once() {
        let d = super::super::open_check::tests::device_table(&[None, Some("a"), Some("a"), None]);
        assert_eq!(opened_once_refusal(&d, &[1, 2]), None, "control");
        assert_eq!(
            opened_once_refusal(&d, &[2, 1]),
            None,
            "control: another order"
        );
        assert_eq!(
            opened_once_refusal(&d, &[1, 2, 1]),
            Some(GroupRefusal::OpenedTwice {
                first: 0,
                second: 2
            })
        );
        assert_eq!(
            opened_once_refusal(&d, &[1]),
            Some(GroupRefusal::NotOpened { device_id: 2 })
        );
        assert_eq!(
            opened_once_refusal(&d, &[]),
            Some(GroupRefusal::NotOpened { device_id: 1 })
        );
    }

    /// A join of communicator `comm` as `rank` of `world`, in the group with the id `id`.
    fn join(comm: u64, id: u8, rank: u64, world: u64) -> Joined {
        Joined {
            comm,
            group: vec![id; 128],
            rank,
            world,
        }
    }

    fn joins(all: Vec<Joined>) -> JoinedCommunicators {
        all.into_iter().fold(JoinedCommunicators::none(), |js, j| {
            js.with(j).expect("rising numbers")
        })
    }

    /// Two groups that share the middle device: {device 1, device 2} is communicator 0, {device 2,
    /// device 3} is 1.
    fn chain() -> [JoinedCommunicators; 3] {
        [
            joins(vec![join(0, 7, 0, 2)]),
            joins(vec![join(0, 7, 1, 2), join(1, 8, 0, 2)]),
            joins(vec![join(1, 8, 1, 2)]),
        ]
    }

    /// **A device joins by rising number**: a number twice, or one below the last, gives no list.
    #[test]
    fn a_devices_joins_rise() {
        let one = || joins(vec![join(3, 7, 0, 2)]);
        assert_eq!(one().with(join(3, 8, 1, 2)), None, "the same number");
        assert_eq!(one().with(join(2, 8, 1, 2)), None, "a lower number");
        let two = one().with(join(5, 8, 1, 4)).expect("rising");
        assert_eq!(
            (two.get(3), two.get(5)),
            (Some(&join(3, 7, 0, 2)), Some(&join(5, 8, 1, 4)))
        );
        assert_eq!(
            (two.get(4), JoinedCommunicators::none().get(3)),
            (None, None)
        );
        assert_eq!(two.copy(), two);
    }

    /// **A device runs only its own part on each communicator that it joined.** Device 2 is rank 1
    /// of communicator 0 and rank 0 of communicator 1. Negative controls: its rank on the other
    /// communicator, a communicator that it did not join, a half that is missing on one of the two,
    /// a rank twice, and a group with more ranks than the event has launches.
    #[test]
    fn a_device_runs_its_own_part_on_each_communicator() {
        use RankRefusal::{NotJoined, NotOneARank, OtherRank};
        let [first, middle, last] = chain();
        let (low, high) = (
            [launch(1, 0, Some(0)), launch(2, 1, Some(0))],
            [launch(2, 0, Some(1)), launch(3, 1, Some(1))],
        );
        assert_eq!(
            (
                parts_refusal(&low, 1, &first),
                parts_refusal(&low, 2, &middle)
            ),
            (None, None)
        );
        assert_eq!(
            (
                parts_refusal(&high, 2, &middle),
                parts_refusal(&high, 3, &last)
            ),
            (None, None)
        );
        assert_eq!(
            parts_refusal(&low, 3, &last),
            None,
            "no launch on this device"
        );
        let swapped = [launch(3, 0, Some(1)), launch(2, 1, Some(1))];
        assert_eq!(
            parts_refusal(&swapped, 2, &middle),
            Some((OtherRank, 1)),
            "its rank on the other communicator"
        );
        assert_eq!(
            parts_refusal(&[launch(1, 0, Some(1))], 1, &first),
            Some((NotJoined, 0))
        );
        assert_eq!(
            parts_refusal(&low, 2, &JoinedCommunicators::none()),
            Some((NotJoined, 1))
        );
        assert_eq!(
            parts_refusal(&high[..1], 2, &middle),
            Some((NotOneARank, 0)),
            "rank 1's half is missing"
        );
        let twice = [launch(1, 0, Some(0)), launch(2, 0, Some(0))];
        assert_eq!(
            parts_refusal(&twice, 1, &first),
            Some((NotOneARank, 0)),
            "rank 0 twice"
        );
        assert_eq!(
            parts_refusal(&low, 1, &joins(vec![join(0, 7, 0, 3)])),
            Some((NotOneARank, 0)),
            "a group of three"
        );
        assert_eq!(
            parts_refusal(&[launch(1, 0, None)], 1, &JoinedCommunicators::none()),
            None,
            "no collective"
        );
    }

    /// **Each communicator is one whole group with an id of its own**, for groups that share a
    /// device, a pair inside a group of four, and devices that joined nothing. Each negative
    /// control changes one join.
    #[test]
    fn each_communicator_is_one_whole_group() {
        use CommsRefusal::{NotWhole, SharedId};
        assert_eq!(
            whole_groups_refusal(&chain()),
            None,
            "two groups that share a device"
        );
        let four = |rank| join(0, 7, rank, 4);
        let pairs = [
            joins(vec![four(0), join(1, 8, 0, 2)]),
            joins(vec![four(1), join(1, 8, 1, 2)]),
            joins(vec![four(2), join(2, 9, 1, 2)]),
            joins(vec![four(3), join(2, 9, 0, 2)]),
        ];
        assert_eq!(
            whole_groups_refusal(&pairs),
            None,
            "pairs inside a group of four"
        );
        assert_eq!(
            whole_groups_refusal(&[JoinedCommunicators::none(), joins(vec![join(4, 7, 0, 1)])]),
            None,
            "one joined nothing"
        );
        assert_eq!(whole_groups_refusal(&[]), None);
        let last = |j: Joined| {
            let [a, b, _] = chain();
            whole_groups_refusal(&[a, b, joins(vec![j])])
        };
        assert_eq!(last(join(1, 8, 1, 2)), None, "control");
        assert_eq!(
            last(join(1, 9, 1, 2)),
            Some(NotWhole { comm: 1 }),
            "two unique ids"
        );
        assert_eq!(
            last(join(1, 8, 1, 3)),
            Some(NotWhole { comm: 1 }),
            "two sizes"
        );
        assert_eq!(
            last(join(1, 8, 0, 2)),
            Some(NotWhole { comm: 1 }),
            "rank 0 twice"
        );
        assert_eq!(
            last(join(1, 8, 2, 2)),
            Some(NotWhole { comm: 1 }),
            "a rank past the group"
        );
        assert_eq!(
            last(join(2, 9, 1, 2)),
            Some(NotWhole { comm: 1 }),
            "rank 1 is nobody's"
        );
        assert_eq!(
            whole_groups_refusal(&[joins(vec![join(0, 7, 0, u64::MAX)])]),
            Some(NotWhole { comm: 0 }),
            "more ranks than handles"
        );
        let shared = [
            joins(vec![join(0, 7, 0, 2), join(1, 7, 0, 2)]),
            joins(vec![join(0, 7, 1, 2), join(1, 7, 1, 2)]),
        ];
        assert_eq!(
            whole_groups_refusal(&shared),
            Some(SharedId { comm: 0, other: 1 }),
            "on one handle"
        );
        let apart = [joins(vec![join(0, 7, 0, 1)]), joins(vec![join(1, 7, 0, 1)])];
        assert_eq!(
            whole_groups_refusal(&apart),
            Some(SharedId { comm: 0, other: 1 }),
            "on two handles"
        );
    }

    /// **The devices opened are the groups of the deployment's collectives**, or are refused by
    /// name. Devices 1 and 2 sum on communicator 0, devices 2 and 3 on communicator 1.
    #[test]
    fn the_devices_opened_are_the_deployments_groups() {
        use super::super::open_check::tests::contract_of;
        use CommsRefusal::{Handles, IdleRank, NoHandle, NotJoined, NotWhole, OtherRank};
        let plan = |events: Vec<Vec<LaunchData>>| DeploymentData {
            contracts: events.into_iter().map(contract_of).collect(),
            ..deployment(vec![])
        };
        let (low, high) = (
            || vec![launch(1, 0, Some(0)), launch(2, 1, Some(0))],
            || vec![launch(2, 0, Some(1)), launch(3, 1, Some(1))],
        );
        let d = plan(vec![low(), high()]);
        assert_eq!(groups_refusal(&d, &[1, 2, 3], &chain()), None, "control");
        let [a, b, c] = chain();
        assert_eq!(
            groups_refusal(&d, &[3, 1, 2], &[c, a, b]),
            None,
            "control: the handles in another order"
        );
        let [a, b, c] = chain();
        assert_eq!(
            groups_refusal(&d, &[2, 1, 3], &[a, b, c]),
            Some(OtherRank { comm: 0, device: 1 }),
            "two devices swapped"
        );
        assert_eq!(groups_refusal(&d, &[1, 2], &chain()), Some(Handles));
        let [a, b, _] = chain();
        assert_eq!(
            groups_refusal(&d, &[1, 2], &[a, b]),
            Some(NotWhole { comm: 1 }),
            "a handle is missing"
        );
        assert_eq!(
            groups_refusal(&d, &[1, 2, 4], &chain()),
            Some(NoHandle { comm: 1, device: 3 })
        );
        let other = plan(vec![vec![launch(1, 0, Some(1)), launch(2, 1, Some(1))]]);
        assert_eq!(
            groups_refusal(&other, &[1, 2, 3], &chain()),
            Some(NotJoined { comm: 1, device: 1 })
        );
        let half = plan(vec![low(), vec![launch(2, 0, Some(1))]]);
        assert_eq!(
            groups_refusal(&half, &[1, 2, 3], &chain()),
            Some(IdleRank { comm: 1 }),
            "device 3 has no call"
        );
        let quiet = || {
            [
                JoinedCommunicators::none(),
                joins(vec![join(0, 7, 0, 2)]),
                joins(vec![join(0, 7, 1, 2)]),
            ]
        };
        let pair = plan(vec![vec![launch(2, 0, Some(0)), launch(3, 1, Some(0))]]);
        assert_eq!(
            groups_refusal(&pair, &[1, 2, 3], &quiet()),
            None,
            "device 1 joined nothing and no collective runs on it"
        );
        let all = plan(vec![vec![launch(1, 0, Some(0)), launch(3, 1, Some(0))]]);
        assert_eq!(
            groups_refusal(&all, &[1, 2, 3], &quiet()),
            Some(NotJoined { comm: 0, device: 1 }),
            "but one does here"
        );
        let none = plan(vec![vec![launch(1, 0, None)]]);
        assert_eq!(
            groups_refusal(
                &none,
                &[1, 2],
                &[JoinedCommunicators::none(), JoinedCommunicators::none()]
            ),
            None,
            "no collective, no group"
        );
        let waits = [joins(vec![join(0, 7, 0, 2)]), JoinedCommunicators::none()];
        assert_eq!(
            groups_refusal(&none, &[1, 2], &waits),
            Some(NotWhole { comm: 0 }),
            "a join would wait for ever"
        );
    }
}

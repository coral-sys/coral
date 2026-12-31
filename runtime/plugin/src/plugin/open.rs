//! **How a session's devices open.** A backend gives a [`BackendOpener`]: one device, ready to
//! open. [`OpenedDevices::open`] is the only way from openers to handles. It asks nothing of its
//! caller, checks everything before any vendor join, makes each device's handle and loads its files
//! on its own thread, and returns the handles with what a session needs of them (`devices_opened`).
//!
//! The certified deployment is read on the caller's thread only. What a device's thread needs of it
//! is its [`RegisteredDevice`], which owns its data: a thread takes no borrow of the deployment.
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus has a specification for push"
)]
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::Device;
#[cfg(verus_keep_ghost)]
use super::backend::{copies_carry_on, is_device, DevRange, HandleView};
use super::backend::{Backend, Fault};
use super::close::close_devices;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
use super::host::HostSide;
use super::joined::{
    groups_refusal, opened_once_refusal, GpuCommunicators, GroupRefusal, JoinedCommunicators,
    SealedCommunicators,
};
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use super::joined::{handle_id, opened_once};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::handles_cover_collectives;
use super::open_check::{check_device, DeviceRefusal};
#[cfg(verus_keep_ghost)]
use super::open_group::{all_closed_or_held, start_ended};
use super::open_group::{cause, join_all, GroupStartOutcome};
use coral_plan_ir::data::DeviceKindData;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::verify::VerifiedDeployment;
use coral_runtime_submission::registration::{RegisteredSession, DeviceRegistration, SessionAuthority};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, DeviceKind};
use coral_spec::execution::kernel_contract::CommId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId};
use coral_spec::execution::run::SessionId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{RecordedGraph, Submission};
use core::marker::PhantomData;
use vstd::prelude::*;
use vstd::thread::{spawn, JoinHandle};

pub use held::{UnclosedDevice, HeldWhy};

/// A device that did not come to rest, in a module of its own for its accessors' missing docs.
mod held {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::plugin::backend::Fault;
    use vstd::prelude::*;

    verus! {

/// A device that was open and did not come to rest, or that nobody can tell the state of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnclosedDevice {
    /// Its place among those that were asked for.
    pub at: usize,
    /// Why.
    pub why: HeldWhy,
}

/// Why a device is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeldWhy {
    /// Its close failed, with this fault. `None`: its join was given up, so nobody closed it,
    /// and the refusal of its place says why.
    Failed(Option<Fault>),
    /// The thread that had it panicked.
    Panicked,
}

} // verus!
}

verus! {

/// Every host of `d`.
#[verifier::opaque]
pub open spec fn host_set(d: Deployment) -> ISet<DeviceId> {
    ISet::new(|x: DeviceId| is_host(d.devices, x))
}

/// **A handle as it is when it opens**: device id `device_id` of `d` in session `sid`, with home
/// host `home`, every host of `d` usable and the joins `joins`. By its records, which begin when
/// its communicators have joined, nothing is submitted, captured, allocated, given or in flight.
#[verifier::opaque]
pub open spec fn opened_new(
    v: HandleView,
    d: Deployment,
    device_id: u64,
    home: u64,
    sid: SessionId,
    joins: IMap<CommId, CommPlace>,
) -> bool {
    &&& v.device == DeviceId(device_id as nat) && v.host == DeviceId(home as nat) && v.hosts
        == host_set(d)
    &&& v.sid == sid && v.deployment == d && v.joins == joins
    &&& v.usable && v.settled && v.retired == 0
    &&& v.log == Seq::<Submission>::empty() && v.maybe_in_flight == Seq::<Submission>::empty()
    &&& v.captured == IMap::<nat, RecordedGraph>::empty() && v.graph_comms == IMap::<
        nat,
        ISet<CommId>,
    >::empty()
    &&& v.live == ISet::<Addr>::empty() && v.host_given == Seq::<DevRange>::empty() && v.given
        == Seq::<(DeviceId, int, nat)>::empty()
}

/// **One device of a certified deployment, registered in a session, for a backend `B`.** Only
/// device initialization makes one (`RegisteredDevice::of` is private): the device id is a device
/// of the target it was asked for, its home host is a host, and its copies carry `B`'s copy code.
/// No code can make one by hand and skip those checks:
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::{backend::Backend, open::RegisteredDevice, registration::DeviceRegistration};
/// fn made<B: Backend>(registration: DeviceRegistration) -> RegisteredDevice<B> {
///     RegisteredDevice {
///         registration,
///         home: 0,
///         d: vstd::prelude::Ghost::assume_new(),
///         target: vstd::prelude::Ghost::assume_new(),
///         backend: core::marker::PhantomData,
///     }
/// }
/// ```
///
/// ```compile_fail,E0624
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_plan_verifier::verify::VerifiedDeployment;
/// use coral_runtime_plugin::plugin::{backend::Backend, open::RegisteredDevice, registration::SessionAuthority};
/// fn past_startup<B: Backend, L: ServedLibrary>(a: &mut SessionAuthority, v: &VerifiedDeployment<'_, L>) -> bool {
///     RegisteredDevice::<B>::of(a, v, "a target nobody reported", 0, 1).is_ok()
/// }
/// ```
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read by specifications only"))]
pub struct RegisteredDevice<B: Backend> {
    registration: DeviceRegistration,
    home: u64,
    d: Ghost<Deployment>,
    target: Ghost<Seq<char>>,
    backend: PhantomData<B>,
}

impl<B: Backend> RegisteredDevice<B> {
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        device_checked::<B>(self.d@, self.registration.at(), self.home, self.target@)
    }

    /// The deployment.
    pub closed spec fn d(&self) -> Deployment {
        self.d@
    }

    /// The device id.
    pub closed spec fn at(&self) -> u64 {
        self.registration.at()
    }

    /// Its home host.
    pub closed spec fn home(&self) -> u64 {
        self.home
    }

    /// The target its device reported.
    pub closed spec fn target(&self) -> Seq<char> {
        self.target@
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.registration.sid()
    }

    /// Registers device id `device_id` of `v` for a device of target `target`, home host `home`;
    /// refused by name.
    fn of<'a, L: ServedLibrary>(
        authority: &mut SessionAuthority,
        v: &VerifiedDeployment<'a, L>,
        target: &str,
        device_id: u64,
        home: u64,
    ) -> (r: Result<Self, DevicesRefused>)
        ensures
            final(authority).sid() == old(authority).sid(),
            forall|x: u64|
                old(authority).taken().contains(x) ==> #[trigger] final(authority).taken().contains(
                    x,
                ),
            forall|x: u64| #[trigger]
                final(authority).taken().contains(x) ==> old(authority).taken().contains(x) || x
                    < v.d().devices.len(),
            r is Ok ==> final(authority).taken().contains(device_id),
            r matches Ok(x) ==> x.d() == v.d() && x.at() == device_id && x.home() == home && x.sid()
                == old(authority).sid() && x.target() == target@,
            r is Ok ==> device_of_target(v.d(), device_id, target@),
    {
        let copy = B::copy_digest();
        if let Err((why, at)) = check_device(v.data(), target, device_id, home, copy.as_slice()) {
            return Err(DevicesRefused::Device { why, at });
        }
        proof {
            reveal(device_checked);
            reveal(device_of_target);
        }
        match authority.register(device_id) {
            Some(registration) => Ok(
                RegisteredDevice {
                    registration,
                    home,
                    d: Ghost(v.d()),
                    target: Ghost(target@),
                    backend: PhantomData,
                },
            ),
            None => Err(DevicesRefused::RegisteredTwice { device_id }),
        }
    }

    /// The registration and the home host, for the backend that opens it.
    pub fn into_registration(self) -> (r: (DeviceRegistration, u64))
        ensures
            r.0.at() == self.at() && r.0.sid() == self.sid() && r.1 == self.home(),
            device_checked::<B>(self.d(), self.at(), self.home(), self.target()),
    {
        proof {
            use_type_invariant(&self);
        }
        (self.registration, self.home)
    }

    /// **The same registered device for `C`**, a backend that wraps `B` and opens the device by
    /// `B`'s own opener. `None`: `C`'s copies carry another code.
    pub fn recast<C: Backend>(self) -> (r: Option<RegisteredDevice<C>>)
        ensures
            r matches Some(x) ==> x.d() == self.d() && x.at() == self.at() && x.home()
                == self.home() && x.sid() == self.sid() && x.target() == self.target(),
    {
        proof {
            use_type_invariant(&self);
            reveal(device_checked);
        }
        let (b, c) = (B::copy_digest(), C::copy_digest());
        if b.len() != c.len() {
            return None;
        }
        let mut i: usize = 0;
        while i < b.len()
            invariant
                i <= b@.len() == c@.len(),
                b@.take(i as int) =~= c@.take(i as int),
            decreases b@.len() - i,
        {
            if b[i] != c[i] {
                return None;
            }
            assert(b@.take(i + 1) =~= b@.take(i as int).push(b@[i as int]));
            assert(c@.take(i + 1) =~= c@.take(i as int).push(c@[i as int]));
            i += 1;
        }
        assert(b@.take(i as int) =~= b@ && c@.take(i as int) =~= c@);
        Some(
            RegisteredDevice {
                registration: self.registration,
                home: self.home,
                d: self.d,
                target: self.target,
                backend: PhantomData,
            },
        )
    }
}

/// The target a device reported, as its opener gave it.
pub ghost struct ReportedTarget {
    /// Its name, spelled as a device table's backend ids.
    pub name: Seq<char>,
}

/// Device id `device_id` of `d` is a device of target `target`.
#[verifier::opaque]
pub open spec fn device_of_target(d: Deployment, device_id: u64, target: Seq<char>) -> bool {
    device_id < d.devices.len() && d.devices[device_id as int].kind == (DeviceKind::Device {
        backend: target,
    })
}

/// What `RegisteredDevice::of` checked.
#[verifier::opaque]
pub open spec fn device_checked<B: Backend>(
    d: Deployment,
    device_id: u64,
    home: u64,
    target: Seq<char>,
) -> bool {
    &&& device_of_target(d, device_id, target)
    &&& is_device(d, DeviceId(device_id as nat))
    &&& is_host(d.devices, DeviceId(home as nat))
    &&& copies_carry_on(d, DeviceId(device_id as nat), B::copy_code())
}

/// A device that opened, and what its join needs.
pub type OpenedOne<O> = (<O as BackendOpener>::B, <O as BackendOpener>::Join);

/// **One device that did not open.** Its opener closed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceOpenRefused {
    /// The vendor's or the backend's code.
    pub code: i32,
    /// The name of the manifest whose kernel or library call was refused. `None`: the refusal is
    /// about no one file.
    pub file: Option<String>,
    /// Why the device is held, if it did not come to rest or nobody knows it.
    pub held: Option<HeldWhy>,
}

/// The answer of [`BackendOpener::open`].
pub type OpenAnswer<O> = Result<OpenedOne<O>, DeviceOpenRefused>;

/// **One device whose join was refused.**
pub struct JoinRefused<B: Backend> {
    /// The vendor's or the backend's code.
    pub code: i32,
    /// The handle, with the tokens of the communicators that it had joined by then. Only a caller
    /// with every handle can end those, since each end waits for its other ranks. `None`: the
    /// vendor's call has not returned, and the device was given up.
    pub back: Option<(B, GpuCommunicators<B>)>,
}

/// The answer of [`BackendOpener::join`]: the handle and its communicators' tokens.
pub type JoinAnswer<B> = Result<(B, GpuCommunicators<B>), JoinRefused<B>>;

/// `x` is the handle that was `was`, now in some of the communicators `all`, with the tokens of
/// these.
#[verifier::opaque]
pub open spec fn part_joined<B: Backend>(
    x: (B, GpuCommunicators<B>),
    was: HandleView,
    all: IMap<CommId, CommPlace>,
) -> bool {
    &&& x.0.wf() && x.0.view() == (HandleView { joins: x.0.view().joins, ..was }) && token_right::<
        B,
    >(x.1, x.0.view())
    &&& forall|c: CommId| #[trigger]
        x.0.view().joins.contains_key(c) ==> all.contains_key(c) && x.0.view().joins[c] == all[c]
}

/// A handle that joined nothing and captured nothing: it can be closed by itself.
#[verifier::opaque]
pub open spec fn unjoined(v: HandleView) -> bool {
    v.usable && v.joins == IMap::<CommId, CommPlace>::empty() && v.graph_comms.dom().is_empty()
}

/// What a proof reads of [`SealedCommunicators`].
pub type SealedCommunicatorsView<B> = Seq<GpuCommunicators<B>>;

/// **One device, ready to open**: the device, its files, and the group it is to join. One device id
/// opens one device:
///
/// ```compile_fail,E0382
/// use coral_runtime_plugin::plugin::open::{BackendOpener, RegisteredDevice};
/// fn twice<O: BackendOpener>(a: O, b: O, registered: RegisteredDevice<O::B>) -> bool {
///     a.open(registered).is_ok() && b.open(registered).is_ok()
/// }
/// ```
pub trait BackendOpener: Sized {
    /// The handle.
    type B: Backend;

    /// What the join needs once the handle is open.
    type Join;

    /// The joins this opener asks for.
    spec fn asked(&self) -> IMap<CommId, CommPlace>;

    /// The joins `j` will make.
    spec fn to_join(j: &Self::Join) -> IMap<CommId, CommPlace>;

    /// The target the device reports, spelled as a device table's backend ids.
    spec fn device_target(&self) -> Seq<char>;

    /// `b` was opened with every file of this opener. The meaning is the backend's own definition.
    spec fn files_in(&self, b: &Self::B) -> bool;

    /// The target the device reports.
    fn target(&self) -> (t: String)
        ensures
            t@ == self.device_target(),
    ;

    /// The joins it asks for.
    fn asks(&self) -> (j: JoinedCommunicators)
        ensures
            j@ == self.asked(),
    ;

    /// Closes a device that was opened for no device id: waits for its streams within the backend's
    /// limit. `Ok`: it came to rest. `Err`: it did not, and was given up with nothing of it freed.
    fn close(self) -> (r: Result<(), Fault>);

    /// Opens the device as `device_id`, with its files, and joins nothing. One that is refused is
    /// closed here, and the answer says whether it came to rest.
    fn open(self, registered: RegisteredDevice<Self::B>) -> (r: Result<
        (Self::B, Self::Join),
        DeviceOpenRefused,
    >)
        ensures
            r matches Ok((b, j)) ==> b.wf() && opened_new(
                b.view(),
                registered.d(),
                registered.at(),
                registered.home(),
                registered.sid(),
                IMap::empty(),
            ) && Self::to_join(&j) == self.asked() && self.files_in(&b),
    ;

    /// Joins each group that was asked for, by rising communicator number. Every rank of a group
    /// must be calling at the same time. The communicators' tokens come back, for
    /// `Backend::end_comms`.
    ///
    /// The call returns whatever the other ranks do, within a limit that the backend names. If
    /// another rank was refused the code is `OTHER_RANK_REFUSED`, and at the limit it is
    /// `JOIN_UNFINISHED` (`super::open_group`); what a vendor's call that has not returned may
    /// still use is not freed. A refusal gives the handle back, unless the device was given up.
    fn join(b: Self::B, j: Self::Join) -> (r: JoinAnswer<Self::B>)
        requires
            b.wf() && b.view().joins == IMap::<CommId, CommPlace>::empty(),
        ensures
            r matches Ok((x, c)) ==> x.wf() && x.view() == (HandleView {
                joins: Self::to_join(&j),
                ..b.view()
            }) && token_right::<Self::B>(c, x.view()),
            r matches Ok((x, c)) ==> forall|o: Self| #[trigger] o.files_in(&b) ==> o.files_in(&x),
            r matches Err(x) ==> (x.back matches Some(y) ==> part_joined::<Self::B>(
                y,
                b.view(),
                Self::to_join(&j),
            )),
    ;
}

/// **Why the devices did not open**, and what became of them if their group had begun to start.
#[derive(Debug)]
pub struct DeviceInitError {
    /// The first cause.
    pub why: DevicesRefused,
    /// The manifest that the device of `why` was loading, when `why` is about one
    /// ([`DeviceOpenRefused::file`]).
    pub file: Option<String>,
    /// What became of each device of a refused start of a group. `None`: no device had begun to
    /// join, so none has a communicator; each was closed by itself, and nothing ever ran on it.
    pub start: Option<Box<GroupStartOutcome>>,
    /// **Every device that was open and did not come to rest, or that nobody can tell the state
    /// of.** Empty: every device was closed. None is dropped without being listed.
    pub held: Vec<UnclosedDevice>,
}

/// Where a device opens: its device id in the deployment's table and its home host.
pub struct AtDevice<O> {
    /// The device id.
    pub device_id: u64,
    /// The home host.
    pub home: u64,
    /// The device.
    pub opener: O,
}

/// Handle `i` is that of device id `device_ids[i]`, opened new and joined as `js[i]`.
#[verifier::opaque]
pub open spec fn each_new<B: Backend>(
    devs: Seq<B>,
    d: Deployment,
    device_ids: Seq<u64>,
    homes: Seq<u64>,
    sid: SessionId,
    js: Seq<IMap<CommId, CommPlace>>,
) -> bool {
    &&& devs.len() == device_ids.len() && devs.len() == homes.len() && devs.len() == js.len()
    &&& forall|i: int|
        0 <= i < devs.len() ==> (#[trigger] devs[i]).wf() && opened_new(
            devs[i].view(),
            d,
            device_ids[i],
            homes[i],
            sid,
            js[i],
        )
}

/// **Every device of a certified deployment, opened once for one session**, as the one group the
/// deployment's collectives run on. Plan data that nobody certified opens nothing:
///
/// ```compile_fail,E0308
/// use coral_plan_ir::data::DeploymentData;
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_runtime_plugin::plugin::{backend::Backend, open::{BackendOpener, OpenedDevices, AtDevice}};
/// fn opens<B: Backend + Send + 'static, L: ServedLibrary, O: BackendOpener<B = B> + Send + 'static>(v: &DeploymentData, o: Vec<AtDevice<O>>)
/// where
///     O::Join: Send,
///     B::Comm: Send,
/// {
///     let _ = OpenedDevices::open::<L, O>(v, o);
/// }
/// ```
///
/// (On a certified deployment the same call is that of a served target's start.)
///
/// Only [`OpenedDevices::open`] makes one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read by specifications only"))]
pub struct OpenedDevices<B: Backend> {
    devs: Vec<B>,
    homes: Vec<u64>,
    hosts: Vec<HostSide>,
    comms: SealedCommunicators<B>,
    session: RegisteredSession,
    seal: Tracked<Option<SealRight>>,
    d: Ghost<Deployment>,
    device_ids: Ghost<Seq<u64>>,
    targets: Ghost<Seq<ReportedTarget>>,
    joins: Ghost<Seq<IMap<CommId, CommPlace>>>,
}

/// `g` are the communicators' tokens of a handle `v`: they are the handle's own, one for each
/// communicator that it joined and no other. That each token names this handle is
/// `GpuCommunicators`' own invariant.
#[verifier::opaque]
pub open spec fn token_right<B: Backend>(g: GpuCommunicators<B>, v: HandleView) -> bool {
    &&& g.of() == handle_id(v)
    &&& forall|k: int| 0 <= k < g@.len() ==> v.joins.contains_key(B::comm_id(&#[trigger] g@[k]))
    &&& forall|c: CommId| #[trigger]
        v.joins.contains_key(c) ==> exists|k: int|
            0 <= k < g@.len() && B::comm_id(&#[trigger] g@[k]) == c
    &&& forall|a: int, b: int|
        0 <= a < b < g@.len() ==> B::comm_id(&#[trigger] g@[a]) != B::comm_id(&#[trigger] g@[b])
}

/// Tokens `i` are handle `i`'s.
#[verifier::opaque]
pub open spec fn tokens_right<B: Backend>(comms: SealedCommunicatorsView<B>, devs: Seq<B>) -> bool {
    &&& comms.len() == devs.len()
    &&& forall|i: int| 0 <= i < devs.len() ==> token_right::<B>(#[trigger] comms[i], devs[i].view())
}

/// Device id `device_ids[i]` of `d` is of target `targets[i]`.
#[verifier::opaque]
pub open spec fn devices_of_targets(
    d: Deployment,
    device_ids: Seq<u64>,
    targets: Seq<ReportedTarget>,
) -> bool {
    &&& targets.len() == device_ids.len()
    &&& forall|i: int|
        0 <= i < device_ids.len() ==> device_of_target(
            d,
            device_ids[i],
            (#[trigger] targets[i]).name,
        )
}

/// What an [`OpenedDevices`] holds.
#[verifier::opaque]
pub open spec fn devices_opened<B: Backend>(
    devs: Seq<B>,
    d: Deployment,
    device_ids: Seq<u64>,
    homes: Seq<u64>,
    sid: SessionId,
    js: Seq<IMap<CommId, CommPlace>>,
) -> bool {
    &&& each_new(devs, d, device_ids, homes, sid, js)
    &&& opened_once(d, device_ids) && handles_cover_collectives(d, device_ids, js)
}

/// `hosts` are the sides of all hosts of `d` in session `sid`, one each, and nothing ran on them.
#[verifier::opaque]
pub open spec fn hosts_new(hosts: Seq<HostSide>, d: Deployment, sid: SessionId) -> bool {
    &&& forall|i: int|
        0 <= i < hosts.len() ==> {
            &&& (#[trigger] hosts[i]).wf() && hosts[i].sid() == sid && is_host(
                d.devices,
                hosts[i].host(),
            )
            &&& hosts[i].log() == Seq::<Submission>::empty() && hosts[i].ran() == Seq::<
                HostWorkEntry,
            >::empty()
        }
    &&& forall|i: int, j: int|
        0 <= i < j < hosts.len() ==> (#[trigger] hosts[i]).host() != (#[trigger] hosts[j]).host()
    &&& forall|x: DeviceId| #[trigger]
        is_host(d.devices, x) ==> exists|i: int|
            0 <= i < hosts.len() && (#[trigger] hosts[i]).host() == x
}

/// The device ids registered are all device ids of `d` and no other: nothing is left to register,
/// and no registration was held back.
#[verifier::opaque]
pub open spec fn all_registered(a: RegisteredSession, d: Deployment) -> bool {
    forall|x: u64| #[trigger] a.taken().contains(x) <==> x < d.devices.len()
}

/// The side of device id `device_id`, added to the sides of the hosts below it, leaves no host up
/// to `device_id` without its side.
proof fn lemma_host_added(was: Seq<HostSide>, hosts: Seq<HostSide>, d: Deployment, device_id: int)
    requires
        hosts.len() == was.len() + 1 && hosts.take(was.len() as int) =~= was && 0 <= device_id,
        hosts[was.len() as int].host() == DeviceId(device_id as nat),
        forall|x: DeviceId|
            x.0 < device_id && #[trigger] is_host(d.devices, x) ==> exists|i: int|
                0 <= i < was.len() && (#[trigger] was[i]).host() == x,
    ensures
        forall|x: DeviceId|
            x.0 < device_id + 1 && #[trigger] is_host(d.devices, x) ==> exists|i: int|
                0 <= i < hosts.len() && (#[trigger] hosts[i]).host() == x,
{
    assert forall|x: DeviceId|
        x.0 < device_id + 1 && #[trigger] is_host(d.devices, x) implies exists|i: int|
        0 <= i < hosts.len() && (#[trigger] hosts[i]).host() == x by {
        if x.0 < device_id {
            let i = choose|i: int| 0 <= i < was.len() && (#[trigger] was[i]).host() == x;
            assert(hosts.take(was.len() as int)[i] == hosts[i]);
        }
    }
}

/// With each device of `d` opened once, and its device id and every host registered, every device
/// id is.
proof fn lemma_all_registered(a: RegisteredSession, d: Deployment, device_ids: Seq<u64>)
    requires
        opened_once(d, device_ids),
        forall|k: int| 0 <= k < device_ids.len() ==> a.taken().contains(#[trigger] device_ids[k]),
        forall|x: u64| is_host(d.devices, DeviceId(x as nat)) ==> #[trigger] a.taken().contains(x),
        forall|x: u64| #[trigger] a.taken().contains(x) ==> x < d.devices.len(),
    ensures
        all_registered(a, d),
{
    reveal(all_registered);
    reveal(opened_once);
    assert forall|x: u64| x < d.devices.len() implies #[trigger] a.taken().contains(x) by {
        if !is_host(d.devices, DeviceId(x as nat)) {
            assert(!(d.devices[x as int].kind is Host));
            let k = choose|k: int|
                0 <= k < device_ids.len() && #[trigger] device_ids[k] == x as int;
            assert(a.taken().contains(device_ids[k]));
        }
    }
}

/// Registers every host of `v`'s table and makes its side.
fn register_hosts<'a, L: ServedLibrary>(
    authority: &mut SessionAuthority,
    v: &VerifiedDeployment<'a, L>,
) -> (r: Result<Vec<HostSide>, DevicesRefused>)
    ensures
        r is Ok ==> final(authority).sid() == old(authority).sid(),
        r is Ok ==> forall|x: u64|
            old(authority).taken().contains(x) ==> #[trigger] final(authority).taken().contains(x),
        r is Ok ==> forall|x: u64| #[trigger]
            final(authority).taken().contains(x) ==> old(authority).taken().contains(x) || x
                < v.d().devices.len(),
        r matches Ok(hosts) ==> hosts_new(hosts@, v.d(), old(authority).sid()),
        r is Ok ==> forall|x: u64|
            is_host(v.d().devices, DeviceId(x as nat))
                ==> #[trigger] final(authority).taken().contains(x),
{
    let data = v.data();
    let ghost d = v.d();
    let ghost sid = authority.sid();
    let ghost before = authority.taken();
    let mut hosts: Vec<HostSide> = Vec::new();
    let mut device_id: usize = 0;
    while device_id < data.devices.len()
        invariant
            device_id <= data.devices@.len(),
            data.den() == d,
            authority.sid() == sid,
            forall|x: u64| before.contains(x) ==> #[trigger] authority.taken().contains(x),
            forall|x: u64| #[trigger]
                authority.taken().contains(x) ==> before.contains(x) || x < d.devices.len(),
            forall|i: int|
                0 <= i < hosts@.len() ==> {
                    &&& (#[trigger] hosts@[i]).wf() && hosts@[i].sid() == sid && is_host(
                        d.devices,
                        hosts@[i].host(),
                    )
                    &&& hosts@[i].log() == Seq::<Submission>::empty() && hosts@[i].ran() == Seq::<
                        HostWorkEntry,
                    >::empty()
                    &&& hosts@[i].host().0 < device_id
                },
            forall|i: int, j: int|
                0 <= i < j < hosts@.len() ==> (#[trigger] hosts@[i]).host() != (
                #[trigger] hosts@[j]).host(),
            forall|x: DeviceId|
                x.0 < device_id && #[trigger] is_host(d.devices, x) ==> exists|i: int|
                    0 <= i < hosts@.len() && (#[trigger] hosts@[i]).host() == x,
            forall|x: u64|
                x < device_id && is_host(d.devices, DeviceId(x as nat))
                    ==> #[trigger] authority.taken().contains(x),
        decreases data.devices@.len() - device_id,
    {
        proof {
            assert(d.devices[device_id as int] == data.devices@[device_id as int].den());
        }
        if let DeviceKindData::Host = &data.devices[device_id].kind {
            let registration = match authority.register(device_id as u64) {
                Some(registration) => registration,
                None => return Err(DevicesRefused::RegisteredTwice { device_id: device_id as u64 }),
            };
            let ghost was = hosts@;
            hosts.push(HostSide::new(registration));
            proof {
                lemma_host_added(was, hosts@, d, device_id as int);
            }
        }
        device_id += 1;
    }
    proof {
        reveal(hosts_new);
    }
    Ok(hosts)
}

/// **The right to say, once, what one session was opened from.** Only [`OpenedDevices::open`] makes
/// one, with the session's devices. It names the session and the deployment that the devices were
/// opened for. The maker of a server's seal (`OpenSeal::of`, `serving::seal`) uses it up, so a
/// session has at most one seal, and nobody has the right for a session that somebody else opened.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub tracked struct SealRight {
    ghost sid: SessionId,
    ghost d: Deployment,
}

impl SealRight {
    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid
    }

    /// The deployment that its devices were opened for.
    pub closed spec fn d(&self) -> Deployment {
        self.d
    }
}

/// The right `r`, if it is still there, is that of session `sid`, opened for `d`.
// verus-lint: allow(no-new-open-spec): two equations, which whoever takes the right out of the parts reads
pub open spec fn right_of(r: Option<SealRight>, sid: SessionId, d: Deployment) -> bool {
    r matches Some(x) ==> SealRight::sid(&x) == sid && SealRight::d(&x) == d
}

/// The parts of an [`OpenedDevices`].
pub struct OpenedParts<B: Backend> {
    /// The handles.
    pub devs: Vec<B>,
    /// Each handle's home host.
    pub homes: Vec<u64>,
    /// Each handle's communicator tokens, for the close.
    pub comms: SealedCommunicators<B>,
    /// The side of every host, in the table's order.
    pub hosts: Vec<HostSide>,
    /// The session, every device id registered: no code can register one more.
    pub session: RegisteredSession,
    /// The right to the session's seal, until it is used.
    pub seal: Tracked<Option<SealRight>>,
    /// Each handle's device id.
    pub device_ids: Ghost<Seq<u64>>,
    /// The target each handle's device reported.
    pub targets: Ghost<Seq<ReportedTarget>>,
    /// Each handle's join.
    pub joins: Ghost<Seq<IMap<CommId, CommPlace>>>,
}

impl<B: Backend> OpenedParts<B> {
    /// They are every device and every host of `d`, opened for the one session, each device of the
    /// target that its entry of the table names.
    #[verifier::opaque]
    pub open spec fn right(&self, d: Deployment) -> bool {
        &&& devices_opened(
            self.devs@,
            d,
            self.device_ids@,
            self.homes@,
            self.session.sid(),
            self.joins@,
        )
        &&& hosts_new(self.hosts@, d, self.session.sid()) && all_registered(self.session, d)
        &&& tokens_right::<B>(self.comms@, self.devs@) && devices_of_targets(
            d,
            self.device_ids@,
            self.targets@,
        )
        &&& right_of(self.seal@, self.session.sid(), d)
    }

    /// The same devices as one value again, for a session that takes them so.
    pub fn whole(self, d: Ghost<Deployment>) -> (r: OpenedDevices<B>)
        requires
            self.right(d@),
        ensures
            r.d() == d@ && r.handles() == self.devs@ && r.targets() == self.targets@,
    {
        proof {
            reveal(OpenedParts::right);
        }
        let ghost (device_ids, targets, joins) = (self.device_ids@, self.targets@, self.joins@);
        OpenedDevices {
            devs: self.devs,
            homes: self.homes,
            hosts: self.hosts,
            comms: self.comms,
            session: self.session,
            seal: self.seal,
            d,
            device_ids: Ghost(device_ids),
            targets: Ghost(targets),
            joins: Ghost(joins),
        }
    }
}

impl<B: Backend> OpenedDevices<B> {
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& devices_opened(
            self.devs@,
            self.d@,
            self.device_ids@,
            self.homes@,
            self.session.sid(),
            self.joins@,
        )
        &&& hosts_new(self.hosts@, self.d@, self.session.sid()) && all_registered(
            self.session,
            self.d@,
        )
        &&& tokens_right::<B>(self.comms@, self.devs@) && devices_of_targets(
            self.d@,
            self.device_ids@,
            self.targets@,
        )
        &&& right_of(self.seal@, self.session.sid(), self.d@)
    }

    /// The target each device reported, in the openers' order.
    pub closed spec fn targets(&self) -> Seq<ReportedTarget> {
        self.targets@
    }

    /// The deployment.
    pub closed spec fn d(&self) -> Deployment {
        self.d@
    }

    /// Nobody has made the session's seal yet.
    pub closed spec fn unsealed(&self) -> bool {
        self.seal@ is Some
    }

    /// The handles.
    pub closed spec fn handles(&self) -> Seq<B> {
        self.devs@
    }

    /// What a session takes of it.
    pub fn into_parts(self) -> (r: OpenedParts<B>)
        ensures
            r.right(self.d()) && r.targets@ == self.targets() && r.devs@ == self.handles(),
            r.seal@ is Some == self.unsealed(),
    {
        proof {
            use_type_invariant(&self);
            reveal(OpenedParts::right);
        }
        let ghost (device_ids, targets, joins) = (self.device_ids@, self.targets@, self.joins@);
        OpenedParts {
            devs: self.devs,
            homes: self.homes,
            hosts: self.hosts,
            comms: self.comms,
            session: self.session,
            seal: self.seal,
            device_ids: Ghost(device_ids),
            targets: Ghost(targets),
            joins: Ghost(joins),
        }
    }

    /// **Opens every device of `v`'s table**, any number of them. It asks nothing of its caller.
    ///
    /// Every check that needs no open handle comes before the first thread, and no device joins
    /// before every device is open: a rank that was refused would leave the others waiting for it.
    /// The session's authority is made here, since a caller's own could have registered a host
    /// before.
    pub fn open<'a, L: ServedLibrary, O: BackendOpener<B = B> + Send + 'static>(
        v: &VerifiedDeployment<'a, L>,
        openers: Vec<AtDevice<O>>,
    ) -> (r: Result<Self, DeviceInitError>) where
        B: Send + 'static,
        O::Join: Send + 'static,
        B::Comm: Send + 'static,

        ensures
            r matches Ok(x) ==> x.d() == v.d() && x.targets() == reported(openers@) && files_kept(
                openers@,
                x.handles(),
            ) && x.unsealed(),
            r matches Err(x) ==> (x.start matches Some(s) ==> start_ended(
                *s,
                x.why,
                v.d(),
                openers@.map_values(|p: AtDevice<O>| p.device_id),
                openers@.map_values(|p: AtDevice<O>| p.home),
                openers@.map_values(|p: AtDevice<O>| p.opener.asked()),
            )),
            r matches Err(x) ==> (x.start matches Some(s) ==> all_closed_or_held(
                *s,
                x.held@,
                openers@.len() as int,
            )),
    {
        let mut authority = SessionAuthority::open();
        let ghost d = v.d();
        let ghost sid = authority.sid();
        let ghost targets = reported(openers@);
        let mut device_ids: Vec<u64> = Vec::new();
        let mut homes: Vec<u64> = Vec::new();
        let mut js: Vec<JoinedCommunicators> = Vec::new();
        let mut i: usize = 0;
        while i < openers.len()
            invariant
                i <= openers@.len(),
                device_ids@.len() == i && homes@.len() == i && js@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] device_ids@[k] == openers@[k].device_id,
                forall|k: int| 0 <= k < i ==> #[trigger] homes@[k] == openers@[k].home,
                forall|k: int| 0 <= k < i ==> (#[trigger] js@[k])@ == openers@[k].opener.asked(),
            decreases openers@.len() - i,
        {
            device_ids.push(openers[i].device_id);
            homes.push(openers[i].home);
            js.push(openers[i].opener.asks());
            i += 1;
        }
        let ghost jv = js@.map_values(|x: JoinedCommunicators| x@);
        proof {
            assert(device_ids@ =~= openers@.map_values(|p: AtDevice<O>| p.device_id));
            assert(homes@ =~= openers@.map_values(|p: AtDevice<O>| p.home));
            assert(jv =~= openers@.map_values(|p: AtDevice<O>| p.opener.asked()));
        }
        if let Some(why) = opened_once_refusal(v.data(), device_ids.as_slice()) {
            return Err(none_joined(DevicesRefused::Group { why }, openers));
        }
        // At the join each device waits for its whole group, so whole groups are required even when
        // no plan runs a collective.

        if let Some(why) = groups_refusal(v.data(), device_ids.as_slice(), js.as_slice()) {
            return Err(
                none_joined(DevicesRefused::Group { why: GroupRefusal::Comms { why } }, openers),
            );
        }
        // Every device is checked and registered before the first thread starts, the hosts too:
        // nobody registers one afterwards.

        let mut registered: Vec<RegisteredDevice<B>> = Vec::new();
        let mut i: usize = 0;
        while i < openers.len()
            invariant
                i <= openers@.len(),
                d == v.d(),
                authority.sid() == sid,
                forall|k: int|
                    0 <= k < i ==> authority.taken().contains(#[trigger] openers@[k].device_id),
                forall|x: u64| #[trigger] authority.taken().contains(x) ==> x < d.devices.len(),
                registered@.len() == i,
                forall|k: int|
                    0 <= k < i ==> registered_as(
                        #[trigger] registered@[k],
                        d,
                        openers@[k].device_id,
                        openers@[k].home,
                        sid,
                    ),
                targets == reported(openers@),
                forall|k: int|
                    0 <= k < i ==> device_of_target(
                        d,
                        openers@[k].device_id,
                        (#[trigger] targets[k]).name,
                    ),
            decreases openers@.len() - i,
        {
            let target = openers[i].opener.target();
            proof {
                lemma_reported(openers@, i as int);
            }
            match RegisteredDevice::of(
                &mut authority,
                v,
                target.as_str(),
                openers[i].device_id,
                openers[i].home,
            ) {
                Ok(x) => registered.push(x),
                Err(why) => return Err(none_joined(why, openers)),
            }
            i += 1;
        }
        let hosts = match register_hosts(&mut authority, v) {
            Ok(x) => x,
            Err(why) => return Err(none_joined(why, openers)),
        };
        proof {
            assert forall|k: int| 0 <= k < device_ids@.len() implies authority.taken().contains(
                #[trigger] device_ids@[k],
            ) by {
                assert(device_ids@[k] == openers@[k].device_id);
            }
            assert forall|k: int| 0 <= k < device_ids@.len() implies device_of_target(
                d,
                device_ids@[k],
                (#[trigger] targets[k]).name,
            ) by {
                assert(device_ids@[k] == openers@[k].device_id);
            }
            reveal(devices_of_targets);
            reveal(reported);
        }
        // Closed before any handle exists, so no later code of this session can register a device
        // id.
        let session = authority.close();
        proof {
            lemma_all_registered(session, d, device_ids@);
        }
        let ghost os = openers@;
        let opened = open_all::<O>(
            openers,
            registered,
            Ghost(d),
            Ghost(sid),
            Ghost(device_ids@),
            Ghost(homes@),
            Ghost(jv),
        )?;
        let (devs, comms) = join_all::<O>(
            opened,
            Ghost(os),
            Ghost(d),
            Ghost(sid),
            Ghost(device_ids@),
            Ghost(homes@),
            Ghost(jv),
        )?;
        proof {
            reveal(devices_opened);
        }
        let tracked right = SealRight { sid: session.sid(), d };
        Ok(
            OpenedDevices {
                devs,
                homes,
                hosts,
                comms,
                session,
                seal: Tracked(Some(right)),
                d: Ghost(d),
                device_ids: Ghost(device_ids@),
                targets: Ghost(targets),
                joins: Ghost(jv),
            },
        )
    }
}

/// Refuses for `why` before any device was opened: closes each of `openers`, one after the other,
/// also after one that did not close.
fn none_joined<O: BackendOpener>(why: DevicesRefused, openers: Vec<AtDevice<O>>) -> (r:
    DeviceInitError)
    ensures
        r.why == why && r.start is None && r.held@.len() <= openers@.len(),
{
    let n = openers.len();
    let mut openers = openers;
    let mut held: Vec<UnclosedDevice> = Vec::new();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n && openers@.len() == n - i && held@.len() <= i,
        decreases n - i,
    {
        let p = openers.remove(0);
        if let Err(f) = p.opener.close() {
            held.push(UnclosedDevice { at: i, why: HeldWhy::Failed(Some(f)) });
        }
        i += 1;
    }
    DeviceInitError { why, file: None, start: None, held }
}

/// **Closes a handle that joined nothing**, by itself: no other handle has to be asked first.
/// `Err`: it was given up.
pub fn close_unjoined<B: Backend>(dev: B) -> (r: Result<(), Fault>)
    requires
        dev.wf() && unjoined(dev.view()),
{
    let of = Ghost(handle_id(dev.view()));
    let mut comms: SealedCommunicators<B> = SealedCommunicators::none();
    comms.push(GpuCommunicators::new(Vec::new(), of));
    let mut devs: Vec<B> = Vec::new();
    devs.push(dev);
    proof {
        reveal(unjoined);
        reveal(tokens_right);
        reveal(token_right);
    }
    match close_devices(devs, comms) {
        Ok(_closed) => Ok(()),
        Err(x) => Err(x.fault),
    }
}

/// Closes each handle of `left`, given with its place, by itself, so that one that does not close
/// keeps none of the others from it. Returns those that did not close.
fn close_each<B: Backend>(left: Vec<(usize, B)>) -> (held: Vec<UnclosedDevice>)
    requires
        forall|i: int|
            0 <= i < left@.len() ==> (#[trigger] left@[i]).1.wf() && unjoined(left@[i].1.view()),
{
    let mut left = left;
    let mut held: Vec<UnclosedDevice> = Vec::new();
    while !left.is_empty()
        invariant
            forall|i: int|
                0 <= i < left@.len() ==> (#[trigger] left@[i]).1.wf() && unjoined(
                    left@[i].1.view(),
                ),
        decreases left@.len(),
    {
        let (at, dev) = left.remove(0);
        if let Err(f) = close_unjoined(dev) {
            held.push(UnclosedDevice { at, why: HeldWhy::Failed(Some(f)) });
        }
    }
    held
}

/// Handle `i` was opened with every file of opener `i`.
#[verifier::opaque]
pub open spec fn files_kept<O: BackendOpener>(openers: Seq<AtDevice<O>>, devs: Seq<O::B>) -> bool {
    openers.len() == devs.len() && forall|i: int|
        0 <= i < devs.len() ==> openers[i].opener.files_in(&#[trigger] devs[i])
}

/// The targets the devices of `openers` report.
#[verifier::opaque]
pub open spec fn reported<O: BackendOpener>(openers: Seq<AtDevice<O>>) -> Seq<ReportedTarget> {
    openers.map_values(|p: AtDevice<O>| ReportedTarget { name: p.opener.device_target() })
}

/// Target `i` is what opener `i`'s device reports.
proof fn lemma_reported<O: BackendOpener>(openers: Seq<AtDevice<O>>, i: int)
    requires
        0 <= i < openers.len(),
    ensures
        reported(openers).len() == openers.len(),
        reported(openers)[i].name == openers[i].opener.device_target(),
{
    reveal(reported);
}

/// `x` is device id `device_id` of `d` in session `sid`.
spec fn registered_as<B: Backend>(
    x: RegisteredDevice<B>,
    d: Deployment,
    device_id: u64,
    home: u64,
    sid: SessionId,
) -> bool {
    x.d() == d && x.at() == device_id && x.home() == home && x.sid() == sid
}

/// What the thread of one device gives back when it opened.
pub(super) open spec fn open_done<O: BackendOpener>(
    o: O,
    x: (O::B, O::Join),
    d: Deployment,
    device_id: u64,
    home: u64,
    sid: SessionId,
    j: IMap<CommId, CommPlace>,
) -> bool {
    x.0.wf() && opened_new(x.0.view(), d, device_id, home, sid, IMap::empty()) && O::to_join(&x.1)
        == j && o.files_in(&x.0)
}

/// Opens one device on a thread of its own.
fn open_on_thread<O: BackendOpener + Send + 'static>(
    o: O,
    registered: RegisteredDevice<O::B>,
) -> (h: JoinHandle<OpenAnswer<O>>) where O::B: Send + 'static, O::Join: Send + 'static
    ensures
        forall|r: OpenAnswer<O>| #[trigger]
            h.predicate(r) ==> (r matches Ok(x) ==> open_done::<O>(
                o,
                x,
                registered.d(),
                registered.at(),
                registered.home(),
                registered.sid(),
                o.asked(),
            )),
{
    spawn(
        move || -> (r: OpenAnswer<O>)
            ensures
                r matches Ok(x) ==> open_done::<O>(
                    o,
                    x,
                    registered.d(),
                    registered.at(),
                    registered.home(),
                    registered.sid(),
                    o.asked(),
                ),
            { o.open(registered) },
    )
}

/// A device that opened is in no communicator yet.
proof fn lemma_done_unjoined<O: BackendOpener>(
    o: O,
    x: (O::B, O::Join),
    d: Deployment,
    device_id: u64,
    home: u64,
    sid: SessionId,
    j: IMap<CommId, CommPlace>,
)
    requires
        open_done::<O>(o, x, d, device_id, home, sid, j),
    ensures
        x.0.wf() && unjoined(x.0.view()),
{
    reveal(opened_new);
    reveal(unjoined);
    assert(x.0.view().graph_comms.dom() =~= ISet::empty());
}

/// `why` is about the device at place `i`.
fn is_of(why: &DevicesRefused, i: usize) -> bool {
    match why {
        DevicesRefused::Vendor { at, .. } | DevicesRefused::Panicked { at } => *at == i,
        _ => false,
    }
}

/// Opens every device, each on its own thread, and waits for them all. If one is refused, each that
/// opened is closed, and those that did not come to rest are reported.
fn open_all<O: BackendOpener + Send + 'static>(
    openers: Vec<AtDevice<O>>,
    registered: Vec<RegisteredDevice<O::B>>,
    d: Ghost<Deployment>,
    sid: Ghost<SessionId>,
    device_ids: Ghost<Seq<u64>>,
    homes: Ghost<Seq<u64>>,
    js: Ghost<Seq<IMap<CommId, CommPlace>>>,
) -> (r: Result<Vec<OpenedOne<O>>, DeviceInitError>) where
    O::B: Send + 'static,
    O::Join: Send + 'static,

    requires
        openers@.len() == registered@.len() && device_ids@.len() == openers@.len() && homes@.len()
            == openers@.len() && js@.len() == openers@.len(),
        forall|k: int|
            0 <= k < registered@.len() ==> registered_as(
                #[trigger] registered@[k],
                d@,
                device_ids@[k],
                homes@[k],
                sid@,
            ),
        forall|k: int|
            0 <= k < openers@.len() ==> (#[trigger] openers@[k]).opener.asked() == js@[k],
    ensures
        r matches Ok(x) ==> x@.len() == device_ids@.len() && forall|k: int|
            0 <= k < x@.len() ==> open_done::<O>(
                openers@[k].opener,
                #[trigger] x@[k],
                d@,
                device_ids@[k],
                homes@[k],
                sid@,
                js@[k],
            ),
        r matches Err(x) ==> x.start is None,
{
    let n = openers.len();
    let ghost os = openers@;
    let (mut openers, mut registered) = (openers, registered);
    let mut threads: Vec<JoinHandle<OpenAnswer<O>>> = Vec::new();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == device_ids@.len() && homes@.len() == n && js@.len() == n,
            openers@.len() == n - i && registered@.len() == n - i && threads@.len() == i,
            os.len() == n && openers@ == os.skip(i as int),
            forall|k: int|
                0 <= k < registered@.len() ==> registered_as(
                    #[trigger] registered@[k],
                    d@,
                    device_ids@[i + k],
                    homes@[i + k],
                    sid@,
                ),
            forall|k: int|
                0 <= k < openers@.len() ==> (#[trigger] openers@[k]).opener.asked() == js@[i + k],
            forall|k: int, r: OpenAnswer<O>|
                0 <= k < i && #[trigger] threads@[k].predicate(r) ==> (r matches Ok(x)
                    ==> open_done::<O>(
                    os[k].opener,
                    x,
                    d@,
                    device_ids@[k],
                    homes@[k],
                    sid@,
                    js@[k],
                )),
        decreases n - i,
    {
        let p = openers.remove(0);
        assert(openers@ =~= os.skip(i + 1));
        let device_id = registered.remove(0);
        threads.push(open_on_thread(p.opener, device_id));
        i += 1;
    }
    let mut out: Vec<OpenedOne<O>> = Vec::new();
    // The handles that opened after one was refused, each with its place.
    let mut left: Vec<(usize, O::B)> = Vec::new();
    let mut held: Vec<UnclosedDevice> = Vec::new();
    let mut failed: Option<DevicesRefused> = None;
    // The file that the refusal in `failed` is about.
    let mut file: Option<String> = None;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == device_ids@.len() && os.len() == n && homes@.len() == n && js@.len() == n,
            threads@.len() == n - i,
            forall|k: int, r: OpenAnswer<O>|
                0 <= k < threads@.len() && #[trigger] threads@[k].predicate(r) ==> (r matches Ok(x)
                    ==> open_done::<O>(
                    os[i + k].opener,
                    x,
                    d@,
                    device_ids@[i + k],
                    homes@[i + k],
                    sid@,
                    js@[i + k],
                )),
            out@.len() <= i && (failed is None ==> out@.len() == i),
            forall|k: int|
                0 <= k < out@.len() ==> open_done::<O>(
                    os[k].opener,
                    #[trigger] out@[k],
                    d@,
                    device_ids@[k],
                    homes@[k],
                    sid@,
                    js@[k],
                ),
            forall|k: int|
                0 <= k < left@.len() ==> (#[trigger] left@[k]).1.wf() && unjoined(
                    left@[k].1.view(),
                ),
        decreases n - i,
    {
        let t = threads.remove(0);
        match t.join() {
            Ok(Ok(x)) => if failed.is_none() {
                out.push(x);
            } else {
                proof {
                    lemma_done_unjoined::<O>(
                        os[i as int].opener,
                        x,
                        d@,
                        device_ids@[i as int],
                        homes@[i as int],
                        sid@,
                        js@[i as int],
                    );
                }
                left.push((i, x.0));
            },
            Ok(Err(x)) => {
                if let Some(why) = x.held {
                    held.push(UnclosedDevice { at: i, why });
                }
                let named = cause(failed, DevicesRefused::Vendor { at: i, code: x.code });
                if is_of(&named, i) {
                    file = x.file;
                }
                failed = Some(named);
            },
            Err(()) => {
                held.push(UnclosedDevice { at: i, why: HeldWhy::Panicked });
                let named = cause(failed, DevicesRefused::Panicked { at: i });
                if is_of(&named, i) {
                    file = None;
                }
                failed = Some(named);
            },
        }
        i += 1;
    }
    let why = match failed {
        Some(why) => why,
        None => return Ok(out),
    };
    // Those before the first refused one, whose places are their own.
    let ghost given = out@;
    let mut k: usize = 0;
    while !out.is_empty()
        invariant
            k + out@.len() == given.len() && out@ == given.skip(k as int) && given.len() <= n,
            n == device_ids@.len() && os.len() == n && homes@.len() == n && js@.len() == n,
            forall|k: int|
                0 <= k < given.len() ==> open_done::<O>(
                    os[k].opener,
                    #[trigger] given[k],
                    d@,
                    device_ids@[k],
                    homes@[k],
                    sid@,
                    js@[k],
                ),
            forall|k: int|
                0 <= k < left@.len() ==> (#[trigger] left@[k]).1.wf() && unjoined(
                    left@[k].1.view(),
                ),
        decreases out@.len(),
    {
        let x = out.remove(0);
        proof {
            assert(x == given[k as int]);
            lemma_done_unjoined::<O>(
                os[k as int].opener,
                x,
                d@,
                device_ids@[k as int],
                homes@[k as int],
                sid@,
                js@[k as int],
            );
            assert(out@ =~= given.skip(k + 1));
        }
        left.push((k, x.0));
        k += 1;
    }
    held.append(&mut close_each(left));
    Err(DeviceInitError { why, file, start: None, held })
}

} // verus!
pub use refusal::DevicesRefused;

/// Why a deployment's devices did not open, in a module of its own for its accessors' missing docs.
mod refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::{DeviceRefusal, GroupRefusal};
    use vstd::prelude::*;

    verus! {

/// Why a deployment's devices did not open. The process is to end on it, never to open the same
/// devices again: a handle whose join did not return is given up, and its device stays claimed
/// until the process ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevicesRefused {
    /// A device, its home host or its copy code.
    Device {
        /// Why.
        why: DeviceRefusal,
        /// The device id, or the contract of the wrong copy.
        at: u64,
    },
    /// The device id was registered before in this session.
    RegisteredTwice {
        /// The device id.
        device_id: u64,
    },
    /// The openers together.
    Group {
        /// Why.
        why: GroupRefusal,
    },
    /// The vendor refused.
    Vendor {
        /// The opener's place.
        at: usize,
        /// The vendor's code.
        code: i32,
    },
    /// The device's thread panicked.
    Panicked {
        /// The opener's place.
        at: usize,
    },
}

} // verus!
}

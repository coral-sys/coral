//! **One GPU, ready to open** ([`SimtOpener`]): its device, its files and the group it is to join.
//! The device initialization of a deployment (`coral_runtime_plugin::plugin::open`) opens all its
//! GPUs through these.
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus has a specification for push"
)]
use super::comms::JOINED_COMM;
use super::vendor::{close_gpu, coll_entry, Entry};
use super::{vendor, VendorDriver, SimtComm, SimtCore};
use crate::device::comm::{Collectives, RankOf};
use crate::device::Gpu;
use crate::files::{KernelFile, PickFile};
#[cfg(verus_keep_ghost)]
use super::marks::marks_kept;
use coral_collections::same::same;
use coral_runtime_plugin::plugin::joined::{GpuCommunicators, Joined, JoinedCommunicators};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, DeviceCollective};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::joined::handle_id;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::{opened_new, part_joined, token_right, unjoined};
use coral_runtime_plugin::plugin::backend::Fault;
use coral_runtime_plugin::plugin::open::{
    close_unjoined, BackendOpener, RegisteredDevice, HeldWhy, JoinAnswer, JoinRefused,
    DeviceOpenRefused,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{CommId, RankId};
use std::sync::Arc;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The group a GPU is to join, and the collectives it runs there.
#[verifier::reject_recursive_types(V)]
pub struct GroupJoinRequest<V: VendorDriver> {
    /// The process's collective library.
    pub library: Arc<Collectives<V>>,
    /// The group's unique id, made once by rank 0.
    pub id: Vec<u8>,
    /// The GPU's rank.
    pub at: RankOf,
    /// The collectives, by operation and type. One that does not load is refused before any rank
    /// joins.
    pub loads: Vec<(u8, i32)>,
}

impl<V: VendorDriver> GroupJoinRequest<V> {
    /// The communicator that it asks to join, with this GPU's place in it.
    pub closed spec fn den(&self) -> IMap<CommId, CommPlace> {
        IMap::<CommId, CommPlace>::empty().insert(
            CommId(JOINED_COMM as nat),
            CommPlace {
                group: self.id@,
                rank: RankId(self.at.rank as nat),
                world: self.at.nranks as nat,
            },
        )
    }
}

/// The scan of [`collectives_of`] tries operation codes below `OPS` and element type codes below
/// `TYPES`. `coll_entry` refuses a pair that the library has no entry for, so a spare code costs
/// one refusal.
const OPS: u8 = 8;

const TYPES: i32 = 16;

/// Whether some launch of `d` runs on a communicator and names code `digest`.
fn names_collective(d: &DeploymentData, digest: &[u8]) -> bool {
    let mut c: usize = 0;
    while c < d.contracts.len()
        decreases d.contracts@.len() - c,
    {
        let events = &d.contracts[c].events;
        let mut e: usize = 0;
        while e < events.len()
            decreases events@.len() - e,
        {
            let launches = &events[e].launches;
            let mut l: usize = 0;
            while l < launches.len()
                decreases launches@.len() - l,
            {
                if launches[l].comm.is_some() && same(launches[l].digest.as_slice(), digest) {
                    return true;
                }
                l += 1;
            }
            e += 1;
        }
        c += 1;
    }
    false
}

/// **The collectives that deployment `d` launches**, by operation and type, of library `c` on
/// `world` ranks. A GPU of the group loads these. Each is found by its launch digest, so no
/// separate list of them is kept. A collective that `d` launches and that is not found here is not
/// loaded, and device initialization refuses the launch.
pub fn collectives_of<V: VendorDriver>(c: &Collectives<V>, world: u32, d: &DeploymentData) -> Vec<
    (u8, i32),
> {
    let mut out: Vec<(u8, i32)> = Vec::new();
    let mut op: u8 = 0;
    while op < OPS
        decreases OPS - op,
    {
        let mut dtype: i32 = 0;
        while dtype < TYPES
            invariant
                0 <= dtype <= TYPES,
            decreases TYPES - dtype,
        {
            if let Ok(e) = coll_entry(c, op, dtype, world) {
                if names_collective(d, e.digest()) {
                    out.push((op, dtype));
                }
            }
            dtype += 1;
        }
        op += 1;
    }
    out
}

/// **One GPU, ready to open**: its device, which the target has opened (with the BLASLt library if
/// there are picks), its files and its group.
///
/// Its files are those that its plan was checked against ([`SimtOpener::new`]). They cannot be
/// replaced afterwards:
///
/// ```compile_fail,E0616
/// use coral_backend_gpu::{backend::SimtOpener, files::KernelFile};
/// use coral_backend_gpu::backend::VendorDriver;
/// fn other_kernels<V: VendorDriver>(o: &mut SimtOpener<V>, kernels: Vec<KernelFile>) {
///     o.kernels = kernels;
/// }
/// ```
///
/// ```compile_fail,E0616
/// use coral_backend_gpu::{backend::SimtOpener, files::PickFile};
/// use coral_backend_gpu::backend::VendorDriver;
/// fn other_picks<V: VendorDriver>(o: &mut SimtOpener<V>, picks: Vec<PickFile>) {
///     o.picks = picks;
/// }
/// ```
///
/// Its group is not part of what a plan is checked against, so it can change:
///
/// ```
/// use coral_backend_gpu::backend::SimtOpener;
/// use coral_backend_gpu::backend::VendorDriver;
/// fn alone<V: VendorDriver>(o: &mut SimtOpener<V>) {
///     o.group = None;
/// }
/// ```
#[verifier::reject_recursive_types(V)]
pub struct SimtOpener<V: VendorDriver> {
    /// The GPU. From here on only device initialization reaches it.
    dev: Gpu<V>,
    /// The kernels to load.
    kernels: Vec<KernelFile>,
    /// The library picks to admit.
    picks: Vec<PickFile>,
    /// The group to join.
    pub group: Option<GroupJoinRequest<V>>,
    /// The plan that was checked against these files.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "specifications alone read it"))]
    asked_for: Ghost<DeploymentData>,
}

impl<V: VendorDriver> SimtOpener<V> {
    /// The plan that was checked against its kernels and picks. The target states that this is the
    /// plan it was given.
    pub closed spec fn asked_for(&self) -> DeploymentData {
        self.asked_for@
    }

    /// The kernels it loads.
    pub closed spec fn to_load(&self) -> Seq<KernelFile> {
        self.kernels@
    }

    /// The picks it admits.
    pub closed spec fn to_load_picks(&self) -> Seq<PickFile> {
        self.picks@
    }

    /// `dev`, with its BLASLt library if it has picks to admit, ready to open with `kernels` and
    /// `picks` and to join `group`. **No GPU opens for a plan that was not checked**: plan `d`
    /// keeps what the builds of these kernels assume of their arguments (`super::marks::asked_of`).
    /// Any plan can be named here, even one with no launch. That `d` is the plan which will run is
    /// the target's own promise (`ServedTarget::suits`), and `asked_for` lets the target state it
    /// of each GPU.
    pub fn new(
        dev: Gpu<V>,
        kernels: Vec<KernelFile>,
        picks: Vec<PickFile>,
        group: Option<GroupJoinRequest<V>>,
        d: Ghost<DeploymentData>,
    ) -> (o: SimtOpener<V>)
        requires
            marks_kept(kernels@, picks@, d@),
        ensures
            o.to_load() == kernels@ && o.to_load_picks() == picks@ && o.asked() == group_den(group)
                && o.asked_for() == d@,
    {
        SimtOpener { dev, kernels, picks, group, asked_for: d }
    }
}

/// The group a GPU was opened to join, with its collectives, made for that group's size. Only this
/// opener's `open` makes one, so `join` runs on a handle that device initialization made.
#[verifier::reject_recursive_types(V)]
pub struct PendingGroupJoin<V: VendorDriver>(Option<(GroupJoinRequest<V>, Vec<Entry>)>);

/// The collectives that `g` asks for, each a table entry of its library for a group of its size.
fn coll_entries<V: VendorDriver>(g: &GroupJoinRequest<V>) -> (r: Result<Vec<Entry>, i32>) {
    let mut out: Vec<Entry> = Vec::new();
    let mut i: usize = 0;
    while i < g.loads.len()
        decreases g.loads@.len() - i,
    {
        let (op, dtype) = g.loads[i];
        out.push(coll_entry(&g.library, op, dtype, g.at.nranks)?);
        i += 1;
    }
    Ok(out)
}

/// The answer for a GPU whose opening was refused with `code`. `file` names the manifest of the
/// kernel or pick that was being loaded, if one was. The GPU is closed here, by itself, since it is
/// in no group.
fn refused_open<V: VendorDriver>(b: SimtCore<V>, code: i32, file: Option<String>) -> (r:
    DeviceOpenRefused)
    requires
        b.inv() && unjoined(b.hv()),
    ensures
        r.code == code,
{
    let held = match close_unjoined(b) {
        Ok(()) => None,
        Err(f) => Some(HeldWhy::Failed(Some(f))),
    };
    DeviceOpenRefused { code, file, held }
}

/// The communicators that the group request `g` joins: one, or none without a group.
pub closed spec fn group_den<V: VendorDriver>(g: Option<GroupJoinRequest<V>>) -> IMap<
    CommId,
    CommPlace,
> {
    match g {
        Some(x) => x.den(),
        None => IMap::empty(),
    }
}

impl<V: VendorDriver> BackendOpener for SimtOpener<V> {
    type B = SimtCore<V>;

    type Join = PendingGroupJoin<V>;

    closed spec fn asked(&self) -> IMap<CommId, CommPlace> {
        group_den(self.group)
    }

    closed spec fn to_join(j: &PendingGroupJoin<V>) -> IMap<CommId, CommPlace> {
        match j.0 {
            Some(x) => x.0.den(),
            None => IMap::empty(),
        }
    }

    closed spec fn device_target(&self) -> Seq<char> {
        vendor::target_of(&self.dev)
    }

    closed spec fn files_in(&self, b: &SimtCore<V>) -> bool {
        b.loaded() == self.to_load() && b.loaded_picks() == self.to_load_picks()
    }

    fn target(&self) -> (t: String) {
        vendor::target(&self.dev)
    }

    fn asks(&self) -> (j: JoinedCommunicators) {
        match &self.group {
            Some(g) => JoinedCommunicators::one(
                Joined {
                    comm: JOINED_COMM,
                    group: slice_to_vec(g.id.as_slice()),
                    rank: g.at.rank as u64,
                    world: g.at.nranks as u64,
                },
            ),
            None => JoinedCommunicators::none(),
        }
    }

    fn close(self) -> (r: Result<(), Fault>) {
        close_gpu(self.dev)
    }

    fn open(self, registered: RegisteredDevice<SimtCore<V>>) -> (r: Result<
        (SimtCore<V>, PendingGroupJoin<V>),
        DeviceOpenRefused,
    >) {
        let (kernels, picks, group) = (self.kernels, self.picks, self.group);
        let mut b = SimtCore::open(self.dev, registered);
        let ghost v = b.hv();
        proof {
            // A refusal below closes the handle as `open` left it: a refused file changes nothing
            // in it.
            reveal(opened_new);
            reveal(unjoined);
            assert(v.graph_comms.dom() =~= ISet::empty());
        }
        assert(kernels@.take(0) =~= Seq::<KernelFile>::empty() && picks@.take(0) =~= Seq::<
            PickFile,
        >::empty());
        let mut i: usize = 0;
        while i < kernels.len()
            invariant
                b.inv() && b.hv() == v && unjoined(v),
                i <= kernels@.len() && b.loaded() == kernels@.take(i as int) && b.loaded_picks()
                    == Seq::<PickFile>::empty(),
            decreases kernels@.len() - i,
        {
            if let Err(code) = b.load_kernel(&kernels[i]) {
                return Err(refused_open(b, code, Some(kernels[i].manifest.clone())));
            }
            assert(kernels@.take(i + 1) =~= kernels@.take(i as int).push(kernels@[i as int]));
            i += 1;
        }
        assert(kernels@.take(i as int) =~= kernels@);
        let mut i: usize = 0;
        while i < picks.len()
            invariant
                b.inv() && b.hv() == v && unjoined(v),
                i <= picks@.len() && b.loaded() == kernels@ && b.loaded_picks() == picks@.take(
                    i as int,
                ),
            decreases picks@.len() - i,
        {
            if let Err(code) = b.load_pick(&picks[i]) {
                return Err(refused_open(b, code, Some(picks[i].name.clone())));
            }
            assert(picks@.take(i + 1) =~= picks@.take(i as int).push(picks@[i as int]));
            i += 1;
        }
        assert(picks@.take(i as int) =~= picks@);
        let group = match group {
            Some(g) => match coll_entries(&g) {
                Ok(colls) => Some((g, colls)),
                Err(code) => return Err(refused_open(b, code, None)),
            },
            None => None,
        };
        Ok((b, PendingGroupJoin(group)))
    }

    fn join(b: SimtCore<V>, j: PendingGroupJoin<V>) -> (r: JoinAnswer<SimtCore<V>>) {
        proof {
            reveal(token_right);
        }
        let mut b = b;
        let (g, mut colls) = match j.0 {
            Some(x) => x,
            None => {
                let of = Ghost(handle_id(b.hv()));
                return Ok((b, GpuCommunicators::new(Vec::new(), of)));
            },
        };
        // This is the last step that can be refused. A handle that joined goes back to device
        // initialization, which closes it if a peer was refused. A handle whose join was refused
        // goes back too, in no communicator. If the vendor's join call had not returned, the device
        // was given up: it is held here and does not keep a peer from closing.
        let token = match b.attach_comm(g.library, g.id.as_slice(), g.at) {
            Ok(token) => token,
            Err((code, true)) => {
                vendor::abandon(b.dev, b.coll, b.comm);
                return Err(JoinRefused { code, back: None });
            },
            Err((code, false)) => {
                let of = Ghost(handle_id(b.hv()));
                proof {
                    reveal(part_joined);
                }
                return Err(
                    JoinRefused { code, back: Some((b, GpuCommunicators::new(Vec::new(), of))) },
                );
            },
        };
        let ghost v = b.hv();
        let ghost files = (b.loaded(), b.loaded_picks());
        while !colls.is_empty()
            invariant
                b.inv() && b.hv() == v && files == (b.loaded(), b.loaded_picks()),
            decreases colls@.len(),
        {
            b.add_coll(colls.remove(0));
        }
        let of = Ghost(handle_id(v));
        let mut all: Vec<SimtComm> = Vec::new();
        all.push(token);
        let tokens = GpuCommunicators::new(all, of);
        assert(tokens@[0] == token);
        assert(token_right::<SimtCore<V>>(tokens, v)) by {
            assert forall|c: CommId| #[trigger] v.joins.contains_key(c) implies exists|k: int|
                0 <= k < tokens@.len() && <SimtCore<V> as DeviceCollective>::comm_id(
                    &#[trigger] tokens@[k],
                ) == c by {
                assert(<SimtCore<V> as DeviceCollective>::comm_id(&tokens@[0]) == c);
            }
        }
        Ok((b, tokens))
    }
}

} // verus!

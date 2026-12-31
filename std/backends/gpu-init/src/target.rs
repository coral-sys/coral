//! **A kind of SIMT GPU as a target** ([`GpuTarget`]): it checks each group of files that it opens
//! against its pin, and makes its GPUs ready to open with all of them, as ranks of one group. The
//! kind of GPU is given by an [`VendorOpener`]: this file names no device, model, operator,
//! collective or decode rule.
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus has a specification for push"
)]
use crate::joint::check_plan_runs_collective_over;
use crate::tables::{check_plan, refused_words};
#[cfg(verus_keep_ghost)]
use crate::tables::plan_judged;
#[cfg(verus_keep_ghost)]
use crate::joint::plan_runs_collective_over;
use crate::vendor::{Pins, VendorOpener};
use coral_backend_gpu::backend::vendor::{close_gpu, one_session, unique_id, GpuOpenRefusal};
use coral_backend_gpu::backend::marks::asked_of;
#[cfg(verus_keep_ghost)]
use coral_backend_gpu::backend::marks::{
    all_launched_as_built, lemma_asked_box, lemma_asked_kind, lemma_block_registered,
    lemma_built_within, lemma_copies_kept, lemma_grid_full, lemma_grid_in_clusters,
    lemma_marked_reach, lemma_need_met, lemma_numbered_multiple, marks_kept, runs_asked,
    runs_entry, runs_kernel, runs_marked, runs_needing, runs_numbered, shared_within,
};
use coral_backend_gpu::backend::{
    collectives_of, VendorDriver, GroupJoinRequest, SimtComm, SimtCore, SimtOpener,
    PendingGroupJoin,
};
use coral_backend_gpu::device::comm::{Collectives, RankOf};
use coral_backend_gpu::device::Gpu;
use coral_backend_gpu::files::builds::{builds_of, BuildFacts};
#[cfg(verus_keep_ghost)]
use coral_backend_gpu::files::builds::{facts_pinned, lemma_facts_joined};
use coral_backend_gpu::files::{
    copy_kernels, copy_picks, kernel_files, pick_files, ManifestFault, ManifestRefusal, KernelFile,
    PickFile,
};
#[cfg(verus_keep_ghost)]
use coral_backend_gpu::files::{kernels_pinned, kernels_whole, picks_pinned, same_kernels, same_picks};
use coral_collections::same::same;
#[cfg(verus_keep_ghost)]
use coral_backend_gpu::layout::{args::boxes::boxes_say, layout_view};
#[cfg(verus_keep_ghost)]
use coral_backend_gpu::lib_words::multiples;
use coral_backend_gpu::lib_words::product_multiples;
use coral_plan_ir::data::{DeploymentData, LaunchData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::argument_multiples::{arg_multiple, divides_256};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::boxes::TensorBoxSpec;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::marked_pointers::{box_stays, no_code_object, pointer_in_range, ArgumentSite};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::clusters::{grid_full, in_clusters};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::shared_need::{need_met, SharedMemoryNeed};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::slot_asks::{boxes_to, slot_takes, ArgumentRequirement};
use coral_runtime_plugin::plugin::open::{UnclosedDevice, HeldWhy};
use coral_runtime_plugin::plugin::pinned::{pinned_files, NamedBytes, PinnedFile};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::pinned::set_pinned;
use coral_runtime_plugin::plugin::target::{NamedGroup, NamedDigest, ServedTarget, TargetRefused};
use std::marker::PhantomData;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
use vstd::string::StringExecFns;

verus! {

/// The GPUs of `V`, with the pins of the files they open. The serving root gives the pins: those
/// reviewed for the device, or its own when it links kernels of its own.
pub struct GpuTarget<V: VendorOpener> {
    pins: Pins,
    untested_driver: bool,
    vendor: PhantomData<V>,
}

impl<V: VendorOpener> GpuTarget<V> {
    /// The target that opens the files of `pins`.
    pub const fn pinned(pins: Pins) -> (t: Self)
        ensures
            t.pins() == pins,
            !t.untested_driver(),
    {
        GpuTarget { pins, untested_driver: false, vendor: PhantomData }
    }

    /// **The same target, for an operator who allows a kernel driver that Coral was not tested on**
    /// ([`VendorOpener::gpu_with_untested_driver`]). The pins hold as they do without it. The trust
    /// assumptions are about the drivers of the vendor's list, so no claim is made for a session of
    /// this target.
    pub const fn with_untested_driver(pins: Pins) -> (t: Self)
        ensures
            t.pins() == pins,
            t.untested_driver(),
    {
        GpuTarget { pins, untested_driver: true, vendor: PhantomData }
    }

    /// Whether it may open on a driver that is not on the vendor's list.
    pub closed spec fn untested_driver(&self) -> bool {
        self.untested_driver
    }

    /// Its pins.
    pub closed spec fn pins(&self) -> Pins {
        self.pins
    }
}

/// The files that the GPUs load. Only `check` makes one, from files that it compared with the pins.
pub struct CheckedDeviceFiles {
    kernels: Vec<KernelFile>,
    /// The manifests whose code object was not given. This is the normal case: out of the whole
    /// pinned list, the caller gives only the objects that the plan launches. Device initialization
    /// refuses a plan that launches one of the missing objects ([`ServedTarget::has_code`]).
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "specifications alone read it"))]
    missing: Vec<String>,
    picks: Vec<PickFile>,
    /// What the manifests of the kernels and of the picks say of their builds, those of the missing
    /// objects too.
    builds: Vec<BuildFacts>,
    runtime: Vec<PinnedFile>,
    matrix_library: Vec<PinnedFile>,
    /// The collective library's files, for several GPUs only.
    collective: Option<Vec<PinnedFile>>,
    /// The number of GPUs that the files were checked for.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read by specifications only"))]
    gpus: Ghost<nat>,
}

impl CheckedDeviceFiles {
    /// The kernels among the files, in the manifests' order.
    pub closed spec fn kernels_in(&self) -> Seq<KernelFile> {
        self.kernels@
    }

    /// What the manifests among the files say of their builds.
    pub closed spec fn builds_in(&self) -> Seq<BuildFacts> {
        self.builds@
    }

    /// The picks of the matrix library among the files.
    pub closed spec fn picks_in(&self) -> Seq<PickFile> {
        self.picks@
    }
}

/// **What [`ServedTarget::suits`] says of marked pointers**: no launch of a kernel of `f`, found by
/// its launch digest, gives a slot that the kernel's manifest marks a buffer that ends more than
/// 2^31 - 2 bytes past the pointer (`pointer_in_range`).
pub proof fn lemma_suits_reach<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        t.suits(f, &d),
        runs_marked(f.kernels_in(), d, at),
    ensures
        pointer_in_range(
            d.plans@[at.plan as int].frame,
            at.event(d).launches@[at.launch].args@[at.slot],
        ),
{
    lemma_marked_reach(f.kernels@, f.picks@, d, at);
}

/// **What [`ServedTarget::suits`] says of multiples**: a launch of a kernel of `f`, found by its
/// launch digest, passes a multiple of `n` at every slot for which the kernel's manifest, or the
/// table of its struct, gives the number `n`, whatever values the parameters of the plan take
/// (`arg_multiple`). For a pointer, the multiple is its offset in a buffer on a device, whose start
/// is a multiple of 256 (`lemma_pointer_multiple`). Each struct parameter of the kernel has its
/// table among the files, so a slot stands for one argument: a parameter, or a field of a struct. A
/// field's number is that of its line in the table; only a pointer's line has one, and the others
/// count as 1.
pub proof fn lemma_suits_multiple<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
    n: u64,
)
    requires
        t.suits(f, &d),
        runs_numbered(f.kernels_in(), d, at, n),
    ensures
        divides_256(n) && arg_multiple(
            d.devices@,
            d.plans@[at.plan as int].frame,
            at.argument(d),
            n,
        ),
        f.kernels_in()[at.code].unread is None,
{
    lemma_numbered_multiple(f.kernels@, f.picks@, d, at, n);
}

/// **What [`ServedTarget::suits`] says of argument kinds**: a launch of a kernel of `f`, found by
/// its launch digest, passes at every slot what the kernel takes there, whatever values the
/// parameters of the plan take (`slot_takes`): a pointer or NULL, NULL alone, a number of the
/// width, or a number between the slot's bounds. `k` is what the kernel's manifest says of the
/// slot.
pub proof fn lemma_suits_kind<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
    k: ArgumentRequirement,
)
    requires
        t.suits(f, &d),
        runs_asked(f.kernels_in(), d, at, k),
    ensures
        slot_takes(d.plans@[at.plan as int].frame, k.kind, at.argument(d)),
{
    lemma_asked_kind(f.kernels@, f.picks@, d, at, k);
}

/// **What [`ServedTarget::suits`] says of tensor maps**: a launch of a kernel of `f`, found by its
/// launch digest, gives every tensor map of the kernel a box that stays within the memory that the
/// plan has for it (`box_stays`), for every argument that the plan's frame admits. `boxes` are the
/// boxes of the kernel's maps, in order; this slot's is the one after those of the box slots before
/// it (`boxes_to`).
pub proof fn lemma_suits_box<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
    k: ArgumentRequirement,
) -> (boxes: Seq<TensorBoxSpec>)
    requires
        t.suits(f, &d),
        runs_asked(f.kernels_in(), d, at, k) && k.kind is Box,
    ensures
        boxes_say(boxes, layout_view(f.kernels_in()[at.code].by_value@)),
        boxes_to(f.kernels_in()[at.code].slots@, at.slot) < boxes.len() && k.multiple_of % 16 == 0,
        box_stays(d, at, boxes[boxes_to(f.kernels_in()[at.code].slots@, at.slot) as int]),
{
    lemma_asked_box(f.kernels@, f.picks@, d, at, k)
}

/// **What [`ServedTarget::suits`] says of a launch's shared memory**: a launch of a kernel of `f`,
/// found by its launch digest, needs no more shared memory than the kernel is registered with, by
/// the need `n` that the kernel's manifest states, whatever values the parameters of the plan take.
pub proof fn lemma_suits_need<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
    n: SharedMemoryNeed,
)
    requires
        t.suits(f, &d),
        runs_needing(f.kernels_in(), d, at, n),
    ensures
        need_met(d.plans@[at.plan as int].frame, n, at.event(d).launches@[at.launch].args@),
{
    lemma_need_met(f.kernels@, f.picks@, d, at, n);
}

/// **What [`ServedTarget::suits`] says of clusters**: a launch of a kernel of `f`, found by its
/// launch digest, has a grid of whole clusters, of the size that the kernel's manifest names,
/// whatever values the parameters of the plan take.
pub proof fn lemma_suits_clusters<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        t.suits(f, &d),
        runs_kernel(f.kernels_in(), d, at),
    ensures
        in_clusters(
            d.plans@[at.plan as int].frame,
            f.kernels_in()[at.code].cluster@,
            at.event(d).launches@[at.launch].grid@,
        ),
{
    lemma_grid_in_clusters(f.kernels@, f.picks@, d, at);
}

/// **A launch of a kernel of `f` has work at every size of the plan**: no number of its grid can be
/// 0, whatever values the parameters of the plan take.
pub proof fn lemma_suits_grids<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        t.suits(f, &d),
        runs_kernel(f.kernels_in(), d, at),
    ensures
        grid_full(d.plans@[at.plan as int].frame, at.event(d).launches@[at.launch].grid@),
{
    lemma_grid_full(f.kernels@, f.picks@, d, at);
}

/// **A launch of a code object runs a block that its code is registered with**: a kernel the block
/// of its manifest, a pick the block 1, 1, 1. Entry `i` of the kernels and then the picks is the
/// one that the launch runs.
pub proof fn lemma_suits_blocks<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    at: ArgumentSite,
) -> (i: int)
    requires
        t.suits(f, &d),
        at.is_launched(d) && !no_code_object(d.devices@, at.event(d).launches@[at.launch]),
    ensures
        runs_entry(f.kernels_in(), f.picks_in(), at.event(d).launches@[at.launch], i),
{
    lemma_block_registered(f.kernels@, f.picks@, d, at)
}

/// No kernel of `f` is registered with more dynamic shared memory than a block of the vendor's GPU
/// has.
pub proof fn lemma_suits_shared<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    i: int,
)
    requires
        t.suits(f, &d),
        0 <= i < f.kernels_in().len(),
    ensures
        f.kernels_in()[i].smem <= V::block_shared(),
{
    reveal(shared_within);
}

/// No kernel of `f` is built for a larger cluster of blocks than the vendor's GPU runs together.
pub proof fn lemma_suits_together<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    i: int,
)
    requires
        t.suits(f, &d),
        0 <= i < f.kernels_in().len(),
    ensures
        ({
            let c = f.kernels_in()[i].cluster@;
            c[0] * c[1] * c[2] <= V::blocks_together()
        }),
{
    lemma_built_within(f.kernels@, V::blocks_together(), i);
}

/// **What [`ServedTarget::suits`] says of the card's tables** (`plan_judged`).
pub proof fn lemma_suits_tables<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
)
    requires
        t.suits(f, &d),
    ensures
        V::the_card() matches Some(k) ==> plan_judged(k, f.builds_in(), d),
{
}

/// **What [`ServedTarget::suits`] says of several GPUs**: files that were checked for `gpus` GPUs,
/// more than one, suit only a deployment with a plan that launches a collective over all of them.
pub proof fn lemma_suits_joint<V: VendorOpener>(
    t: GpuTarget<V>,
    f: &CheckedDeviceFiles,
    d: DeploymentData,
    gpus: nat,
)
    requires
        t.suits(f, &d) && t.checked(f, gpus) && gpus > 1,
    ensures
        plan_runs_collective_over(d, gpus),
{
    reveal(device_files_pinned);
}

/// The files without their pins.
closed spec fn plain(files: Seq<PinnedFile>) -> Seq<NamedBytes> {
    files.map_values(|f: PinnedFile| (f.0, f.1))
}

/// `tables` are the tables of struct fields that `pin` names, or empty when the device has no pin
/// for them.
spec fn tables_pinned(tables: Seq<PinnedFile>, pin: Option<[u8; 32]>) -> bool {
    match pin {
        Some(x) => set_pinned(tables, x@),
        None => tables.len() == 0,
    }
}

/// Every file of `l` is one that `p` names for `gpus` GPUs, and none that `p` names for them is
/// left out, except the code objects of the manifests in `missing`.
#[verifier::opaque]
closed spec fn device_files_pinned(l: CheckedDeviceFiles, p: Pins, gpus: nat) -> bool {
    &&& l.collective is Some == (gpus > 1) && l.gpus@ == gpus
    &&& l.collective matches Some(c) ==> p.collective_library matches Some(x) && set_pinned(c@, x@)
    &&& set_pinned(l.runtime@, p.runtime@) && set_pinned(l.matrix_library@, p.matrix_library@)
    &&& exists|m: Seq<PinnedFile>, t: Seq<PinnedFile>| #[trigger]
        set_pinned(m, p.kernel_manifests@) && #[trigger] tables_pinned(t, p.struct_tables)
            && kernels_pinned(l.kernels@, plain(m), plain(t)) && kernels_whole(
            l.kernels@,
            l.missing@,
            plain(m),
            plain(t),
        )
    &&& exists|m: Seq<PinnedFile>, takes: [u64; 6]| #[trigger]
        set_pinned(m, p.pick_manifests@) && takes@ == multiples(
            p.matrix_operand,
            p.matrix_workspace,
        ) && #[trigger] picks_pinned(l.picks@, plain(m), takes)
    &&& builds_pinned(l.builds@, p)
}

/// Each of `fs` is what a pinned manifest says of its build, with the pinned table of its structs.
spec fn builds_pinned(fs: Seq<BuildFacts>, p: Pins) -> bool {
    exists|m: Seq<PinnedFile>, q: Seq<PinnedFile>, t: Seq<PinnedFile>, takes: [u64; 6]|
        set_pinned(m, p.kernel_manifests@) && set_pinned(q, p.pick_manifests@) && tables_pinned(
            t,
            p.struct_tables,
        ) && takes@ == multiples(p.matrix_operand, p.matrix_workspace) && #[trigger] facts_pinned(
            fs,
            plain(m) + plain(q),
            plain(t),
            takes,
        )
}

/// The group named `name`, taken out of `given`.
fn take(given: &mut Vec<NamedGroup>, name: &str) -> (r: Result<Vec<NamedBytes>, TargetRefused>) {
    let mut i: usize = 0;
    while i < given.len()
        invariant
            i <= given@.len(),
        decreases given@.len() - i,
    {
        let found = given[i].0.as_str();
        if same(found.as_bytes(), name.as_bytes()) {
            return Ok(given.remove(i).1);
        }
        i += 1;
    }
    Err(
        TargetRefused::Files {
            group: name.to_owned(),
            why: "it was not given".to_owned(),
            held: None,
        },
    )
}

/// The group named `name`, taken out of `given` and checked against its pin.
fn pinned(given: &mut Vec<NamedGroup>, name: &str, pin: &[u8; 32]) -> (r: Result<
    Vec<PinnedFile>,
    TargetRefused,
>)
    ensures
        r matches Ok(x) ==> set_pinned(x@, pin@),
{
    match pinned_files(take(given, name)?, pin) {
        Ok(x) => Ok(x),
        Err(_) => Err(
            TargetRefused::Files {
                group: name.to_owned(),
                why: "it is not the pinned one".to_owned(),
                held: None,
            },
        ),
    }
}

/// The same files without their pins.
fn unpinned(files: Vec<PinnedFile>) -> (r: Vec<NamedBytes>)
    ensures
        r@ == plain(files@),
{
    let ghost given = files@;
    let mut out: Vec<NamedBytes> = Vec::new();
    for file in it: files
        invariant
            given == files@ && out@.len() == it.index@,
            forall|i: int| 0 <= i < out@.len() ==> #[trigger] out@[i] == (given[i].0, given[i].1),
    {
        out.push((file.0, file.1));
    }
    assert(out@ =~= plain(given));
    out
}

/// What is wrong with a group that is left over once every group for `gpus` GPUs was taken: it was
/// given twice, that many GPUs have no use for it, or the target has no group of its name.
/// `tables`: whether tables of struct fields are pinned for the device.
fn left_over<V: VendorOpener>(name: &str, gpus: usize, tables: bool) -> (r: String) {
    let n = name.as_bytes();
    let collective = same(n, "collective library".as_bytes());
    if collective && gpus <= 1 {
        "one GPU runs no collective".to_owned()
    } else if same(n, "struct tables".as_bytes()) && !tables {
        "no table of a struct's fields is pinned for the ".to_owned().concat(V::device_name())
    } else if collective || same(n, "struct tables".as_bytes()) || same(
        n,
        "kernel manifests".as_bytes(),
    ) || same(n, "pick manifests".as_bytes()) || same(n, V::runtime_name().as_bytes()) || same(
        n,
        V::matrix_library_name().as_bytes(),
    ) || same(n, "code objects".as_bytes()) {
        "it was given twice".to_owned()
    } else {
        "the ".to_owned().concat(V::device_name()).concat(" opens no such group")
    }
}

/// No ordinal is in `at` twice.
spec fn each_once(at: Seq<u32>) -> bool {
    forall|i: int, j: int| 0 <= i < j < at.len() ==> at[i] != at[j]
}

/// Whether `at[n]` is also in `at` before index `n`.
fn seen_before(at: &[u32], n: usize) -> (r: bool)
    requires
        n < at@.len(),
    ensures
        !r ==> forall|i: int| 0 <= i < n ==> at@[i] != at@[n as int],
{
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n < at@.len(),
            forall|k: int| 0 <= k < i ==> at@[k] != at@[n as int],
        decreases n - i,
    {
        if at[i] == at[n] {
            return true;
        }
        i += 1;
    }
    false
}

/// The GPUs' ordinals as the vendor takes them.
#[allow(clippy::len_zero, reason = "Verus has no specification for is_empty of a slice")]
fn ordinals(at: &[u32]) -> (r: Result<Vec<i32>, TargetRefused>)
    ensures
        r matches Ok(x) ==> 0 < x@.len() <= u32::MAX && x@.len() == at@.len() && each_once(at@),
        r matches Ok(x) ==> forall|i: int| 0 <= i < x@.len() ==> #[trigger] x@[i] == at@[i],
{
    if at.len() == 0 {
        return Err(TargetRefused::Device { why: "no GPU was named".to_owned(), held: None });
    }
    if at.len() > u32::MAX as usize {
        return Err(
            TargetRefused::Device {
                why: "more GPUs than a group has ranks".to_owned(),
                held: None,
            },
        );
    }
    let mut out: Vec<i32> = Vec::new();
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len() && out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == at@[k],
            forall|j: int, k: int| 0 <= j < k < i ==> at@[j] != at@[k],
        decreases at@.len() - i,
    {
        if at[i] > 0x7fff_ffff {
            let why = "the ordinal ".to_owned().concat(at[i].to_string().as_str()).concat(
                " is too large",
            );
            return Err(TargetRefused::Device { why, held: None });
        }
        if seen_before(at, i) {
            let why = "GPU ".to_owned().concat(at[i].to_string().as_str()).concat(
                " is named twice",
            );
            return Err(TargetRefused::Device { why, held: None });
        }
        out.push(at[i] as i32);
        i += 1;
    }
    Ok(out)
}

/// The refusal of a manifest of group `group`, by its name.
fn refused(group: &str, e: ManifestRefusal) -> TargetRefused {
    let says = match e.why {
        ManifestFault::NotAManifest => ": it is no manifest",
        ManifestFault::NoPin => ": its code-sha256 is not 64 lower-case hex digits",
        ManifestFault::AbiSize => ": a parameter of its abi lines is over 4 GB",
        ManifestFault::Slots => ": its param and abi lines do not name the same parameters",
        ManifestFault::Name(_) => ": it has two parameters of one name, the second is parameter ",
        ManifestFault::Hint => ": a param line has a hint that is not range32 on a pointer",
        ManifestFault::Need => ": its shared-need line is not `<fixed> [<item> <integer parameter>]`, or stands twice",
        ManifestFault::Table(
            _,
        ) => ": the table of a struct does not read or is not its bytes, each once, or a flag is not one byte, parameter ",
        ManifestFault::Map(
            _,
        ) => ": its lines do not say the tensor map of a parameter, once and with an argument for each size, or speak of another map, parameter ",
        ManifestFault::TableUnasked => ": no kernel asks for this table of a struct",
        ManifestFault::Cluster => ": its cluster line is not three numbers from 1 to 8",
        ManifestFault::Pdl => ": its pdl line is none of wait-first, wait-first trigger-after-wait and wait-first-after with a name",
        ManifestFault::OffItsPin => ": the object it names has other bytes than its code-sha256",
        ManifestFault::Multiple(
            _,
        ) => ": the number of its param line does not divide 256, or is over 1 on a float, parameter ",
    };
    let mut why = e.manifest.concat(says);
    if let ManifestFault::Multiple(p)
    | ManifestFault::Table(p)
    | ManifestFault::Map(p)
    | ManifestFault::Name(p) = e.why {
        why = why.concat(p.to_string().as_str());
    }
    TargetRefused::Files { group: group.to_owned(), why, held: None }
}

/// **The vendor's steps that make GPUs ready**, which [`openers_by`] puts in order. A target uses
/// [`Real`]; a test uses a fake.
trait DeviceInitializationSteps {
    /// The driver of the GPUs.
    type Driver: VendorDriver;

    /// What it prepares for a group of GPUs before any of them opens.
    type Prepared;

    /// Opens the GPU `ordinal`.
    fn gpu(&self, ordinal: i32, f: &CheckedDeviceFiles) -> Result<
        Gpu<Self::Driver>,
        GpuOpenRefusal,
    >;

    /// Opens the matrix library on every GPU of `devs`.
    fn matrix_library(&self, devs: &mut Vec<Gpu<Self::Driver>>, f: &CheckedDeviceFiles) -> Result<
        (),
        String,
    >;

    /// Prepares what a group of `world` ranks needs before any of its GPUs opens. `files`: the
    /// collective library's.
    fn prepare(&self, world: u32, files: &[PinnedFile]) -> Result<Self::Prepared, String>;

    /// Opens the process's collective library for the group that `prepared` is for, from the open
    /// GPU `dev`.
    fn collectives(
        &self,
        dev: &Gpu<Self::Driver>,
        prepared: Self::Prepared,
        files: &[PinnedFile],
    ) -> Result<Collectives<Self::Driver>, String>;
}

/// The vendor itself, with the band table of the target's pins and whether the target allows an
/// untested driver.
struct Real<V> {
    bands: Option<&'static str>,
    untested_driver: bool,
    vendor: PhantomData<V>,
}

impl<V: VendorOpener> DeviceInitializationSteps for Real<V> {
    type Driver = V::Driver;

    type Prepared = V::Prepared;

    fn gpu(&self, ordinal: i32, f: &CheckedDeviceFiles) -> Result<Gpu<V::Driver>, GpuOpenRefusal> {
        if self.untested_driver {
            V::gpu_with_untested_driver(ordinal, f.runtime.as_slice())
        } else {
            V::gpu(ordinal, f.runtime.as_slice())
        }
    }

    fn matrix_library(&self, devs: &mut Vec<Gpu<V::Driver>>, f: &CheckedDeviceFiles) -> Result<
        (),
        String,
    > {
        V::matrix_library(devs, f.matrix_library.as_slice())
    }

    fn prepare(&self, world: u32, files: &[PinnedFile]) -> Result<V::Prepared, String> {
        V::prepare(world, self.bands, files)
    }

    fn collectives(
        &self,
        dev: &Gpu<V::Driver>,
        prepared: V::Prepared,
        files: &[PinnedFile],
    ) -> Result<Collectives<V::Driver>, String> {
        V::collectives(dev, prepared, files)
    }
}

/// **The one refusal once a GPU may be open**: closes each of `devs`, which are the first of
/// `gpus`, and says after `why` what became of each. A GPU that does not close does not stop the
/// others from closing: they have not joined a group. `own`: why the GPU after them is held, if its
/// own failed device initialization left it so.
fn close_and_refuse<D: VendorDriver>(
    devs: Vec<Gpu<D>>,
    gpus: &[i32],
    why: String,
    own: Option<HeldWhy>,
) -> TargetRefused {
    let mut devs = devs;
    let mut why = why;
    let open = devs.len();
    let mut held: Option<UnclosedDevice> = None;
    let mut i: usize = 0;
    while i < open
        invariant
            i + devs@.len() == open,
        decreases open - i,
    {
        let end = close_gpu(devs.remove(0));
        if let (None, Err(f)) = (held, end) {
            held = Some(UnclosedDevice { at: i, why: HeldWhy::Failed(Some(f)) });
        }
        // `i` is past `gpus` only if the vendor's matrix library step added GPUs: its contract does
        // not say how many it leaves.

        let gpu = if i < gpus.len() {
            gpus[i].to_string()
        } else {
            "past the last".to_owned()
        };
        let told = match end {
            Ok(()) => " was closed".to_owned(),
            Err(f) => {
                let code = match f.code() {
                    Some(code) => ", code ".to_owned().concat(code.to_string().as_str()),
                    None => String::new(),
                };
                " did not close: ".to_owned().concat(f.reason).concat(code.as_str()).concat(
                    ", and is held until the process ends",
                )
            },
        };
        why = why.concat("; GPU ").concat(gpu.as_str()).concat(told.as_str());
        i += 1;
    }
    if let (None, Some(why)) = (held, own) {
        held = Some(UnclosedDevice { at: open, why });
    }
    TargetRefused::Device { why, held }
}

/// **Evidence that what must come before any GPU opens is done**: when the files have a collective
/// library, the group of GPUs is prepared. [`open_gpus`] takes it as an argument, so no GPU opens
/// first.
struct Ready<'f, P> {
    group: Option<(&'f [PinnedFile], P)>,
}

impl<'f, P> Ready<'f, P> {
    /// Prepares a group of `world` ranks by the steps of `v`.
    fn of<V: DeviceInitializationSteps<Prepared = P>>(
        v: &V,
        f: &'f CheckedDeviceFiles,
        world: u32,
    ) -> (r: Result<Self, TargetRefused>) {
        match &f.collective {
            Some(files) => match v.prepare(world, files.as_slice()) {
                Ok(prepared) => Ok(Ready { group: Some((files.as_slice(), prepared)) }),
                Err(why) => Err(TargetRefused::Device { why, held: None }),
            },
            None => Ok(Ready { group: None }),
        }
    }
}

/// Opens the GPUs `gpus`, in this order, then the matrix library on each, after what `_ready` shows
/// was done. Nothing here makes a watched call: the watch is a thread, and the collective library,
/// which opens later, may set environment variables. A refusal closes the GPUs that are open
/// ([`close_and_refuse`]).
fn open_gpus<V: DeviceInitializationSteps>(
    v: &V,
    f: &CheckedDeviceFiles,
    _ready: &Ready<'_, V::Prepared>,
    gpus: &[i32],
) -> (r: Result<Vec<Gpu<V::Driver>>, TargetRefused>)
    ensures
        r matches Ok(x) ==> x@.len() == gpus@.len(),
{
    let mut devs: Vec<Gpu<V::Driver>> = Vec::new();
    let mut i: usize = 0;
    while i < gpus.len()
        invariant
            i <= gpus@.len(),
        decreases gpus@.len() - i,
    {
        match v.gpu(gpus[i], f) {
            Ok(dev) => devs.push(dev),
            Err(x) => {
                let why = "GPU ".to_owned().concat(gpus[i].to_string().as_str()).concat(
                    " did not open: ",
                ).concat(x.why.as_str());
                return Err(close_and_refuse(devs, gpus, why, x.held));
            },
        }
        i += 1;
    }
    if let Err(why) = v.matrix_library(&mut devs, f) {
        return Err(close_and_refuse(devs, gpus, why, None));
    }
    // The contract of the vendor's step does not say how many GPUs it leaves.

    if devs.len() != gpus.len() {
        return Err(
            close_and_refuse(
                devs,
                gpus,
                "the matrix library did not open on every GPU".to_owned(),
                None,
            ),
        );
    }
    Ok(devs)
}

/// The one group of several GPUs: the process's collective library, the group's id, its size and
/// the collectives that the deployment's plans launch.
#[verifier::reject_recursive_types(D)]
struct Group<D: VendorDriver> {
    library: Arc<Collectives<D>>,
    id: Vec<u8>,
    nranks: u32,
    loads: Vec<(u8, i32)>,
}

impl<D: VendorDriver> Group<D> {
    /// The group of `nranks` GPUs, `first` among them, for deployment `d`. Refused in the library's
    /// words.
    fn of<V: DeviceInitializationSteps<Driver = D>>(
        v: &V,
        first: &Gpu<D>,
        nranks: u32,
        prepared: V::Prepared,
        files: &[PinnedFile],
        d: &DeploymentData,
    ) -> (r: Result<Self, String>) {
        let library = v.collectives(first, prepared, files)?;
        let id = match unique_id(&library) {
            Ok(x) => x,
            Err(_) => return Err("the collective library gave no id for the group".to_owned()),
        };
        let loads = collectives_of(&library, nranks, d);
        Ok(Group { library: Arc::new(library), id, nranks, loads })
    }

    /// What the GPU of rank `rank` asks for.
    fn ask(&self, rank: u32) -> GroupJoinRequest<D> {
        GroupJoinRequest {
            library: Arc::clone(&self.library),
            id: slice_to_vec(self.id.as_slice()),
            at: RankOf { rank, nranks: self.nranks },
            loads: slice_to_vec(self.loads.as_slice()),
        }
    }
}

/// `o` opens a GPU with all the kernels and picks of `f`.
closed spec fn holds_all<D: VendorDriver>(f: &CheckedDeviceFiles, o: &SimtOpener<D>) -> bool {
    same_kernels(o.to_load(), f.kernels@) && same_picks(o.to_load_picks(), f.picks@)
}

/// The GPU `dev`, ready to open with the kernels and the picks of `f`, against which `d` was
/// checked. In a group of several GPUs, `group` is what this one asks for.
fn opener<D: VendorDriver>(
    dev: Gpu<D>,
    f: &CheckedDeviceFiles,
    group: Option<GroupJoinRequest<D>>,
    d: Ghost<DeploymentData>,
) -> (o: SimtOpener<D>)
    requires
        marks_kept(f.kernels@, f.picks@, d@),
    ensures
        holds_all(f, &o) && o.asked_for() == d@,
{
    let (kernels, picks) = (copy_kernels(f.kernels.as_slice()), copy_picks(f.picks.as_slice()));
    proof {
        lemma_copies_kept(kernels@, picks@, f.kernels@, f.picks@, d@);
    }
    SimtOpener::new(dev, kernels, picks, group, d)
}

/// **Whether the card's tables say of each build that `d` launches what the build's opened files
/// say** (`plan_judged`), before any GPU is opened.
fn check_tables<V: VendorOpener>(f: &CheckedDeviceFiles, d: &DeploymentData) -> (r: Result<
    (),
    TargetRefused,
>)
    ensures
        r is Ok ==> (V::the_card() matches Some(k) ==> plan_judged(k, f.builds@, *d)),
{
    let Some(card) = V::card() else {
        return Ok(());
    };
    match check_plan(&card, f.builds.as_slice(), d) {
        Ok(()) => Ok(()),
        Err(x) => Err(
            TargetRefused::Files {
                group: "kernel manifests".to_owned(),
                why: refused_words(x),
                held: None,
            },
        ),
    }
}

/// The longest time limit of a step that a caller may ask for, in seconds.
const LONGEST_STEP_SECS: u32 = 600;

/// **The GPUs `at`, each ready to open with the kernels and the picks of `f`**, by the steps of
/// `v`. A step of the session may take `step_limit_secs`. In order:
/// 1. `d` is checked for what the kernels' builds took for granted of their arguments
///    (`marks_kept`) and, for several GPUs, for a collective over all of them
///    (`plan_runs_collective_over`).
/// 2. When `f` has a collective library, its group is prepared, before a vendor's runtime has
///    threads of its own.
/// 3. Every GPU is opened, then the matrix library on each.
/// 4. When `f` has a collective library, it is opened and gives an id for the group.
/// 5. The watch of the session's GPU calls starts.
///
/// A refusal closes each GPU that is open ([`close_and_refuse`]); no communicator uses the
/// collective library at that point. Each GPU's opener names `d` itself as the deployment that was
/// checked (`SimtOpener::asked_for`). A process opens the collective library once, so after a
/// refusal that came later than that open, the binding refuses a second device initialization of
/// several GPUs.
#[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
fn openers_by<V: DeviceInitializationSteps>(
    v: &V,
    f: &CheckedDeviceFiles,
    d: &DeploymentData,
    at: &[u32],
    most: u32,
    together: u32,
    step_limit_secs: u32,
) -> (r: Result<Vec<SimtOpener<V::Driver>>, TargetRefused>)
    ensures
        r matches Ok(x) ==> x@.len() == at@.len() && forall|i: int|
            0 <= i < x@.len() ==> holds_all(f, #[trigger] &x@[i]) && x@[i].asked_for() == *d,
        r is Ok ==> marks_kept(f.kernels@, f.picks@, *d) && shared_within(f.kernels@, most)
            && all_launched_as_built(f.kernels@, together),
        r is Ok && at@.len() > 1 ==> plan_runs_collective_over(*d, at@.len()),
{
    let gpus = ordinals(at)?;
    if step_limit_secs == 0 || step_limit_secs > LONGEST_STEP_SECS {
        let why = "a step's limit is 1 to 600 seconds, not ".to_owned().concat(
            step_limit_secs.to_string().as_str(),
        );
        return Err(TargetRefused::Device { why, held: None });
    }
    if let Err(why) = asked_of(f.kernels.as_slice(), f.picks.as_slice(), d, most, together) {
        return Err(TargetRefused::Files { group: "kernel manifests".to_owned(), why, held: None });
    }
    if gpus.len() > 1 && !check_plan_runs_collective_over(d, gpus.len()) {
        let why = "no plan launches a collective over all ".to_owned().concat(
            gpus.len().to_string().as_str(),
        ).concat(" GPUs named");
        return Err(TargetRefused::Device { why, held: None });
    }
    let ready = Ready::of(v, f, gpus.len() as u32)?;
    let devs = open_gpus(v, f, &ready, gpus.as_slice())?;
    let group = match ready.group {
        Some((files, p)) => match Group::of(v, &devs[0], gpus.len() as u32, p, files, d) {
            Ok(g) => Some(g),
            Err(why) => return Err(close_and_refuse(devs, gpus.as_slice(), why, None)),
        },
        None => None,
    };
    // The session's watch is a thread, so it starts after the collective library, the last step
    // that sets environment variables.
    let (mut devs, watched) = one_session(devs, step_limit_secs);
    if let Err(code) = watched {
        let why = "the watch of the session's GPU calls did not start, code ".to_owned().concat(
            code.to_string().as_str(),
        );
        return Err(close_and_refuse(devs, gpus.as_slice(), why, None));
    }
    let mut out: Vec<SimtOpener<V::Driver>> = Vec::new();
    while !devs.is_empty()
        invariant
            out@.len() + devs@.len() == at@.len() <= u32::MAX,
            forall|k: int|
                0 <= k < out@.len() ==> holds_all(f, #[trigger] &out@[k]) && out@[k].asked_for()
                    == *d,
            marks_kept(f.kernels@, f.picks@, *d),
            at@.len() > 1 ==> plan_runs_collective_over(*d, at@.len()),
        decreases devs@.len(),
    {
        let ask = match &group {
            Some(g) => Some(g.ask(out.len() as u32)),
            None => None,
        };
        out.push(opener(devs.remove(0), f, ask, Ghost(*d)));
    }
    Ok(out)
}

impl<V: VendorOpener> ServedTarget for GpuTarget<V> {
    type B = SimtCore<V::Driver>;

    type Comm = SimtComm;

    type Opener = SimtOpener<V::Driver>;

    type Join = PendingGroupJoin<V::Driver>;

    type Files = CheckedDeviceFiles;

    closed spec fn pin(&self, name: Seq<char>, devices: nat) -> Option<[u8; 32]> {
        if name == "kernel manifests"@ {
            Some(self.pins.kernel_manifests)
        } else if name == "pick manifests"@ {
            Some(self.pins.pick_manifests)
        } else if name == V::runtime_group() {
            Some(self.pins.runtime)
        } else if name == V::matrix_library_group() {
            Some(self.pins.matrix_library)
        } else if name == "struct tables"@ {
            self.pins.struct_tables
        } else if name == "collective library"@ && devices > 1 {
            self.pins.collective_library
        } else {
            None
        }
    }

    closed spec fn checked(&self, f: &CheckedDeviceFiles, devices: nat) -> bool {
        device_files_pinned(*f, self.pins, devices)
    }

    /// The opener has the kernels and the picks of `f`. This says nothing of the runtime, the
    /// matrix library and the collective library: `openers` hands them to the vendor's calls, which
    /// promise nothing about them.
    closed spec fn opens(&self, f: &CheckedDeviceFiles, o: &SimtOpener<V::Driver>) -> bool {
        holds_all(f, o)
    }

    /// What the target asks of `d` and `f`. Of each launch:
    /// - the pointers that the kernels of `f` keep in 32 bits reach what `d` gives them
    ///   ([`lemma_suits_reach`]);
    /// - each argument is a multiple of the number that its kernel's build took for granted
    ///   ([`lemma_suits_multiple`]), and of the kind that the kernel takes there
    ///   ([`lemma_suits_kind`]);
    /// - where an argument starts the box of a tensor map, the box stays in its place
    ///   ([`lemma_suits_box`]);
    /// - it needs no more shared memory than its kernel is registered with, where the manifest
    ///   states a need ([`lemma_suits_need`]);
    /// - its grid is whole clusters of the blocks that its kernel is built for
    ///   ([`lemma_suits_clusters`]), and none of the grid's numbers can be 0 (`lemma_suits_grids`);
    /// - its block is one that its code is registered with (`lemma_suits_blocks`);
    /// - whatever build of the card's declarations it stands for, by its digest, the card's table
    ///   says of that build what the pinned files say, but for the lists that are trusted
    ///   ([`lemma_suits_tables`]).
    ///
    /// Of the files: no kernel asks for more shared memory than a block of the GPU has
    /// ([`lemma_suits_shared`]), and none is built for a larger cluster than the GPU runs together
    /// ([`lemma_suits_together`]). Of the plans, for several GPUs: one launches a collective over
    /// all of them ([`lemma_suits_joint`]).
    closed spec fn suits(&self, f: &CheckedDeviceFiles, d: &DeploymentData) -> bool {
        &&& marks_kept(f.kernels@, f.picks@, *d) && shared_within(f.kernels@, V::block_shared())
        &&& all_launched_as_built(f.kernels@, V::blocks_together())
        &&& V::the_card() matches Some(k) ==> plan_judged(k, f.builds@, *d)
        &&& f.gpus@ > 1 ==> plan_runs_collective_over(*d, f.gpus@)
    }

    closed spec fn holds(b: &SimtCore<V::Driver>, l: LaunchData) -> bool {
        b.holds_code(l.digest)
    }

    fn check(&self, given: Vec<NamedGroup>, at: &[u32]) -> (r: Result<
        (CheckedDeviceFiles, Vec<NamedDigest>),
        TargetRefused,
    >) {
        ordinals(at)?;
        let mut given = given;
        let p = &self.pins;
        if at.len() > 1 && p.collective_library.is_none() {
            let why = "no collective library is pinned for the ".to_owned().concat(
                V::device_name(),
            ).concat(", so it opens one GPU");
            return Err(TargetRefused::Device { why, held: None });
        }
        let manifests = pinned(&mut given, "kernel manifests", &p.kernel_manifests)?;
        let picks = pinned(&mut given, "pick manifests", &p.pick_manifests)?;
        let tables = match &p.struct_tables {
            Some(pin) => pinned(&mut given, "struct tables", pin)?,
            None => Vec::new(),
        };
        let runtime = pinned(&mut given, V::runtime_name(), &p.runtime)?;
        let matrix_library = pinned(&mut given, V::matrix_library_name(), &p.matrix_library)?;
        let collective = match &p.collective_library {
            Some(pin) if at.len() > 1 => Some(pinned(&mut given, "collective library", pin)?),
            _ => None,
        };
        let objects = take(&mut given, "code objects")?;
        if !given.is_empty() {
            let group = given.remove(0).0;
            let why = left_over::<V>(group.as_str(), at.len(), p.struct_tables.is_some());
            return Err(TargetRefused::Files { group, why, held: None });
        }
        let ghost (gm, gp, gt) = (manifests@, picks@, tables@);
        let manifests = unpinned(manifests);
        // A kernel that takes a struct whose table is not among these is kept as unread, and no
        // plan may launch it.
        let tables = unpinned(tables);
        let kernels = match kernel_files(
            V::object_kind(),
            manifests.as_slice(),
            tables.as_slice(),
            objects,
        ) {
            Ok(x) => x,
            Err(why) => return Err(refused("kernel manifests", why)),
        };
        let takes = product_multiples(p.matrix_operand, p.matrix_workspace);
        let picks = unpinned(picks);
        let ghost (named, tabled) = (plain(gm) + plain(gp), plain(gt));
        let mut builds = builds_of(manifests.as_slice(), tables.as_slice(), &takes);
        let mut more = builds_of(picks.as_slice(), tables.as_slice(), &takes);
        proof {
            lemma_facts_joined(builds@, more@, plain(gm), plain(gp), tabled, takes);
        }
        builds.append(&mut more);
        assert(facts_pinned(builds@, named, tabled, takes));
        let picks = match pick_files(picks, takes) {
            Ok(x) => x,
            Err(why) => return Err(refused("pick manifests", why)),
        };
        let l = CheckedDeviceFiles {
            kernels: kernels.kernels,
            missing: kernels.missing,
            picks,
            builds,
            runtime,
            matrix_library,
            collective,
            gpus: Ghost(at@.len()),
        };
        let mut digests: Vec<NamedDigest> = Vec::new();
        digests.push(("kernel manifests".to_owned(), p.kernel_manifests));
        digests.push(("pick manifests".to_owned(), p.pick_manifests));
        digests.push((V::runtime_name().to_owned(), p.runtime));
        digests.push((V::matrix_library_name().to_owned(), p.matrix_library));
        if let (Some(pin), true) = (&p.collective_library, at.len() > 1) {
            digests.push(("collective library".to_owned(), *pin));
        }
        if let Some(pin) = &p.struct_tables {
            digests.push(("struct tables".to_owned(), *pin));
        }
        proof {
            reveal(device_files_pinned);
            assert(set_pinned(gm, p.kernel_manifests@) && set_pinned(gp, p.pick_manifests@)
                && tables_pinned(gt, p.struct_tables));
            assert(picks_pinned(l.picks@, plain(gp), takes));
            assert(builds_pinned(l.builds@, *p));
            assert(self.checked(&l, at@.len()));
            reveal_strlit("kernel manifests");
            reveal_strlit("pick manifests");
            reveal_strlit("collective library");
            reveal_strlit("struct tables");
            assert("collective library"@.len() == 18 && "struct tables"@.len() == 13);
            assert("kernel manifests"@.len() == 16 && "pick manifests"@.len() == 14);
            V::lemma_names_apart();
            assert forall|i: int| 0 <= i < digests@.len() implies self.pin(
                (#[trigger] digests@[i]).0@,
                at@.len(),
            ) == Some(digests@[i].1) by {
                assert(digests@[0].0@ == "kernel manifests"@);
                assert(digests@[1].0@ == "pick manifests"@);
                assert(digests@[2].0@ == V::runtime_group());
                assert(digests@[3].0@ == V::matrix_library_group());
                assert(at@.len() > 1 ==> digests@[4].0@ == "collective library"@);
                assert(p.struct_tables is Some ==> digests@.last().0@ == "struct tables"@);
                assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5);
            }
            assert forall|name: Seq<char>| #[trigger]
                self.pin(name, at@.len()) is Some implies exists|i: int|
                0 <= i < digests@.len() && (#[trigger] digests@[i]).0@ == name by {
                assert(digests@[0].0@ == "kernel manifests"@);
                assert(digests@[1].0@ == "pick manifests"@);
                assert(digests@[2].0@ == V::runtime_group());
                assert(digests@[3].0@ == V::matrix_library_group());
                assert(at@.len() > 1 ==> digests@[4].0@ == "collective library"@);
                assert(p.struct_tables is Some ==> digests@[digests@.len() - 1].0@
                    == "struct tables"@);
            }
        }
        Ok((l, digests))
    }

    fn openers(
        &self,
        f: CheckedDeviceFiles,
        d: &DeploymentData,
        at: &[u32],
        step_limit_secs: u32,
    ) -> (r: Result<Vec<SimtOpener<V::Driver>>, TargetRefused>) {
        let ghost (given, plan) = (f, *d);
        check_tables::<V>(&f, d)?;
        let out = openers_by(
            &Real::<V> {
                bands: self.pins.bands,
                untested_driver: self.untested_driver,
                vendor: PhantomData,
            },
            &f,
            d,
            at,
            V::most_shared(),
            V::most_together(),
            step_limit_secs,
        )?;
        assert forall|i: int| 0 <= i < out@.len() implies self.opens(
            &given,
            #[trigger] &out@[i],
        ) by {
            assert(holds_all(&f, &out@[i]));
        }
        assert(given.gpus@ == at@.len()) by {
            reveal(device_files_pinned);
        }
        // The trait states this postcondition. Asserting it here makes the planted fault fail in
        // this function.
        assert(self.suits(&given, &plan));
        Ok(out)
    }

    fn has_code(b: &SimtCore<V::Driver>, l: &LaunchData) -> (r: bool) {
        b.has_code(l.digest.as_slice())
    }
}

} // verus!
/// **A target on fake GPUs**, for tests: the same checks of the same files and the same steps in
/// the same order, with the caller's devices and collective library in place of the vendor's. Only
/// in a build with `--cfg coral_fake_driver`, which no served build and no Verus run sets.
#[cfg(coral_fake_driver)]
pub mod on_fake {
    use super::{
        openers_by, GpuTarget, KernelFile, CheckedDeviceFiles, VendorOpener, PinnedFile,
        DeviceInitializationSteps,
    };
    use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
    use coral_backend_gpu::backend::{SimtComm, SimtCore, SimtOpener, PendingGroupJoin};
    use coral_backend_gpu::device::comm::Collectives;
    use coral_backend_gpu::device::Gpu;
    use coral_plan_ir::data::{DeploymentData, LaunchData};
    use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
    use vstd::prelude::*;

    verus! {

/// [`GpuTarget`] on the GPUs that `device` makes from the ordinal, the kernels about to be loaded
/// and the matrix library's files. It does not hold the card's tables against the files: a pretend
/// collective has a digest of its own, which no build of the card has. No Verus build has this
/// module.
pub struct FakeTarget<V: VendorOpener, D, C> {
    /// The target, whose pins the files are checked against.
    pub target: GpuTarget<V>,
    /// Makes the fake device for a GPU, with its matrix library.
    pub device: D,
    /// Makes the collective library for a number of ranks, under the band table of the target's
    /// pins.
    pub collectives: C,
}

impl<
    V: VendorOpener,
    R: Into<GpuOpenRefusal>,
    D: Fn(i32, &[KernelFile], &[PinnedFile]) -> Result<Gpu<V::Driver>, R>,
    C: Fn(u32, Option<&'static str>) -> Result<Collectives<V::Driver>, String>,
> DeviceInitializationSteps for FakeTarget<V, D, C> {
    type Driver = V::Driver;

    type Prepared = u32;

    fn gpu(&self, ordinal: i32, f: &CheckedDeviceFiles) -> Result<Gpu<V::Driver>, GpuOpenRefusal> {
        (self.device)(ordinal, f.kernels.as_slice(), f.matrix_library.as_slice()).map_err(
            Into::into,
        )
    }

    /// Does nothing: the caller's devices come with the fake's functions in place of a loaded
    /// library. `tests/fake-driver/tests/matrix_library.rs` tests the MI210's real step, on a
    /// library of its own.
    fn matrix_library(&self, _: &mut Vec<Gpu<V::Driver>>, _: &CheckedDeviceFiles) -> Result<
        (),
        String,
    > {
        Ok(())
    }

    /// Keeps the number of ranks only: the caller's library sets its own environment variables.
    fn prepare(&self, world: u32, _: &[PinnedFile]) -> Result<u32, String> {
        Ok(world)
    }

    fn collectives(&self, _: &Gpu<V::Driver>, prepared: u32, _: &[PinnedFile]) -> Result<
        Collectives<V::Driver>,
        String,
    > {
        (self.collectives)(prepared, self.target.pins.bands)
    }
}

impl<
    V: VendorOpener,
    R: Into<GpuOpenRefusal>,
    D: Fn(i32, &[KernelFile], &[PinnedFile]) -> Result<Gpu<V::Driver>, R>,
    C: Fn(u32, Option<&'static str>) -> Result<Collectives<V::Driver>, String>,
> ServedTarget for FakeTarget<V, D, C> {
    type B = SimtCore<V::Driver>;

    type Comm = SimtComm;

    type Opener = SimtOpener<V::Driver>;

    type Join = PendingGroupJoin<V::Driver>;

    type Files = CheckedDeviceFiles;

    closed spec fn pin(&self, name: Seq<char>, devices: nat) -> Option<[u8; 32]> {
        self.target.pin(name, devices)
    }

    closed spec fn checked(&self, f: &CheckedDeviceFiles, devices: nat) -> bool {
        self.target.checked(f, devices)
    }

    closed spec fn opens(&self, f: &CheckedDeviceFiles, o: &SimtOpener<V::Driver>) -> bool {
        self.target.opens(f, o)
    }

    closed spec fn suits(&self, f: &CheckedDeviceFiles, d: &DeploymentData) -> bool {
        self.target.suits(f, d)
    }

    closed spec fn holds(b: &SimtCore<V::Driver>, l: LaunchData) -> bool {
        GpuTarget::<V>::holds(b, l)
    }

    fn check(&self, given: Vec<NamedGroup>, at: &[u32]) -> (r: Result<
        (CheckedDeviceFiles, Vec<NamedDigest>),
        TargetRefused,
    >) {
        self.target.check(given, at)
    }

    fn openers(
        &self,
        f: CheckedDeviceFiles,
        d: &DeploymentData,
        at: &[u32],
        step_limit_secs: u32,
    ) -> (r: Result<Vec<SimtOpener<V::Driver>>, TargetRefused>) {
        openers_by(self, &f, d, at, V::most_shared(), V::most_together(), step_limit_secs)
    }

    fn has_code(b: &SimtCore<V::Driver>, l: &LaunchData) -> (r: bool) {
        GpuTarget::<V>::has_code(b, l)
    }
}

} // verus!
}

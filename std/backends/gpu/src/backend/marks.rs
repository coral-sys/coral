//! **What a kernel's build assumes of its arguments, checked before a GPU opens.** [`asked_of`]
//! checks a plan against the files that will load. The lemmas say what then holds of each launch of
//! the plan:
//!
//! - each argument is of its slot's kind: a pointer, NULL, a number, or a number between two bounds
//!   (`lemma_asked_kind`);
//! - no buffer ends too far past a pointer that the kernel keeps in 32 bits (`lemma_marked_reach`);
//! - each argument is a multiple of the number that its parameter requires
//!   (`lemma_numbered_multiple`);
//! - no launch needs more shared memory than its kernel is registered with, where the manifest says
//!   what one needs (`lemma_need_met`);
//! - the grid of a kernel that is built for clusters of blocks is made of whole clusters, those
//!   that its manifest names (`lemma_grid_in_clusters`);
//! - no grid can have a 0 (`lemma_grid_full`);
//! - the block is one that the launched code is registered with (`lemma_block_registered`);
//! - every tensor map of a kernel lies in the buffer that its address names, and in what the
//!   contract declares as written where the kernel writes through it (`lemma_map_stays`).
//!
//! The check is the same for every SIMT target: the facts come from the manifests of the files that
//! load (`crate::files`), whatever GPU they are for.
//!
//! **A pick**, a call into the vendor's matrix library, has the six words of its launch for slots,
//! each of its own kind (`crate::files::pick_asks`). None is marked as a pointer kept in 32 bits,
//! because nothing states how the library's own kernels keep one. The multiples are those that the
//! target says its library requires (`PickFile::takes`).
use super::vendor::{code_digest, CodeFile};
#[cfg(verus_keep_ghost)]
use super::{kernel_code, pick_code};
use crate::files::{pick_asks_of, KernelFile, PickFile};
use crate::layout::args::boxes::boxes_of;
#[cfg(verus_keep_ghost)]
use crate::layout::args::boxes::{box_of_map, boxes_say, lemma_box_said, maps_before};
#[cfg(verus_keep_ghost)]
use crate::layout::{layout_view, maps_in};
use crate::layout::{ByValue, Holds};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::pinned::NamedBytes;
#[cfg(verus_keep_ghost)]
use crate::files::{
    kernel_is, order::lemma_maps_in_order, pick_asks, lemma_pick_asks, lemma_same_kernel,
    lemma_same_lengths, lemma_same_pick, same_kernels, same_picks,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::argument_multiples::{always_multiple, arg_multiple, divides_256};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ArgData, FrameData, LaunchData};
use coral_plan_devices::marked_pointers::{check_marked_pointers, CodeRequirements, ArgumentRefusal};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::boxes::{box_read, TensorBoxSpec};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::marked_pointers::{
    launches_meet_code, box_stays, box_stays_at, lemma_launch_block, lemma_launch_clusters,
    lemma_launch_full, lemma_launch_need, lemma_slot_asked, lemma_slot_near, no_code_object,
    pointer_in_range, theorem_box_stays, ArgumentSite, MAX_32_BIT_OFFSET_BYTES,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::clusters::{block_is, grid_full, in_clusters};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::shared_need::{need_met, SharedMemoryNeed};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::slot_asks::{
    boxes_to, number_of, slot_takes, ArgumentRequirement, ArgumentKind,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{inside::*, ranges::params_in};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
use vstd::string::StringExecFns;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The kernels handed to a device are copies of the ones that a plan was checked against. A copy
/// has the same launch digest.
pub proof fn lemma_copies_have_one_code(a: Seq<KernelFile>, b: Seq<KernelFile>)
    requires
        same_kernels(a, b),
    ensures
        forall|i: int| 0 <= i < a.len() ==> kernel_code(#[trigger] a[i]) == kernel_code(b[i]),
{
    assert forall|i: int| 0 <= i < a.len() implies kernel_code(#[trigger] a[i]) == kernel_code(
        b[i],
    ) by {
        lemma_same_kernel(a, b, i);
    }
}

/// `x` has the digest and the name of kernel `k`, says of each slot what `k`'s manifest lines say,
/// has the boxes of `k`'s tensor maps, and has the cluster and the block that `k`'s manifest names.
spec fn entry_of(x: CodeRequirements, k: KernelFile) -> bool {
    &&& kernel_code(k) == Some(x.digest)
    &&& x.slots@ == k.slots@ && x.first_unknown_param == k.unread && x.shared_memory_need == k.need
        && boxes_say(x.boxes@, layout_view(k.by_value@))
    &&& x.name@ == k.manifest@ && x.cluster == k.cluster && x.block == k.block
}

/// `x` has the digest and the name of pick `p`, says what each of its six words must be, is built
/// for no cluster and runs in a block of 1, 1, 1.
spec fn pick_entry_of(x: CodeRequirements, p: PickFile) -> bool {
    pick_code(p) == Some(x.digest) && x.first_unknown_param is None && x.shared_memory_need is None
        && x.name@ == p.name@ && x.slots@ == pick_asks(p.takes) && x.cluster@ == seq![1u32, 1, 1]
        && x.block@ == seq![1u32, 1, 1]
}

/// `x` has an entry for each of `kernels`, with its launch digest, what its slots require and its
/// manifest's name, then one for each of `picks`, with its launch digest and what its six words
/// require.
#[verifier::opaque]
pub closed spec fn marks_listed(
    x: Seq<CodeRequirements>,
    kernels: Seq<KernelFile>,
    picks: Seq<PickFile>,
) -> bool {
    &&& x.len() == kernels.len() + picks.len()
    &&& forall|i: int| 0 <= i < kernels.len() ==> entry_of(#[trigger] x[i], kernels[i])
    &&& forall|i: int|
        kernels.len() <= i < x.len() ==> pick_entry_of(#[trigger] x[i], picks[i - kernels.len()])
}

/// What the list `x` says of kernel `i`.
pub proof fn lemma_marks_listed(
    x: Seq<CodeRequirements>,
    kernels: Seq<KernelFile>,
    picks: Seq<PickFile>,
    i: int,
)
    requires
        marks_listed(x, kernels, picks),
        0 <= i < kernels.len(),
    ensures
        i < x.len() && kernel_code(kernels[i]) == Some(x[i].digest),
        x[i].slots@ == kernels[i].slots@ && x[i].first_unknown_param == kernels[i].unread
            && x[i].shared_memory_need == kernels[i].need && x[i].cluster == kernels[i].cluster
            && x[i].block == kernels[i].block,
        boxes_say(x[i].boxes@, layout_view(kernels[i].by_value@)),
{
    reveal(marks_listed);
    assert(entry_of(x[i], kernels[i]));
}

/// **What a plan is checked against, for the code of `kernels` and `picks`**: what the build of
/// each says of its slots, under the digest by which a launch names it. For a pick, a call into the
/// library, these are the kinds and the multiples of its six words (`pick_asks`). A code without a
/// digest is refused by its manifest's name.
pub fn code_marks(kernels: &[KernelFile], picks: &[PickFile]) -> (r: Result<
    Vec<CodeRequirements>,
    String,
>)
    ensures
        r matches Ok(x) ==> marks_listed(x@, kernels@, picks@),
{
    let mut out: Vec<CodeRequirements> = Vec::new();
    let mut i: usize = 0;
    while i < kernels.len()
        invariant
            i <= kernels@.len() && out@.len() == i,
            forall|j: int| 0 <= j < i ==> entry_of(#[trigger] out@[j], kernels@[j]),
        decreases kernels@.len() - i,
    {
        let k = &kernels[i];
        let of = k;
        let Some(digest) = code_digest(&CodeFile::Kernel(of)) else {
            return Err(
                k.manifest.clone().concat(": its symbol is not text, so no launch can name it"),
            );
        };
        out.push(
            CodeRequirements {
                digest,
                name: k.manifest.clone(),
                slots: slice_to_vec(k.slots.as_slice()),
                boxes: boxes_of(k.by_value.as_slice()),
                first_unknown_param: k.unread,
                shared_memory_need: k.need,
                cluster: k.cluster,
                block: k.block,
            },
        );
        i += 1;
    }
    let mut p: usize = 0;
    while p < picks.len()
        invariant
            p <= picks@.len() && out@.len() == kernels@.len() + p,
            forall|j: int| 0 <= j < kernels@.len() ==> entry_of(#[trigger] out@[j], kernels@[j]),
            forall|j: int|
                kernels@.len() <= j < out@.len() ==> pick_entry_of(
                    #[trigger] out@[j],
                    picks@[j - kernels@.len()],
                ),
        decreases picks@.len() - p,
    {
        let Some(digest) = code_digest(&CodeFile::Pick(&picks[p])) else {
            return Err(picks[p].name.clone().concat(": it gives no launch digest"));
        };
        out.push(
            CodeRequirements {
                digest,
                name: picks[p].name.clone(),
                slots: pick_asks_of(&picks[p].takes),
                boxes: Vec::new(),
                first_unknown_param: None,
                shared_memory_need: None,
                cluster: [1, 1, 1],
                block: [1, 1, 1],
            },
        );
        assert(out@.last().cluster@ =~= seq![1u32, 1, 1] && out@.last().block@ =~= seq![
            1u32,
            1,
            1,
        ]);
        p += 1;
    }
    proof {
        reveal(marks_listed);
    }
    Ok(out)
}

/// `why`, followed by `what` and the number `n`.
fn numbered(why: String, what: &str, n: usize) -> String {
    why.concat(what).concat(n.to_string().as_str())
}

/// The refusal message for a plan that breaks what `codes` says: the kernel's manifest, the slot,
/// the cause with the bytes or the multiple it is about, and the place in the plan.
fn marks_refused(e: ArgumentRefusal, codes: &[CodeRequirements]) -> String {
    let mut why = match e.code {
        Some(i) if i < codes.len() => codes[i].name.clone(),
        _ => "a launch".to_owned(),
    };
    if let Some(s) = e.slot {
        why = numbered(why, ", parameter ", s);
    }
    why = why.concat(": ").concat(e.cause);
    if let Some(n) = e.bytes {
        why = why.concat(", ").concat(n.to_string().as_str()).concat(" bytes");
    }
    if let Some(n) = e.multiple_of {
        why = why.concat(", ").concat(n.to_string().as_str());
    }
    why = numbered(numbered(why, " (plan ", e.plan), ", unit ", e.unit);
    numbered(numbered(why, ", event ", e.event), ", launch ", e.launch).concat(")")
}

/// `d` keeps what the builds of the kernels `ks`, opened with the picks `ps`, assume. Each launch
/// of a code object names one of theirs. No launched kernel has a parameter of which nothing is
/// said, and each argument is what is said of its slot. No launch needs more shared memory than its
/// kernel is given. The grid of a kernel that is built for clusters is whole clusters. A grid has
/// three numbers of which none can be 0. A launch's block is one that its code is registered with
/// (`launches_meet_code`).
pub closed spec fn marks_kept(ks: Seq<KernelFile>, ps: Seq<PickFile>, d: DeploymentData) -> bool {
    exists|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, ks, ps) && launches_meet_code(d, codes)
}

/// No kernel of `ks` asks for more than `most` bytes of dynamic shared memory, which is what one
/// block of the target's GPU has. This does not count the static shared memory inside a kernel's
/// object, which no manifest states.
#[verifier::opaque]
pub open spec fn shared_within(ks: Seq<KernelFile>, most: u32) -> bool {
    forall|i: int| 0 <= i < ks.len() ==> (#[trigger] ks[i]).smem <= most
}

/// Checks `shared_within`. `Err` holds the refusal message.
fn shared_of(ks: &[KernelFile], most: u32) -> (r: Result<(), String>)
    ensures
        r is Ok ==> shared_within(ks@, most),
{
    let mut i: usize = 0;
    while i < ks.len()
        invariant
            i <= ks@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] ks@[j]).smem <= most,
        decreases ks@.len() - i,
    {
        if ks[i].smem > most {
            let why = ks[i].manifest.clone().concat(": it asks for ").concat(
                ks[i].smem.to_string().as_str(),
            );
            return Err(
                why.concat(" bytes of shared memory, and a block of this GPU has ").concat(
                    most.to_string().as_str(),
                ),
            );
        }
        i += 1;
    }
    proof {
        reveal(shared_within);
    }
    Ok(())
}

/// **Kernel `k` can be launched as its manifest says it is built**, on a GPU that runs `together`
/// blocks as one cluster: in the cluster that the manifest names, which has no more blocks than
/// that, and with no address that the backend supplies. The load gives the device that cluster, for
/// every launch of the kernel, and no other attribute (assumption `simt-launch`). That each grid is
/// whole clusters is stated of the plan (`marks_kept`). A manifest's cluster line has numbers of 1
/// to 8. Here each must divide 256, so it is 1, 2, 4 or 8. That limit comes from what the plan's
/// check can show of a grid, not from a vendor's rule.
pub closed spec fn launched_as_built(k: KernelFile, together: u32) -> bool {
    &&& forall|a: int| 0 <= a < 3 ==> divides_256(#[trigger] k.cluster@[a] as u64)
    &&& k.cluster@[0] * k.cluster@[1] * k.cluster@[2] <= together
    &&& forall|p: int, s: int|
        #![trigger k.by_value@[p].fields.spans@[s]]
        0 <= p < k.by_value@.len() && 0 <= s < k.by_value@[p].fields.spans@.len() ==> !(
        k.by_value@[p].fields.spans@[s].run is Owned)
}

/// Every kernel of `ks` can be launched as it is built.
#[verifier::opaque]
pub open spec fn all_launched_as_built(ks: Seq<KernelFile>, together: u32) -> bool {
    forall|i: int| 0 <= i < ks.len() ==> launched_as_built(#[trigger] ks[i], together)
}

/// A kernel that can be launched as it is built is built for no larger cluster than the GPU runs
/// together.
pub proof fn lemma_built_within(ks: Seq<KernelFile>, together: u32, i: int)
    requires
        all_launched_as_built(ks, together),
        0 <= i < ks.len(),
    ensures
        ks[i].cluster@[0] * ks[i].cluster@[1] * ks[i].cluster@[2] <= together,
{
    reveal(all_launched_as_built);
}

/// Whether `n` divides 256.
fn divides(n: u32) -> (r: bool)
    ensures
        r == divides_256(n as u64),
{
    proof {
        reveal(divides_256);
    }
    n != 0 && 256 % n == 0
}

/// Why a kernel with the by-value parameters `l` is refused, if it is: a struct field takes an
/// address that the backend supplies.
fn odd_run(l: &[ByValue]) -> (r: Option<&'static str>)
    ensures
        r is None ==> forall|p: int, s: int|
            #![trigger l@[p].fields.spans@[s]]
            0 <= p < l@.len() && 0 <= s < l@[p].fields.spans@.len() ==> !(
            l@[p].fields.spans@[s].run is Owned),
{
    let mut p: usize = 0;
    while p < l.len()
        invariant
            p <= l@.len(),
            forall|q: int, s: int|
                #![trigger l@[q].fields.spans@[s]]
                0 <= q < p && 0 <= s < l@[q].fields.spans@.len() ==> !(
                l@[q].fields.spans@[s].run is Owned),
        decreases l@.len() - p,
    {
        let spans = &l[p].fields.spans;
        let mut s: usize = 0;
        while s < spans.len()
            invariant
                p < l@.len() && s <= spans@.len() && spans@ == l@[p as int].fields.spans@,
                forall|t: int| 0 <= t < s ==> !((#[trigger] spans@[t]).run is Owned),
            decreases spans@.len() - s,
        {
            if matches!(spans[s].run, Holds::Owned { .. }) {
                return Some(": its struct has an address that only a fused collective gives");
            }
            s += 1;
        }
        p += 1;
    }
    None
}

/// Checks that every kernel can be launched as it is built. `Err` holds the refusal message. A
/// kernel that could start early (`KernelFile::pdl`) is taken: it also runs correctly after the
/// work ahead of it has ended, and that is how it is launched. A kernel that takes an address from
/// the backend is refused: only the kernels of a fused collective do, and no launch of this backend
/// supplies such addresses.
fn as_built_of(ks: &[KernelFile], together: u32) -> (r: Result<(), String>)
    ensures
        r is Ok ==> all_launched_as_built(ks@, together),
{
    let mut i: usize = 0;
    while i < ks.len()
        invariant
            i <= ks@.len(),
            forall|j: int| 0 <= j < i ==> launched_as_built(#[trigger] ks@[j], together),
        decreases ks@.len() - i,
    {
        let k = &ks[i];
        if !divides(k.cluster[0]) || !divides(k.cluster[1]) || !divides(k.cluster[2]) {
            return Err(
                k.manifest.clone().concat(
                    ": it is built for a cluster of blocks with a number that does not divide 256",
                ),
            );
        }
        let fits = match k.cluster[0].checked_mul(k.cluster[1]) {
            Some(n) => match n.checked_mul(k.cluster[2]) {
                Some(n) => n <= together,
                None => false,
            },
            None => false,
        };
        if !fits {
            let why = k.manifest.clone().concat(
                ": it is built for a larger cluster of blocks than this GPU runs together, ",
            );
            return Err(why.concat(together.to_string().as_str()));
        }
        if let Some(why) = odd_run(k.by_value.as_slice()) {
            return Err(k.manifest.clone().concat(why));
        }
        i += 1;
    }
    proof {
        reveal(all_launched_as_built);
    }
    Ok(())
}

/// **What a target checks of plan `d` before it opens a GPU with the kernels `ks` and the picks
/// `ps`**: `d` keeps what their builds assume, no kernel asks for more shared memory than `most`,
/// which is what a block of the target's GPU has, and each can be launched as it is built on a GPU
/// that runs `together` blocks as one cluster (1: it has no clusters). `Err` holds the refusal
/// message, to which the target adds its own words. The check needs no device. A target cannot
/// leave it out: `SimtOpener::new` requires its result.
pub fn asked_of(
    ks: &[KernelFile],
    ps: &[PickFile],
    d: &DeploymentData,
    most: u32,
    together: u32,
) -> (r: Result<(), String>)
    ensures
        r is Ok ==> marks_kept(ks@, ps@, *d) && shared_within(ks@, most) && all_launched_as_built(
            ks@,
            together,
        ),
{
    shared_of(ks, most)?;
    as_built_of(ks, together)?;
    let codes = code_marks(ks, ps)?;
    if let Err(e) = check_marked_pointers(d, codes.as_slice(), &mut 0) {
        return Err(marks_refused(e, codes.as_slice()));
    }
    assert(marks_listed(codes@, ks@, ps@) && launches_meet_code(*d, codes@));
    Ok(())
}

/// **A plan that keeps what some files say also keeps what a copy of them says**: a target copies
/// its files for each GPU.
pub proof fn lemma_copies_kept(
    a: Seq<KernelFile>,
    pa: Seq<PickFile>,
    b: Seq<KernelFile>,
    pb: Seq<PickFile>,
    d: DeploymentData,
)
    requires
        same_kernels(a, b) && same_picks(pa, pb),
        marks_kept(b, pb, d),
    ensures
        marks_kept(a, pa, d),
{
    let codes = choose|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, b, pb) && launches_meet_code(d, codes);
    assert(marks_listed(codes, a, pa)) by {
        reveal(marks_listed);
        lemma_copies_have_one_code(a, b);
        lemma_same_lengths(a, pa, b, pb);
        assert forall|i: int| 0 <= i < a.len() implies entry_of(#[trigger] codes[i], a[i]) by {
            lemma_same_kernel(a, b, i);
            assert(kernel_code(a[i]) == kernel_code(b[i]));
            assert(entry_of(codes[i], b[i]));
        }
        assert forall|i: int| a.len() <= i < codes.len() implies pick_entry_of(
            #[trigger] codes[i],
            pa[i - a.len()],
        ) by {
            lemma_same_pick(pa, pb, i - a.len());
            assert(pick_entry_of(codes[i], pb[i - b.len()]));
        }
    }
}

/// `at` is a launch of `d` whose code is kernel `at.code` of `ks`, by its launch digest, and a slot
/// of it, of which the kernel's manifest or its struct table says `k`.
#[verifier::opaque]
pub open spec fn runs_asked(
    ks: Seq<KernelFile>,
    d: DeploymentData,
    at: ArgumentSite,
    k: ArgumentRequirement,
) -> bool {
    &&& at.is_launched(d) && 0 <= at.code < ks.len()
    &&& kernel_code(ks[at.code]) matches Some(g) && g@ == at.event(d).launches@[at.launch].digest@
    &&& 0 <= at.slot < ks[at.code].slots@.len() && ks[at.code].slots@[at.slot] == k
}

/// The list that the plan was checked against says `k` of that slot, and the plan keeps it.
proof fn lemma_asked(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    k: ArgumentRequirement,
) -> (codes: Seq<CodeRequirements>)
    requires
        marks_kept(ks, ps, d),
        runs_asked(ks, d, at, k),
    ensures
        launches_meet_code(d, codes) && at.has_requirement(d, codes, k),
        codes[at.code].first_unknown_param == ks[at.code].unread && codes[at.code].slots@
            == ks[at.code].slots@,
        boxes_say(codes[at.code].boxes@, layout_view(ks[at.code].by_value@)),
{
    reveal(runs_asked);
    let codes = choose|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, ks, ps) && launches_meet_code(d, codes);
    lemma_marks_listed(codes, ks, ps, at.code);
    assert(at.has_requirement(d, codes, k)) by {
        reveal(ArgumentSite::has_requirement);
    }
    codes
}

/// **A plan that the target took passes an argument of the slot's kind** at every slot of every
/// launch of a kernel of `ks`, found by its launch digest: a pointer or NULL where the kernel takes
/// an address, NULL where it reads none, a number of the width where it takes a number, and one
/// between the bounds where it has bounds, at every size of the plan (`slot_takes`).
pub proof fn lemma_asked_kind(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    k: ArgumentRequirement,
)
    requires
        marks_kept(ks, ps, d),
        runs_asked(ks, d, at, k),
    ensures
        slot_takes(d.plans@[at.plan as int].frame, k.kind, at.argument(d)),
{
    let codes = lemma_asked(ks, ps, d, at, k);
    lemma_slot_asked(d, codes, at, k);
}

/// **A plan that the target took keeps the box of every tensor map in its place** (`box_stays`), at
/// every slot of every launch of a kernel of `ks` that takes a map, found by its launch digest.
/// `boxes` are those of the kernel's maps, and the slot takes the next of them.
pub proof fn lemma_asked_box(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    k: ArgumentRequirement,
) -> (boxes: Seq<TensorBoxSpec>)
    requires
        marks_kept(ks, ps, d),
        runs_asked(ks, d, at, k) && k.kind is Box,
    ensures
        boxes_say(boxes, layout_view(ks[at.code].by_value@)),
        boxes_to(ks[at.code].slots@, at.slot) < boxes.len() && k.multiple_of % 16 == 0,
        box_stays(d, at, boxes[boxes_to(ks[at.code].slots@, at.slot) as int]),
{
    let codes = lemma_asked(ks, ps, d, at, k);
    theorem_box_stays(d, codes, at, k);
    codes[at.code].boxes@
}

/// **The same for a map that the kernel's manifest describes**: run `i` of by-value parameter `q`
/// holds one. The launch's argument at slot `r.0` is the pointer that the map is made from: as many
/// slots before it take a box as the kernel has maps before this one, so no other map has that
/// slot. The box that stays in its place, `r.1`, is that very map's.
pub proof fn lemma_map_stays(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    from: (NamedBytes, Seq<NamedBytes>),
    q: int,
    i: int,
) -> (r: (int, TensorBoxSpec))
    requires
        marks_kept(ks, ps, d),
        at.is_launched(d) && 0 <= at.code < ks.len(),
        kernel_code(ks[at.code]) matches Some(g) && g@ == at.event(d).launches@[at.launch].digest@,
        kernel_is(ks[at.code], from.0, from.1),
        0 <= q < ks[at.code].by_value@.len() && 0 <= i
            < ks[at.code].by_value@[q].fields.spans@.len(),
        ks[at.code].by_value@[q].fields.spans@[i].run is Map,
    ensures
        0 <= r.0 < ks[at.code].slots@.len() && ks[at.code].slots@[r.0].kind is Box,
        boxes_to(ks[at.code].slots@, r.0) == maps_before(layout_view(ks[at.code].by_value@), q)
            + maps_in(ks[at.code].by_value@[q].fields.spans@, i),
        box_stays(d, ArgumentSite { slot: r.0, ..at }, r.1),
        box_of_map(
            r.1,
            ks[at.code].by_value@[q],
            maps_in(ks[at.code].by_value@[q].fields.spans@, i) as int,
        ),
{
    let k = ks[at.code];
    let s = lemma_maps_in_order(k, from.0, from.1, q, i);
    let there = ArgumentSite { slot: s, ..at };
    assert(there.event(d) == at.event(d) && there.is_launched(d));
    assert(runs_asked(ks, d, there, k.slots@[s])) by {
        reveal(runs_asked);
    }
    let boxes = lemma_asked_box(ks, ps, d, there, k.slots@[s]);
    lemma_box_said(boxes, k.by_value@, q, maps_in(k.by_value@[q].fields.spans@, i) as int);
    (s, boxes[boxes_to(k.slots@, s) as int])
}

/// `at` is a launch of `d` whose code is kernel `at.code` of `ks`, by its launch digest, and a slot
/// of it that the kernel's manifest marks and that is given a pointer.
#[verifier::opaque]
pub open spec fn runs_marked(ks: Seq<KernelFile>, d: DeploymentData, at: ArgumentSite) -> bool {
    at.gives_pointer(d) && runs_asked(ks, d, at, ks[at.code].slots@[at.slot])
        && ks[at.code].slots@[at.slot].kind == ArgumentKind::Pointer { near: true }
}

/// **In a plan that keeps the marks, no buffer ends more than `MAX_32_BIT_OFFSET_BYTES` past a
/// marked pointer into it**: for every launch of a kernel of `ks`, found by its launch digest, and
/// every slot that its manifest marks. `lemma_views_near` says it of the bytes that the launch's
/// event touches.
pub proof fn lemma_marked_reach(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        marks_kept(ks, ps, d),
        runs_marked(ks, d, at),
    ensures
        pointer_in_range(
            d.plans@[at.plan as int].frame,
            at.event(d).launches@[at.launch].args@[at.slot],
        ),
{
    reveal(runs_marked);
    let k = ks[at.code].slots@[at.slot];
    let codes = lemma_asked(ks, ps, d, at, k);
    assert(at.is_marked(d, codes)) by {
        reveal(ArgumentSite::has_requirement);
        reveal(ArgumentSite::is_marked);
    }
    lemma_slot_near(d, codes, at);
}

/// `at` is a launch of `d` whose code is kernel `at.code` of `ks`, by its launch digest, and a slot
/// of it for which the kernel's manifest gives the number `n`.
#[verifier::opaque]
pub open spec fn runs_numbered(
    ks: Seq<KernelFile>,
    d: DeploymentData,
    at: ArgumentSite,
    n: u64,
) -> bool {
    runs_asked(ks, d, at, ks[at.code].slots@[at.slot]) && ks[at.code].slots@[at.slot].multiple_of
        == n
}

/// **A plan that the target took passes a multiple of `n` at every slot for which the manifest of
/// the launch's kernel gives `n`**, and `n` divides 256. `lemma_argument_multiple` says it of the
/// address that a pointer denotes, whose buffer starts at a multiple of 256 by the plan verifier
/// and the backend.
pub proof fn lemma_numbered_multiple(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    n: u64,
)
    requires
        marks_kept(ks, ps, d),
        runs_numbered(ks, d, at, n),
    ensures
        divides_256(n) && arg_multiple(
            d.devices@,
            d.plans@[at.plan as int].frame,
            at.argument(d),
            n,
        ),
        ks[at.code].unread is None,
{
    reveal(runs_numbered);
    let k = ks[at.code].slots@[at.slot];
    let codes = lemma_asked(ks, ps, d, at, k);
    lemma_slot_asked(d, codes, at, k);
}

/// `at` is a launch of `d` whose code is kernel `at.code` of `ks`, by its launch digest, and the
/// kernel's manifest says that a launch needs `n` of shared memory.
#[verifier::opaque]
pub open spec fn runs_needing(
    ks: Seq<KernelFile>,
    d: DeploymentData,
    at: ArgumentSite,
    n: SharedMemoryNeed,
) -> bool {
    &&& at.is_launched(d) && 0 <= at.code < ks.len()
    &&& kernel_code(ks[at.code]) matches Some(g) && g@ == at.event(d).launches@[at.launch].digest@
    &&& ks[at.code].need == Some(n)
}

/// **A plan that the target took launches no kernel that needs more shared memory than it is
/// registered with**, by the need that the kernel's manifest states.
pub proof fn lemma_need_met(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    n: SharedMemoryNeed,
)
    requires
        marks_kept(ks, ps, d),
        runs_needing(ks, d, at, n),
    ensures
        need_met(d.plans@[at.plan as int].frame, n, at.event(d).launches@[at.launch].args@),
{
    reveal(runs_needing);
    let codes = choose|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, ks, ps) && launches_meet_code(d, codes);
    lemma_marks_listed(codes, ks, ps, at.code);
    lemma_launch_need(d, codes, at, n);
}

/// `at` is a launch of `d` whose code is kernel `at.code` of `ks`, by its launch digest.
#[verifier::opaque]
pub open spec fn runs_kernel(ks: Seq<KernelFile>, d: DeploymentData, at: ArgumentSite) -> bool {
    &&& at.is_launched(d) && 0 <= at.code < ks.len()
    &&& kernel_code(ks[at.code]) matches Some(g) && g@ == at.event(d).launches@[at.launch].digest@
}

/// **A plan that the target took launches a kernel that is built for clusters of blocks only with
/// whole clusters**, those that the kernel's manifest names, whatever values the parameters of the
/// plan take.
pub proof fn lemma_grid_in_clusters(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        marks_kept(ks, ps, d),
        runs_kernel(ks, d, at),
    ensures
        in_clusters(
            d.plans@[at.plan as int].frame,
            ks[at.code].cluster@,
            at.event(d).launches@[at.launch].grid@,
        ),
{
    reveal(runs_kernel);
    let codes = choose|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, ks, ps) && launches_meet_code(d, codes);
    lemma_marks_listed(codes, ks, ps, at.code);
    lemma_launch_clusters(d, codes, at);
}

/// **A plan that the target took launches no kernel with a 0 in its grid**, whatever values the
/// parameters of the plan take.
pub proof fn lemma_grid_full(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        marks_kept(ks, ps, d),
        runs_kernel(ks, d, at),
    ensures
        grid_full(d.plans@[at.plan as int].frame, at.event(d).launches@[at.launch].grid@),
{
    reveal(runs_kernel);
    let codes = choose|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, ks, ps) && launches_meet_code(d, codes);
    lemma_marks_listed(codes, ks, ps, at.code);
    lemma_launch_full(d, codes, at);
}

/// Entry `i` of the kernels `ks` followed by the picks `ps` is what launch `x` runs, by its launch
/// digest and its block. A kernel's block is its manifest's, a pick's is 1, 1, 1.
#[verifier::opaque]
pub open spec fn runs_entry(ks: Seq<KernelFile>, ps: Seq<PickFile>, x: LaunchData, i: int) -> bool {
    ||| 0 <= i < ks.len() && (kernel_code(ks[i]) matches Some(g) && g@ == x.digest@) && block_is(
        ks[i].block@,
        x.block@,
    )
    ||| ks.len() <= i < ks.len() + ps.len() && (pick_code(ps[i - ks.len()]) matches Some(g) && g@
        == x.digest@) && block_is(seq![1u32, 1, 1], x.block@)
}

/// **A plan that the target took launches each code object in a block that it is registered with**:
/// a kernel in its manifest's, a pick in 1, 1, 1. Two kernels of one code may have two blocks, so
/// the lemma says which one the launch runs.
pub proof fn lemma_block_registered(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
) -> (i: int)
    requires
        marks_kept(ks, ps, d),
        at.is_launched(d) && !no_code_object(d.devices@, at.event(d).launches@[at.launch]),
    ensures
        runs_entry(ks, ps, at.event(d).launches@[at.launch], i),
{
    let codes = choose|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, ks, ps) && launches_meet_code(d, codes);
    let i = lemma_launch_block(d, codes, at);
    reveal(marks_listed);
    if i < ks.len() {
        assert(entry_of(codes[i], ks[i]));
    } else {
        assert(pick_entry_of(codes[i], ps[i - ks.len()]));
    }
    reveal(runs_entry);
    i
}

/// `at` is a launch of `d` whose code is pick `at.code` of `ps`, by its launch digest, and one of
/// its six words.
#[verifier::opaque]
pub open spec fn runs_pick(ps: Seq<PickFile>, d: DeploymentData, at: ArgumentSite) -> bool {
    &&& at.is_launched(d) && 0 <= at.code < ps.len() && 0 <= at.slot < 6
    &&& pick_code(ps[at.code]) matches Some(g) && g@ == at.event(d).launches@[at.launch].digest@
}

/// What the list that the plan was checked against says of a word of a pick's launch: its kind, and
/// the multiple that the pick's library requires.
proof fn lemma_pick_asked(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
) -> (k: ArgumentRequirement)
    requires
        marks_kept(ks, ps, d),
        runs_pick(ps, d, at),
    ensures
        k == pick_asks(ps[at.code].takes)[at.slot],
        slot_takes(d.plans@[at.plan as int].frame, k.kind, at.argument(d)),
        divides_256(k.multiple_of) && arg_multiple(
            d.devices@,
            d.plans@[at.plan as int].frame,
            at.argument(d),
            k.multiple_of,
        ),
{
    reveal(runs_pick);
    let codes = choose|codes: Seq<CodeRequirements>| #[trigger]
        marks_listed(codes, ks, ps) && launches_meet_code(d, codes);
    let to = ArgumentSite { code: ks.len() + at.code, ..at };
    assert(codes.len() == ks.len() + ps.len() && pick_entry_of(codes[to.code], ps[at.code])) by {
        reveal(marks_listed);
    }
    let takes = ps[at.code].takes;
    lemma_pick_asks(takes, at.slot);
    let k = pick_asks(takes)[at.slot];
    assert(to.has_requirement(d, codes, k)) by {
        reveal(ArgumentSite::has_requirement);
    }
    lemma_slot_asked(d, codes, to, k);
    k
}

/// **A plan that the target took launches a product with the six words that its library takes**:
/// the rows are a number of 4 bytes, the workspace's size is one of 8, and every other word is a
/// pointer or NULL.
pub proof fn lemma_pick_kind(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        marks_kept(ks, ps, d),
        runs_pick(ps, d, at),
    ensures
        at.slot == 3 ==> number_of(at.argument(d), 4),
        at.slot == 5 ==> number_of(at.argument(d), 8),
        at.slot != 3 && at.slot != 5 ==> at.argument(d) is Ptr || at.argument(d) is Null,
{
    reveal(runs_pick);
    lemma_pick_asks(ps[at.code].takes, at.slot);
    let _ = lemma_pick_asked(ks, ps, d, at);
    reveal(slot_takes);
}

/// **A plan that the target took passes a multiple of `n` at every word for which the library of
/// the launch's pick requires `n`** (`PickFile::takes`).
pub proof fn lemma_pick_multiple(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    n: u64,
)
    requires
        marks_kept(ks, ps, d),
        runs_pick(ps, d, at),
        ps[at.code].takes@[at.slot] == n,
    ensures
        divides_256(n) && arg_multiple(
            d.devices@,
            d.plans@[at.plan as int].frame,
            at.argument(d),
            n,
        ),
{
    reveal(runs_pick);
    lemma_pick_asks(ps[at.code].takes, at.slot);
    let _ = lemma_pick_asked(ks, ps, d, at);
}

/// Control: **a plan that passes 24 to a slot whose number is 16 does not keep the marks**,
/// whatever list is made of the files. So for the multiples, too, `marks_kept` is not a statement
/// that some list always makes true.
proof fn control_24_is_no_multiple_of_16(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        runs_numbered(ks, d, at, 16),
        d.plans@[at.plan as int].frame.params@.len() == 0,
        at.argument(d) matches ArgData::Scalar { value, .. } && value.linear.constant == 24
            && value.linear.terms@.len() == 0 && value.linear.stride_terms@.len() == 0,
    ensures
        !marks_kept(ks, ps, d),
{
    if marks_kept(ks, ps, d) {
        lemma_numbered_multiple(ks, ps, d, at, 16);
        let args = Args { ints: IMap::empty(), base: IMap::empty() };
        assert(params_in(args, d.plans@[at.plan as int].frame.params@)) by {
            reveal(params_in);
        }
        reveal(always_multiple);
        if let ArgData::Scalar { value, .. } = at.argument(d) {
            lemma_constant(args, value.linear.den());
            assert(false);
        }
    }
}

/// Buffer 0 is 10 GiB, whatever the arguments: one tile of a constant size.
spec fn ten_gib(f: FrameData) -> bool {
    &&& f.params@.len() == 0 && f.buffers@.len() > 0 && f.allocs@.len() > 0
    &&& f.buffers@[0].alloc == 0 && f.buffers@[0].first == 0 && f.buffers@[0].count == 1
    &&& f.allocs@[0].tiles@.len() == 1 && f.allocs@[0].tiles@[0].constant == 10_737_418_240
    &&& f.allocs@[0].tiles@[0].terms@.len() == 0 && f.allocs@[0].tiles@[0].stride_terms@.len() == 0
}

/// Control: **a plan that gives a marked pointer the start of a 10 GiB buffer does not keep the
/// marks**, whatever list is made of the files. So `marks_kept` is not a statement that some list
/// always makes true.
proof fn control_ten_gib_is_not_kept(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
)
    requires
        runs_marked(ks, d, at),
        ten_gib(d.plans@[at.plan as int].frame),
        at.event(d).launches@[at.launch].args@[at.slot] matches ArgData::Ptr { buffer, offset }
            && buffer.0 == 0 && offset.linear.constant == 0 && offset.linear.terms@.len() == 0
            && offset.linear.stride_terms@.len() == 0,
    ensures
        !marks_kept(ks, ps, d),
{
    if marks_kept(ks, ps, d) {
        lemma_marked_reach(ks, ps, d, at);
        let g = d.plans@[at.plan as int].frame;
        let args = Args { ints: IMap::empty(), base: IMap::empty() };
        assert(params_in(args, g.params@)) by {
            reveal(params_in);
        }
        lemma_ten_gib(g, args);
        reveal(past);
        if let ArgData::Ptr { buffer, offset } = at.event(d).launches@[at.launch].args@[at.slot] {
            lemma_constant(args, offset.linear.den());
            assert(false);
        }
    }
}

/// Control: **a plan that passes a number where a kernel takes a pointer does not keep the marks**,
/// whatever list is made of the files and whatever the number is.
proof fn control_a_number_is_no_pointer(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    k: ArgumentRequirement,
)
    requires
        runs_asked(ks, d, at, k),
        k.kind is Pointer,
        at.argument(d) is Scalar,
    ensures
        !marks_kept(ks, ps, d),
{
    if marks_kept(ks, ps, d) {
        lemma_asked_kind(ks, ps, d, at, k);
        reveal(slot_takes);
    }
}

/// Control: **a plan whose event reads nothing does not keep the marks of a kernel that reads
/// through a tensor map**, whatever list is made of the files. So what the target says of a map can
/// be traced back to that map in the kernel's manifest.
proof fn control_a_map_of_an_event_without_reads(
    ks: Seq<KernelFile>,
    ps: Seq<PickFile>,
    d: DeploymentData,
    at: ArgumentSite,
    from: (NamedBytes, Seq<NamedBytes>),
    args: Args,
)
    requires
        at.is_launched(d) && 0 <= at.code < ks.len() && args_ok(d.den(), at.plan, args),
        kernel_code(ks[at.code]) matches Some(g) && g@ == at.event(d).launches@[at.launch].digest@,
        kernel_is(ks[at.code], from.0, from.1),
        ks[at.code].by_value@.len() > 0 && ks[at.code].by_value@[0].fields.spans@.len() > 0
            && ks[at.code].by_value@[0].fields.spans@[0].run is Map,
        !ks[at.code].by_value@[0].maps@[maps_in(
            ks[at.code].by_value@[0].fields.spans@,
            0,
        ) as int].written,
        at.event(d).reads@.len() == 0,
    ensures
        !marks_kept(ks, ps, d),
{
    if marks_kept(ks, ps, d) {
        let r = lemma_map_stays(ks, ps, d, at, from, 0, 0);
        let there = ArgumentSite { slot: r.0, ..at };
        assert(box_stays_at(d, there, r.1, args)) by {
            assert(args_ok(d.den(), there.plan, args));
            reveal(box_stays);
        }
        reveal(box_stays_at);
        reveal(box_read);
        assert(there.event(d) == at.event(d));
    }
}

/// The value of a term without variables.
proof fn lemma_constant(args: Args, l: Linear)
    requires
        l.terms.len() == 0,
        l.stride_terms.len() == 0,
    ensures
        eval_linear(args, Seq::empty(), l) == Some(l.constant),
{
    reveal(sum_terms);
    reveal(sum_strides);
}

/// The size of the 10 GiB buffer.
proof fn lemma_ten_gib(f: FrameData, args: Args)
    requires
        ten_gib(f),
    ensures
        size_of(args, f.den(), BufferId(0)) == Some(10_737_418_240int),
{
    reveal(FrameData::den);
    reveal_with_fuel(tile_offset, 2);
    lemma_constant(args, f.allocs@[0].tiles@[0].den());
}

} // verus!

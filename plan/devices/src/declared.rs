//! **Which contracts a plan may run**: every unit that is no host work and no checked copy runs a
//! contract that the card's own declarations give (`Rule::KernelDeclared`).
//!
//! The kernels of a target are declared once, apart from every plan ([`KernelDeclarations`], named
//! by the root in its library): a function that gives, for a kernel, a row and sizes, the whole
//! contract that the kernel is trusted to keep, and nothing for a variant or a size that it is not
//! made for. A plan is proposed by code that nobody trusts. Beside it stands an [`OriginData`] for
//! each of its contracts: which variant, which arguments, which of the plan's numbers stand for the
//! declaration's, and where each of its buffers begins. The check asks the declaration itself and
//! compares the whole contract (`placed`). No digest, no table of arguments and no word of the plan
//! stands for it.
//!
//! **What is trusted**: that a kernel does what its declaration says at every row and argument for
//! which there is one (assumption `kernel-declarations`). A launch may read and write what its
//! contract says, so with a wrong declaration the claim is void.
//!
//! **What this check does not ask**: whether the buffer that stands for a role holds what the role
//! wants. That is asked of each unit by the checks of its binding and of its facts.
use crate::contract_bytes::placed::{check_contract_placed, JoinOrigin, OriginData, UnitPart};
#[cfg(verus_keep_ghost)]
use crate::contract_bytes::placed::placed;
#[cfg(verus_keep_ghost)]
use crate::copy::{copies_ok, copy_in, lemma_peer_copy_in};
use core::marker::PhantomData;
use coral_collections::same::same;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::plugin::kernels::{
    DeclaredKernel, DeclaredOp, KernelDeclarations, NamesKernels, PartAsked,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::bytes_apart::bufs_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, Linear};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::event_touches;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, unit_host_built};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, launches_off_host};
#[cfg(verus_keep_ghost)]
use goes_on_joined::{lemma_operands_true, operands_true};
use join_frames::*;
use joining_end::check_joined;
use kept::KeptAnswers;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

mod buffer_lists;
mod columns;
mod fits;
mod goes_on;
mod goes_on_asked;
mod goes_on_blocks;
mod goes_on_check;
mod goes_on_counts;
mod goes_on_data;
mod goes_on_forms;
mod goes_on_joined;
mod goes_on_laid;
mod goes_on_read;
mod goes_on_slots;
mod goes_on_step;
mod goes_on_store;
mod goes_on_terms;
mod goes_on_true;
mod goes_on_words;
mod join_frames;
mod join_refusals;
mod joined;
mod joining;
mod joining_end;
mod joining_next;
mod joining_words;
mod kept;
mod lengths;
mod pieces;
mod read;
mod rows_of_pages;
mod shown;
mod words;
pub use fits::*;
pub use join_refusals::*;
#[cfg(verus_keep_ghost)]
use joined::*;
pub use lengths::*;
pub use read::*;
pub use shown::*;

verus! {

// ---------------------------------------------------------------- What needs no declaration
/// Launch `l` needs no declaration: it names a peer (a copy) or runs on a host (host-built work).
pub closed spec fn launch_exempt(ds: Seq<DeviceData>, l: LaunchData) -> bool {
    l.peer is Some || (l.device < ds.len() && ds[l.device as int].kind is Host)
}

/// Contract `k` needs no declaration: it has a launch, and every launch of it is exempt.
pub closed spec fn exempt(ds: Seq<DeviceData>, k: ContractData) -> bool {
    &&& exists|e: int| 0 <= e < k.events@.len() && (#[trigger] k.events@[e]).launches@.len() > 0
    &&& forall|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() ==> launch_exempt(
            ds,
            #[trigger] k.events@[e].launches@[l],
        )
}

// ---------------------------------------------------------------- What is declared
/// Launch `l` runs on a listed device of backend `t`.
pub closed spec fn launch_on(ds: Seq<DeviceData>, l: LaunchData, t: Seq<char>) -> bool {
    l.device < ds.len() && (ds[l.device as int].kind matches DeviceKindData::Device { backend }
        && backend@ == t)
}

/// Every launch of contract `k` runs on a listed device of backend `t`.
pub closed spec fn launches_on_backend(ds: Seq<DeviceData>, k: ContractData, t: Seq<char>) -> bool {
    forall|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() ==> launch_on(
            ds,
            #[trigger] k.events@[e].launches@[l],
            t,
        )
}

/// Row `row` of the plan's operators is the declared operator `op`: its id, and each word that the
/// kernel hangs on.
spec fn is_op(op: DeclaredOp, spec: RegisteredSpec) -> bool {
    spec.id@ == op.id@ && spec.attributes@.len() == op.words@.len() && forall|i: int|
        0 <= i < op.words@.len() ==> (#[trigger] op.words@[i] matches Some(w)
            ==> spec.attributes@[i] == w)
}

/// The plan's operators with the numbers `at` are the declared operators `own`.
spec fn ops_named(at: Seq<u64>, own: Seq<DeclaredOp>, all: Seq<RegisteredSpec>) -> bool {
    at.len() == own.len() && forall|i: int|
        0 <= i < own.len() ==> (#[trigger] at[i]) < all.len() && is_op(own[i], all[at[i] as int])
}

/// The plan's format `all[to]` is the one that the declaration has under the number `from`.
spec fn is_codec(
    own: Seq<(u64, RegisteredSpec)>,
    from: u64,
    to: u64,
    all: Seq<RegisteredSpec>,
) -> bool {
    to < all.len() && exists|j: int|
        0 <= j < own.len() && (#[trigger] own[j]).0 == from && own[j].1.id@ == all[to as int].id@
            && own[j].1.attributes@ == all[to as int].attributes@
}

/// Each pair of `at` names a declared format and the same one of the plan.
spec fn codecs_named(
    at: Seq<(u64, u64)>,
    own: Seq<(u64, RegisteredSpec)>,
    all: Seq<RegisteredSpec>,
) -> bool {
    forall|i: int| 0 <= i < at.len() ==> is_codec(own, (#[trigger] at[i]).0, at[i].1, all)
}

/// `K` answers `x` for the kernel, the row and the sizes of `o`. Nothing is said of the answer:
/// what the trusted rows say of a kernel, they say of the contracts that `K` answers.
pub closed spec fn answers<K: KernelDeclarations>(o: OriginData, x: DeclaredKernel) -> bool {
    K::answered(o.name@, o.variant, o.args@, x)
}

/// Contract `k` has a launch, and each launch of it runs on a device of the target of `K`.
pub closed spec fn on_target<K: KernelDeclarations>(ds: Seq<DeviceData>, k: ContractData) -> bool {
    &&& exists|e: int| 0 <= e < k.events@.len() && (#[trigger] k.events@[e]).launches@.len() > 0
    &&& exists|t: Seq<char>| #[trigger] K::is_target(t) && launches_on_backend(ds, k, t)
}

/// **Contract `k`, run on `ds` with the operators and formats of `policy` and the buffers of `f`,
/// is the declared kernel `x`, put where `o` says**: the whole contract (`placed`), with the
/// operators and formats that are declared, each parameter within its legal range, each buffer at a
/// byte that it may begin at, whole inside the plan's, on the card of its rank and without a byte
/// of another, by lengths past which the declaration itself reads and writes nothing, on the
/// target, and the ranks of a collective as declared. Of the declaration itself: each cell that it
/// masks is read, and no input shows its items more rows than are read.
pub closed spec fn instance_in<K: KernelDeclarations>(
    at: (Seq<DeviceData>, PolicyData),
    f: FrameData,
    k: ContractData,
    o: OriginData,
    x: DeclaredKernel,
) -> bool {
    &&& answers::<K>(o, x)
    &&& placed(o, x.contract, k)
    &&& ops_named(o.ops@, x.ops@, at.1.ops@) && codecs_named(o.codecs@, x.codecs@, at.1.codecs@)
    &&& params_in(x, f, o)
    &&& places_aligned(x, f, o) && places_inside(x, f, o)
    &&& keeps_lengths(x, f, o) && roles_apart(x, f, o) && roles_on_their_devices(x, f, o)
    &&& on_target::<K>(at.0, k) && ranks_kept(k, o)
    &&& masked_read(x) && rows_shown(x)
}

/// [`instance_in`] in plan `p` of `d`.
pub closed spec fn instance_of<K: KernelDeclarations>(
    d: DeploymentData,
    p: int,
    k: ContractData,
    o: OriginData,
    x: DeclaredKernel,
) -> bool {
    instance_in::<K>((d.devices@, d.policy), d.plans@[p].frame, k, o, x)
}

/// Contract `k`, as plan `p` runs it, is an instance of a kernel that the target has.
pub closed spec fn is_kernel<L: NamesKernels>(d: DeploymentData, p: int, k: ContractData) -> bool {
    exists|o: OriginData, x: DeclaredKernel| #[trigger] instance_of::<L::Kernels>(d, p, k, o, x)
}

/// The kernel of which `k` is an instance, that places no rows.
proof fn lemma_known<K: KernelDeclarations>(
    at: (Seq<DeviceData>, PolicyData),
    f: FrameData,
    k: ContractData,
    o: OriginData,
) -> (x: DeclaredKernel)
    requires
        exists|x: DeclaredKernel| #[trigger]
            instance_in::<K>(at, f, k, o, x) && x.places@.len() == 0,
    ensures
        instance_in::<K>(at, f, k, o, x) && x.places@.len() == 0,
{
    choose|x: DeclaredKernel| #[trigger] instance_in::<K>(at, f, k, o, x) && x.places@.len() == 0
}

/// An instance of some declared kernel is one of a kernel of the target.
proof fn lemma_is_kernel<L: NamesKernels>(d: DeploymentData, p: int, k: ContractData, o: OriginData)
    requires
        exists|x: DeclaredKernel| #[trigger]
            instance_in::<L::Kernels>((d.devices@, d.policy), d.plans@[p].frame, k, o, x),
    ensures
        is_kernel::<L>(d, p, k),
{
    let x = choose|x: DeclaredKernel| #[trigger]
        instance_in::<L::Kernels>((d.devices@, d.policy), d.plans@[p].frame, k, o, x);
    assert(instance_of::<L::Kernels>(d, p, k, o, x));
}

/// A part of a merged unit: its contract, where that comes from, and the kernel that is declared.
pub struct JoinedPart {
    /// The contract, by the buffers that the part was written for.
    pub contract: ContractData,
    /// Where it comes from.
    pub origin: OriginData,
    /// The declared kernel.
    pub kernel: DeclaredKernel,
}

/// The sizes of the tiles that buffer `b` of `f` has.
spec fn tiles_of(f: FrameData, b: int) -> Seq<Linear> {
    let at = f.buffers@[b];
    f.allocs@[at.alloc as int].tiles@.subrange(at.first as int, at.first + at.count).map_values(
        |l: LinearData| l.den(),
    )
}

/// Buffer `b` is one of `f`, and its tiles are of its allocation.
spec fn has_buffer(f: FrameData, b: int) -> bool {
    &&& 0 <= b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len()
    &&& f.buffers@[b].first + f.buffers@[b].count
        <= f.allocs@[f.buffers@[b].alloc as int].tiles@.len()
}

/// **What is right of a part in `was` stays right in `now`**: each parameter of `now` runs within
/// its range in `was`, and each buffer that `now` has is one of `was` under the same number, on the
/// same device and as long.
spec fn frame_within(now: FrameData, was: FrameData) -> bool {
    &&& now.params@.len() == was.params@.len() && forall|i: int|
        0 <= i < now.params@.len() ==> was.params@[i].0 <= (#[trigger] now.params@[i]).0
            && now.params@[i].1 <= was.params@[i].1
    &&& forall|b: int|
        0 <= b < now.buffers@.len() ==> {
            &&& #[trigger] has_buffer(now, b) && has_buffer(was, b)
            &&& now.allocs@[now.buffers@[b].alloc as int].device
                == was.allocs@[was.buffers@[b].alloc as int].device
            &&& tiles_of(now, b) == tiles_of(was, b)
        }
}

/// Any two buffers that the events of `k` touch lie apart in `f`, whatever names they had in the
/// parts: a program may store before it reads, so no buffer may stand for another.
spec fn buffers_apart(f: FrameData, k: ContractData) -> bool {
    forall|j: int, a: BufferIx, b: BufferIx|
        #![trigger event_touches(k.den().events[j], BufferId(a.0 as nat)), event_touches(k.den().events[j], BufferId(b.0 as nat))]
        0 <= j < k.events@.len() && a != b && event_touches(k.den().events[j], BufferId(a.0 as nat))
            && event_touches(k.den().events[j], BufferId(b.0 as nat)) ==> bufs_apart(f, a, b)
}

/// `q` asks for the kernel of a part with origin `o` at its sizes, and its wires are the part's
/// places: buffer `names[w]` of the plan has the number `w`. A place that hangs on a parameter has
/// no wire.
spec fn asks_for(q: PartAsked, o: OriginData, names: Seq<u64>) -> bool {
    &&& q.name@ == o.name@ && q.row == o.variant && q.args@ == o.args@
    &&& q.params@ == o.params@.map_values(|x: ParamIx| x.0)
    &&& q.wires@.len() == o.places@.len() && forall|i: int|
        0 <= i < o.places@.len() ==> {
            let (wire, place) = (#[trigger] q.wires@[i], o.places@[i]);
            &&& wire.0 < names.len() && names[wire.0 as int] == place.buffer.0
            &&& wire.1 == place.at.constant && place.at.terms@.len() == 0
        }
}

/// **Contract `k`, as plan `p` of `d` runs it, is the join of `parts`.**
///
/// - Each part is an instance of a declared kernel, as any contract of a plan is asked to be
///   (`instance_in`), with the buffers of `was`. **`was` is the word of whoever made the plan**:
///   the buffers of the plan that the units were in before. Nobody has verified that plan, and
///   nothing is believed of it but what stands here of its parts.
/// - No part places the rows of a call by a port: `places_of` names none of a join, and what is
///   believed of a kernel that keeps the rows of a call apart hangs on that name.
/// - The plan of `d` keeps to the sizes of the parts (`frame_within`), and has under the same
///   number each buffer that stays. A buffer that it has not is inside the unit.
/// - `k` is the parts' joined contract, whole (`joined`), and the buffers that it touches lie
///   apart.
/// - Its code is the one that the target names for these parts, in this order and wired so
///   (`KernelDeclarations::program`). `names` numbers the buffers of all parts, no two alike, and
///   `inner` says which stay inside. Without the wires two units of the same kernels, of which one
///   adds another value than the other, would have one program.
spec fn join_of<K: KernelDeclarations>(
    d: DeploymentData,
    p: int,
    k: ContractData,
    was: FrameData,
    parts: Seq<JoinedPart>,
    asked: (Seq<PartAsked>, Seq<bool>, Seq<u64>),
) -> bool {
    let (qs, inner, names) = asked;
    let (now, buffers) = (d.plans@[p].frame, d.plans@[p].frame.buffers@.len());
    &&& parts.len() >= 2 && forall|i: int|
        0 <= i < parts.len() ==> {
            let part = #[trigger] parts[i];
            &&& instance_in::<K>(
                (d.devices@, d.policy),
                was,
                part.contract,
                part.origin,
                part.kernel,
            )
            &&& part.origin.values && part.origin.cards@.len() == 1 && part.kernel.places@.len()
                == 0
        }
    &&& frame_within(now, was) && buffers_apart(now, k)
    &&& names.no_duplicates() && inner.len() == names.len() && forall|w: int|
        0 <= w < names.len() ==> inner[w] == (#[trigger] names[w] >= buffers)
    &&& qs.len() == parts.len() && forall|i: int|
        0 <= i < qs.len() ==> asks_for(#[trigger] qs[i], parts[i].origin, names)
    &&& on_target::<K>(d.devices@, k) && k.events@.len() == 1 && k.events@[0].launches@.len() == 1
    &&& K::program_answered(qs, inner, k.events@[0].launches@[0].digest@)
    &&& joined(parts.map_values(|x: JoinedPart| x.contract.den()), buffers as nat) matches Some(j)
        && k.den() == with_code(
        j,
        k.den().events[0].launches[0].kernel,
        k.den().events[0].launches[0].digest,
    )
}

/// Contract `k`, as plan `p` runs it, is the join of declared kernels.
pub closed spec fn is_join<L: NamesKernels>(d: DeploymentData, p: int, k: ContractData) -> bool {
    exists|was: FrameData, parts: Seq<JoinedPart>, asked: (Seq<PartAsked>, Seq<bool>, Seq<u64>)|
     #[trigger]
        join_of::<L::Kernels>(d, p, k, was, parts, asked)
}

/// **Contract `k`, as plan `p` runs it, is declared**: it is an instance of a kernel that the
/// target has, or the join of several (`join_of`).
///
/// **The two are believed apart.** That a kernel keeps its declared contract is one sentence
/// (assumption `kernel-declarations`). That the program which the target names for a list of
/// kernels keeps their joined contract is another, and does not follow: a program could store a
/// value before it reads it, and each of its parts would still keep its own. The second goes when
/// the text of the program is shown to do what the joined contract says; then nobody asks for
/// parts.
pub closed spec fn is_declared<L: NamesKernels>(
    d: DeploymentData,
    p: int,
    k: ContractData,
) -> bool {
    is_kernel::<L>(d, p, k) || is_join::<L>(d, p, k)
}

/// **The ports of contract `at.1`, as plan `at.0` runs it, whose cells place other rows**: those
/// that EVERY declared kernel names of which it is an instance; none for a copy, and none for a
/// contract that nothing declares or that is a join of several. It is asked of the root's
/// declarations and not of what the plan's maker says, so one origin more or one declaration more
/// can only take a port away.
pub closed spec fn places_of<L: NamesKernels>(d: DeploymentData, at: (nat, ContractId)) -> ISet<
    int,
> {
    let k = d.contracts@[at.1.0 as int];
    ISet::new(
        |i: int|
            at.0 < d.plans@.len() && at.1.0 < d.contracts@.len() && is_kernel::<L>(
                d,
                at.0 as int,
                k,
            ) && forall|o: OriginData, x: DeclaredKernel| #[trigger]
                instance_of::<L::Kernels>(d, at.0 as int, k, o, x) ==> exists|j: int|
                    0 <= j < x.places@.len() && #[trigger] x.places@[j] == i,
    )
}

/// Unit `u` of plan `p` names a contract of the deployment, and that one needs no declaration or is
/// declared.
pub closed spec fn unit_declared<L: NamesKernels>(d: DeploymentData, p: int, u: int) -> bool {
    let c = d.plans@[p].units@[u].contract.0;
    c < d.contracts@.len() && (exempt(d.devices@, d.contracts@[c as int]) || is_declared::<L>(
        d,
        p,
        d.contracts@[c as int],
    ))
}

/// **Every unit of every plan runs a contract that needs no declaration or is declared.**
pub closed spec fn all_declared<L: NamesKernels>(d: DeploymentData) -> bool {
    forall|p: int, u: int|
        0 <= p < d.plans@.len() && 0 <= u < d.plans@[p].units@.len() ==> #[trigger] unit_declared::<
            L,
        >(d, p, u)
}

// ---------------------------------------------------------------- What it gives
/// Contract `k` as plan `p` runs it is one of which the trusted rows speak: both are the
/// deployment's, and the contract is declared or is a copy of the checked form as that plan runs
/// it.
spec fn contract_known<L: NamesKernels>(d: DeploymentData, p: int, k: int) -> bool {
    let (own, copy) = (is_declared::<L>(d, p, d.contracts@[k]), copy_in(d, p, d.contracts@[k]));
    0 <= p < d.plans@.len() && 0 <= k < d.contracts@.len() && (own || copy)
}

/// **The contracts of which the device rows speak, as each plan runs them**
/// (`PinnedStartup::declared` of a real startup): copies of the checked form, and instances of a
/// declared kernel. The set is defined, not chosen.
pub closed spec fn declared_by<L: NamesKernels>(d: DeploymentData) -> ISet<(nat, ContractId)> {
    ISet::new(|x: (nat, ContractId)| contract_known::<L>(d, x.0 as int, x.1.0 as int))
}

/// **A declared contract that unit `u` of plan `p` runs is one of which the device rows speak.**
pub proof fn lemma_declared_known<L: NamesKernels>(d: DeploymentData, p: int, u: int)
    requires
        0 <= p < d.plans@.len() && 0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
        is_declared::<L>(d, p, d.contracts@[d.plans@[p].units@[u].contract.0 as int]),
    ensures
        declared_by::<L>(d).contains((p as nat, d.den().plans[p].units[u].contract)),
{
    reveal(PlanData::den);
    assert(d.den().plans[p] == d.plans@[p].den());
    assert(d.den().plans[p].units[u] == d.plans@[p].units@[u].den());
}

/// **A contract that is not declared and is no copy is in no such set**, so no device row speaks of
/// a plan that runs it.
pub proof fn lemma_undeclared_unknown<L: NamesKernels>(dd: DeploymentData, p: int, u: int)
    requires
        0 <= p < dd.plans@.len(),
        0 <= u < dd.plans@[p].units@.len(),
        dd.plans@[p].units@[u].contract.0 < dd.contracts@.len() ==> ({
            let k = dd.contracts@[dd.plans@[p].units@[u].contract.0 as int];
            !is_declared::<L>(dd, p, k) && !copy_in(dd, p, k)
        }),
    ensures
        !declared_by::<L>(dd).contains((p as nat, dd.den().plans[p].units[u].contract)),
{
    reveal(PlanData::den);
    assert(dd.den().plans[p] == dd.plans@[p].den());
    assert(dd.den().plans[p].units[u] == dd.plans@[p].units@[u].den());
}

/// The words of the core on launch `l` of event `e` of contract `k` are those of the plan's data.
proof fn lemma_launch_of(dd: DeploymentData, p: int, u: int, e: int, l: int)
    requires
        0 <= p < dd.plans@.len() && 0 <= u < dd.plans@[p].units@.len(),
        dd.plans@[p].units@[u].contract.0 < dd.contracts@.len(),
    ensures
        ({
            let k = dd.contracts@[dd.plans@[p].units@[u].contract.0 as int];
            let c = contract_of(dd.den(), p as nat, u);
            &&& dd.den().plans.len() == dd.plans@.len() && dd.den().plans[p].units.len()
                == dd.plans@[p].units@.len()
            &&& dd.den().plans[p].units[u].contract == ContractId(
                dd.plans@[p].units@[u].contract.0 as nat,
            )
            &&& c.events.len() == k.events@.len()
            &&& 0 <= e < k.events@.len() ==> c.events[e].launches.len()
                == k.events@[e].launches@.len()
            &&& 0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() ==> {
                let x = k.events@[e].launches@[l];
                is_host(dd.den().devices, c.events[e].launches[l].device) == (x.device
                    < dd.devices@.len() && dd.devices@[x.device as int].kind is Host)
            }
        }),
{
    reveal(PlanData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
    let d = dd.den();
    assert(d.plans[p] == dd.plans@[p].den());
    assert(d.plans[p].units[u] == dd.plans@[p].units@[u].den());
    let k = dd.contracts@[dd.plans@[p].units@[u].contract.0 as int];
    assert(contract_of(d, p as nat, u) == k.den());
    if 0 <= e < k.events@.len() {
        assert(k.den().events[e] == k.events@[e].den());
        if 0 <= l < k.events@[e].launches@.len() {
            let x = k.events@[e].launches@[l];
            assert(k.den().events[e].launches[l] == x.den());
            assert(d.devices.len() == dd.devices@.len());
            if x.device < dd.devices@.len() {
                assert(d.devices[x.device as int] == dd.devices@[x.device as int].den());
            }
        }
    }
}

/// **A unit with one launch that no host runs has its contract in the set**, whatever its other
/// launches do: beside work of a host too. The unit is declared; or every launch of it is exempt,
/// so this one names a peer, and the unit runs a copy of the checked form.
pub proof fn lemma_off_host_declared<L: NamesKernels>(
    dd: DeploymentData,
    p: int,
    u: int,
    e: int,
    l: int,
)
    requires
        all_declared::<L>(dd),
        copies_ok(dd),
        0 <= p < dd.den().plans.len() && 0 <= u < dd.den().plans[p].units.len(),
        ({
            let c = contract_of(dd.den(), p as nat, u);
            0 <= e < c.events.len() && 0 <= l < c.events[e].launches.len() && !is_host(
                dd.den().devices,
                c.events[e].launches[l].device,
            )
        }),
    ensures
        declared_by::<L>(dd).contains((p as nat, dd.den().plans[p].units[u].contract)),
{
    assert(0 <= u < dd.plans@[p].units@.len()) by {
        reveal(PlanData::den);
        assert(dd.den().plans[p] == dd.plans@[p].den());
    }
    assert(unit_declared::<L>(dd, p, u));
    lemma_launch_of(dd, p, u, e, l);
    let k = dd.contracts@[dd.plans@[p].units@[u].contract.0 as int];
    if !is_declared::<L>(dd, p, k) {
        assert(exempt(dd.devices@, k));
        assert(launch_exempt(dd.devices@, k.events@[e].launches@[l]));
        lemma_peer_copy_in(dd, p, u, e, l);
    }
}

/// **Every unit that is not host-built, and every one with a launch that no host runs, runs a
/// contract of the set** (`contracts_declared` of the core). One with such a launch by
/// `lemma_off_host_declared`, whatever stands beside it. One that is not host-built has no launch
/// on a host: it is declared, or it is exempt and so has a launch. A verified deployment carries
/// `all_declared` (`VerifiedDeployment::declared_facts`) and `copies_ok` (`library_facts`).
pub proof fn lemma_contracts_declared<L: NamesKernels>(dd: DeploymentData)
    requires
        all_declared::<L>(dd),
        copies_ok(dd),
    ensures
        contracts_declared(dd.den(), declared_by::<L>(dd)),
{
    reveal(contracts_declared);
    let d = dd.den();
    assert forall|p: int, u: int|
        0 <= p < d.plans.len() && 0 <= u < d.plans[p].units.len() && (!unit_host_built(
            d,
            p as nat,
            u,
        ) || launches_off_host(d, p as nat, u)) implies declared_by::<L>(dd).contains(
        (p as nat, #[trigger] d.plans[p].units[u].contract),
    ) by {
        assert(0 <= u < dd.plans@[p].units@.len()) by {
            reveal(PlanData::den);
            assert(d.plans[p] == dd.plans@[p].den());
        }
        assert(unit_declared::<L>(dd, p, u));
        let k = dd.contracts@[dd.plans@[p].units@[u].contract.0 as int];
        if is_declared::<L>(dd, p, k) {
            lemma_launch_of(dd, p, u, 0, 0);
        } else if launches_off_host(d, p as nat, u) {
            reveal(launches_off_host);
            let c = contract_of(d, p as nat, u);
            let (e, l) = choose|e: int, l: int|
                0 <= e < c.events.len() && 0 <= l < c.events[e].launches.len() && !is_host(
                    d.devices,
                    (#[trigger] c.events[e].launches[l]).device,
                );
            lemma_off_host_declared::<L>(dd, p, u, e, l);
        } else {
            let e = choose|e: int|
                0 <= e < k.events@.len() && (#[trigger] k.events@[e]).launches@.len() > 0;
            lemma_launch_of(dd, p, u, e, 0);
            let c = contract_of(d, p as nat, u);
            assert(!is_host(d.devices, c.events[e].launches[0].device));
            lemma_off_host_declared::<L>(dd, p, u, e, 0);
        }
    }
}

// ---------------------------------------------------------------- Causes
/// A unit names a contract past the deployment's list (`site.plan`, `site.unit`, `site.contract`).
pub fn no_contract() -> &'static str {
    "a unit names a contract that the deployment does not have"
}

/// The contract has no launch, or one on a device that is not the target whose declarations are
/// asked (`site.plan`, `site.unit`, `site.contract`).
pub fn other_target() -> &'static str {
    "a contract launches on a device that is not the target whose kernels are declared"
}

/// Nothing says which declaration the contract comes from (`site.plan`, `site.unit`,
/// `site.contract`).
pub fn no_origin() -> &'static str {
    "nothing says from which declared kernel a contract comes"
}

/// The target has no such kernel or row, or not for these sizes (`site.plan`, `site.unit`,
/// `site.contract`).
pub fn not_made_for() -> &'static str {
    "the target declares no such kernel, row or size"
}

/// The contract is not the declared one, put where its origin says (`site.plan`, `site.unit`,
/// `site.contract`).
pub fn not_as_declared() -> &'static str {
    "a contract is not what the target declares for its kernel"
}

/// An operator or a number format of the contract is not the declared one (`site.plan`,
/// `site.unit`, `site.contract`).
pub fn other_meaning() -> &'static str {
    "a contract names another operator or number format than the target declares for its kernel"
}

/// The plan serves a parameter of the contract outside the range that the kernel is declared for
/// (`site.plan`, `site.unit`, `site.contract`).
pub fn past_its_range() -> &'static str {
    "a plan serves a contract at a size that its kernel is not declared for"
}

/// The declaration itself reads or writes past the bytes that it states of a buffer, so they do not
/// tell it from another (`site.plan`, `site.unit`, `site.contract`).
pub fn past_its_length() -> &'static str {
    "a kernel reads or writes past the length that its declaration states of a buffer"
}

/// Two buffers of the kernel lie on each other (`site.plan`, `site.unit`, `site.contract`).
pub fn buffers_meet() -> &'static str {
    "two buffers of one kernel call lie on each other"
}

/// A buffer of the kernel begins at a byte that it may not begin at (`site.plan`, `site.unit`,
/// `site.contract`).
pub fn not_aligned() -> &'static str {
    "a buffer of a kernel begins at a byte that its alignment does not divide"
}

/// A buffer of the kernel does not lie whole in the plan's buffer that stands for it (`site.plan`,
/// `site.unit`, `site.contract`).
pub fn past_its_buffer() -> &'static str {
    "a buffer of a kernel does not end inside the plan's buffer that it is given"
}

/// A buffer of the kernel lies on another card than the one that its launch runs on (`site.plan`,
/// `site.unit`, `site.contract`).
pub fn other_card() -> &'static str {
    "a buffer of a kernel lies on another card than its launch"
}

/// A collective runs with other ranks than are declared (`site.plan`, `site.unit`,
/// `site.contract`).
pub fn other_ranks() -> &'static str {
    "a collective runs with other ranks than its kernel is declared for"
}

/// The declaration masks a cell of which it does not show that an event reads it, so a launch loads
/// what no event says (`site.plan`, `site.unit`, `site.contract`).
pub fn masks_unread() -> &'static str {
    "a kernel's declaration masks cells that no event of it reads, or does not show that one does"
}

/// The declaration shows its items more rows of an input than an event reads (`site.plan`,
/// `site.unit`, `site.contract`).
pub fn shows_unread() -> &'static str {
    "a kernel's declaration shows its items rows of an input that no event of it reads"
}

// ---------------------------------------------------------------- The check
/// `launch_exempt`, computed.
pub fn check_launch_exempt(ds: &[DeviceData], l: &LaunchData) -> (r: bool)
    ensures
        r == launch_exempt(ds@, *l),
{
    l.peer.is_some() || (l.device < ds.len() as u64
        && matches!(ds[l.device as usize].kind, DeviceKindData::Host))
}

fn check_launch_on_backend(ds: &[DeviceData], l: &LaunchData, t: &str) -> (r: bool)
    ensures
        r == launch_on(ds@, *l, t@),
{
    if l.device < ds.len() as u64 {
        match &ds[l.device as usize].kind {
            DeviceKindData::Device { backend } => same_text(backend.as_str(), t),
            DeviceKindData::Host => false,
        }
    } else {
        false
    }
}

/// Whether contract `k` needs no declaration.
fn check_contract_exempt(ds: &[DeviceData], k: &ContractData) -> (r: bool)
    ensures
        r == exempt(ds@, *k),
{
    let mut any = false;
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            any == exists|x: int| 0 <= x < e && (#[trigger] k.events@[x]).launches@.len() > 0,
            forall|x: int, y: int|
                0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> launch_exempt(
                    ds@,
                    #[trigger] k.events@[x].launches@[y],
                ),
        decreases k.events@.len() - e,
    {
        let ls = &k.events[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < k.events@.len(),
                *ls == k.events@[e as int].launches,
                l <= ls@.len(),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> launch_exempt(
                        ds@,
                        #[trigger] k.events@[x].launches@[y],
                    ),
                forall|y: int| 0 <= y < l ==> launch_exempt(ds@, #[trigger] ls@[y]),
            decreases ls@.len() - l,
        {
            if !check_launch_exempt(ds, &ls[l]) {
                proof {
                    assert(!launch_exempt(ds@, k.events@[e as int].launches@[l as int]));
                }
                return false;
            }
            l += 1;
        }
        proof {
            if ls@.len() > 0 {
                assert(k.events@[e as int].launches@.len() > 0);
            }
            if any || ls@.len() > 0 {
                assert(exists|x: int|
                    0 <= x < e + 1 && (#[trigger] k.events@[x]).launches@.len() > 0);
            } else {
                assert forall|x: int| 0 <= x < e + 1 implies !((
                #[trigger] k.events@[x]).launches@.len() > 0) by {
                    if x == e {
                        assert(k.events@[x].launches == *ls);
                    }
                }
            }
        }
        any = any || !ls.is_empty();
        e += 1;
    }
    any
}

/// Every launch of contract `k` runs on a listed device of backend `t`.
fn check_launches_on_backend(ds: &[DeviceData], k: &ContractData, t: &str) -> (r: bool)
    ensures
        r == launches_on_backend(ds@, *k, t@),
{
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|x: int, y: int|
                0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> launch_on(
                    ds@,
                    #[trigger] k.events@[x].launches@[y],
                    t@,
                ),
        decreases k.events@.len() - e,
    {
        let ls = &k.events[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < k.events@.len(),
                *ls == k.events@[e as int].launches,
                l <= ls@.len(),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> launch_on(
                        ds@,
                        #[trigger] k.events@[x].launches@[y],
                        t@,
                    ),
                forall|y: int| 0 <= y < l ==> launch_on(ds@, #[trigger] ls@[y], t@),
            decreases ls@.len() - l,
        {
            if !check_launch_on_backend(ds, &ls[l], t) {
                proof {
                    assert(!launch_on(ds@, k.events@[e as int].launches@[l as int], t@));
                }
                return false;
            }
            l += 1;
        }
        e += 1;
    }
    true
}

fn check_is_declared_op(op: &DeclaredOp, spec: &RegisteredSpec) -> (r: bool)
    ensures
        r ==> is_op(*op, *spec),
{
    if !same_text(spec.id.as_str(), op.id.as_str()) || spec.attributes.len() != op.words.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < op.words.len()
        invariant
            i <= op.words@.len() == spec.attributes@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] op.words@[j] matches Some(w) ==> spec.attributes@[j]
                    == w),
        decreases op.words@.len() - i,
    {
        if let Some(w) = op.words[i] {
            if spec.attributes[i] != w {
                return false;
            }
        }
        i += 1;
    }
    true
}

fn check_ops_named(at: &[u64], own: &[DeclaredOp], all: &[RegisteredSpec]) -> (r: bool)
    ensures
        r ==> ops_named(at@, own@, all@),
{
    if at.len() != own.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < own.len()
        invariant
            i <= own@.len() == at@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] at@[j]) < all@.len() && is_op(
                    own@[j],
                    all@[at@[j] as int],
                ),
        decreases own@.len() - i,
    {
        let n = at[i];
        if n >= all.len() as u64 || !check_is_declared_op(&own[i], &all[n as usize]) {
            return false;
        }
        i += 1;
    }
    true
}

fn check_is_declared_codec(
    own: &[(u64, RegisteredSpec)],
    from: u64,
    to: u64,
    all: &[RegisteredSpec],
) -> (r: bool)
    ensures
        r ==> is_codec(own@, from, to, all@),
{
    if to >= all.len() as u64 {
        return false;
    }
    let spec = &all[to as usize];
    let mut j: usize = 0;
    while j < own.len()
        invariant
            j <= own@.len(),
            to < all@.len() && *spec == all@[to as int],
        decreases own@.len() - j,
    {
        let of = &own[j];
        if of.0 == from && same_text(of.1.id.as_str(), spec.id.as_str()) && same(
            of.1.attributes.as_slice(),
            spec.attributes.as_slice(),
        ) {
            assert(own@[j as int].0 == from);
            return true;
        }
        j += 1;
    }
    false
}

fn check_codecs_named(
    at: &[(u64, u64)],
    own: &[(u64, RegisteredSpec)],
    all: &[RegisteredSpec],
) -> (r: bool)
    ensures
        r ==> codecs_named(at@, own@, all@),
{
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len(),
            forall|j: int| 0 <= j < i ==> is_codec(own@, (#[trigger] at@[j]).0, at@[j].1, all@),
        decreases at@.len() - i,
    {
        let (from, to) = at[i];
        if !check_is_declared_codec(own, from, to, all) {
            return false;
        }
        i += 1;
    }
    true
}

/// What `K` declares for `o`, with the knowledge that it is `K`'s answer.
fn asked<K: KernelDeclarations>(o: &OriginData) -> (r: Option<DeclaredKernel>)
    ensures
        r matches Some(x) ==> answers::<K>(*o, x),
{
    let (name, args) = (o.name.as_str(), o.args.as_slice());
    let x = K::declared(name, o.variant, args);
    assert(x matches Some(y) ==> K::answered(o.name@, o.variant, o.args@, y));
    x
}

/// Whether contract `k` has a launch.
fn check_has_launch(k: &ContractData) -> (r: bool)
    ensures
        r ==> exists|e: int|
            0 <= e < k.events@.len() && (#[trigger] k.events@[e]).launches@.len() > 0,
{
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
        decreases k.events@.len() - e,
    {
        if !k.events[e].launches.is_empty() {
            assert(k.events@[e as int].launches@.len() > 0);
            return true;
        }
        e += 1;
    }
    false
}

/// Whether every launch of `k` runs on a device of the target of `K`, and there is one.
#[allow(clippy::ptr_arg, reason = "the plan data holds a Vec, and its view is what the statements read")]
fn check_on_target<K: KernelDeclarations>(ds: &Vec<DeviceData>, k: &ContractData) -> (r: bool)
    ensures
        r ==> on_target::<K>(ds@, *k),
{
    let t = K::target();
    check_has_launch(k) && check_launches_on_backend(ds, k, t)
}

/// Contract `k`, on the devices of `d` with the buffers of `f`, against what is declared for `o`;
/// and whether that kernel places the rows of a call by a port. `kept` are the answers of the
/// target that are known already.
fn check_instance<'a, K: KernelDeclarations>(
    d: &DeploymentData,
    f: &FrameData,
    k: &ContractData,
    o: &'a OriginData,
    kept: &mut KeptAnswers<'a, K>,
) -> (r: Result<bool, &'static str>)
    ensures
        r matches Ok(places) ==> exists|x: DeclaredKernel| #[trigger]
            instance_in::<K>((d.devices@, d.policy), *f, *k, *o, x) && (places || x.places@.len()
                == 0),
{
    if !check_on_target::<K>(&d.devices, k) {
        return Err(other_target());
    }
    let said = match kept.answer(o) {
        Some(x) => x,
        None => return Err(not_made_for()),
    };
    let x = &said.kernel;
    if !check_contract_placed(o, &said.tokens, k, Ghost(x.contract)) {
        return Err(not_as_declared());
    }
    if !check_ops_named(o.ops.as_slice(), x.ops.as_slice(), d.policy.ops.as_slice())
        || !check_codecs_named(
        o.codecs.as_slice(),
        x.codecs.as_slice(),
        d.policy.codecs.as_slice(),
    ) {
        return Err(other_meaning());
    }
    if !check_params_in_range(x, f, o) {
        return Err(past_its_range());
    }
    if !check_places_aligned(x, f, o) {
        return Err(not_aligned());
    }
    if !check_places_inside(x, f, o) {
        return Err(past_its_buffer());
    }
    if !check_lengths_kept(x, f, o) {
        return Err(past_its_length());
    }
    if !check_roles_apart(x, f, o) {
        return Err(buffers_meet());
    }
    if !check_roles_on_rank_device(x, f, o) {
        return Err(other_card());
    }
    if !check_ranks_kept(k, o) {
        return Err(other_ranks());
    }
    if !check_masked_read(x) {
        return Err(masks_unread());
    }
    if !check_rows_shown(x) {
        return Err(shows_unread());
    }
    assert(instance_in::<K>((d.devices@, d.policy), *f, *k, *o, *x));
    Ok(!x.places.is_empty())
}

/// The refusal's words: a merged unit without two parts, or with a part that says of no value or
/// that runs for several ranks.
pub fn no_parts() -> &'static str {
    "a merged unit has no two parts that each say what they compute, on one rank"
}

/// The refusal's words: the plan has other buffers or wider sizes than the parts were written for.
pub fn other_frame() -> &'static str {
    "a merged unit's plan has a buffer or a range that its parts were not written for"
}

/// The refusal's words: two buffers of a merged unit share bytes.
pub fn joined_buffers_meet() -> &'static str {
    "two buffers of a merged unit are not shown to lie apart"
}

/// The refusal's words: the target has no such program, or the unit runs another one.
pub fn no_program() -> &'static str {
    "a merged unit runs no program that the target has for its parts"
}

/// What the parts of a merged unit are once each is an instance of its declared kernel, and what
/// the target is asked of them.
struct PartsKnown {
    asked: Vec<PartAsked>,
    all: Wiring,
    kernels: Ghost<Seq<DeclaredKernel>>,
}

/// Each of `parts` is declared, on the devices of `d` with the buffers of `was`.
#[allow(clippy::ptr_arg, reason = "the plan data holds a Vec, and its view is what the statements read")]
fn check_parts<'a, K: KernelDeclarations>(
    d: &DeploymentData,
    was: &FrameData,
    parts: &'a Vec<UnitPart>,
    kept: &mut KeptAnswers<'a, K>,
) -> (r: Result<PartsKnown, &'static str>)
    ensures
        r matches Ok(x) ==> {
            &&& x.all.right() && x.asked@.len() == parts@.len() && x.kernels@.len() == parts@.len()
            &&& forall|i: int|
                0 <= i < parts@.len() ==> {
                    &&& instance_in::<K>(
                        (d.devices@, d.policy),
                        *was,
                        (#[trigger] parts@[i]).contract,
                        parts@[i].origin,
                        x.kernels@[i],
                    )
                    &&& parts@[i].origin.values && parts@[i].origin.cards@.len() == 1
                        && x.kernels@[i].places@.len() == 0
                }
            &&& forall|i: int|
                0 <= i < parts@.len() ==> asks_for(
                    #[trigger] x.asked@[i],
                    parts@[i].origin,
                    x.all.names@,
                )
        },
{
    let mut asked: Vec<PartAsked> = Vec::new();
    let mut all = Wiring { names: Vec::new() };
    let ghost mut kernels: Seq<DeclaredKernel> = Seq::empty();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len() && all.right() && asked@.len() == i && kernels.len() == i,
            forall|j: int|
                0 <= j < i ==> {
                    &&& instance_in::<K>(
                        (d.devices@, d.policy),
                        *was,
                        (#[trigger] parts@[j]).contract,
                        parts@[j].origin,
                        kernels[j],
                    )
                    &&& parts@[j].origin.values && parts@[j].origin.cards@.len() == 1
                        && kernels[j].places@.len() == 0
                },
            forall|j: int|
                0 <= j < i ==> asks_for(#[trigger] asked@[j], parts@[j].origin, all.names@),
        decreases parts@.len() - i,
    {
        let part = &parts[i];
        if !part.origin.values || part.origin.cards.len() != 1 {
            return Err(no_parts());
        }
        if check_instance::<K>(d, was, &part.contract, &part.origin, kept)? {
            return Err(places_rows());
        }
        let ghost was_names = all.names@;
        let q = match ask_of(&part.origin, &mut all) {
            Some(q) => q,
            None => return Err(no_program()),
        };
        proof {
            let x = lemma_known::<K>((d.devices@, d.policy), *was, part.contract, part.origin);
            kernels = kernels.push(x);
            assert forall|j: int| 0 <= j < i implies asks_for(
                #[trigger] asked@[j],
                parts@[j].origin,
                all.names@,
            ) by {
                assert(asks_for(asked@[j], parts@[j].origin, was_names));
            }
        }
        asked.push(q);
        i += 1;
    }
    Ok(PartsKnown { asked, all, kernels: Ghost(kernels) })
}

/// `k` is the contracts `parts` as one launch of a plan with `buffers` buffers, whatever its code;
/// or at which part it fails, and why: what `check_join` asks of the contract alone. For whoever
/// makes a merged unit.
pub fn is_joined(parts: &Vec<&ContractData>, buffers: u64, k: &ContractData) -> Result<
    (),
    (usize, &'static str),
> {
    check_joined(parts, buffers, k)
}

/// Contract `k` of `d`, as plan `p` runs it, against the join of the parts of `o`.
fn check_join<'a, K: KernelDeclarations>(
    d: &DeploymentData,
    p: usize,
    k: &ContractData,
    o: &'a JoinOrigin,
    kept: &mut KeptAnswers<'a, K>,
) -> (r: Result<(), &'static str>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> exists|parts: Seq<JoinedPart>, asked: (Seq<PartAsked>, Seq<bool>, Seq<u64>)|
         #[trigger]
            join_of::<K>(*d, p as int, *k, o.was, parts, asked) && operands_true(
                parts.map_values(|x: JoinedPart| x.contract.den()),
                k.den(),
            ),
{
    let now = &d.plans[p].frame;
    let buffers = now.buffers.len() as u64;
    if o.parts.len() < 2 {
        return Err(no_parts());
    }
    if !check_on_target::<K>(&d.devices, k) {
        return Err(other_target());
    }
    if !check_frame_within(now, &o.was) {
        return Err(other_frame());
    }
    let known = check_parts::<K>(d, &o.was, &o.parts, kept)?;
    let mut ks: Vec<&ContractData> = Vec::new();
    let mut i: usize = 0;
    while i < o.parts.len()
        invariant
            i <= o.parts@.len() && ks@.len() == i,
            forall|j: int| 0 <= j < i ==> *(#[trigger] ks@[j]) == o.parts@[j].contract,
        decreases o.parts@.len() - i,
    {
        ks.push(&o.parts[i].contract);
        i += 1;
    }
    if let Err((_, why)) = check_joined(&ks, buffers, k) {
        return Err(why);
    }
    if !check_buffers_apart(now, k) {
        return Err(joined_buffers_meet());
    }
    let inner = inside_of(&known.all, buffers);
    let digest = match K::program(known.asked.as_slice(), inner.as_slice()) {
        Some(x) => x,
        None => return Err(no_program()),
    };
    if !same(digest.as_slice(), k.events[0].launches[0].digest.as_slice()) {
        return Err(no_program());
    }
    proof {
        let parts = Seq::new(
            o.parts@.len(),
            |i: int|
                JoinedPart {
                    contract: o.parts@[i].contract,
                    origin: o.parts@[i].origin,
                    kernel: known.kernels@[i],
                },
        );
        assert(ks@.map_values(|k: &ContractData| k.den()) =~= parts.map_values(
            |x: JoinedPart| x.contract.den(),
        ));
        assert(join_of::<K>(
            *d,
            p as int,
            *k,
            o.was,
            parts,
            (known.asked@, inner@, known.all.names@),
        ));
        // A port that goes on is in `k` what lies in memory.
        lemma_operands_true(
            parts.map_values(|x: JoinedPart| x.contract.den()),
            buffers as nat,
            k.den(),
        );
    }
    Ok(())
}

/// The verdict on one contract ([`DeclarationCheck::contract_verdict`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclaredVerdict {
    /// It needs no declaration: every launch is a copy or runs on a host.
    NeedsNone,
    /// It is what the card declares.
    Declared,
    /// It needs a declaration, and the check found none that gives it: the cause.
    Lacks(&'static str),
    /// The deployment has no such contract.
    NotThere,
}

/// Contract `c` of `d` as plan `p` runs it; `origins` says of each contract where it comes from.
fn check_contract_declared<'a, L: NamesKernels>(
    d: &DeploymentData,
    origins: &'a [Option<OriginData>],
    p: PlanIx,
    c: ContractIx,
    kept: &mut KeptAnswers<'a, L::Kernels>,
) -> (r: DeclaredVerdict)
    ensures
        r is NotThere <==> !(p.0 < d.plans@.len() && c.0 < d.contracts@.len()),
        r is NeedsNone <==> p.0 < d.plans@.len() && c.0 < d.contracts@.len() && exempt(
            d.devices@,
            d.contracts@[c.0 as int],
        ),
        r is Declared ==> is_declared::<L>(*d, p.0 as int, d.contracts@[c.0 as int]),
{
    if p.0 >= d.plans.len() as u64 || c.0 >= d.contracts.len() as u64 {
        return DeclaredVerdict::NotThere;
    }
    // The lengths bound both numbers by usize, so the casts keep them.

    let (plans, contracts) = (d.plans.len(), d.contracts.len());
    assert(p.0 < plans && c.0 < contracts);
    let at = c.0 as usize;
    let k = &d.contracts[at];
    if check_contract_exempt(&d.devices, k) {
        return DeclaredVerdict::NeedsNone;
    }
    if at >= origins.len() {
        return DeclaredVerdict::Lacks(no_origin());
    }
    match &origins[at] {
        None => DeclaredVerdict::Lacks(no_origin()),
        Some(o) => match &o.join {
            None => match check_instance::<L::Kernels>(
                d,
                &d.plans[p.0 as usize].frame,
                k,
                o,
                kept,
            ) {
                Ok(_) => {
                    proof {
                        lemma_is_kernel::<L>(*d, p.0 as int, *k, *o);
                    }
                    DeclaredVerdict::Declared
                },
                Err(cause) => DeclaredVerdict::Lacks(cause),
            },
            Some(join) => match check_join::<L::Kernels>(d, p.0 as usize, k, join, kept) {
                Ok(()) => {
                    assert(is_join::<L>(*d, p.0 as int, *k));
                    DeclaredVerdict::Declared
                },
                Err(cause) => DeclaredVerdict::Lacks(cause),
            },
        },
    }
}

/// **A deployment with what is said of where its contracts come from**, read with the kernels that
/// the library `L` names. The deployment is what is checked; the origins are hints.
pub struct DeclarationCheck<'a, L: NamesKernels> {
    deployment: &'a DeploymentData,
    origins: &'a [Option<OriginData>],
    library: PhantomData<L>,
}

impl<'a, L: NamesKernels> DeclarationCheck<'a, L> {
    /// The deployment.
    pub closed spec fn raw(&self) -> DeploymentData {
        *self.deployment
    }

    /// `d` with the origins of its contracts, by their numbers.
    pub fn of(d: &'a DeploymentData, origins: &'a [Option<OriginData>]) -> (r: Self)
        ensures
            r.raw() == *d,
    {
        DeclarationCheck { deployment: d, origins, library: PhantomData }
    }

    /// The deployment to check.
    pub fn data(&self) -> (r: &'a DeploymentData)
        ensures
            *r == self.raw(),
    {
        self.deployment
    }

    /// **The verdict on contract `c` as plan `p` runs it.**
    pub fn contract_verdict(&self, p: PlanIx, c: ContractIx) -> (r: DeclaredVerdict)
        ensures
            r is NotThere <==> !(p.0 < self.raw().plans@.len() && c.0
                < self.raw().contracts@.len()),
            r is NeedsNone <==> p.0 < self.raw().plans@.len() && c.0 < self.raw().contracts@.len()
                && exempt(self.raw().devices@, self.raw().contracts@[c.0 as int]),
            r is Declared ==> is_declared::<L>(
                self.raw(),
                p.0 as int,
                self.raw().contracts@[c.0 as int],
            ),
    {
        self.verdict_beside(p, c, &mut KeptAnswers::none())
    }

    /// The same, asked by a plan that keeps the answers.
    fn verdict_beside(
        &self,
        p: PlanIx,
        c: ContractIx,
        kept: &mut KeptAnswers<'a, L::Kernels>,
    ) -> (r: DeclaredVerdict)
        ensures
            r is NotThere <==> !(p.0 < self.raw().plans@.len() && c.0
                < self.raw().contracts@.len()),
            r is NeedsNone <==> p.0 < self.raw().plans@.len() && c.0 < self.raw().contracts@.len()
                && exempt(self.raw().devices@, self.raw().contracts@[c.0 as int]),
            r is Declared ==> is_declared::<L>(
                self.raw(),
                p.0 as int,
                self.raw().contracts@[c.0 as int],
            ),
    {
        check_contract_declared::<L>(self.deployment, self.origins, p, c, kept)
    }

    /// The verdict on plan `p`: every unit of it runs a contract that needs no declaration or is
    /// declared; else its first unit that does not, with its cause. Each contract is asked once,
    /// and the card once for each question. `steps` counts the units.
    fn plan_verdict(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
        requires
            p < self.raw().plans@.len(),
        ensures
            r is Ok ==> plan_declared::<L>(self.raw(), p as int),
    {
        let d = self.deployment;
        let units = &d.plans[p].units;
        // done[c]: contract c needs no declaration or is declared as plan p runs it.
        let mut done: Vec<bool> = Vec::new();
        let mut z: usize = 0;
        while z < d.contracts.len()
            invariant
                z <= d.contracts@.len(),
                done@.len() == z,
                forall|x: int| 0 <= x < z ==> !done@[x],
            decreases d.contracts@.len() - z,
        {
            done.push(false);
            z += 1;
        }
        let mut kept = KeptAnswers::none();
        let mut u: usize = 0;
        while u < units.len()
            invariant
                *d == self.raw(),
                p < d.plans@.len(),
                *units == d.plans@[p as int].units,
                u <= units@.len(),
                done@.len() == d.contracts@.len(),
                forall|x: int|
                    0 <= x < done@.len() && #[trigger] done@[x] ==> exempt(
                        d.devices@,
                        d.contracts@[x],
                    ) || is_declared::<L>(*d, p as int, d.contracts@[x]),
                forall|y: int| 0 <= y < u ==> #[trigger] unit_declared::<L>(*d, p as int, y),
            decreases units@.len() - u,
        {
            *steps = steps.saturating_add(1);
            let c = units[u].contract.0;
            if c >= d.contracts.len() as u64 || !done[c as usize] {
                let missed = match self.verdict_beside(PlanIx(p as u64), ContractIx(c), &mut kept) {
                    DeclaredVerdict::NeedsNone | DeclaredVerdict::Declared => None,
                    DeclaredVerdict::Lacks(cause) => Some(cause),
                    DeclaredVerdict::NotThere => Some(no_contract()),
                };
                if let Some(cause) = missed {
                    let site = Site {
                        plan: Some(p as u64),
                        unit: Some(UnitIx(u as u64)),
                        contract: Some(ContractIx(c)),
                        ..Site::none()
                    };
                    return Err(
                        Refusal::Failed {
                            rule: Rule::KernelDeclared,
                            cause,
                            site,
                            values: Vec::new(),
                        },
                    );
                }
                done.set(c as usize, true);
            }
            assert(unit_declared::<L>(*d, p as int, u as int));
            u += 1;
        }
        Ok(())
    }

    /// **The verdict on the whole deployment** (`Rule::KernelDeclared`): every unit of every plan
    /// runs a contract that needs no declaration or is declared; else the first unit that does not,
    /// with its cause. `hands` ask the plans (`plan_verdict`).
    pub fn deployment_verdict<H: CheckExecutor<'a>>(self, hands: &H, steps: &mut u64) -> (r: Result<
        (),
        Refusal,
    >) where L: Send + Sync + 'a
        ensures
            r is Ok ==> all_declared::<L>(self.raw()),
    {
        let ghost asked = self;
        let plans = self.deployment.plans.len();
        let _yeses = hands.every(self, plans, steps)?;
        proof {
            reveal(all_answered);
            assert forall|x: int, y: int|
                0 <= x < asked.raw().plans@.len() && 0 <= y
                    < asked.raw().plans@[x].units@.len() implies #[trigger] unit_declared::<L>(
                asked.raw(),
                x,
                y,
            ) by {
                assert(asked.answered(x, _yeses@[x]));
            }
        }
        Ok(())
    }
}

/// Every unit of plan `p` runs a contract that needs no declaration or is declared.
spec fn plan_declared<L: NamesKernels>(d: DeploymentData, p: int) -> bool {
    forall|y: int| 0 <= y < d.plans@[p].units@.len() ==> #[trigger] unit_declared::<L>(d, p, y)
}

impl<L: NamesKernels> PerPartCheck for DeclarationCheck<'_, L> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        true
    }

    closed spec fn parts(&self) -> int {
        self.raw().plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        plan_declared::<L>(self.raw(), p)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        self.plan_verdict(p, steps)
    }
}

} // verus!

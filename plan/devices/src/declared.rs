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
use crate::contract_bytes::placed::{check_contract_placed, OriginData};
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
use coral_plan_ir::plugin::kernels::{DeclaredKernel, DeclaredOp, KernelDeclarations, NamesKernels};
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, unit_host_built};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, launches_off_host};
use kept::KeptAnswers;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

mod bounds;
mod columns;
mod fits;
mod kept;
mod lengths;
mod own_ranges;
mod own_reads;
mod read;
mod shown;
mod words;
pub use fits::*;
pub use lengths::*;
pub use own_reads::*;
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
pub closed spec fn on_target<K: KernelDeclarations>(d: DeploymentData, k: ContractData) -> bool {
    &&& exists|e: int| 0 <= e < k.events@.len() && (#[trigger] k.events@[e]).launches@.len() > 0
    &&& exists|t: Seq<char>| #[trigger] K::is_target(t) && launches_on_backend(d.devices@, k, t)
}

/// **Contract `k`, as plan `p` runs it, is the declared kernel `x`, put where `o` says**: the whole
/// contract (`placed`), with the operators and formats that are declared, each parameter within its
/// legal range, each buffer at a byte that it may begin at, whole inside the plan's, on the card of
/// its rank and without a byte of another, by lengths past which the declaration itself reads and
/// writes nothing, on the target, and the ranks of a collective as declared. Of the declaration
/// itself: each cell that it masks is read, no input shows its items more rows than are read, and
/// each read of a buffer of its own is of bytes that an earlier launch is stated to write, or
/// named.
pub closed spec fn instance_of<K: KernelDeclarations>(
    d: DeploymentData,
    p: int,
    k: ContractData,
    o: OriginData,
    x: DeclaredKernel,
) -> bool {
    &&& answers::<K>(o, x)
    &&& placed(o, x.contract, x.for_value@, k)
    &&& ops_named(o.ops@, x.ops@, d.policy.ops@) && codecs_named(
        o.codecs@,
        x.codecs@,
        d.policy.codecs@,
    )
    &&& params_in(x, d.plans@[p].frame, o)
    &&& places_aligned(x, d.plans@[p].frame, o) && places_inside(x, d.plans@[p].frame, o)
    &&& keeps_lengths(x, d.plans@[p].frame, o) && roles_apart(x, d.plans@[p].frame, o)
        && roles_on_their_devices(x, d.plans@[p].frame, o)
    &&& on_target::<K>(d, k) && ranks_kept(k, o)
    &&& masked_read(x) && rows_shown(x)
    &&& reads_named(x)
}

/// **Contract `k`, as plan `p` runs it, is declared**: it is an instance of a kernel that the
/// target has.
pub closed spec fn is_declared<L: NamesKernels>(
    d: DeploymentData,
    p: int,
    k: ContractData,
) -> bool {
    exists|o: OriginData, x: DeclaredKernel| #[trigger] instance_of::<L::Kernels>(d, p, k, o, x)
}

/// **The ports of contract `at.1`, as plan `at.0` runs it, whose cells place other rows**: those
/// that EVERY declared kernel names of which it is an instance; none for a copy, and none for a
/// contract that nothing declares. It is asked of the root's declarations and not of what the
/// plan's maker says, so one origin more or one declaration more can only take a port away.
pub closed spec fn places_of<L: NamesKernels>(d: DeploymentData, at: (nat, ContractId)) -> ISet<
    int,
> {
    let k = d.contracts@[at.1.0 as int];
    ISet::new(
        |i: int|
            at.0 < d.plans@.len() && at.1.0 < d.contracts@.len() && is_declared::<L>(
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
fn check_on_target<K: KernelDeclarations>(d: &DeploymentData, k: &ContractData) -> (r: bool)
    ensures
        r ==> on_target::<K>(*d, *k),
{
    let t = K::target();
    check_has_launch(k) && check_launches_on_backend(&d.devices, k, t)
}

/// Contract `k` of `d`, as plan `p` runs it, against what is declared for `o`. `kept` are the
/// answers of the target that are known already. `found` gets the event and the buffer of the
/// declaration, by their numbers there, where the cause is at one.
fn check_instance<'a, K: KernelDeclarations>(
    d: &DeploymentData,
    p: usize,
    k: &ContractData,
    o: &'a OriginData,
    kept: &mut KeptAnswers<'a, K>,
    found: &mut Vec<i64>,
) -> (r: Result<(), &'static str>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> exists|x: DeclaredKernel| #[trigger] instance_of::<K>(*d, p as int, *k, *o, x),
{
    if !check_on_target::<K>(d, k) {
        return Err(other_target());
    }
    let said = match kept.answer(o) {
        Some(x) => x,
        None => return Err(not_made_for()),
    };
    let x = &said.kernel;
    if !check_contract_placed(o, &said.tokens, k, Ghost(x.contract), Ghost(x.for_value@)) {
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
    if !check_params_in_range(x, &d.plans[p].frame, o) {
        return Err(past_its_range());
    }
    if !check_places_aligned(x, &d.plans[p].frame, o) {
        return Err(not_aligned());
    }
    if !check_places_inside(x, &d.plans[p].frame, o) {
        return Err(past_its_buffer());
    }
    if !check_lengths_kept(x, &d.plans[p].frame, o) {
        return Err(past_its_length());
    }
    if !check_roles_apart(x, &d.plans[p].frame, o) {
        return Err(buffers_meet());
    }
    if !check_roles_on_rank_device(x, &d.plans[p].frame, o) {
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
    if let Err(old) = said.reads {
        found.push(old.event as i64);
        found.push(old.buffer as i64);
        return Err(old.cause);
    }
    assert(instance_of::<K>(*d, p as int, *k, *o, *x));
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
    found: &mut Vec<i64>,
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
        Some(o) => match check_instance::<L::Kernels>(d, p.0 as usize, k, o, kept, found) {
            Ok(()) => DeclaredVerdict::Declared,
            Err(cause) => DeclaredVerdict::Lacks(cause),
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
        self.verdict_beside(p, c, &mut KeptAnswers::none(), &mut Vec::new())
    }

    /// The same, asked by a plan that keeps the answers.
    fn verdict_beside(
        &self,
        p: PlanIx,
        c: ContractIx,
        kept: &mut KeptAnswers<'a, L::Kernels>,
        found: &mut Vec<i64>,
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
        check_contract_declared::<L>(self.deployment, self.origins, p, c, kept, found)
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
                let mut values: Vec<i64> = Vec::new();
                let missed = match self.verdict_beside(
                    PlanIx(p as u64),
                    ContractIx(c),
                    &mut kept,
                    &mut values,
                ) {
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
                    return Err(Refusal::Failed { rule: Rule::KernelDeclared, cause, site, values });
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

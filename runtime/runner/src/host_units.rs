//! **The host units of a plan, checked once when the plan is opened.** For one host, every unit of
//! the plan whose launches are all on that host is one of three:
//!
//! - the host's read of an exit fact (`check_host_reads` fixed its shape, and `read_unit_of` finds
//!   it);
//! - in a plan whose calls only propose, the host's read of a block that no fact names
//!   (`block_read_of`);
//! - a unit of the host kernel, whose contract (`HostKernel::contract`) is the plan's contract for
//!   it (`HostKernel::is_contract`). A kernel that builds its contract compares it whole
//!   (`same_contract`); a kernel whose unit is the plan's own contract checked its form in
//!   `unit_of`.
//!
//! The result is kept beside the plan: a record takes a unit's work from it and checks nothing per
//! step. The ranges that a unit binds change with each record, so the runner still checks those
//! (`binds`).
//!
//! A contract's views say how many bytes a unit moves, not which. The body op's spec says which, so
//! the check also asks the kernel that its unit means what the plan's op specs say
//! (`HostKernelIn::means_by`): a slice that starts at another column is refused.
use coral_plan_ir::data::{AssertData, ContractData, DeploymentData, DeviceKindData};
use coral_plan_devices::host_reads::{block_read_of, read_unit_of};
use coral_plan_dataflow::proposals::proposes_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::proposes;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::verify::VerifiedDeployment;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernelIn};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, OperatorSemantics, Sem};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{EventData, LaunchData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::{block_of, host_read_unit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{MemAssert, View as ExitView};
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

pub use variants::{HostRefusal, HostWork, HostReadContent};

/// A host unit of a plan that is the host's read, and what it reads.
pub type PlanRead = (usize, HostReadContent);

verus! {

/// Unit `u` of plan `p` runs on host `h` alone: `h` is a host, the unit's contract has at least one
/// event, every event has a launch, and every launch is on `h`.
#[verifier::opaque]
pub open spec fn on_host(d: Deployment, p: nat, u: int, h: DeviceId) -> bool {
    let c = contract_of(d, p, u);
    &&& 0 <= u < d.plans[p as int].units.len()
    &&& is_host(d.devices, h)
    &&& c.events.len() > 0
    &&& forall|j: int| 0 <= j < c.events.len() ==> (#[trigger] c.events[j]).launches.len() > 0
    &&& forall|j: int, l: int|
        0 <= j < c.events.len() && 0 <= l < c.events[j].launches.len() ==> (
        #[trigger] c.events[j].launches[l]).device == h
}

/// Unit `u` of plan `p` has a launch on host `h`.
#[verifier::opaque]
pub open spec fn on_device(d: Deployment, p: nat, u: int, h: DeviceId) -> bool {
    let c = contract_of(d, p, u);
    exists|j: int, l: int|
        0 <= j < c.events.len() && 0 <= l < c.events[j].launches.len() && (
        #[trigger] c.events[j].launches[l]).device == h
}

/// Exit fact `x` of plan `p` states stored values, and unit `u` is host `h`'s read of its view.
// verus-lint: allow(no-new-open-spec): the statement of the open check, which the runner reads as stated
pub open spec fn reads_fact(d: Deployment, p: nat, u: int, h: DeviceId, x: int) -> bool {
    &&& 0 <= x < d.plans[p as int].exit.len()
    &&& d.plans[p as int].exit[x] matches MemAssert::Stores { view, .. } && host_read_unit(
        d,
        p,
        u,
        h,
        view,
    )
}

/// Unit `u` is host `h`'s read of one block that a copy brought there. Nothing is said of what the
/// bytes mean.
// verus-lint: allow(no-new-open-spec): the statement of the open check, which the runner reads as stated
pub open spec fn reads_bytes(d: Deployment, p: nat, u: int, h: DeviceId) -> bool {
    host_read_unit(d, p, u, h, block_of(d, p, u))
}

/// What unit `u` runs as, for host kernel `k`: the kernel's unit, whose contract is the plan's, or
/// the host's read of an exit fact or of a block that none names.
// verus-lint: allow(no-new-open-spec): the statement of the open check, which the runner reads as stated
pub open spec fn work_ok<B: Backend, K: HostKernel<B>>(
    k: K,
    d: Deployment,
    p: nat,
    u: int,
    h: DeviceId,
    w: HostWork<K::Unit>,
) -> bool {
    match w {
        HostWork::Kernel(x) => k.contract(x) == contract_of(d, p, u),
        HostWork::Read(HostReadContent::Fact(x)) => reads_fact(d, p, u, h, x as int),
        HostWork::Read(HostReadContent::Bytes) => reads_bytes(d, p, u, h),
    }
}

/// **A unit that runs as a read is host `h`'s read of a view** (`host_read_unit`), whether a fact
/// names what it reads or not.
pub proof fn lemma_work_reads<B: Backend, K: HostKernel<B>>(
    k: K,
    d: Deployment,
    p: nat,
    u: int,
    h: DeviceId,
    x: HostReadContent,
) -> (v: ExitView)
    requires
        work_ok::<B, K>(k, d, p, u, h, HostWork::Read(x)),
    ensures
        host_read_unit(d, p, u, h, v),
{
    match x {
        HostReadContent::Fact(f) => d.plans[p as int].exit[f as int]->Stores_view,
        HostReadContent::Bytes => block_of(d, p, u),
    }
}

/// The host units of one plan on one host, each with what it runs as, in plan order. Its fields are
/// private and only `open_host_units` makes one, for the deployment, plan and host that it names.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the deployment, plan and row are read by specifications"))]
pub struct HostUnits<U> {
    units: Vec<(usize, HostWork<usize>)>,
    /// The kernel's units, which stay known here when `give` moves them out.
    kernel_units: Ghost<Seq<U>>,
    own: Vec<U>,
    /// The place of the first of the kernel's units in the list that holds them.
    first: usize,
    d: Ghost<Deployment>,
    plan: Ghost<nat>,
    host: Ghost<DeviceId>,
}

/// Entry `x` with the kernel unit itself in place of its number in `kernel_units`.
spec fn with_unit<U>(x: (usize, HostWork<usize>), kernel: Seq<U>) -> (usize, HostWork<U>) {
    (
        x.0,
        match x.1 {
            HostWork::Kernel(n) => HostWork::Kernel(kernel[n as int]),
            HostWork::Read(f) => HostWork::Read(f),
        },
    )
}

/// Every entry with its kernel unit.
spec fn with_units<U>(units: Seq<(usize, HostWork<usize>)>, kernel: Seq<U>) -> Seq<
    (usize, HostWork<U>),
> {
    units.map_values(|x: (usize, HostWork<usize>)| with_unit(x, kernel))
}

/// Every number in the list is a place in a list of `n` kernel units.
spec fn numbers_ok(units: Seq<(usize, HostWork<usize>)>, n: nat) -> bool {
    forall|i: int|
        0 <= i < units.len() ==> ((#[trigger] units[i]).1 matches HostWork::Kernel(x) ==> x < n)
}

impl<U> HostUnits<U> {
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        numbers_ok(self.units@, self.kernel_units@.len()) && self.first + self.kernel_units@.len()
            <= usize::MAX
    }

    /// The units, each with what it runs as.
    spec fn named(&self) -> Seq<(usize, HostWork<U>)> {
        with_units(self.units@, self.kernel_units@)
    }

    /// The kernel's units.
    pub closed spec fn kernel_units(&self) -> Seq<U> {
        self.kernel_units@
    }

    /// The place of the first of the kernel's units in the list that holds them: 0 until `give`
    /// moves them into a session's list.
    pub closed spec fn first(&self) -> nat {
        self.first as nat
    }

    /// The kernel's units are in `list`, one after another from place `first` on. A record's host
    /// events name a unit by its place in such a list.
    #[verifier::opaque]
    pub open spec fn listed_in(&self, list: Seq<U>) -> bool {
        &&& self.first() + self.kernel_units().len() <= list.len()
        &&& forall|i: int|
            0 <= i < self.kernel_units().len() ==> list[self.first() + i]
                == #[trigger] self.kernel_units()[i]
    }

    /// The two say the same of the same plan.
    #[verifier::opaque]
    pub open spec fn same(&self, o: &Self) -> bool {
        &&& self.deployment() == o.deployment() && self.plan() == o.plan() && self.host()
            == o.host()
        &&& self.kernel_units() == o.kernel_units()
        &&& forall|u: int, w: HostWork<U>| #[trigger] self.has(u, w) == o.has(u, w)
    }

    /// **Moves the kernel's units to the end of `list`**, a session's list of the units of all its
    /// plans.
    pub fn give(self, list: &mut Vec<U>) -> (r: Self)
        requires
            self.unmoved(),
        ensures
            r.same(&self),
            r.listed_in(final(list)@),
            old(list)@.is_prefix_of(final(list)@),
    {
        proof {
            use_type_invariant(&self);
            reveal(HostUnits::listed_in);
            reveal(HostUnits::same);
        }
        let ghost s0 = self;
        let ghost before = list@;
        let (units, kernel, d, plan, host) = (
            self.units,
            self.kernel_units,
            self.d,
            self.plan,
            self.host,
        );
        let mut own = self.own;
        let first = list.len();
        list.append(&mut own);
        // The list's length, a machine word, bounds the last place.
        let _all = list.len();
        let r = HostUnits { units, kernel_units: kernel, own, first, d, plan, host };
        proof {
            assert(r.named() == s0.named());
            assert forall|u: int, w: HostWork<U>| #[trigger] r.has(u, w) == s0.has(u, w) by {}
            assert(list@ == before + s0.own@);
            assert forall|i: int| 0 <= i < r.kernel_units().len() implies list@[r.first() + i]
                == #[trigger] r.kernel_units()[i] by {
                assert(list@[before.len() + i] == s0.own@[i]);
            }
        }
        r
    }

    /// The deployment that these units were opened for.
    pub closed spec fn deployment(&self) -> Deployment {
        self.d@
    }

    /// The plan that these units were opened for.
    pub closed spec fn plan(&self) -> nat {
        self.plan@
    }

    /// The host that these units were opened for.
    pub closed spec fn host(&self) -> DeviceId {
        self.host@
    }

    /// Unit `u` runs as `w`.
    pub closed spec fn has(&self, u: int, w: HostWork<U>) -> bool {
        exists|i: int|
            0 <= i < self.named().len() && #[trigger] self.named()[i] == (u as usize, w) && u
                == self.named()[i].0 as int
    }

    /// The kernel's unit that unit `u` runs as, if it runs as one.
    pub closed spec fn kernel_at(&self, u: int) -> Option<U> {
        kernel_in(self.named(), u)
    }

    /// `kernel_at` finds a unit exactly where there is one, and one that `u` runs as.
    pub proof fn lemma_kernel_at(&self, u: int)
        ensures
            self.kernel_at(u) matches Some(x) ==> self.has(u, HostWork::Kernel(x)),
            forall|x: U| #[trigger] self.has(u, HostWork::Kernel(x)) ==> self.kernel_at(u) is Some,
    {
        lemma_kernel_in(self.named(), u);
    }

    /// The kernel's units that are still here: all of them until `give` moves them out.
    pub closed spec fn own_units(&self) -> Seq<U> {
        self.own@
    }

    /// `give` has not moved the kernel's units out.
    pub closed spec fn unmoved(&self) -> bool {
        self.first == 0 && self.own@ == self.kernel_units@
    }

    /// The kernel's units that are still here (`own_units`).
    pub fn own(&self) -> (r: &[U])
        ensures
            r@ == self.own_units(),
    {
        self.own.as_slice()
    }

    /// What unit `u` runs as, if it is a host unit of this host. A unit of the kernel is given by
    /// its place in the list that holds them.
    pub fn work(&self, u: usize) -> (r: Option<HostWork<usize>>)
        ensures
            r matches Some(HostWork::Kernel(n)) ==> self.first() <= n < self.first()
                + self.kernel_units().len() && self.has(
                u as int,
                HostWork::Kernel(self.kernel_units()[n - self.first()]),
            ),
            r matches Some(HostWork::Read(x)) ==> self.has(u as int, HostWork::Read(x)),
            r is None ==> forall|w: HostWork<U>| !#[trigger] self.has(u as int, w),
    {
        proof {
            use_type_invariant(self);
        }
        let mut i: usize = 0;
        while i < self.units.len()
            invariant
                i <= self.units@.len(),
                numbers_ok(self.units@, self.kernel_units@.len()),
                self.first + self.kernel_units@.len() <= usize::MAX,
                forall|j: int| 0 <= j < i ==> (#[trigger] self.units@[j]).0 != u,
            decreases self.units@.len() - i,
        {
            if self.units[i].0 == u {
                assert(self.named()[i as int] == with_unit(
                    self.units@[i as int],
                    self.kernel_units@,
                ));
                return Some(
                    match self.units[i].1 {
                        HostWork::Kernel(n) => HostWork::Kernel(self.first + n),
                        HostWork::Read(x) => HostWork::Read(x),
                    },
                );
            }
            i += 1;
        }
        assert(forall|j: int|
            0 <= j < self.named().len() ==> (#[trigger] self.named()[j]).0 == self.units@[j].0);
        None
    }
}

/// The kernel's unit of the last entry of `l` that has unit `u` run as one.
spec fn kernel_in<U>(l: Seq<(usize, HostWork<U>)>, u: int) -> Option<U>
    decreases l.len(),
{
    if l.len() == 0 {
        None
    } else {
        match l.last().1 {
            HostWork::Kernel(x) if l.last().0 as int == u => Some(x),
            _ => kernel_in(l.drop_last(), u),
        }
    }
}

proof fn lemma_kernel_in<U>(l: Seq<(usize, HostWork<U>)>, u: int)
    ensures
        kernel_in(l, u) matches Some(x) ==> exists|i: int|
            0 <= i < l.len() && #[trigger] l[i] == (u as usize, HostWork::Kernel(x)) && u
                == l[i].0 as int,
        forall|i: int|
            0 <= i < l.len() && (#[trigger] l[i]).0 as int == u && l[i].1 is Kernel ==> kernel_in(
                l,
                u,
            ) is Some,
    decreases l.len(),
{
    if l.len() > 0 {
        let d = l.drop_last();
        lemma_kernel_in(d, u);
        assert(forall|i: int| 0 <= i < d.len() ==> #[trigger] l[i] == d[i]);
        if !(l.last().1 is Kernel && l.last().0 as int == u) {
            if let Some(x) = kernel_in(l, u) {
                let i = choose|i: int|
                    0 <= i < d.len() && #[trigger] d[i] == (u as usize, HostWork::Kernel(x)) && u
                        == d[i].0 as int;
                assert(l[i] == d[i]);
            }
        } else {
            assert(l[l.len() - 1] == l.last());
        }
    }
}

/// Lists unit `u` as `w`, a kernel's unit at the end of `kernel_units`.
fn add_unit<U>(
    units: &mut Vec<(usize, HostWork<usize>)>,
    kernel: &mut Vec<U>,
    u: usize,
    w: HostWork<U>,
)
    requires
        numbers_ok(old(units)@, old(kernel)@.len()),
    ensures
        numbers_ok(final(units)@, final(kernel)@.len()),
        with_units(final(units)@, final(kernel)@) == with_units(old(units)@, old(kernel)@).push(
            (u, w),
        ),
{
    let ghost (units0, kernel0) = (units@, kernel@);
    let x = match w {
        HostWork::Kernel(x) => {
            kernel.push(x);
            HostWork::Kernel(kernel.len() - 1)
        },
        HostWork::Read(f) => HostWork::Read(f),
    };
    units.push((u, x));
    proof {
        assert forall|i: int| 0 <= i < units0.len() implies with_unit(#[trigger] units0[i], kernel@)
            == with_unit(units0[i], kernel0) by {
            if let HostWork::Kernel(n) = units0[i].1 {
                assert(kernel@[n as int] == kernel0[n as int]);
            }
        }
        assert(with_units(units@, kernel@) =~= with_units(units0, kernel0).push((u, w)));
    }
}

/// Every unit that `hu` names is a host unit of its host and runs as `k` says. Every host unit of
/// the host is named. Every unit of the plan with a launch on the host runs on the host alone (a
/// unit with launches on the host and elsewhere is refused, `MixedOwners`). No unit is named with
/// two works.
#[verifier::opaque]
pub open spec fn host_units_ok<B: Backend, K: HostKernel<B>>(hu: HostUnits<K::Unit>, k: K) -> bool {
    let (d, p, h) = (hu.deployment(), hu.plan(), hu.host());
    &&& forall|u: int, w: HostWork<K::Unit>| #[trigger]
        hu.has(u, w) ==> on_host(d, p, u, h) && work_ok(k, d, p, u, h, w)
    &&& forall|u: int| #[trigger]
        on_host(d, p, u, h) ==> exists|w: HostWork<K::Unit>| #[trigger] hu.has(u, w)
    &&& forall|u: int|
        0 <= u < d.plans[p as int].units.len() && #[trigger] on_device(d, p, u, h) ==> on_host(
            d,
            p,
            u,
            h,
        )
    &&& forall|u: int, a: HostWork<K::Unit>, b: HostWork<K::Unit>| #[trigger]
        hu.has(u, a) && #[trigger] hu.has(u, b) ==> a == b
}

/// A block that no fact names is read only where plan `p` of the data `d` proposes, so that its
/// calls claim no value.
#[verifier::opaque]
pub open spec fn bytes_proposed<U>(hu: HostUnits<U>, d: DeploymentData, p: int) -> bool {
    forall|u: int| #[trigger] hu.has(u, HostWork::Read(HostReadContent::Bytes)) ==> proposes(d, p)
}

/// Every kernel unit that `hu` names means what the policy `p` and the formats `cs` say of its body
/// op.
#[verifier::opaque]
pub open spec fn host_units_match_policy<B: Backend, K: HostKernel<B>>(
    hu: HostUnits<K::Unit>,
    k: K,
    p: OperatorSemantics,
    cs: CodecEnv,
) -> bool {
    forall|u: int, x: K::Unit, sem: Sem|
        #![trigger hu.has(u, HostWork::Kernel(x)), k.means(x, sem)]
        hu.has(u, HostWork::Kernel(x)) && sem.policy == p && sem.codecs == cs ==> k.means(x, sem)
}

/// A contract's events and launches, and the device of each launch, are its data's.
proof fn lemma_contract_launches(c: ContractData)
    ensures
        c.den().events.len() == c.events@.len(),
        forall|j: int|
            0 <= j < c.events@.len() ==> #[trigger] c.den().events[j] == c.events@[j].den(),
        forall|e: EventData| #[trigger] e.den().launches.len() == e.launches@.len(),
        forall|e: EventData, l: int|
            0 <= l < e.launches@.len() ==> #[trigger] e.den().launches[l] == e.launches@[l].den(),
        forall|x: LaunchData| #[trigger] x.den().device == DeviceId(x.device as nat),
{
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
}

/// Unit `u` of plan `p` runs the contract its data names, when that contract is listed.
proof fn lemma_unit_contract(d: DeploymentData, p: int, u: int)
    requires
        0 <= p < d.plans@.len(),
        0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
    ensures
        d.den().plans[p].units.len() == d.plans@[p].units@.len(),
        contract_of(d.den(), p as nat, u)
            == d.contracts@[d.plans@[p].units@[u].contract.0 as int].den(),
{
    reveal(PlanData::den);
}

/// The plan's exit facts are its data's.
proof fn lemma_exit(d: DeploymentData, p: int)
    requires
        0 <= p < d.plans@.len(),
    ensures
        d.den().plans[p].exit.len() == d.plans@[p].exit@.len(),
        forall|x: int|
            0 <= x < d.plans@[p].exit@.len() ==> #[trigger] d.den().plans[p].exit[x]
                == d.plans@[p].exit@[x].den(),
        d.den().plans[p].units.len() == d.plans@[p].units@.len(),
{
    reveal(PlanData::den);
}

/// A read of host `h` runs on `h` alone.
proof fn lemma_read_on_host(d: Deployment, p: nat, u: int, h: DeviceId, v: ExitView)
    requires
        host_read_unit(d, p, u, h, v),
    ensures
        on_host(d, p, u, h),
{
    reveal(on_host);
    reveal(host_read_unit);
    let c = contract_of(d, p, u);
    assert forall|j: int, l: int|
        0 <= j < c.events.len() && 0 <= l < c.events[j].launches.len() implies (
    #[trigger] c.events[j].launches[l]).device == h by {
        assert(j == 0 && l == 0);
    }
}

/// Where contract `c`'s launches are, against device `h`: whether some launch is on `h`, and
/// whether it runs on `h` alone (some event, every event with a launch, every launch on `h`).
#[allow(clippy::len_zero, reason = "Verus states the lengths as comparisons")]
fn owners_of(c: &ContractData, h: u64) -> (r: (bool, bool))
    ensures
        !r.0 && c.events@.len() > 0 && c.events@[0].launches@.len() > 0
            ==> c.events@[0].launches@[0].device != h,
        !r.0 ==> forall|j: int, l: int|
            0 <= j < c.events@.len() && 0 <= l < c.events@[j].launches@.len() ==> (
            #[trigger] c.events@[j].launches@[l]).device != h,
        r.1 <==> (c.events@.len() > 0 && (forall|j: int|
            0 <= j < c.events@.len() ==> (#[trigger] c.events@[j]).launches@.len() > 0) && forall|
            j: int,
            l: int,
        |
            0 <= j < c.events@.len() && 0 <= l < c.events@[j].launches@.len() ==> (
            #[trigger] c.events@[j].launches@[l]).device == h),
{
    let mut some = false;
    let mut all = c.events.len() > 0;
    let mut j: usize = 0;
    while j < c.events.len()
        invariant
            j <= c.events@.len(),
            !some && j > 0 && c.events@[0].launches@.len() > 0 ==> c.events@[0].launches@[0].device
                != h,
            !some ==> forall|a: int, l: int|
                0 <= a < j && 0 <= l < c.events@[a].launches@.len() ==> (
                #[trigger] c.events@[a].launches@[l]).device != h,
            all <==> (c.events@.len() > 0 && (forall|a: int|
                0 <= a < j ==> (#[trigger] c.events@[a]).launches@.len() > 0) && forall|
                a: int,
                l: int,
            |
                0 <= a < j && 0 <= l < c.events@[a].launches@.len() ==> (
                #[trigger] c.events@[a].launches@[l]).device == h),
        decreases c.events@.len() - j,
    {
        let e = &c.events[j];
        if e.launches.len() == 0 {
            all = false;
        }
        let mut l: usize = 0;
        let ghost all0 = all;
        while l < e.launches.len()
            invariant
                j < c.events@.len(),
                *e == c.events@[j as int],
                l <= e.launches@.len(),
                !some && j == 0 && l > 0 ==> c.events@[0].launches@[0].device != h,
                !some && j > 0 && c.events@[0].launches@.len() > 0
                    ==> c.events@[0].launches@[0].device != h,
                !some ==> forall|a: int, b: int|
                    0 <= a < j && 0 <= b < c.events@[a].launches@.len() ==> (
                    #[trigger] c.events@[a].launches@[b]).device != h,
                !some ==> forall|b: int| 0 <= b < l ==> (#[trigger] e.launches@[b]).device != h,
                all ==> all0,
                all <==> (all0 && forall|b: int|
                    0 <= b < l ==> (#[trigger] e.launches@[b]).device == h),
            decreases e.launches@.len() - l,
        {
            if e.launches[l].device == h {
                some = true;
            } else {
                all = false;
            }
            l += 1;
        }
        proof {
            let jj = j as int;
            assert forall|a: int, b: int|
                0 <= a < jj + 1 && 0 <= b < c.events@[a].launches@.len() && all implies (
            #[trigger] c.events@[a].launches@[b]).device == h by {
                if a == jj {
                    assert(e.launches@[b] == c.events@[a].launches@[b]);
                }
            }
            assert forall|a: int, b: int|
                0 <= a < jj + 1 && 0 <= b < c.events@[a].launches@.len() && !some implies (
            #[trigger] c.events@[a].launches@[b]).device != h by {
                if a == jj {
                    assert(e.launches@[b] == c.events@[a].launches@[b]);
                }
            }
        }
        j += 1;
    }
    (some, all)
}

/// The exit fact of plan `p` whose read is unit `u` on host `h`, if there is one.
fn read_fact(d: &DeploymentData, p: usize, u: usize, h: u64, steps: &mut u64) -> (r: Option<usize>)
    requires
        input_bounds_ok(*d),
        p < d.plans@.len(),
    ensures
        r matches Some(x) ==> reads_fact(d.den(), p as nat, u as int, DeviceId(h as nat), x as int),
{
    let exit = &d.plans[p].exit;
    let mut x: usize = 0;
    while x < exit.len()
        invariant
            *exit == d.plans@[p as int].exit,
            x <= exit@.len(),
            input_bounds_ok(*d),
            p < d.plans@.len(),
        decreases exit@.len() - x,
    {
        if let AssertData::Stores { view, .. } = &exit[x] {
            if let Some((ru, owner)) = read_unit_of(d, p, view, steps) {
                if ru == u && owner == h {
                    proof {
                        lemma_exit(*d, p as int);
                        reveal(AssertData::den);
                    }
                    return Some(x);
                }
            }
        }
        x += 1;
    }
    None
}

/// One more named unit keeps every unit named before named: a unit named in `before`, or `x`'s own,
/// is named in `before.push(x)`.
proof fn lemma_names_push<W>(before: Seq<(usize, W)>, x: (usize, W), w: int)
    requires
        w as usize == x.0 || exists|i: int|
            0 <= i < before.len() && #[trigger] before[i].0 == w as usize,
    ensures
        exists|i: int|
            0 <= i < before.push(x).len() && #[trigger] before.push(x)[i].0 == w as usize,
{
    if w as usize == x.0 {
        assert(before.push(x)[before.len() as int].0 == w as usize);
    } else {
        let i = choose|i: int| 0 <= i < before.len() && #[trigger] before[i].0 == w as usize;
        assert(before.push(x)[i] == before[i]);
    }
}

/// `host_units_ok` from what the check found: each unit that it named is a host unit of the host
/// and runs as `k` says, and every host unit of the host is among them.
proof fn lemma_host_units_ok<B: Backend, K: HostKernel<B>>(hu: HostUnits<K::Unit>, k: K, n: nat)
    requires
        n <= usize::MAX,
        hu.d@.plans[hu.plan@ as int].units.len() == n,
        forall|i: int|
            0 <= i < hu.named().len() ==> on_host(
                hu.d@,
                hu.plan@,
                #[trigger] hu.named()[i].0 as int,
                hu.host@,
            ) && work_ok(k, hu.d@, hu.plan@, hu.named()[i].0 as int, hu.host@, hu.named()[i].1),
        forall|i: int, j: int|
            0 <= i < j < hu.named().len() ==> (#[trigger] hu.named()[i]).0 < (
            #[trigger] hu.named()[j]).0,
        forall|w: int|
            0 <= w < n && on_host(hu.d@, hu.plan@, w, hu.host@) ==> exists|i: int|
                0 <= i < hu.named().len() && #[trigger] hu.named()[i].0 == w as usize,
        forall|w: int|
            0 <= w < n && #[trigger] on_device(hu.d@, hu.plan@, w, hu.host@) ==> on_host(
                hu.d@,
                hu.plan@,
                w,
                hu.host@,
            ),
    ensures
        host_units_ok(hu, k),
{
    reveal(host_units_ok);
    let (d0, p0, h0) = (hu.deployment(), hu.plan(), hu.host());
    assert forall|uu: int, w: HostWork<K::Unit>| #[trigger] hu.has(uu, w) implies on_host(
        d0,
        p0,
        uu,
        h0,
    ) && work_ok(k, d0, p0, uu, h0, w) by {
        let i = choose|i: int|
            0 <= i < hu.named().len() && #[trigger] hu.named()[i] == (uu as usize, w) && uu
                == hu.named()[i].0 as int;
    }
    assert forall|uu: int, a: HostWork<K::Unit>, b: HostWork<K::Unit>| #[trigger]
        hu.has(uu, a) && #[trigger] hu.has(uu, b) implies a == b by {
        let i = choose|i: int|
            0 <= i < hu.named().len() && #[trigger] hu.named()[i] == (uu as usize, a) && uu
                == hu.named()[i].0 as int;
        let j = choose|j: int|
            0 <= j < hu.named().len() && #[trigger] hu.named()[j] == (uu as usize, b) && uu
                == hu.named()[j].0 as int;
        assert(i == j);
    }
    assert forall|uu: int| #[trigger] on_host(d0, p0, uu, h0) implies exists|w: HostWork<K::Unit>|
     #[trigger]
        hu.has(uu, w) by {
        assert(0 <= uu < n) by {
            reveal(on_host);
        }
        let i = choose|i: int|
            0 <= i < hu.named().len() && #[trigger] hu.named()[i].0 == uu as usize;
        assert(hu.named()[i].0 as int == uu);
        assert(hu.named()[i] == (uu as usize, hu.named()[i].1));
        assert(hu.has(uu, hu.named()[i].1));
    }
}

/// The work means what the policy `p` and the formats `cs` say of its body op.
#[verifier::opaque]
spec fn work_means<B: Backend, K: HostKernel<B>>(
    k: K,
    w: HostWork<K::Unit>,
    p: OperatorSemantics,
    cs: CodecEnv,
) -> bool {
    forall|x: K::Unit, sem: Sem|
        w == HostWork::Kernel(x) && sem.policy == p && sem.codecs == cs ==> #[trigger] k.means(
            x,
            sem,
        )
}

/// Every kernel unit in the list means what the policy `p` and the formats `cs` say of its body op.
#[verifier::opaque]
spec fn named_mean<B: Backend, K: HostKernel<B>>(
    units: Seq<(usize, HostWork<K::Unit>)>,
    k: K,
    p: OperatorSemantics,
    cs: CodecEnv,
) -> bool {
    forall|i: int| 0 <= i < units.len() ==> work_means(k, (#[trigger] units[i]).1, p, cs)
}

proof fn lemma_kernel_means<B: Backend, K: HostKernel<B>>(
    k: K,
    x: K::Unit,
    p: OperatorSemantics,
    cs: CodecEnv,
    sem: Sem,
)
    requires
        work_means(k, HostWork::Kernel(x), p, cs),
        sem.policy == p && sem.codecs == cs,
    ensures
        k.means(x, sem),
{
    reveal(work_means);
}

proof fn lemma_host_units_mean<B: Backend, K: HostKernel<B>>(
    hu: HostUnits<K::Unit>,
    k: K,
    p: OperatorSemantics,
    cs: CodecEnv,
)
    requires
        named_mean(hu.named(), k, p, cs),
    ensures
        host_units_match_policy(hu, k, p, cs),
{
    reveal(host_units_match_policy);
    assert forall|u: int, x: K::Unit, sem: Sem|
        #![trigger hu.has(u, HostWork::Kernel(x)), k.means(x, sem)]
        hu.has(u, HostWork::Kernel(x)) && sem.policy == p && sem.codecs == cs implies k.means(
        x,
        sem,
    ) by {
        let w: HostWork<K::Unit> = HostWork::Kernel(x);
        let i = choose|i: int|
            0 <= i < hu.named().len() && #[trigger] hu.named()[i] == (u as usize, w) && u
                == hu.named()[i].0 as int;
        assert(hu.named()[i].1 == w);
        assert(work_means(k, hu.named()[i].1, p, cs)) by {
            reveal(named_mean);
        }
        lemma_kernel_means(k, x, p, cs, sem);
    }
}

/// **The host units of plan `p` on host `h`**, checked once when the plan is opened (`host_units`).
/// It looks at one host, so an opener asks it for every host of the deployment; a unit on a host
/// that no caller asks about is not checked.
pub fn open_host_units<L: ServedLibrary, B: Backend, I, K: HostKernelIn<B, L::Ops, L::Codecs, I>>(
    k: &K,
    v: &VerifiedDeployment<L>,
    p: usize,
    h: u64,
) -> (r: Result<HostUnits<K::Unit>, HostRefusal>)
    requires
        p < v.d().plans.len(),
    ensures
        r matches Ok(hu) ==> hu.deployment() == v.d() && hu.plan() == p as nat && hu.host()
            == DeviceId(h as nat) && host_units_ok(hu, *k) && host_units_match_policy(
            hu,
            *k,
            v.pe().policy,
            v.pe().codecs,
        ) && hu.unmoved() && bytes_proposed(hu, v.raw(), p as int),
{
    v.rule_facts();
    proof {
        coral_plan_verifier::verify::lemma_plan_rule_facts::<L>(v.raw(), v.keys());
    }
    host_units::<L::Ops, L::Codecs, B, I, K>(k, v.data(), p, h)
}

/// What was found of the host units still holds after their kernel units moved to another list.
pub proof fn lemma_moved_units<B: Backend, K: HostKernel<B>>(
    a: HostUnits<K::Unit>,
    b: HostUnits<K::Unit>,
    k: K,
    p: OperatorSemantics,
    cs: CodecEnv,
)
    requires
        b.same(&a),
    ensures
        host_units_ok(a, k) ==> host_units_ok(b, k),
        host_units_match_policy(a, k, p, cs) ==> host_units_match_policy(b, k, p, cs),
{
    reveal(HostUnits::same);
    reveal(host_units_ok);
    reveal(host_units_match_policy);
    if host_units_ok(a, k) {
        let (d, q, h) = (b.deployment(), b.plan(), b.host());
        assert forall|u: int| #[trigger] on_host(d, q, u, h) implies exists|w: HostWork<K::Unit>|
         #[trigger]
            b.has(u, w) by {
            let w = choose|w: HostWork<K::Unit>| #[trigger] a.has(u, w);
            assert(b.has(u, w));
        }
    }
}

/// A contract with no launch on `h` gives a unit with no launch on `h`.
proof fn lemma_off_owner(c: ContractData, dd: Deployment, p: nat, u: int, h: u64)
    requires
        contract_of(dd, p, u) == c.den(),
        forall|j: int, l: int|
            0 <= j < c.events@.len() && 0 <= l < c.events@[j].launches@.len() ==> (
            #[trigger] c.events@[j].launches@[l]).device != h,
    ensures
        !on_device(dd, p, u, DeviceId(h as nat)),
{
    lemma_contract_launches(c);
    let cu = contract_of(dd, p, u);
    reveal(on_device);
    if on_device(dd, p, u, DeviceId(h as nat)) {
        let (j, l) = choose|j: int, l: int|
            0 <= j < cu.events.len() && 0 <= l < cu.events[j].launches.len() && (
            #[trigger] cu.events[j].launches[l]).device == DeviceId(h as nat);
        let e = c.events@[j];
        assert(cu.events[j] == e.den());
        assert(e.den().launches.len() == e.launches@.len());
        assert(cu.events[j].launches[l] == e.launches@[l].den());
        assert(e.launches@[l].den().device == DeviceId(e.launches@[l].device as nat));
        assert(c.events@[j].launches@[l].device == h);
    }
}

/// Control of `host_units_ok`'s third clause: a unit of the plan with a launch on the host that
/// does not run on the host alone (a mixed unit) leaves the opened units not `host_units_ok`.
proof fn lemma_mixed_unit_not_ok<B: Backend, K: HostKernel<B>>(hu: HostUnits<K::Unit>, k: K, u: int)
    requires
        0 <= u < hu.deployment().plans[hu.plan() as int].units.len(),
        on_device(hu.deployment(), hu.plan(), u, hu.host()),
        !on_host(hu.deployment(), hu.plan(), u, hu.host()),
    ensures
        !host_units_ok(hu, k),
{
    reveal(host_units_ok);
    if host_units_ok(hu, k) {
        let (d, p, h) = (hu.deployment(), hu.plan(), hu.host());
        assert(0 <= u < d.plans[p as int].units.len() && on_device(d, p, u, h));
        assert(on_host(d, p, u, h));
    }
}

/// Control: a list that has one unit as two things, a kernel's unit and a read or two kernels'
/// units, is refused.
proof fn lemma_refuses_two_works<B: Backend, K: HostKernel<B>>(
    hu: HostUnits<K::Unit>,
    k: K,
    u: int,
    a: HostWork<K::Unit>,
    b: HostWork<K::Unit>,
)
    requires
        hu.has(u, a) && hu.has(u, b),
        a != b,
    ensures
        !host_units_ok(hu, k),
{
    reveal(host_units_ok);
}

/// What unit `u` runs as on host `h`; `None` when it has no launch there.
fn work_of<O: OpList, C: CodecList, B: Backend, I, K: HostKernelIn<B, O, C, I>>(
    k: &K,
    d: &DeploymentData,
    at: (usize, usize),
    h: u64,
    steps: &mut u64,
) -> (r: Result<Option<HostWork<K::Unit>>, HostRefusal>)
    requires
        input_bounds_ok(*d),
        at.0 < d.plans@.len(),
        at.1 < d.plans@[at.0 as int].units@.len(),
        is_host(d.den().devices, DeviceId(h as nat)),
    ensures
        r matches Ok(Some(w)) ==> on_host(d.den(), at.0 as nat, at.1 as int, DeviceId(h as nat))
            && work_ok(*k, d.den(), at.0 as nat, at.1 as int, DeviceId(h as nat), w) && (
        ids_distinct::<O>() ==> work_means(
            *k,
            w,
            operator_semantics_of::<O>(d.policy.ops@),
            codecs_of::<C>(d.policy.codecs@),
        )) && (w == HostWork::<K::Unit>::Read(HostReadContent::Bytes) ==> proposes(
            *d,
            at.0 as int,
        )),
        r matches Ok(None) ==> !on_host(d.den(), at.0 as nat, at.1 as int, DeviceId(h as nat))
            && !on_device(d.den(), at.0 as nat, at.1 as int, DeviceId(h as nat)),
{
    let (p, u) = at;
    let plan = &d.plans[p];
    let ghost dd = d.den();
    let ghost hd = DeviceId(h as nat);
    let c_ix = plan.units[u].contract.0;
    if c_ix >= d.contracts.len() as u64 {
        return Err(HostRefusal::NoContract { unit: u });
    }
    let c = &d.contracts[c_ix as usize];
    proof {
        lemma_unit_contract(*d, p as int, u as int);
        lemma_contract_launches(*c);
    }
    let ghost cu = contract_of(dd, p as nat, u as int);
    let (some, all) = owners_of(c, h);
    if !some {
        proof {
            assert(!on_host(dd, p as nat, u as int, hd)) by {
                reveal(on_host);
                if on_host(dd, p as nat, u as int, hd) {
                    let e0 = c.events@[0];
                    assert(cu == c.den());
                    assert(cu.events[0] == e0.den());
                    assert(e0.den().launches.len() == e0.launches@.len());
                    assert(cu.events[0].launches[0] == e0.launches@[0].den());
                    assert(e0.launches@[0].den().device == DeviceId(e0.launches@[0].device as nat));
                    assert(cu.events[0].launches[0].device == hd);
                    assert(c.events@.len() > 0 && e0.launches@.len() > 0);
                    assert(e0.launches@[0].device == h);
                    assert(e0.launches@[0].device != h);
                }
            }
            lemma_off_owner(*c, dd, p as nat, u as int, h);
        }
        return Ok(None);
    }
    if !all {
        return Err(HostRefusal::MixedOwners { unit: u });
    }
    proof {
        assert(on_host(dd, p as nat, u as int, hd)) by {
            reveal(on_host);
            assert(cu == c.den());
            assert forall|j: int| 0 <= j < cu.events.len() implies (
            #[trigger] cu.events[j]).launches.len() > 0 by {
                assert(cu.events[j] == c.events@[j].den());
                assert(c.events@[j].den().launches.len() == c.events@[j].launches@.len());
            }
            assert forall|j: int, l: int|
                0 <= j < cu.events.len() && 0 <= l < cu.events[j].launches.len() implies (
            #[trigger] cu.events[j].launches[l]).device == hd by {
                let e = c.events@[j];
                assert(cu.events[j] == e.den());
                assert(e.den().launches.len() == e.launches@.len());
                assert(cu.events[j].launches[l] == e.launches@[l].den());
                assert(e.launches@[l].den().device == DeviceId(e.launches@[l].device as nat));
                assert(all);
                assert(0 <= j < c.events@.len() && 0 <= l < c.events@[j].launches@.len());
                assert(c.events@[j].launches@[l].device == h);
                assert(e.launches@[l].device == h);
                assert(e.launches@[l].den().device == hd);
            }
        }
    }
    if let Some(x) = read_fact(d, p, u, h, steps) {
        proof {
            reveal(work_means);
        }
        return Ok(Some(HostWork::Read(HostReadContent::Fact(x))));
    }
    let mute = proposes_x(d, p, steps);
    if mute && block_read_of(d, p, u, steps) == Some(h) {
        proof {
            reveal(work_means);
        }
        return Ok(Some(HostWork::Read(HostReadContent::Bytes)));
    }
    let x = match k.unit_of(c, &plan.frame) {
        Some(x) => x,
        None => return Err(HostRefusal::NoHostKernel { unit: u }),
    };
    if !k.is_contract(&x, c) {
        return Err(HostRefusal::OtherContract { unit: u });
    }
    if !k.means_by(&x, &d.policy.ops, &d.policy.codecs) {
        return Err(HostRefusal::OtherMeaning { unit: u });
    }
    proof {
        reveal(work_means);
    }
    Ok(Some(HostWork::Kernel(x)))
}

/// **The host units of plan `p` on host `h`**, from plan data that passed the plan checks. Every
/// unit whose launches are all on `h` is the host's read of an exit fact, or, in a plan that only
/// proposes, its read of a block (`bytes_proposed`), or a unit of `k` whose contract is the plan's,
/// compared whole. A unit with no launch on `h` belongs to another device or host and is not named.
///
/// Refused by name: `h` is not a host; a unit names a contract that is not listed; a unit has
/// launches on `h` and elsewhere, or an event with no launch; a unit is no read and `k` has no unit
/// for it; `k`'s contract for its unit is not the plan's; the op spec of its body says something
/// else than `k` computes.
pub fn host_units<O: OpList, C: CodecList, B: Backend, I, K: HostKernelIn<B, O, C, I>>(
    k: &K,
    d: &DeploymentData,
    p: usize,
    h: u64,
) -> (r: Result<HostUnits<K::Unit>, HostRefusal>)
    requires
        input_bounds_ok(*d),
        p < d.plans@.len(),
    ensures
        r matches Ok(hu) ==> hu.deployment() == d.den() && hu.plan() == p as nat && hu.host()
            == DeviceId(h as nat) && host_units_ok(hu, *k) && (ids_distinct::<O>()
            ==> host_units_match_policy(
            hu,
            *k,
            operator_semantics_of::<O>(d.policy.ops@),
            codecs_of::<C>(d.policy.codecs@),
        )) && hu.unmoved() && hu.listed_in(hu.own_units()) && bytes_proposed(hu, *d, p as int),
{
    let ghost dd = d.den();
    let ghost hd = DeviceId(h as nat);
    proof {
        lemma_exit(*d, p as int);
    }
    if h >= d.devices.len() as u64 {
        return Err(HostRefusal::NotHost);
    }
    match &d.devices[h as usize].kind {
        DeviceKindData::Host => {},
        _ => return Err(HostRefusal::NotHost),
    }
    proof {
        assert(dd.devices[h as int] == d.devices@[h as int].den());
        assert(is_host(dd.devices, hd));
    }
    let plan = &d.plans[p];
    let mut units: Vec<(usize, HostWork<usize>)> = Vec::new();
    let mut kernel: Vec<K::Unit> = Vec::new();
    let ghost mut named: Seq<(usize, HostWork<K::Unit>)> = Seq::empty();
    assert(with_units(units@, kernel@) =~= named);
    proof {
        reveal(named_mean);
    }
    let mut steps: u64 = 0;
    let mut u: usize = 0;
    while u < plan.units.len()
        invariant
            *plan == d.plans@[p as int],
            u <= plan.units@.len(),
            dd == d.den(),
            p < d.plans@.len(),
            hd == DeviceId(h as nat),
            is_host(dd.devices, hd),
            input_bounds_ok(*d),
            dd.plans[p as int].units.len() == plan.units@.len(),
            numbers_ok(units@, kernel@.len()),
            with_units(units@, kernel@) == named,
            forall|i: int|
                0 <= i < named.len() ==> on_host(dd, p as nat, #[trigger] named[i].0 as int, hd)
                    && work_ok(*k, dd, p as nat, named[i].0 as int, hd, named[i].1),
            forall|i: int| 0 <= i < named.len() ==> #[trigger] named[i].0 < u,
            forall|i: int|
                0 <= i < named.len() ==> ((#[trigger] named[i]).1 == HostWork::<K::Unit>::Read(
                    HostReadContent::Bytes,
                ) ==> proposes(*d, p as int)),
            forall|i: int, j: int|
                0 <= i < j < named.len() ==> (#[trigger] named[i]).0 < (#[trigger] named[j]).0,
            ids_distinct::<O>() ==> named_mean(
                named,
                *k,
                operator_semantics_of::<O>(d.policy.ops@),
                codecs_of::<C>(d.policy.codecs@),
            ),
            forall|w: int|
                0 <= w < u && on_host(dd, p as nat, w, hd) ==> exists|i: int|
                    0 <= i < named.len() && #[trigger] named[i].0 == w as usize,
            forall|w: int|
                0 <= w < u && #[trigger] on_device(dd, p as nat, w, hd) ==> on_host(
                    dd,
                    p as nat,
                    w,
                    hd,
                ),
        decreases plan.units@.len() - u,
    {
        if let Some(w) = work_of::<O, C, B, I, K>(k, d, (p, u), h, &mut steps)? {
            let ghost before = named;
            add_unit(&mut units, &mut kernel, u, w);
            proof {
                named = named.push((u, w));
                if ids_distinct::<O>() {
                    reveal(named_mean);
                }
                assert(named == before.push((u, w)));
                assert forall|x: int| 0 <= x < u + 1 && on_host(dd, p as nat, x, hd) implies exists|
                    i: int,
                |
                    0 <= i < named.len() && #[trigger] named[i].0 == x as usize by {
                    lemma_names_push(before, (u, w), x);
                }
            }
        }
        u += 1;
    }
    let ghost all = kernel@;
    // The list's length, a machine word, bounds the last place.
    let _listed = kernel.len();
    let hu = HostUnits {
        units,
        kernel_units: Ghost(all),
        own: kernel,
        first: 0,
        d: Ghost(dd),
        plan: Ghost(p as nat),
        host: Ghost(hd),
    };
    proof {
        assert(hu.named() == named);
        reveal(HostUnits::listed_in);
        assert(bytes_proposed(hu, *d, p as int)) by {
            reveal(bytes_proposed);
        }
        lemma_host_units_ok::<B, K>(hu, *k, u as nat);
        if ids_distinct::<O>() {
            lemma_host_units_mean::<B, K>(
                hu,
                *k,
                operator_semantics_of::<O>(d.policy.ops@),
                codecs_of::<C>(d.policy.codecs@),
            );
        }
    }
    Ok(hu)
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use vstd::prelude::*;

    verus! {

/// What the host's read of a plan reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HostReadContent {
    /// The exit fact with this index: the plan says which value the bytes are.
    Fact(usize),
    /// A block that no fact names, in a plan that only proposes. There is no index here, so nothing
    /// leads from these bytes to a value.
    Bytes,
}

/// What a host unit of an opened plan runs as.
#[derive(Clone, Copy)]
pub enum HostWork<U> {
    /// A unit of the host kernel: the kernel's own unit, whose contract is the plan's.
    Kernel(U),
    /// The host's read of an outbox: it writes nothing.
    Read(HostReadContent),
}

/// Why the host units of a plan were refused, naming the unit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HostRefusal {
    /// The device asked for is not a host of the deployment.
    NotHost,
    /// The unit names a contract the deployment does not list.
    NoContract {
        /// The unit.
        unit: usize,
    },
    /// The unit has launches on the host and elsewhere, or an event with no launch.
    MixedOwners {
        /// The unit.
        unit: usize,
    },
    /// Neither the host's read nor the host kernel claims the unit.
    NoHostKernel {
        /// The unit.
        unit: usize,
    },
    /// The op spec of the unit's body does not say what the host kernel computes for the unit.
    OtherMeaning {
        /// The unit.
        unit: usize,
    },
    /// The host kernel's contract for the unit is not the plan's.
    OtherContract {
        /// The unit.
        unit: usize,
    },
}

} // verus!
}

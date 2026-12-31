//! The device table (`DeploymentData::devices`), the second half of `Rule::Devices`: no two devices
//! share an identity, the deployment's one node has a host, and a launch on a host is host-built
//! work or the host's end of a copy (any other contract that mixes host and device launches is
//! refused as unsupported).
//!
//! A node may have several host entries, told apart by ordinal: each is one host thread with its
//! own memory and its own order of work (the thread that submits, and the thread that reads tokens
//! back).
//!
//! `check_device_table` gives the core's `devices_ok(d.den())` (entries distinct, a host on every
//! machine, every launch's device and peer and every allocation's device listed), plus the host
//! rule, which is no clause of the core (`hosts_ok`). More than one node is refused by name.
//!
//! A table longer than `DEVICE_CAP` is refused by name, so the two pairwise passes over the devices
//! stay bounded; every pass charges `steps`.
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_frame_alloc, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_launch_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_spec::execution::plan_verifier::*;
use coral_plan_ir::ids::ContractIx;
use coral_plan_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The most devices a deployment may list: far above the hosts and accelerators of any node we
/// target (the pairwise passes below are bounded by its square).
pub const DEVICE_CAP: usize = 4096;

// ---------------------------------------------------------------- The rule
/// Two device kinds are the same: both the host, or devices of one backend.
pub closed spec fn kind_same(a: DeviceKindData, b: DeviceKindData) -> bool {
    match (a, b) {
        (DeviceKindData::Host, DeviceKindData::Host) => true,
        (DeviceKindData::Device { backend: x }, DeviceKindData::Device { backend: y }) => x@ == y@,
        _ => false,
    }
}

/// Devices `i` and `j` have one identity: node, kind (backend included) and ordinal.
pub closed spec fn same_id(ds: Seq<DeviceData>, i: int, j: int) -> bool {
    ds[i].node == ds[j].node && kind_same(ds[i].kind, ds[j].kind) && ds[i].ordinal == ds[j].ordinal
}

/// **No two devices share an identity.**
pub closed spec fn ids_distinct(ds: Seq<DeviceData>) -> bool {
    forall|i: int, j: int| 0 <= i < j < ds.len() ==> !#[trigger] same_id(ds, i, j)
}

/// Every device is on one node.
pub closed spec fn one_node(ds: Seq<DeviceData>) -> bool {
    forall|i: int| 0 <= i < ds.len() ==> (#[trigger] ds[i]).node == ds[0].node
}

/// Node `n` has a host entry in `ds` (opaque: its witness is a new entry, which would feed
/// `hosts_everywhere`'s trigger again, so it opens only where a proof names the host).
#[verifier::opaque]
pub open spec fn has_host(ds: Seq<DeviceData>, n: u64) -> bool {
    exists|h: int| 0 <= h < ds.len() && #[trigger] ds[h].kind is Host && ds[h].node == n
}

/// Each device's node has a host entry.
pub closed spec fn hosts_everywhere(ds: Seq<DeviceData>) -> bool {
    forall|i: int| 0 <= i < ds.len() ==> has_host(ds, (#[trigger] ds[i]).node)
}

/// Device `dev` is listed and is a host.
pub closed spec fn is_host(ds: Seq<DeviceData>, dev: u64) -> bool {
    dev < ds.len() && ds[dev as int].kind is Host
}

/// Host-built work: the contract has a launch, and every launch is on a host.
pub closed spec fn host_built_data(ds: Seq<DeviceData>, k: ContractData) -> bool {
    &&& exists|e: int| 0 <= e < k.events@.len() && (#[trigger] k.events@[e]).launches@.len() > 0
    &&& forall|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() ==> is_host(
            ds,
            #[trigger] k.events@[e].launches@[l].device,
        )
}

/// One launch of `k` keeps the table: its device and its peer are listed, and on a host it is
/// host-built work or the host's end of a copy (a peer that is not a host, in a contract with no
/// body).
pub closed spec fn launch_ok(ds: Seq<DeviceData>, k: ContractData, x: LaunchData) -> bool {
    &&& x.device < ds.len()
    &&& (x.peer matches Some(p) ==> p < ds.len())
    &&& is_host(ds, x.device) ==> host_built_data(ds, k) || (x.peer matches Some(p) && !is_host(
        ds,
        p,
    ) && k.body@.len() == 0)
}

/// **The host runs only host-built work or a copy's host end**, and every launch names listed
/// devices.
pub closed spec fn host_launches_ok(ds: Seq<DeviceData>, k: ContractData) -> bool {
    forall|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() ==> launch_ok(
            ds,
            k,
            #[trigger] k.events@[e].launches@[l],
        )
}

/// Every allocation of every plan's frame is on a listed device.
pub closed spec fn allocs_listed(d: DeploymentData) -> bool {
    forall|q: int, a: int|
        0 <= q < d.plans@.len() && 0 <= a < d.plans@[q].frame.allocs@.len() ==> (
        #[trigger] d.plans@[q].frame.allocs@[a]).device < d.devices@.len()
}

/// The host runs only host-built work or a copy's host end, in every contract (the core has no
/// clause for it).
pub closed spec fn hosts_ok(d: DeploymentData) -> bool {
    forall|c: int|
        0 <= c < d.contracts@.len() ==> host_launches_ok(d.devices@, #[trigger] d.contracts@[c])
}

// ---------------------------------------------------------------- Causes
/// The table lists more than `DEVICE_CAP` devices (`Rule::InputBounds`; `values` = the count).
pub fn too_many_devices() -> &'static str {
    "the device table is longer than DEVICE_CAP"
}

/// The devices are on more than one node (`Refusal::Unsupported`).
pub fn more_than_one_node() -> &'static str {
    "devices on more than one node"
}

/// Two devices share an identity (`values` = their indices).
pub fn duplicate_id() -> &'static str {
    "two devices share a node, kind, backend and ordinal"
}

/// The node has no host entry.
pub fn no_host() -> &'static str {
    "the node has no host"
}

/// A launch names a device the table does not list (`values` = event, launch, device).
pub fn unlisted_device() -> &'static str {
    "a launch names a device the table does not list"
}

/// A launch names a peer the table does not list (`values` = event, launch, peer).
pub fn unlisted_peer() -> &'static str {
    "a launch names a peer the table does not list"
}

/// An allocation is on a device the table does not list (`site.plan`; `values` = allocation,
/// device).
pub fn unlisted_alloc_device() -> &'static str {
    "an allocation is on a device the table does not list"
}

/// A contract launches on the host (not as a copy's host end) and on a device: the
/// engine has no unit of that kind, so it is refused as unsupported (`Refusal::Unsupported`), not
/// as a broken rule.
pub fn mixed_launches() -> &'static str {
    "a contract mixes host and device launches"
}

// ---------------------------------------------------------------- The core's devices_ok
/// Two devices whose meanings are equal have one identity.
proof fn lemma_den_same(a: DeviceData, b: DeviceData)
    requires
        a.den() == b.den(),
    ensures
        a.node == b.node && a.ordinal == b.ordinal && kind_same(a.kind, b.kind),
{
    match (a.kind, b.kind) {
        (DeviceKindData::Device { backend: x }, DeviceKindData::Device { backend: y }) => {
            assert(a.kind.den() == b.kind.den());
        },
        _ => {},
    }
}

/// A launch of a plan's unit names listed devices.
proof fn lemma_unit_launch(d: DeploymentData, q: int, u: int, j: int, l: int)
    requires
        input_bounds_ok(d),
        hosts_ok(d),
        0 <= q < d.den().plans.len(),
        0 <= u < d.den().plans[q].units.len(),
        0 <= j < contract_of(d.den(), q as nat, u).events.len(),
        0 <= l < contract_of(d.den(), q as nat, u).events[j].launches.len(),
    ensures
        contract_of(d.den(), q as nat, u).events[j].launches[l].device.0 < d.den().devices.len(),
        contract_of(d.den(), q as nat, u).events[j].launches[l].peer matches Some(p) ==> p.0
            < d.den().devices.len(),
{
    lemma_plan_den(d.plans@[q]);
    assert(d.den().plans[q] == d.plans@[q].den());
    lemma_bounds_unit(d, q, u);
    let c = d.plans@[q].units@[u].contract.0 as int;
    lemma_unit_contract(d, q, u);
    let k = d.contracts@[c];
    lemma_contract_den(k);
    lemma_event_den(k.events@[j]);
    let x = k.events@[j].launches@[l];
    lemma_launch_den(x);
    assert(host_launches_ok(d.devices@, d.contracts@[c]));
    assert(launch_ok(d.devices@, k, k.events@[j].launches@[l]));
}

/// `devices_ok`'s first part: the entries are pairwise distinct.
proof fn lemma_entries_distinct(d: DeploymentData)
    requires
        ids_distinct(d.devices@),
    ensures
        forall|i: int, j: int|
            0 <= i < j < d.den().devices.len() ==> #[trigger] d.den().devices[i]
                != #[trigger] d.den().devices[j],
{
    let ds = d.den().devices;
    assert(ds.len() == d.devices@.len());
    assert forall|i: int, j: int| 0 <= i < j < ds.len() implies #[trigger] ds[i]
        != #[trigger] ds[j] by {
        if ds[i] == ds[j] {
            lemma_den_same(d.devices@[i], d.devices@[j]);
            assert(same_id(d.devices@, i, j));
        }
    }
}

/// Machine `n` has a host row. The witness depends on the machine alone, so the host's own row,
/// which is on the same machine, asks for no further one.
#[verifier::opaque]
spec fn hosted(ds: Seq<DeviceInfo>, n: nat) -> bool {
    exists|h: int| 0 <= h < ds.len() && (#[trigger] ds[h]).kind is Host && ds[h].node == n
}

/// `devices_ok`'s second part: every row's machine has a host.
proof fn lemma_hosted(d: DeploymentData)
    requires
        hosts_everywhere(d.devices@),
    ensures
        forall|i: int|
            0 <= i < d.den().devices.len() ==> hosted(
                d.den().devices,
                (#[trigger] d.den().devices[i]).node,
            ),
{
    let (dv, ds) = (d.devices@, d.den().devices);
    assert forall|i: int| 0 <= i < ds.len() implies hosted(ds, (#[trigger] ds[i]).node) by {
        reveal(has_host);
        reveal(hosted);
        assert(ds[i] == dv[i].den());
        assert(has_host(dv, dv[i].node));
        let h = choose|h: int|
            0 <= h < dv.len() && #[trigger] dv[h].kind is Host && dv[h].node == dv[i].node;
        assert(ds[h] == dv[h].den());
    }
}

/// `devices_ok`'s third part: every launch's device and peer are listed.
proof fn lemma_launches_listed(d: DeploymentData)
    requires
        input_bounds_ok(d),
        hosts_ok(d),
    ensures
        forall|q: int, u: int, j: int, l: int|
            0 <= q < d.den().plans.len() && 0 <= u < d.den().plans[q].units.len() && 0 <= j
                < contract_of(d.den(), q as nat, u).events.len() && 0 <= l < contract_of(
                d.den(),
                q as nat,
                u,
            ).events[j].launches.len() ==> {
                let launch = #[trigger] contract_of(d.den(), q as nat, u).events[j].launches[l];
                launch.device.0 < d.den().devices.len() && (launch.peer matches Some(p) ==> p.0
                    < d.den().devices.len())
            },
{
    let dd = d.den();
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < dd.plans.len() && 0 <= u < dd.plans[q].units.len() && 0 <= j < contract_of(
            dd,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(dd, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(dd, q as nat, u).events[j].launches[l];
        launch.device.0 < dd.devices.len() && (launch.peer matches Some(p) ==> p.0
            < dd.devices.len())
    } by {
        assert(q < d.plans@.len());
        lemma_unit_launch(d, q, u, j, l);
    }
}

/// `devices_ok`'s last part: every allocation's device is listed.
proof fn lemma_allocs_den(d: DeploymentData)
    requires
        allocs_listed(d),
    ensures
        forall|q: int, a: AllocId|
            0 <= q < d.den().plans.len() && #[trigger] d.den().plans[q].frame.allocs.contains_key(a)
                ==> d.den().plans[q].frame.allocs[a].device.0 < d.den().devices.len(),
{
    let dd = d.den();
    assert(dd.devices.len() == d.devices@.len());
    assert(dd.plans.len() == d.plans@.len());
    assert forall|q: int, a: AllocId|
        0 <= q < dd.plans.len() && #[trigger] dd.plans[q].frame.allocs.contains_key(
            a,
        ) implies dd.plans[q].frame.allocs[a].device.0 < dd.devices.len() by {
        lemma_plan_den(d.plans@[q]);
        let f = d.plans@[q].frame;
        lemma_frame_alloc(f, a.0 as u64);
        reveal(FrameData::den);
        assert(a.0 < f.allocs@.len());
        assert(f.allocs@[a.0 as int].device < d.devices@.len());
    }
}

pub proof fn lemma_devices_ok(d: DeploymentData)
    requires
        input_bounds_ok(d),
        ids_distinct(d.devices@),
        hosts_everywhere(d.devices@),
        hosts_ok(d),
        allocs_listed(d),
    ensures
        devices_ok(d.den()),
{
    lemma_entries_distinct(d);
    lemma_hosted(d);
    reveal(hosted);
    lemma_launches_listed(d);
    lemma_allocs_den(d);
    reveal(devices_ok);
}

// ---------------------------------------------------------------- The checks
/// A refusal's numbers.
pub fn values(xs: &[u64]) -> Vec<i64> {
    let mut v = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
        decreases xs@.len() - i,
    {
        v.push(xs[i] as i64);
        i += 1;
    }
    v
}

fn check_kind_same(a: &DeviceKindData, b: &DeviceKindData) -> (r: bool)
    ensures
        r == kind_same(*a, *b),
{
    match (a, b) {
        (DeviceKindData::Host, DeviceKindData::Host) => true,
        (DeviceKindData::Device { backend: x }, DeviceKindData::Device { backend: y }) => x.eq(y),
        _ => false,
    }
}

fn check_is_host(ds: &[DeviceData], dev: u64) -> (r: bool)
    ensures
        r == is_host(ds@, dev),
{
    dev < ds.len() as u64 && matches!(ds[dev as usize].kind, DeviceKindData::Host)
}

/// No two devices share an identity; `Err` gives the pair. At most `DEVICE_CAP` squared steps.
fn check_ids_distinct(ds: &[DeviceData], steps: &mut u64) -> (r: Result<(), (u64, u64)>)
    ensures
        r is Ok ==> ids_distinct(ds@),
{
    let n = ds.len();
    let mut i: usize = 0;
    while i < n
        invariant
            n == ds@.len(),
            i <= n,
            forall|a: int, b: int| 0 <= a < i && a < b < n ==> !#[trigger] same_id(ds@, a, b),
        decreases n - i,
    {
        let mut j: usize = i + 1;
        while j < n
            invariant
                n == ds@.len(),
                i < j <= n,
                forall|a: int, b: int| 0 <= a < i && a < b < n ==> !#[trigger] same_id(ds@, a, b),
                forall|b: int| i < b < j ==> !#[trigger] same_id(ds@, i as int, b),
            decreases n - j,
        {
            *steps = steps.saturating_add(1);
            if ds[j].node == ds[i].node && ds[j].ordinal == ds[i].ordinal && check_kind_same(
                &ds[i].kind,
                &ds[j].kind,
            ) {
                return Err((i as u64, j as u64));
            }
            j += 1;
        }
        i += 1;
    }
    Ok(())
}

/// The devices are on one node (`false` otherwise).
fn check_one_node(ds: &[DeviceData], steps: &mut u64) -> (r: bool)
    ensures
        r ==> one_node(ds@),
{
    let n = ds.len();
    let mut i: usize = 0;
    while i < n
        invariant
            n == ds@.len(),
            i <= n,
            forall|a: int| 0 <= a < i ==> (#[trigger] ds@[a]).node == ds@[0].node,
        decreases n - i,
    {
        *steps = steps.saturating_add(1);
        if ds[i].node != ds[0].node {
            return false;
        }
        i += 1;
    }
    true
}

/// On one node, some host (`false` for none); an empty table has no node to host.
fn check_hosts_everywhere(ds: &[DeviceData], steps: &mut u64) -> (r: bool)
    requires
        one_node(ds@),
    ensures
        r ==> hosts_everywhere(ds@),
{
    let n = ds.len();
    let mut i: usize = 0;
    while i < n
        invariant
            n == ds@.len(),
            i <= n,
            one_node(ds@),
        decreases n - i,
    {
        *steps = steps.saturating_add(1);
        if matches!(ds[i].kind, DeviceKindData::Host) {
            proof {
                assert forall|a: int| 0 <= a < n implies has_host(
                    ds@,
                    (#[trigger] ds@[a]).node,
                ) by {
                    assert(ds@[i as int].node == ds@[0].node && ds@[a].node == ds@[0].node);
                    assert(ds@[i as int].kind is Host);
                    reveal(has_host);
                }
            }
            return true;
        }
        i += 1;
    }
    n == 0
}

/// Every launch of `k` is on a host; `false` also when `k` has no launch.
fn check_host_built(ds: &[DeviceData], k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> host_built_data(ds@, *k),
{
    let mut any = false;
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|x: int, l: int|
                0 <= x < e && 0 <= l < k.events@[x].launches@.len() ==> is_host(
                    ds@,
                    #[trigger] k.events@[x].launches@[l].device,
                ),
            any ==> exists|x: int|
                0 <= x < k.events@.len() && (#[trigger] k.events@[x]).launches@.len() > 0,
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
                    0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> is_host(
                        ds@,
                        #[trigger] k.events@[x].launches@[y].device,
                    ),
                forall|y: int| 0 <= y < l ==> is_host(ds@, #[trigger] ls@[y].device),
                any ==> exists|x: int|
                    0 <= x < k.events@.len() && (#[trigger] k.events@[x]).launches@.len() > 0,
            decreases ls@.len() - l,
        {
            *steps = steps.saturating_add(1);
            if !check_is_host(ds, ls[l].device) {
                return false;
            }
            proof {
                assert(k.events@[e as int].launches@.len() > 0);
            }
            any = true;
            l += 1;
        }
        e += 1;
    }
    any
}

/// Every launch of `k` keeps the table; `Err(Some((cause, event, launch, value)))` names the first
/// that does not (of a unit of fills with their copies, the event that breaks its form), and
/// `Err(None)` a contract that mixes host and device launches otherwise.
fn check_host_launches(ds: &[DeviceData], k: &ContractData, steps: &mut u64) -> (r: Result<
    (),
    Option<(&'static str, u64, u64, u64)>,
>)
    ensures
        r is Ok ==> host_launches_ok(ds@, *k),
{
    let built = check_host_built(ds, k, steps);
    let no_body = k.body.is_empty();
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            built ==> host_built_data(ds@, *k),
            no_body == (k.body@.len() == 0),
            forall|x: int, l: int|
                0 <= x < e && 0 <= l < k.events@[x].launches@.len() ==> launch_ok(
                    ds@,
                    *k,
                    #[trigger] k.events@[x].launches@[l],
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
                built ==> host_built_data(ds@, *k),
                no_body == (k.body@.len() == 0),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> launch_ok(
                        ds@,
                        *k,
                        #[trigger] k.events@[x].launches@[y],
                    ),
                forall|y: int| 0 <= y < l ==> launch_ok(ds@, *k, #[trigger] ls@[y]),
            decreases ls@.len() - l,
        {
            *steps = steps.saturating_add(1);
            let x = &ls[l];
            if x.device >= ds.len() as u64 {
                return Err(Some((unlisted_device(), e as u64, l as u64, x.device)));
            }
            let peer_host = match x.peer {
                Some(p) => {
                    if p >= ds.len() as u64 {
                        return Err(Some((unlisted_peer(), e as u64, l as u64, p)));
                    }
                    check_is_host(ds, p)
                },
                None => true,
            };
            if check_is_host(ds, x.device) && !built && (peer_host || !no_body) {
                return Err(None);
            }
            l += 1;
        }
        e += 1;
    }
    Ok(())
}

/// **The device table check** (`Rule::Devices`; a table over `DEVICE_CAP` is `Rule::InputBounds`,
/// more than one node is `Unsupported`).
pub fn check_device_table(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> devices_ok(d.den()) && hosts_ok(*d),
{
    let ds = &d.devices;
    if ds.len() > DEVICE_CAP {
        return Err(
            Refusal::Failed {
                rule: Rule::InputBounds,
                cause: too_many_devices(),
                site: Site::none(),
                values: values(&[ds.len() as u64]),
            },
        );
    }
    if !check_one_node(ds, steps) {
        return Err(Refusal::Unsupported(more_than_one_node()));
    }
    match check_ids_distinct(ds, steps) {
        Ok(()) => {},
        Err((i, j)) => {
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause: duplicate_id(),
                    site: Site::none(),
                    values: values(&[i, j]),
                },
            );
        },
    }
    if !check_hosts_everywhere(ds, steps) {
        return Err(
            Refusal::Failed {
                rule: Rule::Devices,
                cause: no_host(),
                site: Site::none(),
                values: Vec::new(),
            },
        );
    }
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            *ds == d.devices,
            forall|x: int| 0 <= x < c ==> host_launches_ok(d.devices@, #[trigger] d.contracts@[x]),
        decreases d.contracts@.len() - c,
    {
        match check_host_launches(ds, &d.contracts[c], steps) {
            Ok(()) => {},
            Err(None) => {
                return Err(Refusal::Unsupported(mixed_launches()));
            },
            Err(Some((cause, e, l, v))) => {
                return Err(
                    Refusal::Failed {
                        rule: Rule::Devices,
                        cause,
                        site: Site { contract: Some(ContractIx(c as u64)), ..Site::none() },
                        values: values(&[e, l, v]),
                    },
                );
            },
        }
        c += 1;
    }
    match check_allocs_listed(d, steps) {
        Ok(()) => {},
        Err((q, a, v)) => {
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause: unlisted_alloc_device(),
                    site: Site { plan: Some(q), ..Site::none() },
                    values: values(&[a, v]),
                },
            );
        },
    }
    proof {
        lemma_devices_ok(*d);
    }
    Ok(())
}

/// Every allocation of every plan is on a listed device; `Err((plan, allocation, device))` names
/// the first that is not.
fn check_allocs_listed(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), (u64, u64, u64)>)
    ensures
        r is Ok ==> allocs_listed(*d),
{
    let n = d.devices.len() as u64;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            n == d.devices@.len(),
            q <= d.plans@.len(),
            forall|x: int, a: int|
                0 <= x < q && 0 <= a < d.plans@[x].frame.allocs@.len() ==> (
                #[trigger] d.plans@[x].frame.allocs@[a]).device < d.devices@.len(),
        decreases d.plans@.len() - q,
    {
        let al = &d.plans[q].frame.allocs;
        let mut a: usize = 0;
        while a < al.len()
            invariant
                n == d.devices@.len(),
                q < d.plans@.len(),
                *al == d.plans@[q as int].frame.allocs,
                a <= al@.len(),
                forall|x: int, b: int|
                    0 <= x < q && 0 <= b < d.plans@[x].frame.allocs@.len() ==> (
                    #[trigger] d.plans@[x].frame.allocs@[b]).device < d.devices@.len(),
                forall|b: int| 0 <= b < a ==> (#[trigger] al@[b]).device < d.devices@.len(),
            decreases al@.len() - a,
        {
            *steps = steps.saturating_add(1);
            if al[a].device >= n {
                return Err((q as u64, a as u64, al[a].device));
            }
            a += 1;
        }
        q += 1;
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_ir::ids::*;

    fn aff() -> AffineData {
        AffineData {
            linear: LinearData {
                constant: 1,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        }
    }

    fn host(node: u64) -> DeviceData {
        DeviceData {
            node,
            kind: DeviceKindData::Host,
            ordinal: 0,
        }
    }

    /// Another host thread of node 0.
    fn thread(ordinal: u64) -> DeviceData {
        DeviceData {
            node: 0,
            kind: DeviceKindData::Host,
            ordinal,
        }
    }

    fn dev(node: u64, backend: &str, ordinal: u64) -> DeviceData {
        DeviceData {
            node,
            kind: DeviceKindData::Device {
                backend: backend.to_string(),
            },
            ordinal,
        }
    }

    fn launch(device: u64, peer: Option<u64>) -> LaunchData {
        LaunchData {
            kernel: 0,
            rank: 0,
            device,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer,
            args: vec![],
            comm: None,
        }
    }

    /// A deployment with `devices` and one contract of one event with `launches` and `body` body
    /// nodes.
    fn deployment(
        devices: Vec<DeviceData>,
        launches: Vec<LaunchData>,
        body: usize,
    ) -> DeploymentData {
        let k = ContractData {
            events: vec![EventData {
                launches,
                preds: vec![],
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: aff(),
            inputs: vec![],
            body: (0..body)
                .map(|_| BodyNodeData {
                    op: 0,
                    args: vec![],
                    len: aff(),
                })
                .collect(),
            outputs: vec![],
        };
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices,
            reference_graph: GraphData {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: PaddingSpecData {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![k],
            plans: vec![],
        }
    }

    fn table() -> Vec<DeviceData> {
        vec![host(0), dev(0, "hip:gfx90a", 0), dev(0, "hip:gfx90a", 1)]
    }

    fn refusal(d: &DeploymentData) -> Result<(), Refusal> {
        check_device_table(d, &mut 0)
    }

    fn failed(
        rule: Rule,
        cause: &'static str,
        contract: Option<u64>,
        values: Vec<i64>,
    ) -> Result<(), Refusal> {
        Err(Refusal::Failed {
            rule,
            cause,
            site: Site {
                contract: contract.map(ContractIx),
                ..Site::none()
            },
            values,
        })
    }

    #[test]
    fn accepted_tables() {
        // A kernel on each GPU; an upload from the host (the host's end, peer a GPU); host-built
        // work.
        assert_eq!(
            refusal(&deployment(
                table(),
                vec![launch(1, None), launch(2, None)],
                1
            )),
            Ok(())
        );
        assert_eq!(
            refusal(&deployment(table(), vec![launch(0, Some(1))], 0)),
            Ok(())
        );
        assert_eq!(
            refusal(&deployment(table(), vec![launch(0, None)], 1)),
            Ok(())
        );
        // A second host thread, before or after the GPU: a copy to its memory, and its own work
        // there.
        let threads = || vec![host(0), dev(0, "hip:gfx90a", 0), thread(1)];
        assert_eq!(
            refusal(&deployment(threads(), vec![launch(1, Some(2))], 0)),
            Ok(())
        );
        assert_eq!(
            refusal(&deployment(threads(), vec![launch(2, None)], 0)),
            Ok(())
        );
        assert_eq!(
            refusal(&deployment(
                vec![thread(1), host(0), dev(0, "hip:gfx90a", 0)],
                vec![],
                0
            )),
            Ok(())
        );
        // Two backends may share an ordinal.
        assert_eq!(
            refusal(&deployment(
                vec![host(0), dev(0, "hip:gfx90a", 0), dev(0, "cpu:x86", 0)],
                vec![],
                0
            )),
            Ok(())
        );
    }

    #[test]
    fn the_table_itself() {
        // No device at all: no node, so nothing to host.
        assert_eq!(refusal(&deployment(vec![], vec![], 0)), Ok(()));
        assert_eq!(
            refusal(&deployment(
                vec![host(0), dev(0, "hip:gfx90a", 0), dev(0, "hip:gfx90a", 0)],
                vec![],
                0
            )),
            failed(Rule::Devices, duplicate_id(), None, vec![1, 2])
        );
        // Two rows for one host thread: one real byte would have two names.
        assert_eq!(
            refusal(&deployment(
                vec![host(0), dev(0, "hip:gfx90a", 0), thread(0)],
                vec![],
                0
            )),
            failed(Rule::Devices, duplicate_id(), None, vec![0, 2])
        );
        assert_eq!(
            refusal(&deployment(vec![dev(0, "hip:gfx90a", 0)], vec![], 0)),
            failed(Rule::Devices, no_host(), None, vec![])
        );
        assert_eq!(
            refusal(&deployment(vec![host(0), host(1)], vec![], 0)),
            Err(Refusal::Unsupported(more_than_one_node()))
        );
        let big: Vec<DeviceData> = (0..(DEVICE_CAP as u64 + 1))
            .map(|i| dev(0, "hip:gfx90a", i))
            .collect();
        assert_eq!(
            refusal(&deployment(big, vec![], 0)),
            failed(
                Rule::InputBounds,
                too_many_devices(),
                None,
                vec![DEVICE_CAP as i64 + 1]
            )
        );
    }

    #[test]
    fn launches_against_the_table() {
        assert_eq!(
            refusal(&deployment(table(), vec![launch(3, None)], 1)),
            failed(Rule::Devices, unlisted_device(), Some(0), vec![0, 0, 3])
        );
        assert_eq!(
            refusal(&deployment(table(), vec![launch(1, Some(7))], 0)),
            failed(Rule::Devices, unlisted_peer(), Some(0), vec![0, 0, 7])
        );
        // The host beside a kernel on a GPU; a host launch with a peer in a contract with a body; a
        // host-to-host copy.
        assert_eq!(
            refusal(&deployment(
                table(),
                vec![launch(0, None), launch(1, None)],
                1
            )),
            Err(Refusal::Unsupported(mixed_launches()))
        );
        let mut with_thread = table();
        with_thread.push(thread(1));
        assert_eq!(
            refusal(&deployment(
                with_thread,
                vec![launch(3, None), launch(1, None)],
                1
            )),
            Err(Refusal::Unsupported(mixed_launches()))
        );
        assert_eq!(
            refusal(&deployment(
                table(),
                vec![launch(0, Some(1)), launch(1, None)],
                1
            )),
            Err(Refusal::Unsupported(mixed_launches()))
        );
        assert_eq!(
            refusal(&deployment(
                table(),
                vec![launch(0, Some(0)), launch(1, None)],
                0
            )),
            Err(Refusal::Unsupported(mixed_launches()))
        );
    }

    #[test]
    fn steps_are_bounded_by_the_cap() {
        let mut steps = 0u64;
        let d = deployment(
            (0..64)
                .map(|i| dev(0, "hip:gfx90a", i))
                .chain([host(0)])
                .collect(),
            vec![],
            0,
        );
        assert_eq!(check_device_table(&d, &mut steps), Ok(()));
        assert!(steps <= 65 * 65 + 2 * 65 + 1, "steps {steps}");
    }
}

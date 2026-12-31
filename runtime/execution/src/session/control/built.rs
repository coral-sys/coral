//! **A record's work list is its plan's** (`lemma_built`): the session's statement `built`, from
//! what the one builder of work lists shows (`works_right`), the list of the plan's events
//! (`events_match`), the map of the devices' rows (`indices_right`) and the startup check of the
//! host units.
//!
//! The plan's copy check (`copies_ok`) gives what a copy writes and which copies are uploads: a
//! copy writes exactly its destination (`lemma_copy_writes`), and an upload is one in the core's
//! sense, while a readback is not (`lemma_copy_direction`).
#[cfg(verus_keep_ghost)]
use super::record_works::*;
use super::record_works::InvocationParts;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::host_units_ok;
use coral_runtime_runner::host_units::{HostUnits, PlanRead};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::copy_ranges::copies;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::event_work::{copy_at, maps_owner, work_right, SessionInput};
use coral_runtime_runner::runner::event_work::SideIndices;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_launches_on_range;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::listed::{
    launches_den, lemma_every_launch_listed, lemma_host_buffer, lemma_listed_copy,
    lemma_listed_event, lemma_listed_work,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::{
    event_data, events_match, host_buffer, lemma_event_parts, pairs_ok, owner_device_id,
    Doing as PlanDoing, PlanEvent, UploadFrom,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::unit_reads_copied_block;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    lemma_item_parts, occurrence, owner_id, Doing, EventWork, LogOwner,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::side_indices::{device_ids, host_ids, ids_mapped, indices_right};
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::names_range;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::peer_writes::{
    lemma_peer_one_event, lemma_peer_one_write, lemma_peer_writes_named,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, DeploymentData, EventData, FrameData, LaunchData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::lemma_contract_den;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    copies_carry_on, copy_sent, frame_args, is_device, pack_denotation, packs, DevRange, PackIn,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel, InvocationFrame};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_device, contract_of, is_host, launched_on, plan_unit, writes_apart, Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{views_write_bytes, AtomicEvent, ContractId, Launch};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, BufferId, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    comm_at, event_of, is_upload, launches_on, parts, received, EventRef, SlotWord,
    slot_words_valid,
};
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- When the events are the plan's
/// The call on device `dev` that copies `from` to `to` is what the launches `ls` say at the
/// arguments `args`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn copy_right<B: Backend>(
    ls: Seq<Launch>,
    dev: DeviceId,
    args: Args,
    from: DevRange,
    to: DevRange,
) -> bool {
    &&& from.len() == to.len()
    &&& forall|m: Mem| #[trigger]
        packs(ls, dev, args, m, seq![copy_sent(B::copy_code(), seq![(from, to)])])
}

/// Event `e` writes exactly the bytes of `to`, in every memory that it may start from.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn writes_all(e: AtomicEvent, args: Args, to: DevRange) -> bool {
    forall|m: Mem| #[trigger] views_write_bytes(m, args, e.writes) == to.addrs()
}

/// **Item `i` of record `k`'s work list is an event of its plan**, where `r` is the run with the
/// record. Its row is one of the event's devices, and its work is what the event's launches say at
/// the record's arguments. A launch item has the event's whole list of launches, from which the
/// call packs those of its device.
///
/// A copy from the host to a device is an `Upload`, from the slot that the item it names filled, or
/// a `RestoreCopy` of one byte or more, from a kept slot. Every copy writes exactly what the event
/// writes.
///
/// Of a host item it says only that its unit has the contract of the plan's unit. That it is the
/// very unit that the opened plan lists is `unit_named` in `planned.rs`.
#[verifier::opaque]
pub open spec fn built_item<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
    i: int,
) -> bool {
    let w = ws[i];
    let at = occurrence(k, w);
    let st = r.invocations[k as int];
    let (u, e) = (w.unit as int, event_of(d, r, at));
    let dev = owner_id(s, w.owner);
    &&& u < d.plans[st.plan as int].units.len() && d.contracts.contains_key(
        plan_unit(d, st.plan, u).contract,
    )
    &&& w.local < contract_of(d, st.plan, u).events.len() && parts(d, r, at).contains(dev)
    &&& is_upload(d, r, at) == (w.work is Upload || w.work is RestoreCopy)
    &&& match w.work {
        Doing::Launch(ls) => ls@.map_values(|x: LaunchData| x.den()) == e.launches,
        Doing::Upload { dst, fill } => fill < ws.len() && (
        ws[fill as int].work matches Doing::Host { dst: slot, .. } && copy_right::<B>(
            e.launches,
            dev,
            st.args,
            slot,
            dst,
        )) && writes_all(e, st.args, dst),
        Doing::Read { src, dst } | Doing::Keep { src, dst } => copy_right::<B>(
            e.launches,
            dev,
            st.args,
            src,
            dst,
        ) && writes_all(e, st.args, dst),
        Doing::RestoreCopy { src, dst } => copy_right::<B>(e.launches, dev, st.args, src, dst)
            && writes_all(e, st.args, dst) && src.len() > 0,
        Doing::Host { unit, .. } => unit < host.1.len() && host.0.contract(host.1[unit as int])
            == contract_of(d, st.plan, u),
    }
}

/// Some item of owner `owner` is event `j` of unit `u`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn has_item(ws: Seq<EventWork>, u: int, j: int, owner: LogOwner) -> bool {
    exists|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).unit == u && ws[i].local == j && ws[i].owner
            == owner
}

/// **Record `k` is its plan's**, in the run `r` that has it. Its arguments fit the plan's frame,
/// each item is an event of the plan on one of its devices, and every event of the plan has an item
/// on each device and host where it launches. The host's reads of exit facts have none,
/// since they come after the record. (That the units in the world have as many events as the plan's
/// is a premise about the world, the last clause of `invocation_args_ok`: the engine cannot show
/// it.)
#[verifier::opaque]
pub open spec fn built<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
) -> bool {
    let st = r.invocations[k as int];
    &&& k < r.invocations.len() && st.plan < d.plans.len() && args_ok(d, st.plan, st.args)
        && writes_apart(d, st.plan, st.args)
    &&& forall|i: int| 0 <= i < ws.len() ==> #[trigger] built_item(d, r, s, host, k, ws, i)
    &&& forall|x: int, u: int, j: int|
        0 <= x < s.devices().len() && 0 <= u < d.plans[st.plan as int].units.len() && 0 <= j
            < contract_of(d, st.plan, u).events.len() && launched_on(
            contract_of(d, st.plan, u).events[j],
            (#[trigger] s.devices()[x]).view().device,
        ) ==> #[trigger] has_item(ws, u, j, LogOwner::Device(x as usize))
    &&& forall|x: int, u: int, j: int|
        0 <= x < s.hosts().len() && 0 <= u < d.plans[st.plan as int].units.len() && 0 <= j
            < contract_of(d, st.plan, u).events.len() && launched_on(
            contract_of(d, st.plan, u).events[j],
            (#[trigger] s.hosts()[x]).host(),
        ) && !unit_reads_copied_block(d, st.plan, u, s.hosts()[x].host()) ==> #[trigger] has_item(
            ws,
            u,
            j,
            LogOwner::Host(x as usize),
        )
}

/// **`built_item`, from its clauses**, for a proof in another crate.
pub proof fn lemma_built_item_of<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        ({
            let w = ws[i];
            let at = occurrence(k, ws[i]);
            let st = r.invocations[k as int];
            let u = w.unit as int;
            let e = event_of(d, r, at);
            let dev = owner_id(s, w.owner);
            &&& u < d.plans[st.plan as int].units.len() && d.contracts.contains_key(
                plan_unit(d, st.plan, u).contract,
            )
            &&& w.local < contract_of(d, st.plan, u).events.len() && parts(d, r, at).contains(dev)
            &&& is_upload(d, r, at) == (w.work is Upload || w.work is RestoreCopy)
            &&& match w.work {
                Doing::Launch(ls) => ls@.map_values(|x: LaunchData| x.den()) == e.launches,
                Doing::Upload { dst, fill } => {
                    &&& fill < ws.len() && ws[fill as int].work is Host
                        && ws[fill as int].work->Host_dst.len() == dst.len()
                    &&& forall|m: Mem| #[trigger]
                        packs(
                            e.launches,
                            dev,
                            st.args,
                            m,
                            seq![
                                copy_sent(
                                    B::copy_code(),
                                    seq![(ws[fill as int].work->Host_dst, dst)],
                                ),
                            ],
                        )
                    &&& forall|m: Mem| #[trigger]
                        views_write_bytes(m, st.args, e.writes) == dst.addrs()
                },
                Doing::Read { src, dst } => {
                    &&& src.len() == dst.len()
                    &&& forall|m: Mem| #[trigger]
                        packs(
                            e.launches,
                            dev,
                            st.args,
                            m,
                            seq![copy_sent(B::copy_code(), seq![(src, dst)])],
                        )
                    &&& forall|m: Mem| #[trigger]
                        views_write_bytes(m, st.args, e.writes) == dst.addrs()
                },
                Doing::Keep { src, dst } => {
                    &&& src.len() == dst.len()
                    &&& forall|m: Mem| #[trigger]
                        packs(
                            e.launches,
                            dev,
                            st.args,
                            m,
                            seq![copy_sent(B::copy_code(), seq![(src, dst)])],
                        )
                    &&& forall|m: Mem| #[trigger]
                        views_write_bytes(m, st.args, e.writes) == dst.addrs()
                },
                Doing::RestoreCopy { src, dst } => {
                    &&& src.len() == dst.len() && src.len() > 0
                    &&& forall|m: Mem| #[trigger]
                        packs(
                            e.launches,
                            dev,
                            st.args,
                            m,
                            seq![copy_sent(B::copy_code(), seq![(src, dst)])],
                        )
                    &&& forall|m: Mem| #[trigger]
                        views_write_bytes(m, st.args, e.writes) == dst.addrs()
                },
                Doing::Host { unit, .. } => unit < host.1.len() && host.0.contract(
                    host.1[unit as int],
                ) == contract_of(d, st.plan, u),
            }
        }),
    ensures
        built_item::<B, K>(d, r, s, host, k, ws, i),
{
    reveal(built_item);
    let w = ws[i];
    let st = r.invocations[k as int];
    let e = event_of(d, r, occurrence(k, w));
    let dev = owner_id(s, w.owner);
    match w.work {
        Doing::Launch(ls) => {
            assert(ls@.map_values(|x: LaunchData| x.den()) == e.launches);
        },
        Doing::Upload { dst, fill } => {
            match ws[fill as int].work {
                Doing::Host { dst: slot, .. } => {
                    assert(copy_right::<B>(e.launches, dev, st.args, slot, dst));
                },
                _ => {},
            }
            assert(writes_all(e, st.args, dst));
        },
        Doing::Read { src, dst } => {
            assert(copy_right::<B>(e.launches, dev, st.args, src, dst));
            assert(writes_all(e, st.args, dst));
        },
        Doing::Keep { src, dst } => {
            assert(copy_right::<B>(e.launches, dev, st.args, src, dst));
            assert(writes_all(e, st.args, dst));
        },
        Doing::RestoreCopy { src, dst } => {
            assert(copy_right::<B>(e.launches, dev, st.args, src, dst));
            assert(writes_all(e, st.args, dst));
        },
        Doing::Host { .. } => {},
    }
}

/// **`built`, from its clauses**, for a proof in another crate.
pub proof fn lemma_built_of<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
)
    requires
        ({
            let p = r.invocations[k as int].plan;
            let a = r.invocations[k as int].args;
            &&& k < r.invocations.len() && p < d.plans.len() && args_ok(d, p, a) && writes_apart(
                d,
                p,
                a,
            )
            &&& forall|i: int|
                0 <= i < ws.len() ==> #[trigger] built_item::<B, K>(d, r, s, host, k, ws, i)
            &&& forall|y: int, u: int, j: int|
                0 <= y < s.devices().len() && 0 <= u < d.plans[p as int].units.len() && 0 <= j
                    < contract_of(d, p, u).events.len() && #[trigger] launched_on(
                    contract_of(d, p, u).events[j],
                    (#[trigger] s.devices()[y]).view().device,
                ) ==> exists|i: int|
                    0 <= i < ws.len() && (#[trigger] ws[i]).unit == u && ws[i].local == j
                        && ws[i].owner == LogOwner::Device(y as usize)
            &&& forall|y: int, u: int, j: int|
                0 <= y < s.hosts().len() && 0 <= u < d.plans[p as int].units.len() && 0 <= j
                    < contract_of(d, p, u).events.len() && #[trigger] launched_on(
                    contract_of(d, p, u).events[j],
                    (#[trigger] s.hosts()[y]).host(),
                ) && !unit_reads_copied_block(d, p, u, s.hosts()[y].host()) ==> exists|i: int|
                    0 <= i < ws.len() && (#[trigger] ws[i]).unit == u && ws[i].local == j
                        && ws[i].owner == LogOwner::Host(y as usize)
        }),
    ensures
        built::<B, K>(d, r, s, host, k, ws),
{
    reveal(built);
}

/// The host's read `at`, whose code is `code`, is the plan's: the one event of its unit, which
/// reads an exit fact on host `h`.
// verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>, as `read_sent` takes it
#[verifier::opaque]
pub(crate) open spec fn read_right(
    d: Deployment,
    r: Run,
    at: EventRef,
    h: DeviceId,
    code: Seq<u8>,
) -> bool {
    let p = r.invocations[at.step as int].plan;
    let e = event_of(d, r, at);
    &&& at.unit < d.plans[p as int].units.len() && d.contracts.contains_key(
        plan_unit(d, p, at.unit as int).contract,
    )
    &&& at.local == 0 && contract_of(d, p, at.unit as int).events.len() == 1
    &&& e.launches.len() == 1 && e.launches[0].device == h && unit_reads_copied_block(
        d,
        p,
        at.unit as int,
        h,
    )
    &&& forall|m: Mem| #[trigger]
        packs(e.launches, h, r.invocations[at.step as int].args, m, read_sent(code))
}

/// A record and what it was built from: the run with the record, the record's number, the sides,
/// the kernel with its host units, the parts, the frame with the row map, and the units that read
/// exit facts.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
pub(crate) ghost struct BuiltFrom<'g, 'a, B: Backend, K: HostKernel<B>> {
    /// The run that has the record.
    pub(crate) r: Run,
    /// The invocation's number.
    pub(crate) invocation: nat,
    /// The sides.
    pub(crate) sides: Sides<B>,
    /// The host kernel.
    pub(crate) kern: K,
    /// The session's list of host units, of every plan.
    pub(crate) host_units: Seq<K::Unit>,
    /// The plan's host units on the host that fills.
    pub(crate) plan_host_units: HostUnits<K::Unit>,
    /// What the work list was made from.
    pub(crate) parts: InvocationParts<'g, 'a>,
    /// The final frame, and the sides' rows by device index.
    pub(crate) frame_and_log_owners: (InvocationFrame, SideIndices),
    /// The units that read an exit fact, which have no item.
    pub(crate) exit_reads: Seq<PlanRead>,
}

impl<'g, 'a, B: Backend, K: HostKernel<B>> BuiltFrom<'g, 'a, B, K> {
    /// The deployment.
    pub(crate) open spec fn d(self) -> Deployment {
        self.parts.deployment.den()
    }

    /// The kernel and its units, as `built` reads them.
    pub(crate) open spec fn host(self) -> (K, Seq<K::Unit>) {
        (self.kern, self.host_units)
    }
}

/// The sides' devices are devices of the deployment whose copies carry the backend's code, and the
/// sides' hosts are its hosts. A `usize` can index both lists (`Sides`' invariant).
#[verifier::opaque]
pub(crate) open spec fn sides_listed<B: Backend>(d: Deployment, s: Sides<B>) -> bool {
    &&& forall|i: int|
        0 <= i < s.devices().len() ==> is_device(d, (#[trigger] s.devices()[i]).view().device)
            && copies_carry_on(d, s.devices()[i].view().device, B::copy_code())
    &&& forall|i: int|
        0 <= i < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[i]).host())
    &&& s.devices().len() <= usize::MAX && s.hosts().len() <= usize::MAX
}

/// Each unit that `xs` lists runs only as the host's read of an exit fact.
#[verifier::opaque]
pub(crate) open spec fn exits_listed(d: Deployment, q: nat, xs: Seq<PlanRead>) -> bool {
    forall|n: int, j: int, dev: DeviceId|
        #![trigger xs[n], launched_on(contract_of(d, q, xs[n].0 as int).events[j], dev)]
        0 <= n < xs.len() && 0 <= j < contract_of(d, q, xs[n].0 as int).events.len() && launched_on(
            contract_of(d, q, xs[n].0 as int).events[j],
            dev,
        ) ==> is_host(d.devices, dev) && unit_reads_copied_block(d, q, xs[n].0 as int, dev)
}

/// What the builder, verified startup and the session's list give for a record.
#[verifier::opaque]
pub(crate) open spec fn built_from<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
) -> bool {
    let (q, st) = (c.parts.plan as int, c.r.invocations[c.invocation as int]);
    &&& c.parts.plan < c.parts.deployment.plans@.len() && input_bounds_ok(*c.parts.deployment)
        && c.invocation < c.r.invocations.len() && st.plan == q && st.args == frame_args(
        c.frame_and_log_owners.0,
    )
    &&& events_match(*c.parts.deployment, q, c.exit_reads, c.parts.events.events@) && pairs_ok(
        c.parts.events.events@,
    ) && works_right::<B, K>(c.host(), c.plan_host_units, c.parts, c.frame_and_log_owners, ws)
    &&& indices_right(c.frame_and_log_owners.1, c.sides) && sides_listed(c.d(), c.sides)
        && exits_listed(c.d(), q as nat, c.exit_reads)
    &&& host_units_ok::<B, K>(c.plan_host_units, c.kern) && c.plan_host_units.deployment() == c.d()
        && c.plan_host_units.plan() == q as nat
    &&& copies_ok(*c.parts.deployment)
}

/// **`sides_listed` holds**, from the invariant of the sides, the opened devices and the opened
/// hosts.
pub(crate) proof fn lemma_sides_listed<B: Backend>(d: Deployment, s: Sides<B>)
    requires
        s.inv(),
        forall|i: int|
            0 <= i < s.devices().len() ==> is_device(d, (#[trigger] s.devices()[i]).view().device)
                && copies_carry_on(d, s.devices()[i].view().device, B::copy_code()),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
    ensures
        sides_listed(d, s),
{
    s.lemma_owners_fit();
    reveal(sides_listed);
}

/// The row map takes a plan event's device to the sides' row of that device.
proof fn lemma_mapped_row<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
    ensures
        owner_id(c.sides, ws[i].owner) == DeviceId(
            owner_device_id(c.parts.events.events@[i].owner) as nat,
        ),
{
    reveal(built_from);
    reveal(work_right);
    reveal(maps_owner);
    reveal(indices_right);
    reveal(ids_mapped);
    reveal(sides_listed);
    lemma_item_parts(c.sides, c.invocation, ws[i]);
    let p = c.parts.events.events@[i];
    lemma_event_parts(
        *c.parts.deployment,
        c.parts.plan as int,
        p.unit as int,
        p.local as int,
        p.owner,
    );
    let x = owner_device_id(p.owner);
    assert(c.d().devices.len() == c.parts.deployment.devices@.len()
        && c.parts.deployment.devices@.len() == c.parts.deployment.devices.len());
    match ws[i].owner {
        LogOwner::Device(t) => {
            assert(c.frame_and_log_owners.1.devices@[x as int] == Some(t));
            assert(device_ids(c.sides)[t as int] == x);
            assert(is_device(c.d(), c.sides.devices()[t as int].view().device));
        },
        LogOwner::Host(t) => {
            assert(c.frame_and_log_owners.1.hosts@[x as int] == Some(t));
            assert(host_ids(c.sides)[t as int] == x);
            assert(is_host(c.d().devices, c.sides.hosts()[t as int].host()));
        },
    }
}

/// A copy at the record's frame is what the event's launches say, if the copies of its device carry
/// the backend's code.
proof fn lemma_copy_right<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    x: u64,
    src: DevRange,
    dst: DevRange,
)
    requires
        built_from(c, ws),
        0 <= i < c.parts.events.events@.len(),
        ({
            let p = c.parts.events.events@[i];
            let e = event_data(
                *c.parts.deployment,
                c.parts.plan as int,
                p.unit as int,
                p.local as int,
            );
            copy_at(e, c.frame_and_log_owners.0, x, src, dst) && forall|l: int|
                0 <= l < e.launches@.len() ==> (#[trigger] e.launches@[l]).peer is Some
                    && e.launches@[l].device == x
        }),
        copies_carry_on(c.d(), DeviceId(x as nat), B::copy_code()),
    ensures
        ({
            let p = c.parts.events.events@[i];
            copy_right::<B>(
                contract_of(
                    c.d(),
                    c.parts.plan as nat,
                    p.unit as int,
                ).events[p.local as int].launches,
                DeviceId(x as nat),
                frame_args(c.frame_and_log_owners.0),
                src,
                dst,
            )
        }),
{
    reveal(built_from);
    let p = c.parts.events.events@[i];
    let e = event_data(*c.parts.deployment, c.parts.plan as int, p.unit as int, p.local as int);
    lemma_listed_event(
        *c.parts.deployment,
        c.parts.plan as int,
        c.exit_reads,
        c.parts.events.events@,
        i,
    );
    lemma_event_den(e);
    reveal(copy_at);
    reveal(copies);
    let pk = choose|pk: PackIn|
        pk.launches@ == e.launches@ && *pk.frame == c.frame_and_log_owners.0 && #[trigger] copies(
            pk,
            DeviceId(x as nat),
            src,
            dst,
        );
    let ls = e.den().launches;
    assert(ls =~= pk.launches@.map_values(|l: LaunchData| l.den()));
    let on = launches_on(ls, DeviceId(x as nat));
    assert(on.len() == 1);
    lemma_launches_on_range(ls, DeviceId(x as nat));
    let l = on[0];
    lemma_launch_den(e.launches@[l]);
    let id = plan_unit(c.d(), c.parts.plan as nat, p.unit as int).contract;
    assert(ls[l] == c.d().contracts[id].events[p.local as int].launches[l]);
    assert(ls[l].peer is Some);
    reveal(copies_carry_on);
    assert(c.d().contracts[id].events[p.local as int].launches[l].digest == B::copy_code());
    let (dev, args) = (DeviceId(x as nat), frame_args(c.frame_and_log_owners.0));
    assert forall|m: Mem| #[trigger]
        packs(ls, dev, args, m, seq![copy_sent(B::copy_code(), seq![(src, dst)])]) by {
        let (ls2, args2) = pack_denotation(pk);
        assert(ls2 == ls && args2 == args);
        assert(packs(
            ls2,
            dev,
            args2,
            m,
            seq![copy_sent(ls2[launches_on(ls2, dev)[0]].digest, seq![(src, dst)])],
        ));
    }
}

/// The device of an item takes part in the item's event, which is an event of the plan.
proof fn lemma_item_event<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
    ensures
        ({
            let (w, p, q) = (ws[i], c.parts.events.events@[i], c.parts.plan as nat);
            &&& w.unit == p.unit && w.local == p.local
            &&& w.unit < c.d().plans[q as int].units.len() && c.d().contracts.contains_key(
                plan_unit(c.d(), q, w.unit as int).contract,
            )
            &&& w.local < contract_of(c.d(), q, w.unit as int).events.len()
            &&& event_of(c.d(), c.r, occurrence(c.invocation, w)) == contract_of(
                c.d(),
                q,
                w.unit as int,
            ).events[w.local as int]
            &&& event_of(c.d(), c.r, occurrence(c.invocation, w)) == event_data(
                *c.parts.deployment,
                q as int,
                p.unit as int,
                p.local as int,
            ).den()
            &&& owner_id(c.sides, w.owner) == DeviceId(owner_device_id(p.owner) as nat)
            &&& parts(c.d(), c.r, occurrence(c.invocation, w)).contains(owner_id(c.sides, w.owner))
        }),
{
    reveal(built_from);
    reveal(work_right);
    lemma_listed_event(
        *c.parts.deployment,
        c.parts.plan as int,
        c.exit_reads,
        c.parts.events.events@,
        i,
    );
    lemma_mapped_row(c, ws, i, e);
    lemma_item_parts(c.sides, c.invocation, ws[i]);
}

/// A launch item has its event's whole list, and is no upload.
proof fn lemma_launch_item<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
    mine: Seq<LaunchData>,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        ws[i].work matches Doing::Launch(ls) && ls@ == mine,
    ensures
        launches_den(mine) == event_of(c.d(), c.r, occurrence(c.invocation, ws[i])).launches,
        !is_upload(c.d(), c.r, occurrence(c.invocation, ws[i])),
{
    reveal(built_from);
    lemma_item_event(c, ws, i, e);
    lemma_listed_work(
        *c.parts.deployment,
        c.parts.plan as int,
        c.exit_reads,
        c.parts.events.events@,
        i,
    );
    reveal(work_right);
    let p = c.parts.events.events@[i];
    let ed = event_data(*c.parts.deployment, c.parts.plan as int, p.unit as int, p.local as int);
    let (lo, hi) = (p.doing->lo as int, p.doing->hi as int);
    let x = owner_device_id(p.owner);
    lemma_event_den(ed);
    assert(ed.den().launches =~= launches_den(ed.launches@));
    assert(mine == ed.launches@);
    reveal(is_upload);
    if ed.launches@.len() == 1 {
        lemma_launch_den(ed.launches@[0]);
        assert(ed.den().launches[0] == ed.launches@[0].den());
        if let Some(h) = ed.launches@[0].peer {
            assert(is_host(c.d().devices, DeviceId(h as nat))
                ==> c.parts.deployment.devices@[h as int].kind is Host);
        }
    }
}

/// A host item runs the kernel's unit of the plan's contract, and is no upload.
proof fn lemma_host_item<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
    unit: usize,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        extra_right::<B, K>(c.host(), c.plan_host_units, c.parts, i, c.frame_and_log_owners.0, e),
        ws[i].work matches Doing::Host { unit: n, .. } && n == unit,
    ensures
        unit < c.host_units.len(),
        c.kern.contract(c.host_units[unit as int]) == contract_of(
            c.d(),
            c.parts.plan as nat,
            ws[i].unit as int,
        ),
        !is_upload(c.d(), c.r, occurrence(c.invocation, ws[i])),
{
    reveal(built_from);
    lemma_item_event(c, ws, i, e);
    lemma_listed_event(
        *c.parts.deployment,
        c.parts.plan as int,
        c.exit_reads,
        c.parts.events.events@,
        i,
    );
    lemma_listed_work(
        *c.parts.deployment,
        c.parts.plan as int,
        c.exit_reads,
        c.parts.events.events@,
        i,
    );
    reveal(work_right);
    reveal(extra_right);
    reveal(host_units_ok);
    let p = c.parts.events.events@[i];
    let ed = event_data(*c.parts.deployment, c.parts.plan as int, p.unit as int, p.local as int);
    lemma_event_den(ed);
    lemma_launch_den(ed.launches@[0]);
    assert(ed.den().launches[0] == ed.launches@[0].den());
    reveal(is_upload);
}

/// The item copies from a GPU to the host, for the host's read or into a kept slot.
// verus-lint: allow(no-new-open-spec): two cases of one enum
pub open spec fn to_host(w: Doing) -> bool {
    w is Read || w is Keep
}

/// The call of a copy item is what the launch of its event says.
proof fn lemma_copy_item<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
    src: DevRange,
    dst: DevRange,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        match ws[i].work {
            Doing::Upload { dst: to, .. } => to == dst && (e matches SessionInput::Slot { from }
                && from == src),
            Doing::Read { src: from, dst: to }
            | Doing::Keep { src: from, dst: to }
            | Doing::RestoreCopy { src: from, dst: to } => to == dst && from == src,
            _ => false,
        },
    ensures
        copy_right::<B>(
            event_of(c.d(), c.r, occurrence(c.invocation, ws[i])).launches,
            owner_id(c.sides, ws[i].owner),
            frame_args(c.frame_and_log_owners.0),
            src,
            dst,
        ),
{
    lemma_item_event(c, ws, i, e);
    assert(events_match(
        *c.parts.deployment,
        c.parts.plan as int,
        c.exit_reads,
        c.parts.events.events@,
    )) by {
        reveal(built_from);
    }
    assert(c.parts.plan < c.parts.deployment.plans@.len()) by {
        reveal(built_from);
    }
    lemma_listed_work(
        *c.parts.deployment,
        c.parts.plan as int,
        c.exit_reads,
        c.parts.events.events@,
        i,
    );
    reveal(work_right);
    let x = owner_device_id(c.parts.events.events@[i].owner);
    assert(copies_carry_on(c.d(), DeviceId(x as nat), B::copy_code())) by {
        lemma_mapped_row(c, ws, i, e);
        lemma_item_parts(c.sides, c.invocation, ws[i]);
        reveal(built_from);
        reveal(sides_listed);
        reveal(maps_owner);
        reveal(indices_right);
        reveal(ids_mapped);
        assert(ws[i].owner matches LogOwner::Device(t) && t < c.sides.devices().len());
    }
    lemma_copy_right(c, ws, i, x, src, dst);
}

/// What the plan says of a copy item: its unit has one event, with one launch on the item's device
/// whose peer is a host, and one write of one block of a listed buffer on one of the two.
proof fn lemma_copy_shape<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        ws[i].work is Upload || ws[i].work is RestoreCopy || to_host(ws[i].work),
    ensures
        ({
            let (p, d) = (c.parts.events.events@[i], *c.parts.deployment);
            let f = d.plans@[c.parts.plan as int].frame;
            let k =
                d.contracts@[d.plans@[c.parts.plan as int].units@[p.unit as int].contract.0 as int];
            let ed = event_data(d, c.parts.plan as int, p.unit as int, p.local as int);
            let b = ed.writes@[0].cells@[0].buffer.0;
            &&& p.doing is Upload || p.doing is Read
            &&& p.doing is Read == to_host(ws[i].work)
            &&& p.unit < d.plans@[c.parts.plan as int].units@.len()
                && d.plans@[c.parts.plan as int].units@[p.unit as int].contract.0
                < d.contracts@.len()
            &&& p.local == 0 && k.events@.len() == 1 && ed == k.events@[0]
            &&& ed.launches@.len() == 1 && ed.launches@[0].device == owner_device_id(p.owner) && !(
            p.owner is Host)
            &&& ed.launches@[0].peer matches Some(h) && h < d.devices@.len()
                && d.devices@[h as int].kind is Host
            &&& ed.writes@.len() == 1 && ed.writes@[0].cells@.len() == 1
            &&& ed.den().writes.len() == 1 && ed.den().writes[0].write_units.len() == 1
                && ed.den().writes[0].write_units[0].buffer == BufferId(b as nat)
            &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len()
            &&& f.allocs@[f.buffers@[b as int].alloc as int].device == ed.launches@[0].device
                || Some(f.allocs@[f.buffers@[b as int].alloc as int].device) == ed.launches@[0].peer
        }),
{
    reveal(built_from);
    let (p, d, q) = (c.parts.events.events@[i], *c.parts.deployment, c.parts.plan as int);
    lemma_item_event(c, ws, i, e);
    lemma_listed_work(d, q, c.exit_reads, c.parts.events.events@, i);
    reveal(work_right);
    lemma_plan_den(d.plans@[q]);
    lemma_bounds_unit(d, q, p.unit as int);
    lemma_unit_contract(d, q, p.unit as int);
    lemma_event_parts(d, q, p.unit as int, p.local as int, p.owner);
    let k = d.contracts@[d.plans@[q].units@[p.unit as int].contract.0 as int];
    lemma_contract_den(k);
    lemma_copy_first(d, k, p.local as int);
    lemma_peer_one_write(d, q, p.unit as int);
}

/// A contract with a launch that names a peer has one event, with that one launch.
proof fn lemma_copy_first(d: DeploymentData, k: ContractData, j: int)
    requires
        copies_ok(d),
        d.contracts@.contains(k),
        0 <= j < k.events@.len(),
        k.events@[j].launches@.len() == 1,
        k.events@[j].launches@[0].peer is Some,
    ensures
        k.events@.len() == 1 && j == 0,
{
    let n = choose|n: int| 0 <= n < d.contracts@.len() && d.contracts@[n] == k;
    lemma_peer_one_event(d, n, j, 0);
}

/// A copy item writes exactly its destination, at every memory.
proof fn lemma_copy_writes<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
    src: DevRange,
    dst: DevRange,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        match ws[i].work {
            Doing::Upload { dst: to, .. } => to == dst && (e matches SessionInput::Slot { from }
                && from == src),
            Doing::Read { src: from, dst: to }
            | Doing::Keep { src: from, dst: to }
            | Doing::RestoreCopy { src: from, dst: to } => to == dst && from == src,
            _ => false,
        },
    ensures
        writes_all(
            event_of(c.d(), c.r, occurrence(c.invocation, ws[i])),
            frame_args(c.frame_and_log_owners.0),
            dst,
        ),
{
    lemma_copy_shape(c, ws, i, e);
    lemma_copy_item(c, ws, i, e, src, dst);
    lemma_item_event(c, ws, i, e);
    assert(src.len() == dst.len()) by {
        reveal(work_right);
        reveal(copy_at);
    }
    assert(copies_ok(*c.parts.deployment) && c.parts.plan < c.parts.deployment.plans@.len()) by {
        reveal(built_from);
    }
    let (p, d, q) = (c.parts.events.events@[i], *c.parts.deployment, c.parts.plan as int);
    let k = d.contracts@[d.plans@[q].units@[p.unit as int].contract.0 as int];
    let id = ContractId(d.plans@[q].units@[p.unit as int].contract.0 as nat);
    lemma_unit_contract(d, q, p.unit as int);
    assert(c.d().contracts.contains_key(id) && c.d().contracts[id] == k.den());
    let ed = k.events@[0];
    lemma_contract_den(k);
    lemma_event_den(ed);
    lemma_launch_den(ed.launches@[0]);
    let (ls, dev, args) = (
        ed.den().launches,
        DeviceId(owner_device_id(p.owner) as nat),
        frame_args(c.frame_and_log_owners.0),
    );
    lemma_launches_on_range(ls, dev);
    assert forall|m: Mem| #[trigger] views_write_bytes(m, args, ed.den().writes) == dst.addrs() by {
        let ss = seq![copy_sent(B::copy_code(), seq![(src, dst)])];
        assert(packs(ls, dev, args, m, ss));
        reveal(packs);
        assert(ls.len() == 1 && ss.len() == 1 && launches_on(ls, dev).len() == 1);
        assert(launches_on(ls, dev)[0] == 0);
        assert(ss[0].words == received(ls[0], args, m));
        let rs = seq![(src, dst)];
        reveal(copy_sent);
        assert(rs.len() == 1 && rs[0] == (src, dst));
        assert(ss[0].words.len() == 3);
        assert(0int % 3 == 0 && 1int % 3 == 1 && 2int % 3 == 2 && 0int / 3 == 0 && 1int / 3 == 0
            && 2int / 3 == 0);
        assert(ss[0].words[0] == ptr_word(src.addr()) && ss[0].words[1] == ptr_word(dst.addr())
            && ss[0].words[2] == SlotWord::Scalar(Some(dst.len() as int), 8));
        assert(k.den().events[0].launches[0] == ls[0]);
        assert(names_range(k, args, m, dst.addr(), dst.len() as int));
        lemma_peer_writes_named(d, id, (0, 0), args, m, (dst.addr(), dst.len()));
    }
}

/// An upload is an upload in the core's sense, and a readback is not.
proof fn lemma_copy_direction<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        ws[i].work is Upload || ws[i].work is RestoreCopy || to_host(ws[i].work),
    ensures
        is_upload(c.d(), c.r, occurrence(c.invocation, ws[i])) == !to_host(ws[i].work),
{
    lemma_copy_shape(c, ws, i, e);
    lemma_item_event(c, ws, i, e);
    lemma_item_parts(c.sides, c.invocation, ws[i]);
    reveal(built_from);
    let (p, d, q) = (c.parts.events.events@[i], *c.parts.deployment, c.parts.plan as int);
    let f = d.plans@[q].frame;
    let ed = event_data(d, q, p.unit as int, p.local as int);
    let b = ed.writes@[0].cells@[0].buffer.0;
    lemma_listed_copy(d, q, c.exit_reads, c.parts.events.events@, i);
    lemma_listed_event(d, q, c.exit_reads, c.parts.events.events@, i);
    lemma_event_den(ed);
    lemma_launch_den(ed.launches@[0]);
    lemma_plan_den(d.plans@[q]);
    let g = c.d().plans[q].frame;
    assert(buffer_device(g, BufferId(b as nat)) == DeviceId(
        f.allocs@[f.buffers@[b as int].alloc as int].device as nat,
    )) by {
        reveal(FrameData::den);
    }
    let a = f.allocs@[f.buffers@[b as int].alloc as int].device;
    assert forall|x: u64| x < d.devices@.len() implies is_host(c.d().devices, DeviceId(x as nat))
        == (#[trigger] d.devices@[x as int].kind is Host) by {
        assert(c.d().devices[x as int] == d.devices@[x as int].den());
    }
    assert(a < d.devices@.len());
    lemma_host_buffer(d, f, b);
    assert(host_buffer(d, f, b) == is_host(c.d().devices, DeviceId(a as nat)));
    assert(p.doing is Read == host_buffer(d, f, b)) by {
        if p.doing is Read {
            let (v, n) = choose|v: int, n: int|
                0 <= v < ed.writes@.len() && 0 <= n < ed.writes@[v].cells@.len() && host_buffer(
                    d,
                    f,
                    (#[trigger] ed.writes@[v].cells@[n]).buffer.0,
                );
            assert(v == 0 && n == 0);
        }
    }
    reveal(is_upload);
    let vw = ed.den().writes[0];
    assert forall|x: BufferId|
        coral_spec::execution::plan_verifier::cells_in(vw.write_units, x) implies x == BufferId(
        b as nat,
    ) by {}
    assert(coral_spec::execution::plan_verifier::cells_in(vw.write_units, BufferId(b as nat))) by {
        assert(vw.write_units[0].buffer == BufferId(b as nat));
    }
    let ev = event_of(c.d(), c.r, occurrence(c.invocation, ws[i]));
    assert(ev == ed.den() && ev.launches[0] == ed.launches@[0].den());
}

/// **Item `i` is an event of the record's plan.**
proof fn lemma_built_item<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len(),
    ensures
        built_item::<B, K>(c.d(), c.r, c.sides, c.host(), c.invocation, ws, i),
{
    let e = lemma_item_extra(c, ws, i);
    lemma_item_event(c, ws, i, e);
    let st = c.r.invocations[c.invocation as int];
    assert(st.plan == c.parts.plan && st.args == frame_args(c.frame_and_log_owners.0)) by {
        reveal(built_from);
    }
    match ws[i].work {
        Doing::Launch(ls) => {
            lemma_launch_item(c, ws, i, e, ls@);
        },
        Doing::Host { unit, .. } => {
            lemma_host_item(c, ws, i, e, unit);
        },
        Doing::Read { src, dst } | Doing::Keep { src, dst } => {
            lemma_copy_item(c, ws, i, e, src, dst);
            lemma_copy_direction(c, ws, i, e);
            lemma_copy_writes(c, ws, i, e, src, dst);
        },
        Doing::RestoreCopy { src, dst } => {
            lemma_copy_item(c, ws, i, e, src, dst);
            lemma_copy_direction(c, ws, i, e);
            lemma_copy_writes(c, ws, i, e, src, dst);
            assert(src.len() > 0) by {
                reveal(work_right);
                reveal(copy_at);
            }
        },
        Doing::Upload { dst, fill } => {
            assert(e is Slot && fill < ws.len()) by {
                reveal(work_right);
                reveal(slot_right);
            }
            lemma_copy_item(c, ws, i, e, e->Slot_from, dst);
            lemma_copy_direction(c, ws, i, e);
            lemma_copy_writes(c, ws, i, e, e->Slot_from, dst);
            reveal(slot_right);
            reveal(work_right);
        },
    }
    reveal(built_item);
}

/// What the builder gave for item `i`.
proof fn lemma_item_extra<'g, 'a, B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<'g, 'a, B, K>,
    ws: Seq<EventWork<'a>>,
    i: int,
) -> (e: SessionInput<'a>)
    requires
        built_from(c, ws),
        0 <= i < ws.len(),
    ensures
        ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        extra_right::<B, K>(c.host(), c.plan_host_units, c.parts, i, c.frame_and_log_owners.0, e),
        slot_right(c.parts, i, ws, e),
{
    reveal(built_from);
    reveal(works_right);
    assert(item_right::<B, K>(c.host(), c.plan_host_units, c.parts, i, c.frame_and_log_owners, ws));
    reveal(item_right);
    choose|e: SessionInput| #[trigger]
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ) && extra_right::<B, K>(
            c.host(),
            c.plan_host_units,
            c.parts,
            i,
            c.frame_and_log_owners.0,
            e,
        ) && slot_right(c.parts, i, ws, e)
}

/// Every launch of the plan on a row of the sides has an item there, except the host's reads of
/// exit facts.
proof fn lemma_has_item<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    uj: (int, int),
    owner: LogOwner,
)
    requires
        built_from(c, ws),
        match owner {
            LogOwner::Device(t) => t < c.sides.devices().len(),
            LogOwner::Host(t) => t < c.sides.hosts().len(),
        },
        0 <= uj.0 < c.d().plans[c.parts.plan as int].units.len(),
        0 <= uj.1 < contract_of(c.d(), c.parts.plan as nat, uj.0).events.len(),
        launched_on(
            contract_of(c.d(), c.parts.plan as nat, uj.0).events[uj.1],
            owner_id(c.sides, owner),
        ),
        owner is Host ==> !unit_reads_copied_block(
            c.d(),
            c.parts.plan as nat,
            uj.0,
            owner_id(c.sides, owner),
        ),
    ensures
        has_item(ws, uj.0, uj.1, owner),
{
    reveal(built_from);
    reveal(sides_listed);
    reveal(indices_right);
    reveal(ids_mapped);
    let (d, q, pe) = (*c.parts.deployment, c.parts.plan as int, c.parts.events.events@);
    let w0 = EventWork {
        unit: 0,
        local: 0,
        owner,
        work: Doing::Launch(arbitrary()),
        after: arbitrary(),
    };
    lemma_item_parts(c.sides, c.invocation, w0);
    let dev = owner_id(c.sides, owner);
    let x = dev.0 as u64;
    assert(dev.0 < d.devices@.len() && d.devices@.len() == d.devices.len());
    lemma_plan_den(d.plans@[q]);
    lemma_bounds_unit(d, q, uj.0);
    assert forall|n: int| 0 <= n < c.exit_reads.len() implies (#[trigger] c.exit_reads[n]).0
        != uj.0 by {
        if c.exit_reads[n].0 == uj.0 {
            reveal(exits_listed);
            assert(launched_on(
                contract_of(c.d(), q as nat, c.exit_reads[n].0 as int).events[uj.1],
                dev,
            ));
        }
    }
    let i = lemma_every_launch_listed(d, q, c.exit_reads, pe, uj, x);
    reveal(works_right);
    let e = lemma_item_extra(c, ws, i);
    lemma_listed_event(d, q, c.exit_reads, pe, i);
    lemma_event_parts(d, q, uj.0, uj.1, pe[i].owner);
    reveal(work_right);
    reveal(maps_owner);
    match owner {
        LogOwner::Device(t) => {
            assert(device_ids(c.sides)[t as int] == x);
        },
        LogOwner::Host(t) => {
            assert(host_ids(c.sides)[t as int] == x);
        },
    }
    assert(ws[i].owner == owner);
}

/// **The record is its plan's**: each item is an event of the plan on one of its rows, and every
/// event of the plan has its items, given that the record's arguments fit the plan's frame.
pub(crate) proof fn lemma_built<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
)
    requires
        built_from(c, ws),
        args_ok(c.d(), c.parts.plan as nat, frame_args(c.frame_and_log_owners.0)),
        writes_apart(c.d(), c.parts.plan as nat, frame_args(c.frame_and_log_owners.0)),
    ensures
        built::<B, K>(c.d(), c.r, c.sides, c.host(), c.invocation, ws),
{
    let st = c.r.invocations[c.invocation as int];
    assert(c.invocation < c.r.invocations.len() && st.plan == c.parts.plan && st.args == frame_args(
        c.frame_and_log_owners.0,
    ) && st.plan < c.d().plans.len()) by {
        reveal(built_from);
    }
    assert forall|i: int| 0 <= i < ws.len() implies #[trigger] built_item::<B, K>(
        c.d(),
        c.r,
        c.sides,
        c.host(),
        c.invocation,
        ws,
        i,
    ) by {
        lemma_built_item(c, ws, i);
    }
    assert(c.sides.devices().len() <= usize::MAX && c.sides.hosts().len() <= usize::MAX) by {
        reveal(built_from);
        reveal(sides_listed);
    }
    assert forall|x: int, u: int, j: int|
        0 <= x < c.sides.devices().len() && 0 <= u < c.d().plans[st.plan as int].units.len() && 0
            <= j < contract_of(c.d(), st.plan, u).events.len() && launched_on(
            contract_of(c.d(), st.plan, u).events[j],
            (#[trigger] c.sides.devices()[x]).view().device,
        ) implies #[trigger] has_item(ws, u, j, LogOwner::Device(x as usize)) by {
        lemma_item_parts(
            c.sides,
            c.invocation,
            EventWork {
                unit: 0,
                local: 0,
                owner: LogOwner::Device(x as usize),
                work: Doing::Launch(arbitrary()),
                after: arbitrary(),
            },
        );
        lemma_has_item(c, ws, (u, j), LogOwner::Device(x as usize));
    }
    assert forall|x: int, u: int, j: int|
        0 <= x < c.sides.hosts().len() && 0 <= u < c.d().plans[st.plan as int].units.len() && 0 <= j
            < contract_of(c.d(), st.plan, u).events.len() && launched_on(
            contract_of(c.d(), st.plan, u).events[j],
            (#[trigger] c.sides.hosts()[x]).host(),
        ) && !unit_reads_copied_block(
            c.d(),
            st.plan,
            u,
            c.sides.hosts()[x].host(),
        ) implies #[trigger] has_item(ws, u, j, LogOwner::Host(x as usize)) by {
        lemma_item_parts(
            c.sides,
            c.invocation,
            EventWork {
                unit: 0,
                local: 0,
                owner: LogOwner::Host(x as usize),
                work: Doing::Launch(arbitrary()),
                after: arbitrary(),
            },
        );
        lemma_has_item(c, ws, (u, j), LogOwner::Host(x as usize));
    }
    reveal(built);
}

/// **The host's read is the plan's**: a unit that reads an outbox (the plan verifier's
/// `host_read_unit`) has one launch, on the host, whose call is its code alone.
pub(crate) proof fn lemma_read_right(
    d: Deployment,
    r: Run,
    at: EventRef,
    h: DeviceId,
    code: Seq<u8>,
)
    requires
        at.step < r.invocations.len(),
        at.local == 0,
        unit_reads_copied_block(d, r.invocations[at.step as int].plan, at.unit as int, h),
        d.contracts.contains_key(
            plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
        ),
        event_of(d, r, at).launches.len() > 0 ==> event_of(d, r, at).launches[0].digest == code,
    ensures
        read_right(d, r, at, h, code),
{
    let p = r.invocations[at.step as int].plan;
    reveal(unit_reads_copied_block);
    reveal(host_read_unit);
    let ls = event_of(d, r, at).launches;
    let args = r.invocations[at.step as int].args;
    assert(ls.len() == 1 && ls[0].device == h);
    assert(launches_on(ls, h) =~= seq![0int]) by {
        let s = Seq::new(ls.len(), |i: int| i);
        let on = |i: int| ls[i].device == h;
        reveal_with_fuel(Seq::filter, 2);
        assert(s.drop_last() =~= Seq::<int>::empty());
        assert(s.last() == 0 && on(0));
        assert(s.filter(on) =~= seq![0int]);
    }
    assert forall|m: Mem| #[trigger] packs(ls, h, args, m, read_sent(code)) by {
        reveal(packs);
        let s = read_sent(code)[0];
        reveal(received);
        reveal(slot_words_valid);
        assert(received(ls[0], args, m) =~= Seq::<SlotWord>::empty());
        assert(launches_on(ls, h)[0] == 0 && s.code == ls[0].digest && s.comm == comm_at(ls, 0));
    }
    reveal(read_right);
}

/// Item `i` in another run whose record `k` has the same plan and arguments. The item says nothing
/// of the record's units, which the session's own run leaves out.
proof fn lemma_item_run<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    rs: (Run, Run),
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        built_item::<B, K>(d, rs.0, s, host, k, ws, i),
        rs.1.invocations[k as int].plan == rs.0.invocations[k as int].plan,
        rs.1.invocations[k as int].args == rs.0.invocations[k as int].args,
    ensures
        built_item::<B, K>(d, rs.1, s, host, k, ws, i),
{
    reveal(built_item);
    reveal(is_upload);
    lemma_item_parts(s, k, ws[i]);
    let at = occurrence(k, ws[i]);
    assert(event_of(d, rs.0, at) == event_of(d, rs.1, at));
    assert(parts(d, rs.0, at) =~= parts(d, rs.1, at));
}

/// **`built` holds of every run whose record `k` has the same plan and arguments**, so also of the
/// run that includes what the world did.
pub(crate) proof fn lemma_built_run<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    rs: (Run, Run),
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
)
    requires
        built::<B, K>(d, rs.0, s, host, k, ws),
        k < rs.1.invocations.len(),
        rs.1.invocations[k as int].plan == rs.0.invocations[k as int].plan,
        rs.1.invocations[k as int].args == rs.0.invocations[k as int].args,
    ensures
        built::<B, K>(d, rs.1, s, host, k, ws),
{
    reveal(built);
    assert forall|i: int| 0 <= i < ws.len() implies #[trigger] built_item::<B, K>(
        d,
        rs.1,
        s,
        host,
        k,
        ws,
        i,
    ) by {
        assert(built_item::<B, K>(d, rs.0, s, host, k, ws, i));
        lemma_item_run(d, rs, s, host, k, ws, i);
    }
}

/// `read_right` holds of every run whose record has the same plan and arguments.
pub(crate) proof fn lemma_read_run(
    d: Deployment,
    rs: (Run, Run),
    at: EventRef,
    h: DeviceId,
    code: Seq<u8>,
)
    requires
        read_right(d, rs.0, at, h, code),
        rs.1.invocations[at.step as int].plan == rs.0.invocations[at.step as int].plan,
        rs.1.invocations[at.step as int].args == rs.0.invocations[at.step as int].args,
    ensures
        read_right(d, rs.1, at, h, code),
{
    reveal(read_right);
    assert(event_of(d, rs.0, at) == event_of(d, rs.1, at));
}

} // verus!

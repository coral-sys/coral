//! **From the opened handles to a path's sides** ([`build_sides_with_memory`]). The arena takes
//! every handle and side of the session, gives all memory of the path, and freezes. Then the sides
//! are made, with nothing submitted to them. A refusal here comes before the sides exist: the arena
//! closes the handles and reports the result.
use super::host_cache::{append_pinned_lengths, HostCacheKind};
use super::host_cache_slots_made::{make_host_cache_slots, HostCacheMemory};
use super::host_cache_slot_order::{order_of, HostCacheSlotOrder};
use super::memory::{allocate_memory, pinned_lens, Memory, NoMemory};
use super::refusal::PathRefused;
use super::sizes::SlotNeed;
use crate::session::homes::AllocationRange;
use crate::session::path::place::AllocationRangeRequest;
use coral_runtime_runner::runner::record::between::ask_handles_match_deployment;
use coral_runtime_runner::runner::record::TransferSlots;
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::arena::{Frozen, StartupArena};
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::open::{OpenedParts};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::ended::{closed_or_fault, lemma_arena_closed},
    super::host_cache_slots_made::{host_cache_memory_right, kept_right, rows_home},
    super::fresh::{lemma_opened_views, lemma_sides_new, sides_new},
    super::memory::{
        arena_later, handle_gave_memory, handles_gave_memory, homes_listed, needs_listed,
        one_session, gpu_ids_match, slots_made,
    },
    super::ready::{gpus_there, lemma_gpus_there},
    super::sizes::{asked_of_gpus, need_placed, on_gpu, one_copy_right},
    crate::session::homes::opened::host_row,
    crate::session::made_homes::ranges_given_by_handles,
    coral_runtime_runner::runner::record::between::{
        handles_match_deployment, lemma_runs_on, lemma_runs_on_new,
    },
    coral_runtime_runner::runner::sides::run_log,
    coral_runtime_plugin::plugin::arena::{all_held, lemma_all_held, side_unused, unused},
    coral_runtime_plugin::plugin::host_sources::ranges_below,
    coral_runtime_plugin::plugin::joined::opened_once,
    coral_runtime_plugin::plugin::open::{
        all_registered, devices_opened, each_new, host_set, hosts_new, opened_new, tokens_right,
    },
    coral_spec::execution::plan_verifier::{is_host, Deployment},
    coral_spec::execution::kernel_contract::CommId,
    coral_spec::execution::memory::DeviceId,
};

verus! {

/// The device index of each handle, alone and together with that of its host.
pub(super) struct HandleRows {
    /// The device indices.
    pub(super) gpus: Vec<u64>,
    /// Each with the index of its host.
    pub(super) homes: Vec<(u64, u64)>,
}

/// The indices in `x` are those of the handles.
#[verifier::opaque]
pub(super) open spec fn rows_read<B: Backend>(devs: Seq<B>, x: HandleRows) -> bool {
    &&& x.gpus@.len() == devs.len() && x.homes@.len() == devs.len()
    &&& forall|e: int|
        0 <= e < devs.len() ==> (#[trigger] devs[e]).view().device == DeviceId(x.gpus@[e] as nat)
            && x.homes@[e].0 == x.gpus@[e] && devs[e].view().host == DeviceId(x.homes@[e].1 as nat)
    &&& forall|e: int| 0 <= e < x.homes@.len() ==> (#[trigger] x.homes@[e]).0 == x.gpus@[e]
}

/// Reads the indices from an opened startup. It also checks that each handle's host is a
/// host.
pub(super) fn handle_rows<B: Backend>(d: &DeploymentData, parts: &OpenedParts<B>) -> (r: HandleRows)
    requires
        parts.right(d.den()),
    ensures
        rows_read(parts.devs@, r) && forall|g: int|
            0 <= g < r.homes@.len() ==> host_row(*d, (#[trigger] r.homes@[g]).1),
{
    proof {
        reveal(OpenedParts::right);
        reveal(devices_opened);
        reveal(each_new);
    }
    let n = parts.devs.len();
    let mut x = HandleRows { gpus: Vec::with_capacity(n), homes: Vec::with_capacity(n) };
    let mut e: usize = 0;
    while e < n
        invariant
            n == parts.devs@.len() && n == parts.homes@.len() && e <= n && x.gpus@.len() == e
                && x.homes@.len() == e,
            each_new(
                parts.devs@,
                d.den(),
                parts.device_ids@,
                parts.homes@,
                parts.session.sid(),
                parts.joins@,
            ),
            forall|i: int|
                0 <= i < e ==> (#[trigger] parts.devs@[i]).view().device == DeviceId(
                    x.gpus@[i] as nat,
                ) && x.homes@[i].0 == x.gpus@[i] && parts.devs@[i].view().host == DeviceId(
                    x.homes@[i].1 as nat,
                ),
            forall|i: int|
                0 <= i < e ==> host_row(*d, (#[trigger] x.homes@[i]).1) && x.homes@[i].0
                    == x.gpus@[i],
        decreases n - e,
    {
        proof {
            reveal(each_new);
            assert(parts.devs@[e as int].wf());
            assert(opened_new(
                parts.devs@[e as int].view(),
                d.den(),
                parts.device_ids@[e as int],
                parts.homes@[e as int],
                parts.session.sid(),
                parts.joins@[e as int],
            ));
            reveal(opened_new);
        }
        parts.devs[e].opened();
        let device_id = parts.devs[e].device_id();
        assert(host_row(*d, parts.homes@[e as int])) by {
            reveal(DeploymentData::den);
            let h = parts.homes@[e as int] as int;
            assert(d.den().devices[h] == d.devices@[h].den());
        }
        x.gpus.push(device_id);
        x.homes.push((device_id, parts.homes[e]));
        e += 1;
    }
    proof {
        reveal(rows_read);
    }
    x
}

/// The opened handles and sides satisfy what the arena requires at its start.
proof fn lemma_arena_may_open<B: Backend>(d: Deployment, p: OpenedParts<B>)
    requires
        p.right(d),
        d.devices.len() <= u64::MAX,
    ensures
        all_held(p.session, d, p.devs@, p.hosts@),
        forall|e: int|
            0 <= e < p.devs@.len() ==> unused(
                #[trigger] p.devs@[e],
                d,
                p.session.sid(),
                Seq::empty(),
            ) && p.devs@[e].view().given.len() == 0,
        forall|h: int|
            0 <= h < p.hosts@.len() ==> side_unused(#[trigger] p.hosts@[h], p.session.sid()),
        one_session(p.devs@, p.session.sid()) && tokens_right::<B>(p.comms@, p.devs@),
{
    reveal(OpenedParts::right);
    reveal(devices_opened);
    reveal(hosts_new);
    assert forall|e: int| 0 <= e < p.devs@.len() implies unused(
        #[trigger] p.devs@[e],
        d,
        p.session.sid(),
        Seq::empty(),
    ) && p.devs@[e].view().given.len() == 0 by {
        reveal(each_new);
        assert(opened_new(
            p.devs@[e].view(),
            d,
            p.device_ids@[e],
            p.homes@[e],
            p.session.sid(),
            p.joins@[e],
        ));
        reveal(opened_new);
        reveal(unused);
    }
    assert(one_session(p.devs@, p.session.sid())) by {
        reveal(one_session);
        reveal(unused);
    }
    reveal(all_registered);
    assert forall|x: u64| #[trigger] p.session.taken().contains(x) implies (exists|i: int|
        0 <= i < p.devs@.len() && (#[trigger] p.devs@[i]).view().device == DeviceId(x as nat)) || (
    exists|h: int|
        0 <= h < p.hosts@.len() && (#[trigger] p.hosts@[h]).host() == DeviceId(x as nat)) by {
        assert(x < d.devices.len());
        if d.devices[x as int].kind is Host {
            assert(is_host(d.devices, DeviceId(x as nat)));
        } else {
            reveal(opened_once);
            let i = choose|i: int| 0 <= i < p.device_ids@.len() && #[trigger] p.device_ids@[i] == x;
            reveal(each_new);
            assert(opened_new(
                p.devs@[i].view(),
                d,
                p.device_ids@[i],
                p.homes@[i],
                p.session.sid(),
                p.joins@[i],
            ));
            reveal(opened_new);
        }
    }
    lemma_all_held(p.session, d, p.devs@, p.hosts@);
}

/// What a request for memory needs to know about the devices: each handle's device occurs once, and
/// every slot is on a host that each handle may use.
proof fn lemma_rows_known<B: Backend>(
    raw: DeploymentData,
    p: OpenedParts<B>,
    x: HandleRows,
    needs: Seq<SlotNeed>,
)
    requires
        p.right(raw.den()) && rows_read(p.devs@, x),
        forall|i: int| 0 <= i < needs.len() ==> need_placed(raw, (#[trigger] needs[i]).slot),
    ensures
        gpu_ids_match(p.devs@, x.gpus@, needs, raw),
{
    let d = raw.den();
    reveal(OpenedParts::right);
    reveal(devices_opened);
    reveal(rows_read);
    super::memory::lemma_more_same(p.devs@);
    lemma_opened_views(d, p, p.devs@);
    reveal(opened_once);
    reveal(gpu_ids_match);
    reveal(DeploymentData::den);
    assert forall|a: int, b: int| 0 <= a < b < x.gpus@.len() implies #[trigger] x.gpus@[a]
        != #[trigger] x.gpus@[b] by {
        assert(p.devs@[a].view().device == DeviceId(p.device_ids@[a] as nat)
            && p.devs@[b].view().device == DeviceId(p.device_ids@[b] as nat));
        assert(p.device_ids@[a] != p.device_ids@[b]);
    }
    assert forall|i: int| 0 <= i < needs.len() implies host_row(
        raw,
        (#[trigger] needs[i]).slot.host,
    ) && needs[i].slot.len > 0 && host_set(d).contains(DeviceId(needs[i].slot.host as nat)) by {
        assert(need_placed(raw, needs[i].slot));
        reveal(need_placed);
        reveal(host_set);
        let h = needs[i].slot.host as int;
        assert(d.devices[h] == raw.devices@[h].den());
    }
}

/// **Each GPU's host is one that its handle may use**, whatever the arena has given since.
proof fn lemma_rows_at_home<B: Backend>(
    raw: DeploymentData,
    p: OpenedParts<B>,
    x: HandleRows,
    devs: Seq<B>,
)
    requires
        p.right(raw.den()) && rows_read(p.devs@, x) && handles_gave_memory(p.devs@, devs),
        forall|g: int| 0 <= g < x.homes@.len() ==> host_row(raw, (#[trigger] x.homes@[g]).1),
    ensures
        rows_home(raw, devs, x.homes@),
{
    let d = raw.den();
    reveal(OpenedParts::right);
    reveal(devices_opened);
    lemma_opened_views(d, p, devs);
    reveal(rows_read);
    reveal(handles_gave_memory);
    reveal(DeploymentData::den);
    assert forall|e: int| 0 <= e < x.homes@.len() implies {
        let v = (#[trigger] devs[e]).view();
        v.host == DeviceId(x.homes@[e].1 as nat) && v.hosts.contains(v.host) && host_row(
            raw,
            x.homes@[e].1,
        )
    } by {
        assert(handle_gave_memory(p.devs@[e].view(), devs[e].view()));
        assert(host_row(raw, x.homes@[e].1));
        reveal(host_set);
        let h = x.homes@[e].1 as int;
        assert(d.devices[h] == raw.devices@[h].den());
    }
    reveal(rows_home);
}

/// **Every home and every slot is requested from an opened handle**: each GPU of the table has one.
pub(super) proof fn lemma_asks_listed<B: Backend>(
    raw: DeploymentData,
    p: OpenedParts<B>,
    x: HandleRows,
    homes: Seq<AllocationRangeRequest>,
    needs: Seq<SlotNeed>,
)
    requires
        p.right(raw.den()) && rows_read(p.devs@, x) && asked_of_gpus(raw, homes, needs),
    ensures
        homes_listed(x.gpus@, homes) && needs_listed(x.gpus@, needs),
{
    super::memory::lemma_more_same(p.devs@);
    lemma_gpus_there(raw, p, p.devs@);
    reveal(gpus_there);
    reveal(rows_read);
    reveal(asked_of_gpus);
    reveal(homes_listed);
    reveal(needs_listed);
    assert forall|r: u64| #[trigger] on_gpu(raw, r) implies x.gpus@.contains(r) by {
        let e = choose|e: int|
            0 <= e < p.devs@.len() && (#[trigger] p.devs@[e]).view().device == DeviceId(r as nat);
        assert(x.gpus@[e] == r);
    }
}

/// The sides of a path before anything is submitted, with the memory that the handles gave.
pub(super) struct SidesAtOpen<B: Backend> {
    /// The handles and the hosts.
    pub(super) sides: Sides<B>,
    /// The names, which lie above all memory.
    pub(super) names: HostAddresses,
    /// The homes of the GPUs and of the slots.
    pub(super) list: Vec<AllocationRange>,
    /// The home of the first slot of each kind.
    pub(super) first: Vec<usize>,
    /// The slots, by device.
    pub(super) free: Vec<TransferSlots<B>>,
    /// The index of each host cache slot. Without kinds, no such slots were requested.
    pub(super) order: HostCacheSlotOrder,
}

/// The sides, with each handle's communicator token.
type SidesWithTokens<B> = (SidesAtOpen<B>, SealedCommunicators<B>);

/// **What `build_sides_with_memory` returns.** `p`: the opened startup from which it was made.
#[verifier::opaque]
pub(super) open spec fn sides_made<B: Backend>(
    raw: DeploymentData,
    p: OpenedParts<B>,
    needs: Seq<SlotNeed>,
    x: SidesAtOpen<B>,
) -> bool {
    let s = x.sides;
    &&& sides_new(raw.den(), s, p.comms@) && handles_gave_memory(p.devs@, s.devices())
        && ranges_given_by_handles(raw, s.devices(), x.list@)
    &&& forall|e: int|
        0 <= e < s.devices().len() ==> (#[trigger] s.devices()[e]).view().sid == s.sid()
            && s.devices()[e].view().graph_comms == IMap::<nat, ISet<CommId>>::empty()
    &&& slots_made(raw, s.devices(), x.free@, s.arena().given(), (x.list@, x.first@), needs)
        && kept_right(s.devices(), x.free@, x.order)
    &&& x.names.sid() == s.sid() && x.names.names().len() == 0 && x.names.start() == x.names.next()
        && !x.names.loaded()
    &&& ranges_below(s.arena().given(), x.names.start() - 1)
}

/// No two of the devices and hosts of one table are the same device.
proof fn lemma_rows_apart<B: Backend>(d: Deployment, p: OpenedParts<B>, devs: Seq<B>)
    requires
        p.right(d) && handles_gave_memory(p.devs@, devs) && handles_match_deployment(devs),
        forall|e: int| 0 <= e < devs.len() ==> (#[trigger] devs[e]).view().deployment == d,
    ensures
        forall|a: int, b: int|
            0 <= a < b < devs.len() ==> (#[trigger] devs[a]).view().device != (
            #[trigger] devs[b]).view().device,
        forall|j: int, e: int|
            0 <= j < p.hosts@.len() && 0 <= e < devs.len() ==> (#[trigger] p.hosts@[j]).host() != (
            #[trigger] devs[e]).view().device,
        forall|a: int, b: int|
            0 <= a < b < p.hosts@.len() ==> (#[trigger] p.hosts@[a]).host() != (
            #[trigger] p.hosts@[b]).host(),
{
    reveal(OpenedParts::right);
    reveal(devices_opened);
    reveal(hosts_new);
    reveal(opened_once);
    lemma_opened_views(d, p, devs);
    assert forall|a: int, b: int| 0 <= a < b < devs.len() implies (#[trigger] devs[a]).view().device
        != (#[trigger] devs[b]).view().device by {
        assert(p.device_ids@[a] != p.device_ids@[b]);
    }
    super::fresh::lemma_no_host(devs);
}

/// **Makes the sides of the opened devices**, with every home and slot of the path. `ask`: the
/// homes on the GPUs, the slots, and which of the slots are for one copy only. `limit`: the most
/// bytes that may be pinned, including the places in the host cache, `host_cache`.
/// `uses_copy_stream`: whether the copies to and from those places go to the copy stream.
pub(super) fn build_sides_with_memory<B: Backend>(
    d: &DeploymentData,
    parts: OpenedParts<B>,
    handle_devices: &HandleRows,
    ask: (&[AllocationRangeRequest], &[SlotNeed], &[bool]),
    limit: u64,
    host_cache: &[HostCacheKind],
    uses_copy_stream: bool,
) -> (r: Result<SidesWithTokens<B>, NoMemory>)
    requires
        parts.right(d.den()) && rows_read(parts.devs@, *handle_devices),
        forall|i: int| 0 <= i < ask.1@.len() ==> need_placed(*d, (#[trigger] ask.1@[i]).slot),
        homes_listed(handle_devices.gpus@, ask.0@) && needs_listed(handle_devices.gpus@, ask.1@)
            && one_copy_right(ask.1@, ask.2@),
        forall|g: int|
            0 <= g < handle_devices.homes@.len() ==> host_row(
                *d,
                (#[trigger] handle_devices.homes@[g]).1,
            ),
    ensures
        r matches Err(x) ==> closed_or_fault(parts.devs@, x.1),
        r matches Ok(x) ==> x.1@ == parts.comms@ && sides_made(*d, parts, ask.1@, x.0)
            && ask.0@.len() <= x.0.list@.len() && x.0.sides.uses_copy_stream() == uses_copy_stream,
        r matches Ok(x) ==> x.0.sides.arena().limit() == limit,
{
    let ghost p = parts;
    // The length of the table, a machine word, bounds the number of devices.
    let _rows = d.devices.len();
    proof {
        assert(d.den().devices.len() == d.devices@.len()) by {
            reveal(DeploymentData::den);
        }
        lemma_arena_may_open(d.den(), p);
        lemma_rows_known(*d, p, *handle_devices, ask.1@);
    }
    let arena = match StartupArena::new(
        parts.session,
        (parts.devs, parts.comms),
        parts.hosts,
        limit,
        Ghost(d.den()),
    ) {
        Ok(a) => a,
        Err(x) => {
            proof {
                super::memory::lemma_more_same(p.devs@);
                lemma_arena_closed(p.devs@, p.devs@, x);
            }
            return Err((PathRefused::Memory(x.0), x.1));
        },
    };
    let ghost a0 = arena;
    // The places in the host cache and the steps' slots are checked together, before any of either
    // is pinned. With too little room, the refusal gives both numbers.
    let arena = if host_cache.is_empty() {
        arena
    } else {
        assert(ask.1@.len() == ask.2@.len()) by {
            reveal(one_copy_right);
        }
        let mut lens = pinned_lens(ask.1, ask.2);
        append_pinned_lengths(host_cache, &mut lens);
        match arena.room_for(lens.as_slice()) {
            Ok(a) => a,
            Err(x) => {
                proof {
                    super::memory::lemma_more_same(p.devs@);
                    lemma_arena_closed(p.devs@, p.devs@, x);
                }
                return Err((PathRefused::Memory(x.0), x.1));
            },
        }
    };
    let Memory { arena, list, free, first } = allocate_memory::<B>(
        d,
        arena,
        handle_devices.gpus.as_slice(),
        ask.0,
        ask.1,
        ask.2,
    )?;
    let order = order_of(host_cache, list.as_slice(), handle_devices.homes.as_slice());
    let ghost was = (a0, free@, first@, ask.1@);
    proof {
        lemma_rows_at_home(*d, p, *handle_devices, arena.devs());
        assert forall|e: int| 0 <= e < arena.devs().len() implies (
        #[trigger] arena.devs()[e]).view().sid == arena.sid() by {
            reveal(one_session);
        }
    }
    let HostCacheMemory { arena, list, free } = make_host_cache_slots::<B>(
        d,
        HostCacheMemory { arena, list, free },
        handle_devices.homes.as_slice(),
        &order,
        Ghost(was),
    )?;
    proof {
        reveal(host_cache_memory_right);
    }
    let ghost given_by = arena.devs();
    let Frozen { devs, comms, hosts, sealed, names } = match arena.freeze(uses_copy_stream) {
        Ok(x) => x,
        Err(x) => {
            proof {
                lemma_arena_closed(p.devs@, given_by, x);
            }
            return Err((PathRefused::Memory(x.0), x.1));
        },
    };
    let ghost given = sealed.given();
    sealed.sealed();
    proof {
        sealed.lemma_sealed_for(devs@, hosts@);
        reveal(handles_gave_memory);
        assert(devs@.len() == p.devs@.len() && devs@.len() > 0);
    }
    ask_handles_match_deployment::<B>(devs.as_slice());
    proof {
        lemma_rows_apart(d.den(), p, devs@);
    }
    let sides = Sides::new(devs, hosts, sealed);
    proof {
        assert forall|e: int| 0 <= e < sides.devices().len() implies (
        #[trigger] sides.devices()[e]).view().deployment == d.den() && run_log(
            sides.devices()[e].view(),
        ).len() == 0 by {
            assert(sides.devices()[e] == devs@[e]);
        }
        lemma_sides_new(d.den(), p, sides);
        reveal(OpenedParts::right);
        reveal(devices_opened);
        lemma_opened_views(d.den(), p, sides.devices());
        reveal(sides_made);
    }
    Ok((SidesAtOpen { sides, names, list, first, free, order }, comms))
}

} // verus!

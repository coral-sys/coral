//! **Each collective of a run makes one call on each GPU that joined its communicator**, by the
//! groups that verified startup checked (`group_joined`). The vendor's library joins the n-th calls
//! of the GPUs of a group, whatever events they were made for. So the trusted statements about
//! devices may treat a collective as one event only if no GPU of the group is left out of it.
//!
//! `comm_ordered` (core) orders the calls of the GPUs that take part in an event, and
//! `collectives_call_every_device` (the seal) says that the events of one communicator take part on
//! the same GPUs. Neither can say that these are all GPUs of the vendor's group, since no plan and
//! no log has the ID of the group or the number of GPUs that joined. The handles have both.
#[cfg(verus_keep_ghost)]
use {
    super::*,
    coral_runtime_plugin::plugin::joined::lemma_every_member_called,
    coral_spec::execution::plan_verifier::{contract_of, plans_have_contracts},
    coral_spec::execution::kernel_contract::{AtomicEvent, CommId, ContractId},
    coral_spec::execution::run::{comm_of, event_of, is_event, EventRef},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::{
    handles_cover_collectives, groups_right, is_launch_on, has_rank, member, one_a_rank,
    launch_has_joined_handle, whole_group,
};
use vstd::prelude::*;

verus! {

/// Event `e` has a launch on communicator `x` that runs on GPU `dev`.
#[verifier::opaque]
pub(crate) open(super) spec fn called_on(e: AtomicEvent, x: CommId, dev: DeviceId) -> bool {
    exists|l: int| #[trigger] is_launch_on(e.launches, x, l) && e.launches[l].device == dev
}

/// Event `e` of communicator `x` has a launch on the GPU of every handle of `devs` that joined `x`,
/// and one launch for each rank of the group.
#[verifier::opaque]
pub(crate) open(super) spec fn called_on_each<B: Backend>(
    e: AtomicEvent,
    x: CommId,
    devs: Seq<B>,
) -> bool {
    forall|i: int| #[trigger]
        member(joins_of(devs), x, i) ==> one_a_rank(e.launches, x, joins_of(devs)[i][x].world)
            && called_on(e, x, DeviceId(gpu_ids_of(devs)[i] as nat))
}

/// **Each collective of the run makes one call on each GPU of its communicator**, and these GPUs
/// are one whole group, which is not empty.
pub(crate) proof fn lemma_every_rank_called<B: Backend>(
    d: Deployment,
    r: Run,
    devs: Seq<B>,
    comms: SealedCommunicatorsView<B>,
)
    requires
        group_joined(d, devs, comms),
        plans_have_contracts(d),
    ensures
        forall|e: EventRef| #[trigger]
            is_event(d, r, e) && comm_of(d, r, e) is Some ==> {
                &&& exists|i: int| #[trigger] member(joins_of(devs), comm_of(d, r, e)->Some_0, i)
                &&& whole_group(joins_of(devs), comm_of(d, r, e)->Some_0)
                &&& called_on_each(event_of(d, r, e), comm_of(d, r, e)->Some_0, devs)
            },
{
    reveal(group_joined);
    reveal(handles_cover_collectives);
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) && comm_of(d, r, e) is Some implies {
        &&& exists|i: int| #[trigger] member(joins_of(devs), comm_of(d, r, e)->Some_0, i)
        &&& whole_group(joins_of(devs), comm_of(d, r, e)->Some_0)
        &&& called_on_each(event_of(d, r, e), comm_of(d, r, e)->Some_0, devs)
    } by {
        let q = r.invocations[e.step as int].plan;
        let c = d.plans[q as int].units[e.unit as int].contract;
        assert(d.contracts.contains_key(c));
        assert(contract_of(d, q, e.unit as int) == d.contracts[c]);
        assert(event_of(d, r, e) == d.contracts[c].events[e.local as int]);
        let (ls, x) = (event_of(d, r, e).launches, comm_of(d, r, e)->Some_0);
        assert(is_launch_on(ls, x, 0));
        assert forall|l: int| 0 <= l < ls.len() implies #[trigger] launch_has_joined_handle(
            ls,
            l,
            gpu_ids_of(devs),
            joins_of(devs),
        ) by {
            assert(launch_has_joined_handle(
                d.contracts[c].events[e.local as int].launches,
                l,
                gpu_ids_of(devs),
                joins_of(devs),
            ));
        }
        assert(exists|i: int| #[trigger] member(joins_of(devs), x, i)) by {
            assert(launch_has_joined_handle(ls, 0, gpu_ids_of(devs), joins_of(devs)));
            reveal(launch_has_joined_handle);
        }
        reveal(groups_right);
        lemma_called_on_each(event_of(d, r, e), x, devs);
    }
}

/// An event with a launch on `x`, all of whose launches have their handles, has a launch for every
/// handle that joined `x`.
proof fn lemma_called_on_each<B: Backend>(e: AtomicEvent, x: CommId, devs: Seq<B>)
    requires
        groups_right(joins_of(devs)),
        is_launch_on(e.launches, x, 0),
        forall|l: int|
            0 <= l < e.launches.len() ==> #[trigger] launch_has_joined_handle(
                e.launches,
                l,
                gpu_ids_of(devs),
                joins_of(devs),
            ),
    ensures
        called_on_each(e, x, devs),
{
    reveal(called_on_each);
    let (device_ids, js) = (gpu_ids_of(devs), joins_of(devs));
    assert forall|i: int| #[trigger] member(js, x, i) implies one_a_rank(
        e.launches,
        x,
        js[i][x].world,
    ) && called_on(e, x, DeviceId(device_ids[i] as nat)) by {
        let m = lemma_every_member_called(e.launches, 0, x, device_ids, js, i);
        assert(called_on(e, x, DeviceId(device_ids[i] as nat))) by {
            reveal(called_on);
            assert(is_launch_on(e.launches, x, m));
        }
        assert(one_a_rank(e.launches, x, js[i][x].world)) by {
            assert(launch_has_joined_handle(e.launches, m, device_ids, js));
            reveal(launch_has_joined_handle);
            reveal(groups_right);
            reveal(whole_group);
            assert(whole_group(js, x));
        }
    }
}

/// **A collective without a launch for some rank is refused**: an event of some contract runs on a
/// communicator that a handle joined, and the group has a rank `idle` for which the event has no
/// launch.
proof fn lemma_idle_rank_refused<B: Backend>(
    d: Deployment,
    devs: Seq<B>,
    comms: SealedCommunicatorsView<B>,
    at: (ContractId, int, int),
    x: CommId,
    i: int,
    idle: nat,
)
    requires
        d.contracts.contains_key(at.0) && 0 <= at.1 < d.contracts[at.0].events.len() && 0 <= at.2
            < d.contracts[at.0].events[at.1].launches.len(),
        d.contracts[at.0].events[at.1].launches[at.2].comm == Some(x),
        member(joins_of(devs), x, i) && idle < joins_of(devs)[i][x].world,
        forall|l: int|
            0 <= l < d.contracts[at.0].events[at.1].launches.len() ==> (
            #[trigger] d.contracts[at.0].events[at.1].launches[l]).rank.0 != idle,
    ensures
        !group_joined(d, devs, comms),
{
    reveal(group_joined);
    reveal(handles_cover_collectives);
    if group_joined(d, devs, comms) {
        let (ls, js) = (d.contracts[at.0].events[at.1].launches, joins_of(devs));
        assert(launch_has_joined_handle(ls, at.2, gpu_ids_of(devs), js));
        assert(one_a_rank(ls, x, js[i][x].world)) by {
            reveal(launch_has_joined_handle);
            reveal(groups_right);
            reveal(whole_group);
            assert(whole_group(js, x));
        }
        reveal(one_a_rank);
        reveal(has_rank);
        assert(has_rank(ls, x, idle));
    }
}

} // verus!

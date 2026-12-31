//! **The communicators that a path's GPUs joined**: the joins of each handle, that the handles are
//! the groups of the deployment's collectives and each token belongs to its handle, and the cases
//! that this refuses.
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::groups::gpu_ids_of,
    coral_runtime_runner::runner::{
        record::between::{handles_match_deployment, lemma_runs_on, runs_on},
        sides::Sides,
    },
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::{is_device, Backend},
    coral_runtime_plugin::plugin::joined::handle_id,
    coral_runtime_plugin::plugin::open::{token_right, tokens_right, SealedCommunicatorsView},
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::kernel_contract::{CommId, ContractId},
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::session::device_handles_distinct,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::{
    handles_cover_collectives, groups_right, id_only_of, member, launch_has_joined_handle,
    whole_group, CommPlace,
};
use vstd::prelude::*;

verus! {

/// The joins of each handle.
// verus-lint: allow(no-new-open-spec): one map over the handles
pub open(super) spec fn joins_of<B: Backend>(devs: Seq<B>) -> Seq<IMap<CommId, CommPlace>> {
    devs.map_values(|b: B| b.view().joins)
}

/// **The handles are the groups on which the deployment's collectives run**: each communicator is
/// one whole group with an id of its own, and the tokens belong to their handles. A handle on which
/// no collective runs need not have joined.
#[verifier::opaque]
pub open(super) spec fn group_joined<B: Backend>(
    d: Deployment,
    devs: Seq<B>,
    comms: SealedCommunicatorsView<B>,
) -> bool {
    handles_cover_collectives(d, gpu_ids_of(devs), joins_of(devs)) && tokens_right::<B>(comms, devs)
}

/// What `group_joined` says about the devices' groups and the tokens, for a proof outside the path.
pub proof fn lemma_joined_groups<B: Backend>(
    d: Deployment,
    devs: Seq<B>,
    comms: SealedCommunicatorsView<B>,
)
    requires
        group_joined(d, devs, comms),
    ensures
        handles_cover_collectives(d, gpu_ids_of(devs), joins_of(devs)),
        tokens_right::<B>(comms, devs),
{
    reveal(group_joined);
}

/// **No two handles have the same device number**, for a proof outside the path.
/// `device_handles_distinct` is the term of the release claim. `raw` is the plan data of `d`; its
/// device table is short enough for the numbers to fit.
pub proof fn lemma_rows_once<B: Backend>(s: Sides<B>, d: Deployment, raw: DeploymentData)
    requires
        s.inv() && runs_on(s, d) && handles_match_deployment(s.devices()),
        raw.den() == d,
    ensures
        device_handles_distinct(gpu_ids_of(s.devices())),
{
    let (ds, n) = (s.devices(), raw.devices.len());
    s.lemma_owners_apart();
    lemma_runs_on(s, d);
    assert(d.devices.len() == n);
    assert forall|i: int, j: int| 0 <= i < j < ds.len() implies #[trigger] gpu_ids_of(ds)[i]
        != #[trigger] gpu_ids_of(ds)[j] by {
        assert(is_device(d, ds[i].view().device) && is_device(d, ds[j].view().device));
        assert(ds[i].view().device != ds[j].view().device);
    }
    reveal(device_handles_distinct);
}

/// Control: a handle that did not join a communicator is refused if a collective has a launch on
/// that communicator on the handle's device.
proof fn lemma_not_joined_refused<B: Backend>(
    d: Deployment,
    devs: Seq<B>,
    comms: SealedCommunicatorsView<B>,
    at: (ContractId, int, int),
    c: CommId,
    i: int,
)
    requires
        d.contracts.contains_key(at.0) && 0 <= at.1 < d.contracts[at.0].events.len() && 0 <= at.2
            < d.contracts[at.0].events[at.1].launches.len(),
        d.contracts[at.0].events[at.1].launches[at.2].comm == Some(c),
        0 <= i < devs.len() && d.contracts[at.0].events[at.1].launches[at.2].device == DeviceId(
            gpu_ids_of(devs)[i] as nat,
        ),
        forall|a: int, b: int|
            0 <= a < b < devs.len() ==> #[trigger] gpu_ids_of(devs)[a] != #[trigger] gpu_ids_of(
                devs,
            )[b],
        !devs[i].view().joins.contains_key(c),
    ensures
        !group_joined(d, devs, comms),
{
    reveal(group_joined);
    reveal(handles_cover_collectives);
    if group_joined(d, devs, comms) {
        let (ls, device_ids, js) = (
            d.contracts[at.0].events[at.1].launches,
            gpu_ids_of(devs),
            joins_of(devs),
        );
        assert(launch_has_joined_handle(ls, at.2, device_ids, js));
        reveal(launch_has_joined_handle);
        let k = choose|k: int| #[trigger]
            member(js, c, k) && k < device_ids.len() && DeviceId(device_ids[k] as nat)
                == ls[at.2].device;
        assert(device_ids[k] == device_ids[i]);
        assert(k == i);
        assert(js[i] == devs[i].view().joins);
    }
}

/// Control: two handles in two vendor groups under one communicator's number are refused, whether a
/// collective runs there or not.
proof fn lemma_two_groups_refused<B: Backend>(
    d: Deployment,
    devs: Seq<B>,
    comms: SealedCommunicatorsView<B>,
    c: CommId,
    i: int,
    j: int,
)
    requires
        0 <= i < devs.len() && 0 <= j < devs.len(),
        devs[i].view().joins.contains_key(c) && devs[j].view().joins.contains_key(c),
        devs[i].view().joins[c].group != devs[j].view().joins[c].group,
    ensures
        !group_joined(d, devs, comms),
{
    reveal(group_joined);
    reveal(handles_cover_collectives);
    reveal(groups_right);
    reveal(whole_group);
    if group_joined(d, devs, comms) {
        let js = joins_of(devs);
        assert(whole_group(js, c));
        assert(member(js, c, i) && member(js, c, j));
    }
}

/// Control: one vendor group under two communicators' numbers is refused, on one handle or on two:
/// the calls of the two would be matched with each other.
proof fn lemma_shared_group_refused<B: Backend>(
    d: Deployment,
    devs: Seq<B>,
    comms: SealedCommunicatorsView<B>,
    c: (CommId, CommId),
    i: int,
    j: int,
)
    requires
        0 <= i < devs.len() && 0 <= j < devs.len() && c.0 != c.1,
        devs[i].view().joins.contains_key(c.0) && devs[j].view().joins.contains_key(c.1),
        devs[i].view().joins[c.0].group == devs[j].view().joins[c.1].group,
    ensures
        !group_joined(d, devs, comms),
{
    reveal(group_joined);
    reveal(handles_cover_collectives);
    reveal(groups_right);
    reveal(id_only_of);
    if group_joined(d, devs, comms) {
        let js = joins_of(devs);
        assert(member(js, c.0, i) && member(js, c.1, j));
        assert(id_only_of(js, c.0, js[i][c.0].group));
    }
}

/// **Must hold**: `group_joined` holds if no contract runs a collective and no device joined, as on
/// one CPU without a communicator.
proof fn lemma_no_comm<B: Backend>(d: Deployment, devs: Seq<B>, comms: SealedCommunicatorsView<B>)
    requires
        comms.len() == devs.len(),
        forall|i: int|
            0 <= i < devs.len() ==> (#[trigger] comms[i])@.len() == 0 && comms[i].of() == handle_id(
                devs[i].view(),
            ) && devs[i].view().joins == IMap::<CommId, CommPlace>::empty(),
        forall|c: ContractId, j: int, l: int|
            #![trigger d.contracts[c].events[j].launches[l]]
            d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= l
                < d.contracts[c].events[j].launches.len()
                ==> d.contracts[c].events[j].launches[l].comm is None,
    ensures
        group_joined(d, devs, comms),
{
    let js = joins_of(devs);
    assert forall|c: CommId, i: int| !#[trigger] member(js, c, i) by {
        if 0 <= i < js.len() {
            assert(comms[i]@.len() == 0);
        }
    }
    assert(groups_right(js)) by {
        reveal(groups_right);
        reveal(whole_group);
    }
    assert(handles_cover_collectives(d, gpu_ids_of(devs), js)) by {
        reveal(handles_cover_collectives);
        reveal(launch_has_joined_handle);
        assert forall|c: ContractId, j: int, l: int|
            #![trigger launch_has_joined_handle(d.contracts[c].events[j].launches, l, gpu_ids_of(devs), js)]
            d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= l
                < d.contracts[c].events[j].launches.len() implies launch_has_joined_handle(
            d.contracts[c].events[j].launches,
            l,
            gpu_ids_of(devs),
            js,
        ) by {
            assert(d.contracts[c].events[j].launches[l].comm is None);
        }
    }
    reveal(group_joined);
    reveal(tokens_right);
    reveal(token_right);
}

} // verus!

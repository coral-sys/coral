//! **`groups::sides_match_deployment` still holds after every call of a path**: no call changes
//! which GPUs and hosts the path has, how the GPUs are joined by communicators, the memory that the
//! handles gave, or the arena. `lemma_rows_sent` proves it for a record that was submitted whole,
//! submitted in part, or refused before the runner. `lemma_rows_later` proves it for every call
//! that only made the logs grow, as `wait_oldest` and `read_outbox` do.
//!
//! `PathParts::host_row` finds the path's host side for a host of the device table.
//! `read_outbox` runs a plan's read unit there.
use crate::session::path::PathParts;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::opened::names_grew,
    crate::session::homes::AllocationRange,
    crate::session::made_homes::{ranges_given_by_handles, lemma_homes_in_kept},
    crate::session::opened_ok::opened_ok,
    crate::session::path::groups::*,
    crate::session::path::send::{
        names_give, names_moved, refused, send_preserves_sides, runner_said, sent_one,
        submitted_record_applied, SubmittedInvocationStep,
    },
    crate::session::path::view::PathView,
    coral_runtime_runner::runner::event_work::SideIndices,
    coral_runtime_runner::runner::record::between::{
        handles_match_deployment, grew, lemma_grew_facts, lemma_grew_quiet, lemma_runs_on, runs_on,
    },
    coral_runtime_runner::runner::side_indices,
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::arena::same_devs,
    coral_runtime_plugin::plugin::backend::same_handle,
    coral_runtime_plugin::plugin::open::SealedCommunicatorsView,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::DeviceId,
};
use vstd::prelude::*;

verus! {

/// **`sides_match_deployment` still holds after a call that only made the logs grow**, on `Ok` and
/// on `Err`, such as `wait_oldest` and `read_outbox`.
pub(super) proof fn lemma_rows_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        grew(p0.sides, p1.sides),
        p1.opened.1.raw == p0.opened.1.raw && p1.comms == p0.comms && p1.side_indices
            == p0.side_indices,
        p1.homes.at_open() == p0.homes.at_open(),
    ensures
        sides_match_deployment(
            d,
            p1.opened.1.raw,
            p1.sides,
            p1.comms,
            p1.side_indices,
            p1.homes.at_open(),
        ),
{
    let (raw, made) = (p0.opened.1.raw, p0.homes.at_open());
    let (s0, s1) = (p0.sides, p1.sides);
    assert(sides_match_deployment(d, raw, s0, p0.comms, p0.side_indices, made)) by {
        reveal(path_state);
    }
    lemma_grew_facts(s0, s1);
    assert(same_devs(s0.devices(), s1.devices())) by {
        reveal(same_devs);
    }
    assert(ranges_given_by_handles(raw, s0.devices(), made)) by {
        reveal(sides_match_deployment);
    }
    lemma_homes_in_kept(raw, s0.devices(), s1.devices(), made);
    lemma_rows_kept(d, raw, (s0, s1), p0.comms, p0.side_indices, made);
}

// ---------------------------------------------------------------- After a record
/// Naming the bytes of a record does not change the homes made at startup.
proof fn lemma_open_homes_stay<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    load: bool,
)
    requires
        names_give(p0.opened.1.raw, load, (p0.homes, p0.names), (p1.homes, p1.names)),
    ensures
        p1.homes.at_open() == p0.homes.at_open(),
{
    reveal(names_give);
    reveal(names_grew);
}

/// `grew` holds for sides whose handles and hosts are unchanged, even if the session ended.
proof fn lemma_ended_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: Deployment)
    requires
        s0.inv() && s1.inv(),
        runs_on(s0, d) && handles_match_deployment(s0.devices()),
        s1.devices() == s0.devices() && s1.hosts() == s0.hosts(),
        s1.arena() == s0.arena() && s1.sid() == s0.sid(),
    ensures
        grew(s0, s1),
{
    lemma_runs_on(s0, d);
    reveal(same_handle);
    lemma_grew_quiet(s0, s1, 0);
}

/// `sides_match_deployment` after a record that reached the runner, whether all of its events are
/// on the logs or only the first of them.
proof fn lemma_sides_after_submitted_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
    ensures
        sides_match_deployment(
            d,
            p1.opened.1.raw,
            p1.sides,
            p1.comms,
            p1.side_indices,
            p1.homes.at_open(),
        ),
{
    reveal(submitted_record_applied);
    assert(grew(p0.sides, p1.sides)) by {
        reveal(runner_said);
    }
    lemma_open_homes_stay(p0, p1, w.request.is_load);
    lemma_rows_later(p0, p1, d);
}

/// `sides_match_deployment` after a record that was refused before the runner. No log changed.
proof fn lemma_rows_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        refused(p0, p1),
    ensures
        sides_match_deployment(
            d,
            p1.opened.1.raw,
            p1.sides,
            p1.comms,
            p1.side_indices,
            p1.homes.at_open(),
        ),
{
    lemma_state(p0, d);
    reveal(refused);
    lemma_ended_grew(p0.sides, p1.sides, d);
    reveal(names_moved);
    if p1.homes != p0.homes {
        let load = choose|load: bool| #[trigger]
            names_give(p0.opened.1.raw, load, (p0.homes, p0.names), (p1.homes, p1.names));
        lemma_open_homes_stay(p0, p1, load);
    }
    lemma_rows_later(p0, p1, d);
}

/// **`sides_match_deployment` still holds after every record**, submitted whole, submitted in part
/// or refused.
pub(super) proof fn lemma_rows_sent<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_sides::<B, K>(),
{
    reveal(send_preserves_sides);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies sides_match_deployment(
        d,
        p1.opened.1.raw,
        p1.sides,
        p1.comms,
        p1.side_indices,
        p1.homes.at_open(),
    ) by {
        reveal(sent_one);
        match w {
            Some(w) => lemma_sides_after_submitted_record(p0, p1, d, w),
            None => lemma_rows_refused(p0, p1, d),
        }
    }
}

// ---------------------------------------------------------------- Looking a host up
/// **What the map says about device `device` of the table**: the index of the host side for that
/// device, or that no host side is for it. An index past the map's end names none either.
proof fn lemma_host_row<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, device: u64)
    requires
        path_state(p, d),
    ensures
        device < p.side_indices.hosts@.len() ==> (p.side_indices.hosts@[device as int] matches Some(
            j,
        ) ==> j < p.sides.hosts().len() && p.sides.hosts()[j as int].host() == DeviceId(
            device as nat,
        )),
        device >= p.side_indices.hosts@.len() || p.side_indices.hosts@[device as int] is None
            ==> forall|j: int|
            0 <= j < p.sides.hosts().len() ==> (#[trigger] p.sides.hosts()[j]).host() != DeviceId(
                device as nat,
            ),
{
    let (raw, hosts, m, ids) = (
        p.opened.1.raw,
        p.sides.hosts(),
        p.side_indices.hosts@,
        side_indices::host_ids(p.sides),
    );
    lemma_state(p, d);
    assert(side_indices::ids_mapped(m, ids)) by {
        reveal(path_state);
        reveal(sides_match_deployment);
        reveal(side_indices::indices_right);
    }
    reveal(side_indices::ids_mapped);
    // Each host side is a device of the table, so its number is a `u64`, and the map's ID is the
    // whole number.
    assert(d.devices.len() == raw.devices@.len()) by {
        assert(raw.den() == d) by {
            reveal(opened_ok);
        }
    }
    assert forall|j: int| 0 <= j < hosts.len() implies (#[trigger] hosts[j]).host().0 == ids[j] by {
        assert(raw.devices@.len() == raw.devices.len());
    }
    if device < m.len() {
        if let Some(j) = m[device as int] {
            assert(ids[j as int] == device);
            assert(hosts[j as int].host().0 == device);
        }
    }
    assert forall|j: int|
        0 <= j < hosts.len() && (device >= m.len() || m[device as int] is None) implies (
    #[trigger] hosts[j]).host() != DeviceId(device as nat) by {
        assert(ids[j] < m.len() && m[ids[j] as int] == Some(j as usize));
    }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The fields of the view that a lookup reads.
    proof fn lemma_view_rows(&self)
        ensures
            self@.sides == self.sides && self@.side_indices == self.side_indices,
    {
        reveal(PathParts::view);
    }

    /// **The index of the path's host side for host `device` of the device table**, where
    /// `read_outbox` runs the plan's read unit of that device. `None`: no host side is for that
    /// device, for example because it is a GPU or past the end of the table.
    pub fn host_row(&self, device: u64) -> (r: Option<usize>)
        requires
            self.inv(),
        ensures
            r matches Some(j) ==> j < self.view().sides.hosts().len()
                && self.view().sides.hosts()[j as int].host() == DeviceId(device as nat),
            r is None ==> forall|j: int|
                0 <= j < self.view().sides.hosts().len() ==> (
                #[trigger] self.view().sides.hosts()[j]).host() != DeviceId(device as nat),
    {
        proof {
            self.lemma_view_rows();
            lemma_host_row(self@, self.startup.served().d(), device);
        }
        if device >= self.side_indices.hosts.len() as u64 {
            return None;
        }
        self.side_indices.hosts[device as usize]
    }
}

/// A handle at another GPU's index is refused: the map would send that GPU's work to it.
proof fn lemma_swapped_handle_refused<B: Backend>(
    d: Deployment,
    sides: Sides<B>,
    side_indices: SideIndices,
    other: (DeploymentData, SealedCommunicatorsView<B>, Seq<AllocationRange>),
    x: int,
    s: usize,
)
    requires
        0 <= x < side_indices.devices@.len() && side_indices.devices@[x] == Some(s),
        s < sides.devices().len() && sides.devices()[s as int].view().device.0 as u64 != x,
    ensures
        !sides_match_deployment(d, other.0, sides, other.1, side_indices, other.2),
{
    reveal(sides_match_deployment);
    reveal(side_indices::indices_right);
    reveal(side_indices::ids_mapped);
    if sides_match_deployment(d, other.0, sides, other.1, side_indices, other.2) {
        assert(side_indices::ids_mapped(side_indices.devices@, side_indices::device_ids(sides)));
        assert(side_indices::device_ids(sides)[s as int]
            == sides.devices()[s as int].view().device.0 as u64);
    }
}

/// An arena of another deployment is refused: a call must keep the arena, not only the handles.
proof fn lemma_other_arena_refused<B: Backend>(
    d: Deployment,
    raw: DeploymentData,
    sides: Sides<B>,
    comms: SealedCommunicatorsView<B>,
    side_indices: SideIndices,
    made: Seq<AllocationRange>,
)
    requires
        sides.arena().deployment() != d,
    ensures
        !sides_match_deployment(d, raw, sides, comms, side_indices, made),
{
    reveal(sides_match_deployment);
}

} // verus!

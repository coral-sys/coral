//! **What a look reads of the path** (`execution_state::look`): its homes, where the names start
//! and end, its devices, its free outboxes, how a plan's records are replayed, and whether a graph
//! was captured. Each call changes nothing, and its contract says what it read of the view. Every
//! build has it: it only reads and no server calls it.
use super::capture::copy_bases;
use super::*;
use crate::session::homes::AllocationRange;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::Outbox;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use {
    super::calls::path_later,
    super::groups::{
        graphs_right, host_reads_right, hosts_ran, lemma_none_captured, lemma_state, lists_right,
        path_state, sides_match_deployment, was_read,
    },
    coral_runtime_runner::runner::record::between::lemma_home_is_host,
    coral_runtime_runner::runner::sides::teardown::graphs_owned,
    coral_spec::execution::plan_verifier::{is_host, Deployment},
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::RecordedGraph,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;

verus! {

/// How the records of one plan are replayed, as computed at startup.
pub struct GhostPlanReplay {
    /// Each buffer on a GPU, by its number in the plan's frame, with its GPU and its first byte
    /// when the graphs were captured.
    pub places: Vec<(u64, u64, u64)>,
    /// For each slice, its first event and the index after its last one. Empty: the plan's records
    /// launch event by event.
    pub slices: Vec<(usize, usize)>,
}

/// **`v` is what the plan's `runs` show.**
pub closed spec fn matches_plan_replay(runs: PlanRuns, v: GhostPlanReplay) -> bool {
    &&& v.places@ == runs.places@ && v.slices@.len() == runs.slices@.len()
    &&& forall|n: int|
        0 <= n < v.slices@.len() ==> #[trigger] v.slices@[n] == (
            runs.slices@[n].lo,
            runs.slices@[n].hi,
        )
}

/// `matches_plan_replay`, for the path's other files.
pub(super) proof fn lemma_shown(runs: PlanRuns, v: GhostPlanReplay)
    requires
        matches_plan_replay(runs, v),
    ensures
        v.places@ == runs.places@ && v.slices@.len() == runs.slices@.len(),
        forall|n: int|
            0 <= n < v.slices@.len() ==> #[trigger] v.slices@[n] == (
                runs.slices@[n].lo,
                runs.slices@[n].hi,
            ),
{
}

/// Control: a look that shows slice `n` with one event more than it has is refused.
proof fn control_slice_too_long(runs: PlanRuns, v: GhostPlanReplay, n: int)
    requires
        0 <= n < v.slices@.len() && v.slices@[n].1 == runs.slices@[n].hi + 1,
    ensures
        !matches_plan_replay(runs, v),
{
}

/// **What a look says about the path's devices**: each GPU's slots are on a host of the
/// deployment, and not on one that reads outputs. A GPU without a graph on the path's list captured
/// none.
pub proof fn lemma_rows_seen<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        forall|i: int|
            0 <= i < p.sides.devices().len() ==> is_host(
                d.devices,
                (#[trigger] p.sides.devices()[i]).view().host,
            ),
        forall|q: int, x: int, i: int|
            #![trigger p.opened.0.spec_plans()[q].spec_read_hosts()[x], p.sides.devices()[i]]
            0 <= q < p.opened.0.spec_plans().len() && 0 <= x
                < p.opened.0.spec_plans()[q].spec_read_hosts().len() && 0 <= i
                < p.sides.devices().len() ==> DeviceId(
                p.opened.0.spec_hosts()[p.opened.0.spec_plans()[q].spec_read_hosts()[x] as int] as nat,
            ) != p.sides.devices()[i].view().host,
        p.graphs@.len() == p.sides.devices().len(),
        forall|i: int|
            0 <= i < p.sides.devices().len() && p.graphs@[i].len() == 0 ==> (
            #[trigger] p.sides.devices()[i]).view().captured == IMap::<nat, RecordedGraph>::empty(),
{
    reveal(path_state);
    reveal(sides_match_deployment);
    reveal(lists_right);
    reveal(host_reads_right);
    reveal(graphs_right);
    reveal(graphs_owned);
    let ds = p.sides.devices();
    assert forall|i: int| 0 <= i < ds.len() implies is_host(
        d.devices,
        (#[trigger] ds[i]).view().host,
    ) by {
        lemma_home_is_host(p.sides, d, i);
    }
    assert forall|i: int| 0 <= i < ds.len() && p.graphs@[i].len() == 0 implies (
    #[trigger] ds[i]).view().captured == IMap::<nat, RecordedGraph>::empty() by {
        lemma_none_captured(p, d, i);
    }
}

/// **The records and host reads of an earlier path are the first ones of a later path.**
pub proof fn lemma_later_lists<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, p1: PathView<B, K>)
    requires
        path_later(p0, p1),
    ensures
        p0.lists.0.is_prefix_of(p1.lists.0) && p0.lists.1.is_prefix_of(p1.lists.1)
            && p0.lists.2.is_prefix_of(p1.lists.2),
{
    reveal(path_later);
}

/// **A listed host read returned as many bytes as its outbox has**, while the path is live.
pub proof fn lemma_read_was_whole<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
)
    requires
        path_state(p, d) && p.sides.live(),
        0 <= q < p.lists.1.len(),
    ensures
        ({
            let y = p.lists.1[q];
            &&& y.j < p.sides.hosts().len() && y.n < p.sides.hosts()[y.j as int].ran().len()
            &&& p.sides.hosts()[y.j as int].ran()[y.n as int] matches HostWorkEntry::Read {
                src,
                bytes,
            } && src == y.src@ && bytes.len() == y.src.len()
        }),
{
    lemma_state(p, d);
    reveal(hosts_ran);
    assert(was_read(p.sides, p.lists.1[q]));
    reveal(was_read);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The handles and the hosts.
    pub(crate) fn look_sides(&self) -> (s: &Sides<B>)
        ensures
            *s == self.view().sides,
    {
        proof {
            reveal(PathParts::view);
        }
        &self.sides
    }

    /// Every home, as it is at present.
    pub fn allocation_ranges_snapshot(&self) -> (r: &Vec<AllocationRange>)
        ensures
            r@ == self.view().homes.homes(),
    {
        proof {
            reveal(PathParts::view);
        }
        self.homes.allocation_ranges_ref()
    }

    /// The homes of each plan's allocations.
    pub fn plan_allocation_ranges_snapshot(&self) -> (r: &Ragged<usize>)
        ensures
            *r == self.view().homes.allocation_ranges_of_plans(),
    {
        proof {
            reveal(PathParts::view);
        }
        self.homes.plans_ref()
    }

    /// The first address that a name may have, and the next free one.
    pub fn look_names(&self) -> (n: (u64, u64))
        ensures
            n.0 == self.view().names.start() && n.1 == self.view().names.next(),
    {
        proof {
            reveal(PathParts::view);
        }
        (self.names.first_start(), self.names.first_free())
    }

    /// The device numbers of the handles and of the hosts, each list in its order.
    pub fn look_rows(&self) -> (r: (Vec<u64>, Vec<u64>))
        requires
            self.view().sides.inv(),
        ensures
            r.0@.len() == self.view().sides.devices().len() && r.1@.len()
                == self.view().sides.hosts().len(),
            forall|s: int|
                0 <= s < r.0@.len() ==> DeviceId((#[trigger] r.0@[s]) as nat)
                    == self.view().sides.devices()[s].view().device,
            forall|j: int|
                0 <= j < r.1@.len() ==> DeviceId((#[trigger] r.1@[j]) as nat)
                    == self.view().sides.hosts()[j].host(),
    {
        proof {
            reveal(PathParts::view);
        }
        (self.sides.device_ids(), self.sides.host_ids())
    }

    /// Whether no graph is on the list of any device.
    pub fn look_no_graph(&self) -> (b: bool)
        ensures
            b ==> forall|d: int|
                0 <= d < self.view().graphs@.len() ==> (#[trigger] self.view().graphs@[d]).len()
                    == 0,
    {
        proof {
            reveal(PathParts::view);
        }
        let mut d: usize = 0;
        while d < self.graphs.lists()
            invariant
                d <= self.graphs@.len(),
                forall|e: int| 0 <= e < d ==> (#[trigger] self.graphs@[e]).len() == 0,
            decreases self.graphs@.len() - d,
        {
            let Some(row) = self.graphs.list(d) else {
                return false;
            };
            if !row.is_empty() {
                return false;
            }
            d += 1;
        }
        true
    }

    /// How the records of plan `q` are replayed. `None`: there is no such plan.
    pub fn inspect_plan_replay(&self, q: usize) -> (r: Option<GhostPlanReplay>)
        ensures
            r is Some <==> q < self.view().replays.len(),
            r matches Some(v) ==> matches_plan_replay(self.view().replays[q as int], v),
    {
        proof {
            reveal(PathParts::view);
        }
        if q >= self.runs.len() {
            return None;
        }
        let of = &self.runs[q];
        let mut slices: Vec<(usize, usize)> = Vec::with_capacity(of.slices.len());
        let mut n: usize = 0;
        while n < of.slices.len()
            invariant
                n <= of.slices@.len() && slices@.len() == n,
                forall|m: int|
                    0 <= m < n ==> #[trigger] slices@[m] == (of.slices@[m].lo, of.slices@[m].hi),
            decreases of.slices@.len() - n,
        {
            slices.push((of.slices[n].lo, of.slices[n].hi));
            n += 1;
        }
        Some(GhostPlanReplay { places: copy_bases(of.places.as_slice()), slices })
    }

    /// How many records copied the list of their bases since startup
    /// (`SessionAllocations::frame_copies`).
    pub fn frame_copy_count(&self) -> u64 {
        self.homes.frame_copies()
    }

    /// The ranges of the free outboxes of device `d`, in their order. `None`: there is no such
    /// device.
    pub fn look_free_outboxes(&self, d: usize) -> (r: Option<Vec<DevRange>>)
        ensures
            r is Some <==> d < self.view().free.len(),
            r matches Some(v) ==> v@ == self.view().free[d as int].reads@.map_values(
                |x: Outbox<B>| B::slot(&x.slot).range,
            ),
    {
        proof {
            reveal(PathParts::view);
        }
        if d >= self.free.len() {
            return None;
        }
        let xs = &self.free[d].reads;
        let ghost of = |x: Outbox<B>| B::slot(&x.slot).range;
        let mut v: Vec<DevRange> = Vec::with_capacity(xs.len());
        let mut i: usize = 0;
        while i < xs.len()
            invariant
                i <= xs@.len() && v@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] v@[j] == B::slot(&xs@[j].slot).range,
            decreases xs@.len() - i,
        {
            v.push(B::slot_range(&xs[i].slot));
            i += 1;
        }
        proof {
            assert(v@ =~= xs@.map_values(of));
        }
        Some(v)
    }
}

} // verus!

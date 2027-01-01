//! **What running code can see of a session**, for an example that runs a real session and then
//! says of it, line by line, which state it reached ([`CheckedExecution::look`],
//! [`CheckedExecution::look_output`]). A look changes nothing. Each look says what it saw of
//! `parts_of` the session, so a proof in another crate can go on from there. It is in every build:
//! it only reads, no server calls it, and what it says is proved.
#[cfg(verus_keep_ghost)]
use super::built_of::{parts_of, state_seen::lemma_parts_seen, ExecutionParts};
#[cfg(verus_keep_ghost)]
use super::clauses::*;
use super::names::HostOutputName;
use super::checked_execution::CheckedExecution;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::OpList;
use coral_runtime_execution::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::for_reader::lemma_state_for_reader;
use coral_runtime_execution::session::startup::VerifiedStartup;
use coral_runtime_execution::session::path::look::GhostPlanReplay;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::look::matches_plan_replay;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::lemma_output_waits;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::Outbox;
use coral_runtime_plugin::plugin::backend::DevRange;
use coral_runtime_plugin::plugin::tensor::TensorData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;

verus! {

/// What a look saw.
pub struct SessionShown<'s> {
    /// The session goes on, and nothing is in flight.
    pub quiet: bool,
    /// How many records were collected.
    pub collected: u64,
    /// The number of the next record.
    pub next: u64,
    /// Every piece of memory.
    pub homes: &'s Vec<AllocationRange>,
    /// The homes of each plan's allocations.
    pub plan_homes: &'s Ragged<usize>,
    /// Where the first name of host bytes may start, and where the next one starts.
    pub names: (u64, u64),
    /// The devices, then the hosts, each by its number in the deployment.
    pub devices_and_hosts: (Vec<u64>, Vec<u64>),
    /// No graph was captured.
    pub no_graph: bool,
    /// How many records copied the list of their buffers' addresses: 0 while each record uses the
    /// frame of its plan's previous one.
    pub frame_copies: u64,
    /// How many records of batch tokens were written, and how many were refused because their
    /// numbers do not fit the plan.
    pub blocks_made: (u64, u64),
    /// How many plans have the block that their records are written in, and how many plans there
    /// are. A record that is not in flight has given its block back.
    pub blocks_home: (usize, usize),
}

/// **`v` is what the parts `x` show.**
// verus-lint: allow(no-new-open-spec): what one look saw, a line a field, which the example reads line by line
#[verifier::opaque]
pub open spec fn shows<
    O: OpList,
    R: StepRule<O>,
    P: PageReusePolicy,
    B: Backend,
    K: HostKernel<B>,
    W,
>(x: ExecutionParts<O, R, P, B, K, W>, v: SessionShown<'_>) -> bool {
    let p = x.path;
    &&& v.quiet ==> !x.stopped && x.own.ghost_readouts().flights.len() == 0
    &&& v.collected == x.own.ghost_readouts().collected && v.next == p.next
    &&& v.homes@ == p.homes.homes() && *v.plan_homes == p.homes.allocation_ranges_of_plans()
        && v.names.0 == p.names.start() && v.names.1 == p.names.next()
    &&& v.devices_and_hosts.0@.len() == p.sides.devices().len() && v.devices_and_hosts.1@.len()
        == p.sides.hosts().len()
    &&& forall|s: int|
        0 <= s < v.devices_and_hosts.0@.len() ==> DeviceId(
            (#[trigger] v.devices_and_hosts.0@[s]) as nat,
        ) == p.sides.devices()[s].view().device
    &&& forall|j: int|
        0 <= j < v.devices_and_hosts.1@.len() ==> DeviceId(
            (#[trigger] v.devices_and_hosts.1@[j]) as nat,
        ) == p.sides.hosts()[j].host()
    &&& v.no_graph ==> forall|d: int|
        0 <= d < p.graphs@.len() ==> (#[trigger] p.graphs@[d]).len() == 0
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// `CheckedExecution::look`.
    fn take_snapshot(&self) -> (v: SessionShown<'_>)
        requires
            self.holds(),
        ensures
            shows(parts_of(*self), v),
    {
        proof {
            reveal(shows);
            self.lemma_path_state();
            self.lemma_path_inv();
            lemma_state_for_reader(self.path.view(), self.path.startup().served().d());
            lemma_parts_seen(*self);
        }
        let flying = self.reads.on_way();
        let quiet = self.fault.is_none() && flying == 0;
        SessionShown {
            quiet,
            collected: ReadoutCalls::collected(&self.reads),
            next: self.path.next_record(),
            homes: self.path.allocation_ranges_snapshot(),
            plan_homes: self.path.plan_allocation_ranges_snapshot(),
            names: self.path.look_names(),
            devices_and_hosts: self.path.look_rows(),
            no_graph: self.path.look_no_graph(),
            frame_copies: self.path.frame_copy_count(),
            blocks_made: self.path.block_counts(),
            blocks_home: self.path.block_holder_counts(),
        }
    }

    /// `CheckedExecution::look_free_outboxes`.
    fn free_now(&self, d: usize) -> (r: Option<Vec<DevRange>>)
        ensures
            r is Some <==> d < parts_of(*self).path.free.len(),
            r matches Some(v) ==> v@ == parts_of(*self).path.free[d as int].reads@.map_values(
                |x: Outbox<B>| B::slot(&x.slot).range,
            ),
    {
        proof {
            lemma_parts_seen(*self);
        }
        self.path.look_free_outboxes(d)
    }

    /// `CheckedExecution::look_runs`.
    fn runs_now(&self, plan: usize) -> (r: Option<GhostPlanReplay>)
        ensures
            r is Some <==> plan < parts_of(*self).path.replays.len(),
            r matches Some(v) ==> matches_plan_replay(parts_of(*self).path.replays[plan as int], v),
    {
        proof {
            lemma_parts_seen(*self);
        }
        self.path.inspect_plan_replay(plan)
    }

    /// `CheckedExecution::look_output`.
    fn output_now(&self, n: HostOutputName) -> (r: Option<(u64, TensorData)>)
        requires
            self.holds(),
        ensures
            r matches Some(v) ==> ({
                let x = parts_of(*self).own.ghost_readouts();
                let i = x.places[n.number] as int;
                &&& x.places.contains_key(n.number) && 0 <= i < x.ready.len()
                &&& x.ready[i].record == v.0 && x.ready[i].out == v.1@
            }),
    {
        proof {
            self.lemma_readouts_holds();
            lemma_parts_seen(*self);
            parts_of(*self).own.lemma_reads();
        }
        let x = self.reads.find(n.number)?;
        let v = x.out.as_ref().to_data();
        proof {
            lemma_output_waits(self.reads, n.number);
        }
        Some((x.invocation.0, v))
    }

    /// `CheckedExecution::waiting_output_step`.
    fn output_step_now(&self, n: HostOutputName) -> (r: Option<u64>)
        requires
            self.holds(),
        ensures
            r matches Some(v) ==> ({
                let x = parts_of(*self).own.ghost_readouts();
                let i = x.places[n.number] as int;
                x.places.contains_key(n.number) && 0 <= i < x.ready.len() && x.ready[i].note.step
                    == v
            }),
    {
        proof {
            self.lemma_readouts_holds();
            lemma_parts_seen(*self);
            parts_of(*self).own.lemma_reads();
        }
        let x = self.reads.find(n.number)?;
        proof {
            lemma_output_waits(self.reads, n.number);
        }
        Some(x.note.step as u64)
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **What the session shows between two calls.**
    pub fn look(&self) -> (v: SessionShown<'_>)
        ensures
            shows(parts_of(self.execution_state()), v),
    {
        self.state_ref().take_snapshot()
    }

    /// What the session was opened with.
    pub fn look_startup(&self) -> (o: &VerifiedStartup<'a, L, R, F, B, K>)
        ensures
            *o == self.execution_state().startup(),
    {
        self.state_ref().path.startup_ref()
    }

    /// **The free outboxes of device `d`**, by their ranges. An outbox that a record in flight
    /// fills is not among them. `None`: no such device.
    pub fn look_free_outboxes(&self, d: usize) -> (r: Option<Vec<DevRange>>)
        ensures
            r is Some <==> d < parts_of(self.execution_state()).path.free.len(),
            r matches Some(v) ==> v@ == parts_of(
                self.execution_state(),
            ).path.free[d as int].reads@.map_values(|x: Outbox<B>| B::slot(&x.slot).range),
    {
        self.state_ref().free_now(d)
    }

    /// **How the records of plan `plan` replay**: the places of the capture and the slices.
    /// `for_reader::lemma_slice_for_reader` says what that means for a record that was sent.
    /// `None`: no such plan.
    pub fn look_runs(&self, plan: usize) -> (r: Option<GhostPlanReplay>)
        ensures
            r is Some <==> plan < parts_of(self.execution_state()).path.replays.len(),
            r matches Some(v) ==> matches_plan_replay(
                parts_of(self.execution_state()).path.replays[plan as int],
                v,
            ),
    {
        self.state_ref().runs_now(plan)
    }

    /// **The record and the value of the output that `n` names**, while it waits for its delivery.
    /// `None`: `readback` gave out no such name.
    pub fn look_output(&self, n: HostOutputName) -> (r: Option<(u64, TensorData)>)
        ensures
            r matches Some(v) ==> ({
                let x = parts_of(self.execution_state()).own.ghost_readouts();
                let i = x.places[n.number] as int;
                &&& x.places.contains_key(n.number) && 0 <= i < x.ready.len()
                &&& x.ready[i].record == v.0 && x.ready[i].out == v.1@
            }),
    {
        self.state_ref().output_now(n)
    }

    /// **The step that gave the output that `n` names**, while the output waits for its delivery.
    /// Two outputs of one record can have the same bytes.
    pub fn waiting_output_step(&self, n: HostOutputName) -> (r: Option<u64>)
        ensures
            r matches Some(v) ==> ({
                let x = parts_of(self.execution_state()).own.ghost_readouts();
                let i = x.places[n.number] as int;
                x.places.contains_key(n.number) && 0 <= i < x.ready.len() && x.ready[i].note.step
                    == v
            }),
    {
        self.state_ref().output_step_now(n)
    }
}

} // verus!

//! **What a record is submitted with and what it gives back**: the record (`InvocationToSubmit`),
//! the host memory it may use (`TransferSlots`: staging slots `StagingSlot` and outboxes `Outbox`),
//! the tickets it holds (`InvocationTickets`), and what it carries from event to event
//! (`SubmissionProgress`).
use super::work_list::WorkList;
use super::{SlotBytesLeft, LogOwner};
use coral_runtime_plugin::plugin::backend::{Backend, Device, InvocationFrame};
use coral_runtime_plugin::plugin::held::SeenEnd;
use coral_runtime_submission::tokens::Done;
use coral_spec::execution::run::Know;
use vstd::prelude::*;

verus! {

/// One invocation to submit: its number, its plan's events in order, and its frame (buffer bases,
/// parameter values).
pub struct InvocationToSubmit<'a> {
    /// The record's number.
    pub k: u64,
    /// The plan's events, in submission order; those that a graph replays have no entry in it.
    pub events: &'a WorkList<'a>,
    /// The record's arguments.
    pub frame: InvocationFrame,
}

/// A staging slot and the evidence that the last upload from it finished (none before its first
/// upload): the next host unit that fills the slot, and the upload after it, hold it. A slot and
/// its evidence travel together.
pub struct StagingSlot<B: Backend> {
    /// The slot.
    pub slot: B::Slot,
    /// The completion of the last upload from this slot, as the caller observed it (the ticket it
    /// comes from is named by `tickets_named`).
    pub last: Tracked<Option<B::Completed>>,
}

/// The host memory that a record may use on one device: staging slots for its uploads, slots for
/// its readbacks, and kept slots, each kind apart.
pub struct TransferSlots<B: Backend> {
    /// Staging slots, each with the evidence of the last upload from it. A host unit of the record
    /// fills one before its upload.
    pub stage: Vec<StagingSlot<B>>,
    /// Readback slots (outboxes), each with the `Done` of the host read that last used it.
    pub reads: Vec<Outbox<B>>,
    /// Kept slots, each filled by a copy and read by copies, each with the evidence of the last of
    /// either.
    pub kept: Vec<TrackedHostCacheSlot<B>>,
}

/// A slot that a copy fills and that copies read, as often as wanted, one after the other. It
/// carries the evidence of its last fill and of the last copy out of it, whichever came later (each
/// none before the first). The next copy into it or out of it holds both.
pub struct TrackedHostCacheSlot<B: Backend> {
    /// The slot.
    pub slot: B::Slot,
    /// The completion of the copy that filled it last.
    pub filled: Tracked<Option<B::Completed>>,
    /// The completion of the last copy out of it.
    pub sent: Tracked<Option<B::Completed>>,
}

/// A readback slot and the `Done` of the host read that last read it (none before its first): the
/// next readback into the slot holds it, so it waits on that read. A slot and its evidence travel
/// together.
pub struct Outbox<B: Backend> {
    /// The slot.
    pub slot: B::Slot,
    /// The `Done` of the host read that last read it.
    pub last: Tracked<Option<Done>>,
}

/// The evidence that a kept slot carried when a copy took it: its last fill's completion, and that
/// of the last copy out of it.
pub type HostCacheSlotEvidence<B> = Tracked<
    (Option<<B as Device>::Completed>, Option<<B as Device>::Completed>),
>;

/// The token sets one call held: its tickets' and its evidence's.
pub type HeldSets = (Seq<ISet<Know>>, Seq<ISet<Know>>);

/// What a submitted invocation holds: the tickets of its last launches, of its uploads and loads,
/// of its readbacks and of its copies of kept slots, and the end that later entries hold (`seen`).
pub struct InvocationTickets<B: Backend> {
    /// The record's number.
    pub record: u64,
    /// For each device that ended the record with a launch, the ticket of that launch: the session
    /// sees every device's stream finished through them.
    pub lasts: Vec<(usize, B::Ticket)>,
    /// The uploads' and loads' tickets (an upload's holds its slot).
    pub uploads: Vec<B::Ticket>,
    /// The readbacks' tickets in order, each holding its slot, at the outbox its event names
    /// (`reads_at`).
    pub reads: Vec<B::Ticket>,
    /// The tickets of its copies into kept slots and out of them, in order, each with its device
    /// and holding its slot.
    pub kept: Vec<(usize, B::Ticket)>,
    /// For each ticket of `kept`, the evidence that its slot carried when it was taken: of its last
    /// fill, and of the last copy out of it.
    pub host_cache_evidence: Vec<HostCacheSlotEvidence<B>>,
    /// The end that the entries hold from here on: the latest host unit's, or else the one that the
    /// record was given.
    pub seen: Tracked<Option<SeenEnd>>,
    /// Where each event's entry went: the log (a device's or a host's) and its position.
    pub placed: Ghost<Seq<(LogOwner, nat)>>,
    /// The token sets (tickets, `Done`s) each event's call held.
    pub held: Ghost<Seq<HeldSets>>,
    /// What each event left in its slot: a host unit, the slot's bytes after its run; any other
    /// event, nothing.
    pub left: Ghost<SlotBytesLeft>,
    /// The events the tickets of `lasts`, `uploads` and `reads` are of.
    pub ticket_events: Ghost<(Seq<nat>, Seq<nat>, Seq<nat>)>,
    /// The events the tickets of `kept` are of.
    pub kept_events: Ghost<Seq<nat>>,
}

/// What a record carries from event to event: what it has submitted so far.
pub struct SubmissionProgress<B: Backend> {
    /// The tickets so far, and the end that the next entries hold.
    pub out: InvocationTickets<B>,
}

} // verus!

//! The names that a session gives out. Each is a few plain numbers, which anybody can copy or make
//! up. So the session looks a name up at every use, and refuses one of another session, one that
//! was used up, and one that names nothing.

/// A step: the root of a request, or a step that a record added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepIdWire {
    /// The session that gave it out.
    pub session: u64,
    /// Its slot in the session's table of steps.
    pub slot: u64,
    /// Which of the slot's steps: a slot is used again after its step is dropped.
    pub generation: u64,
}

/// An output that a record brings back, before the record has finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReadbackId {
    /// The session that gave it out.
    pub session: u64,
    /// The record's number.
    pub record: u64,
    /// Which of the record's outputs, in the order of its batched requests.
    pub index: u64,
}

/// An output that has reached the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReadoutIdWire {
    /// The session that gave it out.
    pub session: u64,
    /// Its number.
    pub number: u64,
}

/// A request slot: a place among those that a session has for active requests, counted from 0. The
/// request in it may change from one record to the next.
/// ```compile_fail,E0308
/// use coral_runtime_requests::{BatchIndex, RequestSlot};
/// fn is_there(slot: RequestSlot, at: BatchIndex) -> bool {
///     slot == at
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestSlot(pub u16);

impl RequestSlot {
    /// Its place in a list with one entry for each request slot.
    pub fn index(self) -> usize {
        self.0.into()
    }
}

/// A batched request's place in its batch, counted from 0: the tables of the step name it so. It is
/// no [`RequestSlot`]: a request keeps its slot, and its place changes from batch to batch.
/// ```compile_fail,E0308
/// use coral_runtime_requests::{BatchIndex, PassValue};
/// fn first_of(slot: u32) -> PassValue {
///     PassValue::OwnFirst { batch_index: slot }
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchIndex(pub u32);

impl BatchIndex {
    /// Its place in a list with one entry for each request of the batch.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// The number under which a client sleeps until its request's stream has something new: the session
/// keeps it, and gives it back when the client has to be woken. It is no request's number: the
/// server counts the streams that its clients hold.
/// ```compile_fail,E0308
/// use coral_runtime_requests::{ReqIdWire, WaitingClient};
/// fn sleeps(request: ReqIdWire) -> WaitingClient {
///     request.number
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WaitingClient(pub u64);

/// **A plan invocation that was submitted**: what a submission gives back, and what the calls that
/// ask after one take. The numbers rise in the order of submission. It is no request's number and
/// no count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InvocationIdWire(pub u64);

/// A store of the session's state, such as the pages of the layers that read everything: the
/// engine's `StoreId`. It is no number of pages.
/// ```compile_fail,E0308
/// use coral_runtime_requests::{StoreIdWire, StoreSchema};
/// fn has_pages(units: &StoreSchema) -> StoreIdWire {
///     units.max_request_units
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoreIdWire(pub u32);

/// Which kind of auxiliary input, such as pictures, by its place in the decode rule's links. It is
/// no number of units and no plan's number.
/// ```compile_fail,E0308
/// use coral_runtime_requests::{AuxiliaryInputKind, StoreIdWire};
/// fn is_kind(kind: AuxiliaryInputKind, store: StoreIdWire) -> bool {
///     kind == store
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AuxiliaryInputKind(pub u32);

/// An admitted request. The numbers rise in the order of admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReqIdWire {
    /// The session that gave it out.
    pub session: u64,
    /// Its number.
    pub number: u64,
}

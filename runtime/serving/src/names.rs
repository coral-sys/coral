//! **A session's calls between the two forms**: the wire's names and answers, and the engine's.
//! Every value is taken apart field by field with no `..`, and every `match` lists each case, so a
//! field or a case that is added stops the build here.
//!
//! `<name>_of` is the definition of what a wire value means to the engine: read them, since no
//! proof can check them. Where a value holds a list, `<name>_as` says that a wire value and an
//! engine's value say the same. The lemmas beside them give each field, and say that the meaning
//! loses nothing: two wire values with one meaning are the same. So a move here drops, swaps and
//! invents nothing.
//!
//! No batched request is among them: what it takes in follows from its request slot, inside the
//! session.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use coral_runtime_execution::session::control::{CallErr, SessionFault, CallRefusal};
use coral_runtime_session::execution_state::names::{
    LetInRequest, InvocationId, GraphShape, RequestEndReason, LetIn, ReqName, StepName, StoreRoom,
};
use coral_runtime_table_checks::staged_facts::row_lists::RowLists;
use coral_runtime_plugin::plugin::backend::{place_at, Fault, FaultAt, FaultKind, FaultOrigin};
use coral_runtime_requests::{
    StoreIdWire, AdmittedRequestWire, AdmittedWire, CallErrWire, DeviceFaultWire, InvocationIdWire,
    FaultKindWire, FaultOriginWire, FaultWire, ReqIdWire, RowListsWire, ServerEndReason,
    StepIdWire, StepSchemaWire, StoreSchema, CallRefusalWire, WaitingClient,
};
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_session::execution_state::names::{PendingOutputName, HostOutputName},
    coral_runtime_requests::{ReadbackId, ReadoutIdWire},
};
use vstd::prelude::*;

verus! {

// ------------------------------------------------------------ What a wire value means: names
/// The step that `w` names.
pub closed spec fn step_of(w: StepIdWire) -> StepName {
    StepName { session: w.session, slot: w.slot, generation: w.generation }
}

/// The output in flight that `w` names.
pub closed spec fn readback_of(w: ReadbackId) -> PendingOutputName {
    PendingOutputName { session: w.session, record: w.record, index: w.index }
}

/// The output on the host that `w` names.
pub closed spec fn readout_of(w: ReadoutIdWire) -> HostOutputName {
    HostOutputName { session: w.session, number: w.number }
}

/// The plan invocation that `w` names.
pub closed spec fn execution_of(w: InvocationIdWire) -> InvocationId {
    InvocationId(w.0)
}

/// The request that `w` names.
pub closed spec fn req_of(w: ReqIdWire) -> ReqName {
    ReqName { session: w.session, number: w.number }
}

/// The outputs in flight that `w` names, in their order.
pub closed spec fn readbacks_of(w: Seq<ReadbackId>) -> Seq<PendingOutputName> {
    w.map_values(|x: ReadbackId| readback_of(x))
}

/// The outputs on the host that `w` names, in their order.
pub closed spec fn readouts_of(w: Seq<ReadoutIdWire>) -> Seq<HostOutputName> {
    w.map_values(|x: ReadoutIdWire| readout_of(x))
}

/// **What the names mean, field by field.**
pub proof fn lemma_names()
    ensures
        forall|w: StepIdWire| #[trigger]
            step_of(w) == (StepName { session: w.session, slot: w.slot, generation: w.generation }),
        forall|w: ReadbackId| #[trigger]
            readback_of(w) == (PendingOutputName {
                session: w.session,
                record: w.record,
                index: w.index,
            }),
        forall|w: ReadoutIdWire| #[trigger]
            readout_of(w) == (HostOutputName { session: w.session, number: w.number }),
        forall|w: InvocationIdWire| #[trigger] execution_of(w) == InvocationId(w.0),
        forall|w: ReqIdWire| #[trigger]
            req_of(w) == (ReqName { session: w.session, number: w.number }),
{
}

/// **Two names never become one.**
pub proof fn lemma_names_told_apart()
    ensures
        forall|a: StepIdWire, b: StepIdWire| #[trigger]
            step_of(a) == #[trigger] step_of(b) ==> a == b,
        forall|a: ReadbackId, b: ReadbackId| #[trigger]
            readback_of(a) == #[trigger] readback_of(b) ==> a == b,
        forall|a: ReadoutIdWire, b: ReadoutIdWire| #[trigger]
            readout_of(a) == #[trigger] readout_of(b) ==> a == b,
        forall|a: InvocationIdWire, b: InvocationIdWire| #[trigger]
            execution_of(a) == #[trigger] execution_of(b) ==> a == b,
        forall|a: ReqIdWire, b: ReqIdWire| #[trigger] req_of(a) == #[trigger] req_of(b) ==> a == b,
{
}

/// **What lists of names mean, one by one.**
pub proof fn lemma_lists()
    ensures
        forall|w: Seq<ReadbackId>| (#[trigger] readbacks_of(w)).len() == w.len(),
        forall|w: Seq<ReadbackId>, i: int|
            0 <= i < w.len() ==> #[trigger] readbacks_of(w)[i] == readback_of(w[i]),
        forall|w: Seq<ReadoutIdWire>| (#[trigger] readouts_of(w)).len() == w.len(),
        forall|w: Seq<ReadoutIdWire>, i: int|
            0 <= i < w.len() ==> #[trigger] readouts_of(w)[i] == readout_of(w[i]),
{
}

/// **Lists with one meaning are the same.**
pub proof fn lemma_lists_told_apart()
    ensures
        forall|a: Seq<ReadbackId>, b: Seq<ReadbackId>| #[trigger]
            readbacks_of(a) == #[trigger] readbacks_of(b) ==> a == b,
        forall|a: Seq<ReadoutIdWire>, b: Seq<ReadoutIdWire>| #[trigger]
            readouts_of(a) == #[trigger] readouts_of(b) ==> a == b,
{
    lemma_lists();
    assert forall|a: Seq<ReadbackId>, b: Seq<ReadbackId>| #[trigger]
        readbacks_of(a) == #[trigger] readbacks_of(b) implies a == b by {
        assert(a.len() == readbacks_of(a).len() && b.len() == readbacks_of(b).len());
        assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
            assert(readbacks_of(a)[i] == readbacks_of(b)[i]);
        }
        assert(a =~= b);
    }
    assert forall|a: Seq<ReadoutIdWire>, b: Seq<ReadoutIdWire>| #[trigger]
        readouts_of(a) == #[trigger] readouts_of(b) implies a == b by {
        assert(a.len() == readouts_of(a).len() && b.len() == readouts_of(b).len());
        assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
            assert(readouts_of(a)[i] == readouts_of(b)[i]);
        }
        assert(a =~= b);
    }
}

/// Why the caller ends a request.
pub closed spec fn leave_of(w: ServerEndReason) -> RequestEndReason {
    match w {
        ServerEndReason::Cancelled => RequestEndReason::Cancelled,
        ServerEndReason::Stopped => RequestEndReason::Shutdown,
        ServerEndReason::Unserved => RequestEndReason::Unserved,
    }
}

/// **The caller can end a request only as one that left, was shut down or could not be served**:
/// never as one that the step rule ended, and never as one that met a fault.
pub proof fn lemma_leave(w: ServerEndReason)
    ensures
        !(leave_of(w).end() is Done),
        !(leave_of(w).end() is Fault),
        w is Cancelled ==> leave_of(w).end() is Cancelled,
        w is Stopped ==> leave_of(w).end() is Shutdown,
        w is Unserved ==> leave_of(w).end() is Unserved,
{
    leave_of(w).lemma_end();
}

// ------------------------------------------------------------ What a wire value means: answers
/// `w` says of the requests let in what `r` says. It leaves their labels out, of which nothing is
/// promised.
pub closed spec fn let_in_as(w: AdmittedWire, r: LetIn<WaitingClient>) -> bool {
    &&& r.requests@.len() == w.requests@.len() && w.wake@ == r.wake@
    &&& forall|i: int|
        0 <= i < r.requests@.len() ==> #[trigger] r.requests@[i].root == step_of(
            w.requests@[i].root,
        )
}

/// The store that `w` tells of, with its room.
pub closed spec fn room_of(w: StoreSchema) -> StoreRoom {
    StoreRoom {
        store: w.store.0,
        cells: w.cells,
        units: w.max_request_units,
        width: w.width,
        window: w.window,
    }
}

/// `w` says of the step schema what `r` says.
pub closed spec fn shape_as(w: StepSchemaWire, r: GraphShape) -> bool {
    &&& w.edges@ == r.edges@ && w.chain == r.chain && w.feed == r.feed
    &&& w.stores@.len() == r.stores@.len()
    &&& forall|i: int| 0 <= i < r.stores@.len() ==> #[trigger] r.stores@[i] == room_of(w.stores@[i])
}

/// **What the answer to a look at the queue means, field by field.**
pub proof fn lemma_let_in(w: AdmittedWire, r: LetIn<WaitingClient>)
    requires
        let_in_as(w, r),
    ensures
        r.requests@.len() == w.requests@.len(),
        forall|i: int|
            0 <= i < r.requests@.len() ==> #[trigger] r.requests@[i].root == step_of(
                w.requests@[i].root,
            ),
        w.wake@ == r.wake@,
{
}

/// **What the shape of the step schema means, field by field.**
pub proof fn lemma_shape(w: StepSchemaWire, r: GraphShape)
    requires
        shape_as(w, r),
    ensures
        w.edges@ == r.edges@,
        w.chain == r.chain,
        w.feed == r.feed,
        w.stores@.len() == r.stores@.len(),
        forall|i: int|
            0 <= i < r.stores@.len() ==> #[trigger] r.stores@[i] == (StoreRoom {
                store: w.stores@[i].store.0,
                cells: w.stores@[i].cells,
                units: w.stores@[i].max_request_units,
                width: w.stores@[i].width,
                window: w.stores@[i].window,
            }),
{
}

/// The refusal that `w` names.
pub closed spec fn why_of(w: CallRefusalWire) -> CallRefusal {
    match w {
        CallRefusalWire::OtherSession => CallRefusal::OtherSession,
        CallRefusalWire::NotLive => CallRefusal::NotLive,
        CallRefusalWire::TokensDiffer => CallRefusal::TokensDiffer,
        CallRefusalWire::NotStored => CallRefusal::NotStored,
        CallRefusalWire::StepClaimed => CallRefusal::StepClaimed,
        CallRefusalWire::Empty => CallRefusal::Empty,
        CallRefusalWire::MixedOutputs => CallRefusal::MixedOutputs,
        CallRefusalWire::NotCompleted => CallRefusal::NotCompleted,
        CallRefusalWire::BadBinding => CallRefusal::BadBinding,
        CallRefusalWire::NoTokenInput => CallRefusal::NoTokenInput,
        CallRefusalWire::RoundOfSeveralSteps => CallRefusal::RoundOfSeveralSteps,
        CallRefusalWire::InputAlreadyComplete => CallRefusal::InputAlreadyComplete,
        CallRefusalWire::InputCompletedTwice => CallRefusal::InputCompletedTwice,
        CallRefusalWire::OutputNamedTwice => CallRefusal::OutputNamedTwice,
        CallRefusalWire::Unsupported => CallRefusal::Unsupported,
        CallRefusalWire::OutOfRange => CallRefusal::OutOfRange,
        CallRefusalWire::Full => CallRefusal::Full,
        CallRefusalWire::NoFreeBufferPart => CallRefusal::NoFreeBufferPart,
        CallRefusalWire::RecordInFlight => CallRefusal::RecordInFlight,
        CallRefusalWire::StatesUnkept => CallRefusal::StatesUnkept,
        CallRefusalWire::StateInsideBatchedRequest => CallRefusal::StateInsideBatchedRequest,
        CallRefusalWire::Faulted => CallRefusal::Faulted,
    }
}

/// `w` names the fault `f`. No fault of the engine is named `Panicked`: that one says that there is
/// no session left to ask, and only the running session tells it. A check of the server's own has
/// the engine's words; what a device's cause says is not promised.
pub closed spec fn fault_as(w: FaultWire, f: SessionFault) -> bool {
    match w {
        FaultWire::Device { cause: _ } => f is Device,
        FaultWire::Own { reason } => f == (SessionFault::Own { reason }),
        FaultWire::GivenUp => f is GivenUp,
        FaultWire::Panicked => false,
    }
}

/// `w` names the failure `e`: a refusal by its reason, a stop by its fault, and never one for the
/// other.
pub closed spec fn err_as(w: CallErrWire, e: CallErr) -> bool {
    match (w, e) {
        (CallErrWire::Refused(a), CallErr::Refused(b)) => why_of(a) == b,
        (CallErrWire::Stopped(a), CallErr::Stopped(b)) => fault_as(a, b),
        (CallErrWire::Refused(_), CallErr::Stopped(_)) => false,
        (CallErrWire::Stopped(_), CallErr::Refused(_)) => false,
    }
}

/// **What a fault means.**
pub proof fn lemma_fault(w: FaultWire, f: SessionFault)
    requires
        fault_as(w, f),
    ensures
        (w is Device) == (f is Device),
        (w is Own) == (f is Own),
        (w is GivenUp) == (f is GivenUp),
        !(w is Panicked),
{
}

/// **What a failure means**: a refusal is a refusal with its reason, a stop is a stop with its
/// fault, and none says that the state is lost.
pub proof fn lemma_err(w: CallErrWire, e: CallErr)
    requires
        err_as(w, e),
    ensures
        (w is Refused) == (e is Refused),
        w matches CallErrWire::Refused(why) ==> e == CallErr::Refused(why_of(why)),
        w matches CallErrWire::Stopped(why) ==> (e matches CallErr::Stopped(f) && fault_as(why, f)
            && !(why is Panicked)),
{
}

/// **Two refusals never become one**, and two faults only where they differ in the cause of a
/// device's.
pub proof fn lemma_errs_told_apart(a: CallErrWire, b: CallErrWire, e: CallErr)
    requires
        err_as(a, e),
        err_as(b, e),
    ensures
        a == b || (a matches CallErrWire::Stopped(x) && b matches CallErrWire::Stopped(y)
            && x is Device && y is Device),
{
}

// ------------------------------------------------------------ Names, into the engine
/// The step that `w` names.
pub(crate) fn step(w: StepIdWire) -> (n: StepName)
    ensures
        n == step_of(w),
{
    let StepIdWire { session, slot, generation } = w;
    StepName { session, slot, generation }
}

/// The plan invocation that `w` names.
pub(crate) fn execution(w: InvocationIdWire) -> (n: InvocationId)
    ensures
        n == execution_of(w) && n.0 == w.0,
{
    InvocationId(w.0)
}

/// The request that `w` names.
pub(crate) fn req(w: ReqIdWire) -> (n: ReqName)
    ensures
        n == req_of(w),
{
    let ReqIdWire { session, number } = w;
    ReqName { session, number }
}

/// What `f` gives for each of `w`, in their order.
pub(crate) fn each<A: Copy, B, F: Fn(A) -> B>(w: &[A], f: F) -> (out: Vec<B>)
    requires
        forall|a: A| #[trigger] f.requires((a,)),
    ensures
        out@.len() == w@.len(),
        forall|i: int| 0 <= i < w@.len() ==> f.ensures((w@[i],), #[trigger] out@[i]),
{
    let mut out: Vec<B> = Vec::with_capacity(w.len());
    let mut i: usize = 0;
    while i < w.len()
        invariant
            i <= w@.len() && out@.len() == i,
            forall|a: A| #[trigger] f.requires((a,)),
            forall|k: int| 0 <= k < i ==> f.ensures((w@[k],), #[trigger] out@[k]),
        decreases w@.len() - i,
    {
        out.push(f(w[i]));
        i += 1;
    }
    out
}

// ------------------------------------------------------------ Rows, into the engine
/// Why the server ends a request.
pub(crate) fn leave(w: ServerEndReason) -> (y: RequestEndReason)
    ensures
        y == leave_of(w),
        !(y.end() is Done),
        !(y.end() is Fault),
{
    proof {
        lemma_leave(w);
    }
    match w {
        ServerEndReason::Cancelled => RequestEndReason::Cancelled,
        ServerEndReason::Stopped => RequestEndReason::Shutdown,
        ServerEndReason::Unserved => RequestEndReason::Unserved,
    }
}

// ------------------------------------------------------------ Names, out of the engine
/// The step that `n` names.
pub(crate) fn step_out(n: StepName) -> (w: StepIdWire)
    ensures
        step_of(w) == n,
{
    let StepName { session, slot, generation } = n;
    StepIdWire { session, slot, generation }
}

/// The plan invocation that `n` names.
pub(crate) fn execution_out(n: InvocationId) -> (w: InvocationIdWire)
    ensures
        execution_of(w) == n,
{
    InvocationIdWire(n.0)
}

/// The request that `n` names.
pub(crate) fn req_out(n: ReqName) -> (w: ReqIdWire)
    ensures
        req_of(w) == n,
{
    let ReqName { session, number } = n;
    ReqIdWire { session, number }
}

/// A request that was let in.
fn admitted_out(r: LetInRequest) -> (w: AdmittedRequestWire)
    ensures
        step_of(w.root) == r.root,
{
    let LetInRequest { root, label } = r;
    AdmittedRequestWire { root: step_out(root), label }
}

// ------------------------------------------------------------ Answers, out of the engine
/// The requests that were let in.
pub(crate) fn let_in_out(r: LetIn<WaitingClient>) -> (w: AdmittedWire)
    ensures
        let_in_as(w, r),
{
    let LetIn { requests, wake } = r;
    AdmittedWire { requests: each(requests.as_slice(), admitted_out), wake }
}

/// A store, with its room.
fn store_out(s: StoreRoom) -> (w: StoreSchema)
    ensures
        s == room_of(w),
{
    let StoreRoom { store, cells, units, width, window } = s;
    StoreSchema { store: StoreIdWire(store), cells, max_request_units: units, width, window }
}

/// The shape of the step schema.
pub(crate) fn shape_out(s: GraphShape) -> (w: StepSchemaWire)
    ensures
        shape_as(w, s),
{
    let GraphShape { edges, chain, feed, stores } = s;
    StepSchemaWire { edges, chain, feed, stores: each(stores.as_slice(), store_out) }
}

/// The lists of a plan. Nothing is promised of them.
#[allow(clippy::manual_map, reason = "a closure would need a specification of its own")]
pub(crate) fn row_lists_out(l: Option<RowLists>) -> Option<RowListsWire> {
    match l {
        Some(RowLists { groups, rows, small, small_requests }) => Some(
            RowListsWire { groups, rows, small, small_requests },
        ),
        None => None,
    }
}

/// Why the engine refused.
pub(crate) fn why_out(e: CallRefusal) -> (w: CallRefusalWire)
    ensures
        why_of(w) == e,
{
    match e {
        CallRefusal::OtherSession => CallRefusalWire::OtherSession,
        CallRefusal::NotLive => CallRefusalWire::NotLive,
        CallRefusal::TokensDiffer => CallRefusalWire::TokensDiffer,
        CallRefusal::NotStored => CallRefusalWire::NotStored,
        CallRefusal::StepClaimed => CallRefusalWire::StepClaimed,
        CallRefusal::Empty => CallRefusalWire::Empty,
        CallRefusal::MixedOutputs => CallRefusalWire::MixedOutputs,
        CallRefusal::NotCompleted => CallRefusalWire::NotCompleted,
        CallRefusal::BadBinding => CallRefusalWire::BadBinding,
        CallRefusal::NoTokenInput => CallRefusalWire::NoTokenInput,
        CallRefusal::RoundOfSeveralSteps => CallRefusalWire::RoundOfSeveralSteps,
        CallRefusal::InputAlreadyComplete => CallRefusalWire::InputAlreadyComplete,
        CallRefusal::InputCompletedTwice => CallRefusalWire::InputCompletedTwice,
        CallRefusal::OutputNamedTwice => CallRefusalWire::OutputNamedTwice,
        CallRefusal::Unsupported => CallRefusalWire::Unsupported,
        CallRefusal::OutOfRange => CallRefusalWire::OutOfRange,
        CallRefusal::Full => CallRefusalWire::Full,
        CallRefusal::NoFreeBufferPart => CallRefusalWire::NoFreeBufferPart,
        CallRefusal::RecordInFlight => CallRefusalWire::RecordInFlight,
        CallRefusal::StatesUnkept => CallRefusalWire::StatesUnkept,
        CallRefusal::StateInsideBatchedRequest => CallRefusalWire::StateInsideBatchedRequest,
        CallRefusal::Faulted => CallRefusalWire::Faulted,
    }
}

/// Why the session stopped, with the cause of a device's fault.
pub(crate) fn fault_out(f: SessionFault) -> (w: FaultWire)
    ensures
        fault_as(w, f),
        !(w is Panicked),
{
    match f {
        SessionFault::Device(at) => fault_at_out(at),
        SessionFault::Own { reason } => FaultWire::Own { reason },
        SessionFault::GivenUp => FaultWire::GivenUp,
    }
}

/// The fault of a device of the session, with its place.
pub(crate) fn fault_at_out(at: FaultAt) -> (w: FaultWire)
    ensures
        w is Device,
{
    device_fault_out(at.fault, place_at(at.device))
}

/// A backend's fault in the wire's words, every field of it. `device`: the place of the device
/// whose fault it is, where that is known. The fault itself does not say it.
pub(crate) fn device_fault_out(f: Fault, device: Option<u32>) -> (w: FaultWire)
    ensures
        w is Device,
{
    let Fault { kind, origin, driver_code: _, reason, index } = f;
    let kind = match kind {
        FaultKind::NotEnqueued => FaultKindWire::NotEnqueued,
        FaultKind::MaybeEnqueued => FaultKindWire::MaybeEnqueued,
        FaultKind::Device => FaultKindWire::Device,
    };
    let origin = match origin {
        FaultOrigin::Contract => FaultOriginWire::Contract,
        FaultOrigin::Backend => FaultOriginWire::Backend,
        FaultOrigin::Driver => FaultOriginWire::Driver,
    };
    FaultWire::Device {
        cause: Some(DeviceFaultWire { device, kind, origin, code: f.code(), reason, index }),
    }
}

/// Why a call failed.
pub(crate) fn err_out(e: CallErr) -> (w: CallErrWire)
    ensures
        err_as(w, e),
        (w is Refused) == (e is Refused),
        w == CallErrWire::Refused(CallRefusalWire::Faulted) <==> e == CallErr::Refused(
            CallRefusal::Faulted,
        ),
        w != CallErrWire::Stopped(FaultWire::Panicked),
{
    match e {
        CallErr::Refused(why) => CallErrWire::Refused(why_out(why)),
        CallErr::Stopped(why) => CallErrWire::Stopped(fault_out(why)),
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn s(slot: u64) -> StepIdWire {
        StepIdWire {
            session: 7,
            slot,
            generation: slot + 100,
        }
    }

    /// Every name comes back as it went in, each number in its own place.
    #[test]
    fn names_keep_their_numbers() {
        let n = step(s(4));
        assert_eq!((n.session, n.slot, n.generation), (7, 4, 104));
        assert_eq!(step_out(n), s(4));
        let n = req(ReqIdWire {
            session: 1,
            number: 2,
        });
        assert_eq!(
            (n.session, n.number, req_out(n)),
            (
                1,
                2,
                ReqIdWire {
                    session: 1,
                    number: 2
                }
            )
        );
        let n = execution(InvocationIdWire(3));
        assert_eq!(
            (n, execution_out(n)),
            (InvocationId(3), InvocationIdWire(3))
        );
    }

    #[test]
    fn answers_keep_their_order_and_their_parts() {
        let r = let_in_out(LetIn {
            requests: [(1, 40), (2, 30)]
                .map(|(n, label)| LetInRequest {
                    root: step(s(n)),
                    label,
                })
                .to_vec(),
            wake: vec![WaitingClient(8), WaitingClient(9)],
        });
        assert_eq!(
            (
                r.requests
                    .iter()
                    .map(|r| (r.root, r.label))
                    .collect::<Vec<_>>(),
                r.wake
            ),
            (
                vec![(s(1), 40), (s(2), 30)],
                vec![WaitingClient(8), WaitingClient(9)]
            )
        );
        let rooms = [(3, 16, 40, 7, None), (9, 32, 50, 8, Some(5))];
        let of = |(store, cells, units, width, window)| StoreRoom {
            store,
            cells,
            units,
            width,
            window,
        };
        let stores = rooms.map(of).to_vec();
        let r = shape_out(GraphShape {
            edges: vec![50, 60],
            chain: 1,
            feed: Some(0),
            stores,
        });
        let stores = rooms.map(|(store, cells, pages, width, window)| StoreSchema {
            store: StoreIdWire(store),
            cells,
            max_request_units: pages,
            width,
            window,
        });
        assert_eq!(
            (r.edges, r.chain, r.feed, r.stores),
            (vec![50, 60], 1, Some(0), stores.to_vec())
        );
    }

    /// Two of the four numbers swapped would show here.
    #[test]
    fn the_lists_of_a_plan_keep_their_numbers() {
        let of = |groups, rows, small, small_requests| RowLists {
            groups,
            rows,
            small,
            small_requests,
        };
        let is = row_lists_out(Some(of(6, 256, 1, 32)));
        let want = RowListsWire {
            groups: 6,
            rows: 256,
            small: 1,
            small_requests: 32,
        };
        assert_eq!((is, row_lists_out(None)), (Some(want), None));
    }

    /// Two names swapped in one of the tables above would show here.
    #[test]
    fn each_reason_is_itself() {
        let whys = [
            (CallRefusal::OtherSession, CallRefusalWire::OtherSession),
            (CallRefusal::NotLive, CallRefusalWire::NotLive),
            (CallRefusal::TokensDiffer, CallRefusalWire::TokensDiffer),
            (CallRefusal::NotStored, CallRefusalWire::NotStored),
            (CallRefusal::StepClaimed, CallRefusalWire::StepClaimed),
            (CallRefusal::Empty, CallRefusalWire::Empty),
            (CallRefusal::MixedOutputs, CallRefusalWire::MixedOutputs),
            (CallRefusal::NotCompleted, CallRefusalWire::NotCompleted),
            (CallRefusal::BadBinding, CallRefusalWire::BadBinding),
            (CallRefusal::NoTokenInput, CallRefusalWire::NoTokenInput),
            (
                CallRefusal::RoundOfSeveralSteps,
                CallRefusalWire::RoundOfSeveralSteps,
            ),
            (
                CallRefusal::InputAlreadyComplete,
                CallRefusalWire::InputAlreadyComplete,
            ),
            (
                CallRefusal::InputCompletedTwice,
                CallRefusalWire::InputCompletedTwice,
            ),
            (
                CallRefusal::OutputNamedTwice,
                CallRefusalWire::OutputNamedTwice,
            ),
            (CallRefusal::Unsupported, CallRefusalWire::Unsupported),
            (CallRefusal::OutOfRange, CallRefusalWire::OutOfRange),
            (CallRefusal::Full, CallRefusalWire::Full),
            (
                CallRefusal::NoFreeBufferPart,
                CallRefusalWire::NoFreeBufferPart,
            ),
            (CallRefusal::RecordInFlight, CallRefusalWire::RecordInFlight),
            (CallRefusal::StatesUnkept, CallRefusalWire::StatesUnkept),
            (
                CallRefusal::StateInsideBatchedRequest,
                CallRefusalWire::StateInsideBatchedRequest,
            ),
            (CallRefusal::Faulted, CallRefusalWire::Faulted),
        ];
        for (engine, wire) in whys {
            assert_eq!(
                err_out(CallErr::Refused(engine)),
                CallErrWire::Refused(wire)
            );
        }
        let own = (
            SessionFault::Own { reason: "a check" },
            FaultWire::Own { reason: "a check" },
        );
        for (engine, wire) in [own, (SessionFault::GivenUp, FaultWire::GivenUp)] {
            assert_eq!(
                err_out(CallErr::Stopped(engine)),
                CallErrWire::Stopped(wire)
            );
        }
        assert!(matches!(
            leave(ServerEndReason::Cancelled),
            RequestEndReason::Cancelled
        ));
        assert!(matches!(
            leave(ServerEndReason::Stopped),
            RequestEndReason::Shutdown
        ));
        assert!(matches!(
            leave(ServerEndReason::Unserved),
            RequestEndReason::Unserved
        ));
    }

    /// **No field of a device's fault is lost on the way to the wire**: each kind, each origin, the
    /// driver's code only where the fault is the driver's, the words, the place and the device; by
    /// itself and as the reason for which a session stopped.
    #[test]
    fn a_devices_fault_keeps_its_cause() {
        let kinds = [
            (FaultKind::NotEnqueued, FaultKindWire::NotEnqueued),
            (FaultKind::MaybeEnqueued, FaultKindWire::MaybeEnqueued),
            (FaultKind::Device, FaultKindWire::Device),
        ];
        let origins = [
            (FaultOrigin::Contract, FaultOriginWire::Contract, None),
            (FaultOrigin::Backend, FaultOriginWire::Backend, None),
            (FaultOrigin::Driver, FaultOriginWire::Driver, Some(-7)),
        ];
        for (kind, kind_wire) in kinds {
            for (origin, origin_wire, code) in origins {
                for (index, device) in [(None, Some(1)), (Some(3), Some(2)), (None, None)] {
                    let f = Fault {
                        kind,
                        origin,
                        driver_code: code.unwrap_or(0),
                        reason: "a cause",
                        index,
                    };
                    let cause = DeviceFaultWire {
                        device,
                        kind: kind_wire,
                        origin: origin_wire,
                        code,
                        reason: "a cause",
                        index,
                    };
                    let told = FaultWire::Device { cause: Some(cause) };
                    assert_eq!(device_fault_out(f, device), told);
                    if let Some(d) = device {
                        let why = SessionFault::Device(FaultAt {
                            device: d as usize,
                            fault: f,
                        });
                        assert_eq!(err_out(CallErr::Stopped(why)), CallErrWire::Stopped(told));
                    }
                }
            }
        }
    }

    /// What each call may refuse for, and the name that the server reads. The names are written out
    /// by hand, in the order in which a call tests, and are not taken from the functions above.
    #[test]
    fn each_call_refuses_by_the_names_of_the_design() {
        type Named = (&'static str, CallRefusal, CallRefusalWire);
        const STOPPED: Named = ("Faulted", CallRefusal::Faulted, CallRefusalWire::Faulted);
        const OTHER: Named = (
            "WrongSession",
            CallRefusal::OtherSession,
            CallRefusalWire::OtherSession,
        );
        const TWICE: Named = (
            "DuplicateId",
            CallRefusal::OutputNamedTwice,
            CallRefusalWire::OutputNamedTwice,
        );
        const STALE: Named = ("StaleId", CallRefusal::NotLive, CallRefusalWire::NotLive);
        const EMPTY: Named = ("Empty", CallRefusal::Empty, CallRefusalWire::Empty);
        const MIXED: Named = (
            "MixedOutputs",
            CallRefusal::MixedOutputs,
            CallRefusalWire::MixedOutputs,
        );
        const TOO_MANY: Named = (
            "TooMany",
            CallRefusal::OutOfRange,
            CallRefusalWire::OutOfRange,
        );
        const WRONG_FEED: Named = (
            "WrongFeed",
            CallRefusal::TokensDiffer,
            CallRefusalWire::TokensDiffer,
        );
        const RUNNING: Named = (
            "NotCompleted",
            CallRefusal::NotCompleted,
            CallRefusalWire::NotCompleted,
        );
        const HELD: Named = (
            "PolicyHeld",
            CallRefusal::StepClaimed,
            CallRefusalWire::StepClaimed,
        );
        const ORDER: Named = (
            "OutOfOrder",
            CallRefusal::BadBinding,
            CallRefusalWire::BadBinding,
        );
        const NO_FEED: Named = (
            "Unsupported",
            CallRefusal::Unsupported,
            CallRefusalWire::Unsupported,
        );
        let table: [(&str, &[Named]); 4] = [
            (
                "deliver",
                &[
                    STOPPED, OTHER, TWICE, STALE, EMPTY, MIXED, TOO_MANY, WRONG_FEED, ORDER,
                    RUNNING,
                ],
            ),
            ("drop_step", &[STOPPED, OTHER, STALE, HELD]),
            ("readback", &[STOPPED, OTHER, STALE, RUNNING]),
            (
                "submit_plan",
                &[STOPPED, OTHER, TWICE, STALE, WRONG_FEED, RUNNING, NO_FEED],
            ),
        ];
        for (call, reasons) in table {
            for (class, engine, wire) in reasons {
                assert_eq!(
                    err_out(CallErr::Refused(*engine)),
                    CallErrWire::Refused(*wire),
                    "{call}: {class}"
                );
            }
            for (k, (class, _, wire)) in reasons.iter().enumerate() {
                let other = reasons[..k].iter().find(|(_, _, w)| w == wire);
                assert!(
                    other.is_none(),
                    "{call}: {class} has the name of another reason"
                );
            }
        }
    }
}

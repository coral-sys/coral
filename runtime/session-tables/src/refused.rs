//! Why a checked call was refused, and the values it hands back.
use vstd::prelude::*;

verus! {

/// Why the engine refused a call. A refusal changes nothing in the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallRefusal {
    /// A value was made by another session.
    OtherSession,
    /// The step ended without a usable output, so nothing may follow it.
    NotLive,
    /// The tokens of the chain are not the tokens of the request, or a fed token is not the output
    /// delivered before it.
    TokensDiffer,
    /// The request has no request slot that holds the steps it goes on from, or a state that it
    /// reads was not kept.
    NotStored,
    /// The verified policy holds the step.
    StepClaimed,
    /// The call names no output.
    Empty,
    /// The outputs are of two requests, or of two records.
    MixedOutputs,
    /// The record, or the output of the parent step, has not reached the host yet.
    NotCompleted,
    /// The values do not fit the graph or the plan.
    BadBinding,
    /// A batched request takes a token in, and the plan has no input for one: its rows go on from
    /// their parents alone, as the rounds of a block do.
    NoTokenInput,
    /// A batched request runs several steps where the answers are blocks written in rounds, and the
    /// plan leaves a state. All of these steps go on from one round, so none has the state of the
    /// one ahead of it.
    RoundOfSeveralSteps,
    /// The request's last input row is linked already. Only one link may take it in.
    InputAlreadyComplete,
    /// Two rows of one record take in the last input row of one request.
    InputCompletedTwice,
    /// One output is named twice.
    OutputNamedTwice,
    /// More or fewer than one parent on an edge. The core states one parent for each edge.
    Unsupported,
    /// A number is outside its range.
    OutOfRange,
    /// No room.
    Full,
    /// Each place on the device for what a request keeps between records is taken: by a request
    /// that is served, or by one whose last record has not finished. Nothing is wrong with the
    /// call; it can be made again when a record has finished.
    NoFreeBufferPart,
    /// The request has a record in flight, and its rule, which judges several outputs at once,
    /// takes one record at a time.
    RecordInFlight,
    /// Several steps of one request wait for a verdict, and the plan does not keep a state after
    /// each of them: after a refused step the request could not go on. Another plan may keep them.
    StatesUnkept,
    /// The state is not the one after the last step of its batched request, so a later step of the
    /// same record may have overwritten it. Only a state after all of a request's steps stays for
    /// other requests.
    StateInsideBatchedRequest,
    /// The engine has faulted.
    Faulted,
}

/// **One record at a time where outputs wait for a verdict**: a rule that judges `width` outputs at
/// once may send a request's next record only when none of its outputs waits for its verdict.
/// `unjudged` says whether one does (0: none), either on its way, or back and not yet delivered. A
/// rule that judges one output has no such limit.
pub fn check_next_record(width: usize, unjudged: usize) -> (r: Result<(), CallRefusal>)
    ensures
        r is Ok <==> (width > 1 ==> unjudged == 0),
        r matches Err(why) ==> why is RecordInFlight,
{
    let most = 0;
    if width > 1 && unjudged > most {
        return Err(CallRefusal::RecordInFlight);
    }
    Ok(())
}

/// A refused call: why, and whatever the call consumed.
pub struct Refused<T = ()> {
    /// Why.
    pub why: CallRefusal,
    /// The values the call took.
    pub back: T,
}

} // verus!
pub use call_err::{CallErr, SessionFault};

mod call_err {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::*;
    use coral_runtime_plugin::plugin::backend::FaultAt;

    verus! {

/// Why a session stopped for good, as the session itself knows it. A call that panicked leaves no
/// session to ask, so only the caller, who then holds none, can tell that. Nothing is promised of
/// what a fault or a reason says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionFault {
    /// A call to a device failed or was refused, by the vendor or by a rule of the backend:
    /// `Fault::origin` says whose word it is. The place is the device's in the session.
    Device(FaultAt),
    /// A check of the server's own refused to go on. No call to a device failed.
    Own {
        /// What was not as it has to be, in words for the operator.
        reason: &'static str,
    },
    /// The caller gave the session up.
    GivenUp,
}

/// Why a call of a session gave no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallErr {
    /// The call was refused. The session is as it was before.
    Refused(CallRefusal),
    /// The session stopped in this call, for good. What it had logged stays.
    Stopped(SessionFault),
}

impl CallErr {
    /// **What each call promises when it gives no answer.** `unchanged`: a reader of the session
    /// sees no difference to before the call. `running`: the session has not stopped. `grew`: its
    /// logs are the old ones, or longer.
    // verus-lint: allow(no-new-open-spec): the one shape of a refusal, which each call's ensures names
    pub open spec fn right(self, unchanged: bool, running: bool, grew: bool) -> bool {
        match self {
            CallErr::Refused(_) => unchanged,
            CallErr::Stopped(_) => !running && grew,
        }
    }
}

} // verus!
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_record_of_proposed_tokens_waits_and_one_token_at_a_time_does_not() {
        assert_eq!(check_next_record(4, 0), Ok(()));
        assert_eq!(check_next_record(4, 1), Err(CallRefusal::RecordInFlight));
        assert_eq!(check_next_record(1, 3), Ok(()));
    }
}

//! Why the engine refuses.

/// Why a request was refused, before any output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitErrorWire {
    /// The request names no decode rule of the deployment, or the rule does not serve it.
    Invalid,
    /// The request may take more steps than the deployment has places for one request.
    TooLarge {
        /// The steps it may take, or the largest `u64` when the count does not fit one.
        asked: u64,
        /// The most steps of one request, as set when the session was opened.
        limit: u64,
    },
    /// A token of the request's input does not fit the number format of the graph's input node.
    OutOfRange {
        /// The index of the first word that does not fit, counted from 0 over the words of the
        /// input tensor.
        position: u64,
    },
    /// Its auxiliary inputs do not fit the prompt.
    AuxiliaryInputRefused {
        /// Why.
        why: AuxiliaryInputRefusalWire,
        /// Where: which input, row or kind, as `why` says.
        at: u64,
    },
    /// The engine has no room for it now.
    Busy,
    /// The engine has faulted.
    Faulted,
}

/// Why a request's auxiliary inputs do not fit its prompt. Each variant says what `at` of
/// [`SubmitErrorWire::AuxiliaryInputRefused`] counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxiliaryInputRefusalWire {
    /// The request has no prompt.
    NoPrompt,
    /// An input beside the prompt has a name that no kind of the model has. `at`: the input.
    UnknownName,
    /// A value has another number format, other dimensions or another number of bytes than its kind
    /// asks for. `at`: the input.
    OtherForm,
    /// The prompt is not a list with one integer in each row.
    NoWords,
    /// The places of a value in the prompt are not whole, or they stand directly beside those of
    /// another value or at the prompt's end. `at`: the row of the prompt.
    BrokenRun,
    /// There are more or fewer values of a kind than the prompt has places for. `at`: the kind.
    OtherCount,
    /// The session has used up its numbers for new values and takes none until it starts anew.
    /// `at`: the input.
    NoNumber,
}

/// Why a session refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallRefusalWire {
    /// A name was given out by another session.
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
    /// A batched request takes a token in, and the plan has no input for one: it runs only rows
    /// that go on from their parents alone, as the rounds of a block do.
    NoTokenInput,
    /// A batched request runs several steps where the answers are blocks written in rounds, and the
    /// plan leaves a state. All of these steps go on from one round.
    RoundOfSeveralSteps,
    /// The request's last input row is linked already. Only one link may take it in.
    InputAlreadyComplete,
    /// Two rows of one record take in the last input row of one request.
    InputCompletedTwice,
    /// One output is named twice.
    OutputNamedTwice,
    /// More or fewer than one parent on an edge.
    Unsupported,
    /// A number is outside its range.
    OutOfRange,
    /// No room.
    Full,
    /// Every place on the device for what a request keeps between records is taken. The call can be
    /// repeated once a record has finished.
    NoFreeBufferPart,
    /// The request has a record in flight, and its rule takes one at a time. The call can be
    /// repeated once that record has finished.
    RecordInFlight,
    /// Several steps of one request wait for a verdict, and the plan does not keep a state after
    /// each of them. Another plan may.
    StatesUnkept,
    /// The state is not the one after the last step of its batched request, so it is not kept for
    /// other requests.
    StateInsideBatchedRequest,
    /// The engine has faulted.
    Faulted,
}

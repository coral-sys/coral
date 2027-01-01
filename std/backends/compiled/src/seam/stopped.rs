//! **Why a call was not done, as data** ([`CallStopped`]), and what the session is told of it
//! ([`LastWords`]). Whoever reads a refusal here finds that all is as it was; whoever reads an end
//! finds that nobody can speak for the device any more. Which of the two it is stands in the type,
//! and the words for an operator are made at one place, by a trait that promises nothing
//! ([`OperatorWords`]).
use super::words;
use crate::own::{ArrayAsked, OwnerEnd, OwnerError, OwnerRefusal};
use coral_backend_compiled_driver::arrays::Waited;
use coral_backend_compiled_driver::refusal::DriverError;
use coral_plan_schema::program::ElementWire;
use coral_runtime_plugin::plugin::backend::{Fault, FaultKind, FaultOrigin};
use vstd::prelude::*;

mod texts;

verus! {

/// **Why a call was not done**, for this folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallStopped {
    /// It was refused, and all is as it was.
    Refused(&'static str),
    /// It was refused, and all is as it was. This has more to say than fixed words can.
    InFull(Box<RefusalSaid>),
    /// Nobody can say what the device did, or it said that it failed.
    Lost(Cause),
}

/// What a refusal has to say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RefusalSaid {
    /// The driver refused a call.
    Driver(DriverSaid),
    /// A range is not what was asked of it.
    Range(RangeSaid),
}

/// The cause of an end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cause {
    /// One text for every such end.
    Fixed(&'static str),
    /// A call of the driver failed, or refused where something had changed already.
    Driver(Box<DriverSaid>),
    /// The arrays' owner has ended.
    Owner(Box<OwnerEnd>),
    /// The arrays' owner refused a call where something had changed already.
    Refusal(Box<OwnerRefusal>),
}

/// What the driver said to a call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverSaid {
    /// The call.
    pub call: &'static str,
    /// The array that it was about, if it was about one.
    pub array: Option<ArrayAsked>,
    /// The driver's error.
    pub why: DriverError,
}

/// The first bytes of a program's digest, which name it to an operator.
pub type ProgramName = [u8; 8];

/// Who asks for a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeAsker {
    /// A program, for this argument.
    Argument(ProgramName, usize),
    /// A program, for this result.
    Result(ProgramName, usize),
    /// An upload.
    Upload,
    /// A readback.
    Readback,
}

/// A range, by its allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangePlace {
    /// Its first address.
    pub at: u64,
    /// Its bytes.
    pub len: u64,
    /// The allocation that it begins in, if there is one.
    pub own: Option<OwnPlace>,
}

/// Where a range begins in an allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnPlace {
    /// The allocation, counted from 0 in the order in which they were asked for.
    pub number: usize,
    /// Its bytes.
    pub len: u64,
    /// The range's first byte in it.
    pub from: u64,
}

/// What lies over a range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LiesThere {
    /// Bytes of the host.
    HostBytes,
    /// An array.
    Array {
        /// Its format.
        element: ElementWire,
        /// Its lengths.
        shape: Vec<u64>,
        /// The program that laid it. One that got it for good and gave it back in place is not
        /// named. `None`: the host gave its bytes.
        by: Option<ProgramName>,
    },
    /// The map names it, and nobody has it.
    Unknown,
}

/// A piece of the range that was asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PieceThere {
    /// What lies there.
    pub lies: LiesThere,
    /// All of its own range.
    pub over: RangePlace,
    /// The bytes of the piece.
    pub len: u64,
    /// The piece's first byte in that.
    pub from: u64,
}

/// **A range that is not what was asked of it.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RangeSaid {
    /// The fixed words.
    pub why: &'static str,
    /// Who asked.
    pub asks: RangeAsker,
    /// For which range.
    pub range: RangePlace,
    /// What lies there: the first pieces of it.
    pub there: Vec<PieceThere>,
    /// How many pieces there are in all.
    pub pieces: usize,
}

/// **Who makes the words that an operator reads**, and keeps them for the life of the process. It
/// promises nothing, and nothing is decided by what it gives.
pub trait OperatorWords {
    /// All that there is to say of it.
    fn kept(why: &CallStopped) -> &'static str;
}

impl RefusalSaid {
    fn code(&self) -> i32 {
        match self {
            RefusalSaid::Driver(said) => said.why.code,
            RefusalSaid::Range(_) => 0,
        }
    }

    /// The fixed words, for every such refusal of a handle after the first.
    fn fixed(&self) -> &'static str {
        match self {
            RefusalSaid::Driver(_) => words::DRIVER_REFUSED,
            RefusalSaid::Range(said) => said.why,
        }
    }
}

impl Cause {
    fn code(&self) -> i32 {
        match self {
            Cause::Fixed(_) | Cause::Refusal(_) => 0,
            Cause::Driver(said) => said.why.code,
            Cause::Owner(end) => match &**end {
                OwnerEnd::Uncertain { why, .. }
                | OwnerEnd::StepFailed(why)
                | OwnerEnd::ReadFailed(why)
                | OwnerEnd::CopyFailed { why, .. }
                | OwnerEnd::FreeFailed(why) => why.code,
                OwnerEnd::WrongAnswer(_)
                | OwnerEnd::StateWrong(_)
                | OwnerEnd::CopyLate(_)
                | OwnerEnd::CallLate(_)
                | OwnerEnd::CallPanicked => 0,
            },
        }
    }
}

impl CallStopped {
    /// Nobody can speak for the device any more. Else it was a refusal, and all is as it was.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn lost_it(&self) -> bool {
        self is Lost
    }

    /// The end of a device for a cause that is not the driver's.
    pub fn lost(why: &'static str) -> (r: Self)
        ensures
            r.lost_it(),
    {
        CallStopped::Lost(Cause::Fixed(why))
    }

    /// Whether the device is not to be used any more.
    pub fn is_lost(&self) -> (r: bool)
        ensures
            r == self.lost_it(),
    {
        match self {
            CallStopped::Lost(_) => true,
            CallStopped::Refused(_) | CallStopped::InFull(_) => false,
        }
    }

    /// The driver's code, or 0.
    fn code(&self) -> i32 {
        match self {
            CallStopped::Refused(_) => 0,
            CallStopped::InFull(said) => said.code(),
            CallStopped::Lost(cause) => cause.code(),
        }
    }
}

/// **Words with the driver's code**: what an ended handle says to every call, or what one refusal
/// of the driver's says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LastWords {
    /// The driver's code, or 0.
    pub code: i32,
    /// The cause.
    pub why: &'static str,
}

impl LastWords {
    /// The words of an end, or of a refusal. A text that is made for it is kept for the life of the
    /// process, so this is asked once a handle for each of the two.
    pub fn of<S: OperatorWords>(why: &CallStopped) -> Self {
        LastWords { code: why.code(), why: S::kept(why) }
    }

    /// The words of a refusal whose full text nobody hears any more.
    pub fn fixed(said: &RefusalSaid) -> Self {
        LastWords { code: said.code(), why: said.fixed() }
    }

    /// The fault that the session is told.
    pub fn fault(self, kind: FaultKind) -> (r: Fault)
        ensures
            r.kind == kind,
    {
        let origin = if self.code == 0 {
            FaultOrigin::Backend
        } else {
            FaultOrigin::Driver
        };
        Fault { kind, origin, driver_code: self.code, reason: self.why, index: None }
    }
}

/// The fault of a call that was refused, or that failed for a cause with fixed words.
pub fn fault(kind: FaultKind, why: &'static str) -> (r: Fault)
    ensures
        r.kind == kind,
{
    Fault::ours(kind, FaultOrigin::Backend, why, None)
}

/// A wait that did not end in time ends the device.
pub fn in_time(waited: Waited) -> (r: Result<bool, CallStopped>)
    ensures
        waited is Done ==> r == Ok::<bool, CallStopped>(true),
        waited is Late ==> (r matches Err(why) && why.lost_it()),
{
    match waited {
        Waited::Done => Ok(true),
        Waited::Late => Err(CallStopped::lost(words::TOO_LATE)),
    }
}

/// What the arrays' owner answered.
pub fn told<T>(answer: Result<T, OwnerError>) -> (r: Result<T, CallStopped>)
    ensures
        answer matches Ok(it) ==> r == Ok::<T, CallStopped>(it),
        answer matches Err(e) ==> (r matches Err(why) && why.lost_it() == (e is Ended)),
{
    match answer {
        Ok(it) => Ok(it),
        Err(OwnerError::Refused(OwnerRefusal::Driver { call, array, why })) => Err(
            CallStopped::InFull(Box::new(RefusalSaid::Driver(DriverSaid { call, array, why }))),
        ),
        Err(OwnerError::Refused(why)) => Err(CallStopped::Refused(refusal(&why))),
        Err(OwnerError::Ended(why)) => Err(CallStopped::Lost(Cause::Owner(Box::new(why)))),
    }
}

/// What the arrays' owner answered after a call that already changed something: a refusal is an end
/// then, by the owner's words.
pub fn told_after<T>(answer: Result<T, OwnerError>) -> (r: Result<T, CallStopped>)
    ensures
        answer matches Ok(it) ==> r == Ok::<T, CallStopped>(it),
        answer is Err ==> (r matches Err(why) && why.lost_it()),
{
    match answer {
        Ok(it) => Ok(it),
        Err(OwnerError::Refused(OwnerRefusal::Driver { call, array, why })) => Err(
            CallStopped::Lost(Cause::Driver(Box::new(DriverSaid { call, array, why }))),
        ),
        Err(OwnerError::Refused(why)) => Err(CallStopped::Lost(Cause::Refusal(Box::new(why)))),
        Err(OwnerError::Ended(why)) => Err(CallStopped::Lost(Cause::Owner(Box::new(why)))),
    }
}

fn refusal(why: &OwnerRefusal) -> &'static str {
    match why {
        OwnerRefusal::TooManySteps { .. } => words::TOO_MANY_STEPS,
        OwnerRefusal::DonatedTwice(_) | OwnerRefusal::DonatedAndLent(_) => words::TAKEN_TWICE,
        _ => words::OWNER_REFUSED,
    }
}

/// The end by an error of the driver's: our words, the call, and the driver's own message.
pub fn by_the_driver(call: &'static str, why: DriverError) -> (r: CallStopped)
    ensures
        r.lost_it(),
{
    CallStopped::Lost(Cause::Driver(Box::new(DriverSaid { call, array: None, why })))
}

} // verus!

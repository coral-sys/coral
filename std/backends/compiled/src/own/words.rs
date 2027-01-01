//! What is asked of the owner of a device, and what it answers: ids, requests, refusals, ends.
use std::fmt;
use std::time::Duration;

use coral_backend_compiled_driver::refusal::DriverError;
use vstd::prelude::*;

use super::ids::{DeviceValue, LoadedProgram, StepTicket};
pub use variants::{OwnerEnd, OwnerError, OwnerRefusal, ReadTaken, RequestPlace, ResultGoes, Unended};

verus! {

/// **One chip's part of a step.**
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChipValues {
    /// The value that each argument takes, in the program's order.
    pub takes: Vec<DeviceValue>,
    /// Where each result goes, in the program's order.
    pub gives: Vec<ResultGoes>,
}

/// **One execution of a program.** Whether an argument is lent or donated is the program's to say,
/// so it is not asked here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRequest {
    /// The program.
    pub program: LoadedProgram,
    /// One part for each chip.
    pub chips: Vec<ChipValues>,
}

/// **What a submit gave.**
#[derive(Debug, PartialEq, Eq)]
pub struct SentStep {
    /// The step.
    pub ticket: StepTicket,
    /// The new values, one for each [`ResultGoes::New`] in the order of the request: chip by chip,
    /// and result by result.
    pub made: Vec<DeviceValue>,
}

/// What a value holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueHolds {
    /// Nothing yet, or nothing any more.
    Nothing,
    /// Bytes on the host that no chip has yet.
    HostBytes,
    /// An array of its chip. The step that makes it may still run.
    DeviceArray,
}

/// **The limits of an owner.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnerLimits {
    /// How many steps may be in flight. At least 1.
    pub steps_in_flight: usize,
    /// How long one wait of a caller lasts at most.
    pub wait: Duration,
    /// How long a call of the driver may take, over what it was told to wait. After that the device
    /// is not usable any more. It has to cover the driver's close, which can take seconds.
    pub call: Duration,
    /// How long after that limit the process still waits for the call before it ends.
    pub end: Duration,
}

/// One array that the driver was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArrayAsked {
    /// Its chip.
    pub chip: usize,
    /// Its bytes.
    pub bytes: u64,
}

/// **How a close ended.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClosedDevice {
    /// `Ok`: the driver says that nothing of this process runs on the device any more. `Err`: the
    /// device did not come to rest.
    pub at_rest: Result<(), DriverError>,
    /// What did not end in order before that. Empty after a clean session.
    pub left: Vec<Unended>,
}

/// What can only refuse a request, as its answer.
pub(super) fn or_refused<T>(gave: Result<T, OwnerRefusal>) -> (r: Result<T, OwnerError>)
    ensures
        gave matches Ok(x) ==> r == Ok::<T, OwnerError>(x),
        gave matches Err(why) ==> r == Err::<T, OwnerError>(OwnerError::Refused(why)),
{
    match gave {
        Ok(gave) => Ok(gave),
        Err(why) => Err(OwnerError::Refused(why)),
    }
}

/// What can only end an owner, as the answer of a request.
pub(super) fn or_end<T>(gave: Result<T, OwnerEnd>) -> (r: Result<T, OwnerError>)
    ensures
        gave matches Ok(x) ==> r == Ok::<T, OwnerError>(x),
        gave matches Err(why) ==> r == Err::<T, OwnerError>(OwnerError::Ended(why)),
{
    match gave {
        Ok(gave) => Ok(gave),
        Err(why) => Err(OwnerError::Ended(why)),
    }
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors that Verus makes for them.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use super::ArrayAsked;
    use crate::own::ids::{DeviceValue, LoadedProgram, ReadTicket};
    use coral_backend_compiled_driver::arrays::ArrayType;
    use coral_backend_compiled_driver::refusal::DriverError;
    use vstd::prelude::*;

    verus! {

/// **Where a result of a step goes.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultGoes {
    /// Into this value, such as the one that the program took for good. What it held before is
    /// freed.
    Into(DeviceValue),
    /// Into a new value, of the result's chip and type.
    New,
    /// To nobody: it is freed when the step is over.
    Nowhere,
}

/// What a read-back gave.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadTaken {
    /// The value as it was when the read-back began.
    Bytes(Vec<u8>),
    /// It is not over yet. Nothing changed, and the ticket is as good as before.
    Running(ReadTicket),
}

/// Where a value stands in a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestPlace {
    /// Argument `at` of chip `chip`.
    Argument {
        /// The chip.
        chip: usize,
        /// The argument.
        at: usize,
    },
    /// Result `at` of chip `chip`.
    Result {
        /// The chip.
        chip: usize,
        /// The result.
        at: usize,
    },
}

/// **Why a request was refused.** Every value, program and step is as it was before.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnerRefusal {
    /// The device has no such chip.
    NoSuchChip {
        /// The chip that was asked for.
        chip: usize,
        /// How many there are.
        chips: usize,
    },
    /// The type's size does not fit a number.
    TooLarge(ArrayType),
    /// No place is left for one more value or program.
    TooMany,
    /// No value has this id, or it was freed.
    NoSuchValue(DeviceValue),
    /// No program has this id.
    NoSuchProgram(LoadedProgram),
    /// A value is put whole.
    WrongLength {
        /// The value.
        value: DeviceValue,
        /// How many bytes were given.
        given: u64,
        /// How many it has.
        has: u64,
    },
    /// The value holds nothing.
    Empty(DeviceValue),
    /// The request has parts for another number of chips.
    WrongChipCount {
        /// How many parts there are.
        given: usize,
        /// How many chips there are.
        chips: usize,
    },
    /// A chip got another number of arguments than the program takes.
    WrongArgumentCount {
        /// The chip.
        chip: usize,
        /// How many it got.
        given: usize,
        /// How many the program takes.
        takes: usize,
    },
    /// A chip has places for another number of results than the program gives.
    WrongResultCount {
        /// The chip.
        chip: usize,
        /// How many places it has.
        given: usize,
        /// How many the program gives.
        gives: usize,
    },
    /// The value lies on another chip than the one that it is named for.
    OtherChip {
        /// Where it was named.
        place: RequestPlace,
        /// The value.
        value: DeviceValue,
        /// Its chip.
        lies_on: usize,
    },
    /// The value has another type than the program has there.
    OtherType {
        /// Where it was named.
        place: RequestPlace,
        /// The value.
        value: DeviceValue,
        /// Its type.
        is: ArrayType,
        /// The program's.
        asked: ArrayType,
    },
    /// The program takes the value for good, and the request names it for two arguments.
    DonatedTwice(DeviceValue),
    /// The program takes the value for good at one argument, and only reads it at another.
    DonatedAndLent(DeviceValue),
    /// Two results go into one value.
    GivenTwice(DeviceValue),
    /// As many steps are in flight as the owner allows.
    TooManySteps {
        /// The limit.
        limit: usize,
    },
    /// The driver refused the call, and nothing was begun.
    Driver {
        /// The function of the driver.
        call: &'static str,
        /// The array that it was about, if it was about one.
        array: Option<ArrayAsked>,
        /// What the driver says.
        why: DriverError,
    },
    /// The limits allow no step at all.
    NoStepAllowed,
    /// The device has no chip.
    NoChip,
    /// The thread of the watch did not start.
    NoWatch,
    /// No read-back has this ticket.
    NoSuchRead,
}

/// **Why the owner gave all its arrays up.** Nothing of the device is used after that but its
/// close.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnerEnd {
    /// The library gave an error, so the device may have begun an execution or a copy, and nobody
    /// can speak for it.
    Uncertain {
        /// The function of the driver.
        call: &'static str,
        /// The array that it was about, if it was about one.
        array: Option<ArrayAsked>,
        /// What the driver says.
        why: DriverError,
    },
    /// A step failed as it ran.
    StepFailed(DriverError),
    /// A read-back failed as it ran, or its bytes did not come.
    ReadFailed(DriverError),
    /// Bytes that were sent to a chip did not come.
    CopyFailed {
        /// The array.
        array: Option<ArrayAsked>,
        /// What the driver says.
        why: DriverError,
    },
    /// Bytes that were sent to a chip had not come within the owner's limit, and nothing can go on
    /// without them.
    CopyLate(Option<ArrayAsked>),
    /// An array could not be freed.
    FreeFailed(DriverError),
    /// The driver gave back something else than its interface says.
    WrongAnswer(&'static str),
    /// The owner's own state is not what its decision found.
    StateWrong(&'static str),
    /// The call of this function of the driver came back after its limit.
    CallLate(&'static str),
    /// A call of the driver did not return: it panicked.
    CallPanicked,
}

/// **Why a request was not done.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnerError {
    /// It was refused, and all is as it was.
    Refused(OwnerRefusal),
    /// The owner holds no array any more, since this call or an earlier one. Only its close is
    /// left.
    Ended(OwnerEnd),
}

/// Something that a close did not end in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unended {
    /// The owner had given its arrays up before.
    Ended(OwnerEnd),
    /// So many steps were not seen to end.
    Steps(usize),
    /// So many read-backs were not seen to end.
    Reads(usize),
    /// So many copies to the chips were not seen to end.
    Copies(usize),
    /// So many arrays were not freed. Those that an uncertain step took are not among them.
    Arrays(usize),
    /// So many programs were not unloaded.
    Programs(usize),
}

} // verus!
}

impl fmt::Display for RequestPlace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RequestPlace::Argument { chip, at } => write!(f, "argument {at} of chip {chip}"),
            RequestPlace::Result { chip, at } => write!(f, "result {at} of chip {chip}"),
        }
    }
}

impl fmt::Display for ArrayAsked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} bytes on chip {}", self.bytes, self.chip)
    }
}

impl fmt::Display for OwnerRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OwnerRefusal::NoSuchChip { chip, chips } => {
                write!(f, "there is no chip {chip}: the device has {chips}")
            }
            OwnerRefusal::TooLarge(of) => write!(f, "the size of {of:?} does not fit a number"),
            OwnerRefusal::TooMany => f.write_str("no place is left for one more"),
            OwnerRefusal::NoSuchValue(value) => write!(f, "there is no {value}"),
            OwnerRefusal::NoSuchProgram(program) => write!(f, "there is no {program}"),
            OwnerRefusal::WrongLength { value, given, has } => {
                write!(f, "{value} has {has} bytes, and {given} were given")
            }
            OwnerRefusal::Empty(value) => write!(f, "{value} holds nothing"),
            OwnerRefusal::WrongChipCount { given, chips } => {
                write!(f, "a step for {given} chips, and the device has {chips}")
            }
            OwnerRefusal::WrongArgumentCount { chip, given, takes } => write!(
                f,
                "chip {chip} was given {given} arguments, and the program takes {takes}"
            ),
            OwnerRefusal::WrongResultCount { chip, given, gives } => write!(
                f,
                "chip {chip} has places for {given} results, and the program gives {gives}"
            ),
            OwnerRefusal::OtherChip {
                place,
                value,
                lies_on,
            } => write!(f, "{place} is {value}, which lies on chip {lies_on}"),
            OwnerRefusal::OtherType {
                place,
                value,
                is,
                asked,
            } => write!(
                f,
                "{place} is {value}, which is {is:?}, and the program has {asked:?} there"
            ),
            OwnerRefusal::DonatedTwice(value) => {
                write!(f, "the program would take {value} for good twice")
            }
            OwnerRefusal::DonatedAndLent(value) => write!(
                f,
                "the program would take {value} for good and read it in the same step"
            ),
            OwnerRefusal::GivenTwice(value) => write!(f, "two results go into {value}"),
            OwnerRefusal::TooManySteps { limit } => {
                write!(f, "{limit} steps are in flight, which is the limit")
            }
            OwnerRefusal::Driver {
                call,
                array: None,
                why,
            } => write!(f, "the driver refused {call}: {why}"),
            OwnerRefusal::Driver {
                call,
                array: Some(array),
                why,
            } => write!(f, "the driver refused {call} of {array}: {why}"),
            OwnerRefusal::NoStepAllowed => f.write_str("the limits allow no step in flight"),
            OwnerRefusal::NoChip => f.write_str("the device has no chip"),
            OwnerRefusal::NoWatch => f.write_str("the thread of the watch did not start"),
            OwnerRefusal::NoSuchRead => f.write_str("no read-back has this ticket"),
        }
    }
}

impl fmt::Display for OwnerEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OwnerEnd::Uncertain {
                call,
                array: None,
                why,
            } => write!(f, "nobody knows what the device did after {call}: {why}"),
            OwnerEnd::Uncertain {
                call,
                array: Some(array),
                why,
            } => write!(
                f,
                "nobody knows what the device did after {call} of {array}: {why}"
            ),
            OwnerEnd::StepFailed(why) => write!(f, "a step failed: {why}"),
            OwnerEnd::ReadFailed(why) => write!(f, "a read-back failed: {why}"),
            OwnerEnd::CopyFailed { array: None, why } => {
                write!(f, "a copy to a chip failed: {why}")
            }
            OwnerEnd::CopyFailed {
                array: Some(array),
                why,
            } => write!(f, "a copy of {array} failed: {why}"),
            OwnerEnd::CopyLate(None) => {
                f.write_str("a copy to a chip did not end within the limit")
            }
            OwnerEnd::CopyLate(Some(array)) => {
                write!(f, "a copy of {array} did not end within the limit")
            }
            OwnerEnd::FreeFailed(why) => write!(f, "an array could not be freed: {why}"),
            OwnerEnd::WrongAnswer(what) => write!(f, "the driver gave back {what}"),
            OwnerEnd::StateWrong(what) => write!(f, "the owner's own state is wrong: {what}"),
            OwnerEnd::CallLate(call) => {
                write!(f, "the driver's {call} came back after its limit")
            }
            OwnerEnd::CallPanicked => f.write_str("a call of the driver panicked"),
        }
    }
}

impl fmt::Display for OwnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OwnerError::Refused(why) => why.fmt(f),
            OwnerError::Ended(why) => write!(f, "the device is not used any more: {why}"),
        }
    }
}

impl std::error::Error for OwnerError {}

impl fmt::Display for Unended {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unended::Ended(why) => write!(f, "its arrays were given up: {why}"),
            Unended::Steps(n) => write!(f, "{n} steps were not seen to end"),
            Unended::Reads(n) => write!(f, "{n} read-backs were not seen to end"),
            Unended::Copies(n) => write!(f, "{n} copies to the chips were not seen to end"),
            Unended::Arrays(n) => write!(f, "{n} arrays were not freed"),
            Unended::Programs(n) => write!(f, "{n} programs were not unloaded"),
        }
    }
}

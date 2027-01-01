//! **Why a call of a driver failed**, as data ([`DriverError`]). A checked driver cannot write
//! words, so it says which argument, what was asked and what was found, and the plain code below
//! has the words for the operator.
use std::fmt;

use crate::arrays::ArrayType;
pub use variants::{ArgumentWrong, CopyNotDone, DriverWhy, ExecuteError, ProgramWrong};
use vstd::prelude::*;

verus! {

/// What the vendor's library, or the driver itself, says of a call that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverError {
    /// The library's own code. 0 when the driver refused before it asked the library.
    pub code: i32,
    /// The cause.
    pub why: DriverWhy,
    /// What the driver could not put back after it, if that failed too.
    pub then: Option<Box<NotPutBack>>,
}

/// Something that was open stayed open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotPutBack {
    /// What was asked of the library.
    pub what: &'static str,
    /// The library's words.
    pub said: String,
}

} // verus!
/// How a call of [`ProgramDriver::execute`](crate::driver::ProgramDriver::execute) ended.
pub type Executed<A, E> = Result<crate::arrays::Execution<A, E>, ExecuteError<A>>;

impl DriverError {
    /// A refusal of the driver's own, before any call of the library.
    pub fn refused(message: impl Into<String>) -> Self {
        DriverError::worded(0, message)
    }

    /// The library's error `code`, in words of the driver's own.
    pub fn worded(code: i32, message: impl Into<String>) -> Self {
        let why = DriverWhy::Words(message.into());
        DriverError {
            code,
            why,
            then: None,
        }
    }

    /// The cause in words, without the code.
    pub fn message(&self) -> String {
        match self.then.as_deref() {
            None => self.why.to_string(),
            Some(NotPutBack { what, said }) => format!("{}; and {what} failed: {said}", self.why),
        }
    }
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())?;
        match self.code {
            0 => Ok(()),
            code => write!(f, " (driver code {code})"),
        }
    }
}

impl std::error::Error for DriverError {}

impl CopyNotDone {
    /// The error, whichever of the two it is.
    pub fn why(&self) -> &DriverError {
        match self {
            CopyNotDone::Refused(why) | CopyNotDone::Uncertain(why) => why,
        }
    }
}

/// By the code: 0 is a refusal of the driver's own, and any other the library's.
impl From<DriverError> for CopyNotDone {
    fn from(why: DriverError) -> Self {
        match why.code {
            0 => CopyNotDone::Refused(why),
            _ => CopyNotDone::Uncertain(why),
        }
    }
}

/// The error alone, for whoever stops at both.
impl From<CopyNotDone> for DriverError {
    fn from(error: CopyNotDone) -> Self {
        match error {
            CopyNotDone::Refused(why) | CopyNotDone::Uncertain(why) => why,
        }
    }
}

impl fmt::Display for DriverWhy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DriverWhy::Words(words) => f.write_str(words),
            DriverWhy::Asked { what, said } => write!(f, "{what}: {said}"),
            DriverWhy::EventFailed { at, said } => write!(f, "the work of event {at}: {said}"),
            DriverWhy::ChipNotThere { id, there } => {
                write!(f, "chip {id} is not there: this process may use {there:?}")
            }
            DriverWhy::ChipTwice { id } => write!(f, "chip {id} is named twice"),
            DriverWhy::UnknownKind { id, kind } => write!(
                f,
                "chip {id} is a \"{kind}\", and no target is known for that kind"
            ),
            DriverWhy::OtherKind {
                id,
                kind,
                first,
                first_kind,
            } => write!(
                f,
                "chip {id} is a \"{kind}\" and chip {first} a \"{first_kind}\", and one device has chips of one kind"
            ),
            DriverWhy::NoSuchChip { chip, chips } => {
                write!(f, "there is no chip {chip}: the device has {chips}")
            }
            DriverWhy::OtherLength { given, of } => write!(
                f,
                "{given} bytes were given for {of:?}, which has {:?}",
                of.bytes()
            ),
            DriverWhy::LengthTooLarge { of } => write!(f, "a length of {of:?} is too large"),
            DriverWhy::OtherDevice => f.write_str("it is of another device"),
            DriverWhy::NotTruth { at } => write!(f, "byte {at} is no truth value: it is neither 0 nor 1"),
            DriverWhy::CopiesRun { running } => write!(
                f,
                "{running} copies to the chips still run, so the client is not closed"
            ),
            DriverWhy::Program(wrong) => write!(f, "{wrong}"),
            DriverWhy::Argument(wrong) => write!(f, "{wrong}"),
            DriverWhy::Answer { results, events, chips, gives } => write!(
                f,
                "the library gave {results:?} results by chip and {events} events, for {chips} chips and {gives} results"
            ),
        }
    }
}

impl fmt::Display for ProgramWrong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProgramWrong::Places { runs_on, chips } => write!(
                f,
                "the program runs on the devices at places {runs_on:?}, and this device's are at {chips:?}"
            ),
            ProgramWrong::Replica { row, replica, partition } => write!(
                f,
                "the program's device {row} is replica {replica} of partition {partition}, and it should be replica {row} of partition 0"
            ),
            ProgramWrong::InputCount { counted, named } => write!(
                f,
                "the program takes {counted} inputs, and its signature says {named}"
            ),
            ProgramWrong::Input { at, is, says } => write!(
                f,
                "input {at} of the program is {is:?}, and its signature says {says:?}"
            ),
            ProgramWrong::Donation { at, donated: true } => write!(
                f,
                "the program takes input {at} for good, and its signature says that it only reads it"
            ),
            ProgramWrong::Donation { at, donated: false } => write!(
                f,
                "the program only reads input {at}, and its signature says that it takes it for good"
            ),
            ProgramWrong::OutputCount { counted, named } => write!(
                f,
                "the program gives {counted} outputs, and its signature says {named}"
            ),
            ProgramWrong::Output { at, element, dims, says } => write!(
                f,
                "output {at} of the program is OutputType {{ element: {element}, dims: {dims:?} }}, and its signature says {says:?}"
            ),
        }
    }
}

impl fmt::Display for ArgumentWrong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArgumentWrong::Chips { given, chips } => write!(
                f,
                "arguments for {given} chips, and the program runs on {chips}"
            ),
            ArgumentWrong::Count { chip, given, named } => write!(
                f,
                "chip {chip} was given {given} arguments, and the program takes {named}"
            ),
            ArgumentWrong::Donation { chip, at, donated } => {
                let (was, is) = if *donated {
                    ("donated", "only reads it")
                } else {
                    ("lent", "takes it for good")
                };
                write!(
                    f,
                    "argument {at} of chip {chip} was {was}, and the program {is}"
                )
            }
            ArgumentWrong::Elsewhere { chip, at, lies_on } => {
                write!(f, "argument {at} of chip {chip} lies on chip {lies_on}")
            }
            ArgumentWrong::OtherDevice { chip, at } => {
                write!(f, "argument {at} of chip {chip} is of another device")
            }
            ArgumentWrong::Type {
                chip,
                at,
                is,
                takes,
            } => write!(
                f,
                "argument {at} of chip {chip} is {is:?}, and the program takes {takes:?}"
            ),
            ArgumentWrong::Taken { chip, at, donated } => {
                let (was, but) = if *donated {
                    ("donated", "the library left it")
                } else {
                    ("lent", "the library took it")
                };
                write!(f, "argument {at} of chip {chip} was {was}, and {but}")
            }
        }
    }
}

/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors that Verus makes for them.
mod variants {
    #![allow(
        missing_docs,
        reason = "each variant says what its fields are, and Verus adds undocumented accessors for them"
    )]
    use super::{ArrayType, DriverError};
    use crate::arrays::ChipArrays;
    use vstd::prelude::*;

    verus! {

/// Why a call failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverWhy {
    /// Words of a driver that has no case of its own for them.
    Words(String),
    /// The library's words, with what it was asked.
    Asked { what: &'static str, said: String },
    /// The work of a chip failed: its place among the events that were waited for, and the
    /// library's words.
    EventFailed { at: usize, said: String },
    /// The process may not use a chip that the device is to have.
    ChipNotThere { id: i32, there: Vec<i32> },
    /// A chip is to be in the device twice.
    ChipTwice { id: i32 },
    /// The library's word for a chip's kind is not a known one, so nobody can say for which target
    /// it is.
    UnknownKind { id: i32, kind: String },
    /// The chips of one device are of two kinds.
    OtherKind { id: i32, kind: String, first: i32, first_kind: String },
    /// The device has no such chip.
    NoSuchChip { chip: usize, chips: usize },
    /// The bytes are not as many as the array's.
    OtherLength { given: usize, of: ArrayType },
    /// The library cannot be told a length.
    LengthTooLarge { of: ArrayType },
    /// Another open device made the array or the program.
    OtherDevice,
    /// A byte of an array of truth values is neither 0 nor 1.
    NotTruth { at: usize },
    /// Copies to the chips are still on their way, so the device is not closed.
    CopiesRun { running: usize },
    /// The program is not the one of its signature.
    Program(Box<ProgramWrong>),
    /// An execution's arguments are not the program's.
    Argument(Box<ArgumentWrong>),
    /// The library's answer to an execution has not the shape of the program's results.
    Answer { results: Vec<usize>, events: usize, chips: usize, gives: usize },
}

/// How a loaded program differs from its signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramWrong {
    /// It runs on other devices, or in another order.
    Places { runs_on: Vec<usize>, chips: Vec<usize> },
    /// A device is another replica than its place says, or there are partitions.
    Replica { row: usize, replica: i32, partition: i32 },
    /// It takes another number of arrays.
    InputCount { counted: usize, named: usize },
    /// It takes another array.
    Input { at: usize, is: ArrayType, says: ArrayType },
    /// It takes an array for good that the signature lends, or the other way round. `donated`: what
    /// the program does.
    Donation { at: usize, donated: bool },
    /// It gives another number of arrays.
    OutputCount { counted: usize, named: usize },
    /// It gives another array: the library's word for its format, and its lengths.
    Output { at: usize, element: &'static str, dims: Vec<i64>, says: ArrayType },
}

/// How an execution's arguments differ from what the program takes. `chip` and `at` say which one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgumentWrong {
    /// Lists for another number of chips.
    Chips { given: usize, chips: usize },
    /// Another number of arguments.
    Count { chip: usize, given: usize, named: usize },
    /// Given for good where the program only reads, or lent where it takes. `donated`: what was
    /// given.
    Donation { chip: usize, at: usize, donated: bool },
    /// It lies on another chip.
    Elsewhere { chip: usize, at: usize, lies_on: usize },
    /// Another open device made it.
    OtherDevice { chip: usize, at: usize },
    /// It is another kind of array.
    Type { chip: usize, at: usize, is: ArrayType, takes: ArrayType },
    /// The library took a lent one, or left a donated one. `donated`: what was given.
    Taken { chip: usize, at: usize, donated: bool },
}

/// A copy to a chip or from one that did not begin, or that nobody can speak for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopyNotDone {
    /// The driver itself refused, before any call of the library. Nothing began.
    Refused(DriverError),
    /// The library gave an error. The copy may have begun, and nobody has its object.
    Uncertain(DriverError),
}

/// An execution that did not begin, or that nobody can speak for.
#[derive(Debug)]
pub enum ExecuteError<A> {
    /// The driver itself refused, before any call of the library. Every donated array comes back as
    /// it was, for each chip in the order of its arguments. A call of the library that failed is
    /// never this: it does not say whether the arrays survived.
    Refused {
        /// Why.
        why: DriverError,
        /// The donated arrays.
        donated: Vec<ChipArrays<A>>,
    },
    /// The device may have begun. The donated arrays are lost, and there are no results.
    Uncertain(DriverError),
}

} // verus!
}

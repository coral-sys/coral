//! **The texts for the operator.** Plain Rust: nothing is decided by them.
use super::super::words::{DRIVER_ENDED, DRIVER_REFUSED};
use super::{
    RangeAsker, Cause, DriverSaid, LiesThere, OperatorWords, PieceThere, ProgramName, RangePlace,
    RangeSaid, RefusalSaid, CallStopped,
};
use crate::own::{OwnerEnd, WatchThread};
use coral_backend_compiled_driver::refusal::DriverError;

/// The longest message of a driver, in bytes, that a fault carries. A compiler's error can hold a
/// whole program.
const LONGEST_MESSAGE: usize = 2000;

impl OperatorWords for WatchThread {
    fn kept(why: &CallStopped) -> &'static str {
        match why {
            CallStopped::Refused(why) | CallStopped::Lost(Cause::Fixed(why)) => why,
            CallStopped::InFull(said) => match &**said {
                RefusalSaid::Driver(said) => kept_for_good(of_call(DRIVER_REFUSED, said)),
                RefusalSaid::Range(said) => kept_for_good(of_range(said)),
            },
            CallStopped::Lost(Cause::Driver(said)) => kept_for_good(of_call(DRIVER_ENDED, said)),
            CallStopped::Lost(Cause::Owner(end)) => kept_for_good(of_end(end)),
            CallStopped::Lost(Cause::Refusal(why)) => kept_for_good(short(&why.to_string())),
        }
    }
}

/// A text for the life of the process.
fn kept_for_good(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

/// Our words, a call of the driver with the array that it was about, and the driver's own message.
fn of_call(ours: &str, said: &DriverSaid) -> String {
    let DriverSaid { call, array, why } = said;
    match array {
        Some(array) => driver_words(ours, &format!("{call} of {array}"), why),
        None => driver_words(ours, call, why),
    }
}

/// Our words, the call, and the driver's own message.
fn driver_words(ours: &str, call: &str, why: &DriverError) -> String {
    format!("{ours}, {call}: {}", short(&why.message()))
}

fn of_end(why: &OwnerEnd) -> String {
    let (call, error) = match why {
        OwnerEnd::Uncertain { call, array, why } => {
            let (call, array, why) = (*call, *array, why.clone());
            return of_call(DRIVER_ENDED, &DriverSaid { call, array, why });
        }
        OwnerEnd::StepFailed(e) => ("the end of an execute", e),
        OwnerEnd::ReadFailed(e) => ("a read-back", e),
        OwnerEnd::CopyFailed { array, why } => {
            let (call, array, why) = ("a copy to a chip", *array, why.clone());
            return of_call(DRIVER_ENDED, &DriverSaid { call, array, why });
        }
        OwnerEnd::FreeFailed(e) => ("free", e),
        OwnerEnd::WrongAnswer(_)
        | OwnerEnd::StateWrong(_)
        | OwnerEnd::CopyLate(_)
        | OwnerEnd::CallLate(_)
        | OwnerEnd::CallPanicked => return short(&why.to_string()),
    };
    driver_words(DRIVER_ENDED, call, error)
}

/// `message`, or its beginning when it is too long, and how much of it is not there.
fn short(message: &str) -> String {
    if message.len() <= LONGEST_MESSAGE {
        return message.to_string();
    }
    let mut end = LONGEST_MESSAGE;
    while !message.is_char_boundary(end) {
        end -= 1;
    }
    let left = message.len() - end;
    format!("{} [{left} more bytes]", &message[..end])
}

/// The range by its allocation, who asked for it, and everything that lies there with its own range
/// and the program that laid it. An operator has nothing else to go by.
fn of_range(said: &RangeSaid) -> String {
    let mut there = String::new();
    for piece in &said.there {
        there.push_str("; there lies ");
        there.push_str(&of_piece(piece));
    }
    if said.pieces == 0 {
        there.push_str("; nothing lies there");
    }
    if said.pieces > said.there.len() {
        there.push_str(&format!("; and {} more", said.pieces - said.there.len()));
    }
    format!(
        "{}: {} asks for {}{there}",
        said.why,
        who(said.asks),
        place(&said.range)
    )
}

fn hex(name: ProgramName) -> String {
    let mut all = String::new();
    for byte in name {
        all.push_str(&format!("{byte:02x}"));
    }
    all
}

fn who(asks: RangeAsker) -> String {
    match asks {
        RangeAsker::Argument(name, at) => format!("argument {at} of program {}", hex(name)),
        RangeAsker::Result(name, at) => format!("result {at} of program {}", hex(name)),
        RangeAsker::Upload => "an upload".into(),
        RangeAsker::Readback => "a readback".into(),
    }
}

fn of_piece(piece: &PieceThere) -> String {
    let what = match &piece.lies {
        LiesThere::HostBytes => "the host's bytes".into(),
        LiesThere::Array { element, shape, by } => {
            let by = match by {
                Some(name) => format!("laid by program {}", hex(*name)),
                None => "which the host gave".into(),
            };
            format!("an array {element:?}{shape:?} {by}")
        }
        LiesThere::Unknown => "an array that nobody knows".into(),
    };
    format!(
        "{what} over {}, bytes {} of it from {} on",
        place(&piece.over),
        piece.len,
        piece.from
    )
}

fn place(range: &RangePlace) -> String {
    match range.own {
        Some(own) => format!(
            "{} bytes from {} on of allocation {} ({} bytes)",
            range.len, own.from, own.number, own.len
        ),
        None => format!(
            "{} bytes from address {} on, in no allocation",
            range.len, range.at
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own::{ArrayAsked, OwnerError, OwnerRefusal};
    use super::super::{told, told_after, LastWords};

    /// Why an answer of the owner's was not a result.
    fn why(answer: Result<(), CallStopped>) -> CallStopped {
        answer.expect_err("the owner said no")
    }

    /// A message is cut between two letters, also where a letter has several bytes.
    #[test]
    fn a_long_message_is_cut_between_two_letters() {
        assert_eq!(short("no memory"), "no memory");
        let whole = "a".repeat(LONGEST_MESSAGE);
        assert_eq!(short(&whole), whole);
        let long = format!(
            "{}{}",
            "a".repeat(LONGEST_MESSAGE - 1),
            "\u{20ac}".repeat(5)
        );
        let said = short(&long);
        let kept = &long[..LONGEST_MESSAGE - 1];
        assert_eq!(said, format!("{kept} [15 more bytes]"));
    }

    /// Each way that the owner ends says its call and the driver's words, with the driver's code.
    #[test]
    fn each_end_says_the_call_and_the_drivers_words() {
        let error = || DriverError::worded(8, "out of memory");
        let cases = [
            (
                OwnerEnd::Uncertain {
                    call: "execute",
                    array: None,
                    why: error(),
                },
                8,
                "execute: out of memory",
            ),
            (
                OwnerEnd::Uncertain {
                    call: "to_device",
                    array: Some(ArrayAsked { chip: 3, bytes: 64 }),
                    why: error(),
                },
                8,
                "to_device of 64 bytes on chip 3: out of memory",
            ),
            (
                OwnerEnd::StepFailed(error()),
                8,
                "the end of an execute: out of memory",
            ),
            (
                OwnerEnd::ReadFailed(error()),
                8,
                "a read-back: out of memory",
            ),
            (
                OwnerEnd::CopyFailed {
                    array: Some(ArrayAsked { chip: 3, bytes: 64 }),
                    why: error(),
                },
                8,
                "a copy to a chip of 64 bytes on chip 3: out of memory",
            ),
            (
                OwnerEnd::CopyLate(Some(ArrayAsked { chip: 3, bytes: 64 })),
                0,
                "a copy of 64 bytes on chip 3 did not end within the limit",
            ),
            (OwnerEnd::FreeFailed(error()), 8, "free: out of memory"),
            (
                OwnerEnd::CallLate("execute"),
                0,
                "the driver's execute came back after its limit",
            ),
            (
                OwnerEnd::WrongAnswer("one array"),
                0,
                "the driver gave back one array",
            ),
        ];
        for (end, code, words) in cases {
            let said = LastWords::of::<WatchThread>(&why(told(Err(OwnerError::Ended(end)))));
            assert_eq!(said.code, code);
            assert!(said.why.ends_with(words), "{}", said.why);
        }
        let refused = || {
            OwnerError::Refused(OwnerRefusal::Driver {
                call: "read",
                array: Some(ArrayAsked { chip: 3, bytes: 64 }),
                why: error(),
            })
        };
        let right = "read of 64 bytes on chip 3: out of memory";
        for (stopped, ours, lost) in [
            (why(told_after(Err(refused()))), DRIVER_ENDED, true),
            (why(told(Err(refused()))), DRIVER_REFUSED, false),
        ] {
            assert_eq!(stopped.is_lost(), lost);
            let said = LastWords::of::<WatchThread>(&stopped);
            assert_eq!((said.code, said.why), (8, &format!("{ours}, {right}")[..]));
        }
    }
}

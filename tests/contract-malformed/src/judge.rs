//! What an answer means for a fault.
use crate::run::TextAnswer;
use crate::texts::WrongText;

/// What a recorded text came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Came {
    /// Refused, and in the words that the fault names.
    Refused,
    /// Taken by the contract, and refused at a start: a test of this crate runs the start's own
    /// check on it.
    AtStart,
    /// Taken: nothing refuses the fault.
    Taken,
    /// Refused, and for another reason than its own: nothing is shown.
    Other,
    /// Its honest twin is not taken, so whatever came of it shows nothing.
    NoTwin,
    /// Taken, and no fault in the language of today.
    Right,
    /// Without words in the language of today.
    Cannot,
    /// Nobody has written it.
    Open,
}

/// What came of `fault`, where rustc and the contract say `came` of it and `twin` of its honest
/// text; and that in words.
pub fn judged(fault: &WrongText, came: &TextAnswer, twin: &TextAnswer) -> (Came, String) {
    if *twin != TextAnswer::Taken {
        let why = format!("its honest twin `{}` is not taken: {twin:?}", fault.twin);
        return (Came::NoTwin, why);
    }
    let (kind, words) = match fault.says.split_once(' ') {
        Some((kind @ ("rustc" | "form" | "start"), words)) => (kind, words),
        _ => ("", fault.says.as_str()),
    };
    match (came, kind) {
        (TextAnswer::Taken, "start") => (
            Came::AtStart,
            format!("the contract takes it; a start says, by tests/{words}"),
        ),
        (TextAnswer::Taken, _) => (Came::Taken, format!("nobody says: {}", fault.says)),
        (TextAnswer::Refused(why), "")
        | (TextAnswer::Rustc(why), "rustc")
        | (TextAnswer::NoForm(why), "form")
            if why.contains(words) =>
        {
            (Came::Refused, why.clone())
        }
        _ => (Came::Other, format!("{came:?}, and not: {}", fault.says)),
    }
}

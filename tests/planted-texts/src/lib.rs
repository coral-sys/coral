//! **Faults planted into the texts of the kernel contracts**: two buffers exchanged, a fact left
//! out, a wrong place. Each has to be refused by [`said`](FaultyText::said) of its contract, for
//! the reason that the fault names. A contract is asked at every row and at the sizes that
//! `coral-test-contract-answers` finds for it. See `README.md`.
#![forbid(unsafe_code)]

pub mod faults;
mod planted {
    #![allow(
        warnings,
        dead_code,
        unused,
        clippy::all,
        clippy::pedantic,
        reason = "copies of texts that are checked where they stand, each with a fault"
    )]
    use super::FaultyText;
    include!(concat!(env!("OUT_DIR"), "/planted.rs"));
}
pub use planted::PLANTED;

use coral_plan_schema::declared::DeclaredWire;
use coral_test_contract_answers::{AskedRow, ContractAnswer};

/// What a contract says of a row at sizes, or the reason of its refusal.
pub type SaysText = fn(u64, &[i64]) -> Result<DeclaredWire, &'static str>;

/// A planted fault in one contract.
pub struct FaultyText {
    /// The card of the contract.
    pub card: &'static str,
    /// Its name.
    pub name: &'static str,
    /// The file and the line of the fault.
    pub at: &'static str,
    /// Words of the refusal that it has to get.
    pub says: &'static str,
    /// The place of the captured size at whose 0 it may be taken, among the sizes asked.
    pub none_at: Option<usize>,
    /// The changed contract.
    pub said: SaysText,
}

/// What came of one planted fault.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Found {
    /// Refusals for the fault's own reason.
    pub refused: usize,
    /// Answers that are the honest text's: rows that the fault does not touch.
    pub same: usize,
    /// Answers at a size of 0 at which the fault says nothing, as its file states.
    pub empty: usize,
    /// Everything else, the first of each kind: an answer that is another one, which nothing
    /// refused, and a refusal for another reason.
    pub wrong: Vec<String>,
}

impl Found {
    /// It is refused somewhere for its own reason, and nowhere does it pass with another meaning.
    pub fn red(&self) -> bool {
        self.refused > 0 && self.wrong.is_empty()
    }
}

/// Asks the changed text `said` of `card` wherever the honest one answered, `honest`.
pub fn tried(
    card: &str,
    (says, none_at): (&str, Option<usize>),
    said: SaysText,
    honest: &[AskedRow],
) -> Found {
    let mut out = Found::default();
    let mut kinds = vec![];
    let mut wrong = |kind: String, told: String, out: &mut Found| {
        if !kinds.contains(&kind) {
            kinds.push(kind);
            out.wrong.push(told);
        }
    };
    for AskedRow { row, args, answer } in honest {
        let Some(answer) = answer else { continue };
        match said(*row, args) {
            Err(why) if why.contains(says) => out.refused += 1,
            Err(why) => wrong(
                why.into(),
                format!("row {row} at {args:?} is refused for another reason: {why}"),
                &mut out,
            ),
            Ok(now) => {
                if ContractAnswer::of(card, now, String::new()).whole == answer.whole {
                    out.same += 1;
                } else if none_at.is_some_and(|at| args.get(at) == Some(&0)) {
                    out.empty += 1;
                } else {
                    let told = format!("row {row} at {args:?} is TAKEN and says something else than the honest text");
                    wrong("taken".into(), told, &mut out);
                }
            }
        }
    }
    if none_at.is_some() && out.empty == 0 {
        let told =
            "no answer was taken at 0 of the size that `none at 0 of` names: take the line out";
        wrong("needless".into(), told.into(), &mut out);
    }
    out
}

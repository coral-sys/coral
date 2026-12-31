//! **Malformed kernel contracts, as data.** A file of texts holds honest contracts, each whole and
//! small, and faults: an edit of an honest one that has to be refused, with words of the refusal.
//! [`texts`] reads such files, [`TextRunner`] asks rustc and the contracts. See `README.md`.
#![forbid(unsafe_code)]

// The texts name these crates: cargo has to build them, and `run` finds them there.
use coral_plan_contract_builders as _;
use coral_kernel_contract_forms as _;
use coral_plan_schema as _;

mod judge;
mod run;
mod texts;
pub use judge::{judged, Came};
pub use run::{TextAnswer, TextRunner, TextToAsk};
pub use texts::{texts, Ask, WrongText, Honest, Left, Right, Texts};

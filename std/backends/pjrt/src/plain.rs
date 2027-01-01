//! **What the checked driver asks of plain Rust** ([`PlainHelp`]): the clock, what a compiled
//! program says of its inputs, and whether two lists of layouts are the same. The trait promises
//! nothing, so no proof rests on an answer: a wrong clock makes a wait end too early or too late,
//! and never tells an end; a wrong reader can only refuse a program or fail to.
use std::time::{Duration, Instant};

use coral_backend_compiled_driver::arrays::ProgramParameter;
use vstd::prelude::*;

use crate::hlo;

verus! {

/// Help from code that is not checked.
pub trait PlainHelp: Send + 'static {
    /// A time of the clock.
    type Moment;

    /// The time now.
    fn now() -> Self::Moment;

    /// What is left of `limit` since `since`.
    fn left(limit: Duration, since: &Self::Moment) -> Duration;

    /// `before`, and with it what passed since `since`.
    fn passed(before: Option<Duration>, since: &Self::Moment) -> Duration;

    /// What the compiler's own form of a program says that it takes, or why it does not tell.
    fn inputs_of(format: &str, bytes: &[u8]) -> Result<Vec<ProgramParameter>, String>;

    /// Where the arrays named `what` of a program lie on a chip otherwise than those that the host
    /// sends, if they do: `program` and `host` are the library's words, one for each array.
    fn laid_otherwise(what: &str, program: &[String], host: &[String]) -> Option<String>;
}

/// **How long it is since a time of the clock.** Verus does not know `Instant`, so the time stands
/// behind this trait, which promises nothing.
pub trait SinceThen {
    /// How long it is.
    fn passed(&self) -> Duration;
}

/// The process's clock, and the reader of the compiler's form. The type stands here so that checked
/// code can name it; what it does is plain Rust.
pub struct PlainRust;

} // verus!
impl SinceThen for Instant {
    fn passed(&self) -> Duration {
        self.elapsed()
    }
}

impl PlainHelp for PlainRust {
    type Moment = Box<dyn SinceThen>;

    fn now() -> Box<dyn SinceThen> {
        Box::new(Instant::now())
    }

    fn left(limit: Duration, since: &Box<dyn SinceThen>) -> Duration {
        limit.saturating_sub(since.passed())
    }

    fn passed(before: Option<Duration>, since: &Box<dyn SinceThen>) -> Duration {
        before.unwrap_or_default().saturating_add(since.passed())
    }

    fn inputs_of(format: &str, bytes: &[u8]) -> Result<Vec<ProgramParameter>, String> {
        hlo::inputs_of(format, bytes)
    }

    fn laid_otherwise(what: &str, program: &[String], host: &[String]) -> Option<String> {
        if program.len() != host.len() {
            return Some(format!(
                "the library tells how {} {what}s of the program lie on a chip, and it has {}",
                program.len(),
                host.len()
            ));
        }
        let mut pairs = program.iter().zip(host).enumerate();
        let (at, (own, sent)) = pairs.find(|(_, (own, sent))| own != sent)?;
        Some(format!(
            "{what} {at} of the program lies on a chip as {own}, and an array from the host as {sent}"
        ))
    }
}

//! **Pretend chips that run compiled programs.** A "compiled" program is its StableHLO text, and
//! the CPU evaluates it. [`driver::Simulated`] implements `ProgramDriver`, so a test of the server
//! runs what the device runs, without a device. No server links this crate.
//!
//! [`syntax`] and [`text`] read a program, [`evaluate`] runs it, [`value`] says what the marks on
//! its numbers mean, and [`control`] is the test's hand on the device.
#![forbid(unsafe_code)]

pub mod calls;
mod compute;
pub mod control;
pub mod driver;
pub mod evaluate;
pub mod numbers;
mod places;
pub mod program;
pub mod syntax;
pub mod text;
mod tokens;
pub mod value;

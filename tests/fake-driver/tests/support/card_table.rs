//! **A server whose kernels the card's own table declares** (`coral_test_plans::card_kernels`): the
//! chats of `chats_again.rs`, and how many questions of the start the table answered.
use crate::chats_again::{went, ALIKE_AT_ONCE};
use coral_test_plans::card_kernels::{self, TOLD};
use std::io::Error;

/// The clients of the load.
const CLIENTS: u64 = 8;

/// What a server's process gives at its end, with what its start asked of the table said on
/// standard error.
pub fn told(code: Result<i32, String>) -> Result<i32, String> {
    eprintln!("{}", card_kernels::told());
    code
}

/// The chats, from the boot to the close, with the program's own words `args`. The table answered
/// every question of the start, and there were some.
pub fn chats(args: &[&str]) -> Result<(), Error> {
    went(ALIKE_AT_ONCE, args, CLIENTS, &|written, _| {
        let line = written.lines().find_map(|l| l.strip_prefix(TOLD));
        let line = line.ok_or(Error::other(
            "the server does not say what the table answered",
        ))?;
        println!("{TOLD}{line}");
        let mut numbers = line.split(' ').filter_map(|w| w.parse::<usize>().ok());
        match (numbers.next(), numbers.next()) {
            (Some(yes), Some(all)) if yes == all && all > 0 => Ok(()),
            _ => Err(Error::other(format!("not all, or none: {line}"))),
        }
    })
}

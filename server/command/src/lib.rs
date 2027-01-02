//! What every `coral serve` target shares, below the applications and the program: the `serve` and
//! `pin` commands with their one startup order ([`run`]), the [`ServeTarget`] that a target hands
//! over, the refusal and the banner of a build that is not verified, and the pins file. It names no
//! model, kernel library, backend or vendor: an application does. It holds no proof and no
//! specification; what it calls is checked where it is defined.
#![forbid(unsafe_code)]

mod behind_ready;
mod command;
mod open_files;
mod output;
mod pins;
mod read_files;
#[cfg(test)]
mod tests;
mod unverified;

pub use command::{
    end, run, run_resident, run_without_flag, GiveBack, HostHints, KeepInMemory, NotServed,
    ServeTarget, Options, OpenedServer, Say, CLEAN, NOT_AT_REST, REFUSED, STOPPED,
};
#[cfg(coral_fake_driver)]
pub use command::run_as_served;
pub use output::Output;
pub use pins::{FileRead, HashOf, hex, pin, pins_text, Pinned, TableFile, PINS};
pub use read_files::read_files;
pub use unverified::{
    check_outside_plugins, flag_suffix_hint, Open, OpenPremise, OutsidePlugin, PluginKind,
    PluginStamp, Premises, FLAG, PREMISES,
};

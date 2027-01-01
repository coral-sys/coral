//! The signals by which a process is asked to end, kept from the plugin.
//!
//! libtpu sets handlers of its own for them. A server that sets its handler afterwards hands the
//! signal on to the one that it found, and libtpu's then ends the process at once, before the
//! server has closed anything. So the plugin's handlers for these signals are taken away again, by
//! the action that stood there before. Its handlers for crashes stay: what they report is of use.
use crate::PjrtError;
use std::ffi::{c_int, c_void};

/// The signals, with their names. The numbers are Linux's, the same on every processor that it
/// calls these by.
const ENDS: [(c_int, &str); 4] = [
    (1, "SIGHUP"),
    (2, "SIGINT"),
    (3, "SIGQUIT"),
    (15, "SIGTERM"),
];

extern "C" {
    fn sigaction(signal: c_int, new: *const Action, old: *mut Action) -> c_int;
}

/// A `struct sigaction`. It is read and written back as it is, and nothing here looks into it.
/// glibc's has 152 bytes; what is over is never touched.
#[derive(Clone, Copy)]
#[repr(C)]
struct Action([*mut c_void; 32]);

const NONE: Action = Action([std::ptr::null_mut(); 32]);

fn failed(what: &str, name: &str) -> PjrtError {
    let why = std::io::Error::last_os_error();
    PjrtError::refused(format!("the action of {name} cannot be {what}: {why}"))
}

/// The action of `signal` now.
fn action(signal: c_int, name: &str) -> Result<Action, PjrtError> {
    let mut now = NONE;
    // SAFETY: with no new action the call changes nothing. `now` is larger than the struct that it fills.
    if unsafe { sigaction(signal, std::ptr::null(), &mut now) } != 0 {
        return Err(failed("read", name));
    }
    Ok(now)
}

/// The actions of these signals at one moment.
pub(crate) struct EndSignals([Action; ENDS.len()]);

impl EndSignals {
    /// Reads them. Taken right before a call of the plugin that may change them, so that a handler
    /// which the program itself set before the call is kept.
    pub(crate) fn read() -> Result<EndSignals, PjrtError> {
        let mut actions = [NONE; ENDS.len()];
        for (place, (signal, name)) in actions.iter_mut().zip(ENDS) {
            *place = action(signal, name)?;
        }
        Ok(EndSignals(actions))
    }

    /// Puts them back, each one even when another fails. The first failure is told.
    pub(crate) fn put_back(&self) -> Result<(), PjrtError> {
        let mut all = Ok(());
        for (before, (signal, name)) in self.0.iter().zip(ENDS) {
            // SAFETY: `before` is what `sigaction` itself gave for this signal, and its handler is still
            // in memory, for no library is closed here. No old action is asked for.
            if unsafe { sigaction(signal, before, std::ptr::null_mut()) } != 0 {
                all = all.and(Err(failed("put back", name)));
            }
        }
        all
    }
}

#[cfg(test)]
#[test]
fn a_signal_that_does_not_exist_is_an_error_by_name() {
    assert!(action(15, "SIGTERM").is_ok());
    let refused = action(999, "SIGNONE").err().expect("a refusal");
    let words = &refused.message;
    assert!(
        words.contains("the action of SIGNONE cannot be read"),
        "{refused}"
    );
}

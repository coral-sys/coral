//! **A file that holds a fake GPU's steps**: while it is there no step ends, so a program can have
//! all its requests inside before the first one goes on.
use coral_driver_ffi::CoreSyms;
use std::ffi::{c_int, c_void};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

/// What a card's server puts in front of the driver's entry points.
pub type InFront = OnceLock<fn(&mut CoreSyms)>;

/// While `file` is there, no step of this process's server ends. `in_front` is that server's own.
///
/// # Errors
/// It was asked before.
pub fn by(file: &str, in_front: &InFront) -> Result<(), String> {
    HOLD.set(file.to_string())
        .map_err(|_| "one start a process")?;
    in_front
        .set(holds)
        .map_err(|_| "one start a process".to_string())
}

/// hipErrorNotReady, and cudaErrorNotReady.
const NOT_READY: c_int = 600;
/// While a file of this name is there, no step ends.
static HOLD: OnceLock<String> = OnceLock::new();

/// The file beside `hold` that is there once the server waits for a step that is held.
pub fn waits(hold: &str) -> String {
    format!("{hold}.waits")
}

/// Asked by the server alone, and only of a step that went.
fn held() -> bool {
    let held = HOLD.get().filter(|file| Path::new(file).exists());
    // One that cannot be written is missed by the test, which says so.
    held.is_some_and(|file| {
        let _said = std::fs::write(waits(file), b"");
        true
    })
}

extern "C" fn waited(_: *mut c_void) -> c_int {
    while held() {
        std::thread::sleep(Duration::from_millis(1));
    }
    0
}

extern "C" fn step_is_over(_: *mut c_void) -> c_int {
    if held() {
        NOT_READY
    } else {
        0
    }
}

fn holds(s: &mut CoreSyms) {
    (s.event_synchronize, s.event_query) = (waited, step_is_over);
}

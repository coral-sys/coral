//! **Ending the process at once** (trust assumption `process-end`): `_exit`, which runs no exit
//! handlers. libc's `exit` runs every function that a loaded library registered with `atexit`, a
//! vendor's too, and one that waits for a GPU whose work never ends would hold the process forever.
use std::ffi::c_int;
use std::sync::mpsc;
use std::time::Duration;

/// The exit code of a process whose devices did not come to rest: work may still run on them. The
/// server uses the same code when its own close finds this (`coral_server_command::NOT_AT_REST`).
pub const NOT_AT_REST: c_int = 4;

extern "C" {
    // `<unistd.h>`.
    fn _exit(status: c_int) -> !;
}

/// **Ends the process with exit code `code`, and runs nothing first**: no destructor, no function
/// registered with `atexit`, and no flush of Rust's or C's buffers. So the caller writes what it
/// has to say before it calls this. The kernel closes the process's files and sockets, as whenever
/// a process ends.
pub fn end_at_once(code: c_int) -> ! {
    // SAFETY: `_exit` takes any number, reads and writes no memory of this process and does not return.
    unsafe { _exit(code) }
}

/// How long writing the last line may take: a full standard error that nobody reads would otherwise
/// block a caller that is about to end the process.
const LAST_WORDS: Duration = Duration::from_secs(1);

/// **Writes `line` to standard error, and waits at most a second for that** ([`crate::report`], on
/// a thread of its own). A test harness does not capture it. Nothing is written when the thread
/// cannot be started.
pub fn last_words(line: String) {
    let (printed, done) = mpsc::channel();
    let named = std::thread::Builder::new().name("last-words".into());
    let started = named.spawn(move || {
        crate::report(format_args!("{line}"));
        // After the time limit nobody receives this.
        let _told = printed.send(()).is_ok();
    });
    if started.is_ok() {
        // Written or not, the line had its time.
        let _printed = done.recv_timeout(LAST_WORDS).is_ok();
    }
}

/// **Writes `line` ([`last_words`]) and aborts the process**: for a state that the callers'
/// contracts exclude.
pub fn abort_saying(line: &str) -> ! {
    last_words(line.to_owned());
    std::process::abort()
}

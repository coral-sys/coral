//! A panic on a session's thread ends the process. Unwinding would drop the session's state, and
//! that drop waits for the devices: with half of an exchange between two of them outstanding it
//! would wait forever, with every client still connected. So the process aborts before anything
//! unwinds, and every connection closes. A panic on any other thread goes on as it would without
//! this. The hook knows a session's thread by its name, so a thread that a session starts for
//! itself is not covered: its panic ends that thread, and the session has to notice.
//!
//! The panic is printed first. If nobody reads standard error, printing could block, so the process
//! aborts after [`LAST_WORDS`] in any case. Whatever ends the process here writes the reason
//! straight to standard error ([`end`]): what a print macro writes is captured by a test harness,
//! and is lost with the process.
use std::io::Write;
use std::panic::{set_hook, take_hook};
use std::sync::Once;
use std::time::Duration;

/// The name of every thread that runs a session, and of no other.
pub(crate) const SESSION_THREAD: &str = "coral-loop";

/// How long a panic has to be printed.
const LAST_WORDS: Duration = Duration::from_secs(1);

/// Runs `say`, then aborts the process. Aborts after [`LAST_WORDS`] even if `say` has not returned.
fn abort_after(say: impl FnOnce()) -> ! {
    // If no thread can be started, this waits for `say`, however long it takes.
    let _timer = std::thread::Builder::new()
        .name("coral-last-words".into())
        .spawn(|| {
            std::thread::sleep(LAST_WORDS);
            std::process::abort();
        });
    say();
    std::process::abort()
}

/// Writes why the process ends. No text of a request goes into it, so a panic's message does not
/// either.
fn tell(why: std::fmt::Arguments<'_>) {
    // If standard error is closed, nobody can be told.
    let _refused = writeln!(std::io::stderr(), "coral: {why}: the process ends");
}

/// **Ends the process at once, for `why`**, and says so.
pub(crate) fn end(why: std::fmt::Arguments<'_>) -> ! {
    abort_after(|| tell(why))
}

/// Installs the panic hook, once in the process. The previous hook still prints every panic.
pub(crate) fn watch() {
    static SET: Once = Once::new();
    SET.call_once(|| {
        let before = take_hook();
        set_hook(Box::new(move |panic| {
            if std::thread::current().name() != Some(SESSION_THREAD) {
                return before(panic);
            }
            abort_after(|| {
                before(panic);
                let at = panic
                    .location()
                    .map(|at| format!(" at {at}"))
                    .unwrap_or_default();
                tell(format_args!("the session's thread panicked{at}"));
            })
        }));
    });
}

/// Set in the child process that this test starts.
#[cfg(test)]
const CHILD: &str = "CORAL_TEST_GUARD";

/// **A panic on a session's thread ends the process even if its standard error is full and nobody
/// reads it.** Without the time limit, printing the panic would block forever.
#[test]
fn a_panic_that_nobody_reads_ends_the_process() {
    if std::env::var(CHILD).is_ok() {
        watch();
        std::thread::spawn(|| {
            while std::io::Write::write_all(&mut std::io::stderr(), &[b'x'; 4096]).is_ok() {}
        });
        std::thread::sleep(Duration::from_millis(300));
        let session = std::thread::Builder::new()
            .name(SESSION_THREAD.into())
            .spawn(|| panic!("told to panic"));
        drop(session.expect("a thread").join());
        std::process::exit(7);
    }
    let name = "guard::a_panic_that_nobody_reads_ends_the_process";
    let status = crate::engine::tests::run_unread(name, CHILD, "1")
        .expect("the process hangs at its last words");
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&status),
        Some(6),
        "{status:?}"
    );
}

/// Set in the child process that the next test starts, to how it ends.
#[cfg(test)]
const TOLD: &str = "CORAL_TEST_GUARD_TOLD";

/// **Whatever ends the process says why, even where a harness captures the output**: the child runs
/// under this test's own harness, and captured output is lost with it.
#[test]
fn an_abort_is_told_past_a_harness_that_keeps_the_output() {
    match std::env::var(TOLD).as_deref() {
        Ok("panic") => {
            watch();
            let session = std::thread::Builder::new()
                .name(SESSION_THREAD.into())
                .spawn(|| panic!("told to panic"));
            drop(session.expect("a thread").join());
        }
        Ok(_) => end(format_args!("told to end")),
        Err(_) => {}
    }
    if std::env::var(TOLD).is_ok() {
        std::process::exit(7);
    }
    let name = "guard::an_abort_is_told_past_a_harness_that_keeps_the_output";
    for (how, says) in [
        ("panic", "the session's thread panicked at"),
        ("end", "told to end"),
    ] {
        let child =
            std::process::Command::new(std::env::current_exe().expect("this test's program"))
                .args(["--exact", name])
                .env(TOLD, how)
                .output();
        let child = child.expect("a process");
        assert_eq!(
            std::os::unix::process::ExitStatusExt::signal(&child.status),
            Some(6),
            "{how}: {child:?}"
        );
        let said = String::from_utf8_lossy(&child.stderr);
        assert!(
            said.contains(says)
                && said.contains(": the process ends")
                && !said.contains("told to panic"),
            "{how}: {said:?}"
        );
    }
}

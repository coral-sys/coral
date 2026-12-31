//! `abort_saying`, for a state that a contract excludes: the process says why it aborts, and it
//! aborts even when nobody reads its standard error. Each case runs in a child process.
use coral_driver_ffi::process_end::abort_saying;
use std::io::Write;
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, Command, Stdio};

const LINE: &str = "coral: a line for a test";

/// This test binary again, as the child of test `name`: `None` in the child itself.
fn child_of(name: &str) -> std::io::Result<Option<Child>> {
    const CHILD: &str = "CORAL_LAST_WORDS_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return Ok(None);
    }
    let mut c = Command::new(std::env::current_exe()?);
    c.args(["--exact", name])
        .env(CHILD, "1")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    c.spawn().map(Some)
}

/// The line reaches standard error even though the test harness captures the child's prints.
#[test]
fn an_abort_says_its_line() {
    let Some(child) = child_of("an_abort_says_its_line").expect("the child starts") else {
        abort_saying(LINE)
    };
    let out = child.wait_with_output().expect("the child ends");
    assert_eq!(out.status.signal(), Some(6), "{:?}", out.status);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(said.lines().any(|l| l == LINE), "{said}");
}

/// The child's standard error is full, and another of its threads holds the lock on it for good.
/// Without the time limit of [`coral_driver_ffi::process_end::last_words`] the child would never
/// end.
#[test]
fn an_abort_ends_with_a_standard_error_that_nobody_reads() {
    let Some(mut child) = child_of("an_abort_ends_with_a_standard_error_that_nobody_reads")
        .expect("the child starts")
    else {
        let (held, is_held) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut all = std::io::stderr().lock();
            held.send(()).expect("the test's thread waits");
            // Far more than a pipe holds, so this write never returns.
            all.write_all(&vec![b'.'; 16 << 20])
                .expect("nobody closes the pipe");
        });
        is_held.recv().expect("the lock is held");
        abort_saying(LINE)
    };
    // `child.stderr` stays open and unread until here.
    let ended = child.wait().expect("the child ends");
    assert_eq!(ended.signal(), Some(6), "{ended:?}");
}

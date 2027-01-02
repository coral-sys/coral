//! **How many threads serve the connections of `fake-serve`**: as many as `TOKIO_WORKER_THREADS`
//! says, though the opening of its session takes the variable away, as the opening of a TPU's
//! library does. A number that is none ends the server in tokio's own words.
#![cfg(coral_fake_driver)]
#![allow(clippy::panic, reason = "a test: it fails loudly")]
use fake_server::{command, Running};
use std::io::Error;
use std::time::Duration;

#[path = "support/fake_server.rs"]
mod fake_server;

/// A server that is started with the variable as given.
fn started(threads: &str) -> Result<Running, Error> {
    let mut serve = command(&[]);
    serve.env("TOKIO_WORKER_THREADS", threads);
    Running::of(serve, "0")
}

/// The threads of process `id` that serve connections. A thread takes its name as it begins.
fn serving(id: u32) -> Result<usize, Error> {
    let mut there = 0;
    for task in std::fs::read_dir(format!("/proc/{id}/task"))? {
        let name = std::fs::read_to_string(task?.path().join("comm"))?;
        there += usize::from(name.trim_end() == "tokio-rt-worker");
    }
    Ok(there)
}

#[test]
fn as_many_threads_serve_as_the_environment_says() -> Result<(), Error> {
    for asked in [2, 5] {
        let running = started(&asked.to_string())?;
        let id = running.server.0.id();
        for _ in 0..200 {
            if serving(id)? >= asked {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        // One more than was asked for would have its name by now.
        std::thread::sleep(Duration::from_millis(300));
        let there = serving(id)?;
        let (_, code, written) = running.stop()?;
        assert_eq!((there, code), (asked, Some(0)), "{written}");
    }
    Ok(())
}

#[test]
fn a_number_that_is_none_ends_the_server_in_tokios_words() {
    for (said, words) in [
        ("0", r#""TOKIO_WORKER_THREADS" cannot be set to 0"#),
        (
            "many",
            r#""TOKIO_WORKER_THREADS" must be usize, error: invalid digit found in string, value: many"#,
        ),
        (
            "",
            r#""TOKIO_WORKER_THREADS" must be usize, error: cannot parse integer from empty string, value: "#,
        ),
    ] {
        match started(said) {
            Ok(_) => panic!("{said:?}: it serves"),
            Err(why) => assert!(why.to_string().contains(words), "{said:?}: {why}"),
        }
    }
}

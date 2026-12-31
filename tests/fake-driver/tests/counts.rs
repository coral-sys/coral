//! **The server's counts, each seen to move**: the scheduler over the whole session on one fake
//! GPU, with a record that is refused, a prompt that is found in the prefix cache and a client that
//! reads nothing; and `fake-serve`, whose closing line has the numbers that `GET /metrics` gave
//! under the same names.
//!
//! A test run on a fake GPU: it says how the numbers are told, nothing about a kernel.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_server_worker::BatchExecutor;
use coral_runtime_requests::{EndWire, StoreIdWire, CallRefusalWire};
use fake_server::{ask, Running};
use random_runs::{Asked, Faults};
use scheduler_run::{alone, Pages, Serves, NEVER, ONE};
use served_session::PAGE;
use std::collections::BTreeMap;
use std::io::{Error, Read, Write};
use std::net::TcpStream;

#[path = "support/fake_server.rs"]
mod fake_server;
#[path = "support/fill.rs"]
mod fill;
#[path = "support/random_runs.rs"]
mod random_runs;
#[path = "support/scheduler_run.rs"]
mod scheduler_run;
#[path = "support/served_session.rs"]
mod served_session;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The numbers of a closing line by their names, and how it says that the server ended.
fn read(line: &str) -> (BTreeMap<String, u64>, String) {
    let counts = line
        .strip_prefix("coral-server: counts ")
        .unwrap_or_else(|| panic!("no closing line: {line}"));
    let (counts, end) = counts.split_once(" end=").expect("how it ended");
    let one = |c: &str| {
        let (name, value) = c.split_once('=').expect("a name and a number");
        (name.to_string(), value.parse().expect("a number"))
    };
    (counts.split(' ').map(one).collect(), end.to_string())
}

/// One request for `most` tokens behind `pages` pages of a prompt and a token more. `c`: whose
/// prompt it is.
fn one(c: u32, pages: u32, most: u32) -> Asked {
    let prompt = (0..=pages * PAGE).map(|i| 20 + 300 * c + i).collect();
    Asked {
        at: 0,
        prompt,
        most,
        stop: None,
        leaves: None,
        every: 1,
    }
}

/// Eight prompts fill the pool, so the cache lets pages go for the ninth, which is found when it
/// comes once more; then a record that is refused once and goes again.
#[test]
fn a_refusal_a_page_let_go_and_a_cache_hit_are_in_the_line() {
    alone(
        "a_refusal_a_page_let_go_and_a_cache_hit_are_in_the_line",
        || {
            let mut s = Serves::open(&ONE, Pages::Cached);
            let before = read(&s.told()).0;
            for name in [
                "records_sent",
                "records_refused",
                "records_put_off",
                "pages_held_most",
                "cache_pages_let_go",
                "prompt_tokens_cached",
            ] {
                assert_eq!(
                    before.get(name),
                    Some(&0),
                    "{name} before a record: {before:?}"
                );
            }
            for c in 0..9 {
                s.all_served(&[one(c, 15, 1)], &Faults::new(), false);
            }
            s.all_served(&[one(8, 15, 1)], &Faults::new(), false);
            let now = read(&s.told()).0;
            assert_eq!(
                now["records_sent"],
                s.s.submitted_batches.len() as u64,
                "{now:?}"
            );
            assert_eq!(
                (
                    now["records_refused"],
                    now["prompt_tokens_cached"],
                    s.s.found
                ),
                (0, 240, 240),
                "{now:?}"
            );
            assert_eq!(
                (now["prompt_tokens"], now["pages"]),
                (10 * 241, two_gpus::PAGES),
                "{now:?}"
            );
            assert!(
                (8..=60).contains(&now["cache_pages_let_go"]),
                "the ninth lacked eight pages: {now:?}"
            );
            // Nine prompts of 15 full pages went in, and what is not free is still there.
            let free = BatchExecutor::free_page_count(&s.s, StoreIdWire(0))
                .expect("the request slots have the pages") as u64;
            assert_eq!(
                now["cache_pages_let_go"],
                9 * 15 - (two_gpus::PAGES - free),
                "each page that went, once: {now:?}"
            );
            assert!(
                (16..=32).contains(&now["pages_held_most"]),
                "one request of 16 pages at a time: {now:?}"
            );

            let heard = s.refused(&[one(9, 1, 2)], |s, _| {
                s.refuses = Some(CallRefusalWire::NotCompleted)
            });
            assert_eq!((heard[0].1, heard[0].0.len()), (Some(EndWire::Done), 2));
            let after = read(&s.told()).0;
            assert_eq!(
                (
                    after.get("records_refused[NotCompleted]"),
                    after["requests_unserved"]
                ),
                (Some(&1), 0),
                "{after:?}"
            );
            assert_eq!(
                after["records_sent"],
                s.s.submitted_batches.len() as u64,
                "{after:?}"
            );
            let _went = s.close();
        },
    );
}

/// A client that reads nothing has room for a few outputs. Its request is paused then, which is
/// counted, and no record goes for it.
#[test]
fn a_record_that_waits_for_a_client_is_counted() {
    alone("a_record_that_waits_for_a_client_is_counted", || {
        let mut s = Serves::open(&ONE, Pages::OwnedByRequests);
        let beside = Asked {
            every: 3,
            ..one(1, 1, 24)
        };
        let heard = s.all_served(
            &[
                Asked {
                    every: NEVER,
                    ..one(0, 1, 8)
                },
                beside,
            ],
            &Faults::new(),
            false,
        );
        assert_eq!((heard[1].0.len(), heard[1].1), (24, Some(EndWire::Done)));
        let now = read(&s.told()).0;
        assert!(
            now.get("records_put_off[ClientsFull]")
                .is_some_and(|n| *n > 0),
            "{now:?}"
        );
        assert_eq!(
            now["records_sent"],
            s.s.submitted_batches.len() as u64,
            "one that waits is not one that went: {now:?}"
        );
        let _went = s.close();
    });
}

/// The request slots of `fake-serve`.
const SLOTS: u64 = 32;

/// The answer to `GET /metrics`.
fn page(at: &str) -> Result<String, Error> {
    let (mut to, mut got) = (TcpStream::connect(at)?, String::new());
    to.write_all(b"GET /metrics HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n")?;
    to.read_to_string(&mut got)?;
    Ok(got)
}

/// How many requests have a request slot now and how many wait for one, by vLLM's names for them.
fn running_and_waiting(at: &str) -> Result<(u64, u64), Error> {
    let got = page(at)?;
    let now = |name: &str| {
        let line = got.lines().find(|l| l.starts_with(name));
        line.and_then(|l| l.split_once("} ")?.1.parse().ok())
            .ok_or_else(|| Error::other(got.clone()))
    };
    Ok((
        now("vllm:num_requests_running{")?,
        now("vllm:num_requests_waiting{")?,
    ))
}

/// The values of our own counts in `GET /metrics` by their names, as the closing line writes them.
fn metrics(at: &str) -> Result<BTreeMap<String, u64>, Error> {
    let got = page(at)?;
    let one = |l: &str| {
        let (name, rest) = l.strip_prefix("coral:")?.split_once('{')?;
        let (labels, value) = rest.split_once("} ")?;
        let why = labels
            .split_once("why=\"")
            .map(|(_, w)| format!("[{}]", w.trim_end_matches('"')));
        Some((
            format!("{name}{}", why.unwrap_or_default()),
            value.parse().ok()?,
        ))
    };
    Ok(got.lines().filter_map(one).collect())
}

/// What `/metrics` says when no request has a page any more. The scheduler gives the last tokens to
/// the client, then takes the request's pages back, and then writes how many are free: an answer
/// read in between is not the last one.
fn settled(at: &str) -> Result<BTreeMap<String, u64>, Error> {
    let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        let now = metrics(at)?;
        if now["pages_without_a_request_now"] == now["pages"] {
            return Ok(now);
        }
        if std::time::Instant::now() > end {
            return Err(Error::other(format!(
                "a request that is over still has pages: {now:?}"
            )));
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// **The closing line of the server has what `/metrics` said last**, and it stands before the last
/// line. First the same prompt goes twice and is found in the cache. Then more answers than there
/// are request slots are asked for by clients that read nothing, so three more requests wait for a
/// slot until these clients leave.
#[test]
fn the_closing_line_has_the_numbers_of_metrics() -> Result<(), Error> {
    let mut running = Running::start(&["--prefix-cache", "on"])?;
    let at = running.at.clone();
    let words: Vec<String> = (1..=40).map(|w: u32| w.to_string()).collect();
    let body = format!(
        r#"{{"prompt":[{}],"max_tokens":3,"temperature":0,"ignore_eos":true}}"#,
        words.join(",")
    );
    for _ in 0..2 {
        let got = ask(&at, &body)?;
        assert!(got.starts_with("HTTP/1.1 200"), "{got}");
    }
    let now = metrics(&at)?;
    assert_eq!(
        (
            now["prompt_tokens"],
            now["prompt_tokens_cached"],
            now["requests_running_most"]
        ),
        (80, 32, 1),
        "{now:?}"
    );
    let without = now["requests_waiting_most"];

    // Long answers that nobody reads: each stands once its client has no room.
    let holds = || -> Result<TcpStream, Error> {
        let mut to = TcpStream::connect(&at)?;
        let long =
            r#"{"prompt":[1],"max_tokens":60000,"temperature":0,"ignore_eos":true,"stream":true}"#;
        let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nContent-Length:";
        write!(to, "{head} {}\r\n\r\n{long}", long.len())?;
        Ok(to)
    };
    // Whoever has just come waits for a moment, a slot free or not. So this asks for both numbers:
    // all the slots are taken, and that many wait behind them.
    let until = |wait: u64| -> Result<(), Error> {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while running_and_waiting(&at)? != (SLOTS, wait) {
            if std::time::Instant::now() > end {
                let now = running_and_waiting(&at)?;
                return Err(Error::other(format!("{now:?}, not {:?}", (SLOTS, wait))));
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        Ok(())
    };
    let holding: Vec<TcpStream> = (0..=SLOTS).map(|_| holds()).collect::<Result<_, _>>()?;
    until(1)?;
    let last = std::thread::scope(|t| {
        let waits: Vec<_> = (0..3).map(|_| t.spawn(|| ask(&at, &body))).collect();
        until(4)?;
        drop(holding);
        for w in waits {
            let got = w.join().map_err(|_| Error::other("a client panicked"))??;
            assert!(got.starts_with("HTTP/1.1 200"), "{got}");
        }
        settled(&at)
    })?;
    assert!(
        without < 3 && last["requests_waiting_most"] >= 4,
        "{last:?}"
    );
    assert_eq!(running_and_waiting(&at)?.1, 0, "nobody waits any more");
    // Two requests of three records each, then three that may share theirs, and the long ones.
    assert!(last["records_sent"] >= 9, "{last:?}");

    assert!(std::process::Command::new("kill")
        .args(["-TERM", &running.server.0.id().to_string()])
        .status()?
        .success());
    let said: Vec<String> = running.lines.by_ref().collect::<Result<_, _>>()?;
    assert_eq!(running.server.0.wait()?.code(), Some(0));
    let [.., counts, closing] = &said[..] else {
        panic!("{said:?}")
    };
    assert_eq!(closing, "coral-server: received SIGTERM, closing");
    assert_eq!(read(counts), (last, r#""Terminate""#.to_string()));
    Ok(())
}

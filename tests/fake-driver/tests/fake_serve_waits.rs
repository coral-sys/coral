//! **More requests than `fake-serve` has request slots**: that all wait for their answer in the
//! engine, how many the server takes in, and what one that waits costs. What the server answers is
//! in `fake_serve.rs`.
#![cfg(coral_fake_driver)]
use fake_server::{ask, asked_of, inside, Running};
use std::io::{Error, Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::sync::Barrier;
use std::time::{Duration, Instant};

#[path = "support/fake_server.rs"]
mod fake_server;

/// How many requests the server says that it takes in.
fn most(running: &Running) -> Option<usize> {
    let room = running
        .said
        .iter()
        .find_map(|l| l.strip_prefix("coral-server: at most "))?;
    let (n, of) = room.split_once(' ')?;
    of.starts_with("requests, those that wait for a request slot among them")
        .then(|| n.parse().ok())?
}

/// **More requests at once than the server has request slots wait, and each gets its own whole
/// answer**, each of another length.
#[test]
fn a_request_without_a_slot_waits_for_its_answer() -> Result<(), Error> {
    const CLIENTS: usize = 100;
    let running = Running::start(&[])?;
    let at = running.at.as_str();
    let answers: Vec<(usize, Result<String, Error>)> = std::thread::scope(|t| {
        let one = |i: usize| {
            let tokens = 20 + i;
            let body = format!(
                r#"{{"prompt":[{i},7,8],"max_tokens":{tokens},"temperature":0,"ignore_eos":true}}"#
            );
            t.spawn(move || (tokens, ask(at, &body)))
        };
        let all: Vec<_> = (0..CLIENTS).map(one).collect();
        all.into_iter().filter_map(|c| c.join().ok()).collect()
    });
    assert_eq!(answers.len(), CLIENTS);
    for (tokens, got) in answers {
        let got = got?;
        assert!(got.starts_with("HTTP/1.1 200"), "{tokens}: {got}");
        assert!(
            got.contains(&format!(r#""completion_tokens":{tokens}"#)),
            "{tokens}: {got}"
        );
    }
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

/// Runs the test `name` again in a process that may open 4,096 files, and gives `false`; in that
/// process, `true`. A shell gives 1,024 as a rule, and a test's clients need one each.
fn with_many_files(name: &str) -> Result<bool, Error> {
    const MARK: &str = "CORAL_TEST_MANY_FILES";
    if std::env::var_os(MARK).is_some() {
        return Ok(true);
    }
    let again = r#"ulimit -Sn 4096 && exec "$0" "$@""#;
    let me = std::env::current_exe()?;
    let ended = Command::new("sh")
        .args(["-c", again])
        .arg(me)
        .args([name, "--exact", "--nocapture"])
        .env(MARK, "1")
        .status()?;
    assert!(ended.success(), "{name}, with many files: {ended}");
    Ok(false)
}

/// **A thousand clients at once are all served**, and none is told that the server is busy: it
/// takes in as many as the connections leave, which it says when it starts. `GET /health` is
/// answered all the while.
#[test]
fn a_thousand_clients_at_once_are_all_served() -> Result<(), Error> {
    if !with_many_files("a_thousand_clients_at_once_are_all_served")? {
        return Ok(());
    }
    const CLIENTS: usize = 1000;
    let running = Running::start(&[])?;
    let at = running.at.as_str();
    let together = Barrier::new(CLIENTS);
    let one = |i: usize| -> Result<String, Error> {
        let to = TcpStream::connect(at);
        together.wait();
        let tokens = 1 + i % 3;
        let body = format!(
            r#"{{"prompt":[{}],"max_tokens":{tokens},"temperature":0,"ignore_eos":true}}"#,
            i % 800
        );
        let got = asked_of(to?, &body)?;
        let served = got.starts_with("HTTP/1.1 200")
            && got.contains(&format!(r#""completion_tokens":{tokens}"#));
        served
            .then(String::new)
            .ok_or(Error::other(format!("client {i}: {got}")))
    };
    let (health, refused) = std::thread::scope(|t| {
        let one = &one;
        let clients: Vec<_> = (0..CLIENTS).map(|i| t.spawn(move || one(i))).collect();
        let mut health = 0;
        while clients.iter().any(|c| !c.is_finished()) {
            let mut to = TcpStream::connect(at)?;
            write!(
                to,
                "GET /health HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n"
            )?;
            let mut got = String::new();
            to.read_to_string(&mut got)?;
            assert!(got.starts_with("HTTP/1.1 200"), "{got}");
            health += 1;
        }
        let ends = clients
            .into_iter()
            .map(|c| c.join().unwrap_or(Err(Error::other("a client panicked"))));
        Ok::<_, Error>((
            health,
            ends.filter_map(Result::err)
                .map(|e| e.to_string())
                .collect::<Vec<_>>(),
        ))
    })?;
    assert!(
        refused.is_empty() && health > 0,
        "{} not served, {health} looks at /health: {:?}",
        refused.len(),
        refused.first()
    );
    let most = most(&running);
    assert!(
        most.is_some_and(|n| (CLIENTS..5120).contains(&n)),
        "{most:?}"
    );
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

/// The memory of the process `id` that is in use, in KiB.
fn resident(id: u32) -> Result<u64, Error> {
    let status = std::fs::read_to_string(format!("/proc/{id}/status"))?;
    let line = status.lines().find_map(|l| l.strip_prefix("VmRSS:"));
    line.and_then(|l| l.split_whitespace().next()?.parse().ok())
        .ok_or(Error::other("no VmRSS"))
}

/// **A head longer than 64 KiB is refused with 431**, so that no request holds more.
/// One of 60 KiB is served, also with a body of 2 MiB: what is longer than a connection's buffer is
/// read in pieces.
#[test]
fn a_long_head_is_refused() -> Result<(), Error> {
    let running = Running::start(&[])?;
    for (long, spaces, status) in [(60, 0, "200"), (60, 2 << 20, "200"), (100, 0, "431")] {
        let body = format!(
            r#"{{"prompt":[1],"max_tokens":1,"temperature":0,"ignore_eos":true{}}}"#,
            " ".repeat(spaces)
        );
        let head = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nX-Long: {}",
            "a".repeat(long << 10)
        );
        let mut to = TcpStream::connect(&running.at)?;
        // The rest of a head that is refused is never read, so the connection may end by a reset.
        let sent = write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        assert!(
            sent.is_ok() || status == "431",
            "a head of {long} KiB, a body of {} bytes: {sent:?}",
            body.len()
        );
        let mut first = [0; 12];
        to.read_exact(&mut first)?;
        let got = String::from_utf8_lossy(&first).into_owned();
        assert_eq!(
            got,
            format!("HTTP/1.1 {status}"),
            "a head of {long} KiB, a body of {} bytes",
            body.len()
        );
    }
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

/// **A request that waits holds its prompt and little more, however long its body was**: 200 of
/// them, each with 20,000 tokens and 1 MiB of spaces behind them, in front of a server whose slots
/// are all taken by answers that nobody reads. They come one behind the other, so what reading one
/// took is there for the next. 12 bytes a token are 235 KiB, and a connection has its buffers.
/// `GET /health`, `/metrics` and `/v1/models` are answered meanwhile.
#[test]
fn a_request_that_waits_holds_its_prompt_and_little_more() -> Result<(), Error> {
    const WAIT: usize = 200;
    let running = Running::start(&[])?;
    let at = running.at.as_str();
    let sent = |body: &str| -> Result<TcpStream, Error> {
        let mut to = TcpStream::connect(at)?;
        let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nContent-Length:";
        write!(to, "{head} {}\r\n\r\n{body}", body.len())?;
        Ok(to)
    };
    let all_in = |n: usize| -> Result<(), Error> {
        let since = Instant::now();
        while inside(at)? < n {
            if since.elapsed() > Duration::from_secs(20) {
                return Err(Error::other(format!("{} of {n} are in", inside(at)?)));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    };
    // More than there are slots, so that every slot is taken.
    let long =
        r#"{"prompt":[1],"max_tokens":60000,"temperature":0,"ignore_eos":true,"stream":true}"#;
    let holding: Vec<TcpStream> = (0..64).map(|_| sent(long)).collect::<Result<_, _>>()?;
    all_in(holding.len())?;
    let body = format!(
        r#"{{"prompt":[5{}],"max_tokens":1,"temperature":0,"ignore_eos":true{}}}"#,
        ",7".repeat(19_999),
        " ".repeat(1 << 20)
    );
    // What the first one takes is there for the others.
    let mut waiting = vec![sent(&body)?];
    all_in(holding.len() + 1)?;
    let before = resident(running.server.0.id())?;
    for n in 1..=WAIT {
        waiting.push(sent(&body)?);
        all_in(holding.len() + 1 + n)?;
    }
    let each = resident(running.server.0.id())?.saturating_sub(before) / WAIT as u64;
    println!("each of {WAIT} that wait takes {each} KiB");
    assert!((200..480).contains(&each), "{each} KiB for each that waits");
    for path in ["/health", "/metrics", "/v1/models"] {
        let mut to = TcpStream::connect(at)?;
        write!(
            to,
            "GET {path} HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n"
        )?;
        let mut got = String::new();
        to.read_to_string(&mut got)?;
        assert!(got.starts_with("HTTP/1.1 200"), "{path}: {got}");
    }
    drop((holding, waiting));
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

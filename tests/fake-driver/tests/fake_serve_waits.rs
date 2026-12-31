//! **More requests than `fake-serve` serves at once**: who waits, for how long, what one that waits
//! costs, and who is told to try again. What the server answers is in `fake_serve.rs`.
#![cfg(coral_fake_driver)]
use fake_server::{ask, asked_of, fake_serve, Running};
use std::io::{BufRead, BufReader, Error, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::sync::Barrier;
use std::time::{Duration, Instant};

#[path = "support/fake_server.rs"]
mod fake_server;

/// The requests that the fake server serves at once.
const PLACES: usize = 9;

/// **More requests at once than the server serves wait, and each gets its own whole answer**: twice
/// as many, each of another length. One more is told to try again at once: a wait is over only
/// after 5 minutes here, and the bodies that hold the places are given up after one.
#[test]
fn a_request_past_the_limit_waits_for_its_answer() -> Result<(), Error> {
    let running = Running::start(&["--max-waiting", &PLACES.to_string()])?;
    let room = "coral-server: 9 requests at once, and at most 9 more wait, each for 300 s";
    assert!(
        running.said.iter().any(|l| l == room),
        "{:#?}",
        running.said
    );
    let at = running.at.as_str();
    let answers: Vec<(usize, Result<String, Error>)> = std::thread::scope(|t| {
        let one = |i: usize| {
            let tokens = 20 + i;
            let body = format!(
                r#"{{"prompt":[{i},7,8],"max_tokens":{tokens},"temperature":0,"ignore_eos":true}}"#
            );
            t.spawn(move || (tokens, ask(at, &body)))
        };
        let all: Vec<_> = (0..2 * PLACES).map(one).collect();
        all.into_iter().filter_map(|c| c.join().ok()).collect()
    });
    assert_eq!(answers.len(), 2 * PLACES);
    for (tokens, got) in answers {
        let got = got?;
        assert!(got.starts_with("HTTP/1.1 200"), "{tokens}: {got}");
        assert!(
            got.contains(&format!(r#""completion_tokens":{tokens}"#)),
            "{tokens}: {got}"
        );
    }
    let _holding: Vec<TcpStream> = (0..PLACES)
        .map(|_| with_a_place(at))
        .collect::<Result<_, _>>()?;
    let _waiting: Vec<TcpStream> = (0..PLACES)
        .map(|_| without_its_body(at))
        .collect::<Result<_, _>>()?;
    // Nothing tells a client that it waits. One that comes before they all do waits too, until the
    // bodies are given up.
    std::thread::sleep(Duration::from_millis(500));
    let refused = loop {
        let got = ask(at, r#"{"prompt":[1],"max_tokens":1,"ignore_eos":true}"#)?;
        if !got.starts_with("HTTP/1.1 200") {
            break got;
        }
    };
    assert!(
        refused.starts_with("HTTP/1.1 503") && refused.to_lowercase().contains("retry-after: "),
        "{refused}"
    );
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

/// **A thousand clients at once are all served**, nine at a time, and none is told that the server
/// is busy: without `--max-waiting` as many wait as the connections leave, which the server says
/// when it starts. `GET /health` is answered all the while.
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
    let room = running
        .said
        .iter()
        .find_map(|l| l.strip_prefix("coral-server: 9 requests at once, and at most "));
    let most = room.and_then(|l| l.split(' ').next()?.parse::<usize>().ok());
    assert!(
        most.is_some_and(|n| (CLIENTS..5120).contains(&n)),
        "{room:?}"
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

/// Sends `bytes` as far as the system takes them now: how many.
fn push(to: &mut TcpStream, bytes: &[u8]) -> Result<usize, Error> {
    to.set_nonblocking(true)?;
    let mut sent = 0;
    while sent < bytes.len() {
        match to.write(&bytes[sent..]) {
            Ok(n) => sent += n,
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(e) => return Err(e),
        }
    }
    Ok(sent)
}

/// **A request that waits on a connection which had a large body before holds little memory too**,
/// though the server's buffer grows with that body, and stays while the connection does. 100
/// connections, each with a body of 2 MiB that is served, then with the same again, which waits.
#[test]
fn a_request_that_waits_on_a_used_connection_holds_little_memory() -> Result<(), Error> {
    const WAIT: u64 = 100;
    let running = Running::start(&[])?;
    let at = running.at.as_str();
    let mut body = br#"{"prompt":[1],"max_tokens":1,"temperature":0,"ignore_eos":true"#.to_vec();
    body.resize(2 << 20, b' ');
    body.push(b'}');
    let head = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let asked = [head.as_bytes(), &body[..]].concat();
    let before = resident(running.server.0.id())?;
    let mut waiting = Vec::new();
    for _ in 0..WAIT {
        let mut to = TcpStream::connect(at)?;
        to.write_all(&asked)?;
        let mut answer = BufReader::new(to.try_clone()?);
        let (mut line, mut length) = (String::new(), 0);
        answer.read_line(&mut line)?;
        assert!(line.starts_with("HTTP/1.1 200"), "{line}");
        while line != "\r\n" {
            line.clear();
            answer.read_line(&mut line)?;
            let of = line.to_ascii_lowercase();
            length = of
                .strip_prefix("content-length: ")
                .and_then(|n| n.trim().parse().ok())
                .unwrap_or(length);
        }
        answer.read_exact(&mut vec![0; length])?;
        waiting.push(to);
    }
    let _holding: Vec<TcpStream> = (0..PLACES)
        .map(|_| with_a_place(at))
        .collect::<Result<_, _>>()?;
    for to in &mut waiting {
        push(to, &asked)?;
    }
    std::thread::sleep(Duration::from_secs(1));
    let more = resident(running.server.0.id())?.saturating_sub(before);
    println!("{WAIT} wait on used connections: {more} KiB more memory");
    assert!(more < 512 * WAIT, "{more} KiB for {WAIT} that wait");
    drop(waiting);
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

/// **A head longer than 64 KiB is refused with 431**, so that one that waits does not hold more.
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

/// **A request that waits holds little of the server's memory, however long its body is**, since
/// nobody reads the body before there is a place: 300 of them, each with a body of 1 MiB that its
/// client sends as far as the system takes it, cost less than 64 KiB each.
#[test]
fn a_request_that_waits_holds_little_memory() -> Result<(), Error> {
    const WAIT: u64 = 300;
    let running = Running::start(&[])?;
    let at = running.at.as_str();
    let _holding: Vec<TcpStream> = (0..PLACES)
        .map(|_| with_a_place(at))
        .collect::<Result<_, _>>()?;
    let before = resident(running.server.0.id())?;
    let (mut waiting, mut sent) = (Vec::new(), 0);
    for _ in 0..WAIT {
        let mut to = TcpStream::connect(at)?;
        write!(
            to,
            "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nContent-Length: {}\r\n\r\n",
            1 << 20
        )?;
        sent += push(&mut to, &vec![b' '; 1 << 20])? / 1024;
        waiting.push(to);
    }
    std::thread::sleep(Duration::from_secs(1));
    let more = resident(running.server.0.id())?.saturating_sub(before);
    println!("{WAIT} wait, {sent} KiB of their bodies were sent: {more} KiB more memory");
    assert!(
        sent > 100 * waiting.len(),
        "their bodies are on the way: {sent} KiB"
    );
    assert!(more < 64 * WAIT, "{more} KiB for {WAIT} that wait");
    drop(waiting);
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

/// How many may wait is a whole number: anything else is refused by name, before a GPU is opened.
/// With 0 nobody waits.
#[test]
fn how_many_may_wait_is_read_from_the_command_line() -> Result<(), Error> {
    let (code, said, _) = fake_serve(&["--max-waiting", "many"])?;
    let last = said.lines().last().unwrap_or_default();
    assert_eq!(code, Some(2), "{said}");
    assert!(
        last.ends_with("refused: --max-waiting many: how many requests may wait, a whole number"),
        "{last}"
    );
    assert!(!said.contains("opened GPUs"), "{said}");
    let running = Running::start(&["--max-waiting", "0"])?;
    let at = running.at.as_str();
    let _holding: Vec<TcpStream> = (0..PLACES)
        .map(|_| with_a_place(at))
        .collect::<Result<_, _>>()?;
    let refused = ask(at, r#"{"prompt":[1],"max_tokens":1,"ignore_eos":true}"#)?;
    assert!(
        refused.starts_with("HTTP/1.1 503"),
        "{PLACES} hold a place, and nobody may wait: {refused}"
    );
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

/// A request to the server at `at` that has its place, and whose body does not come. The server
/// asks for a body (`100 Continue`) when it begins to read it, and it reads none before the request
/// has its place; one that finds none is refused instead.
fn with_a_place(at: &str) -> Result<TcpStream, Error> {
    const GO_ON: &[u8] = b"HTTP/1.1 100 Continue\r\n\r\n";
    let mut to = TcpStream::connect(at)?;
    write!(to, "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nContent-Length: 50\r\nExpect: 100-continue\r\n\r\n")?;
    let mut got = [0; GO_ON.len()];
    to.read_exact(&mut got)?;
    if got != GO_ON {
        return Err(Error::other(format!(
            "it has no place: {}",
            String::from_utf8_lossy(&got)
        )));
    }
    Ok(to)
}

/// A request to the server at `at` whose body does not come: it takes a place as soon as one is
/// free.
fn without_its_body(at: &str) -> Result<TcpStream, Error> {
    let mut to = TcpStream::connect(at)?;
    write!(
        to,
        "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nContent-Length: 50\r\n\r\n"
    )?;
    Ok(to)
}

/// **A request that waits too long is told to try again**, after the time that the server was given
/// and not before; `GET /health`, `/metrics` and `/v1/models` are answered all the while. When the
/// places are free again, the next request is served.
#[test]
fn a_request_that_waits_too_long_is_told_to_try_again() -> Result<(), Error> {
    let running = Running::start(&["--wait-s", "2"])?;
    let at = running.at.as_str();
    let body = r#"{"prompt":[1],"max_tokens":1,"ignore_eos":true}"#;
    let holding: Vec<TcpStream> = (0..PLACES)
        .map(|_| with_a_place(at))
        .collect::<Result<_, _>>()?;
    let from = Instant::now();
    let got = ask(at, body)?;
    assert!(
        got.starts_with("HTTP/1.1 503") && got.to_lowercase().contains("retry-after: "),
        "{got}"
    );
    assert!(got.contains("the server is busy; try again"), "{got}");
    assert!(
        from.elapsed() >= Duration::from_secs(2),
        "it waited {:?}",
        from.elapsed()
    );
    let waits = std::thread::scope(|t| {
        let waits = t.spawn(|| ask(at, body));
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
        assert!(!waits.is_finished(), "the other one still waits");
        drop(holding);
        waits
            .join()
            .map_err(|_| Error::other("the client panicked"))?
    })?;
    assert!(
        waits.starts_with("HTTP/1.1 200"),
        "a place came free while it waited: {waits}"
    );
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

/// **Clients that leave in the middle make nobody else be refused**: as many as there are places
/// ask, hear the first tokens, leave, and ask again at once, forty times each.
#[test]
fn clients_that_leave_make_nobody_be_refused() -> Result<(), Error> {
    let running = Running::start(&[])?;
    let at = running.at.as_str();
    let body =
        r#"{"prompt":[1,2,3],"max_tokens":400,"temperature":0,"ignore_eos":true,"stream":true}"#;
    let one = || -> Result<(), Error> {
        for turn in 0..40 {
            let mut to = TcpStream::connect(at)?;
            write!(
                to,
                "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )?;
            let mut first = [0; 12];
            to.read_exact(&mut first)?;
            if first != *b"HTTP/1.1 200" {
                return Err(Error::other(format!(
                    "turn {turn}: {}",
                    String::from_utf8_lossy(&first)
                )));
            }
        }
        Ok(())
    };
    let all: Vec<Result<(), Error>> = std::thread::scope(|t| {
        let clients: Vec<_> = (0..PLACES).map(|_| t.spawn(one)).collect();
        clients
            .into_iter()
            .map(|c| c.join().unwrap_or(Err(Error::other("a client panicked"))))
            .collect()
    });
    all.into_iter().collect::<Result<Vec<()>, _>>()?;
    assert_eq!(running.stop()?.1, Some(0));
    Ok(())
}

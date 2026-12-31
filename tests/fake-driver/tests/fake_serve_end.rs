//! **How `fake-serve` ends**: by a stop at the ready line and during startup, and with an output
//! that nobody reads. What it answers is in `fake_serve.rs`, and there too how it ends when its GPU
//! does not come to rest.
#![cfg(coral_fake_driver)]
use fake_server::{command, Server};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Error, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::ExitStatusExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[path = "support/fake_server.rs"]
mod fake_server;

/// Linux's flag for a file whose writes are refused where they would wait.
const O_NONBLOCK: i32 = 0o4000;

/// Starts a server with `args` and sends it `signals` as soon as it says a line that starts with
/// `at`, or at once if that is empty. What it said, and how it ended.
fn stopped_at(
    args: &[&str],
    at: &str,
    signals: &[&str],
) -> Result<(Vec<String>, std::process::ExitStatus), Error> {
    // A server that a signal ends removes nothing, so its temporary files get a folder of their
    // own, which goes at the end.
    let own = std::env::temp_dir().join(format!(
        "coral-stopped-{}-{}{}",
        std::process::id(),
        at.len(),
        signals.concat()
    ));
    std::fs::create_dir(&own)?;
    let mut server = Server(
        command(args)
            .env("TMPDIR", &own)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?,
    );
    let id = server.0.id();
    // The `kill`s are started now and wait at a pipe, so that nothing has to start first when the
    // line comes.
    let kills = signals
        .iter()
        .map(|s| format!("kill -{s} {id};"))
        .collect::<String>();
    let mut kill = Command::new("sh")
        .args(["-c", &format!("read -r now; {kills}")])
        .stdin(Stdio::piped())
        .spawn()?;
    let mut now = kill.stdin.take();
    let mut said = Vec::new();
    if at.is_empty() {
        drop(now.take());
    }
    for line in BufReader::new(server.0.stdout.take().ok_or(Error::other("no output"))?).lines() {
        let line = line?;
        if line.starts_with(at) {
            drop(now.take());
        }
        said.push(line);
    }
    let ended = server.0.wait()?;
    kill.wait()?;
    std::fs::remove_dir_all(&own)?;
    Ok((said, ended))
}

/// **A stop at the ready line closes the server**, however soon it comes: by SIGTERM, by SIGINT,
/// and by two in a row, of which the second changes nothing. The server says which it was, and ends
/// with 0.
#[test]
fn a_stop_at_the_ready_line_closes_the_server() -> Result<(), Error> {
    for (signals, name) in [
        (&["TERM"][..], "SIGTERM"),
        (&["INT"], "SIGINT"),
        (&["TERM", "TERM"], "SIGTERM"),
    ] {
        let (said, ended) = stopped_at(&[], "coral-server: ready, listening on ", signals)?;
        assert_eq!(ended.code(), Some(0), "{signals:?}: {said:#?}");
        let closing = format!("coral-server: received {name}, closing");
        assert_eq!(
            said.iter()
                .filter(|l| l.starts_with("coral-server: received "))
                .collect::<Vec<_>>(),
            [&closing]
        );
        assert_eq!(said.last(), Some(&closing));
    }
    Ok(())
}

/// **A standard output that is full and that nobody reads holds neither the requests nor the
/// stop.** The pipe is filled after the last line of the startup, so the server's line that it is
/// ready finds no room. It answers, and SIGTERM ends it with 0. A server whose serving thread
/// writes that line itself hangs there, and only SIGKILL ends it.
#[test]
fn a_full_output_that_nobody_reads_does_not_hold_the_server() -> Result<(), Error> {
    let go = std::env::temp_dir().join(format!("coral-full-output-{}", std::process::id()));
    // An address that nothing else on this machine takes: the line that names the server's port is
    // not read.
    let port = TcpListener::bind("127.77.0.1:0")?.local_addr()?.port();
    let at = format!("127.77.0.1:{port}");
    let after = go.to_str().ok_or(Error::other("not text"))?;
    let mut server = command(&["--listen", &at, "--after", after]);
    let mut server = Server(
        server
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?,
    );
    let id = server.0.id();
    let mut lines =
        BufReader::new(server.0.stdout.take().ok_or(Error::other("no output"))?).lines();
    while !lines
        .next()
        .ok_or(Error::other("it ended before it was asked to"))??
        .starts_with("stand-in: serves once ")
    {}

    // The same pipe, opened so that a write without room is refused.
    let mut pipe = OpenOptions::new()
        .write(true)
        .custom_flags(O_NONBLOCK)
        .open(format!("/proc/{id}/fd/1"))?;
    for piece in [&[b'\n'; 4096][..], b"\n"] {
        while let Ok(n) = pipe.write(piece) {
            assert!(n > 0);
        }
    }
    assert_eq!(
        pipe.write(b"\n").map_err(|e| e.kind()),
        Err(ErrorKind::WouldBlock)
    );
    std::fs::write(&go, "")?;

    let begun = Instant::now();
    let mut to = loop {
        match TcpStream::connect(&at) {
            Ok(to) => break to,
            Err(e) if begun.elapsed() > Duration::from_secs(60) => return Err(e),
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    to.set_read_timeout(Some(Duration::from_secs(60)))?;
    write!(
        to,
        "GET /health HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n"
    )?;
    let mut got = String::new();
    to.read_to_string(&mut got)?;
    assert!(got.starts_with("HTTP/1.1 200"), "{got}");
    assert!(Command::new("kill")
        .args(["-TERM", &id.to_string()])
        .status()?
        .success());
    assert_eq!(server.0.wait()?.code(), Some(0));
    std::fs::remove_file(&go)
}

/// **A stop during startup ends the server at once, by the signal itself**: before it said a line,
/// at its first, and in the middle of what it opens. It never gets ready, and nothing waits for the
/// rest of startup. It would serve only once a file is there that nobody makes, so a signal that
/// comes late still finds it before it listens.
#[test]
fn a_stop_during_startup_ends_the_server_at_once() -> Result<(), Error> {
    for (at, signal, number) in [
        ("", "TERM", 15),
        ("UNVERIFIED TEST BUILD", "INT", 2),
        ("stand-in input: plans", "TERM", 15),
        ("mi210: files read: kernel manifests ", "TERM", 15),
        ("mi210: opened GPUs [0] with (SHA-256):", "INT", 2),
    ] {
        let (said, ended) = stopped_at(&["--after", "/nobody/makes/this"], at, &[signal])?;
        assert_eq!(
            (ended.signal(), ended.code()),
            (Some(number), None),
            "at `{at}`: {said:#?}"
        );
        assert!(
            !said
                .iter()
                .any(|l| l.contains("ready") || l.contains("closing")),
            "at `{at}`: {said:#?}"
        );
    }
    Ok(())
}

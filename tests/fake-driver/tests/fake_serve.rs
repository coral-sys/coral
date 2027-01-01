//! fake-serve runs the MI210 server from the command line to its end: the banner first, each
//! stand-in input named, every kernel, pick and pinned file opened on the fake GPU for a small
//! model, requests answered and refused over HTTP, and exit 0 on SIGTERM. A wrong option and a
//! wrong address are refused before anything is opened. `fake_serve_end.rs` has the stops,
//! `fake_serve_log.rs` the record log, `fake_serve_waits.rs` more requests than it serves at once.
#![cfg(coral_fake_driver)]
use fake_server::{ask, command, fake_serve, Running, Server};
use std::io::{BufRead, BufReader, Error, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[path = "support/fake_server.rs"]
mod fake_server;

/// What is said when the drain of a close passes its limit: the backend's own word, so no device is
/// said to have failed.
const NOT_ENDED: &str = "the devices did not come to rest when the session closed: the backend gave a device up: a drain, with no abort begun, that has not ended within its limit";

/// The first line and the body of `GET /health`, and how long it took.
fn health(at: &str) -> Result<(String, String, Duration), Error> {
    let (asked, mut to, mut got) = (Instant::now(), TcpStream::connect(at)?, String::new());
    to.write_all(b"GET /health HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n")?;
    to.read_to_string(&mut got)?;
    let (head, body) = got.split_once("\r\n\r\n").ok_or(Error::other("no head"))?;
    Ok((
        head.lines().next().unwrap_or_default().to_string(),
        body.to_string(),
        asked.elapsed(),
    ))
}

/// **While a step hangs `GET /health` is answered at once, and it leaves 200 once the step has
/// passed its limit**: a load balancer sends no more requests then. This is one GPU, where nothing
/// is aborted, so the step ends right after all once it is let go: its request gets its whole
/// answer, and `/health` is 200 again. (A step that never ends ends the process: `step_limit.rs`.)
#[test]
fn health_leaves_200_while_a_step_hangs_and_is_back_when_it_ended_well() -> Result<(), Error> {
    let hold = std::env::temp_dir().join(format!("coral-fake-serve-hold-{}", std::process::id()));
    let running = Running::start(&["--hold", &hold.to_string_lossy()])?;
    let ok = (
        "HTTP/1.1 200 OK".to_string(),
        r#"{"status":"ok"}"#.to_string(),
    );
    let faulted = (
        "HTTP/1.1 503 Service Unavailable".to_string(),
        r#"{"status":"faulted"}"#.to_string(),
    );
    let until = |want: &(String, String)| -> Result<bool, Error> {
        for _ in 0..1_000 {
            let (line, body, took) = health(&running.at)?;
            assert!(
                took < Duration::from_secs(5),
                "/health took {took:?}: it waits for the step"
            );
            assert!(
                (&line, &body) == (&ok.0, &ok.1) || (&line, &body) == (&faulted.0, &faulted.1),
                "{line} {body}"
            );
            if (line, body) == *want {
                return Ok(true);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(false)
    };
    assert!(until(&ok)?);
    std::fs::write(&hold, b"")?;
    let at = running.at.clone();
    let client = std::thread::spawn(move || {
        ask(
            &at,
            r#"{"prompt":[1,2,3],"max_tokens":5,"temperature":0,"ignore_eos":true}"#,
        )
    });
    let left = until(&faulted);
    std::fs::remove_file(&hold)?;
    assert!(left?, "/health stayed at 200 while a step was late");
    let got = client
        .join()
        .map_err(|_| Error::other("the client panicked"))??;
    assert!(
        got.starts_with("HTTP/1.1 200") && got.contains(r#""completion_tokens":5"#),
        "{got}"
    );
    assert!(until(&ok)?, "/health did not come back");
    let (last, code, _) = running.stop()?;
    assert_eq!(
        (last.as_str(), code),
        ("coral-server: received SIGTERM, closing", Some(0))
    );
    Ok(())
}

/// The one start here that makes the served plans with all 32 layers, as the server does.
#[test]
fn the_server_answers_and_refuses_on_the_fake_and_stops_on_sigterm() -> Result<(), Error> {
    let running = Running::start(&["--layers", "all"])?;
    let (said, ready) = (&running.said, &running.at);
    let at = |start: &str| said.iter().position(|l| l.starts_with(start));
    assert_eq!(
        at("UNVERIFIED TEST BUILD: nothing served is verified"),
        Some(0)
    );
    assert!(
        at("a test build: --cfg coral_fake_driver").is_some(),
        "the build itself is known as one for tests"
    );
    assert!(
        at("stand-in: the recording fake GPU").is_some(),
        "a server on a fake names it, and so needs the flag"
    );
    for input in [
        "checkpoint",
        "opened model",
        "code objects",
        "ROCm closure",
        "hipBLASLt files",
        "plans",
    ] {
        assert!(
            at(&format!("stand-in input: {input}: ")).is_some(),
            "{input} is not named"
        );
    }
    // The digests of what was opened, after the files were read, and before the weights went to the
    // device.
    let order = [
        "mi210: files read: kernel manifests ",
        "mi210: opened GPUs [0] with (SHA-256):",
        "mi210: the weights are loaded",
    ];
    assert!(
        order.iter().all(|l| at(l).is_some()) && order.is_sorted_by_key(|l| at(l)),
        "{said:#?}"
    );
    for what in ["the reference model", "kernel manifests", "pick manifests"] {
        assert!(
            at(&format!("  {what}: ")).is_some(),
            "{what} is not printed"
        );
    }
    for what in ["ROCm closure", "hipBLASLt", "a checkpoint file"] {
        assert!(
            at(&format!("  {what}: ")).is_some(),
            "{what} is not printed"
        );
    }
    let got = ask(
        ready,
        r#"{"prompt":[1,2,3],"max_tokens":5,"temperature":0,"ignore_eos":true,"return_token_ids":true}"#,
    )?;
    assert!(got.starts_with("HTTP/1.1 200"), "{got}");
    assert!(
        got.contains(r#""finish_reason":"length""#) && got.contains(r#""completion_tokens":5"#),
        "{got}"
    );
    assert!(
        got.contains(r#""model":"small""#),
        "the model has the name that the session was given: {got}"
    );
    assert!(
        !got.contains("prompt_tokens_details"),
        "nobody asked the server to say it: {got}"
    );
    // The start says how long a request may be, and one of a token more is refused with the same
    // number.
    let longest = said.iter().find_map(|l| {
        l.strip_prefix("coral-server: a request takes up to ")?
            .split_once(" tokens, ")
    });
    let longest = longest.and_then(|(n, _)| n.parse::<u64>().ok());
    let longest =
        longest.ok_or_else(|| Error::other("the start does not say how long a request may be"))?;
    let refused = ask(
        ready,
        &format!(r#"{{"prompt":[1],"max_tokens":{longest}}}"#),
    )?;
    assert!(
        refused.starts_with("HTTP/1.1 400") && refused.contains(&format!(" {longest} ")),
        "{longest}: {refused}"
    );
    let other = ask(ready, r#"{"prompt":[1],"max_tokens":1,"model":"another"}"#)?;
    assert!(other.starts_with("HTTP/1.1 404"), "{other}");
    // An address that is taken: the second server served nothing, so it was refused, after it
    // closed what it had opened.
    let (code, second, _) = fake_serve(&["--listen", ready])?;
    let taken = second.lines().last().unwrap_or_default();
    assert_eq!(code, Some(2), "{second}");
    assert!(
        taken.starts_with("coral serve mi210: refused: ") && taken.contains("in use"),
        "{taken}"
    );
    let (last, code, written) = running.stop()?;
    assert_eq!(
        (last.as_str(), code),
        ("coral-server: received SIGTERM, closing", Some(0))
    );
    // The record log: one request was let in, and five steps gave its tokens, the first at the end
    // of its prompt.
    let of = |kind: &str| {
        written
            .lines()
            .filter(|l| l.starts_with(kind))
            .collect::<Vec<_>>()
    };
    assert!(
        matches!(of("REQ ")[..], [one] if one.ends_with(" 3")),
        "{written}"
    );
    assert_eq!(of("REC ").len(), 5, "{written}");
    Ok(())
}

/// A request that names no length has the model's whole context, and one of just that length is
/// taken: there are no draft tokens here, so nothing is kept aside.
#[test]
fn a_request_without_a_length_has_the_whole_context() -> Result<(), Error> {
    let running = Running::start(&[])?;
    fake_server::takes_the_longest(&running)?;
    let (last, code, _) = running.stop()?;
    assert_eq!(
        (last.as_str(), code),
        ("coral-server: received SIGTERM, closing", Some(0))
    );
    Ok(())
}

/// Reads what `server` says from here on, until it has ended or says that it hangs in a library's
/// exit code: its lines, and its exit code if it ended.
fn ends(
    server: &mut Server,
    lines: impl Iterator<Item = Result<String, Error>>,
) -> Result<(Vec<String>, Option<i32>), Error> {
    let mut said = Vec::new();
    for line in lines {
        said.push(line?);
        if said
            .last()
            .is_some_and(|l| l == "stand-in: a library's exit code waits for the GPU")
        {
            assert!(server.0.try_wait()?.is_none(), "it ended after all");
            return Ok((said, None));
        }
    }
    let code = server.0.wait()?.code();
    Ok((said, Some(code.ok_or(Error::other("a signal ended it"))?)))
}

/// Starts a server with `args`, stops it by SIGTERM once it listens, if it gets there, and reads it
/// to its end ([`ends`]). `exit`: it ends the process as a server without
/// `coral_server_command::end` would.
fn start_and_stop(args: &[&str], exit: bool) -> Result<(Vec<String>, Option<i32>), Error> {
    let mut c = command(args);
    if exit {
        c.env("CORAL_FAKE_ENDS_BY_EXIT", "1");
    }
    let mut server = Server(c.stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?);
    let id = server.0.id().to_string();
    let lines = BufReader::new(server.0.stdout.take().ok_or(Error::other("no output"))?).lines();
    let lines = lines.inspect(|l| {
        if l.as_ref()
            .is_ok_and(|l| l.starts_with("coral-server: ready, listening on "))
        {
            assert!(Command::new("kill")
                .args(["-TERM", &id])
                .status()
                .is_ok_and(|s| s.success()));
        }
    });
    ends(&mut server, lines)
}

/// **A GPU that does not come to rest does not hold the process's end**, though a library's exit
/// code would wait for it for ever. It is asked while the server serves and when its address is
/// taken (the drain passes its limit), while the GPU opens (a wait fails), and when startup was
/// refused (the close of the GPU fails or passes its limit). Each time the server says so in its
/// last line and ends with a code of its own, and that library's code does not run. The control:
/// ended by `exit`, the same server hangs there.
#[test]
fn a_gpu_that_does_not_come_to_rest_does_not_hold_the_end() -> Result<(), Error> {
    let taken = TcpListener::bind("127.0.0.1:0")?;
    let at = taken.local_addr()?.to_string();
    let runs = [
        (&["--stuck", "serving"][..], NOT_ENDED),
        (
            &["--stuck", "serving", "--listen", &at],
            "; then the devices did not come to rest when the session closed",
        ),
        (
            &["--stuck", "opening"],
            "the MI210's session did not start: ",
        ),
        (&["--stuck", "refused"], "the MI210 did not open: "),
        (&["--stuck", "refused-late"], "the MI210 did not open: "),
    ];
    for (args, why) in runs {
        let (said, code) = start_and_stop(args, false)?;
        let last = said.last().ok_or(Error::other("no line"))?;
        assert!(
            last.starts_with("the devices did not come to rest: ") && last.contains(why),
            "{args:?}: {last}"
        );
        assert_eq!(
            code,
            Some(coral_server_command::NOT_AT_REST),
            "{args:?}: {last}"
        );
        // A server that served says that it stopped before its devices are closed, which fails
        // here.
        let stopped = said
            .iter()
            .any(|l| l == "coral-server: received SIGTERM, closing");
        assert_eq!(stopped, args == ["--stuck", "serving"], "{said:?}");
        let (hung, code) = start_and_stop(args, true)?;
        assert_eq!(code, None, "{args:?}: exit runs the library's code");
        assert_eq!(
            hung.iter()
                .rev()
                .nth(1)
                .map(|l| l.starts_with("the devices did not come to rest: ")),
            Some(true)
        );
    }
    Ok(())
}

/// **A GPU that faults while it serves ends the process by itself**: every wait gives 700 from the
/// first step on. The client gets no good answer, nobody stops the server, and it ends with the
/// code of devices that did not come to rest, without a library's exit code. Its last line has both
/// causes whole, and first the one that came first: that of the step, then that of the close, each
/// with its GPU. Nothing of the request is in it. Standard error has the first cause as soon as it
/// is known, and it alone.
#[test]
fn a_gpu_that_faults_while_it_serves_ends_the_process() -> Result<(), Error> {
    let Running {
        mut server,
        lines,
        at,
        log,
        ..
    } = Running::start(&["--stuck", "lost"])?;
    let got = ask(
        &at,
        r#"{"prompt":[423,424],"max_tokens":5,"temperature":0,"ignore_eos":true}"#,
    )?;
    assert!(!got.starts_with("HTTP/1.1 200"), "{got}");
    let (said, code) = ends(&mut server, lines)?;
    let last = said.last().ok_or(Error::other("no line"))?;
    let (first, second) = last
        .split_once("; then ")
        .ok_or(Error::other(format!("one cause: {last}")))?;
    let step = "the devices did not come to rest: a device failed: the driver gave an error, code 700, on device 0 (the driver)";
    assert!(first.starts_with(step), "{last}");
    let close = "the devices did not come to rest when the session closed: a device failed: the driver gave an error, code 700, on device 0 (the driver)";
    assert!(second.starts_with(close), "{last}");
    assert!(!last.contains("423") && !last.contains("424"), "{last}");
    assert_eq!(code, Some(coral_server_command::NOT_AT_REST), "{last}");
    let log = log
        .join()
        .map_err(|_| Error::other("the log's reader panicked"))??;
    let stopped: Vec<&str> = log
        .lines()
        .filter_map(|l| l.strip_prefix("coral-server: the session stopped by itself: "))
        .collect();
    let step = "a device failed: the driver gave an error, code 700, on device 0 (the driver)";
    assert!(
        matches!(stopped[..], [why] if why.starts_with(step) && !why.contains("; then ")),
        "{stopped:?} in {log}"
    );
    Ok(())
}

/// **A refused startup whose GPU came to rest is a plain refusal**: the kernel does not load, the
/// GPU is closed, and the process ends by `exit` with the code of a refusal, after it said so.
#[test]
fn a_refused_startup_that_closed_its_gpu_ends_as_a_refusal() -> Result<(), Error> {
    let (said, code) = start_and_stop(&["--refuse", "kernel"], false)?;
    let last = said.last().ok_or(Error::other("no line"))?;
    assert!(
        last.contains("refused: the MI210 did not open: ") && !last.contains("come to rest"),
        "{last}"
    );
    assert_eq!(code, Some(coral_server_command::REFUSED), "{last}");
    Ok(())
}

#[test]
fn a_wrong_option_or_address_is_refused_before_the_banner() -> Result<(), Error> {
    let (code, said, err) = fake_serve(&["--gpus", "3"])?;
    assert_eq!((code, said.as_str()), (Some(2), ""));
    assert!(err.starts_with("fake-serve: usage: "), "{err}");
    let (code, said, _) = fake_serve(&["--listen", "nowhere"])?;
    assert_eq!((code, said.lines().count()), (Some(2), 1));
    assert!(said.contains("address `nowhere` is not"), "{said}");
    Ok(())
}

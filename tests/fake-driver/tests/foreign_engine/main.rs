//! **The server serves an engine of another design over HTTP**: [`Counting`], with no session, no
//! controller and no device, not even a fake one. It goes by the public API of
//! `coral-server-worker` and the HTTP frontend of `coral-server-startup` alone, as in an outside
//! author's own program (`tests/external/engine` builds one). It stands here because the server's
//! own crates open no socket, their tests included (lint rule engine-no-sockets).
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_frontend_traits::{Listen, StopSignal, Stopped};
use coral_server_startup::{openai_frontend, token_settings, DecodeRule};
use coral_server_worker::ServedEngine;
use counting::{Counting, RULE, VOCAB};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc;
use std::time::Duration;

mod counting;

/// Longer than any answer takes.
const LONG: Duration = Duration::from_secs(20);
const NOWHERE: Listen = Listen {
    host: [127, 0, 0, 1],
    port: 0,
};

/// Sends a request to the server at `at`: `POST` with a body, else `GET`.
fn send(at: &str, path: &str, body: Option<&str>) -> TcpStream {
    let mut to = TcpStream::connect(at).expect("the server listens");
    to.set_read_timeout(Some(LONG)).expect("a time limit");
    let method = if body.is_some() { "POST" } else { "GET" };
    let body = body.unwrap_or_default();
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    to.write_all((head + body).as_bytes()).expect("it reads");
    to
}

/// The whole reply to a request.
fn ask(at: &str, path: &str, body: Option<&str>) -> String {
    let mut reply = String::new();
    send(at, path, body)
        .read_to_string(&mut reply)
        .expect("a whole reply in time");
    reply
}

/// **It answers over HTTP, tells its health, and ends when the server is told to stop.** Several
/// clients at once ask for different numbers of tokens and each gets its own, though each has to
/// wait for its answer and its tokens. The last asks for more tokens than there is time for:
/// SIGTERM ends its stream, and the server ends. The signal goes to this whole process, so no other
/// test here may listen or send one.
#[test]
fn an_engine_of_another_design_is_served_over_http() {
    let engine = ServedEngine::start(8, Counting::new).expect("it is served");
    let config = format!(r#"{{"vocab_size":{VOCAB},"max_position_embeddings":{VOCAB}}}"#);
    let mut read = |name: &str| Ok((name == "config.json").then(|| config.clone().into_bytes()));
    let rule = DecodeRule {
        id: RULE,
        vocab: |words| u32::try_from(*words.first()?).ok(),
        settings: token_settings,
    };
    let web = openai_frontend(&engine, &[rule], None, "test", &mut read)
        .and_then(|web| web.listen(NOWHERE))
        .expect("it listens");
    let at = web.address().to_string();
    let (tell, ended) = mpsc::channel();
    std::thread::spawn(move || tell.send(engine.serve(web, NOWHERE)));

    let health = ask(&at, "/health", None);
    assert!(
        health.starts_with("HTTP/1.1 200") && health.ends_with(r#"{"status":"ok"}"#),
        "{health}"
    );
    std::thread::scope(|s| {
        for n in 1..=6_u32 {
            let at = &at;
            s.spawn(move || {
                let body =
                    format!(r#"{{"prompt":[5,6],"max_tokens":{n},"return_token_ids":true}}"#);
                let reply = ask(at, "/v1/completions", Some(&body));
                let tokens = (1..=n)
                    .rev()
                    .map(|w| w.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
                assert!(
                    reply.contains(&format!(r#""token_ids":[{tokens}]"#)),
                    "{n} tokens: {reply}"
                );
            });
        }
    });

    // 1,000,000 tokens, one a millisecond: it cannot end by itself.
    let endless = send(
        &at,
        "/v1/completions",
        Some(r#"{"prompt":[5,6],"max_tokens":1000000,"stream":true}"#),
    );
    let mut lines = BufReader::new(endless)
        .lines()
        .map(|l| l.expect("a line in time"));
    assert!(
        lines.any(|l| l.starts_with("data: {")),
        "its first token came"
    );
    let sent = std::process::Command::new("kill")
        .args(["-TERM", &std::process::id().to_string()])
        .status();
    assert!(sent.expect("kill runs").success());
    assert!(
        lines.any(|l| l.contains(r#""finish_reason":"abort""#)),
        "its stream ends as the server stops"
    );
    let ended = ended.recv_timeout(LONG).expect("the server ends");
    assert_eq!(ended, Ok(Stopped::Signal(StopSignal::Terminate)));
}

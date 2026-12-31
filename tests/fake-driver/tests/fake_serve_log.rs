//! **What the record log of `fake-serve` says**: which requests were let in, from which input row
//! each began, and nothing of one that was refused; and a log that nobody reads. What the server
//! answers is in `fake_serve.rs`.
#![cfg(coral_fake_driver)]
use coral_fake_driver::small::VOCAB;
use fake_server::{ask, fake_serve, Running};
use std::io::Error;

#[path = "support/fake_server.rs"]
mod fake_server;

/// **A prompt with a token past the vocabulary is refused over HTTP, and reaches no step**: the
/// vocabulary's own size, first, last and in the middle, and the largest number of 32 bits. The
/// last token of the vocabulary is served, before and after. The answer is the frontend's own; that
/// the decode rule refuses such a prompt too, if one came that far, is in `running.rs`.
#[test]
fn a_token_past_the_vocabulary_is_refused_and_the_next_request_is_served() -> Result<(), Error> {
    let running = Running::start(&[])?;
    let post = |prompt: &str| {
        ask(
            &running.at,
            &format!(r#"{{"prompt":[{prompt}],"max_tokens":2,"temperature":0,"ignore_eos":true}}"#),
        )
    };
    let (last, past) = ((VOCAB - 1).to_string(), VOCAB.to_string());
    for prompt in [
        past.clone(),
        format!("{past},1,2"),
        format!("1,{past},2"),
        format!("1,2,{past}"),
        u32::MAX.to_string(),
    ] {
        let got = post(&prompt)?;
        assert!(got.starts_with("HTTP/1.1 400"), "[{prompt}]: {got}");
        assert!(
            got.contains("the body is not a valid completion request"),
            "[{prompt}]: {got}"
        );
        let next = post(&format!("1,{last}"))?;
        assert!(
            next.starts_with("HTTP/1.1 200") && next.contains(r#""completion_tokens":2"#),
            "after [{prompt}]: {next}"
        );
    }
    let (_, code, written) = running.stop()?;
    assert_eq!(code, Some(0));
    // Five requests were let in, each of two rows and two steps: none of the refused ones.
    let of = |kind: &str| {
        written
            .lines()
            .filter(|l| l.starts_with(kind))
            .collect::<Vec<_>>()
    };
    assert!(
        of("REQ ").len() == 5 && of("REQ ").iter().all(|l| l.ends_with(" 2")),
        "{written}"
    );
    assert_eq!(of("REC ").len(), 10, "{written}");
    Ok(())
}

/// **The banner names the record log**, before anything is opened, and without it there is neither
/// such a line nor a log.
#[test]
fn the_record_log_is_named() -> Result<(), Error> {
    for (set, named) in [("1", 1), ("0", 0)] {
        let running = Running::start_with(set, &[])?;
        let got = ask(
            &running.at,
            r#"{"prompt":[1,2,3],"max_tokens":2,"temperature":0,"ignore_eos":true}"#,
        )?;
        assert!(got.starts_with("HTTP/1.1 200"), "{got}");
        let banner = running
            .said
            .iter()
            .take_while(|l| !l.starts_with("stand-in input: "));
        let lines = banner
            .filter(|l| l.starts_with("CORAL_RECORD_LOG=1: "))
            .count();
        assert_eq!(
            running
                .said
                .iter()
                .filter(|l| l.contains("CORAL_RECORD_LOG"))
                .count(),
            named
        );
        let (_, code, written) = running.stop()?;
        let requests = written.lines().filter(|l| l.starts_with("REQ ")).count();
        assert_eq!(
            (lines, requests, code),
            (named, named, Some(0)),
            "CORAL_RECORD_LOG={set}: {written}"
        );
    }
    Ok(())
}

/// **A record log that nobody reads stops nobody**: the requests' records fill any pipe, and each
/// request is answered whole. The server ends as it should, though its last lines have nowhere to
/// go. If the session's thread wrote them, a request here would never get its answer.
#[test]
fn a_record_log_that_nobody_reads_stops_nobody() -> Result<(), Error> {
    let running = Running::start_unread("1", &[])?;
    for i in 0..20 {
        let got = ask(
            &running.at,
            &format!(
                r#"{{"prompt":[{i},2,3],"max_tokens":400,"temperature":0,"ignore_eos":true}}"#
            ),
        )?;
        assert!(
            got.starts_with("HTTP/1.1 200") && got.contains(r#""completion_tokens":400"#),
            "{i}: {got}"
        );
    }
    let (_, code, written) = running.stop()?;
    assert_eq!(code, Some(0));
    // The pipe held the first of them, and the first request's line is one.
    assert!(
        written.lines().any(|l| l.starts_with("REQ ")) && written.contains("\nREC "),
        "{written}"
    );
    assert!(
        written.lines().count() < 8_000,
        "the log fits into the pipe, so this showed nothing"
    );
    Ok(())
}

/// **The same prompt twice**: the second request goes on after the pages that the first one left,
/// and with `--prefix-cache off` it runs its whole input. The record log says at which input row
/// each began, and the client is told the same number and the same words.
#[test]
fn the_prefix_cache_can_be_turned_off() -> Result<(), Error> {
    let prompt = (0..40).map(|n| n.to_string()).collect::<Vec<_>>().join(",");
    let body = |more| {
        format!(
            r#"{{"prompt":[{prompt}],"max_tokens":3,"temperature":0,"ignore_eos":true,"return_token_ids":true{more}}}"#
        )
    };
    let stream = r#","stream":true,"stream_options":{"include_usage":true}"#;
    // The tokens of a reply: every list of ids but the prompt's, one after the other.
    let tokens = |got: &str| -> String {
        let lists = got
            .split(r#""token_ids":["#)
            .skip(1)
            .filter_map(|l| l.split(']').next());
        lists
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut each = Vec::new();
    let none = ["0", "0", "0"];
    let twice = ["0", "32", "32"];
    for (cache, begins) in [("on", twice), ("off", none)] {
        let running = Running::start(&[
            "--prefix-cache",
            cache,
            "--enable-prompt-tokens-details",
            "on",
        ])?;
        let mut said = Vec::new();
        for (more, begin) in ["", "", stream].into_iter().zip(begins) {
            let got = ask(&running.at, &body(more))?;
            assert!(got.starts_with("HTTP/1.1 200"), "{got}");
            let told = got
                .split(r#""prompt_tokens_details":{"cached_tokens":"#)
                .nth(1)
                .ok_or(Error::other("no number"))?;
            assert_eq!(
                told.split([',', '}']).next(),
                Some(begin),
                "--prefix-cache {cache}: {got}"
            );
            said.push(tokens(&got));
        }
        assert!(
            said[0].split(',').count() == 3 && said.iter().all(|w| *w == said[0]),
            "{said:?}"
        );
        let (_, code, written) = running.stop()?;
        assert_eq!(code, Some(0));
        // `REC <record> <plan> <request>:<first input row>:<steps>`, or `w` in place of the row for
        // a step after the input.
        let rows = written
            .lines()
            .filter(|l| l.starts_with("REC "))
            .filter_map(|l| l.split(':').nth(1));
        let first: Vec<&str> = rows.filter(|row| *row != "w").collect();
        assert_eq!(first, begins, "--prefix-cache {cache}: {written}");
        each.push(said.swap_remove(0));
    }
    assert!(
        each.iter().all(|w| *w == each[0]),
        "other tokens with the cache than without: {each:?}"
    );
    let (code, said, _) = fake_serve(&["--prefix-cache", "of"])?;
    assert_eq!(code, Some(2));
    assert!(
        said.lines()
            .last()
            .is_some_and(|l| l.ends_with("refused: --prefix-cache of: on or off")),
        "{said}"
    );
    Ok(())
}

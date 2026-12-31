//! **Each client of our own server reads the tokens that the GPU sampled for its question**:
//! `fake-serve` with a token of its own for each record and row (`coral_fake_driver::tokens`), and
//! many clients at once over real sockets. The record log of the same run says which question had
//! which row of which record, so it says each token that a client must read. A token that is lost,
//! doubled, changed or another client's anywhere on the way out, from the session's stream to the
//! socket, is another list; and so is a question that came to the session as another one, since the
//! log names it by the SHA-256 of what came.
//!
//! What it does not show: a text, since this server has no tokenizer
//! (`transport/many_clients_tests.rs` in the OpenAI frontend compares texts), a chat template, and
//! that a kernel reads the question (no kernel runs).
#![cfg(coral_fake_driver)]
use coral_fake_driver::tokens::token;
use coral_tcb::digest::sha256;
use fake_server::Running;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Error, Read, Write};
use std::net::TcpStream;
use std::sync::Barrier;
use std::time::Duration;

#[path = "support/fake_server.rs"]
mod fake_server;

const CLIENTS: u32 = 64;
/// The tokens that a client has read when it hangs up.
const HAD: usize = 3;

/// What a client asks, and how it reads the reply.
struct Asks {
    prompt: Vec<u32>,
    tokens: usize,
    stream: bool,
    /// It hangs up after [`HAD`] tokens.
    leaves: bool,
    slow: bool,
    /// The tokens that end the answer.
    stops: Vec<u64>,
}

/// Two neighbours have the same prompt but for its last token, so the second may go on after the
/// pages of the first. Every fifth pair asks one token alone.
fn asks(i: u32) -> Asks {
    let (pair, stream) = (i / 2, !i.is_multiple_of(3));
    let long = [3, 40, 90, 17, 0][pair as usize % 5];
    let prompt = (0..long)
        .map(|k| (pair * 23 + k * 7) % 800)
        .chain([i])
        .collect();
    Asks {
        prompt,
        tokens: 8 + i as usize % 9,
        stream,
        leaves: stream && i % 5 == 1,
        slow: i.is_multiple_of(7),
        stops: vec![],
    }
}

/// The questions of a chat.
const TURNS: u32 = 3;

/// Client `i`'s question number `turn`, after `before`: what was asked and answered so far. Two
/// neighbours begin with the same tokens.
fn asks_on(i: u32, turn: u32, before: &[u32]) -> Asks {
    let (pair, stream) = (i / 2, !i.is_multiple_of(3));
    let long = if turn == 0 {
        [3, 40, 90, 17][pair as usize % 4]
    } else {
        1 + (i + turn) % 23
    };
    let more = (0..long)
        .map(|k| (pair * 23 + turn * 31 + k * 7) % 800)
        .chain([i]);
    let prompt = before.iter().copied().chain(more).collect();
    let stops = if i.is_multiple_of(2) {
        (0..64).map(|k| u64::from((i + k * 13) % 831)).collect()
    } else {
        vec![]
    };
    let leaves = turn + 1 == TURNS && stream && i % 5 == 1;
    Asks {
        prompt,
        tokens: 20 + (i + turn * 5) as usize % 21,
        stream,
        leaves,
        slow: i.is_multiple_of(7),
        stops,
    }
}

/// The JSON values in a reply of which `raw` came: its body, or its events without `[DONE]`; and
/// whether all of it is there. An event that is not whole yet is left out. Refused: an event behind
/// `[DONE]`, and one with a choice behind the event that says why the answer ended. No answer goes
/// on behind its end (`coral_spec::serving::response_semantics::prefix`).
fn values(raw: &[u8], stream: bool) -> Result<(Vec<Value>, bool), Error> {
    let text = String::from_utf8_lossy(raw);
    let Some((head, mut rest)) = text.split_once("\r\n\r\n") else {
        return Ok((vec![], false));
    };
    if !head.starts_with("HTTP/1.1 200") {
        return Err(Error::other(text.into_owned()));
    }
    if !stream {
        let whole = serde_json::from_str(rest).ok();
        return Ok((whole.clone().into_iter().collect(), whole.is_some()));
    }
    let mut body = String::new();
    while let Some((length, more)) = rest.split_once("\r\n") {
        let n = usize::from_str_radix(length, 16).map_err(Error::other)?;
        let Some(chunk) = more.get(..n).filter(|_| n > 0) else {
            break;
        };
        body.push_str(chunk);
        rest = more.get(n + 2..).unwrap_or_default();
    }
    let events: Vec<&str> = body
        .split_inclusive("\n\n")
        .filter_map(|e| e.strip_suffix("\n\n"))
        .collect();
    let data = events.iter().map(|e| {
        e.strip_prefix("data: ")
            .ok_or(Error::other(format!("not an event: {e:?}")))
    });
    let data = data.collect::<Result<Vec<_>, _>>()?;
    let end = data.iter().position(|d| *d == "[DONE]");
    if let Some(behind) = end.and_then(|at| data.get(at + 1)) {
        return Err(Error::other(format!("an event behind the end: {behind}")));
    }
    let json = data[..end.unwrap_or(data.len())]
        .iter()
        .map(|d| serde_json::from_str(d).map_err(Error::other));
    let json = json.collect::<Result<Vec<Value>, _>>()?;
    let mut behind = json
        .iter()
        .skip_while(|v| v["choices"][0]["finish_reason"].is_null())
        .skip(1);
    if let Some(more) = behind.find(|v| !v["choices"][0].is_null()) {
        return Err(Error::other(format!(
            "a choice behind the one that ended: {more}"
        )));
    }
    Ok((json, end.is_some()))
}

/// The numbers in the lists `key` of the only choice of each value, one after the other.
fn ids(values: &[Value], key: &str) -> Vec<u64> {
    let lists = values
        .iter()
        .filter_map(|v| v["choices"][0][key].as_array());
    lists.flatten().filter_map(Value::as_u64).collect()
}

/// Asks the server at `at`: the tokens that came.
fn client(at: &str, asks: &Asks) -> Result<Vec<u64>, Error> {
    let mut to = TcpStream::connect(at)?;
    to.set_read_timeout(Some(Duration::from_secs(60)))?;
    let Asks {
        prompt,
        tokens,
        stream,
        stops,
        ..
    } = asks;
    let body = format!(
        r#"{{"prompt":{prompt:?},"max_tokens":{tokens},"temperature":0,"ignore_eos":true,"return_token_ids":true,"stream":{stream},"stop_token_ids":{stops:?}}}"#
    );
    let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nConnection: close";
    write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    let (mut raw, mut buf) = (Vec::new(), [0; 256]);
    loop {
        let n = to.read(&mut buf)?;
        raw.extend(&buf[..n]);
        let (got, whole) = values(&raw, *stream)?;
        let had = ids(&got, "token_ids");
        if n == 0 || asks.leaves && had.len() >= HAD {
            let asked: Vec<u64> = prompt.iter().map(|t| u64::from(*t)).collect();
            assert_eq!(
                ids(&got, "prompt_token_ids"),
                asked,
                "the reply names another prompt"
            );
            let why: Vec<&str> = got
                .iter()
                .filter_map(|v| v["choices"][0]["finish_reason"].as_str())
                .collect();
            let stopped = had.last().is_some_and(|w| stops.contains(w));
            assert!(
                asks.leaves || why == [if stopped { "stop" } else { "length" }],
                "it ended by {why:?} on {had:?}"
            );
            assert!(
                whole || asks.leaves,
                "a reply without its end: {}",
                String::from_utf8_lossy(&raw)
            );
            return Ok(had);
        }
        if asks.slow {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

/// What each of [`CLIENTS`] clients gets, all of which begin together.
fn at_once<T: Send>(one: impl Fn(u32) -> Result<T, Error> + Sync) -> Result<Vec<(u32, T)>, Error> {
    let (one, all) = (&one, &Barrier::new(CLIENTS as usize));
    std::thread::scope(|t| {
        let begun = |i| {
            t.spawn(move || {
                all.wait();
                one(i)
            })
        };
        let clients: Vec<_> = (0..CLIENTS).map(|i| (i, begun(i))).collect();
        let ends = clients.into_iter().map(|(i, c)| match c.join() {
            Ok(got) => got
                .map(|got| (i, got))
                .map_err(|e| Error::other(format!("client {i}: {e}"))),
            Err(_) => Err(Error::other(format!("client {i} panicked"))),
        });
        ends.collect::<Result<_, _>>()
    })
}

/// How a record log names a question.
fn digest_of(prompt: &[u32]) -> String {
    let bytes: Vec<u8> = prompt.iter().flat_map(|t| t.to_le_bytes()).collect();
    sha256(&bytes)[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// What a record log says of a run.
struct Said {
    /// Of each question, by the first 16 hex digits of its SHA-256: the tokens sampled for it, in
    /// order.
    tokens: BTreeMap<String, Vec<u64>>,
    /// The most requests in one record.
    together: usize,
    /// The questions that began after their first row, and how many rows of each were kept ones.
    cached: BTreeMap<String, u64>,
    /// The questions whose last token came when nobody waited for it any more. It is none of their
    /// `tokens`.
    dropped: BTreeSet<String>,
}

/// Reads `log` (its form is at the head of `record_log.rs` in coral-server-worker). A row gives a
/// token when it runs the last row of the question or goes on with a token. The sampler's records
/// are the log's `REC` lines in their order: their numbers have gaps, where a record moved a table
/// and sampled nothing. And its rows are those that give a token, in their order: a part that
/// leaves tokens of its question for later is not sampled.
///
/// The parts of a question follow one another: each begins where the one before it ended, and no
/// token is asked for before all rows of the question ran. Refused else.
///
/// A `DROP` is the row that was on its way when a request ended early. It is refused twice for one
/// request, for a record that did not run the request, and where the request ran on after it.
fn said(log: &str) -> Result<Said, Error> {
    let not = |line: &str| Error::other(format!("not a line of a record log: {line}"));
    let number = |w: &str, line: &str| w.parse::<u64>().map_err(|_| not(line));
    let (mut who, mut sampled, mut together, mut cached) =
        (BTreeMap::new(), BTreeMap::new(), 0, BTreeMap::new());
    // The lines of the records may come before that of a request in them.
    let (mut parts, mut records, mut drops) = (Vec::new(), Vec::new(), BTreeMap::new());
    for line in log.lines() {
        match line.split(' ').collect::<Vec<_>>()[..] {
            ["REQ", request, digest, rows] => {
                let old = who.insert(
                    number(request, line)?,
                    (digest.to_string(), number(rows, line)?),
                );
                assert!(old.is_none(), "{line}: a second one");
            }
            ["REC", record, _, ref rows @ ..] => {
                together = together.max(rows.len());
                let place = records.len() as u64;
                records.push(number(record, line)?);
                for part in rows {
                    let [request, from, steps] = part.split(':').collect::<Vec<_>>()[..] else {
                        return Err(not(line));
                    };
                    let from = if from == "w" {
                        None
                    } else {
                        Some(number(from, line)?)
                    };
                    parts.push((place, number(request, line)?, from, number(steps, line)?));
                }
            }
            ["DROP", record, request] => {
                if drops
                    .insert(number(request, line)?, number(record, line)?)
                    .is_some()
                {
                    return Err(Error::other(format!("a second one of its request: {line}")));
                }
            }
            ["LOST", ..] => return Err(Error::other(format!("nothing is lost here: {line}"))),
            _ => {}
        }
    }
    assert!(
        records.is_sorted_by(|a, b| a < b),
        "the records are not in their order: {records:?}"
    );
    let (mut next, mut over, mut reached) = ((0, 0), BTreeSet::new(), BTreeMap::new());
    for (record, request, from, steps) in parts {
        if over.contains(&request) {
            return Err(Error::other(format!(
                "request {request} runs on behind the row that was dropped"
            )));
        }
        let dropped =
            drops.get(&request) == records.get(usize::try_from(record).map_err(Error::other)?);
        if dropped {
            over.insert(request);
        }
        let (digest, rows) = who.get(&request).ok_or(Error::other(format!(
            "no question has the number {request}"
        )))?;
        let tokens: &mut Option<Vec<u64>> = sampled.entry(digest.clone()).or_default();
        if let Some(kept) = from.filter(|f| tokens.is_none() && *f > 0) {
            cached.insert(digest.clone(), kept);
        }
        let begins = from.unwrap_or(*rows);
        let at = reached
            .insert(request, begins + if from.is_some() { steps } else { 0 })
            .unwrap_or(begins);
        if at != begins || (from.is_none() && tokens.is_none()) || reached[&request] > *rows {
            return Err(Error::other(format!(
                "request {request} of {rows} rows goes on at {from:?}, and {at} had run"
            )));
        }
        let tokens = tokens.get_or_insert_default();
        if from.is_none_or(|f| f + steps == *rows) {
            let row = if next.0 == record { next.1 } else { 0 };
            next = (record, row + 1);
            if !dropped {
                tokens.push(token(record, row));
            }
        }
    }
    if !drops.keys().eq(&over) {
        return Err(Error::other(format!(
            "dropped {drops:?}, and of these the log has the rows of {over:?}"
        )));
    }
    let dropped = over.iter().map(|request| who[request].0.clone()).collect();
    let tokens = sampled
        .into_iter()
        .map(|(digest, tokens)| (digest, tokens.unwrap_or_default()))
        .collect();
    Ok(Said {
        tokens,
        together,
        cached,
        dropped,
    })
}

/// No record is refused: one that goes again would hide it behind right tokens. One kind is put off
/// as it should be: a client left while the next record was ready with a row for it, so its request
/// slot takes no step and the record is picked anew. `left`: how many clients left, and so how many
/// such records there may be at the most.
fn none_refused(last: &[String], left: usize) -> Result<(), Error> {
    let words = || {
        last.iter()
            .filter(|l| l.starts_with("coral-server: counts "))
            .flat_map(|l| l.split(' '))
    };
    let refused: Vec<&str> = words()
        .filter(|w| w.starts_with("records_refused"))
        .collect();
    let anew: usize = words()
        .filter_map(|w| w.strip_prefix("records_put_off[RowNotReady]="))
        .map(|n| {
            n.parse::<usize>()
                .map_err(|e| Error::other(format!("records picked anew: {n}: {e}")))
        })
        .sum::<Result<_, _>>()?;
    println!("{anew} records were picked anew, and {left} clients left");
    if refused == ["records_refused=0"] && anew <= left {
        Ok(())
    } else {
        Err(Error::other(format!(
            "{refused:?}, {anew} records were picked anew, and {left} clients left"
        )))
    }
}

/// A stream is read up to its one end. An event behind it, another end too, is refused, and so is a
/// token behind the event that says why the answer ended; the count of tokens may come there.
#[test]
fn nothing_comes_behind_the_end_of_an_answer() -> Result<(), Error> {
    let read = |events: &[&str]| {
        let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
        values(
            format!(
                "HTTP/1.1 200 OK\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
                body.len()
            )
            .as_bytes(),
            true,
        )
    };
    let (one, two) = (
        r#"{"choices":[{"token_ids":[1]}]}"#,
        r#"{"choices":[{"token_ids":[2],"finish_reason":"length"}]}"#,
    );
    let (usage, end) = (
        r#"{"choices":[],"usage":{"completion_tokens":2}}"#,
        "[DONE]",
    );
    let right: [(&[&str], bool); 3] = [
        (&[one, two, usage, end], true),
        (&[one, two, end], true),
        (&[one, two], false),
    ];
    for (events, whole) in right {
        let (got, ended) = read(events)?;
        assert_eq!(
            (ids(&got, "token_ids"), ended),
            (vec![1, 2], whole),
            "{events:?}"
        );
    }
    let planted: [(&[&str], &str); 5] = [
        (&[one, end, two, end], "an event behind the end"),
        (&[one, two, end, end], "an event behind the end"),
        (&[one, two, end, usage], "an event behind the end"),
        (&[two, one, end], "a choice behind the one that ended"),
        (&[one, two, two, end], "a choice behind the one that ended"),
    ];
    for (events, why) in planted {
        let said = read(events)
            .err()
            .ok_or(Error::other(format!("taken: {events:?}")))?
            .to_string();
        assert!(said.starts_with(why), "{events:?}: {said}");
    }
    Ok(())
}

/// A record is picked anew once for each client that left, and not once more. A refusal passes for
/// no reason, alone or beside it, and neither does a line that says nothing of refusals.
#[test]
fn one_record_more_than_clients_left_is_too_many() {
    let says = |counts: &str, left| {
        none_refused(
            &[format!(
                "coral-server: counts records_sent=9 {counts} end=\"a test\""
            )],
            left,
        )
        .is_ok()
    };
    let anew = |n: usize| {
        format!("records_refused=0 records_put_off[ClientsFull]=4 records_put_off[RowNotReady]={n}")
    };
    assert!(
        says("records_refused=0 records_put_off=0", 0)
            && says("records_refused=0 records_put_off=0", 2)
    );
    assert!(says(&anew(1), 1) && says(&anew(2), 2));
    assert!(!says(&anew(1), 0) && !says(&anew(2), 1) && !says(&anew(3), 2));
    for refused in ["records_refused[RowNotReady]=1", "records_refused[Full]=1"] {
        assert!(
            !says(&format!("{refused} records_put_off=0"), 2),
            "{refused}"
        );
        assert!(
            !says(&format!("{refused} records_put_off[RowNotReady]=1"), 2),
            "{refused}"
        );
    }
    assert!(!says("records_put_off=0", 2), "nothing said of refusals");
}

/// Of a dropped row the token is nobody's, and a log that drops a row of a request that runs on,
/// two of one, or one that never ran is refused.
#[test]
fn a_dropped_row_ends_its_request() -> Result<(), Error> {
    let log =
        |ends: &str| format!("REQ 5 aa 2\nREC 1 0 5:0:2\nREC 2 0 5:w:1\nREC 3 0 5:w:1\n{ends}");
    let (whole, cut) = (said(&log(""))?, said(&log("DROP 3 5\n"))?);
    assert_eq!((whole.tokens["aa"].len(), whole.dropped.len()), (3, 0));
    assert_eq!(
        (&cut.tokens["aa"][..], cut.dropped.contains("aa")),
        (&whole.tokens["aa"][..2], true)
    );
    for ends in [
        "DROP 2 5\n",
        "DROP 3 5\nDROP 2 5\n",
        "DROP 4 5\n",
        "DROP 3 6\n",
        "LOST 1\n",
    ] {
        assert!(said(&log(ends)).is_err(), "{ends}");
    }
    Ok(())
}

/// A question whose rows did not all run, in their order and once, is refused.
#[test]
fn the_parts_of_a_question_follow_one_another() -> Result<(), Error> {
    let log = |parts: &[&str]| {
        let records = parts
            .iter()
            .enumerate()
            .map(|(i, p)| format!("REC {} 0 5:{p}\n", i + 1));
        format!("REQ 5 aa 9\n{}", records.collect::<String>())
    };
    assert_eq!(said(&log(&["0:4", "4:5", "w:1"]))?.tokens["aa"].len(), 2);
    assert_eq!(said(&log(&["4:5", "w:1"]))?.cached["aa"], 4);
    let wrong: [&[&str]; 6] = [
        &["0:4", "5:4"],
        &["0:4", "4:4", "4:5"],
        &["0:4", "w:1"],
        &["w:1"],
        &["0:4", "4:6"],
        &["0:9", "w:1", "0:9"],
    ];
    for parts in wrong {
        assert!(said(&log(parts)).is_err(), "{parts:?}");
    }
    Ok(())
}

/// **What each client reads is what was sampled for its question, whole, once and in order**: 64 at
/// once where 9 are served, two thirds of them streams, prompts of 1 to 91 tokens, half of them
/// with a start that another one has too. Some read slowly. Some hang up in the middle, and what
/// they had by then is theirs.
#[test]
fn each_client_reads_the_tokens_sampled_for_its_question() -> Result<(), Error> {
    let running = Running::start(&["--words", "own"])?;
    let at = running.at.as_str();
    let got = at_once(|i| client(at, &asks(i)))?;
    let (last, code, log) = running.ended()?;
    assert_eq!(code, Some(0));
    none_refused(&last, (0..CLIENTS).filter(|i| asks(*i).leaves).count())?;
    let said = said(&log)?;
    assert_eq!(
        said.tokens.len(),
        CLIENTS as usize,
        "as many questions as clients, each its own"
    );
    println!(
        "{} went on from kept pages, behind {} rows",
        said.cached.len(),
        said.cached.values().sum::<u64>()
    );
    let seen = (said.together > 1, !said.cached.is_empty());
    assert_eq!(
        seen,
        (true, true),
        "{} in a record, {:?} cached",
        said.together,
        said.cached
    );

    let mut firsts = BTreeSet::new();
    for (i, got) in got {
        let Asks {
            prompt,
            tokens,
            leaves,
            ..
        } = asks(i);
        let digest = digest_of(&prompt);
        let own = said.tokens.get(&digest).ok_or(Error::other(format!(
            "client {i}: its question did not come"
        )))?;
        if leaves {
            assert!(
                got.len() >= HAD && own.starts_with(&got),
                "client {i}, who left: {got:?}, not of {own:?}"
            );
        } else {
            assert!(
                !said.dropped.contains(&digest),
                "client {i} stayed, and a token of its answer was dropped"
            );
            assert_eq!(&got, own, "client {i}");
            assert_eq!(got.len(), tokens, "client {i}");
        }
        // So another client's tokens are not taken for its own.
        assert!(
            firsts.insert(got[..HAD].to_vec()),
            "client {i} has the first tokens of another one"
        );
    }
    Ok(())
}

/// **Each answer of each chat is what was sampled for its question, whole, once and in order**, up
/// to its first stop token where one came, and as long as asked where none did. Later questions go
/// on from kept pages. No answer of a client that stayed and named no stop token loses a row.
#[test]
fn each_chat_reads_the_tokens_sampled_for_its_questions() -> Result<(), Error> {
    let running = Running::start(&["--words", "own"])?;
    let at = running.at.as_str();
    let got = at_once(|i| -> Result<Vec<(Asks, Vec<u64>)>, Error> {
        let (mut before, mut turns) = (vec![], vec![]);
        for turn in 0..TURNS {
            let asks = asks_on(i, turn, &before);
            let got =
                client(at, &asks).map_err(|e| Error::other(format!("question {turn}: {e}")))?;
            before.clone_from(&asks.prompt);
            before.extend(got.iter().filter_map(|w| u32::try_from(*w).ok()));
            turns.push((asks, got));
        }
        Ok(turns)
    })?;
    let (last, code, log) = running.ended()?;
    assert_eq!(code, Some(0));
    none_refused(
        &last,
        got.iter()
            .flat_map(|(_, turns)| turns)
            .filter(|(asks, _)| asks.leaves)
            .count(),
    )?;
    let said = said(&log)?;
    let (mut tokens_read, mut stopped, mut last_token, mut left, mut cut, mut whole) =
        (0, 0, 0, 0, 0, 0);
    // The rows that a question can have left behind: its own, and those of its tokens.
    let ran = |(asks, _): &(Asks, Vec<u64>)| {
        let digest = digest_of(&asks.prompt);
        let own = said
            .tokens
            .get(&digest)
            .into_iter()
            .flatten()
            .filter_map(|w| u32::try_from(*w).ok());
        let rows: Vec<u32> = asks.prompt.iter().copied().chain(own).collect();
        (digest, rows)
    };
    let all: Vec<(String, Vec<u32>)> = got
        .iter()
        .flat_map(|(_, turns)| turns.iter().map(ran))
        .collect();
    for (i, turns) in &got {
        for (
            turn,
            (
                Asks {
                    prompt,
                    tokens,
                    leaves,
                    stops,
                    ..
                },
                got,
            ),
        ) in turns.iter().enumerate()
        {
            let digest = digest_of(prompt);
            let none = || Error::other(format!("client {i}, question {turn}: it did not come"));
            let own = said.tokens.get(&digest).ok_or_else(none)?;
            tokens_read += got.len();
            if let Some(kept) = said.cached.get(&digest) {
                let start = &prompt[..usize::try_from(*kept).map_err(Error::other)?];
                let of = all
                    .iter()
                    .any(|(other, rows)| *other != digest && rows.starts_with(start));
                assert!(
                    of,
                    "client {i}, question {turn}: its first {kept} rows were kept, and no other question has them"
                );
            }
            if *leaves {
                left += 1;
                cut += usize::from(own.len() < *tokens);
                assert!(
                    own.starts_with(got),
                    "client {i}, who left: {got:?}, not of {own:?}"
                );
                continue;
            }
            assert_eq!(got, own, "client {i}, question {turn}");
            let first = got.iter().position(|w| stops.contains(w));
            let end = first.map_or(*tokens, |at| at + 1);
            assert_eq!(got.len(), end, "client {i}, question {turn}: {got:?}");
            assert!(
                first.is_some() || !said.dropped.contains(&digest),
                "client {i}, question {turn}: a healthy one lost a row"
            );
            match first {
                Some(at) if at + 1 < *tokens => stopped += 1,
                Some(_) => last_token += 1,
                None => whole += 1,
            }
        }
    }
    let (questions, dropped, together, cached) = (
        said.tokens.len(),
        said.dropped.len(),
        said.together,
        said.cached.len(),
    );
    println!(
        "{questions} questions, {tokens_read} tokens compared: {whole} whole, {stopped} ended early by a stop token, {last_token} on their last token, \
         {left} left, {cut} of them before their last token was sampled; {dropped} rows dropped, {cached} went on from kept pages, behind {} rows, {together} in a record at most",
        said.cached.values().sum::<u64>()
    );
    assert_eq!(
        questions,
        (CLIENTS * TURNS) as usize,
        "as many questions as were asked, each its own"
    );
    assert!(stopped > 30, "{stopped} ended early by a stop token");
    assert!(cut > 0, "nobody left before the last token was sampled");
    assert!(together > 4, "{together} in a record at most");
    assert!(
        cached > CLIENTS as usize,
        "{cached} went on from kept pages"
    );
    // The next record goes before the tokens of the one that ran are judged, so a row runs behind a
    // stop token, for nobody. None at all would mean that no record is made ahead.
    assert!(dropped > 0, "no row ran behind a stop token");
    Ok(())
}

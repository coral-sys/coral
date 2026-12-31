//! **`coral serve h100` on the fake NVIDIA driver, asked by many clients** (compiled only with
//! `--cfg coral_fake_driver`): whole starts through the H100's own target and the source of its
//! root, what a step holds and what it costs the host, and the close. No kernel runs, the model is
//! one layer of small widths, its weights are zeros and its target's list is the plans' own
//! contracts.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_h100 [part of a name]`. Two programs stand beside
//! this one, so that the starts share out their seconds: `starts_h100.rs` has the start itself with
//! its planted faults, `alike_h100.rs` the chats that go on from kept pages.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

// What the H100's root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use h100_server::H100Target;
#[cfg(coral_fake_driver)]
pub use real_h100::{a_step_is_late, constants, pins, unlisted_driver, untested_driver};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as H100Kernels;

/// The root that this program's server runs, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_h100_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;
#[cfg(coral_fake_driver)]
use coral_fake_driver::h100::llama as small;

#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/busy_load.rs"]
mod busy_load;
#[cfg(coral_fake_driver)]
#[path = "support/h100_server.rs"]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "support/heap_at_steps.rs"]
mod heap_at_steps;
#[cfg(coral_fake_driver)]
#[path = "support/after_the_wait.rs"]
#[allow(dead_code, reason = "this program counts in its own way")]
mod after_the_wait;
#[cfg(coral_fake_driver)]
#[path = "support/host_table.rs"]
mod host_table;

#[cfg(coral_fake_driver)]
#[global_allocator]
static HEAP: heap_at_steps::Counting = heap_at_steps::Counting;

#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    let words: Vec<String> = std::env::args().skip(1).collect();
    if words.first().is_some_and(|w| w == "--host-table") {
        let went = host_table::table(&words[1..], (tests::PAGE, tests::POOL), tests::started_with);
        println!(
            "{}",
            went.as_ref()
                .map_or_else(ToString::to_string, |()| "that is all".into())
        );
        return std::process::ExitCode::from(u8::from(went.is_err()));
    }
    own_server::main(&tests::ALL, watched)
}

/// The server, with what the thread of the steps asks of the heap and of the driver counted and
/// told at its end.
#[cfg(coral_fake_driver)]
fn watched(words: &[String]) -> Result<i32, String> {
    heap_at_steps::watch();
    host_table::watch();
    let code = h100_server::serve(words);
    eprintln!("{}", heap_at_steps::told());
    host_table::told()
        .into_iter()
        .for_each(|line| eprintln!("{line}"));
    eprintln!("{}", after_the_wait::told());
    code
}

#[cfg(not(coral_fake_driver))]
fn main() {}

/// The tests, and how each starts a server.
#[cfg(coral_fake_driver)]
mod tests {
    use crate::busy_load::{busy, kinds, Kind};
    use crate::fake_server::{ask, asked_of, Running};
    use crate::heap_at_steps::HEAD;
    use crate::own_server::{command, start, Test};
    use std::collections::BTreeMap;
    use std::io::Error;
    use std::net::TcpStream;
    use std::time::Duration;

    /// The words of a page of the served target, and those that its pool has room for.
    pub const PAGE: u32 = 16;
    pub const POOL: u64 = match coral_llama31_h100::H100.config.world.max_pages {
        Some(n) => n * 16,
        None => 0,
    };
    const _: () = assert!(coral_llama31_h100::H100.config.world.page_rows == 16);

    /// Every test, by its name.
    pub const ALL: [(&str, Test); 10] = [
        (
            "a_request_that_began_is_in_every_step_until_its_end",
            a_request_that_began_is_in_every_step_until_its_end,
        ),
        (
            "half_the_pages_that_the_chats_want_serve_them_all",
            half_the_pages_that_the_chats_want_serve_them_all,
        ),
        (
            "chats_of_many_clients_with_a_stop_token_are_answered",
            chats_of_many_clients_with_a_stop_token_are_answered,
        ),
        ("nothing_more_is_done_after_the_wait", || {
            crate::after_the_wait::no_more_than(&[], &MOST_AFTER_WAIT)
        }),
        ("a_server_waits_for_a_gpu_that_takes_time", || {
            crate::host_table::waits(started_with)
        }),
        (
            "a_busy_load_has_every_kind_of_step",
            a_busy_load_has_every_kind_of_step,
        ),
        (
            "the_kinds_of_steps_are_read_from_a_log",
            the_kinds_of_steps_are_read_from_a_log,
        ),
        (
            "a_heap_request_more_for_each_row_is_counted",
            a_heap_request_more_for_each_row_is_counted,
        ),
        (
            "prompts_of_many_steps_are_answered_alone_and_at_once",
            prompts_of_many_steps_are_answered_alone_and_at_once,
        ),
        (
            "a_step_within_a_page_asks_the_heap_no_oftener_than_before",
            a_step_within_a_page_asks_the_heap_no_oftener_than_before,
        ),
    ];

    /// The server, once it listens, with these variables in its environment.
    pub fn started_with(of: &[(&str, &str)]) -> Result<Running, Error> {
        let mut c = command(&[])?;
        c.envs(of.iter().copied());
        let running = Running::of(c, "1")?;
        running
            .reads
            .send(())
            .map_err(|_| Error::other("the log's reader is gone"))?;
        Ok(running)
    }

    /// Clients, heap requests, driver calls (`after_the_wait::no_more_than`).
    const MOST_AFTER_WAIT: [(usize, u64, u64); 2] = [(1, 21, 3), (8, 21, 3)];

    /// The clients of the test of heap requests, and the most that a step in the middle of a page
    /// asks the heap for with so many, the fake GPU's own requests and the record log's among them.
    const HEAP_REQUESTS: [(usize, u32); 2] = [(12, 423), (28, 522)];

    /// A request with a prompt of `tokens` tokens, and `more` tokens asked for.
    fn asks(tokens: usize, more: usize) -> String {
        let prompt: Vec<String> = (0..tokens).map(|i| (1 + i % 800).to_string()).collect();
        let head = format!(
            r#"{{"prompt":[{}],"max_tokens":{more},"temperature":0,"#,
            prompt.join(",")
        );
        head + r#""ignore_eos":true,"return_token_ids":true}"#
    }

    /// **Prompts of one step and of several**: 1, 700 and 3,000 tokens, each alone and then nine at
    /// once, each answered with every token that it asked for. The server then closes with nothing
    /// left on its GPU.
    fn prompts_of_many_steps_are_answered_alone_and_at_once() -> Result<(), Error> {
        let running = start(&[])?;
        let at = &running.at;
        let answered = |tokens: usize, more: usize| -> Result<(), Error> {
            let got = ask(at, &asks(tokens, more))?;
            let (prompt, made) = (
                format!(r#""prompt_tokens":{tokens}"#),
                format!(r#""completion_tokens":{more}"#),
            );
            let usage = got.rfind(r#""usage""#).map_or("", |at| &got[at..]);
            println!(
                "{tokens} tokens: {}; {usage}",
                got.lines().next().unwrap_or_default()
            );
            let right =
                got.starts_with("HTTP/1.1 200") && got.contains(&prompt) && got.contains(&made);
            if right {
                Ok(())
            } else {
                Err(Error::other(format!("{tokens} tokens: {got}")))
            }
        };
        for tokens in [1, 700, 3000] {
            answered(tokens, 5)?;
        }
        let all: Vec<_> = std::thread::scope(|s| {
            let sent: Vec<_> = (0..9)
                .map(|i| s.spawn(move || answered([1, 700, 3000][i % 3], 5 + i)))
                .collect();
            sent.into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                .collect()
        });
        for one in all {
            one?;
        }
        let (last, code, written) = running.stop()?;
        let records = written.lines().filter(|l| l.starts_with("REC ")).count();
        println!("{records} records; {code:?}: {last}");
        assert_eq!(code, Some(0), "{last}");
        Ok(())
    }

    /// Of each record of `log`, `REC <record> <plan> <request>:<w, or the first row of a
    /// prompt>:<steps> ..`: how many tokens each of its requests had before it. `None`: one takes
    /// in its prompt.
    fn tokens_before(log: &str) -> Result<Vec<Option<Vec<usize>>>, Error> {
        let mut had = BTreeMap::new();
        let mut each = |rec: &str| {
            let not = || Error::other(format!("not a line of a record log: {rec}"));
            let mut all = Some(vec![]);
            for part in rec.split(' ').skip(3) {
                let [who, from, steps] = part.split(':').collect::<Vec<_>>()[..] else {
                    return Err(not());
                };
                let tokens = had.entry(who.to_owned()).or_insert(0);
                match from.parse() {
                    Ok(first) => (*tokens, all) = (first, None),
                    Err(_) => all.iter_mut().for_each(|all| all.push(*tokens)),
                }
                *tokens += steps.parse::<usize>().map_err(|_| not())?;
            }
            Ok(all)
        };
        log.lines()
            .filter(|l| l.starts_with("REC "))
            .map(&mut each)
            .collect()
    }

    /// The tokens of a prompt, and of its answer, in the test of heap requests: nine pages. The
    /// first eight of an answer are taken at once, so the last one stands alone.
    const TOKENS: (usize, usize) = (40, 9 * PAGE as usize - 40);

    /// **How often the thread of the steps asked the heap in each step within a page** with
    /// `clients` clients, by the server's `log`, the least first. `at`: how often it had asked at
    /// each launch. A step counts if each client takes one token in it and in the one before,
    /// behind the second token of a page and with a further page that is its own already.
    fn asked_within_a_page(log: &str, at: &[u32], clients: usize) -> Result<Vec<u32>, Error> {
        let steps = tokens_before(log)?;
        assert_eq!(
            at.len(),
            steps.len(),
            "launches of the sampler, and records"
        );
        let page = PAGE as usize;
        let counts = |tokens: usize| (3 * page..8 * page).contains(&tokens) && tokens % page >= 2;
        let of = |k: usize| steps[k].as_deref().filter(|had| had.len() == clients);
        let within = |k: &usize| {
            of(*k - 1).is_some() && of(*k).is_some_and(|had| had.iter().all(|w| counts(*w)))
        };
        let mut asked: Vec<u32> = (1..steps.len())
            .filter(within)
            .map(|k| at[k] - at[k - 1])
            .collect();
        asked.sort_unstable();
        Ok(asked)
    }

    /// **One heap request more for each row of a step is seen, and what a step asks for at a page's
    /// start is not**: a made-up log of two clients, one a step after the other, with counts as the
    /// server's: 100 a step, 30 more where a client takes one of the first two tokens of a page,
    /// and two less for each client in its last page.
    fn a_heap_request_more_for_each_row_is_counted() -> Result<(), Error> {
        let (prompt, whole) = (TOKENS.0, TOKENS.0 + TOKENS.1);
        let page = PAGE as usize;
        let counted = |more: u32| {
            let mut log = format!("REC 1 0 1:0:{prompt}\nREC 2 0 1:w:1 2:0:{prompt}\n");
            let mut at = vec![0, 500];
            for first in prompt + 1..whole {
                log += &format!("REC {} 0 1:w:1 2:w:1\n", at.len() + 1);
                let row = |tokens: usize| match (tokens % page, tokens / page) {
                    (0 | 1, _) => 30 + more,
                    (_, 8) => more,
                    _ => 2 + more,
                };
                at.push(at[at.len() - 1] + 96 + row(first) + row(first - 1));
            }
            asked_within_a_page(&log, &at, 2)
        };
        // Pages 3 to 7, the tokens 3 to 15 of each: the second client is one token behind.
        assert_eq!(counted(0)?, vec![100; 5 * 13]);
        assert_eq!(counted(1)?, vec![102; 5 * 13]);
        assert!(asked_within_a_page("REC 1 0 1:0:40\nREC 2 0 1:w:1\n", &[0, 9], 2)?.is_empty());
        assert!(asked_within_a_page("REC 1 0 1:w\n", &[0], 1).is_err());
        Ok(())
    }

    /// **A step in the middle of a page asks the heap no oftener than it did when [`HEAP_REQUESTS`]
    /// was written.** A change that makes a list anew for each request of a step is red here. One
    /// that takes a list away is not: the test says the new number, for whoever writes it down
    /// next.
    ///
    /// How it counts: a server answers 12 clients and then 28, and notes at each launch how often
    /// the thread of the steps has asked. A step counts if each client takes one token in it and in
    /// the one before, and each stands behind the second token of a page and has a further page
    /// that is its own already. The first two tokens of a page ask for more, and a client whose
    /// last page has come asks twice less a step; how many clients stand there goes with how far
    /// apart they began, and so with the host. The number is the least of the steps that count, for
    /// a list that grows or a longer text asks besides, now and then. The fake GPU takes 10 ms a
    /// step, so clients that begin within an eighth of a second are less than a page apart.
    ///
    /// What it does not see: steps in which a request begins, ends or takes a page, steps that take
    /// in a prompt, and other threads.
    fn a_step_within_a_page_asks_the_heap_no_oftener_than_before() -> Result<(), Error> {
        let running = started_with(&[("CORAL_HOST_STEP_US", "10000")])?;
        let body = asks(TOKENS.0, TOKENS.1)
            .replace(r#""temperature":0,"#, r#""temperature":0,"stream":true,"#);
        for (clients, _) in HEAP_REQUESTS {
            let all: Vec<Result<String, Error>> = std::thread::scope(|s| {
                let sent: Vec<_> = (0..clients)
                    .map(|_| s.spawn(|| ask(&running.at, &body)))
                    .collect();
                sent.into_iter()
                    .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                    .collect()
            });
            for got in all {
                let got = got?;
                assert!(
                    got.starts_with("HTTP/1.1 200") && got.contains("[DONE]"),
                    "{got}"
                );
            }
        }
        let (last, code, written) = running.stop()?;
        assert_eq!(code, Some(0), "{last}");
        let told = written
            .lines()
            .find_map(|l| l.strip_prefix(HEAD))
            .ok_or(Error::other("no counts"))?;
        let at: Vec<u32> = told
            .split(' ')
            .map(|n| n.parse().map_err(Error::other))
            .collect::<Result<_, _>>()?;
        for (clients, most) in HEAP_REQUESTS {
            let asked = asked_within_a_page(&written, &at, clients)?;
            assert!(
                asked.len() >= 10,
                "{clients} clients began further apart than a page: {} steps",
                asked.len()
            );
            let least = asked[0];
            let so_many = asked.iter().filter(|n| **n == least).count();
            println!(
                "{clients} clients: {least} heap requests in {so_many} of {} steps within a page",
                asked.len()
            );
            assert!(
                least <= most,
                "{least} heap requests in a step with {clients} clients, at most {most} before"
            );
            if least + 6 < most {
                println!("fewer than before, {least} with {clients} clients: write that and 6 more into HEAP_REQUESTS");
            }
            // So few would be a count that is cut off, or a change that lowers the numbers itself.
            assert!(
                2 * least > most,
                "{least} heap requests in a step with {clients} clients, {most} before"
            );
        }
        Ok(())
    }

    /// The tokens that client `i` of [`chats`] asks for in question `turn`.
    fn asked(i: usize, turn: usize, longer: usize) -> usize {
        12 + (i + turn * 5) % 21 + longer
    }

    /// The clients of [`chats`], and the tokens that each says of its own after an answer.
    const CHATS: usize = 32;
    const SAYS: usize = 5;

    /// The pages that all of [`chats`] need at once, if each is at its last question.
    fn pages_of_chats(first: [usize; 4], longer: usize) -> usize {
        let tokens = |i: usize| {
            first[i % 4] + i + 2 * SAYS + (0..3).map(|turn| asked(i, turn, longer)).sum::<usize>()
        };
        (0..CHATS).map(|i| tokens(i).div_ceil(PAGE as usize)).sum()
    }

    /// 32 chats at once with the server at `at`, each of three questions, of which the next holds
    /// the one before and its answer, and the third names a token of the answer before as a stop
    /// token. `first`: the tokens of a first question, by turns; `longer`: so many tokens more than
    /// 12 to 32 are asked for. Gives the tokens of all answers, and how many ended early. Who waits
    /// a minute for an answer is an error.
    fn chats(at: &str, first: [usize; 4], longer: usize) -> Result<(usize, usize), Error> {
        let ask = |body: &str| {
            let to = TcpStream::connect(at)?;
            to.set_read_timeout(Some(Duration::from_secs(60)))?;
            asked_of(to, body)
        };
        let one = |i: usize| -> Result<(usize, usize), Error> {
            let mut prompt: Vec<u64> = (i as u64..)
                .map(|k| 1 + k % 800)
                .take(first[i % 4] + i)
                .collect();
            let (mut tokens, mut stopped, mut stop) = (0, 0, None);
            for turn in 0..3 {
                let more = asked(i, turn, longer);
                let stops: Vec<u64> = stop.filter(|_| turn == 2).into_iter().collect();
                let got = ask(&format!(
                    r#"{{"prompt":{prompt:?},"max_tokens":{more},"temperature":0,"ignore_eos":true,"return_token_ids":true,"stop_token_ids":{stops:?}}}"#
                ))
                .map_err(|why| Error::other(format!("client {i}, question {turn}: {why}")))?;
                let not = || Error::other(format!("client {i}, question {turn}: {got}"));
                let (head, body) = got.split_once("\r\n\r\n").ok_or_else(not)?;
                let body: serde_json::Value = serde_json::from_str(body).map_err(Error::other)?;
                let ids = body["choices"][0]["token_ids"].as_array().ok_or_else(not)?;
                let ids: Vec<u64> = ids.iter().filter_map(serde_json::Value::as_u64).collect();
                let end = ids.iter().position(|w| stops.contains(w)).map(|at| at + 1);
                let why = if end.is_some() { "stop" } else { "length" };
                let right = head.starts_with("HTTP/1.1 200")
                    && ids.len() == end.unwrap_or(more)
                    && body["choices"][0]["finish_reason"] == why
                    && body["usage"]["prompt_tokens"] == prompt.len();
                if !right {
                    return Err(not());
                }
                stopped += usize::from(end.is_some_and(|n| n < more));
                tokens += ids.len();
                stop = ids.last().copied();
                prompt.extend(ids);
                prompt.extend((0..SAYS as u64).map(|k| 1 + (k * 7 + i as u64) % 800));
            }
            Ok((tokens, stopped))
        };
        let one = &one;
        let all: Vec<_> = std::thread::scope(|s| {
            let sent: Vec<_> = (0..CHATS).map(|i| s.spawn(move || one(i))).collect();
            sent.into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                .collect()
        });
        let (mut tokens, mut stopped) = (0, 0);
        for got in all {
            let (w, s) = got?;
            (tokens, stopped) = (tokens + w, stopped + s);
        }
        Ok((tokens, stopped))
    }

    /// **[`chats`] are answered**. No kernel runs, so a token's value is the fake memory's: asked
    /// are the counts, the ends and that every question is answered.
    fn chats_of_many_clients_with_a_stop_token_are_answered() -> Result<(), Error> {
        let running = start(&[])?;
        let (tokens, stopped) = chats(&running.at, [3, 90, 700, 40], 0)?;
        let (last, code, written) = running.stop()?;
        let of = |kind: &str| written.lines().filter(|l| l.starts_with(kind)).count();
        println!("chats: 96 questions, {tokens} tokens, {stopped} ended early by a stop token; {} records, {} rows dropped; {code:?}: {last}", of("REC "), of("DROP "));
        assert_eq!(code, Some(0), "{last}");
        assert_eq!(of("LOST"), 0);
        assert_eq!(of("REQ "), 96);
        assert!(stopped > 0, "no answer ended early");
        Ok(())
    }

    /// Of the record log `log`: its records, and each place where a request that was in an earlier
    /// record and is in a later one was in none between: its rows before and after, and how many
    /// records it was paused.
    fn left_out_of_records(log: &str) -> (usize, Vec<(String, usize)>) {
        let (mut records, mut last, mut out) = (0, BTreeMap::new(), vec![]);
        for rec in log.lines().filter(|l| l.starts_with("REC ")) {
            for row in rec.split(' ').skip(3) {
                let who = row.split(':').next();
                if let Some((at, before)) = last
                    .insert(who, (records, row))
                    .filter(|(at, _)| at + 1 < records)
                {
                    out.push((
                        format!("{before} in record {at}, {row} in {records}"),
                        records - at - 1,
                    ));
                }
            }
            records += 1;
        }
        (records, out)
    }

    /// The server without a prefix cache, with `args`. The fake GPU takes 5 ms a step.
    fn without_cache(args: &[&str]) -> Result<Running, Error> {
        let mut c = command(args)?;
        c.env("CORAL_HOST_STEP_US", "5000")
            .args(["--prefix-cache", "off"]);
        let running = Running::of(c, "1")?;
        running
            .reads
            .send(())
            .map_err(|_| Error::other("the log's reader is gone"))?;
        Ok(running)
    }

    /// **A request that began is in every step until its end**: [`chats`], of which every fourth
    /// begins with a text of 3,000 tokens, more than five steps have room for. The fake GPU takes 5
    /// ms a step, so requests come while others run. How many records there are is only said: it
    /// goes with when the clients come, and so with the host. Allowed is only a gap in a run whose
    /// server counted a client that did not read. Control: the same log with one request taken out
    /// of a record between two of its own.
    ///
    /// What it does not see: a pool that is short of pages, where a request may have to wait
    /// ([`half_the_pages_that_the_chats_want_serve_them_all`]).
    fn a_request_that_began_is_in_every_step_until_its_end() -> Result<(), Error> {
        let running = without_cache(&[])?;
        let (tokens, _) = chats(&running.at, [3, 3_000, 700, 40], 0)?;
        let (closing, code, written) = running.ended()?;
        assert_eq!(code, Some(0), "{closing:?}");
        let (records, out) = left_out_of_records(&written);
        let counts = closing
            .iter()
            .find_map(|l| l.strip_prefix("coral-server: counts "))
            .unwrap_or_default();
        println!("{tokens} tokens in {records} records, {out:?} sat out; {counts}");
        assert!(records >= 100, "{records} records: these are not the chats");
        // A client whose list is full is left out by design, and counted: its thread did not run
        // while the server made more tokens than it has room for. So is one that had its list as
        // the session tried for it, and little room at the look before (`client_lists_busy`). Each
        // such try lets one record go without them, and there are few: these clients read.
        let number = |name: &str| {
            counts
                .split(' ')
                .find_map(|n| n.strip_prefix(name)?.parse::<usize>().ok())
        };
        let full = number("records_put_off[ClientsFull]=").unwrap_or(0);
        let busy = number("client_lists_busy=").ok_or(Error::other("no count of the lists"))?;
        let gaps: usize = out.iter().map(|(_, n)| n).sum();
        println!("  {gaps} times somebody sat a record out, {full} tries put off for a client, {busy} times a client had its list");
        if !out.is_empty() {
            // Who else was in the steps that left it out: nobody, one alone (each is tried alone
            // after a refusal), or all others.
            let recs: Vec<&str> = written.lines().filter(|l| l.starts_with("REC ")).collect();
            for (who, without) in &out {
                let last = who
                    .rsplit(' ')
                    .next()
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or_default();
                println!("{who}, and the steps from the one before to the one behind:");
                for (n, rec) in recs
                    .iter()
                    .enumerate()
                    .take(last + 1)
                    .skip(last.saturating_sub(without + 1))
                {
                    println!("  {n}: {} rows, {rec}", rec.split(' ').skip(3).count());
                }
            }
        }
        assert!(
            gaps == 0 || full > 0,
            "requests that began sat out a step: {out:?}; {counts}"
        );
        assert!(
            gaps <= full * CHATS && full * 10 <= records,
            "{gaps} gaps, {full} tries: {out:?}; {counts}"
        );

        let mut recs: Vec<&str> = written.lines().filter(|l| l.starts_with("REC ")).collect();
        let whose = |rec: &str| {
            rec.split(' ')
                .nth(3)
                .and_then(|part| part.split(':').next())
                .map(str::to_owned)
        };
        let at = (1..recs.len() - 1)
            .find(|k| [recs[*k - 1], recs[*k + 1]].map(whose) == [whose(recs[*k]), whose(recs[*k])])
            .ok_or(Error::other("no request with three records"))?;
        let cut: Vec<&str> = recs[at]
            .split(' ')
            .enumerate()
            .filter(|(i, _)| *i != 3)
            .map(|(_, part)| part)
            .collect();
        let cut = cut.join(" ");
        recs[at] = &cut;
        let cut = left_out_of_records(&recs.join("\n"));
        assert_eq!(
            (cut.0, cut.1.len()),
            (records, out.len() + 1),
            "a request was taken out of record {at}"
        );
        Ok(())
    }

    /// **With half the pages that they want, or fewer, all [`chats`] are answered in full**: nobody
    /// is ended as one that cannot be served, and nobody waits a minute. Two loads: long questions,
    /// which wait for pages before they begin, and long answers, whose requests grow while the
    /// others do. The fake GPU takes 5 ms a step.
    ///
    /// How many steps it took and who was paused is said, for a reader. A request that began may
    /// give way here: pages go to those who came before it, and it is computed again once there is
    /// room.
    fn half_the_pages_that_the_chats_want_serve_them_all() -> Result<(), Error> {
        let served = |first: [usize; 4], longer: usize, tenths: usize| -> Result<String, Error> {
            let pages = pages_of_chats(first, longer) * tenths / 10;
            let running = without_cache(&["--pages", &pages.to_string()])?;
            let (tokens, _) = chats(&running.at, first, longer)?;
            let (closing, code, written) = running.ended()?;
            let (records, all_out) = left_out_of_records(&written);
            let out: usize = all_out.iter().map(|x| x.1).sum();
            let longest = all_out.iter().map(|x| x.1).max().unwrap_or(0);
            let counts = closing
                .iter()
                .find_map(|l| l.strip_prefix("coral-server: counts "))
                .unwrap_or_default();
            let of = |name: &str| {
                counts
                    .split(' ')
                    .find(|n| n.starts_with(name))
                    .unwrap_or("not counted")
                    .to_owned()
            };
            let at_once = written
                .lines()
                .filter(|l| l.starts_with("REC "))
                .map(|l| l.split(' ').skip(3).count())
                .max();
            let said = format!(
                "{pages} pages, first questions {first:?}, answers {longer} longer: {tokens} tokens in {records} steps, at most {} at once, {out} times a request sat one out, at most {} in a row; {} {} {} {}",
                at_once.unwrap_or(0),
                longest,
                of("records_put_off"),
                of("requests_set_aside"),
                of("pages_held_most"),
                of("requests_unserved"),
            );
            // Else this was a pool that had room for all: somebody sat a step out or gave way, or
            // not all ran at once.
            let gave_way = of("requests_set_aside")
                .split_once('=')
                .is_some_and(|(_, n)| n.parse::<u64>().is_ok_and(|n| n > 0));
            let short = out > 0 || gave_way || at_once.is_some_and(|n| n < CHATS);
            let right = code == Some(0)
                && short
                && of("requests_unserved") == "requests_unserved=0"
                && !written.contains("LOST");
            if right {
                Ok(said)
            } else {
                Err(Error::other(format!("{said}; {code:?}: {closing:?}")))
            }
        };
        // Whether long answers run out of half the pages goes by when their clients come, so these
        // have fewer.
        for (first, longer, tenths) in [([3, 3_000, 700, 40], 0, 5), ([3, 90, 700, 40], 200, 4)] {
            println!("half the pages: {}", served(first, longer, tenths)?);
        }
        Ok(())
    }

    /// **The busy load shows what a steady run does not**: with eight clients over a full pool
    /// there are steps with a prompt, steps that take a page and steps with neither; pages leave
    /// the prefix cache while the clients run, and later turns begin behind tokens that it had.
    fn a_busy_load_has_every_kind_of_step() -> Result<(), Error> {
        let running = start(&[])?;
        let asked = busy(&running.at, POOL, 8, 1)?;
        let (_, code, log) = running.stop()?;
        assert_eq!(code, Some(0));
        let kinds = kinds(&log, PAGE, asked.filled)?;
        let of = |kind| kinds.iter().filter(|k| **k == kind).count();
        let all = [Kind::Fill, Kind::Prompt, Kind::Page, Kind::Words].map(of);
        println!("busy: {asked:?}, steps {all:?}");
        // Each token has a step of its own, and up to eight go in one.
        let steps = all[1..].iter().sum::<usize>();
        assert!(
            steps < asked.tokens && asked.tokens <= 8 * steps,
            "{} tokens in {steps} steps",
            asked.tokens
        );
        assert!(
            all.iter().all(|n| *n > 0) && of(Kind::Words) > of(Kind::Page),
            "{all:?}"
        );
        let firsts = log.lines().filter(|l| l.starts_with("REQ ")).count();
        assert_eq!(
            firsts,
            asked.filled + 8 * 4,
            "the texts that fill the pool, and four turns of eight chats"
        );
        Ok(())
    }

    /// Pages of 4 words, and 8 at a time after an input's own.
    fn the_kinds_of_steps_are_read_from_a_log() -> Result<(), Error> {
        let fill = "REQ 3 aa 5\nREC 1 0 3:0:5\nREC 2 0 3:w:1\n";
        // Its input has 6 tokens, so its two pages have room for two more. The next page comes with
        // the third token behind it, and lasts for 32.
        let own =
            "REC 3 0 4:0:4\nREQ 4 bb 6\nREC 4 0 4:4:2\nREC 5 0 4:w:1\nREC 6 0 4:w:1\nREC 7 0 4:w:1\nREC 8 0 4:w:1\n";
        let (f, p, g, w) = (Kind::Fill, Kind::Prompt, Kind::Page, Kind::Words);
        assert_eq!(
            kinds(&format!("{fill}{own}"), 4, 1)?,
            [f, f, p, p, w, w, g, w]
        );
        // Behind tokens of the prefix cache the pages of these are there: 8 of 9 tokens were found.
        let found = "REQ 5 cc 9\nREC 9 0 5:8:1\nREC 10 0 5:w:1 4:w:1\n";
        assert_eq!(kinds(&format!("{fill}{own}{found}"), 4, 1)?[8..], [p, w]);
        // A record of several is of the first kind that one of them has.
        let both = "REC 9 0 3:w:1 4:w:1\n";
        assert_eq!(kinds(&format!("{fill}{own}{both}"), 4, 1)?[8..], [f]);
        assert!(kinds("REC 1 0 7:w:1\n", 4, 0).is_err() && kinds("REQ 1 aa\n", 4, 0).is_err());
        Ok(())
    }
}

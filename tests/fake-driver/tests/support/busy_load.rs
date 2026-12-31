//! **A busy load for a server**: a pool that is full, chats that end and go on, and more clients
//! than request slots, so that a step in which somebody ends, comes or takes a page is common. A
//! steady run shows none of them. [`busy`] runs it, and [`kinds`] says of each record of the
//! server's log which kind of step it was.
use crate::fake_server::ask;
use coral_server_scheduling_policy::take;
use std::collections::BTreeMap;
use std::io::Error;

/// The tokens of a text that fills the pool.
const LONG: usize = 4_000;
/// The turns of a chat: each asks with all that was said before and [`MORE`] new tokens.
const TURNS: usize = 4;
/// The tokens of a chat's first turn, and those that each later one adds.
const FIRST: usize = 600;
const MORE: usize = 100;
/// The fewest tokens of an answer. No two neighbours answer equally long, so they do not end
/// together.
const ANSWER: usize = 200;
/// The pages that a request takes at once (`coral_server_scheduling_policy::Knobs::pages_at_once`).
const RUN: u32 = 8;

/// `n` tokens of text number `own`, which no other one begins with.
fn text(own: u64, n: usize) -> Vec<u64> {
    let mut x = (own + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        1 + x % 800
    };
    (0..n).map(next).collect()
}

/// Asks the server at `at` for `tokens` tokens behind `prompt` and gives them.
fn answer(at: &str, prompt: &[u64], tokens: usize) -> Result<Vec<u64>, Error> {
    let body = format!(
        r#"{{"prompt":{prompt:?},"max_tokens":{tokens},"temperature":0,"ignore_eos":true,"return_token_ids":true,"stream":true}}"#
    );
    let got = ask(at, &body)?;
    let mut said = vec![];
    // The server sends whole events in a chunk, so each is a line. One that was cut would leave a
    // token out, and that is asked below.
    for event in got
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|e| *e != "[DONE]")
    {
        let event: serde_json::Value = serde_json::from_str(event).map_err(Error::other)?;
        let ids = event["choices"][0]["token_ids"].as_array();
        said.extend(
            ids.into_iter()
                .flatten()
                .filter_map(serde_json::Value::as_u64),
        );
    }
    if said.len() != tokens {
        return Err(Error::other(format!(
            "{} tokens of {tokens}: {}",
            said.len(),
            got.chars().take(600).collect::<String>()
        )));
    }
    Ok(said)
}

/// What `each` gives for `0..n`, all at once.
fn at_once<T: Send>(
    n: usize,
    each: impl Fn(usize) -> Result<T, Error> + Sync,
) -> Result<Vec<T>, Error> {
    std::thread::scope(|s| {
        let all: Vec<_> = (0..n)
            .map(|i| {
                s.spawn({
                    let each = &each;
                    move || each(i)
                })
            })
            .collect();
        all.into_iter()
            .map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a client panicked")))
            })
            .collect()
    })
}

/// What [`busy`] asked.
#[derive(Clone, Copy, Debug)]
pub struct Asked {
    /// The requests that only filled the pool: the first ones of the server.
    pub filled: usize,
    /// The words of all answers after them.
    pub tokens: usize,
}

/// **Runs the load on the new server at `at`, whose pool has room for `pool` tokens.** First texts
/// that nobody asks again, until they have more tokens than the pool: every new page then needs an
/// old one to go. Then `clients` clients at once, each with `chats` chats one after another. With
/// more clients than the server has request slots somebody always waits for one.
pub fn busy(at: &str, pool: u64, clients: usize, chats: usize) -> Result<Asked, Error> {
    let filled = usize::try_from(pool + pool / 5)
        .map_err(Error::other)?
        .div_ceil(LONG);
    for first in (0..filled).step_by(8) {
        at_once(8.min(filled - first), |i| {
            answer(at, &text(1 << 32 | (first + i) as u64, LONG), 1)
        })?;
    }
    let tokens = at_once(clients, |client| {
        let mut tokens = 0;
        for chat in 0..chats {
            let own = (chat * 1_000 + client) as u64;
            let mut said = text(own, FIRST + client * 11 % 97);
            for turn in 0..TURNS {
                let n = ANSWER + (client * 13 + turn * 7) % 40;
                let next = answer(at, &said, n)?;
                said.extend(next);
                said.extend(text(1 << 40 | own << 8 | turn as u64, MORE));
                tokens += n;
            }
        }
        Ok(tokens)
    })?;
    Ok(Asked {
        filled,
        tokens: tokens.iter().sum(),
    })
}

/// What kind of step a record was.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// A request that only fills the pool is in it.
    Fill,
    /// Somebody takes in tokens of a prompt.
    Prompt,
    /// All go on with a token, and somebody takes new pages for it.
    Page,
    /// All go on with a token, in the pages that they have.
    Words,
}

/// **The kind of each record of `log`**, in the log's order (its form is at the head of
/// `record_log.rs` in coral-server-worker), of a server with pages of `page` tokens. The log does
/// not say who took a page. The scheduler's own rule does ([`take`]): first the pages of an input,
/// then [`RUN`] at a time. `filled`: the first so many requests fill the pool.
pub fn kinds(log: &str, page: u32, filled: usize) -> Result<Vec<Kind>, Error> {
    let not = |line: &str| Error::other(format!("not a line of a record log: {line}"));
    let number = |w: &str, line: &str| w.parse::<u64>().map_err(|_| not(line));
    let rows = |w: &str, line: &str| w.parse::<u32>().map_err(|_| not(line));
    let mut inputs = BTreeMap::new();
    for line in log.lines().filter(|l| l.starts_with("REQ ")) {
        let [_, who, _, input] = line.split(' ').collect::<Vec<_>>()[..] else {
            return Err(not(line));
        };
        inputs.insert(number(who, line)?, rows(input, line)?);
    }
    let others = inputs.keys().nth(filled).copied().unwrap_or(u64::MAX);
    // Of each request: the tokens that its pages have room for, and those that it has.
    let mut held: BTreeMap<u64, (u32, u32)> = BTreeMap::new();
    let mut all = vec![];
    for line in log.lines().filter(|l| l.starts_with("REC ")) {
        let mut kind = Kind::Words;
        for part in line.split(' ').skip(3) {
            let [who, from, steps] = part.split(':').collect::<Vec<_>>()[..] else {
                return Err(not(line));
            };
            let (who, steps) = (number(who, line)?, rows(steps, line)?);
            let input = *inputs.get(&who).ok_or_else(|| not(line))?;
            let takes_in = from.parse::<u32>().ok();
            // One that begins behind tokens of the prefix cache has their pages.
            let (room, at) = held
                .entry(who)
                .or_insert((takes_in.unwrap_or(0), takes_in.unwrap_or(0)));
            let most = if takes_in.is_some() {
                input.div_ceil(page)
            } else {
                u32::MAX
            };
            let pages = take(*room, *at + steps, page, RUN, most);
            *room += pages * page;
            *at += steps;
            let this = match takes_in {
                _ if who < others => Kind::Fill,
                Some(_) => Kind::Prompt,
                None if pages > 0 => Kind::Page,
                None => Kind::Words,
            };
            kind = kind.min(this);
        }
        all.push(kind);
    }
    Ok(all)
}

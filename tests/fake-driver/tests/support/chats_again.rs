//! **Chats with a server on fake GPUs, whose later questions go on from kept pages, and where the
//! model has one from a kept recurrent state** ([`go_on`]): the same load for every model.
//!
//! Asked: every client has the tokens that the fake GPU samples for it (the program's own
//! `sampler::tokens`), no record and no request was refused, and questions did go on from what was
//! kept. Of a server without speculative decoding, 95 of 100 records that it prepared during a step
//! were written then too. Said for a reader: how many tokens were found.
//!
//! What it does not show: that a found page or state is the right one. No kernel computes, and a
//! token goes by its place, or by the token before it. `states_followed.rs` asks that of the states
//! of the same chats.
use crate::fake_server::{ask, takes_the_longest};
use crate::own_server::{command, listening, refused_with, start};
use crate::sampler::tokens;
use coral_plan_devices::declared::not_as_declared;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Error, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

/// The clients at once, and the questions of each.
const CLIENTS: u64 = 8;
const TURNS: u64 = 4;
/// When a chat begins: with the one before it, so many milliseconds after it, or when the first
/// question of that one is answered.
#[derive(Clone, Copy, Debug)]
pub enum StartsAfter {
    Nothing,
    Ms(u64),
    ItsAnswer,
}

/// How the chats begin: with so many tokens that all have, as those of one system prompt do, and
/// one after the other.
#[derive(Clone, Copy, Debug)]
pub struct Begin {
    pub shared: u64,
    pub each: StartsAfter,
    /// Each later question comes twice: its client leaves the first time, some milliseconds after
    /// it, while what it goes on from may be on its way.
    pub leaves: bool,
    /// What each later question says behind the answer has so many words more than [`says`] gives
    /// it.
    pub says: u64,
}
pub const ALIKE_AT_ONCE: Begin = Begin {
    shared: 80,
    each: StartsAfter::Nothing,
    leaves: false,
    says: 0,
};
pub const ALIKE_5_MS_APART: Begin = Begin {
    shared: 80,
    each: StartsAfter::Ms(5),
    leaves: false,
    says: 0,
};
pub const ALIKE_50_MS_APART: Begin = Begin {
    shared: 80,
    each: StartsAfter::Ms(50),
    leaves: false,
    says: 0,
};
pub const ALIKE_IN_TURNS: Begin = Begin {
    shared: 80,
    each: StartsAfter::ItsAnswer,
    leaves: false,
    says: 0,
};
pub const EACH_ITS_OWN: Begin = Begin {
    shared: 0,
    each: StartsAfter::Nothing,
    leaves: false,
    says: 0,
};

/// How long a step takes on the fake GPU, in microseconds: about as long as one of the served
/// model's.
const STEP_US: &str = "10000";

/// The words of client `i`'s first question after the shared ones, those that it says after each
/// answer, and those that it asks for in question `turn`.
fn own(i: u64) -> u64 {
    [5, 60, 300, 700][usize::try_from(i % 4).unwrap_or(0)] + i
}
fn says(i: u64, begin: Begin) -> u64 {
    7 + 5 * i + begin.says
}
fn asks(i: u64, turn: u64) -> u64 {
    9 + (7 * i + 11 * turn) % 40
}

/// How a text says an answer before it is given: the words of `n` tokens behind place `at`.
pub type SaidBefore = fn(at: u64, n: u64) -> Vec<u64>;
/// The first question of each chat ends in all answers of that chat, said so. Then its own text
/// gives draft tokens behind a drafter's, to a server that asks for them.
pub static SAYS_ITS_ANSWERS: Mutex<Option<SaidBefore>> = Mutex::new(None);

fn says_its_answers() -> Option<SaidBefore> {
    SAYS_ITS_ANSWERS.lock().map_or(None, |says| *says)
}

/// The words of client `i`'s first question behind the shared ones and its own: none, or as many as
/// it asks for in all.
fn answers_said(i: u64) -> u64 {
    says_its_answers().map_or(0, |_| (0..TURNS).map(|turn| asks(i, turn)).sum())
}

/// The tokens that `clients` clients ask for in all.
#[allow(dead_code, reason = "for the programs that count draft tokens")]
pub fn asked_tokens(clients: u64) -> u64 {
    (0..clients)
        .flat_map(|i| (0..TURNS).map(move |turn| asks(i, turn)))
        .sum()
}

/// The words of each question of client `i`, one after the other.
fn lengths(i: u64, begin: Begin) -> Vec<u64> {
    let before = |turn: u64| (0..turn).map(|t| asks(i, t) + says(i, begin)).sum::<u64>();
    (0..TURNS)
        .map(|turn| begin.shared + own(i) + answers_said(i) + before(turn))
        .collect()
}

/// The tokens of the questions that have to go on from what was kept, and of those that may find
/// nothing, with pages of `page` tokens. **A question goes on if its chat had, up to the question
/// before, a whole page of its own**, where a state is kept too. What is kept of the pages that
/// every chat begins with is one entry for all chats, and which of them leaves it, and when, goes
/// by the order in which their first questions run.
fn go_on_or_may(begin: Begin, page: u64) -> (Vec<u64>, Vec<u64>) {
    let (mut on, mut may) = (vec![], vec![]);
    for all in (0..CLIENTS).map(|i| lengths(i, begin)) {
        may.push(all[0]);
        for turn in all.windows(2) {
            let its_own = turn[0] / page > begin.shared / page;
            (if its_own { &mut on } else { &mut may }).push(turn[1]);
        }
    }
    (on, may)
}

/// Of each later question of `clients` chats its tokens, and behind how many of them it begins if
/// all that its chat took in was kept, in pages of `page` tokens: the last token of an answer was
/// never taken in.
#[allow(dead_code, reason = "for the programs that ask it")]
pub fn after_the_answers(clients: u64, begin: Begin, page: u64) -> Vec<(u64, u64)> {
    let of = |i: u64| {
        let later = lengths(i, begin).into_iter().skip(1);
        later.map(move |tokens| (tokens, (tokens - says(i, begin) - 1) / page * page))
    };
    (0..clients).flat_map(of).collect()
}

/// The body of a question: `prompt`, and `more` tokens behind it, by the seed `seed`.
pub fn body(prompt: &[u64], more: u64, seed: i32) -> String {
    format!(
        r#"{{"prompt":{prompt:?},"max_tokens":{more},"temperature":0,"seed":{seed},"ignore_eos":true,"return_token_ids":true}}"#
    )
}

/// **A server has nobody for a second**, before it is told to end: many times what its last copies
/// take. Those that were begun as the last chat came to rest have to go by themselves: a list of
/// them waits for no request that may never come. Each test that counts the copies calls it.
pub fn nobody_for_a_while() {
    std::thread::sleep(Duration::from_secs(1));
}

/// The clients name no length of their answers (`null`: a completion that leaves the field out gets
/// 16 tokens): each counts the tokens as they come and closes the connection behind the last that
/// it wants.
pub static HANG_UP: AtomicBool = AtomicBool::new(false);

/// The server refused nothing that its count `name` says. A client that hangs up can leave between
/// the choice of a step and its check: that one is refused as `NotLive`, and is no fault.
pub fn none_refused(counts: &str, name: &str) -> bool {
    let mut said = counts
        .split(' ')
        .filter_map(|c| c.strip_prefix(name))
        .peekable();
    let left = HANG_UP.load(Ordering::SeqCst);
    said.peek().is_some() && said.all(|c| c == "=0" || left && c.starts_with("[NotLive]="))
}

/// The first `more` tokens that the server streams behind `prompt`; then the connection is closed.
/// An answer that ends by itself before is a fault.
fn hung_up(at: &str, prompt: &[u64], more: u64) -> Result<Vec<u64>, Error> {
    let body = format!(
        r#"{{"prompt":{prompt:?},"max_tokens":null,"temperature":0,"seed":3,"ignore_eos":true,"stream":true,"return_token_ids":true}}"#
    );
    let mut to = TcpStream::connect(at)?;
    let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nConnection: close";
    write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    let (mut ids, mut seen) = (vec![], String::new());
    for line in BufReader::new(to).lines() {
        let line = line?;
        if let Some(said) = line
            .strip_prefix("data: ")
            .and_then(|d| serde_json::from_str::<Value>(d).ok())
        {
            let of = said["choices"][0]["token_ids"].as_array();
            ids.extend(of.into_iter().flatten().filter_map(Value::as_u64));
        } else {
            seen.push_str(&line);
        }
        if ids.len() as u64 >= more {
            ids.truncate(usize::try_from(more).map_err(Error::other)?);
            return Ok(ids);
        }
    }
    Err(Error::other(format!(
        "{} tokens: the answer ended by itself behind {} of {more}: {seen}",
        prompt.len(),
        ids.len()
    )))
}

/// One question: `prompt`, and `more` tokens behind it, which have to be the model's.
pub fn answered(at: &str, prompt: &[u64], more: u64) -> Result<Vec<u64>, Error> {
    if HANG_UP.load(Ordering::SeqCst) {
        let ids = hung_up(at, prompt, more)?;
        let wrong = || {
            Error::other(format!(
                "{} tokens, {more} wanted: other tokens: {ids:?}",
                prompt.len()
            ))
        };
        return (ids == tokens(prompt, more))
            .then(|| ids.clone())
            .ok_or_else(wrong);
    }
    let got = ask(at, &body(prompt, more, 3))?;
    let not = || Error::other(format!("{} tokens, {more} asked: {got}", prompt.len()));
    let (_, body) = got
        .split_once("\r\n\r\n")
        .filter(|(head, _)| head.starts_with("HTTP/1.1 200"))
        .ok_or_else(not)?;
    let said: Value = serde_json::from_str(body).map_err(Error::other)?;
    let ids = said["choices"][0]["token_ids"].as_array().ok_or_else(not)?;
    let ids: Vec<u64> = ids.iter().filter_map(Value::as_u64).collect();
    if ids == tokens(prompt, more) {
        Ok(ids)
    } else {
        Err(not())
    }
}

/// The first question of client `i`, and what it says after the answer to question `turn`.
fn begins(i: u64, begin: Begin) -> Vec<u64> {
    let mut all: Vec<u64> = (0..begin.shared)
        .map(|k| 1 + k * 7 % 800)
        .chain((0..own(i)).map(|k| 1 + (i * 113 + k * 3) % 800))
        .collect();
    if let Some(says) = says_its_answers() {
        for (turn, tokens) in (0..TURNS).zip(lengths(i, begin)) {
            all.extend(says(tokens - 1, asks(i, turn)));
        }
    }
    all
}
fn goes_on(i: u64, turn: u64, begin: Begin) -> impl Iterator<Item = u64> {
    (0..says(i, begin)).map(move |k| 1 + (i * 57 + turn * 211 + k) % 800)
}

/// All tokens of client `i`'s chat that the model takes in: its last question, and the answer but
/// for the last token, which nobody asks about.
#[allow(dead_code, reason = "for the programs that follow the states")]
pub fn text(i: u64, begin: Begin) -> Vec<u64> {
    let mut all = begins(i, begin);
    for turn in 0..TURNS {
        let answer = tokens(&all, asks(i, turn));
        all.extend(answer);
        if turn + 1 < TURNS {
            all.extend(goes_on(i, turn, begin));
        }
    }
    all.pop();
    all
}

/// What client `i`'s chat would be if the server went on for `more` tokens behind each answer: of a
/// client that hangs up ([`HANG_UP`]) the server hears late, and until then it takes in tokens that
/// nobody waits for.
#[allow(dead_code, reason = "for the programs that follow the states")]
pub fn goes_on_unheard(i: u64, begin: Begin, more: u64) -> Vec<Vec<u64>> {
    let mut all = begins(i, begin);
    let mut on = vec![];
    for turn in 0..TURNS {
        let answer = tokens(&all, asks(i, turn) + more);
        on.push([&all[..], &answer].concat());
        all.extend(tokens(&all, asks(i, turn)));
        all.extend(goes_on(i, turn, begin));
    }
    on
}

/// The question goes out, and its client is gone `ms` milliseconds later. It asks for fewer tokens
/// than any question, and they are the same ones.
pub fn asked_and_left(at: &str, prompt: &[u64], ms: u64) -> Result<(), Error> {
    let body = format!(
        r#"{{"prompt":{prompt:?},"max_tokens":9,"temperature":0,"seed":3,"ignore_eos":true}}"#
    );
    let mut to = TcpStream::connect(at)?;
    let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nConnection: close";
    write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    std::thread::sleep(Duration::from_millis(ms));
    Ok(())
}

/// Client `i`: each question holds the one before and its answer. `first` is told when its first
/// question is answered.
fn chat(at: &str, i: u64, begin: Begin, first: &dyn Fn()) -> Result<(), Error> {
    let mut prompt = begins(i, begin);
    for turn in 0..TURNS {
        if turn > 0 && begin.leaves {
            asked_and_left(at, &prompt, 1 + (i * 7 + turn * 13) % 60)?;
        }
        let ids = answered(at, &prompt, asks(i, turn));
        if turn == 0 {
            first();
        }
        let ids = ids?;
        prompt.extend(ids);
        prompt.extend(goes_on(i, turn, begin));
    }
    Ok(())
}

/// The rows of an answer in one step, by the record log `log`: how often one had so many, beside a
/// prompt that has a row in that step and in a step without one.
#[allow(dead_code, reason = "for the servers whose texts give draft tokens")]
pub fn rows_of_answers(log: &str) -> Result<[BTreeMap<u64, usize>; 2], Error> {
    let not = |line: &str| Error::other(format!("not a line of a record log: {line}"));
    let mut all = [BTreeMap::new(), BTreeMap::new()];
    for line in log.lines().filter(|l| l.starts_with("REC ")) {
        let (mut prompt, mut rows) = (false, vec![]);
        for row in line.split(' ').skip(3) {
            let [_, from, steps] = row.split(':').collect::<Vec<_>>()[..] else {
                return Err(not(line));
            };
            if from.parse::<u64>().is_ok() {
                prompt = true;
            } else {
                rows.push(steps.parse::<u64>().map_err(|_| not(line))?);
            }
        }
        for n in rows {
            *all[usize::from(!prompt)].entry(n).or_default() += 1;
        }
    }
    Ok(all)
}

/// How many of those rows, in all steps, were more than the four that a drafter's three draft
/// tokens give.
#[allow(dead_code, reason = "for the servers whose texts give draft tokens")]
pub fn over_four([beside, alone]: &[BTreeMap<u64, usize>; 2]) -> [usize; 2] {
    [beside, alone].map(|n| n.range(5..).map(|(_, times)| times).sum())
}

/// One question by the record log: its tokens, how many of them it did not run, the records before
/// it came, and those from there to the one that gave its first token.
pub struct Question {
    pub tokens: u64,
    pub kept: u64,
    #[allow(
        dead_code,
        reason = "most programs ask how long one waited, and not when it came"
    )]
    pub came: usize,
    pub steps: usize,
}

/// The questions of the record log `log`, in the order in which they came.
pub fn questions(log: &str, leaves: bool) -> Result<Vec<Question>, Error> {
    let not = |line: &str| Error::other(format!("not a line of a record log: {line}"));
    let number = |x: &str, line: &str| x.parse::<u64>().map_err(|_| not(line));
    // Of a request, when it came. Of its first row, which one it is; of each row with words that go
    // in, how many are in behind it, and in which record.
    let (mut records, mut came, mut first) = (0_usize, vec![], BTreeMap::new());
    let mut read: BTreeMap<&str, Vec<(u64, usize)>> = BTreeMap::new();
    for line in log.lines() {
        if let Some(asked) = line.strip_prefix("REQ ") {
            let mut parts = asked.split(' ');
            let (of, tokens) = parts.next().zip(parts.nth(1)).ok_or_else(|| not(line))?;
            came.push((of, number(tokens, line)?, records));
        }
        if line.starts_with("REC ") {
            records += 1;
            for row in line.split(' ').skip(3) {
                let [of, from, steps] = row.split(':').collect::<Vec<_>>()[..] else {
                    return Err(not(line));
                };
                if let Ok(from) = from.parse::<u64>() {
                    first.entry(of).or_insert(from);
                    read.entry(of)
                        .or_default()
                        .push((from + number(steps, line)?, records));
                }
            }
        }
    }
    let one = |(of, tokens, at): (&str, u64, usize)| {
        let (kept, read) = first.get(of).zip(read.get(of)).ok_or_else(|| not(of))?;
        // Its prompt is in when it is whole for the first time. One who gave way reads it once
        // more, and the words that he said behind it.
        let (_, record) = read
            .iter()
            .find(|(end, _)| *end == tokens)
            .ok_or_else(|| not(of))?;
        // The line of a record may come before that of a request in it.
        let steps = record.saturating_sub(at).max(1);
        Ok(Question {
            tokens,
            kept: *kept,
            came: at,
            steps,
        })
    };
    // One whose client left may have run a part of its prompt, or nothing.
    came.into_iter()
        .map(one)
        .filter(|q| q.is_ok() || !leaves)
        .collect()
}

/// The words that start a server which keeps nothing for the next question.
#[allow(dead_code, reason = "some programs ask the server that keeps it alone")]
pub const WITHOUT_A_CACHE: [&str; 2] = ["--prefix-cache", "off"];

/// **The chats, from the boot to the close**, which begin as `begin` says, with the program's own
/// words `args`. The later questions go on from what was kept, but for a
/// server [`WITHOUT_A_CACHE`]: there none does.
pub fn go_on(begin: Begin, args: &[&str]) -> Result<(), Error> {
    went(begin, args, CLIENTS, &|_, _| Ok(()))
}

/// The word of this program that asks for a start as a served build makes it.
const AS_SERVED: [&str; 2] = ["--as-served", "yes"];

/// **The server as a served build starts it**, with the words `more` of this program: without the
/// flag for tests, and without what that flag lets through. Every other start here has the flag, so
/// a check that refuses this one alone is heard nowhere else. It listens, answers one question with
/// the model's tokens, takes requests as long as it says ([`takes_the_longest`]) and comes to rest.
/// Its planted fault is [`as_served_refused`].
#[allow(dead_code, reason = "a target that is not served has no such start")]
pub fn as_served(more: &[&str]) -> Result<(), Error> {
    let running = start(&[more, &AS_SERVED].concat())?;
    let prompt: Vec<u64> = (0..300).map(|k| 1 + k * 7 % 800).collect();
    let said = answered(&running.at, &prompt, 3).and_then(|_| takes_the_longest(&running));
    let (last, code, _) = running.ended()?;
    said?;
    assert_eq!(code, Some(0), "{last:#?}");
    Ok(())
}

/// **The start of [`as_served`] with one kernel launched under another one's code, which no kernel
/// declares, is refused.** A test of its own, for the refusal takes as long as a start.
#[allow(dead_code, reason = "a target that is not served has no such start")]
pub fn as_served_refused(more: &[&str]) -> Result<(), Error> {
    let (code, why) = refused_with(&[more, &AS_SERVED, &["--plant", "contract"]].concat())?;
    assert!(
        code == Some(coral_server_command::REFUSED) && why.contains(not_as_declared()),
        "{code:?}: {why}"
    );
    Ok(())
}

/// The number after `name` in the line of a server's counts.
pub fn count(counts: &str, name: &str) -> Option<usize> {
    counts
        .split(' ')
        .find_map(|c| c.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}

/// How many records were written while the one in front of them ran, and had their tokens alone put
/// in after the wait; and how many were prepared then at all, those among them that had to be made
/// anew too.
fn written_early(counts: &str) -> (usize, usize) {
    let of = |name: &str| count(counts, name).unwrap_or(0);
    let anew = ["AnewPlan", "AnewValue", "AnewBlock", "Looked"]
        .map(|how| of(&format!("records_made[{how}]")));
    let closed = of("records_made[Closed]");
    (closed, closed + anew.iter().sum::<usize>())
}

/// The clients of a steady load, and the tokens that each asks for.
const STEADY: u64 = 4;
const LONG: u64 = 200;

/// **While four clients go on from token to token, 95 of 100 records are written before the wait
/// for the one in front**, also where each row reads a state and writes it. One that is made after
/// the wait is as right, so no other test would see it, and the GPU would wait for it.
#[allow(dead_code, reason = "some programs ask it elsewhere")]
pub fn steady(args: &[&str]) -> Result<(), Error> {
    let mut c = command(args)?;
    c.env("CORAL_HOST_STEP_US", STEP_US);
    let running = listening(c)?;
    let at = &running.at;
    let ask = |i: u64| {
        let prompt: Vec<u64> = (0..20 + i).map(|k| 1 + (i * 113 + k * 3) % 800).collect();
        answered(at, &prompt, LONG)
    };
    let all: Vec<_> = std::thread::scope(|s| {
        let sent: Vec<_> = (0..STEADY).map(|i| s.spawn(move || ask(i))).collect();
        sent.into_iter()
            .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
            .collect()
    });
    let (said, code, _) = running.ended()?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    let (sent, (closed, _)) = (
        count(counts, "records_sent").unwrap_or(0),
        written_early(counts),
    );
    println!(
        "steady, {args:?}: {closed} of all {sent} records were written before the wait: {counts}"
    );
    all.into_iter().collect::<Result<Vec<_>, Error>>()?;
    assert_eq!(code, Some(0), "{said:#?}");
    assert!(
        sent as u64 >= LONG && closed * 100 >= sent * 95,
        "{closed} of {sent}: {counts}"
    );
    Ok(())
}

/// **A chat that was cut goes on from the state on its way.** A prompt of 20,000 tokens leaves one
/// where a piece ends before the end of its first 16,384 tokens, the most that a step of any server
/// here takes of a prompt; whoever comes with its first 18,000 and others after them has that one,
/// though the prompt's last state lies after the cut. Of a server that is told to keep none on the
/// way he runs all of it. `args`: the program's own words.
#[allow(dead_code, reason = "for the programs whose model keeps a state")]
pub fn cut(args: &[&str]) -> Result<(), Error> {
    const EACH: usize = 16_384;
    // The most tokens of a prompt in one record: a piece ends no farther in front.
    const PIECE: usize = 4_096;
    let prompt: Vec<u64> = (0..20_000).map(|k| 1 + (k * k + k / 7) % 800).collect();
    let short: Vec<u64> = prompt[..18_000]
        .iter()
        .copied()
        .chain((0..60).map(|k| 1 + (k * 11 + 5) % 800))
        .collect();
    for each in [EACH, 0] {
        let words = each.to_string();
        let mut c = command(&[args, &["--state-every-tokens", &words]].concat())?;
        c.env("CORAL_HOST_STEP_US", STEP_US);
        let running = listening(c)?;
        let all = [&prompt, &short].map(|p| answered(&running.at, p, 3));
        let (said, code, _) = running.ended()?;
        let counts = said
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .ok_or(Error::other("no counts"))?;
        let kept = count(counts, "prompt_tokens_cached").unwrap_or(0);
        println!("cut, {args:?}, a state each {each} tokens: {kept} tokens were kept: {counts}");
        all.into_iter().collect::<Result<Vec<_>, Error>>()?;
        assert_eq!(code, Some(0), "{said:#?}");
        let right = if each == 0 {
            kept == 0
        } else {
            kept > EACH - PIECE && kept <= EACH
        };
        assert!(right, "{kept} tokens, a state each {each}: {counts}");
    }
    Ok(())
}

/// Looks at all that a server wrote on standard error, and at the line of its counts.
type Look<'a> = &'a dyn Fn(&str, &str) -> Result<(), Error>;

/// The same with `clients` clients. `look` has the first word on what the server wrote, before a
/// refused record or a wrong token is told.
pub fn went(begin: Begin, args: &[&str], clients: u64, look: Look<'_>) -> Result<(), Error> {
    went_on(begin, args, clients, true, look)
}

/// The same. `finds`: some question goes on behind the words before it, where a prefix is kept at
/// all. With far fewer places than the chats have pages that is luck, and the caller says `false`.
pub fn went_on(
    begin: Begin,
    args: &[&str],
    clients: u64,
    finds: bool,
    look: Look<'_>,
) -> Result<(), Error> {
    let shares = !args.ends_with(&WITHOUT_A_CACHE);
    let begun = Instant::now();
    let mut c = command(args)?;
    c.env("CORAL_HOST_STEP_US", STEP_US);
    let running = listening(c)?;
    let ready = begun.elapsed().as_secs();
    let from_the_text = running
        .said
        .iter()
        .any(|l| l.contains(" draft tokens a request from its own text"));
    let page = running.said.iter().find_map(|l| {
        l.split_once(" pages of ")?
            .1
            .strip_suffix(" rows")?
            .parse()
            .ok()
    });
    let page = page.ok_or(Error::other("the server does not say how long a page is"))?;
    let at = &running.at;
    let all: Vec<Result<(), Error>> = std::thread::scope(|s| {
        let start = |i| {
            let (tell, told) = mpsc::channel();
            let one = s.spawn(move || {
                chat(at, i, begin, &|| {
                    // A test that has ended hears nothing more.
                    let _heard = tell.send(());
                })
            });
            match begin.each {
                StartsAfter::Nothing => {}
                StartsAfter::Ms(ms) => std::thread::sleep(Duration::from_millis(ms)),
                // A client that is gone tells nothing more.
                StartsAfter::ItsAnswer => {
                    let _answered = told.recv();
                }
            }
            one
        };
        let sent: Vec<_> = (0..clients).map(start).collect();
        sent.into_iter()
            .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
            .collect()
    });
    nobody_for_a_while();
    let (said, code, written) = running.ended()?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    // Before the log is judged: what became of each client, for a server that stopped leaves a log
    // with holes, and that would hide it.
    if code != Some(0) || all.iter().any(Result::is_err) {
        let of_each = all
            .iter()
            .enumerate()
            .map(|(i, one)| format!("client {i}: {one:?}"))
            .collect::<Vec<_>>();
        let kernels = written.lines().filter(|l| l.starts_with("fake kernel "));
        kernels.take(4).for_each(|why| println!("{why}"));
        println!(
            "the server ended with {code:?}: {:?}; {}; {counts}",
            said.last(),
            of_each.join("; ")
        );
    }
    let each = questions(&written, begin.leaves)?;
    let (requests, rows) = (
        each.iter().filter(|q| q.kept > 0).count(),
        each.iter().map(|q| q.kept).sum::<u64>(),
    );
    let records = written.lines().filter(|l| l.starts_with("REC ")).count();
    let asked = clients * TURNS;
    println!(
        "chats, {args:?}, {begin:?}: {asked} questions in {records} records; {requests} went on behind {rows} kept rows; ready after {ready} s, closed after {} s; {counts}",
        begun.elapsed().as_secs()
    );
    let of_each: Vec<String> = each
        .iter()
        .map(|q| format!("{}:{}:{}", q.tokens, q.kept, q.steps))
        .collect();
    println!(
        "chats, {args:?}, {begin:?}: of each question its tokens, those kept, the steps to its first token: {}",
        of_each.join(" ")
    );
    look(&written, counts)?;
    all.into_iter().collect::<Result<(), Error>>()?;
    assert_eq!(code, Some(0), "{said:#?}");
    assert!(
        counts.split(' ').any(|c| c == "requests_unserved=0"),
        "not requests_unserved=0: {counts}"
    );
    assert!(
        none_refused(counts, "records_refused"),
        "a batch was refused: {counts}"
    );
    // A server whose rule judges draft tokens prepares nothing before they are judged, whoever
    // proposes them.
    if count(counts, "passes_sent") == Some(0) && !from_the_text {
        let (closed, early) = written_early(counts);
        println!("{closed} of the {early} records that were prepared during a step were written before its end");
        assert!(
            closed > 0 && closed * 100 >= early * 95,
            "{closed} of {early}: {counts}"
        );
    }
    let missed: Vec<u64> = each
        .iter()
        .filter(|q| q.kept == 0)
        .map(|q| q.tokens)
        .collect();
    let (on, may) = go_on_or_may(begin, page);
    let times = |all: &[u64], tokens: u64| all.iter().filter(|w| **w == tokens).count();
    // Two questions may have as many tokens. With more clients the states after all their questions
    // may not find a place.
    let lost: Vec<u64> = on
        .iter()
        .copied()
        .filter(|w| times(&missed, *w) > times(&may, *w))
        .collect();
    assert!(
        !shares || clients > CLIENTS || lost.is_empty(),
        "of the questions with a page of their own, those of {lost:?} tokens found nothing; {missed:?} of all"
    );
    assert!(
        shares || requests == 0,
        "{requests} questions went on, though nothing is kept"
    );
    assert!(
        rows > 0 || !shares || !finds,
        "no question went on behind kept rows"
    );
    Ok(())
}

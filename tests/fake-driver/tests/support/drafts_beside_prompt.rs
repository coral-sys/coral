//! **Draft tokens beside a prompt** ([`beside`]): while some clients write, others come with long
//! prompts, and a step that has a piece of a prompt has the writers' draft tokens too.
//!
//! Every client's words are known before it asks (`token_of_place.rs`): they are those of the same
//! server without draft tokens, and of one without the host's memory. So a wrong word is seen by
//! its client. What no client sees is asked of the server's record log by [`judged`], step by step:
//! - a writer beside a prompt's piece tries three draft tokens, or as many as it still wants words
//!   behind the next one ([`NOBODY`], [`FEWER`]);
//! - so it does in the step behind such a one, and in the first step behind its own prompt
//!   ([`AFTER_PROMPT`]);
//! - one whose step begins a page tries none, for the drafter was not told the token there;
//! - behind a step of answers in which nobody had a draft token it may try one alone: that step can
//!   run as a plan of one row a request, behind which the drafter proposes one ([`ELSEWHERE`] if it
//!   tries none);
//! - so one whose last draft token would stand at a page's last place leaves that one out, and has
//!   draft tokens again in its next step ([`LAST_PLACE`]);
//! - a writer may have fewer where the server counts that a draft token found no place for the
//!   state behind it, or that its request lacked the page that it reaches into, or that the drafter
//!   was not asked for want of that page, and only so often;
//! - a prompt that has begun has a row in each step, but in the answers' turn: this target gives
//!   steps of answers alone as much time as the last piece of a prompt took, while no more prompts
//!   wait than clients write ([`STILL`]);
//! - such a turn comes to an end by itself: a prompt is read again although no more wait than write
//!   ([`ENDLESS`]);
//! - each request has as many words as it asked for, by the draft tokens that stay, no more and no
//!   fewer ([`WORDS`]).
//!
//! And of the card's memory (`states_followed.rs`): each state is one of its own chat's tokens,
//! whether a draft token or a piece left it, and the drafter read its own chat's rows alone.
//!
//! What it does not show: that a kernel computes a word, how many draft tokens a real network gets
//! right, and any time. So it hears a turn that never ends, but not one that is too long; the
//! scheduler's own test does, by a clock of its own (`answers_get_as_much_time_as_reading`).
use crate::chats_again::{answered, body, count, over_four, questions, rows_of_answers};
use crate::kept_places::{NONE, OPTION, ROWS};
use crate::own_server::{command, listening};
use crate::sampler::{right, said_right, tokens, HOW, KINDS, NOBODYS};
use crate::states_followed::{by_store, keeps, looked_at, STATES};
use crate::WITH_TEXT;
use std::collections::BTreeMap;
use std::io::{Error, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[path = "keeps_first.rs"]
pub mod keeps_first;

/// The longest step of the target.
const LONGEST: u64 = 16_384;
/// The most draft tokens of a request.
const MAX_DRAFT_TOKENS: u64 = 3;
/// A piece of so many rows or fewer has as many as a writer with its draft tokens.
const FEW: u64 = MAX_DRAFT_TOKENS + 1;

/// The names of what can be wrong.
pub const NEVER: &str = "no step had a prompt beside one that writes: the load asked nothing";
pub const NOBODY: &str = "no draft token beside a prompt";
pub const FEWER: &str = "fewer draft tokens beside a prompt than a writer wants";
pub const AFTER_PROMPT: &str = "fewer draft tokens in the step after one with a prompt";
pub const ELSEWHERE: &str = "fewer draft tokens in a step that no prompt is near";
pub const LAST_PLACE: &str = "a draft token at the last place of a page";
pub const STILL: &str =
    "a prompt that had begun stood still though more prompts waited than clients wrote";
pub const ENDLESS: &str =
    "no turn of the answers ended before more prompts waited than clients wrote";
const NEW_PAGE: &str = "draft tokens in the first step of a page";
pub const WORDS: &str = "a request has other than the words that it asked for";
const NOT_ITS_OWN: &str = "the drafter read a row that is not its chat's";

/// Of each prompt, by how many words it has, of which load it is and how many words it asks for.
/// `None`: the log does not say how many it gets, since its client leaves, or since some of its
/// draft tokens are made from rows that are not its own.
type Asked = BTreeMap<u64, (usize, Option<u64>)>;

/// What the steps of one load did.
#[derive(Clone, Debug, Default)]
pub struct Beside {
    records: u64,
    /// The steps with a prompt beside writers, and those of them whose prompt begins with a few
    /// words alone.
    beside: u64,
    few: u64,
    /// In all of them: the prompts' rows, the writers, the draft tokens that they tried and those
    /// that they wanted, and the words that came of them.
    rows: u64,
    writers: u64,
    tried: u64,
    wanted: u64,
    tokens: u64,
    /// The most rows of such a step, and the pieces of at most [`FEW`] rows behind a state.
    most: u64,
    tails: u64,
    /// The writers with fewer draft tokens than they wanted: beside a prompt, in the step behind
    /// one, and elsewhere.
    fewer: u64,
    after_prompt: u64,
    elsewhere: u64,
    /// The steps in which a prompt that had begun had no row: in the answers' turn, and when it was
    /// not theirs.
    turns: u64,
    still: u64,
    /// The turns behind which a prompt was read though no more prompts waited than clients wrote:
    /// only the turn's length ends one so.
    ended: u64,
}

/// A request as the log says it so far.
#[derive(Default)]
struct Request {
    prompt: u64,
    had: u64,
    /// Its prompt has begun, and is over.
    begun: bool,
    over: bool,
    /// Its last step had a prompt.
    near: bool,
    /// Its last step was one of answers alone, with no draft token of anybody.
    bare: bool,
    /// The line of the log that says that it came, and the last record that it had a row in.
    came: usize,
    last: u64,
}

/// The steps in the record log `written` of a server whose draft tokens are of kind `kind`, by
/// load, and all that is wrong in them.
pub fn judged(
    written: &str,
    asked: &Asked,
    loads: usize,
    kind: usize,
) -> Result<(Vec<Beside>, Vec<String>), Error> {
    let not = |line: &str| Error::other(format!("not a line of a record log: {line}"));
    let mut all = vec![Beside::default(); loads];
    let (mut of, mut wrong): (BTreeMap<&str, Request>, Vec<String>) = (BTreeMap::new(), vec![]);
    // The line of a record may come before that of a request in it.
    for (came, line) in written
        .lines()
        .enumerate()
        .filter(|(_, l)| l.starts_with("REQ "))
    {
        let mut parts = line.split(' ').skip(1);
        let (id, prompt) = parts.next().zip(parts.nth(1)).ok_or_else(|| not(line))?;
        of.insert(
            id,
            Request {
                prompt: prompt.parse().map_err(|_| not(line))?,
                came,
                ..Default::default()
            },
        );
    }
    // Whether the last record of each load was one of the answers' turn.
    let mut turn = vec![false; loads];
    // The records so far, and the line of the one before.
    let (mut records, mut before) = (0, 0);
    for (at_line, line) in written
        .lines()
        .enumerate()
        .filter(|(_, l)| l.starts_with("REC "))
    {
        let known = std::mem::replace(&mut before, at_line);
        records += 1;
        // Of each row whose it is, the first of the prompt's words in it, if it has some, and its
        // steps.
        let mut rows = vec![];
        for row in line.split(' ').skip(3) {
            let [id, from, steps] = row.split(':').collect::<Vec<_>>()[..] else {
                return Err(not(line));
            };
            rows.push((
                id,
                from.parse::<u64>().ok(),
                steps.parse::<u64>().map_err(|_| not(line))?,
            ));
        }
        let Some((id, ..)) = rows.first() else {
            continue;
        };
        let first = of.get(id).ok_or_else(|| not(line))?;
        let (load, _) = *asked.get(&first.prompt).ok_or_else(|| not(line))?;
        let s = all.get_mut(load).ok_or_else(|| not(line))?;
        s.records += 1;
        let (prompts, writers): (Vec<_>, Vec<_>) =
            rows.iter().partition(|(_, from, _)| from.is_some());
        let near = !prompts.is_empty();
        let bare = !near && rows.iter().all(|r| r.2 == 1);
        let few = prompts
            .iter()
            .any(|(_, from, steps)| *from == Some(0) && *steps <= FEW);
        let beside = near && !writers.is_empty();
        let own = |r: &Request| {
            asked
                .get(&r.prompt)
                .is_some_and(|(l, more)| *l == load && more.is_some())
        };
        // All that are still to be read are counted here, also who has not come yet and whose
        // client is gone (the server counts that one until it hears of it), and of the writers only
        // those of this record: so a turn that ended since more waited than wrote is not taken for
        // one that ended by itself.
        let last_was_turn = std::mem::replace(&mut turn[load], false);
        if last_was_turn && near {
            let of_load =
                |r: &&Request| !r.over && asked.get(&r.prompt).is_some_and(|(l, _)| *l == load);
            s.ended += u64::from(of.values().filter(of_load).count() <= writers.len());
        }
        if beside {
            let total: u64 = rows.iter().map(|r| r.2).sum();
            s.beside += 1;
            s.few += u64::from(few);
            s.most = s.most.max(total);
            s.tails += prompts
                .iter()
                .filter(|(_, from, n)| from.is_some_and(|from| from > 0) && *n <= FEW)
                .count() as u64;
            s.rows += prompts.iter().map(|r| r.2).sum::<u64>();
        } else if !near {
            // One whose client is gone may stand for ever.
            let stands = of.values().any(|r| own(r) && r.begun && !r.over);
            // The server knew of a prompt whose line stands before the last record's. Who wrote in
            // one of the last two records may have had its last word on the way as this one was
            // made: it counts as one who writes.
            let waiting = of
                .values()
                .filter(|r| own(r) && !r.over && r.came < known)
                .count();
            let here = |id: &str| writers.iter().any(|w| w.0 == id);
            let writing = of
                .iter()
                .filter(|(id, r)| here(id) || r.over && r.last + 2 >= records)
                .count();
            turn[load] = stands && waiting <= writing;
            s.turns += u64::from(turn[load]);
            s.still += u64::from(stands && waiting > writing);
        }
        for (id, from, steps) in rows {
            let r = of.get_mut(id).ok_or_else(|| not(line))?;
            let (_, more) = *asked.get(&r.prompt).ok_or_else(|| not(line))?;
            if let Some(from) = from {
                (r.begun, r.over) = (true, from + steps == r.prompt);
                r.had += u64::from(r.over);
            } else {
                // The place of its first step, which takes in the last token delivered. Draft token
                // `j` stands behind place `at + j - 1`.
                let (tries, at) = (steps - 1, r.prompt - 1 + r.had);
                let stay = (1..steps).take_while(|j| right(at + j - 1, kind)).count() as u64;
                // The row before it stood at the last place of a page: the drafter took no token of
                // its behind it, so it proposed nothing.
                let new_page = at % ROWS as u64 == 0;
                if new_page && tries > 0 {
                    wrong.push(format!("load {load}: {tries} {NEW_PAGE}, at place {at}"));
                }
                let wants = more.map_or(tries, |more| {
                    more.saturating_sub(r.had + 1).min(MAX_DRAFT_TOKENS)
                });
                let wants = if new_page { 0 } else { wants };
                let wants = if r.bare { wants.min(1) } else { wants };
                // Whether the last of so many would stand at a page's last place.
                let ends_page = |n: u64| n > 0 && (at + n + 1) % ROWS as u64 == 0;
                if ends_page(tries) {
                    wrong.push(format!(
                        "load {load}: {LAST_PLACE}: the last of {tries} behind place {at}"
                    ));
                }
                let wants = wants - u64::from(ends_page(wants));
                let lacks = u64::from(tries < wants);
                if beside {
                    (s.writers, s.tried, s.wanted) =
                        (s.writers + 1, s.tried + tries, s.wanted + wants);
                    (s.tokens, s.fewer) = (s.tokens + 1 + stay, s.fewer + lacks);
                } else if !beside && r.near {
                    s.after_prompt += lacks;
                } else if !beside {
                    s.elsewhere += lacks;
                }
                r.had += 1 + stay;
            }
            (r.near, r.bare, r.last) = (near, bare, records);
        }
    }
    for (load, s) in all.iter().enumerate() {
        let mut say = |bad: bool, what: &str| {
            if bad {
                wrong.push(format!("load {load}: {what}: {s:?}"));
            }
        };
        say(s.beside == 0, NEVER);
        say(s.wanted > 0 && s.tried == 0, NOBODY);
        say(s.tried > 0 && s.fewer > 0, FEWER);
        say(s.after_prompt > 0, AFTER_PROMPT);
        say(s.elsewhere > 0, ELSEWHERE);
        say(s.still > 0, STILL);
    }
    // A slow host may give a single turn so much time that its writers end in it. That none of all
    // loads ends is no accident.
    let turns: u64 = all.iter().map(|s| s.turns).sum();
    if turns > 0 && all.iter().all(|s| s.ended == 0) {
        wrong.push(format!("{ENDLESS}: {turns} steps of such turns"));
    }
    for (id, r) in &of {
        let (load, more) = *asked.get(&r.prompt).ok_or_else(|| not(id))?;
        if more.is_some_and(|more| more != r.had) {
            wrong.push(format!(
                "load {load}: {WORDS}: a prompt of {} words has {}, and asked for {more:?}",
                r.prompt, r.had
            ));
        }
    }
    Ok((all, wrong))
}

/// The writers of each load of [`beside`].
const WRITERS: [u64; 4] = [1, 2, 8, 28];
/// The words of the prompts that come while they write, those of the first load: a word more in
/// each later one. The last has a few words alone.
const READERS: [u64; 7] = [30_000, 2_500, 300, 9_000, 5_000, 2_060, 1];
/// The words that each of those asks for.
const SHORT: u64 = 13;

/// The writers of load `load`: how many words the prompt of each has, and how many it asks for, so
/// that they end at every place of a step.
fn writers(load: usize, n: u64) -> Vec<(u64, u64)> {
    (0..n)
        .map(|i| (11 + 40 * load as u64 + i, 180 + 5 * i))
        .collect()
}
fn readers(load: usize) -> Vec<(u64, u64)> {
    READERS
        .iter()
        .map(|tokens| (tokens + load as u64, SHORT))
        .collect()
}

/// A text of its own for each number of words.
fn prompt(n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| 1 + (n * 131 + k * 7 + k * k % 97) % 800)
        .collect()
}

/// All words that the model takes in of a chat whose question was `asked`: that one, and the answer
/// but for its last word.
fn text(mut asked: Vec<u64>, more: u64) -> Vec<i32> {
    let answer = tokens(&asked, more);
    asked.extend(answer);
    asked.pop();
    asked
        .into_iter()
        .filter_map(|w| i32::try_from(w).ok())
        .collect()
}

/// The steps so far, as the server names them.
const SENT: &str = "coral:records_sent{";

/// One server.
struct Server<'a> {
    at: &'a str,
    /// Behind how many of its words the farthest prompt was read.
    farthest: &'a AtomicU64,
}

impl Server<'_> {
    /// Asks for words behind `prompt`, and is gone once a part of it was read, by the server's own
    /// record log: no other prompt has more than `others` words, so a row behind so many is of this
    /// one.
    fn left(&self, prompt: &[u64], others: u64) -> Result<Vec<u64>, Error> {
        let body = body(prompt, SHORT, 3);
        let mut to = TcpStream::connect(self.at)?;
        let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nConnection: close";
        write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
        self.until(|s| s.farthest.load(Ordering::Relaxed) > others);
        Ok(vec![])
    }

    /// Waits until `there` holds, a minute at the most.
    fn until(&self, there: impl Fn(&Self) -> bool) {
        let begun = Instant::now();
        while !there(self) && begun.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The number that the server says behind `name`. `None`: it does not say so.
    fn said(&self, name: &str) -> Option<usize> {
        let (mut to, mut got) = (TcpStream::connect(self.at).ok()?, String::new());
        to.write_all(b"GET /metrics HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n")
            .ok()?;
        to.read_to_string(&mut got).ok()?;
        got.lines()
            .find(|l| l.starts_with(name))?
            .split_once("} ")?
            .1
            .parse()
            .ok()
    }

    /// The questions of `write` at once, and once these have written for three steps those of
    /// `read`: each has the words of the model.
    fn load(
        &self,
        write: &[Vec<u64>],
        more: &[u64],
        read: &[Vec<u64>],
        leaves: Option<&[u64]>,
    ) -> Result<(), Error> {
        let from = self.said(SENT).unwrap_or(0);
        std::thread::scope(|s| {
            let first: Vec<_> = write
                .iter()
                .zip(more)
                .map(|(p, more)| s.spawn(move || answered(self.at, p, *more)))
                .collect();
            // The writers' own prompts are over in one step; a client that is done by now was
            // refused, and says so below.
            self.until(|s| {
                s.said(SENT).is_some_and(|n| n >= from + 4) || first.iter().any(|t| t.is_finished())
            });
            let others = read.iter().map(|p| p.len() as u64).max().unwrap_or(0);
            let gone = leaves.map(|p| s.spawn(move || self.left(p, others)));
            let then: Vec<_> = read
                .iter()
                .map(|p| s.spawn(move || answered(self.at, p, SHORT)))
                .collect();
            let all = first.into_iter().chain(gone).chain(then);
            all.map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a panic")))
                    .map(|_| ())
            })
            .collect::<Vec<_>>()
        })
        .into_iter()
        .collect()
    }
}

/// All that `counts` says under `name`: one number, or one for each reason. `None`: it does not say
/// it.
fn whole(counts: &str, name: &str) -> Option<u64> {
    let mut found = None;
    for (at, _) in counts
        .match_indices(name)
        .filter(|(at, _)| counts[..*at].ends_with(' '))
    {
        let rest = &counts[at + name.len()..];
        // A reason may have blanks in it.
        let rest = rest
            .strip_prefix('[')
            .and_then(|r| r.split_once(']'))
            .map_or(rest, |(_, r)| r);
        let number = rest
            .strip_prefix('=')
            .and_then(|r| r.split(' ').next()?.parse::<u64>().ok());
        found = Some(found.unwrap_or(0) + number?);
    }
    found
}

/// What is refused in `counts` though nothing may be. **A client that leaves between the look at
/// the clients and the record behind it costs that record**, which goes again without it: that is
/// no fault, and `leave` clients cost as many at the most.
fn refused(counts: &str, leave: u64) -> Option<String> {
    let of = |name: &str| whole(counts, name);
    let by_leaving = of("records_refused")
        .zip(of("batches_retried_without_drafts"))
        .map(|(a, b)| a + b);
    if by_leaving.is_none_or(|n| n > leave) {
        return Some(format!(
            "records refused or without their guesses: {by_leaving:?}, and {leave} clients left"
        ));
    }
    let none = ["passes_refused", "requests_unserved"]
        .into_iter()
        .find(|name| of(name) != Some(0))?;
    Some(format!("not {none}=0"))
}

/// What the server with the program's words `args` wrote, and its counts, once `asks` has asked it
/// what it wants. It ended by itself, and refused nothing but what the `leave` clients that left
/// cost it.
fn served(
    args: &[&str],
    leave: u64,
    asks: &dyn Fn(&Server<'_>) -> Result<(), Error>,
) -> Result<(String, String, Result<(), Error>), Error> {
    let mut c = command(args)?;
    c.env("CORAL_HOST_STEP_US", "3000");
    let running = listening(c)?;
    let asked = asks(&Server {
        at: &running.at,
        farthest: &running.farthest,
    });
    let (said, code, written) = running.ended()?;
    if let Some(folder) = std::env::var_os("CORAL_BESIDE_SAID") {
        std::fs::write(
            std::path::Path::new(&folder).join(format!("beside{}", args.join("-"))),
            &written,
        )?;
    }
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    println!("beside, {args:?}: exit {code:?}: {counts}");
    if let Some(why) = refused(counts, leave) {
        return Err(Error::other(format!(
            "{why}: {counts}; the clients: {asked:?}"
        )));
    }
    if code != Some(0) {
        return Err(Error::other(format!("exit {code:?}: {said:#?}")));
    }
    Ok((written, counts.clone(), asked))
}

/// By the server's own count: the steps that found too few free pages, the draft tokens that stayed
/// out of a step, since the states behind them found no place or since their request lacked a page,
/// and how often the drafter was not asked for a request that lacked one.
fn short_of(counts: &str) -> [u64; 4] {
    [
        "records_short_of_pages",
        "draft_tokens_without_state_slot",
        "draft_tokens_without_page",
        "draft_requests_without_page",
    ]
    .map(|name| count(counts, name).unwrap_or(0) as u64)
}

/// What run `name` wrote: the judge's word, the clients', and that of the states of `texts`, if
/// they are asked for.
fn looked(
    name: &str,
    (written, clients): (&str, Result<(), Error>),
    (asked, loads, kind): (&Asked, usize, usize),
    [short, without_place, without_page, not_asked]: [u64; 4],
    (texts, came_back, by_worth): (Option<&[Vec<i32>]>, bool, bool),
) -> Result<(), Error> {
    let (all, mut wrong) = judged(written, asked, loads, kind)?;
    // What comes before the writers has nobody that writes beside a prompt.
    if loads == 2 {
        wrong.retain(|l| !l.starts_with(&format!("load 0: {NEVER}")));
    }
    // A prompt for whose piece no page is free waits a step, and each such step is counted by the
    // server. Without one of those none may wait.
    let sum = |of: fn(&Beside) -> u64| all.iter().map(of).sum::<u64>();
    let still = sum(|s| s.still);
    println!(
        "BESIDE {name}: {} steps of the answers' turns, {} turns ended by themselves",
        sum(|s| s.turns),
        sum(|s| s.ended)
    );
    if still > 0 {
        println!("BESIDE {name}: a prompt waited in {still} steps that were not the answers' turn, and {short} steps were short of pages");
    }
    if still <= short {
        wrong.retain(|l| !l.contains(STILL));
    }
    // So with a writer that has fewer draft tokens than it wanted: each such one is counted by the
    // server.
    let fewer: u64 = all
        .iter()
        .map(|s| s.fewer + s.after_prompt + s.elsewhere)
        .sum();
    println!("BESIDE {name}: {fewer} writers had fewer draft tokens than they wanted, {without_place} draft tokens found no place for a state, {without_page} no page, and {not_asked} times the drafter was not asked for want of one");
    if fewer <= without_place + without_page + not_asked {
        wrong.retain(|l| {
            ![FEWER, AFTER_PROMPT, ELSEWHERE]
                .iter()
                .any(|what| l.contains(what))
        });
    }
    // A server that takes a request's own text too takes each draft token by what it is worth, and
    // the text gives some where the drafter gives none.
    if by_worth {
        wrong.retain(|l| {
            ![FEWER, AFTER_PROMPT, ELSEWHERE, NEW_PAGE]
                .iter()
                .any(|what| l.contains(what))
        });
    }
    for (load, s) in all.iter().enumerate() {
        let a = |x: u64, of: u64| x as f64 / of.max(1) as f64;
        let steps = s.beside;
        println!(
            "BESIDE {name}, load {load}: {steps} of {} steps had a prompt beside writers: {:.0} rows of it a step, {:.1} writers, each {:.2} guesses of {:.2} wanted, {:.2} words; {s:?}",
            s.records,
            a(s.rows, steps),
            a(s.writers, steps),
            a(s.tried, s.writers),
            a(s.wanted, s.writers),
            a(s.tokens, s.writers)
        );
    }
    if let Err(why) = clients {
        wrong.insert(0, format!("a client: {why}"));
    }
    wrong.extend(
        written
            .lines()
            .find(|l| l.starts_with(NOBODYS) || l.starts_with("FAULT "))
            .map(str::to_string),
    );
    let looks: Vec<&str> = written
        .lines()
        .filter(|l| l.starts_with("DRAFTS "))
        .collect();
    // `DRAFTS <request> <rows> <came back> <its own> <first> <its own from>`: the network's rows do
    // not follow a page to the host's memory, so behind a chat that came back the pass begins
    // behind them.
    let word = |l: &str, i: usize| l.split(' ').nth(i).map(str::to_string);
    let bad: Vec<&&str> = looks
        .iter()
        .filter(|l| word(l, 4).as_deref() != Some("1"))
        .take(3)
        .collect();
    let hides = |l: &&&str| {
        word(l, 3).as_deref() == Some("1") && word(l, 5).is_some_and(|from| from != "0")
    };
    if came_back && !looks.iter().any(|l| hides(&l)) {
        wrong.push("no pass left out the rows of a page that came back without them".to_string());
    }
    println!(
        "BESIDE {name}: the network looked {} times, at rows of others: {bad:?}",
        looks.len()
    );
    if looks.is_empty() || !bad.is_empty() {
        wrong.push(format!("{NOT_ITS_OWN}: {} looks, {bad:?}", looks.len()));
    }
    match keeps::judged(written) {
        Ok(did) => println!("BESIDE {name}: the network's passes: {did:?}"),
        Err(why) => wrong.push(format!("the network's passes: {why}")),
    }
    if let Some(texts) = texts {
        let stores = by_store(written, STATES);
        if stores.is_empty() {
            wrong.push("no state was counted".to_string());
        }
        for said in stores.values() {
            match looked_at(said, STATES, texts) {
                Ok(seen) => println!("BESIDE {name}: each state is of its own chat: {seen:?}"),
                Err(why) => wrong.push(format!("a state: {why}")),
            }
        }
    }
    let turned: Vec<&str> = written
        .lines()
        .filter(|l| l.starts_with("PLACE "))
        .take(3)
        .collect();
    if !turned.is_empty() {
        wrong.push(format!("rows at another place: {turned:?}"));
    }
    if wrong.is_empty() {
        return Ok(());
    }
    Err(Error::other(wrong.join("\n    ")))
}

/// **Prompts of 1 to 30,000 words come while 1, 2, 8 and 28 clients write**, with draft tokens of
/// kind `kind`, all in one server, one load behind the other. `most`: the longest step while
/// somebody writes, by a policy that has one in the place of the target's.
pub fn beside(kind: usize, most: Option<u64>) -> Result<(), Error> {
    beside_of(kind, most, &[])
}

/// [`beside`] **with up to nine rows of a request in a step**: the prompt of each that writes says
/// its answer before it is given, so its own text gives draft tokens behind the drafter's three.
/// All of them are right, so every word is counted. Some step had more than four rows of an answer
/// beside a prompt.
pub fn beside_with_nine_rows(most: Option<u64>) -> Result<(), Error> {
    beside_of(0, most, &WITH_TEXT)
}

/// `text`: the program's words for draft tokens of the request's own text, or none.
fn beside_of(kind: usize, most: Option<u64>, text_too: &[&str]) -> Result<(), Error> {
    // A few words more than its answer, so that no other prompt has as many words.
    let says = |more: u64| if text_too.is_empty() { 0 } else { more + 3 };
    let of: Vec<_> = WRITERS
        .iter()
        .enumerate()
        .map(|(load, n)| {
            let w: Vec<_> = writers(load, *n)
                .into_iter()
                .map(|(tokens, more)| (tokens + says(more), more))
                .collect();
            (w, readers(load))
        })
        .collect();
    let writes = |(tokens, more): (u64, u64)| {
        let mut asks = prompt(tokens - says(more));
        asks.extend(said_right(tokens - 1, says(more)));
        asks
    };
    let every = || {
        of.iter()
            .enumerate()
            .flat_map(|(load, (w, r))| w.iter().chain(r).map(move |x| (load, *x)))
    };
    let asked: Asked = every()
        .map(|(load, (tokens, more))| (tokens, (load, Some(more))))
        .collect();
    assert_eq!(
        asked.len(),
        every().count(),
        "a prompt is known by how many words it has"
    );
    let texts: Vec<_> = of
        .iter()
        .flat_map(|(w, r)| {
            let wrote = w.iter().map(|x| text(writes(*x), x.1));
            wrote.chain(r.iter().map(|(tokens, more)| text(prompt(*tokens), *more)))
        })
        .collect();
    let bound = most.map_or(String::new(), |most| most.to_string());
    let mut args = vec![OPTION, NONE, HOW, KINDS[kind]];
    if most.is_some() {
        args.extend(["--most-beside-answers", &bound[..]]);
    }
    args.extend(text_too);
    let (written, counts, clients) = served(&args, 0, &|server| {
        of.iter().try_for_each(|(w, r)| {
            let (p, more): (Vec<_>, Vec<_>) = w.iter().map(|x| (writes(*x), x.1)).unzip();
            server.load(
                &p,
                &more,
                &r.iter()
                    .map(|(tokens, _)| prompt(*tokens))
                    .collect::<Vec<_>>(),
                None,
            )
        })
    })?;
    looked(
        KINDS[kind],
        (&written, clients),
        (&asked, WRITERS.len(), kind),
        short_of(&counts),
        (Some(&texts), false, !text_too.is_empty()),
    )?;
    let rows = rows_of_answers(&written)?;
    let [more_beside, _] = over_four(&rows);
    println!(
        "BESIDE {}: the rows of an answer in a step, beside a prompt and alone: {rows:?}",
        KINDS[kind]
    );
    if (more_beside > 0) == text_too.is_empty() {
        return Err(Error::other(format!(
            "{more_beside} times more than {FEW} rows of an answer beside a prompt, with the words {text_too:?}"
        )));
    }
    // Then the longest step beside a writer, and that in each load a prompt of a few words began
    // beside one.
    let (all, _) = judged(&written, &asked, WRITERS.len(), kind)?;
    // A step comes near the bound, and none goes over it.
    let rows = all.iter().map(|s| s.most).max().unwrap_or(0);
    println!(
        "BESIDE {}: at most {rows} rows in a step beside a writer, bound {most:?}",
        KINDS[kind]
    );
    let bound = most.unwrap_or(LONGEST);
    if rows > bound || rows * 2 <= bound {
        return Err(Error::other(format!(
            "{rows} rows at the most in a step beside a writer, and the bound is {bound}"
        )));
    }
    match all.iter().position(|s| s.few == 0) {
        Some(load) => Err(Error::other(format!(
            "load {load}: no prompt of at most {FEW} words began beside a writer"
        ))),
        None => Ok(()),
    }
}

/// **A client leaves while its prompt is read beside eight that write**: a part of it was read, and
/// not all. They have their words and their draft tokens, and so has who comes behind it.
pub fn one_leaves() -> Result<(), Error> {
    const LEAVES: u64 = 240_000;
    let (w, r) = (writers(0, 8), readers(0));
    let mut asked: Asked = w
        .iter()
        .chain(&r)
        .map(|(tokens, more)| (*tokens, (0, Some(*more))))
        .collect();
    asked.insert(LEAVES, (0, None));
    let (written, counts, clients) = served(&[OPTION, NONE, HOW, KINDS[1]], 1, &|server| {
        let (p, more): (Vec<_>, Vec<_>) = w
            .iter()
            .map(|(tokens, more)| (prompt(*tokens), *more))
            .unzip();
        let read: Vec<_> = r.iter().map(|(tokens, _)| prompt(*tokens)).collect();
        server.load(&p, &more, &read, Some(&prompt(LEAVES)))
    })?;
    looked(
        "one leaves",
        (&written, clients),
        (&asked, 1, 1),
        short_of(&counts),
        (None, false, false),
    )?;
    let its = format!(" {LEAVES}");
    let id = written
        .lines()
        .filter(|l| l.starts_with("REQ ") && l.ends_with(&its))
        .find_map(|l| l.split(' ').nth(1));
    let id = id.ok_or(Error::other("the client that leaves never came"))?;
    let rows = written
        .lines()
        .filter(|l| l.starts_with("REC "))
        .flat_map(|l| l.split(' ').skip(3));
    let its = rows.filter_map(|row| row.strip_prefix(id)?.strip_prefix(':')?.split_once(':'));
    let read: u64 = its.filter_map(|(_, n)| n.parse::<u64>().ok()).sum();
    println!("BESIDE one leaves: {read} of its {LEAVES} words were read when it left");
    if read == 0 || read >= LEAVES {
        return Err(Error::other(format!(
            "it did not leave while its prompt was read: {read} of {LEAVES} words"
        )));
    }
    Ok(())
}

/// **Chats come back from the host's memory with a long question while eight others write.** They
/// go on from where they were kept, and their pieces have the writers' draft tokens beside them.
pub fn from_the_host() -> Result<(), Error> {
    const NAME: &str = "from the host's memory";
    const PAGE: u64 = ROWS as u64;
    const KEPT: u64 = 17 * PAGE;
    const TRANSFERS: [&str; 4] = [
        "cache_pages_to_host",
        "cache_pages_from_host",
        "cache_states_to_host",
        "cache_states_from_host",
    ];
    // Four chats that rest, and what drives them off the card: more pages than it has.
    let rest: Vec<u64> = (0..4).map(|i| KEPT + 10 + i).collect();
    let fill: Vec<u64> = (0..6).map(|i| 6_000 + i).collect();
    let w = writers(0, 8);
    let again: Vec<Vec<u64>> = rest
        .iter()
        .map(|n| {
            let mut all = prompt(*n);
            all.extend(tokens(&all, SHORT));
            all.extend(prompt(3_000 + n));
            all
        })
        .collect();
    // Four more, that come back with 1 to 4 words behind the whole pages that were kept of them.
    let whole = |i: u64| KEPT + (1 + i) * PAGE;
    let ends: Vec<u64> = (0..4).map(|i| whole(i) + 30).collect();
    // They say the words of the first time again: the network's row of a page's last place is made
    // of the word behind it, so a chat that goes on with another one there finds that one row not
    // its own.
    let few: Vec<Vec<u64>> = (0..4)
        .map(|i| {
            prompt(whole(i) + 30)
                .into_iter()
                .zip(0..=whole(i) + i)
                .map(|(w, _)| w)
                .collect()
        })
        .collect();
    // Load 0 is what comes before. No two chats have as many words.
    let mut asked: Asked = rest
        .iter()
        .chain(&ends)
        .chain(&fill)
        .map(|n| (*n, (0, Some(SHORT))))
        .collect();
    asked.extend(w.iter().map(|(tokens, more)| (*tokens, (1, Some(*more)))));
    let back = [again, few].concat();
    // Each client counts its own words; the log cannot, for it does not say which draft tokens of a
    // chat that came back are wrong.
    asked.extend(back.iter().map(|p| (p.len() as u64, (1, None))));
    assert_eq!(
        asked.len(),
        rest.len() + ends.len() + fill.len() + w.len() + back.len()
    );
    let mut texts: Vec<_> = fill
        .iter()
        .chain(&rest)
        .chain(&ends)
        .map(|n| text(prompt(*n), SHORT))
        .collect();
    texts.extend(w.iter().map(|(tokens, more)| text(prompt(*tokens), *more)));
    texts.extend(back.iter().map(|p| text(p.clone(), SHORT)));
    let args = [
        OPTION,
        NONE,
        HOW,
        KINDS[1],
        "--pages",
        "500",
        "--host-cache-pages",
        "1024",
        "--offload-free-divisor",
        "0",
    ];
    let (written, counts, clients) = served(&args, 0, &|server| {
        for n in rest.iter().chain(&ends).chain(&fill) {
            answered(server.at, &prompt(*n), SHORT)?;
        }
        let (p, more): (Vec<_>, Vec<_>) = w
            .iter()
            .map(|(tokens, more)| (prompt(*tokens), *more))
            .unzip();
        server.load(&p, &more, &back, None)
    })?;
    let transfers = TRANSFERS.map(|name| count(&counts, name).unwrap_or(0));
    println!("BESIDE {NAME}: {TRANSFERS:?}: {transfers:?}");
    if transfers.contains(&0) {
        return Err(Error::other(format!(
            "no chat went out to the host's memory and came back: {transfers:?}"
        )));
    }
    let all = questions(&written, true)?;
    let kept: Vec<Option<u64>> = back
        .iter()
        .map(|p| {
            all.iter()
                .find(|q| q.tokens == p.len() as u64)
                .map(|q| q.kept)
        })
        .collect();
    println!("BESIDE {NAME}: the chats that came back went on behind {kept:?} words");
    let long = kept.iter().take(4).all(|k| k.is_some_and(|k| k >= KEPT));
    if !long
        || !kept
            .iter()
            .skip(4)
            .copied()
            .eq((0..4).map(|i| Some(whole(i))))
    {
        return Err(Error::other(format!(
            "not all went on from where they were kept: {kept:?}"
        )));
    }
    looked(
        NAME,
        (&written, clients),
        (&asked, 2, 1),
        short_of(&counts),
        (Some(&texts), true, false),
    )?;
    let (all, _) = judged(&written, &asked, 2, 1)?;
    if all[1].tails == 0 {
        return Err(Error::other(format!(
            "no piece of at most {FEW} rows ran behind a state beside a writer"
        )));
    }
    Ok(())
}

/// **The judge says each fault by its name, and none of a right log**: made-up logs of one writer,
/// whose prompt has 5 words and who wants 18, beside a prompt of 3,000. All draft tokens are right.
pub fn the_judge_hears_each_fault() -> Result<(), Error> {
    let asked: Asked = [(5, (0, Some(18))), (3_000, (0, Some(1)))].into();
    // The writer has its first word; then its steps are 4, 4, 4, 4 and 1 long, the prompt's pieces
    // 2,044 and 956.
    let right = [
        "a:0:5",
        "a:w:4 b:0:2044",
        "a:w:4 b:2044:956",
        "a:w:4",
        "a:w:4",
        "a:w:1",
    ];
    let log = |steps: &[&str]| {
        let steps: Vec<String> = steps
            .iter()
            .enumerate()
            .map(|(i, rows)| format!("REC {i} 0 {rows}\n"))
            .collect();
        format!("REQ a 0 5\nREQ b 0 3000\n{}", steps.concat())
    };
    let said = |steps: &[&str]| judged(&log(steps), &asked, 1, 0).map(|(_, wrong)| wrong);
    let plain = said(&right)?;
    assert!(plain.is_empty(), "a right log: {plain:?}");
    // A writer of nine words whose first step begins at place 60, so its third draft token would
    // stand at the page's last place, 63.
    let at_60: Asked = [(60, (0, Some(9))), (3_000, (0, Some(1)))].into();
    let page_end: [(Option<&str>, [u64; 3]); 3] = [
        (None, [3, 4, 1]),
        (Some(LAST_PLACE), [4, 1, 3]),
        (Some(FEWER), [2, 4, 2]),
    ];
    for (fault, [one, two, three]) in page_end {
        let log = format!("REQ a 0 60\nREQ b 0 3000\nREC 0 0 a:0:60\nREC 1 0 a:w:{one} b:0:3000\nREC 2 0 a:w:{two}\nREC 3 0 a:w:{three}\n");
        let (_, wrong) = judged(&log, &at_60, 1, 0)?;
        println!("BESIDE judge, at a page's end: {fault:?}: {wrong:?}");
        assert_eq!(
            wrong.len(),
            usize::from(fault.is_some()),
            "{fault:?}: {wrong:?}"
        );
        assert!(
            fault.is_none_or(|name| wrong[0].contains(name)),
            "not heard: {fault:?}: {wrong:?}"
        );
    }
    // A writer of nine words whose first step begins a page: nobody has a draft token there, so one
    // in the next step is enough, and none is not.
    let at_64: Asked = [(64, (0, Some(9))), (3_000, (0, Some(1)))].into();
    for (fault, [two, three, four]) in [(None, [2, 4, 1]), (Some(ELSEWHERE), [1, 4, 2])] {
        let log = format!("REQ a 0 64\nREQ b 0 3000\nREC 0 0 a:0:64\nREC 1 0 a:w:1\nREC 2 0 a:w:{two}\nREC 3 0 a:w:{three} b:0:3000\nREC 4 0 a:w:{four}\n");
        let (_, wrong) = judged(&log, &at_64, 1, 0)?;
        println!("BESIDE judge, behind a step without draft tokens: {fault:?}: {wrong:?}");
        assert_eq!(
            wrong.len(),
            usize::from(fault.is_some()),
            "{fault:?}: {wrong:?}"
        );
        assert!(
            fault.is_none_or(|name| wrong[0].contains(name)),
            "not heard: {fault:?}: {wrong:?}"
        );
    }
    // One prompt waits and one client writes: the answers may have a turn.
    let turn = said(&[
        "a:0:5",
        "a:w:4 b:0:2044",
        "a:w:4",
        "a:w:4 b:2044:956",
        "a:w:4",
        "a:w:1",
    ])?;
    assert!(
        turn.is_empty(),
        "a log with a turn of the answers: {turn:?}"
    );
    // The server's closing line, as it is without a refusal and with some by their reasons.
    let line = |refused: &str, given_up: &str, passes: &str| {
        format!("coral-server: counts records_sent=9 {refused} {given_up} passes_sent=8 {passes} requests_unserved=0")
    };
    let clean = line(
        "records_refused=0",
        "batches_retried_without_drafts=0",
        "passes_refused=0",
    );
    let one = line(
        "records_refused[Full]=1",
        "batches_retried_without_drafts=0",
        "passes_refused=0",
    );
    let two = line(
        "records_refused[Full]=1 records_refused[NotLive]=1",
        "batches_retried_without_drafts=0",
        "passes_refused=0",
    );
    let both = line(
        "records_refused[Full]=1",
        "batches_retried_without_drafts[Full]=1",
        "passes_refused=0",
    );
    let pass = line(
        "records_refused=0",
        "batches_retried_without_drafts=0",
        "passes_refused[no row to guess for]=2",
    );
    let judged_so = [
        (&clean, 0, true),
        (&one, 1, true),
        (&one, 0, false),
        (&two, 1, false),
        (&both, 1, false),
        (&pass, 1, false),
    ];
    for (line, leave, fine) in judged_so {
        let why = refused(line, leave);
        assert_eq!(why.is_none(), fine, "{leave} clients left: {why:?}: {line}");
    }
    assert!(
        refused("coral-server: counts records_sent=9", 1).is_some(),
        "a line without the counts"
    );
    // Two wait and one writes: none may have one, whether the second has begun or not.
    let more: Asked = [
        (5, (0, Some(18))),
        (3_000, (0, Some(1))),
        (40, (0, Some(1))),
    ]
    .into();
    for first in ["a:w:4 b:0:2000 c:0:20", "a:w:4 b:0:2020"] {
        let left = if first.contains('c') {
            "a:w:4 b:2000:1000 c:20:20"
        } else {
            "a:w:4 b:2020:980 c:0:40"
        };
        let log = format!(
            "REQ c 0 40\n{}",
            log(&["a:0:5", first, "a:w:4", left, "a:w:4", "a:w:1"])
        );
        let wrong = judged(&log, &more, 1, 0)?.1;
        println!("BESIDE judge: {STILL}: {wrong:?}");
        assert!(
            wrong.len() == 1 && wrong[0].contains(STILL),
            "not heard alone: {STILL}: {wrong:?}"
        );
    }
    // One waits and one writes. The turn ends only because another prompt comes: that is not the
    // end that it should have.
    let steps = log(&[
        "a:0:5",
        "a:w:4 b:0:2000",
        "a:w:4",
        "a:w:4 b:2000:1000 c:0:40",
        "a:w:4",
        "a:w:1",
    ]);
    let wrong = judged(&steps.replace("REC 3 ", "REQ c 0 40\nREC 3 "), &more, 1, 0)?.1;
    println!("BESIDE judge: {ENDLESS}: {wrong:?}");
    assert!(
        wrong.len() == 1 && wrong[0].contains(ENDLESS),
        "not heard alone: {ENDLESS}: {wrong:?}"
    );
    // The same where the one that comes is one whose client leaves.
    let leaves: Asked = [(5, (0, Some(18))), (3_000, (0, Some(1))), (70, (0, None))].into();
    let steps = log(&[
        "a:0:5",
        "a:w:4 b:0:2000",
        "a:w:4",
        "a:w:4 b:2000:1000",
        "a:w:4",
        "a:w:1",
    ]);
    let wrong = judged(
        &steps.replace("REC 3 ", "REQ g 0 70\nREC 3 "),
        &leaves,
        1,
        0,
    )?
    .1;
    println!("BESIDE judge: {ENDLESS}, one leaves: {wrong:?}");
    assert!(
        wrong.len() == 1 && wrong[0].contains(ENDLESS),
        "not heard alone: {ENDLESS}: {wrong:?}"
    );
    let faults: [(&str, &[&str]); 7] = [
        (
            NEVER,
            &[
                "a:0:5", "a:w:4", "a:w:4", "a:w:4", "a:w:4", "a:w:1", "b:0:3000",
            ],
        ),
        (
            NOBODY,
            &[
                "a:0:5",
                "a:w:1 b:0:2044",
                "a:w:1 b:2044:956",
                "a:w:4",
                "a:w:4",
                "a:w:4",
                "a:w:3",
            ],
        ),
        (
            FEWER,
            &[
                "a:0:5",
                "a:w:4 b:0:2044",
                "a:w:2 b:2044:956",
                "a:w:4",
                "a:w:4",
                "a:w:3",
            ],
        ),
        (
            AFTER_PROMPT,
            &[
                "a:0:5",
                "a:w:4 b:0:2044",
                "a:w:4 b:2044:956",
                "a:w:2",
                "a:w:4",
                "a:w:3",
            ],
        ),
        (
            ELSEWHERE,
            &[
                "a:0:5",
                "a:w:4 b:0:2044",
                "a:w:4 b:2044:956",
                "a:w:4",
                "a:w:2",
                "a:w:3",
            ],
        ),
        (
            ENDLESS,
            &[
                "a:0:5",
                "a:w:4 b:0:2044",
                "a:w:4",
                "a:w:4",
                "a:w:4",
                "a:w:1",
                "b:2044:956",
            ],
        ),
        (
            WORDS,
            &[
                "a:0:5",
                "a:w:4 b:0:2044",
                "a:w:4 b:2044:956",
                "a:w:4",
                "a:w:4",
            ],
        ),
    ];
    for (name, steps) in faults {
        let wrong = said(steps)?;
        println!("BESIDE judge: {name}: {wrong:?}");
        assert!(
            wrong.iter().any(|l| l.contains(name)),
            "not heard: {name}: {wrong:?}"
        );
        assert_eq!(wrong.len(), 1, "{name}: {wrong:?}");
    }
    Ok(())
}

//! **No active request stalls for long while the page pool is nearly full**
//! ([`no_request_stalls`]). The first request has many tokens left to generate. The 31 others need
//! a few pages each to finish, and the pool holds all prompts, what the first request may still
//! need, and little more. Any of the others could finish and free its pages, so a scheduler that
//! reserves all free pages for the first request stalls 31 for as long as it runs. The server's
//! execution trace says which requests had a row in each step. A stall is the longest run of steps
//! without a row of a request, between its first row and its last.
//!
//! Where every request has an output limit far above its output, or none at all ([`OutputLimit`]),
//! the limit does not say how many pages a request will need: a scheduler that reserves for the
//! limit admits few requests, and one that admits by it can stall them. So each workload also
//! prints after how many steps the last request had its first row, which is the cost of admitting
//! few.
//!
//! A request that is set aside waits until running ones finish, so each time it may stall for as
//! many steps more as the longest output of the workload has tokens. That bound comes from the
//! workload and not from what was seen, and no request is set aside more than a few times: a
//! scheduler that starves one breaks one of the two.
//!
//! A scheduler that admits nobody has no stalls. So the last request has to start, and all have to
//! finish, within the rounds that the pool allows: as many as its pages go into those that all
//! requests need, each as long as the longest output. These two bounds come from the workload too,
//! but they were written with the numbers of two schedulers in view.
//!
//! The three bounds do not see who is set aside: a scheduler that sets aside the first request in
//! place of the last one meets all of them. So the server's log is asked for that by itself.
//!
//! Not covered: how long a step takes on a real GPU, and the cost of restoring a request from host
//! memory. No server here offloads.
use crate::chats_again::count;
use crate::fake_server::ask;
use crate::own_server::{command, listening};
use crate::sampler::tokens;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Error;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// As many requests as a server runs at once. Request 0 is the long one.
const REQUESTS: u64 = 32;
/// The longest stall allowed of a request that was never set aside.
const MAX_STALL_STEPS: u64 = 100;
/// So often at the most may one request be set aside.
const MAX_ASIDE: u64 = 3;
/// The duration of a step on the fake GPU, in microseconds: long enough for all requests to arrive
/// before the long one finishes.
const STEP_US: &str = "2000";

/// `max_tokens` of a request.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code, reason = "each server's tests take some of them")]
pub enum OutputLimit {
    /// Exactly its output.
    Exact,
    /// So many pages of tokens. The request finishes earlier, at a stop token.
    Pages(u64),
    /// Every page that the pool has beside the prompt, like the rest of the context when a client
    /// sets no limit. The request finishes earlier, at a stop token. The pool has three fifths of
    /// the pages that all requests need.
    WholePool,
}

/// A server and its requests, sized in pages of its pool.
#[derive(Clone, Copy)]
pub struct Workload<'a> {
    pub args: &'a [&'a str],
    /// Tokens per page.
    pub page: u64,
    /// Whole pages per prompt. A few more tokens follow them.
    pub prompt: u64,
    /// Output pages of the long request.
    pub long_output: u64,
    /// Output pages of the median short request. The others have between three quarters and five
    /// quarters of it.
    pub short_output: u64,
    pub limit: OutputLimit,
    /// Pages of the pool beyond all prompts and the limit of the long request: fewer than any short
    /// request needs to finish. An active request allocates eight pages at a time, so with more the
    /// first short ones finish and free enough for the rest. `None`: the pool has room for every
    /// request.
    pub spare: Option<u64>,
}

impl Workload<'_> {
    fn prompt(&self, request: u64) -> Vec<u64> {
        (0..self.prompt * self.page + 3 + request % 5)
            .map(|k| 1 + (request * 113 + k * 3) % 800)
            .collect()
    }

    fn output_tokens(&self, request: u64) -> u64 {
        if request == 0 {
            self.long_output * self.page
        } else {
            self.short_output * self.page * (6 + request % 5) / 8
        }
    }

    /// The pages of all requests at their full length.
    fn pages_needed(&self) -> u64 {
        (0..REQUESTS)
            .map(|i| (self.prompt(i).len() as u64 + self.output_tokens(i)).div_ceil(self.page))
            .sum()
    }

    fn pool_pages(&self) -> u64 {
        let long = match self.limit {
            OutputLimit::WholePool => return self.pages_needed() * 3 / 5,
            OutputLimit::Pages(n) => n,
            OutputLimit::Exact => self.long_output,
        };
        self.spare.map_or(self.pages_needed() + REQUESTS, |spare| {
            REQUESTS * (self.prompt + 1) + long + spare
        })
    }

    /// The output limit in pages, unless it is exact.
    fn loose_limit(&self) -> Option<u64> {
        match self.limit {
            OutputLimit::Exact => None,
            OutputLimit::Pages(n) => Some(n),
            // The prompt's last page is partly filled, and a step may write past the last token.
            OutputLimit::WholePool => Some(self.pool_pages() - self.prompt - 2),
        }
    }

    /// Sends `request` to the server at `at` and checks its response against the tokens that the
    /// fake GPU samples.
    fn send(&self, at: &str, request: u64) -> Result<(), Error> {
        let (prompt, mut expected) = (self.prompt(request), self.output_tokens(request));
        let (max_tokens, mut stop) = (
            self.loose_limit()
                .map_or(expected, |pages| pages * self.page),
            vec![],
        );
        let all = tokens(&prompt, max_tokens);
        if !matches!(self.limit, OutputLimit::Exact) {
            // The first token from there on that did not occur before.
            let first_use = |k: &usize| !all[..*k].contains(&all[*k]);
            let from = usize::try_from(expected).map_err(Error::other)?;
            let last = (from..all.len())
                .find(first_use)
                .ok_or(Error::other("no token to stop at"))?;
            (expected, stop) = (last as u64, vec![all[last]]);
        }
        let response = ask(
            at,
            &format!(
                r#"{{"prompt":{prompt:?},"max_tokens":{max_tokens},"stop_token_ids":{stop:?},"temperature":0,"seed":3,"ignore_eos":true,"return_token_ids":true}}"#
            ),
        )?;
        let wrong = || {
            let prompt = prompt.len();
            Error::other(format!(
                "request {request}, {prompt} prompt tokens, {expected} output tokens: {response}"
            ))
        };
        let (_, body) = response
            .split_once("\r\n\r\n")
            .filter(|(h, _)| h.starts_with("HTTP/1.1 200"))
            .ok_or_else(wrong)?;
        let body: Value = serde_json::from_str(body).map_err(Error::other)?;
        let output = body["choices"][0]["token_ids"]
            .as_array()
            .ok_or_else(wrong)?;
        let output: Vec<u64> = output.iter().filter_map(Value::as_u64).collect();
        // The stop token itself may be included.
        let complete =
            output.len() as u64 >= expected && output.len() as u64 <= expected + stop.len() as u64;
        if complete && all.starts_with(&output) {
            Ok(())
        } else {
            Err(wrong())
        }
    }
}

/// `steps` steps in a row without a row of `request`, after step `after`.
#[derive(Clone, Copy, Debug)]
struct Stall {
    steps: u64,
    request: u64,
    after: u64,
}

struct Trace {
    /// The longest stall of each request, the longest first.
    stalls: Vec<Stall>,
    steps: u64,
    /// Of each request how many steps had gone when the log said that the server let it in, and the
    /// step of its first row, in the order of their numbers. The client's thread writes that line,
    /// so on a busy host it may stand behind the first row.
    starts: Vec<(u64, u64)>,
    /// How often each request was set aside, of those that were.
    aside: BTreeMap<u64, u64>,
    /// The most prompt tokens in one step.
    prompt_tokens: u64,
    /// A request that was set aside while all that came before it were finished.
    first_aside: Option<u64>,
}

fn read_trace(log: &str) -> Result<Trace, Error> {
    let (mut previous, mut longest) = (BTreeMap::<u64, u64>::new(), BTreeMap::<u64, Stall>::new());
    let (mut step, mut prompt_tokens) = (0, 0);
    let (mut came, mut began) = (BTreeMap::<u64, u64>::new(), BTreeMap::<u64, u64>::new());
    for line in log.lines() {
        if let Some(line) = line.strip_prefix("REQ ") {
            let request = line.split(' ').next().and_then(|x| x.parse().ok());
            came.insert(
                request.ok_or(Error::other(format!("who came in: {line}")))?,
                step,
            );
        }
        let Some(line) = line.strip_prefix("REC ") else {
            continue;
        };
        step += 1;
        // A row names its first input token, or no number once its request generates.
        let tokens = |row: &str| {
            let mut parts = row.split(':').skip(1);
            let _first: u64 = parts.next()?.parse().ok()?;
            parts.next()?.parse::<u64>().ok()
        };
        prompt_tokens = prompt_tokens.max(line.split(' ').skip(2).filter_map(tokens).sum());
        for row in line.split(' ').skip(2) {
            let request = row
                .split(':')
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or(Error::other(format!("a row: {line}")))?;
            let after = previous.insert(request, step).unwrap_or_else(|| {
                began.insert(request, step);
                step
            });
            // Zero for two rows in one step or in consecutive steps.
            let stall = Stall {
                steps: step.saturating_sub(after + 1),
                request,
                after,
            };
            let max = longest.entry(request).or_insert(stall);
            if stall.steps > max.steps {
                *max = stall;
            }
        }
    }
    let mut stalls: Vec<Stall> = longest.into_values().collect();
    stalls.sort_by_key(|x| std::cmp::Reverse(x.steps));
    // Requests are numbered as they come. One is finished behind its last row.
    let mut last_row = BTreeMap::<u64, usize>::new();
    for (at, line) in log
        .lines()
        .enumerate()
        .filter_map(|(at, l)| Some((at, l.strip_prefix("REC ")?)))
    {
        let requests = line
            .split(' ')
            .skip(2)
            .filter_map(|row| row.split(':').next()?.parse().ok());
        last_row.extend(requests.map(|request| (request, at)));
    }
    let (mut aside, mut first_aside) = (BTreeMap::new(), None);
    for (at, line) in log
        .lines()
        .enumerate()
        .filter_map(|(at, l)| Some((at, l.strip_prefix("ASIDE ")?)))
    {
        let request = line.split(' ').nth(1).and_then(|x| x.parse().ok());
        let request: u64 = request.ok_or(Error::other(format!("who was set aside: {line}")))?;
        *aside.entry(request).or_insert(0) += 1;
        if last_row.range(..request).all(|(_, last)| *last < at) {
            first_aside = first_aside.or(Some(request));
        }
    }
    let start = |(request, began): (u64, u64)| Some((*came.get(&request)?, began));
    let starts: Option<Vec<_>> = began.into_iter().map(start).collect();
    let starts = starts.ok_or(Error::other(
        "a request ran and no line says when it came in",
    ))?;
    Ok(Trace {
        stalls,
        steps: step,
        starts,
        aside,
        prompt_tokens,
        first_aside,
    })
}

/// Runs `workload` on a server of its own. Every response has its expected tokens, and no batch was
/// refused.
fn run(workload: Workload<'_>) -> Result<Trace, Error> {
    let pool = workload.pool_pages().to_string();
    let mut server = command(&[workload.args, &["--pages", &pool]].concat())?;
    server.env("CORAL_HOST_STEP_US", STEP_US);
    let server = listening(server)?;
    let page = format!(" pages of {} rows", workload.page);
    if !server.said.iter().any(|l| l.contains(&page)) {
        return Err(Error::other(format!("no{page}: {:?}", server.said)));
    }
    let responses: Result<(), Error> = std::thread::scope(|s| {
        let at = &server.at;
        let long = s.spawn(move || workload.send(at, 0));
        while server.records.load(Ordering::Relaxed) < 2 && !long.is_finished() {
            std::thread::sleep(Duration::from_millis(1));
        }
        let short: Vec<_> = (1..REQUESTS)
            .map(|i| s.spawn(move || workload.send(at, i)))
            .collect();
        let panicked = |_| Err(Error::other("a client panicked"));
        std::iter::once(long)
            .chain(short)
            .try_for_each(|t| t.join().unwrap_or_else(panicked))
    });
    let (output, code, log) = server.ended()?;
    responses?;
    let counts = output
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    let trace = read_trace(&log)?;
    let ran = trace.stalls.len();
    if code != Some(0) || ran as u64 != REQUESTS || count(counts, "records_refused") != Some(0) {
        return Err(Error::other(format!(
            "{code:?}, {ran} of {REQUESTS} requests had a step: {counts}"
        )));
    }
    println!(
        "{:?}, output limit {:?}: {REQUESTS} requests need {} pages of {} tokens, the pool has {pool}: {} steps, of each request the steps when it came in and when it started: {:?}, {:?} batches short of pages, {:?} requests set aside, one of them {} times; longest stalls: {:?}",
        workload.args,
        workload.limit,
        workload.pages_needed(),
        workload.page,
        trace.steps,
        trace.starts,
        count(counts, "records_short_of_pages"),
        count(counts, "requests_set_aside"),
        trace.aside.values().max().unwrap_or(&0),
        trace.stalls.iter().map(|x| x.steps).collect::<Vec<_>>(),
    );
    Ok(trace)
}

/// **After its first step no request goes without one for more than [`MAX_STALL_STEPS`] steps**,
/// or, for each time that it was set aside, for as many more as the longest output has tokens; and
/// none is set aside more than [`MAX_ASIDE`] times. Of the requests that are not finished the one
/// that came first is never set aside, so that one always goes on. Each starts, and all finish,
/// within the rounds that the pool allows, counted from when the server let it in, and all from
/// when it let in the last one: a client may come late on a busy host.
pub fn no_request_stalls(workload: Workload<'_>) -> Result<(), Error> {
    let trace = run(workload)?;
    let output = (0..REQUESTS)
        .map(|i| workload.output_tokens(i))
        .max()
        .unwrap_or(0);
    let times = |request: u64| trace.aside.get(&request).copied().unwrap_or(0);
    // A pool of three fifths of what all need, and no limit that keeps anybody out: somebody has to
    // be set aside, or the test asked nothing.
    if matches!(workload.limit, OutputLimit::WholePool) && trace.aside.is_empty() {
        return Err(Error::other(
            "no request was set aside, in a pool that can not hold them all",
        ));
    }
    if let Some(request) = trace.first_aside {
        return Err(Error::other(format!(
            "request {request} was set aside, and none before it was left"
        )));
    }
    if let Some((request, times)) = trace.aside.iter().find(|(_, n)| **n > MAX_ASIDE) {
        return Err(Error::other(format!(
            "request {request} was set aside {times} times"
        )));
    }
    // The prompts one after the other, and the rounds.
    let prompts: u64 = (0..REQUESTS)
        .map(|i| (workload.prompt(i).len() as u64).div_ceil(trace.prompt_tokens.max(1)))
        .sum();
    let rounds = workload.pages_needed().div_ceil(workload.pool_pages());
    let (start, end) = (prompts + (rounds - 1) * output, prompts + rounds * output);
    println!(
        "a request may start {} steps behind its coming, and the last step be {} behind the last coming",
        start + MAX_STALL_STEPS,
        end + MAX_STALL_STEPS
    );
    let waited = trace
        .starts
        .iter()
        .map(|(came, began)| began.saturating_sub(*came))
        .max()
        .unwrap_or(0);
    let last = trace.starts.iter().map(|x| x.0).max().unwrap_or(0);
    if waited > start + MAX_STALL_STEPS || trace.steps > last + end + MAX_STALL_STEPS {
        return Err(Error::other(format!(
            "too few requests ran at once: one started {waited} steps behind its coming, of {}, and {rounds} rounds of {output} tokens are enough",
            trace.steps
        )));
    }
    let stalled: Vec<&Stall> = trace
        .stalls
        .iter()
        .filter(|x| x.steps > MAX_STALL_STEPS + times(x.request) * output)
        .collect();
    match stalled.first() {
        None => Ok(()),
        Some(x) => Err(Error::other(format!(
            "{} of {REQUESTS} requests stalled for too long: request {} for {} steps after step {} of {}, set aside {} times, with outputs of {output} tokens at the most",
            stalled.len(),
            x.request,
            x.steps,
            x.after,
            trace.steps,
            times(x.request)
        ))),
    }
}

//! **The cases of a server whose draft tokens come from each request's own text**, for any model on
//! a fake GPU: a program names the target by its `SERVED` ([`Served`]) and cuts it to a small
//! model, and has all of [`ALL`].
//!
//! Three servers get the same requests: the target with its own number and `,1` as
//! `--draft-tokens`, where a request submits all that its text has, with `0,1`, and without a word.
//! All cases look at the same runs. The tokens are those of `repeating_text.rs`, so what a look-up
//! finds is known, and the fake GPU says what each step took in.
use crate::fake_server::{ask, inside, takes_the_longest, Running};
use crate::own_server::{self, Test};
use crate::story::{prompt, taken, tokens_after, Took, STEP};
use crate::SERVED;
use coral_server_startup::Application;
use serde_json::Value;
use std::io::Error;
use std::collections::BTreeSet;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// What a program says of the model that it asks the cases of.
pub struct Served {
    /// The target, whose draft tokens come from a request's own text.
    pub target: &'static Application,
    /// Its GPUs.
    pub gpus: usize,
    /// The options of each start, those that say how many pages there are among them.
    pub options: &'static [&'static str],
    /// The places that the pages have for one request.
    pub places: u64,
    /// The most draft tokens of a request in a step.
    pub drafts: u64,
    /// The options with which a request submits all that its text has, up to those.
    pub all: &'static [&'static str],
}

#[path = "held_steps.rs"]
mod held_steps;
use held_steps::{waits, InFront};

/// The server's process: the file that holds its steps, and `coral serve`'s own options, which
/// `start` takes. `in_front` is that server's own.
pub fn serve(
    args: &[String],
    in_front: &InFront,
    start: fn(&[String]) -> Result<i32, String>,
) -> Result<i32, String> {
    let [hold, more @ ..] = args else {
        return Err("a file, and options".into());
    };
    held_steps::by(hold, in_front)?;
    start(more)
}

/// The server, once it listens, and the file that holds its steps.
fn start(options: &[&str]) -> Result<(Running, String), Error> {
    let name = format!(
        "coral-text-drafts-hold-{}-{}",
        std::process::id(),
        options.concat()
    );
    let hold = std::env::temp_dir()
        .join(name)
        .to_string_lossy()
        .into_owned();
    let args = [&[&hold, "--enable-prompt-tokens-details", "on"], options].concat();
    Ok((own_server::start(&args)?, hold))
}

/// Every test, by its name. Two run at a time, so the first two start the first two servers.
pub const ALL: [(&str, Test); 14] = [
    (RIGHT, || case(RIGHT, right)),
    (AHEAD, a_step_is_ready_ahead_where_nobody_tries_draft_tokens),
    (SIZES, with_no_draft_tokens_a_step_has_a_row_a_request),
    (WRONG, || case(WRONG, wrong)),
    (PARTLY, || case(PARTLY, partly_right)),
    (NONE, || case(NONE, none_found)),
    (SAME, || case(SAME, two_alike)),
    (MIDDLE, || case(MIDDLE, in_the_middle)),
    (ROOM, || case(ROOM, near_the_room)),
    (BEHIND, || case(BEHIND, behind_a_long_prompt)),
    (TOGETHER, || case(TOGETHER, together)),
    (ALL_SLOTS, || case(ALL_SLOTS, in_all_slots)),
    ("as_many_drafts_as_are_worth_it", as_many_as_are_worth_it),
    ("the_judge_hears_each_fault", the_judge_hears_each_fault),
];

const RIGHT: &str = "drafts_right";
const WRONG: &str = "drafts_wrong";
const PARTLY: &str = "drafts_partly_right";
const NONE: &str = "no_draft_found";
const SAME: &str = "two_requests_with_the_same_text";
const MIDDLE: &str = "ends_in_the_middle_of_its_drafts";
const ROOM: &str = "within_five_tokens_of_its_room";
const BEHIND: &str = "wrong_drafts_behind_a_long_prompt";
const TOGETHER: &str = "all_of_them_together";
const ALL_SLOTS: &str = "thirty_two_at_once";
/// Those that ask something.
const CASES: [&str; 10] = [
    RIGHT, WRONG, PARTLY, NONE, SAME, MIDDLE, ROOM, BEHIND, TOGETHER, ALL_SLOTS,
];
const AHEAD: &str = "a_step_is_ready_ahead_where_nobody_tries_draft_tokens";
const SIZES: &str = "with_no_draft_tokens_a_step_has_a_row_a_request";

/// The most draft tokens of a request in a step.
const DRAFTS: u64 = SERVED.drafts;
/// The longest request with draft tokens: a step may need a place for all but one of them behind an
/// answer's end.
const LONGEST: u64 = SERVED.places + 1 - DRAFTS;
/// The server that tries no draft token.
const NO_DRAFTS: &[&str] = &["--draft-tokens", "0,1"];
/// The requests that run at once.
const SLOTS: u64 = 32;

/// One request. Its place in [`asked`], counted from 1, is its seed.
#[derive(Clone, Debug)]
struct Asked {
    case: &'static str,
    prompt: Vec<u64>,
    more: u64,
    /// A token that ends the answer.
    stop: Option<u64>,
}

impl Asked {
    /// What its client has to hear.
    fn answer(&self) -> Vec<u64> {
        let mut all = tokens_after(&self.prompt, self.more);
        if let Some(at) = self
            .stop
            .and_then(|stop| all.iter().position(|w| *w == stop))
        {
            all.truncate(at + 1);
        }
        all
    }
}

/// The requests, line by line: those of a line run at once, and a line begins when the one before
/// it is over. Each text has a block of its own, but for the two that are alike, so none goes on
/// from another one's pages; the last line has shorter prompts than a page, of which none is kept.
fn asked() -> Vec<Vec<Asked>> {
    let one = |case, block, len, more| Asked {
        case,
        prompt: prompt(block, len),
        more,
        stop: None,
    };
    let ended = |case, block, len, nth: usize| {
        let a = one(case, block, len, 60);
        let stop = tokens_after(&a.prompt, 60).get(nth).copied();
        Asked { stop, ..a }
    };
    let mut all = vec![
        vec![one(RIGHT, 0, 20, 61)],
        vec![one(WRONG, 6, 31, 60)],
        vec![one(PARTLY, 5, 24, 60)],
        vec![one(NONE, 7, 9, 50)],
        vec![one(SAME, 1, 41, 50), one(SAME, 1, 41, 50)],
        // The first by its number of tokens, the second by a token among the first draft tokens.
        vec![one(MIDDLE, 2, 20, 16)],
        vec![ended(MIDDLE, 3, 20, 4)],
    ];
    // One at a time: each needs nearly all pages. Their blocks go in circles. The last one is a
    // later request's too, which has less than a page of it.
    let blocks = [8, 9, 10, 11, 12, 4, 24];
    assert!(DRAFTS as usize <= blocks.len(), "a block for each");
    all.extend(
        (0..DRAFTS)
            .zip(blocks)
            .map(|(less, block)| vec![one(ROOM, block, LONGEST - less - 40, 40)]),
    );
    // Over four pages of an answer, behind more tokens than a window of 1,024 sees: where a model
    // has one, its old pages go while draft tokens are taken back.
    all.push(vec![one(BEHIND, 22, 1_290, 70), one(BEHIND, 21, 1_283, 70)]);
    all.push(vec![
        one(TOGETHER, 16, 20, 61),
        one(TOGETHER, 14, 31, 60),
        one(TOGETHER, 13, 24, 60),
        one(TOGETHER, 15, 9, 50),
        one(TOGETHER, 17, 41, 50),
        one(TOGETHER, 17, 41, 50),
        one(TOGETHER, 18, 20, 16),
        ended(TOGETHER, 19, 20, 4),
    ]);
    all.push(
        (0..SLOTS)
            .map(|i| one(ALL_SLOTS, 20 + i, 5 + i % 4, 16))
            .collect(),
    );
    all
}

/// What a client read: its tokens, why the answer ended, and of the draft tokens those that were
/// accepted and those that were not, by the reply's usage.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ReadAnswer {
    tokens: Vec<u64>,
    end: String,
    usage: Option<[u64; 2]>,
}

/// What one server did.
#[derive(Clone, Debug, Default)]
struct Run {
    /// What the client of each request read, by its seed less one.
    read: Vec<Option<ReadAnswer>>,
    /// What each step took in.
    steps: Vec<Vec<Took>>,
    /// The rows of each record, as the server's own log has them, and its plan.
    records: Vec<(usize, String)>,
    /// The rows that ran for nobody, since the answer had ended by then.
    for_nobody: usize,
    /// The steps that were ready before the last one was back, and those of which nothing was done
    /// before.
    made_before: usize,
    made_after: usize,
    /// What a request of a token more than the longest was told.
    too_long: String,
}

impl Run {
    /// What the steps took in of request `seed`, in their order.
    fn of(&self, seed: u64) -> Vec<Took> {
        self.steps
            .iter()
            .flatten()
            .filter(|t| t.seed == seed)
            .copied()
            .collect()
    }
}

fn body(a: &Asked, seed: usize) -> String {
    let stops: Vec<u64> = a.stop.into_iter().collect();
    format!(
        r#"{{"prompt":{:?},"max_tokens":{},"temperature":0,"seed":{seed},"ignore_eos":true,"return_token_ids":true,"stop_token_ids":{stops:?}}}"#,
        a.prompt, a.more
    )
}

fn answered(at: &str, a: &Asked, seed: usize) -> Result<ReadAnswer, Error> {
    let got = ask(at, &body(a, seed))?;
    let (head, body) = got
        .split_once("\r\n\r\n")
        .ok_or(Error::other(format!("no reply: {got}")))?;
    if !head.starts_with("HTTP/1.1 200") {
        return Err(Error::other(format!("{}: {got}", a.case)));
    }
    let said: Value = serde_json::from_str(body).map_err(Error::other)?;
    let one = &said["choices"][0];
    let ids = one["token_ids"]
        .as_array()
        .ok_or(Error::other(format!("no tokens: {body}")))?;
    let details = &said["usage"]["completion_tokens_details"];
    let told = |name: &str| details[name].as_u64();
    Ok(ReadAnswer {
        tokens: ids.iter().filter_map(Value::as_u64).collect(),
        end: one["finish_reason"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        usage: told("accepted_prediction_tokens")
            .zip(told("rejected_prediction_tokens"))
            .map(|(a, b)| [a, b]),
    })
}

/// Waits until `n` requests are inside, or somebody was answered.
fn until(at: &str, n: usize, over: impl Fn() -> bool) -> Result<(), Error> {
    let begun = Instant::now();
    while inside(at)? != n && !over() {
        if begun.elapsed() > Duration::from_secs(20) {
            return Err(Error::other(format!(
                "{n} requests are not inside: {}",
                inside(at)?
            )));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

/// One server, all of [`asked`], and the close. No step ends before the server has every request of
/// its line; the first one's step goes before the second one comes, and they come one behind the
/// other. So each server has them in the same order and runs them in the same steps, on a busy host
/// too.
fn ran(options: &[&str]) -> Result<Run, Error> {
    let begun = Instant::now();
    let (running, hold) = start(&[SERVED.options, options].concat())?;
    // Without draft tokens the rule opens with one step a record, and a request may fill its
    // places.
    let longest = if options == NO_DRAFTS {
        SERVED.places
    } else {
        LONGEST
    };
    let says = format!("a request takes up to {longest} tokens");
    assert!(
        running.said.iter().any(|l| l.contains(&says)),
        "not {says}: {:#?}",
        running.said
    );
    let ready = begun.elapsed();
    let (mut run, mut seed) = (Run::default(), 0);
    for line in asked() {
        until(&running.at, 0, || false)?;
        // No step is out now, so nobody writes it again before the next one is held.
        let _none = std::fs::remove_file(waits(&hold));
        std::fs::write(&hold, b"")?;
        let read = line_of(&running, &hold, &line, seed);
        // So that a server that is ended behind an error is not held.
        let _gone = std::fs::remove_file(&hold);
        run.read.extend(read?.into_iter().map(Some));
        seed += line.len();
    }
    let more = Asked {
        case: ROOM,
        prompt: prompt(20, longest - 39),
        more: 40,
        stop: None,
    };
    run.too_long = ask(&running.at, &body(&more, seed + 1))?;
    if !run.too_long.starts_with("HTTP/1.1 400") || !run.too_long.contains(&longest.to_string()) {
        return Err(Error::other(format!(
            "a token more than {longest}: {}",
            run.too_long
        )));
    }
    // Its clients leave in the middle, so the server whose steps nobody compares is asked.
    if options.is_empty() {
        takes_the_longest(&running)?;
    }
    let (said, code, log) = running.ended()?;
    let _none = std::fs::remove_file(waits(&hold));
    assert_eq!(code, Some(0), "{said:#?}");
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    assert!(
        counts.split(' ').any(|c| c == "records_refused=0"),
        "{counts}"
    );
    let made = |how: &str| {
        let all = counts
            .split(' ')
            .filter_map(|c| c.strip_prefix("records_made[")?.split_once("]="));
        all.filter(|(name, _)| (*name == "Never") == (how == "after"))
            .filter_map(|(_, n)| n.parse::<usize>().ok())
            .sum()
    };
    (run.made_before, run.made_after) = (made("before"), made("after"));
    run.for_nobody = log.lines().filter(|l| l.starts_with("DROP ")).count();
    println!("COUNTS {options:?}: {counts}");
    for l in log.lines() {
        match l.split_once(' ') {
            Some((STEP, took)) => {
                let took = took
                    .split(' ')
                    .filter(|p| !p.is_empty())
                    .map(Took::read)
                    .collect::<Option<_>>();
                run.steps
                    .push(took.ok_or(Error::other(format!("not a step: {l}")))?);
            }
            Some(("REC", rest)) => {
                let mut parts = rest.splitn(3, ' ').skip(1);
                let plan = parts
                    .next()
                    .and_then(|p| p.parse().ok())
                    .ok_or(Error::other(l.to_string()))?;
                let rows = parts.next().unwrap_or_default();
                run.records.push((plan, rows.to_string()));
            }
            _ => {}
        }
    }
    println!(
        "SERVER {options:?}: ready after {:.1} s, closed after {:.1} s, {} steps",
        ready.as_secs_f64(),
        begun.elapsed().as_secs_f64(),
        run.records.len()
    );
    Ok(run)
}

/// The requests `line` at once, the first with the seed `before` and one.
fn line_of(
    running: &Running,
    hold: &str,
    line: &[Asked],
    before: usize,
) -> Result<Vec<ReadAnswer>, Error> {
    std::thread::scope(|s| {
        let at = running.at.as_str();
        let (mut sent, mut here) = (vec![], Ok(()));
        for (i, a) in line.iter().enumerate() {
            sent.push(s.spawn(move || answered(at, a, before + i + 1)));
            here = here.and_then(|()| until(at, i + 1, || sent.iter().any(|t| t.is_finished())));
            // The first one's step goes alone, however late the server gets to it: the others come
            // while it is held.
            let begun = Instant::now();
            while i == 0 && here.is_ok() && !Path::new(&waits(hold)).exists() {
                if begun.elapsed() > Duration::from_secs(20) {
                    here = Err(Error::other("the first request's step does not go"));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        std::fs::remove_file(hold)?;
        here?;
        sent.into_iter()
            .map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a client panicked")))
            })
            .collect()
    })
}

/// The run of one server, which the first test that needs it makes.
type Once = OnceLock<Result<Run, String>>;

fn once(run: &'static Once, options: &[&str]) -> Result<&'static Run, Error> {
    let made = run.get_or_init(|| {
        let ran =
            std::panic::catch_unwind(AssertUnwindSafe(|| ran(options).map_err(|e| e.to_string())));
        ran.unwrap_or_else(|_| Err("the server's run panicked, as said above".into()))
    });
    made.as_ref().map_err(|why| Error::other(why.clone()))
}

fn with_drafts() -> Result<&'static Run, Error> {
    static RUN: Once = OnceLock::new();
    once(&RUN, SERVED.all)
}

fn with_none() -> Result<&'static Run, Error> {
    static RUN: Once = OnceLock::new();
    once(&RUN, NO_DRAFTS)
}

fn as_served() -> Result<&'static Run, Error> {
    static RUN: Once = OnceLock::new();
    once(&RUN, &[])
}

// What a case can be found wrong for, each by its own words.
const NOT_ITS_OWN: &str = "a client read a token that is not its own";
const WRONG_KEPT: &str = "a request goes on behind a draft token that was wrong";
const OF_ANOTHER: &str = "a step took in a draft token of another request";
const NOT_THE_USAGE: &str = "the reply counts other draft tokens than the GPU";

/// **What is wrong with the requests of `case` in `run`**, whatever its draft tokens are: each
/// client has its own tokens, a request goes on behind exactly the draft tokens that were right,
/// and none is of another request's text.
fn faults(run: &Run, case: &str) -> Vec<String> {
    let mut wrong = vec![];
    for (seed, a) in (1..).zip(asked().concat()).filter(|(_, a)| a.case == case) {
        let who = format!("{case}, request {seed}");
        let want = a.answer();
        let end = if a.stop.is_some() { "stop" } else { "length" };
        let Some(got) = run.read.get(place_of_seed(seed)).cloned().flatten() else {
            wrong.push(format!("{who}: no answer"));
            continue;
        };
        if got.tokens != want || got.end != end {
            wrong.push(format!(
                "{who}: {NOT_ITS_OWN}: {:?} by {:?}, not {want:?} by {end:?}",
                got.tokens, got.end
            ));
        }
        // A row in front of the prompt's last token gives no token.
        let steps: Vec<Took> = run
            .of(seed)
            .into_iter()
            .filter(|t| t.place + 1 >= a.prompt.len() as u64)
            .collect();
        let mut at = a.prompt.len() as u64 - 1;
        for t in &steps {
            if t.place != at {
                wrong.push(format!(
                    "{who}: {WRONG_KEPT}: from place {}, not {at}: {steps:?}",
                    t.place
                ));
                break;
            }
            at += 1 + t.accepted;
        }
        if steps.iter().any(|t| t.of_another > 0) {
            wrong.push(format!("{who}: {OF_ANOTHER}: {steps:?}"));
        }
        let accepted: u64 = steps.iter().map(|t| t.accepted).sum();
        let not = steps.iter().map(|t| t.submitted).sum::<u64>() - accepted;
        // Of an answer that ends among its draft tokens the reply counts as it sees fit.
        // A server without draft tokens counts none.
        if a.stop.is_none() && got.usage.unwrap_or_default() != [accepted, not] {
            wrong.push(format!(
                "{who}: {NOT_THE_USAGE}: {:?}, not {accepted} and {not}",
                got.usage
            ));
        }
    }
    wrong
}

/// The place of the request with this seed in [`asked`]'s line. A seed past every place names none.
fn place_of_seed(seed: u64) -> usize {
    usize::try_from(seed - 1).unwrap_or(usize::MAX)
}

/// The seeds of `case`.
fn seeds(case: &str) -> Vec<u64> {
    (1..)
        .zip(asked().concat())
        .filter(|(_, a)| a.case == case)
        .map(|(seed, _)| seed)
        .collect()
}

/// What each request of `case` took in, step by step.
fn took(run: &Run, case: &str) -> Vec<Vec<Took>> {
    seeds(case).into_iter().map(|seed| run.of(seed)).collect()
}

/// The test of `case`: nothing of [`faults`], the same answers as without draft tokens, and what
/// `more` finds wrong with its draft tokens.
fn case(case: &str, more: fn(&Run) -> Option<String>) -> Result<(), Error> {
    let (run, none) = (with_drafts()?, with_none()?);
    let mut wrong = faults(run, case);
    for seed in seeds(case) {
        let answer = |r: &Run| {
            r.read[place_of_seed(seed)]
                .as_ref()
                .map(|r| (r.tokens.clone(), r.end.clone()))
        };
        if answer(run) != answer(none) {
            wrong.push(format!(
                "{case}, request {seed}: another answer than without draft tokens: {:?}",
                answer(none)
            ));
        }
    }
    wrong.extend(more(run).map(|why| format!("{case}: {why}: {:?}", took(run, case))));
    for (seed, steps) in seeds(case).into_iter().zip(took(run, case)) {
        let sum = |f: fn(&Took) -> u64| steps.iter().map(f).sum::<u64>();
        println!(
            "CASE {case}, request {seed}: {} steps, {} draft tokens, {} accepted",
            steps.len(),
            sum(|t| t.submitted),
            sum(|t| t.accepted)
        );
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(Error::other(wrong.join("\n")))
    }
}

/// The server as it is started without a word about draft tokens, which submits as many as its own
/// times say are worth it. So how many is another number in each run, and is not asked: only that
/// there are some, that nothing is wrong, and that each answer is the one without draft tokens. It
/// takes a request that names no length, and one that is as long as it says.
fn as_many_as_are_worth_it() -> Result<(), Error> {
    let (run, none) = (as_served()?, with_none()?);
    let mut wrong: Vec<String> = CASES.iter().flat_map(|case| faults(run, case)).collect();
    for (seed, (a, b)) in (1..).zip(run.read.iter().zip(&none.read)) {
        let answer = |r: &Option<ReadAnswer>| r.as_ref().map(|r| (r.tokens.clone(), r.end.clone()));
        if answer(a) != answer(b) || a.is_none() {
            wrong.push(format!(
                "request {seed}: {a:?}, and without draft tokens {b:?}"
            ));
        }
    }
    let submitted: u64 = run.steps.iter().flatten().map(|t| t.submitted).sum();
    println!("WORTH: {} steps, {submitted} draft tokens", run.steps.len());
    if wrong.is_empty() && submitted > 0 {
        Ok(())
    } else {
        Err(Error::other(format!(
            "{submitted} draft tokens; {}",
            wrong.join("\n")
        )))
    }
}

/// `why`, unless `holds`.
fn unless(holds: bool, why: &str) -> Option<String> {
    (!holds).then(|| why.to_string())
}

fn right(run: &Run) -> Option<String> {
    let steps = took(run, RIGHT).concat();
    let whole = steps.iter().filter(|t| t.submitted == DRAFTS).count();
    unless(
        whole >= 5 && steps.iter().all(|t| t.accepted == t.submitted),
        "not every draft token was accepted",
    )
}

fn wrong(run: &Run) -> Option<String> {
    let steps = took(run, WRONG).concat();
    let submitted = steps.iter().filter(|t| t.submitted > 0).count();
    unless(
        submitted > 20 && steps.iter().all(|t| t.accepted == 0),
        "a draft token was accepted, or few steps had one",
    )
}

fn partly_right(run: &Run) -> Option<String> {
    let some = took(run, PARTLY)
        .concat()
        .iter()
        .filter(|t| 0 < t.accepted && t.accepted < t.submitted)
        .count();
    unless(
        some >= 3,
        "fewer than three steps kept a part of their draft tokens",
    )
}

fn none_found(run: &Run) -> Option<String> {
    unless(
        took(run, NONE).concat().iter().all(|t| t.submitted == 0),
        "a draft token where no token came twice",
    )
}

fn two_alike(run: &Run) -> Option<String> {
    let both = seeds(SAME);
    let beside = |s: &&Vec<Took>| {
        both.iter()
            .all(|seed| s.iter().any(|t| t.seed == *seed && t.accepted > 0))
    };
    unless(
        run.steps.iter().filter(beside).count() >= 3,
        "fewer than three steps had draft tokens of both",
    )
}

/// The one that a token ends has more draft tokens that were accepted than its answer has tokens
/// for.
fn in_the_middle(run: &Run) -> Option<String> {
    let all = asked().concat();
    let cut = seeds(MIDDLE).into_iter().filter(|seed| {
        let a = &all[place_of_seed(*seed)];
        let ran = run.of(*seed).last().map_or(0, |t| t.place + 1 + t.accepted);
        a.stop.is_some() && ran > a.prompt.len() as u64 - 1 + a.answer().len() as u64
    });
    unless(cut.count() == 1, "no answer ended among its draft tokens")
}

fn near_the_room(run: &Run) -> Option<String> {
    let some = took(run, ROOM)
        .iter()
        .all(|steps| steps.iter().any(|t| t.accepted == DRAFTS));
    let past = took(run, ROOM)
        .concat()
        .iter()
        .any(|t| t.place + t.submitted >= SERVED.places);
    let refused =
        run.too_long.starts_with("HTTP/1.1 400") && run.too_long.contains(&LONGEST.to_string());
    unless(some, "a request without draft tokens")
        .or(unless(
            !past,
            "a draft token behind the last place of a request",
        ))
        .or(unless(
            refused,
            "a request of one token too many was not refused",
        ))
}

/// The first one's draft tokens are all wrong, the second one's in part.
fn behind_a_long_prompt(run: &Run) -> Option<String> {
    let steps = took(run, BEHIND);
    let back = |s: &Vec<Took>| s.iter().filter(|t| t.accepted < t.submitted).count();
    unless(
        back(&steps[0]) > 40 && back(&steps[1]) >= 3,
        "few steps had a draft token that was taken back",
    )
}

fn together(run: &Run) -> Option<String> {
    let all = seeds(TOGETHER);
    let several = |s: &&Vec<Took>| {
        s.iter()
            .filter(|t| all.contains(&t.seed) && t.submitted > 0)
            .count()
            >= 3
    };
    unless(
        run.steps.iter().filter(several).count() >= 3,
        "fewer than three steps had draft tokens of three requests",
    )
}

fn in_all_slots(run: &Run) -> Option<String> {
    let all = seeds(ALL_SLOTS);
    let every = |s: &&Vec<Took>| all.iter().all(|seed| s.iter().any(|t| t.seed == *seed));
    let some = run
        .steps
        .iter()
        .filter(every)
        .filter(|s| s.iter().any(|t| t.submitted > 0))
        .count();
    unless(
        some >= 2,
        "fewer than two steps had all of them, and draft tokens",
    )
}

/// The most requests and rows of a step.
type Size = (u64, u64);

/// The steps of the target's plans, in their order, which the log numbers.
fn sizes() -> Vec<Size> {
    let catalog = (SERVED.target.catalog)();
    let one = catalog
        .batch_buckets
        .iter()
        .find(|c| c.devices == SERVED.gpus as u64);
    one.map(|c| c.buckets.iter().map(|c| (c.requests, c.tokens)).collect())
        .unwrap_or_default()
}

/// The requests of a step for which its size is asked.
const ASKED: [u64; 4] = [1, 2, 8, SLOTS];

/// The sizes, of `sizes`, in which the steps of `records` ran that have a row of each of `requests`
/// requests and none of a prompt.
fn ran_in(records: &[(usize, String)], sizes: &[Size], requests: u64) -> BTreeSet<Option<Size>> {
    let of_words = |rows: &str| rows.split(' ').all(|row| row.ends_with(":w:1"));
    let those = records
        .iter()
        .filter(|(_, r)| of_words(r) && r.split(' ').count() as u64 == requests);
    those.map(|(plan, _)| sizes.get(*plan).copied()).collect()
}

/// **With `--draft-tokens 0,1` no step takes in a draft token, each client has its own tokens, and
/// a step of 1, 2, 8 or 32 requests runs in the size of as many rows**: none pays for the places of
/// draft tokens that nobody tries.
fn with_no_draft_tokens_a_step_has_a_row_a_request() -> Result<(), Error> {
    let run = with_none()?;
    let mut wrong: Vec<String> = CASES.iter().flat_map(|case| faults(run, case)).collect();
    if run.steps.iter().flatten().any(|t| t.submitted > 0) {
        wrong.push("a step took in a draft token".into());
    }
    for n in ASKED {
        let ran = ran_in(&run.records, &sizes(), n);
        println!("SIZES {n} requests: {ran:?}");
        if ran != BTreeSet::from([Some((n, n))]) {
            wrong.push(format!("steps of {n} requests ran in {ran:?}"));
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(Error::other(wrong.join("\n")))
    }
}

/// **With draft tokens no step is ready before the last one is judged, and with
/// `--draft-tokens 0,1` most are**: a rule that judges several steps at once has its session take
/// no step of a request while an output of it waits, and one that judges one step goes on as any
/// server without draft tokens. There the next step goes before the last tokens are looked at, so
/// one row runs for nobody behind each answer that a stop token ends, and behind no other.
fn a_step_is_ready_ahead_where_nobody_tries_draft_tokens() -> Result<(), Error> {
    let (some, none) = (with_drafts()?, with_none()?);
    let mut wrong = vec![];
    for (name, run, right) in [
        ("5,1", some, some.made_before == 0),
        ("0,1", none, none.made_before > none.made_after),
    ] {
        println!(
            "AHEAD {name}: {} of {} steps",
            run.made_before,
            run.records.len()
        );
        if run.records.is_empty() || run.made_before + run.made_after != run.records.len() || !right
        {
            wrong.push(format!(
                "{name}: {} of {} steps were ready ahead",
                run.made_before,
                run.records.len()
            ));
        }
    }
    let stopped = asked().concat().iter().filter(|a| a.stop.is_some()).count();
    if none.for_nobody != stopped {
        wrong.push(format!(
            "{} rows ran for nobody, and {stopped} answers ended by a stop token",
            none.for_nobody
        ));
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(Error::other(wrong.join("\n")))
    }
}

/// **The judge of the cases hears each fault by its own words, and nothing in a right run**: a
/// made-up run of the case of right draft tokens, whole, and with one thing wrong at a time.
fn the_judge_hears_each_fault() -> Result<(), Error> {
    let all = asked().concat();
    let a = &all[0];
    let from = a.prompt.len() as u64 - 1;
    let step = |place, submitted| Took {
        seed: 1,
        place,
        submitted,
        accepted: submitted,
        of_another: 0,
    };
    // A token of the prompt's step, and of each step behind it one and its draft tokens, up to the
    // end of the answer.
    let behind = a.answer().len() as u64 - 1;
    let steps: Vec<Took> = std::iter::once(step(from, 0))
        .chain((0..behind).step_by(DRAFTS as usize + 1).map(|at| {
            let drafts = DRAFTS.min(behind - at - 1);
            step(from + 1 + at, drafts)
        }))
        .collect();
    let read = ReadAnswer {
        tokens: a.answer(),
        end: "length".into(),
        usage: Some([steps.iter().map(|t| t.accepted).sum(), 0]),
    };
    let run = |read: &ReadAnswer, steps: &[Took]| Run {
        read: vec![Some(read.clone())],
        steps: steps.iter().map(|t| vec![*t]).collect(),
        ..Run::default()
    };
    let clean = faults(&run(&read, &steps), RIGHT);
    assert!(
        clean.is_empty() && right(&run(&read, &steps)).is_none(),
        "a right run: {clean:?}"
    );
    let with = |edit: fn(&mut ReadAnswer, &mut Vec<Took>)| {
        let (mut read, mut steps) = (read.clone(), steps.clone());
        edit(&mut read, &mut steps);
        faults(&run(&read, &steps), RIGHT)
    };
    type Edit = fn(&mut ReadAnswer, &mut Vec<Took>);
    let planted: [(&str, Edit); 5] = [
        (NOT_ITS_OWN, |r, _| r.tokens[7] += 1),
        (NOT_ITS_OWN, |r, _| r.end = "stop".into()),
        // The third step's last draft token was wrong, and the next step stands behind it.
        (WRONG_KEPT, |r, s| {
            s[2].accepted -= 1;
            r.usage = r.usage.map(|[right, wrong]| [right - 1, wrong + 1]);
        }),
        (OF_ANOTHER, |_, s| s[4].of_another = 1),
        (NOT_THE_USAGE, |r, _| {
            r.usage = r.usage.map(|[right, wrong]| [right - 1, wrong + 1]);
        }),
    ];
    for (name, edit) in planted {
        let wrong = with(edit);
        println!("JUDGE {name}: {wrong:?}");
        assert!(
            wrong.len() == 1 && wrong[0].contains(name),
            "{name}: {wrong:?}"
        );
    }
    // What the fake GPU says of two requests in one step, and a row of nobody: the first has a
    // right draft token and then two of another text, the second a wrong one of its own.
    let own = prompt(0, 20);
    let (last, right, other) = (own[19], tokens_after(&own, 1)[0], prompt(2, 2));
    let rows = [
        (4, last, 19),
        (4, right, 20),
        (4, other[0], 21),
        (4, other[1], 22),
        (9, last, 19),
        (9, last, 20),
        (0, 0, 0),
    ];
    let took = taken(&rows).iter().map(Took::to_string).collect::<Vec<_>>();
    assert_eq!(took, ["4:19:3:1:2", "9:19:1:0:0"]);
    // Of the sizes: two requests in a step of two, and in one of four rows; beside them steps that
    // are not asked, one of a prompt and one of another number.
    let (sizes, rows) = ([(1, 1), (2, 2), (3, 4)], |plan, rows: &str| {
        (plan, rows.to_string())
    });
    let two = [
        rows(1, "1:w:1 2:w:1"),
        rows(2, "1:w:1 2:0:3"),
        rows(0, "1:w:1"),
    ];
    assert_eq!(ran_in(&two, &sizes, 2), BTreeSet::from([Some((2, 2))]));
    let wide = [&two[..], &[rows(2, "1:w:1 2:w:1")]].concat();
    assert_eq!(
        ran_in(&wide, &sizes, 2),
        BTreeSet::from([Some((2, 2)), Some((3, 4))])
    );
    Ok(())
}

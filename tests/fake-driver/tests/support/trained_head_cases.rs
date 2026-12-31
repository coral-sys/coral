//! **What is asked of a server with a trained draft head**, whichever card it is on: whole starts
//! with a head that is right, one that is wrong, and three with a wrong wiring planted; requests,
//! and the close. The program that runs these says what its server is (`crate::SERVED`).
//!
//! The model's tokens are those of `repeating_text.rs`, and the head's kernels are in
//! `trained_head.rs`: what a pass proposes follows from the tokens and places that the plan gives
//! it. A client gets the model's own tokens whatever the head proposes, and by the model's steps
//! the cases count how many draft tokens were accepted.
use crate::fake_server::{ask, inside, takes_the_longest};
use crate::own_server::{start, Test};
use crate::story::{kind, prompt, tokens_after, Kind, Took, STEP};
use crate::trained_head::{HOW, KEPT, KINDS, PASS, WRONG};
use crate::SERVED;
use serde_json::Value;
use std::collections::BTreeSet;
use std::io::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

/// The longest first: two run at a time. Each planted wiring is a case of its own, for it has a
/// server of its own.
pub const ALL: [(&str, Test); 6] = [
    ("a_pass_on_the_neighbours_token_is_seen", || {
        is_seen(KINDS[2])
    }),
    ("a_pass_at_a_place_too_far_is_seen", || is_seen(KINDS[3])),
    ("a_pass_that_is_not_fed_is_seen", || is_seen(KINDS[4])),
    (
        "a_right_heads_draft_tokens_are_all_accepted",
        a_right_heads_draft_tokens_are_all_accepted,
    ),
    (
        "a_step_whose_texts_have_draft_tokens_runs_no_pass_behind_it",
        a_step_whose_texts_have_draft_tokens_runs_no_pass_behind_it,
    ),
    (
        "a_wrong_head_changes_no_token",
        a_wrong_head_changes_no_token,
    ),
];

/// What a server is, and what it is asked.
pub struct Served {
    /// The options of `coral serve`.
    pub options: &'static [&'static str],
    /// The requests, those of a line at once. In a text of [`Kind::AllNew`] no token comes twice,
    /// so its draft tokens are the head's alone; the lines of [`Kind::Circle`] alone have at least
    /// 20 tokens a prompt, so each of their steps has draft tokens of the text's own.
    pub asked: fn() -> Vec<Vec<Asked>>,
    /// The most draft tokens that the head makes behind a step.
    pub most: u64,
    /// Numbers of requests for which a pass has to have proposed.
    pub passes: &'static [u64],
    /// The rows of the target's step sizes, behind each of which a pass has to have kept the rows.
    pub sizes: fn() -> BTreeSet<u64>,
}

/// One request: the block of its text, the tokens of its prompt, and how many it asks for. Its
/// place in the list, counted from 1, is its seed.
pub type Asked = (u64, u64, u64);

/// Whether every text of a line has its own draft tokens from the first step on.
fn texts_alone(line: &[Asked]) -> bool {
    line.iter().all(|a| kind(a.0) == Kind::Circle && a.1 >= 20)
}

/// One step of the model, and what ran behind it: the requests of each pass that proposed, and of
/// the pass that kept its rows how many of the sampled ones it was given right, of how many, and
/// the rows it has.
struct Step {
    took: Vec<Took>,
    passes: Vec<u64>,
    kept: Vec<[u64; 3]>,
}

/// What one server did: what its steps took in, and the lines of the head.
struct Run {
    steps: Vec<Step>,
    wrong: Vec<String>,
}

/// The lines of the fake GPUs in their order.
fn read(log: &str) -> Option<Run> {
    let mut run = Run {
        steps: vec![],
        wrong: vec![],
    };
    for line in log.lines() {
        let mut words = line.split(' ').filter(|w| !w.is_empty());
        match words.next() {
            Some(STEP) => run.steps.push(Step {
                took: words.map(Took::read).collect::<Option<_>>()?,
                passes: vec![],
                kept: vec![],
            }),
            Some(PASS) => run
                .steps
                .last_mut()?
                .passes
                .push(words.next()?.parse().ok()?),
            Some(KEPT) => {
                let numbers: Vec<u64> = words.filter_map(|w| w.parse().ok()).collect();
                run.steps.last_mut()?.kept.push(numbers.try_into().ok()?);
            }
            Some(WRONG) => run.wrong.push(line.to_string()),
            _ => {}
        }
    }
    Some(run)
}

/// The seeds of the requests that `which` says yes to, by their line.
fn seeds(which: impl Fn(&[Asked], &Asked) -> bool) -> BTreeSet<u64> {
    let lines = (SERVED.asked)();
    let all = lines.iter().flat_map(|l| l.iter().map(move |a| (l, a)));
    let chosen = all.zip(1..).filter(|((l, a), _)| which(l, a));
    chosen.map(|(_, seed)| seed).collect()
}

/// The tokens that the server at `at` gives.
fn answered(at: &str, (block, len, more): Asked, seed: usize) -> Result<Vec<u64>, Error> {
    let prompt = prompt(block, len);
    let body = format!(
        r#"{{"prompt":{prompt:?},"max_tokens":{more},"temperature":0,"seed":{seed},"ignore_eos":true,"return_token_ids":true}}"#
    );
    let got = ask(at, &body)?;
    let (_, said) = got
        .split_once("\r\n\r\n")
        .ok_or(Error::other(format!("no reply: {got}")))?;
    let said: Value = serde_json::from_str(said).map_err(|_| Error::other(got.clone()))?;
    let ids = said["choices"][0]["token_ids"]
        .as_array()
        .ok_or(Error::other(format!("no tokens: {got}")))?;
    Ok(ids.iter().filter_map(Value::as_u64).collect())
}

/// The one start with a head that is always right: two cases read it.
fn right() -> Result<&'static Run, Error> {
    static RIGHT: OnceLock<Result<Run, String>> = OnceLock::new();
    let run = RIGHT.get_or_init(|| ran(KINDS[0], usize::MAX).map_err(|e| e.to_string()));
    run.as_ref().map_err(|e| Error::other(e.clone()))
}

/// A server with the head `how`, the first `lines` of [`Served::asked`], and the close: every
/// client has the model's own tokens, and nothing was refused. No step ends before all requests of
/// a line are there.
fn ran(how: &str, lines: usize) -> Result<Run, Error> {
    // Two cases may run the same server side by side.
    static STARTS: AtomicUsize = AtomicUsize::new(0);
    let nth = STARTS.fetch_add(1, Ordering::Relaxed);
    let hold = std::env::temp_dir().join(format!("coral-head-hold-{}-{nth}", std::process::id()));
    let hold_at = hold.to_string_lossy();
    let mut args = vec![HOW, how, "--hold", &hold_at];
    args.extend_from_slice(SERVED.options);
    let running = start(&args)?;
    let (mut seed, mut wrong) = (0, vec![]);
    let all = (SERVED.asked)();
    for line in all.iter().take(lines) {
        while inside(&running.at)? > 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
        std::fs::write(&hold, b"")?;
        let said: Vec<_> = std::thread::scope(|s| {
            let at = &running.at;
            let one = |(i, a): (usize, &Asked)| {
                let (a, seed) = (*a, seed + i + 1);
                s.spawn(move || answered(at, a, seed))
            };
            let sent: Vec<_> = line.iter().enumerate().map(one).collect();
            // A client that is done by now was refused, and says so below.
            let mut here = Ok(0);
            while matches!(here, Ok(n) if n < line.len()) && !sent.iter().any(|t| t.is_finished()) {
                std::thread::sleep(Duration::from_millis(2));
                here = inside(at);
            }
            std::fs::remove_file(&hold)?;
            here?;
            let all = sent
                .into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))));
            Ok::<_, Error>(all.collect())
        })?;
        for ((block, len, more), said) in line.iter().zip(said) {
            match said {
                Ok(said) if said == tokens_after(&prompt(*block, *len), *more) => {}
                Ok(_) => wrong.push(format!(
                    "head {how}: the client of block {block} has other tokens than the model's"
                )),
                Err(why) => wrong.push(format!("head {how}: the client of block {block}: {why}")),
            }
        }
        if !wrong.is_empty() {
            break;
        }
        seed += line.len();
    }
    if wrong.is_empty() {
        takes_the_longest(&running)?;
    }
    let (said, code, log) = running.ended()?;
    if !wrong.is_empty() {
        // What the server itself says of it, without the lines of its steps.
        let own = |l: &&str| ![STEP, PASS, KEPT].contains(&l.split(' ').next().unwrap_or(""));
        let last: Vec<&str> = log.lines().filter(own).collect();
        eprintln!("{}", last[last.len().saturating_sub(12)..].join("\n"));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(code, Some(0), "{said:#?}");
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    println!("COUNTS head {how}: {counts}");
    for none in [
        "records_refused=0",
        "batches_retried_without_drafts=0",
        "passes_refused=0",
    ] {
        assert!(counts.split(' ').any(|c| c == none), "not {none}: {counts}");
    }
    let cached = counts
        .split(' ')
        .find_map(|c| c.strip_prefix("prompt_tokens_cached=")?.parse().ok());
    let some = lines < all.len();
    assert!(
        some || cached > Some(0),
        "no chat went on over its kept text"
    );
    let run = read(&log).ok_or(Error::other("a line of the fake GPUs does not read"))?;
    assert!(
        run.steps.iter().any(|s| !s.passes.is_empty()),
        "no draft token was picked by the head: is the kernel's symbol still the one of `trained_head.rs`?"
    );
    Ok(run)
}

/// Of the requests whose texts have no token twice: the draft tokens that the steps took in, those
/// of them that were accepted, the most of one step, and the steps.
fn of_the_head_alone(run: &Run) -> [u64; 4] {
    let new = seeds(|_, a| kind(a.0) == Kind::AllNew);
    let took: Vec<_> = run
        .steps
        .iter()
        .flat_map(|s| &s.took)
        .filter(|t| new.contains(&t.seed))
        .collect();
    let sum = |f: fn(&Took) -> u64| took.iter().map(|t| f(t)).sum::<u64>();
    [
        sum(|t| t.submitted),
        sum(|t| t.accepted),
        took.iter().map(|t| t.submitted).max().unwrap_or(0),
        took.len() as u64,
    ]
}

/// The tokens that those requests ask for.
fn tokens_of_them() -> u64 {
    (SERVED.asked)()
        .concat()
        .iter()
        .filter(|a| kind(a.0) == Kind::AllNew)
        .map(|a| a.2)
        .sum()
}

/// **From the boot to the close with a head that is always right**: each request has the model's
/// own tokens in fewer steps than tokens, every draft token of a text without a repeat is accepted,
/// each pass was given the rows that the model's step left, passes of many sizes ran, and behind
/// each step size of the target one that keeps its rows.
fn a_right_heads_draft_tokens_are_all_accepted() -> Result<(), Error> {
    let run = right()?;
    let [submitted, accepted, most, steps] = of_the_head_alone(run);
    let passes: BTreeSet<u64> = run.steps.iter().flat_map(|s| s.passes.clone()).collect();
    let kept: Vec<[u64; 3]> = run.steps.iter().flat_map(|s| s.kept.clone()).collect();
    let behind: BTreeSet<u64> = kept.iter().map(|k| k[2]).collect();
    println!("right: {submitted} draft tokens, {accepted} accepted, {most} at the most, {steps} steps of requests for {} tokens; passes of {passes:?} requests, {} that keep, behind steps of {behind:?} rows", tokens_of_them(), kept.len());
    assert!(run.wrong.is_empty(), "{}", run.wrong.join("\n"));
    assert!(kept.iter().any(|k| k[1] > 0), "no pass kept a sampled row");
    assert_eq!(
        (submitted, most),
        (accepted, SERVED.most),
        "each draft token, and the most of a request behind a large step"
    );
    assert!(
        2 * steps < tokens_of_them(),
        "{steps} steps for {} tokens",
        tokens_of_them()
    );
    assert!(
        SERVED.passes.iter().all(|n| passes.contains(n)),
        "passes of {passes:?} requests"
    );
    let never: Vec<u64> = (SERVED.sizes)().difference(&behind).copied().collect();
    assert!(
        never.is_empty(),
        "no pass behind the steps of {never:?} rows"
    );
    Ok(())
}

/// **Where each text has draft tokens of its own the plan of the first part runs alone**: behind
/// such a step one pass keeps the rows and none proposes, and the next step takes in the text's own
/// draft tokens. In a line with one text that has none, passes do propose.
fn a_step_whose_texts_have_draft_tokens_runs_no_pass_behind_it() -> Result<(), Error> {
    let run = right()?;
    let alone = seeds(|line, _| texts_alone(line));
    let of = |s: &&Step| !s.took.is_empty() && s.took.iter().all(|t| alone.contains(&t.seed));
    let (texts, others): (Vec<&Step>, Vec<&Step>) = run.steps.iter().partition(|s| of(s));
    let proposing = |all: &[&Step]| all.iter().filter(|s| !s.passes.is_empty()).count();
    let submitted: u64 = texts
        .iter()
        .flat_map(|s| &s.took)
        .map(|t| t.submitted)
        .sum();
    println!(
        "{} steps of texts alone with {submitted} draft tokens, a proposing pass behind {}; of {} other steps behind {}",
        texts.len(), proposing(&texts), others.len(), proposing(&others)
    );
    assert!(submitted > 0 && proposing(&others) > 0);
    let wrong: Vec<_> = texts
        .iter()
        .filter(|s| !s.passes.is_empty())
        .map(|s| &s.took)
        .collect();
    assert!(
        wrong.is_empty(),
        "passes that propose behind steps of texts alone: {wrong:?}"
    );
    // How many tokens a request still wants behind this step.
    let asked = (SERVED.asked)().concat();
    let left = |t: &Took| {
        let (_, prompt, more) = asked[usize::try_from(t.seed - 1).unwrap_or(usize::MAX)];
        (prompt + more).saturating_sub(t.place + t.accepted + 2)
    };
    // Behind a step that ends every answer in it nobody goes on, and no pass has to run.
    let goes_on = |s: &&&Step| s.took.iter().any(|t| left(t) > 0);
    let without: Vec<_> = texts
        .iter()
        .filter(goes_on)
        .filter(|s| s.kept.len() != 1)
        .map(|s| &s.took)
        .collect();
    assert!(
        without.is_empty(),
        "steps without one pass that keeps their rows: {without:?}"
    );
    Ok(())
}

/// The control: with a head that is never right nothing of it is accepted, and each client has the
/// same tokens.
fn a_wrong_head_changes_no_token() -> Result<(), Error> {
    let run = ran(KINDS[1], usize::MAX)?;
    let [submitted, accepted, ..] = of_the_head_alone(&run);
    println!("wrong: {submitted} draft tokens, {accepted} accepted");
    assert!(
        submitted > 0 && accepted == 0,
        "{submitted} draft tokens, {accepted} accepted"
    );
    Ok(())
}

/// How many lines of [`Served::asked`] a start with a planted wiring is asked: each fault shows at
/// the first requests.
const FEW: usize = 5;

/// **Planted: a pass that is given another row's token, a place that is not its own, or not what
/// the pass before proposed.** Each time the clients have the model's tokens, and the head's lines
/// or the rejected draft tokens name the fault.
fn is_seen(how: &str) -> Result<(), Error> {
    let run = ran(how, FEW)?;
    let [submitted, accepted, ..] = of_the_head_alone(&run);
    println!(
        "{how}: {} rows named, {} of {submitted} draft tokens rejected: {:?}",
        run.wrong.len(),
        submitted - accepted,
        run.wrong.first()
    );
    assert!(
        !run.wrong.is_empty() && (accepted < submitted || how == KINDS[3]),
        "not seen: {how}"
    );
    Ok(())
}

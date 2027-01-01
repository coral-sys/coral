//! **A row whose numbers are no numbers ends its own request alone, also in a step of a hundred and
//! more**, with tables of 256 requests and one program for a step of answers: the test of
//! `both/sick.rs`, in a process of its own.
//!
//! What the look at each entry cannot see: if a page of the sick request stood in the list of
//! another one, that request would count as sick as well, since it goes on from numbers that are
//! none. Its words tell that, which every well request here is held to, and
//! `lemma_record_page_kept` is what forbids it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{planted, said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{start_for, Running, WebReply};
use coral_tpu_sim::llama::twin::PAGE;
use coral_tpu_sim::model::{prompt, VOCAB};
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::telling::{SeenResults, StepSeen};
use coral_tpu_sim::texts::Emitted;
use std::collections::BTreeSet;
use std::sync::LazyLock;

#[path = "both/sick.rs"]
mod both;

/// The embedding as a program takes it, and its width.
const EMBEDDING: (Element, u64) = (Element::U16, 128);

/// Whether every chip has the words that were picked, or the first one alone.
const PICKS_ON_EVERY_CHIP: bool = false;

/// The length of the second well prompt. The longer sick one is that prompt and one word more.
const LONG: usize = 20;

/// 140 prompts and more whose words, and whose answers', leave one word of the vocabulary free: the
/// first one, which no prompt has.
static ALL: LazyLock<Vec<Sure>> = LazyLock::new(|| {
    let short = Sure::found::<Model>(700_000, &[4, 5, 6, 7, 8], 160, 5);
    let mut all: Vec<Sure> = short
        .into_iter()
        .filter(|s| !s.words.contains(&0))
        .collect();
    assert!(all.len() >= 140, "{} prompts", all.len());
    let long = Sure::found::<Model>(800_000, &[LONG], 8, 5);
    let long = long.into_iter().find(|s| !s.words.contains(&0));
    all.insert(1, long.expect("a long prompt without the sick word"));
    all
});

fn well() -> Vec<Sure> {
    ALL.clone()
}

/// Some of the well ones once more.
fn later() -> Vec<Sure> {
    well()[..12].to_vec()
}

/// This model has no states and no choices. **The short sick prompt, of 3 words, stood in a step
/// with a hundred requests and more**: no well prompt is as short.
fn looked(seen: &SeenResults) {
    assert!(seen.taken_again == 0 && seen.lists.is_empty());
    let steps = said::<both::SickWord>().steps();
    let sick = |s: &&StepSeen| s.requests.iter().any(|r| r.0 > 1 && r.1 == 3);
    let beside: Vec<(usize, usize)> = steps
        .iter()
        .filter(sick)
        .map(|s| (s.size, s.requests.len()))
        .collect();
    println!("rows and requests of the steps with the short sick prompt: {beside:?}");
    assert!(beside.iter().any(|s| s.1 >= 100), "{beside:?}");
    let whole = steps.iter().filter(|s| s.size <= 256).count();
    println!("{whole} of {} steps were one program", steps.len());
    assert!(whole > 0, "no step of answers beside or behind a sick row");
}

/// `text` in which each row has a NaN once the row `down` places before it has one in what the
/// embedding gives. Nothing else changes: the difference of a number and itself is 0. `None`: it is
/// not the first program of a step of [`LEAKY`] rows.
fn reaches(text: &str, down: u64) -> Option<String> {
    let row = |rows: u64| format!("tensor<{rows}x{}xbf16>", EMBEDDING.1);
    let (all, end) = (row(LEAKY), LEAKY - down);
    let of_words = format!("ui16 [{VOCAB}, {}]", EMBEDDING.1);
    if !text.contains(&of_words) {
        return None;
    }
    let is = |l: &&str| l.ends_with(&format!(" -> {all}"));
    let embedded = text.lines().find(is)?;
    let (name, _) = embedded.trim().split_once(" = ")?;
    let cut = |made: &str, from: u64, to: u64| {
        format!(
            "  {made} = \"stablehlo.slice\"(%own) <{{start_indices = array<i64: {from}, 0>, limit_indices = array<i64: {to}, {}>, strides = array<i64: 1, 1>}}> : ({all}) -> {}",
            EMBEDDING.1,
            row(to - from)
        )
    };
    let leaky = [
        embedded.replacen(name, "%own", 1),
        // The first rows have none so far before them: each of them stands for itself.
        cut("%behind", 0, down),
        cut("%before", 0, end),
        format!(
            "  %moved = \"stablehlo.concatenate\"(%behind, %before) <{{dimension = 0 : i64}}> : ({}, {}) -> {all}",
            row(down),
            row(end)
        ),
        format!("  %zeros = \"stablehlo.subtract\"(%moved, %moved) : ({all}, {all}) -> {all}"),
        format!("  {name} = \"stablehlo.add\"(%own, %zeros) : ({all}, {all}) -> {all}"),
    ];
    Some(text.replacen(embedded, &leaky.join("\n"), 1))
}

/// The rows of the step behind the one with the sick row, which takes prompts.
const LEAKY: u64 = 1_024;

/// The same chips once more, each with a log of its own: with the emitter's programs, and with some
/// in which a sick row reaches the one so many places behind it.
macro_rules! sick_answers {
    ($($(#[$doc:meta])* $name:ident, $down:expr;)*) => {$(
        $(#[$doc])*
        struct $name;
        impl Programs for $name {
            fn of(p: &Emitted) -> (ProgramWire, String) {
                let (wire, text) = EmittedPrograms::of(p);
                let down: Option<u64> = $down;
                let leaky = down.and_then(|down| reaches(&text, down));
                (wire, leaky.unwrap_or(text))
            }
            fn sick_word() -> Option<u32> {
                Some(both::sick_word())
            }
            fn sent(_chip: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
                both::with_the_sick_row(of, bytes)
            }
        }
    )*};
}
sick_answers! {
    SickAnswer, None;
    /// The row behind the sick one is an answer's: every request has one row, and there are more
    /// than a hundred.
    ReachesAnAnswer, Some(1);
    /// It is in the middle of a prompt.
    ReachesAPrompt, Some(512);
}

/// The length of the prompts whose answer has the sick word in it: no other request gets so long.
const ANSWERS: usize = 30;

/// **A row that gets sick in a step of answers ends its own request alone.** The first sick prompts
/// end in the step that takes them, so none of their rows is in a step that is one program. These
/// four prompts are well, and their second to fourth word is the sick one: the row behind it stands
/// in a step of answers, among more than a hundred others.
///
/// Eight long prompts come behind the first step of answers, while the step with the row of the
/// first sick word waits. They go in by the step behind that one, which is launched before the host
/// has read that a row is sick: that request has a row there too, which is fed what the sick row
/// picked.
fn answers<P: Programs>(server: &Running, sick: &[Sure]) -> [Vec<WebReply>; 2] {
    let all = [sick, &BESIDE].concat();
    let rows: usize = all.iter().map(|s| s.prompt.len()).sum();
    assert!(rows <= 1_024, "{rows} rows do not go into one step");
    let first_answers = |s: &StepSeen| s.size <= 256 && s.requests.contains(&(1, ANSWERS + 1));
    let load = || server.together::<P>(&all);
    let (replies, late) = server.behind::<P, _>(load, 100, first_answers, &LATE);
    [replies, late]
}

/// The well ones that are asked with them. All of these prompts go into one step: they are short
/// enough, and each has another first page. A prompt whose first page another one has as well would
/// wait for it and come a step later, into the one with the sick row.
static BESIDE: LazyLock<Vec<Sure>> = LazyLock::new(|| {
    let mut first: BTreeSet<Vec<u32>> = sick_answers().iter().map(first_page).collect();
    assert_eq!(first.len(), sick_answers().len());
    let mut beside = ALL.clone();
    beside.retain(|s| first.insert(first_page(s)));
    beside.truncate(120);
    assert_eq!(beside.len(), 120);
    beside
});

fn first_page(of: &Sure) -> Vec<u32> {
    of.prompt[..PAGE].to_vec()
}

/// The four prompts with a sick word among the words of their answer.
fn sick_answers() -> [Sure; 4] {
    [901_230, 902_368, 902_480, 904_506].map(|seed| Sure::of(prompt(seed, ANSWERS), 5))
}

/// The eight long prompts.
static LATE: LazyLock<Vec<Sure>> = LazyLock::new(|| {
    let mut late = Sure::found::<Model>(950_000, &[LATE_LONG], 16, 1);
    late.retain(|s| !s.words.contains(&both::sick_word()));
    late.truncate(8);
    assert_eq!(late.len(), 8);
    late
});
const LATE_LONG: usize = 200;

#[test]
fn a_row_that_gets_sick_in_a_step_of_answers_ends_its_own_request_alone() {
    let server = start_for::<Model, SickAnswer>("sick-answer").unwrap_or_else(|e| panic!("{e:#?}"));
    let sick = sick_answers();
    let at = sick.each_ref().map(|s| {
        let at = s.words.iter().position(|w| *w == both::sick_word());
        at.filter(|at| (1..4).contains(at))
            .expect("the sick word behind the first one")
    });
    let [replies, late] = answers::<SickAnswer>(&server, &sick);
    Running::held_to(&LATE, &late);
    let (ended, others) = replies.split_at(sick.len());
    for ((one, reply), at) in sick.iter().zip(ended).zip(at) {
        println!("SICK behind word {at}: {}", reply.0);
        let says = "the engine faulted: the request was not finished";
        assert!(reply.0.contains(says), "{reply:?}");
        // What it says of words, if anything, is right up to the sick one.
        let words = reply.words().unwrap_or_default();
        assert!(
            words.len() <= at + 1 && one.words.starts_with(&words),
            "{reply:?}"
        );
    }
    assert_eq!(others.len(), BESIDE.len());
    for (one, reply) in BESIDE.iter().zip(others) {
        assert_eq!(reply.words().as_ref(), Some(&one.words), "{reply:?}");
    }

    // The row of the sick word: the request is as long as its prompt and the words up to that one.
    let lengths = at.map(|at| ANSWERS + at + 1);
    let steps = said::<SickAnswer>().steps();
    for s in &steps {
        let rows: usize = s.requests.iter().map(|r| r.0).sum();
        let pieces = s.requests.iter().filter(|r| r.0 > 1).count();
        println!(
            "a step of {}: {rows} rows of {} requests, {pieces} pieces of prompts",
            s.size,
            s.requests.len()
        );
    }
    let has = |s: &&StepSeen| {
        s.requests
            .iter()
            .any(|r| r.0 == 1 && lengths.contains(&r.1))
    };
    let beside: Vec<(usize, usize)> = steps
        .iter()
        .filter(has)
        .map(|s| (s.size, s.requests.len()))
        .collect();
    println!("rows and requests of the steps with a row as long as a sick one: {beside:?}");
    assert!(
        beside.iter().any(|s| s.0 <= 256 && s.1 >= 100),
        "{beside:?}"
    );
    let seen = said::<SickAnswer>().seen();
    println!(
        "{} entries are as without the NaNs, {} of the sick requests are others, {} of them in a \
         program before the tables, {} of anyone else",
        seen.same,
        seen.sick,
        seen.told_later,
        seen.unlike.len()
    );
    assert!(seen.same > 0 && seen.sick > 0);
    assert!(
        seen.told_later > 0,
        "the next step had no row behind the sick one"
    );
    assert_eq!(seen.unlike, Vec::<String>::new());
    server.right(&later());
}

/// Holds that what a sick row leaves in a row of another request is counted as anyone else's, also
/// in a program that runs before the tables say whose the row is. Gives what the look says of each
/// such row.
fn told_of<P: Programs>(name: &'static str) -> Vec<String> {
    let server = start_for::<Model, P>(name).unwrap_or_else(|e| panic!("{e:#?}"));
    // Whoever is reached has other words, so nobody is held to them.
    let _ = answers::<P>(&server, &sick_answers());
    let (programs, runs) = planted::<Model, P>();
    println!("{name}: {programs} programs with the leak, {runs} runs of them");
    assert!(programs > 0 && runs > 0);
    let unlike = said::<P>().seen().unlike;
    let whose = |one: &String| one.rsplit("; ").next().map(str::to_string);
    let mut rows: Vec<String> = unlike.iter().filter_map(whose).collect();
    rows.dedup();
    let first = rows.first().expect("the look does not see it");
    println!(
        "{name}: {} entries of anyone else, first of {first}",
        unlike.len()
    );
    // Nobody but the sick ones is sick before the leak.
    assert!(first.ends_with("and well up to there"), "{first}");
    rows
}

/// **A leak into the middle of another request's prompt is seen, by whose row it is.**
#[test]
fn a_sick_row_that_reaches_another_prompt_is_seen() {
    let rows = told_of::<ReachesAPrompt>("sick-to-prompt");
    let is = |one: &&String| {
        one.contains("with the host's token") && one.contains(", is a row of request")
    };
    let is = |one: &&String| is(one) && one.ends_with("and well up to there");
    assert!(rows.iter().any(|one| is(&one)), "{rows:?}");
}

/// **A leak into a row that gives another request its next word is seen, by whose row it is.**
#[test]
fn a_sick_row_that_reaches_another_answer_is_seen() {
    let rows = told_of::<ReachesAnAnswer>("sick-to-answer");
    let is = |one: &&String| {
        one.contains("fed on the chips from pick") && one.contains(", is the last row of request")
    };
    let is = |one: &&String| is(one) && one.ends_with("and well up to there");
    assert!(rows.iter().any(|one| is(&one)), "{rows:?}");
}

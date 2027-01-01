//! **A token that the chips feed themselves**, in the server for eight v6e chips. Two steps are
//! under way, and the host still gives the token of a row where it has read it in time. Here the
//! program of a step of answers is another one: the host's token never reaches it, and each row
//! takes a pick of the step before, which chip 0 kept. So a right word behind the first one can
//! only have come by the feed.
//!
//! The requests come one after the other. A step then gives one pick, at place 0, which is what the
//! host's words name for a row that it does not feed.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::otherwise::{planted, with_name, Otherwise};
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};

/// The emitted programs, but for the steps of answers, which take their tokens by the feed alone.
struct ByTheFeedAlone;

/// The text of `p` where a row is fed if the host's token is not 0, and the host's token is always
/// 0: the word that says who is fed gives its place to the tokens, and theirs is taken by the
/// places of the picks, which are 0. A row whose token is 0 has it either way. `None`: `p` is no
/// step of answers.
fn by_the_feed_alone(p: &Emitted) -> Option<String> {
    if planted(p, Otherwise::ReadsBefore).1 == 0 {
        return None;
    }
    let at = |name| {
        let of = p.tables.iter().find(|t| t.0 == name);
        format!("%arg{}", of.expect("a table of the feed").1)
    };
    let [token, fed, place] = ["tok", "fed", "src"].map(at);
    let one = |line: &str| {
        // The line that names the arguments stays.
        if line.contains(&format!("{fed}:")) {
            return line.to_string();
        }
        let line = with_name(line, &fed, "%whoisfed");
        let line = with_name(&line, &token, &place);
        with_name(&line, "%whoisfed", &token)
    };
    let text: String = p.text.split_inclusive('\n').map(one).collect();
    assert_ne!(text, p.text, "{} never looks at the words", p.name);
    Some(text)
}

impl Programs for ByTheFeedAlone {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        (wire, by_the_feed_alone(p).unwrap_or(text))
    }
}

/// **Eight requests, one after the other, have their words by the feed alone.**
#[test]
fn a_token_that_only_the_chips_have_is_the_right_one() {
    const WORDS: usize = 8;
    let of = all_of::<Model>();
    let changed = of.iter().filter(|p| by_the_feed_alone(p).is_some());
    println!(
        "{} of {} programs never see the host's token",
        changed.count(),
        of.len()
    );
    let all = Sure::found::<Model>(2_400_000, &[3, 5, 8, 13, 21, 30, 40, 50], 8, WORDS);
    let server =
        start_for::<Model, ByTheFeedAlone>("twin-by-feed").unwrap_or_else(|e| panic!("{e:#?}"));
    for one in &all {
        server.right(std::slice::from_ref(one));
    }
    reached::<Model, ByTheFeedAlone>();
    let steps = said::<ByTheFeedAlone>().steps();
    let answers = steps.iter().filter(|s| s.size == 32);
    let answers = answers.filter(|s| s.requests.len() == 1 && s.requests[0].0 == 1);
    let fed = answers.count();
    // The first word comes of the step that ends the prompt.
    let other_than_0 = all.iter().flat_map(|s| &s.words[..WORDS - 1]);
    let other_than_0 = other_than_0.filter(|w| **w != 0).count();
    println!("{fed} steps of answers of one row; {other_than_0} of their tokens are not 0, so they came by the feed");
    assert!(fed >= all.len() * (WORDS - 1) && other_than_0 > fed / 2);
}

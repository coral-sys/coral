//! **A chat finds the pages of its own answers again**, on the server for eight v6e chips with as
//! many steps under way as that target has. A step then takes its token from the picks that chip 0
//! kept, and the host learns that token later, from a pick of 64 bits. A page goes to the prefix
//! cache only under tokens that the host knows, so a server that never learned them would give
//! right words and find no answer again.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::{says_steps_under_way, start_for};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::small::{SmallModel, TwinWhole as Model};
use coral_tpu_sim::sure::Sure;

/// The words of each answer.
const WORDS: usize = 8;
/// The turns of the chat.
const TURNS: usize = 3;

/// What the user says behind `text`, `n` words of the first seed for which the answer may be asked.
fn turn(text: &[u32], n: usize) -> Sure {
    (0..4_000)
        .find_map(|s| Sure::by::<Model>([text, &prompt(5_000_000 + s, n)].concat(), WORDS).ok())
        .expect("a turn whose words may be asked")
}

/// The number that a line of the server's counts gives for `name`.
fn count(lines: &[String], name: &str) -> usize {
    let from = format!(" {name}=");
    let found = lines.iter().find_map(|l| l.split_once(&*from));
    let digits = |c: &char| c.is_ascii_digit();
    let n: String = found.expect(name).1.chars().take_while(digits).collect();
    n.parse().expect(name)
}

/// Each turn has its words, and finds every whole page of the text before it, answers among them.
#[test]
fn each_turn_finds_the_answers_before_it() {
    says_steps_under_way::<Model>();
    let page = usize::try_from(Model::PAGE_ROWS).expect("a page");
    let mut turns = vec![turn(&[], 21)];
    while let Some(last) = turns.last().filter(|_| turns.len() < TURNS) {
        let text = [&last.prompt[..], &last.words].concat();
        turns.push(turn(&text, 3));
    }
    let server = start_for::<Model, EmittedPrograms>("chat").unwrap_or_else(|e| panic!("{e:#?}"));
    let replies: Vec<_> = turns
        .iter()
        .flat_map(|t| server.asked(std::slice::from_ref(t)))
        .collect();
    let found: Vec<usize> = replies.iter().map(|r| r.had() as usize).collect();
    let (code, lines) = server.ended();
    let lost = count(&lines, "requests_not_reusable");
    // The last word of an answer takes no place.
    let ran = turns.iter().map(|t| t.prompt.len() + WORDS - 1);
    let whole = ran.map(|n| n / page * page);
    let want: Vec<usize> = [0].into_iter().chain(whole).take(TURNS).collect();
    let right = turns.iter().zip(&replies);
    let right: Vec<bool> = right
        .map(|(t, r)| r.words().as_ref() == Some(&t.words))
        .collect();
    println!("CHAT words right {right:?}, tokens found {found:?} of {want:?}, texts lost {lost}");
    println!("{lines:#?}");
    assert_eq!(code, 0);
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    assert_eq!((right, found, lost), (vec![true; TURNS], want, 0));
}

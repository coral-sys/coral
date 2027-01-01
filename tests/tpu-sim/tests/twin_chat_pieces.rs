//! **A chat whose prompt was read in two pieces finds all its pages again**, on the server for
//! eight v6e chips with as many steps under way as that target has. The prompts of all chats
//! together are longer than the largest step, so the server cuts some. With two steps under way the
//! first piece comes home when the request's first own step is out already and waits for the token
//! of the second one. That piece gives no token, and none was lost.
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

/// The chats, the words of each first prompt, and those of each answer. The first step may take a
/// few of them before the others are there; the rest still has more words than a step has rows.
const CHATS: usize = 22;
const LONG: usize = 140;
const WORDS: usize = 4;

/// What each chat says behind its first answer, `n` words of the first seed for which the second
/// answer may be asked.
fn second_turns(first: &[Sure], n: usize) -> Vec<Sure> {
    let one = |t: &Sure| {
        let text = [&t.prompt[..], &t.words].concat();
        (0..4_000)
            .find_map(|s| {
                Sure::by::<Model>([&text[..], &prompt(8_000_000 + s, n)].concat(), WORDS).ok()
            })
            .expect("a turn whose words may be asked")
    };
    std::thread::scope(|s| {
        let asked: Vec<_> = first.iter().map(|t| s.spawn(move || one(t))).collect();
        let found = asked.into_iter().map(|t| t.join().expect("a sure turn"));
        found.collect()
    })
}

/// The number that a line of the server's counts gives for `name`.
fn count(lines: &[String], name: &str) -> usize {
    let from = format!(" {name}=");
    let found = lines.iter().find_map(|l| l.split_once(&*from));
    let digits = |c: &char| c.is_ascii_digit();
    let n: String = found.expect(name).1.chars().take_while(digits).collect();
    n.parse().expect(name)
}

#[test]
fn a_prompt_in_two_pieces_loses_no_page() {
    says_steps_under_way::<Model>();
    let page = usize::try_from(Model::PAGE_ROWS).expect("a page");
    let first = Sure::found::<Model>(5_500_000, &[LONG], CHATS, WORDS);
    let second = second_turns(&first, 3);
    let server = start_for::<Model, EmittedPrograms>("pieces").unwrap_or_else(|e| panic!("{e:#?}"));
    server.right(&first);
    // A piece of several rows that ends before its prompt does.
    let steps = said::<EmittedPrograms>().steps();
    let rows = steps.iter().flat_map(|s| &s.requests);
    let cut = rows.filter(|r| r.0 > 1 && r.1 < LONG).count();
    let replies = server.right(&second);
    let found: Vec<usize> = replies.iter().map(|r| r.had() as usize).collect();
    let (code, lines) = server.ended();
    let lost = count(&lines, "requests_not_reusable");
    // The last word of an answer takes no place.
    let whole = (LONG + WORDS - 1) / page * page;
    println!("PIECES {cut} pieces end before their prompt, tokens found {found:?} of {whole} each, texts lost {lost}");
    println!("{lines:#?}");
    assert_eq!(code, 0);
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    assert!(cut > 0, "no prompt was cut, so this shows nothing");
    assert_eq!((found, lost), (vec![whole; CHATS], 0));
}

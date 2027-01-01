//! **One program a step beside a program a layer**: two servers in one process are asked the same
//! prompts at once, and their words are held against each other, and against the separate program.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::small::{MergedInRanks, WholeInRanks};
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::Emitted;
use coral_plan_schema::program::ProgramWire;
use std::collections::BTreeSet;

/// The same programs under another name, so that what the chips of the two servers say is kept
/// apart.
struct ALayerAProgram;

impl Programs for ALayerAProgram {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }
}

/// Seeds and lengths of the prompts: one goes in by pieces, and two begin alike.
const PROMPTS: [(u64, usize); 9] = [
    (3_014, 3),
    (4_010, 8),
    (5_013, 13),
    (6_011, 17),
    (7_011, 21),
    (8_001, 30),
    (9_060, 40),
    (10_024, 5),
    (11_000, 9),
];

/// Ways to draw a word, each with a seed: every cut has one.
const SETTINGS: [&str; 4] = [
    r#""temperature":1.0,"seed":11"#,
    r#""temperature":0.7,"top_p":0.6,"seed":12"#,
    r#""temperature":1.3,"top_k":4,"seed":13"#,
    r#""temperature":1.0,"min_p":0.2,"seed":14"#,
];

/// The words that `server` draws behind `prompt`.
fn server_draws(server: &Running, prompt: &[u32], how: &str) -> Vec<u32> {
    let reply = server.ask_by(prompt, 8, how);
    reply.words().unwrap_or_else(|| panic!("{}", reply.0))
}

/// **The likeliest words and drawn ones are the same in both forms**, and the likeliest are right.
#[test]
fn both_forms_have_the_same_words() {
    let mut all = Sure::all(PROMPTS, 8).to_vec();
    let begins = all[3].prompt.clone();
    let more = (0..2_000)
        .find_map(|s| Sure::by::<MergedInRanks>([&begins[..], &prompt(s, 4)].concat(), 8).ok());
    all.push(more.expect("a prompt that begins alike"));
    let layers =
        start_for::<MergedInRanks, ALayerAProgram>("layers").unwrap_or_else(|e| panic!("{e:#?}"));
    let whole =
        start_for::<WholeInRanks, EmittedPrograms>("whole").unwrap_or_else(|e| panic!("{e:#?}"));
    let (a, b) = std::thread::scope(|s| {
        let (a, b) = (
            s.spawn(|| layers.right(&all)),
            s.spawn(|| whole.right(&all)),
        );
        (a.join().expect("answers"), b.join().expect("answers"))
    });
    // Drawn words, which no separate program gives: the two forms against each other.
    let drawn = std::thread::scope(|s| {
        [&layers, &whole]
            .map(|server| {
                let each = all
                    .iter()
                    .take(4)
                    .flat_map(|one| SETTINGS.map(|how| (one, how)));
                let ask = |(one, how): (&Sure, &'static str)| {
                    let prompt = one.prompt.clone();
                    s.spawn(move || server_draws(server, &prompt, how))
                };
                each.map(ask).collect::<Vec<_>>()
            })
            .map(|all| {
                let words = all.into_iter().map(|t| t.join().expect("a reply"));
                words.collect::<Vec<Vec<u32>>>()
            })
    });
    println!("{} answers of drawn words", drawn[0].len());
    assert_eq!(drawn[0], drawn[1]);
    let different: BTreeSet<_> = drawn[0].iter().collect();
    assert!(different.len() > SETTINGS.len(), "nothing was drawn");
    let mut same = 0;
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.words(), y.words());
        same += x.words().expect("words").len();
    }
    println!(
        "{same} of {} words are the same in both forms",
        8 * all.len()
    );
    // Which programs ran: a step of answers was one, several times.
    let runs = [
        said::<ALayerAProgram>().runs(),
        said::<EmittedPrograms>().runs(),
    ];
    println!("runs {runs:?}");
    let whole = runs[1]
        .iter()
        .filter(|(name, _)| !runs[0].contains_key(*name));
    let whole: Vec<u64> = whole.map(|(_, n)| *n).collect();
    assert!(whole.len() == 1 && whole[0] > 0, "{whole:?}");
    assert_eq!(same, 8 * all.len());
}

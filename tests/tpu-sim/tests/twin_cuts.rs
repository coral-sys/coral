//! **Prompts that are cut at any row**, in the small twin of the server for eight v6e chips, with
//! two steps under way: a step takes of a prompt just as many rows as it has room for, so the next
//! piece goes on inside a page that the first one began. Chats come back with their answer and more
//! words behind it, and what they had is found again.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::llama::twin::PAGE;
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::telling::StepSeen;

#[path = "both/together.rs"]
mod together;
use together::{all_right, sures};

/// The words of each answer.
const WORDS: usize = 5;
/// The words that a chat's next turn has behind the last answer. With them every prompt has an even
/// number of words, so a piece that ends behind an odd one was cut inside a page of two.
const MORE: usize = 31;

/// The turns of a chat, each the one before, its answer and more words.
fn chat(n: u64, turns: usize) -> Vec<Sure> {
    let first = sures(10_000_000 + 1_000 * n, &[38], 1, WORDS).remove(0);
    let mut all = vec![first];
    for turn in 1..turns as u64 {
        let last = &all[all.len() - 1];
        let next = |s: u64| {
            let own = prompt(20_000_000 + 100_000 * n + 10_000 * turn + s, MORE);
            Sure::by::<Model>(
                [&last.prompt[..], &last.words[..], &own[..]].concat(),
                WORDS,
            )
            .ok()
        };
        all.push((0..1_000).find_map(next).expect("a next turn"));
    }
    all
}

/// **Eight chats of four turns beside long prompts and running answers have their words, and find
/// all that they had.** Each round is more than two steps of 1,024 rows, so prompts are cut where a
/// step is full.
#[test]
fn chats_that_come_back_are_cut_at_odd_places_and_have_their_words() {
    let chats: Vec<Vec<Sure>> = std::thread::scope(|s| {
        let all: Vec<_> = (0..8).map(|n| s.spawn(move || chat(n, 4))).collect();
        all.into_iter().map(|t| t.join().expect("a chat")).collect()
    });
    let server =
        start_for::<Model, EmittedPrograms>("twin-cuts").unwrap_or_else(|e| panic!("{e:#?}"));
    let (mut lengths, mut found, mut asked) = (vec![], 0, 0);
    for turn in 0..4 {
        let first = 30_000_000 + 1_000_000 * turn as u64;
        let writes = sures(first, &[4, 6, 8], 9 + turn, 16);
        let mut of: Vec<Sure> = chats.iter().map(|c| c[turn].clone()).collect();
        of.extend(sures(first + 100_000, &[198, 186, 174], 9, 1));
        lengths.extend(writes.iter().chain(&of).map(|s| s.prompt.len()));
        let [running, replies] = server.beside::<EmittedPrograms>(&writes, writes.len(), &of);
        all_right(&writes, &running);
        all_right(&of, &replies);
        for (n, chat) in chats.iter().enumerate() {
            // The last word of an answer takes no place.
            let had = turn
                .checked_sub(1)
                .map_or(0, |t| chat[t].prompt.len() + WORDS - 1);
            assert_eq!(
                replies[n].had(),
                (had / PAGE * PAGE) as u64,
                "chat {n}, turn {turn}"
            );
            found += replies[n].had();
            asked += chat[turn].prompt.len();
        }
    }
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    assert!(lengths.iter().all(|n| n.is_multiple_of(2)), "{lengths:?}");
    let steps = said::<EmittedPrograms>().steps();
    let odd = |s: &StepSeen| {
        let cut = |(rows, long): &&(usize, usize)| *rows > 1 && !long.is_multiple_of(2);
        s.requests.iter().filter(cut).count()
    };
    let cuts: usize = steps.iter().map(odd).sum();
    let fed: usize = steps.iter().filter_map(|s| s.fed).sum();
    println!(
        "{cuts} prompts were cut behind an odd row in {} steps; {found} of {asked} tokens of the \
         chats were found again; {fed} rows took their token on the chips",
        steps.len()
    );
    assert!(cuts > 0, "no prompt was cut inside a page");
    assert!(fed > 0, "no step was under way beside another");
}

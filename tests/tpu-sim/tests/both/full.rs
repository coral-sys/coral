//! **A full load with every step size**, of a server for eight v6e chips: tables of 256 requests,
//! two steps under way, and no large step while many requests write.
//!
//! The size of a step follows from what waits when it is made. So the chips hold until the server
//! counts all that is to go in together ([`Running::together`], [`Running::beside`]).
use super::{steps_since, sures, Emptied, EMPTIED, SERVER, TURN};
use coral_tpu_sim::chips::said;
use coral_tpu_sim::client::Running;
use coral_tpu_sim::sure::Sure;
use std::collections::BTreeSet;

/// The step sizes.
const SIZES: [u64; 7] = [32, 64, 128, 256, 512, 1024, 2048];

/// **Every step size, more requests at once than a table holds, and each has the words that it has
/// alone**, by the separate program. So no row took another request's pages, states, token or
/// place.
///
/// 160 prompts, of 800 rows, go in together, and 25 more, of 650 rows, come as those run: steps of
/// 1,024. Then all of them write: 256 rows. The first ask for 4 to 8 words, so fewer and fewer run
/// and the steps get smaller. Then 280 prompts of 1,960 rows wait at once: one step of 2,048 takes
/// as many as a table holds. At last 40 prompts of 400 rows go in: a step of 512.
///
/// The server keeps no pages behind a request. With kept ones a step takes who finds free pages,
/// and the others wait until some are given up: then the sizes turn on what the tests before have
/// left.
/// Its words beside kept pages are held below, and sizes beside them in `twin_words_kept.rs`.
#[test]
fn a_full_load_uses_every_step_size_and_has_its_words() {
    let _turn = TURN.lock();
    let groups = [(40, 4), (30, 5), (40, 6), (25, 7), (25, 8)];
    let of = |(at, (n, words)): (u64, (usize, usize))| {
        sures(20_000_000 + 1_000_000 * at, &[4, 5, 6], n, words)
    };
    let first: Vec<Sure> = (0..).zip(groups).flat_map(of).collect();
    let late = sures(30_000_000, &[26], 25, 2);
    let many = sures(31_000_000, &[6, 7, 8], 280, 1);
    let some = sures(32_000_000, &[10], 40, 1);
    let all = first.iter().chain(&late).chain(&many).chain(&some);
    let prompts: BTreeSet<_> = all.map(|s| &s.prompt).collect();
    assert_eq!(prompts.len(), 505, "each asks for itself");
    let from = said::<Emptied>().steps().len();
    let [replies, others] = EMPTIED.beside::<Emptied>(&first, 150, &late);
    Running::held_to(&first, &replies);
    Running::held_to(&late, &others);
    Running::held_to(&many, &EMPTIED.together::<Emptied>(&many));
    Running::held_to(&some, &EMPTIED.together::<Emptied>(&some));
    // The server that keeps pages has to give some up for as many: its words are held, not its
    // sizes.
    let all = first.iter().chain(&late).chain(&many).cloned();
    SERVER.right(&all.collect::<Vec<Sure>>());
    let steps = steps_since::<Emptied>(from);
    let used: BTreeSet<u64> = steps.iter().map(|s| s.size as u64).collect();
    assert_eq!(used, BTreeSet::from(SIZES), "the step sizes that were used");
    let went = |up: bool| {
        let of = steps.windows(2).filter(|w| w[0].size != w[1].size);
        of.filter(|w| (w[1].size > w[0].size) == up).count()
    };
    println!(
        "the size went up {} times, down {}",
        went(true),
        went(false)
    );
    assert!(went(true) > 0 && went(false) > 0);
    let most = steps.iter().map(|s| s.requests.len()).max();
    assert!(most > Some(128), "{most:?} requests in a step at the most");
    let fed: usize = steps.iter().filter_map(|s| s.fed).sum();
    assert!(fed > 0, "no row took its token on the chips");
}

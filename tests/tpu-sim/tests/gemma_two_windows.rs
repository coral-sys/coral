//! **Two stores behind windows, and two steps under way**, as DeepSeek-V4 is to be served: the
//! small Gemma 3, one of whose layers reads its last 8 places from a store of its own while the
//! others with a window read 16 (`coral_tpu_sim::gemma::two_windows`). Each load is asked of a
//! server with one step under way and of one with two, and has the words of the separate program.
//!
//! The chips here run one step behind the other, as the real ones do by one queue. That a real
//! queue keeps that order is not shown.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::{start_for, start_with, Running};
use coral_tpu_sim::gemma::model::{WordProgram, WINDOW};
use coral_tpu_sim::gemma::two_windows::SHORT;
use coral_tpu_sim::gemma::{GemmaTwoWindows as Model, MAX_LEN, PAGE, STORES, WINDOW_KEPT};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::small::SmallModel;
use coral_tpu_sim::sure::Sure;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

/// The servers, each with the steps that it may have under way. They serve until the process ends.
static SERVERS: LazyLock<[(Running, usize); 2]> = LazyLock::new(|| {
    let ready = |s: Result<Running, Vec<String>>| {
        s.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
    };
    let two = &["--max-in-flight", "2", "--window-kept-pages", "20"];
    assert_eq!(two[3], WINDOW_KEPT[1].to_string());
    [
        (ready(start_for::<Model, EmittedPrograms>("windows-one")), 1),
        (
            ready(start_with::<Model, EmittedPrograms>("windows-two", two)),
            2,
        ),
    ]
});
/// The tests take turns, so that what one asks together is not mixed with another's.
static TURN: Mutex<()> = Mutex::new(());

/// Asks `load` of both servers. Behind it: two steps were under way at once where there may be two
/// and nowhere else, and the chips had nothing to say.
fn of_both(load: impl Fn(&Running)) {
    let _turn = TURN.lock();
    for (server, under_way) in &*SERVERS {
        let from = said::<EmittedPrograms>().steps().len();
        load(server);
        let steps = said::<EmittedPrograms>().steps().split_off(from);
        let fed = steps.iter().filter(|s| s.fed.is_some_and(|n| n > 0));
        let fed = fed.count();
        println!(
            "{under_way} under way: {} steps, {fed} sent before the tokens of the one before were read",
            steps.len()
        );
        assert_eq!(fed > 0, *under_way == 2, "steps that ran two at once");
        assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    }
}

/// Texts shorter and much longer than both windows, one after the other. Each answer goes on until
/// pages of its own have left both stores.
#[test]
fn texts_alone_have_their_words() {
    let all = Sure::found::<Model>(800_000, &[3, 7, 9, 15, 17, 25, 40, 61, 90], 9, 12);
    of_both(|server| {
        for one in &all {
            server.right(std::slice::from_ref(one));
        }
    });
}

/// **Twenty requests on eight places, of many lengths, by more pages than a window's store has**: a
/// request that goes on gives back what left its window, one that ends gives back the rest, and
/// the next requests take these pages while a step may still be under way.
#[test]
fn requests_that_come_and_go_have_their_words() {
    let long = Sure::found::<Model>(810_000, &[5, 30, 12, 50, 20, 70], 12, 9);
    let short = Sure::found::<Model>(820_000, &[4, 18, 33], 8, 3);
    let all: Vec<Sure> = long.into_iter().chain(short).collect();
    // The last word of an answer is never read, so it has no place.
    let places = |s: &Sure| s.prompt.len() + s.words.len() - 1;
    let written: usize = all.iter().map(|s| places(s).div_ceil(PAGE)).sum();
    println!(
        "{written} pages are written in a window's store of {}",
        STORES[1]
    );
    assert!(written > STORES[1], "no page has to go round");
    of_both(|server| {
        server.right(&all);
    });
}

/// The places of a shared beginning: ten pages.
const SAME: usize = 10 * PAGE;

/// Two prompts with one beginning of [`SAME`] places and other words behind it.
fn of_one_beginning(seed: u64) -> [Sure; 2] {
    let first = Sure::found::<Model>(seed, &[SAME + 9], 1, 6).remove(0);
    let own = |s: u64| [&first.prompt[..SAME], &prompt(seed + 10_000 + s, 7)[..]].concat();
    let sure = (0..300).filter_map(|s| Sure::by::<Model>(own(s), 6).ok());
    let second = sure.into_iter().find(|s| s.words != first.words);
    let second = second.expect("a prompt with other words");
    [first, second]
}

/// **A beginning that is found again**, right behind the request that computed it, whose last step
/// may still be under way: the next one reads both windows from pages that it did not compute.
#[test]
fn a_beginning_found_again_changes_no_word() {
    let all = [of_one_beginning(850_000), of_one_beginning(870_000)];
    of_both(|server| {
        for [first, second] in &all {
            let had = |one: &Sure| server.right(std::slice::from_ref(one))[0].had();
            assert_eq!(
                (had(first), had(second)),
                (0, SAME as u64),
                "what was found"
            );
        }
    });
}

/// The words of the prompts whose clients hang up: more than any other request here has in all.
const LEAVES: usize = 64;

/// **Requests whose clients hang up while a step that reads their pages is under way**: those
/// beside them, and those that take their pages, have their words.
#[test]
fn requests_that_leave_in_the_middle_change_no_word() {
    let all = Sure::found::<Model>(830_000, &[5, 30, 12, 50, 20, 40], 18, 9);
    let longest = all.iter().map(|s| s.prompt.len() + s.words.len()).max();
    assert!(longest.is_some_and(|n| n < LEAVES), "{longest:?}");
    of_both(|server| {
        let from = said::<EmittedPrograms>().steps().len();
        let leaves = || {
            for n in 0..3 {
                let held = said::<EmittedPrograms>()
                    .held_behind(|s| s.requests.iter().any(|(_, long)| *long > LEAVES));
                let gone = server.sent(&prompt(840_000 + n, LEAVES), MAX_LEN - LEAVES);
                let mut looks = 0;
                while !held.waits() {
                    assert!(looks < 24_000, "it never ran");
                    looks += 1;
                    std::thread::sleep(Duration::from_millis(5));
                }
                // The next step has been sent, and waits. The server sees now that nobody listens.
                drop(gone);
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        std::thread::scope(|t| {
            let leaving = t.spawn(leaves);
            for some in all.chunks(6) {
                server.right(some);
            }
            leaving.join().expect("they hung up");
        });
        // Behind it their places are free again.
        let one = Sure::found::<Model>(845_000, &[25], 1, 9);
        server.right(&one);
        let steps = said::<EmittedPrograms>().steps().split_off(from);
        let long = steps.iter().flat_map(|s| &s.requests).map(|r| r.1);
        let long = long.filter(|n| *n > LEAVES).max();
        println!("a request that was left had at most {long:?} of {MAX_LEN} places");
        assert!(
            long.is_some_and(|n| n < MAX_LEN - 1),
            "all of them went to their end"
        );
    });
}

/// **The words tell both windows**: a program that sees one place less by the short one, or as many
/// as its store keeps, or one less by the long one, has others for some prompts that are asked
/// above.
#[test]
fn the_words_tell_both_windows() {
    let all = Sure::found::<Model>(810_000, &[5, 30, 12, 50, 20, 70], 12, 9);
    let right = Sure::found::<Model>(800_000, &[3, 7, 9, 15, 17, 25, 40, 61, 90], 9, 12);
    let all: Vec<Sure> = all.into_iter().chain(right).collect();
    for (long, short, name) in [
        (WINDOW, SHORT - 1, "one place less by the short one"),
        (WINDOW, WINDOW, "as many by the short one as are kept"),
        (WINDOW - 1, SHORT, "one place less by the long one"),
    ] {
        let other = WordProgram::new(false, long).seeing(short);
        let differ = |s: &&Sure| other.told(&s.prompt, s.words.len()).words != s.words;
        let n = all.iter().filter(differ).count();
        println!("{name}: {n} of {} prompts have other words", all.len());
        assert!(n > 0, "no prompt tells it");
    }
    let own = |s: &&Sure| Model::told(false, &s.prompt, s.words.len()).words != s.words;
    assert_eq!(all.iter().filter(own).count(), 0);
}

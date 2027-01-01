//! **Words of the small Gemma 3 from its server**: each is that of the separate program, for texts
//! shorter and much longer than the window of 16 places, alone and eight at once, with a beginning
//! that two prompts share, and with more requests than there are places. The server is made of the
//! target `tpu-gemma3`: two stores of pages, one program a step, the token fed on the chips. Each
//! load is asked of one with a single step under way, as the target has it, and of one with two,
//! and has the same words.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::{start_for, start_with, Running};
use coral_tpu_sim::gemma::model::{WordProgram, WINDOW};
use coral_tpu_sim::gemma::{GemmaWhole as Model, PAGE, SIZES, WINDOW_KEPT};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::telling::StepSeen;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex};

/// A server, and how many steps it has under way at the most.
struct Served {
    server: Running,
    under_way: usize,
}

/// The servers: as the target has it, with one step under way, and with two, by the start's own
/// options. They are the same for all tests of this file and serve until the process ends.
static SERVERS: LazyLock<[Served; 2]> = LazyLock::new(|| {
    let ready = |s: Result<Running, Vec<String>>| {
        s.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
    };
    let two = &["--max-in-flight", "2", "--window-kept-pages", "20"];
    assert_eq!(two[3], WINDOW_KEPT[1].to_string());
    [
        Served {
            server: ready(start_for::<Model, EmittedPrograms>("gemma-one")),
            under_way: 1,
        },
        Served {
            server: ready(start_with::<Model, EmittedPrograms>("gemma-two", two)),
            under_way: 2,
        },
    ]
});
/// The tests take turns, so that what one asks together is not mixed with another's.
static TURN: Mutex<()> = Mutex::new(());

/// How many steps each size had since the first `from`, and that the chips had nothing to say.
///
/// **A step with a fed row was sent before the host had read the tokens of the one before**: two
/// were under way at once. There are such steps if `under_way` is 2, and none if it is 1.
fn steps_since(from: usize, under_way: usize) -> BTreeMap<usize, usize> {
    let mut of = BTreeMap::new();
    let (mut two_at_once, mut rows) = (0, 0);
    for s in said::<EmittedPrograms>().steps().split_off(from) {
        *of.entry(s.size).or_default() += 1;
        let fed = s.fed.expect("a step that can be fed");
        two_at_once += usize::from(fed > 0);
        rows += fed;
    }
    println!("{under_way} under way: steps by their rows {of:?}; {two_at_once} sent before the tokens of the one before were read, {rows} fed rows");
    assert_eq!(
        two_at_once > 0,
        under_way == 2,
        "steps that ran two at once"
    );
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    of
}

fn steps_so_far() -> usize {
    said::<EmittedPrograms>().steps().len()
}

/// Texts of 3 to 90 places, one after the other: most are longer than the window, and each answer
/// goes on behind it.
#[test]
fn prompts_alone_have_their_words() {
    let _turn = TURN.lock();
    let all = Sure::found::<Model>(100_000, &[3, 9, 14, 17, 25, 40, 61, 90], 8, 5);
    for s in &*SERVERS {
        let from = steps_so_far();
        for one in &all {
            s.server.right(std::slice::from_ref(one));
        }
        assert!(!steps_since(from, s.under_way).is_empty());
    }
}

/// **A server of a build for tests says that of itself**, to whoever asks for its model: words and
/// times that come from it are not a served target's.
#[test]
fn a_build_for_tests_says_that_nothing_is_verified() {
    let _turn = TURN.lock();
    for s in &*SERVERS {
        let said = s.server.model();
        let owner = "\"owned_by\":\"coral, UNVERIFIED TEST BUILD: nothing served is verified\"";
        assert!(said.contains(owner), "{said}");
    }
}

/// **Twenty requests on eight places, and then eight that answer side by side, with every step
/// size**: each has the words that it has alone. Behind their short prompts the eight take a step
/// of eight rows a word.
#[test]
fn twenty_requests_at_once_have_their_words() {
    let _turn = TURN.lock();
    let twenty = Sure::found::<Model>(200_000, &[5, 30, 12, 50, 20], 20, 5);
    let eight = Sure::found::<Model>(250_000, &[4], 8, 9);
    let made: Vec<usize> = SIZES.iter().map(|s| s.tokens as usize).collect();
    for s in &*SERVERS {
        let from = steps_so_far();
        s.server.right(&twenty);
        s.server.right(&eight);
        let used: Vec<usize> = steps_since(from, s.under_way).into_keys().collect();
        assert_eq!(used, made, "the step sizes used");
    }
}

/// The places of a shared beginning: ten pages.
const SAME: usize = 10 * PAGE;

/// Three prompts with one beginning of [`SAME`] places, each with other words than the first.
fn of_one_beginning(seed: u64) -> [Sure; 3] {
    let first = Sure::found::<Model>(seed, &[SAME + 9], 1, 4).remove(0);
    let own = |s: u64| [&first.prompt[..SAME], &prompt(seed + 10_000 + s, 7)[..]].concat();
    let sure = (0..300).filter_map(|s| Sure::by::<Model>(own(s), 4).ok());
    let mut others = sure.filter(|s| s.words != first.words);
    let mut one = || others.next().expect("a prompt with other words");
    let (second, third) = (one(), one());
    [first, second, third]
}

/// **Prompts with one beginning of 40 places share it**: a row behind it sees the last 16 of them
/// from the pages of the window's store.
///
/// It is asked right behind the first request, when a further step of that one may still run,
/// later, and where nobody but the first request ever computed them: with two steps under way its
/// last pages were once lost for good, and no word told it.
#[test]
fn a_shared_beginning_longer_than_the_window_changes_no_word() {
    let _turn = TURN.lock();
    let between = Sure::found::<Model>(520_000, &[3], 1, 4).remove(0);
    let [first, second, third] = of_one_beginning(500_000);
    let [alone, behind, _] = of_one_beginning(600_000);
    for s in &*SERVERS {
        let had = |one: &Sure| s.server.right(std::slice::from_ref(one))[0].had();
        assert_eq!(had(&first), 0);
        let at_once = had(&second);
        had(&between);
        let later = had(&third);
        assert_eq!(had(&alone), 0);
        had(&between);
        let of_the_first = had(&behind);
        println!(
            "{} under way: of {SAME} positions {at_once} were found right behind the first request, {later} later, and {of_the_first} that the first alone had computed",
            s.under_way
        );
        assert_eq!([at_once, later, of_the_first], [SAME as u64; 3]);
    }
}

/// How many runs had a head so far: of those that sample, and of those that take the largest logit.
fn heads_run() -> [u64; 2] {
    let runs = said::<EmittedPrograms>().runs();
    let is = |p: &Emitted, name: &str| {
        let mut own = p.asked.iter().map(String::as_str).chain([p.name]);
        own.any(|a| a.contains(name))
    };
    ["heads_once", "heads_greedy"].map(|name| {
        let of: Vec<_> = all_of::<Model>().iter().filter(|p| is(p, name)).collect();
        assert_eq!(of.len(), SIZES.len(), "a program at each size: {name}");
        of.iter().filter_map(|p| runs.get(p.name)).sum()
    })
}

/// The runs of each kind of head since `before`.
fn heads_since(before: [u64; 2]) -> [u64; 2] {
    let now = heads_run();
    let since = [now[0] - before[0], now[1] - before[1]];
    println!(
        "runs with the sampler {}, with the largest logit alone {}",
        since[0], since[1]
    );
    since
}

/// **Requests of which nobody draws go by the plans that take the largest logit alone**, and have
/// the words of the separate program. So does a step that only reads a piece of a prompt and gives
/// nobody a token; the load has such steps. No run is one with the sampler.
#[test]
fn greedy_requests_go_by_the_greedy_plans_alone() {
    // One length, so that the length of a request tells whether its prompt is read.
    const LONG: usize = 30;
    let _turn = TURN.lock();
    let all = Sure::found::<Model>(700_000, &[LONG], 12, 6);
    for s in &*SERVERS {
        let (before, from) = (heads_run(), steps_so_far());
        s.server.right(&all);
        let [sampled, greedy] = heads_since(before);
        let steps = said::<EmittedPrograms>().steps().split_off(from);
        let gives = |s: &&StepSeen| s.requests.iter().any(|(_, long)| *long >= LONG);
        let gives = steps.iter().filter(gives).count() as u64;
        let none = steps.len() as u64 - gives;
        println!(
            "{} under way: {gives} steps gave a token, {none} gave nobody one",
            s.under_way
        );
        assert_eq!((sampled, greedy), (0, gives + none));
        assert!(gives > 0 && none > 0, "a load with both kinds of steps");
    }
}

/// **A request that draws has its own words beside greedy ones**, those that it draws alone, and
/// each step that gives it a word goes by the plans that sample. No separate program draws: its
/// words are held to those that it has alone, of either server, and other seeds give others.
#[test]
fn a_request_that_draws_goes_by_the_plans_that_sample() {
    const WORDS: usize = 6;
    let _turn = TURN.lock();
    let greedy = Sure::found::<Model>(710_000, &[5, 30, 12, 20], 7, WORDS);
    let one = Sure::found::<Model>(720_000, &[11], 1, WORDS).remove(0);
    let mut drawn = BTreeSet::new();
    for s in &*SERVERS {
        let draws = |seed: u64| {
            let how = format!(r#""temperature":1.0,"seed":{seed}"#);
            let reply = s.server.ask_by(&one.prompt, WORDS, &how);
            reply.words().unwrap_or_else(|| panic!("{}", reply.0))
        };
        let before = heads_run();
        let alone = [11, 12, 13].map(draws);
        let [sampled, other] = heads_since(before);
        println!(
            "{} under way: drawn {alone:?}, the likeliest {:?}",
            s.under_way, one.words
        );
        assert!(
            sampled >= 3 * WORDS as u64 && other == 0,
            "{sampled} {other}"
        );
        let different: BTreeSet<_> = alone.iter().chain([&one.words]).collect();
        assert_eq!(different.len(), 4, "nothing was drawn");
        let before = heads_run();
        let beside = std::thread::scope(|t| {
            let load = t.spawn(|| s.server.right(&greedy));
            let drawn = t.spawn(|| draws(11));
            load.join().expect("the greedy ones have their words");
            drawn.join().expect("a reply")
        });
        assert_eq!(beside, alone[0], "the words that it draws alone");
        let [sampled, other] = heads_since(before);
        assert!(sampled >= WORDS as u64 && other > 0, "{sampled} {other}");
        drawn.insert(alone);
    }
    assert_eq!(drawn.len(), 1, "one step under way and two draw the same");
}

/// **The words tell a window of one place less**: a program that is wrong on purpose has others for
/// some of the prompts that are asked above.
#[test]
fn a_window_of_one_place_less_has_other_words() {
    let wrong = WordProgram::new(false, WINDOW - 1);
    let all = Sure::found::<Model>(200_000, &[5, 30, 12, 50, 20], 20, 5);
    let other = all
        .iter()
        .filter(|s| wrong.told(&s.prompt, 5).words != s.words);
    let (other, long) = (
        other.count(),
        all.iter().filter(|s| s.prompt.len() >= WINDOW).count(),
    );
    println!(
        "{other} of {} prompts have other words, {long} are as long as the window",
        all.len()
    );
    assert!(other > 0, "no prompt tells the window");
}

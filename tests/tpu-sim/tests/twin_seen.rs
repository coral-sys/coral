//! **Faults of the server for eight v6e chips that nothing refuses, and that the words tell**: a
//! page table that is right for its first 32 requests or for the first 64 pages of a list alone,
//! a step of one program that reads its pages too early or keeps no row, and a step that takes the
//! picks of the step before where the host gave the token. Each is planted in
//! chips of its own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{EmittedPrograms, Programs};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::llama::twin::{PAGE, POOL};
use coral_tpu_sim::otherwise::{planted, with_name, Lasting, Otherwise};
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The requests of a table that keep their own row.
const OWN: usize = 32;
/// The pages of a list that stay.
const NEAR: usize = 64;

/// A server is ended by a signal, which ends every one of the process: so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Whether an array is a step's table of page lists.
fn is_table(of: &ArrayType) -> bool {
    of.element == Element::I32 && of.dims.len() == 2 && of.dims[1] as usize == POOL.TABLE_ROW
}

/// How many tables got another request's row, and how many lists were cut.
static PLANTED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// Chips that get, for each request past the first 32, the pages of the one 32 before it.
struct RowsOfThirtyTwo;

impl Programs for RowsOfThirtyTwo {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }

    fn sent(_: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        if !is_table(of) || of.dims[0] as usize <= OWN {
            return None;
        }
        PLANTED[0].fetch_add(1, Ordering::Relaxed);
        let first = &bytes[..OWN * POOL.TABLE_ROW * 4];
        Some(first.iter().copied().cycle().take(bytes.len()).collect())
    }
}

/// Chips that get, for each entry past the first 64 of a list, the one 64 before it.
struct ListsOfSixtyFour;

impl Programs for ListsOfSixtyFour {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }

    fn sent(_: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        if !is_table(of) {
            return None;
        }
        PLANTED[1].fetch_add(1, Ordering::Relaxed);
        let long = 4 * POOL.TABLE_ROW;
        let cut = |l: &[u8]| {
            let first = l[..4 * NEAR].to_vec();
            first.into_iter().cycle().take(long)
        };
        Some(bytes.chunks(long).flat_map(cut).collect())
    }
}

/// Of the requests of `all`, how many of those that `is_hit` names have other words, and how many
/// of the others.
fn wrong<P: Programs>(name: &'static str, all: &[Sure], is_hit: fn(&Sure) -> bool) -> [usize; 2] {
    let server = start_for::<Model, P>(name).unwrap_or_else(|e| panic!("{e:#?}"));
    let replies = server.asked(all);
    let (mut others, mut of) = ([0, 0], [0, 0]);
    for (one, reply) in all.iter().zip(&replies) {
        let kind = usize::from(!is_hit(one));
        of[kind] += 1;
        others[kind] += usize::from(reply.words().as_ref() != Some(&one.words));
    }
    println!(
        "{name}: other words or none for {} of {} requests that the fault can reach, and for {} of \
         {} others",
        others[0], of[0], others[1], of[1]
    );
    others
}

/// **A table that is right for its first 32 requests alone** changes the words of others, with 120
/// requests at once.
#[test]
fn pages_of_the_request_32_before_change_the_words() {
    let _turn = TURN.lock();
    let all = Sure::found::<Model>(1_900_000, &[8, 10, 12], 120, 5);
    let [others, _] = wrong::<RowsOfThirtyTwo>("twin-rows", &all, |_| true);
    let tables = PLANTED[0].load(Ordering::Relaxed);
    println!("{tables} tables with the fault");
    assert!(tables > 0 && others > 0, "the fault is not seen");
}

/// **A list that is right for its first 64 pages alone** changes the words of the long requests,
/// and of no other.
#[test]
fn lists_of_64_pages_change_the_words_of_the_long_requests_alone() {
    let _turn = TURN.lock();
    let all = Sure::found::<Model>(2_000_000, &[150, 100, 190, 20], 12, 5);
    let is_long = |s: &Sure| s.prompt.len() > NEAR * PAGE;
    let [long, short] = wrong::<ListsOfSixtyFour>("twin-cut", &all, is_long);
    let tables = PLANTED[1].load(Ordering::Relaxed);
    println!("{tables} tables with the fault");
    assert!(tables > 0 && long > 0, "the fault is not seen");
    assert_eq!(short, 0, "a short request reads no page past the 64th");
}

/// Programs with the fault `$how`, only where a step is one program.
macro_rules! otherwise {
    ($($name:ident, $how:expr;)*) => {$(
        struct $name;
        impl Programs for $name {
            fn of(p: &Emitted) -> (ProgramWire, String) {
                let (wire, text) = EmittedPrograms::of(p);
                // Only a whole step reads a pool that it has stored itself.
                let whole = planted(p, Otherwise::ReadsBefore).1 > 0;
                (wire, if whole { planted(p, $how).0 } else { text })
            }
        }
    )*};
}
otherwise! {
    ReadsBeforeTheStore, Otherwise::ReadsBefore;
    LeavesAStoreOut, Otherwise::KeepsNothing(Lasting::Pool);
}

/// Holds that 60 requests on pages with old numbers show the fault of `P`: the whole pool is
/// written by earlier ones first, each for one word, which no step of answers makes.
fn seen_on_old_pages<P: Programs>(name: &'static str) {
    let _turn = TURN.lock();
    let whole = all_of::<Model>()
        .iter()
        .filter(|p| planted(p, Otherwise::ReadsBefore).1 > 0);
    println!("{} programs are a whole step", whole.count());
    let server = start_for::<Model, P>(name).unwrap_or_else(|e| panic!("{e:#?}"));
    let before: Vec<Sure> = (0..120)
        .map(|s| Sure {
            prompt: coral_tpu_sim::model::prompt(2_200_000 + s, 40),
            words: vec![0],
        })
        .collect();
    let had = server.asked(&before);
    let had = had.iter().filter(|r| r.words().is_some()).count();
    assert_eq!(had, before.len(), "the pages are written by right programs");
    let all = Sure::found::<Model>(2_100_000, &[5, 9, 12], 60, 5);
    let (mut none, mut right) = (0, 0);
    for (one, reply) in all.iter().zip(&server.asked(&all)) {
        let words = reply.words();
        none += usize::from(words.is_none());
        right += usize::from(words.as_ref() == Some(&one.words));
    }
    reached::<Model, P>();
    println!(
        "{name}: of {} requests {} have other words, {none} have none, {right} are right by chance",
        all.len(),
        all.len() - none - right
    );
    assert!(all.len() - none - right > 0, "the fault is not seen");
}

/// **An attention that reads the pages before the step has stored its rows is seen.**
#[test]
fn an_attention_that_reads_before_the_store_changes_the_words() {
    seen_on_old_pages::<ReadsBeforeTheStore>("twin-before");
}

/// **And so is a layer whose rows of the step are not kept.**
#[test]
fn a_layer_whose_store_is_left_out_changes_the_words() {
    seen_on_old_pages::<LeavesAStoreOut>("twin-no-store");
}

/// Programs whose first operator looks at the host's token where it has to look at the word that
/// says whether the row is fed. So a row takes a pick of the step before instead of its own token.
struct FedWithoutAsking;

/// The text of `p` with that fault, if it has the feed.
fn fed_without_asking(p: &Emitted) -> Option<String> {
    let at = |name| p.tables.iter().find(|t| t.0 == name).map(|t| t.1);
    let (token, fed) = (at("tok")?, at("fed")?);
    let [token, fed] = [token, fed].map(|n| format!("%arg{n}"));
    let one = |line: &str| {
        // The line that names the arguments stays.
        let named = line.contains("func.func") || line.contains(&format!("{fed}:"));
        if named {
            line.to_string()
        } else {
            with_name(line, &fed, &token)
        }
    };
    let text: String = p.text.split_inclusive('\n').map(one).collect();
    assert_ne!(text, p.text, "{} never looks at the word", p.name);
    Some(text)
}

impl Programs for FedWithoutAsking {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        (wire, fed_without_asking(p).unwrap_or(text))
    }
}

/// **A step that takes the picks of the step before where the host gave the token is seen.** The
/// first word of a prompt always comes from the host.
#[test]
fn a_feed_that_nobody_asked_for_changes_the_words() {
    let _turn = TURN.lock();
    let of = all_of::<Model>();
    let planted = of.iter().filter(|p| fed_without_asking(p).is_some());
    println!(
        "{} of {} programs have the fault",
        planted.count(),
        of.len()
    );
    let all = Sure::found::<Model>(2_300_000, &[5, 9, 12], 60, 5);
    let [others, _] = wrong::<FedWithoutAsking>("twin-fed", &all, |_| true);
    assert!(others > 0, "the fault is not seen");
}

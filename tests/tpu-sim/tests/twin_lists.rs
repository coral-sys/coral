//! **Long lists and many requests at once**, as eight v6e chips are to have them, in small: 36
//! requests, two of three with pages past the 64th of their list, beside a hundred short ones, by
//! one program for a step of answers.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::llama::twin::{MOST_PAGES, PAGE, POOL};
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::Emitted;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// The entry of a list that the long requests go past.
const FAR: usize = 64;

/// The page lists of `bytes`, if it is a step's table of them.
fn lists(of: &ArrayType, bytes: &[u8]) -> Option<Vec<Vec<i32>>> {
    let own = of.dims.len() == 2 && of.dims[1] as usize == POOL.TABLE_ROW;
    if of.element != Element::I32 || !own {
        return None;
    }
    let numbers = bytes
        .chunks(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let all: Vec<i32> = numbers.collect();
    Some(all.chunks(POOL.TABLE_ROW).map(<[i32]>::to_vec).collect())
}

/// Of each list past [`FAR`]: how many pages it has, the distance from its lowest page to its
/// highest, and how many times the next page is not the one behind it.
static SPREAD: Mutex<Vec<[usize; 3]>> = Mutex::new(vec![]);

/// The emitted programs, with a look at the lists.
struct ListsSeen;

impl Programs for ListsSeen {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }

    fn sent(chip: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        if chip > 0 {
            return None;
        }
        for list in lists(of, bytes)? {
            // What stands behind a request's pages is one number all the way to the end.
            let rest = list.iter().rev().take_while(|p| Some(*p) == list.last());
            let own = &list[..list.len() - rest.count()];
            if own.len() > FAR {
                let ends = (own.iter().min(), own.iter().max());
                let far = ends.1.expect("a page") - ends.0.expect("a page");
                let jumps = own.windows(2).filter(|w| w[1] != w[0] + 1).count();
                let mut all = SPREAD.lock().unwrap_or_else(PoisonError::into_inner);
                all.push([own.len(), far as usize, jumps]);
            }
        }
        None
    }
}

/// **Long and short requests have their words, twice, with more pages asked for than there are.**
/// The pages of the long ones lie apart, and a hundred others run in the same steps: the long ones
/// come while the short ones do.
#[test]
fn long_requests_beside_a_hundred_short_ones_have_their_words() {
    let from = Instant::now();
    let long = Sure::found::<Model>(1_700_000, &[150, 9, 171, 132, 190, 20], 36, 5);
    let short = Sure::found::<Model>(1_800_000, &[5, 6, 7, 8], 130, 14);
    let all = [&long[..], &short].concat();
    println!("{} prompts found in {:?}", all.len(), from.elapsed());
    let pages = |s: &Sure| (s.prompt.len() + s.words.len() - 1).div_ceil(PAGE);
    let want: usize = all.iter().map(pages).sum();
    assert!(want > MOST_PAGES, "{want} pages");
    let server = start_for::<Model, ListsSeen>("twin-lists").unwrap_or_else(|e| panic!("{e:#?}"));
    for _ in 0..2 {
        let [first, late] = server.beside::<ListsSeen>(&short, 100, &long);
        Running::held_to(&short, &first);
        Running::held_to(&long, &late);
    }
    assert_eq!(said::<ListsSeen>().all(), Vec::<String>::new());
    let steps = said::<ListsSeen>().steps();
    // A step of one row for each request is one program.
    let whole = steps
        .iter()
        .filter(|s| s.size <= 256 && s.requests.iter().all(|r| r.0 == 1));
    let far = whole.filter(|s| s.requests.iter().any(|r| r.1 > FAR * PAGE));
    let beside: Vec<usize> = far.map(|s| s.requests.len()).collect();
    let spread = SPREAD.lock().unwrap_or_else(PoisonError::into_inner);
    let most = |of: fn(&[usize; 3]) -> usize| spread.iter().map(of).max().unwrap_or(0);
    let (long, apart, jumps) = (most(|s| s[0]), most(|s| s[1]), most(|s| s[2]));
    println!(
        "{} steps, {} of one program with a request past page {FAR}, of {beside:?} requests; {} \
         lists past it, the longest of {long} pages, up to {apart} pages apart, with up to {jumps} \
         jumps; {want} pages wanted of {MOST_PAGES}",
        steps.len(),
        beside.len(),
        spread.len()
    );
    assert!(
        beside.iter().any(|n| *n >= 100),
        "no whole step has a request past page {FAR} beside a hundred others"
    );
    assert!(
        apart > MOST_PAGES / 2 && jumps > 1,
        "the pages lie side by side"
    );
}

//! **The page of a sick request that another has already is seen**: numbers of a sick request that
//! end in a page of another one are told as anyone else's. The fault is planted in the chips'
//! memory alone: the server, and the chips beside them that say how it would be without, know
//! nothing of it. So this holds the look of `twin_sick.rs` to account, and says nothing of the
//! server.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::model::{prompt, VOCAB};
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{Emitted, CHIPS};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, PoisonError};

/// The word without numbers. No prompt has it.
const SICK: u32 = 0;
/// The first bytes of an entry without numbers, as the look prints it.
const NANS: &str = "[192, 127, 192, 127";
/// The numbers of a table of the host.
fn numbers(bytes: &[u8]) -> Vec<i64> {
    let one = |x: &[u8]| i64::from_le_bytes(x.try_into().expect("8 bytes"));
    bytes.chunks(8).map(one).collect()
}

fn bytes_of(numbers: &[i64]) -> Vec<u8> {
    numbers.iter().flat_map(|n| n.to_le_bytes()).collect()
}

/// The embedding with a row of NaNs for [`SICK`], if this is it.
fn without_numbers(of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
    let is = of.element == Element::U16 && of.dims == [VOCAB as u64, 128];
    if !is || bytes.iter().all(|b| *b == 0) {
        return None;
    }
    let row = SICK as usize * bytes.len() / VOCAB..(SICK as usize + 1) * bytes.len() / VOCAB;
    let mut bytes = bytes.to_vec();
    let nan = [0xC0, 0x7F].into_iter().cycle();
    bytes[row].iter_mut().zip(nan).for_each(|(b, n)| *b = n);
    Some(bytes)
}

/// What the look calls wrong, without the numbers of each entry.
fn wrong<P: Programs>() -> Vec<String> {
    let seen = said::<P>().seen();
    println!(
        "PLANTED {}: {} entries of anyone else, {} told later, {} of the sick requests are others",
        std::any::type_name::<P>(),
        seen.unlike.len(),
        seen.told_later,
        seen.sick
    );
    let short = |l: &String| -> String { l.chars().take(90).collect() };
    for line in seen.unlike.iter().take(6) {
        let whose = line.rsplit("; ").next().unwrap_or_default();
        println!("RED {}: {whose}", short(line));
    }
    seen.unlike
}

/// Prompts whose words and answers have no [`SICK`].
fn well(first: u64, lengths: &[usize], n: usize) -> Vec<Sure> {
    let all = Sure::found::<Model>(first, lengths, n, 5);
    all.into_iter()
        .filter(|s| !s.words.contains(&SICK))
        .collect()
}

/// **The page of a sick request that another has already.** From the fourth step on, what the first
/// row of the step stores goes on the chips to the place that the sixth row wrote in the step
/// before: a page of another request, as if that page were the first request's still. The first
/// request took in the sick word in the third step, and is under way in the fourth.
struct InAnothersPage;

/// By chip: how many tables of places came, and the last one.
static PLACES: Mutex<BTreeMap<usize, (usize, Vec<i64>)>> = Mutex::new(BTreeMap::new());

/// The places of others that the first row stored in.
static PLANTED: Mutex<BTreeSet<i64>> = Mutex::new(BTreeSet::new());

impl Programs for InAnothersPage {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }

    fn sick_word() -> Option<u32> {
        Some(SICK)
    }

    fn sent(chip: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        if of.element != Element::I64 {
            return without_numbers(of, bytes);
        }
        let mut table = numbers(bytes);
        // The places of a step's rows in the pool: the one such table with numbers past every
        // length of a request. A row that is not live has a negative one.
        let most = table.iter().copied().max().unwrap_or(0);
        if of.dims.len() != 1 || table.len() < 32 || !(300..4_096).contains(&most) {
            return None;
        }
        let mut all = PLACES.lock().unwrap_or_else(PoisonError::into_inner);
        let (steps, last) = all.entry(chip).or_default();
        *steps += 1;
        let before = std::mem::replace(last, table.clone());
        if *steps < 4 {
            return None;
        }
        table[0] = before[5];
        assert!(table[0] >= 0, "the sixth row before was no live one");
        PLANTED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(table[0]);
        Some(bytes_of(&table))
    }
}

/// **Numbers of a sick request in the page of another are seen**, though the row that left them is
/// the sick one's own.
#[test]
fn what_a_sick_request_leaves_in_the_page_of_another_is_seen() {
    let sick = [901_230, 902_368, 902_480, 904_506].map(|seed| Sure::of(prompt(seed, 30), 5));
    println!("{:?}", sick.each_ref().map(|s| &s.words));
    let second = |s: &Sure| s.words[1] == SICK;
    let sick = sick
        .into_iter()
        .find(second)
        .expect("a prompt whose second word is it");
    let server =
        start_for::<Model, InAnothersPage>("in-a-page").unwrap_or_else(|e| panic!("{e:#?}"));
    let well = well(700_000, &[4, 5, 6, 7, 8], 60);
    // The sick one is alone in the first step, and so has the first row of each. The others go in
    // by the third one.
    let load = || server.asked(std::slice::from_ref(&sick));
    let _replies = server.beside_by::<InAnothersPage, _>(load, 1, &well);
    let wrong = wrong::<InAnothersPage>();

    let planted = PLANTED.lock().unwrap_or_else(PoisonError::into_inner);
    println!("places of others that were planted: {planted:?}");
    let in_a_page = |l: &&String| {
        let entry = l.split(", entry ").nth(1);
        let entry = entry.and_then(|e| e.split(':').next()?.parse::<i64>().ok());
        entry.is_some_and(|e| planted.contains(&e))
            && l.contains(&format!(": {NANS}"))
            && l.contains(" is in the list of request ")
            && l.contains(", which is well")
    };
    let in_a_page = wrong.iter().filter(in_a_page).count();
    assert!(
        in_a_page >= CHIPS as usize,
        "{in_a_page} places of another request without numbers"
    );
}

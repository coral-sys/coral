//! **What goes on over several requests with pictures**, at the small Gemma's server with one kept
//! picture and one step under way: a second question behind a picture, with and without another
//! picture between; one picture twice in a message; more chats than places, and chats longer than
//! the store holds side by side; and a client that leaves while its picture is made. Each answer is
//! held to the separate program's words, and the order on the chips to what one place asks. The
//! chats are chosen so that each has other words with another picture.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::gemma::model::pictures::{picture, SMALL_VISION};
use coral_tpu_sim::gemma::pictures::GemmaWithPictures as Model;
use coral_tpu_sim::picture_chats::{picture_runs, PictureChat, PictureRun};
use coral_tpu_sim::pictures::{chat, Said};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// One server for all tests of this file. It serves until the process ends.
static SERVER: LazyLock<Running> = LazyLock::new(|| {
    let server = start_for::<Model, EmittedPrograms>("gemma-picture-sessions");
    server.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
});

/// The tests take turns, so that the runs of one are not mixed with another's.
fn turn() -> (MutexGuard<'static, ()>, &'static Running, usize) {
    static TURN: Mutex<()> = Mutex::new(());
    let held = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let server = &*SERVER;
    (held, server, said::<EmittedPrograms>().order().len())
}

/// How many pictures were encoded since the run `from`. None was written over before a step had
/// read it, and the chips had nothing to say.
fn encoded(from: usize) -> usize {
    let runs = picture_runs::<Model, EmittedPrograms>(from);
    let of = |what| runs.iter().filter(|r| **r == what).count();
    let count = of(PictureRun::Encodes);
    println!(
        "PICTURES: {count} encoded, {} steps read one",
        of(PictureRun::Reads)
    );
    let twice = [PictureRun::Encodes; 2];
    assert!(
        !runs.windows(2).any(|two| two == twice),
        "a picture was written over before a step read it: {runs:?}"
    );
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    count
}

/// `one` with every picture turned into its negative, for as many words.
fn negative(one: &PictureChat) -> Option<PictureChat> {
    let mut said = one.said.clone();
    for part in &mut said {
        if let Said::Picture(bytes) = part {
            bytes.iter_mut().for_each(|b| *b = 255 - *b);
        }
    }
    PictureChat::by(said, one.words.len()).ok()
}

/// The first chat of this shape, from the seed `first` on, that hears its pictures: with their
/// negatives it has other words.
fn hearing(first: u64, shape: &[usize], n: usize) -> PictureChat {
    let all = (0..60).map(|i| PictureChat::found(first + 7 * i, shape, n));
    let mut hears = all.filter(|c| negative(c).is_some_and(|other| other.words != c.words));
    hears
        .next()
        .unwrap_or_else(|| panic!("no chat {shape:?} hears its pictures"))
}

/// Another question behind the same message: `more` words, the first of 300 texts that may be
/// asked.
fn asked_on(one: &PictureChat, more: u64, n: usize) -> PictureChat {
    let on = |seed: u64| {
        let word = |i: u64| 32 + ((seed * 41 + i * 13) % 90) as u32;
        let mut said = one.said.clone();
        said.push(Said::Words((0..more).map(word).collect()));
        PictureChat::by(said, n).ok()
    };
    let found = (0..300).find_map(on);
    found.expect("a question behind the same picture")
}

fn right(server: &Running, one: &PictureChat) -> u64 {
    server.right_chats(std::slice::from_ref(one))[0].had()
}

/// **A second question behind a picture**: its rows are found in the pages and it is not encoded
/// again, neither at once nor after another picture stood in the one place.
#[test]
fn a_second_question_finds_the_picture_in_the_pages() {
    let first = hearing(10_000, &[5, 6], 6);
    let between = hearing(11_000, &[4, 7], 6);
    let [second, third] = [5, 9].map(|more| asked_on(&first, more, 6));
    let (_held, server, from) = turn();
    assert_eq!(right(server, &first), 0);
    let at_once = right(server, &second);
    assert_eq!(encoded(from), 1, "the second question's picture is there");
    right(server, &between);
    let later = right(server, &third);
    assert_eq!(encoded(from), 2, "the third question's picture is there");
    // The picture ends at place 12.
    println!("PICTURES: found {at_once} places at once and {later} behind another picture");
    assert!(at_once >= 12 && later >= 12);
}

/// **One picture twice in a message** is encoded once, though a step reads it for each time.
#[test]
fn one_picture_twice_is_encoded_once() {
    let twice = (0..300u64).find_map(|seed| {
        let word = |i: u64| 32 + ((seed * 43 + i * 17) % 90) as u32;
        let words = |at: u64, n: u64| Said::Words((at..at + n).map(word).collect());
        let same = || Said::Picture(picture(77));
        let parts = vec![words(0, 4), same(), words(10, 9), same(), words(30, 3)];
        let one = PictureChat::by(parts, 6).ok()?;
        negative(&one)
            .is_some_and(|other| other.words != one.words)
            .then_some(one)
    });
    let twice = twice.expect("a chat with one picture twice");
    let (_held, server, from) = turn();
    right(server, &twice);
    assert_eq!(encoded(from), 1);
}

/// **Twenty chats at once on eight places**, most with a picture of their own and some with that of
/// another chat, through the one place that there is.
#[test]
fn twenty_chats_have_their_own_pictures() {
    let shapes = [&[4, 5][..], &[9, 3], &[0, 7], &[20, 6], &[3, 5, 4]];
    let mut all: Vec<PictureChat> = (0..15u64)
        .map(|i| hearing(20_000 + 1_000 * i, shapes[i as usize % shapes.len()], 5))
        .collect();
    let again: Vec<_> = (0..5).map(|i| asked_on(&all[i], 4, 5)).collect();
    all.extend(again);
    let (_held, server, from) = turn();
    server.right_chats(&all);
    let own: usize = all[..15].iter().map(PictureChat::pictures).sum();
    let every: usize = all.iter().map(PictureChat::pictures).sum();
    let count = encoded(from);
    println!("PICTURES: {own} different ones in 20 chats, {every} in all");
    assert!((own..=every).contains(&count), "{count} encoded");
}

/// **Chats that together need more pages than there are**: eight of 113 places in a store of 768.
/// Some wait or give their pages back and come again, and all have their words.
#[test]
fn chats_longer_than_the_store_have_their_words() {
    let long: Vec<PictureChat> = (0..8u64)
        .map(|i| hearing(60_000 + 1_000 * i, &[70 + i as usize % 3, 8], 24))
        .collect();
    let (_held, server, from) = turn();
    server.right_chats(&long);
    let count = encoded(from);
    println!("PICTURES: {count} encoded for {} long chats", long.len());
    assert!(count >= long.len());
}

/// **Clients that leave while their pictures are made or read take nobody along**: chats that come
/// behind them have their words, and one of them asks for a picture of one who left.
#[test]
fn who_leaves_takes_nobody_along() {
    let gone: Vec<PictureChat> = (0..4u64)
        .map(|i| hearing(80_000 + 1_000 * i, &[4 + i as usize, 6], 6))
        .collect();
    let stay: Vec<PictureChat> = (0..4u64)
        .map(|i| hearing(90_000 + 1_000 * i, &[6, 3 + i as usize], 6))
        .collect();
    let (_held, server, from) = turn();
    for (left, one) in gone.iter().zip(&stay) {
        let body = chat(&left.said, SMALL_VISION.image, 40);
        server.leaves("/v1/chat/completions", &body);
        right(server, one);
    }
    server.right_chats(&[&stay[..], &gone[..1]].concat());
    println!("PICTURES: {} encoded with four who left", encoded(from));
}

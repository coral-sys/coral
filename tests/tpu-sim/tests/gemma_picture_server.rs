//! **Chats with pictures from the small Gemma's server**, each held to the words of the separate
//! program: a picture between words, in front of all, behind a text longer than the window, two in
//! one message, the same words with another picture, and eight chats at once. The server is made of
//! the target `tpu-gemma3-pictures`: one kept picture, one step under way. The chips say in which
//! order they encoded the pictures and read them.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::said;
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::gemma::pictures::GemmaWithPictures as Model;
use coral_tpu_sim::picture_chats::{
    each_was_read_before_the_next, picture_runs, story, PictureChat, PictureRun, TellPictures,
};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// One server for all tests of this file. It serves until the process ends.
static SERVER: LazyLock<Running> = LazyLock::new(|| {
    let server = start_for::<Model, TellPictures>("gemma-pictures");
    server.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
});

/// The tests take turns, so that the runs of one are not mixed with another's.
fn turn() -> (MutexGuard<'static, ()>, &'static Running, usize) {
    static TURN: Mutex<()> = Mutex::new(());
    let held = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let server = &*SERVER;
    (held, server, said::<TellPictures>().order().len())
}

/// Holds the order of the runs since `from`, in which `pictures` were encoded, and that the chips
/// had nothing to say.
fn hold(from: usize, pictures: usize) {
    let runs: Vec<PictureRun> = picture_runs::<Model, TellPictures>(from);
    each_was_read_before_the_next(&runs, pictures);
    assert_eq!(
        said::<TellPictures>().all(),
        Vec::<String>::new(),
        "the chips"
    );
}

/// **One picture between words.** Then the same words with another picture have the other
/// picture's words, so nothing of the first one is taken for them. Then the first chat once more:
/// it finds its own rows in the pages, and its picture is not encoded again.
#[test]
fn a_chat_has_the_words_of_its_own_picture() {
    let (_held, server, from) = turn();
    let one = PictureChat::found(1, &[5, 6], 6);
    let other = one.with_other_pictures();
    server.right_chats(std::slice::from_ref(&one));
    let second = server.right_chats(std::slice::from_ref(&other));
    let again = server.right_chats(std::slice::from_ref(&one));
    let had = [&second[0], &again[0]].map(|r| r.had());
    println!("words found: {had:?}");
    hold(from, 2);
    assert!(
        had[0] <= 8,
        "the other picture's chat shares the words before it alone"
    );
    assert!(had[1] >= 12, "the first picture's rows were not found");
}

/// A picture in front of all words, one behind a text that is longer than the window, two in one
/// message, and two side by side.
#[test]
fn a_picture_may_stand_anywhere() {
    for (first, shape) in [
        (400, &[0, 9][..]),
        (800, &[30, 4]),
        (1200, &[3, 4, 5]),
        (1600, &[7, 0, 6]),
    ] {
        let (_held, server, from) = turn();
        let chat = PictureChat::found(first, shape, 6);
        println!("words around the pictures: {shape:?}");
        server.right_chats(std::slice::from_ref(&chat));
        hold(from, chat.pictures());
    }
}

/// **Eight chats at once, each with a picture of its own**, through the one place that there is.
#[test]
fn eight_chats_at_once_have_their_own_pictures() {
    let (_held, server, from) = turn();
    let shapes = [
        &[4, 5][..],
        &[9, 3],
        &[0, 7],
        &[20, 6],
        &[2, 12],
        &[6, 5],
        &[13, 4],
        &[1, 9],
    ];
    let seeds = (0..8u64).map(|i| 3_000 + 400 * i);
    let chats: Vec<_> = seeds
        .zip(shapes)
        .map(|(first, shape)| PictureChat::found(first, shape, 8))
        .collect();
    let steps = said::<TellPictures>().steps().len();
    server.right_chats(&chats);
    for line in story::<Model>(from, steps) {
        println!("{line}");
    }
    hold(from, chats.len());
}

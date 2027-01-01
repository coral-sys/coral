//! **Planted: the chips get another picture than the one that was sent.** Nothing refuses it, and
//! the words show it. It has a process for itself, since its server ends with it.
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::gemma::pictures::GemmaWithPictures as Model;
use coral_tpu_sim::picture_chats::{AnotherPicture, PictureChat};

#[test]
fn another_picture_on_the_chips_is_seen_in_the_words() {
    let server = start_for::<Model, AnotherPicture>("gemma-another-picture");
    let server = server.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"));
    let chats: Vec<_> = (0..4u64)
        .map(|i| PictureChat::found(1 + 400 * i, &[5, 6], 6))
        .collect();
    let replies = server.asked_chats(&chats);
    let words: Vec<_> = replies.iter().map(|r| r.words()).collect();
    assert!(words.iter().all(Option::is_some), "{replies:?}");
    let other = words
        .iter()
        .zip(&chats)
        .filter(|(w, c)| w.as_ref() != Some(&c.words))
        .count();
    println!("{other} of {} chats have other words", chats.len());
    assert!(other > 0, "the fault is not seen");
}

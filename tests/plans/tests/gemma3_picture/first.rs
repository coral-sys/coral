//! One client alone: a text, and a chat with one picture.
use crate::chats::{chat, chats, published, Chat};
use crate::served::{serve, Small};

/// Each of `asked` alone on a server, one after the other: the published tokens, and so many
/// pictures computed.
fn alone(asked: &[Chat], pictures: u64) {
    let ran = serve(&Small::PLAIN, asked, |_| None);
    println!("{} chats, {:?}", asked.len(), ran.went);
    assert_eq!(ran.wrong(asked), vec![], "{} asked", asked.len());
    assert_eq!(ran.went.aux_input_batches, pictures, "pictures computed");
}

/// **A text alone hears the published tokens, and no picture's plan runs.**
#[test]
fn a_text_alone_hears_the_published_tokens() {
    let mut all = published(false);
    all.push(chat("no picture"));
    assert_eq!(all.len(), 3);
    alone(&all, 0);
}

/// **The first chat with a picture hears the published tokens**, and the same text with another
/// picture hears its own.
#[test]
fn a_chat_with_one_picture_hears_the_published_tokens() {
    alone(&[chat("in the middle")], 1);
    alone(&[chat("in the middle, the other pictures")], 1);
}

/// **Every chat hears its tokens**: the picture in front, over the end of a record, behind a text
/// longer than the window, two pictures. Both pictures are computed once each and kept.
#[test]
fn every_chat_one_after_the_other_hears_the_published_tokens() {
    alone(&chats(), 2);
    alone(&published(true), 2);
}

//! **Equal tokens, other picture: the prefix cache gives the second request none of the first
//! one's pages past the picture.** Two requests whose prompts have equal token ids and whose
//! pictures differ come one after the other to the served session on the CPU (the tiny Gemma 3
//! with its picture part, the server's own scheduler over it, the prefix cache on). The second
//! must find nothing from the picture's first place on, and must hear the published tokens of its
//! own picture. A control asks the same chat twice: there the second run finds pages past the
//! picture, so the count of found tokens can see a hit across a picture.
//!
//! The rule that this tests: a prompt's rows are keys, and a place of a picture has the key
//! `token + number * span`, where the number names the picture's bytes in the session's ledger
//! (`keyed_rows` at admission). The cache compares keys only.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a test: it fails loudly, and its counts are read"
)]
#![allow(
    dead_code,
    reason = "the served helpers are shared with the picture tests"
)]

#[path = "gemma3_picture/chats.rs"]
mod chats;
#[path = "support/cpu_open.rs"]
mod cpu_open;
use cpu_open as cpu_kernels;
#[path = "support/cpu_server.rs"]
mod cpu_server;
#[path = "support/cpu_swapped.rs"]
mod cpu_swapped;
#[path = "support/seen.rs"]
mod seen;
#[path = "gemma3_picture/served.rs"]
mod served;
#[path = "support/server.rs"]
mod server;

use chats::{chats, Chat};
use coral_test_plans::picture_cpu::VOCAB;
use served::{serve, Small};
use server::Shares;

/// The prefix cache on, all else as a plain server.
const CACHED: Small = Small {
    shares: Shares::Pages,
    ..Small::PLAIN
};

/// Where a chat's first picture begins: the index of its place 0.
fn picture_at(c: &Chat) -> u64 {
    c.prompt
        .iter()
        .position(|w| *w >= VOCAB)
        .expect("a picture") as u64
}

/// The pairs of chats.json with equal prompts and other pictures, each with its published tokens.
fn pairs() -> Vec<[Chat; 2]> {
    let all = chats();
    let pairs: Vec<[Chat; 2]> = all
        .chunks(2)
        .take(7)
        .map(|two| [two[0].clone(), two[1].clone()])
        .collect();
    for [a, b] in &pairs {
        assert_eq!(a.prompt, b.prompt, "{}: equal token ids", a.shape);
        assert_ne!(a.pictures, b.pictures, "{}: other pictures", a.shape);
        assert_ne!(a.tokens, b.tokens, "{}: other answers", a.shape);
    }
    pairs
}

/// **Equal tokens, another picture, second after the first**: the second finds no page from the
/// picture on, and both hear their own published tokens. In both orders.
#[test]
fn equal_tokens_other_picture_reuses_no_page_past_the_picture() {
    let mut mixed = vec![];
    for [a, b] in pairs() {
        for two in [[a.clone(), b.clone()], [b.clone(), a.clone()]] {
            let ran = serve(&CACHED, &two, |_| None);
            let at = picture_at(&two[0]);
            println!(
                "PICTURE-KEY {}: picture at {at}, {} tokens found by the second, wrong: {:?}",
                two[0].shape,
                ran.found,
                ran.wrong(&two)
            );
            if ran.found > at || !ran.wrong(&two).is_empty() {
                mixed.push((two[1].shape.clone(), at, ran.found));
            }
        }
    }
    assert!(
        mixed.is_empty(),
        "the second request reused the first one's pages past the picture (shape, picture at, found): {mixed:?}"
    );
}

/// **Control: the same chat twice** finds pages past the picture for some chat, so the count of
/// found tokens above would see such a hit.
#[test]
fn same_chat_twice_reuses_pages_past_the_picture() {
    let mut past = 0;
    for [a, _] in pairs() {
        let two = [a.clone(), a.clone()];
        let ran = serve(&CACHED, &two, |_| None);
        assert_eq!(ran.wrong(&two), vec![], "{}", a.shape);
        let at = picture_at(&a);
        println!(
            "SAME-PICTURE {}: picture at {at}, {} tokens found by the second",
            a.shape, ran.found
        );
        if ran.found > at {
            past += 1;
        }
    }
    assert!(past > 0, "no rerun found a page past its picture");
}

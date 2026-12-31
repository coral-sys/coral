//! **Gemma 3 27B on two pretend MI210s with draft tokens from each request's own text, whose idle
//! chats go to the host's memory**: the chats of `fake_serve_mi210_two_host_cache.rs`, which says
//! what they are, with `--draft-tokens 5,1`: a request tries all that its text has.
#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

#[cfg(coral_fake_driver)]
#[path = "fake_serve_mi210_two_host_cache.rs"]
#[allow(dead_code, reason = "its own list of tests")]
mod two_host_cache;
// Its parts, as its own root names them.
#[cfg(coral_fake_driver)]
use two_host_cache::*;

/// The server's process: the words of `mi210_server`, and that a request tries all that its text
/// has.
#[cfg(coral_fake_driver)]
fn with_drafts(words: &[String]) -> Result<i32, String> {
    mi210_server::serve(&[words, &["--draft-tokens", "5,1"].map(str::to_string)].concat())
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use window_transfers as transfers;
    story::fall_into_circles();
    let tests: &[(&str, own_server::Test)] = &[
        (
            "both_stores_on_the_card",
            transfers::both_stores_on_the_card,
        ),
        (
            "both_stores_come_back_beside_draft_tokens",
            transfers::both_stores_come_back_beside_draft_tokens,
        ),
        (
            "pools_too_small_for_all",
            transfers::pools_too_small_for_all,
        ),
        (
            "each_place_is_given_again",
            transfers::each_place_is_given_again,
        ),
    ];
    own_server::main(tests, |words| two_host_cache::serve_by(words, with_drafts))
}

#[cfg(not(coral_fake_driver))]
fn main() {}

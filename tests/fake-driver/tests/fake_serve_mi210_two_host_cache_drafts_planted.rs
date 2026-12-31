//! **The missing pages and the changed answer, with the draft tokens of
//! `fake_serve_mi210_two_host_cache_drafts.rs`**: a program of its own, since one with all seven
//! tests takes two minutes on a quiet host.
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
            "a_changed_answer_goes_on_behind_the_prompt",
            transfers::a_changed_answer_goes_on_behind_the_prompt,
        ),
        (
            "a_page_behind_the_window_is_missing",
            transfers::a_page_behind_the_window_is_missing,
        ),
        (
            "a_page_of_the_whole_store_is_missing",
            transfers::a_page_of_the_whole_store_is_missing,
        ),
    ];
    own_server::main(tests, |words| two_host_cache::serve_by(words, with_drafts))
}

#[cfg(not(coral_fake_driver))]
fn main() {}

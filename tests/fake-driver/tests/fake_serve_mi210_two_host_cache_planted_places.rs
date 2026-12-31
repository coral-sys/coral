//! **The planted faults with a page at a wrong place, of `fake_serve_mi210_two_host_cache.rs`**,
//! which says what they are: that program once more, with these of its tests.
#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

#[cfg(coral_fake_driver)]
#[path = "fake_serve_mi210_two_host_cache.rs"]
mod two_host_cache;
// Its parts, as its own root names them.
#[cfg(coral_fake_driver)]
use two_host_cache::*;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    two_host_cache::main()
}

#[cfg(not(coral_fake_driver))]
fn main() {}

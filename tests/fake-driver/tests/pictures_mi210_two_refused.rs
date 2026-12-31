//! **The starts with pictures that are refused, of `pictures_mi210_two.rs`**, which says what they
//! are: that program once more, with this one of its tests.
#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

#[cfg(coral_fake_driver)]
#[path = "pictures_mi210_two.rs"]
mod pictures;
// Its parts, as its own root names them.
#[cfg(coral_fake_driver)]
use pictures::*;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    pictures::main()
}

#[cfg(not(coral_fake_driver))]
fn main() {}

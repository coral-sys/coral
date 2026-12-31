//! **The generated tables of the MI210 say of each build what its committed files say**, and a
//! table with one fault is refused by the field.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "judge/rows.rs"]
mod rows;
use rows::Card;

fn mi210() -> Card {
    Card {
        card: coral_kernel_mi210_declarations::card(),
        kernels: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../std/kernels/mi210/kernels"
        ),
        takes: [1; 6],
    }
}

#[test]
fn every_build_is_what_its_files_say() {
    rows::every_build_is_what_its_files_say(&mi210());
}

#[test]
fn a_typed_constant_is_needed_and_another_is_refused() {
    rows::a_typed_constant_is_needed_and_another_is_refused(&mi210());
}

#[test]
fn a_wrong_table_is_refused_by_its_field() {
    rows::a_wrong_table_is_refused_by_its_field(&mi210());
}

#[test]
fn exchanged_digests_are_refused() {
    rows::exchanged_digests_are_refused(&mi210());
}

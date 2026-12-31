//! A row that names one build, and a row that names a list of which nothing picks one.
use super::*;
use crate::buffer::OnGpu;
use crate::contract::AskedSizes;

static TWICE: Binary = Binary {
    entry: "twice",
    ..NONE
};

static LIST: &[&Binary] = &[&TWICE];

/// The entry that the row's build has, and why the contract is refused.
fn named(of: Builds) -> (&'static str, Option<&'static str>) {
    let asked = AskedSizes {
        sizes: vec![],
        params: vec![],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    let entry = one(&mut b, of).entry;
    (entry, b.refused)
}

#[test]
fn a_list_of_builds_needs_a_word_that_picks_one() {
    assert_eq!(named(Builds::One(&TWICE)), ("twice", None));
    let why = "the row names a list of builds, and the header does not say what picks one: `x: Each<ROWS>`";
    assert_eq!(named(Builds::Each(LIST)), ("", Some(why)));
}

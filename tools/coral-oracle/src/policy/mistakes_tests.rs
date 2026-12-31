//! The table's form: a row an operator, and what a condition does.
use super::*;

/// One row an operator, in the order of the ids, and no contract for which an operator asks
/// nothing.
#[test]
fn each_operator_has_one_row_that_always_asks() {
    assert!(
        REQUIRED.windows(2).all(|two| two[0].0 < two[1].0),
        "the order of the ids"
    );
    for (id, all) in REQUIRED {
        assert!(
            all.first().is_some_and(|(_, when)| when.is_empty()),
            "{id}: the first is one for every contract"
        );
        assert!(
            required(id, &[], 0).is_some_and(|names| !names.is_empty()),
            "{id}"
        );
    }
    assert_eq!(required("coral/input", &[], 9), None, "a leaf");
    assert_eq!(required("coral/of-nobody", &[], 9), None);
}

/// A mistake is asked where all that it needs holds, and once.
#[test]
fn a_mistake_that_is_none_is_not_asked() {
    let has = |id: &str, words: &[u64], items, name| {
        required(id, words, items).expect("a row").contains(&name)
    };
    assert!(has("coral/conv-shift", &[8, 3], 2, "next-rows-state"));
    assert!(
        !has("coral/conv-shift", &[8, 1], 2, "next-rows-state")
            && !has("coral/conv-shift", &[8, 3], 1, "next-rows-state")
    );
    let latent = |rows, items| {
        required(
            "coral/mla-attend-latent",
            &[rows, 2, 4, 2, 6, 4, 3, 2, 0],
            items,
        )
        .expect("a row")
    };
    let next = |names: Vec<&str>| names.iter().filter(|n| **n == "next-rows-key-seen").count();
    assert_eq!(
        [
            next(latent(1, 1)),
            next(latent(2, 1)),
            next(latent(1, 2)),
            next(latent(2, 2))
        ],
        [0, 1, 1, 1]
    );
}

/// The digest's text holds every name and every condition.
#[test]
fn the_text_holds_the_table() {
    let text = text(&|_| true);
    assert_eq!(text.lines().count(), REQUIRED.len());
    let shift = text
        .lines()
        .find(|l| l.starts_with("coral/conv-shift:"))
        .expect("its line");
    assert_eq!(shift, "coral/conv-shift: state-not-shifted own-input-left-out next-rows-state [Above(1, 1), Items]");
}

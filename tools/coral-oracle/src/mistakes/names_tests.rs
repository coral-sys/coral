//! The operators' lists and the functions here name the same mistakes: no test of an operator can
//! show a name of it that has no function, and a function that no operator lists would never be
//! asked.
use super::words::WORDS;
use super::*;
use std::collections::BTreeSet;

#[test]
fn every_listed_mistake_has_its_function_and_no_function_is_unlisted() {
    for (id, words) in WORDS
        .iter()
        .copied()
        .chain(family::operators().map(|row| (row.entry.id, row.words)))
    {
        let of_family = family::operator(id)
            .into_iter()
            .flat_map(|row| row.mistakes);
        let own = LISTS
            .iter()
            .filter(|(op, _)| *op == id)
            .flat_map(|(_, list)| list.iter())
            .chain(of_family);
        let functions: BTreeSet<&str> = own.map(|m| m.name).collect();
        let named = asked(LISTS, id, words, 2).unwrap_or_else(|why| panic!("{why}"));
        // Of a formula every general fault is asked that shows, and each has its function by its
        // name.
        if places::of(id).is_some() {
            assert!(
                !named.is_empty() && named.iter().all(|(_, of)| of.is_some()),
                "{id}: {named:?}"
            );
            assert!(functions.is_empty(), "{id}: lists beside a formula");
            continue;
        }
        // A family may have twelve: `oracle/family_tests.rs`.
        assert!(
            named.len()
                <= if family::operator(id).is_some() {
                    12
                } else {
                    8
                },
            "{id}: {named:?}"
        );
        let listed: BTreeSet<&str> = named.into_iter().map(|(name, _)| name).collect();
        assert_eq!(
            functions, listed,
            "{id}: the functions and the operator's list"
        );
    }
    let known: BTreeSet<&str> = WORDS.iter().map(|(id, _)| *id).collect();
    let without: Vec<_> = LISTS
        .iter()
        .map(|(id, _)| *id)
        .filter(|id| !known.contains(id))
        .collect();
    assert_eq!(without, [""; 0]);
}

/// An operator lists fewer where a mistake is none: one item has no other row, one head none to
/// exchange.
#[test]
fn a_mistake_that_is_none_is_not_asked() {
    let names = |id: &str, words: &[u64], items| {
        let named = asked(LISTS, id, words, items).unwrap_or_else(|why| panic!("{why}"));
        named
            .into_iter()
            .map(|(name, _)| name)
            .collect::<BTreeSet<_>>()
    };
    let attention = |heads, items| names("coral/attention", &[1, heads, 1, 8, 1, 0, 0, 0], items);
    assert!(
        attention(2, 2).contains("two-heads-exchanged")
            && !attention(1, 2).contains("two-heads-exchanged")
    );
    assert!(
        attention(2, 2).contains("next-rows-key-seen")
            && !attention(2, 1).contains("next-rows-key-seen")
    );
}

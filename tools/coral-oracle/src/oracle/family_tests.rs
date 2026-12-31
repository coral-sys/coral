//! The families' rows: what the shared tables' tests ask of an operator, asked of these; and that
//! no row moves what an older line names.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use super::*;
use crate::inputs::INPUTS;
use crate::judge::ops::OPS;
use crate::mistakes::words::WORDS;
use crate::mistakes::{LISTS, MORE};
use crate::oracle::Op;
use crate::places;
use crate::policy::{self, digest, digest_of, part_of, text, text_of, unit_text, RulesBeside, RULES};
use coral_tcb::digest::sha256;
use std::collections::BTreeSet;

/// Two operators of the shared table, which belong to no family.
const OLDER: [(&str, &[u64]); 2] = [
    ("coral/matmul", &[1, 8, 8, 0]),
    ("coral/rms-norm", &[1, 8, 1, 100_000, 0]),
];

#[test]
fn an_operator_has_one_row_in_one_family_and_none_in_the_shared_tables() {
    let ids: Vec<&str> = operators().map(|row| row.entry.id).collect();
    assert!(!ids.is_empty());
    assert_eq!(
        ids.iter().collect::<BTreeSet<_>>().len(),
        ids.len(),
        "{ids:?}"
    );
    for id in ids {
        assert!(
            OPS.iter().all(|e| e.id != id) && RULES.iter().all(|r| r.0 != id),
            "{id} stands in a shared table too"
        );
        let tables = [LISTS, MORE].concat().iter().any(|of| of.0 == id);
        let tables =
            tables || INPUTS.iter().any(|of| of.0 == id) || WORDS.iter().any(|of| of.0 == id);
        assert!(
            !tables && policy::mistakes::REQUIRED.iter().all(|r| r.0 != id),
            "{id}: its mistakes, words or inputs stand in a shared table too"
        );
    }
}

/// The words of a row read back to its operator; a word less, one more and a size of 0 are refused.
#[test]
fn a_rows_words_are_its_operators() {
    for row in operators() {
        let id = row.entry.id;
        let (op, _) = Op::from_attributes(id, row.words).expect(id);
        assert_eq!(op.id(), id);
        assert!(op.arity() > 0 && op.row_len() > 0, "{id}");
        // Its mistakes come from its formula, or somebody listed them, and never both.
        if places::of(id).is_some() {
            assert!(
                row.required.is_empty() && row.mistakes.is_empty() && row.more.is_empty(),
                "{id}: lists too"
            );
        } else {
            let first = row.required.first();
            assert!(
                first.is_some_and(|(_, when)| when.is_empty()),
                "{id}: the first is for every contract"
            );
            // Twelve, and not the shared table's eight: an operator with many operands has a
            // mistake of the next row for each.
            assert!(
                (1..=12).contains(&row.mistakes.len()),
                "{id}: {} mistakes",
                row.mistakes.len()
            );
        }
        assert!(row.entry.digest.is_some(), "{id}: no meaning is pinned");
        assert!(
            Op::from_attributes(id, &row.words[1..]).is_err(),
            "{id}: a word less"
        );
        assert!(
            Op::from_attributes(id, &[row.words, &[1]].concat()).is_err(),
            "{id}: a word more"
        );
        let mut none = row.words.to_vec();
        none[0] = 0;
        assert!(Op::from_attributes(id, &none).is_err(), "{id}: a size of 0");
    }
}

/// **A family's operator is in the text of the contracts that have it, and moves no other**: the
/// digest that each older line names stays, and so does an older contract's part of the unit's
/// rules. Planted: the same line put into the shared table moves them.
#[test]
fn a_familys_operator_moves_no_older_contracts_rules() {
    let beside = RulesBeside::default;
    assert_eq!(digest_of(OLDER.into_iter(), beside()), digest());
    let (table, whole) = (text(), unit_text());
    let older = part_of(&whole, &OLDER, false).expect("the sizes are read");
    for row in operators() {
        let id = row.entry.id;
        let own = |text: &str| {
            text.lines()
                .filter(|l| l.starts_with(&format!("{id}:")))
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        assert!(
            own(&table).is_empty() && own(&older).is_empty(),
            "{id} is in an older contract's rules"
        );
        let has = [OLDER[0], (id, row.words)];
        let with = text_of(has.into_iter(), beside());
        let added = with.strip_prefix(&table).expect("the table first");
        let lines = 1 + usize::from(policy::rule(id).is_some());
        assert_eq!(
            (own(added).len(), added.lines().count()),
            (lines, lines),
            "{added}"
        );
        assert_eq!(
            own(&part_of(&whole, &has, false).expect("the sizes are read")),
            own(added)
        );
        let planted = table.replacen("coral/matmul: ", &format!("{added}coral/matmul: "), 1);
        assert_ne!(
            sha256(planted.as_bytes()),
            digest(),
            "{id}: a line in the shared table moves every older digest"
        );
    }
}

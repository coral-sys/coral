//! **What the contracts over the pool say of the block table is one text at every class.** The
//! table stays on the device from step to step, so its range has to be the same fact, word for
//! word, in every plan, or it could not be carried from record to record: two facts over all
//! `8192 * slots` entries. Beside them each contract says that the class's requests have a row, and
//! that the table has no more rows than the kernels are tested at. The reduce of the split pair,
//! which reads no table, says nothing of it. Where the answers go apart the first launch says the
//! table's range too, for the ports find their pages by it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use coral_kernel_mi210::pools::MAX_SLOTS;
use coral_plan_schema::data::*;
use common::paged::{over_the_pool, SLOTS};

/// `k` times the table's rows, and `c`.
fn slots(k: i64, c: i64) -> LinearWire {
    LinearWire {
        constant: c,
        terms: vec![(k, VarWire::Param(SLOTS))],
        stride_terms: vec![],
    }
}

/// The facts of an event that name the table's rows: those over its entries, and what is said of
/// the count alone.
fn facts(e: &EventWire) -> (Vec<AssertWire>, Vec<LinearWire>) {
    let (mut entries, mut count) = (vec![], vec![]);
    for f in &e.int_pre {
        let AssertWire::AllHold {
            bounds, conclusion, ..
        } = f
        else {
            continue;
        };
        if bounds.contains(&slots(8192, 0)) {
            assert_eq!(bounds.len(), 1, "{f:?}");
            entries.push(f.clone());
        } else if format!("{f:?}").contains(&format!("{SLOTS:?}")) {
            assert!(bounds.is_empty() && conclusion.words.is_empty(), "{f:?}");
            count.push(conclusion.linear.clone());
        }
    }
    entries.sort();
    count.sort();
    (entries, count)
}

#[test]
fn the_table_facts_are_the_same_words_at_every_class() {
    let mut first: Option<Vec<AssertWire>> = None;
    for of in over_the_pool() {
        let (entries, count) = facts(&of.contract.events[0]);
        // The write is given no table: it puts rows where their own words say, and names the table
        // in its facts about them alone.
        let table = of
            .buffers
            .iter()
            .find(|b| b.1 == "table")
            .expect("a table")
            .0;
        let given = |l: &LaunchWire| {
            l.args
                .iter()
                .any(|a| matches!(a, ArgWire::Ptr { buffer, .. } if *buffer == table))
        };
        let apart = ["starts_parted", "prompts_parted"]
            .iter()
            .any(|of_two| of.name().starts_with(of_two));
        if !given(&of.contract.events[0].launches[0]) && !apart {
            assert!(of.name().starts_with("kv_write"), "{}", of.name());
            continue;
        }
        assert_eq!(
            entries.len(),
            2,
            "{}: a table's word is a page, from 0 to the last",
            of.name()
        );
        assert_eq!(
            *first.get_or_insert_with(|| entries.clone()),
            entries,
            "{}",
            of.name()
        );
        let mut want = vec![slots(1, -(of.requests as i64)), slots(-1, MAX_SLOTS as i64)];
        want.sort();
        // A launch that is not given the table says nothing of its rows.
        assert_eq!(
            count,
            if apart { vec![] } else { want.clone() },
            "{}",
            of.name()
        );
        for e in &of.contract.events[1..] {
            let said = if given(&e.launches[0]) {
                (entries.clone(), want.clone())
            } else {
                (vec![], vec![])
            };
            assert_eq!(facts(e), said, "{}: the reduce reads no table", of.name());
        }
    }
    assert!(first.is_some());
}

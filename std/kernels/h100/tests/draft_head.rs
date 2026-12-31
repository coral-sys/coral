//! **The catalog of the passes of DeepSeek-V2-Lite's draft head**: every contract is without a
//! fault, each has one entry for each step size that its part of the head runs at, and no two
//! entries do the same, since of two such a plan builder takes neither. `tests/flash_split.rs`
//! holds the attention's launches against the host code.
//!
//! Not held: what the kernels compute. Only a run on a card shows that.
#![allow(clippy::expect_used, reason = "a test fails loudly")]
use coral_kernel_h100::catalog::by_vocab::vocab_102400_draft_head::{catalog_of_passes_for, passes};
use coral_plan_schema::kernel::BatchBucketWire;
use std::collections::{BTreeMap, BTreeSet};

/// Step sizes of a server: the requests, and the rows. A token of each request, draft tokens beside
/// them, and prompts.
const STEPS: [(u64, u64); 12] = [
    (1, 1),
    (1, 2),
    (2, 2),
    (3, 4),
    (7, 8),
    (8, 8),
    (15, 16),
    (23, 24),
    (31, 32),
    (32, 32),
    (32, 512),
    (32, 16_384),
];
/// The sizes of the later passes that are no step of it.
const LATER: [(u64, u64); 5] = [(3, 3), (7, 7), (15, 15), (23, 23), (31, 31)];

fn steps() -> Vec<BatchBucketWire> {
    STEPS
        .map(|(rows, steps)| BatchBucketWire {
            requests: rows,
            tokens: steps,
        })
        .to_vec()
}

/// The contracts of the part that runs for a row of each request alone. The rows that emit are
/// gathered where there are others beside them.
const ONE_ROW_EACH: [&str; 8] = [
    "fa3_split_from",
    "add_norm",
    "gate_up",
    "act",
    "down",
    "add_rows",
    "logits",
    "first_largest_at_once",
];

#[test]
fn each_contract_has_one_entry_for_each_step_size_of_its_part() {
    let mut names = vec![];
    for (name, entries) in passes(&steps()) {
        let entries = entries.unwrap_or_else(|why| panic!("{name}: {why}"));
        let mut sizes: Vec<_> = entries
            .iter()
            .flat_map(|e| &e.covers.buckets)
            .map(|c| (c.tokens, c.requests))
            .collect();
        sizes.sort_unstable();
        let runs = |c: &&(u64, u64)| match name {
            _ if ONE_ROW_EACH.contains(&name) => c.0 == c.1,
            "head_rows" => c.1 > 1,
            _ => true,
        };
        let mut all: Vec<_> = STEPS
            .iter()
            .chain(&LATER)
            .filter(runs)
            .map(|(rows, steps)| (*steps, *rows))
            .collect();
        all.sort_unstable();
        assert_eq!(sizes, all, "{name}");
        names.push(name);
    }
    assert_eq!(names.len(), names.iter().collect::<BTreeSet<_>>().len());
    // The start with its product and bias, the angles, the turn, the store, the attention, the
    // sums, the gated layer, the logits and the pick; and the token and the row of a later pass.
    assert_eq!(names.len(), 15, "{names:?}");
}

/// **No two entries cover the same at one step size.** The bias alone would be the operator of the
/// head's last sum at the same width, so it is a part of the start.
#[test]
fn no_two_entries_do_the_same() {
    let catalog = catalog_of_passes_for(&steps());
    let mut found: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for e in &catalog.entries {
        let mut covers = e.covers.clone();
        for size in std::mem::take(&mut covers.buckets) {
            found
                .entry(format!("{size:?} {covers:?}"))
                .or_default()
                .push(&e.id);
        }
    }
    let twice: Vec<_> = found.values().filter(|ids| ids.len() > 1).collect();
    assert!(!found.is_empty() && twice.is_empty(), "{twice:?}");
}

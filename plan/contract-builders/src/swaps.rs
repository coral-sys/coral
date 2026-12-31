//! Which order the lists of a contract's events come into, as swaps of two entries each
//! ([`swaps_of`]). A proposal, not counted as trusted: [`crate::sorted`] makes the swaps, and swaps
//! lose no entry, whatever they are. It is the order of `coral_plan_schema::normal`, into which a
//! catalog puts a plan's contracts: a start compares the two whole.
use crate::sorted::{EventSwaps, Swaps};
use coral_plan_schema::contract_data::{ContractWire, EventWire};
use coral_plan_schema::normal::places;

/// The swaps that bring entry `i` of a list to the place `to[i]`, each place once.
fn swaps(mut to: Vec<usize>) -> Swaps {
    let mut out = vec![];
    for i in 0..to.len() {
        while to[i] != i {
            let j = to[i];
            out.push((i, j));
            to.swap(i, j);
        }
    }
    out
}

/// The place of each of `keys` when they are sorted; of equal ones the first comes first.
fn ranked<K: Ord>(keys: &[K]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by_key(|i| &keys[*i]);
    let mut to = vec![0; keys.len()];
    for (at, i) in order.into_iter().enumerate() {
        to[i] = at;
    }
    to
}

/// The swaps for each event of `contract`.
///
/// # Errors
///
/// As [`places`].
pub(crate) fn swaps_of(contract: &ContractWire) -> Result<Vec<EventSwaps>, &'static str> {
    // `places` reads each event's facts sorted, and each once.
    let mut told = contract.clone();
    for e in &mut told.events {
        for facts in [&mut e.int_pre, &mut e.int_post] {
            facts.sort();
            facts.dedup();
        }
    }
    let of = |(e, at): (&EventWire, _)| {
        let coral_plan_schema::normal::EventPlaces {
            reads,
            writes,
            int_pre,
            int_post,
        } = at;
        let by = |places: Vec<usize>| swaps(ranked(&places));
        EventSwaps {
            preds: swaps(ranked(&e.preds)),
            reads: by(reads),
            writes: by(writes),
            facts: (swaps(ranked(&e.int_pre)), swaps(ranked(&e.int_post))),
            int_pre: by(int_pre),
            int_post: by(int_post),
        }
    };
    Ok(contract.events.iter().zip(places(&told)?).map(of).collect())
}

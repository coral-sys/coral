//! A contract with its unordered lists in one order ([`normal`]), as a catalog hands it to a plan.
//! Not trusted: a start holds a plan's contract against its declaration, whose own order a proved
//! function makes (`coral_plan_contract_builders::sorted`).
//!
//! Which order it is gives [`crate::normal::places`], which only borrows the contract: a list
//! sorted by any numbers has the same entries. A plan's contract and its declaration are compared
//! whole, so where they stand in different orders a start refuses the plan.
use crate::contract_data::*;
use crate::normal::{places, EventPlaces};
use std::mem::take;

/// `contract` with the unordered lists of each event sorted, and an exact repeat of a fact dropped.
///
/// Two differences stay visible: which number each of two buffers has that nothing in the contract
/// tells apart but the device the frame puts them on, and the policy's numbering of two codecs
/// under which one event reads or writes the same cells.
///
/// # Errors
/// [`TOO_MUCH_WORK`](crate::normal::TOO_MUCH_WORK), when the order of the buffers and parameters
/// that no launch, item count, port, body node or output names takes more than
/// [`MOST_READS`](crate::normal::MOST_READS). No count of them is refused for itself.
pub fn normal(contract: ContractWire) -> Result<ContractWire, &'static str> {
    sorted_by(contract, places)
}

/// Why places are refused that are not one for each entry.
pub(crate) const OTHER_PLACES: &str =
    "the search for the order of a contract's lists gave no place for an entry, or one too many";

/// [`normal`], in the order that `places` gives for the contract with its facts sorted and none
/// twice.
pub(crate) fn sorted_by(
    mut contract: ContractWire,
    places: impl FnOnce(&ContractWire) -> Result<Vec<EventPlaces>, &'static str>,
) -> Result<ContractWire, &'static str> {
    for e in &mut contract.events {
        e.preds.sort_unstable();
        for facts in [&mut e.int_pre, &mut e.int_post] {
            facts.sort();
            facts.dedup();
        }
    }
    let all = places(&contract)?;
    if all.len() != contract.events.len() {
        return Err(OTHER_PLACES);
    }
    for (e, at) in contract.events.iter_mut().zip(all) {
        e.reads = in_order(take(&mut e.reads), &at.reads)?;
        e.writes = in_order(take(&mut e.writes), &at.writes)?;
        e.int_pre = in_order(take(&mut e.int_pre), &at.int_pre)?;
        e.int_post = in_order(take(&mut e.int_post), &at.int_post)?;
    }
    Ok(contract)
}

/// The entries of `list`, all of them, sorted by the numbers `at`, one for each. Entries with one
/// number keep their order.
fn in_order<T>(list: Vec<T>, at: &[usize]) -> Result<Vec<T>, &'static str> {
    if list.len() != at.len() {
        return Err(OTHER_PLACES);
    }
    let mut all: Vec<(usize, T)> = at.iter().copied().zip(list).collect();
    all.sort_by_key(|(at, _)| *at);
    Ok(all.into_iter().map(|(_, x)| x).collect())
}

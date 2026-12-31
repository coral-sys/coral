//! The largest number that a contract's own facts allow in a port, for the check of the values on a
//! card ([`super::values_on`]) and for the one of a unit alone (`one_unit.rs`).
use super::{
    tied::{has_of, Has, Step},
    values,
};
use coral_plan_ir::data::{AssertData, ContractData, PortData};

/// **The largest number that the facts allow in port `p`**, and whether nobody knows it
/// ([`values::bound`]): the least `c` of those that say `c - word >= 0` of a number of the port.
/// One that speaks of some of them, as of two of a row's settings, counts for all: so less is asked
/// than the facts allow, and never more. One that holds only where a guard does counts as if it
/// always held, which asks less than the facts allow. So does one whose words lie partly outside
/// the port, for it bounds a neighbour's words too. Another table may lie in the same buffer, and
/// what is said of its words is nothing of these. Where a bound may have a part of a number, or
/// nobody knows where its table lies, nobody knows the largest.
#[must_use]
pub fn largest(at: &Step<'_>, c: &ContractData, p: &PortData) -> (Option<u64>, bool) {
    let (mut all, mut lost) = (vec![], false);
    for f in c.events.iter().flat_map(|e| &e.int_pre) {
        let AssertData::AllHold {
            conclusion: x,
            guards,
            bounds,
            ..
        } = f
        else {
            continue;
        };
        let ([(-1, word)], true, true) = (
            x.words.as_slice(),
            x.linear.terms.is_empty(),
            x.linear.stride_terms.is_empty(),
        ) else {
            continue;
        };
        match has_of(at, word, bounds, p) {
            Has::Numbers => all.extend(
                u64::try_from(x.linear.constant)
                    .ok()
                    .map(|most| (most, !guards.is_empty())),
            ),
            Has::Bytes => lost = true,
            Has::Nothing => {}
        }
    }
    let (most, unknown) = values::bound(&all);
    (most, unknown || lost)
}

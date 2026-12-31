//! A refusal of `super` that a start gives as well. Not counted as trusted: it gives no value (rule
//! `early-refusals-give-no-value`).
use crate::contract_data::{AssertWire, ContractWire};

/// Refuses a contract of which some launch asks for a fact that is a number below 0 whatever the
/// step is. No plan can show such a fact, and a start asks a plan for each fact that a launch asks:
/// so a plan with this contract would be refused there. Here a catalog hears it, and offers no
/// kernel at these sizes.
pub fn possible(c: &ContractWire) -> Option<()> {
    let below = |f: &AssertWire| match f {
        AssertWire::AllHold {
            rank: _,
            bounds,
            guards,
            conclusion,
        } => {
            let l = &conclusion.linear;
            let number =
                l.terms.is_empty() && l.stride_terms.is_empty() && conclusion.words.is_empty();
            bounds.is_empty() && guards.is_empty() && number && l.constant < 0
        }
        AssertWire::Stores { .. } | AssertWire::Distinct { .. } | AssertWire::Apart { .. } => false,
    };
    let mut asked = c.events.iter().flat_map(|e| &e.int_pre);
    (!asked.any(below)).then_some(())
}

//! **What the text of a kernel says** ([`TextRead`]) for one variant, at its numbers and sizes: a
//! catalog's entry reads it of the text ([`crate::kernel::TextEntry`]), and makes the contract for
//! a need of it.
use crate::contract_entry::EntryVariant;
use crate::data::ContractWire;
use crate::normal::normal;

/// What a variant of a contract says at its sizes, in its own numbers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TextRead {
    /// The contract.
    pub contract: ContractWire,
    /// The build of each launch.
    pub builds: Vec<&'static str>,
    /// What it says beside them.
    pub said: EntryVariant,
    /// How many of its launches, the first ones, run once in a step, apart from the others.
    pub once: usize,
}

impl TextRead {
    /// What a text says. A declared contract is sorted here, in its own numbers, before a plan's go
    /// in and never after: so it stands in the order in which its declaration has it, whatever
    /// numbers a plan gives.
    ///
    /// # Errors
    ///
    /// The contract is too much alike to be sorted ([`normal`]).
    pub fn of(
        contract: ContractWire,
        builds: Vec<&'static str>,
        said: EntryVariant,
        once: usize,
    ) -> Result<TextRead, &'static str> {
        let contract = if said.origin.is_some() {
            normal(contract)?
        } else {
            contract
        };
        Ok(TextRead {
            contract,
            builds,
            said,
            once,
        })
    }
}

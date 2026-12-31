//! Coral's prefix cache: a tree of the pages of earlier requests, with a mark at each page's end. A
//! new request continues from a step that an earlier request ran over the same first tokens. The
//! lookup itself compares the tokens; a hash never decides a match.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate (publish.py checks
// this guard).
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod bytes;
mod config;
mod marks;
mod nodes;
mod numbered;
mod order;
mod page_use;
mod pages;
mod states;

pub use order::LastStateOrder;
pub use page_use::{AgedByAnswer, AgedByPrompt, PageUseOrder, PromptEndAge};
pub use marks::{mark_tree, MarkEnd, MarkTree, RadixCache, MOST_STORES};
pub use states::StatesByUse;
pub use config::{BadSize, RadixConfig};

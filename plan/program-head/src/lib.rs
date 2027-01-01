//! **The first lines of a program's text** (see `README.md`): what the program takes and gives,
//! said by the text itself. The emitter that writes a text and the start that takes one both use
//! this crate, so neither believes the other's lines.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

// What Verus knows of the plan's plain types that a program is described with.
use coral_plan_ir as _;

mod head;

pub use head::{check_head, with_head, ArraySaid, GivesSaid, HeadSaid, TakesSaid};
#[cfg(verus_keep_ghost)]
pub use head::{
    head, lemma_head, lemma_said_the_same, made_of, one_array, said_by, text_says,
    theorem_one_text_one_data,
};

//! The choice of experts, their weights ([`choice`], and [`routed`] by DeepSeek-V4's score), and
//! the sum of what they give ([`fused`]), or by a pinned kernel over FP4 weights ([`tiled`]).
//!
//! The graph's operators for the products speak of the experts that a row takes, one after another.
//! A program has them only together, with the sum, as one function.
//!
//! **Which order of work Qwen 3.6 35B-A3B can afford on 8 chips.** A layer has 256 experts and a
//! shared one, `down(silu(gate(x)) * up(x))` with rows of 2,048 and 512 numbers inside, and a row
//! takes 8 and the shared one. The cut is by the inner width: a chip has 64 of the 512 numbers of
//! every expert, 101 million weights a layer, 202 MB in bf16. With `R` rows, for one layer on one
//! chip:
//!
//! | Order | Products of a row with an expert | Arrays beside the weights | Its time on a v5e chip |
//! | --- | --- | --- | --- |
//! | a matrix copied for each (row, taken expert) | `9 R` | `9 R * 786 kB`: 3.6 GB for 512 rows | not tried |
//! | rows gathered by expert, a fixed room for each | that of the room | the room has to be `R`, since all rows may take one expert, and then no product is saved. A smaller one loses rows, or needs turns | some five times as long with turns, and far longer if all rows take one expert |
//! | **every expert over all rows, a table of shares** | `257 R` | `R * 66 kB` of gates and ups: 34 MB for 512 rows | the shortest |
//!
//! The last one is what stands here. It does near 30 times the products that the choice asks for
//! (202 million operations a row and layer; 512 rows over 40 layers: 4.1 TFLOP), and it is the
//! fastest all the same: it reads the weights once and moves nothing else that is large, and no
//! choice can lose a row or change the time. It takes no temporary memory beside its arguments.
//!
//! The times are of steps of 512 rows on one chip, with random weights; this order was timed with
//! the shared expert in it, and the others apart from it. Longer steps were not measured.
use super::OperatorInput;
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::{Element, Val};
use crate::why::EmitError;
use vstd::prelude::*;

pub mod choice;
pub mod fused;
pub mod tiled;
pub mod tiles;
pub mod routed;
#[cfg(test)]
pub(crate) mod tests;

/// [`super::operator`] for the operators of this family.
///
/// # Errors
/// Inputs that do not fit the words.
pub fn operator(
    b: &mut ModuleBuilder,
    id: &str,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Option<Val>, EmitError> {
    let made = match id {
        "coral/expert-choice" => choice::choice(b, words, rows, inputs),
        "coral/routed-choice" => routed::routed_choice(b, words, rows, inputs),
        _ => return Ok(None),
    };
    made.map(Some)
}

verus! {

fn refuse<T>(at: &'static str, why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at, why })
}

/// Products are of floats alone.
fn plain_numbers(b: &ModuleBuilder, at: &'static str, x: Val) -> (r: Result<(), EmitError>)
    ensures
        r is Ok && b.has(x) ==> float_format(b.type_of(x).element),
{
    match b.element(x) {
        Element::Bf16 | Element::F32 => Ok(()),
        _ => refuse(at, "the numbers are no bf16 or f32"),
    }
}

/// Numbers of experts are i32, as a gather wants them.
fn names(b: &ModuleBuilder, at: &'static str, ids: Val) -> (r: Result<(), EmitError>)
    ensures
        r is Ok && b.has(ids) ==> b.type_of(ids).element is I32,
{
    match b.element(ids) {
        Element::I32 => Ok(()),
        _ => refuse(at, "the experts' numbers are no i32"),
    }
}

} // verus!

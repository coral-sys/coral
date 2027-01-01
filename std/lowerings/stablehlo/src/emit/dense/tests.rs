//! Each operator run on numbers, against its meaning written down in f64 here, element by element
//! and item by item as `exact` in `coral/std/ops/dense` says it.
//!
//! The limits. The runner divides a difference by the larger of 1 and the wanted number. A number
//! stored in bf16 has 8 digits, so one rounding is off by at most 2^-8 / (1 + 2^-8) of it: the
//! limit 2^-8 leaves 2^-16 for what is lost in f32 before. An f32 operation is off by at most
//! 2^-24, called a step here; each test says how many it has. The inputs are sixteenths below 8, so
//! their products are whole numbers of 1/256 below 64, and an f32 has the sum of up to 2^10 of them
//! exactly: such an operator has the limit 0 in f32, and one rounding in bf16.
use super::super::{NormInput, OperatorInput};
use crate::builder::ModuleBuilder;
use crate::cases::{shown, write_case};
use crate::ir::{Element, Module, Type, Val};
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};

mod arithmetic;
mod fronted;
pub mod by_meaning;
pub mod gated_attention;
pub mod gemma;
mod hyper;
mod moves;
mod norm_of_a_sum;
mod pairs;
pub mod sample;
mod sizes;
mod turn;

/// One rounding to bf16.
pub const BF16: f64 = 1.0 / 256.0;
/// So many operations in f32.
pub const fn steps(n: u32) -> f64 {
    n as f64 / 16_777_216.0
}

/// `n` numbers that a bf16 has exactly, no two neighbours the same: sixteenths, up to 8 on both
/// sides of 0.
pub fn numbers(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 20) % 255) as f64 / 16.0 - 127.0 / 16.0
    };
    (0..n).map(|_| draw()).collect()
}

/// An input of an operator, whole on the one chip: each item's own, or one for all.
pub enum In {
    Rows(Element, Vec<u64>, Vec<f64>),
    Flat(Element, Vec<u64>, Vec<f64>),
}

/// The rows `[rows, length]` with such numbers.
pub fn rows(element: Element, rows: u64, numbers: &[f64]) -> In {
    let length = numbers.len() as u64 / rows;
    In::Rows(element, vec![rows, length], numbers.to_vec())
}

pub fn flat(element: Element, shape: &[u64], numbers: &[f64]) -> In {
    In::Flat(element, shape.to_vec(), numbers.to_vec())
}

fn whole(of: &Type) -> ProgramArrayWire {
    ProgramArrayWire {
        element: of.element,
        shape: of.shape.clone(),
        place: ProgramPlaceWire::Whole,
    }
}

/// The module of operator `id` for `items` items, and the type of its result.
fn module(
    id: &str,
    words: &[u64],
    items: u64,
    inputs: &[In],
) -> Result<Option<(Module, Type)>, EmitError> {
    let takes = inputs.iter().enumerate().map(|(slot, i)| {
        let (In::Rows(element, shape, _) | In::Flat(element, shape, _)) = i;
        let of = Type {
            element: *element,
            shape: shape.clone(),
        };
        ProgramTakesWire {
            slot: slot as u32,
            array: whole(&of),
            donated: false,
        }
    });
    let mut b = ModuleBuilder::new(MeshShape { chips: 1 }, takes.collect())?;
    let operands: Vec<OperatorInput> = (0u32..)
        .zip(inputs)
        .map(|(at, i)| match i {
            In::Rows(..) => OperatorInput::Rows(Val(at)),
            In::Flat(..) => OperatorInput::Flat(Val(at)),
        })
        .collect();
    let Some(made) = super::operator(&mut b, NormInput::AsStored, id, words, items, &operands)?
    else {
        return Ok(None);
    };
    let of = b.ty(made).clone();
    let left = ProgramGivesWire {
        into: ProgramResultWire::Fresh(inputs.len() as u32),
        array: whole(&of),
    };
    Ok(Some((b.finish(vec![made], vec![left])?, of)))
}

/// Case `name`: operator `id` with `words` for `items` items gives `wanted`.
pub fn check(
    name: &str,
    id: &str,
    words: &[u64],
    items: u64,
    inputs: &[In],
    wanted: Vec<f64>,
    tolerance: f64,
) {
    let made = module(id, words, items, inputs).unwrap_or_else(|why| panic!("{name}: {why:?}"));
    let (module, _) = made.expect("an operator of this family");
    let given: Vec<_> = inputs
        .iter()
        .map(|i| {
            let (In::Rows(.., numbers) | In::Flat(.., numbers)) = i;
            vec![numbers.clone()]
        })
        .collect();
    let name = format!("dense-{name}");
    write_case(&name, &module, &given, &[vec![wanted]], tolerance);
}

/// The type of an input without its numbers: rows where `Ok`, one array for all where `Err`.
pub type Shape<'a> = (Element, Result<&'a [u64], &'a [u64]>);

/// What the operator gives for inputs of these shapes.
pub fn result_of(
    id: &str,
    words: &[u64],
    items: u64,
    inputs: &[Shape],
) -> Result<Option<Type>, EmitError> {
    let inputs: Vec<In> = inputs
        .iter()
        .map(|(element, shape)| match shape {
            Ok(shape) => In::Rows(*element, shape.to_vec(), vec![]),
            Err(shape) => In::Flat(*element, shape.to_vec(), vec![]),
        })
        .collect();
    let made = module(id, words, items, &inputs)?;
    Ok(made.map(|(module, of)| {
        assert!(shown(&module).contains("func.return"), "{id}: no text");
        of
    }))
}

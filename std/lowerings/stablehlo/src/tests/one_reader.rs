//! Who reads a clamp's result ([`Module::clamps_have_one_reader`]).
use crate::ir::{BinaryOperation, Element, Instruction, Module, Operation, Type, Val};
use crate::why::EmitError;

fn step(op: Operation, reads: &[u32]) -> Instruction {
    Instruction {
        op,
        operands: reads.iter().map(|v| Val(*v)).collect(),
        results: vec![of()],
    }
}

fn of() -> Type {
    Type {
        element: Element::I32,
        shape: vec![4],
    }
}

/// A module of these steps over one input, value 0.
fn module(steps: Vec<Instruction>, outputs: &[u32]) -> Module {
    Module {
        chips: 1,
        takes: Vec::new(),
        inputs: vec![of()],
        steps,
        gives: Vec::new(),
        outputs: outputs.iter().map(|v| Val(*v)).collect(),
        in_place: Vec::new(),
        calls: Vec::new(),
    }
}

fn clamp(x: u32) -> Instruction {
    step(Operation::Clamp { least: -2, most: 9 }, &[x])
}

fn sum(a: u32, b: u32) -> Instruction {
    step(Operation::Binary(BinaryOperation::Add), &[a, b])
}

fn said(m: &Module) -> Option<&'static str> {
    match m.clamps_have_one_reader() {
        Ok(()) => None,
        Err(EmitError::Shape { why, .. }) => Some(why),
        Err(other) => panic!("{other:?}"),
    }
}

/// A clamp that is read once, and what is made of it too, passes. What the clamp itself reads may
/// have as many readers as it likes, and so may a value that comes of no clamp.
#[test]
fn a_clamp_with_one_reader_passes() {
    assert_eq!(said(&module(vec![clamp(0)], &[1])), None);
    assert_eq!(said(&module(vec![clamp(0), sum(1, 0)], &[2, 0])), None);
    assert_eq!(said(&module(vec![sum(0, 0), sum(1, 1)], &[1, 2])), None);
    // Two clamps of one value, each with its own reader.
    assert_eq!(said(&module(vec![clamp(0), clamp(0)], &[1, 2])), None);
}

/// Two readers are refused, wherever they are: two steps, one step twice, a step and an output,
/// two outputs, and not at the clamp itself but behind it.
#[test]
fn a_clamp_with_two_readers_is_refused() {
    let two = Some("a value made of a clamp's result has two readers, which may find two integers");
    let cases = [
        module(vec![clamp(0), sum(1, 0), sum(1, 0)], &[2, 3]),
        module(vec![clamp(0), sum(1, 1)], &[2]),
        module(vec![clamp(0), sum(1, 0)], &[1, 2]),
        module(vec![clamp(0)], &[1, 1]),
        module(vec![clamp(0), sum(1, 0)], &[2, 2]),
    ];
    for (n, m) in cases.iter().enumerate() {
        assert_eq!(said(m), two, "case {n}");
    }
}

/// So is one that nobody reads, and a step that reads what is not made yet.
#[test]
fn a_clamp_without_a_reader_is_refused() {
    let none = Some("a value made of a clamp's result that nobody reads");
    assert_eq!(said(&module(vec![clamp(0)], &[0])), none);
    assert_eq!(said(&module(vec![clamp(0), sum(1, 0)], &[0])), none);
    let early = Some("a step reads a value that no step before it makes");
    assert_eq!(said(&module(vec![sum(0, 2), clamp(0)], &[2])), early);
}

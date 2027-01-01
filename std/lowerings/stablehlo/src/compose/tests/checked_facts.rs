//! What a contract promises of whole numbers after a launch, held against the bounds of the token's
//! note: the two facts of a served head are taken, and each planted fault is refused by its name.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand};
use super::ranks::{asked, head};
use crate::checked::{
    facts::{bounds_at, has_all},
    note::LoweringNote,
    origin::Steps,
    unit::Unchecked,
};
use crate::ir::{Element, Instruction, Module, Operation, Type, Val};
use coral_plan_schema::data::{AssertWire, FamilyWire, OperandWire, OutputWire, WordKindWire, WordWire};

const CHIPS: usize = 4;
const ROWS: i64 = 8;
/// All words: two a chip.
const VOCAB: i64 = 8;

/// The last unit of a step; with `cold` the launch asks that nobody draws.
fn step(cold: bool) -> Hand {
    let mut h = head(CHIPS, ROWS as usize, false, true);
    if cold {
        h.event().int_pre.push(asked(0, 0));
    }
    h
}

/// The word of row `Dim(0) + further` of an output.
fn stored(out: &OutputWire, further: i64) -> WordWire {
    let cell = &out.view.cells[0];
    let first = cell.offset.linear.constant / 8 + further;
    word(cell.buffer, WordKindWire::I64, first, &[(1, dim(0))])
}

/// The word of a row's token.
fn token(h: &Hand) -> WordWire {
    stored(h.contract.outputs.last().expect("the tokens"), 0)
}

/// For each of the first `many` rows `base + times * word` is not below 0.
fn range(many: i64, base: i64, times: i64, of: WordWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(many, &[])],
        guards: vec![],
        conclusion: sum(base, &[], &[(times, of)]),
    }
}

/// What the check says if the contract promises this too.
fn said(cold: bool, change: impl FnOnce(&mut Hand)) -> Vec<Unchecked> {
    let h = step(cold);
    let mut of = h.clone();
    change(&mut of);
    h.checked(&of, CHIPS as u64)
}

/// The first fact is refused for this, and it is the one thing that is.
fn refused(change: impl FnOnce(&mut Hand), why: &'static str) {
    assert_eq!(said(false, change), vec![Unchecked::Fact(0, why)]);
}

const NARROW: &str = "a narrower range than the note's";
const NO_TABLE: &str = "a range of words that no result of the program has";
const NO_NOTE: &str = "a range of numbers of which no note says one";

/// Both facts of a served head, of every row that is built, and in the text of either kind.
#[test]
fn the_two_facts_of_a_head_are_taken() {
    for cold in [false, true] {
        let all = said(cold, |h| {
            let t = token(h);
            h.event().int_post = vec![range(ROWS, 2, 1, t.clone()), range(ROWS, VOCAB - 1, -1, t)];
        });
        assert_eq!(all, vec![], "{cold}");
    }
}

/// One closer than the note says, on each side.
#[test]
fn a_bound_that_is_one_too_tight_is_refused() {
    for (base, times) in [(1, 1), (VOCAB - 2, -1)] {
        refused(
            |h| {
                let f = range(ROWS, base, times, token(h));
                h.event().int_post.push(f);
            },
            NARROW,
        );
    }
}

/// The words of a table that the program does not give, and those of the right one from the second
/// row on, or one more than it has: the last lies past the array.
#[test]
fn words_of_no_result_are_refused() {
    let position = |h: &mut Hand| {
        let mut t = token(h);
        t.buffer = h.contract.inputs[0].view.cells[0].buffer;
        let f = range(ROWS, 2, 1, t);
        h.event().int_post.push(f);
    };
    refused(position, NO_TABLE);
    let further = |h: &mut Hand| {
        let t = stored(h.contract.outputs.last().expect("the tokens"), 1);
        let f = range(ROWS, 2, 1, t);
        h.event().int_post.push(f);
    };
    refused(further, NO_TABLE);
    let longer = |h: &mut Hand| {
        let f = range(ROWS + 1, 2, 1, token(h));
        h.event().int_post.push(f);
    };
    refused(longer, NO_TABLE);
}

/// A step of fewer rows than its table: the program lays the new tokens before the old ones, and
/// the facts are of the new ones alone. **One row more is the first old one**, of which no note
/// says anything, though the array has it.
#[test]
fn the_rows_of_a_longer_table_are_the_new_ones_alone() {
    const OLD: i64 = 4;
    for cold in [false, true] {
        let mut h = step(cold);
        let all = h.arrays.arrays.len();
        for a in &mut h.arrays.arrays[all - CHIPS..] {
            assert_eq!(a.array.shape, [ROWS as u64]);
            a.array.shape = vec![(ROWS + OLD) as u64];
        }
        let module = h.on(CHIPS as u64).expect("one text");
        let joins = |s: &Instruction| {
            let long = s.results[0].shape.first() == Some(&((ROWS + OLD) as u64));
            long && matches!(s.op, Operation::Concatenate { dim: 0 })
        };
        assert!(module.steps.iter().any(joins), "new rows before old ones");
        let said = |many: i64| {
            let mut of = h.clone();
            let t = token(&h);
            let both = [range(many, 2, 1, t.clone()), range(many, VOCAB - 1, -1, t)];
            of.event().int_post.extend(both);
            h.checked(&of, CHIPS as u64)
        };
        let refused = |why| vec![Unchecked::Fact(0, why), Unchecked::Fact(1, why)];
        assert_eq!(said(ROWS), vec![], "{cold}");
        assert_eq!(said(ROWS - 1), vec![], "{cold}");
        assert_eq!(said(ROWS + 1), refused(NO_NOTE), "{cold}");
        assert_eq!(said(ROWS + OLD), refused(NO_NOTE), "{cold}");
        assert_eq!(said(ROWS + OLD + 1), refused(NO_TABLE), "{cold}");
    }
}

/// Five new tokens and three old ones, one behind the other: **the first five have the note's
/// bounds only where the new ones come first**, and a join side by side has them in no order.
#[test]
fn a_join_in_the_other_order_is_refused() {
    const TOKEN: (i64, i64) = (-2, 7);
    let of = |shape: &[u64]| Type {
        element: Element::I64,
        shape: shape.to_vec(),
    };
    let (new, old) = (Val(0), Val(1));
    let note = LoweringNote::Chosen {
        words: vec![8],
        rows: 5,
        part: Val(9),
        read: None,
        value: new,
        least: TOKEN.0,
        most: TOKEN.1,
    };
    let notes = [note];
    let said = |rows: u64, dim: usize, order: Vec<Val>, many: i64| {
        let given = [of(&[5, 1]), of(&[rows, 1])];
        let (all, line) = if dim == 0 {
            (of(&[5 + rows, 1]), of(&[5 + rows]))
        } else {
            (of(&[5, 2]), of(&[10]))
        };
        let step = |op, operands, to: &Type| Instruction {
            op,
            operands,
            results: vec![to.clone()],
        };
        let module = Module {
            chips: 1,
            takes: vec![],
            inputs: given.to_vec(),
            steps: vec![
                step(Operation::Concatenate { dim }, order, &all),
                step(Operation::Reshape, vec![Val(2)], &line),
            ],
            gives: vec![],
            outputs: vec![Val(3)],
            in_place: vec![None],
            calls: vec![],
        };
        let [a, b] = given;
        let types = [a, b, all, line];
        bounds_at(&Steps::of(&module, &types), &notes, Val(3), many)
    };
    assert_eq!(said(3, 0, vec![new, old], 5), Some(TOKEN));
    assert_eq!(said(3, 0, vec![new, old], 6), None);
    assert_eq!(said(3, 0, vec![old, new], 5), None);
    // As many old ones as new ones: only the order tells them apart.
    assert_eq!(said(5, 0, vec![new, old], 5), Some(TOKEN));
    assert_eq!(said(5, 0, vec![old, new], 5), None);
    assert_eq!(said(5, 1, vec![new, old], 5), None);
}

/// Another output of the unit has whole numbers of which no note says a bound: the positions, which
/// it hands on.
#[test]
fn a_result_that_is_no_choice_is_refused() {
    let mut h = step(false);
    let choice = h.contract.body.last().expect("the choice");
    let OperandWire::Input(position) = choice.args[2] else {
        panic!("a port")
    };
    let place = h.contract.outputs.len();
    // Each chip has its own, for all do the same.
    for chip in 0..CHIPS {
        let to = h.array(Element::I64, &[ROWS as u64]);
        h.on_chip(to.0 as usize, chip);
        h.store(to, Element::I64, 1, OperandWire::Input(position));
    }
    let mut of = h.clone();
    let t = stored(&of.contract.outputs[place], 0);
    of.event().int_post.push(range(ROWS, 2, 1, t));
    assert_eq!(
        h.checked(&of, CHIPS as u64),
        vec![Unchecked::Fact(0, NO_NOTE)]
    );
}

/// A fact that is no range over the words of a table is refused by its kind, and not skipped.
#[test]
fn a_fact_of_another_kind_is_refused() {
    let family = |h: &Hand| FamilyWire {
        rank: 1,
        bounds: vec![linear(ROWS, &[])],
        guards: vec![],
        value: sum(0, &[], &[(1, token(h))]),
    };
    let distinct = |h: &mut Hand| {
        let FamilyWire {
            rank,
            bounds,
            guards,
            value,
        } = family(h);
        h.event().int_post.push(AssertWire::Distinct {
            rank,
            bounds,
            guards,
            value,
        });
    };
    refused(
        distinct,
        "that no two numbers are alike, of other places than a table's rows",
    );
    let apart = |h: &mut Hand| {
        let (left, right) = (family(h), family(h));
        h.event().int_post.push(AssertWire::Apart { left, right });
    };
    refused(apart, "that two tables have no number in common");
    let some_rows = |h: &mut Hand| {
        let t = token(h);
        let f = AssertWire::AllHold {
            rank: 1,
            bounds: vec![linear(ROWS, &[])],
            guards: vec![sum(0, &[], &[(1, t.clone())])],
            conclusion: sum(2, &[], &[(1, t)]),
        };
        h.event().int_post.push(f);
    };
    refused(
        some_rows,
        "a range that is asked of some points alone, or of several numbers",
    );
    let twice = |h: &mut Hand| {
        let f = range(ROWS, 100, 2, token(h));
        h.event().int_post.push(f);
    };
    refused(twice, NARROW);
}

/// A number that goes into another integer type keeps the note's bounds only where the type has all
/// of them: -2 is none of an unsigned one.
#[test]
fn another_type_has_to_have_all_of_the_range() {
    let token = (-2, VOCAB - 1);
    assert!(has_all(Element::I64, token) && has_all(Element::I32, token));
    for e in [
        Element::U32,
        Element::U16,
        Element::U8,
        Element::Bool,
        Element::F32,
    ] {
        assert!(!has_all(e, token), "{e:?}");
    }
    assert!(!has_all(Element::I32, (-2, 1 << 31)));
}

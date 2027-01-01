//! **A step of 1,025 rows of one prompt over a window of 1,024 is refused by the check, by name**,
//! at the attention's node and at the pool that comes back. A kernel that stores through a window
//! begins to read a window before its last rows, so the first row of such a step would be lost.
//!
//! The emitter refuses the step too and makes no text of it. So its text is written here by the
//! builder, as the walk writes one: the attention by [`attend_and_keep`], which asks nothing of the
//! rows. No listed kernel is for so many rows; the check finds one by its digest and not by its
//! sizes, so a listed digest gets as far as the comparison. The same step of 1,024 rows owes
//! nothing.
use super::attention::{C, D, H};
use super::own_rows::KV;
use super::windowed_step::{listed, Step, DIVISOR, NODE, SMALL};
use crate::builder::{finished::NotedModule, ModuleBuilder};
use crate::checked::unit::{refusals, NodeSeen, SeenAs, Unchecked, ValueSeen, WhoHasWhat};
use crate::emit::pages::{attend_and_keep, KeyValuePages};
use crate::emit::{operator, OperatorInput};
use crate::ir::Element::Bf16;
use crate::ir::Val;
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramTakesWire};

const WINDOW: usize = 1024;
/// What the check says of such a step.
const WHY: &str = "a step of more rows than its window, which would leave the first of them out";

/// A step of so many rows. A request's list has places for as many of one prompt and more.
fn of(rows: usize) -> Step {
    let mut step = Step {
        rows,
        pages: 320,
        ..SMALL
    };
    step.by.lists = 300;
    assert!(rows <= step.by.lists * C && step.by.sees == WINDOW);
    step
}

/// The text of a step and where each node of the body is in it, as the walk would write them.
fn written(step: &Step) -> Result<(NotedModule, WhoHasWhat), EmitError> {
    let size = |n: usize| n as u64;
    let rows = size(step.rows);
    let arrays: Vec<_> = step
        .hand()
        .arrays
        .arrays
        .into_iter()
        .map(|a| a.array)
        .collect();
    // The queries, the keys, the values, the pool, its three tables and the slots; then the result.
    let (out, given) = arrays.split_last().expect("arrays");
    let pool = step.by.pool.0 as u32;
    let takes = (0..).zip(given).map(|(slot, array)| ProgramTakesWire {
        slot,
        array: array.clone(),
        donated: slot == pool,
    });
    let mut b = ModuleBuilder::new(MeshShape { chips: 1 }, takes.collect())?;
    let mut nodes = vec![];
    let mut seen = |b: &ModuleBuilder, value: Val, before: usize| {
        nodes.push(NodeSeen {
            chip: 0,
            at: ValueSeen {
                value,
                bits_of: None,
                of: SeenAs::Itself,
            },
            note: b.note_of(value, before).expect("a note"),
        });
    };
    let mut made = vec![];
    for row in [1, 2] {
        let x = OperatorInput::Rows(b.bits_as(Val(row), Bf16)?);
        let before = b.notes_made();
        let twice = operator(&mut b, "coral/add", &[size(KV), 2, 0], rows, &[x, x])?;
        let twice = twice.expect("an operator");
        seen(&b, twice, before);
        made.push(twice);
    }
    let table = |of: BufferIxWire| Val(of.0 as u32);
    let over = KeyValuePages {
        pool: Val(pool),
        pages: table(step.by.table),
        lens: table(step.by.listed),
        starts: table(step.by.starts),
        high: None,
    };
    let new = [made[0], made[1], table(step.by.slots)];
    let hand = step.hand();
    let words = &hand.ops[NODE].attributes;
    assert_eq!(words[8], DIVISOR);
    let call = step.kernel(listed(size(WINDOW)));
    let before = b.notes_made();
    let (attended, left) = attend_and_keep(&mut b, &call, words, Val(0), new, over)?;
    seen(&b, attended, before);
    assert_eq!(b.shape(attended), [rows, size(H * D)]);
    let gives = vec![
        ProgramGivesWire {
            into: ProgramResultWire::InPlace(pool),
            array: given[pool as usize].clone(),
        },
        ProgramGivesWire {
            into: ProgramResultWire::Fresh(size(given.len()) as u32),
            array: out.clone(),
        },
    ];
    Ok((
        b.finished(vec![left, attended], gives)?,
        WhoHasWhat {
            nodes,
            some: vec![],
        },
    ))
}

/// What the check has against the step's text, held against its own contract.
fn against(step: &Step) -> Vec<Unchecked> {
    let (done, who) = written(step).expect("a text");
    let of = step.hand().deployment();
    refusals(
        &done,
        &of.contracts[0],
        &of.policy.ops,
        &of.policy.codecs,
        &who,
    )
}

#[test]
fn a_step_of_one_row_more_than_the_window_is_refused_by_the_check() {
    let said = against(&of(WINDOW + 1));
    assert!(said.contains(&Unchecked::Node(NODE, WHY)), "{said:?}");
    let pool = said
        .iter()
        .any(|x| matches!(x, Unchecked::Rest(_, no) if *no == WHY));
    assert!(pool, "{said:?}");
}

/// So it is the one row that is refused above, and nothing about how the text is written here.
#[test]
fn a_step_of_as_many_rows_as_the_window_owes_nothing() {
    assert_eq!(against(&of(WINDOW)), []);
}

/// The emitter alone would never show the check such a step.
#[test]
fn the_emitter_makes_no_text_of_such_a_step() {
    let emitted = |rows: usize| {
        let step = of(rows);
        let calls = vec![step.kernel(listed(WINDOW as u64))];
        step.hand().with_kernels(1, calls)
    };
    assert!(emitted(WINDOW).is_ok());
    let why = format!("{:?}", emitted(WINDOW + 1).expect_err("a refusal"));
    assert!(why.contains("more rows than the window"), "{why}");
}

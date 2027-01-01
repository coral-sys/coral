//! The check of a row that the text joins out of all chips' parts for some items alone
//! ([`crate::checked::for_some::joined`]), as DeepSeek-V4's entries are: each chip makes its part
//! for the items of a list, and the parts of all chips one behind the other are turned and cut by
//! each chip for itself. A right unit is taken, and each lie is refused by its name.
use crate::emit::NormInput;
use super::by_hand::Hand;
use crate::builder::finished::NotedModule;
use crate::builder::ModuleBuilder;
use crate::checked::for_some::{ForSome, SomeOperand, SomeSeen};
use crate::checked::unit::{refusals, NodeSeen, SeenAs, Unchecked, ValueSeen, WhoHasWhat};
use crate::emit::dense::{parts_in_order, proved};
use crate::emit::OperatorInput;
use crate::ir::Element::{Bf16, I32};
use crate::ir::Val;
use crate::layout::MeshShape;
use crate::proofs::operators::ProvedOperator;
use coral_plan_schema::data::*;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramTakesWire};

const CHIPS: u64 = 2;
/// Items of a step, numbers of a chip's row, entries of the list.
const ITEMS: u64 = 3;
const ROW: u64 = 4;
const LISTED: u64 = 2;
/// The words of the nodes: a chip's part of the row, the parts of both, a run of the whole that
/// has numbers of each, and a chip's row as it is.
const PART: [u64; 4] = [1, ROW, 1, 2];
const JOINED: [u64; 3] = [1, 2, 2];
const ACROSS: [u64; 4] = [1, ROW, 1, 2];
const WHOLE: [u64; 4] = [1, ROW, 0, ROW];
/// Which input of the text the rows, the list and another one are: a chip has its own rows and both
/// lists.
const ROWS: Val = Val(0);
const LIST: Val = Val(1);
const OTHER: Val = Val(2);
/// The nodes: the two parts, the join, the run of it on each chip, the rows as they are.
const JOIN: usize = 2;

/// The contract. Its buffers are each chip's rows, the lists, and each chip's store. Its program
/// has the lists on every chip.
fn contract() -> Hand {
    let mut h = Hand::new(ITEMS as i64, 0);
    let given = [0, 1].map(|_| h.array(Bf16, &[ITEMS, ROW]));
    for _ in 0..2 {
        h.array(I32, &[LISTED]);
    }
    let kept = [0, 1].map(|_| h.array(Bf16, &[ITEMS, ROW]));
    for chip in 0..2 {
        h.on_chip(given[chip].0 as usize, chip);
        h.on_chip(kept[chip].0 as usize, chip);
    }
    let rows = given.map(|x| h.row(x, Bf16, ROW as i64));
    let parts = [0, 1].map(|c| h.node("coral/slice", &PART, std::slice::from_ref(&rows[c]), 2));
    let joined = h.node("coral/concat", &JOINED, &parts, ROW as i64);
    for _ in 0..2 {
        h.node("coral/slice", &ACROSS, std::slice::from_ref(&joined), 2);
    }
    for (row, to) in rows.into_iter().zip(kept) {
        let whole = h.node("coral/slice", &WHOLE, &[row], ROW as i64);
        h.store(to, Bf16, ROW as i64, whole);
    }
    h
}

/// The text of `h` and the walk's word, where the text takes the rows by the list `by`.
fn text(h: &Hand, by: Val) -> (NotedModule, WhoHasWhat) {
    let array = |at: usize| h.arrays.arrays[at].array.clone();
    let takes = (0..4).map(|at| ProgramTakesWire {
        slot: at,
        array: array(at as usize),
        donated: false,
    });
    let mesh = MeshShape { chips: CHIPS };
    let mut m = ModuleBuilder::new(mesh, takes.collect()).expect("the arrays");
    let rows = OperatorInput::Rows;
    let listed = m.shape(by)[0];
    let taken = m.take_rows(ROWS, by).expect("rows by a list");
    let part = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Slice,
        &PART,
        listed,
        &[rows(taken)],
    );
    let part = part.expect("a run of columns");
    let joined = parts_in_order(&mut m, &JOINED, listed, part).expect("the parts in order");
    let of = [rows(joined)];
    let across = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Slice,
        &ACROSS,
        listed,
        &of,
    );
    let across = across.expect("a run of columns");
    let whole = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Slice,
        &WHOLE,
        ITEMS,
        &[rows(ROWS)],
    );
    let whole = whole.expect("the row");
    let gives = [4, 5].map(|at| ProgramGivesWire {
        into: ProgramResultWire::Fresh(at),
        array: array(at as usize),
    });
    let done = m.finished(vec![whole], gives.to_vec());
    let done = done.expect("of its type");
    let value = |(of, words): (ProvedOperator, &[u64]), operand, value, (note, long)| ForSome {
        of,
        words: words.to_vec(),
        which: by,
        operands: vec![operand],
        value,
        note,
        items: ITEMS,
        long,
    };
    let (slice, concat) = (ProvedOperator::Slice, ProvedOperator::Concat);
    let some = vec![
        value((slice, &PART), SomeOperand::Taken(ROWS), part, (0, 2)),
        value((concat, &JOINED), SomeOperand::Parts(0), joined, (1, ROW)),
        value((slice, &ACROSS), SomeOperand::Same(1), across, (2, 2)),
    ];
    let listed = |chip, by: usize| NodeSeen {
        chip,
        at: ValueSeen {
            value: some[by].value,
            bits_of: None,
            of: SeenAs::ForSome(SomeSeen {
                by,
                items: ITEMS,
                long: some[by].long,
            }),
        },
        note: usize::MAX,
    };
    let as_it_is = |chip| NodeSeen {
        chip,
        at: ValueSeen {
            value: whole,
            bits_of: None,
            of: SeenAs::Itself,
        },
        note: 3,
    };
    let nodes = vec![
        listed(0, 0),
        listed(1, 0),
        listed(0, 1),
        listed(0, 2),
        listed(1, 2),
        as_it_is(0),
        as_it_is(1),
    ];
    (done, WhoHasWhat { nodes, some })
}

/// What the check has against the text of `h` that goes by this list, held against `asked` with the
/// walk's word changed.
fn said((h, by): (&Hand, Val), asked: &Hand, lie: impl FnOnce(&mut WhoHasWhat)) -> Vec<Unchecked> {
    let (done, mut who) = text(h, by);
    lie(&mut who);
    let of = asked.deployment();
    refusals(
        &done,
        &of.contracts[0],
        &of.policy.ops,
        &of.policy.codecs,
        &who,
    )
}

/// It says this.
fn says(all: &[Unchecked], wanted: &str) {
    let all = format!("{all:?}");
    assert!(all.contains(wanted), "{wanted}: {all}");
}

/// This change of the contract is refused in these words.
fn unlike(why: &str, change: impl FnOnce(&mut Hand)) {
    let mut asked = contract();
    change(&mut asked);
    says(&said((&contract(), LIST), &asked, |_| {}), why);
}

/// And so is this lie of the walk.
fn refused(why: &str, lie: impl FnOnce(&mut WhoHasWhat)) {
    says(&said((&contract(), LIST), &contract(), lie), why);
}

/// The join is a node of chip 0, and the other chip's node goes on with it all the same.
#[test]
fn a_join_for_the_items_of_a_list_is_taken_on_each_chip() {
    assert_eq!(said((&contract(), LIST), &contract(), |_| {}), vec![]);
}

/// Planted: two chips' parts exchanged, one chip's part twice, one part too few, and a part that
/// the walk puts on another chip.
#[test]
fn a_join_of_other_parts_is_refused() {
    let order = "Node(2, \"a join for some items that does not take every chip's part once";
    unlike(order, |h| h.contract.body[JOIN].args.swap(0, 1));
    unlike(order, |h| {
        h.contract.body[JOIN].args[1] = h.contract.body[JOIN].args[0].clone();
    });
    unlike(order, |h| drop(h.contract.body[JOIN].args.pop()));
    unlike(order, |h| {
        h.contract.body[JOIN].args[0] = OperandWire::Input(0);
    });
    refused(order, |who| who.nodes[1].chip = 0);
}

/// Planted: a part of another closing row. The text takes the rows by the other list, whose numbers
/// may be the same, and the walk says one list, and then another one for the join alone.
#[test]
fn a_part_of_another_lists_row_is_refused() {
    let by_two = said((&contract(), OTHER), &contract(), |who| {
        for s in &mut who.some {
            s.which = LIST;
        }
    });
    says(&by_two, "rows that no line of the text takes by the list");
    refused("rows that go by another list", |who| {
        who.some[1].which = OTHER;
    });
}

/// Planted: each chip has a list of its own, so row `k` of two chips' parts may be of two items.
#[test]
fn a_list_of_each_chips_own_is_refused() {
    let mut apart = contract();
    for (at, chip) in [(2, 0), (3, 1)] {
        apart.on_chip(at, chip);
    }
    let other = "Node(2, \"a join for some items by a list that is not one on all chips";
    says(&said((&apart, LIST), &apart, |_| {}), other);
}

/// The walk's word of the join: a value that is none, one of a later place, and all chips' parts
/// where the note has none.
#[test]
fn a_join_that_is_not_what_the_walk_says_is_refused() {
    refused("a value that is made of a later one", |who| {
        who.some[1].operands = vec![SomeOperand::Parts(1)];
    });
    refused("of a value that is no join", |who| {
        who.some[1].operands = vec![SomeOperand::Same(0), SomeOperand::Same(0)];
    });
    refused("whose note is not over all chips' parts", |who| {
        who.some[2].operands = vec![SomeOperand::Parts(1)];
    });
    refused("a value for some items of another length", |who| {
        who.some[1].long = ROW - 1;
    });
}

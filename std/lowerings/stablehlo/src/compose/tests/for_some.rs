//! The check of values that the text makes for some items alone ([`crate::checked::for_some`]): a
//! right unit is taken, and each lie of the walk, of the text or of a reader is refused by its
//! name.
use crate::emit::NormInput;
use super::by_hand::Hand;
use crate::builder::finished::NotedModule;
use crate::builder::ModuleBuilder;
use crate::checked::for_some::{long_of, ForSome, SomeOperand, SomeSeen};
use crate::checked::unit::{refusals, NodeSeen, SeenAs, Unchecked, ValueSeen, WhoHasWhat};
use crate::emit::dense::proved;
use crate::emit::OperatorInput;
use crate::ir::Element::{Bf16, I32};
use crate::ir::Val;
use crate::layout::MeshShape;
use crate::proofs::operators::ProvedOperator;
use coral_plan_schema::data::*;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramTakesWire};

/// Items of a step, numbers of a row, entries of the list.
const ITEMS: u64 = 3;
const ROW: u64 = 4;
const LISTED: u64 = 2;
/// The words of the three nodes: two numbers of the row, these and the whole row behind them, and
/// the row as it is.
const CUT: [u64; 4] = [1, ROW, 1, 2];
const BESIDE: [u64; 3] = [1, 2, ROW];
const WHOLE: [u64; 4] = [1, ROW, 0, ROW];

/// The contract: of each item its row, two numbers of it, and these with the row behind them. The
/// row is what is stored.
fn contract() -> Hand {
    let mut h = Hand::new(ITEMS as i64, 0);
    let x = h.array(Bf16, &[ITEMS, ROW]);
    let (_, _) = (h.array(I32, &[LISTED]), h.array(I32, &[LISTED]));
    let to = h.array(Bf16, &[ITEMS, ROW]);
    let row = h.row(x, Bf16, ROW as i64);
    let cut = h.node("coral/slice", &CUT, std::slice::from_ref(&row), 2);
    h.node("coral/concat", &BESIDE, &[cut, row.clone()], 6);
    let whole = h.node("coral/slice", &WHOLE, &[row], ROW as i64);
    h.store(to, Bf16, ROW as i64, whole);
    h
}

/// The text and the walk's word: the first two nodes are made for the items of a list alone, which
/// is input 1. `second` takes the row of the second node by the list in this input.
fn text(h: &Hand, second: Val) -> (NotedModule, WhoHasWhat) {
    let array = |at: usize| h.arrays.arrays[at].array.clone();
    let takes = (0..3).map(|slot| ProgramTakesWire {
        slot,
        array: array(slot as usize),
        donated: false,
    });
    let mut m = ModuleBuilder::new(MeshShape { chips: 1 }, takes.collect()).expect("three arrays");
    let (x, which) = (Val(0), Val(1));
    let rows = |v| OperatorInput::Rows(v);
    let first = m.take_rows(x, which).expect("rows by a list");
    let cut = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Slice,
        &CUT,
        LISTED,
        &[rows(first)],
    );
    let cut = cut.expect("a run of columns");
    let again = m.take_rows(x, second).expect("rows by a list");
    let of = [rows(cut), rows(again)];
    let beside = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Concat,
        &BESIDE,
        LISTED,
        &of,
    );
    let beside = beside.expect("side by side");
    let whole = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Slice,
        &WHOLE,
        ITEMS,
        &[rows(x)],
    );
    let whole = whole.expect("a run of columns");
    let gives = ProgramGivesWire {
        into: ProgramResultWire::Fresh(3),
        array: array(3),
    };
    let done = m.finished(vec![whole], vec![gives]).expect("of its type");
    let value = |of, words: &[u64], operands, value, note, long| ForSome {
        of,
        words: words.to_vec(),
        which,
        operands,
        value,
        note,
        items: ITEMS,
        long,
    };
    let taken = SomeOperand::Taken(x);
    let some = vec![
        value(ProvedOperator::Slice, &CUT, vec![taken], cut, 0, 2),
        value(
            ProvedOperator::Concat,
            &BESIDE,
            vec![SomeOperand::Same(0), taken],
            beside,
            1,
            6,
        ),
    ];
    let seen = |value, of, note| NodeSeen {
        chip: 0,
        at: ValueSeen {
            value,
            bits_of: None,
            of,
        },
        note,
    };
    let by = |by, long| {
        SeenAs::ForSome(SomeSeen {
            by,
            items: ITEMS,
            long,
        })
    };
    let nodes = vec![
        seen(cut, by(0, 2), usize::MAX),
        seen(beside, by(1, 6), usize::MAX),
        seen(whole, SeenAs::Itself, 2),
    ];
    (done, WhoHasWhat { nodes, some })
}

/// What the check has against the text, held against `asked` with the walk's word changed.
fn said(second: Val, asked: &Hand, lie: impl FnOnce(&mut WhoHasWhat)) -> Vec<Unchecked> {
    let (done, mut who) = text(&contract(), second);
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

/// The walk's lie is refused in these words.
fn refused(why: &str, lie: impl FnOnce(&mut WhoHasWhat)) {
    let said = format!("{:?}", said(Val(1), &contract(), lie));
    assert!(said.contains(why), "{why}: {said}");
}

/// And so is this change of the contract.
fn unlike(why: &str, change: impl FnOnce(&mut Hand)) {
    let mut asked = contract();
    change(&mut asked);
    let said = format!("{:?}", said(Val(1), &asked, |_| {}));
    assert!(said.contains(why), "{why}: {said}");
}

#[test]
fn values_for_the_items_of_a_list_are_taken() {
    assert_eq!(said(Val(1), &contract(), |_| {}), vec![]);
}

/// The text takes the second node's row by another list, whose numbers may be the same: the walk
/// says one list, and then the other.
#[test]
fn two_lists_are_not_one() {
    let other = "rows that no line of the text takes by the list";
    let by_two = format!("{:?}", said(Val(2), &contract(), |_| {}));
    assert!(by_two.contains(other), "{by_two}");
    let told = format!(
        "{:?}",
        said(Val(2), &contract(), |who| who.some[1].which = Val(2))
    );
    assert!(told.contains("rows that go by another list"), "{told}");
}

/// Whoever reads such a value as if it had a row for every item: an output, a node, and a walk that
/// says so of the node itself.
#[test]
fn a_reader_that_takes_the_value_for_every_item_is_refused() {
    unlike("Output(0, \"another value than", |h| {
        h.contract.outputs[0].source = OperandWire::Body(0)
    });
    unlike("Node(2, \"another value than", |h| {
        h.contract.body[2].args[0] = OperandWire::Body(0)
    });
    refused("Node(1, \"another node than the one", |who| {
        who.nodes[0].at.of = SeenAs::Itself;
        who.nodes[0].note = 0;
    });
    refused("Node(0, \"more items than the value has rows", |who| {
        who.nodes[0].at.of = SeenAs::Itself;
        who.nodes[0].note = 0;
    });
}

#[test]
fn a_node_that_is_not_what_the_list_says_is_refused() {
    unlike("Node(0, \"other words", |h| h.ops[0].attributes[2] = 0);
    unlike("Node(1, \"another node than the one", |h| {
        h.contract.body[1].args.swap(0, 1)
    });
    unlike("Node(1, \"another number of operands", |h| {
        h.contract.body[1].args.pop();
    });
    refused("Node(0, \"more items than the node", |who| {
        who.some[0].items = ITEMS - 1;
        who.some[1].items = ITEMS - 1;
        for node in &mut who.nodes[..2] {
            if let SeenAs::ForSome(n) = &mut node.at.of {
                n.items = ITEMS - 1;
            }
        }
    });
    refused("Node(0, \"a value for some items that the walk", |who| {
        if let SeenAs::ForSome(n) = &mut who.nodes[0].at.of {
            n.by = 2;
        }
    });
}

#[test]
fn a_value_that_is_not_what_the_walk_says_is_refused() {
    refused("a value that is made of a later one", |who| {
        who.some[1].operands[0] = SomeOperand::Same(1);
    });
    refused("a note of another value", |who| who.some[0].note = 1);
    refused("an operand of another kind", |who| {
        who.some[0].operands[0] = SomeOperand::Flat(Val(0));
    });
    refused("rows of another length", |who| {
        who.some[0].items = ITEMS + 1;
    });
    refused("of another length, or of an operator", |who| {
        who.some[0].long = 3;
    });
}

/// A row turned by its item's own angles, for the items of a list alone: the text takes the row,
/// the cosines and the sines by the list, and a walk that takes one for the other is refused.
#[test]
fn a_row_turned_for_the_items_of_a_list_is_taken() {
    const TURN: [u64; 4] = [1, 1, ROW, 0];
    let half = ROW / 2;
    let mut h = Hand::new(ITEMS as i64, 0);
    let x = h.array(Bf16, &[ITEMS, ROW]);
    h.array(I32, &[LISTED]);
    let angles = [0, 1].map(|_| h.array(Bf16, &[ITEMS, half]));
    let to = h.array(Bf16, &[ITEMS, ROW]);
    let row = h.row(x, Bf16, ROW as i64);
    let [cosines, sines] = angles.map(|a| h.row(a, Bf16, half as i64));
    let of = [row.clone(), cosines, sines];
    h.node("coral/rotate-pairs", &TURN, &of, ROW as i64);
    let whole = h.node("coral/slice", &WHOLE, &[row], ROW as i64);
    h.store(to, Bf16, ROW as i64, whole);
    let array = |at: usize| h.arrays.arrays[at].array.clone();
    let takes = (0..4).map(|slot| ProgramTakesWire {
        slot,
        array: array(slot as usize),
        donated: false,
    });
    let mut m = ModuleBuilder::new(MeshShape { chips: 1 }, takes.collect()).expect("four arrays");
    let which = Val(1);
    let taken = [Val(0), Val(2), Val(3)].map(|v| m.take_rows(v, which).expect("rows by a list"));
    let of = taken.map(OperatorInput::Rows);
    let turned = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::RotatePairs,
        &TURN,
        LISTED,
        &of,
    );
    let turned = turned.expect("turned rows");
    let of = [OperatorInput::Rows(Val(0))];
    let whole = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Slice,
        &WHOLE,
        ITEMS,
        &of,
    )
    .expect("the row");
    let gives = ProgramGivesWire {
        into: ProgramResultWire::Fresh(4),
        array: array(4),
    };
    let done = m.finished(vec![whole], vec![gives]).expect("of its type");
    let said = |operands: [u32; 3]| {
        let some = ForSome {
            of: ProvedOperator::RotatePairs,
            words: TURN.to_vec(),
            which,
            operands: operands.map(|v| SomeOperand::Taken(Val(v))).to_vec(),
            value: turned,
            note: 0,
            items: ITEMS,
            long: ROW,
        };
        let seen = |value, of, note| NodeSeen {
            chip: 0,
            at: ValueSeen {
                value,
                bits_of: None,
                of,
            },
            note,
        };
        let by = SeenAs::ForSome(SomeSeen {
            by: 0,
            items: ITEMS,
            long: ROW,
        });
        let nodes = vec![seen(turned, by, usize::MAX), seen(whole, SeenAs::Itself, 1)];
        let who = WhoHasWhat {
            nodes,
            some: vec![some],
        };
        let asked = h.deployment();
        refusals(
            &done,
            &asked.contracts[0],
            &asked.policy.ops,
            &asked.policy.codecs,
            &who,
        )
    };
    assert_eq!(said([0, 2, 3]), vec![]);
    let swapped = format!("{:?}", said([0, 3, 2]));
    let other = "rows that no line of the text takes by the list";
    assert!(swapped.contains(other), "{swapped}");
}

/// How long a value for some items is, by the words that each operator has in DeepSeek-V4's entry:
/// with one word less or more the check knows no length, and the walk tells nothing.
#[test]
fn each_operator_has_its_length_by_its_own_words() {
    for (of, words, long) in [
        (ProvedOperator::Concat, &[1, 448, 64][..], 512),
        (ProvedOperator::RmsNorm, &[1, 512, 1, 1_000_000, 0], 512),
        (ProvedOperator::Slice, &[1, 512, 448, 64], 64),
        (ProvedOperator::BlockEntry, &[4, 0, 512, 1], 512),
        (ProvedOperator::RotatePairs, &[1, 1, 64, 1], 64),
        (ProvedOperator::MxCodes, &[448, 64, 8, 127], 448),
        (ProvedOperator::MxScales, &[448, 64, 8, 127], 7),
    ] {
        assert_eq!(long_of(of, words), Some(long), "{of:?}");
        if of != ProvedOperator::Concat {
            assert_eq!(long_of(of, &words[1..]), None, "{of:?}");
            assert_eq!(long_of(of, &[words, &[1]].concat()), None, "{of:?}");
        }
    }
}

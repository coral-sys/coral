//! The token that a row takes in, from the host or from the picks of the step before, which stay on
//! the chips: `coral/feed-word` in front of the embedding, by the contract `feed_token` of
//! `coral-kernel-contract-parts`. Only the chips have seen such a pick, so one that is no token has
//! to become token 0 there.
use super::super::dense::picked::{picked_by, picked_rows};
use super::super::dense::{Stands, AT_THE_FIRST_BYTE};
use super::super::alone::picks_are_chip_0s;
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, REQUESTS};
use super::case;
use super::ranks::asked_of;
use crate::cases::{write_case, OnChips};
use crate::ir::Element::{Bf16, F32, I32, I64, U16, U32};
use crate::ir::{Module, Number, Operation, Val};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramResultWire;

const VOCAB: usize = 10;
/// How many picks the chips keep.
const KEPT: usize = 7;
/// What the host puts where the chips have the token.
const FILLER: f64 = 0x7FFF_FFFF as f64;
/// The last step's picks: tokens, no choice, a row that was not finite, the first number behind the
/// vocabulary, and one whose low half is a token.
const PICKS: [f64; KEPT] = [7.0, -2.0, 3.0, -1.0, 10.0, 4_294_967_299.0, 9.0];

/// A row's word of the host, whether it is fed, from which pick, and the token that it takes in.
const ROWS: [(f64, f64, f64, f64); 12] = [
    (5.0, 0.0, 0.0, 5.0),
    (FILLER, 1.0, 0.0, 7.0),
    (FILLER, 1.0, 1.0, 0.0),
    (FILLER, 1.0, 3.0, 0.0),
    (FILLER, 1.0, 6.0, 9.0),
    (FILLER, 0.0, 0.0, 0.0),
    (FILLER, 1.0, 4.0, 0.0),
    (FILLER, 1.0, 5.0, 0.0),
    // A row of the host's may have any number in the place of the pick.
    (8.0, 0.0, 99.0, 8.0),
    (9.0, 0.0, -2_147_483_648.0, 9.0),
    (-1.0, 0.0, 2.0, 0.0),
    (10.0, 0.0, 2.0, 0.0),
];

fn column(of: impl Fn(&(f64, f64, f64, f64)) -> f64) -> Vec<f64> {
    ROWS.iter().map(of).collect()
}

/// The port over the picks, as the contract has it: an item has one member where its word `has` is
/// 1, and reads the pick that its word `src` names, one of the first so many.
fn fed(h: &mut Hand, picks: BufferIxWire, has: BufferIxWire, src: BufferIxWire) -> OperandWire {
    let [has, src] = [has, src].map(|t| word(t, WordKindWire::I32, 0, &[(1, dim(0))]));
    let items = h.contract.items.linear.clone();
    let mut view = Hand::rows_view(picks, I64, items, (1, 0, 1));
    view.cells[0].offset = sum(0, &[], &[(8, src.clone())]);
    view.guards = vec![
        sum(-1, &[], &[(1, has.clone())]),
        sum(0, &[], &[(1, src.clone())]),
        sum(-1, &[(1, REQUESTS)], &[(-1, src)]),
    ];
    let port = h.port(view);
    let own = h.contract.inputs.last_mut().expect("the port");
    own.members = sum(0, &[], &[(1, has)]);
    port
}

/// The host's words, the picks, and the tables `has` and `src`: buffers 0 to 3.
fn given(h: &mut Hand) -> [BufferIxWire; 4] {
    h.params[1] = (0, KEPT as i64);
    let rows = ROWS.len() as u64;
    [
        h.array(I32, &[rows]),
        h.array(I64, &[KEPT as u64]),
        h.array(I32, &[rows]),
        h.array(I32, &[rows]),
    ]
}

fn numbers() -> Vec<Vec<f64>> {
    vec![
        column(|r| r.0),
        PICKS.to_vec(),
        column(|r| r.1),
        column(|r| r.2),
    ]
}

/// The tokens alone.
fn tokens() -> Hand {
    let mut h = Hand::new(ROWS.len() as i64, 0);
    let [leaf, picks, has, src] = given(&mut h);
    let tok = h.array(I32, &[ROWS.len() as u64]);
    let args = [h.row(leaf, I32, 1), fed(&mut h, picks, has, src)];
    let made = h.node("coral/feed-word", &[VOCAB as u64], &args, 1);
    h.store(tok, I32, 1, made);
    h
}

#[test]
fn a_row_takes_the_hosts_token_or_the_last_pick_and_0_for_what_is_none() {
    let module = tokens().module().expect("a text");
    case("feed-word", &module, &numbers(), &[column(|r| r.3)], 0.0);
}

/// Numbers of the embedding's table, of which no row is zeros.
fn table(width: usize) -> Vec<f64> {
    (0..VOCAB * width).map(|i| i as f64 + 1.0).collect()
}

fn embedded(width: usize) -> Vec<f64> {
    let row = |r: &(f64, f64, f64, f64)| {
        let at = r.3 as usize * width;
        table(width)[at..at + width].to_vec()
    };
    ROWS.iter().flat_map(row).collect()
}

const CHIPS: usize = 8;

/// Arrays of so many picks, one on each chip in the chips' order. Only the first is the picks: a
/// port reads it, and an output says what is left there. The others are what a chip has in its
/// place.
fn on_each(h: &mut Hand, kept: usize) -> Vec<BufferIxWire> {
    let one = |chip| {
        let b = h.array(I64, &[kept as u64]);
        h.on_chip(b.0 as usize, chip);
        b
    };
    (0..CHIPS).map(one).collect()
}

/// The new picks go to the first of `last`; the launch writes the others too, and nothing says
/// what.
pub(super) fn leave(h: &mut Hand, last: &[BufferIxWire], chosen: OperandWire) {
    h.store(last[0], I64, 1, chosen);
    let own = h.event().writes.last().expect("the store").clone();
    for other in &last[1..] {
        let mut w = own.clone();
        w.cells[0].buffer = *other;
        w.write_units[0].buffer = *other;
        h.event().writes.push(w);
    }
}

/// An array for the embedded rows on each chip.
fn rows_out(h: &mut Hand, rows: usize, width: usize, row: &OperandWire) -> Vec<BufferIxWire> {
    let one = |chip| {
        let b = h.array(F32, &[rows as u64, width as u64]);
        h.on_chip(b.0 as usize, chip);
        h.store(b, F32, width as i64, row.clone());
        b
    };
    (0..CHIPS).map(one).collect()
}

/// What chip `c` has where chip 0 has the picks: other tokens, each one of the vocabulary.
fn wrong(c: usize, kept: usize) -> Vec<f64> {
    (0..kept).map(|i| ((3 * i + c) % VOCAB) as f64).collect()
}

/// Case `name` on eight chips, by the arrays that each has, in the order of the pointers.
fn on_eight(name: &str, module: &Module, given: &[OnChips], left: &[OnChips]) {
    write_case(name, module, given, left, 0.0);
}

/// The tokens of `rows` rows by the host's word or a pick of chip 0, embedded by `width` numbers.
fn fed_rows(h: &mut Hand, rows: usize, last: BufferIxWire, width: usize) -> OperandWire {
    let n = |x: usize| x as u64;
    // Beside the picks: the host's words before them, its two tables behind.
    let leaf = BufferIxWire(0);
    let (has, src) = (h.array(I32, &[n(rows)]), h.array(I32, &[n(rows)]));
    let words = h.array(Bf16, &[n(VOCAB), n(width)]);
    let args = [h.row(leaf, I32, 1), fed(h, last, has, src)];
    let token = h.node("coral/feed-word", &[n(VOCAB)], &args, 1);
    let of = h.shared(words, Bf16, 0, (VOCAB * width) as i64);
    let lookup = [1, n(VOCAB), n(width)];
    h.node("coral/lookup", &lookup, &[token, of], width as i64)
}

/// **The picks lie on chip 0 alone**, and the other seven have other tokens in that place: every
/// chip takes in chip 0's.
#[test]
fn every_chip_takes_in_the_picks_of_the_first() {
    const WIDTH: usize = 2;
    let rows = ROWS.len();
    let mut h = Hand::new(rows as i64, 0);
    h.params[1] = (0, KEPT as i64);
    h.array(I32, &[rows as u64]);
    let last = on_each(&mut h, KEPT);
    let row = fed_rows(&mut h, rows, last[0], WIDTH);
    rows_out(&mut h, rows, WIDTH, &row);
    let module = h.on(8).expect("one text");
    let [leaf, picks, has, src] = <[Vec<f64>; 4]>::try_from(numbers()).expect("four");
    let own = |c| {
        if c == 0 {
            picks.clone()
        } else {
            wrong(c, KEPT)
        }
    };
    let all = |x: Vec<f64>| vec![x; CHIPS];
    let given = [
        all(leaf),
        (0..CHIPS).map(own).collect(),
        all(has),
        all(src),
        all(table(WIDTH)),
    ];
    on_eight("feed-word-chip-0", &module, &given, &[all(embedded(WIDTH))]);
}

/// The tokens, by chip 0's picks, looked up on each chip in its own table of `entries` rows, kept
/// as the bits of bf16: node 0 is the tokens, node `1 + c` chip `c`'s lookup.
fn looked_up_on_each(entries: usize) -> (Hand, Vec<BufferIxWire>) {
    const WIDTH: usize = 2;
    let (mut h, rows) = (Hand::new(ROWS.len() as i64, 0), ROWS.len() as u64);
    h.params[1] = (0, KEPT as i64);
    let leaf = h.array(I32, &[rows]);
    let last = on_each(&mut h, KEPT);
    let (has, src) = (h.array(I32, &[rows]), h.array(I32, &[rows]));
    let args = [h.row(leaf, I32, 1), fed(&mut h, last[0], has, src)];
    let token = h.node("coral/feed-word", &[VOCAB as u64], &args, 1);
    let of = [entries as u64, WIDTH as u64];
    let tables: Vec<_> = (0..CHIPS).map(|c| bits_on(&mut h, &of, c)).collect();
    let to: Vec<_> = (0..CHIPS)
        .map(|c| bits_on(&mut h, &[rows, WIDTH as u64], c))
        .collect();
    for (table, to) in tables.into_iter().zip(to) {
        let table = h.shared(table, Bf16, 0, (entries * WIDTH) as i64);
        let words = [1, entries as u64, WIDTH as u64];
        let row = h.node(
            "coral/lookup",
            &words,
            &[token.clone(), table],
            WIDTH as i64,
        );
        h.store(to, Bf16, WIDTH as i64, row);
    }
    (h, last)
}

/// An array of the bits of bf16 on chip `chip`.
fn bits_on(h: &mut Hand, shape: &[u64], chip: usize) -> BufferIxWire {
    let b = h.array(U16, shape);
    h.on_chip(b.0 as usize, chip);
    b
}

/// **The check takes the tokens and what each chip looks up by them**: every chip has the token of
/// chip 0, and it names a row of a table that has one for each of the vocabulary.
#[test]
fn the_check_takes_the_tokens_and_the_lookups_of_every_chip() {
    let (h, _) = looked_up_on_each(VOCAB);
    assert_eq!(format!("{:?}", h.checked(&h, 8)), "[]");
}

/// A table that lacks the last token of the vocabulary; and the picks of another chip.
#[test]
fn the_check_refuses_a_table_too_short_and_another_chips_picks() {
    let (h, _) = looked_up_on_each(VOCAB - 1);
    let said = format!("{:?}", h.checked(&h, 8));
    let short = "row numbers that a node gives, and no note says which rows they name";
    for c in 1..=CHIPS {
        let wanted = format!("Node({c}, \"{short}");
        assert!(said.contains(&wanted), "{wanted}: {said}");
    }
    let (h, last) = looked_up_on_each(VOCAB);
    let mut asked = h.clone();
    asked.contract.inputs[1].view.cells[0].buffer = last[1];
    let said = format!("{:?}", h.checked(&asked, 8));
    assert!(
        said.contains("Node(0,") && !said.contains("Node(1,"),
        "{said}"
    );
}

/// **A step's ends in one program on eight chips**: the picks that it takes in from chip 0, the
/// embedding of each row, and its own picks, which come back in the same array: as many as the step
/// has rows, or the first of more, whose rest stays.
#[test]
fn a_step_leaves_its_picks_where_it_took_the_last_ones() {
    const WIDTH: usize = 4;
    let rows = KEPT;
    let n = |x: usize| x as u64;
    // The last time the launch asks every request for temperature 0: then nobody draws.
    for (kept, cold) in [(KEPT, false), (256, false), (256, true)] {
        let mut h = Hand::new(rows as i64, 0);
        h.params[1] = (0, KEPT as i64);
        h.array(I32, &[n(rows)]);
        let last = on_each(&mut h, kept);
        let row = fed_rows(&mut h, rows, last[0], WIDTH);
        let logits = h.array(Bf16, &[n(rows), n(VOCAB)]);
        let settings = h.array(U32, &[n(rows), 7]);
        let position = h.array(I64, &[n(rows)]);
        let args = [
            h.row(logits, Bf16, VOCAB as i64),
            h.row(settings, U32, 7),
            h.row(position, I64, 1),
        ];
        let chosen = h.node("coral/sample", &[n(VOCAB)], &args, 1);
        *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
        leave(&mut h, &last, chosen);
        rows_out(&mut h, rows, WIDTH, &row);
        if cold {
            h.event().int_pre.push(asked_of(settings, 0, 0));
        }
        let module = h.on(8).expect("a text");
        let text = String::from_utf8(module.text()).expect("a text");
        assert_eq!(text.contains("stablehlo.exponential"), !cold);
        // They go in for good and come back in their place, on each chip its own.
        for (c, b) in last.iter().enumerate() {
            let at = (module.takes.iter()).position(|t| u64::from(t.slot) == b.0);
            let at = at.expect("an argument");
            assert!(module.takes[at].donated, "chip {c}");
            let into = module.gives[c].into;
            assert_eq!(into, ProgramResultWire::InPlace(at as u32), "chip {c}");
        }

        // Row `r` picks token `r + 2` by the greedy setting, and row 4 has no finite logits.
        let mut scores = vec![0.0; rows * VOCAB];
        (0..rows).for_each(|r| scores[r * VOCAB + r + 2] = 3.0);
        scores[4 * VOCAB + 1] = f64::NAN;
        let next = |r| if r == 4 { -2.0 } else { r as f64 + 2.0 };
        let first = |all: &[f64]| all[..rows].to_vec();
        let [leaf, picks, has, src] = <[Vec<f64>; 4]>::try_from(numbers()).expect("four");
        let mut before = picks;
        before.extend((KEPT..kept).map(|i| 1000.0 + i as f64));
        let mut after: Vec<f64> = (0..rows).map(next).collect();
        after.extend(&before[KEPT..]);
        let all = |x: Vec<f64>| vec![x; CHIPS];
        let own = |c| {
            if c == 0 {
                before.clone()
            } else {
                wrong(c, kept)
            }
        };
        let given = [
            all(first(&leaf)),
            (0..CHIPS).map(own).collect(),
            all(first(&has)),
            all(first(&src)),
            all(table(WIDTH)),
            all(scores),
            all(vec![0.0; 7 * rows]),
            all(vec![3.0; rows]),
        ];
        // What the others are left with means nothing.
        let own = |c| {
            if c == 0 {
                after.clone()
            } else {
                vec![f64::NAN; kept]
            }
        };
        let left = [
            (0..CHIPS).map(own).collect(),
            all(embedded(WIDTH)[..rows * WIDTH].to_vec()),
        ];
        let name = format!("feed-word-ends-{kept}{}", if cold { "-greedy" } else { "" });
        on_eight(&name, &module, &given, &left);
        // The sampler's choice stays on its chip, and the one join is behind the tokens that come
        // in. The greedy choice is the first chip's on all, by a join of its own.
        let joins = |m: &Module| {
            let is = |s: &&crate::ir::Instruction| matches!(s.op, Operation::AllReduce { .. });
            m.steps.iter().filter(is).count()
        };
        assert_eq!(joins(&module), 1 + usize::from(cold));
    }
}

/// Picks on one chip are refused where another chip has nothing in their place, or two arrays; so
/// are picks on another chip than the first, and arrays there that the launch does not write.
#[test]
fn picks_on_chip_0_need_an_array_on_each_other() {
    let step = |change: &dyn Fn(&mut Hand, &[BufferIxWire])| {
        let rows = ROWS.len();
        let mut h = Hand::new(rows as i64, 0);
        h.params[1] = (0, KEPT as i64);
        h.array(I32, &[rows as u64]);
        let last = on_each(&mut h, KEPT);
        let row = fed_rows(&mut h, rows, last[0], 2);
        rows_out(&mut h, rows, 2, &row);
        change(&mut h, &last);
        match h.on(8) {
            Ok(_) => "",
            Err(
                EmitError::View { why, .. }
                | EmitError::Unit { why, .. }
                | EmitError::Shape { why, .. },
            ) => why,
            Err(other) => panic!("{other:?}"),
        }
    };
    assert_eq!(step(&|_, _| {}), "");
    let none = step(&|h, last| h.launch().args[last[3].0 as usize] = ArgWire::Null);
    assert!(none.contains("not one array for each other chip"), "{none}");
    let two = step(&|h, last| h.on_chip(last[3].0 as usize, 2));
    assert!(two.contains("a second array on one chip"), "{two}");
    let other = step(&|h, last| {
        h.on_chip(last[0].0 as usize, 1);
        h.on_chip(last[1].0 as usize, 0);
    });
    assert!(other.contains("not the first"), "{other}");
}

/// `tokens` with one thing changed is refused, for a reason with `why` in it.
fn refused(change: impl FnOnce(&mut Hand), why: &str) {
    let mut h = tokens();
    change(&mut h);
    match h.module() {
        Err(
            EmitError::View { why: w, .. }
            | EmitError::Unit { why: w, .. }
            | EmitError::Shape { why: w, .. },
        ) => assert!(w.contains(why), "{w}, not {why}"),
        other => panic!("{why}: {other:?}"),
    }
}

/// A plan may say of the pick's number too that it is below as many as the array has. The text is
/// the same. Any other number would leave some picks out, and is refused.
#[test]
fn a_pick_below_as_many_as_there_are_is_any_pick() {
    let below = |n: usize| {
        let mut h = tokens();
        let src = word(BufferIxWire(3), WordKindWire::I32, 0, &[(1, dim(0))]);
        let own = &mut h.contract.inputs[1].view.guards;
        own.push(sum(n as i64 - 1, &[], &[(-1, src)]));
        h.module()
    };
    let without = tokens().module().expect("a text").text();
    assert_eq!(below(KEPT).expect("a text").text(), without);
    for n in [KEPT - 1, KEPT + 1] {
        match below(n) {
            Err(EmitError::View { why, .. }) => {
                assert!(
                    why.contains("whose range the view does not say"),
                    "{n}: {why}"
                );
            }
            other => panic!("{n}: {other:?}"),
        }
    }
}

/// **The reader of index views takes a view of two conditions and no more, unless it is told which
/// two keep the number.** The port over the picks has a third one: who takes a pick. As before, it
/// is refused; by the places of the two it is read; by the place of the third in the stead of one
/// of them it is refused, since that one speaks of another word.
#[test]
fn a_view_with_a_third_condition_is_read_only_by_the_two_that_are_named() {
    let mut h = tokens();
    let items = h.contract.items.linear.clone();
    let view = &mut h.contract.inputs[1].view;
    assert_eq!(view.guards.len(), 3);
    let unsaid = "an index word whose range the view does not say";
    let named = |view: &_, by| picked_by(view, &items, AT_THE_FIRST_BYTE, Some(by));
    assert_eq!(picked_rows(view, &items, AT_THE_FIRST_BYTE), Err(unsaid));
    assert!(matches!(named(view, (1, 2)), Ok(Stands::Picked { .. })));
    for wrong in [(0, 2), (1, 0), (2, 1), (1, 3)] {
        assert_eq!(named(view, wrong), Err(unsaid), "{wrong:?}");
    }
    view.guards.remove(0);
    let two = picked_rows(view, &items, AT_THE_FIRST_BYTE);
    assert!(matches!(two, Ok(Stands::Picked { .. })));
}

#[test]
fn a_port_over_other_picks_is_refused() {
    let port = |h: &mut Hand| h.contract.inputs[1].clone();
    refused(
        |h| drop(h.contract.inputs[1].view.guards.remove(0)),
        "does not say which items read it",
    );
    refused(
        |h| drop(h.contract.inputs[1].view.guards.pop()),
        "whose range the view does not say",
    );
    refused(
        |h| h.contract.inputs[1].members.words[0].0 = 2,
        "not one word of each item",
    );
    refused(
        |h| h.contract.inputs[1].members = plain(2, &[]),
        "more than one member",
    );
    // More picks than the array has.
    refused(
        |h| h.params[1] = (0, KEPT as i64 + 1),
        "a row that the array has not",
    );
    refused(|h| h.ops[0].attributes[0] = 0, "no vocabulary");
    // The host's words behind the last pick, and something else that reads the picks.
    refused(
        |h| h.contract.body[0].args.reverse(),
        "not the host's or the last step's pick",
    );
    refused(
        |h| {
            let own = port(h);
            h.contract.inputs[0] = own;
            h.contract.outputs[0].source = OperandWire::Input(0);
        },
        "something other than their operator reads",
    );
    refused(
        |h| h.contract.inputs[1].view.bounds[0] = linear(3, &[]),
        "another number of items",
    );
}

/// **What the other chips have in the place of the picks reaches no result**, asked of the module
/// itself. Planted, each in the operations that the text is written from: the choice for chip 1,
/// the choice the other way round, none at all, a second result that takes the argument as it is,
/// each chip's own token in the place of the sum over the chips, and the choice without that sum.
#[test]
fn a_text_that_takes_another_chips_array_is_refused() {
    let rows = ROWS.len();
    let mut h = Hand::new(rows as i64, 0);
    h.params[1] = (0, KEPT as i64);
    h.array(I32, &[rows as u64]);
    let last = on_each(&mut h, KEPT);
    let row = fed_rows(&mut h, rows, last[0], 2);
    rows_out(&mut h, rows, 2, &row);
    let module = h.on(8).expect("a text");
    let slots = [last[0].0 as u32];
    let asked = |change: &dyn Fn(&mut Module, usize)| {
        let mut m = module.clone();
        // The choice in front of the sum over the chips.
        let sum = m
            .steps
            .iter()
            .position(|s| matches!(s.op, Operation::AllReduce { .. }));
        let given = m.steps[sum.expect("the join")].operands[0].0 as usize;
        let at = given - m.inputs.len();
        assert!(
            m.steps[at].op == Operation::Select,
            "each step here gives one value"
        );
        change(&mut m, at);
        picks_are_chip_0s(&m, &slots)
    };
    let maker = |m: &Module, v: Val| v.0 as usize - m.inputs.len();
    assert_eq!(asked(&|_, _| {}), Ok(()));
    let chip_1 = asked(&|m, at| {
        let compared = maker(m, m.steps[at].operands[0]);
        let zero = maker(m, m.steps[compared].operands[1]);
        assert_eq!(m.steps[zero].op, Operation::Constant(Number::Int(0)));
        m.steps[zero].op = Operation::Constant(Number::Int(1));
    });
    let turned = asked(&|m, at| m.steps[at].operands.swap(1, 2));
    let no_choice = asked(&|m, at| m.steps[at].operands[2] = m.steps[at].operands[1]);
    let second = asked(&|m, _| {
        let input = m.takes.iter().position(|t| t.slot == slots[0]);
        m.outputs[0] = Val(input.expect("the picks") as u32);
    });
    // Every use of the sum over the chips goes on with `by`, a value before it.
    let instead = |m: &mut Module, by: Val| {
        let sum = m
            .steps
            .iter()
            .position(|s| matches!(s.op, Operation::AllReduce { .. }));
        let sum = Val((m.inputs.len() + sum.expect("the join")) as u32);
        let uses = m.steps.iter_mut().flat_map(|s| &mut s.operands);
        uses.filter(|v| **v == sum).for_each(|v| *v = by);
    };
    // Each chip's own token, by the array that it has; and the choice without the sum: the token on
    // chip 0, and 0 on every other.
    let its_own = asked(&|m, at| {
        let token = m.steps[at].operands[1];
        instead(m, token);
    });
    let no_sum = asked(&|m, at| {
        let choice = Val((m.inputs.len() + at) as u32);
        instead(m, choice);
    });
    let why = no_sum.expect_err("no sum");
    assert!(
        why.contains("without the sum that gives it to all"),
        "{why}"
    );
    for (name, said) in [
        ("each chip's own token instead of the sum", its_own),
        ("the choice for chip 1", chip_1),
        ("the choice the other way round", turned),
        ("no choice", no_choice),
        ("a second result", second),
    ] {
        let why = said.expect_err(name);
        assert!(
            why.contains("in the place of chip 0's picks"),
            "{name}: {why}"
        );
    }
    assert!(picks_are_chip_0s(&module, &[99]).is_err());
}

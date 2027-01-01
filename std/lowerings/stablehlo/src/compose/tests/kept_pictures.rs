//! The first operator of a step with a picture, by the contract `embeds_auxiliary` of the kernels'
//! contract parts: a word behind the vocabulary stands for a row of the one picture that is kept.
//! With any other number of kept pictures the unit is refused by name, since the words that the
//! program is given are then not the ones that the operator reads.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand, LIVE};
use super::{bf16_bits, case, numbers, row};
use crate::ir::Element::{self, Bf16, I32, U16};
use crate::why::EmitError;
use coral_plan_schema::data::{AssertWire, WordKindWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;

const VOCAB: usize = 10;
const WIDTH: usize = 2;
/// How many rows a picture has.
const PLACES: usize = 3;
/// Two tokens, a picture's rows with a token between them, and the last token.
const WORDS: [usize; 6] = [3, 10, 11, 0, 12, 9];
/// The numbers that the program is not given: its tables lie in this buffer, one behind the other.
const HOST: BufferIxWire = BufferIxWire(100);

/// Row `t`'s word of a table of the host: the graph's words, whether the row is a picture's, and
/// which kept picture it is of.
fn told(table: i64) -> WordWire {
    let rows = WORDS.len() as i64;
    word(HOST, WordKindWire::I32, table * rows, &[(1, dim(0))])
}

/// A step where `kept` pictures are kept, whose numbers lie in an array of these elements and this
/// shape.
fn step(kept: i64, element: Element, shape: &[u64]) -> Hand {
    let rows = WORDS.len() as u64;
    let (vocab, width, places) = (VOCAB as i64, WIDTH as i64, PLACES as i64);
    let mut h = Hand::new(rows as i64, 0);
    let at = h.array(I32, &[rows]);
    let table = h.array(Bf16, &[VOCAB as u64, WIDTH as u64]);
    let pictures = h.array(element, shape);
    let out = h.array(Bf16, &[rows, WIDTH as u64]);
    let (own, has, unit) = (told(0), told(1), told(2));
    let given = word(at, WordKindWire::I32, 0, &[(1, dim(0))]);
    // `at[t]` is the row's word where it is a token, and else counts on through all kept pictures.
    let is_token = sum(0, &[], &[(-1, has.clone())]);
    let is_row = sum(-1, &[], &[(1, has.clone())]);
    for sign in [1, -1] {
        let same = [(sign, given.clone()), (-sign, own.clone())];
        let behind = [&same[..], &[(-sign * places, unit.clone())]].concat();
        for (guard, words) in [(&is_token, &same[..]), (&is_row, &behind[..])] {
            let fact = AssertWire::AllHold {
                rank: 1,
                bounds: vec![linear(0, &[(1, LIVE)])],
                guards: vec![guard.clone()],
                conclusion: sum(0, &[], words),
            };
            h.event().int_pre.push(fact);
        }
    }
    let word_of = h.row(HOST, I32, 1);
    let words = h.shared(table, Bf16, 0, vocab * width);
    let items = h.contract.items.linear.clone();
    let all = places * width;
    let mut view = Hand::rows_view(pictures, Bf16, items, (all, 0, all));
    view.cells[0].offset = sum(0, &[(2, dim(2))], &[(2 * all, unit.clone())]);
    view.guards = vec![
        is_row,
        sum(0, &[], &[(1, unit.clone())]),
        sum(kept - 1, &[], &[(-1, unit)]),
    ];
    let picture = h.port(view);
    let port = h.contract.inputs.last_mut().expect("the port");
    port.members = sum(0, &[], &[(1, has)]);
    let of = [VOCAB as u64, WIDTH as u64, 3, 2, PLACES as u64, 0];
    let args = [word_of, words, picture];
    let made = h.node("coral/lookup-or-auxiliary", &of, &args, width);
    h.store(out, Bf16, width, made);
    h
}

#[test]
fn a_word_behind_the_vocabulary_is_a_row_of_the_one_kept_picture() {
    let module = step(1, U16, &[1, (PLACES * WIDTH) as u64]).module();
    let module = module.expect("a text");
    let table = numbers(VOCAB * WIDTH, 1);
    let picture = numbers(PLACES * WIDTH, 2);
    let wanted = WORDS.iter().flat_map(|w| match w.checked_sub(VOCAB) {
        Some(k) => row(&picture, WIDTH, k).to_vec(),
        None => row(&table, WIDTH, *w).iter().map(|x| 1.5 * x).collect(),
    });
    let wanted = vec![wanted.collect()];
    let given = WORDS.iter().map(|w| *w as f64).collect();
    let given = [given, table.clone(), bf16_bits(&picture)];
    case("kept-picture", &module, &given, &wanted, 0.0);
}

/// **Two kept pictures are refused by name**, however their numbers lie, and so is a part of one.
#[test]
fn a_step_that_keeps_another_number_of_pictures_than_one_is_refused() {
    let one = (PLACES * WIDTH) as u64;
    let refused = [
        (2, U16, vec![2, one]),
        (2, U16, vec![2 * one]),
        (3, U16, vec![3, one]),
        (1, U16, vec![1, one - WIDTH as u64]),
        // One picture as numbers that a chip may change where it only keeps them.
        (1, Bf16, vec![1, one]),
    ];
    for (kept, element, shape) in refused {
        let said = step(kept, element, &shape).module();
        let Err(EmitError::View { unit, buffer, why }) = said else {
            panic!("{kept} kept in {shape:?}: {said:?}");
        };
        assert_eq!((unit, buffer), (0, 2), "{kept} kept in {shape:?}");
        assert!(why.contains("kept pictures that are not one"), "{why}");
    }
}

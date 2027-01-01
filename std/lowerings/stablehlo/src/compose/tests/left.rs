//! The facts that a launch leaves about the integers that it makes: those that the text keeps, and
//! each refusal of another by its reason, with the operator and the fact in it.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE};
use crate::ir::Element::{Bf16, I32, I64, U32};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use WordKindWire as Word;

const ROWS: i64 = 3;
const VOCAB: i64 = 5;
const EXPERTS: i64 = 6;
const TAKEN: i64 = 2;

/// `own + factor * x[i] >= 0` for the first `n` numbers of a table.
fn each(table: BufferIxWire, kind: Word, n: i64, own: i64, factor: i64) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(n, &[])],
        guards: vec![],
        conclusion: sum(own, &[], &[(factor, word(table, kind, 0, &[(1, dim(0))]))]),
    }
}

/// `apart * t + x[wide * t + c]` is another number for each of `rows` rows and `taken` places.
fn apart(table: BufferIxWire, rows: i64, taken: i64, wide: i64, apart: i64) -> AssertWire {
    let own = word(table, Word::I32, 0, &[(wide, dim(0)), (1, dim(1))]);
    AssertWire::Distinct {
        rank: 2,
        bounds: vec![linear(rows, &[]), linear(taken, &[])],
        guards: vec![],
        value: sum(0, &[(apart, dim(0))], &[(1, own)]),
    }
}

/// A token for each row, and its table.
fn token() -> (Hand, BufferIxWire) {
    let mut h = Hand::new(ROWS, 0);
    let (rows, vocab) = (ROWS as u64, VOCAB as u64);
    let logits = h.array(Bf16, &[rows, vocab]);
    let settings = h.array(U32, &[rows, 7]);
    let position = h.array(I64, &[rows]);
    let table = h.array(I64, &[rows]);
    let args = [
        h.row(logits, Bf16, VOCAB),
        h.row(settings, U32, 7),
        h.row(position, I64, 1),
    ];
    let made = h.node("coral/sample", &[vocab], &args, 1);
    h.kinds[0] = OpKindWire::Discrete;
    h.store(table, I64, 1, made);
    (h, table)
}

/// The experts of each row, and their table.
fn choice() -> (Hand, BufferIxWire) {
    let mut h = Hand::new(ROWS, 0);
    let (rows, experts, taken) = (ROWS as u64, EXPERTS as u64, TAKEN as u64);
    let logits = h.array(Bf16, &[rows, experts]);
    let table = h.array(I32, &[rows, taken]);
    let args = [h.row(logits, Bf16, EXPERTS)];
    let words = [experts, taken, 0, 1, 1];
    let made = h.node("coral/expert-choice", &words, &args, TAKEN);
    h.kinds[0] = OpKindWire::Discrete;
    h.store(table, I32, TAKEN, made);
    (h, table)
}

/// `h` with the fact `f` left.
fn leaving(h: &Hand, f: AssertWire) -> Hand {
    let mut h = h.clone();
    h.event().int_post.push(f);
    h
}

#[test]
fn what_the_operators_always_give_is_kept() {
    let (h, t) = token();
    let own = |n, own, factor| leaving(&h, each(t, Word::I64, n, own, factor));
    // Both ends as the entries say them, fewer rows, and a wider range.
    for h in [
        own(ROWS, 2, 1),
        own(ROWS, VOCAB - 1, -1),
        own(1, 2, 1),
        own(ROWS, 3, 1),
        own(ROWS, VOCAB, -1),
    ] {
        assert_eq!(h.module().err(), None);
    }
    // Of the live rows alone.
    let mut live = each(t, Word::I64, ROWS, 2, 1);
    if let AssertWire::AllHold { bounds, .. } = &mut live {
        bounds[0] = linear(0, &[(1, LIVE)]);
    }
    assert_eq!(leaving(&h, live).module().err(), None);
    let (h, t) = choice();
    let all = ROWS * TAKEN;
    for f in [
        each(t, Word::I32, all, 0, 1),
        each(t, Word::I32, all, EXPERTS - 1, -1),
        apart(t, ROWS, TAKEN, TAKEN, EXPERTS),
        apart(t, ROWS, 1, TAKEN, EXPERTS + 1),
    ] {
        assert_eq!(leaving(&h, f).module().err(), None);
    }
}

/// The fact `f` left by `h` is refused for a reason with `why` in it, and the refusal names the
/// operator `of` and the fact.
fn refused(h: &Hand, f: AssertWire, of: &str, why: &str) {
    assert_eq!(h.module().err(), None, "without the fact it has a text");
    match leaving(h, f).module() {
        Err(EmitError::Fact {
            of: o,
            fact,
            why: w,
            ..
        }) => {
            assert!(w.contains(why), "{w}, not {why}");
            assert!(o.starts_with(of) && fact.contains("x["), "{o}: {fact}");
        }
        other => panic!("{why}: {other:?}"),
    }
}

#[test]
fn a_fact_that_the_operator_does_not_promise_is_refused() {
    let (h, t) = token();
    let of = "coral/sample [5]";
    let own = |n, own, factor| each(t, Word::I64, n, own, factor);
    // From -1 on, though a row that is not finite gives -2.
    refused(&h, own(ROWS, 1, 1), of, "outside of the range");
    // Below the vocabulary's last token.
    refused(&h, own(ROWS, VOCAB - 2, -1), of, "outside of the range");
    refused(&h, own(ROWS + 1, 2, 1), of, "more rows");
    refused(&h, own(ROWS, 2, 2), of, "a multiple");
    refused(&h, each(t, Word::U64, ROWS, 2, 1), of, "another type");
    let mut twice = apart(t, ROWS, 1, 1, VOCAB);
    if let AssertWire::Distinct { value, .. } = &mut twice {
        value.words[0].1.kind = Word::I64;
    }
    refused(&h, twice, of, "one number twice");
    let mut of_items = own(ROWS, 2, 1);
    if let AssertWire::AllHold { bounds, .. } = &mut of_items {
        bounds[0] = linear(0, &[(1, VarWire::ItemMod(4))]);
    }
    refused(&h, of_items, of, "at most");
    // As many as are live, of which a step may have one more than the program has rows.
    let mut live = own(ROWS, 2, 1);
    if let AssertWire::AllHold { bounds, .. } = &mut live {
        bounds[0] = linear(1, &[(1, LIVE)]);
    }
    refused(&h, live, of, "more rows");
    let mut some = own(ROWS, 2, 1);
    if let AssertWire::AllHold { guards, .. } = &mut some {
        guards.push(plain(1, &[(-1, dim(0))]));
    }
    refused(&h, some, of, "a condition");

    let (h, t) = choice();
    let of = "coral/expert-choice [6, 2, 0, 1, 1]";
    let all = ROWS * TAKEN;
    let own = |n, own, factor| each(t, Word::I32, n, own, factor);
    refused(&h, own(all, -1, 1), of, "outside of the range");
    refused(&h, own(all, EXPERTS - 2, -1), of, "outside of the range");
    refused(&h, own(all + 1, 0, 1), of, "more rows");
    // Places of two rows taken for one row's, rows that lie too near, and a row too many.
    let row = "not those of a row";
    refused(&h, apart(t, 2, 3, TAKEN, EXPERTS), of, row);
    refused(&h, apart(t, 2, TAKEN, 1, EXPERTS), of, row);
    let near = apart(t, ROWS, TAKEN, TAKEN, EXPERTS - 1);
    refused(&h, near, of, "two rows apart");
    let more = apart(t, ROWS + 1, TAKEN, TAKEN, EXPERTS);
    refused(&h, more, of, "more rows");
}

/// A longer array keeps the rest of its numbers, of which the operator says nothing: a fact may
/// speak of the new ones alone.
#[test]
fn of_a_longer_table_only_the_new_rows_are_promised() {
    let (mut h, t) = token();
    h.arrays.arrays[t.0 as usize].array.shape = vec![ROWS as u64 + 4];
    let own = |n| each(t, Word::I64, n, 2, 1);
    assert_eq!(leaving(&h, own(ROWS)).module().err(), None);
    refused(&h, own(ROWS + 1), "coral/sample [5]", "more rows");
}

/// Integers of an operator that promises nothing, though a table of them has a text.
#[test]
fn a_fact_about_another_operators_integers_is_refused() {
    let mut h = Hand::new(ROWS, 0);
    let rows = ROWS as u64;
    let (given, made) = (h.array(I32, &[rows, 4]), h.array(I32, &[rows, 2]));
    let own = h.row(given, I32, 4);
    let part = h.node("coral/slice", &[1, 4, 0, 2], &[own], 2);
    h.store(made, I32, 2, part);
    let f = each(made, Word::I32, 2 * ROWS, 0, 1);
    refused(&h, f, "coral/slice", "promises nothing");
}

/// What the launch does not write stays as it was: such a fact holds afterwards if the launch asks
/// for the very same.
#[test]
fn a_fact_about_another_table_has_to_be_asked_for() {
    let (mut h, _) = token();
    let settings = BufferIxWire(1);
    let f = each(settings, Word::U32, ROWS, 7, 1);
    match leaving(&h, f.clone()).module() {
        Err(EmitError::Unit { why, .. }) => assert!(why.contains("without that it asks"), "{why}"),
        other => panic!("{other:?}"),
    }
    h.event().int_pre.push(f.clone());
    assert_eq!(leaving(&h, f).module().err(), None);
}

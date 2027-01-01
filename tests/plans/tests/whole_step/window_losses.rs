//! **What a wrong result takes with it, with and without a window**: how many later tokens of the
//! request rest on a value that is called lost. The core calls every value of a row lost that one
//! call computed (`unit_taint`), and a token is out of the claim if anything that it was computed
//! from is lost, by the edges of the graph (`clean`), which know the window.
//!
//! Inside a call a loss goes from value to value by the members that an operand has
//! (`body_out_at`), so by the window too. But a number that is none makes each row that reads it
//! store none either: such a row is lost itself, whole.
//!
//! In plain numbers, no proof: a layer computes a row's key and value from the layer before, and
//! its result from the keys and values of the rows that it sees.
use std::ops::Range;

/// How many tokens behind the first of the rows `lost` are out of the claim, of `len` in all.
/// `sees`: how many rows each layer sees, its own among them; `None`: all. `from`: the first layer
/// whose key and value of the lost rows are lost, one behind the last if only their results are.
fn out(len: usize, lost: Range<usize>, sees: &[Option<usize>], from: usize) -> usize {
    // Whether the result of the layer before is out, a row each.
    let mut before = vec![false; len];
    for (l, sees) in sees.iter().enumerate() {
        let mut kept = before.clone();
        kept[lost.clone()].iter_mut().for_each(|x| *x |= l >= from);
        let (mut last, mut now) = (None, vec![]);
        for (x, bad) in kept.iter().enumerate() {
            last = if *bad { Some(x) } else { last };
            let near = |y: usize| sees.is_none_or(|w| x - y < w);
            now.push(before[x] || last.is_some_and(near));
        }
        before = now;
    }
    before.iter().skip(lost.start + 1).filter(|x| **x).count()
}

/// The layers of Gemma 3 27B: every sixth sees the whole text.
fn gemma() -> Vec<Option<usize>> {
    (1..=62).map(|l| (l % 6 != 0).then_some(1024)).collect()
}

/// A wrong result behind the store of layer `behind` (from 1), with a unit an operator and as one
/// call.
fn told(name: &str, sees: &[Option<usize>], behind: usize) -> (usize, usize) {
    let (len, lost) = (8192, 100);
    let both = (
        out(len, lost..lost + 1, sees, behind),
        out(len, lost..lost + 1, sees, 0),
    );
    println!(
        "LOSS {name}, behind the store of layer {behind} of {}: of {} later tokens {} with a unit an operator, {} as one call",
        sees.len(),
        len - lost - 1,
        both.0,
        both.1
    );
    assert!(both.0 <= both.1, "the call says less than the unit");
    both
}

#[test]
fn a_lost_row_and_the_tokens_behind_it() {
    let later = 8192 - 101;
    // Before the last layer that sees the whole text the two forms lose the same.
    for behind in [1, 30, 59] {
        assert_eq!(told("Gemma", &gemma(), behind), (later, later));
    }
    // Behind it the call loses more: a unit loses two windows, then one, then nothing.
    assert_eq!(told("Gemma", &gemma(), 60), (2 * 1023, later));
    assert_eq!(told("Gemma", &gemma(), 61), (1023, later));
    assert_eq!(told("Gemma", &gemma(), 62), (0, later));
    // The whole text, as Llama has it: the same but in the last layer.
    assert_eq!(told("whole text", &[None; 32], 31), (later, later));
    assert_eq!(told("whole text", &[None; 32], 32), (0, later));
    // One layer with a window and no other: the loss ends with the window, in the call too.
    assert_eq!(told("one layer", &[Some(1024)], 1), (0, 1023));
    assert_eq!(told("three layers", &[Some(1024); 3], 3), (0, 3 * 1023));
}

/// **A key that is no number, in one layer that sees four rows**: row 5 of a step of the rows 5 to
/// 7. With a unit an operator the rows 6 to 8 read it. As one call the rows 6 and 7 are lost with
/// their own keys too, which are good numbers, and so are the rows 9 and 10, which read these
/// alone. A call says less of them, and nothing wrong. With a layer that sees all behind it, no row
/// more.
#[test]
fn a_number_that_is_none_loses_the_rows_of_its_step() {
    let near = [Some(4)];
    let both = |sees: &[Option<usize>]| (out(16, 5..6, sees, 0), out(16, 5..8, sees, 0));
    println!("LOSS no number, one layer of 4: {:?}", both(&near));
    assert_eq!(both(&near), (3, 5));
    assert_eq!(both(&[Some(4), None]), (10, 10));
    // Gemma, a step of 512 rows.
    let gemma = gemma();
    let its = |rows: usize| out(8192, 100..100 + rows, &gemma, 0);
    assert_eq!((its(1), its(512)), (8091, 8091));
}

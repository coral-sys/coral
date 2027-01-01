//! Checks of the positions that the session tells for a record's batch tokens against the batch's
//! own (`token_aux_inputs_match_batch_x`). Honest records are accepted, also those that begin after
//! a kept prefix or an image, and each planted fault is refused.
use super::super::record_aux_inputs::{token_aux_inputs_supported, GroupTables, TokenAuxiliaryInput};
use super::lows::token_aux_inputs_match_batch_x;
use crate::batch::{Batch, BatchEntry, OutputSteps};
use coral_plan_units::paged_read::TableAt;
use vstd::prelude::Ghost;

const T: TableAt = TableAt { buf: 0, at: 0 };
/// A window of 8 positions, and texts of at most 100.
const G: GroupTables = GroupTables {
    high: T,
    req: T,
    pos: T,
    near: Some((T, 8)),
    whole: Some((T, 100)),
};

/// A batch of the batched requests `(old, count)`.
fn batch(entries: &[(usize, usize)]) -> Batch {
    let mut first = 0;
    let entry = |&(old, count): &(usize, usize)| {
        let e = BatchEntry {
            first,
            count,
            old,
            gives: OutputSteps::none(),
            way: None,
            chain: Ghost::assume_new(),
        };
        first += count;
        e
    };
    Batch {
        requests: entries.iter().map(entry).collect(),
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    }
}

/// A batch token of batched request `req` at position `pos`, in the group `first` to `last`.
fn aux_input(req: u32, pos: u32, first: u32, last: u32) -> TokenAuxiliaryInput {
    TokenAuxiliaryInput {
        unit: None,
        at: 0,
        first,
        last,
        req,
        pos,
    }
}

/// `n` text tokens from position `from` on.
fn text(req: u32, from: u32, n: u32) -> Vec<TokenAuxiliaryInput> {
    (from..from + n).map(|p| aux_input(req, p, p, p)).collect()
}

/// **A plan without the tables of groups takes only rows that are each alone in their group**: two
/// rows of one group, a picture's place without the others, and rows that are alone.
#[test]
fn rows_of_one_group_are_refused_by_a_plan_for_rows_alone() {
    let alone = text(0, 5, 4);
    let pair = [
        vec![aux_input(0, 9, 9, 10), aux_input(0, 10, 9, 10)],
        alone.clone(),
    ]
    .concat();
    let one_place = [alone.clone(), vec![aux_input(1, 3, 0, 3)]].concat();
    let taken =
        |rows: &[TokenAuxiliaryInput], groups| token_aux_inputs_supported(rows, None, groups);
    assert!(taken(&alone, false));
    assert!(!taken(&pair, false) && !taken(&one_place, false));
    // With the tables a plan is told of the groups, and takes them.
    assert!(taken(&pair, true) && taken(&one_place, true));
}

#[test]
fn a_request_after_a_kept_prefix_and_a_text_after_an_earlier_image_are_accepted() {
    // Batched request 0 goes on after a kept prefix of 48 tokens; batched request 1 runs no step;
    // batched request 2 runs one token after an image that an earlier piece computed.
    let token_aux_inputs = [text(0, 48, 3), text(2, 20, 1)].concat();
    assert!(token_aux_inputs_match_batch_x(
        &batch(&[(48, 3), (0, 0), (20, 1)]),
        &token_aux_inputs,
        &G
    ));
    // An image of three tokens after such a prefix, with a text token before it and one after.
    let picture = (49..52).map(|p| aux_input(0, p, 49, 51));
    let token_aux_inputs: Vec<_> = text(0, 48, 1)
        .into_iter()
        .chain(picture)
        .chain(text(0, 52, 1))
        .collect();
    assert!(token_aux_inputs_match_batch_x(
        &batch(&[(48, 5)]),
        &token_aux_inputs,
        &G
    ));
}

#[test]
fn an_aux_row_at_a_wrong_position_is_refused() {
    let at = |token_aux_inputs: &[TokenAuxiliaryInput], entries: &[(usize, usize)]| {
        token_aux_inputs_match_batch_x(&batch(entries), token_aux_inputs, &G)
    };
    let honest = text(0, 48, 3);
    assert!(at(&honest, &[(48, 3)]));
    // One position too far, two batch tokens exchanged, one too few and one too many.
    let mut other = honest.clone();
    other[1].pos += 1;
    assert!(!at(&other, &[(48, 3)]));
    let mut other = honest.clone();
    other.swap(0, 2);
    assert!(!at(&other, &[(48, 3)]));
    assert!(!at(&honest[..2], &[(48, 3)]) && !at(&honest, &[(48, 2)]));
}

#[test]
fn a_group_wider_than_the_window_and_a_text_past_the_longest_are_refused() {
    // Eight positions fit the window of 8, nine do not: the window of the ninth begins after the
    // first.
    let group = |n: u32| {
        (0..n)
            .map(|p| aux_input(0, p, 0, n - 1))
            .collect::<Vec<_>>()
    };
    assert!(token_aux_inputs_match_batch_x(
        &batch(&[(0, 8)]),
        &group(8),
        &G
    ));
    assert!(!token_aux_inputs_match_batch_x(
        &batch(&[(0, 9)]),
        &group(9),
        &G
    ));
    assert!(token_aux_inputs_match_batch_x(
        &batch(&[(99, 1)]),
        &text(0, 99, 1),
        &G
    ));
    assert!(!token_aux_inputs_match_batch_x(
        &batch(&[(100, 1)]),
        &text(0, 100, 1),
        &G
    ));
}

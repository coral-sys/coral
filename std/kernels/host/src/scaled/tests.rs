//! A part of codes and scales, cut on the host, reads as the numbers that it is a part of: by
//! columns, by lines, and of two matrices behind each other. The scales of the block before do not,
//! and a run that is no whole blocks is refused.
use coral_collections::pieces::BytePieces;
use super::{scales_of, ScaleBlocks};
use crate::slice::{slice_into, HostSlice, SliceRun};

/// Two matrices of 4 lines of 12 numbers, one behind the other, with a scale for each 2 lines and 3
/// numbers of a line.
const BLOCKS: ScaleBlocks = ScaleBlocks {
    line: 12,
    down: 2,
    along: 3,
};

/// The codes, each another number, and the scales, each another number of two bytes.
fn weight() -> (Vec<u8>, Vec<u8>) {
    (
        (0..96).collect(),
        (0..16u16).flat_map(|n| (n * 100).to_le_bytes()).collect(),
    )
}

/// Of `rows` rows of `columns` numbers the run `first .. first + count` of each.
fn cut(rows: usize, columns: usize, first: usize, count: usize) -> HostSlice {
    HostSlice {
        rows,
        columns,
        runs: vec![SliceRun {
            section: columns,
            first,
            count,
        }],
        width: 1,
    }
}

/// Each number of matrices with lines of `line` numbers: its code and its scale.
fn numbers(codes: &[u8], scales: &[u8], line: usize) -> Vec<(u8, u16)> {
    let scale = |e: usize| {
        let at = 2 * (e / line / BLOCKS.down * (line / BLOCKS.along) + e % line / BLOCKS.along);
        u16::from_le_bytes([scales[at], scales[at + 1]])
    };
    codes
        .iter()
        .enumerate()
        .map(|(e, code)| (*code, scale(e)))
        .collect()
}

/// The numbers of the part `s`, whose lines have `line` numbers.
fn part(s: &HostSlice, line: usize) -> Vec<(u8, u16)> {
    let (codes, scales) = weight();
    let t = scales_of(s, &BLOCKS, 2).expect("the run is whole blocks");
    let (mut own, mut theirs) = (vec![], vec![]);
    slice_into(&BytePieces::one(&codes), s, &mut own).expect("the codes are cut");
    slice_into(&BytePieces::one(&scales), &t, &mut theirs).expect("the scales are cut");
    numbers(&own, &theirs, line)
}

/// Columns 3 to 9 of every line of both matrices, and the second two lines of each.
#[test]
fn a_part_reads_as_the_whole_does() {
    let (codes, scales) = weight();
    let whole = numbers(&codes, &scales, 12);
    let of = |keep: &dyn Fn(usize) -> bool| {
        (0..96)
            .filter(|e| keep(*e))
            .map(|e| whole[e])
            .collect::<Vec<_>>()
    };
    assert_eq!(
        part(&cut(8, 12, 3, 6), 6),
        of(&|e| (3..9).contains(&(e % 12)))
    );
    assert_eq!(part(&cut(2, 48, 24, 24), 12), of(&|e| e % 48 >= 24));
    // The first matrix alone, and all of it.
    assert_eq!(part(&cut(1, 96, 0, 48), 12), whole[..48]);
    assert_eq!(part(&cut(1, 96, 0, 96), 12), whole);
}

/// Two GPUs' columns take different scales: the first GPU's are not the second's.
#[test]
fn the_scales_of_another_part_differ() {
    assert_ne!(part(&cut(8, 12, 6, 6), 6), part(&cut(8, 12, 0, 6), 6));
    let t = scales_of(&cut(8, 12, 6, 6), &BLOCKS, 2).expect("the run is whole blocks");
    assert_eq!(
        (t.rows, t.columns, t.runs[0].first, t.runs[0].count, t.width),
        (4, 4, 2, 2, 2)
    );
}

/// A run that begins or ends inside a block, of a line or of lines; a line of no whole blocks; a
/// run past its row.
#[test]
fn a_part_of_a_block_is_refused() {
    for s in [
        cut(8, 12, 1, 6),
        cut(8, 12, 3, 4),
        cut(2, 48, 12, 24),
        cut(2, 48, 24, 12),
        cut(7, 12, 0, 6),
        cut(8, 12, 9, 6),
    ] {
        assert!(
            scales_of(&s, &BLOCKS, 2).is_none(),
            "{} rows of {}",
            s.rows,
            s.columns
        );
    }
    for b in [
        ScaleBlocks { along: 5, ..BLOCKS },
        ScaleBlocks { down: 0, ..BLOCKS },
        ScaleBlocks { line: 0, ..BLOCKS },
    ] {
        assert!(scales_of(&cut(8, 12, 0, 6), &b, 2).is_none());
    }
}

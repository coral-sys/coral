//! The functions that write an operator's whole result from its whole input: the result is that of
//! the selected matrices laid out one by one, and of no others.
use super::{card_scales_in_place, tiles_in_place};
use crate::humming::tiled_bytes::{codes_into, scales_into};
use coral_collections::parts::PartRunner;
use coral_collections::pieces::{ends_of, BytePieces};

/// Runs one part after another, but reports eight threads, so the work is cut into parts for eight.
struct CutForEight;

impl PartRunner for CutForEight {
    fn threads() -> u64 {
        8
    }
}

/// Bytes whose pattern does not repeat with the period of a tile, a row or a matrix.
fn bytes(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 37 + i / 251 * 11) as u8).collect()
}

/// Matrices 1 and 2 of four, compared with each laid out alone and the results concatenated.
#[test]
fn a_part_is_its_own_matrices() {
    let src = bytes(4 * 64 * 128 / 2);
    let mut got = vec![9; 2 * 64 * 128 / 2];
    assert_eq!(
        tiles_in_place::<CutForEight>(&BytePieces::one(&src), 64, 128, 1, 2, &mut got),
        Some(())
    );
    let mut want = vec![];
    for one in src.chunks(64 * 128 / 2).skip(1).take(2) {
        let mut laid = vec![];
        codes_into(one, 64, 128, 1, &mut laid).expect("whole tiles");
        want.extend(laid);
    }
    assert_eq!(got, want);

    let src = bytes(4 * 128 * 3);
    let mut got = vec![9; 2 * 128 * 3];
    assert_eq!(
        card_scales_in_place::<CutForEight>(&BytePieces::one(&src), 128, 3, 1, 2, 117, &mut got),
        Some(())
    );
    let mut want = vec![];
    for one in src.chunks(128 * 3).skip(1).take(2) {
        assert!(scales_into(one, 128, 3, 117, &mut want));
    }
    assert_eq!(got, want);
    assert!(
        want.iter().any(|b| *b > 0) && want.contains(&0),
        "some bytes are scales, and some are none"
    );
    for shift in [243, 117 + 256] {
        assert_eq!(
            card_scales_in_place::<CutForEight>(
                &BytePieces::one(&src),
                128,
                3,
                1,
                2,
                shift,
                &mut got
            ),
            None,
            "a shift that the operator does not take"
        );
    }
}

/// A weight whose matrices lie in several places, and not where a matrix ends, gives the same
/// bytes.
#[test]
fn where_the_bytes_lie_changes_nothing() {
    let run = |src: &BytePieces<'_>| {
        let (mut tiles, mut scales) = (vec![9; 3 * 64 * 128 / 2], vec![9; 2 * 128 * 32]);
        tiles_in_place::<CutForEight>(src, 64, 128, 1, 3, &mut tiles).expect("whole tiles");
        card_scales_in_place::<CutForEight>(src, 128, 32, 1, 2, 117, &mut scales).expect("scales");
        (tiles, scales)
    };
    let src = bytes(4 * 64 * 128 / 2);
    let want = run(&BytePieces::one(&src));
    for cuts in [vec![4096, 4096, 4096], vec![5000, 0, 7000], vec![1, 16382]] {
        let (mut list, mut rest) = (vec![], src.as_slice());
        for n in cuts {
            let (a, b) = rest.split_at(n);
            list.push(a);
            rest = b;
        }
        let ends = ends_of(&list, rest.len()).expect("they can be counted");
        assert_eq!(run(&BytePieces::of_list(&list, &ends, rest)), want);
    }
}

/// Refused: matrices past the last one, sizes that are not multiples of 64, no matrix at all, sizes
/// that overflow, and a buffer a byte longer or shorter than the value.
#[test]
fn other_sizes_are_refused() {
    let src = bytes(4 * 64 * 64 / 2);
    let mut dst = vec![0; 64 * 64 / 2];
    assert!(
        tiles_in_place::<CutForEight>(&BytePieces::one(&src), 64, 64, 3, 1, &mut dst).is_some()
    );
    for (n, k, from, count) in [
        (64, 64, 3, 2),
        (64, 64, u64::MAX, 1),
        (64, 32, 0, 1),
        (0, 64, 0, 1),
        (1 << 40, 1 << 40, 0, 1),
        (64, 64, 0, 0),
    ] {
        assert!(
            tiles_in_place::<CutForEight>(&BytePieces::one(&src), n, k, from, count, &mut dst)
                .is_none(),
            "{n} x {k}, {count} from {from}"
        );
    }
    for len in [64 * 64 / 2 - 1, 64 * 64 / 2 + 1] {
        assert!(tiles_in_place::<CutForEight>(
            &BytePieces::one(&src),
            64,
            64,
            3,
            1,
            &mut vec![0; len]
        )
        .is_none());
    }
    let mut dst = vec![0; 64 * 2];
    assert!(
        card_scales_in_place::<CutForEight>(&BytePieces::one(&src), 64, 2, 63, 1, 0, &mut dst)
            .is_some()
    );
    for len in [64 * 2 - 1, 64 * 2 + 1] {
        assert!(card_scales_in_place::<CutForEight>(
            &BytePieces::one(&src),
            64,
            2,
            63,
            1,
            0,
            &mut vec![0; len]
        )
        .is_none());
    }
    for (n, groups, from, count) in [
        (64, 2, 63, 2),
        (64, 2, u64::MAX, 1),
        (32, 2, 0, 1),
        (64, 0, 0, 1),
        (1 << 40, 1 << 40, 0, 1),
        (64, 2, 0, 0),
    ] {
        assert!(
            card_scales_in_place::<CutForEight>(
                &BytePieces::one(&src),
                n,
                groups,
                from,
                count,
                0,
                &mut dst
            )
            .is_none(),
            "{n} x {groups}, {count} from {from}"
        );
    }
}

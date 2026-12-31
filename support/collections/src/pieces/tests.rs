use super::{ends_of, BytePieces, LEAST};
use crate::parts::{FillPart, FillWhole, PartRunner};

/// Threads of the test, three parts at a time.
struct Three;

impl PartRunner for Three {
    fn threads() -> u64 {
        3
    }
    fn fill_parts<W: FillPart>(work: &W, size: usize, out: &mut [u8]) {
        std::thread::scope(|s| {
            for (p, part) in out.chunks_mut(size).enumerate() {
                s.spawn(move || work.fill(p, part));
            }
        });
    }
}

fn bytes(n: usize) -> Vec<u8> {
    let mut x = 7u32;
    let next = |_| {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        x.to_le_bytes()[3]
    };
    (0..n).map(next).collect()
}

/// `all`, cut behind each of `lens` bytes, what is left being the tail.
fn cut<'a>(all: &'a [u8], lens: &[usize]) -> (Vec<&'a [u8]>, &'a [u8]) {
    let mut rest = all;
    let list = lens
        .iter()
        .map(|n| {
            let (one, more) = rest.split_at(*n);
            rest = more;
            one
        })
        .collect();
    (list, rest)
}

/// Every part of the whole has the bytes of the same part of the bytes in one place, pieces without
/// a byte among them, and is given where it lies exactly if it lies in one piece.
#[test]
fn a_part_has_the_bytes_of_the_whole_there() {
    let all = bytes(40);
    for lens in [&[][..], &[40], &[10, 0, 5, 25], &[0, 0, 7, 9, 0], &[1; 39]] {
        let (list, tail) = cut(&all, lens);
        let ends = ends_of(&list, tail.len()).unwrap();
        let p = BytePieces::of_list(&list, &ends, tail);
        assert_eq!((p.len(), p.to_vec()), (40, all.clone()), "{lens:?}");
        for from in 0..=40 {
            for len in 0..=40 - from {
                let part = p.part(from, len).unwrap();
                let want = &all[from..from + len];
                assert_eq!(part.to_vec(), want, "{lens:?} {from} {len}");
                let crossed = ends.iter().any(|e| from < *e && *e < from + len);
                assert_eq!(
                    part.stretch(),
                    (!crossed).then_some(want),
                    "{lens:?} {from} {len}"
                );
            }
        }
        assert!(
            p.part(40, 1).is_none() && p.part(41, 0).is_none() && p.part(1, usize::MAX).is_none()
        );
    }
}

/// A buffer gets all bytes, also by several threads whose parts end inside pieces.
#[test]
fn a_buffer_is_filled_by_threads() {
    let all = bytes(3 * LEAST + 12_345);
    let (list, tail) = cut(&all, &[LEAST / 2 + 1, 1, LEAST + 7, 0, 12]);
    let ends = ends_of(&list, tail.len()).unwrap();
    let p = BytePieces::of_list(&list, &ends, tail);
    let mut out = vec![9; all.len()];
    p.make::<Three>(&mut out);
    assert!(out == all);
    let mut few = vec![9; 5];
    BytePieces::one(&all[3..8]).make::<Three>(&mut few);
    assert_eq!(few, all[3..8]);
}

/// Lengths that cannot be counted are refused.
#[test]
fn more_than_can_be_counted_is_refused() {
    let one = [0u8; 2];
    assert!(ends_of(&[&one, &one], usize::MAX - 3).is_none());
    assert_eq!(ends_of(&[&one, &one], usize::MAX - 4), Some(vec![2, 4]));
}

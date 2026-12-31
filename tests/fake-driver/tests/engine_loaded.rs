//! **What a load left of each weight, as two programs tell it**
//! (tests/graph_order/engine/loaded.rs), on host memory: a part has one line wherever it lies, a
//! wrong byte is told by the weight's name, and nothing is left out in silence.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "every place and number here is small"
)]

#[path = "graph_order/engine/loaded.rs"]
mod loaded;
#[path = "graph_order/engine/ranges.rs"]
#[allow(dead_code, reason = "some sets are for the other pieces")]
mod ranges;

use coral_tcb::digest::sha256;
use loaded::{
    are_whole, first_seen, not_as_laid, part_of, slice_of, unlike, Digests, Told, PIECE_OF_PART,
};
use ranges::Span;

fn span(gpu: usize, at: u64, bytes: u64) -> Span {
    Span { gpu, at, bytes }
}

/// A part of `bytes`, whole.
fn told(name: &str, cell: usize, gpu: usize, bytes: &[u8]) -> Told {
    Told {
        name: name.into(),
        cell,
        gpu,
        bytes: bytes.len() as u64,
        pieces: bytes.chunks(PIECE_OF_PART).map(sha256).collect(),
    }
}

/// **A line says all of a part, and gives it back**; a line of another form is refused.
#[test]
fn a_line_gives_its_part_back() {
    let part = told(
        "model.layers.3.mlp.w to w9, 4 tensors | coral/slice [2, 8, 0, 4]",
        1,
        3,
        b"some",
    );
    assert_eq!(Told::of(&part.line()), Ok(part.clone()));
    for wrong in ["", "3 1 4", "3 1 x aa name", "3 1 4 aabb name"] {
        assert!(Told::of(wrong).is_err(), "{wrong}");
    }
}

/// **A part is held against the same part wherever the other program has it**, its scales by
/// themselves. Another byte, another length, a part that the other one lacks and one that it alone
/// has are each told by name.
#[test]
fn a_part_that_is_another_one_is_told_by_its_name() {
    let there = [
        told("a | cut 0", 0, 0, b"left"),
        told("a | cut 0", 1, 0, b"sl"),
        told("a | cut 1", 0, 1, b"rest"),
        told("a | cut 1", 1, 1, b"sr"),
        told("b", 0, 0, b"whole"),
        told("b", 0, 1, b"whole"),
    ];
    // The other way to load: each GPU has both parts.
    let here: Vec<Told> = [0, 1]
        .into_iter()
        .flat_map(|gpu| {
            there
                .iter()
                .filter(move |t| t.gpu == 0 || t.name != "b")
                .map(move |t| Told { gpu, ..t.clone() })
        })
        .collect();
    assert_eq!(unlike(&here, &there), Ok(vec![]));
    let with = |k: usize, new: Told| {
        let mut all = here.clone();
        all[k] = new;
        unlike(&all, &there).unwrap()
    };
    let one = |said: Vec<String>, of: &str, why: &str| {
        assert!(
            matches!(&said[..], [x] if x.starts_with(of) && x.contains(why)),
            "{of}, {why}: {said:?}"
        );
    };
    one(
        with(0, told("a | cut 0", 0, 0, b"lefT")),
        "a | cut 0, GPU 0",
        "other bytes in 1 of its 1",
    );
    one(
        with(0, told("a | cut 0", 0, 0, b"rest")),
        "a | cut 0, GPU 0",
        "other bytes",
    );
    one(
        with(1, told("a | cut 0", 1, 0, b"sr")),
        "a | cut 0, its scales, GPU 0",
        "other bytes",
    );
    one(
        with(0, told("a | cut 0", 0, 0, b"lef")),
        "a | cut 0, GPU 0",
        "3 bytes, and 4",
    );
    one(
        with(0, told("a | cut 7", 0, 0, b"left")),
        "a | cut 7, GPU 0",
        "no such part",
    );
    let fewer: Vec<Told> = here.iter().filter(|t| t.name != "b").cloned().collect();
    one(
        unlike(&fewer, &there).unwrap(),
        "b, GPU",
        "only the other program",
    );
    // A program whose own GPUs disagree measures nothing.
    let mut torn = there.to_vec();
    torn[5] = told("b", 0, 1, b"whol3");
    assert!(unlike(&here, &torn).is_err());
}

/// **The piece that differs is named**, and the digests are those of each piece, however the bytes
/// come and however many threads there are.
#[test]
fn the_digests_are_those_of_the_pieces() {
    let bytes = |seed: u64, n: usize| -> Vec<u8> {
        (0..n as u64)
            .map(|x| ((x + seed).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8)
            .collect()
    };
    let parts = [
        bytes(1, 2 * PIECE_OF_PART + 5),
        bytes(2, 3),
        bytes(3, PIECE_OF_PART),
        bytes(4, 1000),
    ];
    let want: Vec<Vec<[u8; 32]>> = parts
        .iter()
        .map(|p| p.chunks(PIECE_OF_PART).map(sha256).collect())
        .collect();
    for (most, threads, cut) in [
        (1, 1, 7_000_001),
        (3 * PIECE_OF_PART, 4, PIECE_OF_PART),
        (usize::MAX, 3, 1 << 25),
    ] {
        let mut sums = Digests::new(parts.len(), most, threads);
        for (k, p) in parts.iter().enumerate() {
            p.chunks(cut).for_each(|x| sums.more(k, x));
        }
        assert!(sums.end() == want, "{most}, {threads}, {cut}");
    }
    let mut odd = parts[0].clone();
    odd[PIECE_OF_PART] ^= 1;
    let said = unlike(&[told("w", 0, 0, &odd)], &[told("w", 0, 0, &parts[0])]).unwrap();
    assert!(
        said[0].contains("1 of its 3 pieces") && said[0].ends_with("piece 1"),
        "{said:?}"
    );
}

/// A scale that several numbers name counts once, at its first place; runs that lie behind each
/// other are one.
#[test]
fn bytes_that_several_numbers_name_count_once() {
    let runs = vec![
        span(0, 8, 4),
        span(0, 12, 4),
        span(0, 8, 8),
        span(0, 0, 4),
        span(0, 0, 12),
        span(1, 8, 4),
    ];
    assert_eq!(
        first_seen(runs),
        [span(0, 8, 8), span(0, 0, 8), span(1, 8, 4)]
    );
}

/// Each byte that does not hold the pattern is told, and no other.
#[test]
fn a_byte_that_the_load_changed_is_told() {
    let mut bytes = vec![0xa5; 100];
    let at = span(2, 1000, 100);
    assert_eq!(not_as_laid(at, &bytes, 0xa5), []);
    for k in [0, 40, 41, 99] {
        bytes[k] = 1;
    }
    assert_eq!(
        not_as_laid(at, &bytes, 0xa5),
        [span(2, 1000, 1), span(2, 1040, 2), span(2, 1099, 1)]
    );
}

/// **A weight that one program has whole and the other in parts**: the parts are cut out of the
/// whole one, by lines and by columns, wherever its runs lie, and each is held against the other
/// program's. The whole one is good by them alone where they are all of it and lie on the same GPU.
#[test]
fn a_whole_weight_is_held_against_the_parts_of_it() {
    // Two rows of six numbers of two bytes, in two runs.
    let bytes: Vec<u8> = (0..24).collect();
    let whole = [span(0, 100, 10), span(0, 200, 14)];
    let read = |runs: &[Span]| -> Vec<u8> {
        let of = |x: &Span| {
            let from = if x.at < 200 { x.at - 100 } else { x.at - 190 };
            bytes[from as usize..][..x.bytes as usize].to_vec()
        };
        runs.iter().flat_map(of).collect()
    };
    let part = |slice| read(&part_of(&whole, slice).unwrap());
    assert_eq!(part([2, 6, 0, 2]), [0, 1, 2, 3, 12, 13, 14, 15]);
    assert_eq!(part([2, 6, 4, 2]), [8, 9, 10, 11, 20, 21, 22, 23]);
    assert_eq!(part([1, 12, 6, 6]), bytes[12..]);
    assert_eq!(part([2, 6, 0, 6]), bytes);
    for wrong in [[2, 6, 5, 2], [5, 1, 0, 1], [0, 6, 0, 1], [2, 6, 0, 0]] {
        assert!(part_of(&whole, wrong).is_err(), "{wrong:?}");
    }
    let name = |slice: [u64; 4]| format!("w | coral/slice {slice:?}");
    let (left, right) = ([2, 6, 0, 3], [2, 6, 3, 3]);
    assert_eq!(slice_of(&name(left)), Some(("w", left)));
    assert_eq!(
        [slice_of("w"), slice_of("w | coral/other [1]")],
        [None, None]
    );
    let all = |x: &[[u64; 4]]| are_whole(&x.iter().copied().collect());
    assert!(all(&[left, right]) && !all(&[left]) && !all(&[right]) && !all(&[]));
    assert!(!all(&[left, right, [1, 12, 0, 12]]) && !all(&[[2, 6, 0, 4], right]));

    let there = [
        told(&name(left), 0, 0, &part(left)),
        told(&name(right), 0, 1, &part(right)),
    ];
    let here = [
        told("w", 0, 2, &bytes),
        told(&name(left), 0, 2, &part(left)),
        told(&name(right), 0, 2, &part(right)),
    ];
    assert_eq!(unlike(&here, &there), Ok(vec![]));
    // Without one of its parts, or with that on another GPU, nobody asked all of it.
    assert!(unlike(&here[..2], &there)
        .unwrap()
        .iter()
        .any(|x| x.starts_with("w, GPU 2")));
    let mut away = here.clone();
    away[2].gpu = 3;
    assert!(unlike(&away, &there)
        .unwrap()
        .iter()
        .any(|x| x.starts_with("w, GPU 2")));
    let mut odd = here;
    odd[2] = told(&name(right), 0, 2, &part(left));
    assert_eq!(unlike(&odd, &there).unwrap().len(), 1);
}

use super::*;
use std::collections::BTreeSet;
use std::sync::Mutex;

/// Fills each byte with a mark made from the part's number and the byte's place in it, and records
/// that the part ran.
struct Marks(Mutex<BTreeSet<(usize, usize)>>);

fn mark(part: usize, at: usize) -> u8 {
    (part * 31 + at * 7 + 1) as u8
}

impl FillPart for Marks {
    fn fill(&self, part: usize, out: &mut [u8]) {
        out.iter_mut()
            .enumerate()
            .for_each(|(at, b)| *b = mark(part, at));
        assert!(
            self.0.lock().unwrap().insert((part, out.len())),
            "part {part} ran twice"
        );
    }
}

fn play(len: usize, size: usize) -> (Vec<u8>, Vec<(usize, usize)>) {
    let (w, mut out) = (Marks(Mutex::default()), vec![0; len]);
    SerialPartRunner::fill_parts(&w, size, &mut out);
    (out, w.0.into_inner().unwrap().into_iter().collect())
}

/// **Each part has the bytes of its own run, each ran once, and the last one is as long as what is
/// left**: for an empty buffer, one part, whole parts, one byte more and one byte less.
#[test]
fn each_part_is_filled_once_and_by_its_own_run() {
    for (len, size) in [
        (0, 5),
        (1, 5),
        (5, 5),
        (6, 5),
        (39, 5),
        (40, 5),
        (41, 5),
        (100_000, 12_500),
        (7, 1),
    ] {
        let (out, ran) = play(len, size);
        assert!(
            out.iter()
                .enumerate()
                .all(|(i, b)| *b == mark(i / size, i % size)),
            "{len} bytes by {size}"
        );
        let want: Vec<_> = (0..len.div_ceil(size))
            .map(|p| (p, size.min(len - p * size)))
            .collect();
        assert_eq!(ran, want, "{len} bytes by {size}");
    }
}

/// When a part panics, the caller panics too, so it does not go on with a buffer that is not full.
#[test]
fn a_part_that_fails_stops_the_caller() {
    struct Fails;
    impl FillPart for Fails {
        fn fill(&self, part: usize, _: &mut [u8]) {
            assert_ne!(part, 2, "planted");
        }
    }
    let run =
        |len| std::panic::catch_unwind(|| fill_serially(&Fails, 4, &mut vec![0; len])).is_err();
    assert!(!run(8) && run(12));
}

/// Items are cut for as many threads as the runner has, and all go into one part when it does not
/// say.
#[test]
fn items_are_cut_for_the_threads_there_are() {
    struct Three;
    impl PartRunner for Three {
        fn threads() -> u64 {
            3
        }
    }
    for (count, each) in [
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 2),
        (6, 2),
        (7, 3),
        (u64::MAX, u64::MAX / 3),
    ] {
        assert_eq!(items_per_part::<Three>(count), each, "{count} for three");
        assert_eq!(
            items_per_part::<SerialPartRunner>(count),
            count,
            "{count} for one"
        );
    }
}

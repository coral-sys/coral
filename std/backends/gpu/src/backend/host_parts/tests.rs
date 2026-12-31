//! The parts of a buffer, filled by threads (trust assumption `side-by-side`).
use super::fill_by_threads as fill_parts;
use coral_collections::parts::FillPart;
use std::collections::BTreeSet;
use std::sync::Mutex;
use std::thread::{current, ThreadId};

/// Writes a number made of the part's index and the byte's place in the part into each byte, and
/// records which parts ran and on which thread.
struct Marks(Mutex<BTreeSet<(usize, usize)>>, Mutex<Vec<ThreadId>>);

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
        self.1.lock().unwrap().push(current().id());
    }
}

fn play(len: usize, size: usize) -> (Vec<u8>, Vec<(usize, usize)>, Vec<ThreadId>) {
    let (w, mut out) = (Marks(Mutex::default(), Mutex::default()), vec![0; len]);
    fill_parts(&w, size, &mut out);
    (
        out,
        w.0.into_inner().unwrap().into_iter().collect(),
        w.1.into_inner().unwrap(),
    )
}

/// **Each part holds the bytes of its own run and runs once, and the last one is as long as what is
/// left.** The lengths: no byte, one part, whole parts, one byte more and one byte less.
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
        let (out, ran, _) = play(len, size);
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

/// One part runs on the caller's thread, several on threads of their own.
#[test]
fn several_parts_run_on_several_threads() {
    assert_eq!(play(5, 5).2, [current().id()]);
    let mut ids = play(40, 5).2;
    assert!(!ids.contains(&current().id()));
    ids.dedup();
    assert_eq!(ids.len(), 8);
}

/// When a part panics, the caller panics too, so it never goes on with a buffer that is not full.
#[test]
fn a_part_that_fails_stops_the_caller() {
    struct Fails;
    impl FillPart for Fails {
        fn fill(&self, part: usize, _: &mut [u8]) {
            assert_ne!(part, 2, "planted");
        }
    }
    let run = |len| std::panic::catch_unwind(|| fill_parts(&Fails, 4, &mut vec![0; len])).is_err();
    assert!(!run(8) && run(12));
}

/// A part size of 0 panics.
#[test]
#[should_panic(expected = "chunk size must be non-zero")]
fn parts_of_no_byte_are_refused() {
    fill_parts(&Marks(Mutex::default(), Mutex::default()), 0, &mut [0; 3]);
}

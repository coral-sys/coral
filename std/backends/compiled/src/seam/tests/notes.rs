//! What a launch noted of an array serves the next one that reads it, and no longer than the array
//! lies there. `NEXT` reads one array of each chip and gives the next one: from `one` to `two`, and
//! from `two` to `three`, which is the launch that is asked again and again.
use super::*;

/// Three ranges of an array on each chip, with `two` given by a launch from `one`.
fn chained() -> (Session, [u64; 3]) {
    let mut s = Session::new();
    let at = [(); 3].map(|()| s.alloc(16));
    s.upload(at[0], &[1; 16]).expect("the first array");
    s.launch(NEXT, &[at[0], at[1]]).expect("two");
    (s, at)
}

fn third(s: &mut Session, at: [u64; 3]) -> Vec<u8> {
    s.launch(NEXT, &[at[1], at[2]]).expect("three");
    s.both(at[2], 16).expect("its bytes")
}

/// The arrays of both chips are noted by the first launch that reads them, and the launches behind
/// it ask the driver for the same and find the same.
#[test]
fn an_array_that_is_read_again_goes_by_its_note() {
    let (mut s, at) = chained();
    assert_eq!(s.device.memory.notes(), 0, "the host's bytes are not noted");
    assert_eq!(third(&mut s, at), [3; 16]);
    assert_eq!(s.device.memory.notes(), 2, "one for each chip");
    s.control.calls();
    assert_eq!(third(&mut s, at), [3; 16]);
    let first = s.control.calls();
    assert_eq!(third(&mut s, at), [3; 16]);
    assert_eq!((s.control.calls(), s.device.memory.notes()), (first, 2));
}

/// **What is laid anew over the range is read**, though something else was noted there. The note is
/// then of the new array.
#[test]
fn an_array_that_is_laid_anew_is_the_one_that_is_read() {
    let (mut s, at) = chained();
    for value in [3, 10, 20, 3] {
        s.upload(at[0], &[value - 2; 16]).expect("other bytes");
        s.launch(NEXT, &[at[0], at[1]]).expect("two");
        for _ in 0..2 {
            assert_eq!(third(&mut s, at), [value; 16]);
        }
        assert_eq!(s.device.memory.notes(), 2);
    }
    // Bytes of the host's in the place of the array: they are read, and the note is of no use.
    s.upload(at[1], &[50; 16]).expect("the host's bytes");
    assert_eq!(third(&mut s, at), [51; 16]);
}

/// An array that something else was laid over in part is no array of the program's any more, though
/// it was noted: the launch is refused as it would be without a note, and nothing is sent.
#[test]
fn an_array_that_was_covered_in_part_is_refused_though_it_was_noted() {
    let (mut s, at) = chained();
    assert_eq!(third(&mut s, at), [3; 16]);
    s.upload(at[1] + 4, &[9; 2]).expect("over a part");
    s.control.calls();
    let refused = s.launch(NEXT, &[at[1], at[2]]).err().expect("a refusal");
    assert_eq!(refused.kind, FaultKind::NotEnqueued);
    assert!(
        refused.reason.contains(words::SEVERAL_ARRAYS),
        "{refused:?}"
    );
    assert_eq!(s.control.calls(), [""; 0]);
}

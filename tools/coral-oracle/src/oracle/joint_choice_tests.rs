use super::*;
use crate::oracle::{one_tensor, Op};

fn chosen(words: &[u64], told: &[&[f64]]) -> Result<Vec<f64>, String> {
    let args: Vec<Members<'_>> = told.iter().map(|x| one_tensor(x)).collect();
    read(words)?.value(&args).map(|v| v.values)
}

/// **Three parts by hand**: the best scores win, of equal ones the lower place, the result has the
/// order of the places, and a place without an entry is nobody's however low the others score.
#[test]
fn the_best_of_the_parts_are_chosen() {
    let words = &[3, 2];
    let of = |parts: [&[f64]; 3]| chosen(words, &parts).expect("a choice");
    // 7 scores most and stands last.
    assert_eq!(
        of([
            &[0.0, 3.0, 0.1, 0.5],
            &[1.0, 4.0, 0.2, 0.3],
            &[2.0, 7.0, 0.4, 0.9]
        ]),
        [3.0, 7.0]
    );
    assert_eq!(
        of([
            &[0.0, 3.0, 0.5, 0.5],
            &[1.0, 4.0, 0.5, 0.5],
            &[2.0, 7.0, 0.5, 0.5]
        ]),
        [0.0, 3.0]
    );
    assert_eq!(
        of([
            &[-1.0, -1.0, 0.0, 0.0],
            &[1.0, -1.0, -5.0, 0.0],
            &[-1.0, -1.0, 0.0, 0.0]
        ]),
        [1.0, -1.0]
    );
}

/// **A number that names no entry is told as a whole one that an `i32` holds**: by its whole part,
/// and as the largest of them where it is larger. One below 0 stands for no entry, whole or not.
#[test]
fn a_number_that_names_no_entry_is_told_whole() {
    let told: &[f64] = &[0.5, 3e9, 2.75, -0.5, 1.0, 1.0, 1.0, 1.0];
    assert_eq!(
        chosen(&[1, 4], &[told]).expect("a choice"),
        [0.0, f64::from(i32::MAX), 2.0, -1.0]
    );
}

/// What is no list of a part: another length, a number or a score that is none; and words that are
/// not its own.
#[test]
fn what_no_part_tells_has_no_choice() {
    let right: &[f64] = &[0.0, 1.0, 0.5, 0.5];
    assert!(chosen(&[2, 2], &[right, right]).is_ok());
    for wrong in [
        &[0.0, 1.0, 0.5][..],
        &[f64::INFINITY, 1.0, 0.5, 0.5],
        &[0.0, 1.0, f64::NAN, 0.5],
    ] {
        assert!(chosen(&[2, 2], &[right, wrong]).is_err(), "{wrong:?}");
    }
    for w in [&[0, 2][..], &[2, 0], &[2, 2, 0]] {
        assert!(
            Op::from_attributes("coral/choice-of-parts", w).is_err(),
            "{w:?}"
        );
    }
}

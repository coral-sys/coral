//! Each mistake of the fed word gives another word where it can show, and says so where it cannot.
use super::*;
use crate::mistakes::Operands;
use crate::oracle::Term;

/// One operand: a member for each of `words`.
fn members(words: &[[f64; 1]]) -> Members<'_> {
    Members(
        words
            .iter()
            .map(|values| Term {
                values,
                bounds: &[],
            })
            .collect(),
    )
}

/// The words that `name` gives at row `at` of rows
/// `(the leaf's word, the word of the step before)`, over 10 words.
fn wrong(name: &str, rows: &[(f64, Option<f64>)], at: usize) -> Result<Vec<f64>, String> {
    let held: Vec<Vec<[f64; 1]>> = rows
        .iter()
        .map(|&(a, b)| [Some(a), b].into_iter().flatten().map(|x| [x]).collect())
        .collect();
    let all: Vec<Operands<'_>> = held
        .iter()
        .map(|words| Operands(vec![members(&words[..1]), members(&words[1..])]))
        .collect();
    let numbers: Vec<usize> = (0..all.len()).collect();
    let m = MISTAKES.iter().find(|m| m.name == name).expect("listed");
    (m.wrong)(&[10], &Items::new(&all, &numbers, at, &[]).expect("a row"))
}

#[test]
fn each_mistake_takes_another_word_or_says_that_it_cannot() {
    let rows = [(3.0, Some(7.0)), (4.0, None), (12.0, None)];
    // Right: 7, 4 and 0, since 12 is no word of ten.
    assert_eq!(wrong("the-leafs-word-always", &rows, 0), Ok(vec![3.0]));
    assert!(wrong("the-leafs-word-always", &rows, 1).is_err_and(|e| e.contains("as it should")));
    assert_eq!(wrong("a-word-outside-kept", &rows, 2), Ok(vec![12.0]));
    assert_eq!(wrong("next-rows-word", &rows, 0), Ok(vec![4.0]));
    assert_eq!(wrong("next-rows-word", &rows, 2), Ok(vec![7.0]));
    assert!(wrong("next-rows-word", &rows[..1], 0).is_err());
}

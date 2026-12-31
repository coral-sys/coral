//! The feed word's values: which operand counts, and every token outside the vocabulary.
use super::super::{node, Members, Op, Term};

const VOCAB: usize = 128_256;

/// The op's value over the leaf's word and `last`'s members.
fn value(leaf: f64, last: &[&[f64]]) -> Result<Vec<f64>, String> {
    let term = |values| Term {
        values,
        bounds: &[],
    };
    let last = Members(last.iter().map(|v| term(v)).collect());
    node(
        &Op::FeedToken { vocab: VOCAB },
        &[Members(vec![term(&[leaf])]), last],
    )
    .map(|v| v.values)
}

/// The step before counts when it is there, whatever the leaf holds; the leaf counts when it is
/// not.
#[test]
fn the_step_before_counts_where_there_is_one() {
    assert_eq!(value(-1.0, &[&[7.0]]), Ok(vec![7.0]));
    assert_eq!(value(4.0, &[&[7.0]]), Ok(vec![7.0]));
    assert_eq!(value(4.0, &[]), Ok(vec![4.0]));
    assert_eq!(value(-1.0, &[]), Ok(vec![0.0]));
}

#[test]
fn a_word_outside_the_vocabulary_is_word_0() {
    let far = [
        -2.0,
        -1.0,
        VOCAB as f64,
        4_294_967_301.0,
        i64::MIN as f64,
        i64::MAX as f64,
        0.5,
        f64::NAN,
    ];
    for x in far {
        assert_eq!(value(9.0, &[&[x]]), Ok(vec![0.0]), "{x}");
    }
    assert_eq!(
        value(9.0, &[&[VOCAB as f64 - 1.0]]),
        Ok(vec![VOCAB as f64 - 1.0])
    );
}

/// Refused: two members of the step before, none of the leaf, and an operand of two words.
#[test]
fn another_shape_has_no_value() {
    assert!(value(1.0, &[&[1.0], &[2.0]]).is_err());
    assert!(value(1.0, &[&[1.0, 2.0]]).is_err());
    let one = || {
        Members(vec![Term {
            values: &[1.0],
            bounds: &[],
        }])
    };
    assert!(node(&Op::FeedToken { vocab: VOCAB }, &[Members(vec![]), one()]).is_err());
}

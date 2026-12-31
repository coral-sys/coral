//! The value of attention for some of the rows against the whole attention's, and what its rows of
//! numbers show.
use super::*;
use crate::inputs::plain;
use crate::inputs::shown::{all_shown, Made};
use crate::oracle::{node, one_tensor, Op, Term};

/// 16 places, 4 heads of 8 over 2 key heads.
const PLACES: usize = 16;
const ROW: usize = 32;
const MEMBER: usize = 16;

/// Queries of all places, keys and values.
fn numbers(members: usize) -> [Vec<f64>; 3] {
    let of = |port, n| plain(3, port, n).into_iter().map(|x| 2.0 * x).collect();
    [
        of(0, PLACES * ROW),
        of(1, members * PLACES * MEMBER),
        of(2, members * PLACES * MEMBER),
    ]
}

/// Operand `x` as members of `PLACES` places.
fn members(x: &[f64]) -> Members<'_> {
    Members(
        x.chunks(PLACES * MEMBER)
            .map(|values| Term {
                values,
                bounds: &[],
            })
            .collect(),
    )
}

fn value(id: &str, words: &[u64], q: &[f64], k: &[f64], v: &[f64]) -> Value {
    let (op, _) = Op::from_attributes(id, words).expect(id);
    node(&op, &[one_tensor(q), members(k), members(v)]).expect("a value")
}

/// **The rows of every device together are the whole attention's**, number by number with their
/// bounds: two halves, parts of 5, 5 and 6 rows, a row each, and all; with keys of one member and
/// of two.
#[test]
fn the_parts_of_a_split_are_the_whole() {
    for count in [1, 2] {
        let [q, k, v] = numbers(count);
        let whole = value(
            "coral/attention",
            &[PLACES as u64, 4, 2, 8, 0, 0, 0, 0],
            &q,
            &k,
            &v,
        );
        for cuts in [&[8, 8][..], &[5, 5, 6], &[1; PLACES], &[PLACES]] {
            let mut from = 0;
            for rows in cuts {
                let (at, end) = (from * ROW, (from + rows) * ROW);
                let words = [*rows as u64, PLACES as u64, 4, 2, 8, 0];
                let part = value("coral/attention-rows", &words, &q[at..end], &k, &v);
                assert_eq!(
                    part.values,
                    whole.values[at..end],
                    "{rows} rows from {from}, {count} members"
                );
                assert_eq!(
                    part.bounds,
                    whole.bounds[at..end],
                    "{rows} rows from {from}, {count} members"
                );
                assert_eq!(
                    part.also,
                    whole.also[at..end],
                    "{rows} rows from {from}, {count} members"
                );
                from += rows;
            }
            assert_eq!(from, PLACES);
        }
    }
}

/// More rows than key places have a value too.
#[test]
fn more_rows_than_key_places() {
    let [q, k, v] = numbers(1);
    let (k, v) = (&k[..4 * MEMBER], &v[..4 * MEMBER]);
    let (op, _) =
        Op::from_attributes("coral/attention-rows", &[16, 4, 4, 2, 8, 0]).expect("the words");
    let all = node(&op, &[one_tensor(&q), one_tensor(k), one_tensor(v)])
        .expect("a value")
        .values;
    let (op, _) =
        Op::from_attributes("coral/attention-rows", &[1, 4, 4, 2, 8, 0]).expect("the words");
    let last = node(
        &op,
        &[one_tensor(&q[15 * ROW..]), one_tensor(k), one_tensor(v)],
    )
    .expect("a value")
    .values;
    assert_eq!(all[15 * ROW..], last);
}

#[test]
fn what_does_not_fit_is_refused() {
    let of = |w: &[u64]| Op::from_attributes("coral/attention-rows", w);
    assert!(of(&[2, 4, 4, 3, 8, 0]).is_err(), "3 key heads for 4 heads");
    assert!(of(&[2, 4, 4, 2, 8, 2]).is_err(), "no format");
    let (op, _) = of(&[2, 4, 4, 2, 8, 0]).expect("the words");
    let (q, k) = (plain(1, 0, 2 * ROW), plain(1, 1, 4 * MEMBER));
    assert!(node(&op, &[one_tensor(&q), one_tensor(&k), one_tensor(&k)]).is_ok());
    assert!(
        node(&op, &[one_tensor(&q[1..]), one_tensor(&k), one_tensor(&k)]).is_err(),
        "a query short"
    );
    assert!(
        node(&op, &[one_tensor(&q), one_tensor(&k[1..]), one_tensor(&k)]).is_err(),
        "a key short"
    );
    assert!(
        node(&op, &[one_tensor(&q), one_tensor(&k), Members(vec![])]).is_err(),
        "no value"
    );
}

/// **Each mistake is refused in each row of numbers that names it**, and the right result in none:
/// at half of the rows of a picture of fewer patches, with heads of the encoder's size, and at a
/// quarter.
#[test]
fn each_mistake_of_some_rows_is_refused() {
    for words in [[128, 256, 4, 4, 72, 0], [64, 256, 4, 2, 72, 0]] {
        let ports = (0..3).map(|_| (Elem::Bf16, None)).collect();
        let unit = Made {
            id: "coral/attention-rows",
            words: words.to_vec(),
            ports,
            out: Elem::Bf16,
            largest: None,
        };
        let shown = all_shown(&unit, &[]);
        assert_eq!(shown.mistakes.len(), mistakes::MISTAKES.len());
    }
}

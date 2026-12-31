//! **A sum that is short everywhere shows in the pull of an output, though each of its numbers is
//! right for itself**, and roundings do not.
use super::*;
use crate::judge::stored::Elem;
use crate::oracle::{Op, OpArg, OpNode};
use crate::unit::{judge, OutputAnswer, UnitInputs, UnitItem, UnitOutput};

const WIDTH: usize = 512;
const ITEMS: usize = 16;

/// The numbers of item `item`, from 1 to 2, no two alike and none a number of 16 bits.
fn row(item: usize) -> Vec<f64> {
    (0..WIDTH)
        .map(|i| 1.0 + ((item * WIDTH + i) as f64 * 0.618_033_988_75).fract())
        .collect()
}

/// `x + r` stored in 16 bits as `made` gives it from the exact sum, judged item by item.
fn judged(made: impl Fn(f64) -> f64) -> OutputAnswer {
    let nodes = [OpNode {
        op: Op::Add {
            length: WIDTH as _,
            count: 2,
        },
        format: Some(Elem::Bf16),
        args: vec![OpArg::Input(0), OpArg::Input(1)],
    }];
    let outputs = [UnitOutput {
        of: OpArg::Body(0),
        elem: Elem::Bf16,
    }];
    let inputs: Vec<[Vec<f64>; 2]> = (0..ITEMS).map(|i| [row(i), row(i + ITEMS)]).collect();
    let stored: Vec<Vec<u8>> = inputs
        .iter()
        .map(|[x, r]| {
            let sums = x.iter().zip(r).map(|(x, r)| x + r);
            sums.flat_map(|sum| Elem::Bf16.encode(made(sum))).collect()
        })
        .collect();
    let items: Vec<UnitItem<'_>> = inputs
        .iter()
        .zip(&stored)
        .enumerate()
        .map(|(number, ([x, r], bytes))| UnitItem {
            number,
            inputs: UnitInputs::of_tensors(&[x, r]),
            stored: vec![bytes],
        })
        .collect();
    let mut all = judge(&nodes, &outputs, &items).expect("judged");
    assert_eq!(all.len(), 1);
    all.remove(0)
}

#[test]
fn roundings_pull_nowhere() {
    let of = judged(|sum| sum);
    assert!(of.right(), "{of:?}");
    assert_eq!((of.pull.numbers, of.pull.left_out), (WIDTH * ITEMS, 0));
    let share = of.pull.share().expect("numbers");
    assert!(share.abs() < 1e-4, "{share:e}");
}

/// The planted fault: each number short by a little, as a running sum that is cut toward 0 leaves
/// it. The judge has no word against any of them; the pull has.
#[test]
fn a_result_that_is_short_everywhere_is_right_number_by_number_and_shows_in_the_pull() {
    let of = judged(|sum| sum * (1.0 - 0.002));
    assert!(of.right(), "it is here because the judge takes it: {of:?}");
    let share = of.pull.share().expect("numbers");
    assert!((share + 0.002).abs() < 2e-4, "{share:e}");
    let over = judged(|sum| sum * (1.0 + 0.002)).pull.share();
    assert!(
        over.is_some_and(|share| (share - 0.002).abs() < 2e-4),
        "{over:?}"
    );
}

#[test]
fn only_numbers_that_have_a_distance_count() {
    let bytes: Vec<u8> = [1.0, 2.0]
        .iter()
        .flat_map(|x| Elem::Bf16.encode(*x))
        .collect();
    let none = Pull::of(Relation::Exact, Elem::Bf16, &bytes, &[1.0, 2.0]);
    assert_eq!((none, none.share()), (Pull::default(), None));
    assert_eq!(
        none.said(),
        "the pull of all its numbers is no number other than 0 (0 numbers)"
    );
    let sums = |x: f64| Pull {
        stored_by_exact: 0.994 * x,
        exact_by_exact: x,
        numbers: 3,
        left_out: 1,
    };
    let both = sums(1.0).and(sums(3.0));
    assert_eq!((both.numbers, both.left_out), (6, 2));
    assert_eq!(
        both.said(),
        "the pull of all its numbers is -6.0e-3 (6 numbers, 2 left out that are no finite number)"
    );
}

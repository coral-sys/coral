use crate::inputs::shown::{all_shown, shown, weights, Made};
use crate::inputs::{PortNumbers, InputCase, Set};
use crate::judge::stored::Elem;

const BF16: Elem = Elem::Bf16;

#[test]
fn each_mistake_of_a_sum_and_of_a_scale_is_refused() {
    let unit = |id, words, ports| Made {
        id,
        words,
        ports: vec![(BF16, None); ports],
        out: BF16,
        largest: None,
    };
    all_shown(&unit("coral/add", vec![2048, 2, 0], 2), &[]);
    all_shown(&unit("coral/scale", vec![5376, 147, 2, 0], 1), &[]);
}

/// A row as a language model has: one number 300 times larger than the rest. It hides the last
/// term, which the row with that number alone shows.
#[test]
fn each_mistake_of_a_product_is_refused_and_a_real_row_hides_the_last_term() {
    let (out, inner) = (512, 2048);
    let ports = vec![(BF16, None), (BF16, Some(weights(out * inner)))];
    let unit = Made {
        id: "coral/matmul",
        words: vec![1, out as u64, inner as u64, 0],
        ports,
        out: BF16,
        largest: None,
    };
    all_shown(&unit, &[]);
    let mut x = crate::inputs::plain(5, 0, inner);
    x[700] = 300.0;
    let real = InputCase::one(
        "one-number-far-larger",
        &[],
        vec![PortNumbers::Of(x), PortNumbers::Held],
    );
    let sets = [Set::of(vec![real.clone(), real])];
    assert!(!shown(&unit, &sets).refuses("one-number-far-larger", "last-term-left-out"));
}

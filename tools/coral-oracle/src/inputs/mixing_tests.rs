//! What the rows of the mixing weights show, at V4's sizes.
use super::*;
use crate::inputs::shown::{all_shown, Made};
use crate::judge::stored::Elem;

/// A projection of `rows` rows of `all` numbers of 32 bits, no two alike, about as large as `by`.
fn projection(rows: usize, all: usize, by: f64) -> Vec<f64> {
    plain(7, 1, rows * all)
        .into_iter()
        .zip(plain(8, 1, rows * all))
        .map(|(a, b)| f64::from((by * (a + b / 129.0)) as f32))
        .collect()
}

/// **Each mistake is refused in each row that names it, once and a half nearer to right than it
/// is**: with a projection as large as numbers of a layer are and with a small one, and offsets
/// that prefer a copy each.
#[test]
fn each_mistake_of_the_mixing_weights_is_refused() {
    for (width, by) in [(4096, 0.01), (512, 0.5)] {
        for (id, rows, scales) in [("coral/hyper-weights", 24, 3), ("coral/hyper-last", 4, 1)] {
            let words: &[u64] = if rows == 24 {
                &[4, width, 20, 1, 1_000_000, 1, 1_000_000, 1]
            } else {
                &[4, width, 1, 1_000_000, 1, 1_000_000, 1]
            };
            let offsets = plain(9, 9, rows).into_iter().map(|x| 1.5 * x).collect();
            let scale = [0.75, 1.5, 1.0][..scales].to_vec();
            let f = projection(rows, 4 * width as usize, by);
            all_shown(
                &Made {
                    id,
                    words: words.to_vec(),
                    ports: vec![
                        (Elem::Bf16, None),
                        (Elem::F32, Some(f)),
                        (Elem::F32, Some(scale)),
                        (Elem::F32, Some(offsets)),
                    ],
                    out: Elem::F32,
                    largest: None,
                },
                &[],
            );
        }
    }
}

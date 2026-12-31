use crate::inputs::shown::{all_shown, weights, Made};
use crate::inputs::{of, PortNumbers};
use crate::judge::stored::Elem;

/// The served epsilons and widths: Qwen3.6's 1e-6 and Llama's 1e-5. No mistake can put in the
/// epsilon that the operator has.
#[test]
fn each_mistake_of_a_norm_is_refused_and_plain_rows_hide_a_lost_epsilon() {
    let bf16 = Elem::Bf16;
    for (id, width, den, own) in [
        ("coral/rms-norm", 2048, 1_000_000, "epsilon-of-1e-6"),
        ("coral/rms-norm", 4096, 100_000, "epsilon-of-1e-5"),
        (
            "coral/rms-norm-plus-one",
            5376,
            1_000_000,
            "epsilon-of-1e-6",
        ),
    ] {
        let words = vec![1, width, 1, den, 0];
        let weight = weights(width as usize);
        let unit = Made {
            id,
            words,
            ports: vec![(bf16, None), (bf16, Some(weight))],
            out: bf16,
            largest: None,
        };
        let shown = all_shown(&unit, &[own]);
        assert!(
            !shown.refuses("plain", "no-epsilon"),
            "{id}: ordinary numbers hide it"
        );
    }
}

/// **A norm that keeps the weight, or a number times it, in 16 bits (f16) overflows under the
/// largest weight and not under a checkpoint's**, by the limit that each of the two operators
/// states. The first test asks a right kernel in these rows too.
#[test]
fn the_largest_weight_shows_a_product_kept_in_16_bits() {
    for (id, exp, more) in [
        ("coral/rms-norm", 16, 0.0),
        ("coral/rms-norm-plus-one", 15, 1.0),
    ] {
        let words = vec![1, 2048, 1, 1_000_000, 0];
        let own = weights(2048);
        let ports = vec![(Elem::Bf16, None), (Elem::Bf16, Some(own.clone()))];
        let sets = of(
            id,
            &words,
            &Made {
                id,
                words: words.clone(),
                ports,
                out: Elem::Bf16,
                largest: None,
            },
        )
        .expect("rows");
        let [_, set] = &sets[..] else {
            panic!("two sets")
        };
        let [(1, PortNumbers::Of(largest))] = &set.put[..] else {
            panic!("a weight")
        };
        let size = |w: &[f64]| w.iter().fold(0f64, |m, w| m.max(w.abs()));
        assert_eq!(
            (size(largest), largest.len()),
            (2f64.powi(exp), 2048),
            "{id}"
        );
        assert!(
            largest.iter().all(|w| Elem::Bf16.round(*w) == *w),
            "{id}: numbers of 16 bits"
        );
        for row in &set.cases {
            let PortNumbers::Of(x) = &row.items[0][0] else {
                panic!("numbers")
            };
            let root = (x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64).sqrt();
            let most = |w: &[f64]| {
                x.iter()
                    .zip(w)
                    .fold(0f64, |m, (x, w)| m.max((x / root * (w + more)).abs()))
            };
            assert!(
                (65_520.0..1e30).contains(&most(largest)),
                "{id}, {}: {}",
                row.name,
                most(largest)
            );
            assert!(
                most(&own) < 65_520.0,
                "{id}, {}: a checkpoint's weight gives {}",
                row.name,
                most(&own)
            );
        }
    }
}

/// Whichever run of eight numbers a kernel leaves out of its sum, some row's sum is then at least 8
/// % smaller, and its scale 4 % larger.
#[test]
fn each_run_of_eight_is_a_large_part_of_some_rows_sum() {
    for width in [128, 256, 2048, 4096, 5376] {
        let words = [1, width, 1, 1_000_000, 0];
        let ports = vec![
            (Elem::Bf16, None),
            (Elem::Bf16, Some(weights(width as usize))),
        ];
        let unit = Made {
            id: "coral/rms-norm",
            words: words.to_vec(),
            ports,
            out: Elem::Bf16,
            largest: None,
        };
        let sets = of(unit.id, &words, &unit).expect("rows");
        let mut most = vec![0f64; width as usize / 8];
        for row in &sets[0].cases {
            let PortNumbers::Of(x) = &row.items[0][0] else {
                panic!("numbers")
            };
            let square = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>();
            let all = square(x).max(f64::MIN_POSITIVE);
            most.iter_mut()
                .zip(x.chunks(8))
                .for_each(|(most, run)| *most = most.max(square(run) / all));
        }
        let least = most.iter().copied().fold(1.0, f64::min);
        println!(
            "width {width}: {} rows, the least visible run is {least:.3} of a sum",
            sets[0].cases.len()
        );
        assert!(least > 0.08, "{width}: {least}");
    }
}

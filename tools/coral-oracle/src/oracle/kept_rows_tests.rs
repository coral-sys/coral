use super::*;
use crate::inputs::shown::{all_shown, Made};
use crate::oracle::{one_tensor, Op};
use crate::unit::NOT_ASKED;
use coral_operator_values::math::{mx_parts, rms_scale};

fn op(id: &str, w: &[u64]) -> KeptOp {
    KeptOp::of_words(id, w)
        .expect("the family's")
        .expect("words")
        .0
}

/// Eight groups of eight, from zeros to far above the least scale.
fn groups() -> Vec<f64> {
    let sizes = [
        0.0,
        2f64.powi(-40),
        2f64.powi(-30),
        2f64.powi(-20),
        1e-3,
        1.0,
        448.0,
        1e6,
    ];
    (0..64)
        .map(|i| {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            sign * sizes[i / 8] * (1.0 + (i % 8) as f64 * 0.37)
        })
        .collect()
}

/// **Both parts are worked out as `coral-operator-values` has them**, by which the walk of the
/// model's graph is held, and each accepts its own exact result; the norm without a weight
/// likewise.
#[test]
fn the_kept_parts_are_the_models() {
    let x = groups();
    for least in [22, 33] {
        let w = [64, 8, 8, least];
        let want = mx_parts(&x, 8, 8, least);
        for (id, want) in ["coral/mx-codes", "coral/mx-scales"].iter().zip(want) {
            let of = op(id, &w);
            let got = of.value(&[one_tensor(&x)]).expect("a value").values;
            assert_eq!(got, want, "{id}, 2^-{least}");
            assert_eq!(of.accepts(&[one_tensor(&x)], &got), Ok(()));
            assert_eq!(of.row_len(), got.len());
        }
    }
    let of = op("coral/rms-scale", &[4, 16, 1, 1_000_000, 0]);
    let got = of.value(&[one_tensor(&x)]).expect("a value").values;
    let want = rms_scale(&x, 16, 1e-6);
    assert!(got
        .iter()
        .zip(&want)
        .all(|(a, b)| (a - b).abs() <= 1e-12 * b.abs()));
    for id in ["coral/mx-codes", "coral/mx-scales"] {
        let why = KeptOp::of_words(id, &[64, 8, 4, 126]).expect("the family's");
        assert!(why.expect_err("4 bits").starts_with(NOT_ASKED));
    }
    assert!(KeptOp::of_words("coral/quant-mx", &[64, 8, 8, 33]).is_none());
}

/// **What a right kernel may give otherwise**: a number at the middle of two codes gets either, a
/// group beside a power of two times 448 has either scale, and its codes are right by one of the
/// two for the whole group and not by some of each. A code further, another sign, a scale further
/// and numbers that are none are refused.
#[test]
fn a_right_kernels_other_answers_are_taken() {
    let w = [4, 4, 8, 33];
    let (codes, scales) = (op("coral/mx-codes", &w), op("coral/mx-scales", &w));
    let ok = |of: &KeptOp, x: &[f64], got: &[f64]| of.accepts(&[one_tensor(x)], got).is_ok();
    // 17 lies between the codes of 16 and of 18.
    let x = [448.0, 17.0, -3.0, 0.0];
    assert!(
        ok(&codes, &x, &[448.0, 16.0, -3.0, 0.0]) && ok(&codes, &x, &[448.0, 18.0, -3.0, -0.0])
    );
    for wrong in [
        [448.0, 20.0, -3.0, 0.0],
        [448.0, 16.0, 3.0, 0.0],
        [448.0, 16.0, -3.0, 0.001953125],
        [f64::NAN, 16.0, -3.0, 0.0],
        [416.0, 16.0, -3.0, 0.0],
    ] {
        assert!(!ok(&codes, &x, &wrong), "{wrong:?}");
    }
    assert!(
        ok(&scales, &x, &[1.0])
            && ok(&scales, &x, &[2.0])
            && !ok(&scales, &x, &[0.5])
            && !ok(&scales, &x, &[4.0])
    );
    // By the scale 2 all numbers are half as large.
    assert!(ok(&codes, &x, &[224.0, 8.0, -1.5, 0.0]) && !ok(&codes, &x, &[448.0, 8.0, -3.0, 0.0]));
    let x = [300.0, 17.0, -3.0, 0.0];
    assert!(ok(&scales, &x, &[1.0]) && !ok(&scales, &x, &[2.0]) && !ok(&scales, &x, &[f64::NAN]));
    assert!(!ok(&codes, &x, &[288.0, 16.0, -3.0]) && !ok(&scales, &x, &[1.0, 1.0]));
}

/// **Each mistake is refused in the rows made for it**, at the sizes of V4's kept rows and of the
/// norm of its queries.
#[test]
fn each_mistake_of_the_kept_rows_is_refused() {
    let made = |id, words: &[u64], out| Made {
        id,
        words: words.to_vec(),
        ports: vec![(Elem::Bf16, None)],
        out,
        largest: None,
    };
    for words in [
        [448, 64, 8, 22],
        [128, 64, 8, 22],
        [128, 128, 8, 22],
        [1024, 128, 8, 33],
    ] {
        // One group has no other whose scale a kernel could take.
        let not: &[&str] = if words[0] == words[1] {
            &["scale-of-the-next-group", "scale-of-the-whole-row"]
        } else {
            &[]
        };
        all_shown(&made("coral/mx-codes", &words, Elem::E4m3), not);
        all_shown(&made("coral/mx-scales", &words, Elem::PowerOfTwo), not);
    }
    for words in [[1, 512, 1, 1_000_000, 0], [64, 512, 1, 1_000_000, 0]] {
        all_shown(&made("coral/rms-scale", &words, Elem::Bf16), &[]);
    }
}

/// **A scale of one byte is a power of two**: each byte is its number's own but 255, which is none,
/// and what is not above 0 has no byte.
#[test]
fn a_scale_of_one_byte_is_a_power_of_two() {
    let of = Elem::PowerOfTwo;
    for b in 0..255u8 {
        let x = of.get(&[b], 0).expect("a number");
        assert_eq!((x, of.encode(x)), (2f64.powi(i32::from(b) - 127), vec![b]));
        assert_eq!(of.round(x), x);
    }
    assert!(of.get(&[255], 0).is_some_and(f64::is_nan));
    for none in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(of.encode(none), [255], "{none}");
    }
    assert_eq!(Elem::of_codec("coral/ue8m0", &[]), Ok(of));
    assert_eq!(Elem::of_codec("coral/fp8-e4m3", &[]), Ok(Elem::E4m3));
    assert!(matches!(
        Op::from_attributes("coral/mx-codes", &[8, 4, 8, 33]),
        Ok((_, None))
    ));
}

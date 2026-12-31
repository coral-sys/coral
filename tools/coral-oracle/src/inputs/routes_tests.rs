use super::{best, copied, scores, SCORES};
use crate::inputs::shown::{all_shown, Made};
use crate::inputs::PortNumbers;
use crate::judge::stored::Elem;

/// The served routers: 8 of 256 experts with weights that add up to 1, and 6 of 64 whose shares
/// stay as they are.
#[test]
fn each_mistake_of_a_router_is_refused_and_weights_alike_hide_an_exchange() {
    for (experts, chosen, normalized) in [(256, 8, 1), (64, 6, 0)] {
        let ports = || vec![(Elem::Bf16, None), (Elem::I32, None)];
        let choice = vec![experts, chosen, 0, 1, 1];
        all_shown(
            &Made {
                id: "coral/expert-choice",
                words: choice,
                ports: ports(),
                out: Elem::I32,
                largest: None,
            },
            &[],
        );
        let words = vec![experts, chosen, 0, normalized, 1, 1, 1];
        let unit = Made {
            id: "coral/expert-weights",
            words,
            ports: ports(),
            out: Elem::F32,
            largest: None,
        };
        // The factor is 1, and shares that stay as they are are the right ones there.
        let none: &[&str] = if normalized == 1 {
            &["factor-left-out"]
        } else {
            &["factor-left-out", "not-normalized"]
        };
        let shown = all_shown(&unit, none);
        assert!(
            normalized == 0 || !shown.refuses("one-far-above", "not-normalized"),
            "one weight is nearly all"
        );
    }
}

/// **A router that keeps its scores in 16 bits (f16) takes other experts in the row of the largest
/// scores, and the right ones in every other row**: there all scores are infinite and none is
/// before another.
#[test]
fn the_largest_scores_show_a_router_that_keeps_them_in_16_bits() {
    for (experts, chosen) in [(256, 8), (64, 6)] {
        for (at, (name, _, of)) in SCORES.iter().enumerate() {
            let right = scores(at, experts, *of);
            let half: Vec<f64> = right
                .iter()
                .map(|x| {
                    if x.abs() >= 65_520.0 {
                        f64::INFINITY * x
                    } else {
                        *x
                    }
                })
                .collect();
            let of = |x: &[f64]| best(x, chosen).map(|v| v.values).ok();
            assert_eq!(
                of(&half) == of(&right),
                *name != "large",
                "{name}, {chosen} of {experts}"
            );
        }
    }
}

/// A copy that takes the row before, or a place beside, gives another number everywhere.
#[test]
fn copied_experts_differ_by_row_and_place_and_the_last_one_is_among_them() {
    let sets = copied(256, 8).expect("rows");
    let of = |port: &PortNumbers| {
        if let PortNumbers::Of(x) = port {
            x.clone()
        } else {
            vec![]
        }
    };
    let rows: Vec<Vec<f64>> = sets[0].cases.iter().map(|r| of(&r.items[0][0])).collect();
    assert!(
        rows.iter().flatten().any(|e| *e == 255.0)
            && rows.iter().flatten().all(|e| (0.0..256.0).contains(e))
    );
    for (a, b) in rows.iter().zip(rows.iter().skip(1).chain(&rows[..1])) {
        assert!(a.iter().zip(b).all(|(a, b)| a != b), "{a:?} {b:?}");
        assert!(a.windows(2).all(|w| w[0] != w[1]));
    }
}

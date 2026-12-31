//! **The one call for a unit**: right outputs are right at every item, a wrong number is named with
//! its item and place, and what cannot be judged is an error.
use super::*;
use crate::inputs::plain;
use crate::oracle::evaluate;

const BF16: Elem = Elem::Bf16;

fn bytes(x: &[f64]) -> Vec<u8> {
    x.iter().flat_map(|x| BF16.encode(*x)).collect()
}

/// `x` and `r` are added, nobody sees the sum, and its norm by `w` is stored; a second output is a
/// copy of `r`.
fn summed_and_normed() -> (Vec<OpNode>, Vec<UnitOutput>) {
    let norm = Op::RmsNorm {
        places: 1,
        width: 2,
        eps_num: 1,
        eps_den: 1_000_000,
        offset: 0,
    };
    let nodes = vec![
        OpNode {
            op: Op::Add {
                length: 2,
                count: 2,
            },
            format: Some(BF16),
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        OpNode {
            op: norm,
            format: Some(BF16),
            args: vec![OpArg::Body(0), OpArg::Input(2)],
        },
    ];
    (
        nodes,
        vec![
            UnitOutput {
                of: OpArg::Body(1),
                elem: BF16,
            },
            UnitOutput {
                of: OpArg::Input(1),
                elem: BF16,
            },
        ],
    )
}

/// The norm of `[3, 4]` is `[0.6, 0.8]` times the root of 2, about `[0.8485, 1.1314]`.
#[test]
fn a_right_unit_is_right_and_a_wrong_number_is_named() {
    let (nodes, outputs) = summed_and_normed();
    let (x, r, w) = ([1.0, 2.0], [2.0, 2.0], [1.0, 1.0]);
    let (right, copied) = (bytes(&[0.848_528, 1.131_371]), bytes(&r));
    // The second number of the norm a 16th too large: far more than the sum's two roundings and the
    // norm's own rule.
    let wrong = bytes(&[0.848_528, 1.131_371 + 0.062_5]);
    let item = |number, norm: &'static [u8]| UnitItem {
        number,
        inputs: UnitInputs::of_tensors(&[&x[..], &r[..], &w[..]]),
        stored: vec![norm, Box::leak(copied.clone().into_boxed_slice())],
    };
    let (right, wrong): (&'static [u8], &'static [u8]) = (
        Box::leak(right.into_boxed_slice()),
        Box::leak(wrong.into_boxed_slice()),
    );
    let judged = judge(&nodes, &outputs, &[item(3, right), item(7, right)]).expect("judged");
    assert!(judged.iter().all(OutputAnswer::right), "{judged:?}");
    assert_eq!(
        judged.iter().map(|a| a.op).collect::<Vec<_>>(),
        ["coral/rms-norm", "copy"]
    );
    let near = judged[0].worst.expect("numbers");
    assert!(near.share < 0.3 && near.allowed > 0.0, "{near:?}");
    assert_eq!(
        judged[1].worst.map(|w| (w.share, w.allowed)),
        Some((0.0, 0.0))
    );

    let judged = judge(&nodes, &outputs, &[item(3, right), item(7, wrong)]).expect("judged");
    assert_eq!(judged[0].refused.as_ref().map(|(item, _)| *item), Some(7));
    let far = judged[0].worst.expect("numbers");
    assert_eq!(
        (far.item, far.element, far.stored),
        (7, 1, BF16.round(1.131_371 + 0.062_5))
    );
    assert!(
        (far.exact - 1.131_371).abs() < 1e-5 && far.share > 1.5,
        "{far:?}"
    );
    assert!(judged[1].right());
}

/// A copy of an input is right by its bytes alone, one bit off is refused.
#[test]
fn a_copy_of_an_input_holds_its_very_bytes() {
    let (nodes, outputs) = summed_and_normed();
    let (norm, copied) = (bytes(&[0.848_528, 1.131_371]), bytes(&[2.0, 2.015_625]));
    let item = UnitItem {
        number: 0,
        inputs: UnitInputs::of_tensors(&[&[1.0, 2.0], &[2.0, 2.0], &[1.0, 1.0]]),
        stored: vec![&norm, &copied],
    };
    let judged = judge(&nodes, &outputs, &[item]).expect("judged");
    assert!(judged[0].right() && !judged[1].right());
    let far = judged[1].worst.expect("numbers");
    assert_eq!(
        (far.element, far.stored, far.exact, far.share),
        (1, 2.015_625, 2.0, f64::INFINITY)
    );
}

/// A choice is followed: the weights are those of the experts that the kernel stored, in its order.
/// Another choice than the best is refused, and then the weights are held to the right one.
#[test]
fn a_choice_that_is_right_is_followed() {
    let format = Some(BF16);
    let nodes = [
        OpNode {
            op: Op::ExpertChoice {
                experts: 4,
                chosen: 2,
            },
            format: None,
            args: vec![OpArg::Input(0)],
        },
        OpNode {
            op: Op::ExpertWeights {
                experts: 4,
                chosen: 2,
                normalized: true,
                factor: (1, 1),
            },
            format,
            args: vec![OpArg::Input(0), OpArg::Body(0)],
        },
    ];
    let outputs = [
        UnitOutput {
            of: OpArg::Body(0),
            elem: Elem::I32,
        },
        UnitOutput {
            of: OpArg::Body(1),
            elem: BF16,
        },
    ];
    let logits = [0.0, 1.0, -2.0, 1.0];
    let ids = |x: [i32; 2]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let by = |chosen: [i32; 2], weights: [f64; 2]| {
        let (ids, weights) = (ids(chosen), bytes(&weights));
        let item = UnitItem {
            number: 0,
            inputs: UnitInputs::of_tensors(&[&logits]),
            stored: vec![&ids, &weights],
        };
        judge(&nodes, &outputs, &[item])
            .expect("judged")
            .iter()
            .map(OutputAnswer::right)
            .collect::<Vec<_>>()
    };
    assert_eq!(by([1, 3], [0.5, 0.5]), [true, true]);
    assert_eq!(by([1, 3], [0.5, 0.25]), [true, false]);
    assert_eq!(by([1, 0], [0.5, 0.5]), [false, true]);
}

/// **The products behind a choice go by the experts that the kernel stored.** Expert 1 is the best
/// one, and 0 and 2 tie for the second place; expert `e` multiplies the row by `e + 1`. The unit
/// stores its choice twice, as one that runs over two GPUs does, and the weighted sum; the weights
/// and the products are seen by nobody.
#[test]
fn the_products_behind_a_choice_go_by_the_stored_experts() {
    let step = |id: &str, words: &[u64], args: &[OpArg]| {
        let step = crate::fused::UnitStep {
            id: id.into(),
            words: words.to_vec(),
            args: args.to_vec(),
        };
        step.node().expect("a step")
    };
    let nodes = [
        step("coral/expert-choice", &[4, 2, 0, 1, 1], &[OpArg::Input(0)]),
        step(
            "coral/expert-weights",
            &[4, 2, 0, 1, 1, 1, 0],
            &[OpArg::Input(0), OpArg::Body(0)],
        ),
        step(
            "coral/expert-product",
            &[4, 2, 2, 2, 0, 0, 4, 1, 0],
            &[OpArg::Input(1), OpArg::Body(0), OpArg::Input(2)],
        ),
        step(
            "coral/expert-sum",
            &[2, 2, 0],
            &[OpArg::Body(1), OpArg::Body(2)],
        ),
    ];
    let of = |j, elem| UnitOutput {
        of: OpArg::Body(j),
        elem,
    };
    let outputs = [of(0, Elem::I32), of(0, Elem::I32), of(3, BF16)];
    let (logits, row) = ([0.0, 2.0, 0.0, -2.0], [1.0, 2.0]);
    let matrices: Vec<f64> = (1..=4)
        .flat_map(|e| [f64::from(e), 0.0, 0.0, f64::from(e)])
        .collect();
    // The best expert's weight is e^2 of e^2 + 1.
    let best = 2f64.exp() / (2f64.exp() + 1.0);
    let sum = |second: f64| bytes(&row.map(|x| x * (best * 2.0 + (1.0 - best) * (second + 1.0))));
    let ids = |x: [i32; 2]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let by = |lists: [[i32; 2]; 2], sum: Vec<u8>| {
        let [one, other] = lists.map(ids);
        let inputs = UnitInputs::of_tensors(&[&logits, &row, &matrices]);
        let item = UnitItem {
            number: 0,
            inputs,
            stored: vec![&one, &other, &sum],
        };
        judge(&nodes, &outputs, &[item])
            .expect("judged")
            .iter()
            .map(OutputAnswer::right)
            .collect::<Vec<_>>()
    };
    // The reference takes 0 of the two that tie. A kernel that takes 2 is as right, by its own
    // expert's product, and in any order.
    assert_eq!(by([[1, 0]; 2], sum(0.0)), [true; 3]);
    assert_eq!(by([[1, 2]; 2], sum(2.0)), [true; 3]);
    assert_eq!(by([[2, 1]; 2], sum(2.0)), [true; 3]);
    // The sum of another expert than the stored one, though that one would have been right too.
    assert_eq!(by([[1, 2]; 2], sum(0.0)), [true, true, false]);
    // Two GPUs with two lists, each a right one: they went by two choices.
    assert_eq!(by([[1, 2], [1, 0]], sum(2.0)), [true, false, true]);
    // An expert that is no near tie.
    assert_eq!(by([[1, 3]; 2], sum(0.0)), [false, false, true]);
}

/// **Nothing judged is never a pass**: no output, no item, a missing input, a missing output,
/// another format, and a choice that nobody stored.
#[test]
fn what_cannot_be_judged_is_an_error() {
    let (nodes, outputs) = summed_and_normed();
    let (norm, copied) = (bytes(&[0.848_528, 1.131_371]), bytes(&[2.0, 2.0]));
    let item = UnitItem {
        number: 5,
        inputs: UnitInputs::of_tensors(&[&[1.0, 2.0], &[2.0, 2.0], &[1.0, 1.0]]),
        stored: vec![&norm, &copied],
    };
    let why = |nodes: &[OpNode], outputs: &[UnitOutput], items: &[UnitItem<'_>]| {
        judge(nodes, outputs, items).expect_err("judged")
    };
    assert!(why(&nodes, &[], std::slice::from_ref(&item)).contains("without an output"));
    assert!(why(&nodes, &outputs, &[]).contains("no item"));
    let without = UnitItem {
        inputs: UnitInputs(item.inputs.0[..2].to_vec()),
        ..item.clone()
    };
    assert!(why(&nodes, &outputs, &[without]).starts_with("item 5: "));
    let without = UnitItem {
        stored: vec![&norm],
        ..item.clone()
    };
    assert!(why(&nodes, &outputs, &[without]).contains("1 outputs are given"));
    let in_f32 = [UnitOutput {
        elem: Elem::F32,
        ..outputs[0]
    }];
    assert!(why(&nodes, &in_f32, std::slice::from_ref(&item)).contains("is stored as"));
    let choice = [OpNode {
        op: Op::ExpertChoice {
            experts: 2,
            chosen: 1,
        },
        format: None,
        args: vec![OpArg::Input(0)],
    }];
    let copy = [UnitOutput {
        of: OpArg::Input(1),
        elem: BF16,
    }];
    let only = UnitItem {
        number: 0,
        inputs: item.inputs.clone(),
        stored: vec![&copied],
    };
    assert!(why(&choice, &copy, &[only]).contains("a choice that no output holds"));
}

/// A number that is none is refused for itself, and not as another output's.
#[test]
fn a_number_that_is_none_is_refused_for_itself() {
    let (nodes, outputs) = summed_and_normed();
    let (norm, copied) = (bytes(&[0.848_528, f64::NAN]), bytes(&[2.0, 2.0]));
    let item = UnitItem {
        number: 0,
        inputs: UnitInputs::of_tensors(&[&[1.0, 2.0], &[2.0, 2.0], &[1.0, 1.0]]),
        stored: vec![&norm, &copied],
    };
    let judged = judge(&nodes, &outputs, &[item]).expect("judged");
    let (_, why) = judged[0].refused.as_ref().expect("refused");
    assert!(
        !why.contains("another output") && judged[0].worst.expect("numbers").share.is_infinite(),
        "{why}"
    );
    assert!(judged[1].right());
}

/// **Stored codes of a number that no output holds are judged by what a right kernel's number may
/// be**: a sum, rounded or not, may lie on the other side of a middle, and either code is right
/// then. A code that belongs to neither is refused, and with the sum in an output too only its own
/// code is right.
#[test]
fn stored_codes_of_a_hidden_number_are_judged_by_what_it_may_be() {
    let quantizer = Op::QuantFp8(crate::oracle::quant::Quant {
        places: 1,
        width: 4,
        group: 4,
        scale_form: 0,
        least: crate::oracle::quant::LEAST_POWER,
    });
    let sum = Op::Add {
        length: 4,
        count: 2,
    };
    let nodes = [
        OpNode {
            op: sum,
            format: Some(BF16),
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        },
        OpNode {
            op: quantizer,
            format: None,
            args: vec![OpArg::Body(0)],
        },
    ];
    // 100 is the middle of the codes of 96 and 104. A sum rounded to 16 bits may be off by a 256th.
    let judged = |sum: f64, code: f64, seen: bool| {
        let x = [448.0, sum, 0.0, 0.0];
        let codes: Vec<u8> = [448.0, code, 0.0, 0.0]
            .iter()
            .flat_map(|x| Elem::Scaled.encode(*x))
            .collect();
        let sums = bytes(&x);
        let of_sums = UnitOutput {
            of: OpArg::Body(0),
            elem: BF16,
        };
        let of_codes = UnitOutput {
            of: OpArg::Body(1),
            elem: Elem::Scaled,
        };
        let (outputs, stored) = if seen {
            (vec![of_sums, of_codes], vec![&sums[..], &codes[..]])
        } else {
            (vec![of_codes], vec![&codes[..]])
        };
        let inputs = UnitInputs::of_tensors(&[&x, &[0.0; 4]]);
        let item = UnitItem {
            number: 0,
            inputs,
            stored,
        };
        let answers = judge(&nodes, &outputs, &[item]).expect("judged");
        answers.iter().all(OutputAnswer::right)
    };
    for (sum, code, seen, right) in [
        (96.0, 96.0, false, true),
        (96.0, 96.0, true, true),
        (99.5, 96.0, false, true),
        (99.5, 104.0, false, true),
        (99.5, 104.0, true, false),
        (98.0, 104.0, false, false),
        (96.0, 88.0, false, false),
        (96.0, -96.0, false, false),
    ] {
        assert_eq!(
            judged(sum, code, seen),
            right,
            "{sum} as {code}, the sum in an output too: {seen}"
        );
    }
}

/// **A number one step past its allowance is refused where a product of 4,096 terms stands ahead of
/// a sum**, and one inside it is taken, with ordinary numbers and with the largest: the kept rows
/// of DeepSeek-V4's blocks of 128 words and of 4, whose gates get the weights of their places
/// added. The reference is exact enough to say so for every number.
#[test]
fn one_step_past_the_allowance_behind_a_product_is_refused() {
    const TERMS: usize = 4096;
    for (block, width, whole) in [(128usize, 512usize, 1024usize), (4, 1024, 2624)] {
        let words = |x: &[usize]| x.iter().map(|x| *x as u64).collect::<Vec<_>>();
        let of = |id: &str, w: &[usize], args: Vec<OpArg>| {
            let (op, format) = Op::from_attributes(id, &words(w)).expect("words");
            OpNode { op, format, args }
        };
        let (float, port) = (1, OpArg::Input);
        let nodes = [
            of(
                "coral/matmul",
                &[1, whole, TERMS, float],
                vec![port(0), port(1)],
            ),
            of(
                "coral/slice",
                &[1, whole, width, width],
                vec![OpArg::Body(0)],
            ),
            of(
                "coral/lookup-in-block",
                &[block, width],
                vec![port(2), port(3)],
            ),
            of(
                "coral/add",
                &[width, 2, float],
                vec![OpArg::Body(1), OpArg::Body(2)],
            ),
        ];
        let outputs = [UnitOutput {
            of: OpArg::Body(3),
            elem: Elem::F32,
        }];
        let weight = plain(1, 1, whole * TERMS);
        let places = plain(1, 3, block * width);
        for size in [1.0, 2f64.powi(42)] {
            let x: Vec<f64> = plain(1, 0, TERMS).iter().map(|x| x * size).collect();
            let answer = |got: &[u8]| {
                let inputs = UnitInputs::of_tensors(&[&x, &weight, &[7.0], &places]);
                let items = [UnitItem {
                    number: 0,
                    inputs,
                    stored: vec![got],
                }];
                judge(&nodes, &outputs, &items)
                    .expect("an answer")
                    .remove(0)
            };
            let exact = {
                let inputs: [&[&[f64]]; 4] = [&[&x], &[&weight], &[&[7.0]], &[&places]];
                evaluate(&nodes, &inputs).expect("values").remove(3).values
            };
            let right = Elem::F32.stored(&exact);
            let taken = answer(&right);
            assert_eq!(taken.refused, None, "{whole} {size}");
            let worst = taken.worst.expect("a number");
            // From the right number away from 0, a step of the format at a time, until the next one
            // is too far.
            let mut bits = (worst.exact.abs() as f32).to_bits();
            let far = |bits: u32| {
                (f64::from(f32::from_bits(bits)) - worst.exact.abs()).abs() > worst.allowed
            };
            while !far(bits + 1) {
                bits += 1;
            }
            let with = |bits: u32| {
                let mut got = right.clone();
                let number = f32::from_bits(bits).copysign(worst.exact as f32);
                got[4 * worst.element..][..4].copy_from_slice(&number.to_le_bytes());
                answer(&got).refused
            };
            assert_eq!(with(bits), None, "{whole} {size}: inside");
            let why = with(bits + 1).expect("one step past it").1;
            assert!(why.contains(" vs reference "), "{whole} {size}: {why}");
        }
    }
}

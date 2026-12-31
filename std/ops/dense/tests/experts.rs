//! The words and lengths of the experts' operators: what they accept, and what they refuse. The
//! sizes are those of Qwen3.6 and of the DeepSeek models.
use coral_op_dense::choice::BlockChoice;
use coral_op_dense::choice_in_parts::{BlockChoicePart, ChoiceOfParts};
use coral_op_dense::routed::{RoutedChoice, RoutedWeights, ROUTED_CHOICE_SLACK_BITS};
use coral_op_dense::experts::{
    choice::ExpertChoice, product::ExpertProduct, sum::ExpertSum, weights::ExpertWeights,
};
use coral_graph_ir::plugin::op::{bound_at_exec, OpClass, OpSpec, PortBound};

/// Words that are refused have no length.
fn refused<O: OpSpec>(lens: &[u64], wrong: &[&[u64]]) {
    for w in wrong {
        assert!(O::check(w).is_none(), "{w:?}");
        assert_eq!(O::out_len(w, lens), None, "{w:?}");
    }
}

/// The result has `out` elements for inputs of the lengths `lens`, and no length for one input more
/// or less, or for one that is an element longer or shorter. The operator says of each of these
/// inputs that it takes any value, and it names no input that does not exist: verified startup of a
/// session refuses a node for either fault.
fn sized<O: OpSpec>(words: &[u64], lens: &[u64], out: u64) {
    assert_eq!(O::out_len(words, lens), Some(out), "{words:?}");
    assert_eq!(
        O::out_len(words, &[lens, &[1]].concat()),
        None,
        "{words:?}: one input too many"
    );
    assert_eq!(
        O::out_len(words, &lens[..lens.len() - 1]),
        None,
        "{words:?}: one input too few"
    );
    let ports = O::ports_exec();
    assert!(
        ports.0.len() <= lens.len(),
        "{words:?}: it names an input that is not there"
    );
    for i in 0..lens.len() {
        assert_eq!(
            bound_at_exec(&ports, i),
            Some(PortBound::Unlimited),
            "{words:?}: input {i}"
        );
    }
    for i in 0..lens.len() {
        for wrong in [lens[i] - 1, lens[i] + 1] {
            let mut lens = lens.to_vec();
            lens[i] = wrong;
            assert_eq!(
                O::out_len(words, &lens),
                None,
                "{words:?}: input {i} has {wrong}"
            );
        }
    }
}

/// The best 512 entries of 4 tokens each, for 64 heads of 128.
#[test]
fn block_choice() {
    sized::<BlockChoice>(&[64, 128, 4, 512, 128], &[8192, 64, 128, 1], 512);
    sized::<BlockChoice>(&[64, 128, 4, 512, 32], &[8192, 64, 128, 4], 512);
    let wrong: [&[u64]; 8] = [
        &[0, 128, 4, 512, 128],
        &[64, 0, 4, 512, 128],
        &[64, 128, 1, 512, 128],
        &[64, 128, 4, 0, 128],
        &[64, 128, 4, 512, 0],
        &[64, 128, 4, 512, 96],
        &[64, 128, 4, 512],
        &[64, 128, 4, 512, 128, 0],
    ];
    refused::<BlockChoice>(&[8192, 64, 128, 1], &wrong);
}

/// The same with the entries divided into four parts, 32 entries to each part in turn. Each part
/// gives 512 entry numbers and as many scores, and the choice among the four gives 512 entry
/// numbers.
#[test]
fn block_choice_in_parts() {
    for part in 0..4 {
        sized::<BlockChoicePart>(
            &[64, 128, 4, 512, 128, 32, 4, part],
            &[8192, 64, 128, 1],
            1024,
        );
    }
    let wrong: [&[u64]; 9] = [
        &[64, 128, 1, 512, 128, 32, 4, 0],
        &[64, 128, 4, 0, 128, 32, 4, 0],
        &[64, 128, 4, 512, 96, 32, 4, 0],
        &[64, 128, 4, 512, 128, 0, 4, 0],
        &[64, 128, 4, 512, 128, 32, 0, 0],
        &[64, 128, 4, 512, 128, 32, 4, 4],
        &[64, 128, 4, 512, 128, 32, 4],
        &[64, 128, 4, 512, 128],
        &[64, 128, 4, 512, 128, 32, 4, 0, 0],
    ];
    refused::<BlockChoicePart>(&[8192, 64, 128, 1], &wrong);
    // Twice this many places does not fit in 64 bits.
    assert_eq!(
        BlockChoicePart::out_len(&[64, 128, 4, 1 << 63, 128, 32, 4, 0], &[8192, 64, 128, 1]),
        None
    );
    sized::<ChoiceOfParts>(&[4, 512], &[1024; 4], 512);
    sized::<ChoiceOfParts>(&[1, 512], &[1024], 512);
    refused::<ChoiceOfParts>(&[1024; 4], &[&[0, 512], &[4, 0], &[4], &[4, 512, 0]]);
    for parts in [3, 5] {
        assert_eq!(ChoiceOfParts::out_len(&[parts, 512], &[1024; 4]), None);
    }
}

/// DeepSeek-V4: 6 of 256 experts, and their weights times 3/2.
#[test]
fn routed() {
    sized::<RoutedChoice>(&[256, 6], &[256, 256], 6);
    refused::<RoutedChoice>(
        &[256, 256],
        &[&[0, 6], &[256, 0], &[256, 257], &[256], &[256, 6, 0]],
    );
    sized::<RoutedWeights>(&[256, 6, 15, 10, 1], &[256, 6], 6);
    let wrong: [&[u64]; 7] = [
        &[256, 0, 15, 10, 1],
        &[256, 257, 15, 10, 1],
        &[256, 6, 0, 10, 1],
        &[256, 6, 15, 0, 1],
        &[256, 6, 15, 10, 2],
        &[256, 6, 15, 10],
        &[256, 6, 15, 10, 1, 0],
    ];
    refused::<RoutedWeights>(&[256, 6], &wrong);
}

/// **What 32 bits leave of the router's score**: the root of `log(1 + exp(x))`, computed as vLLM's
/// two kernels compute it, lies within the slack that `routed-choice` states, and not always within
/// half of it. A share is near its exact value where one chosen score is large, and is not where
/// all are small: at -18 each score is 0 and so is each share.
#[test]
fn a_routers_score_in_32_bits_lies_within_the_slack() {
    let card = |x: f32| (x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()).sqrt();
    let exact = |x: f32| (f64::from(x).max(0.0) + (-f64::from(x).abs()).exp().ln_1p()).sqrt();
    let off = |x: f32| (f64::from(card(x)) - exact(x)).abs();
    let farthest = (-4_000i16..=3_000)
        .map(|i| off(f32::from(i) / 100.0))
        .fold(0.0, f64::max);
    let slack = 0.5f64.powi(ROUTED_CHOICE_SLACK_BITS as i32);
    assert!(farthest <= slack && farthest > slack / 2.0, "{farthest:e}");
    assert!(card(-16.7) == 0.0 && card(-16.6) > 0.0);

    let factor = 1.5;
    // The kernels divide by 1 where the sum is 0.
    let shares = |scores: [f64; 6]| {
        let sum: f64 = scores.iter().sum();
        scores.map(|s| factor * s / if sum > 0.0 { sum } else { 1.0 })
    };
    let apart = |logits: [f32; 6]| {
        let (of_a_card, right) = (
            shares(logits.map(|x| f64::from(card(x)))),
            shares(logits.map(exact)),
        );
        of_a_card
            .iter()
            .zip(right)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    assert!(
        apart([0.0, -1.0, -2.0, -3.0, -4.0, -17.0]) < slack,
        "one large score"
    );
    assert!(
        apart([-12.0, -13.0, -14.0, -15.0, -16.0, -17.0]) > 0.04,
        "all small"
    );
    assert_eq!(shares([-18.0f32; 6].map(|x| f64::from(card(x)))), [0.0; 6]);
    assert!((apart([-18.0; 6]) - factor / 6.0).abs() < 1e-12);
}

#[test]
fn choice() {
    sized::<ExpertChoice>(&[256, 8, 0, 1, 1], &[256], 8);
    sized::<ExpertChoice>(&[64, 6, 0, 1, 1], &[64], 6);
    // DeepSeek-V3: a bias beside the logits, and 4 of 8 groups.
    sized::<ExpertChoice>(&[256, 8, 1, 8, 4], &[256, 256], 8);
    refused::<ExpertChoice>(
        &[256],
        &[
            &[0, 8, 0, 1, 1],
            &[256, 0, 0, 1, 1],
            &[256, 257, 0, 1, 1],
            &[256, 8, 2, 1, 1],
            &[256, 8, 0, 0, 1],
            &[256, 8, 0, 1, 0],
            &[256, 8, 0, 1, 2],
            &[256, 8, 0, 3, 1],
            &[256, 8, 0, 256, 8],
            &[256, 33, 0, 8, 1],
            &[256, 8, 0, 1],
            &[256, 8, 0, 1, 1, 0],
        ],
    );
    assert_eq!(
        ExpertChoice::class_exec(&[256, 8, 0, 1, 1]),
        Some(OpClass::Decision)
    );
}

#[test]
fn weights() {
    sized::<ExpertWeights>(&[256, 8, 0, 1, 1, 1, 1], &[256, 8], 8);
    sized::<ExpertWeights>(&[256, 8, 1, 1, 5, 2, 0], &[256, 8], 8);
    refused::<ExpertWeights>(
        &[256, 8],
        &[
            &[256, 0, 0, 1, 1, 1, 0],
            &[256, 257, 0, 1, 1, 1, 0],
            &[256, 8, 2, 1, 1, 1, 0],
            &[256, 8, 0, 2, 1, 1, 0],
            &[256, 8, 0, 1, 0, 1, 0],
            &[256, 8, 0, 1, 1, 0, 0],
            &[256, 8, 0, 1, 1, 1, 2],
            &[256, 8, 0, 1, 1, 1],
        ],
    );
    assert_eq!(
        ExpertWeights::class_exec(&[64, 6, 0, 0, 1, 1, 0]),
        Some(OpClass::Rounded)
    );
}

#[test]
fn product() {
    // Qwen3.6: the experts of a layer in one tensor. First one input row for all chosen experts,
    // then one row for each.
    sized::<ExpertProduct>(
        &[256, 8, 2048, 1024, 0, 0, 256, 1, 0],
        &[2048, 8, 256 * 1024 * 2048],
        8 * 1024,
    );
    sized::<ExpertProduct>(
        &[256, 8, 512, 2048, 1, 0, 256, 1, 0],
        &[8 * 512, 8, 256 * 2048 * 512],
        8 * 2048,
    );
    // One tensor for each expert, and then two experts in each, both for the second half of the
    // experts.
    sized::<ExpertProduct>(&[8, 2, 16, 4, 0, 4, 4, 4, 0], &[16, 2, 64, 64, 64, 64], 8);
    sized::<ExpertProduct>(&[8, 2, 16, 4, 0, 4, 4, 2, 0], &[16, 2, 128, 128], 8);
    refused::<ExpertProduct>(
        &[16, 2, 256],
        &[
            &[8, 0, 16, 4, 0, 4, 4, 1, 0],
            &[8, 9, 16, 4, 0, 4, 4, 1, 0],
            &[8, 2, 0, 4, 0, 4, 4, 1, 0],
            &[8, 2, 16, 0, 0, 4, 4, 1, 0],
            &[8, 2, 16, 4, 2, 4, 4, 1, 0],
            &[8, 2, 16, 4, 0, 5, 4, 1, 0],
            &[8, 2, 16, 4, 0, u64::MAX, 4, 1, 0],
            &[8, 2, 16, 4, 0, 4, 0, 1, 0],
            &[8, 2, 16, 4, 0, 4, 4, 0, 0],
            &[8, 2, 16, 4, 0, 4, 4, 3, 0],
            &[8, 2, 16, 4, 0, 4, 4, 1, 2],
            &[8, 2, 16, 4, 0, 4, 4, 1],
        ],
    );
    assert_eq!(
        ExpertProduct::class_exec(&[64, 6, 2048, 1408, 0, 0, 64, 64, 0]),
        Some(OpClass::Rounded)
    );
    // An expert's weight whose size does not fit in 64 bits.
    assert_eq!(
        ExpertProduct::out_len(&[1, 1, u64::MAX, 2, 0, 0, 1, 1, 0], &[u64::MAX, 1, 0]),
        None
    );
}

#[test]
fn sum() {
    sized::<ExpertSum>(&[8, 2048, 0], &[8, 8 * 2048], 2048);
    refused::<ExpertSum>(
        &[8, 16_384],
        &[
            &[0, 2048, 0],
            &[8, 0, 0],
            &[8, 2048, 2],
            &[8, 2048],
            &[8, 2048, 0, 0],
        ],
    );
    assert_eq!(ExpertSum::class_exec(&[8, 2048, 0]), Some(OpClass::Rounded));
}

/// The oracle (`tools/coral-oracle`) pins its rule for an operator to the digest of the operator's
/// meaning: no digest is empty, and no two operators share one.
#[test]
fn digests() {
    let all = [
        ExpertChoice::meaning_exec(),
        ExpertWeights::meaning_exec(),
        ExpertProduct::meaning_exec(),
        ExpertSum::meaning_exec(),
    ];
    for (i, a) in all.iter().enumerate() {
        assert_ne!(a, &[0; 32], "operator {i} has no digest");
        assert!(
            all[..i].iter().all(|b| a != b),
            "operator {i} shares a digest"
        );
    }
}

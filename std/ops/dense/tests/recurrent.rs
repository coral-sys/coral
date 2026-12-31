//! The words and lengths of the recurrent layers' operators: what each accepts, and what it
//! refuses. The sizes are Qwen3.6's: 8,192 channels over 4 inputs, and 16 key heads for 32 value
//! heads.
use coral_op_dense::recurrent::{conv::*, delta::*};
use coral_graph_ir::plugin::op::{OpClass, OpSpec};

const CONV: [u64; 3] = [8192, 3, 0];
const SHIFT: [u64; 2] = [8192, 3];
const DELTA: [u64; 6] = [16, 32, 128, 128, 1, 1_000_000];
const READ: [u64; 7] = [16, 32, 128, 128, 1, 1_000_000, 0];

/// `good` is accepted. It is refused with one word too few or too many, and with any of `bad`: a
/// word's index and its value.
fn words<O: OpSpec>(good: &[u64], bad: &[(usize, u64)]) {
    assert!(O::check(good).is_some(), "{good:?}");
    assert!(O::check(&good[1..]).is_none(), "one word too few");
    assert!(
        O::check(&[good, &[1]].concat()).is_none(),
        "one word too many"
    );
    for (i, value) in bad {
        let mut w = good.to_vec();
        w[*i] = *value;
        assert!(O::check(&w).is_none(), "word {i} as {value}");
    }
}

#[test]
fn refused_words() {
    words::<ConvStep>(&CONV, &[(0, 0), (1, 0), (2, 2)]);
    words::<ConvShift>(&SHIFT, &[(0, 0), (1, 0)]);
    // 24 value heads are not a multiple of 16 key heads, and 8 are fewer.
    let sizes = [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
        (1, 24),
        (1, 8),
    ];
    words::<GatedDelta>(&DELTA, &sizes);
    words::<GatedDeltaRead>(&READ, &sizes);
    words::<GatedDeltaRead>(&READ, &[(6, 2)]);
}

/// The result's length for inputs of the lengths `lens`; none for an input too many or too few, or
/// one element longer or shorter.
fn lengths<O: OpSpec>(words: &[u64], lens: &[u64], out: u64) {
    assert_eq!(O::out_len(words, lens), Some(out));
    assert_eq!(
        O::out_len(words, &[lens, &[1]].concat()),
        None,
        "one input too many"
    );
    assert_eq!(O::out_len(words, &lens[1..]), None, "one input too few");
    for i in 0..lens.len() {
        for wrong in [lens[i] - 1, lens[i] + 1] {
            let mut lens = lens.to_vec();
            lens[i] = wrong;
            assert_eq!(O::out_len(words, &lens), None, "input {i} has {wrong}");
        }
    }
}

#[test]
fn result_lengths() {
    lengths::<ConvStep>(&CONV, &[24_576, 8192, 32_768], 8192);
    lengths::<ConvShift>(&SHIFT, &[24_576, 8192], 24_576);
    lengths::<GatedDelta>(&DELTA, &[524_288, 8192, 32, 32, 32, 32], 524_288);
    lengths::<GatedDeltaRead>(&READ, &[524_288, 8192], 4096);
}

/// The shift is a copy, so its kernels must keep the bits; the others compute.
#[test]
fn only_the_shift_hands_its_inputs_on() {
    assert_eq!(ConvShift::class_exec(&SHIFT), Some(OpClass::Exact));
    let computes = |class, may_hand_on: bool| class == Some(OpClass::Rounded) && !may_hand_on;
    assert!(computes(
        ConvStep::class_exec(&CONV),
        ConvStep::may_hand_on(&CONV)
    ));
    assert!(computes(
        GatedDelta::class_exec(&DELTA),
        GatedDelta::may_hand_on(&DELTA)
    ));
    assert!(computes(
        GatedDeltaRead::class_exec(&READ),
        GatedDeltaRead::may_hand_on(&READ)
    ));
}

/// The oracle (`tools/coral-oracle`) pins its rule for an operator to the digest of the operator's
/// meaning, so no two operators may share one.
#[test]
fn meanings_are_distinct() {
    let all = [
        ConvStep::meaning_exec(),
        ConvShift::meaning_exec(),
        GatedDelta::meaning_exec(),
        GatedDeltaRead::meaning_exec(),
    ];
    for (i, a) in all.iter().enumerate() {
        assert!(
            all.iter().skip(i + 1).all(|b| a != b),
            "operator {i} and a later one"
        );
    }
}

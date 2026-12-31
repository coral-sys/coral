//! The words and lengths of the operators that Gemma 3 adds: what each accepts, and what it
//! refuses. The sizes are Gemma 3 27B's.
use coral_op_dense::{
    activation::GatedSilu, attention::Attend, attention_scaled::AttendScaled, gated::*,
    scale::Scale,
};
use coral_graph_ir::plugin::op::OpSpec;

const GATE: [u64; 2] = [10_752, 0];
const SCALE: [u64; 4] = [5376, 147, 2, 0];
/// Causal, over every key place.
const GLOBAL: [u64; 9] = [2, 32, 16, 128, 1, 0, 0, 0, 168];
/// The last 1,024 key places, with an input of marks that say which places are skipped.
const WINDOW: [u64; 9] = [2, 32, 16, 128, 2, 1024, 1, 0, 168];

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
    words::<GatedGeluTanh>(&GATE, &[(0, 0), (1, 2)]);
    // A fraction of equal words scales nothing.
    words::<Scale>(&SCALE, &[(0, 0), (1, 0), (2, 0), (1, 2), (3, 2)]);
    // A divisor of 128 is the head's size: that is `coral/attention`.
    let bad = [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (2, 7),
        (4, 3),
        (6, 2),
        (7, 2),
        (8, 0),
        (8, 128),
    ];
    words::<AttendScaled>(&GLOBAL, &bad);
    words::<AttendScaled>(&WINDOW, &bad);
    words::<AttendScaled>(&WINDOW, &[(5, 0)]);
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
    lengths::<GatedGeluTanh>(&GATE, &[10_752, 10_752], 10_752);
    lengths::<Scale>(&SCALE, &[5376], 5376);
    lengths::<AttendScaled>(&GLOBAL, &[8192, 4096, 4096], 8192);
    lengths::<AttendScaled>(&WINDOW, &[8192, 4096, 4096, 2], 8192);
}

/// The oracle (`tools/coral-oracle`) pins its rule for an operator to the digest of the operator's
/// meaning, so no operator may share the digest of the operator that it is derived from.
#[test]
fn meanings_are_distinct() {
    let all = [
        GatedSilu::meaning_exec(),
        GatedGeluTanh::meaning_exec(),
        Scale::meaning_exec(),
        Attend::meaning_exec(),
        AttendScaled::meaning_exec(),
    ];
    for (i, a) in all.iter().enumerate() {
        assert!(
            all.iter().skip(i + 1).all(|b| a != b),
            "operator {i} and a later one share a digest"
        );
    }
}

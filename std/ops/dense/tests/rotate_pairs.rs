//! The rotation by pairs of neighbours, its angles and YaRN's frequencies: the words that each
//! accepts and refuses, the lengths that the words give, and which of them say that they compute
//! instead of handing an input on.
use coral_op_dense::angles::{RopeCos, RopeSin, TurnCos, TurnSin, YarnFrequency};
use coral_op_dense::rotate::{Rotate, RotatePairs};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec};

/// DeepSeek-V2-Lite's: heads of 64, theta 10,000, factor 40, 32 and 1 turns of 4,096 positions, in
/// 32-bit floats.
const YARN: [u64; 7] = [64, 10_000, 40, 32, 1, 4096, 1];

fn refuses<O: OpSpec + Named>(good: &[u64], bad: &[&[u64]]) {
    assert!(
        O::check(good).is_some(),
        "{} refuses {good:?}",
        O::id_exec()
    );
    for w in bad {
        assert!(O::check(w).is_none(), "{} accepts {w:?}", O::id_exec());
    }
    assert!(
        O::check(&good[1..]).is_none(),
        "{} accepts one word too few",
        O::id_exec()
    );
    assert!(
        O::check(&[good, &[0]].concat()).is_none(),
        "{} accepts one word too many",
        O::id_exec()
    );
}

#[test]
fn words() {
    let bad: [&[u64]; 5] = [
        &[0, 16, 64, 0],
        &[1, 0, 64, 0],
        &[1, 16, 63, 0],
        &[1, 16, 0, 0],
        &[1, 16, 64, 2],
    ];
    refuses::<RotatePairs>(&[1, 16, 64, 0], &bad);
    refuses::<TurnCos>(&[1, 32, 0], &[&[0, 32, 0], &[1, 0, 0], &[1, 32, 2]]);
    refuses::<TurnSin>(&[8, 32, 1], &[&[0, 32, 0], &[1, 0, 0], &[1, 32, 2]]);
    refuses::<YarnFrequency>(&YARN, &[]);
    // One wrong value for each place, in the order of the words. The two for `beta_slow` are one
    // equal to `beta_fast` and 0.
    for (place, wrong) in [
        (0, 63),
        (1, 1),
        (2, 0),
        (3, 1),
        (4, 32),
        (4, 0),
        (5, 0),
        (6, 2),
    ] {
        let mut words = YARN;
        words[place] = wrong;
        assert!(YarnFrequency::check(&words).is_none(), "{words:?}");
    }
}

/// The length for inputs of the lengths that the words give, and none for an input too many, too
/// few, longer or shorter.
fn sized<O: OpSpec + Named>(words: &[u64], lens: &[u64], out: u64) {
    let id = O::id_exec();
    assert_eq!(O::out_len(words, lens), Some(out), "{id}");
    assert_eq!(
        O::out_len(words, &[lens, &[1]].concat()),
        None,
        "{id}: one input too many"
    );
    assert_eq!(
        O::out_len(words, &lens[1..]),
        None,
        "{id}: one input too few"
    );
    for i in 0..lens.len() {
        for wrong in [lens[i] - 1, lens[i] + 1] {
            let mut lens = lens.to_vec();
            lens[i] = wrong;
            assert_eq!(
                O::out_len(words, &lens),
                None,
                "{id}: input {i} has {wrong}"
            );
        }
    }
    assert_eq!(
        (O::class_exec(words), O::may_hand_on(words)),
        (Some(OpClass::Rounded), false),
        "{id} hands its inputs on"
    );
}

#[test]
fn lengths() {
    // Two places of DeepSeek-V2-Lite's queries, and of its keys: 32 angles a place.
    sized::<RotatePairs>(&[2, 16, 64, 0], &[2048, 64, 64], 2048);
    sized::<RotatePairs>(&[2, 1, 64, 0], &[128, 64, 64], 128);
    sized::<TurnCos>(&[2, 32, 0], &[2, 32], 64);
    sized::<TurnSin>(&[2, 32, 1], &[2, 32], 64);
    // Refused words give no length either: an odd head, an unknown format. Nor do words whose
    // length does not fit in 64 bits.
    assert_eq!(RotatePairs::out_len(&[2, 16, 63, 0], &[2016, 62, 62]), None);
    assert_eq!(RotatePairs::out_len(&[2, 16, 64, 2], &[2048, 64, 64]), None);
    assert_eq!(TurnCos::out_len(&[2, 32, 2], &[2, 32]), None);
    assert_eq!(TurnSin::out_len(&[2, 32, 2], &[2, 32]), None);
    assert_eq!(TurnCos::out_len(&[u64::MAX, 2, 0], &[u64::MAX, 2]), None);
    // A graph reads the frequencies from the file, so the operator promises no length. It does not
    // say that it computes, so its kernels are asked for the copy cases.
    assert_eq!(YarnFrequency::out_len(&YARN, &[]), None);
    assert!(YarnFrequency::may_hand_on(&YARN));
}

/// The oracle (`tools/coral-oracle`) pins its rule for an operator to the digest of the operator's
/// meaning, so no two operators may share one, least of all the two rotations.
#[test]
fn meanings_are_distinct() {
    let all = [
        Rotate::meaning_exec(),
        RotatePairs::meaning_exec(),
        RopeCos::meaning_exec(),
        RopeSin::meaning_exec(),
        TurnCos::meaning_exec(),
        TurnSin::meaning_exec(),
        YarnFrequency::meaning_exec(),
    ];
    for (i, a) in all.iter().enumerate() {
        assert!(
            all.iter().skip(i + 1).all(|b| a != b),
            "operators {i} and a later one share a digest"
        );
    }
}

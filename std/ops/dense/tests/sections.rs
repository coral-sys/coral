//! The words and lengths of `section-slice` and `section-concat`. The sizes are those of Qwen3.6's
//! recurrent row `[q | k | v]`: 2,048, 2,048 and 4,096 numbers, for two parts.
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::sections::{SectionConcat, SectionSlice};
use coral_graph_ir::plugin::op::{OpClass, OpSpec};

/// The second half of every section, for the three rows of a convolution's state.
const SLICE: [u64; 11] = [
    3, 8192, 2048, 1024, 1024, 2048, 1024, 1024, 4096, 2048, 2048,
];
const JOIN: [u64; 12] = [
    3, 8192, 2, 2048, 1024, 1024, 2048, 1024, 1024, 4096, 2048, 2048,
];

/// `good` is accepted. It is refused with one word too few or too many, and with any of `bad`: a
/// word's index and its value.
fn words<O: OpSpec>(good: &[u64], bad: &[(usize, u64)]) {
    assert!(O::check(good).is_some(), "{good:?}");
    assert!(
        O::check(&good[..good.len() - 1]).is_none(),
        "one word too few"
    );
    assert!(
        O::check(&[good, &[1]].concat()).is_none(),
        "one word too many"
    );
    assert!(O::check(&[]).is_none(), "no word");
    for (i, value) in bad {
        let mut w = good.to_vec();
        w[*i] = *value;
        assert!(O::check(&w).is_none(), "word {i} as {value}");
    }
}

/// **A row whose sections do not add up to its width is refused**, by either operator; so is a run
/// outside its section, and a join whose runs do not fill a section.
#[test]
fn refused_words() {
    let max = u64::MAX;
    words::<SectionSlice>(
        &SLICE,
        &[(1, 8191), (1, 8193), (2, 2047), (8, 4097), (8, max)],
    );
    words::<SectionSlice>(
        &SLICE,
        &[
            (0, 0),
            (3, 1025),
            (4, 0),
            (4, 1025),
            (4, 2049),
            (9, max),
            (10, max),
        ],
    );
    words::<SectionConcat>(&JOIN, &[(1, 8191), (1, 8193), (3, 2047), (9, 4097)]);
    words::<SectionConcat>(
        &JOIN,
        &[
            (0, 0),
            (2, 0),
            (2, 1),
            (2, 3),
            (2, max),
            (4, 1023),
            (5, 0),
            (11, max),
        ],
    );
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
    lengths::<SectionSlice>(&SLICE, &[24_576], 12_288);
    lengths::<SectionConcat>(&JOIN, &[12_288, 12_288], 24_576);
    // Parts of different size: a quarter and the rest.
    lengths::<SectionConcat>(&[1, 12, 2, 4, 1, 3, 8, 2, 6], &[3, 9], 12);
}

/// Both are copies, so their kernels must keep the bits.
#[test]
fn both_hand_their_inputs_on() {
    assert_eq!(
        [
            SectionSlice::class_exec(&SLICE),
            SectionConcat::class_exec(&JOIN)
        ],
        [Some(OpClass::Exact); 2]
    );
}

/// The oracle (`tools/coral-oracle`) pins its rule for an operator to the digest of the operator's
/// meaning, so no two copy operators may share one.
#[test]
fn meanings_are_distinct() {
    let all = [
        Slice::meaning_exec(),
        Concat::meaning_exec(),
        SectionSlice::meaning_exec(),
        SectionConcat::meaning_exec(),
    ];
    for (i, a) in all.iter().enumerate() {
        assert!(
            all.iter().skip(i + 1).all(|b| a != b),
            "operator {i} and a later one"
        );
    }
}

//! The executable check of each operator's attribute words: what it accepts, and what it refuses.
use coral_op_dense::{
    activation::*, angles::*, attention::*, copy::*, feed_token::*, first_largest::*, leaf::*,
    linear::*, lookup_rows::*, norm::*, norm_plus_one::*, rotate::*, sample::*,
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::OpSpec;

fn refuses<O: OpSpec + Named>(good: &[u64], bad: &[&[u64]]) {
    assert!(
        O::check(good).is_some(),
        "{} refuses {good:?}",
        O::id_exec()
    );
    for w in bad {
        assert!(O::check(w).is_none(), "{} accepts {w:?}", O::id_exec());
    }
    let short = good.split_last().map_or(good, |(_, rest)| rest);
    assert!(
        O::check(short).is_none(),
        "{} accepts one word too few",
        O::id_exec()
    );
}

#[test]
fn words() {
    for slot in [0, 1, 2, u64::MAX] {
        refuses::<ClientWord>(&[slot], &[&[slot, 0]]);
    }
    refuses::<Weight>(&[7, 4096], &[&[7, 0]]);
    refuses::<FeedToken>(&[128_256], &[&[0], &[MAX_VOCAB + 1], &[128_256, 1]]);
    refuses::<FirstLargest>(&[128_256], &[&[0], &[MAX_VOCAB + 1], &[128_256, 1]]);
    refuses::<Lookup>(
        &[1, 128_256, 4096],
        &[&[0, 128_256, 4096], &[1, 128_256, 0]],
    );
    refuses::<LookupRows>(
        &[1, 131_104, 5376, 131_104],
        &[
            &[0, 131_104, 5376, 0],
            &[1, 131_104, 0, 0],
            &[1, 131_104, 5376],
        ],
    );
    refuses::<Slice>(
        &[4096, 14_336, 7168, 7168],
        &[
            &[4096, 14_336, 7169, 7168],
            &[1, 4, u64::MAX, 2],
            &[1, 4, 0, 0],
        ],
    );
    refuses::<RepeatSlice>(
        &[128, 64, 64, 2],
        &[
            &[128, 65, 64, 2],
            &[128, 64, 0, 2],
            &[128, 64, 64, 0],
            &[4, u64::MAX, 2, 1],
        ],
    );
    refuses::<Matmul>(
        &[1, 4096, 4096, 0],
        &[&[1, 4096, 4096, 2], &[1, 0, 4096, 0], &[1, 4096, 0, 0]],
    );
    refuses::<Add>(&[4096, 2, 0], &[&[4096, 0, 0], &[4096, 2, 2]]);
    refuses::<RmsNorm>(
        &[1, 4096, 1, 100_000, 0],
        &[
            &[1, 4096, 0, 100_000, 0],
            &[1, 4096, 1, 0, 0],
            &[1, 4096, 1, 100_000, 7],
        ],
    );
    refuses::<RmsNormPlusOne>(
        &[1, 5376, 1, 1_000_000, 0],
        &[
            &[1, 5376, 0, 1_000_000, 0],
            &[1, 5376, 1, 0, 0],
            &[1, 5376, 1, 1_000_000, 7],
            &[1, 5376, 1, 1_000_000, 0, 1],
        ],
    );
    refuses::<Rotate>(
        &[1, 32, 128, 0],
        &[&[1, 32, 127, 0], &[1, 32, 0, 0], &[1, 32, 128, 2]],
    );
    refuses::<GatedSilu>(&[14_336, 0], &[&[0, 0], &[14_336, 2]]);
    let stretched = [1, 128, 500_000, 1, 8, 1, 4, 8192, 0];
    let plain = [4, 128, 10_000, 0, 0, 0, 0, 0, 1];
    let bad: [&[u64]; 5] = [
        &[1, 128, 500_000, 2, 8, 1, 4, 8192, 0],
        &[1, 128, 500_000, 1, 8, 4, 4, 8192, 0],
        &[1, 127, 500_000, 1, 8, 1, 4, 8192, 0],
        &[1, 128, 500_000, 0, 8, 1, 4, 8192, 0],
        &[1, 128, 500_000, 1, 8, 1, 4, 8192, 2],
    ];
    refuses::<RopeCos>(&stretched, &bad);
    refuses::<RopeSin>(&plain, &bad);
    let bad: [&[u64]; 6] = [
        &[1, 32, 0, 128, 1, 0, 0, 0],
        &[1, 32, 7, 128, 1, 0, 0, 0],
        &[1, 32, 8, 128, 3, 0, 0, 0],
        &[1, 32, 8, 128, 2, 0, 0, 0],
        &[1, 32, 8, 128, 1, 9, 0, 0],
        &[1, 32, 8, 128, 1, 0, 2, 0],
    ];
    refuses::<Attend>(&[1, 32, 8, 128, 1, 0, 0, 0], &bad);
    refuses::<Attend>(&[32, 32, 8, 128, 2, 4096, 1, 1], &bad);
    assert!(Concat::check(&[1, 64_128, 64_128]).is_some());
    assert!(Concat::check(&[1]).is_none() && Concat::check(&[0, 1]).is_none());
}

/// The digest stands for what an operator means, so no two operators may share one.
#[test]
fn meanings_are_distinct() {
    let all = [
        ClientWord::meaning_exec(),
        Weight::meaning_exec(),
        Lookup::meaning_exec(),
        LookupRows::meaning_exec(),
        Slice::meaning_exec(),
        RepeatSlice::meaning_exec(),
        Concat::meaning_exec(),
        Matmul::meaning_exec(),
        Add::meaning_exec(),
        RmsNorm::meaning_exec(),
        RmsNormPlusOne::meaning_exec(),
        Rotate::meaning_exec(),
        GatedSilu::meaning_exec(),
        RopeCos::meaning_exec(),
        RopeSin::meaning_exec(),
        Attend::meaning_exec(),
        Sample::meaning_exec(),
        FeedToken::meaning_exec(),
        FirstLargest::meaning_exec(),
    ];
    for (i, a) in all.iter().enumerate() {
        assert!(
            all.iter().skip(i + 1).all(|b| a != b),
            "operators {i} and a later one share a digest"
        );
    }
}

/// The length of a result comes from the words, for inputs of the lengths that the words give.
/// Refused: one input too many or too few, and any input that is one element longer or shorter.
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
}

#[test]
fn lengths() {
    sized::<Lookup>(&[2, 128_256, 4096], &[2, 128_256 * 4096], 8192);
    sized::<LookupRows>(&[1, 131_104, 5376, 131_104], &[1, 131_104 * 5376], 5376);
    sized::<FeedToken>(&[128_256], &[1, 1], 1);
    sized::<FirstLargest>(&[248_320], &[248_320], 1);
    sized::<Slice>(&[4096, 14_336, 0, 7168], &[4096 * 14_336], 4096 * 7168);
    sized::<RepeatSlice>(&[128, 64, 64, 2], &[128], 128);
    sized::<Concat>(&[3, 1, 2], &[3, 6], 9);
    sized::<Matmul>(&[2, 14_336, 4096, 0], &[8192, 14_336 * 4096], 28_672);
    sized::<Add>(&[4096, 2, 0], &[4096, 4096], 4096);
    sized::<Add>(&[4096, 3, 0], &[4096, 4096, 4096], 4096);
    sized::<RmsNorm>(&[2, 4096, 1, 100_000, 0], &[8192, 4096], 8192);
    sized::<RmsNormPlusOne>(&[2, 128, 1, 1_000_000, 0], &[256, 128], 256);
    sized::<Rotate>(&[2, 8, 128, 0], &[2048, 256, 256], 2048);
    sized::<GatedSilu>(&[14_336, 0], &[14_336, 14_336], 14_336);
    // A step of two places over a whole prefix, with Llama's sizes, and one with a window and
    // marks.
    sized::<Attend>(&[2, 32, 8, 128, 1, 0, 0, 0], &[8192, 2048, 2048], 8192);
    sized::<Attend>(&[2, 4, 4, 8, 2, 16, 1, 0], &[64, 64, 64, 2], 64);
    // These two operators state no length, so a graph reads the angles from a table instead.
    assert_eq!(
        RopeCos::out_len(&[4, 128, 10_000, 0, 0, 0, 0, 0, 1], &[4]),
        None
    );
    assert_eq!(
        RopeSin::out_len(&[4, 128, 10_000, 0, 0, 0, 0, 0, 1], &[4]),
        None
    );
}

/// A length that does not fit in 64 bits is refused, in the result and in an input.
#[test]
fn lengths_that_do_not_fit() {
    // A window of no place sees nothing.
    assert_eq!(
        Attend::out_len(&[2, 4, 4, 8, 2, 0, 0, 0], &[64, 64, 64]),
        None
    );
    assert_eq!(Concat::out_len(&[1, u64::MAX, 1], &[u64::MAX, 1]), None);
    assert_eq!(Matmul::out_len(&[u64::MAX, 2, 1, 0], &[u64::MAX, 2]), None);
    assert_eq!(
        Matmul::out_len(&[1, 1, u64::MAX, 0], &[u64::MAX, u64::MAX]),
        Some(1)
    );
    assert_eq!(
        Matmul::out_len(&[1, 2, u64::MAX, 0], &[u64::MAX, u64::MAX]),
        None
    );
}

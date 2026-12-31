//! The words and lengths of latent attention: what it accepts, and what it refuses. The sizes are
//! DeepSeek-V2-Lite's.
use coral_op_dense::{attention::Attend, mla::AttendLatent};
use coral_graph_ir::plugin::op::OpSpec;

/// Two places, 16 heads of 128 and 64, latents of 512, values of 128, the gain as a fraction, bf16.
const LITE: [u64; 9] = [2, 16, 128, 64, 512, 128, 1_419_538_855_528_081, 1 << 50, 0];

/// The lengths of the inputs: the queries in two parts, the weight, one member of latents and one
/// of keys.
const LENS: [u64; 5] = [4096, 2048, 16 * 256 * 512, 1024, 128];

/// `LITE` with word `i` as `value`.
fn with(i: usize, value: u64) -> [u64; 9] {
    let mut w = LITE;
    w[i] = value;
    w
}

/// One word too few or too many, a size or a part of the gain that is 0, and a format that does not
/// exist.
#[test]
fn refused_words() {
    assert!(AttendLatent::check(&LITE).is_some() && AttendLatent::check(&with(8, 1)).is_some());
    let wrong = (0..8).map(|i| with(i, 0)).chain([with(8, 2)]);
    for w in wrong
        .map(|w| w.to_vec())
        .chain([LITE[..8].to_vec(), [&LITE[..], &[0]].concat()])
    {
        assert!(AttendLatent::check(&w).is_none(), "{w:?}");
        assert_eq!(AttendLatent::out_len(&w, &LENS), None, "{w:?}");
    }
}

/// A result row holds every head's value; an input too many or too few, or one element longer or
/// shorter, has no length.
#[test]
fn result_length() {
    let out = |lens: &[u64]| AttendLatent::out_len(&LITE, lens);
    assert_eq!(out(&LENS), Some(4096));
    // Values larger than the parts of the key: the result's length follows the value.
    assert_eq!(
        AttendLatent::out_len(&with(5, 256), &[4096, 2048, 16 * 384 * 512, 1024, 128]),
        Some(8192)
    );
    assert_eq!(out(&[&LENS[..], &[1]].concat()), None, "one input too many");
    assert_eq!(out(&LENS[..4]), None, "one input too few");
    for i in 0..LENS.len() {
        for wrong in [LENS[i] - 1, LENS[i] + 1] {
            let mut lens = LENS;
            lens[i] = wrong;
            assert_eq!(out(&lens), None, "input {i} has {wrong}");
        }
    }
    // One head's rows of the weight whose size does not fit in 64 bits.
    assert_eq!(
        AttendLatent::out_len(&[1, 1, u64::MAX, 1, 1, 1, 1, 1, 0], &[u64::MAX, 1, 0, 1, 1]),
        None
    );
}

/// It shares no digest with `coral/attention`.
#[test]
fn it_has_a_digest_of_its_own() {
    assert_ne!(AttendLatent::meaning_exec(), Attend::meaning_exec());
}

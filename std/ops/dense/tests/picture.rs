//! The words and lengths of the operators that an image encoder adds. The sizes are Gemma 3's.
use coral_op_dense::{
    affine::AffineMap, attention::Attend, attention_rows::AttendRows, gated::GatedGeluTanh,
    gelu::GeluTanh, layer_norm::LayerNorm, lookup_or_auxiliary::LookupOrAuxiliary,
    mean_rows::MeanRows,
};
use coral_op_dense::{norm::RmsNorm, scale::Scale, swap_axes::SwapAxes};
use coral_graph_ir::plugin::op::OpSpec;

/// The bytes of an image of 3 x 896 x 896 as numbers from -1 to 1.
const PIXELS: [u64; 5] = [2_408_448, 2, 255, 255, 0];
/// Its patches, one row each.
const PATCHES: [u64; 4] = [64, 42, 64, 14];
const NORM: [u64; 5] = [4096, 1152, 1, 1_000_000, 0];
const GELU: [u64; 2] = [4096 * 4304, 0];
/// Queries from half of the image's rows, each over all of the rows, with 16 heads of 72.
const HALF: [u64; 6] = [2048, 4096, 16, 16, 72, 0];
/// Means over blocks of 4 x 4 patches.
const MEAN: [u64; 4] = [256, 16, 1152, 0];
/// The embedding table with the factor 147 / 2, and the 256 rows of an image.
const FIRST: [u64; 6] = [262_208, 5376, 147, 2, 256, 0];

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
    // With an offset of 0 it would be `coral/scale`.
    words::<AffineMap>(&PIXELS, &[(0, 0), (1, 0), (2, 0), (3, 0), (4, 2)]);
    words::<SwapAxes>(&PATCHES, &[(0, 0), (1, 0), (2, 0), (3, 0)]);
    words::<LayerNorm>(&NORM, &[(0, 0), (1, 0), (2, 0), (3, 0), (4, 2)]);
    words::<GeluTanh>(&GELU, &[(0, 0), (1, 2)]);
    words::<MeanRows>(&MEAN, &[(0, 0), (1, 0), (2, 0), (3, 2)]);
    // The last two: 5 key heads do not divide 16 heads, and there is no format 2.
    words::<AttendRows>(
        &HALF,
        &[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (3, 5), (5, 2)],
    );
    words::<LookupOrAuxiliary>(&FIRST, &[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 2)]);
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
    lengths::<AffineMap>(&PIXELS, &[2_408_448], 2_408_448);
    lengths::<SwapAxes>(&PATCHES, &[2_408_448], 2_408_448);
    lengths::<LayerNorm>(&NORM, &[4096 * 1152, 1152, 1152], 4096 * 1152);
    lengths::<GeluTanh>(&GELU, &[4096 * 4304], 4096 * 4304);
    lengths::<MeanRows>(&MEAN, &[4096 * 1152], 256 * 1152);
    lengths::<LookupOrAuxiliary>(&FIRST, &[1, 262_208 * 5376, 256 * 5376], 5376);
    lengths::<AttendRows>(&HALF, &[2048 * 1152, 4096 * 1152, 4096 * 1152], 2048 * 1152);
    assert_eq!(
        AttendRows::out_len(&[1, 0, 16, 16, 72, 0], &[1152, 0, 0]),
        None,
        "no key place"
    );
    // Lengths that do not fit in 64 bits.
    assert_eq!(SwapAxes::out_len(&[u64::MAX, 2, 1, 1], &[u64::MAX]), None);
    assert_eq!(MeanRows::out_len(&[u64::MAX, 2, 1, 0], &[u64::MAX]), None);
}

/// The oracle (`tools/coral-oracle`) pins its rule for an operator to the digest of the operator's
/// meaning, so no operator may share the digest of a similar one.
#[test]
fn meanings_are_distinct() {
    let all = [
        AffineMap::meaning_exec(),
        Scale::meaning_exec(),
        SwapAxes::meaning_exec(),
        LayerNorm::meaning_exec(),
        RmsNorm::meaning_exec(),
        GeluTanh::meaning_exec(),
        GatedGeluTanh::meaning_exec(),
        MeanRows::meaning_exec(),
        LookupOrAuxiliary::meaning_exec(),
        Attend::meaning_exec(),
        AttendRows::meaning_exec(),
    ];
    for (i, a) in all.iter().enumerate() {
        assert!(
            all.iter().skip(i + 1).all(|b| a != b),
            "operator {i} and a later one share a digest"
        );
    }
}

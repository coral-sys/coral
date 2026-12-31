use super::*;

/// Each type reads back what it stores, rounds to nearest even, and an integer has no ulp. A byte
/// of the powers of two has no 1.5.
#[test]
fn each_type_stores_and_reads_back() {
    for e in ALL {
        let x = match e {
            Elem::PowerOfTwo => 0.25,
            _ if e.is_integer() => 7.0,
            _ => 1.5,
        };
        let b = e.encode(x);
        assert_eq!(b.len(), e.bytes(), "{}: width", e.name());
        assert_eq!(e.get(&b, 0), Some(x), "{}: round trip", e.name());
        assert_eq!(Elem::from_name(e.name()), Some(e), "{}: name", e.name());
    }
    assert_eq!(Elem::Bf16.ulp(1.0), 2f64.powi(-7));
    assert_eq!(Elem::F16.ulp(1.0), 2f64.powi(-10));
    assert_eq!(Elem::F32.ulp(1.0), 2f64.powi(-23));
    assert_eq!(Elem::E4m3.ulp(1.0), 2f64.powi(-3));
    assert_eq!(
        Elem::E4m3.ulp(0.001),
        2f64.powi(-9),
        "below the smallest e4m3 normal the step is 2^-9"
    );
    assert_eq!(Elem::I32.ulp(1e6), 0.0);
    // Ties to even: 1 + 2^-8 sits between bf16 1 and 1 + 2^-7 and rounds to the even one (1).
    assert_eq!(Elem::Bf16.round(1.0 + 2f64.powi(-8)), 1.0);
    assert_eq!(
        Elem::Bf16.round(1.0 + 3.0 * 2f64.powi(-8)),
        1.0 + 2.0 * 2f64.powi(-7)
    );
}

/// **A buffer's values are those of its elements one by one**, bit for bit: every bf16 code, `f32`s
/// of each exponent and sign, and the formats without a loop of their own; a last element cut short
/// is left out.
#[test]
fn a_buffers_values_are_its_elements() {
    let codes: Vec<u8> = (0..=u16::MAX)
        .flat_map(u16::to_le_bytes)
        .chain([1])
        .collect();
    let floats: Vec<u8> = (0..=u16::MAX)
        .flat_map(|h| (u32::from(h) << 16 | 0x2B67).to_le_bytes())
        .chain([1, 2, 3])
        .collect();
    // A short run too: FP8's has no table made for it.
    let short: Vec<u8> = (1..=u8::MAX).collect();
    for (e, bytes) in ALL
        .into_iter()
        .flat_map(|e| [(e, &codes), (e, &floats), (e, &short)])
    {
        let one_by_one: Vec<u64> = (0..bytes.len() / e.bytes())
            .filter_map(|i| e.get(bytes, i))
            .map(f64::to_bits)
            .collect();
        assert_eq!(one_by_one.len(), bytes.len() / e.bytes(), "{}", e.name());
        assert!(
            e.values(bytes).into_iter().map(f64::to_bits).eq(one_by_one),
            "{}",
            e.name()
        );
    }
}

/// **More elements than one thread decodes are those that one thread gives, each in its place**: in
/// every format of a weight, with a last piece shorter than the others and bytes after the last
/// element.
#[test]
fn the_values_of_a_long_run_stand_in_their_places() {
    let n = 5 * A_PIECE + 7;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let bytes: Vec<u8> = std::iter::repeat_with(|| {
        state = state
            .wrapping_mul(0x5851_F42D_4C95_7F2D)
            .wrapping_add(0x1405_7B7E_F767_814F);
        (state >> 56) as u8
    })
    .take(4 * n + 3)
    .collect();
    for e in [Elem::Bf16, Elem::F32, Elem::Bf16InF32, Elem::E4m3] {
        let b = &bytes[..n * e.bytes() + e.bytes() - 1];
        let one_by_one = (0..n).map(|i| e.get(b, i).expect("an element").to_bits());
        let values = e.values(b);
        assert_eq!(values.len(), n, "{}", e.name());
        assert!(
            values.into_iter().map(f64::to_bits).eq(one_by_one),
            "{}",
            e.name()
        );
    }
}

/// The number of `f64` next below `x > 0`.
fn below(x: f64) -> f64 {
    f64::from_bits(x.to_bits() - 1)
}

/// **At every power of two of a type the unit is the binade's own, and one step of `f64` below it
/// the unit of the binade below**: half as large, but at the smallest normal number, below which
/// the unit stays. The floor of `log2` gives the larger one there.
#[test]
fn the_unit_changes_at_each_power_of_two_and_not_before() {
    // The type, its fraction bits, the exponents of its smallest normal and its largest finite
    // number.
    let types = [
        (Elem::Bf16, 7, -126, 127),
        (Elem::Bf16InF32, 7, -126, 127),
        (Elem::F32, 23, -126, 127),
        (Elem::F16, 10, -14, 15),
        (Elem::E4m3, 3, -6, 8),
    ];
    let mut rounded_up = 0;
    for (elem, bits, least, most) in types {
        for e in least..=most {
            let at = 2f64.powi(e);
            let unit = |x: f64| (elem.ulp(x), elem.ulp(-x));
            let (own, lower) = (2f64.powi(e - bits), 2f64.powi((e - 1).max(least) - bits));
            assert_eq!(unit(at), (own, own), "{} at 2^{e}", elem.name());
            assert_eq!(
                unit(below(at)),
                (lower, lower),
                "{} one step below 2^{e}",
                elem.name()
            );
            // The type's own number next below.
            assert_eq!(
                unit(at - lower),
                (lower, lower),
                "{} its own step below 2^{e}",
                elem.name()
            );
            rounded_up += usize::from(below(at).log2().floor() == f64::from(e));
        }
        // Past the type's largest number too: an exact result may lie there.
        for e in least..=1023 {
            let last = f64::from_bits(2f64.powi(e).to_bits() | ((1 << 52) - 1));
            assert_eq!(
                (elem.ulp(2f64.powi(e)), elem.ulp(last)),
                (2f64.powi(e - bits), 2f64.powi(e - bits)),
                "2^{e}"
            );
        }
        assert_eq!(
            elem.ulp(0.0),
            2f64.powi(least - bits),
            "{} at 0",
            elem.name()
        );
        assert_eq!(
            elem.ulp(f64::INFINITY),
            f64::INFINITY,
            "{} at an infinity",
            elem.name()
        );
    }
    assert!(
        rounded_up > 500,
        "the logarithm rounds up at {rounded_up} of them: the case that this test is for"
    );
}

/// The FP8 E4M3 codec: saturation at 448, NaN at 0x7f, subnormal steps of 2^-9, every finite code
/// round-trips.
#[test]
fn e4m3_codec_is_exact_on_its_codes() {
    assert_eq!(
        e4m3_bits(1000.0),
        0x7e,
        "saturates to the largest finite code (448)"
    );
    assert_eq!(e4m3_val(0x7e), 448.0);
    assert!(e4m3_val(0x7f).is_nan() && e4m3_val(0xff).is_nan());
    assert_eq!(e4m3_val(0x01), 2f32.powi(-9));
    for c in 0u8..=0xfe {
        if c & 0x7f == 0x7f {
            continue;
        }
        let v = e4m3_val(c);
        assert_eq!(
            e4m3_bits(v),
            if v == 0.0 { c & 0x80 } else { c },
            "code {c:#04x}"
        );
    }
}

/// The half codec on its edges: overflow to infinity, the subnormal step, a carry into the next
/// binade.
#[test]
fn f16_codec_edges() {
    assert_eq!(f16_val(f16_bits(65504.0)), 65504.0);
    assert_eq!(f16_val(f16_bits(65520.0)), f32::INFINITY);
    assert_eq!(f16_val(f16_bits(2f32.powi(-24))), 2f32.powi(-24));
    assert_eq!(
        f16_val(f16_bits(2.0 - 2f32.powi(-12))),
        2.0,
        "rounds up into the next binade"
    );
    assert!(f16_val(f16_bits(f32::NAN)).is_nan());
}

/// Negative controls: a NaN never passes `within`, an unknown format names no type, and a read past
/// the bytes is refused rather than read as zero.
#[test]
fn negative_controls_nan_unknown_format_and_short_bytes() {
    assert!(within(1.0, 1.0) && !within(1.0 + 1e-12, 1.0));
    assert!(
        !within(f64::NAN, 1.0) && !within(0.0, f64::NAN),
        "a NaN error or allowance never passes"
    );
    assert_eq!(Elem::from_fmt("fp8e4m3"), Some(Elem::E4m3));
    assert_eq!(
        Elem::from_fmt("fp8e5m2"),
        None,
        "another FP8 format has no type here"
    );
    assert_eq!(Elem::from_fmt("bf16x"), None);
    assert_eq!(Elem::Bf16.get(&[0x80], 0), None, "one byte is no bf16");
    let mut b = vec![0u8; 2];
    assert!(
        !Elem::Bf16.store(&mut b, 1, 1.0),
        "a store past the bytes is refused"
    );
}

/// A plan codec row maps the tensor codec plugins' ids to their stored types, words empty; any
/// other id (a bare format name, an unregistered `coral/` id) or any words are refused.
#[test]
fn a_codec_row_names_its_stored_type() {
    let ids = [
        ("coral/bf16", Elem::Bf16),
        ("coral/f32", Elem::F32),
        ("coral/i32", Elem::I32),
        ("coral/i64", Elem::I64),
        ("coral/u32", Elem::U32),
        ("coral/u64", Elem::U64),
        ("coral/u8", Elem::U8),
    ];
    for (id, e) in ids {
        assert_eq!(Elem::of_codec(id, &[]), Ok(e), "{id}");
        assert!(Elem::of_codec(id, &[1]).is_err(), "{id} takes no words");
    }
    for id in [
        "bf16",
        "f32",
        "coral/f16",
        "coral/e4m3",
        "coral/bfloat16",
        "",
        "coral/",
    ] {
        assert!(Elem::of_codec(id, &[]).is_err(), "{id:?} is refused");
    }
}

/// A u64 is eight little-endian bytes, exact, with ulp 0.
#[test]
fn a_u64_is_eight_exact_bytes() {
    let v = (1u64 << 40) + 7;
    let b = Elem::U64.encode(v as f64);
    assert_eq!(b, v.to_le_bytes().to_vec());
    assert_eq!(Elem::U64.get(&b, 0), Some(v as f64));
    assert_eq!(Elem::U64.get(&b[..7], 0), None, "seven bytes are no u64");
    assert!(Elem::U64.is_integer() && Elem::U64.ulp(1e9) == 0.0);
    assert_eq!(Elem::from_name("u64"), Some(Elem::U64));
}

/// The code nearest to `x`, found by halving with each value worked out anew.
fn e4m3_by_halves(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let (sign, a) = (if x.is_sign_negative() { 0x80 } else { 0 }, x.abs());
    if a >= E4M3_MAX {
        return sign | 0x7e;
    }
    let (mut lo, mut hi) = (0u8, 0x7eu8);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if e4m3_val(mid) <= a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (vl, vh) = (e4m3_val(lo), e4m3_val(hi));
    sign | if a - vl < vh - a || (a - vl == vh - a && lo % 2 == 0) {
        lo
    } else {
        hi
    }
}

/// The table gives the code that halving gives: at each code, at the middle of each two and right
/// beside both, and at every 1,021st f32 there is.
#[test]
fn the_table_of_e4m3_gives_what_halving_gives() {
    let same = |x: f32| {
        assert_eq!(
            e4m3_bits(x),
            e4m3_by_halves(x),
            "{x:e}, {:#010x}",
            x.to_bits()
        )
    };
    for c in 0..0x7eu8 {
        let (v, next) = (e4m3_val(c), e4m3_val(c + 1));
        for at in [v, v + (next - v) / 2.0, next] {
            for bits in at.to_bits().saturating_sub(2)..=at.to_bits() + 2 {
                same(f32::from_bits(bits));
                same(-f32::from_bits(bits));
            }
        }
    }
    (0..=u32::MAX)
        .step_by(1021)
        .for_each(|bits| same(f32::from_bits(bits)));
    [f32::NAN, f32::INFINITY, -f32::INFINITY, 0.0, -0.0]
        .into_iter()
        .for_each(same);
}

/// A list is stored as its numbers one by one, also where several threads share it.
#[test]
fn a_list_is_stored_as_its_numbers_are() {
    for elem in ALL {
        for n in [0, 1, 5, 3 << 18] {
            let x: Vec<f64> = (0..n)
                .map(|i| (i % 4001) as f64 * 0.37 - if elem.is_integer() { 0.0 } else { 700.0 })
                .collect();
            let by_one: Vec<u8> = x.iter().flat_map(|x| elem.encode(*x)).collect();
            assert!(
                elem.stored(&x) == by_one,
                "{} numbers of {}",
                n,
                elem.name()
            );
        }
    }
}

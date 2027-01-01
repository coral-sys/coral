//! The rotary table of the served model: every entry is its exact value, rounded, and a changed one
//! is refused.
use coral_plan_schema::rope::{
    check_rope_table, check_yarn_frequencies, check_yarn_rope_table, made_yarn_table, rope_table,
    yarn_frequencies, yarn_rope_table, TableError,
};

/// 131,072 positions, heads of 128, theta 500,000, stretched by 8 between 1 and 4 turns of 8,192
/// positions.
const SERVED: [u64; 9] = [131_072, 128, 500_000, 1, 8, 1, 4, 8192, 0];
const SMALL: [u64; 9] = [16, 8, 10_000, 0, 0, 0, 0, 0, 0];

#[test]
fn every_entry_of_the_served_table() -> Result<(), TableError> {
    let t = rope_table(&SERVED)?;
    assert_eq!(
        (t.positions, t.dim, t.entries.len()),
        (131_072, 128, 131_072 * 128)
    );
    let worst = check_rope_table(&SERVED, &t)?;
    assert!(
        (0.499..=0.501).contains(&worst),
        "the worst entry is {worst} units from its exact value"
    );
    Ok(())
}

/// Position 0 is no turn, and position 1 turns by the frequencies 1, 0.1, 0.01 and 0.001.
#[test]
fn known_entries() -> Result<(), TableError> {
    let t = rope_table(&SMALL)?;
    let at = |p: usize, i: usize| t.entries.get(p * 8 + i).map(|&w| f32::from_bits(w << 16));
    for i in 0..4 {
        assert_eq!((at(0, i), at(0, i + 4)), (Some(1.0), Some(0.0)));
    }
    assert_eq!(
        (at(1, 0), at(1, 4)),
        (Some(0.539_062_5), Some(0.839_843_75))
    );
    assert_eq!(at(1, 5), Some(0.099_609_375));
    Ok(())
}

/// Changing the last bit of any entry after position 0 is found, and the entry named. So is one
/// that is no number.
#[test]
fn one_changed_entry_is_refused() -> Result<(), TableError> {
    let t = rope_table(&SMALL)?;
    for at in 8..t.entries.len() {
        for change in [|w: u32| w ^ 1, |_: u32| 0x7fc0] {
            let mut bad = t.clone();
            if let Some(entry) = bad.entries.get_mut(at) {
                *entry = change(*entry);
            }
            let refused = check_rope_table(&SMALL, &bad);
            assert!(
                matches!(refused, Err(TableError::Entry { position, element, .. }) if (position, element) == (at / 8, at % 8)),
                "entry {at} changed: {refused:?}"
            );
        }
    }
    Ok(())
}

/// The table of another rule, one with the halves swapped, a missing entry, and words that name no
/// rule are refused.
#[test]
fn another_table_is_refused() -> Result<(), TableError> {
    let (plain, stretched) = (
        [4096, 128, 500_000, 0, 0, 0, 0, 0, 0],
        [4096, 128, 500_000, 1, 8, 1, 4, 8192, 0],
    );
    let other = check_rope_table(&stretched, &rope_table(&plain)?);
    assert!(matches!(other, Err(TableError::Entry { .. })), "{other:?}");
    let mut swapped = rope_table(&SMALL)?;
    swapped
        .entries
        .chunks_exact_mut(8)
        .for_each(|r| r.rotate_left(4));
    assert!(matches!(
        check_rope_table(&SMALL, &swapped),
        Err(TableError::Entry {
            position: 0,
            element: 0,
            ..
        })
    ));
    let mut short = rope_table(&SMALL)?;
    short.entries.pop();
    assert_eq!(check_rope_table(&SMALL, &short), Err(TableError::Size));
    assert_eq!(
        rope_table(&[16, 7, 10_000, 0, 0, 0, 0, 0, 0]),
        Err(TableError::Words)
    );
    assert_eq!(
        rope_table(&[16, 8, 10_000, 0, 0, 0, 0, 0, 2]),
        Err(TableError::Words)
    );
    Ok(())
}

/// The table of a 32-bit float model: the same angles as the 16-bit one, each entry the nearest
/// 32-bit float.
const SMALL_F32: [u64; 9] = [16, 8, 10_000, 0, 0, 0, 0, 0, 1];

/// Position 1's entries are the 32-bit floats nearest its cosines and sines; the whole table is
/// within half a unit.
#[test]
fn a_32_bit_table_holds_the_nearest_floats() -> Result<(), TableError> {
    let t = rope_table(&SMALL_F32)?;
    assert_eq!(
        (t.positions, t.dim, t.format, t.entries.len()),
        (16, 8, 1, 128)
    );
    let at = |p: usize, i: usize| t.entries.get(p * 8 + i).map(|&w| f32::from_bits(w));
    assert_eq!((at(0, 0), at(0, 4)), (Some(1.0), Some(0.0)));
    assert_eq!(
        (at(1, 0), at(1, 4)),
        (Some(1f64.cos() as f32), Some(1f64.sin() as f32))
    );
    assert_eq!(at(1, 7), Some(0.001f64.sin() as f32));
    let worst = check_rope_table(&SMALL_F32, &t)?;
    assert!(
        worst <= 0.5 + 1e-6,
        "the worst entry is {worst} units from its exact value"
    );
    Ok(())
}

/// Two units changed in any 32-bit entry of size `2^-6` or more, and any entry made no number, is
/// found at its place; a 16-bit table is refused for the 32-bit words and the other way round. (One
/// unit can stay within the check's allowance of half a unit plus `2^-30`, as its doc says.)
#[test]
fn a_changed_32_bit_entry_or_the_other_format_is_refused() -> Result<(), TableError> {
    let t = rope_table(&SMALL_F32)?;
    let mut found = 0;
    for at in 8..t.entries.len() {
        let held = t.entries.get(at).map_or(0.0, |&w| f32::from_bits(w).abs());
        for change in [|w: u32| w ^ 2, |_: u32| 0x7fc0_0000] {
            let mut bad = t.clone();
            if let Some(entry) = bad.entries.get_mut(at) {
                *entry = change(*entry);
            }
            if held < 1.0 / 64.0 && change(0) == 2 {
                continue;
            }
            let refused = check_rope_table(&SMALL_F32, &bad);
            assert!(
                matches!(refused, Err(TableError::Entry { position, element, .. }) if (position, element) == (at / 8, at % 8)),
                "entry {at} changed: {refused:?}"
            );
            found += 1;
        }
    }
    assert!(found > 200, "only {found} changes were tried");
    assert_eq!(
        check_rope_table(&SMALL_F32, &rope_table(&SMALL)?),
        Err(TableError::Size)
    );
    assert_eq!(check_rope_table(&SMALL, &t), Err(TableError::Size));
    Ok(())
}

/// The served size in 32-bit float (131,072 positions, heads of 128, Llama's stretch) passes. Its
/// returned number is not compared: for 32-bit tables it measures the check's own error at the
/// smallest entries, not the table.
#[test]
fn the_served_size_in_32_bit_float_passes() -> Result<(), TableError> {
    let words = [131_072, 128, 500_000, 1, 8, 1, 4, 8192, 1];
    let t = rope_table(&words)?;
    assert_eq!((t.format, t.entries.len()), (1, 131_072 * 128));
    check_rope_table(&words, &t).map(|_| ())
}

/// A table built by hand with a format word other than 0 or 1 has no bytes.
#[test]
fn an_unknown_format_has_no_bytes() -> Result<(), TableError> {
    let mut t = rope_table(&SMALL)?;
    t.format = 2;
    assert_eq!(t.to_bytes(), Err(TableError::Words));
    Ok(())
}

/// DeepSeek-V2-Lite's: heads of 64, theta 10,000, factor 40, 32 and 1 turns of 4,096 positions, in
/// 32-bit float.
const YARN: [u64; 7] = [64, 10_000, 40, 32, 1, 4096, 1];

/// Frequencies 0 to 10 are left alone, 23 to 31 are divided by 40, and frequency 11 has a
/// thirteenth of the way.
#[test]
fn known_yarn_frequencies() -> Result<(), TableError> {
    let t = yarn_frequencies(&YARN)?;
    assert_eq!(
        (t.positions, t.dim, t.format, t.entries.len()),
        (1, 32, 1, 32)
    );
    let at = |i: usize| t.entries.get(i).map(|&w| f32::from_bits(w));
    let plain = |i: i32| 10_000f64.powf(-f64::from(i) / 32.0);
    for i in 0..=10 {
        assert_eq!(at(i), Some(plain(i as i32) as f32));
    }
    for i in 23..32 {
        assert_eq!(at(i), Some((plain(i as i32) / 40.0) as f32));
    }
    let eleven = plain(11) * (12.0 / 13.0 + 1.0 / 13.0 / 40.0);
    assert!(
        at(11).is_some_and(|x| (f64::from(x) / eleven - 1.0).abs() < 1e-7),
        "{:?}",
        at(11)
    );
    let worst = check_yarn_frequencies(&YARN, &t)?;
    assert!(
        worst <= 0.5 + 1e-6,
        "the worst frequency is {worst} units from its exact value"
    );
    Ok(())
}

/// The last bit of any frequency, and the frequencies of a neighbouring rule: each is refused at
/// its first number.
#[test]
fn a_changed_yarn_frequency_or_another_rule_is_refused() -> Result<(), TableError> {
    let t = yarn_frequencies(&YARN)?;
    for at in 0..32 {
        for change in [|w: u32| w ^ 1, |_: u32| 0x7fc0_0000] {
            let mut bad = t.clone();
            if let Some(entry) = bad.entries.get_mut(at) {
                *entry = change(*entry);
            }
            let refused = check_yarn_frequencies(&YARN, &bad);
            assert!(
                matches!(refused, Err(TableError::Entry { position: 0, element, .. }) if element == at),
                "{at}: {refused:?}"
            );
        }
    }
    // The words of each rule, and the first frequency that differs: a range that ends or begins
    // elsewhere, another factor, and a context so long that no frequency is stretched before the
    // last ones.
    for (place, other, first) in [
        (2, 20, 11),
        (3, 16, 11),
        (4, 2, 11),
        (5, 8192, 11),
        (1, 10_001, 1),
    ] {
        let mut words = YARN;
        if let Some(w) = words.get_mut(place) {
            *w = other;
        }
        let refused = check_yarn_frequencies(&YARN, &yarn_frequencies(&words)?);
        assert!(
            matches!(refused, Err(TableError::Entry { element, .. }) if element == first),
            "{words:?}: {refused:?}"
        );
    }
    // Two neighbours exchanged, and the frequencies without a stretch: refused at the first that
    // differs.
    for at in 0..31 {
        let mut bad = t.clone();
        bad.entries.swap(at, at + 1);
        let refused = check_yarn_frequencies(&YARN, &bad);
        assert!(
            matches!(refused, Err(TableError::Entry { element, .. }) if element == at),
            "{at}: {refused:?}"
        );
    }
    let mut plain = t.clone();
    plain.entries = (0..32)
        .map(|i| (10_000f64.powf(-f64::from(i) / 32.0) as f32).to_bits())
        .collect();
    let refused = check_yarn_frequencies(&YARN, &plain);
    assert!(
        matches!(refused, Err(TableError::Entry { element: 11, .. })),
        "{refused:?}"
    );
    let mut short = t.clone();
    short.entries.pop();
    assert_eq!(check_yarn_frequencies(&YARN, &short), Err(TableError::Size));
    assert_eq!(
        check_yarn_frequencies(&[64, 10_000, 40, 32, 1, 4096, 0], &t),
        Err(TableError::Size)
    );
    Ok(())
}

/// The maker's range, by logarithms, and the check's, by counting turns, agree on other rules too;
/// both refuse a range without a length, where the authors' code divides by a thousandth or a
/// negative number.
#[test]
fn both_routes_to_the_yarn_range_agree() {
    let (mut made, mut none) = (0, 0);
    for dim in [8, 32, 64, 128] {
        for theta in [100, 10_000, 1_000_000] {
            for (fast, slow) in [(32, 1), (8, 2), (64, 4), (400, 100)] {
                for original in [32, 512, 4096, 32_768] {
                    let words = [dim, theta, 40, fast, slow, original, 1];
                    match yarn_frequencies(&words) {
                        Ok(t) => {
                            assert!(check_yarn_frequencies(&words, &t).is_ok(), "{words:?}");
                            made += 1;
                        }
                        Err(e) => {
                            let any = coral_plan_schema::rope::RopeTable {
                                positions: 1,
                                dim: dim as usize / 2,
                                format: 1,
                                entries: vec![0; dim as usize / 2],
                            };
                            assert_eq!(
                                (check_yarn_frequencies(&words, &any), e),
                                (Err(TableError::Words), TableError::Words)
                            );
                            none += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(
        made > 100 && none > 5,
        "{made} made, {none} without a range"
    );
}

/// DeepSeek-V2-Lite's table: 131,072 positions, the longest text that is served, and its rule.
const YARN_SERVED: [u64; 8] = [131_072, 64, 10_000, 40, 32, 1, 4096, 1];

/// The served size passes, as the tensor that a checkpoint has to carry; row 0 is 32 ones and 32
/// zeros, and row 1 has the angles of the frequencies themselves: the plain ones up to frequency
/// 10, a fortieth from frequency 23 on.
#[test]
fn the_served_yarn_table_passes() -> Result<(), String> {
    let made = made_yarn_table("rope.cos_sin", &YARN_SERVED)?;
    assert_eq!(
        (
            made.name,
            made.dtype,
            made.shape.as_slice(),
            made.bytes.len()
        ),
        ("rope.cos_sin", "F32", [131_072, 64].as_slice(), 33_554_432)
    );
    let t = yarn_rope_table(&YARN_SERVED).map_err(|e| format!("{e:?}"))?;
    let at = |p: usize, i: usize| t.entries.get(p * 64 + i).map(|&w| f32::from_bits(w));
    let plain = |i: usize| 10_000f64.powf(-(i as f64) / 32.0);
    for i in 0..32 {
        assert_eq!((at(0, i), at(0, 32 + i)), (Some(1.0), Some(0.0)));
        let frequency = match i {
            0..=10 => plain(i),
            23.. => plain(i) / 40.0,
            _ => continue,
        };
        assert_eq!(at(1, i), Some(frequency.cos() as f32), "{i}");
        assert_eq!(at(1, 32 + i), Some(frequency.sin() as f32), "{i}");
    }
    Ok(())
}

/// Each refused at its first wrong entry: the table without the stretch; the one of a neighbouring
/// rule; the sines in front of the cosines; the angles of the rounded frequencies, which drift from
/// the exact ones by the last position. A table one row short, and words that name no positions or
/// no range, are refused too.
#[test]
fn another_yarn_table_is_refused() -> Result<(), TableError> {
    let words = YARN_SERVED;
    let t = yarn_rope_table(&words)?;
    check_yarn_rope_table(&words, &t)?;
    let plain = rope_table(&[131_072, 64, 10_000, 0, 0, 0, 0, 0, 1])?;
    let refused = check_yarn_rope_table(&words, &plain);
    assert!(
        matches!(
            refused,
            Err(TableError::Entry {
                position: 1,
                element: 11 | 43,
                ..
            })
        ),
        "without the stretch: {refused:?}"
    );
    for (place, other) in [(2, 10_001), (3, 41), (4, 20), (5, 2), (4, 31), (6, 4097)] {
        let mut others = words;
        if let Some(w) = others.get_mut(place) {
            *w = other;
        }
        let refused = check_yarn_rope_table(&words, &yarn_rope_table(&others)?);
        // The last two move no end of the range, so they are the same rule by other words.
        assert_eq!(
            refused.is_ok(),
            [31, 4097].contains(&other),
            "{others:?}: {refused:?}"
        );
    }
    let mut swapped = t.clone();
    for row in swapped.entries.chunks_exact_mut(64) {
        row.rotate_left(32);
    }
    let refused = check_yarn_rope_table(&words, &swapped);
    assert!(
        matches!(
            refused,
            Err(TableError::Entry {
                position: 0,
                element: 0,
                ..
            })
        ),
        "the sines first: {refused:?}"
    );
    let mut drifted = t.clone();
    let rounded: Vec<f64> = yarn_frequencies(&YARN)?
        .entries
        .iter()
        .map(|&w| f64::from(f32::from_bits(w)))
        .collect();
    let last = 131_071;
    for (i, f) in rounded.iter().enumerate() {
        let angle = last as f64 * f;
        for (at, x) in [(i, angle.cos()), (32 + i, angle.sin())] {
            if let Some(entry) = drifted.entries.get_mut(last * 64 + at) {
                *entry = (x as f32).to_bits();
            }
        }
    }
    let refused = check_yarn_rope_table(&words, &drifted);
    assert!(
        matches!(
            refused,
            Err(TableError::Entry {
                position: 131_071,
                ..
            })
        ),
        "the rounded frequencies: {refused:?}"
    );
    let mut short = t.clone();
    short.positions -= 1;
    short.entries.truncate(131_071 * 64);
    assert_eq!(check_yarn_rope_table(&words, &short), Err(TableError::Size));
    let mut none = words;
    none[0] = 0;
    assert_eq!(yarn_rope_table(&none), Err(TableError::Words));
    assert_eq!(check_yarn_rope_table(&none, &t), Err(TableError::Words));
    assert_eq!(yarn_rope_table(&words[1..]), Err(TableError::Words));
    assert_eq!(yarn_rope_table(&[]), Err(TableError::Words));
    Ok(())
}

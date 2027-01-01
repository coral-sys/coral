//! The store of rows against numbers worked out position by position, on small pools of the shapes
//! that DeepSeek-V4 has.
use super::*;
use crate::cases::write_case;
use crate::emit::pages::tests::{array, module};

/// Bytes of anything, for places that nobody wrote and for new rows.
fn anything(seed: u32, at: usize) -> f64 {
    let h = (at as u32 + seed * 7919 + 1).wrapping_mul(2_654_435_761);
    f64::from(h >> 24)
}

#[test]
fn a_row_changes_its_own_numbers_and_no_other() {
    let (u8_, u16_, u32_) = (Element::U8, Element::U16, Element::U32);
    // The third row has no place, and the last one's is a place if its upper half is cut away.
    let slots = [5, 0, -1, 7, 4, 2 - (1_i64 << 32)];
    let rows = slots.len();
    for (name, element, shape, wide, first, many) in [
        // Raw rows and their marks: a row is its whole position.
        ("raw", u32_, vec![2, 4, 6], 6, 0, 6),
        ("raw-marks", u8_, vec![2, 4], 1, 0, 1),
        // Codes, scales and mark in front of bytes of nobody, and a mark alone.
        ("coded", u8_, vec![2, 4, 8], 8, 0, 6),
        ("coded-mark", u8_, vec![2, 4, 8], 8, 5, 1),
        ("coded-end", u8_, vec![2, 4, 8], 8, 5, 3),
        // Two rows in a line of the array.
        ("turned", u16_, vec![2, 2, 8], 4, 0, 4),
    ] {
        let given = [
            array(element, &shape),
            array(Element::I64, &[rows as u64]),
            array(element, &[rows as u64, many]),
        ];
        let m = module(&given, true, |b| {
            Ok(vec![keep_rows(b, Val(0), Val(1), Val(2), (wide, first))?])
        });
        let (wide, first, many) = (wide as usize, first as usize, many as usize);
        let before: Vec<f64> = (0..8 * wide).map(|i| anything(1, i)).collect();
        let new: Vec<f64> = (0..rows * many).map(|i| anything(2, i)).collect();
        let mut after = before.clone();
        for (r, slot) in slots.iter().enumerate().filter(|(_, s)| **s >= 0) {
            let at = *slot as usize * wide + first;
            after[at..at + many].copy_from_slice(&new[r * many..(r + 1) * many]);
        }
        let slots = slots.iter().map(|s| *s as f64).collect();
        write_case(
            &format!("keep-rows-{name}"),
            &m.expect("fits"),
            &[vec![before], vec![slots], vec![new]],
            &[vec![after]],
            0.0,
        );
    }
}

#[test]
fn a_store_of_rows_that_does_not_fit_is_refused() {
    let refused = |pool: &[u64], new: &[u64], (wide, first): (u64, u64), why: &str| {
        let given = [
            array(Element::U8, pool),
            array(Element::I64, &[3]),
            array(Element::U8, new),
        ];
        let m = module(&given, false, |b| {
            Ok(vec![keep_rows(b, Val(0), Val(1), Val(2), (wide, first))?])
        });
        assert!(
            matches!(m, Err(EmitError::Shape { at: AT, why: w }) if w.contains(why)),
            "{why}: {m:?}"
        );
    };
    refused(&[2, 4, 8], &[3, 6], (8, 3), "no room");
    refused(&[2, 4, 8], &[3, 0], (8, 0), "no room");
    refused(&[2, 4, 8], &[2, 6], (8, 0), "for each place");
    refused(&[2, 4, 8], &[3, 5], (5, 0), "an i32 counts");
    refused(&[8, 8], &[3, 6], (8, 0), "already");
}

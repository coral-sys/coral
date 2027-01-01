//! The store by whole lines against numbers worked out position by position.
use super::*;
use crate::cases::write_case;
use crate::emit::pages::tests::{array, module};

/// A number of anything, for places that nobody wrote and for new rows.
fn anything(seed: u32, at: usize) -> f64 {
    let h = (at as u32 + seed * 7919 + 1).wrapping_mul(2_654_435_761);
    f64::from(h >> 16)
}

#[test]
fn rows_of_one_line_and_rows_alone_go_to_their_positions() {
    let wide = 4_usize;
    for (name, slots) in [
        // Both halves of a line in one step, in either order, and a line of one row alone.
        ("both", vec![5_i64, 4, 2, 3, 0]),
        // Only back halves and only front ones, and rows without a place between them.
        ("halves", vec![1, -1, 3, 6, -7]),
        // A place that is one if its upper half is cut away, and no row that is stored.
        ("none", vec![2 - (1_i64 << 32), -1]),
    ] {
        let rows = slots.len();
        let given = [
            array(Element::U16, &[2, 2, 8]),
            array(Element::I64, &[rows as u64]),
            array(Element::U16, &[rows as u64, wide as u64]),
        ];
        let m = module(&given, true, |b| {
            Ok(vec![keep_in_lines(b, Val(0), Val(1), Val(2))?])
        });
        let before: Vec<f64> = (0..8 * wide).map(|i| anything(1, i)).collect();
        let new: Vec<f64> = (0..rows * wide).map(|i| anything(2, i)).collect();
        let mut after = before.clone();
        for (r, slot) in slots.iter().enumerate().filter(|(_, s)| **s >= 0) {
            let at = *slot as usize * wide;
            after[at..at + wide].copy_from_slice(&new[r * wide..(r + 1) * wide]);
        }
        let slots = slots.iter().map(|s| *s as f64).collect();
        write_case(
            &format!("keep-in-lines-{name}"),
            &m.expect("fits"),
            &[vec![before], vec![slots], vec![new]],
            &[vec![after]],
            0.0,
        );
    }
}

#[test]
fn a_store_by_lines_that_does_not_fit_is_refused() {
    let refused = |pool: &[u64], new: &[u64], why: &str| {
        let given = [
            array(Element::U16, pool),
            array(Element::I64, &[3]),
            array(Element::U16, new),
        ];
        let m = module(&given, false, |b| {
            Ok(vec![keep_in_lines(b, Val(0), Val(1), Val(2))?])
        });
        assert!(
            matches!(m, Err(EmitError::Shape { at: "row-lines", why: w }) if w.contains(why)),
            "{why}: {m:?}"
        );
    };
    refused(&[2, 2, 8], &[3, 8], "not two positions");
    refused(&[2, 2, 8], &[2, 4], "for each place");
    refused(&[2, 2, 8], &[3, 0], "no number");
    refused(&[4, 8], &[3, 4], "already");
}

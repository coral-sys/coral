//! The store into pages of one line each: every row lands at its own place, and nothing else of the
//! pool changes.
use super::*;
use crate::cases::write_case;
use crate::emit::pages::tests::{array, module};

/// Two requests: 21 rows from place 5 of pages of 8 on over pages 3, 0, 5 and 1, with a row
/// without a place between two of page 0, 9 rows from place 2 on over pages 4 and 2, and no row
/// behind them.
const ROWS: u64 = 40;
const EACH: usize = 8;
const PAGES: usize = 7;

fn places() -> Vec<f64> {
    let of = |pages: &[usize], from: usize, many: usize| -> Vec<f64> {
        (from..from + many)
            .map(|p| (pages[p / EACH] * EACH + p % EACH) as f64)
            .collect()
    };
    let mut all = of(&[3, 0, 5, 1], 5, 21);
    all.insert(5, -1.0);
    all.extend(of(&[4, 2], 2, 9));
    all.resize(ROWS as usize, -5_000_000_000.0);
    all
}

/// Pools whose page is one line: many places a page, one, and one of which a row brings a part.
#[test]
fn a_pool_of_lines_is_stored_into_as_it_lies() {
    let places = places();
    for (name, line, wide, (first, many)) in [
        ("many", EACH, 1, (0, 1)),
        ("one", 6, 6, (0, 6)),
        ("one-in-part", 6, 6, (1, 4)),
    ] {
        // Pools of one place a page have a page for each place of the others.
        let pages = PAGES * EACH * wide / line;
        let before: Vec<f64> = (0..pages * line)
            .map(|i| ((i * 37 + 11) % 65_521) as f64)
            .collect();
        let new: Vec<f64> = (0..ROWS as usize * many)
            .map(|i| ((i * 53 + 7_001) % 65_521) as f64)
            .collect();
        let mut after = before.clone();
        for (r, place) in places.iter().enumerate().filter(|p| *p.1 >= 0.0) {
            let at = *place as usize * wide + first;
            after[at..at + many].copy_from_slice(&new[r * many..(r + 1) * many]);
        }
        let given = [
            array(Element::U16, &[pages as u64, line as u64]),
            array(Element::I64, &[ROWS]),
            array(Element::U16, &[ROWS, many as u64]),
        ];
        let m = module(&given, true, |b| {
            let (at, by) = ((Val(0), Val(1)), (wide as u64, first as u64));
            Ok(vec![keep_as_it_lies(b, at, Val(2), by)?])
        })
        .expect("fits");
        let text = crate::cases::shown(&m);
        let pool = format!("tensor<{pages}x{line}xui16>");
        let laid = |l: &str| l.contains("stablehlo.reshape") && l.contains(&pool);
        assert!(!text.lines().any(laid), "{name}: the pool is laid anew");
        let given = [before, places.clone(), new].map(|x| vec![x]);
        let case = format!("rows-into-lines-{name}");
        write_case(&case, &m, &given, &[vec![after]], 0.0);
    }
}

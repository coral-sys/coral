//! The list of the taken places on numbers, against the places read off the bits one by one.
use super::listed;
use crate::cases::{builder, finish, given, shown, write_case, write_text};
use crate::ir::{Element, Module, Val};
use crate::why::EmitError;

const PAGES: usize = 40;
const MOST: usize = 100;

fn list(chips: u64, rows: u64, pages: u64, most: u64) -> Result<Module, EmitError> {
    let mut b = builder(chips, &[given(Element::U32, &[rows, pages], [])]);
    let places = listed(&mut b, Val(0), most)?;
    Ok(finish(b, vec![places]))
}

/// Which places each row takes: as many as the list has room for, one fewer, one alone at the very
/// end, none; whole pages at the front and at the end; some; and more than there is room for, of
/// which the first are listed.
fn taken() -> Vec<Vec<usize>> {
    let all = PAGES * 32;
    let spread = |n: usize, by: usize| -> Vec<usize> {
        let mut places: Vec<usize> = (0..n).map(|i| (i * by + i * i % 7) % all).collect();
        places.sort_unstable();
        places.dedup();
        places
    };
    let mut first = spread(MOST + 30, 11);
    first.truncate(MOST);
    let mut fewer = first.clone();
    fewer.pop();
    vec![
        first,
        fewer,
        vec![all - 1],
        vec![],
        (0..MOST).collect(),
        (all - MOST..all).collect(),
        vec![0, 31, 32, 63, 64, 700],
        (0..MOST + 9).map(|i| 5 * i + 2).collect(),
    ]
}

#[test]
fn the_places_of_the_true_bits_are_listed_in_order() {
    let rows = taken();
    let (mut words, mut wanted) = (vec![], vec![]);
    for places in &rows {
        let mut own = vec![0_u32; PAGES];
        places.iter().for_each(|p| own[p / 32] |= 1 << (p % 32));
        words.extend(own.into_iter().map(f64::from));
        let mut list: Vec<f64> = places.iter().take(MOST).map(|p| *p as f64).collect();
        list.resize(MOST, -1.0);
        wanted.extend(list);
    }
    let module = list(1, rows.len() as u64, PAGES as u64, MOST as u64).expect("fits");
    write_case(
        "taken-places",
        &module,
        &[vec![words]],
        &[vec![wanted]],
        0.0,
    );
    let text = shown(&module);
    for word in [
        "sort",
        "gather",
        "scatter",
        "while",
        "all_gather",
        "all_reduce",
    ] {
        assert!(!text.contains(&format!("\"stablehlo.{word}\"")), "{word}");
    }
}

#[test]
fn what_does_not_fit_is_refused() {
    assert!(list(1, 2, 320, 512).is_ok());
    assert!(list(1, 2, 1, 512).is_err(), "one page alone");
    assert!(list(1, 2, 320, 0).is_err(), "a list of nothing");
    assert!(
        list(1, 2, 0x8001, 512).is_err(),
        "more places than are counted exactly"
    );
}

/// The served sizes, for the compiler alone: texts of up to 40,960 tokens, the best 512 entries.
#[test]
fn the_served_sizes_have_a_text() {
    for rows in [8, 32] {
        let module = list(8, rows, 320, 512).expect("fits");
        write_text(&format!("taken-places-served-{rows}"), &module);
    }
}

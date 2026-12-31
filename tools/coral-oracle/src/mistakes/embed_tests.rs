use super::super::{Items, Mistake, Operands};
use super::{CONCAT, LOOKUP, REPEAT_SLICE, SLICE};
use crate::oracle::{Members, Term};

fn one(values: &[f64]) -> Members<'_> {
    Members(vec![Term {
        values,
        bounds: &[],
    }])
}

fn wrong(
    list: &[Mistake],
    name: &str,
    words: &[u64],
    all: &[Operands<'_>],
    at: usize,
) -> Result<Vec<f64>, String> {
    let m = list
        .iter()
        .find(|m| m.name == name)
        .expect("a mistake of the list");
    let numbers: Vec<usize> = (0..all.len()).collect();
    (m.wrong)(words, &Items::new(all, &numbers, at, &[]).expect("an item"))
}

/// A table of three rows of four, read at row 0 and at the last one.
#[test]
fn each_mistake_of_a_lookup_reads_its_own_row() {
    let table: Vec<f64> = (0..12).map(f64::from).collect();
    let (words, first, last) = ([1, 3, 4], [0.0], [2.0]);
    let all = [
        Operands(vec![one(&first), one(&table)]),
        Operands(vec![one(&last), one(&table)]),
    ];
    let of = |name, at| wrong(LOOKUP, name, &words, &all, at).expect(name);
    assert_eq!(of("next-table-row", 0), [4.0, 5.0, 6.0, 7.0]);
    assert_eq!(
        of("next-table-row", 1),
        [0.0, 1.0, 2.0, 3.0],
        "after the last row the first"
    );
    assert_eq!(of("next-items-row", 0), [8.0, 9.0, 10.0, 11.0]);
    assert_eq!(
        of("scaled-by-the-root-of-the-width", 1),
        [16.0, 18.0, 20.0, 22.0]
    );
    let alone = wrong(LOOKUP, "next-items-row", &words, &all[..1], 0).expect_err("one item");
    assert!(alone.contains("no other row"), "{alone}");
}

#[test]
fn a_concats_parts_are_exchanged() {
    let (a, b) = ([1.0, 2.0], [3.0, 4.0]);
    let all = [Operands(vec![one(&a), one(&b)])];
    assert_eq!(
        wrong(CONCAT, "parts-exchanged", &[1, 2, 2], &all, 0).expect("two parts"),
        [3.0, 4.0, 1.0, 2.0]
    );
    // Two rows an item, of parts of one value and of two: each row by itself.
    let (a, b) = ([1.0, 2.0], [3.0, 4.0, 5.0, 6.0]);
    let all = [Operands(vec![one(&a), one(&b)])];
    let rows = wrong(CONCAT, "parts-exchanged", &[2, 1, 2], &all, 0).expect("two rows");
    assert_eq!(rows, [3.0, 4.0, 1.0, 5.0, 6.0, 2.0]);
    let odd = wrong(CONCAT, "parts-exchanged", &[3, 1, 2], &all, 0).expect_err("no whole rows");
    assert!(odd.contains("whole rows"), "{odd}");
}

/// Two rows of three, the last two columns of each.
#[test]
fn a_slice_starts_one_column_off_or_reads_the_next_items_rows() {
    let (a, b) = ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [7.0; 6]);
    let all = [Operands(vec![one(&a)]), Operands(vec![one(&b)])];
    let of = |name, words: [u64; 4]| wrong(SLICE, name, &words, &all, 0).expect(name);
    assert_eq!(
        of("one-column-off", [2, 3, 1, 2]),
        [3.0, 4.0, 6.0, 1.0],
        "after the last element the first"
    );
    assert_eq!(of("one-column-off", [2, 3, 0, 1]), [2.0, 5.0]);
    assert_eq!(of("next-items-row", [2, 3, 1, 2]), [7.0; 4]);
}

/// **Of an operand that every row reads, the next row's cut is not made**: the answer says so by
/// name. The words here do not fit the operand, which `columns` refuses before it takes any memory,
/// so the answer comes before that. The same numbers in another place are another operand.
#[test]
fn a_slice_of_what_every_row_reads_says_so_and_copies_nothing() {
    let (a, twin) = (
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    let asked = |next: &[f64], words: [u64; 4]| {
        let all = [Operands(vec![one(&a)]), Operands(vec![one(next)])];
        wrong(SLICE, "next-items-row", &words, &all, 0)
    };
    let (fit, unfit) = ([2, 3, 1, 2], [2, 4, 1, 2]);
    for words in [fit, unfit] {
        let same = asked(&a, words).expect_err("one operand");
        assert!(same.contains("every row reads this operand"), "{same}");
    }
    assert!(asked(&twin, unfit)
        .expect_err("the words")
        .contains("6 elements for words"));
    assert_eq!(asked(&twin, fit).expect("a cut"), [2.0, 3.0, 5.0, 6.0]);
}

/// A row of two halves, each read twice.
#[test]
fn a_repeat_slice_reads_the_run_beside_its_own_or_starts_late() {
    let row = [1.0, 2.0, 3.0, 4.0];
    let all = [Operands(vec![one(&row)])];
    let of = |name, start| wrong(REPEAT_SLICE, name, &[4, start, 2, 2], &all, 0).expect(name);
    assert_eq!(of("run-beside-it-read", 0), [3.0, 4.0, 3.0, 4.0]);
    assert_eq!(of("run-beside-it-read", 2), [1.0, 2.0, 1.0, 2.0]);
    assert_eq!(of("one-element-late", 0), [2.0, 3.0, 2.0, 3.0]);
    assert_eq!(
        of("one-element-late", 2),
        [4.0, 1.0, 4.0, 1.0],
        "after the last element the first"
    );
}

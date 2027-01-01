//! Lookup, slices and joins of rows: the very numbers that went in.
use super::{check, flat, numbers, result_of, rows};
use crate::ir::Element::{Bf16, F32, I32, I64};

#[test]
fn a_lookup_gives_the_named_rows_and_zeros_outside_the_table() {
    let table = numbers(5 * 3, 1);
    // Two items of two places each. -1 stands for no choice, 5 is the first row behind the table.
    let near = vec![4.0, -1.0, 5.0, 2.0];
    // Whose low 32 bits are the numbers 1 and 3.
    let far = vec![4_294_967_297.0, 0.0, 3.0, -4_294_967_293.0];
    for (name, integer, at) in [("i32", I32, &near), ("i64", I64, &near), ("far", I64, &far)] {
        let mut want = vec![];
        for n in at {
            for c in 0..3 {
                let inside = *n >= 0.0 && *n < 5.0;
                want.push(if inside {
                    table[*n as usize * 3 + c]
                } else {
                    0.0
                });
            }
        }
        let given = [rows(integer, 2, at), flat(Bf16, &[5, 3], &table)];
        let name = format!("lookup-{name}");
        check(&name, "coral/lookup", &[2, 5, 3], 2, &given, want, 0.0);
    }
}

#[test]
fn a_slice_takes_columns_of_each_row() {
    let x = numbers(3 * 2 * 7, 2);
    let mut want = vec![];
    for line in x.chunks(7) {
        want.extend(&line[2..6]);
    }
    let given = [rows(F32, 3, &x)];
    check("slice", "coral/slice", &[2, 7, 2, 4], 3, &given, want, 0.0);
}

/// The two that Llama has: the cosines, which are the first half of a table's row, and the sines
/// behind them.
#[test]
fn a_repeated_slice_is_one_run_twice() {
    let x = numbers(3 * 8, 3);
    for (name, start) in [("cosines", 0), ("sines", 4)] {
        let mut want = vec![];
        for item in x.chunks(8) {
            for k in 0..8 {
                want.push(item[start + k % 4]);
            }
        }
        let (words, given) = ([8, start as u64, 4, 2], [rows(Bf16, 3, &x)]);
        let name = format!("repeat-slice-{name}");
        check(&name, "coral/repeat-slice", &words, 3, &given, want, 0.0);
    }
}

#[test]
fn a_join_puts_each_places_rows_behind_each_other() {
    // Two items of two places; the widths are 3, 1 and 2.
    let parts = [(3, 4), (1, 5), (2, 6)].map(|(w, seed)| (w, numbers(4 * w, seed)));
    let mut want = vec![];
    for place in 0..4 {
        for (w, x) in &parts {
            want.extend(&x[place * w..(place + 1) * w]);
        }
    }
    let given = parts.map(|(_, x)| rows(Bf16, 2, &x));
    let words = [2, 3, 1, 2];
    check("concat", "coral/concat", &words, 2, &given, want, 0.0);
}

/// The rows of `table`, three numbers each, that these numbers name.
fn named(table: &[f64], of: impl Iterator<Item = usize>) -> Vec<f64> {
    of.flat_map(|n| table[n * 3..(n + 1) * 3].to_vec())
        .collect()
}

/// A position's place in its block, also far out and below 0, where a dead row's may stand.
#[test]
fn a_lookup_in_a_block_gives_the_positions_place() {
    let table = numbers(4 * 3, 4);
    let at = [0.0, 3.0, 4.0, 1_026.0, 2_147_483_647.0, -1.0, -6.0];
    let want = named(&table, [0, 3, 0, 2, 3, 3, 2].into_iter());
    for (name, integer) in [("i32", I32), ("i64", I64)] {
        let given = [rows(integer, 7, &at), flat(F32, &[4, 3], &table)];
        let name = format!("lookup-in-block-{name}");
        let id = "coral/lookup-in-block";
        check(&name, id, &[4, 3], 7, &given, want.clone(), 0.0);
    }
}

/// The row three places back, the first one for a position before the third and the last one for a
/// position behind the table's end.
#[test]
fn a_lookup_back_is_held_at_both_ends() {
    let table = numbers(6 * 3, 5);
    let at = [
        3.0,
        5.0,
        8.0,
        0.0,
        2.0,
        9.0,
        2_147_483_647.0,
        -2_147_483_648.0,
    ];
    let want = named(&table, [0, 2, 5, 0, 0, 5, 5, 0].into_iter());
    for (name, integer) in [("i32", I32), ("i64", I64)] {
        let given = [rows(integer, 8, &at), flat(F32, &[6, 3], &table)];
        let name = format!("lookup-back-{name}");
        let id = "coral/lookup-back";
        check(&name, id, &[6, 3, 3], 8, &given, want.clone(), 0.0);
    }
}

#[test]
fn a_lookup_whose_row_no_position_can_name_is_refused() {
    let refused = |id: &str, words: &[u64], table: &[u64], why: &str| {
        let inputs = [(I32, Ok(&[2u64, 1][..])), (F32, Err(table))];
        let said = format!("{:?}", result_of(id, words, 2, &inputs));
        assert!(said.contains(why), "{why}: {said}");
    };
    refused("coral/lookup-in-block", &[6, 3], &[6, 3], "no power of two");
    refused(
        "coral/lookup-back",
        &[0, 3, 2],
        &[0, 3],
        "a table without a row",
    );
    let many = 1u64 << 31;
    refused(
        "coral/lookup-back",
        &[many, 3, 2],
        &[many, 3],
        "than an i32 counts",
    );
}

/// Words 0 to 3 are the vocabulary, times 73.5; 4 to 6 the rows of the picture, as they are: a
/// number that no bf16 multiplied by 73.5 is, a denormal and the bits of a NaN among them.
#[test]
fn a_word_is_scaled_and_a_pictures_row_is_not() {
    use super::super::word_or_picture;
    use crate::builder::ModuleBuilder;
    use crate::cases::write_case;
    use crate::ir::{Element::U16, Val};
    use crate::layout::MeshShape;
    use coral_plan_schema::program::{
        ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire::Whole, ProgramResultWire::Fresh,
        ProgramTakesWire,
    };
    let array = |element, shape: &[u64]| ProgramArrayWire {
        element,
        shape: shape.to_vec(),
        place: Whole,
    };
    let words = [1.0, 6.0, 0.0, 4.0, 3.0, 5.0];
    let table: Vec<f64> = (0..8).map(|i| f64::from(i) - 3.0).collect();
    // The bits of 1, -2.5, 0.75, the least denormal, a NaN and minus infinity.
    let picture = [0x3F80, 0xC020, 0x3F40, 0x0001, 0x7FC1, 0xFF80].map(f64::from);
    let takes = [
        array(I32, &[6, 1]),
        array(Bf16, &[4, 2]),
        array(U16, &[3, 2]),
    ];
    let takes = (0..).zip(takes).map(|(slot, array)| ProgramTakesWire {
        slot,
        array,
        donated: false,
    });
    let mut b = ModuleBuilder::new(MeshShape { chips: 1 }, takes.collect()).expect("arrays");
    let given = (Val(0), Val(1), Some(Val(2)));
    let made = word_or_picture(&mut b, &[4, 2, 147, 2, 3, 0], 6, given).expect("fits");
    let made = b.bits_as(made, U16).expect("bits");
    let gives = ProgramGivesWire {
        into: Fresh(3),
        array: array(U16, &[6, 2]),
    };
    let m = b.finish(vec![made], vec![gives]).expect("a module");
    // 73.5 times the table's -3 to 4, each rounded to 8 digits, half to even: by its bits.
    let scaled = [
        0xC35C, 0xC313, 0xC293, 0x0000, 0x4293, 0x4313, 0x435C, 0x4393,
    ]
    .map(f64::from);
    let mut want = vec![];
    for w in words {
        let (from, row) = if w < 4.0 {
            (&scaled[..], w)
        } else {
            (&picture[..], w - 4.0)
        };
        want.extend(&from[row as usize * 2..][..2]);
    }
    let given = [words.to_vec(), table, picture.to_vec()].map(|x| vec![x]);
    write_case("word-or-picture", &m, &given, &[vec![want]], 0.0);
}

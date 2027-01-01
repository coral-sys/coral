//! The places of listed rows against blocks counted by hand.
use super::*;
use crate::cases::write_case;
use crate::emit::pages::tests::{array, module};

#[test]
fn a_listed_row_goes_to_the_block_that_it_ends() {
    // Blocks of 4. Row 0 is at the last position of block 1, row 1 in the middle of one, row 2 has
    // no slot, row 3 is at the last position of block 0, and row 4 at the last of a far one.
    let slots = [7, 5, -1, 3, 4 * 1000 + 3];
    // The list names rows in any order; -1 names nobody.
    for (name, which, places) in [
        ("in-order", vec![0, 3, 4, -1, -1], vec![1, 0, 1000, -1, -1]),
        ("out-of-order", vec![4, -1, 0], vec![1000, -1, 1]),
        ("of-rows-that-end-none", vec![1, 2, 3], vec![-1, -1, 0]),
    ] {
        for (kind, element) in [("i64", Element::I64), ("i32", Element::I32)] {
            let given = [
                array(element, &[slots.len() as u64]),
                array(Element::I32, &[which.len() as u64]),
            ];
            let m = module(&given, false, |b| {
                Ok(vec![ended_places(b, Val(0), Val(1), 4)?])
            });
            let of = |x: &[i64]| x.iter().map(|n| *n as f64).collect::<Vec<f64>>();
            write_case(
                &format!("ended-places-{name}-{kind}"),
                &m.expect("fits"),
                &[vec![of(&slots)], vec![of(&which)]],
                &[vec![of(&places)]],
                0.0,
            );
        }
    }
}

#[test]
fn places_of_no_list_are_refused() {
    let refused = |slots: (Element, &[u64]), which: (Element, &[u64]), block: u64| {
        let given = [array(slots.0, slots.1), array(which.0, which.1)];
        let m = module(&given, false, |b| {
            Ok(vec![ended_places(b, Val(0), Val(1), block)?])
        });
        assert!(
            matches!(
                m,
                Err(EmitError::Shape {
                    at: "ended-places",
                    ..
                })
            ),
            "{m:?}"
        );
    };
    let (i32_, i64_) = (Element::I32, Element::I64);
    refused((i64_, &[5]), (i32_, &[3]), 0);
    refused((Element::F32, &[5]), (i32_, &[3]), 4);
    refused((i64_, &[5]), (i64_, &[3]), 4);
    refused((i64_, &[5, 1]), (i32_, &[3]), 4);
}

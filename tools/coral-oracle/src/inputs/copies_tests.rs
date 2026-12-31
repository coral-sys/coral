use crate::inputs::shown::{all_shown, plain_table, Made};
use super::moved;
use crate::inputs::{of, PortNumbers};
use crate::judge::stored::Elem;
use std::collections::HashSet;

fn unit(id: &'static str, words: &[u64], elem: Elem) -> Made {
    let ports = vec![
        (elem, None);
        if id.starts_with("coral/lookup") {
            2
        } else {
            words.len()
        }
    ];
    Made {
        id,
        words: words.to_vec(),
        ports,
        out: elem,
        largest: None,
    }
}

/// The served sizes: the hidden rows that emit, the halves of a row, a rope row's half.
#[test]
fn each_mistake_of_a_copy_is_refused() {
    let mut gather = unit("coral/lookup", &[1, 32, 2048], Elem::Bf16);
    gather.ports[0].0 = Elem::I32;
    all_shown(&gather, &[]);
    let mut table = unit("coral/lookup", &[1, 70_001, 4], Elem::Bf16);
    table.ports[0].0 = Elem::I32;
    table.ports[1].1 = Some(plain_table(70_001 * 4));
    all_shown(&table, &[]);
    // The first and the second run of a table that two cards share.
    for from in [0, 70_001] {
        let mut run = unit("coral/lookup-rows", &[1, 70_001, 4, from], Elem::Bf16);
        run.ports[0].0 = Elem::I32;
        run.ports[1].1 = Some(plain_table(70_001 * 4));
        run.largest = Some(140_001);
        all_shown(
            &run,
            if from == 0 {
                &["number-not-moved"]
            } else {
                &[]
            },
        );
    }
    all_shown(&unit("coral/concat", &[2, 64, 192], Elem::Bf16), &[]);
    all_shown(&unit("coral/slice", &[2, 256, 64, 192], Elem::Bf16), &[]);
    all_shown(
        &unit("coral/repeat-slice", &[128, 0, 64, 2], Elem::F32),
        &[],
    );
}

/// Every pattern of 16 bits is moved, each through the elements that the operator takes.
#[test]
fn the_cases_of_a_copy_have_every_pattern() {
    for (id, words, port, taken) in [
        ("coral/lookup", vec![1, 32, 2048], 1, 0..2048 * 32),
        ("coral/lookup", vec![1, 3, 2048], 1, 0..2048 * 3),
        ("coral/lookup-rows", vec![1, 32, 2048, 32], 1, 0..2048 * 32),
        ("coral/concat", vec![2, 64, 192], 0, 0..128),
        ("coral/concat", vec![2, 64, 192], 1, 0..384),
        ("coral/slice", vec![1, 256, 64, 192], 0, 64..256),
        ("coral/repeat-slice", vec![128, 0, 64, 2], 0, 0..64),
    ] {
        let unit = unit(id, &words, Elem::Bf16);
        let sets = of(id, &words, &unit).expect("rows");
        let put = sets
            .iter()
            .flat_map(|s| &s.put)
            .filter(|(p, _)| *p == port)
            .map(|(_, x)| x);
        let own = sets
            .iter()
            .flat_map(|s| &s.cases)
            .map(|r| &r.items[0][port]);
        let bits = |x: &PortNumbers| {
            if let PortNumbers::Bits(b) = x {
                b[taken.clone()].to_vec()
            } else {
                vec![]
            }
        };
        let all: HashSet<u32> = put.chain(own).flat_map(bits).collect();
        assert_eq!(all.len(), 1 << 16, "{id} {words:?} port {port}");
    }
}

/// The cache write takes 512 numbers a row, so a step of 128 rows has every pattern.
#[test]
fn the_cases_of_a_unit_without_an_operator_have_every_pattern() {
    let sets = moved(&[512, 256]);
    let of = |port: usize| {
        let bits = |r: &super::InputCase| {
            if let PortNumbers::Bits(b) = &r.items[0][port] {
                b.clone()
            } else {
                vec![]
            }
        };
        sets[0]
            .cases
            .iter()
            .flat_map(bits)
            .collect::<HashSet<u32>>()
            .len()
    };
    assert_eq!((sets[0].cases.len(), of(0), of(1)), (256, 1 << 16, 1 << 16));
}

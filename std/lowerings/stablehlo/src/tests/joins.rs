//! What joins the chips, and arrays that lie on several.
use super::numbers::{indices, named, place, ALL};
use super::{array, bits, gives, takes, WHOLE};
use crate::builder::ModuleBuilder;
use crate::cases::{builder, f32_bits, finish, given, shown, write_case};
use crate::emit::{chosen_by_the_first_chip, is_choice, rows_of_the_first_chip};
use crate::ir::{BinaryOperation, Element, Module, Operation, Val};
use crate::layout::{Cut, MeshShape};
use crate::why::EmitError;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
};

/// A product with a weight whose outputs are cut into `parts`, gathered. The rows go in and come
/// out in one place.
fn gathered(chips: u64, parts: u64) -> Module {
    let cut = ProgramPlaceWire::Cut {
        axis: 0,
        parts: parts as u32,
    };
    let given = vec![
        takes(0, array(&[16, 16], cut), false),
        takes(1, bits(array(&[2, 16], WHOLE)), true),
    ];
    let mut b = ModuleBuilder::new(MeshShape { chips }, given).expect("fits");
    let all = b.iota(Element::I32, &[2], 0).expect("fits");
    let x = b.take_rows(Val(1), all).expect("fits");
    let x = b.bits_as(x, Element::F32).expect("fits");
    let part = b
        .dot(x, Val(0), (&[], &[]), (&[1], &[1]), Element::F32)
        .expect("fits");
    let value = b.all_gather(part, Cut { axis: 1, parts }).expect("fits");
    let value = b.bits_as(value, Element::U32).expect("fits");
    let value = b.put_rows(Val(1), all, value).expect("fits");
    let left = gives(ProgramResultWire::InPlace(1), bits(array(&[2, 16], WHOLE)));
    b.finish(vec![value], vec![left]).expect("fits")
}

#[test]
fn a_product_joined_over_the_chips_is_explicit() {
    // Row `o` of the weight has `o + 1` at input `o`, so output `o` is `o + 1` times input `o`. The
    // two rows of the input differ.
    let x: Vec<f64> = (0..32).map(|i| f64::from(i * i % 23)).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| v * (i % 16 + 1) as f64)
        .collect();
    for (chips, parts, groups) in [
        (4, 4, "dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>"),
        (
            8,
            2,
            "dense<[[0, 4], [1, 5], [2, 6], [3, 7]]> : tensor<4x2xi64>",
        ),
    ] {
        let module = gathered(chips, parts);
        let text = shown(&module);
        assert!(text.contains(groups), "{text}");
        assert!(
            text.contains("%arg1: tensor<2x16xui32> {tf.aliasing_output = 0 : i32}"),
            "{text}"
        );
        assert!(!text.contains("sharding"), "{text}");
        let own = 16 / parts;
        let weight = |chip: u64| {
            let first = chip * parts / chips * own;
            (0..own * 16)
                .map(|e| {
                    if e % 16 == first + e / 16 {
                        (first + e / 16 + 1) as f64
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<f64>>()
        };
        let weights = (0..chips).map(weight).collect();
        let all = |v: &Vec<f64>| vec![v.clone(); chips as usize];
        write_case(
            &format!("product-gathered-{chips}-{parts}"),
            &module,
            &[weights, all(&f32_bits(&x))],
            &[all(&f32_bits(&y))],
            0.0,
        );
    }
}

/// An array a chip: argument `i` of the text is the `i`-th of a chip's own.
#[test]
fn arrays_that_lie_on_one_chip_each_are_that_chips_arguments() {
    let on = |chip| bits(array(&[2, 3], ProgramPlaceWire::OnChip(chip)));
    let given = vec![
        takes(0, on(0), true),
        takes(1, on(1), true),
        takes(2, array(&[2, 3], WHOLE), false),
    ];
    let mesh = MeshShape { chips: 2 };
    let left = |back: Vec<ProgramGivesWire>| {
        let mut b = ModuleBuilder::new(mesh, given.clone()).expect("fits");
        let all = b.iota(Element::I32, &[2], 0).expect("fits");
        let own = b.take_rows(Val(0), all).expect("fits");
        let own = b.bits_as(own, Element::F32).expect("fits");
        let sum = b.binary(BinaryOperation::Add, own, Val(1)).expect("fits");
        let sum = b.all_reduce(sum, 2).expect("fits");
        let sum = b.bits_as(sum, Element::U32).expect("fits");
        let sum = b.put_rows(Val(0), all, sum).expect("fits");
        b.finish(vec![sum], back)
    };
    let back = |i| gives(ProgramResultWire::InPlace(i), on(i));
    let crossed = |i: u32| gives(ProgramResultWire::InPlace(1 - i), on(1 - i));
    let module = left(vec![back(0), back(1)]).expect("fits");
    assert_eq!(
        (module.inputs.len(), module.in_place.clone()),
        (2, vec![Some(0)])
    );
    assert!(
        left(vec![crossed(0), crossed(1)]).is_ok(),
        "the order of the list is free"
    );
    assert!(left(vec![back(0)]).is_err(), "chip 1 gives nothing");
    let own = |k: usize| {
        (0..6)
            .map(|i| (i * i + 10 * k) as f64)
            .collect::<Vec<f64>>()
    };
    let all: Vec<f64> = (0..6)
        .map(|i| own(1)[i] + own(2)[i] + 2.0 * own(3)[i])
        .collect();
    write_case(
        "own-arrays-2",
        &module,
        &[vec![f32_bits(&own(1)), f32_bits(&own(2))], vec![own(3); 2]],
        &[vec![f32_bits(&all); 2]],
        0.0,
    );
    assert!(
        ModuleBuilder::new(mesh, given[..1].to_vec()).is_err(),
        "chip 1 has none"
    );
}

/// The numbers of chip `c`, 24 of them, different in every place and on every chip.
fn own(element: Element, c: u64) -> Vec<f64> {
    (0..24)
        .map(|k| match element {
            Element::Bool => ((k * k + c * k + c) % 3 % 2) as f64,
            // Sums of eight such are at most 120, which every type has but the 8-bit float.
            Element::F8E4M3Fn => ((k + c) % 2) as f64,
            _ => ((k * 5 + c * 3 + k * c) % 16) as f64,
        })
        .collect()
}

/// Every chip has the part that `layout::Cut` says, and the chips with the same part among the
/// others stand for each copy.
#[test]
fn the_parts_of_a_cut_are_summed_and_joined() {
    for (chips, parts) in [(4, 4), (8, 8), (8, 2)] {
        let copies = chips / parts;
        // The chips that chip `c` works with, in the order of their parts.
        let group = |c: u64| -> Vec<u64> { (0..parts).map(|p| p * copies + c % copies).collect() };
        let shape = [3, 8];
        for element in ALL {
            let on = |f: &dyn Fn(u64) -> Vec<f64>| -> Vec<Vec<f64>> { (0..chips).map(f).collect() };
            let sum = |c: u64| -> Vec<f64> {
                (0..24)
                    .map(|k| group(c).iter().map(|o| own(element, *o)[k]).sum())
                    .collect()
            };
            let joined = |axis: usize| {
                on(&|c| {
                    let mut to = shape;
                    to[axis] *= parts;
                    let of = |at: Vec<usize>| {
                        let n = shape[axis] as usize;
                        let from = group(c)[at[axis] / n];
                        let mut inside = at;
                        inside[axis] %= n;
                        own(element, from)[place(&shape, &inside)]
                    };
                    indices(&to).into_iter().map(of).collect()
                })
            };
            // Rows that lie cut among the chips are cut by columns afterwards: every chip has its
            // columns of the rows of its whole group.
            let exchanged = on(&|c| {
                let n = (8 / parts) as usize;
                let first = (c / copies) as usize * n;
                let of =
                    |row: usize, k: usize| own(element, group(c)[row / 3])[row % 3 * 8 + first + k];
                (0..3 * parts as usize)
                    .flat_map(|row| (0..n).map(move |k| (row, k)))
                    .map(|(row, k)| of(row, k))
                    .collect()
            });
            let sums = element != Element::Bool;
            let index = on(&|c| vec![(c / copies) as f64]);
            let mut wanted = vec![index, joined(0), joined(1), exchanged];
            if sums {
                wanted.push(on(&sum));
            }
            let mut b = builder(chips, &[given(element, &shape, [])]);
            let x = Val(0);
            let mut made = vec![
                b.part_index(parts),
                b.all_gather(x, Cut { axis: 0, parts }),
                b.all_gather(x, Cut { axis: 1, parts }),
                b.all_to_all(x, Cut { axis: 0, parts }, 1),
            ];
            if sums {
                made.push(b.all_reduce(x, parts));
            }
            let outputs = made.into_iter().map(|v| v.expect("fits")).collect();
            write_case(
                &named(&format!("joins-{chips}-{parts}"), element),
                &finish(b, outputs),
                &[on(&|c| own(element, c))],
                &wanted,
                0.0,
            );
        }
    }
}

/// One part is the whole: nothing is added to the module.
#[test]
fn a_cut_into_one_part_joins_nothing() {
    let mut b = builder(4, &[given(Element::F32, &[2, 4], [])]);
    let one = Cut { axis: 1, parts: 1 };
    let same = [
        b.all_reduce(Val(0), 1),
        b.all_gather(Val(0), one),
        b.all_to_all(Val(0), one, 0),
    ];
    assert_eq!(same, [Ok(Val(0)), Ok(Val(0)), Ok(Val(0))]);
}

/// **Whole numbers and floats of each row come from the first chip in one sum**, and every chip
/// ends with that chip's, the floats bit for bit. The numbers may then say where something stands,
/// also where bits of floats came with them.
#[test]
fn a_rows_numbers_and_floats_of_the_first_chip_come_in_one_sum() {
    for chips in [1, 4, 8] {
        let of = |element, on| ProgramArrayWire {
            element,
            ..array(&[3, 2], ProgramPlaceWire::OnChip(on))
        };
        let given = (0..chips)
            .map(|c| takes(c, of(Element::I32, c), false))
            .chain((0..chips).map(|c| takes(chips + c, of(Element::F32, c), false)));
        let mesh = MeshShape {
            chips: u64::from(chips),
        };
        let mut b = ModuleBuilder::new(mesh, given.collect()).expect("fits");
        let made = rows_of_the_first_chip(&mut b, &[Val(0), Val(1)]).expect("rows");
        let &[ids, weights] = &made[..] else {
            panic!("{} values", made.len());
        };
        if chips > 1 {
            b.same_on_every_chip(ids).expect("one chip's numbers");
        }
        let weights = b.bits_as(weights, Element::U32).expect("bits");
        let left = |slot, element| {
            let whole = ProgramArrayWire {
                element,
                ..array(&[3, 2], WHOLE)
            };
            gives(ProgramResultWire::Fresh(slot), whole)
        };
        let left = vec![
            left(2 * chips, Element::I32),
            left(2 * chips + 1, Element::U32),
        ];
        let module = b.finish(vec![ids, weights], left).expect("fits");
        let sums = (module.steps.iter()).filter(|s| matches!(s.op, Operation::AllReduce { .. }));
        let sums: Vec<_> = sums.map(|s| s.results[0].clone()).collect();
        let once = crate::ir::Type {
            element: Element::U32,
            shape: vec![3, 4],
        };
        assert_eq!(sums, vec![once; usize::from(chips > 1)]);
        let own = |c: u32| -> Vec<f64> { (0..6).map(|i| f64::from(7 * i + c) - 2.0).collect() };
        // Floats of both signs, one that is next to 0, and none whose bits another chip has.
        let shares = |c: u32| -> Vec<f64> {
            let c = f64::from(c + 1);
            vec![0.75 / c, -0.1 * c, 1e-30 * c, 3.0 + c, 0.3 / c, 1e20 * c]
        };
        // The planted faults: another chip's numbers, or each chip's own, are others in each place.
        for c in 1..chips {
            let apart = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(x, y)| x != y);
            assert!(apart(&own(c), &own(0)) && apart(&f32_bits(&shares(c)), &f32_bits(&shares(0))));
        }
        let all = chips as usize;
        write_case(
            &format!("rows-of-the-first-chip-{chips}"),
            &module,
            &[
                (0..chips).map(own).collect(),
                (0..chips).map(shares).collect(),
            ],
            &[vec![own(0); all], vec![f32_bits(&shares(0)); all]],
            0.0,
        );
    }
    // Numbers of another width have no place in the row.
    let mut b = builder(4, &[given(Element::Bf16, &[3, 1], [])]);
    assert!(rows_of_the_first_chip(&mut b, &[Val(0)]).is_err());
}

/// The chips have different numbers, and every one of them ends with the first one's, a negative
/// one too.
#[test]
fn a_choice_is_the_first_chips_on_every_chip() {
    for (chips, element) in [(1, Element::I64), (4, Element::I64), (8, Element::I32)] {
        let ids = |place| ProgramArrayWire {
            element,
            ..array(&[3, 1], place)
        };
        // An array a chip, since each has its own numbers.
        let given = (0..chips).map(|c| takes(c, ids(ProgramPlaceWire::OnChip(c)), false));
        let mesh = MeshShape {
            chips: u64::from(chips),
        };
        let mut b = ModuleBuilder::new(mesh, given.collect()).expect("fits");
        let one = chosen_by_the_first_chip(&mut b, Val(0)).expect("integers");
        let left = gives(ProgramResultWire::Fresh(chips), ids(WHOLE));
        let module = b.finish(vec![one], vec![left]).expect("fits");
        let own = |c: u32| {
            vec![
                -2.0 + f64::from(c),
                128_255.0 - f64::from(c),
                7.0 * f64::from(c),
            ]
        };
        let name = format!("choice-{chips}");
        let all = vec![own(0); chips as usize];
        write_case(
            &name,
            &module,
            &[(0..chips).map(own).collect()],
            &[all],
            0.0,
        );
    }
    // A choice's weights go to all as the bits that they are: a sum of numbers would round them.
    for element in [Element::F32, Element::Bf16] {
        let mut b = builder(4, &[given(element, &[3, 1], [])]);
        let floats = chosen_by_the_first_chip(&mut b, Val(0));
        assert!(
            matches!(floats, Err(EmitError::Shape { at: "choice", .. })),
            "{floats:?}"
        );
    }
    assert!(is_choice("coral/sample") && !is_choice("coral/add"));
}

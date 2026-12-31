use crate::inputs::shown::{all_shown, coded_weight, Made};
use crate::inputs::{of, PortNumbers};
use crate::judge::stored::Elem;
use crate::mistakes::fp8::{scale_of, GROUP};
use crate::oracle::quant::{as_stored, Quant};
use std::collections::BTreeSet;

fn product(out: usize, inner: usize) -> Made {
    Made {
        id: "coral/matmul",
        words: vec![1, out as u64, inner as u64, 0],
        ports: vec![
            (Elem::Scaled, None),
            (Elem::Scaled, Some(coded_weight(out, inner, 1.0e-5))),
        ],
        out: Elem::Bf16,
        largest: None,
    }
}

fn rounding(places: u64, width: u64) -> Made {
    let words = vec![places, width, GROUP as u64, 0];
    Made {
        id: "coral/quant-fp8-e4m3",
        words,
        ports: vec![(Elem::Bf16, None)],
        out: Elem::Scaled,
        largest: None,
    }
}

/// The numbers of every row's first port, with the row's name.
fn numbers(unit: &Made) -> Vec<(String, Vec<f64>)> {
    let sets = of(unit.id, &unit.words, unit).expect("rows");
    let one = |r: &crate::inputs::InputCase| match &r.items[0][0] {
        PortNumbers::Of(x) => (r.name.clone(), x.clone()),
        other => panic!("{}: {other:?}", r.name),
    };
    sets.iter().flat_map(|s| &s.cases).map(one).collect()
}

/// The widths of the served products: the shared expert's down, the inputs of the layers, the
/// output projections.
const WIDTHS: [usize; 3] = [512, 2048, 4096];

/// **Each mistake of a product over codes is refused in each row that names it**, and the right
/// result in none, at the served widths and over fewer outputs.
#[test]
fn each_mistake_of_a_product_over_codes_is_refused() {
    for inner in WIDTHS {
        all_shown(&product(256, inner), &[]);
    }
}

/// **At 2,048 rows and as many outputs the row and the weight are codes of one size**, so a kernel
/// that has them exchanged reads no wrong address: only its numbers say so.
#[test]
fn exchanged_operands_show_where_both_have_one_size() {
    let shown = all_shown(&product(2048, 4096), &[]);
    for row in ["every-code", "every-code-again", "large"] {
        assert!(shown.refuses(row, "operands-exchanged"), "{row}");
    }
}

/// The same of the rounding, at its three widths and for the inner rows of eight experts together.
#[test]
fn each_mistake_of_the_rounding_is_refused() {
    for (places, width) in [(1, 512), (1, 2048), (1, 4096), (8, 512)] {
        all_shown(&rounding(places, width), &[]);
    }
}

/// **And of the rounding whose least scale is a word**, at the widths of DeepSeek-V4's products and
/// at the least scales of its kernels; the last one is an entry of its index, a row of one group
/// alone.
#[test]
fn each_mistake_of_a_rounding_with_a_least_scale_is_refused() {
    for (width, least) in [
        (1024, 33),
        (4096, 33),
        (8192, 42),
        (8192, 22),
        (GROUP as u64, 22),
    ] {
        let unit = Made {
            id: "coral/quant-mx",
            words: vec![width, GROUP as u64, 8, least],
            ..rounding(1, width)
        };
        // One group has no other whose scale a kernel could take.
        let not: &[&str] = if width == GROUP as u64 {
            &["scale-of-the-next-group", "scale-of-the-whole-row"]
        } else {
            &[]
        };
        all_shown(&unit, not);
    }
}

/// A row that is less than a group has no rows.
#[test]
fn a_rounding_of_less_than_a_group_has_no_cases() {
    let unit = rounding(1, GROUP as u64 / 2);
    assert!(of(unit.id, &unit.words, &unit).is_err());
}

/// **A port of codes holds each number of a product's row as it was written**: rounded by the
/// operator the row is itself, bit for bit, and each group's scale is a power of two. So whoever
/// writes the row, by codes or by numbers, the kernel reads this one.
#[test]
fn a_products_rows_are_stored_as_they_are_written() {
    for inner in WIDTHS {
        let q = Quant::from_attributes(&[1, inner as u64, GROUP as u64, 0]).expect("words");
        for (name, x) in numbers(&product(128, inner)) {
            assert_eq!(as_stored(q, &x).expect("a rounding"), x, "{name}");
            for group in x.chunks_exact(GROUP) {
                let scale = scale_of(group.iter());
                assert!(
                    scale.is_none_or(|s| s.log2().fract() == 0.0),
                    "{name}: {scale:?}"
                );
            }
        }
    }
}

/// A row of all codes has each of the 254 numbers, and groups side by side have scales at least 16
/// times apart, the last beside the first too.
#[test]
fn a_case_has_every_code_and_no_neighbours_scale() {
    for (name, x) in numbers(&product(128, 2048)).into_iter().take(2) {
        let scales: Vec<f64> = x
            .chunks_exact(GROUP)
            .map(|g| scale_of(g.iter()).expect("a scale"))
            .collect();
        let codes = x
            .chunks_exact(GROUP)
            .zip(&scales)
            .flat_map(|(g, s)| g.iter().map(move |x| (x / s).to_bits()));
        assert_eq!(codes.collect::<BTreeSet<u64>>().len(), 254, "{name}");
        for (g, s) in scales.iter().enumerate() {
            let next = scales[(g + 1) % scales.len()];
            assert!(
                (s / next).max(next / s) >= 16.0,
                "{name}: groups {g} and the next: {s} and {next}"
            );
        }
    }
}

/// The rounding reads numbers of 16 bits, so each number of its rows is one.
#[test]
fn a_roundings_rows_are_numbers_of_16_bits() {
    for (name, x) in numbers(&rounding(8, 512)) {
        assert!(x.iter().all(|x| Elem::Bf16.round(*x) == *x), "{name}");
    }
}

/// **The second question lets no listed mistake pass**: over the product's own rows each is refused
/// by the exact sum alone, and as many are where the card's own sum is asked too. A right kernel
/// passes both ways, and one that stores the card's own sums passes by them.
#[test]
fn each_mistake_of_a_product_is_refused_by_both_sums() {
    use crate::fused::{
        mistakes_over, over_codes, Hidden, KernelOutputs, StoredBytes, UnitOverInputs, UnitStep,
        PortsSaid,
    };
    use crate::inputs::shown::{laid, read_from};
    use crate::oracle::cuts::{by_unit, CodedRows};
    use crate::oracle::OpArg::{Body, Input};
    use crate::unit::UnitOutput;
    let unit = product(256, 2048);
    let sets = of(unit.id, &unit.words, &unit).expect("rows");
    let held: Vec<Option<Vec<f64>>> = unit.ports.iter().map(|p| p.1.clone()).collect();
    let (_, own) = laid(&sets, &held);
    let inputs = read_from(&own, &held);
    let steps = [UnitStep {
        id: unit.id.into(),
        words: unit.words.clone(),
        args: vec![Input(0), Input(1)],
    }];
    let outputs = [UnitOutput {
        of: Body(0),
        elem: Elem::Bf16,
    }];
    let mut mistakes = mistakes_over(
        &steps,
        PortsSaid {
            shared: &[false, true],
            absent: &[],
        },
        inputs.len() as u64,
    )
    .expect("a list");
    mistakes.extend(over_codes(&steps, &|_| true));
    let refused = |rows: CodedRows| -> Vec<&str> {
        let asked = UnitOverInputs::of(&steps, &outputs, &inputs)
            .expect("the unit")
            .on(rows);
        let right = |wrong| {
            let bytes = asked
                .kernel(0..inputs.len(), Hidden::Kept, wrong)
                .expect("a kernel");
            asked.judge(0, &bytes).expect("judged")[0].right()
        };
        assert!(right(None));
        mistakes
            .iter()
            .filter(|m| !right(Some(**m)))
            .map(|(_, m)| m.name)
            .collect()
    };
    let (exact, both) = (
        refused(CodedRows::default()),
        refused(CodedRows::on("cuda:sm_90", [0])),
    );
    println!(
        "{} of {} mistakes refused by the exact sum, {} by both",
        exact.len(),
        mistakes.len(),
        both.len()
    );
    assert_eq!((exact.len(), &both), (mistakes.len(), &exact));
    // What the card would store: its own sum where the numbers say one.
    let weight = held[1].as_deref().expect("the weight");
    let card = |row: &Vec<Option<Vec<f64>>>| {
        let x = row[0].as_deref().expect("a row");
        let exact = |w: &[f64]| x.iter().zip(w).map(|(x, w)| x * w).sum::<f64>();
        let y = weight
            .chunks_exact(x.len())
            .map(|w| by_unit(x, w).unwrap_or_else(|| exact(w)));
        KernelOutputs(vec![StoredBytes(
            y.flat_map(|y| Elem::Bf16.encode(y)).collect(),
        )])
    };
    let bytes: Vec<KernelOutputs> = own.iter().map(card).collect();
    let asked = UnitOverInputs::of(&steps, &outputs, &inputs)
        .expect("the unit")
        .on(CodedRows::on("cuda:sm_90", [0]));
    assert!(asked.judge(0, &bytes).expect("judged")[0].right());
}

//! **The rows of the experts' unit, by its own ports, show each mistake that its operators list**,
//! by the crate's own check. Nothing here asks the mistakes of the single launches that such a unit
//! runs.
use super::*;
use crate::fused::{mistakes_over, Hidden, KernelOutputs, PortsSaid, UnitOverInputs};
use crate::inputs::shown::{laid, read_from};
use crate::inputs::unit::cases as of_unit;
use crate::unit::UnitOutput;

const SIZES: RoutedSizes = RoutedSizes {
    experts: 10,
    chosen: 4,
    hidden: 32,
    inner: 16,
    shared: true,
};
/// As many numbers inside as a served expert has: one of them is next to nothing in a sum of all.
const WIDE: RoutedSizes = RoutedSizes {
    experts: 5,
    chosen: 2,
    hidden: 64,
    inner: 512,
    shared: true,
};

fn a_step(id: &str, words: &[usize], args: &[OpArg]) -> UnitStep {
    UnitStep {
        id: id.into(),
        words: words.iter().map(|w| *w as u64).collect(),
        args: args.to_vec(),
    }
}

/// The body with a shared expert, or without. The ports: rows, experts, weights, gate and up in
/// one, the shared gate's and up's matrix, down, the shared one's down, the shared gate's row.
fn body(s: RoutedSizes, shared: bool) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as I};
    let (e, k, h, i) = (s.experts, s.chosen, s.hidden, s.inner);
    let mut all = vec![
        a_step("coral/slice", &[e, 2 * i * h, 0, i * h], &[I(3)]),
        a_step("coral/slice", &[e, 2 * i * h, i * h, i * h], &[I(3)]),
        a_step(
            "coral/expert-product",
            &[e, k, h, i, 0, 0, e, 1, 0],
            &[I(0), I(1), B(0)],
        ),
        a_step(
            "coral/expert-product",
            &[e, k, h, i, 0, 0, e, 1, 0],
            &[I(0), I(1), B(1)],
        ),
        a_step("coral/gated-silu", &[k * i, 0], &[B(2), B(3)]),
        a_step(
            "coral/expert-product",
            &[e, k, i, h, 1, 0, e, 1, 0],
            &[B(4), I(1), I(6)],
        ),
        a_step("coral/expert-sum", &[k, h, 0], &[I(2), B(5)]),
    ];
    if shared {
        all.extend([
            a_step("coral/matmul", &[1, i, h, 0], &[I(0), I(4)]),
            a_step("coral/matmul", &[1, i, h, 0], &[I(0), I(5)]),
            a_step("coral/gated-silu", &[i, 0], &[B(7), B(8)]),
            a_step("coral/matmul", &[1, h, i, 0], &[B(9), I(7)]),
            a_step("coral/matmul", &[1, 1, h, 1], &[I(0), I(8)]),
            a_step("coral/gated-sigmoid", &[1, h, 0], &[B(11), B(10)]),
            a_step("coral/add", &[h, 2, 0], &[B(6), B(12)]),
        ]);
    }
    all
}

/// The ports' weights; none for those that a row sets.
struct Held(Vec<Option<Vec<f64>>>);

impl Held {
    fn new(s: RoutedSizes) -> Held {
        Held::of_size(s, 3.0 / (s.hidden as f64).sqrt())
    }

    /// Weights of about the size `by`.
    fn of_size(s: RoutedSizes, by: f64) -> Held {
        let one = s.inner * s.hidden;
        let of = |seed: u64, n: usize| {
            Some(drawn(seed, n).into_iter().map(|x| stored(x * by)).collect())
        };
        Held(vec![
            None,
            None,
            None,
            of(1, 2 * s.experts * one),
            of(2, one),
            of(3, one),
            of(4, s.experts * one),
            of(5, one),
            of(6, s.hidden),
        ])
    }
}

impl Unit for Held {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        self.0[port]
            .as_ref()
            .map(|w| w[from..from + count].to_vec())
    }

    fn largest(&self, _: usize) -> Option<u64> {
        None
    }

    fn items(&self) -> usize {
        8
    }

    fn members(&self, _: usize, _: usize) -> usize {
        1
    }

    fn request(&self, item: usize) -> usize {
        item
    }
}

#[test]
fn the_cases_of_the_unit_show_each_listed_mistake_and_no_right_result() {
    for shared in [true, false] {
        let (steps, held) = (body(SIZES, shared), Held::new(SIZES));
        let made = of_unit(&steps, &vec![1; held.0.len()], &held).expect("rows");
        let put: Vec<usize> = made.sets.iter().map(|set| set.put.len()).collect();
        assert_eq!(
            put,
            vec![usize::from(shared); 4 + 2 * SIZES.chosen.div_ceil(2)],
            "the shared gate's row, in each set"
        );
        let (names, own) = laid(&made.sets, &held.0);
        let inputs = read_from(&own, &held.0);
        let outputs = [UnitOutput {
            of: OpArg::Body(steps.len() - 1),
            elem: Elem::Bf16,
        }];
        let unit = UnitOverInputs::of(&steps, &outputs, &inputs).expect("the unit");
        // The rows by which the bytes of a kernel are refused.
        let refused = |hidden: Hidden, wrong| -> Vec<&str> {
            let bytes = unit
                .kernel(0..names.len(), hidden, wrong)
                .expect("a kernel");
            let right = |i: &usize| unit.judge(*i, &bytes[*i..i + 1]).expect("judged")[0].right();
            (0..names.len())
                .filter(|i| !right(i))
                .map(|i| names[i].as_str())
                .collect()
        };
        for hidden in [Hidden::Kept, Hidden::Rounded] {
            assert_eq!(refused(hidden, None), [""; 0], "a right kernel, {hidden:?}");
        }
        let alike: Vec<bool> = held.0.iter().map(Option::is_some).collect();
        for (j, mistake) in mistakes_over(
            &steps,
            PortsSaid {
                shared: &alike,
                absent: &[],
            },
            8,
        )
        .expect("a list")
        {
            let rounded = refused(Hidden::Rounded, Some((j, mistake)));
            let by = refused(Hidden::Kept, Some((j, mistake)));
            let by: Vec<&str> = by
                .into_iter()
                .filter(|name| rounded.contains(name))
                .collect();
            println!(
                "shared {shared}, step {j} {} {}: {by:?}",
                steps[j].id, mistake.name
            );
            assert!(
                !by.is_empty(),
                "shared {shared}, step {j} {}: {} is hidden",
                steps[j].id,
                mistake.name
            );
        }
    }
}

/// **An expert that keeps the gated product in 16 bits (f16) overflows in the row of the largest
/// numbers and in no other**, whatever the size of the weights. The same product is far below the
/// largest number of 32 bits, and the shared expert is shut there. That a right kernel passes the
/// row is asked above and below, with those of all rows.
#[test]
fn the_largest_row_shows_a_product_kept_in_16_bits() {
    for held in [Held::new(WIDE), Held::of_size(WIDE, 0.0065)] {
        let one = WIDE.inner * WIDE.hidden;
        let matrices = |e: usize| -> Result<OneExpert, String> {
            let of = |port: usize, from: usize| -> Vec<f32> {
                held.weight(port, from, one)
                    .expect("a weight")
                    .into_iter()
                    .map(|x| x as f32)
                    .collect()
            };
            let shared = e == WIDE.experts;
            let (gate, up) = if shared {
                (of(4, 0), of(5, 0))
            } else {
                (of(3, 2 * e * one), of(3, (2 * e + 1) * one))
            };
            Ok(OneExpert {
                gate,
                up,
                down: if shared { of(7, 0) } else { of(6, e * one) },
            })
        };
        let step = routed(WIDE, &matrices, 1).expect("the rows");
        assert!(
            step.rows.iter().any(|r| r.name == "large"),
            "{:?}",
            step.left_out
        );
        for r in &step.rows {
            let most = r.x.iter().fold(0f64, |m, x| m.max(x.abs()));
            let inside = |e: &usize| {
                let of = matrices(*e).expect("an expert");
                times(&of.gate, &r.x)
                    .into_iter()
                    .zip(times(&of.up, &r.x))
                    .fold(0f64, |m, (g, u)| m.max(g.max(0.0) * u.abs()))
            };
            let product = r.ids.iter().map(inside).fold(0.0, f64::max);
            println!(
                "{}: a number of {most:.0}, a product of {product:.0}",
                r.name
            );
            if r.name == "large" {
                assert!(
                    (8_192.0..=LARGE_ROW).contains(&most) && (65_520.0..1e30).contains(&product),
                    "{product}"
                );
                let open: f64 = r.x.iter().zip(&step.shared_gate).map(|(x, w)| x * w).sum();
                assert!(open < SHUT / 2.0, "the shared expert is open by {open}");
            } else if r.weights.iter().any(|w| *w > 0.0) {
                assert!(product < 65_520.0, "{}: {product}", r.name);
            }
        }
    }
}

/// **Over 512 numbers inside, as a served expert has, each listed mistake is refused in some row
/// too**, of the kernel that keeps its hidden steps and of the one that rounds them. The shared
/// expert's first and last terms are in the row that leads with that number: of the row for the two
/// products into it, of the numbers inside for the one out of it. Over Qwen3.6's experts no other
/// row shows the latter; with 16 numbers inside any row does.
#[test]
fn each_listed_mistake_shows_at_a_served_width_and_the_shared_experts_ends_in_their_own_rows() {
    all_at_a_served_width(&Held::new(WIDE));
}

/// **The same over weights as small as a checkpoint's**: Qwen3.6's gate matrices have columns of
/// 0.004 to 0.018 in the mean, so a row's first number alone is up to 400 there to move a gate, and
/// the shared gate reads it too. Such a row is right only since the gate's own number takes it
/// back.
#[test]
fn each_listed_mistake_shows_at_a_served_width_over_a_checkpoints_small_weights() {
    let held = Held::of_size(WIDE, 0.0065);
    let made = of_unit(&body(WIDE, true), &vec![1; held.0.len()], &held).expect("rows");
    assert!(made.left_out.is_empty(), "{:?}", made.left_out);
    let first = made.sets[0]
        .cases
        .iter()
        .find(|r| r.name == "first-input")
        .expect("the row");
    let PortNumbers::Of(x) = &first.items[0][0] else {
        panic!("numbers")
    };
    assert!(x[0] > 300.0, "{}", x[0]);
    all_at_a_served_width(&held);
}

fn all_at_a_served_width(held: &Held) {
    let steps = body(WIDE, true);
    let made = of_unit(&steps, &vec![1; held.0.len()], held).expect("rows");
    let (names, own) = laid(&made.sets, &held.0);
    let inputs = read_from(&own, &held.0);
    let outputs = [UnitOutput {
        of: OpArg::Body(steps.len() - 1),
        elem: Elem::Bf16,
    }];
    let unit = UnitOverInputs::of(&steps, &outputs, &inputs).expect("the unit");
    let refused = |hidden: Hidden, wrong| -> Vec<&str> {
        let bytes = unit
            .kernel(0..names.len(), hidden, wrong)
            .expect("a kernel");
        let right = |i: &usize| unit.judge(*i, &bytes[*i..i + 1]).expect("judged")[0].right();
        (0..names.len())
            .filter(|i| !right(i))
            .map(|i| names[i].as_str())
            .collect()
    };
    for hidden in [Hidden::Kept, Hidden::Rounded] {
        assert_eq!(refused(hidden, None), [""; 0], "a right kernel, {hidden:?}");
    }
    let alike: Vec<bool> = held.0.iter().map(Option::is_some).collect();
    let (mut ends, mut hides) = (0, Vec::new());
    for (j, mistake) in mistakes_over(
        &steps,
        PortsSaid {
            shared: &alike,
            absent: &[],
        },
        8,
    )
    .expect("a list")
    {
        let [kept, rounded] =
            [Hidden::Kept, Hidden::Rounded].map(|hidden| refused(hidden, Some((j, mistake))));
        let both: Vec<&str> = kept
            .into_iter()
            .filter(|name| rounded.contains(name))
            .collect();
        println!("WIDE step {j} {} {}: {both:?}", steps[j].id, mistake.name);
        let end = mistake
            .name
            .strip_suffix("-term-left-out")
            .filter(|end| ["first", "last"].contains(end));
        let of = match (j, end) {
            (7 | 8, Some(end)) => format!("shared-{end}-input"),
            (10, Some(end)) => format!("shared-{end}-inner"),
            _ => String::new(),
        };
        ends += usize::from(!of.is_empty());
        if both.is_empty() || !of.is_empty() && !both.contains(&of.as_str()) {
            hides.push(format!(
                "step {j} {}: {} {of} {both:?}",
                steps[j].id, mistake.name
            ));
        }
    }
    assert!(hides.is_empty(), "{hides:#?}");
    assert_eq!(ends, 6, "two ends of three products");
}

/// **A row that these matrices give no numbers for is left out by its name, and all others are
/// asked**: experts whose first column is 0, two experts that are one, a shared expert that gives
/// nothing. No row holds a number that is none.
#[test]
fn a_case_that_cannot_be_made_is_named_and_the_others_are_asked() {
    let one = SIZES.inner * SIZES.hidden;
    let of = |change: &dyn Fn(&mut Held)| {
        let mut held = Held::new(SIZES);
        change(&mut held);
        let made = of_unit(&body(SIZES, true), &vec![1; held.0.len()], &held).expect("rows");
        let names: Vec<String> = made
            .sets
            .iter()
            .flat_map(|s| &s.cases)
            .map(|r| r.name.clone())
            .collect();
        let numbers = made
            .sets
            .iter()
            .flat_map(|s| &s.cases)
            .flat_map(|r| &r.items[0]);
        assert!(numbers
            .clone()
            .all(|x| !matches!(x, PortNumbers::Of(x) if x.iter().any(|x| !x.is_finite()))));
        (names, made.left_out)
    };
    let (all, none) = of(&|_| ());
    assert!(none.is_empty(), "{none:?}");

    let (names, left_out) = of(&|weights| {
        let matrices = weights.0[3]
            .as_mut()
            .expect("the routed experts' gate and up");
        matrices
            .iter_mut()
            .step_by(SIZES.hidden)
            .for_each(|a| *a = 0.0);
    });
    assert_eq!(
        (names.len(), left_out.len()),
        (all.len() - 1, 1),
        "{left_out:?}"
    );
    assert!(
        left_out[0].starts_with("row first-input: ") && !names.contains(&"first-input".to_string())
    );

    let (names, left_out) = of(&|weights| {
        for (port, each) in [(3, 2 * one), (6, one)] {
            let matrices = weights.0[port].as_mut().expect("the routed experts'");
            let first = matrices[..each].to_vec();
            matrices
                .chunks_exact_mut(each)
                .for_each(|e| e.copy_from_slice(&first));
        }
    });
    assert_eq!(
        (names.len(), left_out.len()),
        (all.len() - 1, 1),
        "{left_out:?}"
    );
    assert!(left_out[0].starts_with("row cancel: "));

    let (names, left_out) = of(&|weights| {
        weights.0[7]
            .as_mut()
            .expect("the shared expert's down")
            .fill(0.0)
    });
    assert!(
        left_out
            .iter()
            .any(|why| why.contains("works by expert") && why.contains("gives nothing")),
        "{left_out:?}"
    );
    assert!(
        names.contains(&"alone0".to_string())
            && !names.iter().any(|name| name.starts_with("crowd"))
    );
}

/// A unit that is no weighted sum of experts has rows of another kind.
#[test]
fn another_unit_is_not_taken() {
    assert!(cases(&body(SIZES, true)[..5], 9, &Held::new(SIZES)).is_none());
    assert!(cases(
        &[a_step(
            "coral/add",
            &[4, 2, 0],
            &[OpArg::Input(0), OpArg::Input(1)]
        )],
        2,
        &Held::new(SIZES)
    )
    .is_none());
}

/// How many experts a served model has, and how many of them a row takes.
pub(in crate::inputs) const SERVED: [(usize, usize); 2] = [(256, 8), (64, 6)];

/// **How far a kernel is over the limit that finds the weights `wrong` in the place of `held`**, by
/// row of `set` that refuses it, in times the limit: of one that keeps the steps inside and one
/// that rounds them the nearer. The set is the one that a step of any size gets: its rows are asked
/// one launch after the other where a step has fewer items.
fn refused(
    steps: &[UnitStep],
    set: &Set,
    [held, wrong]: [&[Option<Vec<f64>>]; 2],
) -> Vec<(String, f64)> {
    let outputs = [UnitOutput {
        of: OpArg::Body(steps.len() - 1),
        elem: Elem::Bf16,
    }];
    let (names, own) = laid(std::slice::from_ref(set), held);
    let [right, other] = [read_from(&own, held), read_from(&own, wrong)];
    let [right, other] =
        [&right, &other].map(|x| UnitOverInputs::of(steps, &outputs, x).expect("the unit"));
    let [kept, rounded] = [Hidden::Kept, Hidden::Rounded]
        .map(|h| other.kernel(0..names.len(), h, None).expect("a kernel"));
    let over = |bytes: &[KernelOutputs], i: usize| {
        let answer = right.judge(i, &bytes[i..i + 1]).expect("judged").remove(0);
        (!answer.right()).then(|| answer.worst.expect("a number that is out").share)
    };
    let of = |i: usize| Some((names[i].clone(), over(&kept, i)?.min(over(&rounded, i)?)));
    (0..names.len()).filter_map(of).collect()
}

/// How many times over the limit a result with another expert's matrices is, whatever the weights
/// are.
const FAR: f64 = 8.0;

/// **A kernel that takes the neighbour's matrices for the first of `experts` experts, or for the
/// last one, is refused by the row of `set` in which that expert counts alone, [`FAR`] times over
/// the limit.** The right one passes, and so does one that takes them for an expert that no row
/// has: the refusals are the rows' doing. `ports` are as in [`taken_for`], `ids` the port of a
/// row's experts.
pub(in crate::inputs) fn ends_count(
    steps: &[UnitStep],
    set: &Set,
    held: &[Option<Vec<f64>>],
    ports: &[(usize, usize)],
    (ids, experts): (usize, usize),
) {
    let by = |at: usize, of: usize| refused(steps, set, [held, &taken_for(held, ports, at, of)]);
    for (at, of) in [(0, 1), (experts - 1, experts - 2)] {
        let by = by(at, of);
        let most = by.iter().map(|x| x.1).fold(0.0, f64::max);
        println!(
            "{experts} experts, {of} for {at}: {most:.1} times the limit at the most, {by:.1?}"
        );
        let alone = by
            .iter()
            .find(|x| x.0 == if at == 0 { "alone0" } else { "alone1" });
        assert!(
            alone.is_some_and(|x| x.1 >= FAR),
            "{experts} experts, {of} for {at}: {by:?}"
        );
    }
    assert_eq!(by(0, 0), [], "the right one");
    let has = |e: usize| {
        set.cases
            .iter()
            .any(|r| matches!(&r.items[0][ids], PortNumbers::Of(x) if x.contains(&(e as f64))))
    };
    let nobody = (1..experts)
        .find(|e| !has(*e))
        .expect("an expert that no row has");
    assert_eq!(by(nobody, 0), [], "expert {nobody}, which no row has");
}

/// `held` with the matrices of expert `of` in the place of expert `at`: `ports` are those of the
/// experts' matrices, each with the numbers of one expert.
fn taken_for(
    held: &[Option<Vec<f64>>],
    ports: &[(usize, usize)],
    at: usize,
    of: usize,
) -> Vec<Option<Vec<f64>>> {
    let mut all = held.to_vec();
    for (port, n) in ports {
        all[*port]
            .as_mut()
            .expect("a weight")
            .copy_within(of * n..(of + 1) * n, at * n);
    }
    all
}

/// **A kernel that takes the neighbour's matrices for the first expert, or for the last one, is
/// refused in a step of any size.** Each has a row in which it counts alone. A step in which no row
/// happens to choose one of the two shows nothing of the other.
#[test]
fn another_expert_for_the_first_or_the_last_is_refused() {
    // As many as a row of a served model takes, and those with as many numbers inside as a served
    // expert.
    let wide = SERVED.map(|(_, chosen)| RoutedSizes {
        experts: chosen + 3,
        chosen,
        ..WIDE
    });
    let all = SERVED
        .map(|(experts, chosen)| RoutedSizes {
            experts,
            chosen,
            ..SIZES
        })
        .into_iter()
        .chain(wide);
    for (s, shared) in all.flat_map(|s| [(s, true), (s, false)]) {
        let s = RoutedSizes { shared, ..s };
        let (steps, held, one) = (body(s, shared), Held::new(s), s.inner * s.hidden);
        let made = of_unit(&steps, &vec![1; held.0.len()], &held).expect("rows");
        ends_count(
            &steps,
            &made.sets[0],
            &held.0,
            &[(3, 2 * one), (6, one)],
            (1, s.experts),
        );
    }
}

//! **The rows of the experts' unit over codes with scales**: the shared expert is one matrix more
//! behind the routed ones, the row is rounded before the first product and what is inside before
//! the second, as Qwen3.6's folded experts have it. Each mistake that its operators list shows in
//! some row, those of the roundings and of the scales among them.
use super::*;
use crate::fused::{mistakes_over, UnitOverInputs, Hidden, PortsSaid};
use crate::inputs::shown::{coded_weight, laid, read_from};
use super::tests::{ends_count, SERVED};
use crate::inputs::unit::cases as of_unit;
use crate::mistakes::fp8::{GROUP, ROUNDING_MORE};
use crate::oracle::cuts::CodedRows;
use crate::unit::UnitOutput;

pub(super) const SIZES: RoutedSizes = RoutedSizes {
    experts: 5,
    chosen: 3,
    hidden: 2 * GROUP,
    inner: 2 * GROUP,
    shared: true,
};

/// The unit's body as its contract has it. The ports: the row, the experts, their weights, gate and
/// up of all of them, down of all of them, the shared gate's row, the row again.
pub(super) fn body() -> Vec<UnitStep> {
    body_of(SIZES)
}

/// [`body`] of these sizes.
fn body_of(s: RoutedSizes) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as I};
    let (e, k, h, i) = (s.experts, s.chosen, s.hidden, s.inner);
    let (both, down) = (2 * i * h, h * i);
    let one = |id: &str, words: &[usize], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.iter().map(|w| *w as u64).collect(),
        args: args.to_vec(),
    };
    let rounded =
        |places, width, form, of| one("coral/quant-fp8-e4m3", &[places, width, GROUP, form], &[of]);
    // A row has the least magnitude of the published code, what is inside that of vLLM's kernel.
    let (of_a_row, inside) = (0, 2);
    let slice = |words: [usize; 4], of| one("coral/slice", &words, &[of]);
    let many = |inner, out, each| [e, k, inner, out, each, 0, e, 1, 0];
    vec![
        rounded(1, h, of_a_row, I(0)),
        slice([1, (e + 1) * both, 0, e * both], I(3)),
        slice([e, both, 0, i * h], B(1)),
        slice([e, both, i * h, i * h], B(1)),
        one("coral/expert-product", &many(h, i, 0), &[B(0), I(1), B(2)]),
        one("coral/expert-product", &many(h, i, 0), &[B(0), I(1), B(3)]),
        one("coral/gated-silu", &[k * i, 0], &[B(4), B(5)]),
        rounded(k, i, inside, B(6)),
        slice([1, (e + 1) * down, 0, e * down], I(4)),
        one("coral/expert-product", &many(i, h, 1), &[B(7), I(1), B(8)]),
        one("coral/expert-sum", &[k, h, 0], &[I(2), B(9)]),
        rounded(1, h, of_a_row, I(6)),
        slice([1, (e + 1) * both, e * both, both], I(3)),
        slice([1, both, 0, i * h], B(12)),
        slice([1, both, i * h, i * h], B(12)),
        one("coral/matmul", &[1, i, h, 0], &[B(11), B(13)]),
        one("coral/matmul", &[1, i, h, 0], &[B(11), B(14)]),
        one("coral/gated-silu", &[i, 0], &[B(15), B(16)]),
        rounded(1, i, inside, B(17)),
        slice([1, (e + 1) * down, e * down, down], I(4)),
        one("coral/matmul", &[1, h, i, 0], &[B(18), B(19)]),
        one("coral/matmul", &[1, 1, h, 1], &[I(0), I(5)]),
        one("coral/gated-sigmoid", &[1, h, 0], &[B(21), B(20)]),
        one("coral/add", &[h, 2, 0], &[B(10), B(22)]),
    ]
}

/// The ports' weights; none for those that a row sets.
pub(super) struct Held(pub Vec<Option<Vec<f64>>>);

impl Held {
    pub fn new() -> Held {
        Held::of(SIZES)
    }

    fn of(s: RoutedSizes) -> Held {
        let (all, h, i) = (s.experts + 1, s.hidden, s.inner);
        let gate_up = coded_weight(all * 2 * i, h, 1.0e-3);
        let down = coded_weight(all * h, i, 1.0e-3);
        Held(vec![
            None,
            None,
            None,
            Some(gate_up),
            Some(down),
            Some(vec![0.0; h]),
            None,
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

    fn group(&self, port: usize) -> Option<usize> {
        [3, 4].contains(&port).then_some(GROUP)
    }
}

/// [`body`] with the choice in front: the unit takes the experts itself, by the scores at port 7.
fn body_that_chooses() -> Vec<UnitStep> {
    let [e, k] = [SIZES.experts as u64, SIZES.chosen as u64];
    let of = |id: &str, words: Vec<u64>, args| UnitStep {
        id: id.into(),
        words,
        args,
    };
    let scores = OpArg::Input(7);
    let choice = of("coral/expert-choice", vec![e, k, 0, 1, 1], vec![scores]);
    let shares = of(
        "coral/expert-weights",
        vec![e, k, 0, 1, 1, 1, 1],
        vec![scores, OpArg::Body(0)],
    );
    let behind = body().into_iter().map(|mut s| {
        for arg in &mut s.args {
            *arg = match *arg {
                OpArg::Input(1) => OpArg::Body(0),
                OpArg::Input(2) => OpArg::Body(1),
                OpArg::Body(j) => OpArg::Body(j + 2),
                other => other,
            };
        }
        s
    });
    [choice, shares].into_iter().chain(behind).collect()
}

/// **A unit that takes the experts itself gets the same rows by scores**: they choose the row's own
/// experts, with shares that stand to each other as its weights do. Behind them stand the router's
/// own rows.
#[test]
fn a_unit_that_chooses_gets_scores_for_the_same_rows() {
    let held = Held::new();
    let given = cases(&body(), 7, &held).expect("a unit").expect("rows");
    let scored = cases(&body_that_chooses(), 8, &held)
        .expect("a unit")
        .expect("rows");
    // The row that silences the routed experts sets two gates for each inner number, more than a
    // row here has numbers.
    let quiet = |why: &&String| why.starts_with("row shared-quiet: ");
    assert_eq!(scored.left_out.iter().filter(quiet).count(), 1);
    let others: Vec<&String> = scored.left_out.iter().filter(|why| !quiet(why)).collect();
    assert_eq!(others, given.left_out.iter().collect::<Vec<_>>());
    let (own, same) = scored.sets.split_last().expect("sets");
    assert_eq!(same.len(), given.sets.len());
    let numbers = |of: &PortNumbers| match of {
        PortNumbers::Of(x) => x.clone(),
        other => panic!("no whole port: {other:?}"),
    };
    let rows = |sets: &[Set]| -> Vec<(String, Vec<PortNumbers>)> {
        let of = |c: &InputCase| (c.name.clone(), c.items[0].clone());
        sets.iter().flat_map(|s| s.cases.iter().map(of)).collect()
    };
    let (mut asked, mut unequal) = (0, 0);
    for ((name, a), (_, b)) in rows(&given.sets).into_iter().zip(rows(same)) {
        assert_eq!((&a[0], &a[6]), (&b[0], &b[6]), "{name}: the row");
        let (ids, weights, scores) = (numbers(&a[1]), numbers(&a[2]), numbers(&b[7]));
        let taken = crate::oracle::experts::best(&scores, SIZES.chosen).expect("a choice");
        let mut sorted = [ids.clone(), taken.values];
        sorted.iter_mut().for_each(|x| x.sort_by(f64::total_cmp));
        assert_eq!(sorted[0], sorted[1], "{name}: the experts");
        let share = |e: &f64| scores[*e as usize].exp();
        let (all, sum): (f64, f64) = (ids.iter().map(share).sum(), weights.iter().sum());
        // Weights of 0 for all are no scores' weights: the shared expert's rows have the routed
        // ones beside it.
        if sum == 0.0 {
            continue;
        }
        for (e, w) in ids.iter().zip(&weights) {
            let far = (share(e) / all - w / sum).abs();
            assert!(far < 0.04, "{name}: expert {e} is off by {far}");
            unequal += usize::from(*w > 0.0 && *w < sum);
        }
        asked += 1;
    }
    assert!(asked > 10 && unequal > 10, "{asked} rows, {unequal} shares");
    assert_eq!(own.cases.len(), 7, "the router's rows");
    // Planted: a unit whose weights come from other scores than its choice is none of these.
    let mut other = body_that_chooses();
    other[1].args[0] = OpArg::Input(0);
    assert!(cases(&other, 8, &held).is_none());
}

/// **The ports are found through the roundings and the slices of slices**: the row at both of its
/// ports, and each expert's matrices where they lie, the shared one's behind the others.
#[test]
fn the_ports_of_the_unit_over_codes_are_found() {
    let (of, held) = (Ports::of(&body()).expect("the unit"), Held::new());
    assert_eq!(
        (of.x.clone(), of.choice, of.shared_gate, of.sizes),
        (
            vec![0, 6],
            Choice::Given { ids: 1, weights: 2 },
            Some(5),
            SIZES
        )
    );
    let one = SIZES.inner * SIZES.hidden;
    for e in 0..=SIZES.experts {
        let expert = of.expert(&held, e).expect("its matrices");
        let at = |port, from: usize| -> Vec<f32> {
            held.weight(port, from, one)
                .expect("a weight")
                .into_iter()
                .map(|x| x as f32)
                .collect()
        };
        assert_eq!(expert.gate, at(3, 2 * e * one), "expert {e}");
        assert_eq!(
            (expert.up, expert.down),
            (at(3, (2 * e + 1) * one), at(4, e * one)),
            "expert {e}"
        );
    }
}

/// The unit whose groups are said to be of another size, or not at all.
struct Grouped(Held, Option<usize>);

impl Unit for Grouped {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        self.0.weight(port, from, count)
    }

    fn largest(&self, port: usize) -> Option<u64> {
        self.0.largest(port)
    }

    fn items(&self) -> usize {
        self.0.items()
    }

    fn members(&self, port: usize, item: usize) -> usize {
        self.0.members(port, item)
    }

    fn request(&self, item: usize) -> usize {
        self.0.request(item)
    }

    fn group(&self, port: usize) -> Option<usize> {
        self.0.group(port).and(self.1)
    }
}

/// **A set that a unit over codes does not get is named**: where one scale holds for a whole row,
/// or the unit does not say for how much, all eight are left out by name: a unit that gave the
/// row's size for a group would else lose them without a word.
#[test]
fn small_groups_that_a_unit_has_not_are_named() {
    let steps = body();
    let left_out = |group: Option<usize>| -> Vec<String> {
        let unit = Grouped(Held::new(), group);
        let made = cases(&steps, unit.0 .0.len(), &unit)
            .expect("the experts' unit")
            .expect("rows");
        made.left_out
            .into_iter()
            .filter(|why| why.contains("for a rounding to codes"))
            .collect()
    };
    assert_eq!(left_out(Some(GROUP)), [""; 0]);
    for (group, why) in [
        (Some(SIZES.hidden), "share a scale"),
        (Some(0), "share a scale"),
        (None, "does not say"),
    ] {
        let named = left_out(group);
        assert!(
            named.len() == 8 && named.iter().all(|line| line.contains(why)),
            "{group:?}: {named:#?}"
        );
    }
}

#[test]
fn the_cases_of_the_unit_over_codes_show_each_listed_mistake_and_no_right_result() {
    println!(
        "{} mistakes, each refused by the exact sums",
        all_refused(CodedRows::default())
    );
}

/// **The fold's second way lets no listed mistake pass**: with every product as the card makes it
/// too, each one is refused still, by both ways.
#[test]
fn each_listed_mistake_of_the_unit_over_codes_is_refused_by_the_cards_own_sums_too() {
    println!(
        "{} mistakes, each refused by both ways",
        all_refused(CodedRows::on("cuda:sm_90", []))
    );
}

/// Asserts that the unit's rows show each mistake where its products of FP8 rows are judged by
/// `sums` too, and that no right kernel is refused; how many mistakes that are.
fn all_refused(sums: CodedRows) -> usize {
    let (steps, held) = (body(), Held::new());
    let made = of_unit(&steps, &vec![1; held.0.len()], &held).expect("rows");
    let (names, own) = laid(&made.sets, &held.0);
    let inputs = read_from(&own, &held.0);
    let outputs = [UnitOutput {
        of: OpArg::Body(steps.len() - 1),
        elem: Elem::Bf16,
    }];
    let unit = UnitOverInputs::of(&steps, &outputs, &inputs)
        .expect("the unit")
        .on(sums);
    // The first row whose stored bytes are refused. Three rows are one run of the kernel, enough
    // for a mistake that takes another row's numbers; what stands behind the first refused one is
    // not worked out.
    let of_three = |at: usize, hidden: Hidden, wrong| -> Option<&str> {
        let from = at.min(names.len() - 3);
        let bytes = unit
            .kernel(from..from + 3, hidden, wrong)
            .expect("a kernel");
        let right = |i: &usize| unit.judge(from + i, &bytes[*i..i + 1]).expect("judged")[0].right();
        (0..3).find(|i| !right(i)).map(|i| names[from + i].as_str())
    };
    // Every row is asked until one refuses. The search begins where the last one ended: the
    // mistakes of a step mostly show in the same rows.
    let last = std::cell::Cell::new(0);
    let refused = |hidden: Hidden, wrong| {
        std::iter::once(last.get())
            .chain((0..names.len()).step_by(3))
            .find_map(|at| {
                let by = of_three(at, hidden, wrong)?;
                last.set(at);
                Some(by)
            })
    };
    for hidden in [Hidden::Kept, Hidden::Rounded] {
        assert_eq!(refused(hidden, None), None, "a right kernel, {hidden:?}");
    }
    let alike: Vec<bool> = held.0.iter().map(Option::is_some).collect();
    let mut lost = vec![];
    let all = mistakes_over(
        &steps,
        PortsSaid {
            shared: &alike,
            absent: &[],
        },
        8,
    )
    .expect("a list");
    assert_eq!(
        all.iter()
            .filter(|(_, m)| m.name == "not-rounded-at-all")
            .count(),
        4,
        "one a rounding"
    );
    let count = all.len();
    for (j, mistake) in all {
        // Whether the kernel keeps what is inside exact or rounds it: by its rounding alone a wrong
        // one may be refused or pass.
        let by = [Hidden::Kept, Hidden::Rounded].map(|hidden| refused(hidden, Some((j, mistake))));
        println!(
            "FP8 experts, step {j} {} {}: {by:?}",
            steps[j].id, mistake.name
        );
        if by.contains(&None) {
            lost.push((j, mistake.name));
        }
    }
    assert!(lost.is_empty(), "hidden by every row: {lost:?}");
    // What the two roundings inside would give by the least magnitude of the row's: no list of
    // every unit has it, since a unit whose rows show it needs a set of its own.
    let by_the_rows = ROUNDING_MORE
        .iter()
        .find(|m| m.name == "another-least-magnitude")
        .expect("the mistake");
    let inside: Vec<usize> = (0..steps.len())
        .filter(|j| steps[*j].id == "coral/quant-fp8-e4m3" && steps[*j].words[3] == 2)
        .collect();
    assert_eq!(inside, [7, 18]);
    for j in inside {
        let by =
            [Hidden::Kept, Hidden::Rounded].map(|hidden| refused(hidden, Some((j, by_the_rows))));
        println!("FP8 experts, step {j}, the row's least magnitude: {by:?}");
        assert!(
            by.iter()
                .all(|row| row.is_some_and(|n| n.contains("under-the-least"))),
            "step {j}: {by:?}"
        );
    }
    count
}

/// **A kernel that takes the neighbour's matrices for the first expert, or for the last one, is
/// refused in a step of any size.** Each has a row in which it counts alone. A step in which no row
/// happens to choose one of the two shows nothing of the other.
#[test]
fn another_expert_for_the_first_or_the_last_is_refused() {
    for (_, chosen) in SERVED {
        let s = RoutedSizes {
            experts: chosen + 3,
            chosen,
            ..SIZES
        };
        let (steps, held, one) = (body_of(s), Held::of(s), s.inner * s.hidden);
        let made = of_unit(&steps, &vec![1; held.0.len()], &held).expect("rows");
        ends_count(
            &steps,
            &made.sets[0],
            &held.0,
            &[(3, 2 * one), (4, one)],
            (1, s.experts),
        );
    }
}

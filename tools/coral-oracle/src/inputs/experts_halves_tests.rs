//! **The rows of the split experts show each listed mistake of each operator, and what GPU 1 may
//! have otherwise**, by the crate's own check: only the sum of both GPUs is judged, as on two
//! cards.
use super::*;
use crate::fused::{kernel, mistakes_over, shown, Hidden, PortsSaid};
use crate::inputs::shown::{laid, read_from, ItemPorts};
use crate::inputs::unit::cases as of_unit;
use crate::oracle::OpNode;
use crate::unit::{judge, OutputAnswer, UnitInputs, UnitItem, UnitOutput};

/// The sizes of the whole experts.
const SIZES: RoutedSizes = RoutedSizes {
    experts: 10,
    chosen: 4,
    hidden: 32,
    inner: 16,
    shared: true,
};
/// As many numbers inside as a served expert has, half of them on each GPU.
const WIDE: RoutedSizes = RoutedSizes {
    experts: 5,
    chosen: 2,
    hidden: 64,
    inner: 512,
    shared: true,
};

/// The ports, by GPU where both have one.
const X: [usize; 2] = [0, 1];
const IDS: [usize; 2] = [2, 3];
const SCORES: usize = IDS[0];
const WEIGHTS: usize = 4;
const GATE_UP: [usize; 2] = [5, 6];
const GATE: [usize; 2] = [7, 8];
const UP: [usize; 2] = [9, 10];
const DOWN: [usize; 2] = [11, 12];
const SHARED_DOWN: [usize; 2] = [13, 14];
const SHARE: usize = 15;

/// Puts an operator behind the others and gives its result as an operand.
type Put<'a> = &'a mut dyn FnMut(&str, &[usize], &[OpArg]) -> OpArg;

/// The body of one unit over both GPUs: the choice, each GPU's half of the products, and their
/// sums.
fn body(s: RoutedSizes) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as I};
    let mut all: Vec<UnitStep> = Vec::new();
    let mut step = |id: &str, words: &[usize], args: &[OpArg]| {
        all.push(UnitStep {
            id: id.into(),
            words: words.iter().map(|w| *w as u64).collect(),
            args: args.to_vec(),
        });
        B(all.len() - 1)
    };
    let (e, k, h, half) = (s.experts, s.chosen, s.hidden, s.inner / 2);
    let one = half * h;
    let part = |step: Put<'_>, q: usize| {
        let gates = step("coral/slice", &[e, 2 * one, 0, one], &[I(GATE_UP[q])]);
        let ups = step("coral/slice", &[e, 2 * one, one, one], &[I(GATE_UP[q])]);
        let gate = step(
            "coral/expert-product",
            &[e, k, h, half, 0, 0, e, 1, 0],
            &[I(X[q]), I(IDS[q]), gates],
        );
        let up = step(
            "coral/expert-product",
            &[e, k, h, half, 0, 0, e, 1, 0],
            &[I(X[q]), I(IDS[q]), ups],
        );
        let inner = step("coral/gated-silu", &[k * half, 0], &[gate, up]);
        step(
            "coral/expert-product",
            &[e, k, half, h, 1, 0, e, 1, 0],
            &[inner, I(IDS[q]), I(DOWN[q])],
        )
    };
    let parts = [part(&mut step, 0), part(&mut step, 1)];
    let each = step("coral/add", &[k * h, 2, 0], &parts);
    let routed = step("coral/expert-sum", &[k, h, 0], &[I(WEIGHTS), each]);
    let shared = |step: Put<'_>, q: usize| {
        let gate = step("coral/matmul", &[1, half, h, 0], &[I(X[q]), I(GATE[q])]);
        let up = step("coral/matmul", &[1, half, h, 0], &[I(X[q]), I(UP[q])]);
        let inner = step("coral/gated-silu", &[half, 0], &[gate, up]);
        step(
            "coral/matmul",
            &[1, h, half, 0],
            &[inner, I(SHARED_DOWN[q])],
        )
    };
    let parts = [shared(&mut step, 0), shared(&mut step, 1)];
    let down = step("coral/add", &[h, 2, 0], &parts);
    let logit = step("coral/matmul", &[1, 1, h, 1], &[I(X[0]), I(SHARE)]);
    let gated = step("coral/gated-sigmoid", &[1, h, 0], &[logit, down]);
    step("coral/add", &[h, 2, 0], &[routed, gated]);
    all
}

/// The same of a unit that chooses the experts itself: the scores stand at the port of the first
/// list, and nothing at those of the second list and the weights.
fn choosing(s: RoutedSizes) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as I};
    let (e, k) = (s.experts as u64, s.chosen as u64);
    let step = |id: &str, words: Vec<u64>, args: Vec<OpArg>| UnitStep {
        id: id.into(),
        words,
        args,
    };
    let own = [
        step("coral/expert-choice", vec![e, k, 0, 1, 1], vec![I(SCORES)]),
        step(
            "coral/expert-weights",
            vec![e, k, 0, 1, 1, 1, 1],
            vec![I(SCORES), B(0)],
        ),
    ];
    let behind = body(s).into_iter().map(|step| {
        let args = step.args.iter().map(|a| match *a {
            I(p) if IDS.contains(&p) => B(0),
            I(WEIGHTS) => B(1),
            I(p) => I(p),
            B(j) => B(j + 2),
        });
        UnitStep {
            args: args.collect(),
            ..step
        }
    });
    own.into_iter().chain(behind).collect()
}

/// The ports' weights; none for those that a row sets.
struct Held(Vec<Option<Vec<f64>>>);

impl Held {
    fn new(s: RoutedSizes) -> Held {
        let one = s.inner / 2 * s.hidden;
        let of = |seed: usize, n: usize, wide: usize| {
            let scale = 3.0 / (wide as f64).sqrt();
            Some(
                drawn(seed as u64, n)
                    .into_iter()
                    .map(|x| stored(x * scale))
                    .collect(),
            )
        };
        let mut all = vec![None; SHARE + 1];
        for q in [0, 1] {
            all[GATE_UP[q]] = of(10 + q, 2 * s.experts * one, s.hidden);
            all[GATE[q]] = of(20 + q, one, s.hidden);
            all[UP[q]] = of(30 + q, one, s.hidden);
            all[DOWN[q]] = of(40 + q, s.experts * one, s.inner);
            all[SHARED_DOWN[q]] = of(50 + q, one, s.inner);
        }
        all[SHARE] = of(60, s.hidden, s.hidden);
        Held(all)
    }

    /// The same for `steps`: a port that none of them reads holds no number.
    fn of(steps: &[UnitStep], s: RoutedSizes) -> Held {
        let mut held = Held::new(s);
        let read = |p: usize| {
            steps
                .iter()
                .any(|step| step.args.contains(&OpArg::Input(p)))
        };
        held.0
            .iter_mut()
            .enumerate()
            .filter(|(p, _)| !read(*p))
            .for_each(|(_, w)| *w = Some(vec![]));
        held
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

/// The rows' names, and what each port holds in each that is not its weight.
fn made(steps: &[UnitStep], held: &Held) -> (Vec<String>, Vec<ItemPorts>) {
    let joined = of_unit(steps, &vec![1; held.0.len()], held).expect("rows");
    let put: Vec<usize> = joined
        .sets
        .iter()
        .flat_map(|s| &s.put)
        .map(|(p, _)| *p)
        .collect();
    assert_eq!(
        put,
        vec![SHARE; joined.sets.len()],
        "the shared gate's row, in each set"
    );
    laid(&joined.sets, &held.0)
}

fn refs(all: &[Vec<Vec<f64>>]) -> Vec<UnitInputs<'_>> {
    all.iter()
        .map(|item| UnitInputs::of_tensors(&item.iter().map(Vec::as_slice).collect::<Vec<_>>()))
        .collect()
}

/// The sum, and in front of it both GPUs' lists where the unit makes the choice.
fn output(steps: &[UnitStep]) -> Vec<UnitOutput> {
    let lists = if steps[0].id == "coral/expert-choice" {
        2
    } else {
        0
    };
    let list = UnitOutput {
        of: OpArg::Body(0),
        elem: Elem::I32,
    };
    vec![list; lists]
        .into_iter()
        .chain([UnitOutput {
            of: OpArg::Body(steps.len() - 1),
            elem: Elem::Bf16,
        }])
        .collect()
}

#[test]
fn the_cases_of_the_split_experts_show_each_listed_mistake_and_no_right_result() {
    each_shows(&body(SIZES), SIZES, &[]);
}

/// **And where the unit chooses the experts itself**, by the scores that a row has.
#[test]
fn the_cases_of_the_split_experts_show_each_listed_mistake_behind_their_own_choice() {
    each_shows(&choosing(SIZES), SIZES, &[]);
}

/// The steps of the shared expert whose mistakes hide behind the routed ones: its function on each
/// GPU, and the product that gives its gate's number.
fn hidden_of_the_shared(steps: &[UnitStep], s: RoutedSizes) -> Vec<(usize, &'static str)> {
    let all = |id: &str, n: usize| {
        let of = steps
            .iter()
            .enumerate()
            .filter(|(_, step)| step.id == id && step.words[0] == n as u64);
        of.map(|(j, _)| j).collect::<Vec<_>>()
    };
    let silu = all("coral/gated-silu", s.inner / 2);
    assert_eq!(silu.len(), 2, "one on each GPU");
    let logit = steps
        .iter()
        .position(|s| s.id == "coral/matmul" && s.words[1] == 1)
        .expect("the gate's product");
    vec![
        (silu[0], "gelu"),
        (silu[1], "gelu"),
        (logit, "twice-the-result"),
    ]
}

/// **What stays unseen there over 512 numbers inside, where a row is too short to silence an
/// expert**: the shared expert's function with that of another model, on either GPU, and its gate's
/// number twice. The weights of a router are 1 in all, so no row can shut the routed experts, and
/// beside their result these three are under the limit. A unit that gets its weights has rows that
/// give them none, and shows all.
#[test]
fn three_mistakes_of_the_shared_expert_hide_behind_experts_that_the_unit_chooses() {
    let steps = choosing(WIDE);
    each_shows(&steps, WIDE, &hidden_of_the_shared(&steps, WIDE));
}

/// **A row that silences the routed expert shows all three**: as many numbers inside as a served
/// expert has, and a row with more numbers than both experts have gates, as a served row has. In
/// that one row the right kernel passes, and each of the three mistakes is refused, its hidden
/// steps kept or rounded.
#[test]
fn a_silenced_expert_lets_the_mistakes_of_the_shared_one_show() {
    const LONG: RoutedSizes = RoutedSizes {
        experts: 3,
        chosen: 2,
        hidden: 1_152,
        inner: 512,
        shared: true,
    };
    let steps = choosing(LONG);
    let mut held = Held::of(&steps, LONG);
    let mut gate = vec![0.0; LONG.hidden];
    (gate[LONG.hidden / 3], gate[0], gate[LONG.hidden - 1]) = (LOUD, 1.0, 1.0);
    let of = Ports::of(&steps).expect("the unit");
    let row = quiet(of.sizes, &|e| of.expert(&held, 0, e), &gate).expect("a silenced expert");
    held.0[SHARE] = Some(gate);
    held.0[SCORES] = Some(scored(LONG.experts, &row.ids, &row.weights));
    X.iter().for_each(|p| held.0[*p] = Some(row.x.clone()));
    let item: Vec<Vec<f64>> = held.0.into_iter().map(|w| w.expect("numbers")).collect();
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let (all, outputs) = ([item], output(&steps));
    let inputs = refs(&all);
    let right = |hidden: Hidden, wrong: Option<(usize, &crate::mistakes::Mistake)>| -> bool {
        let bytes = kernel(&steps, &outputs, &inputs, hidden, wrong).expect("a kernel");
        let stored = bytes[0].0.iter().map(|b| &*b.0).collect();
        let item = UnitItem {
            number: 0,
            inputs: inputs[0].clone(),
            stored,
        };
        let answers = judge(&nodes, &outputs, &[item]).expect("judged");
        let sum = answers.last().expect("the sum");
        println!(
            "QUIET {hidden:?}, {:?}: {:?} of the limit",
            wrong.map(|(j, m)| (m.name, j)),
            sum.worst.as_ref().map(|w| w.share)
        );
        answers.iter().all(OutputAnswer::right)
    };
    let listed = mistakes_over(
        &steps,
        PortsSaid {
            shared: &[false; SHARE + 1],
            absent: &[],
        },
        1,
    )
    .expect("the lists");
    for hidden in [Hidden::Kept, Hidden::Rounded] {
        assert!(right(hidden, None), "the right kernel, {hidden:?}");
        for (step, name) in hidden_of_the_shared(&steps, LONG) {
            let of = listed
                .iter()
                .find(|(j, m)| (*j, m.name) == (step, name))
                .expect("a listed mistake");
            assert!(
                !right(hidden, Some((step, of.1))),
                "{name} at step {step}, {hidden:?}"
            );
        }
    }
}

/// **And over 512 numbers inside**, where one of them is next to nothing in a sum of all.
#[test]
fn the_cases_of_the_split_experts_show_each_listed_mistake_at_a_served_width() {
    each_shows(&body(WIDE), WIDE, &[]);
}

/// Each mistake of the lists is refused in some row, but for those of `unseen`, by step and name.
fn each_shows(steps: &[UnitStep], s: RoutedSizes, unseen: &[(usize, &str)]) {
    let held = Held::of(steps, s);
    let (names, own) = made(steps, &held);
    let of = shown(steps, &output(steps), &read_from(&own, &held.0), 8)
        .expect("no right kernel is refused");
    let share = |s: &crate::fused::MistakeShown| s.best.map_or(f64::INFINITY, |w| w.share);
    let weakest = of
        .iter()
        .min_by(|a, b| share(a).total_cmp(&share(b)))
        .expect("a mistake");
    println!(
        "HALVES {} inside: {} rows, {} mistakes, the weakest {} at step {} is {:.2} of the limit in {}",
        s.inner,
        names.len(),
        of.len(),
        weakest.name,
        weakest.step,
        share(weakest),
        weakest.best.map_or("no row", |w| &names[w.item])
    );
    let alike: Vec<bool> = held.0.iter().map(Option::is_some).collect();
    let asked = mistakes_over(
        steps,
        PortsSaid {
            shared: &alike,
            absent: &[],
        },
        8,
    )
    .expect("the lists");
    let is_asked = |s: &crate::fused::MistakeShown| {
        asked.iter().any(|(j, m)| (*j, m.name) == (s.step, s.name))
    };
    let open = of.iter().filter(|s| s.refused.is_none() && is_asked(s));
    let open: Vec<_> = open.map(|s| (s.step, s.name)).collect();
    assert_eq!(open, unseen);
}

/// What GPU 1 may have otherwise: its ports by the row's own and the next row's.
type Otherwise = (&'static str, fn(&mut [Vec<f64>], &[Vec<f64>]));

const OTHERWISE: [Otherwise; 10] = [
    ("another choice", |own, _| {
        own[IDS[1]]
            .iter_mut()
            .for_each(|e| *e = (*e + 3.0) % SIZES.experts as f64)
    }),
    (
        "the other one of two that tie for the last place",
        |own, _| {
            let other = (0..SIZES.experts)
                .map(|e| e as f64)
                .find(|e| !own[IDS[1]].contains(e))
                .expect("an expert is left");
            own[IDS[1]][SIZES.chosen - 1] = other;
        },
    ),
    ("the next row's choice", |own, next| {
        own[IDS[1]] = next[IDS[1]].clone()
    }),
    ("two of its choices exchanged", |own, _| {
        own[IDS[1]].swap(0, 1)
    }),
    ("the next row's numbers", |own, next| {
        own[X[1]] = next[X[1]].clone()
    }),
    ("GPU 0's half of the routed experts", |own, _| {
        own[GATE_UP[1]] = own[GATE_UP[0]].clone();
        own[DOWN[1]] = own[DOWN[0]].clone();
    }),
    ("GPU 0's half of the shared expert", |own, _| {
        for of in [GATE, UP, SHARED_DOWN] {
            own[of[1]] = own[of[0]].clone();
        }
    }),
    ("its result left out", |own, _| {
        [DOWN[1], SHARED_DOWN[1]]
            .iter()
            .for_each(|p| own[*p].fill(0.0))
    }),
    ("its result twice", |own, _| {
        [DOWN[1], SHARED_DOWN[1]]
            .iter()
            .for_each(|p| own[*p].iter_mut().for_each(|x| *x *= 2.0));
    }),
    ("the shared expert's part alone left out", |own, _| {
        own[SHARED_DOWN[1]].fill(0.0)
    }),
];

/// A kernel that gets other numbers on GPU 1 is judged against the right ones.
#[test]
fn the_cases_of_the_split_experts_show_what_gpu_1_has_otherwise() {
    let (steps, held) = (body(SIZES), Held::new(SIZES));
    let (names, own) = made(&steps, &held);
    let whole = |row: &ItemPorts| {
        row.iter()
            .zip(&held.0)
            .map(|(x, w)| x.clone().or(w.clone()).expect("numbers"))
            .collect::<Vec<_>>()
    };
    let all: Vec<Vec<Vec<f64>>> = own.iter().map(whole).collect();
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let (outputs, inputs) = (output(&steps), read_from(&own, &held.0));
    for (what, change) in OTHERWISE {
        let mut other = all.clone();
        for (i, own) in other.iter_mut().enumerate() {
            change(own, &all[(i + 1) % all.len()]);
        }
        let bytes =
            kernel(&steps, &outputs, &refs(&other), Hidden::Rounded, None).expect("a kernel");
        let by = (0..all.len()).filter(|i| {
            let stored = bytes[*i].0.iter().map(|b| &*b.0).collect();
            let item = UnitItem {
                number: *i,
                inputs: inputs[*i].clone(),
                stored,
            };
            !judge(&nodes, &outputs, &[item]).expect("judged")[0].right()
        });
        let by: Vec<&str> = by.map(|i| names[i].as_str()).collect();
        println!(
            "HALVES: GPU 1 has {what}: {} of {} rows, {by:?}",
            by.len(),
            all.len()
        );
        assert!(!by.is_empty(), "GPU 1 has {what}: in no row");
    }
}

/// **One list came to both GPUs, and the second one goes by another.** Where it stores the list
/// that it went by, that is another one than the first GPU's and is refused as a list. Where it
/// stores the right one, the sum shows it. And the last expert, whose matrices have the highest
/// addresses, is chosen with a weight that shows: a GPU that takes the one before it is refused.
#[test]
fn a_second_gpu_that_goes_by_another_list_is_refused() {
    let (steps, given) = (choosing(SIZES), body(SIZES));
    let held = Held::of(&steps, SIZES);
    let (names, own) = made(&steps, &held);
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("words")).collect();
    let (outputs, inputs) = (output(&steps), read_from(&own, &held.0));
    let last = (SIZES.experts - 1) as f64;
    // What the unit chose, and the same step as a unit that gets the lists: there the second GPU
    // can have another one.
    let first = kernel(&steps, &outputs, &inputs, Hidden::Kept, None).expect("a kernel");
    let list = |i: usize| -> Vec<f64> { Elem::I32.values(&first[i].0[0].0) };
    let by = |change: &dyn Fn(usize, &[f64]) -> Vec<f64>, told: bool| -> Vec<Vec<bool>> {
        let row = |i: usize| {
            let (ids, scores) = (list(i), own[i][SCORES].clone().expect("scores"));
            let weights = crate::oracle::experts::weights(&scores, &ids, true, (1, 1))
                .expect("weights")
                .values;
            let mut ports: Vec<Vec<f64>> = own[i]
                .iter()
                .zip(&held.0)
                .map(|(x, w)| x.clone().or(w.clone()).unwrap_or_default())
                .collect();
            (ports[IDS[1]], ports[WEIGHTS]) = (change(i, &ids), weights);
            ports[IDS[0]] = ids;
            ports
        };
        let all: Vec<Vec<Vec<f64>>> = (0..own.len()).map(row).collect();
        let sums =
            kernel(&given, &output(&given), &refs(&all), Hidden::Rounded, None).expect("a kernel");
        let bytes = |ids: &[f64]| {
            ids.iter()
                .flat_map(|e| Elem::I32.encode(*e))
                .collect::<Vec<u8>>()
        };
        let judged = |i: usize| {
            let other = bytes(&all[i][IDS[usize::from(told)]]);
            let (own, sum) = (bytes(&all[i][IDS[0]]), &*sums[i].0[0].0);
            let item = UnitItem {
                number: i,
                inputs: inputs[i].clone(),
                stored: vec![&own, &other, sum],
            };
            judge(&nodes, &outputs, &[item])
                .expect("judged")
                .iter()
                .map(OutputAnswer::right)
                .collect()
        };
        (0..all.len()).map(judged).collect()
    };
    let refused =
        |answers: &[Vec<bool>], output: usize| answers.iter().filter(|a| !a[output]).count();
    assert!(
        by(&|_, ids| ids.to_vec(), true)
            .iter()
            .flatten()
            .all(|right| *right),
        "the same list on both"
    );
    // Told as it is, no row takes it for one choice; told as the first GPU's, the sum is refused in
    // some.
    let next = |_: usize, ids: &[f64]| {
        ids.iter()
            .map(|e| (e + 3.0) % (last + 1.0))
            .collect::<Vec<_>>()
    };
    assert_eq!(refused(&by(&next, true), 1), own.len());
    let hidden = by(&next, false);
    assert_eq!((refused(&hidden, 0), refused(&hidden, 1)), (0, 0));
    println!(
        "HALVES: another list on GPU 1, not told: {} of {} rows",
        refused(&hidden, 2),
        own.len()
    );
    assert!(refused(&hidden, 2) > 0);
    let before_last = |_: usize, ids: &[f64]| {
        let other = (0..SIZES.experts)
            .rev()
            .map(|e| e as f64)
            .find(|e| !ids.contains(e))
            .expect("an expert is left");
        ids.iter()
            .map(|e| if *e == last { other } else { *e })
            .collect::<Vec<_>>()
    };
    let of_last = by(&before_last, false);
    let rows: Vec<&str> = (0..own.len())
        .filter(|i| !of_last[*i][2])
        .map(|i| names[i].as_str())
        .collect();
    println!("HALVES: the last expert taken for another on GPU 1: {rows:?}");
    assert!(
        !rows.is_empty(),
        "no row chooses the last expert with a weight that shows"
    );
}

/// The scores give the list and the weights that they were made from.
#[test]
fn the_scores_give_the_choice_that_they_are_made_from() {
    let (ids, weights) = ([7, 0, 9, 4], [0.4, 0.3, 0.2, 0.1]);
    let scores = scored(10, &ids, &weights);
    assert_eq!(
        crate::oracle::experts::best(&scores, 4)
            .expect("a choice")
            .values,
        ids.map(|e| e as f64)
    );
    let got = crate::oracle::experts::weights(&scores, &ids.map(|e| e as f64), true, (1, 1))
        .expect("weights")
        .values;
    assert!(
        got.iter().zip(weights).all(|(a, b)| (a - b).abs() < 0.01),
        "{got:?}"
    );
    let alone = scored(10, &ids, &[0.0, 0.0, 1.0, 0.0]);
    assert_eq!(
        crate::oracle::experts::best(&alone, 4)
            .expect("a choice")
            .values,
        [9.0, 0.0, 4.0, 7.0]
    );
}

/// Lists and weights of two choices are no such unit.
#[test]
fn a_unit_with_two_choices_is_not_taken() {
    let (good, held) = (choosing(SIZES), Held::new(SIZES));
    let of = |steps: &[UnitStep]| cases(steps, SHARE + 1, &held).is_some();
    assert!(of(&good));
    let sum = good
        .iter()
        .position(|s| s.id == "coral/expert-sum")
        .expect("the sum");
    let mut bad = good.clone();
    bad[sum].args[0] = OpArg::Input(WEIGHTS);
    assert!(
        !of(&bad),
        "weights that are given beside a choice that is made"
    );
    let mut bad = good.clone();
    bad[1].args[0] = OpArg::Input(WEIGHTS);
    assert!(!of(&bad), "weights of other scores");
    let mut bad = good.clone();
    bad[1].words[5] = 0;
    assert!(!of(&bad), "weights that are not divided by their sum");
}

/// Each half's first and last inner number leads in a row of its own.
#[test]
fn each_end_of_each_half_leads_in_a_row() {
    let (names, _) = made(&body(SIZES), &Held::new(SIZES));
    for name in [
        "first-inner",
        "last-inner of GPU 0",
        "first-inner of GPU 1",
        "last-inner",
    ] {
        for name in [name.to_string(), format!("shared-{name}")] {
            assert!(names.contains(&name), "{name}: {names:?}");
        }
    }
}

/// A unit whose shared gate reads a row of its own is not taken: nobody would write that port.
#[test]
fn a_shared_gate_over_another_port_is_no_such_unit() {
    let (mut steps, held) = (body(SIZES), Held::new(SIZES));
    let logit = steps
        .iter()
        .position(|s| s.id == "coral/matmul" && s.words[1] == 1)
        .expect("the gate's product");
    assert!(cases(&steps, SHARE + 1, &held).is_some());
    steps[logit].args[0] = OpArg::Input(X[1]);
    assert!(
        cases(&steps, SHARE + 1, &held).is_some(),
        "the other GPU's copy of the row"
    );
    steps[logit].args[0] = OpArg::Input(SHARE + 1);
    assert!(cases(&steps, SHARE + 2, &held).is_none());
}

//! **The rows of routed experts beside one without a gate, in two pieces, show each mistake that
//! the unit's operators list**, by the crate's own check; and a kernel that takes one piece's
//! matrix for the other's.
use super::*;
use crate::fused::{mistakes_over, Hidden, KernelOutputs, UnitOverInputs, PortsSaid};
use crate::inputs::shown::{laid, read_from};
use crate::inputs::experts::tests::{ends_count, SERVED};
use crate::inputs::unit::cases as of_unit;
use crate::unit::UnitOutput;

/// The sizes of the routed experts; a piece of the shared one has as many numbers inside.
const SIZES: RoutedSizes = RoutedSizes {
    experts: 10,
    chosen: 4,
    hidden: 32,
    inner: 16,
    shared: false,
};
/// As many numbers inside as a served expert has: one of them is next to nothing in a sum of all.
const WIDE: RoutedSizes = RoutedSizes {
    experts: 5,
    chosen: 2,
    hidden: 64,
    inner: 512,
    shared: false,
};

/// The proportions of the served unit with a router, DeepSeek-V2-Lite's: a row one and a half times
/// as long as an expert is wide. The row has to steer the router beside all that it says to the
/// experts.
const SERVED_SHAPE: RoutedSizes = RoutedSizes {
    experts: 5,
    chosen: 2,
    hidden: 192,
    inner: 128,
    shared: false,
};

/// The ports: the row, the experts, their weights, their gates and ups in one, their downs; and by
/// piece the shared one's gate, up and down.
const X: usize = 0;
const IDS: usize = 1;
const WEIGHTS: usize = 2;
const GATE_UP: usize = 3;
const DOWN: usize = 4;
const PIECE: [[usize; 3]; 2] = [[5, 6, 7], [8, 9, 10]];

/// The body as `halved_sum` in the kernels' shared parts states it, with the matrices of the shared
/// expert's pieces at `pieces`.
fn body(s: RoutedSizes, pieces: [[usize; 3]; 2]) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as I};
    let step = |id: &str, words: &[usize], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.iter().map(|w| *w as u64).collect(),
        args: args.to_vec(),
    };
    let (e, k, h, i) = (s.experts, s.chosen, s.hidden, s.inner);
    let mut all = vec![
        step("coral/slice", &[e, 2 * i * h, 0, i * h], &[I(GATE_UP)]),
        step("coral/slice", &[e, 2 * i * h, i * h, i * h], &[I(GATE_UP)]),
        step(
            "coral/expert-product",
            &[e, k, h, i, 0, 0, e, 1, 0],
            &[I(X), I(IDS), B(0)],
        ),
        step(
            "coral/expert-product",
            &[e, k, h, i, 0, 0, e, 1, 0],
            &[I(X), I(IDS), B(1)],
        ),
        step("coral/gated-silu", &[k * i, 0], &[B(2), B(3)]),
        step(
            "coral/expert-product",
            &[e, k, i, h, 1, 0, e, 1, 0],
            &[B(4), I(IDS), I(DOWN)],
        ),
        step("coral/expert-sum", &[k, h, 0], &[I(WEIGHTS), B(5)]),
    ];
    for [gate, up, down] in pieces {
        let n = all.len();
        all.extend([
            step("coral/matmul", &[1, i, h, 0], &[I(X), I(gate)]),
            step("coral/matmul", &[1, i, h, 0], &[I(X), I(up)]),
            step("coral/gated-silu", &[i, 0], &[B(n), B(n + 1)]),
            step("coral/matmul", &[1, h, i, 0], &[B(n + 2), I(down)]),
        ]);
    }
    all.push(step("coral/add", &[h, 2, 0], &[B(10), B(14)]));
    all.push(step("coral/add", &[h, 2, 0], &[B(6), B(15)]));
    all
}

/// The router's matrix where the unit takes its experts from the row, at the port that has their
/// list where it does not; the ports behind it stand one place before.
const ROUTER: usize = IDS;

/// The body as `routed_halved_sum` in the kernels' shared parts states it: [`body`] behind the
/// router's three steps.
fn routed_body(s: RoutedSizes, pieces: [[usize; 3]; 2]) -> Vec<UnitStep> {
    use OpArg::{Body as B, Input as I};
    let step = |id: &str, words: &[usize], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.iter().map(|w| *w as u64).collect(),
        args: args.to_vec(),
    };
    let (e, k) = (s.experts, s.chosen);
    let mut all = vec![
        step("coral/matmul", &[1, e, s.hidden, 1], &[I(X), I(ROUTER)]),
        step("coral/expert-choice", &[e, k, 0, 1, 1], &[B(0)]),
        step(
            "coral/expert-weights",
            &[e, k, 0, 0, 1, 1, 1],
            &[B(0), B(1)],
        ),
    ];
    all.extend(body(s, pieces).into_iter().map(|mut of| {
        for arg in &mut of.args {
            *arg = match *arg {
                I(IDS) => B(1),
                I(WEIGHTS) => B(2),
                I(p) if p > WEIGHTS => I(p - 1),
                I(p) => I(p),
                B(j) => B(j + 3),
            };
        }
        of
    }));
    all
}

/// The body as `routed_halved_sum` states it where the router's product stands in front of the
/// unit: [`routed_body`] with the scores at the port that has the router's matrix there.
fn scored_body(s: RoutedSizes, pieces: [[usize; 3]; 2]) -> Vec<UnitStep> {
    let mut all = routed_body(s, pieces);
    all.remove(0);
    for arg in all.iter_mut().flat_map(|of| &mut of.args) {
        *arg = match *arg {
            OpArg::Body(0) => OpArg::Input(ROUTER),
            OpArg::Body(j) => OpArg::Body(j - 1),
            port @ OpArg::Input(_) => port,
        };
    }
    all
}

/// The ports' weights; none for those that a row sets.
struct Held(Vec<Option<Vec<f64>>>);

impl Held {
    /// Weights of about the size `by`.
    fn new(s: RoutedSizes, by: f64) -> Held {
        let one = s.inner * s.hidden;
        let of = |seed: u64, n: usize| {
            Some(drawn(seed, n).into_iter().map(|x| stored(x * by)).collect())
        };
        let mut all = vec![
            None,
            None,
            None,
            of(1, 2 * s.experts * one),
            of(2, s.experts * one),
        ];
        all.extend((0..6).map(|k| of(3 + k, one)));
        Held(all)
    }

    /// The same for [`routed_body`].
    fn routed(s: RoutedSizes, by: f64) -> Held {
        let mut all = Held::new(s, by).0;
        all.remove(WEIGHTS);
        all[ROUTER] = Some(
            drawn(9, s.experts * s.hidden)
                .into_iter()
                .map(|x| stored(x * by))
                .collect(),
        );
        Held(all)
    }

    /// The same for [`scored_body`].
    fn scored(s: RoutedSizes, by: f64) -> Held {
        let mut all = Held::routed(s, by).0;
        all[ROUTER] = None;
        Held(all)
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

fn by(s: RoutedSizes) -> f64 {
    3.0 / (s.hidden as f64).sqrt()
}

/// Each listed mistake of each step is refused in some row, of the kernel that keeps its hidden
/// steps and of the one that rounds them; and the right one in none. So is a kernel that reads a
/// matrix of one piece in the place of the other's, or that takes a piece twice or not at all.
fn all_show(s: RoutedSizes, held: &Held, body: fn(RoutedSizes, [[usize; 3]; 2]) -> Vec<UnitStep>) {
    let steps = body(s, PIECE);
    // The router's steps in front, whose choice is an output too.
    let more = steps.len() - 17;
    let made = of_unit(&steps, &vec![1; held.0.len()], held).expect("rows");
    assert_eq!(made.left_out, [""; 0], "every row is made");
    let loud = 1 + if s.chosen > 2 {
        2 * s.chosen.div_ceil(2)
    } else {
        0
    };
    let scored = usize::from(more == 2);
    assert_eq!(
        made.sets.len(),
        3 + loud + scored,
        "the rows, two loads for a kernel that works by expert, the loud ones, and the choice's own by scores"
    );
    let (names, own) = laid(&made.sets, &held.0);
    let inputs = read_from(&own, &held.0);
    let mut outputs = vec![UnitOutput {
        of: OpArg::Body(steps.len() - 1),
        elem: Elem::Bf16,
    }];
    if more > 0 {
        outputs.push(UnitOutput {
            of: OpArg::Body(more - 2),
            elem: Elem::I32,
        });
    }
    let right_one = UnitOverInputs::of(&steps, &outputs, &inputs).expect("the unit");
    let refused = |bytes: &[KernelOutputs]| -> Vec<&str> {
        let right = |i: &usize| {
            let said = right_one.judge(*i, &bytes[*i..i + 1]).expect("judged");
            said.iter().all(|output| output.right())
        };
        (0..names.len())
            .filter(|i| !right(i))
            .map(|i| names[i].as_str())
            .collect()
    };
    let by = |hidden: Hidden, wrong| {
        refused(
            &right_one
                .kernel(0..names.len(), hidden, wrong)
                .expect("a kernel"),
        )
    };
    for hidden in [Hidden::Kept, Hidden::Rounded] {
        assert_eq!(by(hidden, None), [""; 0], "a right kernel, {hidden:?}");
    }
    let alike: Vec<bool> = held.0.iter().map(Option::is_some).collect();
    let mut hides = Vec::new();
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
            [Hidden::Kept, Hidden::Rounded].map(|hidden| by(hidden, Some((j, mistake))));
        let both: Vec<&str> = kept
            .into_iter()
            .filter(|name| rounded.contains(name))
            .collect();
        println!("step {j} {} {}: {both:?}", steps[j].id, mistake.name);
        // Each piece's own row tells it, however many numbers the shared expert has.
        for (_, k) in [(9, 0), (13, 1)]
            .into_iter()
            .filter(|(at, _)| at + more == j && mistake.name == "gelu")
        {
            let low = format!("shared-low-gate of piece {k}");
            assert!(
                both.contains(&low.as_str()),
                "step {j} gelu: {low} lets it pass"
            );
        }
        // With laid scores the last expert has a row of its own.
        if more == 2 && mistake.name == "last-expert-left-out" {
            assert!(both.contains(&"last-expert"), "step {j}: {both:?}");
        }
        if both.is_empty() {
            hides.push(format!("step {j} {}: {}", steps[j].id, mistake.name));
        }
    }
    assert!(hides.is_empty(), "{hides:#?}");
    // Bodies that a kernel could compute in the place of this one: a matrix of the other piece, one
    // piece twice, and one left out, as one times a weight of 0 is that belongs to a routed expert.
    let mut others = Vec::new();
    for (piece, k) in [0, 1]
        .into_iter()
        .flat_map(|piece| (0..3).map(move |k| (piece, k)))
    {
        let mut other = PIECE;
        other[piece][k] = PIECE[1 - piece][k];
        others.push((
            format!("piece {piece} with matrix {k} of the other"),
            body(s, other),
        ));
    }
    for of in [[10, 10], [14, 14]] {
        let mut twice = steps.clone();
        twice[15 + more].args = of.map(|of| OpArg::Body(of + more)).to_vec();
        others.push((format!("step {} twice", of[0]), twice));
    }
    for of in [10, 14] {
        let mut alone = steps.clone();
        (alone[15 + more].args, alone[15 + more].words) =
            (vec![OpArg::Body(of + more)], vec![s.hidden as u64, 1, 0]);
        others.push((format!("step {of} alone"), alone));
    }
    for (name, wrong) in others {
        let wrong = UnitOverInputs::of(&wrong, &outputs, &inputs).expect("the unit");
        let rows = refused(
            &wrong
                .kernel(0..names.len(), Hidden::Kept, None)
                .expect("a kernel"),
        );
        println!("{name}: {rows:?}");
        assert!(rows.contains(&"shared"), "{name}: {rows:?}");
    }
}

#[test]
fn the_cases_of_the_unit_show_each_listed_mistake_and_a_piece_taken_for_the_other() {
    all_show(SIZES, &Held::new(SIZES, by(SIZES)), body);
}

/// The same where the unit's router takes the experts from the row itself.
#[test]
fn the_cases_of_a_unit_with_a_router_show_each_listed_mistake() {
    all_show(SIZES, &Held::routed(SIZES, by(SIZES)), routed_body);
}

/// The same in the proportions of the served one.
#[test]
fn each_mistake_of_a_unit_with_a_router_shows_in_the_served_proportions() {
    let s = SERVED_SHAPE;
    all_show(s, &Held::routed(s, by(s)), routed_body);
}

/// The same where the unit takes its experts by scores from a port: no row's numbers have to steer
/// a router.
#[test]
fn the_cases_of_a_unit_with_scores_show_each_listed_mistake() {
    all_show(SIZES, &Held::scored(SIZES, by(SIZES)), scored_body);
}

/// The same in the proportions of the served one.
#[test]
fn each_mistake_of_a_unit_with_scores_shows_in_the_served_proportions() {
    let s = SERVED_SHAPE;
    all_show(s, &Held::scored(s, by(s)), scored_body);
}

/// The same over 512 numbers inside.
#[test]
fn each_mistake_of_a_unit_with_scores_shows_at_a_served_width() {
    all_show(WIDE, &Held::scored(WIDE, by(WIDE)), scored_body);
}

/// **By scores the first and the last row lay what they are made for**: a row's numbers are those
/// of the unit that is given its experts, and its scores take the same ones.
#[test]
fn a_row_with_scores_keeps_its_numbers_and_takes_its_experts() {
    let (given, scored) = (Held::new(SIZES, by(SIZES)), Held::scored(SIZES, by(SIZES)));
    let rows = |body: Vec<UnitStep>, held: &Held| {
        let made = of_unit(&body, &vec![1; held.0.len()], held).expect("rows");
        made.sets[0].cases.clone()
    };
    let (given, scored) = (
        rows(body(SIZES, PIECE), &given),
        rows(scored_body(SIZES, PIECE), &scored),
    );
    let of = |row: &InputCase, port: usize| match &row.items[0][port] {
        PortNumbers::Of(all) => all.clone(),
        other => panic!("{} lays {other:?} at port {port}", row.name),
    };
    let mut both = 0;
    for row in &scored {
        let Some(as_given) = given.iter().find(|r| r.name == row.name) else {
            let own = row.name.starts_with("low-gate led by") || row.name == "last-expert";
            assert!(own, "{}", row.name);
            continue;
        };
        assert_eq!(of(row, X), of(as_given, X), "{}", row.name);
        let sorted = |mut all: Vec<f64>| {
            all.sort_by(f64::total_cmp);
            all
        };
        let taken = crate::oracle::experts::best(&of(row, ROUTER), SIZES.chosen).expect("a choice");
        assert_eq!(
            sorted(taken.values),
            sorted(of(as_given, IDS)),
            "{}",
            row.name
        );
        both += 1;
    }
    // All but the two that the shared expert hides.
    assert_eq!(both, given.len() - 2);
}

/// **A router that scores all experts alike has no row that takes the wanted ones**, and each is
/// left out by its name: a row is asked only if its stored numbers take the experts that it is made
/// for.
#[test]
fn a_router_that_tells_no_expert_from_another_leaves_its_rows_out() {
    let mut held = Held::routed(SIZES, by(SIZES));
    let line = held.0[ROUTER].as_ref().expect("a matrix")[..SIZES.hidden].to_vec();
    let all = held.0[ROUTER].as_mut().expect("a matrix");
    all.chunks_exact_mut(SIZES.hidden)
        .for_each(|of| of.copy_from_slice(&line));
    let made = of_unit(&routed_body(SIZES, PIECE), &vec![1; held.0.len()], &held);
    let why = made.expect_err("no row takes its experts");
    assert!(
        why.contains("row alone0: the router does not take its experts"),
        "{why}"
    );
}

/// Over 512 numbers inside, where one of them is next to nothing in a sum of all.
#[test]
fn each_mistake_shows_at_a_served_width_too() {
    all_show(WIDE, &Held::new(WIDE, by(WIDE)), body);
}

/// **A row that these matrices give no numbers for is left out by its name**, and the others are
/// asked: a shared expert that gives nothing.
#[test]
fn a_shared_expert_that_gives_nothing_is_told() {
    let mut held = Held::new(SIZES, by(SIZES));
    PIECE
        .iter()
        .for_each(|[_, _, down]| held.0[*down].as_mut().expect("a matrix").fill(0.0));
    let made = of_unit(&body(SIZES, PIECE), &vec![1; held.0.len()], &held).expect("rows");
    assert!(
        made.left_out
            .iter()
            .any(|why| why.starts_with("row alone0: ") && why.contains("give nothing")),
        "{:?}",
        made.left_out
    );
    assert!(made.sets[0].cases.iter().any(|r| r.name == "shared"));
}

/// Other units are not taken: the experts' sum alone, and one with a shared expert whose gate opens
/// it.
#[test]
fn another_unit_is_not_taken() {
    let held = Held::new(SIZES, by(SIZES));
    assert!(cases(&body(SIZES, PIECE)[..7], held.0.len(), &held).is_none());
    assert!(cases(&body(SIZES, PIECE)[..15], held.0.len(), &held).is_none());
    assert!(
        super::super::cases(&body(SIZES, PIECE), held.0.len(), &held).is_none(),
        "nor is this one a unit with a gate"
    );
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
    for s in SERVED
        .map(|(experts, chosen)| RoutedSizes {
            experts,
            chosen,
            ..SIZES
        })
        .into_iter()
        .chain(wide)
    {
        let (steps, held, one) = (body(s, PIECE), Held::new(s, by(s)), s.inner * s.hidden);
        let made = of_unit(&steps, &vec![1; held.0.len()], &held).expect("rows");
        ends_count(
            &steps,
            &made.sets[0],
            &held.0,
            &[(GATE_UP, 2 * one), (DOWN, one)],
            (IDS, s.experts),
        );
    }
}

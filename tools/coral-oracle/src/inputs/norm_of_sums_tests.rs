use super::*;
use crate::fused::tests::units;
use crate::fused::{items_of, kernel, mistakes, Hidden};
use crate::inputs::shown::{as_read, read_from, weights};
use crate::inputs::unit::cases as unit_rows;
use crate::judge::stored::Elem;
use crate::mistakes::{norm_plus_one, tensor, Items, Mistake};
use crate::unit::{judge, UnitOutput};

const NORM: &str = "coral/rms-norm-plus-one";
const WIDTH: usize = 5376;

/// Gemma 3's norms around the two residual adds of a layer, by the two kernels that round the
/// residual once. Ports: the attention's row and that norm's weight, the residual, then, of the
/// second kernel, the MLP's row and that norm's weight, and the last norm's weight.
struct Layer {
    name: &'static str,
    steps: Vec<UnitStep>,
    /// The steps that an output holds.
    stored: &'static [usize],
    /// By port, the weight.
    weights: Vec<Option<Vec<f64>>>,
}

impl Unit for Layer {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        self.weights[port]
            .as_ref()
            .map(|w| w[from..from + count].to_vec())
    }

    fn largest(&self, _: usize) -> Option<u64> {
        None
    }

    fn items(&self) -> usize {
        1
    }

    fn members(&self, _: usize, _: usize) -> usize {
        1
    }

    fn request(&self, item: usize) -> usize {
        item
    }
}

fn input(i: usize) -> OpArg {
    OpArg::Input(i)
}

fn norm(row: OpArg, weight: usize) -> UnitStep {
    UnitStep {
        id: NORM.into(),
        words: vec![1, WIDTH as u64, 1, 1_000_000, 0],
        args: vec![row, input(weight)],
    }
}

fn add(a: OpArg, b: OpArg) -> UnitStep {
    UnitStep {
        id: "coral/add".into(),
        words: vec![WIDTH as u64, 2, 0],
        args: vec![a, b],
    }
}

/// The made weights of a unit. A mistake moves a result by the weight at its place, so what a row
/// shows goes by them.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Weights {
    /// Up to a quarter.
    Quarter,
    /// About 0.01, as many a checkpoint's.
    Hundredth,
    /// As in Gemma 3's first layers: `1 + w` is about 0.05 in the inner norms and 4 in the last
    /// one.
    First,
    /// As in its last layers: 150 and 3.
    Last,
}

const ALL: [Weights; 4] = [
    Weights::Quarter,
    Weights::Hundredth,
    Weights::First,
    Weights::Last,
];

/// The weight at `port`, of an inner norm or of the last one.
fn weight(port: usize, all: Weights, last: bool) -> Vec<f64> {
    let mut w = weights(WIDTH);
    // Turned against each other: two ports with one weight could be exchanged unseen.
    w.rotate_left(port * 77);
    let of = |(i, w): (usize, f64)| match (all, last) {
        (Weights::Quarter, _) => w,
        // Some are small there too, and only those show whether the 1 is added.
        (Weights::Last, false) if i % 64 == 0 => w,
        (Weights::Hundredth, _) => w / 16.0,
        (Weights::First, false) => w / 2.0 - 0.95,
        (Weights::First, true) => 3.0 + 8.0 * w,
        (Weights::Last, false) => 150.0 + 300.0 * w,
        (Weights::Last, true) => 2.0 + 4.0 * w,
    };
    w.into_iter()
        .enumerate()
        .map(|x| Elem::Bf16.round(of(x)))
        .collect()
}

/// `y = norm(r + norm(a))`, the sum stored nowhere.
fn behind_the_attention(all: Weights) -> Layer {
    let steps = vec![
        norm(input(0), 1),
        add(input(2), OpArg::Body(0)),
        norm(OpArg::Body(1), 3),
    ];
    let weights = vec![
        None,
        Some(weight(1, all, false)),
        None,
        Some(weight(3, all, true)),
    ];
    Layer {
        name: "behind the attention",
        steps,
        stored: &[2],
        weights,
    }
}

/// `h = (r + norm(a)) + norm(b)` and `y = norm(h)`.
fn behind_the_mlp(all: Weights) -> Layer {
    let sum = || add(OpArg::Body(1), OpArg::Body(2));
    let first = vec![
        norm(input(0), 1),
        add(input(2), OpArg::Body(0)),
        norm(input(3), 4),
        sum(),
    ];
    let steps = [first, vec![norm(OpArg::Body(3), 5), sum()]].concat();
    let weights = [
        [None, Some(weight(1, all, false)), None],
        [
            None,
            Some(weight(4, all, false)),
            Some(weight(5, all, true)),
        ],
    ]
    .concat();
    Layer {
        name: "behind the MLP",
        steps,
        stored: &[4, 5],
        weights,
    }
}

/// The norm by `1 + w` whose sum of squares lacks a lane's eight numbers: those around the row's
/// largest one, or the last ones.
fn without_a_lane(words: &[u64], items: &Items<'_>, last: bool) -> Result<Vec<f64>, String> {
    let (x, w) = (tensor(items.own(), 0)?, tensor(items.own(), 1)?);
    let largest = (0..x.len())
        .max_by(|&i, &j| x[i].abs().total_cmp(&x[j].abs()))
        .unwrap_or(0)
        / 8;
    let lost = if last { (x.len() - 1) / 8 } else { largest };
    let kept: f64 = x
        .iter()
        .enumerate()
        .filter(|(i, _)| i / 8 != lost)
        .map(|(_, x)| x * x)
        .sum();
    let scale = 1.0 / (kept / x.len() as f64 + words[2] as f64 / words[3] as f64).sqrt();
    Ok(x.iter()
        .zip(w)
        .map(|(x, w)| x * scale * (1.0 + w))
        .collect())
}

/// What no list has of a norm by `1 + w`.
const LANES: &[Mistake] = &[
    Mistake {
        name: "largest-lane-left-out-of-the-mean",
        wrong: |words, items| without_a_lane(words, items, false),
    },
    Mistake {
        name: "last-lane-left-out-of-the-mean",
        wrong: |words, items| without_a_lane(words, items, true),
    },
];

/// A layer's rows, each with what its ports hold.
struct Asked {
    layer: Layer,
    rows: Vec<InputCase>,
    held: Vec<Vec<Option<Vec<f64>>>>,
    outputs: Vec<UnitOutput>,
}

impl Asked {
    fn of(layer: Layer) -> Asked {
        let joined =
            unit_rows(&layer.steps, &vec![WIDTH; layer.weights.len()], &layer).expect("rows");
        assert_eq!(joined.left_out, Vec::<String>::new(), "{}", layer.name);
        let forms = vec![(WIDTH, Elem::Bf16); layer.weights.len()];
        let held = as_read(&joined.sets, &layer.weights, &forms);
        let rows: Vec<InputCase> = joined.sets.into_iter().flat_map(|s| s.cases).collect();
        let outputs = layer
            .stored
            .iter()
            .map(|j| UnitOutput {
                of: OpArg::Body(*j),
                elem: Elem::Bf16,
            })
            .collect();
        Asked {
            layer,
            rows,
            held,
            outputs,
        }
    }

    /// The first row in which what the kernel `steps` stores is refused, both where it rounds what
    /// it does not store and where it does not; `None`: one of the two passes.
    fn refused(&self, steps: &[UnitStep], wrong: Option<(usize, &Mistake)>) -> Option<&str> {
        let nodes: Vec<_> = self
            .layer
            .steps
            .iter()
            .map(|s| s.node().expect("a node"))
            .collect();
        let of = |hidden| {
            self.held.chunks(8).enumerate().find_map(|(part, held)| {
                let inputs = read_from(held, &self.layer.weights);
                let bytes = kernel(steps, &self.outputs, &inputs, hidden, wrong).expect("runs");
                let answers =
                    judge(&nodes, &self.outputs, &items_of(&inputs, &bytes)).expect("judged");
                answers
                    .iter()
                    .filter_map(|a| a.refused.as_ref().map(|r| 8 * part + r.0))
                    .min()
            })
        };
        let (kept, rounded) = (of(Hidden::Kept), of(Hidden::Rounded));
        kept.zip(rounded)
            .map(|(a, b)| self.rows[a.max(b)].name.as_str())
    }

    /// Whether the right kernel is refused in some row, whether it rounds what it does not store or
    /// not.
    fn right_is_refused(&self) -> bool {
        let inputs = read_from(&self.held, &self.layer.weights);
        let nodes: Vec<_> = self
            .layer
            .steps
            .iter()
            .map(|s| s.node().expect("a node"))
            .collect();
        [Hidden::Kept, Hidden::Rounded].into_iter().any(|hidden| {
            let bytes =
                kernel(&self.layer.steps, &self.outputs, &inputs, hidden, None).expect("runs");
            let answers = judge(&nodes, &self.outputs, &items_of(&inputs, &bytes)).expect("judged");
            answers.iter().any(|a| a.refused.is_some())
        })
    }
}

/// A kernel with other operands than the unit's: what it does, and its steps.
type Rewired = (&'static str, fn(&mut Vec<UnitStep>));

const OF_BOTH: [Rewired; 3] = [
    (
        "the attention's row goes into the sum without its norm",
        |s| s[1].args[1] = input(0),
    ),
    (
        "the attention's norm is added twice, the residual not at all",
        |s| s[1].args[0] = s[1].args[1],
    ),
    ("the last norm has the attention's weight", |s| {
        let at = s.iter().rposition(|s| s.id == NORM).expect("a norm");
        s[at].args[1] = input(1);
    }),
];

const OF_THE_SECOND: [Rewired; 3] = [
    ("the weights of the two inner norms are exchanged", |s| {
        s[0].args[1] = input(4);
        s[2].args[1] = input(1);
    }),
    (
        "the attention's norm is added twice, the MLP's not at all",
        |s| {
            for j in [3, 5] {
                s[j].args[1] = OpArg::Body(0);
            }
        },
    ),
    ("the MLP's row goes into the sum without its norm", |s| {
        for j in [3, 5] {
            s[j].args[1] = input(3);
        }
    }),
];

/// Every mistake inside the kernel of a layer is refused in some row, and the right kernel in none,
/// with each of the made weights: what the policy asks of each operator, epsilon, a lane that a
/// norm's sum lacks, and operands that are exchanged or read without their norm.
///
/// The last norm without its weight, where the weights are about 0.01, shows by the largest weight
/// alone. Over its own weights that moves its result by at most a 64th or so, and with the rounding
/// of the hidden sum before it as much is allowed: the mistake comes to 0.9 of the limit in the row
/// that shows it best.
fn each_mistake_shows(of: fn(Weights) -> Layer, rewired: &[Rewired]) {
    let hidden: Vec<String> = std::thread::scope(|s| {
        let each =
            ALL.map(|all| s.spawn(move || hidden_mistakes(&format!("{all:?}"), of(all), rewired)));
        each.into_iter()
            .flat_map(|t| t.join().expect("no panic"))
            .collect()
    });
    assert_eq!(hidden, Vec::<String>::new());
}

/// The mistakes that no row shows, and the right kernel where one refuses it. `weights` names the
/// weights.
fn hidden_mistakes(weights: &str, layer: Layer, rewired: &[Rewired]) -> Vec<String> {
    let asked = Asked::of(layer);
    let (name, steps) = (asked.layer.name, &asked.layer.steps);
    let mut bad = Vec::new();
    if asked.right_is_refused() {
        bad.push(format!("{weights}, {name}: the right kernel is refused"));
    }
    let mut ask = |what: String, by: Option<&str>| {
        println!(
            "INNER {name}, {weights}, {} rows: {what}: {}",
            asked.rows.len(),
            by.unwrap_or("NONE")
        );
        if by.is_none() {
            bad.push(format!("{weights}, {name}: {what}"));
        }
    };
    for (what, change) in rewired {
        let mut wrong = steps.clone();
        change(&mut wrong);
        ask((*what).to_string(), asked.refused(&wrong, None));
    }
    for (j, m) in mistakes(steps, asked.rows.len() as u64).expect("the lists") {
        ask(
            format!("{} at step {j}, {}", m.name, steps[j].id),
            asked.refused(steps, Some((j, m))),
        );
    }
    for j in (0..steps.len()).filter(|j| steps[*j].id == NORM) {
        for m in norm_plus_one::MORE.iter().chain(LANES) {
            ask(
                format!("{} at step {j}", m.name),
                asked.refused(steps, Some((j, m))),
            );
        }
    }
    bad
}

#[test]
fn a_norm_behind_a_norm_shows_each_mistake() {
    each_mistake_shows(behind_the_attention, &OF_BOTH);
}

#[test]
fn two_norms_in_one_sum_show_each_mistake() {
    each_mistake_shows(behind_the_mlp, &[OF_BOTH, OF_THE_SECOND].concat());
}

/// **Each norm of a unit is asked with the largest weight that it takes**, the inner ones too, and
/// no row has two of them: what a set writes stands there for its rows alone. That the right kernel
/// is refused in none of these rows is asked with the others' above.
#[test]
fn each_norm_of_a_unit_has_rows_with_its_largest_weight() {
    for layer in [
        behind_the_attention(Weights::Last),
        behind_the_mlp(Weights::Last),
    ] {
        let asked = Asked::of(layer);
        let is_largest = |x: &Option<Vec<f64>>| x.as_ref().is_some_and(|x| x.contains(&32_768.0));
        let ports = 0..asked.layer.weights.len();
        let weights: Vec<usize> = ports
            .clone()
            .filter(|p| asked.layer.weights[*p].is_some())
            .collect();
        let mut of = vec![0; weights.len()];
        for (row, held) in asked.rows.iter().zip(&asked.held) {
            let here: Vec<usize> = ports.clone().filter(|p| is_largest(&held[*p])).collect();
            assert_eq!(
                here.len(),
                usize::from(row.name.contains("largest-weight")),
                "{}: {}",
                asked.layer.name,
                row.name
            );
            here.iter()
                .for_each(|p| of[weights.iter().position(|w| w == p).expect("a weight")] += 1);
        }
        assert_eq!(of, vec![2; weights.len()], "{}", asked.layer.name);
    }
}

/// The norms `inner` of the layer `of`, by the made weights and their step, whose lost lane passes
/// every row but those of this file. The last norm's is refused over all weights.
fn hidden_without_these_rows(of: fn(Weights) -> Layer, inner: &[usize]) -> Vec<String> {
    let last = &LANES[1];
    let without = |all: Weights, layer: Layer| {
        let mut asked = Asked::of(layer);
        let count = asked.rows.len();
        let both = asked.rows.into_iter().zip(asked.held);
        (asked.rows, asked.held) = both
            .filter(|(r, _)| !r.name.ends_with("taken back beside it"))
            .unzip();
        assert!(
            !asked.rows.is_empty() && asked.rows.len() < count,
            "{} of {count}",
            asked.rows.len()
        );
        let steps = &asked.layer.steps;
        let outer = steps.iter().rposition(|s| s.id == NORM).expect("a norm");
        assert!(
            asked.refused(steps, Some((outer, last))).is_some(),
            "{all:?}, {}, the last norm",
            asked.layer.name
        );
        let passes = |j: &&usize| asked.refused(steps, Some((**j, last))).is_none();
        inner
            .iter()
            .filter(passes)
            .map(|j| format!("{all:?}, {}, step {j}", asked.layer.name))
            .collect::<Vec<_>>()
    };
    std::thread::scope(|s| {
        let without = &without;
        ALL.map(|all| s.spawn(move || without(all, of(all))))
            .into_iter()
            .flat_map(|t| t.join().expect("no panic"))
            .collect()
    })
}

/// Control: without the rows of this file a lane that the norm behind attention lacks in its sum
/// passes every row over three of the four made weights.
#[test]
fn the_other_rows_hide_a_lost_lane_of_the_norm_behind_attention() {
    let of = |all: Weights| format!("{all:?}, behind the attention, step 0");
    assert_eq!(
        hidden_without_these_rows(behind_the_attention, &[0]),
        [Weights::Quarter, Weights::Hundredth, Weights::Last].map(of)
    );
}

/// One that an inner norm behind the MLP lacks is refused over all four.
#[test]
fn the_other_rows_show_a_lost_lane_of_each_inner_norm_behind_the_mlp() {
    assert_eq!(
        hidden_without_these_rows(behind_the_mlp, &[0, 2]),
        Vec::<String>::new()
    );
}

/// No unit of `fused_units.txt` is of one of the two forms, so none gets a row of this file. The
/// two served units that are, both Gemma's, are not in that list; the tests above ask theirs.
#[test]
fn a_unit_whose_norms_show_gets_no_row_of_this_file() {
    let known = Layer {
        name: "",
        steps: vec![],
        stored: &[],
        weights: vec![Some(vec![0.0; WIDTH]); 16],
    };
    let mut norms = 0;
    for unit in units() {
        let mut left_out = Vec::new();
        assert_eq!(
            cases(&unit.body, 16, &known, &mut left_out),
            vec![],
            "{}",
            unit.name
        );
        assert_eq!(left_out, Vec::<String>::new(), "{}", unit.name);
        norms += unit.body.iter().filter(|s| offset(s).is_some()).count();
    }
    assert!(norms > 10, "{norms} norms were looked at");
}

/// A hidden norm with a weight beside it, which these rows cannot write, is named, not passed over.
#[test]
fn a_hidden_norm_beside_a_weight_is_named() {
    let mut layer = behind_the_attention(Weights::Quarter);
    layer.weights[2] = Some(vec![1.0; WIDTH]);
    let mut left_out = Vec::new();
    assert_eq!(cases(&layer.steps, 4, &layer, &mut left_out), vec![]);
    assert_eq!(
        left_out,
        [format!(
            "0 {NORM}, whose mistakes hide in a sum: port 2 is no row of the unit's"
        )]
    );
}

/// A unit: what it is, its steps, and each norm that is named, with the reason.
type Named = (
    &'static str,
    Vec<UnitStep>,
    &'static [(usize, &'static str)],
);

/// **A norm that needs these rows and gets none is named each time**, whatever stands beside it or
/// behind it.
#[test]
fn a_norm_that_no_row_can_be_made_for_is_named() {
    let layer = Layer {
        name: "",
        steps: vec![],
        stored: &[],
        weights: vec![None, Some(vec![0.0; WIDTH]), None, None],
    };
    let of = |j| OpArg::Body(j);
    let step = |id: &str, words: Vec<u64>, args| UnitStep {
        id: id.into(),
        words,
        args,
    };
    let copy = |a| {
        step(
            "coral/slice",
            vec![1, WIDTH as u64, 0, WIDTH as u64],
            vec![a],
        )
    };
    let scale = |a| step("coral/scale", vec![WIDTH as u64, 1, 2, 0], vec![a]);
    let twice = "stands in its sum twice";
    let gate = |a, b| step("coral/gated-silu", vec![WIDTH as u64, 0], vec![a, b]);
    let asked: [Named; 17] = [
        // Another operator is met before the second norm.
        (
            "(scale + norm) + norm",
            vec![
                norm(input(0), 1),
                scale(input(2)),
                add(of(0), of(1)),
                norm(input(3), 1),
                add(of(2), of(3)),
            ],
            &[
                (0, "the result of operator 1 stands beside it"),
                (3, "the result of operator 1 stands beside it"),
            ],
        ),
        (
            "norm of a sum + norm",
            vec![
                add(input(2), input(3)),
                norm(of(0), 1),
                norm(input(0), 1),
                add(of(1), of(2)),
            ],
            &[
                (1, "no port is added to it"),
                (2, "the result of operator 1 stands beside it"),
            ],
        ),
        (
            "norm + norm of a copy",
            vec![
                norm(input(0), 1),
                copy(input(2)),
                norm(of(1), 1),
                add(of(0), of(2)),
            ],
            &[
                (0, "the result of operator 2 stands beside it"),
                (2, "no port is added to it"),
            ],
        ),
        (
            "norm + a copy of a norm",
            vec![
                norm(input(0), 1),
                norm(input(2), 1),
                copy(of(1)),
                add(of(0), of(2)),
            ],
            &[
                (0, "the result of operator 2 stands beside it"),
                (1, "operator 2 stands between it and what is stored"),
            ],
        ),
        // A copy or a scale between the norm and the last one.
        (
            "norm(copy(r + norm))",
            vec![
                norm(input(0), 1),
                add(input(2), of(0)),
                copy(of(1)),
                norm(of(2), 1),
            ],
            &[(0, "operator 2 stands between it and what is stored")],
        ),
        (
            "norm(r + scale(norm))",
            vec![
                norm(input(0), 1),
                scale(of(0)),
                add(input(2), of(1)),
                norm(of(2), 1),
            ],
            &[(0, "operator 1 stands between it and what is stored")],
        ),
        (
            "norm(gate(norm))",
            vec![norm(input(0), 1), gate(of(0), of(0)), norm(of(1), 1)],
            &[(0, "operator 1 stands between it and what is stored")],
        ),
        // One norm's result twice in a sum: one addend takes it back once.
        (
            "norm((r + norm(a)) + the same norm(a))",
            vec![
                norm(input(0), 1),
                add(input(2), of(0)),
                add(of(1), of(0)),
                norm(of(2), 1),
            ],
            &[(0, "operator 2 adds it up twice")],
        ),
        (
            "norm((r + norm(a)) + (s + the same norm(a)))",
            vec![
                norm(input(0), 1),
                add(input(2), of(0)),
                add(input(3), of(0)),
                add(of(1), of(2)),
                norm(of(3), 1),
            ],
            &[(0, "operator 2 adds it up for itself")],
        ),
        (
            "((r + norm(a)) + norm(b)) + the same norm(b)",
            vec![
                norm(input(0), 1),
                add(input(2), of(0)),
                norm(input(3), 1),
                add(of(1), of(2)),
                add(of(3), of(2)),
            ],
            &[(0, "port 3"), (2, "operator 4 adds it up twice")],
        ),
        (
            "norm(a) + gate(the same norm(a), norm(b))",
            vec![
                norm(input(0), 1),
                norm(input(2), 1),
                gate(of(0), of(1)),
                add(of(0), of(2)),
            ],
            &[
                (0, "operator 2 stands between it and what is stored"),
                (1, "operator 2 stands between it and what is stored"),
            ],
        ),
        (
            "gate(norm(a), norm(b)) + gate(the same norm(b), norm(a))",
            vec![
                norm(input(0), 1),
                norm(input(2), 1),
                gate(of(0), of(1)),
                gate(of(1), of(0)),
                add(of(2), of(3)),
            ],
            &[
                (0, "operator 2 stands between it and what is stored"),
                (1, "operator 2 stands between it and what is stored"),
            ],
        ),
        (
            "norm(r + norm(a)) and norm(s + the same norm(a))",
            vec![
                norm(input(0), 1),
                add(input(2), of(0)),
                add(input(3), of(0)),
                norm(of(1), 1),
                norm(of(2), 1),
            ],
            &[(0, "operator 2 adds it up for itself")],
        ),
        (
            "(norm(a) + norm(b)) + r",
            vec![
                norm(input(0), 1),
                norm(input(2), 1),
                add(of(0), of(1)),
                add(of(2), input(3)),
            ],
            &[(0, "no port is added to it"), (1, "no port is added to it")],
        ),
        // One port for two addends.
        (
            "(r + norm(a)) + norm(a)",
            vec![
                norm(input(0), 1),
                add(input(2), of(0)),
                norm(input(0), 1),
                add(of(1), of(2)),
            ],
            &[(0, "port 0"), (2, "port 0")],
        ),
        (
            "norm(a + norm(a))",
            vec![norm(input(0), 1), add(input(0), of(0)), norm(of(1), 1)],
            &[(0, "port 0")],
        ),
        (
            "(r + norm(a)) + norm(r)",
            vec![
                norm(input(0), 1),
                add(input(2), of(0)),
                norm(input(2), 1),
                add(of(1), of(2)),
            ],
            &[(0, "port 2"), (2, "port 2")],
        ),
    ];
    let mut wrong = Vec::new();
    for (name, steps, named) in asked {
        let mut left_out = Vec::new();
        let made = cases(&steps, 4, &layer, &mut left_out).len();
        let why = |(at, by): &(usize, &str)| {
            let by = if by.starts_with("port") {
                format!("{by} {twice}")
            } else {
                (*by).to_string()
            };
            format!("{at} {NORM}, whose mistakes hide in a sum: {by}")
        };
        if made != 0 || left_out != named.iter().map(why).collect::<Vec<_>>() {
            wrong.push(format!("{name}: {made} rows, left out {left_out:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same rows for a norm by its weight alone, as other models have it: each listed mistake
/// shows, and the right kernel is refused in none.
#[test]
fn a_norm_by_its_weight_alone_shows_each_mistake_too() {
    let mut layer = behind_the_attention(Weights::Quarter);
    layer
        .steps
        .iter_mut()
        .filter(|s| s.id == NORM)
        .for_each(|s| s.id = "coral/rms-norm".into());
    layer
        .weights
        .iter_mut()
        .flatten()
        .flatten()
        .for_each(|w| *w = Elem::Bf16.round(1.0 + *w));
    let hidden = hidden_mistakes("Quarter, no 1 added", layer, &OF_BOTH[..2]);
    assert!(hidden.is_empty(), "{hidden:#?}");
}

/// The results of `steps` of `width` numbers over `ports`, by plain arithmetic: norm `at` gives
/// `result`, and that of norm `other` is half as large again.
fn worked_out(
    steps: &[UnitStep],
    ports: &[Vec<f64>],
    at: (usize, &[f64]),
    other: Option<usize>,
) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for (j, step) in steps.iter().enumerate() {
        let of = |a: &OpArg| match *a {
            OpArg::Input(p) => ports[p].clone(),
            OpArg::Body(b) => out[b].clone(),
        };
        let args: Vec<Vec<f64>> = step.args.iter().map(of).collect();
        let each = |f: &dyn Fn(usize) -> f64| (0..args[0].len()).map(f).collect::<Vec<f64>>();
        let y = match step.id.as_str() {
            _ if j == at.0 => at.1.to_vec(),
            "coral/add" => each(&|i| args.iter().map(|a| a[i]).sum()),
            "coral/scale" => each(&|i| args[0][i] / 2.0),
            "coral/gated-silu" => each(&|i| args[0][i] / (1.0 + (-args[0][i]).exp()) * args[1][i]),
            _ => {
                let mean = args[0].iter().map(|x| x * x).sum::<f64>() / args[0].len() as f64 + 1e-6;
                let by = if other == Some(j) { 1.5 } else { 1.0 };
                each(&|i| args[0][i] / mean.sqrt() * (1.0 + args[1][i]) * by)
            }
        };
        out.push(y);
    }
    out
}

/// **Over made-up units of norms, sums, gates and scales, wired by chance**: in each row that is
/// made, every sum that has the norm in it is small beside the norm's result, so the row does what
/// it is there for; and a norm that gets no row and no word goes into no sum that another norm
/// moves, and is not behind a later norm alone.
#[test]
fn units_wired_by_chance_get_rows_that_cancel_or_a_name() {
    const N: usize = 64;
    let (mut seed, mut made, mut named, mut silent) = (1u64, 0, 0, 0);
    let mut below = |n: usize| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % n
    };
    let weight: Vec<f64> = weights(N);
    let layer = Layer {
        name: "",
        steps: vec![],
        stored: &[],
        weights: vec![None, None, None, None, None, Some(weight.clone())],
    };
    for unit in 0..20_000 {
        let mut steps: Vec<UnitStep> = Vec::new();
        for j in 0..3 + below(5) {
            let mut one = || {
                if j > 0 && below(3) > 0 {
                    OpArg::Body(below(j))
                } else {
                    input(below(5))
                }
            };
            let (a, b, c) = (one(), one(), one());
            let step = |id: &str, words: &[u64], args: &[OpArg]| UnitStep {
                id: id.into(),
                words: words.to_vec(),
                args: args.to_vec(),
            };
            let n = N as u64;
            steps.push(match below(8) {
                0..=2 => step(NORM, &[1, n, 1, 1_000_000, 0], &[a, input(5)]),
                3..=5 => step("coral/add", &[n, 2, 0], &[a, b]),
                6 => step("coral/add", &[n, 3, 0], &[a, b, c]),
                _ if below(2) == 0 => step("coral/gated-silu", &[n, 0], &[a, b]),
                _ => step("coral/scale", &[n, 1, 2, 0], &[a]),
            });
        }
        let mut left_out = Vec::new();
        let all = cases(&steps, 6, &layer, &mut left_out);
        for at in (0..steps.len()).filter(|j| steps[*j].id == NORM) {
            let of = |name: &str| name.starts_with(&format!("{at} "));
            let reached = reach(&steps, at);
            let sums: Vec<usize> = reached
                .iter()
                .copied()
                .filter(|j| steps[*j].id == "coral/add")
                .collect();
            let own: Vec<&InputCase> = all.iter().filter(|r| of(&r.name)).collect();
            made += own.len();
            for row in &own {
                let held = |(p, x): (usize, &PortNumbers)| match x {
                    PortNumbers::Of(x) => x.clone(),
                    _ if p == 5 => weight.clone(),
                    _ => plain(77, p, N),
                };
                let ports: Vec<Vec<f64>> = row.items[0].iter().enumerate().map(held).collect();
                let OpArg::Input(x) = steps[at].args[0] else {
                    panic!("a row for a norm over no port")
                };
                let alone = [UnitStep {
                    args: vec![input(x), input(5)],
                    ..steps[at].clone()
                }];
                let result = worked_out(&alone, &ports, (usize::MAX, &[]), None).remove(0);
                let largest = result.iter().fold(0.0f64, |m, y| m.max(y.abs()));
                let values = worked_out(&steps, &ports, (at, &result), None);
                for j in sums.iter().filter(|_| largest > 1e-4) {
                    let sum = values[*j].iter().fold(0.0f64, |m, y| m.max(y.abs()));
                    assert!(
                        sum <= largest / 8.0,
                        "unit {unit}, {}: sum {j} is {sum} beside {largest}: {steps:#?}",
                        row.name
                    );
                }
            }
            if !own.is_empty() {
                continue;
            }
            if left_out.iter().any(|why| of(why)) {
                named += 1;
                continue;
            }
            silent += 1;
            assert!(
                !behind_a_norm(&steps, &reached),
                "unit {unit}: norm {at} is behind a norm: {steps:#?}"
            );
            let ports: Vec<Vec<f64>> = (0..6)
                .map(|p| {
                    if p == 5 {
                        weight.clone()
                    } else {
                        plain(78, p, N)
                    }
                })
                .collect();
            let result = plain(79, 0, N);
            let right = worked_out(&steps, &ports, (at, &result), None);
            for other in (0..steps.len()).filter(|j| *j != at && steps[*j].id == NORM) {
                let moved = worked_out(&steps, &ports, (at, &result), Some(other));
                let sum = sums.iter().find(|j| moved[**j] != right[**j]);
                assert_eq!(
                    sum, None,
                    "unit {unit}: norm {other} is in a sum of norm {at}: {steps:#?}"
                );
            }
        }
    }
    println!("units by chance: {made} rows, {named} norms named, {silent} without a word");
    assert!(
        made > 500 && named > 5000 && silent > 10_000,
        "{made} {named} {silent}"
    );
}

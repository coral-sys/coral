//! **Every served unit with a rounded step that no output holds**: a right kernel passes, whether
//! it keeps the hidden steps or rounds them, and each mistake that the operators list, planted at
//! its step, is refused in some row by what the unit stores alone.
//!
//! The bodies are the catalogs' own (`fused_units.txt`), the numbers are made. Three kinds of rows:
//! plain ones, small ones, where an epsilon counts, and ones whose last sum nearly cancels, where a
//! hidden step's rounding counts most.
use super::*;
use crate::oracle::par_map;
use crate::unit::{judge, ExactSteps};

/// A unit of a catalog: its name, its steps, and in which type an output holds each.
pub(crate) struct Unit {
    pub name: String,
    pub body: Vec<UnitStep>,
    pub stored: Vec<Option<Elem>>,
}

/// The units as the catalogs' contracts state them: a line `UNIT name`, then a line a step:
/// `stored` or `HIDDEN`, the operator's id, its words and its operands, `I0` for input 0 and `B0`
/// for step 0.
pub(crate) fn units() -> Vec<Unit> {
    let mut all: Vec<Unit> = Vec::new();
    for line in include_str!("../fused_units.txt")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        if let Some(name) = line.strip_prefix("UNIT ") {
            all.push(Unit {
                name: name.to_string(),
                body: Vec::new(),
                stored: Vec::new(),
            });
            continue;
        }
        let (head, args) = line.split_once(" args ").expect("operands");
        let (head, words) = head.split_once(" [").expect("words");
        let (at, id) = head.trim().split_once(' ').expect("a step");
        let number = |x: &str| x.trim().parse::<u64>().expect("a word");
        let arg = |x: &str| match x.split_at(1) {
            ("I", p) => OpArg::Input(p.parse().expect("an input")),
            (_, j) => OpArg::Body(j.parse().expect("a step")),
        };
        let step = UnitStep {
            id: id.to_string(),
            words: words.trim_end_matches(']').split(',').map(number).collect(),
            args: args.split_whitespace().map(arg).collect(),
        };
        let unit = all.last_mut().expect("a unit before its steps");
        let format = step.node().expect("an operator").format;
        unit.stored
            .push((at == "stored").then(|| format.unwrap_or(Elem::Bf16)));
        unit.body.push(step);
    }
    all
}

/// Numbers of a fixed sequence, uniform in `-scale .. scale`.
fn numbers(seed: u64) -> impl FnMut(f64) -> f64 {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    move |scale| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        scale * ((state >> 33) as f64 / f64::from(1u32 << 30) - 1.0)
    }
}

/// The ports of one row.
fn tensors(ports: &[Vec<f64>]) -> UnitInputs<'_> {
    UnitInputs::of_tensors(&ports.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

/// What a row is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Plain,
    Small,
    Cancels,
}

const ROWS: [Kind; 8] = [
    Kind::Plain,
    Kind::Small,
    Kind::Cancels,
    Kind::Plain,
    Kind::Small,
    Kind::Cancels,
    Kind::Plain,
    Kind::Plain,
];

/// Input `port` of `unit` for row `at`, by what its first reader takes there. Weights are the same
/// in every row.
pub(crate) fn input(unit: &Unit, port: usize, at: usize) -> Vec<f64> {
    let (step, arg) = (unit.body.iter())
        .find_map(|s| {
            s.args
                .iter()
                .position(|a| *a == OpArg::Input(port))
                .map(|i| (s, i))
        })
        .expect("a reader");
    let w: Vec<usize> = step.words.iter().map(|w| *w as usize).collect();
    let (mut own, mut shared) = (
        numbers((100 * at + port) as u64 + 7),
        numbers(port as u64 + 1_000_003),
    );
    let size = if ROWS[at] == Kind::Small {
        1.0 / 1024.0
    } else {
        2.0
    };
    let bf16 = |x: f64| Elem::Bf16.round(x);
    // The angle of pair `i` of `half` at this row's position, some thousand places in.
    let angle = |i: usize, half: usize| {
        (at as f64 + 1.0) * 37.0 * 10_000f64.powf(-(i as f64) / half as f64)
    };
    match (step.id.as_str(), arg) {
        ("coral/rms-norm", 1) => (0..w[1]).map(|_| bf16(1.0 + shared(0.5))).collect(),
        ("coral/rms-norm-plus-one", 1) => (0..w[1]).map(|_| bf16(shared(0.5))).collect(),
        ("coral/rms-norm" | "coral/rms-norm-plus-one", _) => {
            (0..w[0] * w[1]).map(|_| bf16(own(size))).collect()
        }
        ("coral/add", _) => (0..w[0]).map(|_| bf16(own(size))).collect(),
        // The product that gives a gate leaves it in f32.
        ("coral/gated-sigmoid", 0) => (0..w[0]).map(|_| f64::from(own(9.0) as f32)).collect(),
        ("coral/gated-sigmoid", _) => (0..w[0] * w[1]).map(|_| bf16(own(size))).collect(),
        ("coral/rotate", 0) => (0..w[0] * w[1] * w[2]).map(|_| bf16(own(size))).collect(),
        ("coral/rotate", of) => {
            let turned = |e: usize| angle(e % w[2] % (w[2] / 2), w[2] / 2);
            let by = |e: usize| {
                if of == 1 {
                    turned(e).cos()
                } else {
                    turned(e).sin()
                }
            };
            (0..w[0] * w[2]).map(|e| f64::from(by(e) as f32)).collect()
        }
        ("coral/rotate-pairs", _) => (0..w[0] * w[1] * w[2]).map(|_| bf16(own(size))).collect(),
        ("coral/turn-cos" | "coral/turn-sin", 0) => {
            (0..w[0]).map(|i| (at * 37 + i) as f64).collect()
        }
        ("coral/turn-cos" | "coral/turn-sin", _) => (0..w[1])
            .map(|i| f64::from(10_000f64.powf(-(i as f64) / w[1] as f64) as f32))
            .collect(),
        ("coral/gated-silu", 0) => (0..w[0]).map(|_| bf16(own(4.0))).collect(),
        ("coral/lookup", 0) => vec![(at * 61 + 1) as f64],
        // The table of angles: a row's cosines, then its sines.
        ("coral/lookup", _) => {
            let half = w[2] / 2;
            let one = |row: usize, i: usize| {
                let angle = row as f64 * 10_000f64.powf(-((i % half) as f64) / half as f64);
                f64::from(if i < half { angle.cos() } else { angle.sin() } as f32)
            };
            (0..w[1])
                .flat_map(|row| (0..w[2]).map(move |i| one(row, i)))
                .collect()
        }
        ("coral/slice", _) => (0..w[0] * w[1]).map(|_| bf16(own(size))).collect(),
        (id, i) => panic!("{}: no numbers for operand {i} of {id}", unit.name),
    }
}

/// The inputs of every row, by port. In a row that cancels, the last addend of the first sum is
/// what stands before it, taken off but for a hundredth.
fn rows(unit: &Unit) -> Vec<Vec<Vec<f64>>> {
    let reads = unit.body.iter().flat_map(|s| &s.args).filter_map(|a| {
        if let OpArg::Input(p) = a {
            Some(p + 1)
        } else {
            None
        }
    });
    let ports = reads.max().unwrap_or(0);
    let mut all: Vec<Vec<Vec<f64>>> = (0..ROWS.len())
        .map(|at| (0..ports).map(|p| input(unit, p, at)).collect())
        .collect();
    // Behind the sum of a norm the sum is small only where the norm is: one small row has a norm of
    // nothing.
    if let ("coral/rms-norm-plus-one", "coral/add") =
        (unit.body[0].id.as_str(), unit.body[1].id.as_str())
    {
        all[1][0].fill(0.0);
    }
    let sum = unit.body.iter().position(|s| s.id == "coral/add");
    for (at, inputs) in all
        .iter_mut()
        .enumerate()
        .filter(|(at, _)| ROWS[*at] == Kind::Cancels)
    {
        let Some(j) = sum else { continue };
        let (before, input) = match unit.body[j].args[..] {
            [before, OpArg::Input(p)] => (before, p),
            [OpArg::Input(p), before] => (before, p),
            _ => panic!("{}: a sum of two steps", unit.name),
        };
        let before = match before {
            OpArg::Input(p) => inputs[p].clone(),
            OpArg::Body(b) => {
                let own = tensors(inputs);
                stored(&unit.body[..=b], &[own], &unit.stored, Hidden::Kept, None)
                    .expect("the steps before")[0]
                    .0[b]
                    .values
                    .clone()
            }
        };
        let mut more = numbers(at as u64 + 77);
        inputs[input] = before
            .iter()
            .map(|x| Elem::Bf16.round(-x * (1.0 + more(0.01))))
            .collect();
    }
    all
}

/// **The table**: for each unit the right kernels' worst share of what is allowed, and the mistakes
/// that come nearest to passing, each at its best row.
#[test]
fn a_right_unit_passes_and_each_listed_mistake_at_each_step_is_refused() {
    let (all, mut bad) = (units(), Vec::new());
    assert_eq!(
        all.iter()
            .map(|u| u.name.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        all.len()
    );
    for unit in &all {
        let name = &unit.name;
        let rows = rows(unit);
        let inputs: Vec<UnitInputs<'_>> = rows.iter().map(|ports| tensors(ports)).collect();
        let nodes: Vec<OpNode> = unit
            .body
            .iter()
            .map(|s| s.node().expect("a node"))
            .collect();
        let outputs: Vec<UnitOutput> = (unit.stored.iter().enumerate())
            .filter_map(|(j, elem)| {
                elem.map(|elem| UnitOutput {
                    of: OpArg::Body(j),
                    elem,
                })
            })
            .collect();
        for hidden in [Hidden::Kept, Hidden::Rounded] {
            let bytes = kernel(&unit.body, &outputs, &inputs, hidden, None).expect("runs");
            let answers = judge(&nodes, &outputs, &items_of(&inputs, &bytes))
                .unwrap_or_else(|why| panic!("{name}: {why}"));
            for a in &answers {
                let worst = a.worst.expect("numbers");
                let row = ROWS[worst.item];
                println!(
                    "FUSED {name} | right, {hidden:?}, output {}: {:.3} in a {row:?} row",
                    a.output, worst.share
                );
                if let Some((item, why)) = &a.refused {
                    bad.push(format!(
                        "{name}: a right kernel is refused at row {item}: {why}"
                    ));
                }
            }
        }
        let mut of = match shown(&unit.body, &outputs, &inputs, 2) {
            Ok(of) => of,
            Err(why) => {
                bad.push(format!("{name}: {why}"));
                continue;
            }
        };
        let share = |s: &MistakeShown| s.best.map_or(0.0, |w| w.share);
        of.sort_by(|a, b| share(a).total_cmp(&share(b)));
        println!("FUSED {name} | {} mistakes", of.len());
        for (place, s) in of.iter().enumerate() {
            let at = if unit.stored[s.step].is_some() {
                "stored"
            } else {
                "hidden"
            };
            let row = s.best.map(|w| ROWS[w.item]);
            let said = format!(
                "{:.2} {} at {at} step {}, {} ({row:?})",
                share(s),
                s.name,
                s.step,
                unit.body[s.step].id
            );
            if place < 4 {
                println!("FUSED     {said}");
            }
            if s.refused.is_none() {
                bad.push(format!("{name}: hidden by these rows: {said}"));
            }
        }
    }
    assert!(!all.is_empty() && bad.is_empty(), "{bad:#?}");
}

/// **What is worked out once changes no answer**: for each unit, each hidden form and each mistake,
/// [`UnitOverInputs`] stores the bytes that [`kernel`] stores and says of them what [`judge`] says;
/// so it does of three items in the middle.
#[test]
fn a_unit_asked_many_times_gives_what_each_kernel_by_itself_gives() {
    let all = units();
    let one = |u: usize| -> usize {
        let (unit, mut kernels) = (&all[u], 0);
        let rows = rows(unit);
        let inputs: Vec<UnitInputs<'_>> = rows.iter().map(|ports| tensors(ports)).collect();
        let nodes: Vec<OpNode> = unit
            .body
            .iter()
            .map(|s| s.node().expect("a node"))
            .collect();
        let outputs: Vec<UnitOutput> = (unit.stored.iter().enumerate())
            .filter_map(|(j, elem)| {
                elem.map(|elem| UnitOutput {
                    of: OpArg::Body(j),
                    elem,
                })
            })
            .collect();
        let asked = UnitOverInputs::of(&unit.body, &outputs, &inputs).expect("the unit");
        assert!(asked.exact.is_some(), "{}", unit.name);
        let mistakes = mistakes(&unit.body, 2).expect("the lists");
        for wrong in std::iter::once(None).chain(mistakes.into_iter().map(Some)) {
            for hidden in [Hidden::Kept, Hidden::Rounded] {
                let at = format!(
                    "{} {:?} {hidden:?}",
                    unit.name,
                    wrong.map(|(j, m)| (j, m.name))
                );
                let by_itself =
                    kernel(&unit.body, &outputs, &inputs, hidden, wrong).expect("a kernel");
                let once = asked
                    .kernel(0..inputs.len(), hidden, wrong)
                    .expect("a kernel");
                let bytes = |all: &[KernelOutputs]| -> Vec<Box<[u8]>> {
                    all.iter()
                        .flat_map(|item| item.0.iter().map(|b| b.0.clone()))
                        .collect()
                };
                assert_eq!(bytes(&once), bytes(&by_itself), "{at}");
                let said = judge(&nodes, &outputs, &items_of(&inputs, &by_itself)).expect("judged");
                // As text: a mistake may store what is no number, which equals nothing.
                let text = |said: Vec<OutputAnswer>| format!("{said:?}");
                assert_eq!(
                    text(asked.judge(0, &once).expect("judged")),
                    text(said),
                    "{at}"
                );
                let mut three = items_of(&inputs[2..5], &by_itself[2..5]);
                three.iter_mut().for_each(|item| item.number += 2);
                let said = judge(&nodes, &outputs, &three).expect("judged");
                assert_eq!(
                    text(asked.judge(2, &once[2..5]).expect("judged")),
                    text(said),
                    "{at}, three items"
                );
                // Two that do not lie beside each other, the later one first: they are the items 0
                // and 1 of a kernel over these two alone.
                let two = [inputs[3].clone(), inputs[0].clone()];
                let by_itself =
                    kernel(&unit.body, &outputs, &two, hidden, wrong).expect("a kernel");
                let once = asked
                    .kernel_of(&[3, 0], 2, hidden, wrong)
                    .expect("a kernel");
                assert_eq!(bytes(&once), bytes(&by_itself), "{at}, the items 3 and 0");
                // The second one is only read.
                let alone = asked
                    .kernel_of(&[3, 0], 1, hidden, wrong)
                    .expect("a kernel");
                assert_eq!(
                    bytes(&alone),
                    bytes(&by_itself[..1]),
                    "{at}, the item 3 with 0 beside it"
                );
                let stored: Vec<&[u8]> = by_itself[0].0.iter().map(|b| &*b.0).collect();
                // Under a number that no input has, and under that of another one: an answer that
                // went by the number would be of the wrong exact values, or of none.
                for number in [17, 0] {
                    let item = UnitItem {
                        number,
                        inputs: two[0].clone(),
                        stored: stored.clone(),
                    };
                    let said = judge(&nodes, &outputs, &[item]).expect("judged");
                    let once = asked.judge_one(3, number, &stored).expect("judged");
                    assert_eq!(text(once), text(said), "{at}, item 3 as {number}");
                }
                kernels += 1;
            }
        }
        kernels
    };
    let kernels: usize = par_map(all.len(), 1 << 20, &one).into_iter().sum();
    println!("FUSED {kernels} kernels asked both ways");
    assert!(kernels > 400, "{kernels}");
}

/// **Planted: what is kept is what is read.** With other exact values for one item its right result
/// is refused, and with other steps of the right kernel for it another result is stored; the item
/// beside it keeps its answer. Without this a call that works all out anew, or takes another
/// item's, would pass the test above.
#[test]
fn a_kept_value_that_is_spoilt_shows_at_its_item_alone() {
    let spoilt = |x: &mut Value| x.values.iter_mut().for_each(|x| *x = 1.0 + 2.0 * x.abs());
    let mut asked_of = 0;
    for unit in units() {
        let rows = rows(&unit);
        let inputs: Vec<UnitInputs<'_>> = rows.iter().map(|ports| tensors(ports)).collect();
        let outputs: Vec<UnitOutput> = (unit.stored.iter().enumerate())
            .filter_map(|(j, elem)| {
                elem.map(|elem| UnitOutput {
                    of: OpArg::Body(j),
                    elem,
                })
            })
            .collect();
        let mut asked = UnitOverInputs::of(&unit.body, &outputs, &inputs).expect("the unit");
        for hidden in [Hidden::Kept, Hidden::Rounded] {
            let right = asked.kernel_of(&[3, 0], 2, hidden, None).expect("a kernel");
            let answer = |asked: &UnitOverInputs<'_>, k: usize, of: &KernelOutputs| {
                let stored: Vec<&[u8]> = of.0.iter().map(|b| &*b.0).collect();
                asked
                    .judge_one(k, 17, &stored)
                    .expect("judged")
                    .iter()
                    .all(OutputAnswer::right)
            };
            assert!(
                answer(&asked, 3, &right[0]) && answer(&asked, 0, &right[1]),
                "{} {hidden:?}",
                unit.name
            );

            let exact = asked.exact.as_mut().expect("exact values");
            let was = exact.0[3].values.clone();
            let mut other = was.clone();
            other.iter_mut().for_each(spoilt);
            exact.0[3] = ExactSteps::of(other);
            assert!(
                !answer(&asked, 3, &right[0]),
                "{} {hidden:?}: other exact values pass",
                unit.name
            );
            assert!(
                answer(&asked, 0, &right[1]),
                "{} {hidden:?}: the item beside it is refused",
                unit.name
            );
            asked.exact.as_mut().expect("exact values").0[3] = ExactSteps::of(was);

            let kept = if matches!(hidden, Hidden::Kept) {
                &mut asked.kept
            } else {
                &mut asked.rounded
            };
            let steps = kept
                .get_mut()
                .expect("asked for")
                .as_mut()
                .expect("the right kernel");
            steps[3].has.0.iter_mut().for_each(spoilt);
            let other = asked.kernel_of(&[3, 0], 2, hidden, None).expect("a kernel");
            assert_ne!(
                other[0], right[0],
                "{} {hidden:?}: other steps store the same",
                unit.name
            );
            assert_eq!(
                other[1], right[1],
                "{} {hidden:?}: the item beside it stores another result",
                unit.name
            );
        }
        asked_of += 1;
    }
    assert!(asked_of > 10, "{asked_of} units");
}

/// **A mistake leaves an item as it is only where no number moves**, however little: for each unit
/// and each mistake what is stored is another only where a number moved, and one that adds the
/// smallest part of a number moves each, though what is stored is the same.
#[test]
fn an_item_is_unmoved_only_where_no_number_moves() {
    fn next(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
        Ok(items
            .right()
            .iter()
            .map(|x| {
                if *x == 0.0 {
                    f64::MIN_POSITIVE
                } else {
                    f64::from_bits(x.to_bits() + 1)
                }
            })
            .collect())
    }
    fn nothing(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
        Ok(items.right().to_vec())
    }
    let (least, none) = (
        Mistake {
            name: "least",
            wrong: next,
        },
        Mistake {
            name: "none",
            wrong: nothing,
        },
    );
    let (mut asked_of, mut kept) = (0, 0);
    for unit in units() {
        let rows = rows(&unit);
        let inputs: Vec<UnitInputs<'_>> = rows.iter().map(|ports| tensors(ports)).collect();
        let outputs: Vec<UnitOutput> = (unit.stored.iter().enumerate())
            .filter_map(|(j, elem)| {
                elem.map(|elem| UnitOutput {
                    of: OpArg::Body(j),
                    elem,
                })
            })
            .collect();
        let asked = UnitOverInputs::of(&unit.body, &outputs, &inputs).expect("the unit");
        for hidden in [Hidden::Kept, Hidden::Rounded] {
            let right = asked.kernel_of(&[3, 0], 2, hidden, None).expect("a kernel");
            for (j, m) in mistakes(&unit.body, 2).expect("the lists") {
                let same = asked.unmoved_by(&[3, 0], 2, hidden, (j, m)).expect("asked");
                let made = asked
                    .kernel_of(&[3, 0], 2, hidden, Some((j, m)))
                    .expect("a kernel");
                for ((same, made), right) in same.iter().zip(&made).zip(&right) {
                    assert!(
                        !same || made == right,
                        "{} {} {hidden:?}: another result of the same numbers",
                        unit.name,
                        m.name
                    );
                }
            }
            for output in &outputs {
                let OpArg::Body(j) = output.of else { continue };
                assert_eq!(
                    asked
                        .unmoved_by(&[3, 0], 2, hidden, (j, &none))
                        .expect("asked"),
                    [true, true],
                    "{}",
                    unit.name
                );
                let float = output.elem.is_floating();
                if float && !matches!(asked.nodes[j].op, Op::QuantFp8(_)) {
                    assert_eq!(
                        asked
                            .unmoved_by(&[3, 0], 2, hidden, (j, &least))
                            .expect("asked"),
                        [false, false],
                        "{}",
                        unit.name
                    );
                    let made = asked
                        .kernel_of(&[3, 0], 2, hidden, Some((j, &least)))
                        .expect("a kernel");
                    kept += usize::from(made == right);
                }
            }
        }
        asked_of += 1;
    }
    assert!(
        asked_of > 10 && kept > 10,
        "{asked_of} units, {kept} times the same bytes"
    );
}

/// An item for which no exact values were worked out is refused by its number, and not worked out
/// anew in silence.
#[test]
fn an_item_without_exact_values_is_an_error() {
    let unit = &units()[0];
    let rows = rows(unit);
    let inputs: Vec<UnitInputs<'_>> = rows.iter().map(|ports| tensors(ports)).collect();
    let outputs: Vec<UnitOutput> = (unit.stored.iter().enumerate())
        .filter_map(|(j, elem)| {
            elem.map(|elem| UnitOutput {
                of: OpArg::Body(j),
                elem,
            })
        })
        .collect();
    let mut asked = UnitOverInputs::of(&unit.body, &outputs, &inputs).expect("the unit");
    let right = asked
        .kernel_of(&[3], 1, Hidden::Kept, None)
        .expect("a kernel");
    asked.exact.as_mut().expect("exact values").0.truncate(3);
    let stored: Vec<&[u8]> = right[0].0.iter().map(|b| &*b.0).collect();
    let said = asked.judge_one(3, 17, &stored).expect_err("no exact value");
    assert_eq!(said, "item 17: no exact value was worked out for it");
}

/// The exact values of a unit with a choice depend on what the kernel chose, so none are kept.
#[test]
fn a_unit_with_a_choice_keeps_no_exact_values() {
    let choice = UnitStep {
        id: "coral/expert-choice".into(),
        words: vec![4, 2, 0, 1, 1],
        args: vec![OpArg::Input(0)],
    };
    let (body, row) = ([choice], [vec![0.5, 2.0, -1.0, 1.0]]);
    let (inputs, outputs) = (
        [tensors(&row)],
        [UnitOutput {
            of: OpArg::Body(0),
            elem: Elem::U32,
        }],
    );
    let asked = UnitOverInputs::of(&body, &outputs, &inputs).expect("the unit");
    assert!(asked.exact.is_none());
    let bytes = asked.kernel(0..1, Hidden::Kept, None).expect("a kernel");
    assert!(asked.judge(0, &bytes).expect("judged")[0].right());
}

/// **A turn that works its angles out in f32**, as DeepSeek's does: at a far position the angle
/// itself is off by more than one rounding of its cosine. The kernel is right up to the longest
/// context.
#[test]
fn a_turn_by_angles_in_f32_is_right_up_to_the_longest_context() {
    let all = units();
    let unit = all
        .iter()
        .find(|u| u.name.contains("ds_mla_rope"))
        .expect("DeepSeek's turn");
    let nodes: Vec<OpNode> = unit
        .body
        .iter()
        .map(|s| s.node().expect("a node"))
        .collect();
    let outputs: Vec<UnitOutput> = (unit.stored.iter().enumerate())
        .filter_map(|(j, elem)| {
            elem.map(|elem| UnitOutput {
                of: OpArg::Body(j),
                elem,
            })
        })
        .collect();
    let mut bad = Vec::new();
    for position in [
        37.0, 1_000.0, 8_191.0, 32_767.0, 65_535.0, 131_071.0, 163_839.0,
    ] {
        let mut worst = [0.0f64; 2];
        for at in 0..64 {
            let mut inputs: Vec<Vec<f64>> =
                (0..4).map(|p| input(unit, p, at % ROWS.len())).collect();
            let mut own = numbers(at as u64 + 5);
            (0..2).for_each(|p| {
                inputs[p]
                    .iter_mut()
                    .for_each(|x| *x = Elem::Bf16.round(own(2.0)))
            });
            inputs[3] = vec![position - at as f64 % position];
            // The cosines and sines of the angles in f32 and in 64 bits: each a number for both,
            // one step to the next.
            let angle = |f: f64| inputs[3][0] as f32 * f as f32;
            let turned = |by: fn(f32) -> f32| {
                inputs[2]
                    .iter()
                    .map(|f| f64::from(by(angle(*f))))
                    .collect::<Vec<f64>>()
            };
            let (cos, sin) = (turned(f32::cos), turned(f32::sin));
            // The same unit with the cosines and sines given.
            let mut body = unit.body.clone();
            for step in &mut body {
                step.args = step
                    .args
                    .iter()
                    .map(|a| match *a {
                        OpArg::Body(0) => OpArg::Input(4),
                        OpArg::Body(1) => OpArg::Input(5),
                        other => other,
                    })
                    .collect();
            }
            let given: Vec<&[f64]> = inputs
                .iter()
                .chain([&cos, &sin])
                .map(Vec::as_slice)
                .collect();
            let given = UnitInputs::of_tensors(&given);
            let bytes = kernel(&body, &outputs, &[given], Hidden::Kept, None)
                .expect("runs")
                .remove(0);
            let item = UnitItem {
                number: at,
                inputs: tensors(&inputs),
                stored: bytes.0.iter().map(|b| &*b.0).collect(),
            };
            for (o, a) in judge(&nodes, &outputs, &[item])
                .expect("judged")
                .iter()
                .enumerate()
            {
                worst[o] = worst[o].max(a.worst.expect("numbers").share);
            }
        }
        println!(
            "FUSED ds_mla_rope, angles in f32 at position {position}: {:.3} and {:.3}",
            worst[0], worst[1]
        );
        if worst.iter().any(|w| *w > 1.0) {
            bad.push(format!("position {position}: {worst:?}"));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// A step over ports that every item shares has no other item's numbers to take; one that reads
/// such a step beside a port of its own has.
#[test]
fn a_step_over_what_every_item_shares_has_no_mistake_of_another_item() {
    let step = |id: &str, words: &[u64], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.to_vec(),
        args: args.to_vec(),
    };
    let body = [
        step("coral/slice", &[2, 8, 0, 4], &[OpArg::Input(0)]),
        step("coral/add", &[8, 2, 0], &[OpArg::Body(0), OpArg::Input(1)]),
    ];
    let names = |shared: &[bool]| -> Vec<(usize, &str)> {
        let ports = PortsSaid {
            shared,
            absent: &[],
        };
        mistakes_over(&body, ports, 2)
            .expect("the lists")
            .into_iter()
            .map(|(j, m)| (j, m.name))
            .collect()
    };
    let (slice, sum) = ((0, "next-items-row"), (1, "last-addend-of-the-next-row"));
    assert!(names(&[false, false]).contains(&slice) && names(&[false, false]).contains(&sum));
    assert!(!names(&[true, false]).contains(&slice) && names(&[true, false]).contains(&sum));
    assert!(
        !names(&[true, true]).contains(&sum)
            && names(&[true, true]).contains(&(0, "one-column-off"))
    );
}

/// **A mistake falls out only where every operand that it needs is a port that never has a
/// member.** The others are asked as before, and so is each of them where another port is the empty
/// one, or where the operand is a step's result.
#[test]
fn a_mistake_with_an_operand_that_is_never_there_is_none() {
    let body = |auxiliary| {
        let args = vec![OpArg::Input(0), OpArg::Input(1), auxiliary];
        [UnitStep {
            id: "coral/lookup-or-auxiliary".into(),
            words: vec![64, 8, 147, 2, 16, 0],
            args,
        }]
    };
    let names = |auxiliary: OpArg, absent: &[bool]| -> Vec<&str> {
        let ports = PortsSaid {
            shared: &[false, true, false],
            absent,
        };
        mistakes_over(&body(auxiliary), ports, 2)
            .expect("the list")
            .into_iter()
            .map(|(_, m)| m.name)
            .collect()
    };
    let all = names(OpArg::Input(2), &[]);
    assert_eq!(all.len(), 8);
    assert_eq!(
        names(OpArg::Input(2), &[false, false, true]),
        ["next-table-row", "scale-left-out", "scale-twice"]
    );
    assert_eq!(
        names(OpArg::Input(2), &[true, true, false]),
        all,
        "the ports that it does not need"
    );
    assert_eq!(
        names(OpArg::Body(0), &[true, true, true]),
        all,
        "a result, and no port"
    );
}

/// The answers for DeepSeek's queries, which are stored by way of a copy: each mistake of `ids` at
/// the steps before the copy or in it, by step and name, and whether it is refused.
fn of_the_queries(ids: &[&str]) -> Vec<(usize, &'static str, bool)> {
    let all = units();
    let unit = all
        .iter()
        .find(|u| u.name.contains("ds_mla_rope"))
        .expect("DeepSeek's turn");
    let rows = rows(unit);
    let inputs: Vec<UnitInputs<'_>> = rows.iter().map(|ports| tensors(ports)).collect();
    // The copy alone is an output here, so nothing else can show a mistake.
    let queries = unit
        .body
        .iter()
        .position(|s| s.id == "coral/concat")
        .expect("the queries");
    let outputs = [UnitOutput {
        of: OpArg::Body(queries),
        elem: Elem::Bf16,
    }];
    let of = shown(&unit.body[..=queries], &outputs, &inputs, 2).expect("judged");
    let asked = of
        .into_iter()
        .filter(|s| ids.contains(&unit.body[s.step].id.as_str()));
    asked
        .map(|s| (s.step, s.name, s.refused.is_some()))
        .collect()
}

/// **A fault in the step that makes a copied number is refused through the copy**: a turn left out,
/// turned the other way or by the next position's angle.
#[test]
fn a_fault_in_a_copied_step_is_refused_through_the_copy() {
    let of = of_the_queries(&["coral/rotate-pairs", "coral/turn-cos", "coral/turn-sin"]);
    for name in ["not-turned", "turned-the-other-way", "next-position"] {
        assert!(of.iter().any(|(_, n, _)| *n == name), "{name}: {of:?}");
    }
    assert!(of.iter().all(|(_, _, refused)| *refused), "{of:?}");
}

/// **A fault in the copy itself is refused**: its two parts exchanged, a slice one column off, or
/// another item's.
#[test]
fn a_fault_in_the_copy_is_refused() {
    let of = of_the_queries(&["coral/concat", "coral/slice"]);
    for name in ["parts-exchanged", "one-column-off", "next-items-row"] {
        assert!(of.iter().any(|(_, n, _)| *n == name), "{name}: {of:?}");
    }
    assert!(of.iter().all(|(_, _, refused)| *refused), "{of:?}");
}

/// **Of a weight that the unit makes by a sigmoid no row shows the lost sign, nor a cut at 1**; of
/// one that comes in, of the weights of the way out and of every other mistake nothing is said.
#[test]
fn what_no_input_shows_is_said_with_its_reason() {
    let step = |id: &str, words: &[u64], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.to_vec(),
        args: args.to_vec(),
    };
    let (port, made) = (OpArg::Input, OpArg::Body);
    let whole = |first: u64, from: OpArg| {
        vec![
            step(
                "coral/hyper-weights",
                &[4, 64, 20, 1, 1_000_000, 1, 1_000_000, 1],
                &[port(0), port(1), port(2), port(3)],
            ),
            step("coral/slice", &[1, 24, first, 4], &[made(0)]),
            step("coral/hyper-in", &[4, 64, 0], &[port(0), from]),
        ]
    };
    let last = vec![
        step(
            "coral/hyper-last",
            &[4, 64, 1, 1_000_000, 1, 1_000_000, 1],
            &[port(0), port(1), port(2), port(3)],
        ),
        step("coral/hyper-in", &[4, 64, 0], &[port(0), made(0)]),
    ];
    let asked = |body: &[UnitStep]| -> Vec<&'static str> {
        let all = mistakes(body, 1).expect("the lists").into_iter();
        all.filter(|(j, m)| not_shown_here(body, *j, m.name).is_some())
            .map(|(_, m)| m.name)
            .collect()
    };
    let both = [
        "hyper-in-weights-without-its-sign",
        "hyper-in-weights-cut-at-one",
    ];
    for body in [&whole(0, made(1)), &last.clone()] {
        let mut got = asked(body);
        got.sort_unstable_by_key(|name| both.iter().position(|of| of == name));
        assert_eq!(got, both);
    }
    // A result of 32 bits, or a larger epsilon, may show the cut.
    let mut finer = last.clone();
    finer[1].words[2] = 1;
    assert_eq!(asked(&finer), both[..1]);
    let mut wider = last;
    wider[0].words[4] = 10;
    assert_eq!(asked(&wider), both[..1]);
    assert_eq!(asked(&whole(4, made(1))), Vec::<&str>::new());
    assert_eq!(asked(&whole(0, port(4))), Vec::<&str>::new());
}

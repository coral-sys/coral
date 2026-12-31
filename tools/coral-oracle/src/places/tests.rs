//! Each formula against its operator's own exact value, and its faults and rows: every fault shows
//! in a found row, but for those that are said to be unseen, and none of these does.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use super::*;
use crate::oracle::family;
use std::collections::BTreeSet;

fn formulas() -> impl Iterator<Item = &'static Formula> {
    family::operators().filter_map(|row| row.formula)
}

/// The small words of the operator's row.
fn small(f: &Formula) -> &'static [u64] {
    family::operator(f.id).expect("a row of a family").words
}

fn judge(f: &Formula, words: &[u64]) -> OfOperator {
    let (op, out) = Op::from_attributes(f.id, words).expect("its words");
    let out = out.expect("a format");
    OfOperator {
        rel: relation(&op, out).expect("a rule"),
        op,
        out,
    }
}

/// A row of a family has the formula of its own operator: the id stands in both.
#[test]
fn a_formula_stands_in_the_row_of_its_operator() {
    let mut asked = 0;
    for (row, formula) in family::operators().filter_map(|row| Some((row, row.formula?))) {
        assert_eq!(row.entry.id, formula.id);
        asked += 1;
    }
    assert!(asked > 1, "{asked}");
}

/// The formula's value at each found row is the operator's.
#[test]
fn a_formula_is_its_operator() {
    for f in formulas() {
        let (words, w) = (small(f), sizes(small(f)).expect("sizes"));
        let found = f.found(words).expect("rows");
        assert!(!found.rows.is_empty(), "{}", f.id);
        for row in &found.rows {
            let numbers = row.numbers();
            let (own, right) = (
                (f.value)(&FormulaContext::right(&numbers), &w),
                judge(f, words).value(&row.own).expect("a value"),
            );
            assert_eq!(own.len(), right.values.len(), "{}", f.id);
            let far = own
                .iter()
                .zip(&right.values)
                .map(|(a, b)| (a - b).abs() / b.abs().max(1e-30))
                .fold(0.0, f64::max);
            assert!(far < 1e-9, "{} {}: {far}", f.id, row.name);
        }
    }
}

/// Every fault that a kernel is asked for shows in a found row, each under a name of its own, and
/// each place has one; what is said to be unseen is a fault, has a reason, and no search shows it.
#[test]
fn each_fault_shows_but_the_ones_that_are_said_to_be_unseen() {
    for f in formulas() {
        let words = small(f);
        let all = f.faults(words).expect("its words");
        assert_eq!(
            all.iter()
                .map(|(name, _)| name)
                .collect::<BTreeSet<_>>()
                .len(),
            all.len(),
            "{}: a name twice",
            f.id
        );
        assert_eq!(f.found(words).expect("rows").unseen, [""; 0], "{}", f.id);
        let (unseen, asked): (Vec<_>, Vec<_>) = all.iter().partition(|(name, _)| f.is_unseen(name));
        assert_eq!(
            unseen.len(),
            f.unseen.len(),
            "{}: an unseen one that is no fault",
            f.id
        );
        assert!(f.unseen.iter().all(|(_, why)| !why.is_empty()), "{}", f.id);
        let places =
            |of: &[&(String, Fault)]| of.iter().map(|(_, x)| x.place).collect::<BTreeSet<_>>();
        assert_eq!(
            places(&asked),
            places(&all.iter().collect::<Vec<_>>()),
            "{}: a place where nothing shows",
            f.id
        );
        let faults: Vec<Fault> = unseen.iter().map(|(_, fault)| *fault).collect();
        let w = sizes(words).expect("sizes");
        let (rows, ..) = search::search(
            &(f.ports)(&w),
            &faults,
            &|cx| (f.value)(cx, &w),
            &judge(f, words),
        );
        assert!(
            rows.iter().all(|row| row.shows.is_empty()),
            "{}: a fault that is said to be unseen shows",
            f.id
        );
        println!(
            "{}: {} faults, {} unseen, {} rows",
            f.id,
            asked.len(),
            unseen.len(),
            f.found(words).expect("rows").rows.len()
        );
    }
}

/// **How near the two ends come at a model's own size**: of its allowance a right kernel that keeps
/// its steps in 32 bits takes at most half, the one rounding to what is stored; and each fault,
/// drawn nearer to the right result by half and half again, is still refused in some row at a
/// fourth of its size.
#[test]
fn a_right_kernel_and_the_nearest_fault_stand_far_apart() {
    for (id, words) in [
        ("coral/hyper-in", [4, 4096, 0]),
        ("coral/hyper-out", [4, 4096, 0]),
    ] {
        let (f, w) = (of(id).expect("a formula"), sizes(&words).expect("sizes"));
        let (found, judge) = (f.found(&words).expect("rows"), judge(f, &words));
        // By fault the largest power of two by which it may be smaller and is refused.
        let (mut right_takes, mut smaller) = (0.0f64, vec![0i32; found.names.len()]);
        for row in &found.rows {
            let numbers = row.numbers();
            let (value, right) = (
                judge.value(&row.own).expect("a value"),
                (f.value)(&FormulaContext::right(&numbers), &w),
            );
            let short: Vec<u8> = (f.value)(&FormulaContext::in_32_bits(&numbers), &w)
                .iter()
                .flat_map(|x| judge.out.encode(*x))
                .collect();
            let said = judge_node_by(judge.rel, &judge.op, judge.out, &short, &value, &[], None);
            assert!(said.admissible, "{id} {}: {:?}", row.name, said.refusal);
            right_takes = right_takes.max(said.worst_share);
            for i in &row.shows {
                let (_, fault) = named(found.names[*i]).expect("a fault");
                let wrong =
                    FormulaContext::wrong(&numbers, fault, judge.row(), &|cx| (f.value)(cx, &w));
                let refused = |by: &i32| {
                    let near = wrong
                        .iter()
                        .zip(&right)
                        .map(|(w, r)| r + (w - r) * 2f64.powi(-by));
                    judge.refuses(&row.own, &value, &near.collect::<Vec<_>>())
                };
                smaller[*i] = smaller[*i].max((1..=12).take_while(refused).last().unwrap_or(0));
            }
        }
        let nearest = (0..smaller.len())
            .min_by_key(|i| smaller[*i])
            .expect("a fault");
        println!(
            "{id} {words:?}: a right kernel takes {right_takes:.4} of its allowance; the nearest fault, {}, is refused at 1/{} of its size",
            found.names[nearest],
            1 << smaller[nearest]
        );
        assert!(
            right_takes < 0.55 && smaller[nearest] >= 2,
            "{id}: {right_takes}, 1/{}",
            1 << smaller[nearest]
        );
    }
}

/// Planted: a term that is always 0. No row shows that it is left out, and the search says so.
#[test]
fn a_place_that_no_row_can_show_is_told() {
    let f = of("coral/hyper-in").expect("a formula");
    let (words, w) = (small(f), sizes(small(f)).expect("sizes"));
    let ports = (f.ports)(&w);
    let value = |cx: &FormulaContext<'_>| {
        (f.value)(cx, &w)
            .into_iter()
            .map(|x| x + cx.term("nothing", 0.0))
            .collect::<Vec<f64>>()
    };
    let faults = faults_of(&ports, &value);
    let (_, unseen, _) = search::search(&ports, &faults, &value, &judge(f, words));
    assert!(
        !unseen.is_empty() && unseen.iter().all(|i| faults[*i].what == "nothing"),
        "{unseen:?} of {faults:?}"
    );
}

/// No kind of row is left out in silence, at any number of copies that the operators' line is for.
#[test]
fn every_kind_of_row_is_there() {
    for f in formulas() {
        for copies in 1..=14 {
            let found = f.found(&[copies, 64, 0]).expect("rows");
            assert_eq!(found.missing, [""; 0], "{} {copies}", f.id);
            // Every shape of the numbers beside every kind of factors.
            let ports = (f.ports)(&[copies as usize, 64, 0]);
            let of_one = |i: usize| {
                ["signed-up-to-1", "up-to-2", "signed-up-to-2"]
                    .map(|to| format!("-and-input-{i}-{to}"))
            };
            let of_a_model = (0..ports.len())
                .filter(|i| !ports[*i].sized)
                .flat_map(of_one)
                .chain([String::new()]);
            let ends = of_a_model
                .map(|end| format!("-with-shares{end}"))
                .chain([String::new()]);
            let cancels = copies > 1 || f.id == "coral/hyper-out";
            let copies_at = usize::from(f.id == "coral/hyper-out");
            for end in ends {
                let has = |kind: &str| {
                    found
                        .rows
                        .iter()
                        .any(|row| row.name == format!("{kind}{end}"))
                };
                let shapes = ["dense", "dense-up-to-2", "dense-large", "one-large-number"];
                assert!(shapes.into_iter().all(has), "{} {copies}{end}", f.id);
                for i in (0..ports.len()).filter(|i| ports[*i].sized) {
                    assert!(has(&format!("without-input-{i}")), "{} {copies}{end}", f.id);
                    assert_eq!(
                        has(&format!("cancelled-by-input-{i}")),
                        cancels,
                        "{} {copies}{end}",
                        f.id
                    );
                    let runs = copies > 1 && i == copies_at;
                    assert_eq!(
                        has(&format!("last-run-of-input-{i}-alone")),
                        runs,
                        "{} {copies}{end}",
                        f.id
                    );
                }
            }
        }
    }
}

/// **A kernel with a way of its own for a model's weights is refused there**, and is right beside
/// all others. Three of them, that ordinary rows can let pass:
/// - hidden numbers read in the 16 bits that end at 65,504;
/// - hidden numbers up to 1 with six digits behind the point, where seven are asked;
/// - one input of the weights without its signs, where all others are shares.
#[test]
fn a_kernel_that_goes_wrong_beside_a_models_weights_alone_is_refused() {
    let words = [4, 4096, 0];
    for f in formulas() {
        let w = sizes(&words).expect("sizes");
        let (rows, judge, ports) = (
            f.found(&words).expect("rows").rows,
            judge(f, &words),
            (f.ports)(&w),
        );
        let (hidden, factors): (Vec<usize>, Vec<usize>) =
            (0..ports.len()).partition(|i| ports[*i].sized);
        // Those that refuse a kernel which reads `of` by `read`, among the rows with a factor of
        // `wide` past 1 or without, all others shares, and signs in `wide` or none.
        let refused = |wide: usize,
                       (past_1, signed): (bool, bool),
                       of: &[usize],
                       read: &dyn Fn(f64) -> f64| {
            let is_there = |row: &&search::Row| {
                let of_one = |i: &usize| {
                    let (x, w) = (&row.own[*i], *i == wide);
                    x.iter().any(|x| x.abs() > 1.0) == (w && past_1)
                        && x.iter().any(|x| *x < 0.0) == (w && signed)
                };
                factors.iter().all(of_one)
            };
            let is_refused = |row: &&search::Row| {
                let mut own = row.own.clone();
                of.iter()
                    .for_each(|i| own[*i].iter_mut().for_each(|x| *x = read(*x)));
                let numbers = Numbers {
                    own: own.iter().map(|x| &x[..]).collect(),
                    next: vec![],
                };
                let y = (f.value)(&FormulaContext::right(&numbers), &w);
                judge.refuses(&row.own, &judge.value(&row.own).expect("a value"), &y)
            };
            rows.iter()
                .filter(is_there)
                .filter(is_refused)
                .map(|row| row.name.clone())
                .collect::<Vec<String>>()
        };
        for wide in &factors {
            for past_1 in [false, true] {
                let short = refused(*wide, (past_1, false), &hidden, &|x| Elem::F16.round(x));
                let grid = |x: f64| {
                    if x.abs() <= 1.0 {
                        (x * 64.0).trunc() / 64.0
                    } else {
                        x
                    }
                };
                let six = refused(*wide, (past_1, false), &hidden, &grid);
                let no_sign = refused(*wide, (past_1, true), &[*wide], &f64::abs);
                println!(
                    "{} input {wide} past 1 {past_1}: 16 bits {short:?}, six digits {six:?}, no sign {no_sign:?}",
                    f.id
                );
                assert!(
                    short
                        .iter()
                        .any(|name| name.starts_with("dense-large-with-shares")),
                    "{} {short:?}",
                    f.id
                );
                assert!(
                    six.iter().any(|name| name.starts_with("dense-with-shares")),
                    "{} {six:?}",
                    f.id
                );
                assert!(
                    no_sign
                        .iter()
                        .any(|name| name.starts_with("dense-with-shares")),
                    "{} {no_sign:?}",
                    f.id
                );
            }
        }
    }
}

/// Words and operands that do not fit are an error and no panic: a neighbour of another length, and
/// more numbers than a host holds.
#[test]
fn what_does_not_fit_is_an_error() {
    use crate::mistakes::Operands;
    let (f, words) = (of("coral/hyper-in").expect("a formula"), [4, 8, 0]);
    let m = f
        .mistakes(&words)
        .iter()
        .find(|m| m.name.ends_with("copies-of-the-next-request"))
        .expect("listed");
    let (x, by, short) = (vec![1.0; 32], vec![1.0; 4], vec![1.0; 31]);
    let of_next = |next: &[f64]| {
        let all = [
            Operands(vec![one_tensor(&x), one_tensor(&by)]),
            Operands(vec![one_tensor(next), one_tensor(&by)]),
        ];
        m.gives(&words, &Items::new(&all, &[0, 1], 0, &[]).expect("an item"))
    };
    assert!(of_next(&x).is_ok());
    assert!(of_next(&short).is_err_and(|why| why.contains("operands that are not those of")));
    assert!(f.mistakes(&[4, 1 << 58, 0]).is_empty());
    assert!(f
        .sets(&[4, 1 << 58, 0])
        .is_err_and(|why| why.contains("more than")));
    let all = [
        Operands(vec![one_tensor(&x), one_tensor(&by)]),
        Operands(vec![]),
    ];
    let none = m.gives(&words, &Items::new(&all, &[0, 1], 0, &[]).expect("an item"));
    assert!(none.is_err_and(|why| why.contains("operands that are not those of")));
    assert!(crate::mistakes::asked(&[], f.id, &[4, 1 << 58, 0], 2).is_err());
}

/// The short names of the operators, which the names of their faults begin with, are each one's
/// own.
#[test]
fn no_two_operators_name_their_faults_alike() {
    let short: Vec<&str> = formulas().filter_map(|f| f.id.rsplit('/').next()).collect();
    assert_eq!(
        short.iter().collect::<BTreeSet<_>>().len(),
        short.len(),
        "{short:?}"
    );
    let of_four = formulas().flat_map(|f| f.mistakes(small(f))).count();
    assert_eq!(
        formulas()
            .flat_map(|f| f.mistakes(small(f)))
            .map(|m| m.name)
            .collect::<BTreeSet<_>>()
            .len(),
        of_four
    );
}

/// **Kernels that go wrong at one kind of row alone, and that no general fault is, are refused**:
/// one that gives 0 where the terms of all numbers cancel, one that loses small numbers beside a
/// single large one alone, one that mixes nothing where the last copy stands alone, one that gives
/// 1 for nothing, one that leaves out weights that all lie between 0 and 1. And of the new copies
/// there is a row without the half, and one without the old copies.
#[test]
fn a_kernel_that_is_wrong_at_one_kind_of_row_is_refused() {
    let words = [4, 4096, 0];
    let (f, w) = (
        of("coral/hyper-in").expect("a formula"),
        sizes(&words).expect("sizes"),
    );
    let (rows, judge) = (f.found(&words).expect("rows").rows, judge(f, &words));
    let sizes_of = |own: &[PortValues], e: usize| {
        (0..4)
            .map(|c| (own[1][c] * own[0][c * 4096 + e]).abs())
            .sum::<f64>()
    };
    type Wrong<'a> = &'a dyn Fn(&[PortValues], &mut Vec<f64>);
    let kernels: [(&str, Wrong<'_>); 5] = [
        ("where terms cancel", &|own, y| {
            if (0..4096).all(|e| y[e].abs() * 16.0 < sizes_of(own, e)) {
                y.fill(0.0);
            }
        }),
        ("beside one large number", &|own, y| {
            let large = own[0].iter().filter(|x| x.abs() > 1000.0).count();
            if large == 4 {
                y.iter_mut()
                    .filter(|y| y.abs() < 1.0)
                    .for_each(|y| *y = 0.0);
            }
        }),
        ("the last copy alone", &|own, y| {
            if own[0][..3 * 4096].iter().all(|x| *x == 0.0) {
                y.fill(0.0);
            }
        }),
        ("without any number", &|own, y| {
            if own[0].iter().all(|x| *x == 0.0) {
                y.fill(1.0);
            }
        }),
        ("where all weights are shares", &|own, y| {
            if own[1].iter().all(|w| (0.0..1.0).contains(w)) {
                y.iter_mut()
                    .enumerate()
                    .for_each(|(e, y)| *y = (0..4).map(|c| own[0][c * 4096 + e]).sum());
            }
        }),
    ];
    for (name, wrong) in kernels {
        let refused = |row: &&search::Row| {
            let mut y = (f.value)(&FormulaContext::right(&row.numbers()), &w);
            wrong(&row.own, &mut y);
            judge.refuses(&row.own, &judge.value(&row.own).expect("a value"), &y)
        };
        let by: Vec<&str> = rows
            .iter()
            .filter(refused)
            .map(|row| row.name.as_str())
            .collect();
        println!("wrong {name}: refused by {by:?}");
        assert!(!by.is_empty(), "{name}");
    }
    let rows = of("coral/hyper-out")
        .expect("a formula")
        .found(&words)
        .expect("rows")
        .rows;
    assert!(
        rows.iter()
            .any(|row| row.own[3].iter().all(|x| (0.0..1.0).contains(x))),
        "a matrix of shares"
    );
    // The weights of V4's way out go up to 2, beside a matrix of shares.
    let cut = |row: &&search::Row| {
        row.own[3].iter().all(|x| (0.0..=1.0).contains(x))
            && row.own[2].iter().all(|x| *x >= 0.0)
            && row.own[2].iter().any(|x| *x > 1.0)
            && row.own[2].iter().any(|x| *x < 0.5)
    };
    assert!(
        rows.iter().any(|row| cut(&row)),
        "weights on both sides of 1 beside a matrix of shares"
    );
    for port in [0, 1] {
        assert!(
            rows.iter()
                .any(|row| row.own[port].iter().all(|x| *x == 0.0)),
            "input {port}"
        );
    }
    assert!(rows.iter().any(|row| row.name.starts_with("cancelled")));
}

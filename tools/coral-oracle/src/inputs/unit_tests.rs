use super::*;
use crate::fused::shown;
use crate::fused::tests::{input as numbers, units, Unit as Served};
use crate::inputs::shown::{as_read, laid, read_from};
use crate::oracle::{Members, Term};
use crate::unit::{UnitInputs, UnitOutput};

const BF16: Elem = Elem::Bf16;

/// The longest context of a served model whose turn works its angles out from the position.
const POSITIONS: u64 = 262_143;

/// A port: its elements, its format, and the weight.
type Port = (usize, Elem, Option<Vec<f64>>);

/// A served unit with made weights.
struct Made {
    steps: Vec<UnitStep>,
    ports: Vec<Port>,
    largest: Option<u64>,
}

impl Unit for Made {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        self.ports[port]
            .2
            .as_ref()
            .map(|w| w[from..from + count].to_vec())
    }

    fn largest(&self, _: usize) -> Option<u64> {
        self.largest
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

fn step(id: &str, words: &[u64], args: &[OpArg]) -> UnitStep {
    UnitStep {
        id: id.into(),
        words: words.to_vec(),
        args: args.to_vec(),
    }
}

fn input(i: usize) -> OpArg {
    OpArg::Input(i)
}

/// The ports of `served` by what reads them first: a norm's second operand is a weight, a lookup's
/// and a turn's a table.
fn made(served: &Served) -> Made {
    let readers = |port| {
        let at = |s: &UnitStep| {
            s.args
                .iter()
                .position(|a| *a == input(port))
                .map(|k| (s.id.clone(), k))
        };
        served.body.iter().find_map(at)
    };
    let port = |(port, (id, k)): (usize, (String, usize))| {
        let x = numbers(served, port, 0);
        let table = matches!(
            id.as_str(),
            "coral/lookup" | "coral/turn-cos" | "coral/turn-sin"
        );
        let elem = match (table, k) {
            (true, 0) => Elem::I32,
            (true, _) => Elem::F32,
            _ if id == "coral/rotate" && k > 0 => Elem::F32,
            _ => BF16,
        };
        (
            x.len(),
            elem,
            (k == 1 && (table || id.starts_with("coral/rms-norm"))).then_some(x),
        )
    };
    let ports: Vec<_> = (0..).map_while(readers).enumerate().map(port).collect();
    Made {
        steps: served.body.clone(),
        ports,
        largest: Some(POSITIONS),
    }
}

/// **The rows of each unit of `fused_units.txt` show each mistake that the policy asks of each of
/// its operators**: the served units that join operators, but for the experts and but for the two
/// with a state, delta rule and read, and shift and convolution, which are asked by the tool's runs
/// alone. Shown by what the unit stores alone, and no right kernel is refused in any, whether it
/// rounds what it does not store or not.
#[test]
fn the_cases_of_each_served_joined_unit_show_each_required_mistake() {
    let units = units();
    let bad: Vec<String> = std::thread::scope(|s| {
        let each: Vec<_> = units
            .iter()
            .map(|served| s.spawn(move || not_shown(served)))
            .collect();
        each.into_iter()
            .flat_map(|t| t.join().expect("no panic"))
            .collect()
    });
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The mistakes of `served` that no row shows, and why the right kernel is refused if it is.
fn not_shown(served: &Served) -> Vec<String> {
    let (name, unit) = (&served.name, made(served));
    let sizes: Vec<usize> = unit.ports.iter().map(|p| p.0).collect();
    let joined = cases(&unit.steps, &sizes, &unit).unwrap_or_else(|why| panic!("{name}: {why}"));
    let all: Vec<&InputCase> = joined.sets.iter().flat_map(|s| &s.cases).collect();
    println!(
        "JOINED {name}: {} rows, first {}, left out {:?}",
        all.len(),
        all[0].name,
        joined.left_out
    );
    let weights: Vec<Option<Vec<f64>>> = unit.ports.iter().map(|p| p.2.clone()).collect();
    let forms: Vec<(usize, Elem)> = unit.ports.iter().map(|p| (p.0, p.1)).collect();
    let own = as_read(&joined.sets, &weights, &forms);
    let inputs = read_from(&own, &weights);
    let outputs = served.stored.iter().enumerate();
    let outputs = outputs.filter_map(|(j, elem)| {
        elem.map(|elem| UnitOutput {
            of: OpArg::Body(j),
            elem,
        })
    });
    match shown(
        &unit.steps,
        &outputs.collect::<Vec<_>>(),
        &inputs,
        all.len() as u64,
    ) {
        Err(why) => vec![format!("{name}: {why}")],
        Ok(of) => {
            let share = |s: &crate::fused::MistakeShown| s.best.map_or(f64::INFINITY, |w| w.share);
            let weakest = of
                .iter()
                .min_by(|a, b| share(a).total_cmp(&share(b)))
                .expect("a mistake");
            println!(
                "JOINED {name}: {} mistakes, the weakest {} at {} is {:.2} of the limit in {}",
                of.len(),
                weakest.name,
                weakest.step,
                share(weakest),
                weakest.best.map_or("no row", |w| &all[w.item].name)
            );
            let open = of.iter().filter(|s| s.refused.is_none());
            open.map(|s| {
                format!(
                    "{name}: hidden: {} at step {}, {}",
                    s.name, s.step, unit.steps[s.step].id
                )
            })
            .collect()
        }
    }
}

/// Before a norm a sum is as small as the epsilon's root: one addend is, and the other is 0. So the
/// epsilon counts behind the sum too.
#[test]
fn a_case_behind_a_sum_comes_back_as_one_addend() {
    let served = units()
        .into_iter()
        .find(|u| u.name.contains("fi_cute_fused_add_rmsnorm"))
        .expect("the unit");
    let unit = made(&served);
    let joined = cases(&unit.steps, &[2048; 3], &unit).expect("rows");
    let small = joined.sets[0]
        .cases
        .iter()
        .find(|r| r.name.contains("as-small-as-the-epsilon"))
        .expect("the small row");
    let [PortNumbers::Of(x), PortNumbers::Of(zeros), PortNumbers::Held] = &small.items[0][..]
    else {
        panic!("the ports")
    };
    assert!(zeros.iter().all(|x| *x == 0.0) && x.iter().all(|x| x.abs() <= 1.0 / 512.0));
}

/// Control: rows that are all alike hide the mistake that takes another row, and it is named.
#[test]
fn rows_that_are_alike_hide_a_mistake() {
    let steps = [step("coral/add", &[8, 2, 0], &[input(0), input(1)])];
    let (a, b) = (plain(0, 0, 8), plain(0, 1, 8));
    let held = vec![UnitInputs::of_tensors(&[&a, &b]); 2];
    let of = shown(
        &steps,
        &[UnitOutput {
            of: OpArg::Body(0),
            elem: BF16,
        }],
        &held,
        2,
    )
    .expect("judged");
    let open: Vec<&str> = of
        .iter()
        .filter(|s| s.refused.is_none())
        .map(|s| s.name)
        .collect();
    assert_eq!(open, ["last-addend-of-the-next-row"]);
}

/// A unit of one operator has the operator's own rows, at the unit's own ports.
#[test]
fn a_unit_of_one_operator_keeps_its_rows() {
    let words = [32, 2048];
    let steps = vec![step(
        "coral/lookup",
        &[1, words[0], words[1]],
        &[input(2), input(0)],
    )];
    let ports = vec![(1 << 16, BF16, None), (3, BF16, None), (1, Elem::I32, None)];
    let made = Made {
        steps,
        ports,
        largest: None,
    };
    let joined = cases(&made.steps, &[1 << 16, 3, 1], &made).expect("rows");
    let [set] = &joined.sets[..] else {
        panic!("one set has every pattern")
    };
    assert_eq!((set.put.len(), set.put[0].0, set.cases.len()), (1, 0, 32));
    let [PortNumbers::Held, PortNumbers::Held, PortNumbers::Of(first)] = &set.cases[0].items[0][..]
    else {
        panic!("the ports")
    };
    assert_eq!(
        (first[0], set.cases[0].shows.contains(&"next-table-row")),
        (31.0, true)
    );
}

/// A unit without an operator moves every pattern; a weight and a port of whole numbers stay as
/// they are.
#[test]
fn a_unit_without_an_operator_moves_every_pattern() {
    let made = |largest| Made {
        steps: vec![],
        ports: vec![(512, BF16, None), (4, BF16, Some(vec![1.0; 4]))],
        largest,
    };
    let joined = cases(&[], &[512, 4], &made(None)).expect("rows");
    assert_eq!(joined.sets[0].cases.len(), 128);
    assert!(joined.sets[0]
        .cases
        .iter()
        .all(|r| matches!(r.items[0][..], [PortNumbers::Bits(_), PortNumbers::Held])));
    assert!(
        cases(&[], &[512, 4], &made(Some(7))).is_err(),
        "nothing that a row may set"
    );
}

/// A unit whose ports take none of its operators' rows is an error, never an empty list.
#[test]
fn a_unit_that_no_row_reaches_is_an_error() {
    let steps = [
        step("coral/add", &[8, 2, 0], &[input(0), input(1)]),
        step("coral/scale", &[8, 1, 2, 0], &[OpArg::Body(0)]),
    ];
    let unit = made(&units().into_iter().next().expect("a unit"));
    assert!(!cases(&steps, &[8, 8], &unit).expect("rows").sets.is_empty());
    let why = cases(&steps, &[1, 1], &unit).expect_err("no row");
    assert!(
        why.starts_with("no row reaches the unit: ") && why.contains("coral/add"),
        "{why}"
    );
}

/// **One operator whose two operands are one port** has no rows of its own there, and says at which
/// port they meet: one operand's numbers would stand for both. The same for a port that the unit
/// does not have.
#[test]
fn an_operator_with_one_port_for_two_operands_is_told() {
    let unit = made(&units().into_iter().next().expect("a unit"));
    let sum = |a, b| [step("coral/add", &[8, 2, 0], &[input(a), input(b)])];
    assert!(!cases(&sum(0, 1), &[8, 8], &unit)
        .expect("rows")
        .sets
        .is_empty());
    let why = cases(&sum(0, 0), &[8, 8], &unit).expect_err("no row");
    assert!(why.contains("its own operands meet at port 0"), "{why}");
    let why = cases(&sum(0, 2), &[8, 8], &unit).expect_err("no row");
    assert!(why.contains("no port 2"), "{why}");
}

/// A latent attention behind the two slices of its query, for one row of each of two requests: by
/// request the places that it sees.
struct TwoRequests([usize; 2]);

/// Its heads, and a head's numbers without position and with it, a latent's, a value's.
const SPLIT: [usize; 5] = [2, 8, 4, 16, 8];

impl Unit for TwoRequests {
    fn weight(&self, _: usize, _: usize, _: usize) -> Option<Vec<f64>> {
        None
    }

    fn largest(&self, _: usize) -> Option<u64> {
        None
    }

    fn items(&self) -> usize {
        2
    }

    fn members(&self, port: usize, item: usize) -> usize {
        if port >= 2 {
            self.0[item]
        } else {
            1
        }
    }

    fn request(&self, item: usize) -> usize {
        item
    }
}

/// The unit's operators, and the elements of its ports at the first request: the query, the weight,
/// the latents and the keys.
fn split(of: &TwoRequests) -> (Vec<UnitStep>, [usize; 4]) {
    let [heads, nope, rope, latent, value] = SPLIT;
    let words = |of: &[usize]| of.iter().map(|w| *w as u64).collect::<Vec<_>>();
    let slice = |from, count| {
        step(
            "coral/slice",
            &words(&[heads, nope + rope, from, count]),
            &[input(0)],
        )
    };
    let args = [OpArg::Body(0), OpArg::Body(1), input(1), input(2), input(3)];
    let attend = step(
        "coral/mla-attend-latent",
        &words(&[1, heads, nope, rope, latent, value, 1, 1, 0]),
        &args,
    );
    let ports = [
        heads * (nope + rope),
        heads * (nope + value) * latent,
        of.0[0] * latent,
        of.0[0] * rope,
    ];
    (vec![slice(0, nope), slice(nope, rope), attend], ports)
}

/// **A request's window has its own length, whatever the first one's is**: in a step of requests of
/// 129 and of 128 places each gets a row over all that it sees, in each kind of numbers.
#[test]
fn each_request_has_a_case_as_long_as_its_own_window() {
    let [.., rope, latent, _] = SPLIT;
    for of in [[129, 128], [128, 129], [128, 128]] {
        let unit = TwoRequests(of);
        let (steps, ports) = split(&unit);
        let joined = cases(&steps, &ports, &unit).expect("rows");
        let left: Vec<_> = joined
            .left_out
            .iter()
            .filter(|why| why.contains("attend-latent"))
            .collect();
        assert!(left.is_empty(), "{of:?}: {left:?}");
        let sets: Vec<&Set> = joined
            .sets
            .iter()
            .filter(|set| !set.put.is_empty())
            .collect();
        assert_eq!(
            sets.len(),
            4,
            "{of:?}: the orderly numbers, the random ones, those that look at two places and the largest"
        );
        for set in sets {
            let long = |x: &PortNumbers| {
                if let PortNumbers::Of(x) = x {
                    x.len()
                } else {
                    0
                }
            };
            let has: Vec<_> = set
                .cases
                .iter()
                .map(|r| [long(&r.items[0][2]), long(&r.items[0][3])])
                .collect();
            assert_eq!(has, of.map(|n| [n * latent, n * rope]), "{of:?}");
        }
    }
}

/// **What is no item's length is told as before**: a row for a port that is no window, one element
/// short; one for a window that no request has; and two rows of other lengths at one port.
#[test]
fn a_case_of_no_items_length_is_told() {
    let unit = TwoRequests([129, 128]);
    let (steps, ports) = split(&unit);
    let body = Body {
        steps: &steps,
        ports: &ports,
        unit: &unit,
    };
    let put = |slots: &mut [Slot], port: usize, n: usize| match body.place(
        slots,
        input(port),
        &vec![Some(0.0); n],
        Taken::Refused,
    ) {
        Ok(_) => String::new(),
        Err(why) => format!("{why:?}"),
    };
    let fresh = || vec![Slot::Free; ports.len()];
    let latent = SPLIT[3];
    assert_eq!(put(&mut fresh(), 2, 129 * latent), "");
    assert_eq!(put(&mut fresh(), 2, 128 * latent), "");
    for (port, n) in [
        (0, ports[0] - 1),
        (1, ports[1] / 2),
        (2, 127 * latent),
        (2, 128 * latent + 1),
        (2, 0),
    ] {
        let why = put(&mut fresh(), port, n);
        assert!(
            why.contains(&format!(
                "port {port} has {} elements, the row gives {n}",
                ports[port]
            )),
            "{why}"
        );
    }
    let mut slots = fresh();
    assert_eq!(put(&mut slots, 2, 129 * latent), "");
    let why = put(&mut slots, 2, 128 * latent);
    assert!(
        why.contains(&format!("port 2 holds a row of {} elements", 129 * latent)),
        "{why}"
    );
}

/// **No set without a row stands among the others**: a run over it would ask nothing. Here the rows
/// of a lookup, which come with a table written for them, do not fit its port, and those of a slice
/// beside it do.
#[test]
fn a_set_whose_rows_do_not_fit_is_told_and_not_given() {
    let steps = [
        step("coral/lookup", &[1, 64, 8], &[input(0), input(1)]),
        step("coral/slice", &[1, 16, 4, 8], &[input(2)]),
    ];
    let ports = |ids| {
        vec![
            (ids, Elem::I32, None),
            (64 * 8, BF16, None),
            (16, BF16, None),
        ]
    };
    let of = |ids| {
        let unit = Made {
            steps: steps.to_vec(),
            ports: ports(ids),
            largest: None,
        };
        cases(&steps, &[ids, 64 * 8, 16], &unit).expect("rows")
    };
    assert!(
        of(1).sets.iter().any(|set| !set.put.is_empty()),
        "with its port the lookup has a set of its own"
    );
    let joined = of(2);
    assert!(
        joined
            .sets
            .iter()
            .all(|set| !set.cases.is_empty() && set.put.is_empty()),
        "{:?}",
        joined.sets
    );
    assert!(
        joined
            .left_out
            .iter()
            .any(|why| why.contains("coral/lookup")),
        "{:?}",
        joined.left_out
    );
}

/// **Each row of a table as long as a model's positions comes out once, in its order**, and in
/// seconds: no turn looks at all rows again.
#[test]
fn a_table_of_many_rows_comes_out_row_by_row() {
    const ROWS: usize = 1 << 17;
    let steps = vec![
        step("coral/lookup", &[1, ROWS as u64, 2], &[input(0), input(1)]),
        step("coral/slice", &[1, 2, 1, 1], &[OpArg::Body(0)]),
    ];
    let ports = vec![(1, Elem::I32, None), (2 * ROWS, BF16, None)];
    let unit = Made {
        steps,
        ports,
        largest: None,
    };
    let joined = cases(&unit.steps, &[1, 2 * ROWS], &unit).expect("rows");
    assert!(!joined.sets.is_empty(), "{:?}", joined.left_out);
    for set in &joined.sets {
        let of = |row: &InputCase| match &row.items[0][0] {
            PortNumbers::Of(x) => x[0],
            other => panic!("{other:?}"),
        };
        assert!(
            set.cases
                .iter()
                .map(of)
                .eq((0..ROWS).rev().map(|r| r as f64)),
            "{} rows",
            set.cases.len()
        );
    }
}

/// **Four parts of a row that look up one row of one table have one set of rows**, with the numbers
/// behind each part: a kernel turns each part of a row's heads by the row's own angles. With a set
/// for each of them every row of the table was held against every other, and nobody saw the end of
/// it.
#[test]
fn parts_that_look_up_the_same_row_share_its_rows() {
    const ROWS: usize = 1 << 17;
    let mut steps = vec![];
    for _ in 0..4 {
        let angles = steps.len();
        steps.push(step(
            "coral/lookup",
            &[1, ROWS as u64, 2],
            &[input(0), input(1)],
        ));
        steps.push(step("coral/slice", &[1, 2, 1, 1], &[OpArg::Body(angles)]));
    }
    assert_eq!(firsts(&steps), [0, 1, 0, 1, 0, 1, 0, 1]);
    // Another table, other words or another operand in front make another step.
    let mut others = steps.clone();
    others[2].args[1] = input(2);
    others[4].words[2] = 4;
    assert_eq!(firsts(&others), [0, 1, 2, 3, 4, 5, 0, 1]);
    let unit = Made {
        steps,
        ports: vec![(1, Elem::I32, None), (2 * ROWS, BF16, None)],
        largest: None,
    };
    let joined = cases(&unit.steps, &[1, 2 * ROWS], &unit).expect("rows");
    let first = &joined.sets[0].cases;
    assert_eq!(first.len(), ROWS, "{:?}", joined.left_out);
    for part in [0, 2, 4, 6] {
        let own = |x: &StepCoverage| matches!(x, StepCoverage::Own(s, _) if *s == part);
        assert!(first[0].brings.iter().any(own), "{part}");
    }
}

/// **A step behind a lookup gets its rows by the table**, as the scaled words of Gemma 3: a scale
/// of a word's numbers, and the sum of it with a port. A few rows of the table are written for a
/// set, the ids name them, and each mistake that the policy asks shows; the right kernel is refused
/// in none.
#[test]
fn a_step_behind_a_lookup_gets_its_rows_by_the_table() {
    const ROWS: usize = 4096;
    const WIDTH: usize = 256;
    let lookup = step(
        "coral/lookup",
        &[1, ROWS as u64, WIDTH as u64],
        &[input(0), input(1)],
    );
    // About the root of 5,376, as Gemma scales its words.
    let scale = step("coral/scale", &[WIDTH as u64, 147, 2, 0], &[OpArg::Body(0)]);
    let sum = step(
        "coral/add",
        &[WIDTH as u64, 2, 0],
        &[OpArg::Body(1), input(2)],
    );
    let words: Vec<f64> = (0..ROWS).flat_map(|r| plain(r, 5, WIDTH)).collect();
    let ports = [
        (1, Elem::I32, None),
        (ROWS * WIDTH, BF16, Some(words)),
        (WIDTH, BF16, None),
    ];
    for steps in [
        vec![lookup.clone(), scale.clone()],
        vec![lookup, scale, sum],
    ] {
        let ports: Vec<_> = ports[..if steps.len() == 2 { 2 } else { 3 }].to_vec();
        let sizes: Vec<usize> = ports.iter().map(|p| p.0).collect();
        let unit = Made {
            steps,
            ports,
            largest: Some(ROWS as u64 - 1),
        };
        let joined = cases(&unit.steps, &sizes, &unit).expect("rows");
        assert_eq!(joined.left_out, Vec::<String>::new());
        let by_table: Vec<&Set> = joined.sets.iter().filter(|s| !s.put.is_empty()).collect();
        let [set] = by_table[..] else {
            panic!("{} sets that write", by_table.len())
        };
        let [(1, PortNumbers::From(0, x))] = &set.put[..] else {
            panic!("{:?}", set.put.len())
        };
        assert_eq!(
            (x.len(), set.cases.len()),
            (3 * WIDTH, 3),
            "{:?}",
            set.cases.iter().map(|r| &r.name).collect::<Vec<_>>()
        );
        let weights: Vec<Option<Vec<f64>>> = unit.ports.iter().map(|p| p.2.clone()).collect();
        let last = unit.steps.len() - 1;
        let refused = |sets: &[Set]| {
            let (names, own) = laid(sets, &weights);
            // As it is read from what is stored.
            let stored = |(x, (_, elem, _)): (Option<Vec<f64>>, &Port)| {
                x.map(|x| {
                    x.iter()
                        .flat_map(|x| elem.values(&elem.encode(*x)))
                        .collect()
                })
            };
            let own: Vec<_> = own
                .into_iter()
                .map(|r| r.into_iter().zip(&unit.ports).map(stored).collect())
                .collect();
            let outputs = [UnitOutput {
                of: OpArg::Body(last),
                elem: BF16,
            }];
            let of = shown(
                &unit.steps,
                &outputs,
                &read_from(&own, &weights),
                names.len() as u64,
            );
            of.expect("a right kernel")
                .into_iter()
                .map(|m| (m.step, m.name, m.refused.map(|i| names[i].clone())))
                .collect::<Vec<_>>()
        };
        let all = refused(&joined.sets);
        assert!(all.iter().all(|(.., by)| by.is_some()), "{all:?}");
        // The set by itself shows what the scale may do wrong, and what is behind it.
        for (step, mistake, by) in refused(std::slice::from_ref(set))
            .into_iter()
            .filter(|(step, ..)| *step > 0)
        {
            println!("BEHIND {last} steps, the set alone, {mistake} at {step}: {by:?}");
            assert!(by.is_some(), "{mistake} at step {step}");
        }
    }
}

/// Where the ids may name fewer rows than are wanted, the rows that find no place are named, and
/// nothing is written past them.
#[test]
fn rows_behind_a_lookup_that_its_ids_cannot_name_are_named() {
    let steps = vec![
        step("coral/lookup", &[1, 64, 16], &[input(0), input(1)]),
        step("coral/scale", &[16, 147, 2, 0], &[OpArg::Body(0)]),
    ];
    let ports = vec![
        (1, Elem::I32, None),
        (64 * 16, BF16, Some(plain(0, 1, 64 * 16))),
    ];
    let joined = cases(
        &steps,
        &[1, 64 * 16],
        &Made {
            steps: steps.clone(),
            ports,
            largest: Some(1),
        },
    )
    .expect("rows");
    let set = joined
        .sets
        .iter()
        .find(|s| !s.put.is_empty())
        .expect("a set");
    assert_eq!(set.cases.len(), 2);
    assert!(matches!(&set.put[..], [(1, PortNumbers::From(0, x))] if x.len() == 2 * 16));
    let why = "1 coral/scale large: the table of the lookup 0 has no more rows for it";
    assert_eq!(joined.left_out, [why]);
}

/// The sets of `joined` that write a part of a table.
fn that_write(joined: &JoinedCases) -> Vec<&Set> {
    joined
        .sets
        .iter()
        .filter(|s| {
            s.put
                .iter()
                .any(|(_, x)| matches!(x, PortNumbers::From(..)))
        })
        .collect()
}

/// The rows of `steps` over ports of made numbers.
fn over(steps: &[UnitStep], ports: Vec<Port>, largest: u64) -> JoinedCases {
    let sizes: Vec<usize> = ports.iter().map(|p| p.0).collect();
    cases(
        steps,
        &sizes,
        &Made {
            steps: steps.to_vec(),
            ports,
            largest: Some(largest),
        },
    )
    .expect("rows")
}

/// **A row that a table cannot take is named, and nothing of it is written**: bit patterns behind a
/// lookup, in a unit that only moves numbers; and two lookups by the same ids in two tables, which
/// would have to name two rows at once.
#[test]
fn a_case_that_no_table_takes_is_named_and_leaves_nothing() {
    let (ids, table) = (
        (1, Elem::I32, None),
        (64 * 16, BF16, Some(plain(0, 1, 64 * 16))),
    );
    let lookup = |table| step("coral/lookup", &[1, 64, 16], &[input(0), input(table)]);
    let slice = step("coral/slice", &[1, 16, 0, 16], &[OpArg::Body(0)]);
    let joined = over(&[lookup(1), slice], vec![ids.clone(), table.clone()], 63);
    let why = "only numbers are written into the table of the lookup 0";
    assert!(
        joined
            .left_out
            .iter()
            .any(|x| x.starts_with("1 coral/slice") && x.ends_with(why)),
        "{:?}",
        joined.left_out
    );
    assert_eq!(that_write(&joined), Vec::<&Set>::new());

    let both = step(
        "coral/concat",
        &[1, 16, 16],
        &[OpArg::Body(0), OpArg::Body(1)],
    );
    let scale = step("coral/scale", &[32, 147, 2, 0], &[OpArg::Body(2)]);
    let joined = over(
        &[lookup(1), lookup(2), both, scale],
        vec![ids, table.clone(), table],
        u64::MAX,
    );
    let named = joined
        .left_out
        .iter()
        .filter(|x| x.ends_with("the ids of the lookup 1 name another row"))
        .count();
    assert_eq!(
        (named, that_write(&joined)),
        (3, vec![]),
        "{:?}",
        joined.left_out
    );
}

/// **Two lookups in one table have rows of their own**, one behind another; and where the table has
/// one row left for a pair, the pair is named and the one is not written.
#[test]
fn two_lookups_in_one_table_do_not_share_a_row() {
    let ids = (1, Elem::I32, None);
    let ports = vec![
        ids.clone(),
        ids,
        (64 * 16, BF16, Some(plain(0, 1, 64 * 16))),
    ];
    let lookup = |ids| step("coral/lookup", &[1, 64, 16], &[input(ids), input(2)]);
    let both = step(
        "coral/concat",
        &[1, 16, 16],
        &[OpArg::Body(0), OpArg::Body(1)],
    );
    let steps = [
        lookup(0),
        lookup(1),
        both,
        step("coral/scale", &[32, 147, 2, 0], &[OpArg::Body(2)]),
    ];
    for (largest, pairs) in [(63, 3), (4, 2)] {
        let joined = over(&steps, ports.clone(), largest);
        let [set] = that_write(&joined)[..] else {
            panic!("{:?}", joined.left_out)
        };
        assert!(
            matches!(&set.put[..], [(2, PortNumbers::From(0, x))] if x.len() == pairs * 2 * 16),
            "{largest}"
        );
        let ids = |row: &InputCase| [0, 1].map(|p| row.items[0][p].clone());
        let wanted =
            (0..pairs).map(|k| [2 * k, 2 * k + 1].map(|r| PortNumbers::Of(vec![r as f64])));
        assert_eq!(
            set.cases.iter().map(ids).collect::<Vec<_>>(),
            wanted.collect::<Vec<_>>()
        );
        let short = joined
            .left_out
            .iter()
            .filter(|x| x.ends_with("the table of the lookup 1 has no more rows for it"));
        assert_eq!(short.count(), 3 - pairs, "{:?}", joined.left_out);
    }
}

/// **What a weight adds is taken off the number that a row may set**: behind a bias and a second
/// sum the norm reads its row as it was made, but for the rounding of that number.
#[test]
fn a_case_behind_a_bias_reaches_the_norm() {
    let (rows_of, width) = (4usize, 144usize);
    let n = rows_of * width;
    let bias: Vec<f64> = plain(9, 1, width);
    let steps = vec![
        step(
            "coral/repeat-slice",
            &[width as u64, 0, width as u64, rows_of as u64],
            &[input(1)],
        ),
        step("coral/add", &[n as u64, 2, 0], &[input(0), OpArg::Body(0)]),
        step(
            "coral/layer-norm",
            &[rows_of as u64, width as u64, 1, 1_000_000, 0],
            &[OpArg::Body(1), input(2), input(3)],
        ),
    ];
    let one = vec![1.0; width];
    let ports = vec![
        (n, BF16, None),
        (width, BF16, Some(bias.clone())),
        (width, BF16, Some(one.clone())),
        (width, BF16, Some(one)),
    ];
    let unit = Made {
        steps,
        ports,
        largest: None,
    };
    let joined = cases(&unit.steps, &[n, width, width, width], &unit).expect("rows");
    let small = joined
        .sets
        .iter()
        .flat_map(|s| &s.cases)
        .find(|r| r.name.contains("as-small-as-the-epsilon"));
    let PortNumbers::Of(x) = &small.expect("the row").items[0][0] else {
        panic!("numbers")
    };
    let behind = x
        .iter()
        .enumerate()
        .map(|(i, x)| (x + bias[i % width]).abs())
        .fold(0.0, f64::max);
    assert!(behind > 0.0 && behind < 2e-3, "{behind}");
}

/// **A joined row says whose own row it brings, if all of it stands at the ports**: that of an
/// operator behind a slice, and that the numbers came through the slice. One that comes in another
/// size, as through a norm, or of which an operand is a weight or what another operator makes, is
/// not said to be there.
#[test]
fn a_joined_row_says_what_it_brings_whole() {
    let product = |x: OpArg| step("coral/matmul", &[1, 8, 16, 0], &[x, input(1)]);
    let weight = |n: usize| {
        (
            n,
            BF16,
            Some(
                (0..n)
                    .map(|i| ((i * 53 % 97) as f64 - 48.0) / 64.0)
                    .collect(),
            ),
        )
    };
    let of = |steps: &[UnitStep], ports: Vec<Port>| -> Vec<StepCoverage> {
        over(steps, ports, 0)
            .sets
            .into_iter()
            .flat_map(|s| s.cases)
            .flat_map(|r| r.brings)
            .collect()
    };
    let slice = step("coral/slice", &[1, 24, 4, 16], &[input(0)]);
    let behind = of(
        &[slice, product(OpArg::Body(0))],
        vec![(24, BF16, None), weight(128)],
    );
    assert!(behind.contains(&StepCoverage::Through(0)), "{behind:?}");
    assert!(
        behind
            .iter()
            .any(|x| matches!(x, StepCoverage::Own(1, shows) if !shows.is_empty())),
        "{behind:?}"
    );
    let scaled = step(
        "coral/rms-norm",
        &[1, 16, 1, 100_000, 0],
        &[input(0), input(2)],
    );
    let turned = of(
        &[scaled, product(OpArg::Body(0))],
        vec![(16, BF16, None), weight(128), weight(16)],
    );
    assert!(
        !turned
            .iter()
            .any(|x| matches!(x, StepCoverage::Own(1, _) | StepCoverage::Through(_))),
        "{turned:?}"
    );
}

/// **A row for which a weight is written has numbers at the other ports too**: the unit that norms
/// a latent, turns a part of the queries and of the key, and stores them. The norm's rows write its
/// weight, so they are a set of their own; the queries, which no norm reads, would keep the bits
/// that the step left, and a copy of those is judged as well.
#[test]
fn a_case_with_a_weight_of_its_own_leaves_no_port_as_it_was() {
    let (heads, stays, turned, latent) = (2, 4, 4, 8);
    let (head, both) = (stays + turned, latent + turned);
    let (q, kv, w, freq, pos) = (input(0), input(1), input(2), input(3), input(4));
    let b = OpArg::Body;
    let steps = vec![
        step("coral/slice", &[1, both, 0, latent], &[kv]),
        step("coral/rms-norm", &[1, latent, 1, 1_000_000, 0], &[b(0), w]),
        step("coral/turn-cos", &[1, turned / 2, 1], &[pos, freq]),
        step("coral/turn-sin", &[1, turned / 2, 1], &[pos, freq]),
        step("coral/slice", &[heads, head, 0, stays], &[q]),
        step("coral/slice", &[heads, head, stays, turned], &[q]),
        step(
            "coral/rotate-pairs",
            &[1, heads, turned, 0],
            &[b(5), b(2), b(3)],
        ),
        step("coral/concat", &[heads, stays, turned], &[b(4), b(6)]),
        step("coral/slice", &[1, both, latent, turned], &[kv]),
        step(
            "coral/rotate-pairs",
            &[1, 1, turned, 0],
            &[b(8), b(2), b(3)],
        ),
    ];
    let sizes = [heads * head, both, latent, turned / 2, 1].map(|n| n as usize);
    let weight = |n: usize| Some((1..=n).map(|i| i as f64 / 4.0).collect::<Vec<f64>>());
    let unit = Made {
        steps: steps.clone(),
        ports: vec![
            (sizes[0], BF16, None),
            (sizes[1], BF16, None),
            (sizes[2], BF16, weight(sizes[2])),
            (sizes[3], Elem::F32, weight(sizes[3])),
            (sizes[4], Elem::I32, None),
        ],
        largest: Some(POSITIONS),
    };
    let joined = cases(&steps, &sizes, &unit).expect("rows");
    let own: Vec<&Set> = joined
        .sets
        .iter()
        .filter(|set| !set.put.is_empty())
        .collect();
    assert!(!own.is_empty(), "the norm's rows write its weight");
    for row in own.iter().flat_map(|set| &set.cases) {
        for port in [0, 1, 4] {
            assert!(
                row.items.iter().all(|item| item[port] != PortNumbers::Held),
                "{}: port {port} keeps what the step left there",
                row.name
            );
        }
    }
}

/// A unit one of whose ports keeps what the step put there.
struct Keeping(Made, Option<usize>);

impl Unit for Keeping {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        self.0.weight(port, from, count)
    }

    fn largest(&self, port: usize) -> Option<u64> {
        self.0.largest(port)
    }

    fn keeps(&self, port: usize) -> bool {
        self.1 == Some(port)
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
}

/// **A row leaves a port alone that keeps its number, and is there without it**: a norm whose rows
/// are filled up by those of a lookup beside it, as an entry of DeepSeek-V4 has the two. Where the
/// position may be set the lookup's rows set it, so the same unit shows that the rows would.
#[test]
fn a_row_leaves_a_port_that_keeps_its_number() {
    let steps = [
        step(
            "coral/rms-norm",
            &[1, 8, 1, 1_000_000, 0],
            &[input(0), input(1)],
        ),
        step("coral/lookup-back", &[64, 8, 3], &[input(2), input(3)]),
        step("coral/add", &[8, 2, 0], &[OpArg::Body(0), OpArg::Body(1)]),
    ];
    let ports = vec![
        (8, BF16, None),
        (8, BF16, Some(plain(0, 1, 8))),
        (1, Elem::I64, None),
        (64 * 8, BF16, Some(plain(0, 2, 64 * 8))),
    ];
    let sizes: Vec<usize> = ports.iter().map(|p| p.0).collect();
    let made = |keeps| {
        let unit = Made {
            steps: steps.to_vec(),
            ports: ports.clone(),
            largest: Some(63),
        };
        cases(&steps, &sizes, &Keeping(unit, keeps)).expect("rows")
    };
    let set = |joined: &JoinedCases, port: usize| {
        let rows = || joined.sets.iter().flat_map(|s| &s.cases);
        let held = rows().filter(|r| matches!(r.items[0][port], PortNumbers::Held));
        (rows().count() - held.count(), rows().count())
    };
    let of_the_lookup = |joined: &JoinedCases| {
        let told = joined.left_out.iter();
        told.filter(|x| x.starts_with("1 coral/lookup-back position-") && x.ends_with(&kept(2)))
            .count()
    };
    let (free, keeping) = (made(None), made(Some(2)));
    let (all, rows) = set(&free, 2);
    assert!(all > 0 && all == rows, "{all} of {rows} set the position");
    assert_eq!(of_the_lookup(&free), 0);
    let (moved, rows) = set(&keeping, 2);
    assert!(rows > 0 && moved == 0, "{moved} of {rows} set it still");
    assert_eq!(set(&keeping, 0), (rows, rows), "the norm has its rows");
    assert!(of_the_lookup(&keeping) > 0, "{:?}", keeping.left_out);
}

/// **Two halves of a row that come from one operand by the same other numbers are one row**: the
/// rounding of an entry whose last numbers are turned reads both halves of one mean, and the gates
/// that give the first give the second. Where the halves would need other numbers at one place
/// there is no row.
#[test]
fn halves_that_need_the_same_numbers_meet() {
    let steps = [
        step("coral/block-entry", &[2, 0, 128, 0], &[input(0), input(1)]),
        step("coral/slice", &[1, 128, 0, 64], &[OpArg::Body(0)]),
        step("coral/slice", &[1, 128, 64, 64], &[OpArg::Body(0)]),
        step(
            "coral/concat",
            &[1, 64, 64],
            &[OpArg::Body(1), OpArg::Body(2)],
        ),
        step("coral/mx-codes", &[128, 128, 8, 22], &[OpArg::Body(3)]),
    ];
    let left = |steps: &[UnitStep]| -> Vec<String> {
        let ports = vec![(256, Elem::F32, None), (256, Elem::F32, None)];
        let told = over(steps, ports, 1).left_out;
        told.into_iter()
            .filter(|x| x.starts_with("4 coral/mx-codes"))
            .collect()
    };
    assert_eq!(left(&steps), Vec::<String>::new());
    // Planted: both halves from the first one, which cannot hold two.
    let mut twice = steps;
    twice[2].words[2] = 0;
    assert!(left(&twice).iter().any(|x| x.contains("meet at port")));
}

/// `x` as the steps of an entry, of `row` numbers each.
fn members_of(x: &[f64], row: usize) -> Members<'_> {
    let one = |values| Term {
        values,
        bounds: &[],
    };
    Members(x.chunks(row).map(one).collect())
}

/// **The rows of two entries behind one another both stand in the memory that they share**: each of
/// the two reads another half of the four rows between them. So the first one's row as small as the
/// epsilon's root is as small when the next one's is laid, whichever that is, and a norm without
/// the epsilon shows. Control: with the numbers that no step reads written too it does not.
#[test]
fn a_row_of_the_next_entry_leaves_the_small_numbers_alone() {
    const ROW: usize = 32;
    let steps = [
        step("coral/block-entry", &[4, 1, 16, 0], &[input(0), input(1)]),
        step(
            "coral/rms-norm",
            &[1, 16, 1, 1_000_000, 0],
            &[OpArg::Body(0), input(2)],
        ),
    ];
    let ports = vec![
        (8 * ROW, Elem::F32, None),
        (8 * ROW, Elem::F32, None),
        (16, BF16, Some(plain(0, 1, 16))),
    ];
    let joined = over(&steps, ports, 1);
    let rows: Vec<&InputCase> = joined
        .sets
        .iter()
        .filter(|s| s.put.is_empty())
        .flat_map(|s| &s.cases)
        .collect();
    let small = rows
        .iter()
        .find(|r| r.name.contains("as-small-as-the-epsilon"))
        .expect("the row");
    let entry = Op::from_attributes(&steps[0].id, &steps[0].words)
        .expect("words")
        .0;
    // The first entry's mean square once both rows are laid, the numbers that a row does not read
    // as `rest` says.
    let mean = |next: &InputCase, rest: Option<f64>| -> f64 {
        let port = |p: usize| -> Vec<f64> {
            let mut kept = vec![0.5; 12 * ROW];
            for (at, row) in [(0, small), (4, &next)] {
                let PortNumbers::Read(x) = &row.items[0][p] else {
                    panic!("{}: {p}", row.name)
                };
                assert_eq!(x.iter().flatten().count(), 8 * ROW / 2, "{}", row.name);
                let to = kept[at * ROW..].iter_mut().zip(x);
                to.for_each(|(to, x)| *to = x.or(rest).unwrap_or(*to));
            }
            kept.truncate(8 * ROW);
            kept
        };
        let (values, gates) = (port(0), port(1));
        let got = crate::oracle::node(&entry, &[members_of(&values, ROW), members_of(&gates, ROW)])
            .expect("a value")
            .values;
        got.iter().map(|x| x * x).sum::<f64>() / 16.0
    };
    assert!(rows.len() > 5, "{} rows", rows.len());
    for next in &rows {
        let is = mean(next, None);
        assert!(is > 0.0 && is < 1e-6, "behind it {}: {is}", next.name);
        assert!(mean(next, Some(0.75)) > 1e-3, "{}", next.name);
    }
}

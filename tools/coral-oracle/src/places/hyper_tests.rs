//! What the found rows show at DeepSeek-V4's own sizes, operator by operator, and in a unit that
//! keeps the mixed row nowhere.
use crate::fused::{shown, UnitStep};
use crate::inputs::shown::{all_shown, laid, read_from, weights, Made, ItemPorts};
use crate::inputs::unit::cases;
use crate::inputs::Unit;
use crate::judge::stored::Elem;
use crate::oracle::OpArg::{self, Body, Input};
use crate::unit::{judge, UnitOutput};

const BF16: Elem = Elem::Bf16;
const F32: Elem = Elem::F32;
/// Copies of the hidden row.
const K: u64 = 4;
const WIDTH: u64 = 256;

fn made(id: &'static str, words: &[u64], ports: Vec<(Elem, Option<Vec<f64>>)>, out: Elem) -> Made {
    Made {
        id,
        words: words.to_vec(),
        ports,
        out,
        largest: None,
    }
}

/// The two mixings of `copies` copies of `width` numbers, stored as `out`.
fn mixings(copies: u64, width: u64, out: Elem) -> [Made; 2] {
    let words = [copies, width, u64::from(out == F32)];
    [
        made(
            "coral/hyper-in",
            &words,
            vec![(BF16, None), (F32, None)],
            out,
        ),
        made(
            "coral/hyper-out",
            &words,
            vec![(BF16, None), (BF16, None), (F32, None), (F32, None)],
            out,
        ),
    ]
}

/// At V4's four copies and at other numbers of them, stored in 16 bits and in 32: every row shows
/// what it says, and names no mistake that its operator does not have. The rows that were written
/// by hand stand behind the found ones, six and seven of them.
#[test]
fn each_mistake_of_the_two_mixings_is_refused() {
    for (copies, width) in [(K, 64), (K, 4096), (K, 16), (2, 64), (8, 64), (K, 2)] {
        for unit in [BF16, F32]
            .iter()
            .flat_map(|out| mixings(copies, width, *out))
        {
            let has = all_shown(&unit, &[]).mistakes;
            let sets = crate::inputs::of(unit.id, &unit.words, &unit).expect("rows");
            let named = sets.iter().flat_map(|s| &s.cases).flat_map(|r| r.shows);
            assert_eq!(
                named.filter(|name| !has.contains(name)).count(),
                0,
                "{}",
                unit.id
            );
            let by_hand = |s: &crate::inputs::Set| {
                s.cases
                    .iter()
                    .filter(|r| r.name.starts_with("by-hand-"))
                    .count()
            };
            let there: Vec<usize> = sets.iter().map(by_hand).collect();
            assert_eq!(
                there,
                [0, if unit.id == "coral/hyper-in" { 6 } else { 7 }],
                "{}",
                unit.id
            );
        }
    }
    // A size of 0, copies that nobody wrote rows for, more products than the operators' line is
    // for, and a row of one number, which has no small one beside a large one.
    let written = "the rows are for 2 to 8 copies of two numbers or more";
    for ((copies, width), says) in [
        ((0, 64), "size word 0 is 0"),
        ((1, 64), written),
        ((9, 64), written),
        ((15, 64), "14 copies at most"),
        ((K, 1), "no row was found for"),
    ] {
        for unit in mixings(copies, width, BF16) {
            let why = crate::inputs::of(unit.id, &unit.words, &unit)
                .expect_err("sizes that no row serves");
            assert!(why.contains(says), "{}: {why}", unit.id);
        }
    }
}

/// What a card's mixing gives from `ports`, as vLLM's kernels add it up in 32 bits, the product and
/// the sum rounded each, or both at once.
fn by_a_card(id: &str, ports: &[Vec<f64>], width: usize, at_once: bool) -> Vec<f64> {
    let of = |port: usize, i: usize| ports[port][i] as f32;
    let plus = |sum: f32, x: f32, y: f32| {
        if at_once {
            x.mul_add(y, sum)
        } else {
            sum + x * y
        }
    };
    let copies = ports[usize::from(id == "coral/hyper-out")].len() / width;
    let one = |at: usize| -> f32 {
        let (c, e) = (at / width, at % width);
        if id == "coral/hyper-in" {
            (0..copies).fold(0.0, |sum, i| plus(sum, of(1, i), of(0, i * width + e)))
        } else {
            (0..copies).fold(of(2, c) * of(0, e), |sum, i| {
                plus(sum, of(3, i * copies + c), of(1, i * width + e))
            })
        }
    };
    let n = if id == "coral/hyper-in" {
        width
    } else {
        copies * width
    };
    (0..n).map(|at| f64::from(one(at))).collect()
}

/// **How near a right kernel comes to the limit**, over every row that a kernel is asked with,
/// whose weights use all digits of 32 bits: at most half of it, the one rounding to what is stored,
/// and in 32 bits less.
#[test]
fn a_right_kernel_in_32_bits_takes_at_most_half_of_what_is_allowed() {
    use crate::judge::ops::relation;
    use crate::oracle::{judge_node_by, node, one_tensor, Op};
    for out in [BF16, F32] {
        let mut worst = 0.0f64;
        for unit in [64, 4096].iter().flat_map(|width| mixings(K, *width, out)) {
            let sets = crate::inputs::of(unit.id, &unit.words, &unit).expect("rows");
            let (names, own) = laid(&sets, &vec![None; unit.ports.len()]);
            let (op, _) = Op::from_attributes(unit.id, &unit.words).expect("words");
            for (name, row) in names.iter().zip(&own) {
                let stored = |(x, port): (&Option<Vec<f64>>, &(Elem, _))| -> Vec<f64> {
                    x.iter().flatten().map(|x| port.0.round(*x)).collect()
                };
                let ports: Vec<Vec<f64>> = row.iter().zip(&unit.ports).map(stored).collect();
                let args: Vec<_> = ports.iter().map(|x| one_tensor(x)).collect();
                let value = node(&op, &args).expect("a value");
                for at_once in [false, true] {
                    let got = by_a_card(unit.id, &ports, unit.words[1] as usize, at_once);
                    let bytes: Vec<u8> = got.iter().flat_map(|x| out.encode(*x)).collect();
                    let said = judge_node_by(
                        relation(&op, out).expect("a line"),
                        &op,
                        out,
                        &bytes,
                        &value,
                        &[],
                        None,
                    );
                    assert!(said.admissible, "{} {name}: {:?}", unit.id, said.refusal);
                    worst = worst.max(said.worst_share);
                }
            }
        }
        println!(
            "SHARE of the allowance, stored as {}: {worst:.4}",
            out.name()
        );
        assert!(worst > 0.1 && worst < 0.55, "{worst}");
    }
}

/// A unit of several operators: its steps, its ports with the numbers of each and the weight that
/// it holds, and what its outputs hold.
struct Fused {
    steps: Vec<UnitStep>,
    ports: Vec<(usize, Elem, Option<Vec<f64>>)>,
    outputs: Vec<UnitOutput>,
}

impl Unit for Fused {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        self.ports[port]
            .2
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

fn step(id: &str, words: &[u64], args: &[OpArg]) -> UnitStep {
    UnitStep {
        id: id.to_string(),
        words: words.to_vec(),
        args: args.to_vec(),
    }
}

impl Fused {
    /// What the unit's own rows hold at each port, and its weights.
    fn made_rows(&self) -> (Vec<ItemPorts>, Vec<Option<Vec<f64>>>) {
        let sizes: Vec<usize> = self.ports.iter().map(|p| p.0).collect();
        let joined = cases(&self.steps, &sizes, self).expect("rows");
        let held: Vec<Option<Vec<f64>>> = self.ports.iter().map(|p| p.2.clone()).collect();
        let (_, mut own) = laid(&joined.sets, &held);
        for row in &mut own {
            for ((x, (n, elem, held)), p) in row.iter_mut().zip(&self.ports).zip(0..) {
                // What no row says is what a step may have left there.
                if x.is_none() && held.is_none() {
                    *x = Some(crate::inputs::plain(77, p, *n));
                }
                x.iter_mut().flatten().for_each(|x| *x = elem.round(*x));
            }
        }
        (own, held)
    }

    /// **A right kernel passes, whether it keeps the hidden steps or rounds each to its own format,
    /// and each mistake of each step is refused by what the unit stores**, but those of `not`, by
    /// step and name. How many mistakes were asked.
    fn all_refused(&self, not: &[(usize, &str)]) -> usize {
        let (own, held) = self.made_rows();
        let inputs = read_from(&own, &held);
        let of = shown(&self.steps, &self.outputs, &inputs, inputs.len() as u64)
            .expect("a right kernel passes both ways");
        let open: Vec<_> = of
            .iter()
            .filter(|m| m.refused.is_none())
            .map(|m| (m.step, m.name))
            .collect();
        assert_eq!(open, not, "over {} rows", inputs.len());
        of.len()
    }
}

/// **A half's result into the copies, and those into the next half's normed row**: the new copies
/// and the norm are stored, the mixed row nowhere, as in vLLM's `mhc_pre_norm`. Each mistake of
/// either mixing is refused by what the unit stores, whether a kernel keeps the mixed row or rounds
/// it.
#[test]
fn a_mixed_case_that_no_output_holds_shows_its_mistakes_in_its_norm() {
    let (k, width) = (K as usize, WIDTH as usize);
    let steps = vec![
        step(
            "coral/hyper-out",
            &[K, WIDTH, 0],
            &[Input(0), Input(1), Input(2), Input(3)],
        ),
        step("coral/hyper-in", &[K, WIDTH, 0], &[Body(0), Input(4)]),
        step(
            "coral/rms-norm",
            &[1, WIDTH, 1, 1_000_000, 0],
            &[Body(1), Input(5)],
        ),
    ];
    let ports = vec![
        (width, BF16, None),
        (k * width, BF16, None),
        (k, F32, None),
        (k * k, F32, None),
        (k, F32, None),
        (width, BF16, Some(weights(width))),
    ];
    let outputs = [0, 2]
        .map(|j| UnitOutput {
            of: Body(j),
            elem: BF16,
        })
        .to_vec();
    let asked = Fused {
        steps,
        ports,
        outputs,
    }
    .all_refused(&[]);
    assert_eq!(asked, 43 + 21 + 5);
}

/// **The road by which `qualify` asks a kernel reaches an operator of a family**: its rows, the
/// mistakes of its step, what a kernel stores, and the judge of the unit. A right result passes,
/// and each mistake is refused by an answer that names the operator.
#[test]
fn a_family_operator_is_asked_as_a_whole_unit() {
    let steps = vec![step(
        "coral/hyper-in",
        &[K, WIDTH, 0],
        &[Input(0), Input(1)],
    )];
    let ports = vec![((K * WIDTH) as usize, BF16, None), (K as usize, F32, None)];
    let unit = Fused {
        steps,
        ports,
        outputs: vec![UnitOutput {
            of: Body(0),
            elem: BF16,
        }],
    };
    let (own, held) = unit.made_rows();
    let inputs = read_from(&own, &held);
    let nodes: Vec<_> = unit
        .steps
        .iter()
        .map(|s| s.node().expect("words"))
        .collect();
    let answer = |wrong| {
        let hidden = crate::fused::Hidden::Rounded;
        let bytes = crate::fused::kernel(&unit.steps, &unit.outputs, &inputs, hidden, wrong)
            .expect("a kernel");
        judge(
            &nodes,
            &unit.outputs,
            &crate::fused::items_of(&inputs, &bytes),
        )
        .expect("judged")
        .remove(0)
    };
    assert!(answer(None).right());
    let asked = crate::fused::mistakes(&unit.steps, inputs.len() as u64).expect("its mistakes");
    let names: Vec<&str> = asked.iter().map(|(_, m)| m.name).collect();
    assert_eq!(
        names,
        super::of("coral/hyper-in")
            .expect("a formula")
            .required(&[K, WIDTH, 0], 2)
    );
    for (at, mistake) in asked {
        let said = answer(Some((at, mistake)));
        assert!(
            !said.right() && said.op == "coral/hyper-in",
            "{}: {said:?}",
            mistake.name
        );
    }
}

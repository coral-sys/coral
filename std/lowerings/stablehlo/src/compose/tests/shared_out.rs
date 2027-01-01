//! Operators by rows that the chips share out: a look-up, a norm behind it, the choice of experts
//! by score and its weights, each of what every chip has.
use super::super::view::{sum, word};
use super::by_hand::{dim, Hand};
use super::ranks::case;
use super::rows::each_row;
use super::{bf16_bits, numbers, row};
use crate::cases::shown;
use crate::checked::unit::{Unchecked, WhoHasWhat};
use crate::calls::{plain_on, Generation, PinnedCalls};
use crate::ir::Element::{self, Bf16, F32, I32, U16};
use crate::ir::Module;
use crate::layout::MeshShape;
use coral_plan_schema::data::{AssertWire, OpKindWire, OperandWire, WordKindWire};

const CHIPS: usize = 4;
const ROWS: usize = 8;
/// The numbers of a row, which are the logits of as many experts.
const ROW: usize = 4;
const TAKEN: usize = 2;
const TABLE: usize = 6;
const TOKENS: [usize; ROWS] = [5, 0, 2, 3, 3, 1, 4, 0];

/// Each chip looks a row up and has its norm, each by its own copy of a weight; one choice among
/// the norm's numbers by their scores and a bias is every chip's, and each weighs it. Each adds its
/// own rows to the norm, which no other chip has.
/// `one_bias`: whether the contract says that the chips' biases are copies of one.
fn unit(one_bias: bool) -> Hand {
    let (r, n, taken) = (ROWS as u64, ROW as u64, TAKEN as u64);
    let mut h = Hand::new(ROWS as i64, 0);
    let tokens = h.array(I32, &[r]);
    let token = h.row(tokens, I32, 1);
    let own = word(tokens, WordKindWire::I32, 0, &[(1, dim(0))]);
    for (constant, factor) in [(0, 1), (TABLE as i64 - 1, -1)] {
        let fact = AssertWire::AllHold {
            rank: 1,
            bounds: vec![h.contract.items.linear.clone()],
            guards: vec![],
            conclusion: sum(constant, &[], &[(factor, own.clone())]),
        };
        h.event().int_pre.push(fact);
    }
    let mut first: Option<[u64; 3]> = None;
    let mut chosen: Option<OperandWire> = None;
    for chip in 0..CHIPS {
        let own = |h: &mut Hand, element: Element, shape: &[u64]| {
            let b = h.array(element, shape);
            h.on_chip(b.0 as usize, chip);
            b
        };
        let given = own(&mut h, Bf16, &[r, n]);
        let table = own(&mut h, U16, &[TABLE as u64, n]);
        let weight = own(&mut h, Bf16, &[n]);
        let bias = own(&mut h, F32, &[n]);
        let kept = own(&mut h, Bf16, &[r, n]);
        let ids = own(&mut h, I32, &[r, taken]);
        let shares = own(&mut h, F32, &[r, taken]);
        let x = h.row(given, Bf16, ROW as i64);
        let copies = [
            h.shared(table, Bf16, 0, (TABLE * ROW) as i64),
            h.shared(weight, Bf16, 0, ROW as i64),
            h.shared(bias, F32, 0, ROW as i64),
        ];
        let ports = copies.each_ref().map(|p| match p {
            OperandWire::Input(at) => *at,
            _ => panic!("a port"),
        });
        if let Some(first) = first {
            let said = if one_bias { 3 } else { 2 };
            for (port, of) in ports.into_iter().zip(first).take(said) {
                h.contract.inputs[port as usize].mirror = Some(of);
            }
        }
        first.get_or_insert(ports);
        let [table, weight, bias] = copies;
        let words = [1, TABLE as u64, n];
        let found = h.node("coral/lookup", &words, &[token.clone(), table], ROW as i64);
        let words = [1, n, 1, 1_000_000, 0];
        let norm = h.node("coral/rms-norm", &words, &[found, weight], ROW as i64);
        let choice = chosen.get_or_insert_with(|| {
            let args = [norm.clone(), bias];
            let made = h.node("coral/routed-choice", &[n, taken], &args, TAKEN as i64);
            *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
            made
        });
        let choice = choice.clone();
        let args = [norm.clone(), choice.clone()];
        let weighed = h.node(
            "coral/routed-weights",
            &[n, taken, 15, 10, 1],
            &args,
            TAKEN as i64,
        );
        let sum = h.node("coral/add", &[n, 2, 0], &[norm, x], ROW as i64);
        h.store(kept, Bf16, ROW as i64, sum);
        h.store(ids, I32, TAKEN as i64, choice);
        h.store(shares, F32, TAKEN as i64, weighed);
    }
    h
}

fn made(h: &Hand, calls: &PinnedCalls) -> Module {
    let mesh = MeshShape {
        chips: CHIPS as u64,
    };
    crate::emit(&h.deployment(), 0, 0, &h.arrays, mesh, calls).expect("one text")
}

/// How many gathers the text has.
fn gathers(module: &Module) -> usize {
    shown(module).matches("\"stablehlo.all_gather\"").count()
}

/// The numbers are the same as where each chip makes every row, each operator that computes
/// on what all chips have is gathered once, and none that one chip alone has.
#[test]
fn the_chips_share_the_rows_of_what_all_of_them_have() {
    let h = unit(true);
    let sharing = |from: u64| made(&h, &plain_on(Generation::V6e).sharing_rows_from(from));
    let (whole, shared) = (made(&h, &plain_on(Generation::V6e)), sharing(ROWS as u64));
    // Fewer rows than the option names: the text without it.
    assert_eq!(shown(&sharing(ROWS as u64 + 1)), shown(&whole));
    assert_eq!(gathers(&whole), 0);
    // The norm, the choice and its weights. The look-up moves bits, and each chip has all of it.
    assert_eq!(gathers(&shared), 3);

    let (table, weight) = (numbers(TABLE * ROW, 3), [1.0, 2.0, 0.5, 1.5]);
    let bias = [0.0, 0.25, 0.5, -0.25];
    let norms = each_row(ROWS, |t| {
        let x = row(&table, ROW, TOKENS[t]);
        let mean = x.iter().map(|x| x * x).sum::<f64>() / ROW as f64;
        let by = |(x, w): (&f64, &f64)| x * w / (mean + 1e-6).sqrt();
        x.iter().zip(&weight).map(by).collect()
    });
    let score = |l: f64| (l.max(0.0) + (-l.abs()).exp().ln_1p()).sqrt();
    let best = |t: usize| {
        let rank = |e: usize| score(row(&norms, ROW, t)[e]) + bias[e];
        let mut all: Vec<usize> = (0..ROW).collect();
        all.sort_by(|a, b| rank(*b).total_cmp(&rank(*a)));
        // No roundings decide a choice here.
        assert!(
            all.windows(2).all(|e| rank(e[0]) - rank(e[1]) > 0.02),
            "row {t}"
        );
        all[..TAKEN].to_vec()
    };
    let ids = each_row(ROWS, |t| best(t).iter().map(|e| *e as f64).collect());
    let shares = each_row(ROWS, |t| {
        let of: Vec<f64> = best(t)
            .iter()
            .map(|e| score(row(&norms, ROW, t)[*e]))
            .collect();
        let whole: f64 = of.iter().sum();
        of.iter().map(|s| 1.5 * s / whole).collect()
    });
    let mut all = vec![TOKENS.map(|t| t as f64).to_vec()];
    for chip in 0..CHIPS {
        let given = numbers(ROWS * ROW, 5 + chip);
        let kept = norms.iter().zip(&given).map(|(x, y)| x + y).collect();
        let bias = bias.to_vec();
        let weight = weight.to_vec();
        all.extend([
            given,
            bf16_bits(&table),
            weight,
            bias,
            kept,
            ids.clone(),
            shares.clone(),
        ]);
    }
    case("ranks-rows-by-all", &whole, &all, 4e-2);
    case("ranks-rows-shared-out", &shared, &all, 4e-2);

    // A bias that chip 0 alone has: it chooses for all, and the rest is shared as before.
    let h = unit(false);
    let sent = made(&h, &plain_on(Generation::V6e).sharing_rows_from(1));
    assert_eq!(gathers(&sent), 2);
    assert_eq!(shown(&sent).matches("\"stablehlo.all_reduce\"").count(), 1);
    case("ranks-rows-shared-but-the-choice", &sent, &all, 4e-2);
}

/// **The check takes each node**, those behind the look-up too, which every chip makes for itself:
/// a note has the wish that it be shown alike on all. By the note before it, which says the same
/// without the wish, nothing that the chips share out may go on from there.
#[test]
fn what_each_chip_makes_alike_is_shown_to_be() {
    let h = unit(true);
    let calls = plain_on(Generation::V6e).sharing_rows_from(1);
    let nodes = |lie: fn(&mut WhoHasWhat)| {
        let all = h.checked_with(&h, CHIPS as u64, &calls, lie);
        let of_a_node = |x: &Unchecked| matches!(x, Unchecked::Node(..));
        all.into_iter().filter(of_a_node).collect::<Vec<_>>()
    };
    assert_eq!(nodes(|_| {}), vec![]);
    // The look-ups are the first node of the first chip, which has the choice, and of each other.
    let all = nodes(|who| {
        for found in [0, 5, 9, 13] {
            who.nodes[found].note -= 1;
        }
    });
    let why = "rows that the chips share out, of a value that not every chip has";
    let norms: Vec<Unchecked> = [1, 6, 10, 14].map(|n| Unchecked::Node(n, why)).into();
    assert_eq!(all, norms);
}

/// **No program asks for it: the unit says it.** Many rows of a model that mixes the copies of a
/// row are shared out; few of them are not, nor are as many rows of a model that mixes nothing.
#[test]
fn the_unit_says_whether_its_rows_are_shared_out() {
    let (copies, wide) = (4, 8);
    let gathers_of = |rows: u64, mixes: bool| {
        let mut h = Hand::new(rows as i64, 0);
        let given = h.array(Bf16, &[rows, copies * wide]);
        let by = h.array(F32, &[rows, copies]);
        let many = if mixes { wide } else { copies * wide };
        let out = h.array(Bf16, &[rows, many]);
        let x = h.row(given, Bf16, (copies * wide) as i64);
        let made_of = if mixes {
            let by = h.row(by, F32, copies as i64);
            h.node("coral/hyper-in", &[copies, wide, 0], &[x, by], many as i64)
        } else {
            h.node("coral/add", &[many, 2, 0], &[x.clone(), x], many as i64)
        };
        h.store(out, Bf16, many as i64, made_of);
        gathers(&made(&h, &plain_on(Generation::V6e)))
    };
    assert_eq!(gathers_of(1024, true), 1);
    assert_eq!((gathers_of(32, true), gathers_of(1024, false)), (0, 0));
}

/// Rows that the chips do not divide are made by all, and so is a unit on one chip.
#[test]
fn rows_that_the_chips_do_not_divide_are_not_shared() {
    let mut h = Hand::new(6, 0);
    let (x, y) = (h.array(Bf16, &[6, 4]), h.array(Bf16, &[6, 4]));
    let given = h.row(x, Bf16, 4);
    let made_of = h.node("coral/add", &[4, 2, 0], &[given.clone(), given], 4);
    h.store(y, Bf16, 4, made_of);
    let calls = plain_on(Generation::V6e).sharing_rows_from(1);
    assert_eq!(gathers(&made(&h, &calls)), 0);
}

/// A router's product is shared out, since only the choice and its weights read it. One whose rows
/// each chip keeps is made by all of them: to send all rows of it takes longer than to make them.
#[test]
fn a_product_is_shared_only_where_no_chip_keeps_its_rows() {
    let (r, n, taken) = (ROWS as u64, ROW as u64, TAKEN as u64);
    let unit = |keeps: bool| {
        let mut h = Hand::new(ROWS as i64, 0);
        let given = h.array(Bf16, &[r, n]);
        let x = h.row(given, Bf16, ROW as i64);
        let mut first: Option<[u64; 2]> = None;
        let mut chosen: Option<OperandWire> = None;
        for chip in 0..CHIPS {
            let mut own = |element, shape: &[u64]| {
                let b = h.array(element, shape);
                h.on_chip(b.0 as usize, chip);
                b
            };
            let (matrix, bias) = (own(Bf16, &[n, n]), own(F32, &[n]));
            let shares = own(F32, &[r, taken]);
            let kept = keeps.then(|| own(Bf16, &[r, n]));
            let copies = [
                h.shared(matrix, Bf16, 0, (ROW * ROW) as i64),
                h.shared(bias, F32, 0, ROW as i64),
            ];
            let ports = copies.each_ref().map(|p| match p {
                OperandWire::Input(at) => *at,
                _ => panic!("a port"),
            });
            if let Some(first) = first {
                for (port, of) in ports.into_iter().zip(first) {
                    h.contract.inputs[port as usize].mirror = Some(of);
                }
            }
            first.get_or_insert(ports);
            let [matrix, bias] = copies;
            let args = [x.clone(), matrix];
            let logits = h.node("coral/matmul", &[1, n, n, 0], &args, ROW as i64);
            let choice = chosen.get_or_insert_with(|| {
                let args = [logits.clone(), bias];
                let made = h.node("coral/routed-choice", &[n, taken], &args, TAKEN as i64);
                *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
                made
            });
            let args = [logits.clone(), choice.clone()];
            let words = [n, taken, 15, 10, 1];
            let weighed = h.node("coral/routed-weights", &words, &args, TAKEN as i64);
            h.store(shares, F32, TAKEN as i64, weighed);
            if let Some(kept) = kept {
                h.store(kept, Bf16, ROW as i64, logits);
            }
        }
        let calls = plain_on(Generation::V6e).sharing_rows_from(1);
        gathers(&made(&h, &calls))
    };
    // The product, the choice and its weights; then the last two alone.
    assert_eq!((unit(false), unit(true)), (3, 2));
}

/// **A sum over the chips is cut open**: each chip gets the parts of its own rows and adds them,
/// the norm behind it is of these rows alone, and all rows of the norm go out once, for a product
/// that each chip has of its own. Nothing of the sum does.
#[test]
fn a_sum_over_the_chips_is_cut_open() {
    let (r, n) = (ROWS as u64, ROW as u64);
    let mut h = Hand::new(ROWS as i64, 0);
    let each = |h: &mut Hand, shape: &[u64]| {
        let mut one = |chip| {
            let b = h.array(Bf16, shape);
            h.on_chip(b.0 as usize, chip);
            b
        };
        (0..CHIPS).map(&mut one).collect::<Vec<_>>()
    };
    let given = each(&mut h, &[r, n]);
    let weights = each(&mut h, &[n]);
    let kept = each(&mut h, &[r, n]);
    let parts: Vec<OperandWire> = (given.iter().map(|b| h.row(*b, Bf16, ROW as i64))).collect();
    let sum = h.node("coral/add", &[n, CHIPS as u64, 0], &parts, ROW as i64);
    let mut first = None;
    for chip in 0..CHIPS {
        let weight = h.shared(weights[chip], Bf16, 0, ROW as i64);
        let OperandWire::Input(port) = weight else {
            panic!("a port");
        };
        if let Some(first) = first {
            h.contract.inputs[port as usize].mirror = Some(first);
        }
        first.get_or_insert(port);
        let words = [1, n, 1, 1_000_000, 0];
        let norm = h.node("coral/rms-norm", &words, &[sum.clone(), weight], ROW as i64);
        let own = [norm, parts[chip].clone()];
        let made_of = h.node("coral/add", &[n, 2, 0], &own, ROW as i64);
        h.store(kept[chip], Bf16, ROW as i64, made_of);
    }
    let whole = made(&h, &plain_on(Generation::V6e));
    let shared = made(&h, &plain_on(Generation::V6e).sharing_rows_from(1));
    let count = |m: &Module, op: &str| {
        let text = shown(m);
        text.matches(&format!("\"stablehlo.{op}\"")).count()
    };
    let of = |m: &Module| ["all_reduce", "all_to_all", "all_gather"].map(|op| count(m, op));
    assert_eq!(of(&whole), [1, 0, 0]);
    // The gather of the sum itself, which nobody reads, and the norm's.
    assert_eq!(of(&shared), [0, 1, 2]);

    let weight = [1.0, 2.0, 0.5, 1.5];
    let given: Vec<Vec<f64>> = (0..CHIPS).map(|c| numbers(ROWS * ROW, 5 + c)).collect();
    let norms = each_row(ROWS, |t| {
        let x: Vec<f64> = (0..ROW)
            .map(|i| given.iter().map(|g| g[t * ROW + i]).sum())
            .collect();
        let mean = x.iter().map(|x| x * x).sum::<f64>() / ROW as f64;
        let by = |(x, w): (&f64, &f64)| x * w / (mean + 1e-6).sqrt();
        x.iter().zip(&weight).map(by).collect()
    });
    let left = given
        .iter()
        .map(|g| norms.iter().zip(g).map(|(x, y)| x + y).collect());
    let left: Vec<Vec<f64>> = left.collect();
    let weights = vec![weight.to_vec(); CHIPS];
    let all = [given, weights, left].concat();
    case("ranks-sum-whole", &whole, &all, 4e-2);
    case("ranks-sum-cut-open", &shared, &all, 4e-2);
}

/// Every chip rounds all rows for itself, of rows that the chips share out: what goes out is the
/// row as it is.
#[test]
fn rounded_rows_are_made_by_all() {
    let (r, n) = (ROWS as u64, ROW as u64);
    let mut h = Hand::new(ROWS as i64, 0);
    let (given, zeros) = (h.array(Bf16, &[r, n]), h.array(Bf16, &[r, n]));
    // A row that is made: one that every chip is given is there whole, and each rounds it at home.
    let args = [given, zeros].map(|b| h.row(b, Bf16, ROW as i64));
    let x = h.node("coral/add", &[n, 2, 0], &args, ROW as i64);
    // Two numbers a group, and no power below 2^-22.
    let rounded = h.node("coral/quant-mx", &[n, 2, 8, 22], &[x], ROW as i64);
    for chip in 0..CHIPS {
        let (own, kept) = (h.array(Bf16, &[r, n]), h.array(Bf16, &[r, n]));
        h.on_chip(own.0 as usize, chip);
        h.on_chip(kept.0 as usize, chip);
        let args = [rounded.clone(), h.row(own, Bf16, ROW as i64)];
        let sum = h.node("coral/add", &[n, 2, 0], &args, ROW as i64);
        h.store(kept, Bf16, ROW as i64, sum);
    }
    let whole = made(&h, &plain_on(Generation::V6e));
    let shared = made(&h, &plain_on(Generation::V6e).sharing_rows_from(1));
    assert_eq!((gathers(&whole), gathers(&shared)), (0, 1));

    // Each is a number of 4 binary digits beside 448 times its group's power, so none is rounded.
    let pair = |t: usize, k: usize| {
        let power = 2f64.powi(t as i32 + 3 * k as i32 - 12);
        [448.0 * power, [-3.5, 0.0, 15.0, -0.25][(t + k) % 4] * power]
    };
    let given = each_row(ROWS, |t| [pair(t, 0), pair(t, 1)].concat());
    let zeros = vec![0.0; ROWS * ROW];
    let mut all = vec![given.clone(), zeros.clone()];
    for _ in 0..CHIPS {
        all.extend([zeros.clone(), given.clone()]);
    }
    case("ranks-rounded-by-all", &whole, &all, 0.0);
    case("ranks-rounded-of-shared-rows", &shared, &all, 0.0);
}

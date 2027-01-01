//! Units that have the nodes of all chips, each buffer on one chip: what the text computes, and
//! what it asks of the chips.
use super::attention::{attended_step, port, C, D, G, H, M, P};
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand, LIVE};
use super::rows::{each_row, product, ONCE};
use super::{bf16_bits, row};
use crate::cases::{shown, write_case, OnChips};
use crate::emit::dense::tests::sample::{token, Asked, PLAIN};
use crate::ir::Element::{Bf16, F32, I32, I64, U16, U32};
use crate::ir::{Module, Operation, Val};
use coral_plan_schema::data::{
    AffineWire, AssertWire, LinearWire, OpKindWire, OperandWire, WordKindWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramResultWire};

const CHIPS: usize = 4;
/// Rows of a step, rows of the table, numbers of a row, outputs of the first product.
const ROWS: usize = 3;
const VOCAB: usize = 8;
const WIDTH: usize = 4;
const OUT: usize = 8;

/// Whole numbers from `-most` to `most`, so small that every sum here is a number that bf16 has.
pub(super) fn small(n: usize, most: usize, seed: usize) -> Vec<f64> {
    let one = |i: usize| (i * 5 + i / 3 + seed) % (2 * most + 1);
    (0..n).map(|i| one(i) as f64 - most as f64).collect()
}

/// `module` on its chips: `numbers[b]` are those of buffer `b`, given or left. A buffer's number is
/// its pointer's.
pub(super) fn case(name: &str, module: &Module, numbers: &[Vec<f64>], tolerance: f64) {
    case_left(name, module, numbers, numbers, tolerance);
}

/// [`case`], where buffer `b` is left with `left[b]`: so of one that a program stores a part of.
pub(super) fn case_left(
    name: &str,
    module: &Module,
    numbers: &[Vec<f64>],
    left: &[Vec<f64>],
    tolerance: f64,
) {
    let given = |_: u64, buffer: usize| numbers[buffer].clone();
    case_given(name, module, &given, left, tolerance);
}

/// [`case_left`], where chip `c` is given `given(c, b)` in buffer `b`: what all chips should have
/// alike may differ.
pub(super) fn case_given(
    name: &str,
    module: &Module,
    given: &dyn Fn(u64, usize) -> Vec<f64>,
    left: &[Vec<f64>],
    tolerance: f64,
) {
    let has = |a: &ProgramArrayWire, chip: u64| match a.place {
        ProgramPlaceWire::OnChip(c) => u64::from(c) == chip,
        _ => true,
    };
    // The so-and-so-manieth array of each chip.
    let by_chip = |of: Vec<(&ProgramArrayWire, u32)>,
                   count: usize,
                   numbers: &dyn Fn(u64, usize) -> Vec<f64>| {
        let own = |chip: u64| of.iter().filter(move |(a, _)| has(a, chip)).map(|x| x.1);
        let one = |at: usize| {
            let slot = |chip| own(chip).nth(at).expect("every chip has as many arrays");
            (0..module.chips)
                .map(|chip| numbers(chip, slot(chip) as usize))
                .collect()
        };
        (0..count).map(one).collect::<Vec<OnChips>>()
    };
    let takes = module.takes.iter().map(|t| (&t.array, t.slot)).collect();
    let slot = |into: ProgramResultWire| match into {
        ProgramResultWire::Fresh(slot) => slot,
        ProgramResultWire::InPlace(i) => module.takes[i as usize].slot,
    };
    let gives = module.gives.iter().map(|g| (&g.array, slot(g.into)));
    write_case(
        name,
        module,
        &by_chip(takes, module.inputs.len(), given),
        &by_chip(gives.collect(), module.outputs.len(), &|_, b| {
            left[b].clone()
        }),
        tolerance,
    );
}

/// A row is looked up in a table of which each chip has some rows, multiplied by a weight of which
/// each has some outputs, and by one of which each has some inputs. The row in the middle and the
/// last one go to a buffer on every chip.
fn step() -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let n = |x: usize| x as u64;
    let (own_rows, own_out) = (VOCAB / CHIPS, OUT / CHIPS);
    let tokens = h.array(I32, &[n(ROWS)]);
    let each = |h: &mut Hand, shape: &[u64]| {
        let one = |chip| {
            let b = h.array(Bf16, shape);
            h.on_chip(b.0 as usize, chip);
            b
        };
        (0..CHIPS).map(one).collect::<Vec<_>>()
    };
    let tables = each(&mut h, &[n(own_rows), n(WIDTH)]);
    let by_outputs = each(&mut h, &[n(own_out), n(WIDTH)]);
    let by_inputs = each(&mut h, &[n(WIDTH), n(own_out)]);
    let middle = each(&mut h, &[n(ROWS), n(OUT)]);
    let last = each(&mut h, &[n(ROWS), n(WIDTH)]);

    let token = h.row(tokens, I32, 1);
    let mut found = vec![];
    for (chip, table) in tables.iter().enumerate() {
        let table = h.shared(*table, Bf16, 0, (own_rows * WIDTH) as i64);
        let words = [1, n(own_rows), n(WIDTH), n(chip * own_rows)];
        let args = [token.clone(), table];
        found.push(h.node("coral/lookup-rows", &words, &args, WIDTH as i64));
    }
    let x = h.node("coral/add", &[n(WIDTH), n(CHIPS), 0], &found, WIDTH as i64);
    let (mut parts, mut sums) = (vec![], vec![]);
    for chip in 0..CHIPS {
        let first = h.shared(by_outputs[chip], Bf16, 0, (own_out * WIDTH) as i64);
        let second = h.shared(by_inputs[chip], Bf16, 0, (own_out * WIDTH) as i64);
        let words = [1, n(own_out), n(WIDTH), 0];
        let part = h.node("coral/matmul", &words, &[x.clone(), first], own_out as i64);
        let words = [1, n(WIDTH), n(own_out), 0];
        sums.push(h.node(
            "coral/matmul",
            &words,
            &[part.clone(), second],
            WIDTH as i64,
        ));
        parts.push(part);
    }
    let widths = [vec![1], vec![n(own_out); CHIPS]].concat();
    let row = h.node("coral/concat", &widths, &parts, OUT as i64);
    let y = h.node("coral/add", &[n(WIDTH), n(CHIPS), 0], &sums, WIDTH as i64);
    for chip in 0..CHIPS {
        h.store(middle[chip], Bf16, OUT as i64, row.clone());
        h.store(last[chip], Bf16, WIDTH as i64, y.clone());
    }
    h
}

/// Every chip runs one text, which has one of each operator and a join where the body has one.
#[test]
fn the_nodes_of_all_chips_are_one_text() {
    let module = step().on(CHIPS as u64).expect("one text");
    let count = |of: fn(&Operation) -> bool| module.steps.iter().filter(|s| of(&s.op)).count();
    assert_eq!(count(|o| matches!(o, Operation::DotGeneral { .. })), 2);
    assert_eq!(count(|o| matches!(o, Operation::AllReduce { .. })), 2);
    assert_eq!(count(|o| matches!(o, Operation::AllGather(_))), 1);
    // The chips' parts are added in the format that they have: bf16 crosses the chips. No number
    // tells here: the simulated chips add up exactly.
    let sums = (module.steps.iter()).filter(|s| matches!(s.op, Operation::AllReduce { .. }));
    assert!(sums.flat_map(|s| &s.results).all(|t| t.element == Bf16));
    // Each stands whole before anything reads it: a barrier alone does.
    let (mut next, mut summed) = (module.inputs.len(), vec![]);
    for step in &module.steps {
        if matches!(step.op, Operation::AllReduce { .. }) {
            summed.push(next);
        }
        next += step.results.len();
    }
    let read = |v: &Val| summed.contains(&(v.0 as usize));
    let readers = (module.steps.iter()).filter(|s| s.operands.iter().any(read));
    let readers: Vec<&Operation> = readers.map(|s| &s.op).collect();
    assert!(
        readers == [&Operation::Barrier, &Operation::Barrier] && !module.outputs.iter().any(read),
        "a sum over the chips that is read without a barrier: {readers:?}"
    );
    assert_eq!((module.inputs.len(), module.outputs.len()), (4, 2));
    assert_eq!(
        (module.takes.len(), module.gives.len()),
        (1 + 3 * CHIPS, 2 * CHIPS)
    );

    let tokens = [6, 1, 3];
    let table = small(VOCAB * WIDTH, 3, 1);
    let (first, second) = (small(OUT * WIDTH, 1, 2), small(WIDTH * OUT, 1, 4));
    let x = each_row(ROWS, |t| row(&table, WIDTH, tokens[t]).to_vec());
    let middle = each_row(ROWS, |t| product(row(&x, WIDTH, t), &first));
    let last = each_row(ROWS, |t| product(row(&middle, OUT, t), &second));
    let mut numbers = vec![tokens.map(|t| t as f64).to_vec()];
    // Runs of the table's rows and of the first weight's outputs.
    for whole in [&table, &first] {
        numbers.extend(whole.chunks(whole.len() / CHIPS).map(<[f64]>::to_vec));
    }
    // Of the second weight each chip has some inputs: a run of columns.
    let own = OUT / CHIPS;
    for chip in 0..CHIPS {
        let columns = |o: usize| second[o * OUT + chip * own..o * OUT + (chip + 1) * own].to_vec();
        numbers.push(each_row(WIDTH, columns));
    }
    numbers.extend(vec![middle; CHIPS]);
    numbers.extend(vec![last; CHIPS]);
    case("ranks-step", &module, &numbers, 0.0);
}

/// Every chip has all that the program takes, and each is left with a result of its own: so of a
/// picture that the host gives to all chips, and of which each keeps the patches.
#[test]
fn what_all_chips_take_is_left_on_each() {
    let mut h = Hand::new(ROWS as i64, 0);
    let n = |x: usize| x as u64;
    let given = [0, 1].map(|_| h.array(Bf16, &[n(ROWS), n(WIDTH)]));
    let left = [0; CHIPS].map(|_| h.array(Bf16, &[n(ROWS), n(WIDTH)]));
    let read = given.map(|b| h.row(b, Bf16, WIDTH as i64));
    let sum = h.node("coral/add", &[n(WIDTH), 2, 0], &read, WIDTH as i64);
    for (chip, b) in left.iter().enumerate() {
        h.on_chip(b.0 as usize, chip);
        h.store(*b, Bf16, WIDTH as i64, sum.clone());
    }
    let module = h.on(CHIPS as u64).expect("one text");
    assert_eq!((module.inputs.len(), module.outputs.len()), (2, 1));
    assert_eq!((module.takes.len(), module.gives.len()), (2, CHIPS));

    let [a, b] = [1, 4].map(|seed| small(ROWS * WIDTH, 3, seed));
    let sum: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    let numbers = [vec![a, b], vec![sum; CHIPS]].concat();
    case("ranks-from-all", &module, &numbers, 0.0);
}

/// One value of which every chip has a copy: the operators name the first port, and each chip reads
/// its own.
fn mirrored() -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let mut buffers = vec![];
    for shape in [[ROWS, WIDTH], [OUT / CHIPS, WIDTH], [ROWS, OUT]] {
        for chip in 0..CHIPS {
            let b = h.array(Bf16, &shape.map(|n| n as u64));
            h.on_chip(b.0 as usize, chip);
            buffers.push(b);
        }
    }
    let x = h.row(buffers[0], Bf16, WIDTH as i64);
    for chip in 1..CHIPS {
        h.row(buffers[chip], Bf16, WIDTH as i64);
        h.contract.inputs[chip].mirror = Some(0);
    }
    let own = (OUT / CHIPS) as u64;
    let mut parts = vec![];
    for chip in 0..CHIPS {
        let w = h.shared(
            buffers[CHIPS + chip],
            Bf16,
            0,
            (own as usize * WIDTH) as i64,
        );
        let words = [1, own, WIDTH as u64, 0];
        parts.push(h.node("coral/matmul", &words, &[x.clone(), w], own as i64));
    }
    let widths = [vec![1], vec![own; CHIPS]].concat();
    let y = h.node("coral/concat", &widths, &parts, OUT as i64);
    for chip in 0..CHIPS {
        h.store(buffers[2 * CHIPS + chip], Bf16, OUT as i64, y.clone());
    }
    h
}

#[test]
fn each_chip_reads_its_own_copy_of_a_value() {
    let module = mirrored().on(CHIPS as u64).expect("one text");
    assert_eq!(module.inputs.len(), 2);
    let (x, w) = (small(ROWS * WIDTH, 3, 5), small(OUT * WIDTH, 1, 6));
    let y = each_row(ROWS, |t| product(row(&x, WIDTH, t), &w));
    let mut numbers = vec![x; CHIPS];
    numbers.extend(w.chunks(w.len() / CHIPS).map(<[f64]>::to_vec));
    numbers.extend(vec![y; CHIPS]);
    case("ranks-mirrored", &module, &numbers, 0.0);
}

/// Each chip attends with its heads over its pool, by tables that all chips have, and all rows are
/// put together.
#[test]
fn each_chip_attends_over_its_own_pool() {
    let chips = G;
    let mut h = Hand::new(4, 0);
    let n = |x: usize| x as u64;
    let tables = [
        h.array(I32, &[3, n(M)]),
        h.array(I32, &[2]),
        h.array(I32, &[3]),
    ];
    let own = H / chips * D;
    let mut parts = vec![];
    for chip in 0..chips {
        let q = h.array(Bf16, &[4, n(own)]);
        let pool = h.array(U16, &[n(P), n(C), 2, 1, n(D)]);
        h.on_chip(q.0 as usize, chip);
        h.on_chip(pool.0 as usize, chip);
        let query = h.row(q, Bf16, own as i64);
        let mut args = vec![query];
        for half in 0..2 {
            args.push(OperandWire::Input(h.contract.inputs.len() as u64));
            (h.contract.inputs).push(port(pool, tables, [1, D], half, false));
        }
        let words = [1, n(H / chips), 1, n(D), 0, 0, 0, 0];
        parts.push(h.node("coral/attention", &words, &args, own as i64));
    }
    let widths = [1, n(own), n(own)];
    let whole = h.node("coral/concat", &widths, &parts, (H * D) as i64);
    for chip in 0..chips {
        let out = h.array(Bf16, &[4, n(H * D)]);
        h.on_chip(out.0 as usize, chip);
        h.store(out, Bf16, (H * D) as i64, whole.clone());
    }
    let module = h.on(n(chips)).expect("one text");
    let (given, out) = attended_step();
    let [q, pool, table, lens, starts] = &given[..] else {
        panic!("five arrays");
    };
    // Of rows of `width` numbers part `chip` of as many as there are chips.
    let share = |x: &[f64], width: usize, chip: usize| {
        let own = width / chips;
        let part = |r: &[f64]| r[chip * own..(chip + 1) * own].to_vec();
        x.chunks(width).flat_map(part).collect::<Vec<f64>>()
    };
    let mut numbers = vec![table.clone(), lens.clone(), starts.clone()];
    for chip in 0..chips {
        numbers.push(share(q, H * D, chip));
        numbers.push(share(pool, G * D, chip));
    }
    numbers.extend(vec![out; chips]);
    case("ranks-attend", &module, &numbers, ONCE);
}

/// Why the chips cannot run `h` as one text.
fn refused(h: &Hand) -> String {
    format!("{:?}", h.on(CHIPS as u64).expect_err("a refusal"))
}

#[test]
fn chips_that_do_not_do_the_same_are_refused() {
    let changed = |change: &dyn Fn(&mut Hand)| {
        let mut h = step();
        change(&mut h);
        refused(&h)
    };
    // The body: a lookup a chip, their sum, two products a chip, the row put together, the last
    // sum.
    let (sum, first_product, row, last) = (CHIPS, CHIPS + 1, 3 * CHIPS + 1, 3 * CHIPS + 2);
    let same = "do not all do the same";
    // Another run of the table than the chip's own: the words of chip 2's lookup name chip 1's.
    let why = changed(&|h| h.ops[2].attributes[3] = (VOCAB / CHIPS) as u64);
    assert!(why.contains(same), "{why}");
    // Another operator on one chip.
    let why = changed(&|h| h.ops[first_product + 2].attributes[3] = 1);
    assert!(why.contains(same), "{why}");
    // The parts of chips 1 and 2 change places: the numbers of a row would.
    let why = changed(&|h| h.contract.body[row].args.swap(1, 2));
    assert!(why.contains("in the chips' order"), "{why}");
    // One part twice, another never.
    let why = changed(&|h| h.contract.body[last].args[3] = h.contract.body[last].args[2].clone());
    assert!(why.contains("in the chips' order"), "{why}");
    // A sum over fewer parts than its words say.
    let why = changed(&|h| h.ops[sum].attributes[1] = 3);
    assert!(why.contains("no sum and no list"), "{why}");
    // One result that all chips are said to have beside those of seven, one on a chip less, and one
    // of another chip's value.
    let results = 1 + 3 * CHIPS;
    let why = changed(&|h| h.arrays.arrays[results].array.place = ProgramPlaceWire::Whole);
    assert!(why.contains(same), "{why}");
    let why = changed(&|h| drop(h.contract.outputs.pop()));
    assert!(why.contains(same), "{why}");
    let why = changed(&|h| {
        let part = h.contract.body[row].args[0].clone();
        let made = h.node("coral/add", &[(OUT / CHIPS) as u64, 1, 0], &[part], 2);
        h.contract.outputs[2].source = made;
    });
    assert!(why.contains("a value of another chip"), "{why}");
    // A weight that is cut where the others lie on one chip each.
    let why = changed(&|h| h.cut(1, 0, 4));
    assert!(why.contains("cut over the chips inside a program"), "{why}");
}

/// Each chip multiplies some numbers of its own array by its own weight, and keeps the product.
/// Chip `c` takes the row's numbers from `first[c]` on.
fn own_pieces(first: [i64; CHIPS]) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let own = (OUT / CHIPS) as u64;
    let shapes = [
        [ROWS, 2 * WIDTH],
        [own as usize, WIDTH],
        [ROWS, own as usize],
    ];
    let buffers = shapes.map(|shape| {
        [0, 1, 2, 3].map(|chip| {
            let b = h.array(Bf16, &shape.map(|n| n as u64));
            h.on_chip(b.0 as usize, chip);
            b
        })
    });
    let [given, weights, kept] = buffers;
    let width = WIDTH as i64;
    for chip in 0..CHIPS {
        let x = h.columns(given[chip], Bf16, (2 * width, first[chip], width));
        let w = h.shared(weights[chip], Bf16, 0, own as i64 * width);
        let made = h.node(
            "coral/matmul",
            &[1, own, WIDTH as u64, 0],
            &[x, w],
            own as i64,
        );
        h.store(kept[chip], Bf16, own as i64, made);
    }
    h
}

/// Chip 0's part is written down for all. So a chip whose operators, operands and results are the
/// same, and which reads other numbers of its array, would get those that chip 0 reads.
#[test]
fn a_chip_that_reads_another_piece_of_its_array_is_refused() {
    let half = WIDTH as i64;
    for all in [0, half] {
        assert!(own_pieces([all; CHIPS]).on(CHIPS as u64).is_ok());
    }
    for (chip, first) in [(1, [0, half, 0, 0]), (3, [half, half, half, 0])] {
        let why = refused(&own_pieces(first));
        assert!(why.contains("do not all do the same"), "chip {chip}: {why}");
    }
}

/// The same of a value of which every chip has a copy: one chip's copy lies at another place of its
/// array.
#[test]
fn a_copy_at_another_place_of_its_array_is_refused() {
    let copies = |first: [i64; CHIPS]| {
        let mut h = mirrored();
        for (chip, first) in first.into_iter().enumerate() {
            h.arrays.arrays[chip].array.shape = vec![ROWS as u64, 2 * WIDTH as u64];
            let (width, items) = (WIDTH as i64, h.contract.inputs[chip].view.bounds[0].clone());
            let b = h.arrays.arrays[chip].buffer;
            let view = Hand::rows_view(b, Bf16, items, (2 * width, first, width));
            h.contract.inputs[chip].view = view;
        }
        h
    };
    let half = WIDTH as i64;
    assert!(copies([half; CHIPS]).on(CHIPS as u64).is_ok());
    let why = refused(&copies([half, half, 0, half]));
    assert!(why.contains("do not all do the same"), "{why}");
}

#[test]
fn a_value_without_a_copy_on_every_chip_is_refused() {
    let mut h = mirrored();
    h.contract.inputs[2].mirror = None;
    assert!(refused(&h).contains("not every chip has one"));
    let mut h = mirrored();
    h.on_chip(2, 1);
    assert!(refused(&h).contains("two copies of one value on one chip"));
    let mut h = mirrored();
    h.contract.inputs[0].mirror = Some(1);
    assert!(refused(&h).contains("comes after it"));
}

/// The head of a step with several rows a request, as the kernels of all ranks have it: by one
/// table, which the host writes and every chip has, each chip picks rows out of its own copy of a
/// value, keeps them, and multiplies them by its part of the weight; the parts side by side go to
/// every chip.
/// With `choice` a token of each row does, drawn by settings and positions that every chip has.
pub(super) fn head(chips: usize, picks: usize, logits: bool, choice: bool) -> Hand {
    let (from, own) = (5, 2);
    let n = |x: usize| x as u64;
    let mut h = Hand::new(picks as i64, 0);
    let table = h.array(I32, &[n(picks)]);
    let asked = choice.then(|| (h.array(U32, &[n(picks), 7]), h.array(I64, &[n(picks)])));
    let mut each = |element, shape: &[u64]| {
        let one = |chip| {
            let b = h.array(element, shape);
            h.on_chip(b.0 as usize, chip);
            b
        };
        (0..chips).map(one).collect::<Vec<_>>()
    };
    let rows = each(U16, &[n(from), n(WIDTH)]);
    let weights = each(Bf16, &[n(own), n(WIDTH)]);
    let kept = each(U16, &[n(picks), n(WIDTH)]);
    let stored = logits.then(|| each(Bf16, &[n(picks), n(chips * own)]));
    let tokens = choice.then(|| each(I64, &[n(picks)]));
    let mut parts = vec![];
    for chip in 0..chips {
        let row = h.picked(rows[chip], Bf16, WIDTH as i64, table, from as i64);
        let w = h.shared(weights[chip], Bf16, 0, (own * WIDTH) as i64);
        let words = [1, n(own), n(WIDTH), 0];
        parts.push(h.node("coral/matmul", &words, &[row.clone(), w], own as i64));
        h.store(kept[chip], Bf16, WIDTH as i64, row);
    }
    let widths = [vec![1], vec![n(own); chips]].concat();
    let all = h.node("coral/concat", &widths, &parts, (chips * own) as i64);
    for y in stored.into_iter().flatten() {
        h.store(y, Bf16, (chips * own) as i64, all.clone());
    }
    if let (Some((settings, position)), Some(tokens)) = (asked, tokens) {
        let args = [all, h.row(settings, U32, 7), h.row(position, I64, 1)];
        let one = h.node("coral/sample", &[n(chips * own)], &args, 1);
        *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
        for y in tokens {
            h.store(y, I64, 1, one.clone());
        }
        h.event().int_pre.extend(settings_bounds());
    }
    h
}

#[test]
fn each_chip_picks_and_keeps_its_own_rows() {
    let chips = 8;
    let h = head(chips, 3, true, false);
    let module = h.on(chips as u64).expect("one text");
    // The table is one argument, which all chips have.
    assert_eq!(
        (module.takes.len(), module.inputs.len()),
        (1 + 2 * chips, 3)
    );
    let (x, w) = (small(5 * WIDTH, 3, 7), small(2 * chips * WIDTH, 1, 8));
    let named = [4, 0, 2];
    let rows = each_row(3, |t| row(&x, WIDTH, named[t]).to_vec());
    let y = each_row(3, |t| product(row(&rows, WIDTH, t), &w));
    let mut numbers = vec![named.map(|t| t as f64).to_vec()];
    numbers.extend(vec![bf16_bits(&x); chips]);
    numbers.extend(w.chunks(2 * WIDTH).map(<[f64]>::to_vec));
    numbers.extend(vec![bf16_bits(&rows); chips]);
    numbers.extend(vec![y; chips]);
    case("ranks-head", &module, &numbers, 0.0);
}

/// The last unit of a step. Where the chips divide the rows no chip gets all logits: each chooses
/// for its own rows, and the tokens go to all. Where they do not, or where the logits are kept too,
/// the logits are gathered and the first chip's tokens count. The tokens are the same ones, those
/// of the sampler written down in `emit/dense/tests/sample.rs`.
#[test]
fn a_token_is_chosen_from_the_parts_of_all_chips() {
    let chips = 8;
    for (name, picks, kept) in [("shared", 16, false), ("odd", 3, false), ("kept", 16, true)] {
        let module = head(chips, picks, kept, true).on(chips as u64);
        let module = module.expect("one text");
        let text = shown(&module);
        let count = |op: &str| text.matches(&format!("\"stablehlo.{op}\"")).count();
        let joins = ["all_gather", "all_reduce", "all_to_all"].map(count);
        let want = if name == "shared" {
            [1, 1, 1]
        } else {
            [1, 1, 0]
        };
        assert_eq!(joins, want, "{name}");

        let (x, w) = (small(5 * WIDTH, 3, 7), small(2 * chips * WIDTH, 1, 8));
        let named: Vec<usize> = (0..picks).map(|t| t * 3 % 5).collect();
        let rows = each_row(picks, |t| row(&x, WIDTH, named[t]).to_vec());
        let y = each_row(picks, |t| product(row(&rows, WIDTH, t), &w));
        let asked = |t: usize| Asked {
            temperature: [0.0, 3.0, 5.0][t % 3],
            top_k: [0, 6][t % 2],
            stream: 50 + t as u64,
            position: 9 * t as i64,
            ..PLAIN
        };
        let tokens: Vec<f64> = (0..picks)
            .map(|t| token(row(&y, 2 * chips, t), &asked(t)))
            .collect();
        assert!(tokens.iter().all(|t| !t.is_nan()), "too close to say");
        let mut numbers = vec![
            named.iter().map(|t| *t as f64).collect(),
            (0..picks).flat_map(|t| asked(t).words()).collect(),
            (0..picks).map(|t| asked(t).position as f64).collect(),
        ];
        numbers.extend(vec![bf16_bits(&x); chips]);
        numbers.extend(w.chunks(2 * WIDTH).map(<[f64]>::to_vec));
        numbers.extend(vec![bf16_bits(&rows); chips]);
        numbers.extend(vec![y; if kept { chips } else { 0 }]);
        numbers.extend(vec![tokens; chips]);
        case(&format!("ranks-token-{name}"), &module, &numbers, 0.0);
    }
}

/// The fact that word `column` of each live row of the settings is at most `most`.
pub(super) fn asked(column: i64, most: i64) -> AssertWire {
    asked_of(BufferIxWire(1), column, most)
}

/// That fact of the settings in `buffer`.
pub(super) fn asked_of(buffer: BufferIxWire, column: i64, most: i64) -> AssertWire {
    bound(buffer, column, most, -1)
}

/// And one that asks that it is `least` or more.
pub(super) fn asked_least(column: i64, least: i64) -> AssertWire {
    bound(BufferIxWire(1), column, -least, 1)
}

/// The bits of the f32 1.0.
pub(super) const ONE: i64 = 0x3F80_0000;

/// What the contract of each sampler asks of its settings: top-p above 0 and at most 1, and min-p
/// at most 1.
pub(super) fn settings_bounds() -> [AssertWire; 3] {
    settings_bounds_of(BufferIxWire(1))
}

/// That of the settings in `buffer`.
pub(super) fn settings_bounds_of(buffer: BufferIxWire) -> [AssertWire; 3] {
    let one = |column, base, times| bound(buffer, column, base, times);
    [one(2, -1, 1), one(2, ONE, -1), one(3, ONE, -1)]
}

/// `base + times * word` is not below 0, of the word in that column of each live row's settings.
fn bound(buffer: BufferIxWire, column: i64, base: i64, times: i64) -> AssertWire {
    let own = word(buffer, WordKindWire::U32, column, &[(7, dim(0))]);
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(0, &[(1, LIVE)])],
        guards: vec![],
        conclusion: sum(base, &[], &[(times, own)]),
    }
}

/// The last unit of a step whose launch asks every live row for temperature 0: no chip gets a row
/// of logits, and the program has nothing of the sampler. The tokens are those of the sampler's
/// meaning. Each row's largest logit stands on two chips.
#[test]
fn a_step_that_asks_for_temperature_0_chooses_the_largest_alone() {
    let (chips, picks) = (8, 16);
    let mut h = head(chips, picks, false, true);
    h.event().int_pre.push(asked(0, 0));
    let module = h.on(chips as u64).expect("one text");
    let text = shown(&module);
    let count = |op: &str| text.matches(&format!("\"stablehlo.{op}\"")).count();
    assert_eq!(
        ["all_gather", "all_reduce", "all_to_all", "exponential"].map(count),
        [3, 1, 0, 0]
    );
    let (x, mut w) = (small(5 * WIDTH, 3, 7), small(2 * chips * WIDTH, 1, 8));
    // Word 13 weighs like word 4, on another chip, and both more than all others.
    let twice: Vec<f64> = w[4 * WIDTH..][..WIDTH].iter().map(|n| 2.0 * n).collect();
    for word in [4, 13] {
        w[word * WIDTH..][..WIDTH].copy_from_slice(&twice);
    }
    let named: Vec<usize> = (0..picks).map(|t| t * 3 % 5).collect();
    let rows = each_row(picks, |t| row(&x, WIDTH, named[t]).to_vec());
    let y = each_row(picks, |t| product(row(&rows, WIDTH, t), &w));
    let settings = |t: usize| Asked {
        temperature: 0.0,
        top_k: [0, 6][t % 2],
        stream: 50 + t as u64,
        position: 9 * t as i64,
        ..PLAIN
    };
    let tokens: Vec<f64> = (0..picks)
        .map(|t| token(row(&y, 2 * chips, t), &settings(t)))
        .collect();
    assert_eq!(tokens, [4.0; 16], "the first of the two");
    let mut numbers = vec![
        named.iter().map(|t| *t as f64).collect(),
        (0..picks).flat_map(|t| settings(t).words()).collect(),
        (0..picks).map(|t| settings(t).position as f64).collect(),
    ];
    numbers.extend(vec![bf16_bits(&x); chips]);
    numbers.extend(w.chunks(2 * WIDTH).map(<[f64]>::to_vec));
    numbers.extend(vec![bf16_bits(&rows); chips]);
    numbers.extend(vec![tokens; chips]);
    case("ranks-token-greedy", &module, &numbers, 0.0);
}

/// Another fact made of one: its bounds, guards and conclusion are given to change.
type Change = dyn Fn(&mut Vec<LinearWire>, &mut Vec<AffineWire>, &mut AffineWire);

/// Every other demand leaves the whole sampler: none, of another setting, of a warm temperature
/// too, of fewer rows, under a condition, or from the other side.
#[test]
fn a_step_that_does_not_ask_it_of_every_live_row_has_the_sampler() {
    let sampler = |facts: Vec<AssertWire>| {
        let mut h = head(8, 16, false, true);
        h.event().int_pre.extend(facts);
        let text = shown(&h.on(8).expect("one text"));
        text.contains("stablehlo.exponential") && text.contains("stablehlo.all_to_all")
    };
    let changed = |change: &Change| {
        let mut f = asked(0, 0);
        if let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = &mut f
        {
            change(bounds, guards, conclusion);
        }
        vec![f]
    };
    assert!(!sampler(vec![asked(1, 0), asked(0, 0)]), "asked for");
    assert!(sampler(vec![]), "nothing");
    assert!(sampler(vec![asked(1, 0)]), "top-k");
    assert!(sampler(vec![asked(0, 1)]), "a denormal");
    let fewer = changed(&|bounds, _, _| bounds[0].constant = -1);
    assert!(sampler(fewer), "all rows but one");
    let some = changed(&|_, guards, _| guards.push(sum(0, &[(1, dim(0))], &[])));
    assert!(sampler(some), "under a condition");
    let above = changed(&|_, _, conclusion| conclusion.words[0].0 = 1);
    assert!(sampler(above), "at least 0");
    let other = changed(&|_, _, conclusion| conclusion.words[0].1.buffer = BufferIxWire(2));
    assert!(sampler(other), "of another table");
}

/// The planted faults of that form: a chip keeps its neighbour's rows, and the table is said to be
/// a part of the chips' or one chip's alone.
#[test]
fn a_neighbours_rows_and_a_table_in_parts_are_refused() {
    let refused = |change: &dyn Fn(&mut Hand)| {
        let mut h = head(8, 3, true, false);
        change(&mut h);
        format!("{:?}", h.on(8).expect_err("a refusal"))
    };
    let why = refused(&|h| {
        let neighbours = h.contract.outputs[3].source.clone();
        h.contract.outputs[2].source = neighbours;
    });
    assert!(why.contains("a value of another chip"), "{why}");
    let why = refused(&|h| h.cut(0, 0, 2));
    assert!(why.contains("cut over the chips inside a program"), "{why}");
    let why = refused(&|h| h.on_chip(0, 0));
    assert!(why.contains("a table on another chip"), "{why}");
}

/// Each chip chooses from the same logits by settings of its own, and keeps its own tokens. The
/// text would give the first chip's to all.
#[test]
fn a_choice_by_settings_of_a_chips_own_is_refused() {
    let (chips, rows) = (8, 16);
    let mut h = head(chips, rows, true, false);
    let logits = h
        .contract
        .outputs
        .last()
        .expect("the logits")
        .source
        .clone();
    let position = h.array(I64, &[rows as u64]);
    let position = h.row(position, I64, 1);
    for chip in 0..chips {
        let settings = h.array(U32, &[rows as u64, 7]);
        let tokens = h.array(I64, &[rows as u64]);
        for b in [settings, tokens] {
            h.on_chip(b.0 as usize, chip);
        }
        let args = [logits.clone(), h.row(settings, U32, 7), position.clone()];
        let own = h.node("coral/sample", &[2 * chips as u64], &args, 1);
        *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
        h.store(tokens, I64, 1, own);
    }
    let why = format!("{:?}", h.on(chips as u64).expect_err("a refusal"));
    assert!(why.contains("from values of its own"), "{why}");
}

/// The rows of [`chosen`], one for each chip, the places of a part, and how many entries a row
/// takes of all.
const ASKING: usize = CHIPS;
const PLACES: usize = 32;
const TAKEN: usize = 5;

/// Each chip has the scores of a part of each row's text, and all choose together: `words` and the
/// parts in the order `order`. The choice goes to a buffer on every chip.
fn chosen(words: [u64; 4], order: [usize; CHIPS]) -> Hand {
    let mut h = Hand::new(ASKING as i64, 0);
    let mut buffers = vec![];
    for (element, width) in [(F32, PLACES + 1), (U32, CHIPS * PLACES / 32)] {
        for chip in 0..CHIPS {
            let b = h.array(element, &[ASKING as u64, width as u64]);
            h.on_chip(b.0 as usize, chip);
            buffers.push(b);
        }
    }
    let lists = buffers[..CHIPS].iter();
    let lists: Vec<_> = lists.map(|b| h.row(*b, F32, PLACES as i64 + 1)).collect();
    let args = order.map(|chip| lists[chip].clone());
    let y = h.node("coral/choice-by-scores", &words, &args, CHIPS as i64);
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    for b in &buffers[CHIPS..] {
        h.store(*b, U32, CHIPS as i64, y.clone());
    }
    h
}

/// **A choice of which each chip has a part of the scores**: one node of all chips, and every chip
/// has its result. In a row with fewer entries than are taken all are.
#[test]
fn all_chips_choose_together() {
    let words = [CHIPS, TAKEN, 32, PLACES].map(|w| w as u64);
    let module = chosen(words, [0, 1, 2, 3]).on(CHIPS as u64);
    // Every part of row 0 has all its places, of row 1 the last part has none, row 2 has 3 entries,
    // and row 3 none.
    let there = [[32, 32, 32, 32], [32, 32, 9, 0], [3, 0, 0, 0], [0; CHIPS]];
    let score = |r: usize, p: usize, j: usize| ((p * 32 + j) * 37 % 101 + r) as f64 / 4.0 - 9.0;
    let list = |p: usize| {
        let row = |r: usize| {
            let one = |j| if j < there[r][p] { score(r, p, j) } else { 0.0 };
            (0..PLACES).map(one).chain([there[r][p] as f64]).collect()
        };
        each_row(ASKING, row)
    };
    let taken = each_row(ASKING, |r| {
        let part = |p| (0..there[r][p]).map(move |j| (p, j));
        let mut all: Vec<(usize, usize)> = (0..CHIPS).flat_map(part).collect();
        let of = |(p, j): &(usize, usize)| score(r, *p, *j);
        all.sort_by(|a, b| of(b).partial_cmp(&of(a)).expect("numbers").then(a.cmp(b)));
        let mut words = vec![0.0; CHIPS];
        for (p, j) in all.iter().take(TAKEN) {
            words[*p] += 2f64.powi(*j as i32);
        }
        words
    });
    let mut numbers: Vec<Vec<f64>> = (0..CHIPS).map(list).collect();
    numbers.extend(vec![taken; CHIPS]);
    case("ranks-chosen", &module.expect("one text"), &numbers, 0.0);
}

#[test]
fn a_choice_that_is_not_of_all_chips_in_their_order_is_refused() {
    let words = [CHIPS, TAKEN, 32, PLACES].map(|w| w as u64);
    let order = "in the chips' order";
    assert!(refused(&chosen(words, [1, 0, 2, 3])).contains(order));
    assert!(refused(&chosen(words, [0, 0, 2, 3])).contains(order));
    // Of fewer parts than there are chips it would be the choice of some of them.
    let mut fewer = words;
    fewer[0] = 2;
    let why = refused(&chosen(fewer, [0, 1, 2, 3]));
    assert!(why.contains("no choice among the parts of all"), "{why}");
    let why = refused(&chosen(words, [0; CHIPS]));
    assert!(why.contains("a choice that a chip makes"), "{why}");
}

/// Operators whose words name the chip's part, with `part` for each chip. They are given one
/// operand and so have no text: a search takes four, and experts take nine. But where the words are
/// right the refusal is of that, and else of the words.
#[test]
fn a_word_names_the_part_of_each_chip() {
    let of = |id: &str, words: &[u64], at: usize, parts: [u64; CHIPS]| {
        let mut h = Hand::new(ROWS as i64, 0);
        for (chip, part) in parts.into_iter().enumerate() {
            let b = h.array(Bf16, &[ROWS as u64, WIDTH as u64]);
            h.on_chip(b.0 as usize, chip);
            let x = h.row(b, Bf16, WIDTH as i64);
            let mut words = words.to_vec();
            words[at] = part;
            h.node(id, &words, &[x], WIDTH as i64);
        }
        refused(&h)
    };
    let scores: &[u64] = &[2, 4, 4, 4, 32, 4, 0, 32];
    let experts: &[u64] = &[8, 2, 4, 8, 10, 1, 4, 33, 4, 0, 2, 0, 0, 117, 8];
    let search = "a search of an index with other words or operands";
    let few = "experts of bytes with other words or operands";
    for (id, words, at, step, then) in [
        ("coral/block-scores", scores, 6, 1, search),
        ("coral/rounded-experts-and-product", experts, 9, 2, few),
    ] {
        let right = [0, 1, 2, 3].map(|chip| chip * step);
        let why = of(id, words, at, right);
        assert!(why.contains(then), "{id}: {why}");
        for wrong in [[0; CHIPS], [0, 2, 1, 3], [1, 2, 3, 4]] {
            let why = of(id, words, at, wrong.map(|chip| chip * step));
            assert!(why.contains("do not all do the same"), "{id}: {why}");
        }
        // Another word than the part's is the same on all chips.
        let why = of(id, words, at - 1, right);
        assert!(why.contains("do not all do the same"), "{id}: {why}");
    }
}

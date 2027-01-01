//! DeepSeek-V4's attention and entries over eight chips: each chip has queries, rows, stores and
//! results of its own, and all have the step's tables, as the TPU's contracts of ranks lay them.
//! One text is every chip's, without a word from chip to chip. The units are those of one chip
//! ([`super::kept_own_rows`], [`super::kept_own_entries`], [`super::block_entries`]), written once
//! for each.
use super::block_entries::{Entry, AT};
use super::by_hand::Hand;
use super::kept_own_rows::{groups, only, OUT, WINDOWS};
use super::kept_read::{CHIPS, LIMIT};
use super::ranks::case_left;
use super::{kept_own_entries, kept_own_rows};
use crate::ir::Module;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

type Each<'a> = &'a dyn Fn(&mut BufferIxWire);

fn of_sum(a: &mut AffineWire, f: Each<'_>) {
    a.words.iter_mut().for_each(|w| f(&mut w.1.buffer));
}

fn of_sums(all: &mut [AffineWire], f: Each<'_>) {
    all.iter_mut().for_each(|a| of_sum(a, f));
}

fn of_view(v: &mut ViewWire, f: Each<'_>) {
    of_sums(&mut v.guards, f);
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        f(&mut c.buffer);
        of_sum(&mut c.offset, f);
    }
}

fn of_pin(pin: &mut Option<PinWire>, f: Each<'_>) {
    pin.iter_mut().for_each(|p| of_sums(&mut p.guards, f));
}

fn of_fact(a: &mut AssertWire, f: Each<'_>) {
    match a {
        AssertWire::Stores { .. } => panic!("a fact that no unit here has"),
        AssertWire::AllHold {
            guards, conclusion, ..
        } => {
            of_sums(guards, f);
            of_sum(conclusion, f);
        }
        AssertWire::Distinct { guards, value, .. } => {
            of_sums(guards, f);
            of_sum(value, f);
        }
        AssertWire::Apart { left, right } => {
            for side in [left, right] {
                of_sums(&mut side.guards, f);
                of_sum(&mut side.value, f);
            }
        }
    }
}

/// `one` written once for each chip: every array that `common` does not name is there once a chip,
/// in the chips' order, and the ports, the nodes and the stores with them. The second is what has
/// come of each buffer.
fn on_each(one: &Hand, common: &[usize]) -> (Hand, Vec<Vec<BufferIxWire>>) {
    let mut h = Hand::new(one.rows, 0);
    h.params.clone_from(&one.params);
    h.ops.clone_from(&one.ops);
    h.kinds.clone_from(&one.kinds);
    let mut lie = vec![];
    for (at, a) in one.arrays.arrays.iter().enumerate() {
        let (array, whole) = (&a.array, common.contains(&at));
        let copy = |chip: usize| {
            let b = h.array(array.element, &array.shape);
            if !whole {
                h.on_chip(b.0 as usize, chip);
            }
            b
        };
        lie.push(
            (0..if whole { 1 } else { CHIPS })
                .map(copy)
                .collect::<Vec<_>>(),
        );
    }
    for chip in 0..CHIPS {
        // A table that no program is given has no array, and keeps its number.
        let own = |b: &mut BufferIxWire| {
            if let Some(all) = lie.get(b.0 as usize) {
                *b = *all.get(chip).unwrap_or(&all[0]);
            }
        };
        let k = one.contract.clone();
        let ports = h.contract.inputs.len() as u64;
        let nodes = h.contract.body.len() as u64;
        let operand = |o: &mut OperandWire| match o {
            OperandWire::Input(p) => *p += ports,
            OperandWire::Body(j) => *j += nodes,
            OperandWire::Carry { .. } => panic!("no unit here has a state"),
            OperandWire::Extended {
                init,
                body,
                count,
                own: rows,
            } => {
                *init += ports;
                *body += nodes;
                of_sum(count, &own);
                of_sum(&mut rows.last, &own);
            }
        };
        for mut p in k.inputs {
            of_view(&mut p.view, &own);
            of_sum(&mut p.members, &own);
            of_pin(&mut p.pin, &own);
            h.contract.inputs.push(p);
        }
        for mut n in k.body {
            n.args.iter_mut().for_each(operand);
            h.contract.body.push(n);
        }
        for mut o in k.outputs {
            of_view(&mut o.view, &own);
            of_sums(&mut o.live, &own);
            of_pin(&mut o.pin, &own);
            operand(&mut o.source);
            h.contract.outputs.push(o);
        }
        let event = k.events.into_iter().next().expect("the launch");
        for mut w in event.writes {
            of_view(&mut w, &own);
            h.event().writes.push(w);
        }
        for mut f in event.int_pre {
            of_fact(&mut f, &own);
            if !h.event().int_pre.contains(&f) {
                h.event().int_pre.push(f);
            }
        }
    }
    (h, lie)
}

/// The one text of all chips.
fn module(name: &str, h: &Hand) -> Module {
    let module = h.on(CHIPS as u64);
    let module = module.unwrap_or_else(|why| panic!("{name}: {why:?}"));
    let text = String::from_utf8(module.text()).expect("a text");
    for join in ["all_gather", "all_reduce", "all_to_all", "collective"] {
        assert!(!text.contains(join), "{name}: {join}");
    }
    module
}

/// What the buffers of all chips hold, `of[chip][b]` that of chip `chip`'s own for buffer `b`.
fn laid(lie: &[Vec<BufferIxWire>], of: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let each = |(b, all): (usize, &Vec<BufferIxWire>)| {
        let copies = 0..all.len();
        copies.map(|chip| of[chip][b].clone()).collect::<Vec<_>>()
    };
    lie.iter().enumerate().flat_map(each).collect()
}

/// `one` over the chips, whose numbers `of` gives by the chip: the results with `limit`, and each
/// other array as it is left, exactly.
fn tried(
    name: &str,
    one: &Hand,
    common: &[usize],
    of: impl Fn(usize) -> [Vec<Vec<f64>>; 2],
    limit: Option<f64>,
) {
    let (h, lie) = on_each(one, common);
    let module = module(name, &h);
    let (mut given, mut rows, mut pools) = (vec![], vec![], vec![]);
    for chip in 0..CHIPS {
        let [before, behind] = of(chip);
        given.push(before);
        rows.push(only(&behind, |b| b == OUT));
        pools.push(only(&behind, |b| limit.is_none() || b != OUT));
    }
    let given = laid(&lie, &given);
    if let Some(limit) = limit {
        case_left(name, &module, &given, &laid(&lie, &rows), limit);
    }
    let name = format!("{name}-pools");
    case_left(&name, &module, &given, &laid(&lie, &pools), 0.0);
}

/// Numbers with the tables of the groups behind them, where the step has such.
fn in_groups(mut all: [Vec<Vec<f64>>; 2], grouped: bool) -> [Vec<Vec<f64>>; 2] {
    if grouped {
        all.iter_mut().for_each(|x| x.extend(groups()));
    }
    all
}

#[test]
fn each_chip_attends_to_the_coded_rows_that_it_makes() {
    for (name, window, counted) in WINDOWS {
        for grouped in [false, true] {
            let (one, _) = kept_own_rows::step(window, counted, grouped);
            let name = format!(
                "ranks-kept-own-{name}{}",
                if grouped { "-grouped" } else { "" }
            );
            let of = |chip| in_groups(kept_own_rows::numbers_of(window, chip), grouped);
            tried(&name, &one, &[0, 1, 2, 9, 10, 11, 12], of, Some(LIMIT));
        }
    }
}

#[test]
fn each_chip_attends_to_the_entries_that_it_makes() {
    for grouped in [false, true] {
        let (one, _) = kept_own_entries::step(grouped);
        let name = format!(
            "ranks-kept-own-entries{}",
            if grouped { "-grouped" } else { "" }
        );
        let of = |chip| in_groups(kept_own_entries::numbers_of(chip), grouped);
        let common = [0, 1, 2, 10, 11, 13, 14, 15, 16];
        tried(&name, &one, &common, of, Some(LIMIT));
    }
}

#[test]
fn each_chip_makes_the_entries_of_its_own_raw_rows() {
    for (block, before, name) in [(3, 1, "both-blocks"), (4, 0, "one-block")] {
        let of = |seed| Entry {
            block,
            before,
            own: true,
            added: true,
            at: AT,
            seed,
        };
        let name = format!("ranks-entry-{name}");
        let (one, _) = of(0).unit();
        let numbers = |chip| of(chip).numbers();
        tried(&name, &one, &[0, 1, 2, 4, 6, 8], numbers, None);
    }
}

/// A chip that reads another chip's store, and one that stores where another does.
#[test]
fn a_chip_with_anothers_rows_is_refused() {
    let common = [0, 1, 2, 9, 10, 11, 12];
    let (one, _) = kept_own_rows::step(WINDOWS[1].1, true, true);
    let refused = |change: &dyn Fn(&mut Hand, &[Vec<BufferIxWire>])| {
        let (mut h, lie) = on_each(&one, &common);
        assert!(h.on(CHIPS as u64).is_ok());
        change(&mut h, &lie);
        h.on(CHIPS as u64).is_err()
    };
    let ports = one.contract.inputs.len();
    let stores = one.contract.outputs.len();
    assert!(refused(&|h, lie| {
        let port = &mut h.contract.inputs[3 * ports + 2];
        assert_eq!(port.view.cells[0].buffer, lie[5][3]);
        port.view.cells[0].buffer = lie[5][4];
    }));
    assert!(refused(&|h, _| {
        let other = h.contract.outputs[4 * stores + 1].view.clone();
        h.contract.outputs[3 * stores + 1].view = other;
    }));
}

//! **Where a product's weights lie when the library reads them a row for each input**, held against
//! the place worked out by hand, and that the load's kernel stores them there: with `K` inputs and
//! `N` outputs over all the weights, number `e` of a weight behind which `before` outputs of others
//! stand lies at number `e % K * N + before + e / K` of the store. The weights are the model's own
//! values and the product is `coral/matmul`: only their places differ from those of `matmul3`.
//!
//! A contract that names a wrong place is a true contract of no kernel, and no proof sees it (trust
//! assumption `kernel-declarations`). So each mistake that one can make in such a view is planted
//! here and has to be named.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_mi210::contracts::products::by_input::{
    store1_by_input, store2_by_input, store3_by_input,
};
use coral_kernel_mi210::contracts::products::matmul::{
    matmul1_by_input, matmul2_by_input, matmul3_by_input,
};
use coral_plan_schema::data::{AffineWire, ArgWire, ContractWire, OperandWire, VarWire, ViewWire};
use coral_plan_schema::ids::ParamIxWire;
use std::collections::BTreeSet;

/// Bytes of a number.
const WIDTH: i64 = 2;

/// A product of Gemma 3 27B or of Llama 3.1 8B on one of two cards: its inputs, the outputs of each
/// weight, its contract at eight rows, and the one that stores its weights.
struct Product {
    name: &'static str,
    k: i64,
    outputs: &'static [i64],
    reads: ContractWire,
    stores: ContractWire,
}

fn products() -> [Product; 8] {
    let row = |c: Result<ContractWire, &'static str>| c.expect("a contract");
    [
        Product {
            name: "q, k and v",
            k: 5376,
            outputs: &[2048, 1024, 1024],
            reads: row(matmul3_by_input::variant(0, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store3_by_input::variant(0).and_then(|r| r.contract())),
        },
        Product {
            name: "gate and up",
            k: 5376,
            outputs: &[10752, 10752],
            reads: row(matmul2_by_input::variant(0, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store2_by_input::variant(0).and_then(|r| r.contract())),
        },
        Product {
            name: "attention's output",
            k: 2048,
            outputs: &[5376],
            reads: row(matmul1_by_input::variant(0, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store1_by_input::variant(0).and_then(|r| r.contract())),
        },
        Product {
            name: "down",
            k: 10752,
            outputs: &[5376],
            reads: row(matmul1_by_input::variant(1, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store1_by_input::variant(1).and_then(|r| r.contract())),
        },
        Product {
            name: "Llama's q, k and v",
            k: 4096,
            outputs: &[2048, 512, 512],
            reads: row(matmul3_by_input::variant(1, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store3_by_input::variant(1).and_then(|r| r.contract())),
        },
        Product {
            name: "Llama's gate and up",
            k: 4096,
            outputs: &[7168, 7168],
            reads: row(matmul2_by_input::variant(1, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store2_by_input::variant(1).and_then(|r| r.contract())),
        },
        Product {
            name: "Llama's attention's output",
            k: 2048,
            outputs: &[4096],
            reads: row(matmul1_by_input::variant(2, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store1_by_input::variant(2).and_then(|r| r.contract())),
        },
        Product {
            name: "Llama's down",
            k: 7168,
            outputs: &[4096],
            reads: row(matmul1_by_input::variant(3, ParamIxWire(0), 8).and_then(|r| r.contract())),
            stores: row(store1_by_input::variant(3).and_then(|r| r.contract())),
        },
    ]
}

/// The place of number `e` of weight `w`, counted in numbers.
fn by_hand(k: i64, outputs: &[i64], w: usize, e: i64) -> i64 {
    let before: i64 = outputs[..w].iter().sum();
    e % k * outputs.iter().sum::<i64>() + before + e / k
}

/// `a` at the point `at`; none where it reads a word or a parameter.
fn at_point(a: &AffineWire, at: &[i64]) -> Option<i64> {
    let plain = a.words.is_empty() && a.linear.stride_terms.is_empty();
    let term = |(c, v): &(i64, VarWire)| match v {
        VarWire::Dim(d) => at.get(usize::try_from(*d).ok()?).map(|x| c * x),
        _ => None,
    };
    a.linear
        .terms
        .iter()
        .map(term)
        .sum::<Option<i64>>()
        .filter(|_| plain)
        .map(|s| s + a.linear.constant)
}

/// The byte of number `e` in `view`, as row `row` reads it: that of the one point that shows it.
fn shown(view: &ViewWire, row: i64, e: i64) -> Result<i64, String> {
    let inside = |at: &[i64]| {
        view.guards
            .iter()
            .all(|g| at_point(g, at).is_some_and(|x| x >= 0))
    };
    let [_, _, _, outputs, inputs] = &view.bounds[..] else {
        return Err("no output and input of a number".into());
    };
    let (o, k) = (e / inputs.constant, e % inputs.constant);
    if o >= outputs.constant || !inside(&[row, 0, e, o, k]) {
        return Err(format!("number {e} has no point"));
    }
    // Every other output and input of this number is refused: two points would be two places.
    for other in [[o, k - 1], [o, k + 1], [o - 1, k], [o + 1, k], [k, o]] {
        if other != [o, k] && inside(&[row, 0, e, other[0], other[1]]) {
            return Err(format!("number {e} has two points"));
        }
    }
    let [cell] = &view.cells[..] else {
        return Err("a number has one cell".into());
    };
    at_point(&cell.offset, &[row, 0, e, o, k]).ok_or_else(|| "a place that reads a word".into())
}

/// The numbers of the ports that show a weight, in the order of the products.
fn weights(c: &ContractWire) -> Vec<usize> {
    let of = |b: &coral_plan_schema::data::BodyNodeWire| match b.args[..] {
        [OperandWire::Input(_), OperandWire::Input(w)] => w as usize,
        _ => panic!("a product of two ports: {b:?}"),
    };
    c.body.iter().map(of).collect()
}

/// What is wrong with the places in `views`, the weights of `of` in their order, for the rows
/// `rows`. Asked at both ends and in the middle of the outputs and of the inputs.
fn wrong(of: &Product, views: &[&ViewWire], rows: &[i64]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    assert_eq!(views.len(), of.outputs.len(), "{}: its weights", of.name);
    for (w, (view, outputs)) in views.iter().zip(of.outputs).enumerate() {
        if view.bounds[2].constant != outputs * of.k {
            out.insert(format!("weight {w}: its numbers"));
        }
        for o in [0, 1, outputs / 2, outputs - 1] {
            for (k, row) in [0, 1, of.k / 2, of.k - 1]
                .into_iter()
                .flat_map(|k| rows.iter().map(move |r| (k, *r)))
            {
                let e = o * of.k + k;
                match shown(view, row, e) {
                    Ok(byte) if byte == WIDTH * by_hand(of.k, of.outputs, w, e) => {}
                    Ok(_) => drop(out.insert(format!("weight {w}: a place"))),
                    Err(why) => drop(out.insert(format!("weight {w}: {why}"))),
                }
            }
        }
    }
    out
}

/// The views of the weights that the product `of` reads.
fn read(of: &Product) -> Vec<&ViewWire> {
    weights(&of.reads)
        .into_iter()
        .map(|p| &of.reads.inputs[p].view)
        .collect()
}

/// The rule itself: no two numbers share a place, and none is left.
#[test]
fn each_number_has_a_place_of_its_own() {
    for (k, outputs) in [
        (5, vec![3, 2, 4]),
        (4, vec![4]),
        (1, vec![2, 3]),
        (7, vec![1, 1]),
    ] {
        let numbers = outputs
            .iter()
            .enumerate()
            .flat_map(|(w, n)| (0..n * k).map(move |e| (w, e)));
        let mut places: Vec<i64> = numbers.map(|(w, e)| by_hand(k, &outputs, w, e)).collect();
        places.sort_unstable();
        assert_eq!(
            places,
            (0..k * outputs.iter().sum::<i64>()).collect::<Vec<_>>(),
            "{k} inputs, {outputs:?}"
        );
    }
    // Three by two, written out: rows of outputs become rows of inputs.
    assert_eq!(
        (0..6).map(|e| by_hand(3, &[2], 0, e)).collect::<Vec<_>>(),
        [0, 2, 4, 1, 3, 5]
    );
}

/// The one buffer of `views`.
fn store_of(views: &[&ViewWire]) -> u64 {
    let all: BTreeSet<u64> = views
        .iter()
        .flat_map(|v| &v.cells)
        .map(|c| c.buffer.0)
        .collect();
    assert_eq!(all.len(), 1, "one store");
    all.into_iter().next().expect("one")
}

/// Whether `a` is a pointer to the first byte of `buffer`.
fn starts(a: &ArgWire, buffer: u64) -> bool {
    matches!(a, ArgWire::Ptr { buffer: b, offset } if b.0 == buffer && at_point(offset, &[]) == Some(0))
}

#[test]
fn the_library_reads_each_weight_by_input() {
    for of in products() {
        let views = read(&of);
        assert_eq!(wrong(&of, &views, &[0, 7]), BTreeSet::new(), "{}", of.name);
        // The launch is given the store from its first byte, and nothing turns a value: the
        // operators are the products alone.
        let [launch] = &of.reads.events[0].launches[..] else {
            panic!("one launch")
        };
        assert_eq!(
            launch
                .args
                .iter()
                .filter(|a| starts(a, store_of(&views)))
                .count(),
            1,
            "{}",
            of.name
        );
        assert_eq!(of.reads.body.len(), of.outputs.len(), "{}", of.name);
    }
}

/// **The load's kernel stores what the product reads**: each output is an input as it is, input `i`
/// the weight `i` where the upload left it, one behind the other, and each output's view is the one
/// by which the product reads that weight.
#[test]
fn the_load_stores_each_weight_where_the_product_reads_it() {
    for of in products() {
        let c = &of.stores;
        assert!(c.body.is_empty(), "{}: no operator", of.name);
        let stored: Vec<&ViewWire> = c.outputs.iter().map(|o| &o.view).collect();
        assert_eq!(wrong(&of, &stored, &[0]), BTreeSet::new(), "{}", of.name);
        for (w, (out, reads)) in c.outputs.iter().zip(read(&of)).enumerate() {
            assert_eq!(
                out.source,
                OperandWire::Input(w as u64),
                "{}: weight {w}",
                of.name
            );
            // The two views differ in their items and their buffer alone: a fact of the one is a
            // fact of the other.
            assert_eq!(
                out.view.bounds[1..],
                reads.bounds[1..],
                "{}: weight {w}",
                of.name
            );
            assert_eq!(out.view.guards, reads.guards, "{}: weight {w}", of.name);
            assert_eq!(
                out.view.cells[0].offset, reads.cells[0].offset,
                "{}: weight {w}",
                of.name
            );
            assert_eq!(out.view.codec, reads.codec, "{}: weight {w}", of.name);
        }
        let mut before = 0;
        for (w, (port, outputs)) in c.inputs.iter().zip(of.outputs).enumerate() {
            let at = |e| at_point(&port.view.cells[0].offset, &[0, 0, e]);
            let last = outputs * of.k - 1;
            assert_eq!(
                port.view.bounds[2].constant,
                last + 1,
                "{}: weight {w}",
                of.name
            );
            assert_eq!(
                [at(0), at(last)],
                [before, before + last].map(|e| Some(WIDTH * e)),
                "{}: weight {w}",
                of.name
            );
            before += last + 1;
        }
        // The kernel's four words: the two stores, all outputs, the inputs. Its threads: one a
        // number, in blocks of 256.
        let [launch] = &c.events[0].launches[..] else {
            panic!("one launch")
        };
        let [from, to, outputs, inputs] = &launch.args[..] else {
            panic!("four words")
        };
        let ports: Vec<&ViewWire> = c.inputs.iter().map(|p| &p.view).collect();
        assert!(
            starts(from, store_of(&ports)) && starts(to, store_of(&stored)),
            "{}",
            of.name
        );
        let word = |a: &ArgWire| match a {
            ArgWire::Scalar { value, .. } => at_point(value, &[]),
            _ => None,
        };
        let all: i64 = of.outputs.iter().sum();
        assert_eq!(
            [word(outputs), word(inputs)],
            [Some(all), Some(of.k)],
            "{}",
            of.name
        );
        let grid: Vec<_> = launch.grid.iter().map(|g| at_point(g, &[])).collect();
        assert_eq!(
            grid,
            [Some((all * of.k + 255) / 256), Some(1), Some(1)],
            "{}",
            of.name
        );
    }
}

/// The factor of coordinate `d` in the place that `v` shows.
fn factor(v: &mut ViewWire, d: u64) -> &mut i64 {
    let terms = &mut v.cells[0].offset.linear.terms;
    &mut terms
        .iter_mut()
        .find(|t| t.1 == VarWire::Dim(d))
        .expect("a factor")
        .0
}

/// Planted, one at a time: each has to be named, and of no other weight.
#[test]
fn a_wrong_place_is_named() {
    let [of, ..] = products();
    let good: Vec<ViewWire> = read(&of).into_iter().cloned().collect();
    let with = |change: &dyn Fn(&mut [ViewWire])| {
        let mut bad = good.clone();
        change(&mut bad);
        wrong(&of, &bad.iter().collect::<Vec<_>>(), &[0, 7])
    };
    let places = |of: &[usize]| {
        of.iter()
            .map(|w| format!("weight {w}: a place"))
            .collect::<BTreeSet<_>>()
    };
    let start = |v: &ViewWire| v.cells[0].offset.linear.constant;
    let set = |v: &mut ViewWire, x: i64| v.cells[0].offset.linear.constant = x;
    assert_eq!(with(&|_| ()), BTreeSet::new());
    // A weight's own start left out: it would lie on the first one's bytes.
    assert_eq!(with(&|v| set(&mut v[1], 0)), places(&[1]));
    assert_eq!(with(&|v| set(&mut v[2], 0)), places(&[2]));
    // Keys and values exchanged: they are as large, so nothing else tells.
    let (keys, values) = (start(&good[1]), start(&good[2]));
    let exchanged = |v: &mut [ViewWire]| {
        set(&mut v[1], values);
        set(&mut v[2], keys);
    };
    assert_eq!(with(&exchanged), places(&[1, 2]));
    // The rows as far apart as this weight's outputs alone, and not as those of all three.
    assert_eq!(
        with(&|v| *factor(&mut v[0], 4) = WIDTH * 2048),
        places(&[0])
    );
    // Not turned: the outputs' rows, one behind the other.
    let plain = |v: &mut [ViewWire]| {
        *factor(&mut v[0], 3) = WIDTH * of.k;
        *factor(&mut v[0], 4) = WIDTH;
    };
    assert_eq!(with(&plain), places(&[0]));
    // A guard left out: a number would have several places.
    let two = with(&|v| drop(v[2].guards.pop()));
    assert!(
        !two.is_empty()
            && two
                .iter()
                .all(|w| w.starts_with("weight 2: ") && w.ends_with("two points")),
        "{two:?}"
    );
}

//! **What the rows of [`super`] show**, on a processor: each row's right result, stored as a kernel
//! stores it, and each mistake's, held by the judge and the one table of tolerances.
use super::*;
use crate::judge::ops::relation;
use crate::judge::relation::Relation;
use crate::judge::stored::{e4m3_val, Elem};
use crate::mistakes::{fp8, functions, Items, Mistake, Operands, LISTS};
use crate::oracle::quant::as_stored;
use crate::unit::UnitInputs;
use crate::oracle::{judge_node_by, node, one_tensor, Op};

/// How many times over the limit a mistake has to be in a row that names it. Real weights are
/// others than the made ones.
const MARGIN: f64 = 1.5;

/// **A unit of one operator** with made weights.
pub struct Made {
    /// The operator.
    pub id: &'static str,
    /// Its words.
    pub words: Vec<u64>,
    /// By port: its format, and the weight that it holds.
    pub ports: Vec<(Elem, Option<Vec<f64>>)>,
    /// The result's format.
    pub out: Elem,
    /// The largest whole number at each port.
    pub largest: Option<u64>,
}

impl Unit for Made {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        self.ports[port]
            .1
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

    fn group(&self, port: usize) -> Option<usize> {
        (self.ports[port].0 == Elem::Scaled).then_some(fp8::GROUP)
    }
}

/// **By row, whether each mistake is refused there**, and whether the right result is.
pub struct Shown {
    /// The mistakes asked, in the order of the lists.
    pub mistakes: Vec<&'static str>,
    /// By row: its name, whether its right result is refused, and by mistake whether it is,
    /// [`MARGIN`] times nearer to the right one than it is.
    pub rows: Vec<(String, Option<String>, Vec<bool>)>,
}

impl Shown {
    /// Whether some row called `name` refuses `mistake`.
    pub fn refuses(&self, name: &str, mistake: &str) -> bool {
        let at = self
            .mistakes
            .iter()
            .position(|m| *m == mistake)
            .expect("a mistake of the lists");
        self.rows
            .iter()
            .any(|(row, _, refused)| *row == name && refused[at])
    }
}

/// The numbers of a port at one item, as they are read from what is stored.
fn read(unit: &Made, set: &Set, port: usize, numbers: &PortNumbers) -> (Vec<f64>, bool) {
    let (elem, weight) = &unit.ports[port];
    match numbers {
        PortNumbers::Of(x) => (
            x.iter()
                .flat_map(|x| elem.values(&elem.encode(*x)))
                .collect(),
            false,
        ),
        // No step reads the others.
        PortNumbers::Read(x) => {
            let all = PortNumbers::Of(x.iter().map(|x| x.unwrap_or(77.0)).collect());
            read(unit, set, port, &all)
        }
        PortNumbers::Bits(bits) => {
            let mask = if elem.bytes() == 2 { 0xffff } else { u32::MAX };
            (bits.iter().map(|b| f64::from(b & mask)).collect(), true)
        }
        PortNumbers::Held => match set.put.iter().find(|(of, _)| *of == port) {
            Some((_, put)) => read(unit, set, port, put),
            None => (
                weight
                    .clone()
                    .expect("a weight that the row leaves as it is"),
                false,
            ),
        },
        PortNumbers::Nothing => (vec![], false),
        PortNumbers::Before => panic!("a layer with a state has a test of its own"),
        PortNumbers::From(..) => {
            panic!("a part of a port is written for a set, and no row holds one")
        }
    }
}

/// What the rows `sets` of `unit` show.
pub fn shown(unit: &Made, sets: &[Set]) -> Shown {
    let (op, _) = Op::from_attributes(unit.id, &unit.words).expect("the words");
    let rel = relation(&op, unit.out).expect("a rule");
    let within = matches!(rel, Relation::Within { .. });
    let mut mistakes: Vec<&Mistake> = functions(unit.id, &unit.words).collect();
    if unit.id == "coral/matmul" && unit.group(0).is_some() {
        mistakes.extend(fp8::PRODUCT.iter().chain(fp8::DENSE));
    }
    let mut rows = Vec::new();
    for set in sets {
        // Items that go on from one another are a run, which its own file's test asks.
        let one: Vec<&InputCase> = set
            .cases
            .iter()
            .filter(|row| row.items.len() == 1)
            .collect();
        let read = |row: &&InputCase| {
            row.items[0]
                .iter()
                .enumerate()
                .map(|(p, x)| read(unit, set, p, x))
                .collect::<Vec<_>>()
        };
        let held: Vec<Vec<(Vec<f64>, bool)>> = one.iter().map(read).collect();
        // A pattern is moved as a whole number without a sign.
        let patterns = held.iter().flatten().any(|(_, bits)| *bits);
        assert!(
            !patterns || rel == Relation::Exact,
            "{}: patterns for an operator that computes",
            unit.id
        );
        let out = if patterns { Elem::U32 } else { unit.out };
        let all: Vec<Operands<'_>> = held
            .iter()
            .map(|r| Operands(r.iter().map(|(x, _)| one_tensor(x)).collect()))
            .collect();
        let numbers: Vec<usize> = (0..all.len()).collect();
        for (i, row) in one.iter().enumerate() {
            let mut right = node(&op, &all[i].0).expect("a right value");
            // A code times a scale of 32 bits is what a kernel stores of a rounding.
            if let Op::QuantFp8(q) = &op {
                right.values = as_stored(*q, &held[i][0].0).expect("a rounding");
            }
            let inputs: Vec<Vec<&[f64]>> = held[i]
                .iter()
                .map(|(x, _)| {
                    if x.is_empty() {
                        vec![]
                    } else {
                        vec![x.as_slice()]
                    }
                })
                .collect();
            let inputs: Vec<&[&[f64]]> = inputs.iter().map(Vec::as_slice).collect();
            let judged = |got: &[f64]| {
                assert_eq!(got.len(), right.values.len(), "{} {}", unit.id, row.name);
                let bytes: Vec<u8> = got.iter().flat_map(|x| out.encode(*x)).collect();
                judge_node_by(rel, &op, out, &bytes, &right, &inputs, None).refusal
            };
            let near = |wrong: Vec<f64>| -> Vec<f64> {
                // A copied row has no room that a mistake could be near to.
                let within = within && !op.copied(&inputs, right.values.len()).contains(&true);
                let nearer = |(w, r): (&f64, &f64)| if within { r + (w - r) / MARGIN } else { *w };
                wrong.iter().zip(&right.values).map(nearer).collect()
            };
            let refused = |m: &&Mistake| {
                let items = Items::new(&all, &numbers, i, &right.values).expect("an item");
                m.gives(&unit.words, &items)
                    .is_ok_and(|wrong| judged(&near(wrong)).is_some())
            };
            rows.push((
                row.name.clone(),
                judged(&right.values),
                mistakes.iter().map(refused).collect(),
            ));
        }
    }
    Shown {
        mistakes: mistakes.iter().map(|m| m.name).collect(),
        rows,
    }
}

/// **The unit's rows show each mistake of its operator**: a mistake in every row that names it, but
/// those of `not`, and the right result is refused in none.
pub fn all_shown(unit: &Made, not: &[&str]) -> Shown {
    let sets = of(unit.id, &unit.words, unit).expect("rows");
    let shown = shown(unit, &sets);
    assert!(
        !shown.mistakes.is_empty(),
        "{}: no mistake is asked",
        unit.id
    );
    let mut last = String::new();
    for (name, right, refused) in &shown.rows {
        let by: Vec<&str> = shown
            .mistakes
            .iter()
            .zip(refused)
            .filter(|(_, r)| **r)
            .map(|(m, _)| *m)
            .collect();
        if std::mem::replace(&mut last, name.clone()) != *name {
            println!("{} {:?} {name}: {by:?}", unit.id, unit.words);
        }
        assert_eq!(*right, None, "{} {name}: a right result", unit.id);
    }
    let one = sets
        .iter()
        .flat_map(|s| &s.cases)
        .filter(|r| r.items.len() == 1);
    for (row, (_, _, refused)) in one.zip(&shown.rows) {
        for (mistake, refused) in shown.mistakes.iter().zip(refused) {
            assert!(
                *refused || !row.shows.contains(mistake) || not.contains(mistake),
                "{} {}: {mistake}",
                unit.id,
                row.name
            );
        }
    }
    for mistake in &shown.mistakes {
        let named = sets
            .iter()
            .flat_map(|s| &s.cases)
            .any(|r| r.shows.contains(mistake));
        assert!(
            named || not.contains(mistake),
            "{}: no row is there for {mistake}",
            unit.id
        );
    }
    shown
}

/// `n` made weights, about as large as a model's and no two rows alike.
pub fn weights(n: usize) -> Vec<f64> {
    plain(1_000, 9, n)
        .into_iter()
        .zip(plain(1_001, 9, n))
        .map(|(a, b)| (a * b + 0.03125) / 4.0)
        .map(|x| Elem::Bf16.round(x))
        .collect()
}

/// What each port holds in one row; `None`: its weight.
pub type ItemPorts = Vec<Option<Vec<f64>>>;

/// The names of the rows of `sets`, and by row what each port holds that is not its weight of
/// `weights`: a part that a set writes over a weight is in it.
pub fn laid(sets: &[Set], weights: &[Option<Vec<f64>>]) -> (Vec<String>, Vec<ItemPorts>) {
    let (mut names, mut own) = (Vec::new(), Vec::new());
    for set in sets {
        let mut put: ItemPorts = vec![None; weights.len()];
        for (port, x) in &set.put {
            match x {
                PortNumbers::Of(x) => put[*port] = Some(x.clone()),
                PortNumbers::From(first, x) => {
                    let whole =
                        put[*port].get_or_insert_with(|| weights[*port].clone().expect("a weight"));
                    whole[*first..first + x.len()].copy_from_slice(x);
                }
                other => panic!("{other:?} written for a set"),
            }
        }
        for row in &set.cases {
            names.push(row.name.clone());
            let port = |(p, x): (usize, &PortNumbers)| match x {
                PortNumbers::Of(x) => Some(x.clone()),
                PortNumbers::Read(x) => Some(x.iter().map(|x| x.unwrap_or(77.0)).collect()),
                _ => put[p].clone(),
            };
            own.push(row.items[0].iter().enumerate().map(port).collect());
        }
    }
    (names, own)
}

/// [`laid`], as each number is read from what is stored, `ports` the elements and the form of each
/// port. A port that is no weight and that a row says nothing of holds what the step left there:
/// here numbers made for it, and where it names rows of a table the first ones.
pub fn as_read(
    sets: &[Set],
    weights: &[Option<Vec<f64>>],
    ports: &[(usize, Elem)],
) -> Vec<ItemPorts> {
    let (_, mut own) = laid(sets, weights);
    for (r, row) in own.iter_mut().enumerate() {
        for (p, x) in row.iter_mut().enumerate() {
            let (n, elem) = ports[p];
            if x.is_none() && weights[p].is_none() {
                *x = Some(if elem == Elem::I32 {
                    (0..n).map(|i| i as f64).collect()
                } else {
                    plain(r, p, n)
                });
            }
            if let Some(x) = x {
                *x = x
                    .iter()
                    .flat_map(|x| elem.values(&elem.encode(*x)))
                    .collect();
            }
        }
    }
    own
}

/// The same as the check takes it, each weight one slice for all rows.
pub fn read_from<'a>(own: &'a [ItemPorts], weights: &'a [Option<Vec<f64>>]) -> Vec<UnitInputs<'a>> {
    let of = |row: &'a ItemPorts| {
        let port =
            |(x, w): (&'a Option<Vec<f64>>, &'a Option<Vec<f64>>)| x.as_deref().or(w.as_deref());
        let ports: Option<Vec<&[f64]>> = row.iter().zip(weights).map(port).collect();
        UnitInputs::of_tensors(&ports.expect("numbers or a weight"))
    };
    own.iter().map(of).collect()
}

/// A made weight of `out` by `inner` numbers: codes in no order, the largest one in each block, and
/// a scale for each block that is none of its neighbours', near `by`.
pub fn coded_weight(out: usize, inner: usize, by: f32) -> Vec<f64> {
    let scale = |b: usize, g: usize| f64::from(((1 + (5 * b + 3 * g) % 7) as f32) * by);
    let one = |i: usize| {
        let (o, k) = (i / inner, i % inner);
        let c = (i.wrapping_mul(0x9E37_79B9) >> 7) % 127;
        // Most codes of a real weight are large ones.
        let c = if o % fp8::GROUP == k % fp8::GROUP {
            126
        } else {
            64 + c % 62
        };
        let x = f64::from(e4m3_val(c as u8)) * scale(o / fp8::GROUP, k / fp8::GROUP);
        if (i.wrapping_mul(0x85EB_CA6B) >> 9).is_multiple_of(2) {
            x
        } else {
            -x
        }
    };
    (0..out * inner).map(one).collect()
}

/// A table of `n` numbers, no two neighbours alike.
pub fn plain_table(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i * 37 % 251) as f64 - 125.0).collect()
}

/// The table is in the order of the ids, each once, and its operators have a list of mistakes.
#[test]
fn the_table_of_inputs_names_operators_that_have_mistakes() {
    assert!(INPUTS.windows(2).all(|w| w[0].0 < w[1].0));
    for (id, _) in INPUTS {
        assert!(LISTS.iter().any(|(of, _)| of == id), "{id}");
    }
}

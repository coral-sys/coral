//! **The values' check (`graph_order/engine/values.rs`), on host memory**: a right product passes
//! and shows every listed mistake, a wrong one is told with its row and its worst number, and what
//! was written goes back. No GPU is here; the check runs on a card through the engine part.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "a stand-in kernel computes in 32 bits, and its bytes are made"
)]

#[path = "graph_order/engine/coded.rs"]
#[allow(dead_code, reason = "codes with scales are tested in engine_coded.rs")]
mod coded;
#[path = "graph_order/engine/ranges.rs"]
#[allow(
    dead_code,
    reason = "the sorting of a unit's bytes is tested in engine_ranges.rs"
)]
mod ranges;
#[path = "graph_order/engine/values.rs"]
mod values;
#[path = "graph_order/engine/walk.rs"]
#[allow(dead_code, reason = "the rest of the walk is tested in first_wrong.rs")]
mod walk;

use coral_oracle::fused::{items_of, kernel, Hidden, PortsSaid, UnitOverInputs, UnitStep};
use coral_oracle::inputs::{InputCase, PortNumbers};
use coral_oracle::judge::stored::Elem;
use coral_oracle::mistakes::{Items, Mistake};
use coral_oracle::oracle::{Members, OpArg, OpNode, Term};
use coral_oracle::questions::mistake_names;
use coral_oracle::unit::{judge, UnitInputs, UnitOutput};
use ranges::Span;
use std::collections::BTreeSet;
use values::places::{each_list, FirstBytes, Place};
use values::tape::{Known, Player, Recorder, Touched, Written, ANOTHER_RUN, CHANGED};
use values::{
    Asked, Form, Homes, bound, check, check_own, hides, in_each_way, in_place, load_left_out,
    lookups_of_a_layer, made, neighbours, placed, ranges_of, plant, row_left_out, rows_not_made,
    some_over, spread, Out, Port, Reached, Said, Shape, Stop, Unit, R,
};

/// A product of rows of `INNER` numbers with a matrix of `OUT` rows, over `ITEMS` items.
const INNER: usize = 64;
const OUT: usize = 8;
const ITEMS: usize = 5;
/// A step of more items than there are rows made.
const MANY: usize = 40;
/// Where things lie: the rows, the matrix, the results.
const X: usize = 0;
const W: usize = X + 2 * INNER * MANY;
const Y: usize = W + 2 * INNER * OUT;
const END: usize = Y + 2 * OUT * MANY;
/// The first address.
const BASE: u64 = 0x1000;

/// What the product does wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// The last number of a row is not added.
    LastTerm,
    /// Each item takes the next one's row.
    NextRow,
    /// Item 1's result is not written.
    OneLeft,
    /// The last number of the row in the middle of the step is not added; all others are right.
    MiddleRow,
    /// No kernel runs.
    NoKernel,
    /// The GPU refuses the launch.
    NoLaunch,
}

struct Host {
    bytes: Vec<u8>,
    wrong: Wrong,
    items: usize,
    /// The rows hold words by which a view finds its cells, so no other numbers go there.
    still: bool,
    /// The items that store a result.
    live: usize,
}

impl Host {
    fn new(wrong: Wrong, items: usize) -> Host {
        let mut h = Host {
            bytes: vec![0; END],
            wrong,
            items,
            still: false,
            live: items,
        };
        for i in 0..INNER * MANY {
            h.set(X + 2 * i, ((i * 37 % 61) as f64 - 30.0) / 32.0);
        }
        for i in 0..INNER * OUT {
            h.set(W + 2 * i, ((i * 53 % 97) as f64 - 48.0) / 256.0);
        }
        h
    }

    fn set(&mut self, at: usize, x: f64) {
        self.bytes[at..at + 2].copy_from_slice(&Elem::Bf16.encode(x));
    }

    fn at(&self, at: usize) -> f32 {
        Elem::Bf16
            .get(&self.bytes[at..at + 2], 0)
            .expect("a number") as f32
    }

    fn place(at: usize, numbers: usize) -> Vec<Span> {
        vec![Span {
            gpu: 0,
            at: BASE + at as u64,
            bytes: 2 * numbers as u64,
        }]
    }
}

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at - BASE).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

impl Unit for Host {
    fn shape(&self) -> R<Shape> {
        let words = vec![1, OUT as u64, INNER as u64, 0];
        let args = vec![OpArg::Input(0), OpArg::Input(1)];
        let rows = (0..self.items)
            .map(|i| Host::place(X + 2 * INNER * i, INNER))
            .collect();
        let port = |shared, places| Port {
            elem: Elem::Bf16,
            shared,
            still: self.still,
            places: values::places::own(places),
            largest: None,
        };
        let stores = |i: usize| {
            if i < self.live {
                Host::place(Y + 2 * OUT * i, OUT)
            } else {
                vec![]
            }
        };
        let results = (0..self.items).map(stores).collect();
        Ok(Shape {
            steps: vec![UnitStep {
                id: "coral/matmul".into(),
                words,
                args,
            }],
            ports: vec![
                port(false, rows),
                port(true, vec![Host::place(W, INNER * OUT)]),
            ],
            outputs: vec![Out {
                of: OpArg::Body(0),
                elem: Elem::Bf16,
                places: results,
            }],
            items: self.items,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        if self.wrong == Wrong::NoKernel {
            return Ok(());
        }
        if self.wrong == Wrong::NoLaunch {
            return Err("error 1".into());
        }
        let wrong = self.wrong;
        for item in (0..self.live).filter(|i| wrong != Wrong::OneLeft || *i != 1) {
            let row = if self.wrong == Wrong::NextRow {
                (item + 1) % self.items
            } else {
                item
            };
            let short =
                wrong == Wrong::LastTerm || wrong == Wrong::MiddleRow && item == self.items / 2;
            let terms = if short { INNER - 1 } else { INNER };
            for o in 0..OUT {
                let term = |i: usize| {
                    self.at(X + 2 * (INNER * row + i)) * self.at(W + 2 * (INNER * o + i))
                };
                let sum: f32 = (0..terms).map(term).sum();
                self.set(Y + 2 * (OUT * item + o), f64::from(sum));
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        self.wrong != Wrong::NoKernel
    }
}

/// What the check says, and that the memory is as it was.
fn said(wrong: Wrong, items: usize) -> Said {
    let mut h = Host::new(wrong, items);
    let before = h.bytes.clone();
    let said = check(&mut h).expect("asked");
    println!("{wrong:?}, {items} items: {said:#?}");
    assert!(h.bytes == before, "{wrong:?}: what was written goes back");
    said
}

#[test]
fn a_right_product_passes_and_shows_every_listed_mistake() {
    let said = said(Wrong::Nothing, ITEMS);
    assert!(said.faults.is_empty() && said.missed.is_empty(), "{said:?}");
    assert!(said.compared >= (OUT * ITEMS) as u64);
    assert!(
        said.caught
            .iter()
            .any(|x| x.starts_with("coral/matmul last-term-left-out: by ")),
        "{:?}",
        said.caught
    );
    assert!(
        said.caught
            .iter()
            .any(|x| x.starts_with("output 0 not written: by ")),
        "{:?}",
        said.caught
    );
    assert!(said.nearest.is_some_and(|(share, _)| share <= 1.0));
}

/// **Each mistake that the oracle lists for a kernel is told by its name**: for a right kernel of
/// each kind here, every one is among those caught.
#[test]
fn each_mistake_of_the_oracle_is_caught_by_its_name() {
    let units: [(&str, &mut dyn Unit); 5] = [
        ("a product", &mut Host::new(Wrong::Nothing, ITEMS)),
        ("a sum over two GPUs", &mut Pair::new(false, None)),
        ("a join over two GPUs", &mut Pair::new(true, None)),
        ("the experts", &mut Experts::new(usize::MAX)),
        (
            "the steps behind a lookup",
            &mut Table::new(256, false, None),
        ),
    ];
    for (what, unit) in units {
        let shape = unit.shape().expect("a shape");
        let shared: Vec<bool> = shape.ports.iter().map(|p| p.shared).collect();
        let wanted = mistake_names(
            &shape.steps,
            PortsSaid {
                shared: &shared,
                absent: &shape.absent,
            },
            shape.items as u64,
        )
        .expect("the oracle knows each operator");
        let said = check(unit).expect("asked");
        println!(
            "{what}: {} names, {} caught",
            wanted.len(),
            said.caught.len()
        );
        assert!(!wanted.is_empty(), "{what}: nothing is looked for");
        for name in wanted {
            assert!(
                said.caught
                    .iter()
                    .any(|c| c.split_once(": ").is_some_and(|x| x.0 == name)),
                "{what}: {name}"
            );
        }
    }
}

/// A wrong kernel is told by the row that shows it, and by its worst number.
#[test]
fn a_wrong_product_is_told() {
    for (wrong, row) in [
        (Wrong::LastTerm, "last-number-alone"),
        (Wrong::NextRow, "plain"),
        (Wrong::OneLeft, "item 1"),
    ] {
        let said = said(wrong, ITEMS);
        let told = said
            .faults
            .iter()
            .any(|f| f.contains(row) && f.contains("the worst is element"));
        assert!(told, "{wrong:?}: {:?}", said.faults);
    }
}

/// **With the step's own numbers alone** a right product is not refused, a wrong one is told by
/// them, and what was written goes back.
#[test]
fn the_steps_own_numbers_alone_tell_a_wrong_product() {
    for wrong in [
        Wrong::Nothing,
        Wrong::LastTerm,
        Wrong::NextRow,
        Wrong::OneLeft,
        Wrong::MiddleRow,
    ] {
        let mut h = Host::new(wrong, MANY);
        let before = h.bytes.clone();
        let said = check_own(&mut h).expect("asked");
        assert!(h.bytes == before, "{wrong:?}: what was written goes back");
        assert_eq!(
            said.faults.is_empty(),
            wrong == Wrong::Nothing,
            "{wrong:?}: {:?}",
            said.faults
        );
        assert!(
            said.compared >= (OUT * MANY) as u64,
            "{wrong:?}: {} numbers judged",
            said.compared
        );
    }
}

/// **`check` lays the rows made for the mistakes, and `check_own` none**, for units with sets of
/// rows, with a table that is looked up, and with a pass over each of its rows: so the second one
/// judges fewer numbers and shows no mistake by such a row, and of a right kernel neither says a
/// fault.
#[test]
fn the_rows_made_for_mistakes_are_laid_by_the_whole_check_alone() {
    type Fresh = fn() -> Box<dyn Unit>;
    let units: [(&str, Fresh); 3] = [
        ("a product", || Box::new(Host::new(Wrong::Nothing, ITEMS))),
        ("the experts", || Box::new(Experts::new(usize::MAX))),
        ("the steps behind a lookup", || {
            Box::new(Table::new(256, false, None))
        }),
    ];
    for (what, unit) in units {
        let [whole, own] =
            [check(&mut *unit()), check_own(&mut *unit())].map(|s| s.expect("asked"));
        assert!(
            whole.faults.is_empty() && own.faults.is_empty(),
            "{what}: {:?} {:?}",
            whole.faults,
            own.faults
        );
        assert!(
            whole.compared > own.compared && own.compared > 0,
            "{what}: {} and {}",
            whole.compared,
            own.compared
        );
        assert!(
            whole.missed.is_empty() && !whole.caught.is_empty(),
            "{what}: {:?}",
            whole.missed
        );
        let by_a_row = |c: &&String| !c.contains(": by the step's own");
        assert!(
            whole.caught.iter().any(|c| by_a_row(&c)),
            "{what}: {:?}",
            whole.caught
        );
        assert!(
            !own.caught.iter().any(|c| by_a_row(&c)),
            "{what}: {:?}",
            own.caught
        );
    }
}

/// Units in their order, each with its nodes, asked as on a card with the numbers that stand there.
struct Step(Vec<(Box<dyn Unit>, Vec<u64>)>);

impl walk::Walk for Step {
    fn units(&self) -> Vec<usize> {
        (0..self.0.len()).collect()
    }

    fn nodes(&self, unit: usize) -> Vec<u64> {
        self.0[unit].1.clone()
    }

    fn name(&self, unit: usize) -> String {
        format!("unit {unit}")
    }

    fn ask(&mut self, unit: usize) -> R<walk::Verdict> {
        match check_own(&mut *self.0[unit].0) {
            Ok(x) => Ok(walk::Verdict::of(x.compared, x.faults, &x.left_out)),
            Err(Stop::NotAsked(why)) => Ok(walk::Verdict::NotAsked(why)),
            Err(Stop::Broken(why)) => Err(why),
            Err(Stop::Later) => Err("judged later".into()),
        }
    }

    fn go_on(&mut self, unit: usize) -> R<()> {
        self.0[unit].0.run()
    }
}

/// A write into a cache that gives item 3 the numbers of item 2.
struct TakesTheOneBefore(Cache);

impl Unit for TakesTheOneBefore {
    fn shape(&self) -> R<Shape> {
        self.0.shape()
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        self.0.run()?;
        let to = range(Cache::part(true, 3)[0]).start;
        self.0.bytes.copy_within(range(Cache::part(true, 2)[0]), to);
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **The first wrong unit of a step is named where it only moves a value too**, and none of a right
/// step is.
#[test]
fn a_wrong_write_into_a_cache_is_named_as_the_first() {
    // No pattern among them is that of no number.
    let cache = || Cache {
        bytes: (0..4 * MOVED * ITEMS)
            .map(|i| (i * 31 % 120) as u8)
            .collect(),
        as_numbers: false,
    };
    for wrong in [false, true] {
        let copy: Box<dyn Unit> = if wrong {
            Box::new(TakesTheOneBefore(cache()))
        } else {
            Box::new(cache())
        };
        let product = || Box::new(Host::new(Wrong::Nothing, ITEMS));
        let mut step = Step(vec![
            (product(), vec![10, 11]),
            (copy, vec![12]),
            (product(), vec![13]),
        ]);
        let found =
            walk::first_wrong(&mut step, (10, 13), &mut |line| println!("{line}")).expect("a walk");
        assert_eq!(
            found.first.map(|f| f.0),
            wrong.then(|| "unit 1".to_string())
        );
        assert_eq!(
            (found.not_refused, found.not_asked),
            (if wrong { 1 } else { 3 }, vec![])
        );
    }
}

/// **A kernel that is wrong in one row of the middle alone is told**: the made rows are laid until
/// each item holds one, and each is judged.
#[test]
fn a_kernel_wrong_in_one_row_of_the_middle_is_told() {
    let right = said(Wrong::Nothing, MANY);
    assert!(
        right.faults.is_empty() && right.missed.is_empty() && right.open.is_empty(),
        "{right:?}"
    );
    assert!(right.compared >= (OUT * MANY) as u64);
    let wrong = said(Wrong::MiddleRow, MANY);
    let told = |f: &String| f.contains(&format!("item {},", MANY / 2)) && !f.contains(OWN);
    assert!(wrong.faults.iter().any(told), "{:?}", wrong.faults);
}

/// The name of the rows with the step's own numbers.
const OWN: &str = "the step's own";

/// **A step of several items of which one stores a result** has no two rows beside each other: what
/// only a neighbour shows is asked, and stays open by its name.
#[test]
fn one_live_item_of_several_leaves_the_neighbours_question_open() {
    let mut h = Host::new(Wrong::Nothing, ITEMS);
    h.live = 1;
    let said = check(&mut h).expect("asked");
    assert!(said.faults.is_empty() && said.missed.is_empty(), "{said:?}");
    let open = |x: &String| x.contains("next-row-read: no two rows lay beside each other");
    assert!(said.open.iter().any(open), "{:?}", said.open);
}

/// Where no kernel runs, the right results stand in its place: all but the kernel is tried, and
/// nothing is refused.
#[test]
fn without_a_kernel_the_way_is_gone_to_its_end() {
    let said = said(Wrong::NoKernel, ITEMS);
    assert!(
        said.faults.is_empty() && said.missed.is_empty() && said.compared > 0,
        "{said:?}"
    );
}

/// One item has no neighbour: the policy does not ask the mistake that takes the next row. The
/// others are caught.
#[test]
fn one_item_at_a_time_shows_all_but_a_neighbours_row() {
    let said = said(Wrong::Nothing, 1);
    assert!(said.faults.is_empty() && said.missed.is_empty(), "{said:?}");
    assert!(
        !said.caught.iter().any(|x| x.contains("next-row")),
        "{:?}",
        said.caught
    );
    assert!(
        said.caught.iter().any(|x| x.contains("last-term-left-out")),
        "{:?}",
        said.caught
    );
}

/// A write into a cache: `MOVED` numbers of 16 bits an item, as they are. Item 1 has no place
/// there.
struct Cache {
    bytes: Vec<u8>,
    /// It moves a number and not its bits, so that one below the least normal number becomes 0.
    as_numbers: bool,
}

const MOVED: usize = 256;
const NO_PLACE: usize = 1;

impl Cache {
    fn new(as_numbers: bool) -> Cache {
        let bytes = (0..4 * MOVED * ITEMS)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        Cache { bytes, as_numbers }
    }

    /// The items' numbers, and after them their places in the cache.
    fn part(cache: bool, item: usize) -> Vec<Span> {
        Host::place(2 * MOVED * (item + if cache { ITEMS } else { 0 }), MOVED)
    }
}

impl Unit for Cache {
    fn shape(&self) -> R<Shape> {
        let own = (0..ITEMS).map(|i| Cache::part(false, i)).collect();
        let to = (0..ITEMS)
            .map(|i| {
                if i == NO_PLACE {
                    vec![]
                } else {
                    Cache::part(true, i)
                }
            })
            .collect();
        Ok(Shape {
            steps: vec![],
            ports: vec![Port {
                elem: Elem::Bf16,
                shared: false,
                still: false,
                places: values::places::own(own),
                largest: None,
            }],
            outputs: vec![Out {
                of: OpArg::Input(0),
                elem: Elem::Bf16,
                places: to,
            }],
            items: ITEMS,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        for item in (0..ITEMS).filter(|i| *i != NO_PLACE) {
            let mut moved = self.bytes[range(Cache::part(false, item)[0])].to_vec();
            for x in moved.chunks_exact_mut(2).filter(|_| self.as_numbers) {
                if u16::from_le_bytes([x[0], x[1]]) & 0x7f80 == 0 {
                    x.fill(0);
                }
            }
            self.bytes[range(Cache::part(true, item)[0])].copy_from_slice(&moved);
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **A copy is held bit for bit**, the patterns that are no numbers too, over the items that have a
/// place.
#[test]
fn a_right_write_into_a_cache_passes_and_one_that_loses_small_numbers_does_not() {
    let right = check(&mut Cache::new(false)).expect("asked");
    println!("{right:?}");
    assert!(
        right.faults.is_empty() && right.missed.is_empty() && !right.caught.is_empty(),
        "{right:?}"
    );
    assert!(
        right.compared >= 1 << 16,
        "every pattern of 16 bits: {}",
        right.compared
    );
    let wrong = check(&mut Cache::new(true)).expect("asked");
    assert!(
        wrong.faults.iter().any(|f| f.contains("every-pattern")),
        "{:?}",
        wrong.faults
    );
}

/// What a collective over two GPUs does wrong, **the same on both**: they agree, so no check that
/// holds one against the other can see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alike {
    /// This GPU's part is left out: of the sum, or of the join, where its place holds zeros.
    LeftOut(usize),
    /// It is there twice: added once more, or in the other's place too.
    Twice(usize),
    /// GPU 1's part one number on in the sum; in the join each part at the other's place.
    Elsewhere,
}

/// Each of two GPUs has a part of every item, and each gets the sum of both, or both side by side.
struct Pair {
    gpus: [Vec<u8>; 2],
    join: bool,
    wrong: Option<Alike>,
}

const PART: usize = 64;

impl Pair {
    fn new(join: bool, wrong: Option<Alike>) -> Pair {
        let own = |g: usize| {
            (0..PART * ITEMS)
                .flat_map(move |i| Elem::Bf16.encode(((i * 37 + g * 11) % 61) as f64 / 32.0))
        };
        let gpus = [0, 1].map(|g| own(g).chain(vec![0; 4 * PART * ITEMS]).collect());
        Pair { gpus, join, wrong }
    }

    fn part(item: usize) -> Span {
        Host::place(2 * PART * item, PART)[0]
    }

    /// Item `item`'s result, after all parts.
    fn result(&self, item: usize) -> Span {
        let width = if self.join { 2 * PART } else { PART };
        Host::place(2 * (PART * ITEMS + width * item), width)[0]
    }

    /// The sum of two parts in 16 bits.
    fn sum(a: &[u8], b: &[u8]) -> Vec<u8> {
        let number = |x: &[u8], i: usize| Elem::Bf16.get(x, i).expect("a number") as f32;
        (0..PART)
            .flat_map(|i| Elem::Bf16.encode(f64::from(number(a, i) + number(b, i))))
            .collect()
    }
}

impl Unit for Pair {
    fn shape(&self) -> R<Shape> {
        let on = |gpu: usize, of: &dyn Fn(usize) -> Span| {
            (0..ITEMS).map(|i| vec![Span { gpu, ..of(i) }]).collect()
        };
        let (n, whole) = (PART as u64, |i: usize| self.result(i));
        let words = if self.join {
            vec![1, n, n]
        } else {
            vec![n, 2, 0]
        };
        let id = if self.join {
            "coral/concat"
        } else {
            "coral/add"
        };
        let port = |g| Port {
            elem: Elem::Bf16,
            shared: false,
            still: false,
            places: values::places::own(on(g, &Pair::part)),
            largest: None,
        };
        let out = |g| Out {
            of: OpArg::Body(0),
            elem: Elem::Bf16,
            places: on(g, &whole),
        };
        Ok(Shape {
            steps: vec![UnitStep {
                id: id.into(),
                words,
                args: vec![OpArg::Input(0), OpArg::Input(1)],
            }],
            ports: vec![port(0), port(1)],
            outputs: vec![out(0), out(1)],
            items: ITEMS,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of
            .iter()
            .map(|s| self.gpus[s.gpu][range(*s)].to_vec())
            .collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.gpus[at.gpu][range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        for item in 0..ITEMS {
            let sent = [0, 1].map(|g| self.gpus[g][range(Pair::part(item))].to_vec());
            let got = match (self.wrong, self.join) {
                (None, true) => sent.concat(),
                (None, false) => Pair::sum(&sent[0], &sent[1]),
                (Some(Alike::LeftOut(g)), true) => {
                    let mut left = sent;
                    left[g].fill(0);
                    left.concat()
                }
                (Some(Alike::LeftOut(g)), false) => sent[1 - g].clone(),
                (Some(Alike::Twice(g)), true) => sent[g].repeat(2),
                (Some(Alike::Twice(g)), false) => {
                    Pair::sum(&Pair::sum(&sent[0], &sent[1]), &sent[g])
                }
                (Some(Alike::Elsewhere), true) => [sent[1].clone(), sent[0].clone()].concat(),
                (Some(Alike::Elsewhere), false) => {
                    let mut on = sent[1].clone();
                    on.rotate_left(2);
                    Pair::sum(&sent[0], &on)
                }
            };
            let to = range(self.result(item));
            self.gpus
                .iter_mut()
                .for_each(|g| g[to.clone()].copy_from_slice(&got));
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **A sum and a join over two GPUs that are wrong and alike on both are told**, against the exact
/// values, on each GPU. A right one passes, with every listed mistake shown.
#[test]
fn a_collective_that_is_wrong_and_alike_on_two_gpus_is_told() {
    for join in [false, true] {
        let right = check(&mut Pair::new(join, None)).expect("asked");
        println!("join {join}: {right:?}");
        assert!(
            right.faults.is_empty() && right.missed.is_empty() && !right.caught.is_empty(),
            "{right:?}"
        );
        let wrongs = [
            Alike::LeftOut(0),
            Alike::LeftOut(1),
            Alike::Twice(0),
            Alike::Twice(1),
            Alike::Elsewhere,
        ];
        for wrong in wrongs {
            let mut pair = Pair::new(join, Some(wrong));
            let before = pair.gpus.clone();
            let said = check(&mut pair).expect("asked");
            println!("join {join}, {wrong:?}: {:?}", said.faults);
            for out in ["output 0 ", "output 1 "] {
                assert!(
                    said.faults.iter().any(|f| f.contains(out)),
                    "join {join}: {wrong:?} passes at {out}"
                );
            }
            assert!(pair.gpus == before, "{wrong:?}: what was written goes back");
        }
    }
}

/// Four routed experts of ten a row, with a shared one gated by a gate of its own. Its ports, in
/// order: rows, expert numbers, weights, the experts' gate and up in one, the shared gate, the
/// shared up, down, the shared down, the shared gate's row. The oracle stands in the kernel's
/// place.
struct Experts {
    bytes: Vec<u8>,
    shape: Shape,
    /// How many more writes to the shared gate's row reach it: with 1 the row is written and never
    /// put back, with 0 it is not even written.
    gate_writes: usize,
}

const TAKEN: usize = 4;
const OF: usize = 10;
const WIDE: usize = 32;
const NARROW: usize = 16;
const EIGHT: usize = 8;
/// The port of the shared gate's row.
const GATE_ROW: usize = 8;

impl Experts {
    fn new(gate_writes: usize) -> Experts {
        use OpArg::{Body as B, Input as I};
        let step = |id: &str, words: &[usize], args: &[OpArg]| UnitStep {
            id: id.into(),
            words: words.iter().map(|w| *w as u64).collect(),
            args: args.to_vec(),
        };
        let (e, k, h, i) = (OF, TAKEN, WIDE, NARROW);
        let steps = vec![
            step("coral/slice", &[e, 2 * i * h, 0, i * h], &[I(3)]),
            step("coral/slice", &[e, 2 * i * h, i * h, i * h], &[I(3)]),
            step(
                "coral/expert-product",
                &[e, k, h, i, 0, 0, e, 1, 0],
                &[I(0), I(1), B(0)],
            ),
            step(
                "coral/expert-product",
                &[e, k, h, i, 0, 0, e, 1, 0],
                &[I(0), I(1), B(1)],
            ),
            step("coral/gated-silu", &[k * i, 0], &[B(2), B(3)]),
            step(
                "coral/expert-product",
                &[e, k, i, h, 1, 0, e, 1, 0],
                &[B(4), I(1), I(6)],
            ),
            step("coral/expert-sum", &[k, h, 0], &[I(2), B(5)]),
            step("coral/matmul", &[1, i, h, 0], &[I(0), I(4)]),
            step("coral/matmul", &[1, i, h, 0], &[I(0), I(5)]),
            step("coral/gated-silu", &[i, 0], &[B(7), B(8)]),
            step("coral/matmul", &[1, h, i, 0], &[B(9), I(7)]),
            step("coral/matmul", &[1, 1, h, 1], &[I(0), I(8)]),
            step("coral/gated-sigmoid", &[1, h, 0], &[B(11), B(10)]),
            step("coral/add", &[h, 2, 0], &[B(6), B(12)]),
        ];
        // Each port by its format, the numbers of an item, and whether the items share them.
        let ports = [
            (Elem::Bf16, h, false),
            (Elem::I32, k, false),
            (Elem::F32, k, false),
            (Elem::Bf16, 2 * e * i * h, true),
            (Elem::Bf16, i * h, true),
            (Elem::Bf16, i * h, true),
            (Elem::Bf16, e * h * i, true),
            (Elem::Bf16, h * i, true),
            (Elem::Bf16, h, true),
        ];
        let mut bytes: Vec<u8> = vec![];
        let mut place = |elem: Elem, numbers: usize| {
            let at = Span {
                gpu: 0,
                at: BASE + bytes.len() as u64,
                bytes: (numbers * elem.bytes()) as u64,
            };
            // Each place goes on from the one before: two matrices alike would hide their exchange.
            let first = bytes.len();
            for n in 0..numbers {
                let x = if elem == Elem::I32 {
                    (n % OF) as f64
                } else {
                    (((first + n) * 53 % 97) as f64 - 48.0) / 128.0
                };
                bytes.extend(elem.encode(x));
            }
            vec![at]
        };
        let ports = ports.map(|(elem, numbers, shared)| {
            let places = (0..if shared { 1 } else { EIGHT })
                .map(|_| place(elem, numbers))
                .collect();
            Port {
                elem,
                shared,
                still: false,
                places: values::places::own(places),
                largest: None,
            }
        });
        let results = (0..EIGHT).map(|_| place(Elem::Bf16, h)).collect();
        let outputs = vec![Out {
            of: B(13),
            elem: Elem::Bf16,
            places: results,
        }];
        let shape = Shape {
            steps,
            ports: ports.into(),
            outputs,
            items: EIGHT,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        };
        Experts {
            bytes,
            shape,
            gate_writes,
        }
    }
}

impl Unit for Experts {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        let gate = self.shape.ports[GATE_ROW].places[0][0];
        if gate.at <= at.at && at.end() <= gate.end() {
            if self.gate_writes == 0 {
                return Ok(());
            }
            self.gate_writes -= 1;
        }
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        false
    }
}

/// **The experts' unit, over the few experts that its rows take**: every listed mistake shows, the
/// shared gate's row is written for the set and put back.
#[test]
fn the_experts_show_every_mistake_and_the_shared_gates_row_goes_back() {
    let mut unit = Experts::new(usize::MAX);
    let before = unit.bytes.clone();
    let said = check(&mut unit).expect("asked");
    println!("{said:#?}");
    assert!(
        said.faults.is_empty() && said.missed.is_empty() && said.caught.len() > 20,
        "{said:?}"
    );
    assert!(unit.bytes == before, "what was written goes back");
}

/// Experts whose matrices two GPUs hold in halves, by a unit that chooses the experts itself: no
/// input says which it takes, so it is judged over those that it stored. Its kernel is the oracle
/// over the bytes as they stand at each launch.
struct Halves {
    bytes: Vec<u8>,
    shape: Shape,
    /// Whether the kernel leaves the experts that it chose unwritten.
    leaves: bool,
    /// Whether the kernel takes another expert at every second item where one has all the weight:
    /// which others are taken beside it is no matter there.
    others: bool,
    /// How many items stored another choice than one that holds the same row in the same launch.
    apart: usize,
}

/// The port of its scores.
const SCORES: usize = 12;

impl Halves {
    fn new() -> Halves {
        use OpArg::{Body as B, Input as I};
        let (e, k, h, half) = (OF, TAKEN, WIDE, NARROW / 2);
        let one = half * h;
        // By GPU: the row, gate and up of all experts, the shared one's gate and up, both downs;
        // after them the scores and the row of the shared gate.
        let [x, both, gate, up, down, last] = [0, 2, 4, 6, 8, 10];
        let (scores, share) = (SCORES, 13);
        let mut steps: Vec<UnitStep> = vec![];
        let mut step = |id: &str, words: &[usize], args: &[OpArg]| {
            steps.push(UnitStep {
                id: id.into(),
                words: words.iter().map(|w| *w as u64).collect(),
                args: args.to_vec(),
            });
            B(steps.len() - 1)
        };
        let ids = step("coral/expert-choice", &[e, k, 0, 1, 1], &[I(scores)]);
        let weights = step(
            "coral/expert-weights",
            &[e, k, 0, 1, 1, 1, 1],
            &[I(scores), ids],
        );
        let routed = [0, 1].map(|q| {
            let gates = step("coral/slice", &[e, 2 * one, 0, one], &[I(both + q)]);
            let ups = step("coral/slice", &[e, 2 * one, one, one], &[I(both + q)]);
            let product = [gates, ups].map(|m| {
                step(
                    "coral/expert-product",
                    &[e, k, h, half, 0, 0, e, 1, 0],
                    &[I(x + q), ids, m],
                )
            });
            let inner = step("coral/gated-silu", &[k * half, 0], &product);
            step(
                "coral/expert-product",
                &[e, k, half, h, 1, 0, e, 1, 0],
                &[inner, ids, I(down + q)],
            )
        });
        let each = step("coral/add", &[k * h, 2, 0], &routed);
        let routed = step("coral/expert-sum", &[k, h, 0], &[weights, each]);
        let shared = [0, 1].map(|q| {
            let product =
                [gate, up].map(|m| step("coral/matmul", &[1, half, h, 0], &[I(x + q), I(m + q)]));
            let inner = step("coral/gated-silu", &[half, 0], &product);
            step("coral/matmul", &[1, h, half, 0], &[inner, I(last + q)])
        });
        let shared = step("coral/add", &[h, 2, 0], &shared);
        let logit = step("coral/matmul", &[1, 1, h, 1], &[I(x), I(share)]);
        let gated = step("coral/gated-sigmoid", &[1, h, 0], &[logit, shared]);
        let sum = step("coral/add", &[h, 2, 0], &[routed, gated]);
        let mut bytes: Vec<u8> = vec![];
        let mut place = |elem: Elem, numbers: usize| {
            let at = Span {
                gpu: 0,
                at: BASE + bytes.len() as u64,
                bytes: (numbers * elem.bytes()) as u64,
            };
            let first = bytes.len();
            let x = |n: usize| {
                if elem == Elem::I32 {
                    0.0
                } else {
                    (((first + n) * 53 % 97) as f64 - 48.0) / 128.0
                }
            };
            bytes.extend((0..numbers).flat_map(|n| elem.encode(x(n))));
            vec![at]
        };
        let of = [
            (h, false),
            (2 * e * one, true),
            (one, true),
            (one, true),
            (e * one, true),
            (one, true),
        ];
        let of = of
            .into_iter()
            .flat_map(|x| [x, x])
            .chain([(e, false), (h, true)]);
        let ports = of.map(|(numbers, shared)| {
            let places = (0..if shared { 1 } else { EIGHT })
                .map(|_| place(Elem::Bf16, numbers))
                .collect();
            Port {
                elem: Elem::Bf16,
                shared,
                still: false,
                places: values::places::own(places),
                largest: None,
            }
        });
        let ports = ports.collect();
        // What was chosen goes out too: else nobody could say by which experts the sum is to be
        // judged.
        let mut out = |of, elem, numbers| Out {
            of,
            elem,
            places: (0..EIGHT).map(|_| place(elem, numbers)).collect(),
        };
        let outputs = vec![out(ids, Elem::I32, k), out(sum, Elem::Bf16, h)];
        let shape = Shape {
            steps,
            ports,
            outputs,
            items: EIGHT,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        };
        Halves {
            bytes,
            shape,
            leaves: false,
            others: false,
            apart: 0,
        }
    }

    /// The scores by which the kernel takes the experts of item `item`.
    fn scores(&self, item: usize, scores: &mut [f64]) {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        if self.others && item % 2 == 1 && scores[order[0]] - scores[order[1]] > 30.0 {
            scores[order[OF - 1]] = scores[order[1]] + 2.0;
        }
    }
}

impl Unit for Halves {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        let outputs: Vec<UnitOutput> = self
            .shape
            .outputs
            .iter()
            .map(|o| UnitOutput {
                of: o.of,
                elem: o.elem,
            })
            .collect();
        let mut seen = vec![];
        for item in 0..EIGHT {
            let port = |p: &Port| {
                p.elem
                    .values(&self.bytes[range(p.places[if p.shared { 0 } else { item }][0])])
            };
            let mut numbers: Vec<Vec<f64>> = self.shape.ports.iter().map(port).collect();
            let row = [numbers[0].clone(), numbers[SCORES].clone()];
            self.scores(item, &mut numbers[SCORES]);
            let numbers: Vec<&[f64]> = numbers.iter().map(Vec::as_slice).collect();
            let made = kernel(
                &self.shape.steps,
                &outputs,
                &[UnitInputs::of_tensors(&numbers)],
                Hidden::Rounded,
                None,
            )?;
            let chosen = made[0].0[0].clone();
            let same = seen.iter().find(|(of, _)| *of == row);
            self.apart += usize::from(same.is_some_and(|(_, of)| *of != chosen));
            seen.push((row, chosen));
            let made = self
                .shape
                .outputs
                .iter()
                .zip(made.into_iter().flat_map(|x| x.0));
            for (out, bytes) in made.skip(usize::from(self.leaves)) {
                self.bytes[range(out.places[item][0])].copy_from_slice(&bytes.0.into_vec());
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **An output of whole numbers that the judge goes by may hold no legal one before the run**: the
/// check lays -1 into each output that no input lies in, and -1 is no expert. The unit is asked all
/// the same, and one that left that output so has a fault or no answer.
#[test]
fn what_was_chosen_may_stand_unwritten_before_the_run() {
    let said = check(&mut Halves::new()).expect("asked");
    assert!(
        said.caught
            .iter()
            .any(|x| x.starts_with("output 0 not written")),
        "{:?}",
        said.caught
    );
    let mut left = Halves::new();
    left.leaves = true;
    let why = check(&mut left);
    assert!(
        why.as_ref().map_or(true, |said| !said.faults.is_empty()),
        "{:?}",
        why.map(|x| x.caught)
    );
}

/// **The experts that a unit chose are those that it is judged by**: every listed mistake shows, of
/// the choice too, and what was written goes back.
#[test]
fn experts_that_a_unit_chooses_show_every_mistake() {
    let mut unit = Halves::new();
    let before = unit.bytes.clone();
    let said = check(&mut unit).expect("asked");
    println!("{said:#?}");
    assert!(
        said.faults.is_empty() && said.missed.is_empty(),
        "{:?} {:?}",
        said.faults,
        said.missed
    );
    for name in ["expert-choice", "expert-product next-experts-matrix"] {
        assert!(
            said.caught.iter().any(|x| x.contains(name)),
            "{name}: {:?}",
            said.caught
        );
    }
    assert!(unit.bytes == before, "what was written goes back");
}

/// **An item that holds a row once more may take other experts, where the scores leave that open**,
/// and is judged by its own.
#[test]
fn two_items_with_one_row_may_choose_apart() {
    let mut unit = Halves::new();
    unit.others = true;
    let said = check(&mut unit).expect("asked");
    assert!(unit.apart > 0, "no launch had such a pair");
    assert!(said.faults.is_empty(), "{:?}", said.faults);
}

/// **What is cut once for all launches is cut again where a set writes a shared port**: the shared
/// gate's row, which the rows need and which goes back. A right kernel goes by the row that stands
/// there, and else would be held against another.
#[test]
fn a_shared_port_that_a_set_writes_reaches_the_judge() {
    let mut unit = Halves::new();
    let before = unit.bytes.clone();
    let said = check(&mut unit).expect("asked");
    assert!(
        said.faults.is_empty() && said.compared > 0,
        "{:?}",
        said.faults
    );
    assert!(unit.bytes == before, "the gate's row goes back");
}

/// A latent attention after the two slices of its query, for one row of each of some requests, by
/// the places that each sees. The kernel is the oracle over the bytes as they stand.
struct Windows {
    bytes: Vec<u8>,
    shape: Shape,
    /// Whether the kernel takes the first request's length, the longest, for each row.
    longest: bool,
}

/// The places that each of two requests sees.
const SEEN: [usize; 2] = [129, 128];
/// The attention's heads, and a head's numbers without position and with it, a latent's, a value's.
const SPLIT: [usize; 5] = [2, 8, 4, 16, 8];

impl Windows {
    fn new(longest: bool, seen: &[usize]) -> Windows {
        let [heads, nope, rope, latent, value] = SPLIT;
        let step = |id: &str, words: &[usize], args: Vec<OpArg>| UnitStep {
            id: id.into(),
            words: words.iter().map(|w| *w as u64).collect(),
            args,
        };
        let slice = |from, count| {
            step(
                "coral/slice",
                &[heads, nope + rope, from, count],
                vec![OpArg::Input(0)],
            )
        };
        let args = [
            OpArg::Body(0),
            OpArg::Body(1),
            OpArg::Input(1),
            OpArg::Input(2),
            OpArg::Input(3),
        ];
        let attend = step(
            "coral/mla-attend-latent",
            &[1, heads, nope, rope, latent, value, 2, 1, 0],
            args.to_vec(),
        );
        let mut bytes: Vec<u8> = vec![];
        // Each window has room for the longest. What lies after a shorter one points the way that
        // the made queries point, and four times as far as the newest place's key: a kernel that
        // reads it gives it all the weight. Of numbers like the window's own one place in 129 would
        // change a result by less than the rule allows.
        let mut place = |numbers: usize, room: usize| {
            let at = Span {
                gpu: 0,
                at: BASE + bytes.len() as u64,
                bytes: 2 * numbers as u64,
            };
            let first = bytes.len();
            let x = |n: usize| {
                if n < numbers {
                    (((first + n) * 53 % 97) as f64 - 48.0) / 64.0
                } else {
                    3.0
                }
            };
            bytes.extend((0..room).flat_map(|n| Elem::Bf16.encode(x(n))));
            vec![at]
        };
        let mut port = |shared: bool, width: usize, of: &[usize]| Port {
            elem: Elem::Bf16,
            shared,
            still: false,
            places: values::places::own(
                of.iter()
                    .map(|n| place(n * width, of.iter().max().expect("a request") * width))
                    .collect(),
            ),
            largest: None,
        };
        let ports = vec![
            port(false, heads * (nope + rope), &vec![1; seen.len()]),
            port(true, heads * (nope + value) * latent, &[1]),
            port(false, latent, seen),
            port(false, rope, seen),
        ];
        let results = seen
            .iter()
            .map(|_| place(heads * value, heads * value))
            .collect();
        let shape = Shape {
            steps: vec![slice(0, nope), slice(nope, rope), attend],
            ports,
            outputs: vec![Out {
                of: OpArg::Body(2),
                elem: Elem::Bf16,
                places: results,
            }],
            items: seen.len(),
            requests: (0..seen.len()).collect(),
            carried: None,
            absent: vec![],
            target: String::new(),
        };
        Windows {
            bytes,
            shape,
            longest,
        }
    }
}

impl Unit for Windows {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        let [.., rope, latent, _] = SPLIT;
        for item in 0..self.shape.items {
            let port = |p: &Port| {
                let mut at = p.places[if p.shared { 0 } else { item }][0];
                if self.longest && !p.shared {
                    at.bytes = p.places[0][0].bytes;
                }
                p.elem.values(&self.bytes[range(at)])
            };
            let numbers: Vec<Vec<f64>> = self.shape.ports.iter().map(port).collect();
            let sizes = [numbers[0].len(), numbers[1].len(), latent, rope];
            let term = |values| Term {
                values,
                bounds: &[],
            };
            let members = numbers
                .iter()
                .zip(sizes)
                .map(|(x, size)| Members(x.chunks(size).map(term).collect()));
            let inputs = UnitInputs(members.collect());
            let outputs = [UnitOutput {
                of: OpArg::Body(2),
                elem: Elem::Bf16,
            }];
            let made = kernel(
                &self.shape.steps,
                &outputs,
                &[inputs],
                Hidden::Rounded,
                None,
            )?;
            for bytes in made.into_iter().flat_map(|x| x.0) {
                self.bytes[range(self.shape.outputs[0].places[item][0])]
                    .copy_from_slice(&bytes.0.into_vec());
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **A step whose requests see other numbers of places is asked at each of them**: a right kernel
/// passes, and one that takes the longest length for every row is told at the shorter request.
#[test]
fn a_window_shorter_than_the_first_ones_is_asked() {
    let said = check(&mut Windows::new(false, &SEEN)).expect("asked");
    let left: Vec<_> = said
        .left_out
        .iter()
        .filter(|x| x.contains("attend-latent"))
        .collect();
    assert!(
        said.faults.is_empty() && left.is_empty(),
        "{:?}; {left:?}",
        said.faults
    );
    assert!(
        said.caught
            .iter()
            .any(|x| x.starts_with("coral/mla-attend-latent ")),
        "{:?}",
        said.caught
    );
    let wrong = check(&mut Windows::new(true, &SEEN)).expect("asked");
    let told = |of: &str| wrong.faults.iter().any(|f| f.contains(of));
    assert!(
        told("request 1's last row") && !told("request 0's last row"),
        "{:?}",
        wrong.faults
    );
}

/// **In a unit of several operators too a mistake that changes nothing over one key is idle
/// there**: those of the attention, whose rows come whole through the two slices of its query, and
/// of the slices that they come through. Over 40 keys each is refused. Planted: the same step
/// without the word that a row came, as where it did not reach the ports whole: the mistake is
/// missed as before.
#[test]
fn a_mistake_that_changes_nothing_over_one_key_is_idle_after_slices() {
    let named = |x: &[String]| -> BTreeSet<String> {
        x.iter()
            .map(|x| x.split(": ").next().unwrap_or(x).into())
            .collect()
    };
    let one = check(&mut Windows::new(false, &[1])).expect("asked");
    println!("one key: {one:#?}");
    assert!(
        one.faults.is_empty() && one.missed.is_empty(),
        "{:?}",
        one.missed
    );
    let idle = named(&one.idle);
    for name in [
        "coral/mla-attend-latent scaled-by-the-part-without-position at step 2",
        "coral/slice one-column-off at step 0",
    ] {
        assert!(idle.contains(name), "{name}: {idle:?}");
    }
    let many = check(&mut Windows::new(false, &[40])).expect("asked");
    println!(
        "over 40 keys missed: {:?}, idle: {:?}, open: {:?}",
        many.missed, many.idle, many.open
    );
    assert!(
        many.faults.is_empty() && many.idle.is_empty(),
        "{:?} {:?}",
        many.faults,
        many.idle
    );
    assert!(named(&many.caught).is_superset(&idle), "{:?}", many.caught);

    let shape = Windows::new(false, &[1]).shape;
    let all = coral_oracle::fused::mistakes(&shape.steps, 1).expect("the lists");
    let said = |brought: &[(usize, Option<&'static str>)]| {
        let unmoved = all.iter().map(|(step, m)| (*step, m.name)).collect();
        let reached = Reached {
            unmoved,
            brought: brought.iter().copied().collect(),
            ..Reached::default()
        };
        let planted = all.iter().map(|(step, m)| (*step, *m, None)).collect();
        values::summed(&shape, Said::default(), (planted, vec![]), &reached)
    };
    assert_eq!(
        said(&[]).missed.len(),
        all.len(),
        "no row came for any of them"
    );
    // The row of one step says nothing of another one's mistakes, though they have one name.
    let own = said(&[(0, None), (2, Some("latents-turned"))]);
    assert!(named(&own.idle).iter().all(
        |x| x.ends_with("at step 0") || x == "coral/mla-attend-latent latents-turned at step 2"
    ));
    assert!(
        named(&own.missed).contains("coral/slice one-column-off at step 1"),
        "{own:?}"
    );
}

/// **A kernel that takes the next row's numbers is asked of the rows that have a next one**: where
/// such a row sees one key alone, the result is that key's value whatever the query is, so the
/// mistake is idle there and has to be caught in another run. The last row of a launch has no next
/// one, and says nothing of it either way.
#[test]
fn a_neighbours_numbers_that_change_nothing_over_one_key_are_idle() {
    let slices = [
        "coral/slice next-items-row at step 0",
        "coral/slice next-items-row at step 1",
    ];
    let of = |x: &[String], name: &str| x.iter().any(|x| x.split(": ").next() == Some(name));
    let said = |seen: &[usize]| {
        let said = check(&mut Windows::new(false, seen)).expect("asked");
        assert!(said.faults.is_empty(), "{seen:?}: {:?}", said.faults);
        said
    };
    // The first request alone has a row beside it. Over its one key the query says nothing,
    // whoever's it is.
    let one = said(&[1, 129]);
    for name in slices {
        assert!(
            of(&one.idle, name) && !of(&one.missed, name),
            "{name}: {one:#?}"
        );
        let line = one
            .idle
            .iter()
            .find(|x| x.starts_with(name))
            .expect("its line");
        assert!(
            line.ends_with("in every row that has another one beside it"),
            "{line}"
        );
    }
    // Over more keys it is refused, and no silence of the last row makes it idle.
    for seen in [[129, 128], [129, 1]] {
        let many = said(&seen);
        assert!(
            slices
                .iter()
                .all(|name| of(&many.caught, name) && !of(&many.idle, name)),
            "{seen:?}: {many:#?}"
        );
    }
    // Over two keys it moves the result, and is no idle one whether a row refuses it or not.
    let two = said(&[2, 129]);
    assert!(slices.iter().all(|name| !of(&two.idle, name)), "{two:#?}");
    // One request with one key and one with more: a single row that it moves is enough.
    let three = said(&[1, 129, 128]);
    assert!(
        slices.iter().all(|name| !of(&three.idle, name)),
        "{three:#?}"
    );
}

/// **What is not put back ends the run**, since no later unit finds what the step left; and so does
/// a launch that fails. A port that cannot be written leaves the unit without an answer.
#[test]
fn a_shared_port_that_stays_written_and_a_failed_launch_end_the_run() {
    let why = check(&mut Experts::new(1)).expect_err("the gate's row stays");
    assert!(
        matches!(&why, Stop::Broken(why) if why.contains("a shared port is not put back")),
        "{why:?}"
    );
    let why = check(&mut Experts::new(0)).expect_err("the gate's row is not written");
    assert!(
        matches!(&why, Stop::NotAsked(why) if why.contains("other bytes stand there")),
        "{why:?}"
    );
    let why = check(&mut Host::new(Wrong::NoLaunch, ITEMS)).expect_err("no launch");
    assert!(
        matches!(&why, Stop::Broken(why) if why.contains("a launch failed: error 1")),
        "{why:?}"
    );
}

/// [`Host`] whose launches fail from the second one on.
struct Later(Host, usize);

impl Unit for Later {
    fn shape(&self) -> R<Shape> {
        self.0.shape()
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        self.1 += 1;
        if self.1 > 1 {
            return Err("error 1".into());
        }
        self.0.run()
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **A fault that was found before a launch failed is told with it**: the run ends there, and else
/// nobody would hear of it.
#[test]
fn a_fault_before_a_failed_launch_is_told() {
    let why = check(&mut Later(Host::new(Wrong::NextRow, ITEMS), 0))
        .expect_err("the second launch fails");
    let told = |why: &str| {
        why.starts_with("a launch failed: error 1; ")
            && why.contains("found before it, the first: ")
    };
    assert!(matches!(&why, Stop::Broken(why) if told(why)), "{why:?}");
}

/// **A lookup in a unit that keeps a state is an open question by its number**: the check of such a
/// unit goes over no table.
#[test]
fn a_lookup_in_a_layer_is_named() {
    let step = |id: &str, words: Vec<u64>, args| UnitStep {
        id: id.into(),
        words,
        args,
    };
    let steps = [
        step("coral/slice", vec![1, 8, 0, 4], vec![OpArg::Input(0)]),
        step(
            "coral/lookup",
            vec![1, 16, 4],
            vec![OpArg::Input(1), OpArg::Input(2)],
        ),
    ];
    let nodes: Vec<_> = steps.iter().map(|s| s.node().expect("words")).collect();
    let open = lookups_of_a_layer(&nodes);
    assert!(
        open.len() == 1 && open[0].starts_with("each row of a table: the lookup 1 has no pass: "),
        "{open:?}"
    );
}

/// **Numbers of the step alone are no answer**: where no written row reaches the unit, the question
/// stays open by name, though the step's own numbers show each mistake.
#[test]
fn a_unit_that_no_row_reaches_stays_open() {
    let mut h = Host::new(Wrong::Nothing, ITEMS);
    h.still = true;
    let said = check(&mut h).expect("asked");
    assert!(
        said.faults.is_empty() && said.compared > 0 && !said.left_out.is_empty(),
        "{said:?}"
    );
    assert!(
        said.open
            .iter()
            .any(|o| o.starts_with("rows made for the mistakes: ")),
        "{said:?}"
    );
    let said = self::said(Wrong::Nothing, ITEMS);
    assert!(said.open.is_empty(), "{:?}", said.open);
}

/// **One mistake without its row**: where the rows that are there for a mistake do not reach the
/// unit and no other one shows it, it is not asked, by its name, and the others stay caught. The
/// rows of a product cannot be split so, so the shared part of the answer is asked by itself.
#[test]
fn a_mistake_whose_row_is_left_out_is_not_asked_by_its_name() {
    let shape = Host::new(Wrong::Nothing, ITEMS).shape().expect("a shape");
    let all = coral_oracle::fused::mistakes(&shape.steps, ITEMS as u64).expect("a list");
    let last = "last-term-left-out";
    let said = |unreached: &[&'static str], ran: &[&'static str]| {
        let by = |name: &str| (name != last).then(|| "plain".to_string());
        let planted = all.iter().map(|(j, m)| (*j, *m, by(m.name))).collect();
        let reached = Reached {
            left_out: unreached.to_vec(),
            ran: ran.iter().copied().collect(),
            ..Reached::default()
        };
        values::summed(
            &shape,
            Said::default(),
            (planted, vec![Some("plain".into())]),
            &reached,
        )
    };
    let left = said(&[last], &[]);
    assert!(
        left.missed.is_empty() && left.open.len() == 1 && left.open[0].contains(last),
        "{left:?}"
    );
    // Another row that is there for it was judged and lets it pass: that is a miss.
    let miss = said(&[last], &[last]);
    assert!(
        miss.open.is_empty() && miss.missed.len() == 1 && miss.missed[0].contains(last),
        "{miss:?}"
    );
    let passed = said(&[], &[]);
    assert!(
        passed.open.is_empty() && passed.missed.len() == 1 && passed.missed[0].contains(last),
        "{passed:?}"
    );
}

/// **Made weights in the place of zeros**, as on a fake card: no two matrices of them are alike, so
/// an exchange of gate and up shows in the shared expert too, and the zeros go back.
#[test]
fn weights_of_zeros_are_replaced_by_others_at_each_port() {
    let mut unit = Experts::new(usize::MAX);
    for port in unit.shape.ports.iter().filter(|p| p.shared) {
        unit.bytes[range(port.places[0][0])].fill(0);
    }
    let before = unit.bytes.clone();
    let said = check(&mut unit).expect("asked");
    assert!(
        said.faults.is_empty() && said.missed.is_empty() && said.open.is_empty(),
        "{said:#?}"
    );
    assert!(unit.bytes == before, "the zeros go back");
}

/// **A row that does not reach the unit is no silence**: it stays open by its own name, also where
/// another row shows its mistakes; rows of patterns alone are left out for good where the unit
/// computes.
#[test]
fn a_row_left_out_leaves_a_question_open() {
    let (mut said, mut reached) = (Said::default(), Reached::default());
    row_left_out(
        &mut said,
        &mut reached,
        &InputCase::one("a", &["relu"], vec![]),
        "why",
    );
    assert!(
        reached.left_out == ["relu"]
            && said.open == ["the row a: why"]
            && said.left_out == ["a: why"],
        "{said:?}"
    );
    let mut said = Said::default();
    rows_not_made(
        &mut said,
        vec!["1 coral/slice: rows of patterns, in a unit that computes".into()],
    );
    assert!(said.open.is_empty() && said.left_out.len() == 1, "{said:?}");
    let others = [
        "2 coral/x every-pattern: operator 0 of the unit computes it",
        "first-input: opens the shared gate",
    ];
    rows_not_made(&mut said, others.map(String::from).into());
    assert!(
        said.open == others.map(|x| format!("the row {x}")) && said.left_out.len() == 3,
        "{said:?}"
    );
}

/// **A mistake that rounding hides is not shown**, nor one that shows by rounding alone. Without
/// hidden steps there is one way. Load that finds no item is a question.
#[test]
fn a_mistake_that_shows_in_one_way_alone_is_not_shown() {
    let by = |hides, kept: bool, rounded: bool| {
        let one = |hidden| {
            if matches!(hidden, Hidden::Kept) {
                kept
            } else {
                rounded
            }
        };
        in_each_way(hides, 2, &mut |hidden| Ok(vec![one(hidden), false])).expect("two answers")
    };
    assert_eq!(
        [
            by(true, true, true)[0],
            by(true, true, false)[0],
            by(true, false, true)[0]
        ],
        [true, false, false]
    );
    assert_eq!(
        [
            by(false, true, false)[0],
            by(false, false, true)[0],
            by(true, true, true)[1]
        ],
        [true, false, false]
    );
    assert!(in_each_way(false, 2, &mut |_| Ok(vec![true])).is_err());
    assert_eq!(
        load_left_out(3, 2),
        Some("load beside the rows: 2 of 3 found an item".into())
    );
    assert_eq!(load_left_out(2, 2), None);
}

/// **Two ways are asked only where a step that computes is hidden**: two products that are both
/// stored have none, nor has a slice between a port and an output; the first of two products after
/// one another is one, and so is a product that is stored by way of a sum alone.
#[test]
fn a_step_is_hidden_where_it_computes_and_no_output_holds_it() {
    use OpArg::{Body as B, Input as I};
    let step = |id: &str, words: &[u64], args: &[OpArg]| {
        UnitStep {
            id: id.into(),
            words: words.to_vec(),
            args: args.to_vec(),
        }
        .node()
        .expect("a node")
    };
    let product = |x: OpArg, w: usize| step("coral/matmul", &[1, 8, 8, 0], &[x, I(w)]);
    let says = |nodes: &[OpNode], stored: &[usize]| {
        let outputs: Vec<_> = stored
            .iter()
            .map(|j| UnitOutput {
                of: B(*j),
                elem: Elem::Bf16,
            })
            .collect();
        hides(nodes, &outputs)
    };
    let two = [product(I(0), 1), product(I(0), 2)];
    assert_eq!([says(&two, &[0, 1]), says(&two, &[1])], [false, true]);
    let after = [product(I(0), 1), product(B(0), 2)];
    assert_eq!([says(&after, &[0, 1]), says(&after, &[1])], [false, true]);
    let sliced = [
        step("coral/slice", &[1, 16, 0, 8], &[I(0)]),
        product(B(0), 1),
    ];
    assert_eq!(
        [says(&sliced, &[1]), says(&sliced[..1], &[0])],
        [false, false]
    );
    let summed = [
        product(I(0), 1),
        step("coral/add", &[8, 2, 0], &[B(0), I(2)]),
    ];
    assert!(says(&summed, &[1]));
}

/// A wrong scale: each number `N / 10` units of bf16 too large, for results between 1 and 2.
fn too_large<const N: u32>(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    Ok(items
        .right()
        .iter()
        .map(|x| x + f64::from(N) / 1280.0)
        .collect())
}

/// **A mistake in a hidden step that rounding takes back is not told as caught**: six fifths of a
/// number is hidden and nearly all of it is taken away again, so what is stored is the hidden
/// step's error alone. Over 16 numbers, whose six fifths lie anywhere between two of bf16, and
/// mistakes of 0.1 to 1.9 units, there are some that a kernel shows that keeps the step, and one
/// that rounds it does not. The check says nothing of those, and names the row for one that shows
/// both ways.
#[test]
fn a_mistake_that_rounding_takes_back_in_a_hidden_step_is_not_caught() {
    use OpArg::{Body as B, Input as I};
    static ALL: [Mistake; 10] = [
        Mistake {
            name: "one",
            wrong: too_large::<1>,
        },
        Mistake {
            name: "three",
            wrong: too_large::<3>,
        },
        Mistake {
            name: "five",
            wrong: too_large::<5>,
        },
        Mistake {
            name: "seven",
            wrong: too_large::<7>,
        },
        Mistake {
            name: "nine",
            wrong: too_large::<9>,
        },
        Mistake {
            name: "eleven",
            wrong: too_large::<11>,
        },
        Mistake {
            name: "thirteen",
            wrong: too_large::<13>,
        },
        Mistake {
            name: "fifteen",
            wrong: too_large::<15>,
        },
        Mistake {
            name: "seventeen",
            wrong: too_large::<17>,
        },
        Mistake {
            name: "nineteen",
            wrong: too_large::<19>,
        },
    ];
    let step = |id: &str, words: &[u64], args: &[OpArg]| UnitStep {
        id: id.into(),
        words: words.to_vec(),
        args: args.to_vec(),
    };
    let steps = [
        step("coral/scale", &[1, 6, 5, 0], &[I(0)]),
        step("coral/add", &[1, 2, 0], &[B(0), I(1)]),
    ];
    let nodes: Vec<OpNode> = steps.iter().map(|s| s.node().expect("a node")).collect();
    let outputs = [UnitOutput {
        of: B(1),
        elem: Elem::Bf16,
    }];
    let asked = [Asked {
        item: 0,
        row: "the row",
        one_of: &[],
        shows: &[],
        brings: &[],
        next: None,
    }];
    // By whether a kernel that keeps the step shows the mistake, and whether one that rounds it
    // does.
    let mut seen = [[0; 2]; 2];
    for k in 0..16 {
        let x = [1.0 + f64::from(k) / 128.0];
        let y = [-Elem::Bf16.round(1.2 * x[0])];
        let inputs = [UnitInputs::of_tensors(&[&x, &y])];
        let refused = |hidden: Hidden, wrong: Option<(usize, &Mistake)>| -> bool {
            let made = kernel(&steps, &outputs, &inputs, hidden, wrong).expect("a kernel");
            !judge(&nodes, &outputs, &items_of(&inputs, &made)).expect("judged")[0].right()
        };
        assert!(
            !refused(Hidden::Kept, None) && !refused(Hidden::Rounded, None),
            "a right kernel, {x:?}"
        );
        let once = UnitOverInputs::of(&steps, &outputs, &inputs).expect("the unit");
        for m in &ALL {
            let [kept, rounded] =
                [Hidden::Kept, Hidden::Rounded].map(|hidden| refused(hidden, Some((0, m))));
            let mut planted = [(0, m, None)];
            let form = Form {
                steps: &steps,
                nodes: &nodes,
                inputs: &inputs,
                outputs: &outputs,
            };
            plant(
                &mut planted,
                &[],
                (&asked, 1, &BTreeSet::new()),
                form,
                (&once, None, values::Work::default()),
            )
            .expect("asked");
            assert_eq!(planted[0].2.is_some(), kept && rounded, "{x:?} {}", m.name);
            seen[usize::from(kept)][usize::from(rounded)] += 1;
        }
    }
    println!("shown by neither, the rounding one alone, the keeping one alone, both: {seen:?}");
    assert!(seen[1][0] > 0 && seen[1][1] > 0, "{seen:?}");
}

/// **A made matrix has numbers of a checkpoint's size**, whose root mean square is about 0.01 in
/// the served models; and two of them differ.
#[test]
fn made_matrices_are_as_small_as_a_checkpoints() {
    let two = [BASE, BASE + (1 << 18)].map(|at| {
        vec![Span {
            gpu: 0,
            at,
            bytes: 1 << 18,
        }]
    });
    let homes = Homes::of(two.iter());
    let at = |at: u64| {
        made(
            Elem::Bf16,
            &[Span {
                gpu: 0,
                at,
                bytes: 1 << 18,
            }],
            &homes,
        )
        .expect("a place")
    };
    let x = Elem::Bf16.values(&at(BASE));
    let rms = (x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64).sqrt();
    assert!((0.007..0.013).contains(&rms), "{rms}");
    assert!(at(BASE) != at(BASE + (1 << 18)));
}

/// **A made matrix is the same in each run, wherever the memory lies**: here all of it a page
/// further on, and the second buffer apart from the first or touching it. What two ports share has
/// the same numbers from both, and two buffers begin elsewhere.
#[test]
fn made_matrices_do_not_go_by_an_address() {
    const N: u64 = 1 << 12;
    let of = |first: u64, second: u64, elem: Elem| {
        let span = |at: u64, bytes: u64| vec![Span { gpu: 0, at, bytes }];
        // The third port has the later half of the first one's buffer.
        let ports = [span(first, 2 * N), span(second, 2 * N), span(first + N, N)];
        let homes = Homes::of(ports.iter());
        ports.map(|of| made(elem, &of, &homes).expect("a place"))
    };
    for elem in [Elem::Bf16, Elem::F32] {
        let all = of(BASE, BASE + 8 * N, elem);
        assert_eq!(
            all,
            of(BASE + 4096 + 6, BASE + 4096 + 6 + 2 * N, elem),
            "elsewhere, and touching"
        );
        assert_eq!(all, of(BASE + 8 * N, BASE, elem), "the other one in front");
        assert_ne!(all[0], all[1], "two buffers alike");
    }
    let bf16 = of(BASE, BASE + 8 * N, Elem::Bf16);
    assert_eq!(
        bf16[0][N as usize..],
        bf16[2][..],
        "one memory with two sets of numbers"
    );
}

/// **Rows of the step alone are no answer, whatever a launch wrote**: that a made row refuses an
/// output that nobody wrote says nothing of a mistake.
#[test]
fn an_output_that_was_written_is_no_made_row_that_shows_a_mistake() {
    let shape = Host::new(Wrong::Nothing, ITEMS).shape().expect("a shape");
    let all = coral_oracle::fused::mistakes(&shape.steps, ITEMS as u64).expect("a list");
    let planted = all
        .iter()
        .map(|(j, m)| (*j, *m, Some(OWN.to_string())))
        .collect();
    let said = values::summed(
        &shape,
        Said::default(),
        (planted, vec![Some("plain".into())]),
        &Reached::default(),
    );
    assert!(
        said.open
            .iter()
            .any(|o| o.starts_with("rows made for the mistakes: ")),
        "{said:?}"
    );
}

/// **A neighbour is the row that lies beside it**: none over a gap, none after the last item, and
/// the first row again where the item after holds it once more.
#[test]
fn a_neighbour_lies_beside_it() {
    assert_eq!(
        neighbours(&[0, 1, 2, 7, 8], &[]),
        [Some(1), Some(2), None, Some(4), None]
    );
    assert_eq!(neighbours(&[0, 1], &[(2, 0), (3, 1)]), [Some(1), Some(0)]);
    assert_eq!(ranges_of([0, 1, 2, 7, 9, 10]), "0 to 2, 7, 9 to 10");
    let mut said = Said::default();
    // One name for all outputs: the one that is whole does not close the other's question.
    in_place(&mut said, vec![(0, vec![3, 4]), (1, vec![])]);
    assert!(
        said.caught.is_empty() && said.open.len() == 1 && said.open[0].contains("the items 3 to 4"),
        "{said:?}"
    );
    let mut said = Said::default();
    in_place(&mut said, vec![(0, vec![]), (1, vec![])]);
    assert!(said.open.is_empty() && said.caught.len() == 1, "{said:?}");
    assert!(
        said.caught[0].starts_with("outputs in place: the outputs 0 to 1 "),
        "{said:?}"
    );
    in_place(&mut said, vec![]);
    assert!(
        said.caught.len() == 1,
        "a unit without such an output says nothing: {said:?}"
    );
}

/// **A bound under a guard is one for the numbers that are made**, as they are allowed then at each
/// item. One of 0 says nothing of the items without the guard: no made number goes there.
#[test]
fn a_bound_under_a_guard_holds_for_made_numbers_unless_it_is_zero() {
    assert_eq!(bound(&[(900, true)]), (Some(900), false));
    assert_eq!(bound(&[(900, true), (1000, false)]), (Some(900), false));
    assert_eq!(bound(&[(0, true), (900, false)]), (Some(900), true));
    assert_eq!(bound(&[(0, true)]), (None, true));
    assert_eq!(bound(&[(0, false)]), (Some(0), false));
    assert_eq!(bound(&[]), (None, false));
}

/// A row of a table looked up and cut in two, as the cosines and sines of a position are: no step
/// computes. A second lookup may stand beside it, in a table that no set may write.
struct Table {
    bytes: Vec<u8>,
    /// The numbers of a row of the table.
    width: usize,
    second: bool,
    /// The part of the row in which the kernel stores 0 for each number that has no exponent.
    flushes: Option<usize>,
    /// The one row in whose place the kernel takes another, and that one: in the second lookup
    /// where there is one.
    astray: Option<(usize, usize)>,
}

/// The rows of the table.
const ROWS: usize = 2048;

impl Table {
    fn new(width: usize, second: bool, flushes: Option<usize>) -> Table {
        let mut unit = Table {
            bytes: vec![0; Table::other(width) + 4 * MANY + 2 * ROWS * width],
            width,
            second,
            flushes,
            astray: None,
        };
        for i in 0..ROWS * width {
            let x = Elem::Bf16.encode((i % 97) as f64 + 1.0);
            unit.bytes[4 * MANY + 2 * i..][..2].copy_from_slice(&x);
            unit.bytes[Table::other(width) + 4 * MANY + 2 * i..][..2].copy_from_slice(&x);
        }
        unit
    }

    /// Where the results begin: after the ids and the table.
    fn out(width: usize) -> usize {
        4 * MANY + 2 * ROWS * width
    }

    /// The row that the kernel takes for item `i` in place of the one that its row number at `from`
    /// names, if it is the one astray.
    fn taken(&self, from: usize, i: usize) -> Option<usize> {
        self.astray
            .filter(|x| self.bytes[from + 4 * i..][..4] == (x.0 as i32).to_le_bytes())
            .map(|x| x.1)
    }

    /// Where the second lookup's ids and table lie, after the results.
    fn other(width: usize) -> usize {
        Table::out(width) + 3 * width * MANY
    }
}

impl Unit for Table {
    fn shape(&self) -> R<Shape> {
        use OpArg::{Body as B, Input as I};
        let at = |from: usize, bytes: usize| {
            vec![Span {
                gpu: 0,
                at: BASE + from as u64,
                bytes: bytes as u64,
            }]
        };
        let step = |id: &str, words: &[usize], args: Vec<OpArg>| UnitStep {
            id: id.into(),
            words: words.iter().map(|w| *w as u64).collect(),
            args,
        };
        let (width, half) = (self.width, self.width / 2);
        let out = Table::out(width);
        // The halves of a row, and after all rows the first half of what the second lookup gives.
        let part = |k: usize| {
            let from = |i: usize| {
                if k < 2 {
                    2 * width * i + 2 * half * k
                } else {
                    2 * width * MANY + 2 * half * i
                }
            };
            (0..MANY).map(|i| at(out + from(i), 2 * half)).collect()
        };
        let port = |elem, shared, still, places| Port {
            elem,
            shared,
            still,
            places: values::places::own(places),
            largest: None,
        };
        let ids = |from: usize| {
            port(
                Elem::I32,
                false,
                false,
                (0..MANY).map(|i| at(from + 4 * i, 4)).collect(),
            )
        };
        let table = |from: usize, still| {
            port(
                Elem::Bf16,
                true,
                still,
                vec![at(from + 4 * MANY, 2 * ROWS * width)],
            )
        };
        let mut steps = vec![
            step("coral/lookup", &[1, ROWS, width], vec![I(0), I(1)]),
            step("coral/slice", &[1, width, 0, half], vec![B(0)]),
            step("coral/slice", &[1, width, half, half], vec![B(0)]),
        ];
        let mut ports = vec![ids(0), table(0, false)];
        if self.second {
            steps.push(step("coral/lookup", &[1, ROWS, width], vec![I(2), I(3)]));
            steps.push(step("coral/slice", &[1, width, 0, half], vec![B(3)]));
            ports.extend([ids(Table::other(width)), table(Table::other(width), true)]);
        }
        let outputs = if self.second {
            vec![1, 2, 4]
        } else {
            vec![1, 2]
        };
        let outputs = outputs.into_iter().enumerate();
        Ok(Shape {
            steps,
            ports,
            outputs: outputs
                .map(|(k, step)| Out {
                    of: B(step),
                    elem: Elem::Bf16,
                    places: part(k),
                })
                .collect(),
            items: MANY,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        let width = self.width;
        let row = |bytes: &[u8], at: usize, i: usize| {
            let id = i32::from_le_bytes(bytes[at + 4 * i..][..4].try_into().expect("four bytes"));
            let from = at + 4 * MANY + 2 * width * usize::try_from(id).expect("a row");
            bytes[from..][..2 * width].to_vec()
        };
        for i in 0..MANY {
            let mut own = row(&self.bytes, 0, i);
            if let Some(to) = self.taken(0, i).filter(|_| !self.second) {
                own.copy_from_slice(&self.bytes[4 * MANY + 2 * width * to..][..2 * width]);
            }
            if let Some(part) = self.flushes {
                let part = &mut own[width * part..][..width];
                part.chunks_exact_mut(2)
                    .filter(|x| x[1] & 0x7f == 0 && x[0] & 0x80 == 0)
                    .for_each(|x| x.fill(0));
            }
            self.bytes[Table::out(width) + 2 * width * i..][..2 * width].copy_from_slice(&own);
            if self.second {
                let from = Table::other(width);
                let mut other = row(&self.bytes, from, i);
                if let Some(to) = self.taken(from, i) {
                    other.copy_from_slice(
                        &self.bytes[from + 4 * MANY + 2 * width * to..][..2 * width],
                    );
                }
                self.bytes[Table::out(width) + 2 * width * MANY + width * i..][..width]
                    .copy_from_slice(&other[..width]);
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **Each step after a lookup gets every bit pattern from its table**, which goes back, also where
/// it takes one half of the row alone: 256 numbers have the exponent's last bit in the second half
/// only. A kernel that loses the numbers without an exponent in one half is told, though the table
/// has none. Without the table moved on neither half would have them all.
#[test]
fn the_steps_after_a_lookup_get_every_pattern_from_its_table() {
    for width in [64, 256] {
        let said = |flushes| {
            let mut unit = Table::new(width, false, flushes);
            let before = unit.bytes.clone();
            let said = check(&mut unit).expect("asked");
            assert!(unit.bytes == before, "what was written goes back");
            said
        };
        let right = said(None);
        assert!(
            right.faults.is_empty() && right.missed.is_empty(),
            "{:?}",
            right.missed
        );
        // 1,024 or 256 of its 2,048 rows have all patterns, and eight turns look at each of them.
        assert!(right.open.is_empty(), "{width}: {:?}", right.open);
        for half in 0..2 {
            let told = said(Some(half))
                .faults
                .iter()
                .any(|f| f.contains(&format!("output {half} ")));
            assert!(told, "{width}: the half {half}");
        }
    }
}

/// A unit that only moves numbers, on made memory; the oracle stands in the kernel's place.
struct Moved {
    bytes: Vec<u8>,
    shape: Shape,
}

impl Moved {
    /// Two lookups of rows of 64 numbers, the first in a table that a set may write, the second in
    /// one of format `elem` that none may, with the bits `bits` of each number; and what stands
    /// after them, with the outputs' widths and formats.
    fn new(
        elem: Elem,
        bits: fn(usize) -> u32,
        more: Vec<UnitStep>,
        outs: &[(usize, usize, Elem)],
    ) -> Moved {
        use OpArg::{Body as B, Input as I};
        const RANGE: usize = 1024;
        let mut bytes: Vec<u8> = vec![];
        let mut place = |of: Vec<u8>| {
            let at = Span {
                gpu: 0,
                at: BASE + bytes.len() as u64,
                bytes: of.len() as u64,
            };
            bytes.extend(of);
            vec![at]
        };
        let port = |elem, shared, still, places| Port {
            elem,
            shared,
            still,
            places: values::places::own(places),
            largest: None,
        };
        let mut ids = || {
            port(
                Elem::I32,
                false,
                false,
                (0..MANY).map(|_| place(vec![0; 4])).collect(),
            )
        };
        let (first, second) = (ids(), ids());
        let plain = place(
            (0..RANGE * 64)
                .flat_map(|i| Elem::Bf16.encode((i % 97) as f64 + 1.0))
                .collect(),
        );
        let other = place(
            (0..RANGE * 64)
                .flat_map(|i| bits(i).to_le_bytes().into_iter().take(elem.bytes()))
                .collect(),
        );
        let lookup = |args| UnitStep {
            id: "coral/lookup".into(),
            words: vec![1, RANGE as u64, 64],
            args,
        };
        let mut steps = vec![lookup(vec![I(0), I(1)]), lookup(vec![I(2), I(3)])];
        steps.extend(more);
        let out = |(step, wide, elem): &(usize, usize, Elem)| Out {
            of: B(*step),
            elem: *elem,
            places: (0..MANY)
                .map(|_| place(vec![0; wide * elem.bytes()]))
                .collect(),
        };
        let outputs = outs.iter().map(out).collect();
        let ports = vec![
            first,
            port(Elem::Bf16, true, false, vec![plain]),
            second,
            port(elem, true, true, vec![other]),
        ];
        Moved {
            bytes,
            shape: Shape {
                steps,
                ports,
                outputs,
                items: MANY,
                requests: vec![],
                carried: None,
                absent: vec![],
                target: String::new(),
            },
        }
    }
}

impl Unit for Moved {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        false
    }
}

/// **A number of 32 bits is no pattern of 16 for its lower half alone**: a table of small whole
/// numbers that no set may write has shown no NaN and no negative number.
#[test]
fn small_whole_numbers_of_32_bits_are_not_counted_as_patterns() {
    use OpArg::Body as B;
    let slice = |of: usize| UnitStep {
        id: "coral/slice".into(),
        words: vec![1, 64, 0, 64],
        args: vec![B(of)],
    };
    let small = |i: usize| (i % (1 << 16)) as u32;
    let outs = [(2, 64, Elem::Bf16), (3, 64, Elem::F32)];
    let said = check(&mut Moved::new(
        Elem::F32,
        small,
        vec![slice(0), slice(1)],
        &outs,
    ))
    .expect("asked");
    assert!(said.faults.is_empty(), "{:?}", said.faults);
    // The number 0 alone has two halves that are alike. The rows that are looked up hold 128
    // numbers and more, so a check that took the lower halves would have counted those.
    let of_one = "every-pattern, output 1: 65535 of 65536 ";
    assert!(
        said.open.iter().any(|x| x.starts_with(of_one)),
        "{:?}",
        said.open
    );
    assert!(
        !said
            .open
            .iter()
            .any(|x| x.starts_with("every-pattern, output 0: ")),
        "{:?}",
        said.open
    );
}

/// **The numbers of a table's rows may have 8 bytes**, as the positions of a served model have:
/// nobody moves them, so the unit is asked, each row of its table too. A step that moves numbers of
/// 8 bytes is not.
#[test]
fn row_numbers_of_8_bytes_are_no_patterns() {
    use OpArg::{Body as B, Input as I};
    let slice = |of: OpArg| UnitStep {
        id: "coral/slice".into(),
        words: vec![1, 64, 0, 64],
        args: vec![of],
    };
    // No two rows alike, or a mistake about the table that no set may write would not show.
    let some = |i: usize| 0x3f80 + (i % 97) as u32;
    let of_8 = |more: Vec<UnitStep>, outs: &[(usize, usize, Elem)], wide: usize| {
        let mut unit = Moved::new(Elem::Bf16, some, more, outs);
        for p in [0, 2] {
            let mut place = || {
                let at = Span {
                    gpu: 0,
                    at: BASE + unit.bytes.len() as u64,
                    bytes: 8 * wide as u64,
                };
                unit.bytes.extend(vec![0; 8 * wide]);
                vec![at]
            };
            let places = (0..MANY).map(|_| place()).collect();
            unit.shape.ports[p] = Port {
                elem: Elem::I64,
                places: values::places::own(places),
                ..unit.shape.ports[p].clone()
            };
        }
        check(&mut unit)
    };
    let said = of_8(
        vec![slice(B(0)), slice(B(1))],
        &[(2, 64, Elem::Bf16), (3, 64, Elem::Bf16)],
        1,
    )
    .expect("asked");
    assert!(said.faults.is_empty() && said.missed.is_empty(), "{said:?}");
    // Two outputs of 64 numbers for each of the 1,024 rows, in the eight turns of patterns and in
    // the pass over each row.
    assert!(said.compared >= 9 * 2 * 64 * 1024, "{said:?}");
    assert!(
        !said
            .open
            .iter()
            .any(|x| x.starts_with("every-pattern, output 0: ")),
        "{:?}",
        said.open
    );
    let why = of_8(vec![slice(I(0))], &[(2, 64, Elem::Bf16)], 64);
    assert!(
        matches!(&why, Err(Stop::NotAsked(why)) if why.contains("8 bytes")),
        "{:?}",
        why.map(|x| x.open)
    );
}

/// **One part of a result does not answer for another**: where a table with all patterns and one
/// that no set may write are joined into one output, the join's own question stays open.
#[test]
fn a_join_with_a_table_that_has_no_patterns_stays_open() {
    use OpArg::Body as B;
    let join = UnitStep {
        id: "coral/concat".into(),
        words: vec![1, 64, 64],
        args: vec![B(0), B(1)],
    };
    let ones = |_: usize| 0x3f80;
    let mut unit = Moved::new(Elem::Bf16, ones, vec![join], &[(2, 128, Elem::Bf16)]);
    let said = check(&mut unit).expect("asked");
    assert!(said.faults.is_empty(), "{:?}", said.faults);
    assert!(
        said.open
            .iter()
            .any(|x| x.contains("coral/concat every-pattern")),
        "{:?}",
        said.open
    );
}

/// **A lookup alone, of a table too large to be written**, as the model's own words are: some of
/// its rows get the patterns and go back. A kernel that loses the numbers without an exponent is
/// told, though the table has none.
#[test]
fn a_lookup_alone_is_asked_all_patterns_in_some_rows_of_its_table() {
    let said = |flushes: bool| {
        let mut unit = OneLookup(Table::new(256, false, None), flushes);
        let before = unit.0.bytes.clone();
        let said = check(&mut unit).expect("asked");
        assert!(unit.0.bytes == before, "the table's rows go back");
        said
    };
    let right = said(false);
    assert!(
        right.faults.is_empty() && right.missed.is_empty(),
        "{:?}",
        right.missed
    );
    let open = ["rows of a table: 1792 of 2048 were not looked up with bit patterns"];
    assert!(right.open == open, "{:?}", right.open);
    assert!(said(true)
        .faults
        .iter()
        .any(|f| f.contains("patterns-in-the-table")));
}

/// **A kernel that takes another row in one place of the table alone is told**: one whose patterns
/// are the same, as they begin again after 1,024 rows, and one that no row of patterns looks up.
/// The table goes back.
#[test]
fn one_row_of_a_table_taken_for_another_is_told() {
    let mut unit = Table {
        astray: Some((5, 1029)),
        ..Table::new(64, false, None)
    };
    let before = unit.bytes.clone();
    let said = check(&mut unit).expect("asked");
    assert!(unit.bytes == before, "what was written goes back");
    assert!(!said.faults.is_empty(), "{:?}", said.open);
    let mut unit = OneLookup(
        Table {
            astray: Some((700, 701)),
            ..Table::new(256, false, None)
        },
        false,
    );
    let said = check(&mut unit).expect("asked");
    let told = |f: &String| f.starts_with("each-row-of-the-table");
    assert!(
        !said.faults.is_empty() && said.faults.iter().all(told),
        "{:?}",
        said.faults
    );
}

/// **A lookup that is wrong at one end of its table alone is told, by that row's number**: the
/// first and the last token of a vocabulary are rows as any other.
#[test]
fn a_lookup_that_is_wrong_at_an_end_of_its_table_is_told() {
    for (end, taken) in [(0, 1), (ROWS - 1, ROWS - 2)] {
        let mut unit = OneLookup(
            Table {
                astray: Some((end, taken)),
                ..Table::new(256, false, None)
            },
            false,
        );
        let said = check(&mut unit).expect("asked");
        let told = format!("each-row-of-the-table {end}, ");
        assert!(
            said.faults.iter().any(|f| f.starts_with(&told)),
            "{end}: {:?}",
            said.faults
        );
    }
}

/// **In a step of one row every launch has one row of the table**, and the last ones are judged
/// too: a wrong last row but one is told by its number.
#[test]
fn a_wrong_row_at_the_end_is_told_in_a_step_of_one_row() {
    let said = |astray| {
        check(&mut OneRow(Table {
            astray,
            ..Table::new(64, false, None)
        }))
        .expect("asked")
    };
    let right = said(None);
    assert!(
        right.faults.is_empty() && right.missed.is_empty(),
        "{:?}",
        right.missed
    );
    let told = said(Some((2046, 2045)));
    // The rows with patterns lie at the table's end too and tell it by their own name.
    let by_the_pass: Vec<_> = told
        .faults
        .iter()
        .filter(|f| f.starts_with("each-row-of-the-table"))
        .collect();
    assert!(
        by_the_pass.len() == 1 && by_the_pass[0].contains("each-row-of-the-table 2046, item 0, "),
        "{told:?}"
    );
}

/// The first step of [`Table`] with its first item alone.
struct OneRow(Table);

impl Unit for OneRow {
    fn shape(&self) -> R<Shape> {
        let mut shape = OneLookup(
            Table {
                bytes: vec![],
                ..self.0
            },
            false,
        )
        .shape()?;
        shape.items = 1;
        shape.ports[0].places.truncate(1);
        shape.outputs[0].places.truncate(1);
        Ok(shape)
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        self.0.run()
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **A lookup whose words the unit then scales gets its pass too**, with the table's own numbers,
/// and the log says how many rows are different: 97 of 2,048 here. One row taken for another is
/// told.
#[test]
fn a_lookup_that_computes_is_asked_each_row() {
    let said = |astray| {
        check(&mut Scaled(Table {
            astray,
            ..Table::new(64, false, None)
        }))
        .expect("asked")
    };
    let right = said(None);
    assert!(
        right.faults.is_empty() && right.missed.is_empty(),
        "{:?}",
        right.missed
    );
    assert!(
        !right.open.iter().any(|x| x.contains("of a table")),
        "{:?}",
        right.open
    );
    assert!(
        right
            .left_out
            .iter()
            .any(|x| x.ends_with(": 97 of its 2048 rows are different")),
        "{:?}",
        right.left_out
    );
    let told = said(Some((700, 701)));
    assert!(
        !told.faults.is_empty()
            && told
                .faults
                .iter()
                .all(|f| f.starts_with("each-row-of-the-table")),
        "{told:?}"
    );
}

/// **A port of FP8 codes without their scales is not asked, by name**: a code alone is no number.
/// With their scales they are asked, in engine_coded.rs.
#[test]
fn codes_without_scales_are_not_asked() {
    let some = |i: usize| 0x3f80 + (i % 97) as u32;
    let why = check(&mut Moved::new(
        Elem::E4m3,
        some,
        vec![],
        &[(0, 64, Elem::Bf16), (1, 64, Elem::E4m3)],
    ));
    assert!(
        matches!(&why, Err(Stop::NotAsked(why)) if why.starts_with("FP8 codes")),
        "{:?}",
        why.map(|x| x.open)
    );
}

/// **Each lookup of a unit gets its pass**, also one in a table that no set may write, where a row
/// taken for another is told by it alone; two lookups in one table have none open; and one whose
/// row numbers no row may set stays open by its number.
#[test]
fn each_lookup_has_its_pass_or_is_named() {
    use OpArg::Input as I;
    let told = check(&mut Table {
        astray: Some((700, 701)),
        ..Table::new(64, true, None)
    })
    .expect("asked");
    let by_the_pass =
        |f: &String| f.starts_with("each-row-of-the-table") && f.contains("output 2 ");
    assert!(
        !told.faults.is_empty() && told.faults.iter().all(by_the_pass),
        "{:?}",
        told.faults
    );
    let some = |i: usize| 0x3f80 + (i % 97) as u32;
    let lookup = |of: OpArg| UnitStep {
        id: "coral/lookup".into(),
        words: vec![1, 1024, 64],
        args: vec![of, I(1)],
    };
    let of = |more: Vec<UnitStep>, outs: &[(usize, usize, Elem)]| {
        check(&mut Moved::new(Elem::Bf16, some, more, outs)).expect("asked")
    };
    let said = of(
        vec![lookup(I(2))],
        &[
            (0, 64, Elem::Bf16),
            (1, 64, Elem::Bf16),
            (2, 64, Elem::Bf16),
        ],
    );
    assert!(
        said.faults.is_empty() && !said.open.iter().any(|x| x.starts_with("each row")),
        "{:?}",
        said.open
    );
    let mut unit = Moved::new(
        Elem::Bf16,
        some,
        vec![],
        &[(0, 64, Elem::Bf16), (1, 64, Elem::Bf16)],
    );
    unit.shape.ports[2].still = true;
    let said = check(&mut unit).expect("asked");
    let open: Vec<_> = said
        .open
        .iter()
        .filter(|x| x.starts_with("each row of a table: "))
        .collect();
    assert!(
        open.len() == 1 && open[0].contains("the lookup 1 has no pass"),
        "{:?}",
        said.open
    );
}

/// A unit and the names of the places that its check says.
struct Places<U>(U, Vec<String>);

impl<U: Unit> Unit for Places<U> {
    fn shape(&self) -> R<Shape> {
        self.0.shape()
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        self.0.run()
    }

    fn kernels_run(&self) -> bool {
        self.0.kernels_run()
    }

    fn place(&mut self, name: &str, _: bool) -> R<()> {
        self.1.push(name.into());
        Ok(())
    }
}

/// **Lookups of the same row in the same table have one pass together**, and it judges the outputs
/// of all: DeepSeek-V4's whole queries look a row's turn up once for each of four parts, and four
/// passes over 524,288 rows are the same launches four times. Another row number or another table
/// has a pass of its own.
#[test]
fn equal_lookups_have_one_pass() {
    use OpArg::Input as I;
    let some = |i: usize| 0x3f80 + (i % 97) as u32;
    let lookup = |of: OpArg| UnitStep {
        id: "coral/lookup".into(),
        words: vec![1, 1024, 64],
        args: vec![of, I(1)],
    };
    let passes = |more: Vec<UnitStep>| {
        let outs: Vec<_> = (0..2 + more.len()).map(|j| (j, 64, Elem::Bf16)).collect();
        let mut unit = Places(Moved::new(Elem::Bf16, some, more, &outs), vec![]);
        let said = check(&mut unit).expect("asked");
        assert!(said.faults.is_empty(), "{:?}", said.faults);
        let pass = |x: &&String| x.starts_with("pass ");
        (unit.1.iter().filter(pass).count(), said.compared)
    };
    let (two, _) = passes(vec![]);
    assert_eq!(two, 2, "two row numbers");
    let (same, all) = passes(vec![lookup(I(0)), lookup(I(0))]);
    assert_eq!(same, 2, "the first lookup three times");
    // Two passes over 1,024 rows, each with four outputs of 64 numbers.
    assert!(all >= 2 * 4 * 64 * 1024, "{all}");
    assert_eq!(
        passes(vec![lookup(I(2))]).0,
        3,
        "another row number in the first table"
    );
}

/// The lookups of [`Moved`] by a kernel that takes the row 701 for the row 700 in the lookup `.1`
/// alone.
struct OneOutput(Moved, usize);

impl Unit for OneOutput {
    fn shape(&self) -> R<Shape> {
        self.0.shape()
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        let shape = self.0.shape.clone();
        for (j, step) in shape.steps.iter().enumerate() {
            let [OpArg::Input(ids), OpArg::Input(table)] = step.args[..] else {
                return Err("a step that is no lookup".into());
            };
            for (of, to) in shape.ports[ids].places.iter().zip(&shape.outputs[j].places) {
                let id = self.0.get(of)?.concat();
                let id = u64::from(id[0]) + 256 * u64::from(id[1]);
                let taken = if (j, id) == (self.1, 700) { 701 } else { id };
                let row = Span {
                    at: shape.ports[table].places[0][0].at + taken * 128,
                    bytes: 128,
                    gpu: 0,
                };
                let row = self.0.get(&[row])?.concat();
                self.0.put(to[0], &row)?;
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **The pass that equal lookups share judges each of them**: a kernel that takes another row for
/// one of them alone is told, once, at that one's output, whichever it is.
#[test]
fn a_shared_pass_judges_each_lookup() {
    let some = |i: usize| 0x3f80 + (i % 97) as u32;
    let again = || UnitStep {
        id: "coral/lookup".into(),
        words: vec![1, 1024, 64],
        args: vec![OpArg::Input(0), OpArg::Input(1)],
    };
    let outs: Vec<_> = (0..4).map(|j| (j, 64, Elem::Bf16)).collect();
    // The first lookup, and the two that take its rows once more.
    for wrong in [0, 2, 3] {
        let unit = Moved::new(Elem::Bf16, some, vec![again(), again()], &outs);
        let said = check(&mut OneOutput(unit, wrong)).expect("asked");
        let row = |f: &&String| f.starts_with("each-row-of-the-table 700, ");
        let told: Vec<_> = said.faults.iter().filter(row).collect();
        assert!(
            told.len() == 1 && told[0].contains(&format!("output {wrong} ")),
            "{wrong}: {:?}",
            said.faults
        );
        let joined = |x: &&String| x.contains("takes the rows of an earlier one");
        assert_eq!(
            said.left_out.iter().filter(joined).count(),
            2,
            "{:?}",
            said.left_out
        );
    }
}

/// The first step of [`Table`] and a step that doubles what it gives.
struct Scaled(Table);

impl Unit for Scaled {
    fn shape(&self) -> R<Shape> {
        let mut shape = OneLookup(
            Table {
                bytes: vec![],
                ..self.0
            },
            false,
        )
        .shape()?;
        let words = vec![self.0.width as u64, 2, 1, 0];
        shape.steps.push(UnitStep {
            id: "coral/scale".into(),
            words,
            args: vec![OpArg::Body(0)],
        });
        shape.outputs[0].of = OpArg::Body(1);
        Ok(shape)
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        self.0.run()?;
        let results = &mut self.0.bytes[Table::out(self.0.width)..][..2 * self.0.width * MANY];
        for x in results.chunks_exact_mut(2) {
            let twice = 2.0 * Elem::Bf16.values(x)[0];
            x.copy_from_slice(&Elem::Bf16.encode(twice));
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// The first step of [`Table`] alone, and whether its kernel stores 0 for each number that has no
/// exponent.
struct OneLookup(Table, bool);

impl Unit for OneLookup {
    fn shape(&self) -> R<Shape> {
        let mut shape = self.0.shape()?;
        let width = self.0.width;
        let row = |i: usize| {
            vec![Span {
                gpu: 0,
                at: BASE + (Table::out(width) + 2 * width * i) as u64,
                bytes: 2 * width as u64,
            }]
        };
        shape.steps.truncate(1);
        shape.outputs = vec![Out {
            of: OpArg::Body(0),
            elem: Elem::Bf16,
            places: (0..MANY).map(row).collect(),
        }];
        Ok(shape)
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        self.0.run()?;
        let out = Table::out(self.0.width);
        let results = &mut self.0.bytes[out..][..2 * self.0.width * MANY];
        if self.1 {
            results
                .chunks_exact_mut(2)
                .filter(|x| x[1] & 0x7f == 0 && x[0] & 0x80 == 0)
                .for_each(|x| x.fill(0));
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **Patterns are counted by output**: beside a table that has them all stands one that no set may
/// write, and the step after that one stays open with the number that it did not get.
#[test]
fn an_output_that_missed_a_pattern_stays_open_with_the_count() {
    let said = check(&mut Table::new(64, true, None)).expect("asked");
    assert!(said.faults.is_empty(), "{:?}", said.faults);
    let open: Vec<&String> = said
        .open
        .iter()
        .filter(|x| x.starts_with("every-pattern, output "))
        .collect();
    assert!(
        open.len() == 1 && open[0].starts_with("every-pattern, output 2: "),
        "{:?}",
        said.open
    );
}

/// The step that takes a word from the host or from the step before, over items that have one of
/// the step before or none.
struct Words {
    bytes: Vec<u8>,
    before: Vec<bool>,
    /// The largest word of the host that the plan allows.
    most: Option<u64>,
}

impl Unit for Words {
    fn shape(&self) -> R<Shape> {
        let n = self.before.len();
        let word = |at: usize| {
            vec![Span {
                gpu: 0,
                at: BASE + 4 * at as u64,
                bytes: 4,
            }]
        };
        let port = |places| Port {
            elem: Elem::I32,
            shared: false,
            still: false,
            places: values::places::own(places),
            largest: None,
        };
        let args = vec![OpArg::Input(0), OpArg::Input(1)];
        let old = self
            .before
            .iter()
            .enumerate()
            .map(|(i, has)| if *has { word(n + i) } else { vec![] })
            .collect();
        let results = (0..n).map(|i| word(2 * n + i)).collect();
        Ok(Shape {
            steps: vec![UnitStep {
                id: "coral/feed-word".into(),
                words: vec![100],
                args,
            }],
            ports: vec![
                Port {
                    largest: self.most,
                    ..port((0..n).map(word).collect())
                },
                port(old),
            ],
            outputs: vec![Out {
                of: OpArg::Body(0),
                elem: Elem::I32,
                places: results,
            }],
            items: n,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        false
    }
}

/// **A row goes to an item that has room for it, and else stays open by its name**: where each item
/// has a token of the step before, the host's token is not asked about.
#[test]
fn a_row_that_no_item_has_room_for_stays_open_by_its_name() {
    let said = |before: &[bool]| {
        let mut unit = Words {
            bytes: vec![0; 12 * before.len()],
            before: before.to_vec(),
            most: None,
        };
        let said = check(&mut unit).expect("asked");
        assert!(
            unit.bytes.iter().all(|b| *b == 0),
            "what was written goes back"
        );
        assert!(said.faults.is_empty() && said.missed.is_empty(), "{said:?}");
        said
    };
    let host = |said: &Said| {
        said.open
            .iter()
            .any(|x| x.starts_with("the row the-hosts-word: "))
    };
    let all = said(&[true; 5]);
    assert!(host(&all), "{:?}", all.open);
    let mixed = said(&[false, true, true, true, true]);
    assert!(!host(&mixed), "{:?}", mixed.open);
}

/// **The rows of a table that are looked up** have every remainder modulo their count, lie over the
/// whole table, and differ from turn to turn; of a table of few rows all are looked up.
#[test]
fn the_rows_of_a_table_are_spread_over_it() {
    let (rows, count) = (131_072, 512);
    let mut seen = std::collections::BTreeSet::new();
    for k in 0..8 {
        let some = spread(rows, count, k);
        let rests: std::collections::BTreeSet<usize> = some.iter().map(|r| r % count).collect();
        assert!(
            rests.len() == count
                && some[0] == 0
                && some[some.len() - 1] == rows - 1
                && some.len() <= count + 2
        );
        // No part of 1,000 rows without one.
        assert!(some.windows(2).all(|w| w[1] - w[0] <= 1000), "turn {k}");
        seen.extend(some);
    }
    assert!(seen.len() > 7 * count, "{}", seen.len());
    assert_eq!(spread(40, 256, 3), (0..40).collect::<Vec<_>>());
}

/// **A made number outside of the plan's bound goes nowhere**: the row stays open by its name, and
/// the others are asked.
#[test]
fn a_number_above_the_bound_of_its_port_is_not_written() {
    let mut unit = Words {
        bytes: vec![0; 60],
        before: vec![true; 5],
        most: Some(50),
    };
    let said = check(&mut unit).expect("asked");
    let told = |x: &String| x.starts_with("the row the-hosts-word: ");
    assert!(
        said.open.iter().any(told) && said.faults.is_empty(),
        "{:?}",
        said.open
    );
    let mut unit = Words {
        bytes: vec![0; 60],
        before: vec![false; 5],
        most: Some(50),
    };
    let said = check(&mut unit).expect("asked");
    let told = |x: &String| x.starts_with("the row the-hosts-word: port 0: 99 is not in 0 to 50");
    assert!(
        said.open.iter().any(told) && said.faults.is_empty(),
        "{:?}",
        said.open
    );
}

/// **A part of a shared port goes to its own elements**, over the end of one allocation too; one
/// past the port's end, one without numbers and a whole that is too short are refused.
#[test]
fn a_part_of_a_port_lies_where_it_says() {
    let whole = [
        Span {
            gpu: 0,
            at: BASE,
            bytes: 8,
        },
        Span {
            gpu: 0,
            at: BASE + 100,
            bytes: 8,
        },
    ];
    let put = |x: PortNumbers| placed(Elem::Bf16, &whole, &x);
    let bytes: Vec<u8> = [1.0, 2.0, 3.0]
        .iter()
        .flat_map(|x| Elem::Bf16.encode(*x))
        .collect();
    let over = vec![
        Span {
            gpu: 0,
            at: BASE + 4,
            bytes: 4,
        },
        Span {
            gpu: 0,
            at: BASE + 100,
            bytes: 2,
        },
    ];
    assert_eq!(
        put(PortNumbers::From(2, vec![1.0, 2.0, 3.0])),
        Ok((2, over, bytes))
    );
    assert!(put(PortNumbers::From(6, vec![1.0, 2.0, 3.0]))
        .is_err_and(|why| why.contains("past the port's end")));
    assert!(put(PortNumbers::From(0, vec![])).is_err());
    assert!(put(PortNumbers::Of(vec![1.0; 7]))
        .is_err_and(|why| why.contains("14 bytes for a port of 16")));
    assert!(put(PortNumbers::Of(vec![1.0; 8])).is_ok_and(|(from, at, _)| from == 0 && at == whole));
}

/// **Of a row that an item reads in part, the rest stays**: two rows laid one behind the other in
/// the same memory, each with the numbers that it reads, both stand there. Numbers for another
/// place are refused.
#[test]
fn what_an_item_does_not_read_stays_as_it_stands() {
    let stored = |x: [f64; 4]| Elem::Bf16.stored(&x);
    let first = [Some(1.0), None, Some(2.0), None];
    let second = [None, Some(3.0), None, None];
    let one = some_over(Elem::Bf16, stored([7.0; 4]), &first).expect("as long");
    assert_eq!(one, stored([1.0, 7.0, 2.0, 7.0]));
    assert_eq!(
        some_over(Elem::Bf16, one, &second),
        Ok(stored([1.0, 3.0, 2.0, 7.0]))
    );
    assert!(some_over(Elem::Bf16, vec![0; 6], &first)
        .is_err_and(|why| why.contains("8 bytes for a place of 6")));
}

/// Three million places that do not lie side by side are joined twice and not once for each of
/// them: a step of 4,096 rows of whole queries has as many, and its file never came to an end.
#[test]
fn many_places_are_joined_a_few_times() {
    let place = |k: u64| Span {
        gpu: 0,
        at: 2 * 64 * k,
        bytes: 64,
    };
    let (many, mut of) = (3u64 << 20, Touched::default());
    (0..many).rev().for_each(|k| of.add(place(k)));
    assert_eq!(of.joins, 2, "at one million and at two");
    // The same places once more, and what lies between two of them.
    of.add(place(5));
    of.add(Span {
        at: place(5).end(),
        ..place(5)
    });
    let all = of.all();
    assert_eq!(all.len() as u64, many - 1);
    let one = Span {
        bytes: 3 * 64,
        ..place(5)
    };
    assert_eq!((all[4], all[5], all[6]), (place(4), one, place(7)));
}

/// A file of its own for the calls of one check.
fn calls_file(name: &str) -> std::path::PathBuf {
    let at =
        std::env::temp_dir().join(format!("engine-values-{}-{name}.calls", std::process::id()));
    drop(std::fs::remove_file(&at));
    at
}

const OF_A_UNIT: &str = "contract ab, unit 7";

/// The calls of the check of `unit`, in a file.
fn written(unit: &mut dyn Unit, name: &str) -> (std::path::PathBuf, Written) {
    let (at, shape) = (calls_file(name), unit.shape().expect("a shape"));
    let mut card = Recorder::new(unit, &shape, &at, OF_A_UNIT).expect("a file");
    assert_eq!(
        check(&mut card),
        Err(Stop::Later),
        "{name}: beside the card nothing is judged"
    );
    let written = card.finish().expect("written");
    (at, written)
}

/// What the check says over the file, whose every call has to be asked for.
fn judged(at: &std::path::Path, of: &Written) -> R<(Result<Said, Stop>, u64)> {
    let mut file = Player::open(at, &of.digest, OF_A_UNIT)?;
    let said = check(&mut file);
    let over = file.passed_over.iter().map(|x| x.1).sum();
    file.finish()?;
    Ok((said, over))
}

/// **A check in two steps says what one in one step says**, word for word: of a right kernel of
/// each kind, and of wrong ones, after whose fault the judge needs fewer launches than were made.
#[test]
fn a_judge_who_comes_later_says_the_same() {
    type Make = fn() -> Box<dyn Unit>;
    let units: [(&str, Make); 16] = [
        ("product", || Box::new(Host::new(Wrong::Nothing, ITEMS))),
        ("product-of-many", || {
            Box::new(Host::new(Wrong::Nothing, MANY))
        }),
        ("product-of-one", || Box::new(Host::new(Wrong::Nothing, 1))),
        ("last-term", || Box::new(Host::new(Wrong::LastTerm, ITEMS))),
        ("next-row", || Box::new(Host::new(Wrong::NextRow, ITEMS))),
        ("one-left", || Box::new(Host::new(Wrong::OneLeft, ITEMS))),
        ("middle-row", || Box::new(Host::new(Wrong::MiddleRow, MANY))),
        ("no-kernel", || Box::new(Host::new(Wrong::NoKernel, ITEMS))),
        ("cache", || Box::new(Cache::new(false))),
        ("cache-as-numbers", || Box::new(Cache::new(true))),
        ("sum-over-two", || Box::new(Pair::new(false, None))),
        ("join-over-two", || Box::new(Pair::new(true, None))),
        ("experts", || Box::new(Experts::new(usize::MAX))),
        ("lookup", || Box::new(Table::new(256, false, None))),
        ("lookup-astray", || {
            Box::new(Table {
                astray: Some((700, 701)),
                ..Table::new(64, true, None)
            })
        }),
        ("lookup-of-one-row", || {
            Box::new(OneRow(Table {
                astray: Some((5, 1029)),
                ..Table::new(64, false, None)
            }))
        }),
    ];
    let mut most = 0;
    for (name, make) in units {
        let once = check(&mut *make());
        let (at, of) = written(&mut *make(), name);
        let (later, over) = judged(&at, &of).unwrap_or_else(|why| panic!("{name}: {why}"));
        println!("{name}: {} bytes, {over} launches passed over", of.bytes);
        let faulty = later.as_ref().is_ok_and(|said| !said.faults.is_empty());
        assert!(
            over == 0 || faulty,
            "{name}: a judge who finds no fault needs every launch here"
        );
        most = most.max(over);
        assert_eq!(once, later, "{name}");
        std::fs::remove_file(&at).expect("the file");
    }
    assert!(
        most > 0,
        "no fault ended a pass early, so nothing was passed over"
    );
}

/// **The judge has the whole shape**, by each of its fields: the card's name among them, by which a
/// sum of FP8 numbers is judged, and where the items go on from.
#[test]
fn the_file_has_the_units_whole_shape() {
    let mut unit = Pair::new(true, None);
    let mut shape = unit.shape().expect("a shape");
    (shape.target, shape.requests) = ("cuda:sm_90".into(), (0..shape.items).collect());
    shape.ports[0].largest = Some(7);
    shape.ports[0].still = true;
    shape.carried = Some(values::runs::Carried {
        states: vec![
            values::runs::State { init: 0, step: 0 },
            values::runs::State { init: 1, step: 2 },
        ],
        on: vec![false; shape.items],
    });
    let at = calls_file("shape");
    let of = Recorder::new(&mut unit, &shape, &at, OF_A_UNIT)
        .and_then(Recorder::finish)
        .expect("a file");
    let read = Player::open(&at, &of.digest, OF_A_UNIT)
        .and_then(|p| p.shape())
        .expect("its shape");
    assert_eq!(format!("{read:?}"), format!("{shape:?}"));
    std::fs::remove_file(&at).expect("the file");
}

/// **What both sides know of the memory is what a map from each address says**: random writes,
/// readings and places forgotten, over the borders of its blocks and on two GPUs.
#[test]
fn what_both_sides_know_is_known_byte_by_byte() {
    let (mut known, mut plain) = (
        Known::default(),
        std::collections::BTreeMap::<(usize, u64), u8>::new(),
    );
    let mut seed = 7u64;
    let mut below = |n: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let (mut same, mut other) = (0, 0);
    for _ in 0..4000 {
        let most = if below(4) == 0 { 9000 } else { 150 };
        let at = Span {
            gpu: usize::from(below(2) == 1),
            at: BASE + 3 * 4096 - 200 + below(9000),
            bytes: below(most),
        };
        let each = || (at.at..at.end()).map(|a| (at.gpu, a));
        match below(3) {
            0 => {
                let x: Vec<u8> = each().map(|_| below(3) as u8).collect();
                known.set(at, &x);
                plain.extend(each().zip(x));
            }
            1 if below(4) == 0 => {
                known.forget(at);
                each().for_each(|a| {
                    plain.remove(&a);
                });
            }
            _ => {
                let own: Option<Vec<u8>> = each().map(|a| plain.get(&a).copied()).collect();
                assert_eq!(known.get(at), own, "{at:?}");
                let mut x: Vec<u8> = each()
                    .map(|a| plain.get(&a).copied().unwrap_or(9))
                    .collect();
                if let Some(b) = x.get_mut(usize::try_from(below(200)).expect("small")) {
                    *b ^= 4;
                }
                let mut from = 0;
                for (n, is) in known.alike(at, &x) {
                    let part = Span {
                        at: at.at + from as u64,
                        bytes: n as u64,
                        ..at
                    };
                    let stands = known.get(part).is_some_and(|k| k == x[from..from + n]);
                    assert!(n > 0 && (!is || stands), "{part:?}: said to be known");
                    // Whole words of 64 bytes that are known are said to be so.
                    assert!(
                        is || n < 64
                            || !(0..n / 64).any(|w| {
                                let word = (part.at.div_ceil(64) + w as u64) * 64;
                                let word = Span {
                                    at: word,
                                    bytes: 64,
                                    ..part
                                };
                                let own = usize::try_from(word.at - at.at).expect("small");
                                word.end() <= part.end()
                                    && known.get(word).is_some_and(|k| k == x[own..own + 64])
                            }),
                        "{part:?}: written again"
                    );
                    (same, other) = (same + usize::from(is), other + usize::from(!is));
                    from += n;
                }
                assert_eq!(from as u64, at.bytes);
            }
        }
    }
    assert!(same > 100 && other > 100, "{same} {other}");
}

/// **A unit's inputs stand in its file about once**, however many launches read them back: else the
/// file of an attention over the longest text would be the text's keys and values at each launch.
/// They are so many that threads hash them: the judge asks for the same calls in the same order,
/// each by its digest.
#[test]
fn a_file_has_the_inputs_once() {
    let mut unit = OneChat::new(3000);
    let memory = unit.bytes.len() as u64;
    assert!(memory > 2 << 20, "{memory} bytes are hashed at once");
    let (at, of) = written(&mut unit, "inputs-once");
    let (later, over) = judged(&at, &of).expect("its own file");
    println!(
        "{memory} bytes of memory, {} in the file, {over} launches passed over",
        of.bytes
    );
    assert!(later.is_ok_and(|said| said.faults.is_empty() && said.compared > 0));
    assert!(of.bytes < 3 * memory, "{} bytes of {memory}", of.bytes);
    std::fs::remove_file(&at).expect("the file");
}

/// **Rows of a request that hold a list together are asked as rows with lists of their own**, by a
/// check in one step and by one over a file, which has the list once: the file's shape gives each
/// row the same pieces.
#[test]
fn rows_that_hold_a_list_together_are_asked_each() {
    let two = |together: bool| {
        let mut unit = OneChat::new(300);
        let first = unit.bytes.len();
        let more = 2 * HEADS * HEAD;
        unit.bytes.extend_from_within(..more);
        unit.bytes.extend(vec![0; more]);
        let at = |k: usize| Host::place(first + k * more, HEADS * HEAD);
        let shape = &mut unit.shape;
        (shape.items, shape.requests) = (2, vec![0, 0]);
        // The first row is the one before: it sees the keys but the last.
        shape.ports[0].places.insert(0, at(0).into());
        shape.outputs[0].places.insert(0, at(1));
        for port in &mut shape.ports[1..] {
            let [all] = &port.places[0][..] else {
                panic!("one piece")
            };
            let key = 2 * (KV_HEADS * HEAD) as u64;
            let keys: Vec<Span> = (0..all.bytes / key)
                .map(|k| Span {
                    at: all.at + k * key,
                    bytes: key,
                    ..*all
                })
                .collect();
            let of = Place::from(keys);
            let before = of.first_pieces(of.len() - 1).expect("one less");
            assert!(before.shares(&of) && before.bytes() == all.bytes - key);
            port.places = if together {
                vec![before, of]
            } else {
                vec![before.to_vec().into(), of]
            };
        }
        unit
    };
    let said = |together| check(&mut two(together)).expect("asked");
    let (one, other) = (said(true), said(false));
    assert!(
        one.faults.is_empty() && one.missed.is_empty() && one.compared > 0,
        "{one:#?}"
    );
    assert_eq!((one.compared, &one.caught), (other.compared, &other.caught));
    let mut unit = two(true);
    let (at, of) = written(&mut unit, "held-together");
    let (later, _) = judged(&at, &of).expect("its own file");
    let later = later.expect("asked");
    assert_eq!((later.compared, &later.caught), (one.compared, &one.caught));
    std::fs::remove_file(&at).expect("the file");
}

/// The first bytes of a list are held together where they end with a piece and are a list of their
/// own where not; of all that hold one list the longest stands for all.
#[test]
fn a_list_is_held_by_its_first_pieces() {
    let piece = |at: u64| Span {
        gpu: 0,
        at,
        bytes: 8,
    };
    let all = Place::from(vec![piece(0), piece(100), piece(50)]);
    let first = FirstBytes::of(&all);
    let (none, one, some) = (first.take(0), first.take(8), first.take(20));
    let (none, one, some) = (
        none.expect("none"),
        one.expect("one"),
        some.expect("two and a half"),
    );
    assert!(none.is_empty() && one[..] == [piece(0)] && one.shares(&all) && !some.shares(&all));
    assert_eq!((some.bytes(), some[2].bytes), (20, 4));
    assert!(first.take(24).is_some_and(|x| x == all) && first.take(25).is_none());
    assert!(all.first_pieces(4).is_none());
    let lists = each_list([&none, &one, &some, &all, &one]);
    assert_eq!(lists, [&all, &some]);
}

/// **A file that is not of this check is refused**: one byte changed anywhere, a file cut off,
/// another head, another digest, and the file of another kernel's or another step's calls.
#[test]
fn a_file_of_other_calls_is_refused() {
    let (at, of) = written(&mut Host::new(Wrong::Nothing, ITEMS), "changed");
    let whole = std::fs::read(&at).expect("the file");
    let refused = |bytes: &[u8], why: &str| {
        std::fs::write(&at, bytes).expect("written");
        let said = judged(&at, &of).expect_err("refused");
        assert!(said.contains(why), "{said}");
    };
    for k in (0..whole.len())
        .step_by(whole.len() / 50)
        .chain([whole.len() - 1])
    {
        let mut other = whole.clone();
        other[k] ^= 1;
        refused(&other, CHANGED);
    }
    refused(&whole[..whole.len() - 1], CHANGED);
    refused(&whole[..10], CHANGED);
    std::fs::write(&at, &whole).expect("written");
    let other = Player::open(&at, &of.digest, "contract ab, unit 8")
        .err()
        .expect("refused");
    assert!(other.contains("and not of contract ab, unit 8"), "{other}");
    // A file that is whole in itself, with a launch that the check does not make, ahead of the
    // others or after them.
    drop(std::fs::remove_file(&at));
    let shape = Host::new(Wrong::Nothing, ITEMS).shape().expect("a shape");
    for more in [0, 1] {
        let mut unit = Host::new(Wrong::Nothing, ITEMS);
        let mut card = Recorder::new(&mut unit, &shape, &at, OF_A_UNIT).expect("a file");
        if more == 1 {
            card.run().expect("a launch that the check does not make");
        }
        assert_eq!(check(&mut card), Err(Stop::Later));
        if more == 0 {
            card.run().expect("a launch that the check does not make");
        }
        let of = card.finish().expect("written");
        let why = judged(&at, &of).expect_err("a launch that nobody asked for");
        assert!(why.contains(ANOTHER_RUN), "{why}");
        std::fs::remove_file(&at).expect("the file");
    }
}

/// **A launch that the judge did not need and that failed refuses the file**, by its own reason;
/// calls that he did not ask for do so where none may be passed over; and those that may be are
/// counted.
#[test]
fn a_failed_launch_is_not_passed_over() {
    let shape = Host::new(Wrong::Nothing, ITEMS).shape().expect("a shape");
    let played = |wrong: Wrong, fewer: bool| {
        let at = calls_file(&format!("passed-over-{wrong:?}-{fewer}"));
        let mut unit = Host::new(wrong, ITEMS);
        let mut card = Recorder::new(&mut unit, &shape, &at, OF_A_UNIT).expect("a file");
        let ran = card.run();
        assert_eq!(ran.is_err(), wrong == Wrong::NoLaunch);
        card.place("behind it", false).expect("written");
        let of = card.finish().expect("written");
        let mut file = Player::open(&at, &of.digest, OF_A_UNIT).expect("its own file");
        let there = file.place("behind it", fewer);
        let over = file.passed_over.clone();
        std::fs::remove_file(&at).expect("the file");
        (there, over, file.finish())
    };
    let (there, over, end) = played(Wrong::Nothing, true);
    assert_eq!(
        (there, over, end),
        (Ok(()), vec![("behind it".to_string(), 1)], Ok(()))
    );
    for (wrong, fewer, why) in [
        (
            Wrong::NoLaunch,
            true,
            "that the judge did not need: error 1",
        ),
        (Wrong::Nothing, false, ANOTHER_RUN),
    ] {
        let (there, _, end) = played(wrong, fewer);
        assert!(there.as_ref().is_err_and(|x| x.contains(why)), "{there:?}");
        assert!(
            end.as_ref().is_err_and(|x| x.contains(why)),
            "the refusal has the last word: {end:?}"
        );
    }
}

/// One row of an attention over the `keys` keys of its request, which is alone in the step; its
/// score is divided by another number than the head's size, as Gemma's is. No kernel runs, so the
/// right results stand in its place.
struct OneChat {
    bytes: Vec<u8>,
    shape: Shape,
}

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD: usize = 128;

impl OneChat {
    fn new(keys: usize) -> OneChat {
        let sizes = [
            HEADS * HEAD,
            keys * KV_HEADS * HEAD,
            keys * KV_HEADS * HEAD,
            HEADS * HEAD,
        ];
        let from: Vec<usize> = (0..=4).map(|n| sizes[..n].iter().sum()).collect();
        let bytes = (0..from[4])
            .flat_map(|i| Elem::Bf16.encode(((i * 37 % 61) as f64 - 29.5) / 32.0))
            .collect();
        let place = |n: usize| vec![Host::place(2 * from[n], sizes[n])];
        let port = |n| Port {
            elem: Elem::Bf16,
            shared: false,
            still: false,
            places: values::places::own(place(n)),
            largest: None,
        };
        let words = vec![
            1,
            HEADS as u64,
            KV_HEADS as u64,
            HEAD as u64,
            1,
            0,
            0,
            0,
            168,
        ];
        let args = (0..3).map(OpArg::Input).collect();
        let shape = Shape {
            steps: vec![UnitStep {
                id: "coral/attention-scaled".into(),
                words,
                args,
            }],
            ports: (0..3).map(port).collect(),
            outputs: vec![Out {
                of: OpArg::Body(0),
                elem: Elem::Bf16,
                places: place(3),
            }],
            items: 1,
            requests: vec![0],
            carried: None,
            absent: vec![],
            target: String::new(),
        };
        OneChat { bytes, shape }
    }
}

impl Unit for OneChat {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        false
    }
}

/// **Over one key an attention gives that key's value, whatever its scale**: the mistakes that
/// change nothing there are told as such and are no miss, and over more keys the same rows refuse
/// each. Those that do change the result over one key are refused there too.
#[test]
fn a_mistake_that_changes_nothing_over_one_key_is_idle_there() {
    let named = |x: &[String]| -> BTreeSet<String> {
        x.iter()
            .map(|x| {
                x.split(": ")
                    .next()
                    .unwrap_or(x)
                    .trim_start_matches("coral/attention-scaled ")
                    .into()
            })
            .collect()
    };
    let five = [
        "scaled-by-the-heads-size",
        "no-scale",
        "own-position-left-out",
        "middle-page-exchanged",
        "two-heads-exchanged",
    ];
    let five: BTreeSet<String> = five.map(String::from).into();
    let one = check(&mut OneChat::new(1)).expect("asked");
    println!("one key: {one:#?}");
    assert!(
        one.faults.is_empty() && one.missed.is_empty(),
        "{:?}",
        one.missed
    );
    assert_eq!(named(&one.idle), five);
    assert!(
        named(&one.caught).contains("loudest-head-a-twentieth-larger"),
        "{:?}",
        one.caught
    );
    let many = check(&mut OneChat::new(40)).expect("asked");
    assert!(
        many.faults.is_empty() && many.missed.is_empty() && many.idle.is_empty(),
        "{many:#?}"
    );
    assert!(named(&many.caught).is_superset(&five), "{:?}", many.caught);
}

/// A number off by far less than any format can hold; by nothing at all; and so only in numbers
/// above 1.5.
fn by_a_hair(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    Ok(items
        .right()
        .iter()
        .map(|x| x * (1.0 + 2f64.powi(-40)))
        .collect())
}
fn by_nothing(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    Ok(items.right().to_vec())
}
fn by_a_hair_above(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    Ok(items
        .right()
        .iter()
        .map(|x| {
            if *x > 1.5 {
                x * (1.0 + 2f64.powi(-40))
            } else {
                *x
            }
        })
        .collect())
}

/// **Only a mistake that moves no number of any row is idle.** One that moves the exact result by
/// less than any row allows is missed, though the kernel stores the same bytes; so is one that
/// changes nothing at one row and passes at another; and so is one that no row is there for. One
/// that reads the row beside it is asked of the rows that have one, and is missed where none has.
#[test]
fn a_mistake_that_moves_a_number_within_what_is_allowed_is_missed() {
    static ALL: [Mistake; 3] = [
        Mistake {
            name: "a-hair",
            wrong: by_a_hair,
        },
        Mistake {
            name: "nothing",
            wrong: by_nothing,
        },
        Mistake {
            name: "a-hair-above",
            wrong: by_a_hair_above,
        },
    ];
    let shape = |id: &str| Shape {
        steps: vec![UnitStep {
            id: id.into(),
            words: vec![1, 6, 5, 0],
            args: vec![OpArg::Input(0)],
        }],
        ports: vec![],
        outputs: vec![],
        items: 1,
        requests: vec![],
        carried: None,
        absent: vec![],
        target: String::new(),
    };
    let shape = shape("coral/scale");
    let nodes: Vec<OpNode> = shape
        .steps
        .iter()
        .map(|s| s.node().expect("a node"))
        .collect();
    let outputs = [UnitOutput {
        of: OpArg::Body(0),
        elem: Elem::Bf16,
    }];
    let row = |item| Asked {
        item,
        row: "the row",
        one_of: &[],
        shows: &["a-hair", "nothing", "a-hair-above"],
        brings: &[],
        next: None,
    };
    // By the rows that a run judges: what is said of each of the three, with the names that have a
    // row and those that read another one.
    let in_launches = |launches: &[&[f64]], ran: &[&'static str], two: &[(usize, &'static str)]| {
        let mut planted: Vec<_> = ALL.iter().map(|m| (0, m, None)).collect();
        let (mut moved, mut beside) = (BTreeSet::new(), BTreeSet::new());
        for rows in launches {
            let inputs: Vec<UnitInputs<'_>> = rows
                .iter()
                .map(|x| UnitInputs::of_tensors(&[std::slice::from_ref(x)]))
                .collect();
            let once = UnitOverInputs::of(&shape.steps, &outputs, &inputs).expect("the unit");
            let form = Form {
                steps: &shape.steps,
                nodes: &nodes,
                inputs: &inputs,
                outputs: &outputs,
            };
            let next = |k: usize| Some(k + 1).filter(|k| *k < rows.len());
            let asked: Vec<Asked<'_>> = (0..rows.len())
                .map(|k| Asked {
                    next: next(k),
                    ..row(k)
                })
                .collect();
            let (all, work) = ((&asked[..], rows.len()), values::Work::default());
            plant(
                &mut planted,
                two,
                (all.0, all.1, &BTreeSet::new()),
                form,
                (&once, None, work),
            )
            .expect("asked");
            values::unmoved(
                &planted,
                two,
                (&mut moved, &mut beside),
                all,
                false,
                (&once, None, work),
            )
            .expect("asked");
        }
        assert!(
            planted.iter().all(|m| m.2.is_none()),
            "no row refuses any of them"
        );
        let asked = |m: &usize| !two.contains(&(0, ALL[*m].name)) || beside.contains(m);
        let unmoved = (0..3)
            .filter(|m| !moved.contains(m) && asked(m))
            .map(|m| (0, ALL[m].name))
            .collect();
        let reached = Reached {
            ran: ran.iter().copied().collect(),
            unmoved,
            ..Reached::default()
        };
        let said = values::summed(&shape, Said::default(), (planted, vec![]), &reached);
        let names = |x: &[String]| -> Vec<String> {
            x.iter()
                .map(|x| {
                    x.split(": ")
                        .next()
                        .unwrap_or(x)
                        .trim_start_matches("coral/scale ")
                        .into()
                })
                .collect()
        };
        (names(&said.idle), names(&said.missed))
    };
    // Each row in a launch of its own.
    let said = |rows: &[f64], ran: &[&'static str], two: &[(usize, &'static str)]| {
        in_launches(
            &rows.iter().map(std::slice::from_ref).collect::<Vec<_>>(),
            ran,
            two,
        )
    };
    let all = ["a-hair", "nothing", "a-hair-above"];
    let of = |idle: &[&str], missed: &[&str]| -> (Vec<String>, Vec<String>) {
        (
            idle.iter().map(|x| x.to_string()).collect(),
            missed.iter().map(|x| x.to_string()).collect(),
        )
    };
    assert_eq!(
        said(&[1.0], &all, &[]),
        of(&["nothing", "a-hair-above"], &["a-hair"]),
        "1.2 is not above 1.5"
    );
    assert_eq!(
        said(&[1.0, 2.0], &all, &[]),
        of(&["nothing"], &["a-hair", "a-hair-above"]),
        "idle at one row alone"
    );
    assert_eq!(
        said(&[2.0, 1.0], &all, &[]),
        of(&["nothing"], &["a-hair", "a-hair-above"]),
        "in the other order"
    );
    assert_eq!(
        said(&[1.0], &[], &[]),
        of(&[], &all),
        "no row is there for them"
    );
    assert_eq!(
        said(&[1.0], &all, &[(0, "nothing")]),
        of(&["a-hair-above"], &["a-hair", "nothing"]),
        "it reads another row, and none lies beside this one"
    );
    // All three read the row beside them: of two rows side by side the first is asked, and the last
    // is not.
    let two = [(0, "a-hair"), (0, "nothing"), (0, "a-hair-above")];
    let beside = |launches: &[&[f64]]| in_launches(launches, &all, &two);
    assert_eq!(
        beside(&[&[1.0, 2.0]]),
        of(&["nothing", "a-hair-above"], &["a-hair"]),
        "a hair is no nothing"
    );
    assert_eq!(
        beside(&[&[2.0, 1.0]]),
        of(&["nothing"], &["a-hair", "a-hair-above"]),
        "it moves the first"
    );
    assert_eq!(
        beside(&[&[1.0, 2.0, 1.0]]),
        of(&["nothing"], &["a-hair", "a-hair-above"]),
        "one row is enough"
    );
    assert_eq!(
        beside(&[&[1.0], &[2.0]]),
        of(&[], &all),
        "no row has another one beside it"
    );
    assert_eq!(
        beside(&[&[2.0], &[1.0, 1.0]]),
        of(&["nothing", "a-hair-above"], &["a-hair"]),
        "a row alone says nothing"
    );
}

/// **The quick digest of the calls' bytes is the proved one**, at each length around the edges of a
/// block and of two, in one piece and in pieces that end anywhere, and over a million bytes.
#[test]
fn the_digest_by_the_processors_instructions_is_the_proved_one() {
    use coral_tcb::digest::sha256;
    use values::tape::sha::Sha256;
    let bytes: Vec<u8> = (0..1_000_003u64)
        .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
        .collect();
    for n in (0..200).chain([4_096, bytes.len()]) {
        let (x, want) = (&bytes[..n], sha256(&bytes[..n]));
        assert_eq!(Sha256::start().update(x).finish(), want, "{n} bytes");
        for piece in [1, 7, 63, 64, 65, 129] {
            let pieces = x.chunks(if n > 5_000 { piece * 1_001 } else { piece });
            assert_eq!(
                pieces.fold(Sha256::start(), Sha256::update).finish(),
                want,
                "{n} bytes by {piece}"
            );
        }
    }
    // FIPS 180-4's own example, by NIST.
    let abc = Sha256::start().update(b"abc").finish();
    assert_eq!(abc[..4], [0xba, 0x78, 0x16, 0xbf]);
}

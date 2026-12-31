//! **A product by groups in the values' check (`graph_order/engine/values_groups.rs`), on host
//! memory**: a right one passes and shows every mistake that the oracle lists for a product, in
//! each group, and one that takes another group's numbers is told. No GPU is here.
#![allow(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    reason = "a test: it fails loudly, and its stand-in kernel computes in 32 bits"
)]

#[path = "graph_order/engine/coded.rs"]
#[allow(dead_code, reason = "codes with scales are tested in engine_coded.rs")]
mod coded;
#[path = "graph_order/engine/ranges.rs"]
#[allow(dead_code, reason = "tested in engine_ranges.rs")]
mod ranges;
#[path = "graph_order/engine/values.rs"]
#[allow(dead_code, reason = "its parts are tested in engine_values.rs")]
mod values;

use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use ranges::Span;
use values::groups::ungrouped;
use values::{check, places, Out, Port, Shape, Unit, R};

const GROUPS: usize = 2;
const INNER: usize = 32;
const OUT: usize = 4;
const ITEMS: usize = 5;
/// Where things lie: the rows, the weight, the results.
const X: usize = 0;
const W: usize = X + 2 * GROUPS * INNER * ITEMS;
const Y: usize = W + 2 * GROUPS * OUT * INNER;
const END: usize = Y + 2 * GROUPS * OUT * ITEMS;
const BASE: u64 = 0x1000;

/// What the kernel does wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Wrong {
    Nothing,
    /// The second group is multiplied by the first one's weight.
    OthersWeight,
    /// The second group's result comes of the first one's numbers of the row.
    OthersRow,
    /// The two groups' results stand in each other's place.
    Exchanged,
    /// The last number of the second group is not added.
    LastTerm,
}

struct Host {
    bytes: Vec<u8>,
    wrong: Wrong,
}

impl Host {
    fn new(wrong: Wrong) -> Host {
        let mut h = Host {
            bytes: vec![0; END],
            wrong,
        };
        for i in 0..GROUPS * INNER * ITEMS {
            h.set(X + 2 * i, ((i * 37 % 61) as f64 - 30.0) / 32.0);
        }
        for i in 0..GROUPS * OUT * INNER {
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
}

fn place(at: usize, numbers: usize) -> Vec<Span> {
    vec![Span {
        gpu: 0,
        at: BASE + at as u64,
        bytes: 2 * numbers as u64,
    }]
}

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at - BASE).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

/// The unit as its contract says it: one step, two ports and one output.
fn grouped() -> Shape {
    let port = |shared, all| Port {
        elem: Elem::Bf16,
        shared,
        still: false,
        places: places::own(all),
        largest: None,
    };
    let of = |from: usize, n: usize| (0..ITEMS).map(|t| place(from + 2 * n * t, n)).collect();
    Shape {
        steps: vec![UnitStep {
            id: "coral/grouped-matmul".into(),
            words: vec![GROUPS as u64, OUT as u64, INNER as u64, 0],
            args: vec![OpArg::Input(0), OpArg::Input(1)],
        }],
        ports: vec![
            port(false, of(X, GROUPS * INNER)),
            port(true, vec![place(W, GROUPS * OUT * INNER)]),
        ],
        outputs: vec![Out {
            of: OpArg::Body(0),
            elem: Elem::Bf16,
            places: of(Y, GROUPS * OUT),
        }],
        items: ITEMS,
        requests: vec![],
        carried: None,
        absent: vec![],
        target: String::new(),
    }
}

impl Unit for Host {
    fn shape(&self) -> R<Shape> {
        ungrouped(grouped())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        for (item, g) in (0..ITEMS).flat_map(|t| (0..GROUPS).map(move |g| (t, g))) {
            let (row, weight, to) = match self.wrong {
                Wrong::OthersWeight => (g, 0, g),
                Wrong::OthersRow => (0, g, g),
                Wrong::Exchanged => (g, g, GROUPS - 1 - g),
                Wrong::Nothing | Wrong::LastTerm => (g, g, g),
            };
            let terms = INNER - usize::from(self.wrong == Wrong::LastTerm && g == 1);
            for o in 0..OUT {
                let term = |i: usize| {
                    self.at(X + 2 * (INNER * (GROUPS * item + row) + i))
                        * self.at(W + 2 * (INNER * (OUT * weight + o) + i))
                };
                let sum: f32 = (0..terms).map(term).sum();
                self.set(Y + 2 * (OUT * (GROUPS * item + to) + o), f64::from(sum));
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

#[test]
fn a_product_by_groups_is_judged_as_the_products_that_it_is() {
    for wrong in [
        Wrong::Nothing,
        Wrong::OthersWeight,
        Wrong::OthersRow,
        Wrong::Exchanged,
        Wrong::LastTerm,
    ] {
        let mut h = Host::new(wrong);
        let before = h.bytes.clone();
        let said = check(&mut h).expect("asked");
        assert!(h.bytes == before, "{wrong:?}: what was written goes back");
        assert_eq!(
            said.faults.is_empty(),
            wrong == Wrong::Nothing,
            "{wrong:?}: {said:?}"
        );
        if wrong == Wrong::Nothing {
            assert!(said.missed.is_empty(), "{said:?}");
            assert!(said.compared >= (GROUPS * OUT * ITEMS) as u64);
            let shown = said
                .caught
                .iter()
                .filter(|x| x.contains("last-term-left-out"));
            assert_eq!(shown.count(), GROUPS, "in each group: {:?}", said.caught);
        }
    }
}

/// Whatever is no such step alone stays as it was, and a part that is not there is an error.
#[test]
fn another_shape_stays() {
    let same = |s: Shape| {
        let was = format!("{s:?}");
        assert_eq!(format!("{:?}", ungrouped(s).expect("a shape")), was);
    };
    let mut plain = grouped();
    plain.steps[0].id = "coral/matmul".into();
    same(plain);
    // The row goes to another output too.
    let mut read_twice = grouped();
    let copy = Out {
        of: OpArg::Input(0),
        ..read_twice.outputs[0].clone()
    };
    read_twice.outputs.push(copy);
    same(read_twice);
    let mut short = grouped();
    short.steps[0].words[2] += 1;
    assert!(ungrouped(short).is_err());
}

/// **Codes with scales are parted with their scales**: runs of 8 codes, one scale for each run of a
/// row and one for every two rows of a weight.
#[test]
fn codes_keep_their_scales() {
    let run = |at: u64, k: u64| Span {
        gpu: 0,
        at: at + 8 * k,
        bytes: 8,
    };
    let scale = |at: u64, k: u64| Span {
        gpu: 0,
        at: at + 4 * k,
        bytes: 4,
    };
    let coded = |at: u64, runs: u64, of: &dyn Fn(u64) -> u64| {
        let codes = (0..runs).map(|k| run(at, k)).collect();
        let scales = (0..runs).map(|k| scale(at + 0x800, of(k))).collect();
        coded::place(codes, scales).expect("a place")
    };
    let mut s = grouped();
    (s.items, s.outputs[0].places) = (1, vec![place(Y, GROUPS * OUT)]);
    let runs = (INNER / 8) as u64;
    s.ports[0].places = places::own(vec![coded(0x4000, 2 * runs, &|k| k)]);
    // The run `k` of the weight is of row `k / runs`, and two rows share a scale.
    let block = |k: u64| k / runs / 2 * runs + k % runs;
    s.ports[1].places = places::own(vec![coded(0x8000, (GROUPS * OUT) as u64 * runs, &block)]);
    s.ports.iter_mut().for_each(|p| p.elem = Elem::Scaled);
    let s = ungrouped(s).expect("a shape");
    assert_eq!((s.steps.len(), s.ports.len(), s.outputs.len()), (2, 4, 2));
    let second = &s.ports[2].places[0];
    assert_eq!(second.first(), Some(&run(0x4000, runs)));
    assert_eq!(second.last(), Some(&scale(0x4800, 2 * runs - 1)));
    let weight = &s.ports[3].places[0];
    let (rows, first) = (OUT as u64 * runs, block(OUT as u64 * runs));
    assert_eq!(
        (weight.len() as u64, weight[0]),
        (2 * rows, run(0x8000, rows))
    );
    assert_eq!(weight[weight.len() / 2], scale(0x8800, first));
}

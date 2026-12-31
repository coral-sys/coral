//! **An attention that is right for each text to some length and wrong beyond is told by the
//! values' check**, by the one set of made numbers that shows it: the units are on host memory, and
//! the kernel is a stand-in with the fault of AMD's paged attention. That one went from a tile of
//! keys to the next by a factor that lost a little of itself, the more the larger the scores were:
//! with common scores no text is long enough to show it, and with the largest no short one is. What
//! says that a contract was not asked with such a text is in `qualify_decide/longest_text.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(clippy::cast_possible_truncation, reason = "a made number's bits")]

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
#[allow(dead_code, reason = "its parts are tested in engine_values.rs")]
mod values;

use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use coral_oracle::questions::SETS_AT_THE_LONGEST;
use ranges::Span;
use values::{check, sets_at_the_longest, Out, Port, Said, Shape, Unit, R};

const BF16: Elem = Elem::Bf16;
/// The first address.
const BASE: u64 = 0x1000;
/// The heads, those of the keys, and the numbers of a head.
const HEADS: usize = 2;
const KV: usize = 1;
const DIM: usize = 16;
/// To how many keys the planted kernel is right, and from which score on it is wrong beyond.
const RIGHT_TO: usize = 32_000;
const LARGE: f64 = 1_000.0;

/// The attention of a step over texts of so many keys, one row each.
struct Texts {
    shape: Shape,
    bytes: Vec<u8>,
    /// Whether the kernel has the planted fault.
    planted: bool,
}

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at - BASE).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

impl Texts {
    fn new(keys: &[usize], planted: bool) -> Texts {
        let mut bytes: Vec<u8> = vec![];
        let mut place = |n: usize| {
            let at = Span {
                gpu: 0,
                at: BASE + bytes.len() as u64,
                bytes: 2 * n as u64,
            };
            bytes.extend((0..n).flat_map(|i| BF16.encode(((i * 37 % 251) as f64 - 125.0) / 64.0)));
            vec![at]
        };
        let mut each =
            |n: &dyn Fn(usize) -> usize| keys.iter().map(|k| place(n(*k))).collect::<Vec<_>>();
        let (q, k, v) = (
            each(&|_| HEADS * DIM),
            each(&|k| k * KV * DIM),
            each(&|k| k * KV * DIM),
        );
        let out = each(&|_| HEADS * DIM);
        let port = |places| Port {
            elem: BF16,
            shared: false,
            still: false,
            places: values::places::own(places),
            largest: None,
        };
        let words = [1, HEADS, KV, DIM, 0, 0, 0, 0].map(|w| w as u64).to_vec();
        let args = vec![OpArg::Input(0), OpArg::Input(1), OpArg::Input(2)];
        let shape = Shape {
            steps: vec![UnitStep {
                id: "coral/attention".into(),
                words,
                args,
            }],
            ports: vec![port(q), port(k), port(v)],
            outputs: vec![Out {
                of: OpArg::Body(0),
                elem: BF16,
                places: out,
            }],
            items: keys.len(),
            requests: (0..keys.len()).collect(),
            carried: None,
            absent: vec![],
            target: String::new(),
        };
        Texts {
            shape,
            bytes,
            planted,
        }
    }

    fn numbers(&self, port: usize, item: usize) -> Vec<f64> {
        BF16.values(&self.bytes[range(self.shape.ports[port].places[item][0])])
    }

    fn row(&self, item: usize) -> Vec<u8> {
        let [q, k, v] = [0, 1, 2].map(|p| self.numbers(p, item));
        let (keys, root) = (k.len() / (KV * DIM), (DIM as f64).sqrt());
        let mut out = vec![];
        for h in 0..HEADS {
            let ask = &q[h * DIM..][..DIM];
            let of = |j: usize| (j * KV + h * KV / HEADS) * DIM;
            let score = |j: usize| {
                ask.iter()
                    .zip(&k[of(j)..][..DIM])
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / root
            };
            let scores: Vec<f64> = (0..keys).map(score).collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut sum, mut all) = (vec![0f64; DIM], 0f64);
            for (j, score) in scores.iter().enumerate() {
                let weight = (score - top).exp();
                all += weight;
                sum.iter_mut()
                    .zip(&v[of(j)..][..DIM])
                    .for_each(|(s, v)| *s += weight * v);
            }
            let lost = if self.planted && keys > RIGHT_TO && top > LARGE {
                1.1
            } else {
                1.0
            };
            sum.iter()
                .for_each(|s| out.extend(BF16.encode(lost * s / all)));
        }
        out
    }
}

impl Unit for Texts {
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
        for item in 0..self.shape.items {
            let out = self.row(item);
            self.bytes[range(self.shape.outputs[0].places[item][0])].copy_from_slice(&out);
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

fn said(keys: &[usize], planted: bool) -> Said {
    let said = check(&mut Texts::new(keys, planted)).unwrap_or_else(|_| panic!("asked"));
    println!(
        "{keys:?}, planted {planted}: {:?}; {:?}; {:?}",
        said.faults, said.asked, said.open
    );
    said
}

/// The line that each set of numbers was judged at the longest text.
fn all_sets(said: &Said) -> bool {
    let line = said
        .asked
        .iter()
        .find(|x| x.starts_with(SETS_AT_THE_LONGEST));
    line.is_some_and(|x| {
        ["large", "orderly", "random", "spread"]
            .iter()
            .all(|set| x.contains(set))
    })
}

#[test]
fn a_kernel_that_is_right_to_32000_tokens_is_told_at_a_longer_text() {
    let right = said(&[300, 40_000], false);
    assert!(
        right.faults.is_empty() && all_sets(&right),
        "{:?}; {:?}",
        right.faults,
        right.asked
    );
    // The very kernel, in a step of shorter texts: nothing tells it there, and each set was asked.
    let short = said(&[300, 20_000], true);
    assert!(
        short.faults.is_empty() && all_sets(&short),
        "{:?}; {:?}",
        short.faults,
        short.asked
    );
    let long = said(&[300, 40_000], true);
    assert!(!long.faults.is_empty(), "it is told");
    let by_the_large = |x: &String| x.starts_with("large, request 1") && x.contains("item 1");
    assert!(
        long.faults.iter().all(by_the_large),
        "by the one set, and at the long text alone: {:?}",
        long.faults
    );
}

/// **A set that was judged at shorter texts alone leaves the question open**, by its name; a unit
/// without such sets has no such question.
#[test]
fn a_set_that_missed_the_longest_text_is_named() {
    let of = |sets: &[(&str, usize)]| {
        let mut said = Said {
            sets: sets.iter().map(|x| (x.0.to_string(), x.1)).collect(),
            ..Said::default()
        };
        sets_at_the_longest(&mut said, 64);
        (said.asked, said.open)
    };
    let (asked, open) = of(&[("large", 64), ("orderly", 64)]);
    assert!(
        open.is_empty() && matches!(&asked[..], [x] if x.contains("large, orderly")),
        "{asked:?}; {open:?}"
    );
    let (asked, open) = of(&[("large", 32), ("orderly", 64), ("random", 0)]);
    assert!(
        asked.is_empty() && matches!(&open[..], [x] if x.contains("not large, random")),
        "{asked:?}; {open:?}"
    );
    assert_eq!(of(&[]), (vec![], vec![]));
}

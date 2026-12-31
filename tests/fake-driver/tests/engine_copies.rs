//! **A kernel that runs once on each GPU over copies of the same numbers**
//! (`graph_order/engine/values_copies.rs`, and the values' check over such a unit), on host memory:
//! four pretend GPUs, each with its copy at another address. What is made for the port has to stand
//! on each of them; a copy that differs from the start, a GPU that reads its copy wrongly, one that
//! writes a wrong result and one that reads another GPU's copy are each told. No GPU is here; the
//! check runs on a card through the engine part (`values_on.rs`).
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
#[allow(
    dead_code,
    reason = "the rest of the check is tested in engine_values.rs"
)]
mod values;

use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use ranges::Span;
use std::collections::BTreeMap;
use values::copies::{one_copy_alone, Copies, EachGpu};
use values::places::{own, Place};
use values::{check, Out, Port, Said, Shape, Unit, R};

/// A product of rows of `INNER` numbers with a matrix of `OUT` rows, over `ITEMS` items, once on
/// each of `GPUS`.
const INNER: usize = 64;
const OUT: usize = 8;
const ITEMS: usize = 5;
const GPUS: usize = 4;
/// Where things lie on GPU 0: the rows, the matrix, the results. On GPU `g` all lie `g * SHIFT`
/// higher.
const X: usize = 0;
const W: usize = X + 2 * INNER * ITEMS;
const Y: usize = W + 2 * INNER * OUT;
const END: usize = Y + 2 * OUT * ITEMS;
const SHIFT: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// This GPU reads its copy of the rows one number on.
    Read(usize),
    /// It adds 1 to one number of its results.
    Write(usize),
    /// It reads the rows of GPU 0 and not its own copy: right by all numbers, for they are the
    /// same.
    Other(usize),
}

struct Four {
    gpus: Vec<Vec<u8>>,
    copies: Copies,
    wrong: Wrong,
    /// Each GPU adds what the next one has: the unit hands numbers on.
    hands_on: bool,
}

fn span(gpu: usize, at: usize, numbers: usize) -> Span {
    Span {
        gpu,
        at: (at + gpu * SHIFT) as u64,
        bytes: 2 * numbers as u64,
    }
}

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

fn rows(gpu: usize) -> Vec<Place> {
    own((0..ITEMS)
        .map(|i| vec![span(gpu, X + 2 * INNER * i, INNER)])
        .collect())
}

fn matrix(gpu: usize) -> Vec<Place> {
    own(vec![vec![span(gpu, W, INNER * OUT)]])
}

fn results(gpu: usize) -> Vec<Vec<Span>> {
    (0..ITEMS)
        .map(|i| vec![span(gpu, Y + 2 * OUT * i, OUT)])
        .collect()
}

impl Four {
    fn new(wrong: Wrong) -> Four {
        let mut copies = Copies::default();
        for g in 1..GPUS {
            copies.add(&rows(0), &rows(g)).expect("the rows' copy");
            copies.add(&matrix(0), &matrix(g)).expect("the matrix's");
        }
        copies.check().expect("copies that can be written");
        let mut four = Four {
            gpus: vec![vec![0; END + GPUS * SHIFT]; GPUS],
            copies,
            wrong,
            hands_on: false,
        };
        for g in 0..GPUS {
            for i in 0..INNER * ITEMS {
                four.set(g, X + 2 * i, ((i * 37 % 61) as f64 - 30.0) / 32.0);
            }
            for i in 0..INNER * OUT {
                four.set(g, W + 2 * i, ((i * 53 % 97) as f64 - 48.0) / 256.0);
            }
        }
        four
    }

    fn set(&mut self, gpu: usize, at: usize, x: f64) {
        self.gpus[gpu][range(span(gpu, at, 1))].copy_from_slice(&Elem::Bf16.encode(x));
    }

    fn at(&self, gpu: usize, at: usize) -> f32 {
        Elem::Bf16
            .get(&self.gpus[gpu][range(span(gpu, at, 1))], 0)
            .expect("a number") as f32
    }
}

impl EachGpu for Four {
    fn read(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of
            .iter()
            .map(|s| self.gpus[s.gpu][range(*s)].to_vec())
            .collect())
    }

    fn write(&mut self, all: &[(Span, &[u8])]) -> R<()> {
        for (at, bytes) in all {
            self.gpus[at.gpu][range(*at)].copy_from_slice(bytes);
        }
        Ok(())
    }

    fn launch(&mut self) -> R<()> {
        for g in 0..GPUS {
            let from = if self.wrong == Wrong::Other(g) { 0 } else { g };
            let on = usize::from(self.wrong == Wrong::Read(g));
            for item in 0..ITEMS {
                for o in 0..OUT {
                    let term = |i: usize| {
                        self.at(from, X + 2 * (INNER * item + (i + on) % INNER))
                            * self.at(g, W + 2 * (INNER * o + i))
                    };
                    let mut sum: f32 = (0..INNER).map(term).sum();
                    if self.wrong == Wrong::Write(g) && (item, o) == (2, 3) {
                        sum += 1.0;
                    }
                    if self.hands_on {
                        sum += self.at((g + 1) % GPUS, X + 2 * INNER * item);
                    }
                    self.set(g, Y + 2 * (OUT * item + o), f64::from(sum));
                }
            }
        }
        Ok(())
    }
}

impl Unit for Four {
    fn shape(&self) -> R<Shape> {
        let port = |shared, places| Port {
            elem: Elem::Bf16,
            shared,
            still: false,
            places,
            largest: None,
        };
        // As `values_on.rs` says of a copy: no operator reads it, and it has no place of its own.
        let mut ports = vec![port(false, rows(0)), port(true, matrix(0))];
        ports.extend(
            (1..GPUS).flat_map(|_| [0, 1].map(|_| port(false, vec![Place::default(); ITEMS]))),
        );
        let absent = (0..ports.len()).map(|p| p > 1).collect();
        Ok(Shape {
            steps: vec![UnitStep {
                id: "coral/matmul".into(),
                words: vec![1, OUT as u64, INNER as u64, 0],
                args: vec![OpArg::Input(0), OpArg::Input(1)],
            }],
            ports,
            outputs: (0..GPUS)
                .map(|g| Out {
                    of: OpArg::Body(0),
                    elem: Elem::Bf16,
                    places: results(g),
                })
                .collect(),
            items: ITEMS,
            requests: vec![],
            carried: None,
            absent,
            target: String::new(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.read(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        let all = self.copies.with(&[(at, bytes)])?;
        self.write(&all)
    }

    fn run(&mut self) -> R<()> {
        self.launch()
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// What the check says, and that the memory is as it was but for the results, which it does not own
/// where they were wrong.
fn said(four: &mut Four) -> Said {
    let before = four.gpus.clone();
    let said = check(four).expect("asked");
    assert!(four.gpus == before, "{:?}: all goes back", four.wrong);
    said
}

/// The control of the copies alone.
fn controlled(four: &mut Four) -> Said {
    let before = four.gpus.clone();
    let by_gpu: BTreeMap<usize, Vec<(Elem, Span)>> = (1..GPUS)
        .map(|g| (g, vec![(Elem::Bf16, span(g, X, INNER * ITEMS))]))
        .collect();
    let results: Vec<Span> = (0..GPUS).flat_map(results).flatten().collect();
    let made = |elem: Elem| {
        (0..97u32)
            .flat_map(|k| elem.encode(f64::from(k * 31 % 61) / 32.0 - 1.0))
            .collect()
    };
    let (mut said, together) = (Said::default(), four.hands_on);
    one_copy_alone(four, &by_gpu, &results, (&made, together), &mut said).expect("asked");
    assert!(four.gpus == before, "{:?}: all goes back", four.wrong);
    said
}

#[test]
fn a_right_unit_passes_on_every_gpu_and_shows_every_listed_mistake() {
    let mut four = Four::new(Wrong::Nothing);
    let copies = four.copies.clone();
    assert_eq!(copies.unlike(&mut four), Ok(None));
    let said = said(&mut four);
    assert!(
        said.faults.is_empty() && said.missed.is_empty() && !said.caught.is_empty(),
        "{said:?}"
    );
    let control = controlled(&mut four);
    assert_eq!(
        (
            control.caught.len(),
            control.missed.len(),
            control.faults.len()
        ),
        (GPUS - 1, 0, 0),
        "{control:?}"
    );
}

/// The made numbers have to stand on every GPU: written on GPU 0 alone, the right kernels of the
/// others are told as wrong.
#[test]
fn numbers_on_one_gpu_alone_say_nothing_of_the_others() {
    let mut four = Four::new(Wrong::Nothing);
    four.copies = Copies::default();
    let faults = said(&mut four).faults;
    for g in 1..GPUS {
        let out = format!("output {g} ");
        assert!(faults.iter().any(|f| f.contains(&out)), "{faults:?}");
    }
    assert!(
        !faults.iter().any(|f| f.contains("output 0 ")),
        "{faults:?}"
    );
}

/// **One number other in one GPU's copy, before anything is laid**, is told with its GPU and its
/// address.
#[test]
fn a_copy_that_differs_is_named() {
    for (gpu, at) in [(2, X + 2 * (INNER * 3 + 7)), (3, W + 2 * 11)] {
        let mut four = Four::new(Wrong::Nothing);
        four.set(gpu, at, 7.0);
        let copies = four.copies.clone();
        let why = copies.unlike(&mut four).expect("read").expect("a fault");
        let place = span(gpu, at, 1).at;
        let near = [place, place + 1].map(|at| {
            format!("GPU {gpu}'s copy has").to_string()
                + &format!(" {:02x} at {at:x},", four.gpus[gpu][at as usize])
        });
        assert!(near.iter().any(|x| why.contains(x)), "{why}: {near:?}");
    }
}

/// On a pretend card no kernel made the copies: they are laid alike for the question, and what
/// stood there goes back byte for byte.
#[test]
fn copies_that_no_kernel_made_are_laid_alike_and_put_back() {
    let mut four = Four::new(Wrong::Nothing);
    four.set(1, X + 2 * 5, 3.0);
    four.set(3, W + 2 * 40, -9.0);
    let (before, copies) = (four.gpus.clone(), four.copies.clone());
    let stood = copies.lay_alike(&mut four).expect("laid");
    assert_eq!(
        stood.iter().map(|x| x.0.gpu).collect::<Vec<_>>(),
        [1, 3],
        "the copies that differ, and no other"
    );
    assert_eq!(copies.unlike(&mut four), Ok(None));
    assert!(check(&mut four).expect("asked").faults.is_empty());
    let back: Vec<(Span, &[u8])> = stood.iter().map(|(s, b)| (*s, &b[..])).collect();
    four.write(&back).expect("written");
    assert!(four.gpus == before, "all goes back");
}

/// **A kernel that is wrong on one GPU alone is told at that GPU's results**: one that reads its
/// copy wrongly, and one that writes a wrong number. The check holds the first GPU's result against
/// the exact numbers and those of the others, which are the same node's, against that one: so a
/// fault of GPU 0 is told at every output, and one of another GPU at its own alone.
#[test]
fn a_wrong_kernel_on_one_gpu_is_named() {
    for wrong in (0..GPUS).flat_map(|g| [Wrong::Read(g), Wrong::Write(g)]) {
        let (Wrong::Read(g) | Wrong::Write(g)) = wrong else {
            panic!("not one of these")
        };
        let faults = said(&mut Four::new(wrong)).faults;
        let told = |out: usize, how: &str| {
            let at = format!("output {out} ");
            faults.iter().any(|f| f.contains(&at) && f.contains(how))
        };
        for out in 0..GPUS {
            assert_eq!(
                told(out, ""),
                g == 0 || out == g,
                "{wrong:?}, output {out}: {faults:?}"
            );
        }
        if g == 0 {
            assert!(told(0, "vs reference"), "{wrong:?}: {faults:?}");
        }
        for out in 1..GPUS {
            let beside_the_first = told(out, "another output holds another number");
            assert_eq!(beside_the_first, told(out, ""), "{wrong:?}: {faults:?}");
        }
    }
}

/// **A kernel that reads another GPU's copy is right by every number**, for all copies have the
/// same; the control alone tells it.
#[test]
fn a_kernel_that_reads_another_gpus_copy_is_told_by_the_control() {
    let mut four = Four::new(Wrong::Other(2));
    assert!(said(&mut four).faults.is_empty());
    let control = controlled(&mut four);
    assert!(
        control.missed.len() == 1 && control.missed[0].contains("GPU 2's copy"),
        "{control:?}"
    );
}

/// Where a unit hands numbers on, another GPU's results change with a copy, and that is right;
/// where it does not, it is told.
#[test]
fn a_unit_that_hands_numbers_on_may_change_other_results() {
    let mut four = Four::new(Wrong::Nothing);
    four.hands_on = true;
    let control = controlled(&mut four);
    assert!(
        control.faults.is_empty() && control.missed.is_empty(),
        "{control:?}"
    );
    // The same unit, said to hand nothing on.
    let by_gpu = BTreeMap::from([(1, vec![(Elem::Bf16, span(1, X, INNER * ITEMS))])]);
    let results: Vec<Span> = (0..GPUS).flat_map(results).flatten().collect();
    let made = |elem: Elem| elem.encode(1.5);
    let mut said = Said::default();
    one_copy_alone(&mut four, &by_gpu, &results, (&made, false), &mut said).expect("asked");
    assert!(
        said.faults.len() == 1 && said.faults[0].contains("another GPU's results"),
        "{said:?}"
    );
}

fn at(gpu: usize, at: u64, bytes: u64) -> Span {
    Span { gpu, at, bytes }
}

/// The pieces of a port and of its copy need not be cut alike: byte `n` of the one goes with byte
/// `n` of the other.
#[test]
fn lists_of_other_cuts_go_together_byte_by_byte() {
    let mut copies = Copies::default();
    copies
        .add(
            &own(vec![vec![at(0, 100, 6), at(0, 200, 4)]]),
            &own(vec![vec![at(1, 50, 2), at(1, 70, 8)]]),
        )
        .expect("ten bytes each");
    let bytes: Vec<u8> = (0..10).collect();
    let laid = copies
        .with(&[(at(0, 100, 6), &bytes[..6]), (at(0, 200, 4), &bytes[6..])])
        .expect("copies");
    let mut there: Vec<(u64, u8)> = laid
        .iter()
        .filter(|x| x.0.gpu == 1)
        .flat_map(|(s, b)| (s.at..s.end()).zip(b.iter().copied()))
        .collect();
    there.sort_unstable();
    let want: Vec<(u64, u8)> = (50..52).chain(70..78).zip(0..10).collect();
    assert_eq!(there, want);
    // A piece in the middle takes its own bytes alone, and one beside the port none.
    assert_eq!(copies.of(at(0, 102, 2)), Ok(vec![(0..2, at(1, 70, 2))]));
    assert_eq!(copies.of(at(0, 98, 4)), Ok(vec![(2..4, at(1, 50, 2))]));
    assert_eq!(copies.of(at(0, 204, 9)), Ok(vec![]));
    assert_eq!(copies.of(at(2, 100, 6)), Ok(vec![]));
}

/// Two rows that read one page have one copy of it; each is written once.
#[test]
fn rows_of_one_page_share_its_copy() {
    let mut copies = Copies::default();
    let page = |gpu, from| vec![vec![at(gpu, from, 8)], vec![at(gpu, from, 6)]];
    copies
        .add(&own(page(0, 0)), &own(page(1, 32)))
        .expect("the same sizes");
    assert_eq!(copies.check(), Ok(()));
    assert_eq!(copies.pairs(), Ok(vec![(at(0, 0, 8), at(1, 32, 8))]));
}

#[test]
fn copies_that_cannot_all_be_written_are_refused() {
    let one = |own_at, copy_at| (own(vec![vec![at(0, own_at, 4)]]), own(vec![vec![copy_at]]));
    // One byte that is the copy of two.
    let mut copies = Copies::default();
    for (a, b) in [one(0, at(1, 64, 4)), one(8, at(1, 66, 4))] {
        copies.add(&a, &b).expect("four bytes each");
    }
    let why = copies.check().expect_err("a copy of two places");
    assert!(why.contains("a copy of two places"), "{why}");
    // A byte of a port that is another's copy.
    let mut copies = Copies::default();
    for (a, b) in [
        one(0, at(1, 64, 4)),
        (own(vec![vec![at(1, 64, 4)]]), own(vec![vec![at(2, 0, 4)]])),
    ] {
        copies.add(&a, &b).expect("four bytes each");
    }
    let why = copies.check().expect_err("a port over a copy");
    assert!(why.contains("the copy of another"), "{why}");
    // Another number of bytes, and another number of items.
    let mut copies = Copies::default();
    let why = copies
        .add(&own(vec![vec![at(0, 0, 4)]]), &own(vec![vec![at(1, 0, 6)]]))
        .expect_err("two sizes");
    assert!(why.contains("item 0 reads 4 bytes, and 6"), "{why}");
    let why = copies
        .add(&own(vec![vec![at(0, 0, 4)]]), &[])
        .expect_err("no items");
    assert!(why.contains("1 items and a copy for 0"), "{why}");
}

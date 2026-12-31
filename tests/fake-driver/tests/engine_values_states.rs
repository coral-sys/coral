//! **The values' check of a layer that keeps two states side by side**, on host memory: a recurrent
//! layer in one text, from the convolution to the row in FP8 codes. A right kernel passes and shows
//! every listed mistake; one that goes wrong with either state alone is refused, and by the name of
//! that state. No GPU is here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "a stand-in for a kernel's memory, which is small"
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
    reason = "what the open server alone calls is tested in engine_values.rs"
)]
mod values;

use coral_oracle::fused::{kernel, Hidden, UnitStep};
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::{Members, OpArg, Term};
use coral_oracle::unit::{UnitInputs, UnitOutput};
use ranges::Span;
use values::runs::{Carried, State, NONE, OLD};
use values::{check, Out, Port, Said, Shape, Stop, Unit, R};

/// The first address.
const BASE: u64 = 0x1000;
const HEADS: usize = 2;
const V_HEADS: usize = 4;
/// The width of a key and of a value.
const K: usize = 32;
const DIM: usize = 2 * HEADS * K + V_HEADS * K;
const TAPS: usize = 3;
const WIDTH: usize = V_HEADS * K;
/// Codes that share a scale.
const GROUP: usize = 64;
/// The rows that the kernel takes at once.
const BLOCK: usize = 8;

/// Which of the two states: the convolution's last inputs, or what the rule keeps.
const INPUTS: usize = 0;
const RULE: usize = 1;

/// What the kernel does wrong with one state, or with the row that it leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// Each block of rows starts from none.
    LostAtBlock(usize),
    /// Each block of rows starts from what the run started from.
    TakenAgain(usize),
    /// The last row of each block does not go into it.
    LeavesOneOut(usize),
    /// A request takes the next one's.
    NextState(usize),
    /// A request without one takes what stands in its row of the store.
    StateFromNobody(usize),
    /// A request that has one starts from none.
    StateForNone(usize),
    /// The new one is not written.
    NotStored(usize),
    /// Each block's scale is written where the next one's belongs.
    ScalesExchanged,
    /// A row's codes are those of the row before it.
    CodesOneLate,
    /// One code of the first row is another one: these of its bits stay, and these are turned.
    OneCode(u8, u8),
    /// No kernel runs.
    NoKernel,
}

/// Numbers of one format, `row` of them an item, from byte `at` on.
#[derive(Clone, Copy)]
struct Tensor {
    at: usize,
    elem: Elem,
    row: usize,
}

impl Tensor {
    fn place(&self, item: usize) -> Vec<Span> {
        let bytes = self.row * self.elem.bytes();
        vec![span(self.at + item * bytes, bytes)]
    }
}

fn span(at: usize, bytes: usize) -> Span {
    Span {
        gpu: 0,
        at: BASE + at as u64,
        bytes: bytes as u64,
    }
}

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at - BASE).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

/// A recurrent layer over requests of `runs` rows, each with its states or without.
struct Layer {
    wrong: Wrong,
    runs: Vec<(usize, bool)>,
    bytes: Vec<u8>,
    /// A store for each state, a row for what each request reads and one for what it leaves.
    stores: [Tensor; 2],
    /// What each row brings, and what all share.
    rows: Vec<Tensor>,
    shared: Vec<Tensor>,
    /// The codes by row, and the scales by block and then by row.
    codes: Tensor,
    scales: usize,
}

impl Layer {
    fn new(wrong: Wrong, runs: &[(usize, bool)]) -> Layer {
        let n: usize = runs.iter().map(|r| r.0).sum();
        let units = 2 * runs.len();
        let mut end = 0;
        let mut tensor = |elem: Elem, row: usize, rows: usize| {
            let t = Tensor { at: end, elem, row };
            end += row * rows * elem.bytes();
            t
        };
        let stores = [
            tensor(Elem::Bf16, DIM * TAPS, units),
            tensor(Elem::F32, V_HEADS * K * K, units),
        ];
        let rows: Vec<Tensor> = [DIM, V_HEADS, V_HEADS, WIDTH]
            .iter()
            .map(|row| tensor(Elem::Bf16, *row, n))
            .collect();
        let shared: Vec<Tensor> = [DIM * (TAPS + 1), V_HEADS, V_HEADS, K]
            .iter()
            .map(|row| tensor(Elem::Bf16, *row, 1))
            .collect();
        let codes = tensor(Elem::E4m3, WIDTH, n);
        let scales = tensor(Elem::F32, n, WIDTH / GROUP).at;
        let mut layer = Layer {
            wrong,
            runs: runs.to_vec(),
            bytes: vec![0; end],
            stores,
            rows,
            shared,
            codes,
            scales,
        };
        let all = (layer.stores.iter().map(|t| (*t, units)))
            .chain(layer.rows.iter().map(|t| (*t, n)))
            .chain(layer.shared.iter().map(|t| (*t, 1)))
            .collect::<Vec<_>>();
        for (t, items) in all {
            let x: Vec<f64> = (0..t.row * items)
                .map(|i| ((i * 37 + t.at) % 61) as f64 / 32.0 - 0.9)
                .collect();
            layer.set(
                &[span(t.at, t.row * items * t.elem.bytes())],
                &t.elem.stored(&x),
            );
        }
        layer
    }

    fn set(&mut self, at: &[Span], bytes: &[u8]) {
        let mut from = 0;
        for s in at {
            let r = range(*s);
            let n = r.len();
            self.bytes[r].copy_from_slice(&bytes[from..from + n]);
            from += n;
        }
    }

    fn numbers(&self, t: Tensor, item: usize) -> Vec<f64> {
        t.elem.values(&self.bytes[range(t.place(item)[0])])
    }

    /// Where row `t` has its codes and their scales.
    fn coded(&self, t: usize) -> Vec<Span> {
        let n: usize = self.runs.iter().map(|r| r.0).sum();
        let runs = (0..WIDTH / GROUP)
            .map(|g| span(self.codes.at + t * WIDTH + g * GROUP, GROUP))
            .collect();
        let scales = (0..WIDTH / GROUP)
            .map(|g| span(self.scales + (g * n + t) * 4, 4))
            .collect();
        coded::place(runs, scales).expect("a place of codes")
    }

    fn steps() -> Vec<UnitStep> {
        let step = |id: &str, words: &[usize], args: &[OpArg]| UnitStep {
            id: id.into(),
            words: words.iter().map(|x| *x as u64).collect(),
            args: args.to_vec(),
        };
        let (port, of) = (OpArg::Input, OpArg::Body);
        let rule = [HEADS, V_HEADS, K, K, 1, 1_000_000];
        vec![
            step("coral/conv-shift", &[DIM, TAPS], &[port(0), port(2)]),
            step(
                "coral/conv-step",
                &[DIM, TAPS, 0],
                &[port(0), port(2), port(6)],
            ),
            step(
                "coral/gated-delta",
                &rule,
                &[port(1), of(1), port(3), port(4), port(7), port(8)],
            ),
            step(
                "coral/gated-delta-read",
                &[&rule[..], &[0]].concat(),
                &[of(2), of(1)],
            ),
            step(
                "coral/rms-norm",
                &[V_HEADS, K, 1, 1_000_000, 0],
                &[of(3), port(9)],
            ),
            step("coral/gated-silu", &[WIDTH, 0], &[port(5), of(4)]),
            step("coral/quant-fp8-e4m3", &[1, WIDTH, GROUP, 0], &[of(5)]),
        ]
    }

    /// One row: the two states after it, and its numbers in codes.
    fn step(&self, item: usize, states: &[Vec<f64>; 2]) -> ([Vec<f64>; 2], Vec<f64>) {
        let own: Vec<Vec<f64>> = self.rows.iter().map(|t| self.numbers(*t, item)).collect();
        let shared: Vec<Vec<f64>> = self.shared.iter().map(|t| self.numbers(*t, 0)).collect();
        let all = states.iter().chain(&own).chain(&shared);
        let inputs = UnitInputs(all.map(|x| one_or_none(x)).collect());
        let outputs =
            [(0, Elem::Bf16), (2, Elem::F32), (6, Elem::Scaled)].map(|(j, elem)| UnitOutput {
                of: OpArg::Body(j),
                elem,
            });
        let made = kernel(&Layer::steps(), &outputs, &[inputs], Hidden::Rounded, None)
            .expect("a right kernel");
        let of = |o: usize| outputs[o].elem.values(&made[0].0[o].0);
        ([of(0), of(1)], of(2))
    }

    fn reads(r: usize) -> usize {
        2 * r
    }

    /// The first request works in place.
    fn writes(r: usize) -> usize {
        if r == 0 {
            0
        } else {
            2 * r + 1
        }
    }
}

/// One tensor, or none where there are no numbers.
fn one_or_none(values: &[f64]) -> Members<'_> {
    let one = Term {
        values,
        bounds: &[],
    };
    Members(if values.is_empty() { vec![] } else { vec![one] })
}

impl Unit for Layer {
    fn shape(&self) -> R<Shape> {
        let (mut on, mut old, mut new) = (vec![], [vec![], vec![]], [vec![], vec![]]);
        for (r, (len, has)) in self.runs.iter().enumerate() {
            for t in 0..*len {
                on.push(t > 0);
                for (s, store) in self.stores.iter().enumerate() {
                    let at = |here: bool, unit: usize| {
                        if here {
                            store.place(unit)
                        } else {
                            vec![]
                        }
                    };
                    old[s].push(at(t == 0 && *has, Layer::reads(r)));
                    new[s].push(at(t + 1 == *len, Layer::writes(r)));
                }
            }
        }
        let items = on.len();
        let port = |elem, shared, places| Port {
            elem,
            shared,
            still: false,
            places,
            largest: None,
        };
        let states = old.into_iter().zip(&self.stores);
        let own = self.rows.iter().map(|t| {
            let places = (0..items).map(|i| t.place(i).into()).collect();
            port(t.elem, false, places)
        });
        let ports = states
            .map(|(places, t)| port(t.elem, false, places.into_iter().map(Into::into).collect()))
            .chain(own)
            .chain(
                self.shared
                    .iter()
                    .map(|t| port(t.elem, true, vec![t.place(0).into()])),
            )
            .collect();
        let [inputs, rule] = new;
        let out = |j, elem, places| Out {
            of: OpArg::Body(j),
            elem,
            places,
        };
        Ok(Shape {
            steps: Layer::steps(),
            ports,
            outputs: vec![
                out(0, Elem::Bf16, inputs),
                out(2, Elem::F32, rule),
                out(6, Elem::Scaled, (0..items).map(|t| self.coded(t)).collect()),
            ],
            items,
            requests: vec![],
            // A step of one row a request hands no state on.
            carried: on.contains(&true).then_some(Carried {
                states: vec![State { init: 0, step: 0 }, State { init: 1, step: 2 }],
                on,
            }),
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
        let of = |r: usize| [0, 1].map(|s| self.numbers(self.stores[s], Layer::reads(r)));
        let old: Vec<[Vec<f64>; 2]> = (0..self.runs.len()).map(of).collect();
        let (mut item, mut last) = (0, None);
        for (r, (len, has)) in self.runs.clone().into_iter().enumerate() {
            let first = [0, 1].map(|s| match self.wrong {
                Wrong::NextState(at) if at == s && has => old[(r + 1) % old.len()][s].clone(),
                Wrong::StateFromNobody(at) if at == s && !has => {
                    self.numbers(self.stores[s], Layer::writes(r))
                }
                Wrong::StateForNone(at) if at == s => vec![],
                _ if has => old[r][s].clone(),
                _ => vec![],
            });
            let mut states = first.clone();
            for t in 0..len {
                match self.wrong {
                    Wrong::LostAtBlock(s) if t > 0 && t % BLOCK == 0 => states[s] = vec![],
                    Wrong::TakenAgain(s) if t > 0 && t % BLOCK == 0 => {
                        states[s].clone_from(&first[s]);
                    }
                    _ => {}
                }
                let (mut new, row) = self.step(item, &states);
                match self.wrong {
                    Wrong::LeavesOneOut(s) if (t + 1) % BLOCK == 0 && t + 1 < len => {
                        new[s].clone_from(&states[s]);
                    }
                    _ => {}
                }
                states = new;
                let at = self.coded(item);
                let mut bytes = coded::written(&at, &row)?;
                if self.wrong == Wrong::ScalesExchanged {
                    bytes[WIDTH..].rotate_left(4);
                }
                if self.wrong == Wrong::CodesOneLate {
                    std::mem::swap(&mut bytes, last.get_or_insert_with(|| vec![0; WIDTH + 8]));
                }
                if let Wrong::OneCode(stay, turned) = self.wrong {
                    // The code of the largest number of the first row, and no other.
                    let largest = (0..WIDTH).max_by_key(|i| bytes[*i] & 0x7F).unwrap_or(0);
                    if item == 0 {
                        bytes[largest] = (bytes[largest] & stay) ^ turned;
                    }
                }
                self.set(&at, &bytes);
                item += 1;
            }
            for (s, state) in states.iter().enumerate() {
                if self.wrong != Wrong::NotStored(s) {
                    let store = self.stores[s];
                    self.set(&store.place(Layer::writes(r)), &store.elem.stored(state));
                }
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        self.wrong != Wrong::NoKernel
    }
}

/// Requests with states and without, short and longer than the rule's block of 64.
fn requests() -> Vec<(usize, bool)> {
    vec![(66, true), (12, false), (1, true), (1, false), (10, true)]
}

/// What the check says, and that the memory is as it was.
fn said(wrong: Wrong, runs: &[(usize, bool)]) -> Said {
    let mut layer = Layer::new(wrong, runs);
    let before = layer.bytes.clone();
    let said = check(&mut layer).expect("asked");
    println!("{wrong:?}, {runs:?}: {said:#?}");
    assert!(
        layer.bytes == before,
        "{wrong:?}: what was written goes back"
    );
    said
}

/// `what`, as it is said of one of the two states.
fn of(what: &str, s: usize) -> String {
    format!("{what}, of the state at port {s}: by ")
}

#[test]
fn a_right_kernel_passes_and_shows_every_mistake_of_each_state() {
    let said = said(Wrong::Nothing, &requests());
    assert!(
        said.faults.is_empty() && said.missed.is_empty(),
        "{:?} {:?}",
        said.faults,
        said.missed
    );
    let shown = |what: &str| said.caught.iter().any(|x| x.starts_with(what));
    for s in [INPUTS, RULE] {
        for rows in [9, 65] {
            let lost = format!("the state before a row lost, in {rows} rows of a request");
            assert!(shown(&of(&lost, s)), "{lost} {s}: {:?}", said.caught);
        }
        assert!(
            shown(&of(OLD, s)) && shown(&of(NONE, s)),
            "{:?}",
            said.caught
        );
    }
    let (share, at) = said
        .nearest
        .expect("numbers that are held against something");
    assert!(share <= 1.0, "{share} at {at}");
}

/// **A fault with one state alone is a fault**: the other state and its row are right.
#[test]
fn a_kernel_that_goes_wrong_with_either_state_is_refused() {
    type Way = fn(usize) -> Wrong;
    let ways: [Way; 7] = [
        Wrong::LostAtBlock,
        Wrong::TakenAgain,
        Wrong::LeavesOneOut,
        Wrong::NextState,
        Wrong::StateFromNobody,
        Wrong::StateForNone,
        Wrong::NotStored,
    ];
    for wrong in ways.iter().flat_map(|w| [w(INPUTS), w(RULE)]) {
        let said = said(wrong, &requests());
        assert!(!said.faults.is_empty(), "{wrong:?} passes");
    }
}

/// **One wrong code in one row is a fault, and is told by its byte**: the largest number of the row
/// with the other sign, as nothing, and as its half or its double.
#[test]
fn one_wrong_code_is_refused_by_its_place() {
    for (stay, turned) in [(0xFF, 0x80), (0, 0), (0xFF, 0x08)] {
        let said = said(Wrong::OneCode(stay, turned), &requests());
        let told =
            |x: &String| x.contains("item 0 ") && x.contains("output 2 (coral/quant-fp8-e4m3)");
        assert!(
            !said.faults.is_empty() && said.faults.iter().all(told),
            "{:?}",
            said.faults
        );
    }
}

#[test]
fn wrong_codes_and_wrong_scales_are_refused() {
    for wrong in [Wrong::ScalesExchanged, Wrong::CodesOneLate] {
        let said = said(wrong, &requests());
        let row = said.faults.iter().any(|x| x.contains("output 2 "));
        assert!(row, "{wrong:?}: {:?}", said.faults);
    }
}

/// **A step of a row a request asks both states too**: there it is said by the operators alone, for
/// nothing is handed on.
#[test]
fn a_step_of_one_row_a_request_asks_both_states() {
    let runs = [(1, true), (1, false), (1, true)];
    let right = said(Wrong::Nothing, &runs);
    assert!(right.faults.is_empty() && right.missed.is_empty());
    for s in [INPUTS, RULE] {
        for wrong in [Wrong::StateForNone(s), Wrong::NotStored(s)] {
            assert!(!said(wrong, &runs).faults.is_empty(), "{wrong:?} passes");
        }
    }
}

#[test]
fn without_a_kernel_the_oracle_stands_in_its_place() {
    let said = said(Wrong::NoKernel, &requests());
    assert!(said.faults.is_empty(), "{:?}", said.faults);
}

/// **A state that a later step could not go on from is not asked**, by name.
#[test]
fn a_state_that_no_output_holds_is_not_asked() {
    struct Unkept(Layer);
    impl Unit for Unkept {
        fn shape(&self) -> R<Shape> {
            let mut shape = self.0.shape()?;
            shape.outputs.remove(INPUTS);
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
            self.0.kernels_run()
        }
    }
    let why = check(&mut Unkept(Layer::new(Wrong::Nothing, &requests())));
    assert!(
        matches!(&why, Err(Stop::NotAsked(why)) if why == "a state that no output holds"),
        "{:?}",
        why.map(|x| x.open)
    );
}

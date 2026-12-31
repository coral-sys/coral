//! **The values' check of a layer that keeps a state, over the rows of several requests**, on host
//! memory: a right kernel passes and shows every listed mistake, one that does not hand the state
//! on from block to block is told, and what was written goes back. No GPU is here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "a stand-in for a kernel, which computes in 32 bits"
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

use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use ranges::Span;
use values::runs::{Carried, State, NONE, OLD};
use values::tape::{Player, Recorder};
use values::{check, check_own, Out, Port, Said, Shape, Stop, Unit, R};

/// The first address.
const BASE: u64 = 0x1000;
const HEADS: usize = 2;
const V_HEADS: usize = 4;
/// The width of a key and of a value.
const K: usize = 32;
const DIM: usize = 64;
const TAPS: usize = 3;

/// What the kernel does wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// Each block of rows starts from no state.
    LostAtBlock,
    /// Each block of rows starts from the state of the run's start.
    TakenAgain,
    /// Each block from the third on starts from no state.
    LostLater,
    /// The last row of each block does not go into the state.
    LeavesOneOut,
    /// The last row of each block takes the numbers of the first row of the next one.
    TakesTheNext,
    /// A request takes the next one's state.
    NextState,
    /// A request without a state takes what stands in its row of the store.
    StateFromNobody,
    /// A request that has a state starts from none.
    StateForNone,
    /// The new state is not written.
    StateNotStored,
    /// The number of a request's unit is cut to six bits where its state is read, where it is
    /// written, or at both.
    ReadsACutUnit,
    WritesACutUnit,
    CutsTheUnit,
    /// The state on the way is not written, or is that of the row before it, or of the next
    /// request.
    WayNotStored,
    WayOneEarly,
    WayOfAnother,
    /// No kernel runs.
    NoKernel,
}

/// One tensor in memory: numbers of one format, `row` of them an item.
#[derive(Clone, Copy)]
struct Tensor {
    at: usize,
    elem: Elem,
    row: usize,
}

impl Tensor {
    fn place(&self, item: usize) -> Vec<Span> {
        let bytes = self.row * self.elem.bytes();
        vec![Span {
            gpu: 0,
            at: BASE + (self.at + item * bytes) as u64,
            bytes: bytes as u64,
        }]
    }
}

/// A layer over requests of `runs` rows, each with a state or without: the short convolution, or
/// the gated delta rule.
struct Layer {
    delta: bool,
    /// The unit is the step that reads the state alone: the state after a row is another unit's.
    reads_alone: bool,
    wrong: Wrong,
    runs: Vec<(usize, bool)>,
    /// The requests that leave a state on the way too, each with how many of its rows stand before
    /// it. Then the unit has an output for it, whether or not one does.
    ways: Option<Vec<(usize, usize)>>,
    /// By request the unit of the store that it reads and writes, where the test says it.
    units: Option<Vec<usize>>,
    bytes: Vec<u8>,
    /// What each row brings, what all share, the store, and the results.
    rows: Vec<Tensor>,
    shared: Vec<Tensor>,
    store: Tensor,
    out: Tensor,
}

impl Layer {
    fn new(delta: bool, wrong: Wrong, runs: &[(usize, bool)]) -> Layer {
        Layer::with_ways(delta, wrong, runs, None)
    }

    /// Request `r` changes its state in place in unit `on[r]` of a store of `units`.
    fn on_units(
        delta: bool,
        wrong: Wrong,
        runs: &[(usize, bool)],
        (units, on): (usize, &[usize]),
    ) -> Layer {
        Layer {
            units: Some(on.to_vec()),
            ..Layer::of(delta, wrong, runs, (None, units))
        }
    }

    fn with_ways(
        delta: bool,
        wrong: Wrong,
        runs: &[(usize, bool)],
        ways: Option<&[(usize, usize)]>,
    ) -> Layer {
        Layer::of(
            delta,
            wrong,
            runs,
            (ways, if ways.is_some() { 3 } else { 2 } * runs.len()),
        )
    }

    fn of(
        delta: bool,
        wrong: Wrong,
        runs: &[(usize, bool)],
        (ways, units): (Option<&[(usize, usize)]>, usize),
    ) -> Layer {
        let n: usize = runs.iter().map(|r| r.0).sum();
        let mut end = 0;
        let mut tensor = |elem: Elem, row: usize, rows: usize| {
            let t = Tensor { at: end, elem, row };
            end += row * rows * elem.bytes();
            t
        };
        let sizes = if delta {
            vec![2 * HEADS * K + V_HEADS * K, V_HEADS, V_HEADS]
        } else {
            vec![DIM]
        };
        let rows: Vec<Tensor> = sizes
            .iter()
            .map(|row| tensor(Elem::Bf16, *row, n))
            .collect();
        let sizes = if delta {
            vec![V_HEADS, V_HEADS]
        } else {
            vec![DIM * (TAPS + 1)]
        };
        let shared: Vec<Tensor> = sizes
            .iter()
            .map(|row| tensor(Elem::Bf16, *row, 1))
            .collect();
        // A row of the store that each request reads, and one that it writes. The first request
        // works in place.
        let (elem, row) = if delta {
            (Elem::F32, V_HEADS * K * K)
        } else {
            (Elem::Bf16, DIM * TAPS)
        };
        let store = tensor(elem, row, units);
        let out = tensor(Elem::Bf16, if delta { V_HEADS * K } else { DIM }, n);
        let mut layer = Layer {
            delta,
            reads_alone: false,
            wrong,
            runs: runs.to_vec(),
            ways: ways.map(<[_]>::to_vec),
            units: None,
            bytes: vec![0; end],
            rows,
            shared,
            store,
            out,
        };
        let all: Vec<(Tensor, usize)> = (layer.rows.iter().map(|t| (*t, n)))
            .chain(layer.shared.iter().map(|t| (*t, 1)))
            .chain([(store, units), (out, n)])
            .collect();
        for (t, items) in all {
            let x: Vec<f32> = (0..t.row * items)
                .map(|i| ((i * 37 + t.at) % 61) as f32 / 32.0 - 0.9)
                .collect();
            layer.set(t, 0, &x);
        }
        layer
    }

    fn set(&mut self, t: Tensor, item: usize, x: &[f32]) {
        let bytes: Vec<u8> = x
            .iter()
            .flat_map(|x| t.elem.encode(f64::from(*x)))
            .collect();
        self.bytes[range(t.place(item)[0]).start..][..bytes.len()].copy_from_slice(&bytes);
    }

    fn numbers(&self, t: Tensor, item: usize) -> Vec<f32> {
        t.elem
            .values(&self.bytes[range(t.place(item)[0])])
            .iter()
            .map(|x| *x as f32)
            .collect()
    }

    fn reads(&self, r: usize) -> usize {
        self.units.as_ref().map_or(2 * r, |on| on[r])
    }

    fn writes(&self, r: usize) -> usize {
        self.units
            .as_ref()
            .map_or(if r == 0 { 0 } else { 2 * r + 1 }, |on| on[r])
    }

    /// The unit `unit` as the kernel takes it, which has the mistake `one` or the one at both.
    fn taken(&self, unit: usize, one: Wrong) -> usize {
        if self.wrong == one || self.wrong == Wrong::CutsTheUnit {
            unit % 64
        } else {
            unit
        }
    }

    /// Where request `r` leaves its state on the way.
    fn keeps(&self, r: usize) -> usize {
        2 * self.runs.len() + r
    }

    /// How many rows of request `r` stand before that state. 0: it leaves none.
    fn way(&self, r: usize) -> usize {
        self.ways
            .iter()
            .flatten()
            .find(|w| w.0 == r)
            .map_or(0, |w| w.1)
    }

    /// One row: the state after it and its result.
    fn step(&self, item: usize, old: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let rows: Vec<Vec<f32>> = self.rows.iter().map(|t| self.numbers(*t, item)).collect();
        let shared: Vec<Vec<f32>> = self.shared.iter().map(|t| self.numbers(*t, 0)).collect();
        if !self.delta {
            let all = [old, &rows[0]].concat();
            let one = |c: usize| {
                let y: f32 = (0..=TAPS)
                    .map(|i| all[i * DIM + c] * shared[0][c * (TAPS + 1) + i])
                    .sum();
                y / (1.0 + (-y).exp())
            };
            return (all[DIM..].to_vec(), (0..DIM).map(one).collect());
        }
        let unit = |at: usize| {
            let x = &rows[0][at * K..][..K];
            let root = (x.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            x.iter().map(|x| x / root).collect::<Vec<f32>>()
        };
        let (mut new, mut out) = (vec![], vec![]);
        for h in 0..V_HEADS {
            let of = h / (V_HEADS / HEADS);
            let (q, k) = (unit(of), unit(HEADS + of));
            let soft = (rows[2][h] + shared[1][h]).exp().ln_1p();
            let (fade, take) = (
                (-shared[0][h].exp() * soft).exp(),
                1.0 / (1.0 + (-rows[1][h]).exp()),
            );
            for e in 0..K {
                let s: Vec<f32> = old[(h * K + e) * K..][..K]
                    .iter()
                    .map(|s| s * fade)
                    .collect();
                let kept: f32 = s.iter().zip(&k).map(|(s, k)| s * k).sum();
                let by = take * (rows[0][(2 * HEADS + h) * K + e] - kept);
                let s: Vec<f32> = s.iter().zip(&k).map(|(s, k)| s + by * k).collect();
                out.push(s.iter().zip(&q).map(|(s, q)| s * q).sum::<f32>() / (K as f32).sqrt());
                new.extend(s);
            }
        }
        (new, out)
    }
}

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at - BASE).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

impl Unit for Layer {
    fn shape(&self) -> R<Shape> {
        let words = |more: &[u64]| {
            let own = if self.delta {
                vec![HEADS, V_HEADS, K, K, 1, 1_000_000]
            } else {
                vec![DIM, TAPS]
            };
            own.into_iter()
                .map(|x| x as u64)
                .chain(more.iter().copied())
                .collect::<Vec<u64>>()
        };
        let step = |id: &str, words, args| UnitStep {
            id: id.into(),
            words,
            args,
        };
        let input = |of: &[usize]| of.iter().map(|p| OpArg::Input(*p)).collect::<Vec<_>>();
        let mut steps = if self.delta {
            vec![
                step("coral/gated-delta", words(&[]), input(&[0, 1, 2, 3, 4, 5])),
                step(
                    "coral/gated-delta-read",
                    words(&[0]),
                    vec![OpArg::Body(0), OpArg::Input(1)],
                ),
            ]
        } else {
            vec![
                step("coral/conv-shift", words(&[]), input(&[0, 1])),
                step("coral/conv-step", words(&[0]), input(&[0, 1, 2])),
            ]
        };
        let (mut on, mut old, mut new, mut kept) = (vec![], vec![], vec![], vec![]);
        for (r, (len, has)) in self.runs.iter().enumerate() {
            for t in 0..*len {
                on.push(t > 0);
                old.push(if t == 0 && *has {
                    self.store.place(self.reads(r))
                } else {
                    vec![]
                });
                new.push(if t + 1 == *len {
                    self.store.place(self.writes(r))
                } else {
                    vec![]
                });
                kept.push(if t + 1 == self.way(r) {
                    self.store.place(self.keeps(r))
                } else {
                    vec![]
                });
            }
        }
        let items = on.len();
        let port = |t: &Tensor, shared, places| Port {
            elem: t.elem,
            shared,
            still: false,
            places: values::places::own(places),
            largest: None,
        };
        let by_row = |t: &Tensor| (0..items).map(|i| t.place(i)).collect::<Vec<_>>();
        let ports = [port(&self.store, false, old)]
            .into_iter()
            .chain(self.rows.iter().map(|t| port(t, false, by_row(t))))
            .chain(self.shared.iter().map(|t| port(t, true, vec![t.place(0)])))
            .collect();
        let mut outputs = vec![
            Out {
                of: OpArg::Body(0),
                elem: self.store.elem,
                places: new,
            },
            Out {
                of: OpArg::Body(1),
                elem: self.out.elem,
                places: by_row(&self.out),
            },
        ];
        if self.ways.is_some() {
            outputs.insert(
                1,
                Out {
                    of: OpArg::Body(0),
                    elem: self.store.elem,
                    places: kept,
                },
            );
        }
        if self.reads_alone {
            (steps, outputs) = (steps.split_off(1), outputs.split_off(1));
            outputs[0].of = OpArg::Body(0);
        }
        // The contract of a plan with one row a request hands no state on.
        let carried = on.contains(&true).then_some(Carried {
            states: vec![State { init: 0, step: 0 }],
            on,
        });
        Ok(Shape {
            steps,
            ports,
            outputs,
            items,
            requests: vec![],
            carried,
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
        let block = if self.delta { 64 } else { 8 };
        let none = vec![0.0; self.store.row];
        let old =
            |r: usize| self.numbers(self.store, self.taken(self.reads(r), Wrong::ReadsACutUnit));
        let recurrent_states: Vec<Vec<f32>> = (0..self.runs.len()).map(old).collect();
        let mut item = 0;
        let mut on_the_way = vec![];
        for (r, (len, has)) in self.runs.clone().into_iter().enumerate() {
            let first = match self.wrong {
                Wrong::NextState if has => {
                    recurrent_states[(r + 1) % recurrent_states.len()].clone()
                }
                Wrong::StateFromNobody if !has => self.numbers(self.store, self.writes(r)),
                Wrong::StateForNone => none.clone(),
                _ if has => recurrent_states[r].clone(),
                _ => none.clone(),
            };
            let mut state = first.clone();
            for t in 0..len {
                if t > 0 && t % block == 0 {
                    match self.wrong {
                        Wrong::LostAtBlock => state.clone_from(&none),
                        Wrong::TakenAgain => state.clone_from(&first),
                        Wrong::LostLater if t >= 2 * block => state.clone_from(&none),
                        _ => {}
                    }
                }
                let ends = (t + 1).is_multiple_of(block) && t + 1 < len;
                let takes = item + usize::from(ends && self.wrong == Wrong::TakesTheNext);
                let (new, out) = self.step(takes, &state);
                self.set(self.out, item, &out);
                let left_out = ends && self.wrong == Wrong::LeavesOneOut;
                let before = if left_out {
                    state.clone()
                } else {
                    std::mem::replace(&mut state, new)
                };
                if t + 1 == self.way(r) {
                    on_the_way.push((
                        r,
                        if self.wrong == Wrong::WayOneEarly {
                            before
                        } else {
                            state.clone()
                        },
                    ));
                }
                item += 1;
            }
            if self.wrong != Wrong::StateNotStored {
                self.set(
                    self.store,
                    self.taken(self.writes(r), Wrong::WritesACutUnit),
                    &state,
                );
            }
        }
        if self.wrong == Wrong::WayOfAnother {
            let units: Vec<usize> = on_the_way.iter().map(|x| x.0).collect();
            on_the_way
                .iter_mut()
                .zip(units.iter().cycle().skip(1))
                .for_each(|(x, r)| x.0 = *r);
        }
        if self.wrong == Wrong::WayNotStored {
            on_the_way.clear();
        }
        for (r, state) in &on_the_way {
            self.set(self.store, self.keeps(*r), state);
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        self.wrong != Wrong::NoKernel
    }
}

/// A layer with a port of FP8 codes with their scales.
struct Coded(Layer);

impl Unit for Coded {
    fn shape(&self) -> R<Shape> {
        let mut shape = self.0.shape()?;
        shape.ports[0].elem = Elem::Scaled;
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

/// **A layer over FP8 codes is not asked, by name**: the mistakes that only codes have are not on
/// this check's list, so a wrong kernel would pass.
#[test]
fn a_layer_over_codes_is_not_asked() {
    for delta in [false, true] {
        let why = check(&mut Coded(Layer::new(
            delta,
            Wrong::Nothing,
            &requests(delta),
        )));
        assert!(
            matches!(&why, Err(Stop::NotAsked(why)) if why.starts_with("a port of FP8 codes in a unit")),
            "{:?}",
            why.map(|x| x.open)
        );
    }
}

/// A layer that counts its launches over rows with other numbers than the step's own.
struct Watched {
    layer: Layer,
    own: Vec<u8>,
    others: usize,
}

impl Unit for Watched {
    fn shape(&self) -> R<Shape> {
        self.layer.shape()
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.layer.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.layer.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        // What each row brings lies in front of all else.
        let rows = ..self.layer.shared[0].at;
        self.others += usize::from(self.layer.bytes[rows] != self.own[rows]);
        self.layer.run()
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **With the step's own numbers alone a layer that keeps a state is launched over no other row**,
/// in a step of one row a request and in one of several, and a right one is not refused. A wrong
/// one is.
#[test]
fn the_steps_own_rows_alone_are_asked_of_a_layer_with_a_state() {
    for (delta, runs) in [false, true].into_iter().flat_map(|d| {
        [
            (d, vec![(1, true), (1, false), (1, true)]),
            (d, requests(d)),
        ]
    }) {
        let watched = |wrong| {
            let layer = Layer::new(delta, wrong, &runs);
            Watched {
                own: layer.bytes.clone(),
                layer,
                others: 0,
            }
        };
        let mut whole = watched(Wrong::Nothing);
        assert!(
            check(&mut whole).expect("asked").faults.is_empty() && whole.others > 0,
            "{delta} {runs:?}"
        );
        let mut own = watched(Wrong::Nothing);
        let said = check_own(&mut own).expect("asked");
        assert!(
            said.faults.is_empty() && said.compared > 0 && own.others == 0,
            "{delta} {runs:?}: {said:?}"
        );
        assert!(
            own.layer.bytes == own.own,
            "{delta} {runs:?}: what was written goes back"
        );
        let wrong = check_own(&mut watched(Wrong::StateForNone)).expect("asked");
        assert!(!wrong.faults.is_empty(), "{delta} {runs:?}");
    }
}

/// Requests of a step, one of them longer than a block, with a state or without.
fn requests(delta: bool) -> Vec<(usize, bool)> {
    vec![
        (if delta { 70 } else { 12 }, true),
        (3, false),
        (1, true),
        (1, false),
        (4, true),
    ]
}

/// What the check says, and that the memory is as it was. **A judge who comes later says the
/// same**, word for word, from a file of the calls that the launches alone left.
fn said(delta: bool, wrong: Wrong, runs: &[(usize, bool)]) -> Said {
    let mut layer = Layer::new(delta, wrong, runs);
    let before = layer.bytes.clone();
    let said = check(&mut layer).expect("asked");
    println!("delta {delta}, {wrong:?}, {runs:?}: {said:#?}");
    assert!(
        layer.bytes == before,
        "{wrong:?}: what was written goes back"
    );
    // Several tests ask the same layer at one time.
    static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let at = std::env::temp_dir().join(format!("engine-runs-{}-{n}.calls", std::process::id()));
    drop(std::fs::remove_file(&at));
    let shape = layer.shape().expect("a shape");
    let mut card = Recorder::new(&mut layer, &shape, &at, "a layer").expect("a file");
    assert_eq!(
        check(&mut card),
        Err(Stop::Later),
        "{wrong:?}: beside the card nothing is judged"
    );
    let written = card.finish().expect("written");
    let mut file = Player::open(&at, &written.digest, "a layer").expect("its own file");
    assert_eq!(
        check(&mut file).as_ref(),
        Ok(&said),
        "{wrong:?}: a judge who comes later"
    );
    file.finish().expect("each call was asked for");
    std::fs::remove_file(&at).expect("the file");
    said
}

#[test]
fn a_right_layer_passes_and_shows_every_mistake() {
    for delta in [false, true] {
        let said = said(delta, Wrong::Nothing, &requests(delta));
        assert!(
            said.faults.is_empty() && said.missed.is_empty(),
            "{:?} {:?}",
            said.faults,
            said.missed
        );
        let lost = format!(
            "the state before a row lost, in {} rows of a request: by ",
            if delta { 65 } else { 9 }
        );
        assert!(
            said.caught.iter().any(|x| x.starts_with(&lost)),
            "{:?}",
            said.caught
        );
        assert!(
            said.caught.iter().any(|x| x.contains("next-rows-state")),
            "{:?}",
            said.caught
        );
        assert!(said.nearest.is_some_and(|(share, _)| share <= 1.0));
        assert!(
            said.left_out.is_empty(),
            "the longest request is there for the longest row: {:?}",
            said.left_out
        );
    }
}

/// **A mistake that no row of the step can make is idle there, and one that a row can make is
/// seen**: a kernel that keeps the state of the row after. Only a request's last row stores what it
/// keeps. After the one that goes on stands a request that begins, which has no state to take, so
/// the exact result is the same with the mistake; the other way round it takes the state of the one
/// that goes on.
#[test]
fn the_state_of_the_row_after_is_idle_only_where_there_is_none() {
    for delta in [false, true] {
        let name = |x: &&String| x.contains("next-rows-state at step 0");
        let none = said(delta, Wrong::Nothing, &[(1, true), (2, false)]);
        assert!(
            none.faults.is_empty() && none.missed.is_empty(),
            "{delta}: {:?}",
            none.missed
        );
        // The delta rule's rows give what they read from the new state, so there each of them shows
        // it.
        assert_eq!(
            (
                none.idle.iter().any(|x| name(&x)),
                none.caught.iter().any(|x| name(&x))
            ),
            (!delta, delta),
            "{none:?}"
        );
        let one = said(delta, Wrong::Nothing, &[(2, false), (1, true)]);
        assert!(
            one.missed.is_empty() && one.idle.is_empty() && one.caught.iter().any(|x| name(&x)),
            "{delta}: {one:?}"
        );
    }
}

/// **Where some row of the step could show it nothing is idle**: a state that a prompt leaves on
/// its way stands before the row after it, so there a kernel can take the wrong one. And in a step
/// of many rows nothing is idle at all.
#[test]
fn nothing_is_idle_that_a_row_of_the_step_could_show() {
    let ask = |runs: &[(usize, bool)], ways: Option<&[(usize, usize)]>| {
        let said = check(&mut Layer::with_ways(false, Wrong::Nothing, runs, ways)).expect("asked");
        println!("{runs:?}, {ways:?}: {said:#?}");
        said
    };
    for (runs, ways) in [
        (vec![(1, true), (12, false)], Some([(1, 8)])),
        (vec![(1, true), (128, false)], Some([(1, 64)])),
        (vec![(1, true), (40, false)], None),
        (vec![(1, true), (1, true)], None),
    ] {
        let said = ask(&runs, ways.as_ref().map(|w| &w[..]));
        assert!(
            said.faults.is_empty() && said.idle.is_empty(),
            "{runs:?}: {:?}",
            said.idle
        );
    }
    // One row a request, as in a step of words: the row after has a state to take, or there is none
    // and nobody can take it.
    let seen = |said: &Said| {
        said.caught
            .iter()
            .any(|x| x.contains("conv-shift next-rows-state"))
    };
    assert!(seen(&ask(&[(1, true), (1, true)], None)));
    assert!(seen(&ask(&[(1, false), (1, true)], None)));
    let none = ask(&[(1, true), (1, false)], None);
    assert!(
        !seen(&none) && none.missed.is_empty() && none.idle.len() == 2,
        "{none:?}"
    );
}

/// **A state that a prompt leaves on its way is judged as its last one is**: a right layer passes
/// and the check says that it would have seen the old bytes there. One that is not written, that is
/// of the row before, or that went into the unit of another request is told, by that output. Where
/// no request leaves one the question stays open, so another step has to close it.
#[test]
fn a_state_on_the_way_is_judged() {
    for delta in [false, true] {
        let (block, runs) = if delta {
            (64, vec![(70, true), (3, false), (75, false)])
        } else {
            (8, vec![(12, true), (3, false), (17, false)])
        };
        let ask = |wrong, ways: &[(usize, usize)]| {
            let said =
                check(&mut Layer::with_ways(delta, wrong, &runs, Some(ways))).expect("asked");
            println!("delta {delta}, {wrong:?}, {ways:?}: {said:#?}");
            said
        };
        let both = [(0, block), (2, block)];
        let right = ask(Wrong::Nothing, &both);
        assert!(
            right.faults.is_empty() && right.missed.is_empty(),
            "{:?} {:?}",
            right.faults,
            right.missed
        );
        assert!(
            right
                .caught
                .iter()
                .any(|x| x.starts_with("output 1 not written: by ")),
            "{:?}",
            right.caught
        );
        // The row's own result is worked out from the state that it stores, so it may be refused
        // beside that state. No other row is.
        let at = format!("(row {} of its request)", block - 1);
        for wrong in [Wrong::WayNotStored, Wrong::WayOneEarly, Wrong::WayOfAnother] {
            let faults = ask(wrong, &both).faults;
            assert!(
                faults.iter().any(|x| x.contains("output 1 (")),
                "{wrong:?}: {faults:?}"
            );
            assert!(
                faults.iter().all(|x| x.contains(&at)),
                "{wrong:?}: {faults:?}"
            );
        }
        let none = ask(Wrong::Nothing, &[]);
        assert!(
            none.faults.is_empty() && none.missed.is_empty(),
            "{:?} {:?}",
            none.faults,
            none.missed
        );
        assert!(
            none.open
                .contains(&"output 1 not written: no item of the step stores it".to_string()),
            "{:?}",
            none.open
        );
    }
}

/// A state that is not handed on from block to block is told at the row after the block, and no row
/// before it.
#[test]
fn a_state_lost_between_two_blocks_is_told() {
    for (delta, block) in [(false, 8), (true, 64)] {
        for wrong in [Wrong::LostAtBlock, Wrong::TakenAgain] {
            let said = said(delta, wrong, &requests(delta));
            let row = |f: &str| {
                f.split("(row ")
                    .nth(1)
                    .and_then(|f| f.split(' ').next()?.parse::<usize>().ok())
            };
            let rows: Vec<usize> = said.faults.iter().filter_map(|f| row(f)).collect();
            assert!(
                rows.contains(&block) && rows.iter().all(|row| *row >= block),
                "{delta} {wrong:?}: {rows:?}"
            );
        }
    }
}

/// **A row that is left out of the state, and one that takes what the row after it brings**: each
/// is told by a row, and the check says that it would have seen it. Such a kernel shows no request
/// another one's numbers, so the neighbours' check leaves the question to this one.
#[test]
fn a_row_left_out_and_a_row_too_early_are_told() {
    use values::runs::LOST;
    for (delta, block) in [(false, 8), (true, 64)] {
        let right = said(delta, Wrong::Nothing, &requests(delta));
        for way in LOST {
            let line = format!("{way}, in {} rows of a request: by ", block + 1);
            assert!(
                right.caught.iter().any(|x| x.starts_with(&line)),
                "{delta}, {way}: {:?}",
                right.caught
            );
        }
        for (wrong, first) in [
            (Wrong::LeavesOneOut, block),
            (Wrong::TakesTheNext, block - 1),
        ] {
            let said = said(delta, wrong, &requests(delta));
            let at = format!("(row {first} of its request)");
            assert!(
                said.faults.iter().any(|f| f.contains(&at)),
                "{delta} {wrong:?}: {:?}",
                said.faults
            );
            let row = |f: &str| {
                f.split("(row ")
                    .nth(1)
                    .and_then(|f| f.split(' ').next()?.parse::<usize>().ok())
            };
            assert!(
                said.faults
                    .iter()
                    .filter_map(|f| row(f))
                    .all(|row| row >= first),
                "{delta} {wrong:?}"
            );
        }
    }
}

/// **A state lost at a later block alone is told**: at the row after the block a request's last row
/// and the state that it leaves may be right again. Each row of each request is judged.
#[test]
fn a_state_lost_at_a_later_block_alone_is_told() {
    let runs = [(40, true), (3, false), (5, true)];
    let right = said(false, Wrong::Nothing, &runs);
    assert!(
        right.faults.is_empty() && right.missed.is_empty() && right.open.is_empty(),
        "{:?} {:?}",
        right.faults,
        right.open
    );
    let wrong = said(false, Wrong::LostLater, &runs);
    for row in [16, 24, 32] {
        let at = format!("(row {row} of its request)");
        assert!(
            wrong.faults.iter().any(|f| f.contains(&at)),
            "row {row}: {:?}",
            wrong.faults
        );
    }
    assert!(
        !wrong
            .faults
            .iter()
            .any(|f| f.contains("(row 8 of its request)")),
        "{:?}",
        wrong.faults
    );
}

/// **A step of one row that begins** has no state for the rows that start from one: what those show
/// is open by name, and no miss.
#[test]
fn a_step_that_only_begins_leaves_the_rows_with_a_state_open() {
    for delta in [false, true] {
        let said = said(delta, Wrong::Nothing, &[(1, false)]);
        assert!(
            said.faults.is_empty() && said.missed.is_empty() && !said.open.is_empty(),
            "{:?}",
            said.missed
        );
    }
}

#[test]
fn another_requests_state_and_one_from_nobody_are_told() {
    for delta in [false, true] {
        for (wrong, row) in [
            (Wrong::NextState, "plain"),
            (Wrong::StateFromNobody, "no-state"),
        ] {
            let said = said(delta, wrong, &requests(delta));
            assert!(
                said.faults.iter().any(|f| f.contains(row)),
                "{delta} {wrong:?}: {:?}",
                said.faults
            );
        }
        let said = said(delta, Wrong::StateNotStored, &requests(delta));
        assert!(
            said.faults.iter().any(|f| f.contains("output 0")),
            "{delta}: {:?}",
            said.faults
        );
    }
}

/// **What answers for the last state of a store that a kernel changes in place**: a kernel that
/// takes the number of the unit wrong is refused by the exact values, on the unit 112 as on every
/// other. One that reads another unit brings a state that is not the request's, and one that writes
/// another leaves the old one where it was. A cut to six bits moves the unit 112 and leaves the
/// unit 1, so the step on units that are all low does not see it: the step has to reach the last
/// unit.
#[test]
fn a_kernel_that_cuts_the_number_of_the_last_unit_is_refused_by_the_values() {
    let refused = "outputs in place: the outputs 0 as they were are refused in every item";
    for delta in [false, true] {
        for runs in [
            [(1, true), (1, true)],
            [(3, true), (if delta { 70 } else { 12 }, true)],
        ] {
            let said = |wrong: Wrong, on: &[usize]| {
                let said =
                    check(&mut Layer::on_units(delta, wrong, &runs, (113, on))).expect("asked");
                (
                    said.faults,
                    said.missed,
                    said.caught.iter().any(|x| x == refused),
                )
            };
            assert_eq!(
                said(Wrong::Nothing, &[1, 112]),
                (vec![], vec![], true),
                "{delta} {runs:?}"
            );
            for wrong in [
                Wrong::ReadsACutUnit,
                Wrong::WritesACutUnit,
                Wrong::CutsTheUnit,
            ] {
                let (faults, ..) = said(wrong, &[1, 112]);
                assert!(!faults.is_empty(), "{delta} {runs:?} {wrong:?}");
                assert_eq!(
                    said(wrong, &[1, 2]).0,
                    Vec::<String>::new(),
                    "{delta} {runs:?} {wrong:?}: no unit is cut"
                );
            }
        }
    }
}

/// Where no kernel runs the rows may hold no numbers. Whole requests are asked all the same, and
/// what stood there goes back.
#[test]
fn without_kernels_rows_without_numbers_are_asked() {
    for delta in [false, true] {
        let mut layer = Layer::new(delta, Wrong::NoKernel, &requests(delta));
        let rows = layer.rows[0].at..layer.shared[0].at;
        layer.bytes[rows].fill(0xff);
        let before = layer.bytes.clone();
        let said = check(&mut layer).expect("asked");
        assert!(
            said.faults.is_empty() && said.missed.is_empty(),
            "{:?} {:?}",
            said.faults,
            said.missed
        );
        assert!(
            said.left_out.is_empty() && layer.bytes == before,
            "{:?}",
            said.left_out
        );
    }
}

/// Where no request is as long as a row of several items, its first ones are asked and the check
/// says so. Where no kernel runs, the way is gone to its end.
#[test]
fn short_requests_and_no_kernel() {
    for delta in [false, true] {
        let said_short = said(delta, Wrong::Nothing, &[(2, true), (5, true), (1, false)]);
        assert!(
            said_short.faults.is_empty() && said_short.missed.is_empty(),
            "{:?}",
            said_short.missed
        );
        assert!(
            said_short
                .left_out
                .iter()
                .any(|x| x.contains("so its first 5 are asked")),
            "{:?}",
            said_short.left_out
        );
        // One request, the whole step, from no state.
        let alone = said(
            delta,
            Wrong::Nothing,
            &[(if delta { 70 } else { 12 }, false)],
        );
        assert!(
            alone.faults.is_empty() && alone.missed.is_empty(),
            "{:?} {:?}",
            alone.faults,
            alone.missed
        );
        let lost = said(
            delta,
            Wrong::LostAtBlock,
            &[(if delta { 70 } else { 12 }, false)],
        );
        assert!(!lost.faults.is_empty());
        let none = said(delta, Wrong::NoKernel, &requests(delta));
        assert!(
            none.faults.is_empty() && none.missed.is_empty() && none.compared > 0,
            "{:?}",
            none.faults
        );
    }
}

/// **A step that could hold a longer request leaves the question open**, and a step that has one
/// closes it: the words before the first `: ` are the same. A step too small for one has no such
/// question.
#[test]
fn a_block_that_no_request_reaches_stays_open_until_one_does() {
    let question = |x: &String| x.split_once(": ").map(|x| x.0.to_string());
    let of_blocks = |all: &[String]| -> Vec<String> {
        all.iter()
            .filter_map(question)
            .filter(|q| q.ends_with("rows of a request"))
            .collect()
    };
    for (delta, short) in [(false, (5, true)), (true, (35, true))] {
        let open = said(delta, Wrong::Nothing, &[short, short]);
        let asked = of_blocks(&open.open);
        assert!(
            asked.len() == values::runs::LOST.len()
                && open.faults.is_empty()
                && open.missed.is_empty(),
            "{:?} {:?}",
            open.open,
            open.missed
        );
        let closed = of_blocks(&said(delta, Wrong::Nothing, &requests(delta)).caught);
        assert!(
            asked.iter().all(|q| closed.contains(q)),
            "{asked:?} {closed:?}"
        );
        assert!(of_blocks(&said(delta, Wrong::Nothing, &[(3, true), (3, true)]).open).is_empty());
    }
}

/// **Under a request that begins stands an ended one's state**, in a step of prompts and in one of
/// a row each, whose contract hands no state on: a right layer passes, a kernel that starts from
/// what stands there is refused, and the check says that it would have been.
#[test]
fn an_old_state_under_a_request_that_begins_is_told() {
    let one_row = vec![(1, false), (1, true), (1, true), (1, false), (1, true)];
    for delta in [false, true] {
        for runs in [requests(delta), one_row.clone()] {
            let right = said(delta, Wrong::Nothing, &runs);
            assert!(
                right.faults.is_empty() && right.missed.is_empty(),
                "{:?} {:?}",
                right.faults,
                right.missed
            );
            assert!(
                right.caught.iter().any(|x| x.starts_with(OLD)),
                "{:?}",
                right.caught
            );
            assert!(
                !right.left_out.iter().any(|x| x.contains("no-state")),
                "{:?}",
                right.left_out
            );
            let wrong = said(delta, Wrong::StateFromNobody, &runs);
            for row in ["no-state, item", "the step's own, item"] {
                let numbers = |f: &&String| f.contains(row) && !f.contains("NaN is stored");
                assert!(
                    wrong.faults.iter().any(|f| numbers(&f)),
                    "{delta} {row}: {:?}",
                    wrong.faults
                );
            }
        }
        // Where none begins, the check does not say that it asked.
        let none = said(delta, Wrong::Nothing, &[(1, true), (1, true)]);
        assert!(
            !none
                .caught
                .iter()
                .chain(&none.missed)
                .any(|x| x.starts_with(OLD)),
            "{:?}",
            none.caught
        );
        assert!(
            none.open.iter().any(|x| x.starts_with(OLD)),
            "{:?}",
            none.open
        );
    }
}

/// **A kernel that starts from no state where a request has one is told**, in a step of prompts and
/// in one of a row each, whose rows hand no state on: a right layer passes, and the check says that
/// it would have seen it. Where no request has a state the question stays open, so another step has
/// to close it.
#[test]
fn a_state_taken_for_none_is_told() {
    let one_row = vec![(1, false), (1, true), (1, true), (1, false), (1, true)];
    for delta in [false, true] {
        for runs in [requests(delta), one_row.clone(), vec![(1, true); 4]] {
            let right = said(delta, Wrong::Nothing, &runs);
            assert!(
                right.faults.is_empty() && right.missed.is_empty(),
                "{:?} {:?}",
                right.faults,
                right.missed
            );
            assert!(
                right.caught.iter().any(|x| x.starts_with(NONE)),
                "{:?}",
                right.caught
            );
            let wrong = said(delta, Wrong::StateForNone, &runs);
            assert!(
                wrong
                    .faults
                    .iter()
                    .any(|f| f.contains("the step's own, item")),
                "{delta}: {:?}",
                wrong.faults
            );
        }
        let none = said(delta, Wrong::Nothing, &[(1, false), (1, false)]);
        assert!(
            !none
                .caught
                .iter()
                .chain(&none.missed)
                .any(|x| x.starts_with(NONE)),
            "{:?}",
            none.caught
        );
        assert!(
            none.open.iter().any(|x| x.starts_with(NONE)),
            "{:?}",
            none.open
        );
    }
}

/// **A unit that reads a state and gives none after it** takes no row that goes on from another:
/// such a row stays open by its name, and the others are asked.
#[test]
fn a_run_for_a_unit_without_the_states_step_stays_open() {
    let mut layer = Layer::new(false, Wrong::StateNotStored, &[(1, true); 5]);
    layer.reads_alone = true;
    let before = layer.bytes.clone();
    let said = check(&mut layer).expect("asked");
    println!("{said:#?}");
    let open = |why: &str| {
        said.open
            .iter()
            .filter(|x| x.starts_with("the row ") && x.contains(why))
            .count()
    };
    assert!(
        open("one-row-more-than-a-block: rows that go on from one another") == 1,
        "{:?}",
        said.open
    );
    assert!(
        said.faults.is_empty() && said.missed.is_empty() && !said.caught.is_empty(),
        "{:?}",
        said.missed
    );
    assert!(layer.bytes == before, "what was written goes back");
}

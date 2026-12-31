//! **The check of a unit's graph against its launches** (tests/graph_order/qualify/graph.rs), on
//! host memory: right units pass with each planted fault caught, a graph with one fault is told,
//! and where the check could not see a fault it does not call the unit asked.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "64 bytes a GPU: every place and every number is small"
)]

#[path = "graph_order/qualify/decide.rs"]
#[allow(dead_code, reason = "the answers alone are used here")]
mod decide;
#[path = "graph_order/engine"]
mod engine {
    pub mod own;
    #[allow(dead_code, reason = "some sets are for the other pieces")]
    pub mod ranges;
}
#[path = "graph_order/qualify/graph.rs"]
mod graph;

use decide::{Answer, Found};
use engine::own::{tried, AskedBy, Filled, Graphed, Ran, Walked, OWN_WORDS};
use engine::ranges::Span;
use graph::{ask, handed_on, last_writers, stands, uncovered, unlike, Case, Held, Other, Rig, Tables};

/// Where a unit's bytes lie: the row of each item, their data, a state, what a rank gets from the
/// other, and the results.
const TABLE: u64 = 0;
const DATA: u64 = 16;
const STATE: u64 = 48;
const HALF: u64 = 52;
const OUT: u64 = 56;
const ITEMS: u64 = 4;

/// One launch, on each GPU.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Launch {
    /// Each result is the data of the row that the table names.
    Gather,
    /// Each state grows by the data of its row, and the result is the state.
    Grow,
    /// Each GPU gives the other its results: the collective.
    Send,
    /// Each result grows by what the other GPU gave.
    Sum,
    /// Each result is one more at every call.
    Counts,
    /// Nothing.
    Idle,
    /// So many results as the first word of the table says, each the data of its item.
    Upto,
    /// The four items as a list, in another order at every call: a sort whose order the vendor
    /// leaves open.
    Sort,
    /// Each result is the data of its item, taken item by item as the list has them.
    ByItem,
    /// Each result is the data of the item that stands at its place of the list.
    ByPlace,
    /// The rows of the table as words for the next launch.
    Names,
    /// The same, each more by its state, which grows by the row.
    NamesOn,
    /// Each result is the data of the row that such a word names, modulo 32: the launch in front of
    /// which the fact is asked.
    Take,
}

/// What a graph does wrong.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Fault {
    None,
    KeepsTables,
    /// The first word of the tables alone.
    KeepsFirst,
    /// The launch of this number twice.
    Twice(usize),
    /// This one never.
    Never(usize),
    /// The second GPU's half of the collective after the sum.
    HalfLate,
    /// The words for the next launch are 64 more, which that one does not mind.
    OtherWords,
    /// It goes by what an early unit left at the place of the list, for something else.
    FirstWriters,
}

/// What that unit leaves there.
const EARLY: [u8; 4] = [7, 7, 7, 7];

struct Host {
    gpus: Vec<Vec<u8>>,
    unit: Vec<Launch>,
    fault: Fault,
    /// The collective's lateness changes nothing: the check has to say that it saw nothing.
    deaf: bool,
    calls: u8,
    open: usize,
    /// The number of the replay that fails.
    breaks: Option<usize>,
    replays: usize,
    /// The unit goes by words of its own, and a fact says that each is at most this. It is asked in
    /// front of [`Launch::Take`].
    fact: Option<u8>,
}

impl Host {
    fn new(gpus: usize, unit: &[Launch], fault: Fault) -> Host {
        let memory = |g: usize| {
            (0..64u64)
                .map(|i| (i as u8).wrapping_mul(7).wrapping_add(3 + 50 * g as u8))
                .collect()
        };
        let gpus = (0..gpus).map(memory).collect();
        Host {
            gpus,
            unit: unit.to_vec(),
            fault,
            deaf: false,
            calls: 0,
            open: 0,
            breaks: None,
            replays: 0,
            fact: None,
        }
    }

    fn launch(&mut self, gpu: usize, what: Launch) {
        self.calls = self.calls.wrapping_add(1);
        for i in 0..ITEMS {
            let m = &self.gpus[gpu];
            let row = u64::from(m[(TABLE + i) as usize]) % 32;
            let (data, out) = (m[(DATA + row) as usize], (OUT + i) as usize);
            let (state, half) = ((STATE + i) as usize, (HALF + i) as usize);
            match what {
                Launch::Gather => self.gpus[gpu][out] = data,
                Launch::Grow => {
                    self.gpus[gpu][state] = self.gpus[gpu][state].wrapping_add(data | 1);
                    self.gpus[gpu][out] = self.gpus[gpu][state];
                }
                Launch::Send => {
                    let give = self.gpus[gpu][out];
                    self.gpus[1 - gpu][half] = give;
                }
                Launch::Sum => {
                    self.gpus[gpu][out] = self.gpus[gpu][out].wrapping_add(self.gpus[gpu][half])
                }
                Launch::Counts => self.gpus[gpu][out] = self.calls,
                Launch::Idle => {}
                Launch::Upto if i < u64::from(self.gpus[gpu][TABLE as usize]) => {
                    self.gpus[gpu][out] = self.gpus[gpu][(DATA + i) as usize];
                }
                Launch::Upto => {}
                Launch::Sort => {
                    self.gpus[gpu][half] = (i as u8).wrapping_add(self.calls) % ITEMS as u8
                }
                Launch::ByItem => {
                    let item = u64::from(self.gpus[gpu][half]) % ITEMS;
                    self.gpus[gpu][(OUT + item) as usize] = self.gpus[gpu][(DATA + item) as usize];
                }
                Launch::Names => self.gpus[gpu][half] = row as u8,
                Launch::NamesOn => {
                    self.gpus[gpu][state] = self.gpus[gpu][state].wrapping_add(row as u8);
                    self.gpus[gpu][half] = self.gpus[gpu][state];
                }
                Launch::Take => {
                    let row = u64::from(self.gpus[gpu][half]) % 32;
                    self.gpus[gpu][out] = self.gpus[gpu][(DATA + row) as usize];
                }
                Launch::ByPlace => {
                    let item = u64::from(self.gpus[gpu][half]) % ITEMS;
                    self.gpus[gpu][out] = self.gpus[gpu][(DATA + item) as usize];
                }
            }
        }
    }

    /// Whether the fact holds of the words that stand there.
    fn holds(&self) -> Ran {
        let word = |g: &Vec<u8>| (0..ITEMS).map(|i| g[(HALF + i) as usize]).max();
        match (self.gpus.iter().filter_map(word).max(), self.fact) {
            (Some(word), Some(most)) if word > most => Ran::Stopped(format!("a word is {word}")),
            _ => Ran::Whole,
        }
    }

    /// The unit once, with `fault`. Each launch on every GPU before the next.
    fn once(&mut self, fault: Fault) {
        assert_eq!(self.each(fault, false), Ran::Whole);
    }

    /// The same; with `asks` the fact is asked in front of the launch that goes by it, and where it
    /// does not hold the rest is not made.
    fn each(&mut self, fault: Fault, asks: bool) -> Ran {
        for (n, what) in self.unit.clone().into_iter().enumerate() {
            if asks && what == Launch::Take && self.holds() != Ran::Whole {
                return self.holds();
            }
            if fault == Fault::OtherWords && what == Launch::Take {
                self.gpus
                    .iter_mut()
                    .for_each(|g| (0..ITEMS).for_each(|i| g[(HALF + i) as usize] += 64));
            }
            let times = match fault {
                Fault::Never(k) if k == n => 0,
                Fault::Twice(k) if k == n => 2,
                _ => 1,
            };
            for _ in 0..times {
                for g in 0..self.gpus.len() {
                    if fault == Fault::HalfLate && what == Launch::Send && g == 1 {
                        continue;
                    }
                    self.launch(g, what);
                }
            }
            if fault == Fault::HalfLate && what == Launch::Sum {
                self.launch(1, Launch::Send);
            }
        }
        Ran::Whole
    }
}

impl Graphed for Host {
    /// The tables that it was captured with.
    type Graph = Held;
    fn get(&mut self, at: &[Span]) -> Result<Held, String> {
        Ok(at
            .iter()
            .map(|s| {
                (
                    *s,
                    self.gpus[s.gpu][s.at as usize..s.end() as usize].to_vec(),
                )
            })
            .collect())
    }
    fn put(&mut self, x: &[(Span, Vec<u8>)]) -> Result<(), String> {
        for (s, b) in x {
            self.gpus[s.gpu][s.at as usize..s.end() as usize].copy_from_slice(b);
        }
        Ok(())
    }
    fn launches(&mut self) -> Result<Ran, String> {
        Ok(self.each(Fault::None, self.fact.is_some()))
    }
    fn goes_by_own(&self) -> bool {
        self.fact.is_some()
    }
    fn check_after_graph(&mut self) -> Result<Ran, String> {
        Ok(self.holds())
    }
    fn send(&mut self, first: &Held) -> Result<(), String> {
        self.replays += 1;
        if self.breaks == Some(self.replays) {
            return Err("the GPU is gone".into());
        }
        let now = self.get(&first.iter().map(|x| x.0).collect::<Vec<_>>())?;
        if self.fault == Fault::KeepsTables {
            self.put(first)?;
        }
        if self.fault == Fault::KeepsFirst {
            for (at, b) in first {
                self.put(&[(Span { bytes: 1, ..*at }, b[..1].to_vec())])?;
            }
        }
        if self.fault == Fault::FirstWriters {
            let list = spans(self.gpus.len(), HALF);
            let right = self.get(&list)?;
            self.put(
                &list
                    .iter()
                    .map(|x| (*x, EARLY.to_vec()))
                    .collect::<Vec<_>>(),
            )?;
            self.once(self.fault);
            self.put(&right)?;
        } else {
            self.once(self.fault);
        }
        self.put(&now)
    }
}

impl Rig for Host {
    fn capture(&mut self) -> Result<Held, String> {
        self.open += 1;
        let tables: Vec<Span> = (0..self.gpus.len())
            .map(|gpu| Span {
                gpu,
                at: TABLE,
                bytes: ITEMS,
            })
            .collect();
        self.get(&tables)
    }
    fn gone(&mut self, _: Held) -> Result<(), String> {
        self.open -= 1;
        Ok(())
    }
    fn late(&mut self) -> Result<Option<Ran>, String> {
        if !self.unit.contains(&Launch::Send) {
            return Ok(None);
        }
        Ok(Some(self.each(
            if self.deaf {
                Fault::None
            } else {
                Fault::HalfLate
            },
            self.fact.is_some(),
        )))
    }
}

fn spans(gpus: usize, at: u64) -> Vec<Span> {
    (0..gpus)
        .map(|gpu| Span {
            gpu,
            at,
            bytes: ITEMS,
        })
        .collect()
}

/// A step's tables: `rows`, the same on each GPU.
fn tables(gpus: usize, unit: &[Launch], rows: [u8; 4]) -> Tables {
    let results = [
        spans(gpus, OUT),
        if unit.contains(&Launch::Grow) {
            spans(gpus, STATE)
        } else {
            vec![]
        },
    ]
    .concat();
    let writes = [
        results.clone(),
        if unit.contains(&Launch::Send) {
            spans(gpus, HALF)
        } else {
            vec![]
        },
    ]
    .concat();
    Tables {
        up: spans(gpus, TABLE)
            .into_iter()
            .map(|s| (s, rows.to_vec()))
            .collect(),
        results,
        writes,
        of: 0,
    }
}

/// Another step with `tables`, none of the first one's kept among them.
fn other(tables: Tables) -> Other {
    Other {
        tables,
        not_given: None,
        kept: vec![],
        unlike: vec!["a table".into()],
        alike: vec![],
        open: vec![],
    }
}

fn case(gpus: usize, unit: &[Launch]) -> Case {
    let data = (0..gpus).map(|gpu| Span {
        gpu,
        at: DATA,
        bytes: 32,
    });
    let state = if unit.contains(&Launch::Grow) {
        spans(gpus, STATE)
    } else {
        vec![]
    };
    let pair = [0, 1].map(|gpu| {
        vec![Span {
            gpu,
            at: OUT,
            bytes: ITEMS,
        }]
    });
    Case {
        first: tables(gpus, unit, [3, 9, 1, 20]),
        others: Ok(vec![other(tables(gpus, unit, [5, 0, 30, 11]))]),
        reads: data.chain(state).collect(),
        same: if unit.contains(&Launch::Sum) {
            vec![pair]
        } else {
            vec![]
        },
        sorted: vec![],
        ranks: unit.contains(&Launch::Send),
        parts: (0..gpus)
            .map(|gpu| {
                Some(vec![Span {
                    gpu,
                    at: DATA,
                    bytes: 32,
                }])
            })
            .collect(),
        written_over: std::collections::BTreeSet::new(),
    }
}

/// [`case`] of a unit whose first launch writes words for the next one, into [`HALF`].
fn own_case(unit: &[Launch]) -> Case {
    let mut c = case(1, unit);
    c.others
        .iter_mut()
        .flatten()
        .map(|o| &mut o.tables)
        .chain([&mut c.first])
        .for_each(|t| t.writes.extend(spans(1, HALF)));
    c
}

const NAMED: &[Launch] = &[Launch::Names, Launch::Take];

const GATHER: &[Launch] = &[Launch::Gather];
const GROW: &[Launch] = &[Launch::Grow];
const REDUCE: &[Launch] = &[Launch::Gather, Launch::Send, Launch::Sum];

/// The answer for `unit` on a host whose graph has `fault`. All is put back and each graph is given
/// back.
fn answer(gpus: usize, unit: &[Launch], fault: Fault) -> Answer {
    let mut h = Host::new(gpus, unit, fault);
    asked(&mut h, &case(gpus, unit)).expect("no call fails")
}

fn asked(h: &mut Host, c: &Case) -> Result<Answer, String> {
    let before = h.gpus.clone();
    let a = ask(h, c);
    assert_eq!(h.gpus, before, "what the check changed is put back");
    assert_eq!(h.open, 0, "no graph is left");
    a
}

fn found(a: Answer) -> Found {
    let Answer::Asked(f) = a else {
        panic!("not asked: {a:?}")
    };
    f
}

fn why(a: Answer) -> String {
    let Answer::NotAsked(why) = a else {
        panic!("asked: {a:?}")
    };
    why
}

#[test]
fn a_right_unit_passes_and_every_planted_fault_is_caught() {
    let (kept, none, twice) = (
        "a graph that keeps all of its first tables",
        "nothing ran",
        "the graph sent twice",
    );
    let (late, bit) = (
        "one GPU's half of the collective late",
        "one bit of one GPU's result",
    );
    let [zero, one] = [
        "GPU 0's part left out of GPU 1's result",
        "GPU 1's part left out of GPU 0's result",
    ];
    for (gpus, unit, caught) in [
        (1, GATHER, vec![kept, none]),
        (2, GATHER, vec![kept, none]),
        (1, GROW, vec![kept, none, twice]),
        (2, GROW, vec![kept, none, twice]),
        (2, REDUCE, vec![kept, none, late, zero, one, bit]),
    ] {
        let f = found(answer(gpus, unit, Fault::None));
        assert_eq!(
            (f.faults, f.missed, f.idle),
            (vec![], vec![], vec![]),
            "{unit:?}"
        );
        assert_eq!(f.caught, caught, "{unit:?}");
        assert!(
            f.compared >= 3 * ITEMS * gpus as u64,
            "{unit:?}: {} bytes",
            f.compared
        );
        assert_eq!(f.both, if unit == REDUCE { ITEMS } else { 0 }, "{unit:?}");
    }
}

#[test]
fn a_graph_with_one_fault_is_told() {
    for (gpus, unit, fault, first) in [
        (
            1,
            GATHER,
            Fault::KeepsTables,
            "sent again with other tables: ",
        ),
        (
            1,
            GROW,
            Fault::KeepsTables,
            "sent again with other tables: ",
        ),
        (
            2,
            REDUCE,
            Fault::KeepsTables,
            "sent again with other tables: ",
        ),
        (1, GROW, Fault::Twice(0), "the graph: "),
        (2, REDUCE, Fault::Twice(2), "the graph: "),
        (1, GATHER, Fault::Never(0), "the graph: "),
        (2, REDUCE, Fault::Never(1), "the graph: "),
        (2, REDUCE, Fault::HalfLate, "the graph: "),
    ] {
        let f = found(answer(gpus, unit, fault));
        let told = f
            .faults
            .first()
            .unwrap_or_else(|| panic!("{unit:?} with {fault:?} passes"));
        assert!(told.starts_with(first), "{unit:?} with {fault:?}: {told}");
    }
}

/// A launch that changes nothing in place does the same twice: no fault, and none that the check
/// claims to have looked for.
#[test]
fn twice_says_nothing_where_nothing_changes_in_place() {
    let f = found(answer(1, GATHER, Fault::Twice(0)));
    assert!(
        f.faults.is_empty() && !f.caught.iter().any(|c| c.contains("twice")),
        "{f:?}"
    );
}

#[test]
fn two_gpus_with_unlike_results_are_told() {
    let mut h = Host::new(2, REDUCE, Fault::None);
    let mut c = case(2, REDUCE);
    // The contract gives both the sum; here each GPU's own part is claimed for both.
    h.unit = vec![Launch::Gather, Launch::Send];
    c.same = vec![[0, 1].map(|gpu| {
        vec![Span {
            gpu,
            at: OUT,
            bytes: ITEMS,
        }]
    })];
    h.deaf = true;
    let f = found(asked(&mut h, &c).expect("no call fails"));
    assert!(
        f.faults
            .iter()
            .any(|x| x.starts_with("the two GPUs hold one result: ")),
        "{f:?}"
    );
    assert_eq!(
        f.idle[0], "one GPU's half of the collective late",
        "a fault that changes nothing is no caught one"
    );
}

#[test]
fn what_could_not_be_seen_is_not_asked() {
    assert!(why(answer(1, &[Launch::Counts], Fault::None))
        .starts_with("its launches do not agree with themselves"));
    let after = |change: &dyn Fn(&mut Case)| {
        let mut c = case(1, GATHER);
        change(&mut c);
        why(asked(&mut Host::new(1, GATHER, Fault::KeepsTables), &c).expect("no call fails"))
    };
    let no_step = after(&|c| c.others = Err("the plan takes one size".into()));
    assert_eq!(no_step, "no second set of tables: the plan takes one size");
    let empty = after(&|c| c.first.results = vec![]);
    assert_eq!(empty, "the unit has no output that is compared");
    // The tables themselves are no result: a check that compared them would see its own planted
    // fault without a kernel.
    let tables = after(&|c| c.first.results = spans(1, TABLE));
    assert_eq!(tables, "the unit has no output that is compared");
}

/// A kept table that changes no result here is told as one that another run has to show, each by
/// its name. The graph that keeps it is not seen, and nothing claims that it is.
#[test]
fn a_kept_table_that_changes_nothing_here_is_told() {
    let tables = |rows| tables(1, GATHER, rows);
    let asked =
        |c: &Case, fault| found(asked(&mut Host::new(1, GATHER, fault), c).expect("no call fails"));
    let mut c = case(1, GATHER);
    let kept = vec![
        ("the last row".into(), tables([5, 0, 30, 20])),
        ("the first row".into(), tables([3, 0, 30, 20])),
    ];
    c.others = Ok(vec![Other {
        kept,
        ..other(tables([5, 0, 30, 20]))
    }]);
    let f = asked(&c, Fault::None);
    assert_eq!(
        f.open,
        ["a graph that keeps the last row: other words are read there, and no result differs"]
    );
    assert_eq!(
        f.caught,
        [
            "a graph that keeps all of its first tables",
            "a graph that keeps the first row",
            "nothing ran"
        ]
    );
    c.others = Ok(vec![other(c.first.clone())]);
    let f = asked(&c, Fault::KeepsTables);
    assert!(
        f.faults.is_empty()
            && f.open
                .iter()
                .any(|x| x.starts_with("a graph that keeps all of its first tables: ")),
        "{f:?}"
    );
}

/// What the first other step leaves open is asked of the next, and the graph is sent under that one
/// too: a graph that keeps the one table that the first did not ask is told there. A further step
/// with nothing left to ask is not run, and what none of them caught is open once.
#[test]
fn a_further_step_asks_what_the_first_left_open() {
    let tables = |rows| tables(1, GATHER, rows);
    let asked =
        |c: &Case, fault| found(asked(&mut Host::new(1, GATHER, fault), c).expect("no call fails"));
    let name = |n: &str| n.to_string();
    // The first other step has the first row as the step has it, so a graph that keeps the tables'
    // first row is right under it.
    let not_run = (name("the first row"), name("not run"));
    let one = Other {
        open: vec![not_run],
        alike: vec![(name("the rest"), "the same words")],
        ..other(tables([3, 0, 30, 11]))
    };
    let kept = vec![(name("the first row"), tables([3, 9, 1, 20]))];
    let two = Other {
        kept,
        alike: vec![(name("the rest"), "the same words")],
        ..other(tables([7, 9, 1, 20]))
    };
    let mut c = case(1, GATHER);
    c.others = Ok(vec![one.clone(), two.clone()]);
    let f = asked(&c, Fault::None);
    assert!(f.faults.is_empty(), "{f:?}");
    assert_eq!(
        f.caught,
        [
            "a graph that keeps all of its first tables",
            "a graph that keeps the first row",
            "nothing ran"
        ]
    );
    assert_eq!(f.open, ["a graph that keeps the rest: the same words"]);
    // Of a table in which only one of the two steps has the same words, what the other says of it.
    let not_run = Other {
        alike: vec![],
        open: vec![(name("the rest"), name("not run"))],
        ..two.clone()
    };
    c.others = Ok(vec![one.clone(), not_run]);
    let f = asked(&c, Fault::None);
    assert_eq!(f.open, ["a graph that keeps the rest: not run"]);
    let told = |others: Vec<Other>, fault| {
        let mut c = case(1, GATHER);
        c.others = Ok(others);
        asked(&c, fault)
            .faults
            .iter()
            .filter(|x| x.starts_with("sent again with other tables: "))
            .count()
    };
    assert_eq!(
        told(vec![one.clone(), two.clone()], Fault::KeepsFirst),
        1,
        "the second step alone tells it"
    );
    assert_eq!(told(vec![one.clone()], Fault::KeepsFirst), 0);
    // Also where no launch may be given the old first row beside the second step's others: that
    // step alone has another one, so the graph is sent under it, and the open line says so.
    let alone = Other {
        kept: vec![],
        unlike: vec![name("the first row")],
        open: vec![(name("the first row"), name("not run"))],
        ..two.clone()
    };
    assert_eq!(
        told(vec![one.clone(), alone.clone()], Fault::KeepsFirst),
        1,
        "the graph goes by the old first row"
    );
    c.others = Ok(vec![one.clone(), alone]);
    let f = asked(&c, Fault::None);
    assert!(f.faults.is_empty(), "{f:?}");
    assert_eq!(
        f.open[0],
        "a graph that keeps the first row: not run; the graph itself was sent under other words there"
    );
    // The second one again has no question left: no round is spent on it.
    let mut h = Host::new(1, GATHER, Fault::None);
    c.others = Ok(vec![one, two.clone(), two]);
    ask(&mut h, &c).expect("no call fails");
    assert_eq!(h.replays, 4, "the step, two others and the step again");
}

/// **A launch that goes by a table which it is not given is told under each other step too**, with
/// the first step's words there: the unit is given the first word of its table alone. One that goes
/// by that word only is right; one that looks at the others after it has a fault by that name, also
/// in a step with nothing else to ask.
#[test]
fn a_table_that_no_launch_is_given_is_asked_for_under_the_other_step() {
    let asked = |unit: &[Launch], others: Vec<Other>| {
        let mut c = case(1, unit);
        c.first = tables(1, unit, [3, 9, 1, 20]);
        c.others = Ok(others);
        found(asked(&mut Host::new(1, unit, Fault::None), &c).expect("no call fails")).faults
    };
    for (unit, told) in [([Launch::Upto], 0), ([Launch::Gather], 1)] {
        let step = |rows, first_s| Other {
            not_given: Some(tables(1, &unit, first_s)),
            ..other(tables(1, &unit, rows))
        };
        let one = step([2, 0, 30, 11], [2, 9, 1, 20]);
        let faults = asked(&unit, vec![one.clone()]);
        assert_eq!(faults.len(), told, "{faults:?}");
        assert!(
            faults
                .iter()
                .all(|x| x.contains("the tables that no launch is given: ")),
            "{faults:?}"
        );
        // The second step has no table left to ask, and this question all the same.
        let same = Other {
            not_given: None,
            ..one
        };
        let last = Other {
            unlike: vec![],
            ..step([2, 9, 1, 20], [2, 9, 1, 5])
        };
        assert_eq!(asked(&unit, vec![same, last]).len(), told);
    }
}

/// **The maker of a word is the last unit that writes there**: a plan uses its storage again, and
/// one far ahead that had something else at the place of a list is not asked for it. Of a list that
/// two units write in parts each has its own, a later one before an earlier one, and what nobody
/// writes is told.
#[test]
fn a_list_is_made_by_the_last_unit_that_writes_there() {
    let at = |at, bytes| Span { gpu: 0, at, bytes };
    let mut asked = vec![];
    let mut writes = |n: usize| {
        asked.push(n);
        Ok(match n {
            1 => vec![at(0, 1000)],
            5 => vec![at(100, 50)],
            7 => vec![at(140, 20), at(500, 4)],
            _ => vec![],
        })
    };
    let list = [at(100, 60)];
    let (makers, left) = last_writers(&list, &[0, 1, 2, 5, 6, 7, 8], &mut writes).expect("asked");
    assert_eq!(makers, [(5, vec![at(100, 40)]), (7, vec![at(140, 20)])]);
    assert!(left.is_empty(), "{left:?}");
    let early = last_writers(&list, &[2, 5], &mut writes).expect("asked");
    assert_eq!(early, (vec![(5, vec![at(100, 50)])], vec![at(150, 10)]));
    assert_eq!(
        asked,
        [8, 7, 6, 5, 5, 2],
        "nobody ahead of the makers is worked out"
    );
}

/// **A graph that goes by the first writer's list is told, and one that goes by the last writer's
/// is right.** The unit's launch takes the rows that a list names. An early unit had its results at
/// the place of that list, a later one makes the list out of the step's rows: the words of both
/// steps are laid as the last writer makes them.
#[test]
fn a_graph_that_goes_by_the_first_writers_list_is_told() {
    let (early, maker, of) = (1, 4, 6);
    let list = spans(1, HALF);
    let laid = |rows: [u8; 4]| {
        let before: Vec<usize> = (0..of).collect();
        let mut writes = |n| {
            Ok(if n == early || n == maker {
                spans(1, HALF)
            } else {
                vec![]
            })
        };
        let (makers, left) = last_writers(&list, &before, &mut writes).expect("asked");
        assert!(left.is_empty(), "{left:?}");
        let by = |(n, at): (usize, Vec<Span>)| {
            let words = if n == maker { rows } else { EARLY };
            at.into_iter().map(move |x| (x, words.to_vec()))
        };
        makers.into_iter().flat_map(by).collect::<Held>()
    };
    let unit = &[Launch::Take];
    let mut c = case(1, unit);
    c.first.up = laid([3, 9, 1, 20]);
    c.others
        .iter_mut()
        .flatten()
        .for_each(|o| o.tables.up = laid([5, 0, 30, 11]));
    let asked_of = |fault| {
        let mut h = Host::new(1, unit, fault);
        h.put(&c.first.up).expect("the list of the step");
        found(asked(&mut h, &c).expect("no call fails"))
    };
    let right = asked_of(Fault::None);
    assert!(
        right.faults.is_empty() && right.missed.is_empty(),
        "{right:?}"
    );
    let told = asked_of(Fault::FirstWriters);
    assert!(!told.faults.is_empty(), "{told:?}");
}

/// Launches and a graph that both do nothing agree, and that is no pass.
#[test]
fn a_unit_that_does_nothing_is_no_pass() {
    let f = found(answer(1, &[Launch::Idle], Fault::None));
    assert_eq!(
        (f.faults, f.missed),
        (vec![], vec!["nothing ran".to_string()])
    );
}

/// A unit without a table has nothing that a graph could keep, and that is no gap. One whose tables
/// are the same in both steps leaves the question open, by their names.
#[test]
fn a_unit_without_other_tables_is_not_told_as_blind() {
    let mut c = case(1, GATHER);
    let none = Other {
        unlike: vec![],
        ..other(c.first.clone())
    };
    c.others = Ok(vec![none.clone()]);
    let asked =
        |c: &Case| found(asked(&mut Host::new(1, GATHER, Fault::None), c).expect("no call fails"));
    let f = asked(&c);
    assert_eq!(
        (f.caught, f.idle, f.open),
        (vec!["nothing ran".to_string()], vec![], vec![])
    );
    c.others = Ok(vec![Other {
        open: vec![("the starts".into(), "not run".into())],
        ..none.clone()
    }]);
    assert_eq!(asked(&c).open, ["a graph that keeps the starts: not run"]);
    c.others = Ok(vec![Other {
        alike: vec![("the settings".into(), "the same words")],
        ..none
    }]);
    assert_eq!(
        asked(&c).open,
        ["a graph that keeps the settings: the same words"]
    );
}

/// A graph that kept a larger count of rows gives the right rows and more. The rows beyond hold
/// junk under the other tables, and have to hold it still.
#[test]
fn results_beyond_the_other_steps_are_looked_at() {
    let unit = &[Launch::Upto];
    let step = |rows: u8| {
        let mut t = tables(1, unit, [rows, 0, 0, 0]);
        t.results = vec![Span {
            gpu: 0,
            at: OUT,
            bytes: rows.into(),
        }];
        t
    };
    let mut c = case(1, unit);
    c.first = step(4);
    c.others = Ok(vec![Other {
        kept: vec![("the count".into(), step(4))],
        ..other(step(2))
    }]);
    let run = |fault| found(asked(&mut Host::new(1, unit, fault), &c).expect("no call fails"));
    let f = run(Fault::None);
    assert!(f.faults.is_empty() && f.open.is_empty(), "{f:?}");
    assert_eq!(
        f.caught,
        [
            "a graph that keeps all of its first tables",
            "a graph that keeps the count",
            "nothing ran"
        ]
    );
    let f = run(Fault::KeepsTables);
    assert!(
        f.faults
            .iter()
            .any(|x| x.starts_with("sent again with other tables: ")),
        "{f:?}"
    );
}

/// Tables lie side by side in one upload block. One in which the unit reads the same words in both
/// steps is alike, whatever else differs in the block or in the table; one that it does not read is
/// none of its own.
#[test]
fn a_table_is_other_by_the_words_that_the_unit_reads() {
    let at = |from: u64, bytes: u64| Span {
        gpu: 0,
        at: from,
        bytes,
    };
    let named = [
        ("tokens", at(0, 4)),
        ("starts", at(4, 4)),
        ("lens", at(8, 4)),
    ]
    .map(|(n, x)| (n.to_string(), vec![x]));
    let block = |b: [u8; 12]| vec![(at(0, 12), b.to_vec())];
    let (first, other) = (
        block([1, 2, 3, 4, 0, 5, 9, 9, 7, 8, 9, 9]),
        block([4, 3, 2, 1, 0, 5, 6, 6, 7, 1, 9, 9]),
    );
    let of = |read: &[Span]| unlike(&named, read, &first, &other);
    // Two live rows: their starts are the same, though the table differs after them.
    assert_eq!(
        of(&[at(4, 2), at(8, 2)]),
        [("starts".to_string(), false), ("lens".to_string(), true)]
    );
    assert_eq!(of(&[at(8, 1)]), [("lens".to_string(), false)]);
    assert_eq!(of(&[at(20, 4)]), []);
    // An index word that no standing table holds is told, and so is a port's byte that still is
    // what was sent. A port over other bytes lies where a table was.
    let now = vec![(at(0, 12), vec![1, 2, 3, 4, 0, 5, 9, 9, 50, 51, 52, 53])];
    let none = |index: &[Span], ports: &[Span]| uncovered(&named[..1], index, ports, &first, &now);
    assert_eq!(none(&[at(2, 4)], &[]), [at(4, 2)]);
    assert_eq!(none(&[], &[at(0, 6), at(8, 4)]), [at(4, 2)]);
}

/// **The tables of another step are laid whole or not at all.** A list that no view goes by, laid
/// by nobody, keeps the words of the first step beside the other's tables, and there the fact that
/// ties the two breaks: that is no step, and nothing may run on it.
#[test]
fn a_list_that_was_not_laid_is_no_step() {
    let at = |at: u64| Span {
        gpu: 0,
        at,
        bytes: 4,
    };
    let (to, list, elsewhere) = (at(0), at(8), at(16));
    let step = |units: [u8; 4], more: u8| -> Held {
        vec![
            (to, units.to_vec()),
            (list, units.to_vec()),
            (elsewhere, vec![more; 4]),
        ]
    };
    let (first, other) = (step([1, 2, 3, 4], 7), step([4, 3, 2, 1], 8));
    // The words that stand at `x`: a later one lies over an earlier one.
    let word = |all: &Held, x: Span| all.iter().rev().find(|b| b.0 == x).map(|b| b.1.clone());
    let fact = |all: &Held| word(all, to) == word(all, list);
    let read = [to, list];
    let whole = stands(&other, &first, &read, &read);
    assert_eq!(whole, other);
    assert!(fact(&whole));
    let mixed = stands(&other, &first, &read, &[to]);
    assert_eq!(word(&mixed, to), word(&other, to));
    assert_eq!(word(&mixed, list), word(&first, list));
    assert!(!fact(&mixed));
    // What the unit reads nowhere is not told as left out.
    assert_eq!(word(&mixed, elsewhere), word(&other, elsewhere));
}

/// **What a step hands on to the drafter's passes goes with that step's tables, or nothing is
/// laid.** With the first step's under the other's tables a pass goes by both at once: the fact
/// that ties the two breaks. That mix is planted here, and each way to it is refused for its own
/// reason.
#[test]
fn a_pass_goes_by_what_its_own_step_handed_on() {
    let at = |at: u64| Span {
        gpu: 0,
        at,
        bytes: 4,
    };
    let (table, handed, unread) = (at(0), at(8), at(16));
    let step = |rows: [u8; 4]| -> (Held, Held) {
        let on = vec![(handed, rows.to_vec()), (unread, vec![rows[0]; 4])];
        (vec![(table, rows.to_vec())], on)
    };
    let ((_, mine), (up, theirs)) = (step([1, 2, 3, 4]), step([4, 3, 2, 1]));
    let word = |all: &[&Held], x: Span| {
        let last = all.iter().rev().find_map(|h| h.iter().find(|b| b.0 == x));
        last.map(|b| b.1.clone())
    };
    let fact = |all: &[&Held]| word(all, table) == word(all, handed);
    let places = |x: &Held| x.iter().map(|b| b.0).collect::<Vec<_>>();
    // The memory as the first step left it, but for the words `other`, as the check reads it.
    let memory = |other: Held| {
        let mine = mine.clone();
        move |x: &[Span]| -> Result<Held, String> {
            let mut m = Host::new(1, &[], Fault::None);
            m.put(&mine)?;
            m.put(&other)?;
            m.get(x)
        }
    };
    let laid = |read: &[Span], written: &[Span], other: Held| {
        handed_on(&mine, &theirs, [read, written], memory(other))
    };
    let [own, more] = laid(&[table, handed], &[], vec![]).expect("both are whole");
    // Only what the unit reads: a result that lies elsewhere is still compared.
    assert_eq!((places(&own), places(&more)), (vec![handed], vec![handed]));
    assert!(fact(&[&up, &more]));
    assert!(!fact(&[&up, &own]), "the planted mix of two steps");
    // Where a unit of the passes wrote, its own result stands, and nothing is laid over it.
    let half = Span { bytes: 2, ..handed };
    let [own, more] = laid(&[handed], &[half], vec![(half, vec![9; 2])]).expect("the rest stands");
    let rest = Span {
        at: half.end(),
        ..half
    };
    assert_eq!(
        (own, more),
        (vec![(rest, vec![3, 4])], vec![(rest, vec![2, 1])])
    );
    let refused = |x: Result<[Held; 2], String>| x.expect_err("no such pass is laid");
    let why = refused(laid(&[handed], &[], vec![(half, vec![9; 2])]));
    assert!(
        why.starts_with("what the step handed on stands otherwise"),
        "{why}"
    );
    let elsewhere = vec![(at(24), vec![0; 4])];
    let why = refused(handed_on(
        &mine,
        &elsewhere,
        [&[handed], &[]],
        memory(vec![]),
    ));
    assert_eq!(why, "the two steps hand on at other places");
}

/// A sort may leave its list in another order at each run. Results that do not follow it pass, and
/// the log says that another order was seen; without one the question is open. A unit whose results
/// follow the order does not agree with itself, and is not asked.
#[test]
fn no_result_follows_the_order_of_a_sorted_list() {
    let sorted = |last: Launch, fault| {
        let mut c = case(1, &[Launch::Sort, last]);
        c.sorted = spans(1, HALF);
        c.first.writes.extend(spans(1, HALF));
        c.others = Ok(vec![Other {
            unlike: vec![],
            ..other(c.first.clone())
        }]);
        asked(&mut Host::new(1, &[Launch::Sort, last], fault), &c).expect("no call fails")
    };
    let name = "a sorted list in another order".to_string();
    let f = found(sorted(Launch::ByItem, Fault::None));
    assert!(f.faults.is_empty() && f.caught.contains(&name), "{f:?}");
    assert!(why(sorted(Launch::ByPlace, Fault::None))
        .starts_with("its launches do not agree with themselves"));
    let mut c = case(1, GATHER);
    c.sorted = spans(1, DATA);
    let f = found(asked(&mut Host::new(1, GATHER, Fault::None), &c).expect("no call fails"));
    let open = "a sorted list in another order: it stood the same in every run".to_string();
    assert!(f.open.contains(&open) && !f.caught.contains(&name), "{f:?}");
}

/// Launches that sum nothing leave each GPU its own part, by the graph too. That the other's part
/// does not matter there is said for each direction.
#[test]
fn a_gpu_that_keeps_its_own_part_is_seen() {
    let unit = [Launch::Gather, Launch::Send];
    let mut c = case(2, &unit);
    c.ranks = true;
    let f = found(asked(&mut Host::new(2, &unit, Fault::None), &c).expect("no call fails"));
    assert!(f.faults.is_empty(), "{f:?}");
    let blind = f
        .idle
        .iter()
        .filter(|x| x.contains("part left out"))
        .count();
    assert_eq!(blind, 2, "{f:?}");
}

/// A GPU without floating numbers for the collective has no part that could be 0: that is said by
/// its name.
#[test]
fn a_part_that_cannot_be_left_out_is_told() {
    let mut c = case(2, REDUCE);
    c.parts[0] = Some(vec![]);
    let f = found(asked(&mut Host::new(2, REDUCE, Fault::None), &c).expect("no call fails"));
    assert_eq!(
        f.open,
        ["GPU 0's part left out: it gives no floating numbers"]
    );
    assert!(
        f.caught
            .contains(&"GPU 1's part left out of GPU 0's result".to_string()),
        "{f:?}"
    );
}

/// A GPU of whose part the contract says nothing, as the one that only receives what the other
/// made, leaves no question open; the other's part is asked. Where that is so of all, it is told.
#[test]
fn a_gpu_that_gives_nothing_has_no_part_to_leave_out() {
    let mut c = case(2, REDUCE);
    c.parts[1] = None;
    let f = found(asked(&mut Host::new(2, REDUCE, Fault::None), &c).expect("no call fails"));
    assert!(
        f.open.is_empty()
            && f.caught
                .contains(&"GPU 0's part left out of GPU 1's result".to_string()),
        "{f:?}"
    );
    assert!(
        !f.caught
            .iter()
            .chain(&f.idle)
            .any(|x| x.starts_with("GPU 1's part")),
        "{f:?}"
    );
    c.parts[0] = None;
    let f = found(asked(&mut Host::new(2, REDUCE, Fault::None), &c).expect("no call fails"));
    assert_eq!(
        f.open,
        ["a GPU's part left out: the contract has no input on any"]
    );
}

/// A collective whose result no call of the unit reads cannot be late in it: that fault is not
/// named.
#[test]
fn a_half_that_nothing_waits_for_is_not_planted() {
    let mut c = case(2, GATHER);
    c.ranks = true;
    let f = found(asked(&mut Host::new(2, GATHER, Fault::None), &c).expect("no call fails"));
    assert!(![f.caught, f.missed, f.idle]
        .concat()
        .iter()
        .any(|x| x.contains("late")));
}

/// A call that fails breaks the run. The graph is given back and the bytes too.
#[test]
fn a_failed_call_is_no_answer() {
    for n in 1..=4 {
        let mut h = Host::new(1, GROW, Fault::None);
        h.breaks = Some(n);
        assert_eq!(
            asked(&mut h, &case(1, GROW)),
            Err("the GPU is gone".into()),
            "replay {n}"
        );
    }
}

/// **What the launches wrote before a graph is all put back, under the tables that stand**: the
/// launches run first, to ask their words, and under the other tables they write two results more.
/// A graph that kept the first tables' count leaves these two out, and theirs may not stand for
/// them.
#[test]
fn no_result_of_the_launches_stands_for_the_graphs() {
    let unit = &[Launch::Upto];
    let step = |rows: u8| {
        let mut t = tables(1, unit, [rows, 0, 0, 0]);
        (t.results, t.writes) = (
            vec![Span {
                gpu: 0,
                at: OUT,
                bytes: rows.into(),
            }],
            vec![Span {
                gpu: 0,
                at: OUT,
                bytes: rows.into(),
            }],
        );
        t
    };
    let mut c = case(1, unit);
    (c.first, c.others) = (step(2), Ok(vec![other(step(4))]));
    for fact in [None, Some(255)] {
        let run = |fault| {
            found(
                asked(
                    &mut Host {
                        fact,
                        ..Host::new(1, unit, fault)
                    },
                    &c,
                )
                .expect("no call fails"),
            )
        };
        assert_eq!(run(Fault::None).faults, Vec::<String>::new());
        let f = run(Fault::KeepsTables);
        assert!(
            f.faults
                .iter()
                .any(|x| x.starts_with("sent again with other tables: 2 bytes differ")),
            "{fact:?}: {f:?}"
        );
    }
}

/// **The words that the graph itself wrote are asked after it.** Here they break the fact, and the
/// launch that goes by them gives the right results all the same: that is no pass.
#[test]
fn the_words_that_a_graph_wrote_are_asked_after_it() {
    let c = own_case(NAMED);
    let run = |fault| {
        asked(
            &mut Host {
                fact: Some(63),
                ..Host::new(1, NAMED, fault)
            },
            &c,
        )
    };
    let f = found(run(Fault::None).expect("the right graph"));
    assert_eq!((f.faults, f.missed, f.open), (vec![], vec![], vec![]));
    assert_eq!(
        f.caught,
        ["a graph that keeps all of its first tables", "nothing ran"]
    );
    assert_eq!(
        run(Fault::OtherWords),
        Err(format!(
            "{OWN_WORDS}: after the captured graph, a word is 84"
        ))
    );
    // Words that nobody can ask after it stay open, by their event.
    let mut c = own_case(NAMED);
    c.written_over.insert(1);
    let f = found(
        asked(
            &mut Host {
                fact: Some(63),
                ..Host::new(1, NAMED, Fault::None)
            },
            &c,
        )
        .expect("no call fails"),
    );
    assert_eq!(f.open.len(), 1, "{f:?}");
    assert!(
        f.open[0].starts_with("the words that the graph writes for its event 1: "),
        "{f:?}"
    );
}

/// **A fault that stops the unit at its own words is not caught by what the missing launch did not
/// write**: the question stays open, by its name. So a kept table, and the second sending of a unit
/// that changes its words in place.
#[test]
fn a_fault_that_stops_the_unit_is_not_caught() {
    let mut c = own_case(NAMED);
    let mut kept = tables(1, NAMED, [5, 0, 30, 31]);
    kept.writes.extend(spans(1, HALF));
    c.others.as_mut().expect("another step")[0].kept = vec![("the last row".into(), kept)];
    let run = |c: &Case, unit: &[Launch], fact| {
        found(
            asked(
                &mut Host {
                    fact: Some(fact),
                    ..Host::new(1, unit, Fault::None)
                },
                c,
            )
            .expect("no call fails"),
        )
    };
    let kept = "a graph that keeps the last row".to_string();
    let f = run(&c, NAMED, 30);
    assert!(f.faults.is_empty() && !f.caught.contains(&kept), "{f:?}");
    assert!(
        f.open.len() == 1
            && f.open[0].starts_with("a graph that keeps the last row: with it a word"),
        "{f:?}"
    );
    let f = run(&c, NAMED, 31);
    assert!(f.open.is_empty() && f.caught.contains(&kept), "{f:?}");

    // The states are 83, 90, 97 and 104, and go to 86, 99, 98 and 124, then to 144 the second time;
    // under the other tables to 88, 90, 127 and 115.
    let unit = &[Launch::NamesOn, Launch::Take];
    let mut c = own_case(unit);
    c.reads.extend(spans(1, STATE));
    c.others
        .iter_mut()
        .flatten()
        .map(|o| &mut o.tables)
        .chain([&mut c.first])
        .for_each(|t| t.writes.extend(spans(1, STATE)));
    let twice = "the graph sent twice".to_string();
    let f = run(&c, unit, 130);
    assert!(f.faults.is_empty() && !f.caught.contains(&twice), "{f:?}");
    assert!(
        f.open.len() == 1 && f.open[0].starts_with("the graph sent twice: with it a word"),
        "{f:?}"
    );
    let f = run(&c, unit, 200);
    assert!(f.open.is_empty() && f.caught.contains(&twice), "{f:?}");
}

/// The same for one GPU's half of a collective that comes late, and for a GPU's part that is left
/// out.
#[test]
fn a_late_half_that_stops_the_unit_is_not_caught() {
    // Each GPU gives the other its results, and the last launch goes by what came as by words.
    let unit = &[Launch::Gather, Launch::Send, Launch::Take];
    let mut c = case(2, unit);
    c.parts = vec![Some(vec![]); 2];
    let run = |fact| {
        let mut h = Host {
            fact: Some(fact),
            ..Host::new(2, unit, Fault::None)
        };
        // Small numbers, so that they are words that the fact admits; the junk that a late half
        // leaves is none.
        h.gpus.iter_mut().for_each(|g| {
            g[DATA as usize..STATE as usize]
                .iter_mut()
                .for_each(|x| *x %= 32)
        });
        found(asked(&mut h, &c).expect("no call fails"))
    };
    let late = "one GPU's half of the collective late";
    let open = |f: &Found| {
        f.open
            .iter()
            .any(|x| x.starts_with(&format!("{late}: with it a word")))
    };
    let f = run(31);
    assert!(
        f.faults.is_empty() && open(&f) && !f.caught.contains(&late.to_string()),
        "{f:?}"
    );
    let f = run(255);
    assert!(!open(&f), "{f:?}");
}

/// Memory of 32 bytes whose launches add 1 to each byte from 8 to 24, and note what they found and
/// which bytes were read home.
struct Adds {
    bytes: Vec<u8>,
    filled: Filled,
    found: Vec<u8>,
    read: Vec<Span>,
}

impl Graphed for Adds {
    type Graph = ();
    fn get(&mut self, at: &[Span]) -> Result<Held, String> {
        self.read.extend(at);
        let of = |x: &Span| self.bytes[x.at as usize..x.end() as usize].to_vec();
        Ok(at.iter().map(|x| (*x, of(x))).collect())
    }
    fn put(&mut self, x: &[(Span, Vec<u8>)]) -> Result<(), String> {
        for (at, b) in x {
            self.bytes[at.at as usize..at.end() as usize].copy_from_slice(b);
        }
        Ok(())
    }
    fn filled(&self) -> Filled {
        self.filled.clone()
    }
    fn launches(&mut self) -> Result<Ran, String> {
        self.found.clone_from(&self.bytes);
        self.bytes[8..24].iter_mut().for_each(|x| *x += 1);
        Ok(Ran::Whole)
    }
    fn send(&mut self, (): &()) -> Result<(), String> {
        Ok(())
    }
    fn goes_by_own(&self) -> bool {
        true
    }
    fn check_after_graph(&mut self) -> Result<Ran, String> {
        Ok(Ran::Whole)
    }
}

/// **What was filled goes back as it was and is not read home**, whether the launches write all of
/// it or a part; and where something was written over the fill, that goes back.
#[test]
fn what_was_filled_goes_back_unread() {
    let span = |at: u64, end: u64| Span {
        gpu: 0,
        at,
        bytes: end - at,
    };
    for (from, to) in [(0, 0), (8, 24), (8, 16), (12, 20), (4, 28), (20, 32)] {
        for over in [None, Some(span(13, 15)), Some(span(0, 32))] {
            let mut u = Adds {
                bytes: (0..32).collect(),
                filled: Filled {
                    at: if from < to {
                        vec![span(from, to)]
                    } else {
                        vec![]
                    },
                    byte: 0x25,
                },
                found: vec![],
                read: vec![],
            };
            u.bytes[from as usize..to as usize].fill(0x25);
            if let Some(x) = over {
                u.bytes[x.at as usize..x.end() as usize].fill(0x61);
                u.filled.written([x].into_iter());
            }
            let before = u.bytes.clone();
            assert_eq!(tried(&mut u, &[span(8, 16), span(16, 24)]), Ok(Ran::Whole));
            let what = format!("{from} to {to}, {over:?}");
            assert_eq!(u.found, before, "{what}: what the launches found");
            assert_eq!(u.bytes, before, "{what}: what stands there after");
            let read: u64 = u.read.iter().map(|x| x.bytes).sum();
            let known = engine::ranges::both(&u.filled.at, &[span(8, 24)]);
            let known: u64 = known.iter().map(|x| x.bytes).sum();
            assert_eq!(read, 16 - known, "{what}: what was read home");
        }
    }
}

/// **Facts are walked again as soon as one word, number or place is another one**, and for another
/// unit or event; the same ones are known, a few of them at a time.
#[test]
fn facts_are_asked_again_of_every_other_word() {
    let by = |unit, event| AskedBy {
        plan: 1,
        unit,
        event,
        ints: vec![7, 32],
        base: vec![(1, 256), (2, 512)],
    };
    let at = |at| Span {
        gpu: 0,
        at,
        bytes: 4,
    };
    let words = |last: u8| vec![(at(0), vec![1, 2, 3, 4]), (at(8), vec![5, 6, 7, last])];
    let mut walked = Walked::default();
    assert!(!walked.held(&by(3, 0), &words(0)));
    walked.keep(by(3, 0), words(0));
    assert!(walked.held(&by(3, 0), &words(0)));
    let mut moved = words(0);
    moved[1].0 = at(12);
    let others = [
        (by(3, 0), words(1)),
        (by(3, 0), moved),
        (by(3, 0), words(0)[..1].to_vec()),
        (by(3, 1), words(0)),
        (by(4, 0), words(0)),
        (
            AskedBy {
                plan: 2,
                ..by(3, 0)
            },
            words(0),
        ),
        (
            AskedBy {
                ints: vec![7, 31],
                ..by(3, 0)
            },
            words(0),
        ),
        (
            AskedBy {
                base: vec![(1, 256), (2, 768)],
                ..by(3, 0)
            },
            words(0),
        ),
        (
            AskedBy {
                base: vec![(1, 256), (3, 512)],
                ..by(3, 0)
            },
            words(0),
        ),
    ];
    for (by, words) in &others {
        assert!(!walked.held(by, words), "{by:?}, {words:?}");
    }
    // The next event's are kept beside them, and of each the last few.
    walked.keep(by(3, 1), words(0));
    (1..=4).for_each(|n| walked.keep(by(3, 0), words(n)));
    let known: Vec<u8> = (0..=4)
        .filter(|n| walked.held(&by(3, 0), &words(*n)))
        .collect();
    assert_eq!(known, [1, 2, 3, 4]);
    assert!(walked.held(&by(3, 1), &words(0)));
    walked.keep(by(4, 0), words(0));
    assert!(!walked.held(&by(3, 1), &words(0)));
}

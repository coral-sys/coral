//! The contracts of a step over draft tokens: one to [`STEP`] rows a request, and a state kept
//! after each of them. Each fact on the words is asked by the mistakes that it has to refuse, and
//! by every shape of runs that it has to take. The mistakes with a place are made at every place
//! that a request has, so none can be forgotten where a request gets more. And of the contract
//! itself: the state in a place is that of the row at this place, and no other.
use coral_kernel_h100::contracts::rows::recurrent_drafts as h100;
use coral_kernel_h100::pools::STATES_241;
use coral_test_plans::contracts::contract_of;
use coral_plan_analysis::args::{affine_at, DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_schema::data::{AffineWire, ContractWire, VarWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_tester_facts::int_facts::ints_ok;
use std::collections::BTreeSet;

/// The rows of the longest run, and the captured requests of these tests.
const STEP: usize = 9;
const REQUESTS: usize = 4;

/// A contract at the rows of [`REQUESTS`] requests with the longest runs, with its buffers.
struct Drafts {
    name: &'static str,
    contract: ContractWire,
    buffers: Vec<&'static str>,
    /// The bytes of one state.
    state: i64,
}

/// `$of`, a contract's module. Parameter 0 is the live rows, 1 the live requests.
macro_rules! draft_tokens {
    ($of:ident) => {{
        let variant =
            h100::$of::variant(0, ParamIxWire(0), STEP * REQUESTS, ParamIxWire(1), REQUESTS)
                .expect("the one row");
        assert_eq!(
            variant.STORE, STATES_241,
            "the store of the server with speculative decoding"
        );
        assert_eq!(
            variant.STEP, STEP,
            "the places that a request has in the contract are those that are asked here"
        );
        let buffers: Vec<_> = variant
            .buffers()
            .expect("buffers")
            .into_iter()
            .map(|(_, name, _, _)| name)
            .collect();
        let store = buffers
            .iter()
            .position(|b| *b == "state")
            .expect("the store");
        let bytes = variant.bytes().expect("sizes")[store]
            .1
            .expect("a sized store") as i64;
        Drafts {
            name: stringify!($of),
            contract: variant.contract().expect("a contract"),
            buffers,
            state: bytes / STATES_241 as i64,
        }
    }};
}

fn all() -> [Drafts; 2] {
    [
        draft_tokens!(conv_drafts_step),
        draft_tokens!(gated_delta_drafts_step),
    ]
}

/// What the host uploads for a step.
#[derive(Clone)]
struct Words {
    starts: Vec<i32>,
    from: [i32; REQUESTS],
    to: [[i32; STEP]; REQUESTS],
    has: [i32; REQUESTS],
    live: usize,
}

/// Runs of `rows` rows. The new states go to the rows of the store from 20 on, one after another,
/// and request `r` starts from row `10 + r`.
fn right(rows: &[i32]) -> Words {
    let (mut starts, mut from, mut to, mut fresh) =
        (vec![0], [0; REQUESTS], [[0; STEP]; REQUESTS], 20);
    for r in 0..REQUESTS {
        let run = rows.get(r).copied().unwrap_or(0);
        starts.push(starts[r] + run);
        for place in &mut to[r][..run as usize] {
            *place = fresh;
            fresh += 1;
        }
        from[r] = if r < rows.len() { 10 + r as i32 } else { 0 };
    }
    let has = std::array::from_fn(|r| i32::from(r < rows.len()));
    Words {
        starts,
        from,
        to,
        has,
        live: rows.len(),
    }
}

impl Drafts {
    /// The memory and the arguments of a run over `w`, with the words `more` in this contract's own
    /// scratch.
    fn run(&self, w: &Words, more: &[(&'static str, Vec<i32>)]) -> (ByteMemory, RealArgs) {
        let base: Vec<_> = (0..self.buffers.len() as u64)
            .map(|b| DeviceAddr {
                device: 0,
                offset: b << 40,
            })
            .collect();
        let mut m = ByteMemory::empty();
        let given = [
            ("starts", w.starts.clone()),
            ("from", w.from.to_vec()),
            ("to", w.to.concat()),
            ("has", w.has.to_vec()),
        ];
        for (name, words) in given.iter().chain(more) {
            let place = self
                .buffers
                .iter()
                .position(|b| b == name)
                .expect("a table of words");
            m.replace(
                base[place],
                words.iter().flat_map(|x| x.to_le_bytes()).collect(),
            );
        }
        (
            m,
            RealArgs {
                ints: vec![i64::from(w.starts[REQUESTS]), w.live as i64],
                base,
            },
        )
    }

    /// Whether all launches' facts hold on `w`.
    fn holds(&self, w: &Words) -> bool {
        let (m, args) = self.run(w, &[]);
        contract_of(self.contract.clone())
            .events
            .iter()
            .all(|e| ints_ok(&e.int_pre, &m, &args).is_ok())
    }
}

/// The small launch before the gated delta rule writes the table of a request's places and how many
/// it has. What they then hold is asked right after that launch, before the rule reads them; the
/// rule's own launch says nothing of them.
#[test]
fn the_made_tables_are_told_at_the_launch_that_makes_them() {
    let c = draft_tokens!(gated_delta_drafts_step);
    let events = contract_of(c.contract.clone()).events;
    let [maker, rule] = &events[..] else {
        panic!("two launches")
    };
    assert!(
        rule.int_post.is_empty(),
        "the rule's launch says something of the tables"
    );
    let w = right(&[1, STEP as i32, 2]);
    let told = |places: &[i32], asked: &[i32]| {
        let (m, args) = c.run(
            &w,
            &[("places", places.to_vec()), ("asked", asked.to_vec())],
        );
        ints_ok(&maker.int_post, &m, &args).is_ok()
    };
    let places: Vec<i32> = (0..REQUESTS)
        .flat_map(|r| w.to[r].into_iter().chain([w.from[r]]))
        .collect();
    let asked = [STEP as i32 + 1; REQUESTS];
    assert!(told(&places, &asked), "the right tables");
    // Each word of both, one at a time: a new state's place, the old state's, and the count.
    for i in 0..places.len() {
        let mut wrong = places.clone();
        wrong[i] += 1;
        assert!(!told(&wrong, &asked), "place {i}");
    }
    for r in 0..REQUESTS {
        let mut wrong = asked;
        wrong[r] -= 1;
        assert!(!told(&places, &wrong), "the count of request {r}");
    }
}

/// Every step of one to three requests with one to [`STEP`] rows each is taken, and of longer and
/// empty runs none. With four requests the shortest runs and the longest ones are asked, all beside
/// each other.
#[test]
fn every_shape_of_runs_is_taken_and_no_other() {
    // No row up to one more than there are places for.
    let lengths = |live: u32| -> Vec<i32> {
        let past = STEP as i32 + 1;
        (0..=past)
            .filter(|n| live < 4 || !(3..STEP as i32 - 1).contains(n))
            .collect()
    };
    for c in all() {
        let (mut taken, mut refused) = (0, 0);
        for live in 1..=REQUESTS as u32 {
            let lengths = lengths(live);
            for shape in 0..lengths.len().pow(live) {
                let rows: Vec<i32> = (0..live)
                    .map(|r| lengths[shape / lengths.len().pow(r) % lengths.len()])
                    .collect();
                if rows.iter().sum::<i32>() > (STEP * REQUESTS) as i32 {
                    continue;
                }
                let good = rows.iter().all(|n| (1..=STEP as i32).contains(n));
                // A run of more than STEP rows has no places for all its states, so its table holds
                // those that there are.
                let mut w = right(
                    &rows
                        .iter()
                        .map(|n| (*n).min(STEP as i32))
                        .collect::<Vec<_>>(),
                );
                for r in 0..REQUESTS {
                    w.starts[r + 1] = w.starts[r] + rows.get(r).copied().unwrap_or(0);
                }
                assert_eq!(c.holds(&w), good, "{}: runs of {rows:?} rows", c.name);
                if good {
                    taken += 1
                } else {
                    refused += 1
                }
            }
        }
        assert_eq!(
            taken,
            (1..=REQUESTS as u32)
                .map(|live| {
                    let good = |n: &&i32| (1..=STEP as i32).contains(*n);
                    lengths(live).iter().filter(good).count().pow(live)
                })
                .sum::<usize>(),
            "{}: every shape is asked",
            c.name
        );
        assert!(refused > 0);
    }
}

/// What a plant does to the right words.
type Plant = fn(&mut Words);

/// Three live requests with 1, [`STEP`] and 2 rows, the second and the third from one kept state.
/// Then one mistake at a time.
#[test]
fn a_wrong_word_is_refused_by_the_facts() {
    let mut good = right(&[1, STEP as i32, 2]);
    good.from[2] = good.from[1];
    let plants: [(&str, Plant); 23] = [
        ("a live request that is said to have no state", |w| {
            w.has[1] = 0
        }),
        ("a word beside 0 and 1", |w| w.has[0] = 2),
        ("a live request without a state", |w| w.from[1] = 0),
        ("a request's own old state is written", |w| {
            w.to[1][2] = w.from[1]
        }),
        (
            "a request writes the state that another one starts from",
            |w| w.to[0][0] = w.from[1],
        ),
        (
            "a request's last state goes where another one starts",
            |w| w.to[1][STEP - 1] = w.from[0],
        ),
        ("two rows of a run leave their states in one place", |w| {
            w.to[1][1] = w.to[1][0]
        }),
        ("the last two rows of a run in one place", |w| {
            w.to[1][STEP - 1] = w.to[1][STEP - 2]
        }),
        ("two requests leave states in one place", |w| {
            w.to[2][0] = w.to[0][0]
        }),
        ("the same at different rows", |w| w.to[2][1] = w.to[1][3]),
        ("a row of the run has no place", |w| w.to[1][1] = 0),
        ("the first row has no place", |w| w.to[0][0] = 0),
        ("a place for a row that the run does not have", |w| {
            w.to[0][1] = 60
        }),
        ("a request past the live ones has a place", |w| {
            w.to[3][0] = 60
        }),
        ("a request past the live ones has an old state", |w| {
            w.from[3] = 13
        }),
        ("a place behind the store", |w| {
            w.to[1][2] = STATES_241 as i32
        }),
        ("an old state behind the store", |w| {
            w.from[1] = STATES_241 as i32
        }),
        ("the largest number", |w| w.to[1][STEP - 1] = i32::MAX),
        ("a place before the store", |w| w.to[1][0] = -1),
        ("an old state before the store", |w| w.from[0] = -1),
        ("a run that begins after row 0", |w| w.starts[0] = 1),
        ("runs that overlap", |w| w.starts[1] = w.starts[2] + 1),
        ("a live request without a row", |w| w.starts[2] = 1),
    ];
    for c in all() {
        assert!(
            c.holds(&good),
            "{}: right words, two requests on one kept state",
            c.name
        );
        for (why, plant) in plants {
            let mut w = good.clone();
            plant(&mut w);
            assert!(!c.holds(&w), "{}: {why}", c.name);
        }
    }
}

/// **Each mistake at each place that a request has**, the last ones too: of a full run beside two
/// others.
#[test]
fn a_wrong_word_is_refused_at_every_place() {
    let good = right(&[1, STEP as i32, 2]);
    let past = STATES_241 as i32;
    for c in all() {
        assert!(c.holds(&good), "{}: right words", c.name);
        let refused = |r: usize, place: usize, word: i32, why: &str| {
            let mut w = good.clone();
            assert_ne!(
                w.to[r][place], word,
                "the plant changes nothing: {why}, place {place}"
            );
            w.to[r][place] = word;
            assert!(!c.holds(&w), "{}: {why}, place {place}", c.name);
        };
        for place in 0..STEP {
            refused(1, place, 0, "a row of the run has no place");
            refused(
                1,
                place,
                good.from[1],
                "a request's own old state is written",
            );
            refused(
                1,
                place,
                good.from[0],
                "a state that another request starts from is written",
            );
            refused(1, place, good.to[2][1], "a state of another request's row");
            refused(1, place, past, "a place behind the store");
            refused(1, place, i32::MAX, "the largest number");
            refused(1, place, -1, "a place before the store");
            for other in (0..STEP).filter(|o| *o != place) {
                refused(
                    1,
                    place,
                    good.to[1][other],
                    "two rows of a run leave their states in one place",
                );
            }
            // The first request has one row, and the last one is not in the step.
            if place > 0 {
                refused(0, place, 60, "a place for a row that the run does not have");
            }
            refused(
                REQUESTS - 1,
                place,
                60,
                "a request past the live ones has a place",
            );
        }
    }
}

/// A row, its request, and the state of the store that it leaves its state in.
type Left = BTreeSet<(i64, i64, i64)>;

impl Drafts {
    /// Which row leaves its state where on the words `w`, as the contract `of` says of its results,
    /// and which states its launches may write, each with its request. `None`: it names a word
    /// outside of its table.
    fn leaves(&self, of: &ContractWire, w: &Words) -> Option<(Left, BTreeSet<(i64, i64)>)> {
        let (m, args) = self.run(w, &[]);
        let c = contract_of(of.clone());
        let store = self
            .buffers
            .iter()
            .position(|b| *b == "state")
            .expect("the store") as u64;
        let holds = |gs: &[coral_plan_ir::data::AffineData], pt: &[i64]| {
            gs.iter().try_fold(true, |all, g| {
                Some(all && affine_at(&m, &args, pt, g)? >= 0)
            })
        };
        let state = |cell: &coral_plan_ir::data::AffineData, pt: &[i64]| {
            let at = affine_at(&m, &args, pt, cell)?;
            assert_eq!(at % self.state, 0, "the first number of a state");
            Some(at / self.state)
        };
        let (mut left, mut written) = (Left::new(), BTreeSet::new());
        for r in 0..w.live as i64 {
            for o in c
                .outputs
                .iter()
                .filter(|o| o.view.cells[0].buffer.0 == store)
            {
                for t in 0..i64::from(w.starts[REQUESTS]) {
                    let pt = [t, 0, 0, r];
                    let own = o
                        .pin
                        .as_ref()
                        .map_or(Some(true), |p| holds(p.guards.as_slice(), &pt))?;
                    if own
                        && holds(o.view.guards.as_slice(), &pt)?
                        && holds(o.live.as_slice(), &pt)?
                    {
                        left.insert((t, r, state(&o.view.cells[0].offset, &pt)?));
                    }
                }
            }
            for v in c
                .events
                .iter()
                .flat_map(|e| &e.writes)
                .filter(|v| v.cells[0].buffer.0 == store)
            {
                let pt = [r, 0, 0];
                if holds(v.guards.as_slice(), &pt)? {
                    written.insert((r, state(&v.cells[0].offset, &pt)?));
                }
            }
        }
        Some((left, written))
    }

    /// The contract `of` leaves the state of each row in that row's own place, and may write these
    /// places and no other. Asked of runs of every length.
    fn each_in_its_place(&self, of: &ContractWire) -> Result<(), String> {
        for run in 1..=STEP as i32 {
            let w = right(&[run, 2, STEP as i32 + 1 - run]);
            let rows = |r: usize| (w.starts[r]..w.starts[r + 1]).zip(w.to[r]);
            let left: Left = (0..w.live)
                .flat_map(|r| rows(r).map(move |(t, to)| (t.into(), r as i64, to.into())))
                .collect();
            let written = left.iter().map(|(_, r, to)| (*r, *to)).collect();
            let is = self
                .leaves(of, &w)
                .ok_or_else(|| format!("runs of {run}: a word outside of its table"))?;
            if is.0 != left {
                return Err(format!("runs of {run}: left {:?}, right is {left:?}", is.0));
            }
            if is.1 != written {
                return Err(format!(
                    "runs of {run}: written {:?}, right is {written:?}",
                    is.1
                ));
            }
        }
        Ok(())
    }
}

#[test]
fn each_row_leaves_its_state_in_its_own_place() -> Result<(), String> {
    all().iter().try_for_each(|c| {
        c.each_in_its_place(&c.contract)
            .map_err(|why| format!("{}: {why}", c.name))
    })
}

/// Planted in the contract, at each place: its state is that of the row after or before; it stands
/// in the place after or before; and a launch writes the place after the one that is its own.
#[test]
fn a_state_in_the_place_of_another_row_is_found() {
    // `t` counts up in one of the two terms that say `t == starts[r] + place`, and down in the
    // other.
    let later = |g: &mut AffineWire, by: i64| {
        let up = g
            .linear
            .terms
            .iter()
            .any(|(n, v)| *n > 0 && *v == VarWire::Dim(0));
        g.linear.constant -= if up { by } else { -by };
    };
    for c in all() {
        let store = c
            .buffers
            .iter()
            .position(|b| *b == "state")
            .expect("the store") as u64;
        let places: Vec<usize> = (0..c.contract.outputs.len())
            .filter(|o| c.contract.outputs[*o].view.cells[0].buffer.0 == store)
            .collect();
        assert_eq!(places.len(), STEP, "{}: a result for each place", c.name);
        let found = |why: &str, plant: &dyn Fn(&mut ContractWire)| {
            let mut wrong = c.contract.clone();
            plant(&mut wrong);
            assert!(wrong != c.contract, "the plant changes nothing: {why}");
            assert!(c.each_in_its_place(&wrong).is_err(), "{}: {why}", c.name);
        };
        for (place, o) in places.iter().enumerate() {
            for by in [-1, 1] {
                let why = |of: &str| format!("place {place}, {of} {by}");
                // One row on, the state of the last place is no row's at all: that is found too.
                found(&why("the row"), &|c| {
                    c.outputs[*o].live.iter_mut().for_each(|g| later(g, by))
                });
                // The word before the first place is another request's, and so is the one behind
                // the last.
                found(&why("the word"), &|c| {
                    c.outputs[*o].view.cells[0].offset.words[0].1.index.constant += by;
                });
            }
        }
        let mut writes = 0;
        for e in 0..c.contract.events.len() {
            for v in 0..c.contract.events[e].writes.len() {
                if c.contract.events[e].writes[v].cells[0].buffer.0 == store {
                    writes += 1;
                    found(&format!("launch {e}, write {v}"), &|c| {
                        c.events[e].writes[v].cells[0].offset.words[0]
                            .1
                            .index
                            .constant += 1;
                    });
                }
            }
        }
        assert!(writes >= STEP, "{}: {writes} writes of the store", c.name);
    }
}

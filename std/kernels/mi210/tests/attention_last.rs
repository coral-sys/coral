//! **The split pair over the last positions of each request**
//! (`contracts/paged/attention_last.rs`): what differs from the pair over a whole request, what the
//! small kernel in front of it leaves for any first row, and which positions the contract then says
//! a row reads. The two rules here are written each by itself: `listed` as the kernel's source
//! counts, `kept` as the statement reads.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::paged::{PAGES, REQUESTS, ROWS, SLOTS};
use common::step::Step;
use coral_kernel_mi210::binaries::code;
use coral_kernel_mi210::catalog::blocks::blocks;
use coral_kernel_mi210::contracts::paged::attention::split_kv;
use coral_kernel_mi210::contracts::paged::attention_last::split_kv_last;
use coral_kernel_mi210::pools::{pages_in_range32, HEADS_16_4, HEADS_32_8, HEADS_32_8_LAST_2048};
use coral_plan_schema::data::*;
use std::collections::BTreeMap;

const PAGE: i64 = HEADS_32_8.PAGE as i64;
/// The most positions that a row reads, and the pages that they fill.
const LAST: i64 = HEADS_32_8_LAST_2048.MAX_LEN as i64;
const ROW: usize = HEADS_32_8_LAST_2048.TABLE_ROW;
/// The entries of a request's row of the step's own table.
const WIDTH: usize = HEADS_32_8.TABLE_ROW;
/// The requests of every step here.
const LIVE: usize = 2;

/// A contract with the names of its buffers by their numbers, and its operation.
struct Text {
    contract: ContractWire,
    names: BTreeMap<u64, &'static str>,
    /// Its operation's name and words.
    op: (&'static str, Vec<Option<u64>>),
}

macro_rules! text {
    ($row:expr) => {{
        let row = $row.expect("a row");
        Text {
            contract: row.contract().expect("a contract"),
            names: row
                .buffers()
                .expect("its buffers")
                .iter()
                .map(|b| (b.0 .0, b.1))
                .collect(),
            op: match &row.ops().expect("its operation")[..] {
                [op] => (op.1, op.2.clone()),
                more => panic!("{more:?}"),
            },
        }
    }};
}

fn last(row: usize) -> Text {
    let most = pages_in_range32([&HEADS_32_8, &HEADS_16_4][row]);
    text!(split_kv_last::variant(
        row, ROWS, LIVE, REQUESTS, PAGES, most, SLOTS
    ))
}

/// The pair with 16 pieces a text over all of it, of the same heads.
fn whole(row: usize) -> Text {
    let most = pages_in_range32([&HEADS_32_8, &HEADS_16_4][row]);
    text!(split_kv::variant(
        [1, 4][row],
        ROWS,
        LIVE,
        REQUESTS,
        PAGES,
        most,
        SLOTS,
        blocks(split_kv::LAUNCHES, [1, 4][row], LIVE, LIVE)
    ))
}

impl Text {
    fn said(&self, a: &ArgWire) -> String {
        match a {
            ArgWire::Ptr { buffer, offset } => format!("{} + {offset:?}", self.names[&buffer.0]),
            other => format!("{other:?}"),
        }
    }

    fn launches(&self) -> Vec<&LaunchWire> {
        self.contract
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .collect()
    }
}

/// **The pair is launched as over a whole text, but for the table, its width and the lengths**,
/// which are those that the small kernel wrote.
#[test]
fn the_pair_is_given_the_short_table_and_nothing_else_differs() {
    let builds = [
        [
            &code::VUA_DECODE_BF16_QH32_G4_D128_P16_S16_R32,
            &code::VUA_REDUCE_BF16_QH32_G4_D128_S16,
        ],
        [
            &code::VUA_DECODE_BF16_QH16_G4_D128_P16_S16_R32,
            &code::VUA_REDUCE_BF16_QH16_G4_D128_S16,
        ],
    ];
    for (row, builds) in builds.into_iter().enumerate() {
        let (a, b) = (whole(row), last(row));
        // The words of the operator are the same too, but for the window.
        let mut words = b.op.1.clone();
        assert_eq!((words.len(), words[5].replace(0)), (8, Some(LAST as u64)));
        assert_eq!(a.op, (b.op.0, words));
        let (of_a, of_b) = (a.launches(), b.launches());
        assert_eq!((of_a.len(), of_b.len()), (2, 3));
        let mut others = vec![];
        for ((one, other), build) in of_a.iter().zip(&of_b[1..]).zip(builds) {
            assert_eq!(
                (&one.digest, &one.grid, one.args.len()),
                (&other.digest, &other.grid, build.params.len())
            );
            for ((p, x), y) in build.params.iter().zip(&one.args).zip(&other.args) {
                if a.said(x) != b.said(y) {
                    let name =
                        |t: &Text, v| t.said(v).split(' ').next().unwrap_or_default().to_string();
                    others.push((p.name, name(&a, x), name(&b, y)));
                }
            }
        }
        let others: Vec<_> = others
            .iter()
            .map(|(p, x, y)| (*p, x.as_str(), y.as_str()))
            .collect();
        let pointers: Vec<_> = others
            .iter()
            .filter(|o| !o.0.contains("stride"))
            .copied()
            .collect();
        let widths = others
            .iter()
            .filter(|o| o.0 == "block_table_stride")
            .count();
        let want = [
            // Not used by this build: the first rows, which start-up asks to be given beside the
            // table.
            ("output_ptr", "Null", "first_row"),
            ("block_tables_ptr", "table", "view"),
            ("seq_lens_ptr", "lens", "seen"),
            // Not used by this build: the table by which its reads are said.
            ("rswa_prefix_lens_ptr", "Null", "table"),
            ("seq_lens_ptr", "lens", "seen"),
        ];
        assert_eq!((pointers, widths, others.len()), (want.to_vec(), 2, 7));
        // It reads by the short table and is said to read by the step's, so it asks all that the
        // small kernel says of the two.
        let [list, parts, _] = &b.contract.events[..] else {
            panic!("{} events", b.contract.events.len());
        };
        assert!(!list.int_post.is_empty());
        assert!(list.int_post.iter().all(|f| parts.int_pre.contains(f)));
    }
}

/// The words of a step of one row a request.
#[derive(Clone)]
struct Words {
    table: Vec<i64>,
    lens: Vec<i64>,
    first: Vec<i64>,
    view: Vec<i64>,
    seen: Vec<i64>,
}

/// Page `p` of request `r` in the pool: no two are one.
fn page_of(r: usize, p: i64) -> i64 {
    20_000 - 2 * p - r as i64
}

/// The step in which request `r` has `lens[r]` positions and may read from `first[r]` on, with what
/// the small kernel makes of it.
fn step_of(lens: [i64; LIVE], first: [i64; LIVE]) -> Words {
    let table = (0..LIVE).flat_map(|r| {
        (0..WIDTH as i64).map(move |p| if PAGE * p < lens[r] { page_of(r, p) } else { 0 })
    });
    let mut w = Words {
        table: table.collect(),
        lens: lens.to_vec(),
        first: first.to_vec(),
        view: vec![],
        seen: vec![],
    };
    for r in 0..LIVE {
        let (view, seen) = listed(&w.table[r * WIDTH..(r + 1) * WIDTH], lens[r], first[r]);
        w.view.extend(view);
        w.seen.push(seen);
    }
    w
}

/// What `src/last_pages.hip` writes for a request, in its own steps.
fn listed(table: &[i64], len: i64, first: i64) -> (Vec<i64>, i64) {
    let given = (first + PAGE - 1) / PAGE;
    let room = if len > LAST {
        (len - LAST + PAGE - 1) / PAGE
    } else {
        0
    };
    let from = given.max(room);
    let left = if len > from * PAGE {
        len - from * PAGE
    } else {
        0
    };
    let view = (0..ROW as i64).map(|j| {
        if j * PAGE < left {
            table[(from + j) as usize]
        } else {
            0
        }
    });
    (view.collect(), left)
}

/// Whether a row at position `len - 1` reads position `j`, as the statement says it.
fn kept(len: i64, first: i64, j: i64) -> bool {
    let page = j - j % PAGE;
    first <= page && len - page <= LAST && j < len
}

impl Text {
    fn step(&self, w: &Words) -> Step {
        let words = |name: &str| match name {
            "table" => w.table.clone(),
            "starts" => (0..=LIVE as i64).collect(),
            "lens" => w.lens.clone(),
            "first_row" => w.first.clone(),
            "view" => w.view.clone(),
            "seen" => w.seen.clone(),
            _ => vec![],
        };
        let live = LIVE as i64;
        Step {
            params: BTreeMap::from([
                (ROWS.0, live),
                (REQUESTS.0, live),
                (PAGES.0, 20_001),
                (SLOTS.0, live),
            ]),
            words: self
                .names
                .iter()
                .map(|(b, name)| (*b, words(name)))
                .collect(),
        }
    }

    /// How many of its facts are false of the step: those that a launch asks and those that one
    /// promises.
    fn wrong(&self, w: &Words) -> usize {
        let step = self.step(w);
        let facts = self
            .contract
            .events
            .iter()
            .flat_map(|e| e.int_pre.iter().chain(&e.int_post));
        facts.filter(|f| !step.holds(f)).count()
    }
}

/// Lengths and first rows at each edge: a page's, the 2,048's and the longest text's.
const STEPS: [([i64; LIVE], [i64; LIVE]); 8] = [
    ([1, 16], [0, 0]),
    ([17, 2_048], [16, 0]),
    ([2_049, 2_049], [0, 1]),
    ([5_000, 5_000], [2_952, 2_953]),
    ([5_000, 5_000], [4_990, 4_992]),
    ([5_000, 300], [5_000, 299]),
    ([131_072, 131_071], [0, 129_024]),
    ([131_072, 40], [131_072, 33]),
];

/// **For any first row up to the length, what the small kernel leaves is what the contract promises
/// of it**, and all that the pair asks.
#[test]
fn the_list_keeps_every_fact_for_any_first_row() {
    let text = last(0);
    for (lens, first) in STEPS {
        let w = step_of(lens, first);
        assert_eq!(text.wrong(&w), 0, "{lens:?} from {first:?}");
        for r in 0..LIVE {
            let positions = (0..lens[r]).filter(|j| kept(lens[r], first[r], *j)).count() as i64;
            assert_eq!(
                w.seen[r], positions,
                "request {r} of {lens:?} from {first:?}"
            );
        }
    }
}

/// **The small kernel is given the results too**: the pair writes none for a request with nothing
/// left (seen on an MI210), so what stood there would stay, and nothing on the host would say so.
#[test]
fn the_small_kernel_writes_the_row_of_a_request_with_nothing_left() {
    for row in 0..2 {
        let text = last(row);
        let [list, _, join] = text.launches()[..] else {
            panic!("three launches")
        };
        let given = |l: &LaunchWire, name: &str| {
            l.args
                .iter()
                .any(|a| matches!(a, ArgWire::Ptr { buffer, .. } if text.names[&buffer.0] == name))
        };
        assert!(["out", "starts", "seen"]
            .iter()
            .all(|name| given(list, name)));
        assert!(["out", "starts", "seen"]
            .iter()
            .all(|name| given(join, name)));
    }
}

/// What a plant does to the words.
type Plant = fn(&mut Words);

/// Planted: a list or a length that the kernel would not leave.
#[test]
fn a_wrong_list_is_refused() {
    let plants: [(&str, Plant); 7] = [
        ("a list that begins a page early", |w| {
            w.view[0] = page_of(0, 184);
            w.seen[0] += PAGE;
        }),
        ("a list that leaves a page out", |w| {
            w.view.rotate_left(1);
            w.seen[0] -= PAGE;
        }),
        ("a page of the other request", |w| {
            w.view[3] = page_of(1, 188)
        }),
        ("a length of one position less", |w| w.seen[0] -= 1),
        ("a length of one position more", |w| w.seen[0] += 1),
        ("an entry that is no page of the pool", |w| {
            w.view[ROW - 1] = -1
        }),
        ("a first row past the longest text", |w| {
            w.first[1] = HEADS_32_8.MAX_LEN as i64 + 1
        }),
    ];
    let text = last(0);
    let right = step_of([5_000, 5_000], [2_953, 4_000]);
    assert_eq!((text.wrong(&right), right.view[0]), (0, page_of(0, 185)));
    for (what, plant) in plants {
        let mut w = right.clone();
        plant(&mut w);
        assert!(text.wrong(&w) > 0, "{what}");
    }
}

/// **A row reads the positions that are kept, each at its own place in the pool, and no other**:
/// the keys and the values of both ports, and what the pair itself is said to read.
#[test]
fn a_row_reads_the_kept_positions_and_no_other() {
    let text = last(0);
    let parts = [HEADS_32_8.K_AT, HEADS_32_8.V_AT];
    let reads: Vec<_> = text.contract.events[1..]
        .iter()
        .flat_map(|e| &e.reads)
        .filter(|v| text.names[&v.cells[0].buffer.0] == "kv")
        .collect();
    for (lens, first) in STEPS {
        let w = step_of(lens, first);
        let step = text.step(&w);
        for r in 0..LIVE {
            for (port, part) in text.contract.inputs[1..3].iter().zip(parts) {
                let want: Vec<i64> = (0..lens[r])
                    .filter(|j| kept(lens[r], first[r], *j))
                    .map(|j| place(r, j) + part as i64)
                    .collect();
                let case = format!("request {r} of {lens:?} from {first:?}");
                assert_eq!(cells(&step, &port.view, r, lens[r]), want, "{case}");
                let said = reads.iter().filter(|v| cells(&step, v, r, lens[r]) == want);
                assert!(
                    said.count() >= 1,
                    "{case}: a launch says that it reads them"
                );
            }
        }
    }
}

/// The element of a row that is looked at.
const ELEMENT: i64 = 5;

/// Where [`ELEMENT`] of position `j` of request `r` lies behind the start of a page's keys or
/// values.
fn place(r: usize, j: i64) -> i64 {
    page_of(r, j / PAGE) * HEADS_32_8.PAGE_BYTES as i64
        + 2 * (j % PAGE * HEADS_32_8.KV as i64 + ELEMENT)
}

/// The places of [`ELEMENT`] that `view` has for request `r`, whose one row is row `r`, among its
/// first `len` positions and a page behind them. A coordinate is known by how far it goes.
fn cells(step: &Step, view: &ViewWire, r: usize, len: i64) -> Vec<i64> {
    let most: Vec<i64> = view.bounds.iter().map(|b| step.linear(b, &[])).collect();
    let at = |j: i64| -> Vec<i64> {
        let coordinate = |m: &i64| match *m {
            m if m == HEADS_32_8.MAX_LEN as i64 => j,
            m if m == WIDTH as i64 => j / PAGE,
            m if m == PAGE => j % PAGE,
            m if m == HEADS_32_8.KV as i64 => ELEMENT,
            m if m == LIVE as i64 => r as i64,
            1 => 0,
            m => panic!("a coordinate of {m}"),
        };
        most.iter().map(coordinate).collect()
    };
    let behind = (len + PAGE).min(HEADS_32_8.MAX_LEN as i64);
    (0..behind)
        .map(at)
        .filter(|p| view.guards.iter().all(|g| step.value(g, p) >= 0))
        .map(|p| step.value(&view.cells[0].offset, &p))
        .collect()
}

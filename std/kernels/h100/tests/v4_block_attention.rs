//! **The attention of the block that DeepSeek-V4-Flash's drafter proposes**
//! (`contracts/paged/drafter.rs`): which kept rows it reads, by the words of its list and of its
//! ports. A request's first row is where they begin at the earliest. One launch copies them out of
//! the store, and the attention reads the copy. The steps are made here, and the list in the way
//! that `v4_block_rows.cu` says; each wrong list breaks a fact.
//!
//! Not held: that the kernels write this list, and at each place of the copy the row that the list
//! means by it. A program on an H100 holds both code objects to what the host makes.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;
#[path = "hand/words.rs"]
mod words;

use coral_kernel_h100::contracts::paged::drafter::block_attention;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, Given};
use hand::ROWS;

const EACH: i64 = 6;
const WINDOW: i64 = 128;
const COLUMNS: i64 = 192;
const PAGE: i64 = 128;
const TABLE_ROW: i64 = 4_096;
/// The plan's rows and requests, and how many of them are live: two rows and one request are not.
const PLAN_ROWS: usize = LIVE * EACH as usize + 2;
const REQUESTS: usize = 4;
const LIVE: usize = 3;

/// The length and the first row of each live request, block included: none left out; one inside a
/// page; all in front of the block; a block alone; the window's own first row and the one behind
/// it.
const STEPS: [[(i64, i64); LIVE]; 3] = [
    [(300, 0), (300, 250), (300, 300 - EACH)],
    [(EACH, 0), (EACH + WINDOW, 0), (EACH + WINDOW + 1, 1)],
    [
        (400, 400 - EACH - WINDOW),
        (400, 401 - EACH - WINDOW),
        (140, 128),
    ],
];

fn of() -> Given {
    let [a, b, c] = [1, 2, 3].map(ParamIxWire);
    given!(block_attention, 0, PLAN_ROWS, a, REQUESTS, b, 64, c).expect("a contract")
}

/// What stands in the step's tables and in the list, by a buffer's name and a place.
struct Step {
    texts: [(i64, i64); LIVE],
    counts: Vec<i64>,
    list: Vec<i64>,
}

impl Step {
    /// The list of `texts` where row `t` reads `of(length, first row)`: the first position and how
    /// many.
    fn made(texts: [(i64, i64); LIVE], of: impl Fn(i64, i64) -> (i64, i64)) -> Self {
        let mut step = Self {
            texts,
            counts: vec![0; PLAN_ROWS],
            list: vec![-1; PLAN_ROWS * COLUMNS as usize],
        };
        for t in 0..LIVE * EACH as usize {
            let r = t / EACH as usize;
            let (_, count) = of(texts[r].0, texts[r].1);
            step.counts[t] = count;
            for k in 0..count {
                step.list[t * COLUMNS as usize + k as usize] = COLUMNS * r as i64 + k;
            }
        }
        step
    }

    fn word(&self, name: &str, at: i64) -> i64 {
        let text = |r: i64| self.texts.get(r as usize).copied().unwrap_or((0, 0));
        match name {
            "starts" => EACH * at.min(LIVE as i64),
            "lens" => text(at).0,
            "first_row" => text(at).1,
            "table" => page(at / TABLE_ROW, at % TABLE_ROW),
            "counts" => self.counts[at as usize],
            "list" => self.list[at as usize],
            _ => panic!("a word of {name}"),
        }
    }

    fn linear(l: &LinearWire, at: &[i64]) -> i64 {
        l.terms.iter().fold(l.constant, |sum, (by, x)| {
            sum + by
                * match x {
                    VarWire::Dim(d) => at[*d as usize],
                    VarWire::Param(p) if *p == ROWS => LIVE as i64 * EACH,
                    VarWire::Param(ParamIxWire(n)) => [LIVE as i64, 64, 32][*n as usize - 1],
                    other => panic!("{other:?}"),
                }
        })
    }

    fn sum(&self, of: &Given, a: &AffineWire, at: &[i64]) -> i64 {
        a.words
            .iter()
            .fold(Self::linear(&a.linear, at), |sum, (by, w)| {
                sum + by * self.word(of.name(w.buffer.0), Self::linear(&w.index, at))
            })
    }

    /// Whether `fact` holds.
    fn holds(&self, of: &Given, fact: &AssertWire) -> bool {
        let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = fact
        else {
            panic!("another kind of fact: {fact:?}")
        };
        let bounds: Vec<_> = bounds.iter().map(|b| Self::linear(b, &[])).collect();
        let mut points = vec![vec![]];
        for n in &bounds {
            let next = |at: Vec<i64>| {
                let all = 0..*n;
                all.map(move |x| [&at[..], &[x]].concat())
            };
            points = points.into_iter().flat_map(next).collect();
        }
        points.iter().all(|at| {
            guards.iter().any(|g| self.sum(of, g, at) < 0) || self.sum(of, conclusion, at) >= 0
        })
    }
}

/// Page `p` of request `r`: no two are the same, and none follows the one before.
fn page(r: i64, p: i64) -> i64 {
    (p * 7 + r * 16 + 3) % 64
}

/// The rows that a request's block reads.
fn right(length: i64, first_row: i64) -> (i64, i64) {
    let from = (length - EACH - WINDOW).max(first_row);
    (from, length - from)
}

#[test]
fn the_list_begins_at_the_first_row() {
    let of = of();
    assert!(
        of.launches()[0].contains(" first_row=first_row "),
        "{}",
        of.launches()[0]
    );
    assert_eq!(
        of.touches(0),
        [vec!["first_row", "lens", "starts"], vec!["counts", "list"]]
    );
    let facts = &of.contract.events[0].int_post;
    let broken = |step: &Step| facts.iter().filter(|f| !step.holds(&of, f)).count();
    for texts in STEPS {
        assert_eq!(broken(&Step::made(texts, right)), 0, "{texts:?}");
    }
    // Every wrong list, in a step where it differs from the right one.
    type Wrong = fn(i64, i64) -> (i64, i64);
    let wrong: [(&str, Wrong); 4] = [
        ("no first row is asked", |length, _| right(length, 0)),
        ("one row more in front", |length, first| {
            (right(length, first).0 - 1, right(length, first).1 + 1)
        }),
        ("the oldest row is left out", |length, first| {
            (right(length, first).0 + 1, right(length, first).1 - 1)
        }),
        ("the block's last row is left out", |length, first| {
            (right(length, first).0, right(length, first).1 - 1)
        }),
    ];
    for (what, list) in wrong {
        assert!(
            broken(&Step::made([(300, 250), (300, 260), (300, 200)], list)) > 0,
            "{what}"
        );
    }
    for (what, by) in [
        ("each place is the one behind it", 1),
        ("each place is in the run of the next request", COLUMNS),
    ] {
        let mut moved = Step::made(STEPS[0], right);
        moved
            .list
            .iter_mut()
            .filter(|x| **x >= 0)
            .for_each(|x| *x += by);
        assert!(broken(&moved) > 0, "{what}");
    }
    let mut more = Step::made(STEPS[0], right);
    more.list[COLUMNS as usize - 1] = 0;
    assert!(broken(&more) > 0, "a row behind the count");
    // A row of the plan that no request has reads nothing.
    let nobodys = LIVE * EACH as usize;
    let mut more = Step::made(STEPS[0], right);
    more.counts[nobodys] = 1;
    assert!(broken(&more) > 0, "a count of nobody's row");
    let mut more = Step::made(STEPS[0], right);
    more.list[nobodys * COLUMNS as usize] = 0;
    assert!(broken(&more) > 0, "a place of nobody's row");
}

/// The ports name for each row of the block the positions from the first row on, and no other.
#[test]
fn a_port_leaves_out_what_the_list_leaves_out() {
    let of = of();
    let pool: Vec<_> = of
        .contract
        .inputs
        .iter()
        .map(|i| &i.view)
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool")
        .collect();
    assert_eq!(pool.len(), 3, "the codes, their scales and the floats");
    for texts in STEPS {
        let step = Step::made(texts, right);
        for (view, t, j) in pool
            .iter()
            .flat_map(|v| (0..LIVE as i64 * EACH).map(move |t| (v, t)))
            .flat_map(|(v, t)| (0..WINDOW + EACH).map(move |j| (v, t, j)))
        {
            let (length, first_row) = texts[(t / EACH) as usize];
            let m = length - 1 - j;
            let at = [t, j, 0, t / EACH, m.max(0) / PAGE, m.max(0) % PAGE];
            let named = view.guards.iter().all(|g| step.sum(&of, g, &at) >= 0);
            assert_eq!(named, m >= first_row, "row {t}, {j} back: {texts:?}");
        }
    }
}

/// What the host asks before a step goes: a first row behind the block's own first one is refused,
/// for it would leave out rows of the block, and one below 0.
#[test]
fn a_first_row_inside_the_block_is_refused() {
    let of = of();
    let asked: Vec<_> = of
        .contract
        .events
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter(|f| {
            format!("{f:?}").contains(&format!("buffer: BufferIxWire({})", of.buffer("first_row")))
        })
        .collect();
    assert!(!asked.is_empty());
    let refused = |first: i64| {
        asked
            .iter()
            .any(|f| !Step::made([(300, first), (300, 0), (300, 0)], right).holds(&of, f))
    };
    assert_eq!(
        [-1, 0, 300 - EACH, 301 - EACH].map(refused),
        [true, false, false, true]
    );
}

/// **The attention reads no byte of the store**: the copy does, a launch of each layer, and is
/// given all that says which rows, the pages, the lengths and the first rows.
#[test]
fn the_copy_alone_reads_the_store() {
    let of = of();
    let read: Vec<Vec<&str>> = (0..of.contract.events.len())
        .map(|n| of.touches(n)[0].clone())
        .collect();
    let reads = |name: &str| read.iter().map(|r| r.contains(&name)).collect::<Vec<_>>();
    assert_eq!(
        reads("pool"),
        [false, false, true, false, false],
        "{read:?}"
    );
    for table in ["table", "lens", "starts", "first_row"] {
        assert!(read[2].contains(&table), "the copy is not given {table}");
    }
    assert_eq!(reads("kept"), [false, false, false, true, false]);
    assert!(of.touches(2)[1].contains(&"kept"));
}

/// **Every row that the list names is a declared read of the copy, and none in front of the first
/// row is**: place `k` of a row's list is the `k`-th kept row of its request's block.
#[test]
fn the_reads_hold_every_row_of_the_list() {
    let of = of();
    let reads = &of.contract.events[2].reads;
    let by_table: Vec<_> = reads
        .iter()
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool" && !v.guards.is_empty())
        .collect();
    assert_eq!(by_table.len(), 2, "a row and its scales");
    // The bytes of row `x` of the pool: 576 a row, and behind all rows of a page 8 a row.
    let bytes = [
        |x: i64| 584 * PAGE * (x / PAGE) + 576 * (x % PAGE),
        |x: i64| 584 * PAGE * (x / PAGE) + 576 * PAGE + 8 * (x % PAGE),
    ];
    let left_out = |step: &Step| {
        let named = (0..PLAN_ROWS as i64 * COLUMNS)
            .map(|x| (x / COLUMNS, x % COLUMNS, step.word("list", x)));
        let missing = |(t, k, row): &(i64, i64, i64)| {
            let r = t / EACH;
            let m = step.word("lens", r) - step.word("counts", *t) + k;
            let at = [0, m / PAGE, 0, r, m % PAGE];
            !by_table.iter().zip(&bytes).all(|(v, byte)| {
                v.guards.iter().all(|g| step.sum(&of, g, &at) >= 0)
                    && step.sum(&of, &v.cells[0].offset, &at)
                        == byte(PAGE * page(r, m / PAGE) + m % PAGE)
            }) || *row != COLUMNS * r + k
        };
        named
            .filter(|(_, _, row)| *row >= 0)
            .filter(missing)
            .count()
    };
    for texts in STEPS {
        let step = Step::made(texts, right);
        assert_eq!(left_out(&step), 0, "{texts:?}");
        for (r, (_, first)) in texts
            .iter()
            .enumerate()
            .filter(|(_, (_, first))| *first > 0)
        {
            let at = [0, (first - 1) / PAGE, 0, r as i64, (first - 1) % PAGE];
            assert!(
                by_table
                    .iter()
                    .all(|v| v.guards.iter().any(|g| step.sum(&of, g, &at) < 0)),
                "{texts:?}, {r}"
            );
        }
    }
    // The control: a list that asks no first row names rows that no read has.
    assert!(
        left_out(&Step::made(
            [(300, 250), (300, 0), (300, 0)],
            |length, _| right(length, 0)
        )) > 0
    );
}

/// The plan verifier takes a word of a launch's views for written where the launch asks something
/// of its table, from the first word on. The attention goes by the list alone, whose range the
/// list's launch leaves once a step, so the two halves are asked as a plan has them.
#[test]
fn a_launch_asks_of_each_table_that_its_views_go_by() {
    let of = of();
    let (first, rest) = coral_plan_schema::once::cut(of.contract.clone(), 2)
        .expect("two launches that run once a step");
    assert_eq!(words::unasked(&of, &first.events), Vec::<String>::new());
    assert_eq!(words::unasked(&of, &rest.events), Vec::<String>::new());
}

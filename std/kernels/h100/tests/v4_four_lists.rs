//! **What a step's lists of four rows a block say** (`blocks_of_rows` and what stands behind it in
//! `contract-parts/src/kept.rs`), asked of steps made here: a right list keeps every fact, and each
//! wrong one breaks some. The lists are made position by position, not in the way of
//! `v4_four_places.cu`.
//!
//! Not held: that the kernel writes these lists. A program on an H100 held its code object to lists
//! made by the host.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;
#[path = "hand/solved.rs"]
mod solved;

use coral_kernel_h100::contracts::paged::prompt_attention::{prompt_chosen_at_once, prompt_entries};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, Given};
use hand::ROWS;
use solved::{all_facts, outside, without_room, Words};

/// The plan's rows and requests; a row or more and a request or more are not live.
const PLAN_ROWS: usize = 24;
const REQUESTS: usize = 5;
const PAGE: i64 = 128;
const WINDOW: i64 = 128;
/// The unpacked pages of the window, and the words of a block: its places and the one behind them.
const TAKEN: i64 = 128;
const WORDS: i64 = 4_353;
const PLACES: i64 = 1 << 28;
/// An entry stands for so many positions, and a page of the second store has one.
const BLOCK: i64 = 128;
/// Entries of a request in each table.
const TABLE_ROW: i64 = 4_096;

fn of() -> Given {
    let p = ParamIxWire;
    given!(
        prompt_entries,
        0,
        PLAN_ROWS,
        p(1),
        REQUESTS,
        p(2),
        512,
        p(3),
        512,
        p(4)
    )
    .expect("a contract")
}

/// The facts among `all` that name each of `buffers`.
fn naming(of: &Given, all: &[AssertWire], buffers: [&str; 3]) -> Vec<AssertWire> {
    let names = |f: &&AssertWire| {
        buffers
            .iter()
            .all(|n| format!("{f:?}").contains(&format!("buffer: BufferIxWire({}),", of.buffer(n))))
    };
    all.iter().filter(names).cloned().collect()
}

/// The facts of the page list that `from` goes by, in the contract of the chosen entries, whose
/// lists of every layer are made by it.
fn by_from() -> (Given, Vec<AssertWire>) {
    let p = ParamIxWire;
    let of = given!(
        prompt_chosen_at_once,
        0,
        512,
        p(1),
        REQUESTS,
        p(2),
        512,
        p(3),
        512,
        p(4)
    )
    .expect("a contract");
    let facts = naming(
        &of,
        &of.contract.events[0].int_post,
        ["from", "taken", "table"],
    );
    (of, facts)
}

/// A request's length and its rows in the step, its last ones. The first page of the window's table
/// is not page 0 of the text where old pages went back.
type Text = (i64, i64);

/// The tables of a step.
#[derive(Clone)]
struct Step {
    texts: Vec<Text>,
    from: Vec<i64>,
    taken: Vec<i64>,
    taken_2: Vec<i64>,
    from_2: Vec<i64>,
    counts: Vec<i64>,
    list: Vec<i64>,
}

/// Page `p` of the table of request `r` in store `store`: no two requests have one alike.
fn page(store: i64, r: i64, p: i64) -> i64 {
    (r * 97 + p * 5 + store * 41 + 7) % 512
}

impl Step {
    fn starts(&self, r: i64) -> i64 {
        self.texts.iter().take(r as usize).map(|t| t.1).sum()
    }

    fn rows(&self) -> i64 {
        self.starts(self.texts.len() as i64)
    }

    fn owner(&self, t: i64) -> (i64, i64) {
        let r = (0..self.texts.len() as i64)
            .find(|r| t < self.starts(r + 1))
            .expect("a live row");
        // The row's own position.
        (r, self.texts[r as usize].0 - self.starts(r + 1) + t)
    }

    /// The first position that row `t` reads.
    fn low(&self, t: i64) -> i64 {
        (self.owner(t).1 + 1 - WINDOW).max(0)
    }

    fn closed(&self, t: i64) -> i64 {
        (self.owner(t).1 + 1) / BLOCK
    }

    /// The pages that a request gave back.
    fn first(&self, r: i64) -> i64 {
        let (length, rows) = self.texts[r as usize];
        (length - rows + 1 - WINDOW).max(0) / PAGE
    }

    /// The step's lists, with `blocks` as (first row, how many) one behind the other.
    fn made(texts: &[Text], blocks: Option<Vec<(i64, i64)>>) -> Self {
        let all = PLAN_ROWS.div_ceil(4) + REQUESTS;
        let mut step = Self {
            texts: texts.to_vec(),
            from: vec![],
            taken: vec![],
            taken_2: vec![],
            from_2: vec![],
            counts: vec![0; all],
            list: vec![0; all * WORDS as usize],
        };
        // The pages of each request, one behind the other, and where they begin.
        let (mut at, mut at_2) = (vec![], vec![]);
        for r in 0..texts.len() as i64 {
            let (length, rows) = texts[r as usize];
            at.push(step.taken.len() as i64);
            step.from.push(if rows > 0 {
                step.taken.len() as i64 - step.first(r)
            } else {
                0
            });
            at_2.push(step.taken_2.len() as i64);
            step.from_2.push(if rows > 0 {
                step.taken_2.len() as i64
            } else {
                0
            });
            if rows > 0 {
                let window: Vec<i64> = (step.first(r)..=(length - 1) / PAGE)
                    .map(|p| page(0, r, p - step.first(r)))
                    .collect();
                step.taken.extend(window);
                step.taken_2
                    .extend((0..length / BLOCK).map(|p| page(1, r, p)));
            }
        }
        step.taken.resize(TAKEN as usize, 0);
        let blocks = blocks.unwrap_or_else(|| {
            let of = |r: usize| {
                let (from, to) = (step.starts(r as i64), step.starts(r as i64 + 1));
                (from..to).step_by(4).map(move |t| (t, (to - t).min(4)))
            };
            (0..texts.len()).flat_map(of).collect()
        });
        for (g, (t, many)) in blocks.into_iter().enumerate() {
            let (r, last) = step.owner(t + many - 1);
            let word = |step: &Step, place: i64, reads: &dyn Fn(i64) -> bool| {
                let who: i64 = (0..many)
                    .filter(|i| step.owner(t + i).0 == r && reads(t + i))
                    .map(|i| 1 << (i))
                    .sum();
                i64::from((who as u32) as i32) * PLACES + place - if who >= 8 { 1 << 32 } else { 0 }
            };
            let mut places = vec![];
            for m in step.low(t).min(last)..=last {
                let place = (at[r as usize] + m / PAGE - step.first(r)) * PAGE + m % PAGE;
                places.push(word(&step, place, &|u| {
                    step.low(u) <= m && m <= step.owner(u).1
                }));
            }
            for e in 0..step.closed(t + many - 1) {
                places.push(word(&step, TAKEN * PAGE + at_2[r as usize] + e, &|u| {
                    e < step.closed(u)
                }));
            }
            step.counts[g] = places.len() as i64;
            let begin = g * WORDS as usize;
            step.list[begin..begin + places.len()].copy_from_slice(&places);
            step.list[begin + WORDS as usize - 1] = 8 * t + many;
        }
        step
    }

    fn word(&self, name: &str, at: i64) -> i64 {
        let live = |r: i64| (r as usize) < self.texts.len();
        match name {
            "starts" => self.starts(at),
            "lens" => self.texts.get(at as usize).map_or(0, |t| t.0),
            "first" => {
                if live(at) {
                    self.first(at)
                } else {
                    0
                }
            }
            "low" => self.low(at),
            "closed" => {
                if at < self.rows() {
                    self.closed(at)
                } else {
                    0
                }
            }
            "table" | "table_2" => {
                let (r, p) = (at / TABLE_ROW, at % TABLE_ROW);
                page(i64::from(name == "table_2"), r, p)
            }
            "from" => self.from.get(at as usize).copied().unwrap_or(0),
            "from_2" => self.from_2.get(at as usize).copied().unwrap_or(0),
            "taken" => self.taken[at as usize],
            "taken_2" => self.taken_2.get(at as usize).copied().unwrap_or(0),
            "counts" => self.counts[at as usize],
            "list" => self.list[at as usize],
            _ => panic!("a word of {name}"),
        }
    }

    fn holds(&self, of: &Given, fact: &AssertWire) -> bool {
        let word = |name: &str, at: i64| self.word(name, at);
        Words {
            of,
            rows: self.rows(),
            requests: self.texts.len() as i64,
            word: &word,
        }
        .holds(fact)
    }
}

/// One long text and one of a few positions, a request without a row; a text whose window begins
/// inside a page; runs of one to nine rows; every row of one text.
fn steps() -> Vec<Vec<Text>> {
    vec![
        vec![(1_000, 9), (6, 5), (300, 0), (333, 3)],
        vec![(129, 4), (128, 1), (4_100, 7), (127, 6)],
        vec![(700, 24)],
        vec![(5, 5)],
    ]
}

/// The facts that the launch of the lists leaves, and how many of them `step` breaks.
fn broken(of: &Given, step: &Step) -> usize {
    of.contract.events[3]
        .int_post
        .iter()
        .filter(|f| !step.holds(of, f))
        .count()
}

#[test]
fn a_right_list_keeps_every_fact() {
    let of = of();
    assert!(
        of.contract.events[3].int_post.len() > 30,
        "{} facts",
        of.contract.events[3].int_post.len()
    );
    for texts in steps() {
        let step = Step::made(&texts, None);
        for (n, f) in of.contract.events[3].int_post.iter().enumerate() {
            assert!(step.holds(&of, f), "{texts:?}: fact {n}: {f:?}");
        }
    }
}

/// **A list of another table is found**, and one that was made before the table changed: the two
/// that a plan's other facts let through.
#[test]
fn a_list_of_another_table_is_found() {
    let of = of();
    let texts = [(1_000, 9), (1_000, 5), (333, 3)];
    let right = Step::made(&texts, None);
    assert_eq!(broken(&of, &right), 0);
    // The first two requests' pages are exchanged: they are as long as each other, so every number
    // stays in its range.
    let (mut window, mut entries) = (right.clone(), right.clone());
    window.taken.swap(0, 3);
    entries.taken_2.swap(0, 7);
    assert_ne!(
        (&window.taken, &entries.taken_2),
        (&right.taken, &right.taken_2)
    );
    // One page that the table had before.
    let (mut old, mut old_2) = (right.clone(), right.clone());
    old.taken[1] += 1;
    old_2.taken_2[2] += 1;
    for (what, step) in [
        ("the window's", window),
        ("the entries'", entries),
        ("one old page", old),
        ("one old page of entries", old_2),
    ] {
        assert!(broken(&of, &step) > 0, "{what}");
    }
}

/// The lists of the layers with chosen entries are made anew in each layer, by `from`: the step's
/// page list has to be this table's **by it**.
#[test]
fn a_page_list_of_another_table_is_found_by_from() {
    let (of, facts) = by_from();
    // `<=` and `>=` of the page.
    assert_eq!(facts.len(), 2);
    let broken = |step: &Step| facts.iter().filter(|f| !step.holds(&of, f)).count();
    for texts in steps() {
        assert_eq!(broken(&Step::made(&texts, None)), 0, "{texts:?}");
    }
    let right = Step::made(&[(1_000, 9), (1_000, 5), (333, 3)], None);
    let (mut other, mut old, mut place) = (right.clone(), right.clone(), right.clone());
    other.taken.swap(0, 3);
    old.taken[1] += 1;
    place.from[1] += 1;
    for (what, step) in [
        ("two requests' pages exchanged", other),
        ("one old page", old),
        ("a request's pages one further", place),
    ] {
        assert!(broken(&step) > 0, "{what}");
    }
}

/// **The lists' launch asks whose pages it counts** where every entry is read: it is given `from`
/// and `from_2` and none of the tables, and each of the two has a fact that ties it to its own. The
/// launch before leaves the very fact.
#[test]
fn the_lists_launch_asks_whose_pages_it_counts() {
    let of = of();
    let events = &of.contract.events;
    let all: Vec<_> = [
        (0, ["from", "taken", "table"]),
        (1, ["from_2", "taken_2", "table_2"]),
    ]
    .into_iter()
    .map(|(n, buffers)| {
        let asked = naming(&of, &events[3].int_pre, buffers);
        assert_eq!(asked.len(), 2, "{buffers:?}");
        assert!(
            asked.iter().all(|f| events[n].int_post.contains(f)),
            "{buffers:?}"
        );
        asked
    })
    .collect();
    let broken = |n: usize, step: &Step| all[n].iter().filter(|f| !step.holds(&of, f)).count();
    for texts in steps() {
        let step = Step::made(&texts, None);
        assert_eq!([broken(0, &step), broken(1, &step)], [0, 0], "{texts:?}");
    }
    let right = Step::made(&[(1_000, 9), (1_000, 5), (333, 3)], None);
    let (mut window, mut entries, mut old, mut place) =
        (right.clone(), right.clone(), right.clone(), right.clone());
    window.from[1] += 1;
    entries.taken_2.swap(0, 7);
    old.taken_2[2] += 1;
    place.from_2[1] += 1;
    for (what, n, step) in [
        ("the window's pages one further", 0, window),
        ("two requests' entries exchanged", 1, entries),
        ("one old page of entries", 1, old),
        ("a request's entries one further", 1, place),
    ] {
        assert!(broken(n, &step) > 0, "{what}");
    }
}

#[test]
fn a_wrong_place_or_reader_is_found() {
    let of = of();
    let texts = [(1_000, 9), (6, 5), (333, 3)];
    let right = Step::made(&texts, None);
    let near = |g: usize| {
        (0..WORDS as usize)
            .find(|j| right.list[g * WORDS as usize + j] & (PLACES - 1) >= TAKEN * PAGE)
            .unwrap_or(0)
    };
    let mut all: Vec<(String, Step)> = vec![];
    let mut with = |what: &str, change: &dyn Fn(&mut Step)| {
        let mut step = right.clone();
        change(&mut step);
        assert!(
            step.list != right.list || step.counts != right.counts,
            "{what}: nothing changed"
        );
        all.push((what.to_string(), step));
    };
    let bit = |i: i64| if i < 3 { PLACES << i } else { -(PLACES << i) };
    for i in 0..4 {
        // Place 1 of block 0 is read by rows 0 and 1 alone, the first entry by all four.
        let sign = if i < 2 { -1 } else { 1 };
        with(&format!("row {i} at the window's second place"), &|s| {
            s.list[1] += sign * bit(i)
        });
        with(&format!("row {i} does not read an entry"), &|s| {
            s.list[near(0)] -= bit(i)
        });
    }
    with("a row that the block has not", &|s| {
        s.list[2 * WORDS as usize] += bit(1)
    });
    with("a row of the page too far", &|s| s.list[5] += 1);
    with("the entry behind", &|s| s.list[near(0)] += 1);
    with("an entry in the window's place", &|s| {
        s.list[5] = s.list[near(0)]
    });
    with("two places exchanged", &|s| s.list.swap(4, 5));
    with("the oldest place left out", &|s| {
        let n = s.counts[0] as usize;
        s.list.copy_within(1..n, 0);
        s.list[n - 1] = 0;
        s.counts[0] -= 1;
    });
    with("a place behind the count", &|s| {
        s.list[s.counts[0] as usize] = PLACES
    });
    with("a count without its last place", &|s| s.counts[0] -= 1);
    for (what, step) in all {
        assert!(broken(&of, &step) > 0, "{what}");
    }
}

#[test]
fn blocks_that_do_not_hold_the_rows_are_found() {
    let of = of();
    let texts = [(1_000, 9), (1_000, 5), (333, 3)];
    let right = vec![(0, 4), (4, 4), (8, 1), (9, 4), (13, 1), (14, 3)];
    assert_eq!(broken(&of, &Step::made(&texts, Some(right.clone()))), 0);
    let without = |n: usize| {
        right
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != n)
            .map(|(_, b)| *b)
            .collect::<Vec<_>>()
    };
    let wrong = [
        ("no first block", without(0)),
        ("a block left out", without(2)),
        ("no last block", without(5)),
        (
            "a block twice",
            vec![(0, 4), (4, 4), (4, 4), (8, 1), (9, 4), (13, 1), (14, 3)],
        ),
        (
            "rows of two requests",
            vec![(0, 4), (4, 4), (8, 4), (12, 2), (14, 3)],
        ),
        (
            "a block that ends early",
            vec![(0, 4), (4, 3), (7, 2), (9, 4), (13, 1), (14, 3)],
        ),
        (
            "another order",
            vec![(4, 4), (0, 4), (8, 1), (9, 4), (13, 1), (14, 3)],
        ),
    ];
    for (what, blocks) in wrong {
        assert!(broken(&of, &Step::made(&texts, Some(blocks))) > 0, "{what}");
    }
}

/// **Every word that a fact reads lies in its table by the bounds alone**, as a plan asks when it
/// is opened. Planted: a fact on the row behind that goes over every live row.
#[test]
fn every_word_of_a_fact_lies_in_its_table() {
    let of = of();
    let (rows, requests) = (PLAN_ROWS as i64, REQUESTS as i64);
    let blocks = PLAN_ROWS.div_ceil(4) as i64 + requests;
    let size = |name: &str| match name {
        "starts" => requests + 1,
        "lens" | "first" | "listed" | "from" | "from_2" => requests,
        "low" | "closed" => rows,
        // A row for each of the slots, which the solver takes for 512.
        "table" | "table_2" => 512 * TABLE_ROW,
        "taken" => TAKEN,
        // The pages of 32 requests of the longest text.
        "taken_2" => 32 * TABLE_ROW,
        "many" | "many_2" => 1,
        "counts" => blocks,
        "list" => blocks * WORDS,
        other => panic!("a word of {other}"),
    };
    let facts = all_facts(&of);
    assert!(facts.len() > 60, "{}", facts.len());
    assert_eq!(
        outside(&of, &facts, rows, requests, &size),
        Vec::<String>::new()
    );
    assert!(!outside(&of, &without_room(&facts), rows, requests, &size).is_empty());
}

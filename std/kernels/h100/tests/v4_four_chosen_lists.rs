//! **What the lists of four rows a block say of the entries that an index chose**
//! (`entries_by_from`, `chosen_readers` of `contract-parts/src/kept.rs`), asked of steps made here:
//! right lists keep every fact, and each wrong one breaks some. A request has its entries unpacked
//! in one of two ways, and a step may go in pieces.
//!
//! Not held: that a row chose an entry which it reads (no fact says it, and the last test shows
//! such a list), and that the kernels write these lists: a program on an H100 held their code
//! objects to lists made by the host.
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

use coral_kernel_h100::contracts::paged::prompt_attention::{prompt_chosen, prompt_chosen_at_once};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, Given};
use hand::ROWS;
use solved::{all_facts, outside, without_room, Words};

/// The step's rows and requests as the plan has them.
const PLAN_ROWS: i64 = 32;
const REQUESTS: i64 = 4;
/// Of a block's list.
const WORDS: i64 = 2_305;
const SPAN: i64 = 1 << 28;
/// The window's unpacked rows, in front of the entries'.
const BEHIND: i64 = 128 * 128;
/// The places of a row that has its own.
const CHOSEN: i64 = 512;

/// A request: its length, its rows in the step, and whether each row has places of its own.
type Text = (i64, i64, bool);

#[derive(Clone)]
struct Step {
    pieces: i64,
    texts: Vec<Text>,
    from_2: Vec<i64>,
    /// Row by row, `NUMBERS` of them.
    choice: Vec<Vec<i64>>,
    counts: Vec<i64>,
    list: Vec<i64>,
}

/// How many numbers a row has at the most. The contract lets 512; the facts go by what the row's
/// count says.
const NUMBERS: i64 = 6;

fn of(pieces: i64) -> Given {
    let p = ParamIxWire;
    let [rows, requests] = [PLAN_ROWS as usize, REQUESTS as usize];
    if pieces == 1 {
        given!(
            prompt_chosen_at_once,
            0,
            rows,
            p(1),
            requests,
            p(2),
            512,
            p(3),
            512,
            p(4)
        )
        .expect("a contract")
    } else {
        given!(
            prompt_chosen,
            0,
            rows,
            p(1),
            requests,
            p(2),
            512,
            p(3),
            512,
            p(4)
        )
        .expect("a contract")
    }
}

impl Step {
    fn starts(&self, r: i64) -> i64 {
        self.texts.iter().take(r as usize).map(|t| t.1).sum()
    }

    fn rows(&self) -> i64 {
        self.starts(REQUESTS)
    }

    fn owner(&self, t: i64) -> (i64, i64) {
        let r = (0..self.texts.len() as i64)
            .find(|r| t < self.starts(r + 1))
            .expect("a live row");
        (r, self.texts[r as usize].0 - self.starts(r + 1) + t)
    }

    fn low(&self, t: i64) -> i64 {
        (self.owner(t).1 + 1 - 128).max(0)
    }

    /// Entries stand for four positions.
    fn closed(&self, t: i64) -> i64 {
        (self.owner(t).1 + 1) / 4
    }

    fn many(&self, t: i64) -> i64 {
        self.closed(t).min(NUMBERS)
    }

    fn each(&self) -> i64 {
        PLAN_ROWS / self.pieces
    }

    fn per(&self) -> i64 {
        self.each() / 4 + REQUESTS
    }

    /// The first place of row `t` in the piece `h` that it is in, by `from_2`.
    fn place(&self, h: i64, t: i64, k: i64) -> i64 {
        let (r, _) = self.owner(t);
        let from = self.from_2[((REQUESTS + 1) * h + r) as usize];
        if from >= 0 {
            from + self.choice[t as usize][k as usize]
        } else {
            -1 - from + (t - self.starts(r).max(h * self.each())) * CHOSEN + k
        }
    }

    /// `at_once`: the first piece unpacks the entries of the whole step.
    fn made(pieces: i64, texts: &[Text], at_once: bool) -> Self {
        let mut step = Self {
            pieces,
            texts: texts.to_vec(),
            from_2: vec![],
            choice: vec![],
            counts: vec![],
            list: vec![],
        };
        // Neighbours choose some entries alike, in no order.
        step.choice = (0..step.rows())
            .map(|t| {
                let n = step.closed(t);
                let mut all: Vec<i64> = (0..step.many(t))
                    .map(|k| (k * 7 + t / 2 * 3 + k * (t % 3)) % n)
                    .collect();
                let mut seen = std::collections::BTreeSet::new();
                all.iter_mut().for_each(|c| {
                    while !seen.insert(*c) {
                        *c = (*c + 1) % n;
                    }
                });
                all
            })
            .collect();
        for h in 0..pieces {
            let (lo, hi) = (h * step.each(), (h + 1) * step.each());
            let mut taken = 0;
            for r in 0..REQUESTS {
                let (begin, end) = (step.starts(r), step.starts(r + 1));
                let (first, last) = (begin.max(lo), end.min(hi));
                let rows = if at_once {
                    end - begin
                } else {
                    (last - first).max(0)
                };
                let its_own = rows > 0 && step.texts[r as usize].2;
                let before = if at_once && last > first {
                    first - begin
                } else {
                    0
                };
                step.from_2.push(if its_own {
                    -1 - taken - before * CHOSEN
                } else {
                    taken
                });
                let closed = if rows > 0 {
                    step.closed(if at_once { end } else { last } - 1)
                } else {
                    0
                };
                taken += if its_own { rows * CHOSEN } else { closed };
            }
            step.from_2.push(if at_once && h > 0 { 0 } else { taken });
        }
        let blocks = pieces * step.per();
        step.counts = vec![0; blocks as usize];
        step.list = vec![0; (blocks * WORDS) as usize];
        for h in 0..pieces {
            let mut g = h * step.per();
            for r in 0..REQUESTS {
                let (first, last) = (
                    step.starts(r).max(h * step.each()),
                    step.starts(r + 1).min((h + 1) * step.each()),
                );
                for t in (first..last.max(first)).step_by(4) {
                    let many = (last - t).min(4);
                    let mut places: Vec<i64> = vec![];
                    let end = step.owner(t + many - 1).1;
                    for m in step.low(t)..=end {
                        let who = (0..many)
                            .filter(|i| step.low(t + i) <= m && m <= step.owner(t + i).1)
                            .map(|i| 1 << i)
                            .sum();
                        places.push(word(who, m % BEHIND));
                    }
                    let mut entries = std::collections::BTreeMap::<i64, i64>::new();
                    for i in 0..many {
                        for k in 0..step.many(t + i) {
                            *entries.entry(step.place(h, t + i, k)).or_default() |= 1 << i;
                        }
                    }
                    places.extend(
                        entries
                            .into_iter()
                            .map(|(place, who)| word(who, BEHIND + place)),
                    );
                    step.counts[g as usize] = places.len() as i64;
                    let at = (g * WORDS) as usize;
                    step.list[at..at + places.len()].copy_from_slice(&places);
                    step.list[at + WORDS as usize - 1] = 8 * t + many;
                    g += 1;
                }
            }
        }
        step
    }

    fn word(&self, name: &str, at: i64) -> i64 {
        let live = at < self.rows();
        match name {
            "starts" => self.starts(at),
            "lens" => self.texts.get(at as usize).map_or(0, |t| t.0),
            "low" => self.low(at),
            "closed" => {
                if live {
                    self.closed(at)
                } else {
                    0
                }
            }
            "counts_2" => {
                if live {
                    self.many(at)
                } else {
                    0
                }
            }
            "choice" => self
                .choice
                .get((at / CHOSEN) as usize)
                .and_then(|c| c.get((at % CHOSEN) as usize))
                .copied()
                .unwrap_or(-1),
            "from_2" => self.from_2[at as usize],
            "counts" => self.counts[at as usize],
            "list" => self.list[at as usize],
            _ => panic!("a word of {name}"),
        }
    }

    fn broken(&self, of: &Given, facts: &[AssertWire]) -> Vec<usize> {
        let word = |name: &str, at: i64| self.word(name, at);
        let words = Words {
            of,
            rows: self.rows(),
            requests: REQUESTS,
            word: &word,
        };
        (0..facts.len())
            .filter(|n| !words.holds(&facts[*n]))
            .collect()
    }

    /// The first entry's place in block `g`.
    fn first_entry(&self, g: i64) -> usize {
        (0..WORDS - 1)
            .map(|j| (g * WORDS + j) as usize)
            .find(|x| self.list[*x] & (SPAN - 1) >= BEHIND)
            .expect("an entry")
    }
}

/// The four bits of who reads it, and a place, as a word of 32 bits with a sign.
fn word(who: i64, place: i64) -> i64 {
    who * SPAN + place - if who >= 8 { 1 << 32 } else { 0 }
}

/// The facts of a launch that speak of the buffers `names`, and of none of `not`: the window's own
/// are held by `v4_four_lists.rs`.
fn facts(of: &Given, event: usize, names: &[&str], not: &[&str]) -> Vec<AssertWire> {
    let speaks = |f: &AssertWire, n: &&str| {
        format!("{f:?}").contains(&format!("buffer: BufferIxWire({}),", of.buffer(n)))
    };
    of.contract.events[event]
        .int_post
        .iter()
        .filter(|f| names.iter().all(|n| speaks(f, n)) && !not.iter().any(|n| speaks(f, n)))
        .cloned()
        .collect()
}

/// The facts of `from_2`, and those of the list that go by the entries.
fn both(of: &Given) -> (Vec<AssertWire>, Vec<AssertWire>) {
    let (by_from, all) = (
        facts(of, 2, &["from_2"], &[]),
        facts(of, 5, &["list", "counts"], &["taken"]),
    );
    assert!(
        by_from.len() > 15 && all.len() > 60,
        "{} and {} facts",
        by_from.len(),
        all.len()
    );
    (by_from, all)
}

/// Long and short texts, with all entries unpacked and with places of a row's own; a request
/// without a row; runs that a piece's edge cuts.
fn steps() -> Vec<Vec<Text>> {
    vec![
        vec![
            (40, 9, false),
            (300, 6, true),
            (50, 0, false),
            (90, 7, false),
        ],
        vec![
            (200, 13, true),
            (24, 3, false),
            (240, 11, true),
            (31, 2, false),
        ],
        vec![
            (120, 32, false),
            (0, 0, false),
            (0, 0, false),
            (0, 0, false),
        ],
    ]
}

#[test]
fn right_lists_keep_every_fact() {
    for pieces in [1, 4] {
        let of = of(pieces);
        let (by_from, lists) = both(&of);
        for (texts, at_once) in steps()
            .into_iter()
            .flat_map(|t| [(t.clone(), true), (t, false)])
        {
            let step = Step::made(pieces, &texts, at_once);
            assert_eq!(
                step.broken(&of, &by_from),
                [0; 0],
                "from_2, {pieces} pieces, at once {at_once}: {texts:?}"
            );
            let wrong = step.broken(&of, &lists);
            assert!(
                wrong.is_empty(),
                "{pieces} pieces, at once {at_once}: {texts:?}: fact {:?}",
                lists[wrong[0]]
            );
        }
    }
}

/// The places of a step that was made from other lengths, or by another way than its requests need.
#[test]
fn places_of_another_step_are_found() {
    for (pieces, at_once) in [(1, true), (4, true), (4, false)] {
        let of = of(pieces);
        let (by_from, _) = both(&of);
        let texts = &steps()[0];
        let right = Step::made(pieces, texts, at_once);
        // The second request, in the first piece that has rows of it.
        let at = if pieces > 1 && !at_once {
            REQUESTS as usize + 2
        } else {
            1
        };
        let with = |change: &dyn Fn(&mut Step)| {
            let mut step = right.clone();
            change(&mut step);
            assert_ne!(step.from_2, right.from_2, "nothing changed");
            step.broken(&of, &by_from).len()
        };
        let mut shorter = texts.clone();
        shorter[0].0 = 20;
        let old = Step::made(pieces, &shorter, at_once);
        assert!(
            with(&|s| s.from_2.clone_from(&old.from_2)) > 0,
            "{pieces}, {at_once}: made for a shorter text"
        );
        assert!(
            with(&|s| s.from_2[at] += 1) > 0,
            "{pieces}, {at_once}: a request over the one before it"
        );
        assert!(
            with(&|s| s.from_2[REQUESTS as usize] -= 1) > 0,
            "{pieces}, {at_once}: room for one place less"
        );
        if pieces > 1 && at_once {
            assert!(
                with(&|s| s.from_2[(REQUESTS + 1) as usize] += 1) > 0,
                "a later piece that names another place than the first unpacked"
            );
        }
    }
}

#[test]
fn a_wrong_entry_or_reader_is_found() {
    for (pieces, at_once) in [(1, true), (4, false)] {
        let of = of(pieces);
        let (_, facts) = both(&of);
        // Block 0 is of a request with all its entries, block 3 of the first piece alone of one
        // whose rows have their own.
        let texts = [
            (40, 4, false),
            (300, 4, true),
            (90, 7, false),
            (60, 5, false),
        ];
        let right = Step::made(pieces, &texts, at_once);
        assert_eq!(right.broken(&of, &facts), [0; 0]);
        for g in [0, 1] {
            let at = right.first_entry(g);
            let last = (g * WORDS + right.counts[g as usize]) as usize - 1;
            let try_it = |what: &str, change: &dyn Fn(&mut Step)| {
                let mut step = right.clone();
                change(&mut step);
                assert!(
                    step.list != right.list || step.counts != right.counts,
                    "{what}: nothing changed"
                );
                assert!(
                    !step.broken(&of, &facts).is_empty(),
                    "{pieces} pieces, block {g}: {what}"
                );
            };
            let who = right.list[at].rem_euclid(1 << 32) >> 28;
            let place = right.list[at] & (SPAN - 1);
            try_it("one of its readers does not", &|s| {
                s.list[at] = word(who & (who - 1), place)
            });
            try_it("the first entry one further", &|s| s.list[at] += 1);
            try_it("a place of the request before or behind", &|s| {
                s.list[at] = word(who, if g == 0 { BEHIND + 2_000 } else { BEHIND })
            });
            try_it("the last entry left out", &|s| {
                s.list[last] = 0;
                s.counts[g as usize] -= 1;
            });
            try_it("two entries exchanged", &|s| s.list.swap(at, at + 1));
            try_it("an entry twice", &|s| s.list[at + 1] = s.list[at]);
            try_it("an entry in between left out", &|s| {
                s.list.copy_within(at + 2..=last, at + 1);
                s.list[last] = 0;
                s.counts[g as usize] -= 1;
            });
            if g == 1 {
                try_it("a row reads another's own place", &|s| {
                    s.list[at] = word(who | (who << 1) & 15, place)
                });
            }
        }
    }
}

/// **The range that each piece of the attention asks of its lists holds of right ones, and finds a
/// place, a count and a reader outside**, in the last piece's blocks as in the first's. A place in
/// range that names another row is found by the facts above alone.
#[test]
fn a_place_outside_the_unpacked_rows_is_found() {
    let of = of(4);
    let last = (0..of.launches().len())
        .rfind(|n| of.launches()[*n].starts_with("flashmla_v4_prompt_four"))
        .expect("a piece");
    let number = |n: &str| format!("buffer: BufferIxWire({}),", of.buffer(n));
    let of_lists = |f: &&AssertWire| {
        ["list", "counts"]
            .iter()
            .any(|n| format!("{f:?}").contains(&number(n)))
    };
    let facts: Vec<_> = of.contract.events[last]
        .int_pre
        .iter()
        .filter(of_lists)
        .cloned()
        .collect();
    assert_eq!(facts.len(), 5, "{facts:#?}");
    for texts in steps() {
        for at_once in [true, false] {
            let right = Step::made(4, &texts, at_once);
            assert_eq!(
                right.broken(&of, &facts),
                [0; 0],
                "at once {at_once}: {texts:?}"
            );
            // The unpacked rows: the window's, and as many for the entries as one piece has places.
            let room = BEHIND + 524_288;
            for g in [0, right.pieces * right.per() - 1] {
                let at = (g * WORDS) as usize;
                let with = |change: &dyn Fn(&mut Step)| {
                    let mut step = right.clone();
                    change(&mut step);
                    step.broken(&of, &facts).len()
                };
                assert_eq!(
                    with(&|s| s.list[at] = word(15, room - 1)),
                    0,
                    "the last row there is"
                );
                assert!(
                    with(&|s| s.list[at] = word(15, room)) > 0,
                    "block {g}: the row behind the last"
                );
                assert!(
                    with(&|s| s.counts[g as usize] = WORDS) > 0,
                    "block {g}: more places than a list has"
                );
                assert!(
                    with(&|s| s.counts[g as usize] = -1) > 0,
                    "block {g}: a count below 0"
                );
                assert!(
                    with(&|s| s.list[at + WORDS as usize - 1] = 8 * PLAN_ROWS) > 0,
                    "block {g}: a row behind the step's"
                );
            }
        }
    }
}

/// **What no fact says**: row 0 of a block reads an entry that its neighbour chose and it did not.
/// It has closed the entry, so it is one of its own text's.
#[test]
fn an_entry_that_a_row_did_not_choose_is_not_found() {
    let of = of(1);
    let (_, facts) = both(&of);
    let right = Step::made(1, &steps()[0], true);
    let at = right.first_entry(0);
    let last = right.counts[0] as usize;
    let alone = (at..last)
        .find(|x| {
            right.list[*x].rem_euclid(1 << 32) >> 28 & 1 == 0
                && (right.list[*x] & (SPAN - 1)) - BEHIND < right.closed(0)
        })
        .expect("an entry that row 0 did not choose");
    let mut step = right.clone();
    step.list[alone] = word(
        step.list[alone].rem_euclid(1 << 32) >> 28 | 1,
        step.list[alone] & (SPAN - 1),
    );
    assert_ne!(step.list, right.list);
    assert_eq!(step.broken(&of, &facts), [0; 0]);
}

/// The same as for the lists of every entry: each word that a fact reads lies in its table by the
/// bounds alone.
#[test]
fn every_word_of_a_fact_lies_in_its_table() {
    for pieces in [1, 4] {
        let of = of(pieces);
        let blocks = pieces * (PLAN_ROWS / pieces / 4 + REQUESTS);
        let size = |name: &str| match name {
            "starts" => REQUESTS + 1,
            "lens" | "first" | "listed" | "from" => REQUESTS,
            "low" | "closed" | "counts_2" => PLAN_ROWS,
            // A row for each of the slots, which the solver takes for 512.
            "table" | "table_2" => 512 * 4_096,
            "taken" => 128,
            "many" => 1,
            "from_2" => pieces * (REQUESTS + 1),
            "choice" => PLAN_ROWS * CHOSEN,
            "counts" => blocks,
            "list" => blocks * WORDS,
            other => panic!("a word of {other}"),
        };
        let facts = all_facts(&of);
        assert!(facts.len() > 100, "{}", facts.len());
        assert_eq!(
            outside(&of, &facts, PLAN_ROWS, REQUESTS, &size),
            Vec::<String>::new(),
            "{pieces} pieces"
        );
        assert!(
            !outside(&of, &without_room(&facts), PLAN_ROWS, REQUESTS, &size).is_empty(),
            "{pieces} pieces"
        );
    }
}

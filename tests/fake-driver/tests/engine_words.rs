//! **The check of index words, on host memory** (tests/graph_order/engine/words.rs): a gather of
//! three rows by a table, whose inputs show another row's word or do not.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/memory.rs"]
#[allow(
    dead_code,
    reason = "the memory check itself is tested in engine_memory.rs"
)]
mod memory;
#[path = "graph_order/engine/own.rs"]
#[allow(
    dead_code,
    reason = "how a graph is sent is tested in qualify_graph.rs"
)]
mod own;
#[path = "graph_order/engine/ranges.rs"]
#[allow(dead_code, reason = "tested in engine_ranges.rs")]
mod ranges;
#[path = "graph_order/engine/reading.rs"]
#[allow(
    dead_code,
    reason = "where a table's word is read is tested in engine_items.rs"
)]
mod reading;
#[path = "graph_order/qualify/steps.rs"]
#[allow(dead_code, reason = "tested in qualify_covers.rs and qualify_decide")]
mod steps;
#[path = "graph_order/qualify/windows.rs"]
#[allow(dead_code, reason = "tested in qualify_covers.rs and qualify_decide")]
mod windows;
#[path = "graph_order/engine/words.rs"]
mod words;

use memory::{Edit, Held, Unit, R};
use coral_oracle::longest::{most_rows, PageStore};
use own::Ran;
use ranges::Span;
use reading::{part_with, points_of};
use words::Value::{Beside, Word};
use words::{
    another, another_each, cuts, equal, left, none_below_0, number, others, weighing, weighty,
    Laid, Line, OnPoint, Range, Said, Table, Tables, BORDERS, LAID,
};

/// `out[t] = pool[slot[t]]`, one byte a slot, and `pool[8 + slot[t]] = 1` where the unit writes
/// too.
struct Gather {
    /// The table at 0, the outputs at 8, a pool of 48 bytes at 16.
    bytes: Vec<u8>,
    writes: bool,
    /// The most that a fact lets a word be.
    most: u8,
    /// A fact says that no two words are one.
    distinct: bool,
    /// The words are its live items' own.
    live: bool,
    /// Values that a fact forbids, each from the first to the second.
    bars: Vec<(u8, u8)>,
    /// A view leaves the pool from this value on, which no fact says.
    ends: u8,
    /// The most that the last slot may be by a fact that is asked between two launches: beyond it
    /// nothing is gathered.
    asked: u8,
}

fn span(at: u64, bytes: u64) -> Span {
    Span { gpu: 0, at, bytes }
}

fn gather(slots: [u8; 3], pool: [u8; 8]) -> Gather {
    let mut bytes = vec![0; 64];
    bytes[..3].copy_from_slice(&slots);
    bytes[16..24].copy_from_slice(&pool);
    Gather {
        bytes,
        writes: false,
        most: 7,
        distinct: false,
        live: true,
        bars: vec![],
        ends: 48,
        asked: 48,
    }
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

impl Gather {
    fn lands(&self, slots: &[u8]) -> Vec<Span> {
        let kept = slots
            .iter()
            .filter(|_| self.writes)
            .map(|s| span(24 + u64::from(*s), 1));
        [span(8, 3)].into_iter().chain(kept).collect()
    }
}

impl Unit for Gather {
    fn name(&self) -> String {
        "gather".into()
    }
    fn claims_each_byte(&self) -> bool {
        true
    }
    fn launches(&self) -> usize {
        1
    }
    fn held(&self) -> Vec<(Held, String, Span)> {
        vec![
            (Held::Storage, "step".into(), span(0, 16)),
            (Held::Pool, "pool".into(), span(16, 48)),
        ]
    }
    fn inputs(&self) -> Vec<Span> {
        let own = self.bytes[..3].iter().map(|s| span(16 + u64::from(*s), 1));
        [span(0, 3)].into_iter().chain(own).collect()
    }
    fn outputs(&self) -> Vec<Span> {
        self.lands(&self.bytes[..3])
    }
    fn may_write(&self) -> Vec<Span> {
        self.lands(&self.bytes[..3])
    }
    fn unnamed(&self) -> Vec<Span> {
        vec![]
    }
    fn own_pages(&self) -> R<Vec<Span>> {
        Ok(vec![])
    }
    fn uploaded(&self) -> Vec<Span> {
        vec![]
    }
    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        x.iter()
            .try_for_each(|s| f(*s, &self.bytes[to_usize(s.at)..to_usize(s.end())]))
    }
    fn put(&mut self, _: usize, at: u64, bytes: &[u8]) -> R<()> {
        self.bytes[to_usize(at)..][..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        x.iter()
            .for_each(|s| self.bytes[to_usize(s.at)..to_usize(s.end())].fill(byte));
        Ok(())
    }
    fn fill_local(&mut self, _: u8) -> R<bool> {
        Ok(false)
    }
    fn run(&mut self, _: Option<Edit>) -> R<Ran> {
        if self.bytes[2] > self.asked {
            return Ok(Ran::Stopped("the last slot is too large".into()));
        }
        for t in 0..3 {
            let slot = usize::from(self.bytes[t]);
            assert!(
                slot <= usize::from(self.most),
                "a word that breaks a fact was launched"
            );
            self.bytes[8 + t] = self.bytes[16 + slot];
            if self.writes {
                self.bytes[24 + slot] = 1;
            }
        }
        Ok(Ran::Whole)
    }
}

impl Tables for Gather {
    fn tables(&self) -> Vec<Table> {
        vec![Table {
            name: "slot".into(),
            words: (0..3).map(|t| span(t, 1)).collect(),
            live: self.live,
            longest: vec![],
        }]
    }
    fn with_word(&mut self, word: Span, bytes: &[u8]) -> R<Option<Vec<Span>>> {
        let mut slots = self.bytes[..3].to_vec();
        slots[to_usize(word.at)] = bytes[0];
        let twice = self.distinct && (0..3).any(|t| (0..t).any(|r| slots[r] == slots[t]));
        let barred = self.bars.iter().any(|b| b.0 <= bytes[0] && bytes[0] <= b.1);
        let legal = bytes[0] <= self.most && !twice && !barred && bytes[0] < self.ends;
        Ok(legal.then(|| self.lands(&slots)))
    }
    fn count_as(&mut self, word: Span, bytes: &[u8]) {
        self.bytes[to_usize(word.at)] = bytes[0];
    }
    /// By its two facts: at most `most`, and where they say so no other word's value.
    fn admits(&mut self, word: Span) -> R<Vec<Range>> {
        let own = i128::from(self.bytes[to_usize(word.at)]);
        let others = (0..3).filter(|t| self.distinct && *t != to_usize(word.at));
        let taken = others
            .map(|t| i128::from(self.bytes[t]) - own)
            .map(|x| (x, x));
        let mut out: Vec<Range> = taken.collect();
        out.push((i128::from(self.most) - own + 1, 255));
        out.extend(
            self.bars
                .iter()
                .map(|b| (i128::from(b.0) - own, i128::from(b.1) - own)),
        );
        Ok(left((-own, 255 - own), out))
    }
    fn laid(&mut self, _: Span, _: &[u8]) -> R<Vec<Laid>> {
        Ok(vec![])
    }
    fn kept_by(&self, _: Span, _: &[u8]) -> R<Vec<Span>> {
        Ok(vec![])
    }
    fn cut(&self, _: Span) -> R<Vec<(u64, i64)>> {
        Ok(vec![])
    }
}

fn told(u: &mut Gather) -> Vec<Said> {
    let before = u.bytes.clone();
    let said = others(u).unwrap().into_iter().map(|x| x.said).collect();
    assert_eq!(u.bytes, before, "its memory is put back");
    said
}

/// Rows that hold other numbers show another row's word, with the nearest word's value first.
#[test]
fn another_rows_word_is_seen() {
    let mut u = gather([5, 2, 7], [10, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(
        told(&mut u),
        [
            Said::Seen(Word(1)),
            Said::Seen(Word(0)),
            Said::Seen(Word(1))
        ]
    );
}

/// A word with which a launch was not made is not asked, though the outputs hold the fill then and
/// not the right run's bytes. The others are seen.
#[test]
fn a_word_that_stops_the_unit_is_not_asked() {
    let mut u = Gather {
        asked: 4,
        ..gather([5, 2, 3], [10, 11, 12, 13, 14, 15, 16, 17])
    };
    // The last word takes the middle one's value, which the fact admits, and then the first one's
    // alone, which it does not.
    assert_eq!(
        told(&mut u),
        [
            Said::Seen(Word(1)),
            Said::Seen(Word(0)),
            Said::Seen(Word(1))
        ]
    );
    u.bytes[1] = 5;
    assert_eq!(told(&mut u)[2], Said::Stopped(Word(1)));
}

/// Two rows with the same number do not: the check says that it is blind there.
#[test]
fn rows_with_the_same_number_are_told_as_blind() {
    let mut u = gather([5, 2, 7], [10, 11, 15, 13, 14, 15, 16, 17]);
    assert_eq!(
        told(&mut u),
        [
            Said::Blind(Word(1)),
            Said::Blind(Word(0)),
            Said::Seen(Word(1))
        ]
    );
}

/// Of a table that no port goes by, a word that shows nothing is no blind check: the step may have
/// no row that reads it. One that shows itself counts all the same.
#[test]
fn a_word_of_no_live_row_is_not_told_as_blind() {
    let mut u = Gather {
        live: false,
        ..gather([5, 2, 7], [10, 11, 15, 13, 14, 15, 16, 17])
    };
    assert_eq!(
        told(&mut u),
        [
            Said::Unread(Word(1)),
            Said::Unread(Word(0)),
            Said::Seen(Word(1))
        ]
    );
}

/// A unit that claims what it writes where a word says shows it by the place that nobody wrote
/// then, though the numbers are the same: so does the write of K and V.
#[test]
fn a_write_at_another_place_is_seen() {
    let mut u = Gather {
        writes: true,
        ..gather([5, 2, 7], [9; 8])
    };
    assert_eq!(
        told(&mut u),
        [
            Said::Seen(Word(1)),
            Said::Seen(Word(0)),
            Said::Seen(Word(1))
        ]
    );
}

/// The rows of a request lie one after the other and no two may be one: the last goes to the next
/// place, and the middle one, whose neighbours are taken, to its own place a page on.
#[test]
fn a_word_between_its_neighbours_goes_a_page_on() {
    let mut u = gather([1, 2, 3], [10, 11, 12, 13, 14, 15, 16, 17]);
    (u.most, u.distinct) = (40, true);
    u.bytes[16 + 18] = 99;
    assert_eq!(
        told(&mut u),
        [
            Said::Seen(Beside(-1)),
            Said::Seen(Beside(16)),
            Said::Seen(Beside(1))
        ]
    );
}

/// A value that breaks a fact is not launched, and a table with one value has no other.
#[test]
fn only_legal_words_are_launched() {
    let mut u = gather([5, 2, 5], [10, 11, 12, 13, 14, 15, 16, 17]);
    u.most = 5;
    assert_eq!(
        told(&mut u),
        [
            Said::Seen(Word(1)),
            Said::Seen(Word(0)),
            Said::Seen(Word(1))
        ]
    );
    // One value in the whole table: the slot beside it, above first, and below where a fact ends
    // the numbers.
    let mut u = gather([4, 4, 4], [10, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(told(&mut u), [Said::Seen(Beside(1)); 3]);
    u.most = 4;
    assert_eq!(told(&mut u), [Said::Seen(Beside(-1)); 3]);
    let mut u = gather([0, 0, 0], [10, 11, 12, 13, 14, 15, 16, 17]);
    u.most = 0;
    assert_eq!(told(&mut u), [Said::FixedByFacts; 3]);
    let legal = Gather {
        most: 5,
        ..gather([1, 1, 1], [0; 8])
    }
    .with_word(span(0, 1), &[6]);
    assert_eq!(legal, Ok(None));
}

/// **Another number for a word that a row is worked out by**: one that the facts admit, and with
/// which the unit writes where it writes with its own. Nothing is launched.
#[test]
fn another_number_writes_at_the_same_place() {
    let first = |u: Gather| another(&mut { u }, span(0, 1));
    let u = || gather([4, 2, 7], [9; 8]);
    assert_eq!(first(u()), Ok(Some(vec![5])));
    assert_eq!(first(Gather { most: 4, ..u() }), Ok(Some(vec![3])));
    assert_eq!(
        first(Gather {
            most: 40,
            bars: vec![(3, 3), (5, 5)],
            ..u()
        }),
        Ok(Some(vec![20]))
    );
    // With every other one it writes elsewhere, a fact fixes it, or its own is not legal.
    assert_eq!(
        first(Gather {
            writes: true,
            ..u()
        }),
        Ok(None)
    );
    assert_eq!(
        first(Gather {
            most: 4,
            bars: vec![(0, 3)],
            ..u()
        }),
        Ok(None)
    );
    assert_eq!(first(Gather { most: 3, ..u() }), Ok(None));
}

/// **Other numbers for several rows at once are legal together**: the second is chosen with the
/// first one laid. Here a fact says that no two words are one, and by itself each of the first two
/// would take the same number.
#[test]
fn other_numbers_for_several_rows_are_legal_together() {
    let word = |t: u64| span(t, 1);
    let u = || Gather {
        distinct: true,
        most: 40,
        ..gather([4, 6, 7], [9; 8])
    };
    assert_eq!(
        [word(0), word(1)].map(|w| another(&mut u(), w)),
        [Ok(Some(vec![5])), Ok(Some(vec![5]))]
    );
    let both = another_each(&mut u(), &[vec![word(0)], vec![word(1)]])
        .expect("asked")
        .expect("both have one");
    assert_eq!(both, [(word(0), vec![5]), (word(1), vec![22])]);
    // A word of two rows is chosen once, and a row whose words have no other number leaves none.
    let shared = another_each(&mut u(), &[vec![word(0)], vec![word(0)]]);
    assert_eq!(shared, Ok(Some(vec![(word(0), vec![5])])));
    let fixed = || Gather {
        most: 4,
        bars: vec![(0, 3)],
        ..gather([4, 4, 4], [9; 8])
    };
    assert_eq!(another_each(&mut fixed(), &[vec![word(0)]]), Ok(None));
    assert_eq!(another_each(&mut u(), &[vec![word(0)], vec![]]), Ok(None));
}

/// **A legal value far from every one that is tried first is found by the facts, and asked**: here
/// 30 and more, where the words are 4 and all beside them is forbidden. It shows, or it is told as
/// blind.
#[test]
fn a_far_legal_value_is_asked() {
    let far = || Gather {
        most: 40,
        bars: vec![(0, 3), (5, 29)],
        ..gather([4, 4, 4], [10; 8])
    };
    // The nearest above: 26 more.
    let mut u = far();
    u.bytes[16 + 30] = 99;
    assert_eq!(told(&mut u), [Said::Seen(Beside(26)); 3]);
    assert_eq!(
        told(&mut Gather {
            bytes: vec![4; 64],
            ..far()
        }),
        [Said::Blind(Beside(26)); 3]
    );
    // Below as well as above, and with a word that has the only free place between two others.
    let mut u = Gather {
        most: 40,
        bars: vec![(1, 29), (31, 40)],
        ..gather([30, 30, 30], [10; 8])
    };
    assert_eq!(told(&mut u), [Said::Seen(Beside(-30)); 3]);
}

/// **A word that the facts do not fix and that nobody could change is told as that**, and never as
/// fixed: no row lets it stay open.
#[test]
fn a_word_without_a_candidate_is_not_told_as_fixed() {
    // The facts admit 30 to 40 too, and a view leaves its buffer there.
    let mut u = Gather {
        most: 40,
        bars: vec![(0, 3), (5, 29)],
        ends: 20,
        ..gather([4, 4, 4], [10; 8])
    };
    // Four beside it that a byte holds, and three by the facts: 30, 40, and 35 between them.
    assert_eq!(told(&mut u), [Said::NoCandidateFound(4 + 3); 3]);
    // With 30 to 40 forbidden as well the facts fix it.
    u.bars.push((30, 40));
    assert_eq!(told(&mut u), [Said::FixedByFacts; 3]);
}

/// What facts say of one word: each forbids it a range, and what is left is what they admit.
#[test]
fn what_facts_admit_is_worked_out() {
    let line = |own: i128, by: i128| Line { own, by };
    // 7 + 2d, 9 - 3d and a number that does not hang on the word.
    assert_eq!(
        none_below_0(&[line(7, 2), line(9, -3), line(0, 0)]),
        Some((-3, 3))
    );
    assert_eq!(
        none_below_0(&[line(-7, 2), line(9, -3)]),
        None,
        "4 at the least and 3 at the most"
    );
    assert_eq!(none_below_0(&[line(-6, 2), line(9, -3)]), Some((3, 3)));
    assert_eq!(none_below_0(&[line(-1, 0)]), None);
    // Every value beside 0, held against the numbers themselves.
    for (a, b) in [
        (5, 3),
        (-5, 3),
        (5, -3),
        (-5, -3),
        (0, 1),
        (0, -1),
        (12, 4),
        (-12, 4),
    ] {
        let (lo, hi) = none_below_0(&[line(a, b)]).unwrap();
        assert!(
            (-50..50).all(|d| (lo <= d && d <= hi) == (a + b * d >= 0)),
            "{a} + {b}d"
        );
        let same = equal(line(a, b), line(1, 1), (-50, 50));
        let by_hand: Vec<i128> = (-50..=50).filter(|d| a + b * d == 1 + d).collect();
        assert_eq!(
            same.map_or(vec![], |r| (r.0..=r.1).collect()),
            by_hand,
            "{a} + {b}d is 1 + d"
        );
    }
    assert_eq!(equal(line(4, 1), line(4, 1), (2, 6)), Some((2, 6)));
    assert_eq!(
        left((-5, 5), vec![(3, 9), (-9, -4), (0, 0), (2, 4)]),
        [(-3, -1), (1, 1)]
    );
    assert_eq!(left((-5, 5), vec![(-9, -1), (1, 9)]), [(0, 0)]);
    assert_eq!(
        (left((-5, 5), vec![]), left((-5, 5), vec![(-7, 7)])),
        (vec![(-5, 5)], vec![])
    );
}

/// The rows of a page, the bytes of a number, and those of a page: a key and a value for each row.
const ROWS: u64 = 4;
const F32: u64 = 4;
const PAGE: u64 = 2 * ROWS * F32;
/// Where the pages begin: before them lie the table, a byte an entry, and the results.
const PAGES: u64 = 512;

/// **An attention over pages**, as a card has it: request 0 has one row, request 1 a page, and the
/// last one all the pages after. Its results are the last rows', each rounded as 16 bits are.
struct Attention {
    bytes: Vec<u8>,
    /// The rows of each request. The table has their pages one request behind the other.
    requests: Vec<u64>,
    window: Option<usize>,
    /// The kernel leaves out this page of the last request.
    skips: Option<u64>,
    /// It does so where that request has so many rows or more.
    skips_from: u64,
    /// Whether numbers that weigh are laid.
    laid: bool,
    /// The kernel adds a byte that nobody wrote to a result so large.
    follows: bool,
    /// The last page is the step's own, and no request has it.
    free_page: bool,
    /// A kernel with too few bits is so many pages too low from there on.
    cut: Option<i64>,
}

/// Every key is alike, and so is nearly every value: as many rows as a request here has, none of
/// which the result hangs on.
fn attention(window: Option<usize>, skips: Option<u64>) -> Attention {
    attention_of(vec![1, ROWS, 100 * ROWS - 1], window, skips)
}

/// The same for requests of so many rows.
fn attention_of(requests: Vec<u64>, window: Option<usize>, skips: Option<u64>) -> Attention {
    let pages: u64 = requests.iter().map(|n| n.div_ceil(ROWS)).sum();
    let mut bytes = vec![0; to_usize(PAGES + pages * PAGE)];
    for p in 0..pages {
        // The pages lie the other way round, so that no word is its place.
        bytes[to_usize(p)] = u8::try_from(pages - 1 - p).unwrap();
        for i in 0..ROWS {
            // The first row of each request is the same word's, so requests 0 and 1 begin with the
            // same bytes.
            let value = 1.0 + if i == 0 { 0.0 } else { (i as f32) / 256.0 };
            for (at, x) in [(i, 0.5), (ROWS + i, value)] {
                let from = to_usize(PAGES + (pages - 1 - p) * PAGE + at * F32);
                bytes[from..][..4].copy_from_slice(&f32::to_le_bytes(x));
            }
        }
    }
    let skips_from = 0;
    Attention {
        bytes,
        requests,
        window,
        skips,
        skips_from,
        laid: true,
        follows: false,
        free_page: false,
        cut: None,
    }
}

impl Attention {
    /// The first entry of request `r`.
    fn first(&self, r: usize) -> u64 {
        self.requests[..r].iter().map(|n| n.div_ceil(ROWS)).sum()
    }
    fn number(&self, at: u64) -> f32 {
        f32::from_le_bytes(self.bytes[to_usize(at)..][..4].try_into().unwrap())
    }
    fn outputs_at(r: usize) -> Span {
        span(256 + F32 * r as u64, F32)
    }
    /// The bytes that the rows go by when the table is `table`.
    fn read(&self, table: &[u8]) -> Vec<Span> {
        let mut out = vec![];
        for (r, n) in self.requests.iter().enumerate() {
            for j in 0..*n {
                let page = PAGES + u64::from(table[to_usize(self.first(r) + j / ROWS)]) * PAGE;
                out.extend([j % ROWS, ROWS + j % ROWS].map(|at| span(page + at * F32, F32)));
            }
        }
        ranges::joined(out)
    }
}

impl Unit for Attention {
    fn name(&self) -> String {
        "attention".into()
    }
    fn claims_each_byte(&self) -> bool {
        true
    }
    fn launches(&self) -> usize {
        1
    }
    fn held(&self) -> Vec<(Held, String, Span)> {
        let pool = span(PAGES, self.bytes.len() as u64 - PAGES);
        vec![
            (Held::Storage, "step".into(), span(0, PAGES)),
            (Held::Pool, "pool".into(), pool),
        ]
    }
    fn inputs(&self) -> Vec<Span> {
        [vec![span(0, 256)], self.read(&self.bytes[..256])].concat()
    }
    fn outputs(&self) -> Vec<Span> {
        (0..self.requests.len()).map(Self::outputs_at).collect()
    }
    fn may_write(&self) -> Vec<Span> {
        self.outputs()
    }
    fn unnamed(&self) -> Vec<Span> {
        vec![]
    }
    fn own_pages(&self) -> R<Vec<Span>> {
        let last = span(self.bytes.len() as u64 - PAGE, PAGE);
        Ok(if self.free_page { vec![last] } else { vec![] })
    }
    fn uploaded(&self) -> Vec<Span> {
        vec![]
    }
    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        x.iter()
            .try_for_each(|s| f(*s, &self.bytes[to_usize(s.at)..to_usize(s.end())]))
    }
    fn put(&mut self, _: usize, at: u64, bytes: &[u8]) -> R<()> {
        self.bytes[to_usize(at)..][..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        x.iter()
            .for_each(|s| self.bytes[to_usize(s.at)..to_usize(s.end())].fill(byte));
        Ok(())
    }
    fn fill_local(&mut self, _: u8) -> R<bool> {
        Ok(false)
    }
    fn run(&mut self, _: Option<Edit>) -> R<Ran> {
        for (r, n) in self.requests.clone().into_iter().enumerate() {
            let from = self.window.map_or(0, |w| n.saturating_sub(w as u64));
            let skips = self
                .skips
                .filter(|_| r + 1 == self.requests.len() && n >= self.skips_from);
            let rows = (from..n).filter(|j| Some(j / ROWS) != skips);
            let rows: Vec<(f32, f32)> = rows
                .map(|j| {
                    let page =
                        PAGES + u64::from(self.bytes[to_usize(self.first(r) + j / ROWS)]) * PAGE;
                    (
                        self.number(page + j % ROWS * F32),
                        self.number(page + (ROWS + j % ROWS) * F32),
                    )
                })
                .collect();
            let most = rows.iter().fold(f32::MIN, |m, x| m.max(x.0));
            let weight = |k: f32| (k - most).exp();
            let sum: f32 = rows.iter().map(|x| weight(x.0)).sum();
            let result = rows.iter().map(|x| weight(x.0) / sum * x.1).sum::<f32>();
            let more = if self.follows && result.abs() > 10.0 {
                f32::from(self.bytes[400])
            } else {
                0.0
            };
            let result = result * (1.0 + more);
            // 8 bits of a number, as bf16 has.
            let stored = f32::from_bits((result.to_bits() + 0x7fff) & 0xffff_0000);
            self.put(0, Self::outputs_at(r).at, &stored.to_le_bytes())?;
        }
        Ok(Ran::Whole)
    }
}

impl Tables for Attention {
    fn tables(&self) -> Vec<Table> {
        let points = |f: OnPoint<'_, Span>| {
            self.requests.iter().enumerate().try_for_each(|(r, n)| {
                (0..*n).try_for_each(|j| f(r as i64, j as i64, &span(self.first(r) + j / ROWS, 1)))
            })
        };
        let (mut words, mut longest) = (
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        weighing(&points, self.window, &mut |own, w| {
            words.insert(*w);
            own.then(|| longest.insert(*w));
            Ok(())
        })
        .unwrap();
        let [words, longest] = [words, longest].map(|x| x.into_iter().collect());
        vec![Table {
            name: "pages".into(),
            words,
            live: true,
            longest,
        }]
    }
    fn with_word(&mut self, _: Span, bytes: &[u8]) -> R<Option<Vec<Span>>> {
        Ok((u64::from(bytes[0]) * PAGE + PAGES < self.bytes.len() as u64).then(|| self.outputs()))
    }
    fn count_as(&mut self, word: Span, bytes: &[u8]) {
        self.bytes[to_usize(word.at)] = bytes[0];
    }
    fn admits(&mut self, word: Span) -> R<Vec<Range>> {
        let (own, pages) = (
            i128::from(self.bytes[to_usize(word.at)]),
            (self.bytes.len() as u64 - PAGES) / PAGE,
        );
        Ok(vec![(-own, i128::from(pages) - 1 - own)])
    }
    fn laid(&mut self, word: Span, bytes: &[u8]) -> R<Vec<Laid>> {
        let rows = self.kept_by(word, bytes)?;
        let lay = |set: u64| {
            let of = |s: &Span| {
                let all = (s.at..s.end())
                    .step_by(4)
                    .flat_map(|at| small(weighty(at, set, 1.0)).to_le_bytes());
                (*s, all.collect())
            };
            rows.iter().map(of).collect()
        };
        Ok(if self.laid {
            (0..LAID).map(lay).collect()
        } else {
            vec![]
        })
    }
    fn kept_by(&self, word: Span, bytes: &[u8]) -> R<Vec<Span>> {
        let mut with = self.bytes[..256].to_vec();
        with[to_usize(word.at)] = bytes[0];
        Ok(ranges::without(
            &self.read(&self.bytes[..256]),
            &self.read(&with),
        ))
    }
    /// As if a distance ended `cut` pages into the pool.
    fn cut(&self, word: Span) -> R<Vec<(u64, i64)>> {
        let far = |by: &i64| i64::from(self.bytes[to_usize(word.at)]) >= *by;
        Ok(self
            .cut
            .into_iter()
            .filter(far)
            .map(|by| (BORDERS[0], by))
            .collect())
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "a whole number below 129, which 32 bits hold"
)]
fn small(x: f64) -> f32 {
    x as f32
}

/// By the entry of the table: whether its word was seen.
fn pages_seen(mut u: Attention) -> Vec<(usize, bool)> {
    let before = u.bytes.clone();
    let said = others(&mut u).unwrap();
    assert_eq!(u.bytes, before, "its memory is put back");
    let words = u.tables().remove(0).words;
    said.iter()
        .map(|w| (to_usize(words[w.place].at), matches!(w.said, Said::Seen(_))))
        .collect()
}

/// **The longest request's own first, middle and last page are asked, beside the table's**, and a
/// right kernel shows each. By the numbers that the pages happen to hold it would show none of a
/// long request, nor the only page of a request that begins like the next one.
#[test]
fn a_page_counts_by_numbers_that_weigh() {
    let asked = [0, 2, 51, 52, 101];
    assert_eq!(
        pages_seen(attention(None, None)),
        asked.map(|at| (at, true))
    );
    let own = pages_seen(Attention {
        laid: false,
        ..attention(None, None)
    });
    assert_eq!(
        own,
        [
            (0, false),
            (2, false),
            (51, false),
            (52, false),
            (101, false)
        ]
    );
}

/// **A kernel that leaves a page of the longest request out is told**, by that page and no other:
/// the first, one in the middle, the last.
#[test]
fn a_kernel_that_leaves_a_page_out_is_told() {
    for (skips, at) in [(0, 2), (50, 52), (99, 101)] {
        let blind: Vec<usize> = pages_seen(attention(None, Some(skips)))
            .into_iter()
            .filter(|x| !x.1)
            .map(|x| x.0)
            .collect();
        assert_eq!(blind, [at], "page {skips} of the request left out");
    }
    // A page that nobody asks for: the check says nothing of it.
    assert!(pages_seen(attention(None, Some(7))).iter().all(|x| x.1));
}

/// **A kernel that is wrong in the last 8 lengths of a row of the table alone is told by the
/// longest step**, whose request has the whole row; one that is 8 rows shorter says nothing of it.
#[test]
fn a_kernel_wrong_in_the_last_lengths_alone_is_told() {
    let (cells, row) = (to_usize(ROWS), 100 * to_usize(ROWS));
    let full = steps::Step {
        size: (3, 6),
        running: false,
        requests: vec![(1, 0), (cells, 0), (6, 5)],
    };
    let told = |short: usize, pages: usize| {
        // By the numbers and the functions that a run goes by: a row of the table with 100 pages.
        let store = PageStore {
            table_pages: 100,
            units: pages as u64,
            cells: cells as u64,
        };
        let rows = to_usize(most_rows(&[store]).expect("a store")) - short;
        let step = windows::grown(&full, windows::Longest::EndsItsPage, rows, pages, cells, 0)
            .expect("a longer request");
        let lengths: Vec<u64> = step.requests.iter().map(|x| x.0 as u64).collect();
        let of = |skips| Attention {
            skips_from: row as u64 - 7,
            ..attention_of(lengths.clone(), None, skips)
        };
        assert!(
            pages_seen(of(None)).iter().all(|x| x.1),
            "a right one passes with {lengths:?} rows"
        );
        let blind: Vec<usize> = pages_seen(of(Some(0)))
            .into_iter()
            .filter(|x| !x.1)
            .map(|x| x.0)
            .collect();
        (lengths[2], blind)
    };
    assert_eq!(
        told(0, 1000),
        (400, vec![2]),
        "the first page of the longest request"
    );
    assert_eq!(told(8, 1000), (392, vec![]), "8 rows short");
    // A store with pages for two requests of a page and 96 pages more: no request there can have
    // the lengths that the kernel is wrong at.
    assert_eq!(told(0, 98), (384, vec![]));
}

/// **The word that names the highest page is asked wherever it stands**, and its line says which
/// rows only it leads to: those of that page. A kernel that leaves that page out is told by it.
#[test]
fn the_highest_page_is_asked() {
    let with = |skips| {
        let mut u = attention(None, skips);
        // Entry 9 is of the longest request, and neither its first, its middle nor its last.
        u.bytes.swap(0, 9);
        u
    };
    assert_eq!(
        pages_seen(with(None)),
        [0, 2, 9, 51, 52, 101].map(|at| (at, true))
    );
    let blind: Vec<_> = pages_seen(with(Some(7)))
        .into_iter()
        .filter(|x| !x.1)
        .collect();
    assert_eq!(blind, [(9, false)]);
    let mut u = with(None);
    let last = span(u.bytes.len() as u64 - PAGE, PAGE);
    let said = others(&mut u).unwrap();
    assert!(said.iter().all(|w| w.table == "pages"));
    let there: Vec<_> = said
        .iter()
        .filter(|w| !ranges::both(&w.kept, &[last]).is_empty())
        .map(|w| w.place)
        .collect();
    assert_eq!(there, [9]);
}

/// **A mark such as -1 is no high page**, though its bytes are the largest there are.
#[test]
fn a_mark_is_no_high_page() {
    assert_eq!([1i32, -1, 7].map(|n| number(&n.to_le_bytes())), [1, -1, 7]);
    assert_eq!(
        [1i64 << 40, -1].map(|n| number(&n.to_le_bytes())),
        [1 << 40, -1]
    );
    assert_eq!(number(&[255]), 255);
}

/// **What a kernel that takes too few bits of the distance makes of a page**: nothing below 2 GiB,
/// 32,768 pages of 64 KiB less from there on, and past 4 GiB twice as many with a bit more. With
/// pages of another size the nearest whole one, so that the question can always be asked.
#[test]
fn a_distance_in_too_few_bits_is_so_many_pages_too_low() {
    let [two, four] = BORDERS;
    assert_eq!(cuts(31_637, 65_536), []);
    assert_eq!(
        (cuts(32_767, 65_536), cuts(32_768, 65_536)),
        (vec![], vec![(two, 32_768)])
    );
    assert_eq!(cuts(65_535, 65_536), [(two, 32_768)]);
    assert_eq!(cuts(65_536, 65_536), [(two, 32_768), (four, 65_536)]);
    // 2 GiB are 23,301 pages of 92,160 bytes and a piece.
    assert_eq!(
        (cuts(23_301, 92_160), cuts(23_302, 92_160)),
        (vec![], vec![(two, 23_301)])
    );
    assert_eq!((cuts(7, 0), cuts(1, 1 << 40)), (vec![], vec![]));
}

/// **Where the pool goes past what a kernel with too few bits can count, the word of the highest
/// page takes the number that such a kernel would**, once more beside its other one, and it is
/// seen. In a smaller pool there is no such number.
#[test]
fn the_highest_page_takes_the_cut_number_too() {
    let values = |cut: i64| {
        let mut u = Attention {
            cut: Some(cut),
            ..attention(None, None)
        };
        let said = others(&mut u).unwrap();
        said.iter()
            .filter(|w| w.place == 0)
            .map(|w| (w.cut, w.said))
            .collect::<Vec<_>>()
    };
    let highest = i64::from(attention(None, None).bytes[0]);
    assert!(
        matches!(
            values(40)[..],
            [(None, Said::Seen(_)), (Some(_), Said::Seen(Beside(-40)))]
        ),
        "{:?}",
        values(40)
    );
    assert_eq!(values(highest).len(), 2, "the first page past the border");
    assert_eq!(values(highest + 1).len(), 1, "a pool that ends below it");
}

/// **What is laid is back also where the check ends with an error**: a kernel that is right over
/// its own rows and not over large ones.
#[test]
fn laid_rows_are_back_after_an_error() {
    let mut u = Attention {
        follows: true,
        ..attention(None, None)
    };
    let before = u.bytes.clone();
    let why = others(&mut u).unwrap_err();
    assert!(why.contains("over inputs that weigh"), "{why}");
    assert!(u.bytes == before, "its memory is put back");
    // A page of the step that no row has yet, which each run fills.
    let mut u = Attention {
        follows: true,
        free_page: true,
        ..attention(None, None)
    };
    u.bytes.extend(vec![7; to_usize(PAGE)]);
    let before = u.bytes.clone();
    assert!(others(&mut u).is_err());
    assert!(u.bytes == before, "its own free page is put back");
}

/// Of a page with one row, its key stands for the row in the first set of numbers or in the second,
/// whatever its place.
#[test]
fn the_second_set_has_the_other_signs() {
    for at in (0..4096).step_by(2) {
        let of = |set| weighty(at, set, 3.0);
        assert_eq!(of(0), -of(1));
        assert!(
            (0..LAID).all(|set| (192.0..=384.0).contains(&of(set).abs())),
            "{at}"
        );
    }
    assert!(
        (0..64).any(|at| weighty(at, 2, 1.0) != weighty(at, 0, 1.0)),
        "the third is another one"
    );
}

/// **With a sliding window the pages in it are asked and no other**: a right kernel leaves the rest
/// out and is not told for it, and one that leaves out the first page of its window is.
#[test]
fn with_a_window_its_own_pages_are_asked() {
    // The last request's rows end at 398, so its window of 40 rows begins at row 359, the last one
    // of page 89: entry 91 of the table.
    let window = Some(40);
    let right = pages_seen(attention(window, None));
    assert_eq!(
        right,
        [(0, true), (91, true), (95, true), (96, true), (101, true)]
    );
    let blind = |skips: u64| -> Vec<usize> {
        pages_seen(attention(window, Some(skips)))
            .into_iter()
            .filter(|x| !x.1)
            .map(|x| x.0)
            .collect()
    };
    assert_eq!((blind(89), blind(88), blind(0)), (vec![91], vec![], vec![]));
}

/// The last positions of a row are its own: a short row's window reaches back to its first
/// position, and the longest row is the first of those as long.
#[test]
fn a_window_is_each_rows_own() {
    let rows = [(0, 2), (1, 9), (2, 9)];
    let points = |f: OnPoint<'_, (i64, i64)>| {
        rows.iter()
            .try_for_each(|(row, last)| (0..=*last).try_for_each(|p| f(*row, p, &(*row, p))))
    };
    let told = |window: Option<usize>| {
        let mut all = vec![];
        weighing(&points, window, &mut |longest, x| {
            all.push((x.0, x.1, longest));
            Ok(())
        })
        .unwrap();
        all
    };
    let of = |row: i64, from: i64, last: i64| (from..=last).map(move |p| (row, p, row == 1));
    assert_eq!(
        told(Some(4)),
        of(0, 0, 2)
            .chain(of(1, 6, 9))
            .chain(of(2, 6, 9))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        told(None),
        of(0, 0, 2)
            .chain(of(1, 0, 9))
            .chain(of(2, 0, 9))
            .collect::<Vec<_>>()
    );
}

/// **The part of a box in which a word is read has every point that reads it**, over 6,000 boxes of
/// up to three lengths with coordinates that move the number up, down or not at all, and one to
/// three numbers that are looked for. With one coordinate that moves it the part has no other
/// point.
#[test]
fn the_part_that_reads_a_word_has_all_its_points() {
    let mut seed = 7u64;
    let mut next = |n: i64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        i64::try_from(seed >> 33).unwrap() % n
    };
    let (mut some, mut none, mut exact, mut smaller) = (0, 0, 0, 0);
    for case in 0..6000 {
        let sizes: Vec<i64> = (0..next(4)).map(|_| next(7)).collect();
        let (at_0, by) = (
            next(9) - 4,
            sizes.iter().map(|_| next(7) - 3).collect::<Vec<_>>(),
        );
        let first = next(21) - 8;
        let last = first + next(3);
        let points = sizes.iter().product::<i64>();
        let of = |n: i64, sizes: &[i64]| {
            let (mut rest, mut x) = (n, vec![0; sizes.len()]);
            for (x, size) in x.iter_mut().zip(sizes).rev() {
                (*x, rest) = (rest % size, rest / size);
            }
            x
        };
        let reads = |x: &Vec<i64>| {
            let here = at_0 + x.iter().zip(&by).map(|(x, by)| x * by).sum::<i64>();
            (first..=last).contains(&here)
        };
        let want: Vec<Vec<i64>> = (0..points).map(|n| of(n, &sizes)).filter(reads).collect();
        let part = part_with(&sizes, at_0, &by, (first.into(), last.into()));
        let what =
            format!("case {case}: {sizes:?}, {at_0} and {by:?} is {first} to {last}: {part:?}");
        let Some(part) = part else {
            assert!(want.is_empty(), "{what}");
            none += 1;
            continue;
        };
        let has = |x: &Vec<i64>| {
            x.iter()
                .zip(&part)
                .all(|(x, (from, to))| from <= x && x < to)
        };
        assert!(want.iter().all(has), "{what}");
        assert!(
            part.iter()
                .zip(&sizes)
                .all(|((from, to), n)| 0 <= *from && from < to && to <= n),
            "{what}"
        );
        if by.iter().filter(|x| **x != 0).count() <= 1 {
            assert_eq!(
                points_of(&part),
                i128::try_from(want.len()).unwrap(),
                "{what}"
            );
            exact += 1;
        }
        some += 1;
        smaller += usize::from(points_of(&part) < i128::from(points));
    }
    assert!(
        some > 500 && none > 500 && exact > 200 && smaller > 500,
        "{some} {none} {exact} {smaller}"
    );
}

/// A table of 384 rows of 49,152 words, as V4's server has it: of a word the part is its one point,
/// in either form of the box, and of a range of words that range.
#[test]
fn of_a_long_table_one_word_is_one_point() {
    let one = |v: i64| part_with(&[384 * 49_152], 5, &[1], (v.into(), v.into()));
    assert_eq!(one(18_000_005), Some(vec![(18_000_000, 18_000_001)]));
    assert_eq!(one(4), None);
    let rows =
        |v: i64, n: i64| part_with(&[384, 49_152], 0, &[49_152, 1], (v.into(), (v + n).into()));
    assert_eq!(rows(49_152 * 383 + 7, 0), Some(vec![(383, 384), (7, 8)]));
    assert_eq!(rows(49_152 * 3 + 2, 4_093), Some(vec![(3, 4), (2, 4_096)]));
}

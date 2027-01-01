//! **Each yes of the arithmetic, held against every point**: random small views, a read and a port
//! made from it by a few changes, with words of memory in their places and conditions, parameters
//! and facts. Where the arithmetic says that the port lies in the read, every byte of the port has
//! to be a byte of the read, at every parameter in range and at many memories. The bytes come from
//! `each_point`, which shares no code with the arithmetic. A no is never wrong, and is not asked.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_plan_ir::data::{AffineData, AssertData, CellData, LinearData, VarData, ViewData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_ports_read::each_point::{bytes, first_outside, kind_number};
use coral_ports_read::reckon::{lies_in, not_shown_by, port, Fact, FactsAt, Way};
use coral_spec::model::value::WordKindData;

/// The buffer of the cells, and the one that holds the words.
const CELLS: u64 = 0;
const WORDS: u64 = 1;
/// The ranges of the parameters.
const RANGES: [(i64, i64); 1] = [(1, 3)];
/// The indices that a word may have are far inside these.
const HELD: i64 = 64;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn affine(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn word(kind: WordKindData, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(WORDS),
        index,
        kind,
    }
}

fn view(
    bounds: Vec<LinearData>,
    offset: AffineData,
    width: u64,
    guards: Vec<AffineData>,
) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![CellData {
            buffer: BufferIx(CELLS),
            offset,
            width,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0, vec![]),
    }
}

/// A generator of numbers, the same at each run.
struct Numbers(u64);

impl Numbers {
    /// Below `k`.
    fn below(&mut self, k: u64) -> u64 {
        let next = self.0.wrapping_mul(6_364_136_223_846_793_005);
        self.0 = next.wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % k
    }

    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }

    fn kind(&mut self) -> WordKindData {
        match self.below(6) {
            0 => WordKindData::U8,
            1 => WordKindData::U64,
            _ => WordKindData::I32,
        }
    }

    fn a_word(&mut self) -> WordData {
        let d = self.below(4);
        let terms = if d == 3 {
            vec![]
        } else {
            vec![(1, VarData::Dim(d))]
        };
        let kind = self.kind();
        word(kind, linear(self.of(&[0, 0, 1]), terms))
    }

    fn bound(&mut self) -> LinearData {
        match self.below(5) {
            0 => linear(0, vec![(1, VarData::Param(ParamIx(0)))]),
            _ => linear(self.of(&[1, 1, 2, 3, 4]), vec![]),
        }
    }

    fn condition(&mut self) -> AffineData {
        let mut terms = vec![];
        for d in 0..3 {
            if self.below(3) == 0 {
                terms.push((self.of(&[1, -1]), VarData::Dim(d)));
            }
        }
        let words = match self.below(2) {
            0 => vec![(self.of(&[1, -1]), self.a_word())],
            _ => vec![],
        };
        affine(linear(self.of(&[-1, 0, 1, 2]), terms), words)
    }

    fn read(&mut self) -> ViewData {
        let bounds = (0..3).map(|_| self.bound()).collect();
        let mut terms = vec![];
        for d in 0..3 {
            if self.below(3) > 0 {
                terms.push((self.of(&[1, 2, 4, 8]), VarData::Dim(d)));
            }
        }
        let words = match self.below(3) {
            0 => vec![(self.of(&[2, 4, 16]), self.a_word())],
            _ => vec![],
        };
        let offset = affine(linear(self.of(&[0, 0, 1, 4]), terms), words);
        let guards = (0..self.below(3)).map(|_| self.condition()).collect();
        view(bounds, offset, self.of(&[1, 2, 4]), guards)
    }

    /// `w` with up to three changes.
    fn changed(&mut self, w: &ViewData) -> ViewData {
        let mut v = w.clone();
        for _ in 0..self.below(4) {
            match self.below(7) {
                0 => v.guards.push(self.condition()),
                1 => drop(v.guards.pop()),
                2 => {
                    let d = self.below(3) as usize;
                    v.bounds[d] = self.bound();
                }
                3 => v.cells[0].offset.linear.constant += self.of(&[-1, 1, 2]),
                4 => v.cells[0].width = self.of(&[1, 2, 4]),
                5 => {
                    let (from, to) = (self.below(3), self.below(3));
                    for (_, x) in &mut v.cells[0].offset.linear.terms {
                        if matches!(x, VarData::Dim(d) if *d == from) {
                            *x = VarData::Dim(to);
                        }
                    }
                }
                _ => {
                    for (_, w) in v.guards.iter_mut().flat_map(|g| &mut g.words) {
                        w.index.terms.clear();
                    }
                }
            }
        }
        v
    }
}

/// How many of `memories` memories and of the parameters show a byte of `v` that `w` has not, and
/// whether `v` had a byte at all. In each memory the 32-bit word at index `x < 4` is at most
/// `limit`, where there is one.
fn outside(
    r: &mut Numbers,
    v: &ViewData,
    w: &ViewData,
    memories: usize,
    limit: Option<i64>,
) -> (usize, bool) {
    let (mut wrong, mut some) = (0, false);
    for _ in 0..memories {
        let held: Vec<i64> = (0..3 * 2 * HELD).map(|_| r.of(&[-1, 0, 1, 2, 3])).collect();
        let memory = |_: u64, kind: u8, index: i64| {
            let of = match kind {
                k if k == kind_number(&WordKindData::I32) => 0,
                k if k == kind_number(&WordKindData::U8) => 1,
                _ => 2,
            };
            let is = held[usize::try_from((2 * of + 1) * HELD + index).expect("an index")];
            match limit {
                Some(most) if of == 0 && (0..4).contains(&index) => is.min(most),
                _ => is,
            }
        };
        for n in RANGES[0].0..=RANGES[0].1 {
            let of = |v: &ViewData| bytes(v, &[n], &memory, 10_000).expect("a small view");
            let (shown, read) = (of(v), of(w));
            some |= !shown.is_empty();
            wrong += usize::from(first_outside(&shown, &read).is_some());
        }
    }
    (wrong, some)
}

/// Of `tries` pairs of views: how many the arithmetic takes, how many of these it takes wrongly,
/// and how many had a byte at all.
fn judged(seed: u64, tries: usize, with_a_fact: bool) -> (usize, usize, usize) {
    let mut r = Numbers(seed);
    let (mut yes, mut wrong, mut full) = (0, 0, 0);
    for _ in 0..tries {
        let w = r.read();
        let v = r.changed(&w);
        // For x < 4: the 32-bit word at x is no more than `most`.
        let most = r.of(&[0, 1, 2]);
        let fact = AssertData::AllHold {
            rank: 1,
            bounds: vec![linear(4, vec![])],
            guards: vec![],
            conclusion: affine(
                linear(most, vec![]),
                vec![(
                    -1,
                    word(WordKindData::I32, linear(0, vec![(1, VarData::Dim(0))])),
                )],
            ),
        };
        let taken = if with_a_fact {
            let facts = [Fact::of(&fact).expect("a fact")];
            let way = Way {
                facts: vec![FactsAt(WORDS, vec![port(r.below(3))])],
                ..Way::default()
            };
            not_shown_by(&RANGES, &v, &w, &facts, &way).is_none()
        } else {
            lies_in(&RANGES, &v, &w)
        };
        if !taken {
            continue;
        }
        yes += 1;
        let (bad, some) = outside(&mut r, &v, &w, 12, with_a_fact.then_some(most));
        wrong += usize::from(bad > 0);
        full += usize::from(some);
    }
    (yes, wrong, full)
}

#[test]
fn no_yes_is_wrong_at_any_point() {
    for (with_a_fact, tries) in [(false, 60_000), (true, 60_000)] {
        let (yes, wrong, full) = judged(7, tries, with_a_fact);
        println!("RANDOM with a fact {with_a_fact}: of {tries} pairs {yes} taken, {full} of them with bytes, {wrong} wrongly");
        assert_eq!(wrong, 0, "with a fact: {with_a_fact}");
        assert!(
            full > 1_000,
            "{full} pairs taken with bytes: too few to say anything"
        );
    }
}

/// **A coordinate of the read that the index of a word has too is no byte of a cell.** The port
/// shows byte 1 + 4 * w\[1\], and the read has it only where its own word is the same one.
#[test]
fn a_coordinate_in_the_index_of_a_word_keeps_its_steps() {
    let at = |d: u64| {
        let index = linear(1, vec![(1, VarData::Dim(2))]);
        affine(
            linear(0, vec![(1, VarData::Dim(d))]),
            vec![(4, word(WordKindData::I32, index))],
        )
    };
    let bounds = || [2, 1, 2].map(|n| linear(n, vec![])).to_vec();
    let (input, read) = (
        view(bounds(), at(0), 1, vec![]),
        view(bounds(), at(2), 1, vec![]),
    );
    let (wrong, _) = outside(&mut Numbers(1), &input, &read, 8, None);
    assert!(wrong > 0, "the input shows a byte that is not read");
    assert!(!lies_in(&RANGES, &input, &read));
    assert!(lies_in(&RANGES, &read, &read), "a view lies in itself");
}

/// A condition on a word of one kind is none on a word of another kind at the same place.
#[test]
fn words_of_two_kinds_are_two_words() {
    let of = |kind: WordKindData| {
        let condition = affine(linear(-1, vec![]), vec![(1, word(kind, linear(0, vec![])))]);
        let offset = affine(linear(0, vec![(4, VarData::Dim(0))]), vec![]);
        view(vec![linear(4, vec![])], offset, 4, vec![condition])
    };
    let kinds = || {
        use WordKindData::{I32, I64, U32, U64, U8};
        [U8, U32, I32, U64, I64]
    };
    for (i, a) in kinds().into_iter().enumerate() {
        for (j, b) in kinds().into_iter().enumerate() {
            let (a, b) = (of(a), of(b));
            assert_eq!(lies_in(&RANGES, &a, &b), i == j, "{i} in {j}");
        }
    }
}

/// The comparison itself sees one byte too many, at either end and between two reads.
#[test]
fn a_byte_outside_is_found() {
    let read = [(0, 0, 4), (0, 8, 12), (0, 4, 6), (1, 0, 9)];
    for (shown, first) in [
        (vec![(0, 0, 6)], None),
        (vec![(0, 1, 3), (0, 9, 12), (1, 2, 9)], None),
        (vec![(0, 2, 7)], Some((0, 6))),
        (vec![(0, 7, 9)], Some((0, 7))),
        (vec![(0, 8, 13)], Some((0, 12))),
        (vec![(0, 0, 6), (1, 8, 10)], Some((1, 9))),
        (vec![(2, 0, 1)], Some((2, 0))),
    ] {
        assert_eq!(first_outside(&shown, &read), first, "{shown:?}");
    }
}

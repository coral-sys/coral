//! The scores of the index on numbers, against the contract's words worked out here in f64, entry
//! by entry: `block_scores` of `coral/block-choice` times the root of `heads * width`, for the
//! entries of `in_part`.
use super::{scored, SearchAsked, SearchIndex};
use crate::cases::{builder, finish, given, shown, write_case, write_text, Given, OnChips};
use crate::ir::{Element, Module, Val};
use crate::why::EmitError;

const HEADS: usize = 2;
const WIDTH: usize = 4;
const EACH: usize = 4;
const PAGES: usize = 40;

/// Numbers from 0 to `below`, the same for one `seed`.
pub(in crate::emit) fn drawn(n: usize, below: u64, seed: u64) -> Vec<u64> {
    let mut state = seed;
    let next = |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    (0..n).map(next).collect()
}

/// What an FP8 code says, `None` for no number.
pub(in crate::emit) fn code(byte: u64) -> Option<f64> {
    let (sign, power, digits) = (byte >> 7, (byte >> 3) & 15, byte & 7);
    let size = match (power, digits) {
        (15, 7) => return None,
        (0, d) => d as f64 / 512.0,
        (p, d) => (1.0 + d as f64 / 8.0) * 2f64.powi(p as i32 - 7),
    };
    Some(if sign == 1 { -size } else { size })
}

struct Case {
    parts: usize,
    /// How many pages a text has, listed or not.
    listed: usize,
    texts: usize,
    many: u64,
    /// `[PAGES, EACH, WIDTH]`.
    codes: Vec<u64>,
    /// `[PAGES, EACH]`: the exponents.
    scales: Vec<u64>,
    /// `[texts, listed]`.
    lists: Vec<u64>,
    /// `[rows, HEADS, WIDTH]`.
    query: Vec<f64>,
    /// `[rows, HEADS]`.
    weights: Vec<f64>,
    text: Vec<u64>,
    closed: Vec<u64>,
}

impl Case {
    fn new(parts: usize, listed: usize, many: u64, rows: &[(u64, u64)]) -> Self {
        let texts = 1 + rows.iter().map(|r| r.0).max().expect("a row") as usize;
        let sixteenths = |n: usize, seed: u64| -> Vec<f64> {
            (drawn(n, 65, seed).iter())
                .map(|x| (*x as f64 - 32.0) / 16.0)
                .collect()
        };
        Self {
            parts,
            listed,
            texts,
            many,
            // Codes of a size from 1/16 to 15 of either sign, and some 0.
            codes: (drawn(PAGES * EACH * WIDTH, 256, 3).iter())
                .map(|c| {
                    if c % 8 == 7 {
                        0
                    } else {
                        (c & 0x80) | (24 + (c & 0x3F))
                    }
                })
                .collect(),
            scales: (drawn(PAGES * EACH, 5, 5).iter())
                .map(|e| 125 + e)
                .collect(),
            lists: drawn(texts * listed, PAGES as u64, 7),
            query: sixteenths(rows.len() * HEADS * WIDTH, 11),
            weights: sixteenths(rows.len() * HEADS, 13),
            text: rows.iter().map(|r| r.0).collect(),
            closed: rows.iter().map(|r| r.1).collect(),
        }
    }

    fn places(&self) -> usize {
        self.listed / self.parts * EACH
    }

    /// The number of the entry at `place` of part `part`: the entries of the text in their order,
    /// those of the part alone.
    fn number(&self, part: usize, place: usize) -> usize {
        (0..self.listed * EACH)
            .filter(|j| j / EACH % self.parts == part)
            .nth(place)
            .expect("an entry of the part")
    }

    /// The score of entry `j` for a row, `None` for no number.
    fn score(&self, row: usize, j: usize) -> Option<f64> {
        let page = self.lists[self.text[row] as usize * self.listed + j / EACH] as usize;
        let at = page * EACH + j % EACH;
        let scale = 2f64.powi(self.scales[at] as i32 - 127);
        let mut all = 0.0;
        for head in 0..HEADS {
            let mut dot = 0.0;
            for e in 0..WIDTH {
                let q = self.query[(row * HEADS + head) * WIDTH + e];
                dot += q * code(self.codes[at * WIDTH + e])? * scale;
            }
            all += dot.max(0.0) * self.weights[row * HEADS + head];
        }
        Some(all)
    }

    fn arrays(&self, scales: Element) -> Vec<Given> {
        let [r, h, w, e, p] = [self.text.len(), HEADS, WIDTH, EACH, PAGES].map(|n| n as u64);
        let whole = |x: &[u64]| -> Vec<f64> { x.iter().map(|n| *n as f64).collect() };
        let powers = |x: &[u64]| -> Vec<f64> {
            (x.iter())
                .map(|n| match scales {
                    Element::U8 => *n as f64,
                    Element::U32 => (*n << 23) as f64, // the bits of the f32
                    _ => 2f64.powi(*n as i32 - 127),
                })
                .collect()
        };
        vec![
            given(Element::U8, &[p, e, w], whole(&self.codes)),
            given(scales, &[p, e], powers(&self.scales)),
            given(
                Element::I32,
                &[self.texts as u64, self.listed as u64],
                whole(&self.lists),
            ),
            given(Element::Bf16, &[r, h, w], self.query.clone()),
            given(Element::F32, &[r, h], self.weights.clone()),
            given(Element::I32, &[r], whole(&self.text)),
            given(Element::I32, &[r], whole(&self.closed)),
        ]
    }

    /// The module, which puts out the scores, which of them are no number, who may be read and the
    /// entries' numbers, for each chip.
    fn module(&self, scales: Element) -> Result<Module, EmitError> {
        let mut b = builder(self.parts as u64, &self.arrays(scales));
        let index = SearchIndex {
            codes: Val(0),
            scales: Val(1),
            lists: Val(2),
            parts: self.parts as u64,
        };
        let asked = SearchAsked {
            query: Val(3),
            weights: Val(4),
            text: Val(5),
            closed: Val(6),
        };
        let of = scored(&mut b, index, asked, self.many)?;
        let bits = b.bits_as(of.score, Element::U32)?;
        let none = b.is_none(bits)?;
        Ok(finish(b, vec![of.score, none, of.seen, of.number]))
    }

    fn check(&self, name: &str, scales: Element) {
        let module = (self.module(scales)).unwrap_or_else(|why| panic!("{name}: {why:?}"));
        let on_all = |x: Vec<f64>| -> OnChips { vec![x; self.parts] };
        let given: Vec<OnChips> = (self.arrays(scales).into_iter())
            .map(|g| on_all(g.numbers))
            .collect();
        let (mut scores, mut none, mut seen, mut numbers) = (vec![], vec![], vec![], vec![]);
        for part in 0..self.parts {
            let entries: Vec<usize> = (0..self.places()).map(|k| self.number(part, k)).collect();
            let of = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
                (0..self.text.len())
                    .flat_map(|row| entries.iter().map(move |j| (row, *j)))
                    .map(|(row, j)| f(row, j))
                    .collect()
            };
            let can = |row: usize, j: usize| (j as u64) < self.closed[row];
            // Where nobody may read, the score is 0 and a number.
            let score = |r: usize, j: usize| {
                if can(r, j) {
                    self.score(r, j)
                } else {
                    Some(0.0)
                }
            };
            scores.push(of(&|r, j| score(r, j).unwrap_or(f64::NAN)));
            none.push(of(&|r, j| f64::from(score(r, j).is_none())));
            seen.push(of(&|r, j| f64::from(can(r, j))));
            numbers.push(entries.iter().map(|j| *j as f64).collect());
        }
        // An output that differs from chip to chip is one array a chip.
        write_case(
            &format!("search-{name}"),
            &module,
            &given,
            &[scores, none, seen, numbers],
            1e-6,
        );
    }
}

/// Rows of several texts, some that read nothing and one that reads all, over eight parts.
#[test]
fn each_chip_scores_its_part_of_each_text() {
    let rows = [(0, 0), (0, 1), (1, 63), (2, 64), (1, 17), (2, 40)];
    let case = Case::new(8, 16, 3, &rows);
    case.check("eight", Element::U8);
    case.check("eight-numbers", Element::F32);
    case.check("eight-bits", Element::U32);
    let mut one = Case::new(2, 6, 1, &[(0, 24), (1, 9)]);
    one.check("two", Element::Bf16);
    one.many = 2;
    one.check("two-together", Element::U8);
}

/// A row whose weights are all below 0 has no score above 0, and behind its last entry stands 0,
/// the largest number of the row: so whoever chooses has to go by `seen` and not by the scores.
#[test]
fn a_row_may_have_no_score_above_nothing() {
    let mut case = Case::new(2, 6, 1, &[(0, 7), (1, 24)]);
    case.weights = vec![-1.5, -0.25, -2.0, -0.0625];
    let below = |row: usize, j: usize| case.score(row, j).expect("a number") < 0.0;
    assert!((0..7).any(|j| below(0, j)) && (0..24).any(|j| below(1, j)));
    assert!((0..7).all(|j| case.score(0, j).expect("a number") <= 0.0));
    case.check("below-nothing", Element::U8);
}

/// An entry that is no number gives its readers no number, and only at its own place; one behind
/// the last closed entry does nothing to anybody, and 0 stands there.
#[test]
fn an_entry_that_is_no_number_is_seen_alone() {
    let mut case = Case::new(2, 6, 2, &[(0, 10), (0, 24)]);
    for j in [5usize, 15] {
        let page = case.lists[j / EACH] as usize;
        case.codes[(page * EACH + j % EACH) * WIDTH] = 0x7F;
    }
    case.check("no-number", Element::U8);
}

/// The first use of the index by a row takes its own text's entries, and no list of pages is read
/// but the part's own.
#[test]
fn the_text_has_no_sort_and_no_exchange() {
    let case = Case::new(8, 16, 3, &[(0, 3), (1, 9), (0, 64)]);
    let text = shown(&case.module(Element::U8).expect("a module"));
    // The chip's number is made in one step alone.
    assert_eq!(text.matches("stablehlo.replica_id").count(), 1);
    assert!(text.contains("stablehlo.gather"));
    for word in ["sort", "all_reduce", "all_gather", "scatter", "while"] {
        assert!(!text.contains(&format!("stablehlo.{word}")), "{word}");
    }
}

/// What does not fit is refused.
#[test]
fn what_does_not_fit_is_refused() {
    let rows = [(0, 3), (1, 9), (0, 64)];
    assert!(Case::new(8, 12, 3, &rows).module(Element::U8).is_err());
    assert!(Case::new(8, 16, 2, &rows).module(Element::U8).is_err());
    assert!(Case::new(8, 16, 0, &rows).module(Element::U8).is_err());
}

/// The served sizes, for the compiler alone: 1,024 and 32 rows of texts of up to 40,960 tokens.
#[test]
fn the_served_sizes_have_a_text() {
    for rows in [32, 1024] {
        let shapes: [(Element, &[u64]); 7] = [
            (Element::U8, &[6400, 32, 128]),
            (Element::U8, &[6400, 32]),
            (Element::I32, &[32, 320]),
            (Element::Bf16, &[rows, 64, 128]),
            (Element::F32, &[rows, 64]),
            (Element::I32, &[rows]),
            (Element::I32, &[rows]),
        ];
        let arrays: Vec<Given> = shapes.iter().map(|(e, s)| given(*e, s, vec![])).collect();
        let mut b = builder(8, &arrays);
        let index = SearchIndex {
            codes: Val(0),
            scales: Val(1),
            lists: Val(2),
            parts: 8,
        };
        let asked = SearchAsked {
            query: Val(3),
            weights: Val(4),
            text: Val(5),
            closed: Val(6),
        };
        let of = scored(&mut b, index, asked, 32).expect("a module");
        let module = finish(b, vec![of.score, of.seen, of.number]);
        write_text(&format!("search-served-{rows}"), &module);
    }
}

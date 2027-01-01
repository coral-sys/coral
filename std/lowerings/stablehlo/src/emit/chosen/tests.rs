//! The choice of each chip's own rows on numbers, against the operator's words worked out by a
//! plain sort: the highest scores, of equal ones the lower part's and in a part the lower entry.
use super::{chosen, opened, Taken};
use crate::cases::{builder, finish, given, shown, write_case, write_text, Given, OnChips};
use crate::emit::lists::{choice_by_scores, entries_of_part};
use crate::emit::search::{
    scored,
    tests::{code, drawn},
    SearchAsked, SearchIndex,
};
use crate::ir::{Element, Module, Val};
use crate::why::EmitError;

const PARTS: usize = 8;
const EACH: usize = 32;

/// The module: the scores and what is seen of `rows` rows of the chip's go in, `places` of all
/// parts, and the words of all rows and the truths in them come out.
fn cut(rows: u64, places: u64, take: Taken) -> Result<Module, EmitError> {
    let grid = [rows, places];
    let mut b = builder(
        PARTS as u64,
        &[
            given(Element::F32, &grid, []),
            given(Element::Bool, &grid, []),
        ],
    );
    let words = chosen(&mut b, Val(0), Val(1), take)?;
    let truths = opened(&mut b, words)?;
    Ok(finish(b, vec![words, truths]))
}

/// Rows of texts of up to `pages` pages with their closed entries: scores that are any numbers,
/// also below 0; three scores only, two of them 0 and -0; all one score; a text shorter than what
/// is taken; no entry; one entry that is no number; and two short ones. One row for each chip.
fn scores(pages: usize) -> (Vec<Vec<f64>>, Vec<usize>) {
    let entries = pages * EACH;
    let mut state = 77_u64;
    let mut any = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let closed = vec![entries, entries - 5, entries - 40, 90, 0, entries, 33, 300];
    let row = |(r, closed): (usize, &usize)| -> Vec<f64> {
        (0..entries)
            .map(|j| {
                let any = any();
                if j >= *closed {
                    return 0.0;
                }
                match r {
                    1 => [0.0, -0.0, -2.5][any as usize % 3],
                    2 => -7.0,
                    5 if j == 700 => f64::NAN,
                    _ => (any % 100_000) as f64 / 64.0 - 1500.0,
                }
            })
            .collect()
    };
    (closed.iter().enumerate().map(row).collect(), closed)
}

/// 100 of up to 768 entries on eight chips: which are taken, in the text's order, and all chips
/// have the same.
#[test]
fn the_best_of_all_chips_are_taken() {
    const PAGES: usize = 24;
    const MOST: usize = 100;
    let (score, closed) = scores(PAGES);
    let part = |j: usize| j / EACH % PARTS;
    let mut truths = vec![];
    for (row, closed) in score.iter().zip(&closed) {
        let mut order: Vec<usize> = (0..*closed).collect();
        let first = |j: &usize| {
            if row[*j].is_nan() {
                f64::MAX
            } else {
                row[*j] + 0.0
            }
        };
        order.sort_by(|a, b| {
            let by_score = first(b).partial_cmp(&first(a)).expect("numbers");
            by_score.then((part(*a), *a).cmp(&(part(*b), *b)))
        });
        let mut on = vec![0.0; PAGES * EACH];
        order.iter().take(MOST).for_each(|j| on[*j] = 1.0);
        assert_eq!(on.iter().sum::<f64>() as usize, MOST.min(*closed));
        truths.push(on);
    }
    let words = truths.iter().flat_map(|on| {
        let word = |page: &[f64]| -> f64 {
            let bits = page.iter().enumerate();
            bits.map(|(i, on)| on * 2f64.powi(i as i32)).sum()
        };
        on.chunks(EACH).map(word).collect::<Vec<f64>>()
    });
    let words: Vec<f64> = words.collect();
    // Chip `r` has row `r`, the parts one behind the other.
    let mut laid: Vec<usize> = (0..PAGES * EACH).collect();
    laid.sort_by_key(|j| (part(*j), *j));
    let own = |of: &dyn Fn(usize, usize) -> f64| -> OnChips {
        let chip = |r: usize| laid.iter().map(|j| of(r, *j)).collect();
        (0..PARTS).map(chip).collect()
    };
    let given = [
        own(&|r, j| score[r][j]),
        own(&|r, j| f64::from(u8::from(j < closed[r]))),
    ];
    let take = Taken {
        most: MOST as u64,
        parts: PARTS as u64,
    };
    let module = cut(1, (PAGES * EACH) as u64, take).expect("fits");
    let wanted = [words, truths.concat()].map(|all| vec![all; PARTS]);
    write_case("chosen-for-own-rows", &module, &given, &wanted, 0.0);
    let text = shown(&module);
    for (word, many) in [("all_reduce", 0), ("all_gather", 1), ("sort", 0)] {
        let word = format!("\"stablehlo.{word}\"");
        assert_eq!(text.matches(&word).count(), many, "{word}");
    }
}

/// **An entry that is no number goes before all others, to every row of its own request that may
/// read it and to no other**: so the row reads it and is none, and nobody goes on without it. The
/// index has such an entry by the code 7F alone; its scale is a number and says nothing. Two
/// requests, each with one as the packing of an entry leaves it: one number that is none among
/// zeros, and one among others, which the small scale of such an entry makes 7F too. From the index
/// to the words.
#[test]
fn an_entry_that_is_no_number_goes_to_its_own_request_alone() {
    const LISTED: usize = 16;
    const PAGES: usize = 2 * LISTED + 1;
    const HEADS: usize = 2;
    const WIDTH: usize = 4;
    const MOST: usize = 40;
    const SICK: [(usize, [u64; WIDTH]); 2] = [(40, [0, 0, 0x7F, 0]), (41, [0x7F, 0x7F, 0, 0x7F])];
    // Each chip's row: its request and how many entries are closed. Rows 4 and 5 do not see theirs.
    const ROWS: [(usize, usize); PARTS] = [
        (0, 512),
        (1, 512),
        (0, 300),
        (1, 100),
        (0, 37),
        (1, 37),
        (0, 0),
        (1, 511),
    ];
    let page = |text: usize, p: usize| 2 * p + 1 + text;
    let line = |text: usize, e: usize| page(text, e / EACH) * EACH + e % EACH;
    let mut codes: Vec<u64> = drawn(PAGES * EACH * WIDTH, 256, 3)
        .iter()
        .map(|c| (c & 0x80) | (24 + (c & 0x3F)))
        .collect();
    let mut scales: Vec<u64> = drawn(PAGES * EACH, 5, 5).iter().map(|e| 125 + e).collect();
    for (text, (entry, stored)) in SICK.into_iter().enumerate() {
        let at = line(text, entry);
        codes[at * WIDTH..][..WIDTH].copy_from_slice(&stored);
        scales[at] = 105;
    }
    let eighths = |n: usize, seed: u64| -> Vec<f64> {
        let all = drawn(n, 17, seed);
        all.iter().map(|x| (*x as f64 - 8.0) / 8.0).collect()
    };
    let query = eighths(PARTS * HEADS * WIDTH, 11);
    let weights = eighths(PARTS * HEADS, 13);
    let score = |r: usize, e: usize| -> Option<f64> {
        let at = line(ROWS[r].0, e);
        let scale = 2f64.powi(scales[at] as i32 - 127);
        let mut all = 0.0;
        for h in 0..HEADS {
            let mut dot = 0.0;
            for k in 0..WIDTH {
                dot += query[(r * HEADS + h) * WIDTH + k] * code(codes[at * WIDTH + k])? * scale;
            }
            all += dot.max(0.0) * weights[r * HEADS + h];
        }
        Some(all)
    };
    let part = |e: usize| e / EACH % PARTS;
    let mut words = vec![];
    for (r, (text, closed)) in ROWS.into_iter().enumerate() {
        let mut order: Vec<usize> = (0..closed).collect();
        let first = |e: &usize| score(r, *e).unwrap_or(f64::MAX) + 0.0;
        order.sort_by(|a, b| {
            let by_score = first(b).partial_cmp(&first(a)).expect("numbers");
            by_score.then((part(*a), *a).cmp(&(part(*b), *b)))
        });
        let sick = SICK[text].0;
        assert_eq!(order.first() == Some(&sick), sick < closed, "row {r}");
        let mut row = vec![0.0; LISTED];
        for e in order.iter().take(MOST) {
            row[e / EACH] += 2f64.powi((e % EACH) as i32);
        }
        words.extend(row);
    }

    let whole = |x: &[u64]| -> Vec<f64> { x.iter().map(|n| *n as f64).collect() };
    let [rows, pages, each, width, heads] = [PARTS, PAGES, EACH, WIDTH, HEADS].map(|n| n as u64);
    let lists: Vec<f64> = (0..2 * LISTED)
        .map(|at| page(at / LISTED, at % LISTED) as f64)
        .collect();
    let sizes = scales.iter().map(|n| 2f64.powi(*n as i32 - 127));
    let arrays = [
        given(Element::U8, &[pages, each, width], whole(&codes)),
        given(Element::F32, &[pages, each], sizes.collect::<Vec<_>>()),
        given(Element::I32, &[2, LISTED as u64], lists),
        given(Element::Bf16, &[rows, heads, width], query.clone()),
        given(Element::F32, &[rows, heads], weights.clone()),
        given(Element::I32, &[rows], ROWS.map(|r| r.0 as f64)),
        given(Element::I32, &[rows], ROWS.map(|r| r.1 as f64)),
    ];
    let mut b = builder(rows, &arrays);
    let index = SearchIndex {
        codes: Val(0),
        scales: Val(1),
        lists: Val(2),
        parts: rows,
    };
    let asked = SearchAsked {
        query: Val(3),
        weights: Val(4),
        text: Val(5),
        closed: Val(6),
    };
    let of = scored(&mut b, index, asked, rows).expect("scores");
    let many = entries_of_part(&mut b, of.seen).expect("a count");
    let list = b.concatenate(&[of.score, many], 1).expect("a list");
    let places = (LISTED / PARTS * EACH) as u64;
    let words_of = [rows, MOST as u64, 32, places];
    let made = choice_by_scores(&mut b, &words_of, rows, list).expect("a choice");
    let module = finish(b, vec![made]);
    let on_all = |x: Vec<f64>| -> OnChips { vec![x; PARTS] };
    let numbers: Vec<OnChips> = arrays.into_iter().map(|g| on_all(g.numbers)).collect();
    write_case("chosen-sick", &module, &numbers, &[on_all(words)], 0.0);
}

#[test]
fn what_does_not_fit_is_refused() {
    let take = |most, parts| Taken { most, parts };
    assert!(cut(2, 256, take(3, 8)).is_ok());
    assert!(cut(2, 256, take(0, 8)).is_err(), "nothing to take");
    assert!(cut(2, 264, take(3, 8)).is_err(), "no whole pages");
    assert!(cut(2, 288, take(3, 8)).is_err(), "parts of several lengths");
    assert!(
        cut(2, 256, take(3, 4)).is_err(),
        "parts that are not the chips"
    );
}

/// The whole search at the served sizes, for the compiler alone: 1,024 and 32 rows of texts of up
/// to 40,960 tokens, the best 512 entries of each.
#[test]
fn the_whole_search_has_a_text_at_the_served_sizes() {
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
        let of = scored(&mut b, index, asked, 32).expect("scores");
        let many = entries_of_part(&mut b, of.seen).expect("a count");
        let list = b.concatenate(&[of.score, many], 1).expect("a list");
        let words = choice_by_scores(&mut b, &[8, 512, 32, 1280], rows, list).expect("a choice");
        write_text(&format!("search-whole-{rows}"), &finish(b, vec![words]));
    }
}

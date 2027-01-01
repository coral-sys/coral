//! The reads against positions followed one by one, on a small step: a request with its first
//! position alone, one of six rows, one of two, and two rows of nobody. Every number of a pool is
//! another one, so a place taken wrongly is seen.
use super::*;
use crate::cases::{builder, finish, given, on_one_chip, write_text, Given};
use Element::{Bool, I32, U16, U32, U8};

/// The rows of a request, and how many positions it has behind the step.
const HELD: [(std::ops::Range<usize>, usize); 3] = [(0..1, 1), (1..7, 14), (7..9, 9)];
const ROWS: usize = 11;
/// Positions a page, pages of a request's list, and pages of the pool.
const PAGE: usize = 4;
const LISTED: usize = 4;
const POOL: usize = 12;
/// Numbers a position.
const WIDE: usize = 3;
/// The pages of each request, and -1 where a list has ended.
const LISTS: [[i32; LISTED]; 3] = [[7, -1, -1, -1], [2, 11, 0, 5], [9, 3, 8, -1]];
/// How many pages each request has given back, where a pool gives back.
const GONE: [usize; 3] = [0, 1, 0];

/// The lists as a pool has them that gave these pages back.
fn held_lists(gone: bool) -> Vec<i32> {
    let one = |(l, g): (&[i32; LISTED], &usize)| {
        let mut held = l[if gone { *g } else { 0 }..].to_vec();
        held.resize(LISTED, -1);
        held
    };
    LISTS.iter().zip(&GONE).flat_map(one).collect()
}

fn words(x: &[i32]) -> Vec<f64> {
    x.iter().copied().map(f64::from).collect()
}

fn tables() -> [Given; 3] {
    let starts: Vec<f64> = [0, 1, 7, 9].map(f64::from).to_vec();
    let lens: Vec<f64> = HELD.iter().map(|h| h.1 as f64).collect();
    [
        given(I32, &[4], starts),
        given(I32, &[3], lens),
        given(I32, &[3, LISTED as u64], words(&held_lists(false))),
    ]
}

/// The same of a pool that has given pages back: how many positions stand on those left, and these.
fn tables_of_a_window() -> [Given; 3] {
    let mut all = tables();
    let left = HELD.iter().zip(&GONE).map(|(h, g)| (h.1 - g * PAGE) as f64);
    all[1] = given(I32, &[3], left.collect::<Vec<_>>());
    all[2] = given(I32, &[3, LISTED as u64], words(&held_lists(true)));
    all
}

fn requests(v: &[Val]) -> Requests {
    let &[starts, lens, lists, ..] = v else {
        panic!("three tables")
    };
    Requests {
        starts,
        lens,
        lists,
    }
}

/// The request and the position of a row; none of a dead one.
fn stands(row: usize) -> Option<(usize, usize)> {
    let of = |(r, (rows, len)): (usize, &(std::ops::Range<usize>, usize))| {
        rows.contains(&row).then(|| (r, len + row - rows.end))
    };
    HELD.iter().enumerate().find_map(of)
}

/// The numbers of position `p` of request `r`.
fn kept(r: usize, p: usize, page: usize) -> Vec<f64> {
    let at = LISTS[r][p / page] as usize * page + p % page;
    (at * WIDE..(at + 1) * WIDE).map(|n| n as f64).collect()
}

fn pool(element: Element, shape: &[u64]) -> Given {
    let all = (POOL * PAGE * WIDE) as u64;
    assert_eq!(shape.iter().product::<u64>(), all);
    given(
        element,
        shape,
        (0..all).map(|n| n as f64).collect::<Vec<_>>(),
    )
}

fn truths(x: &[bool]) -> Vec<f64> {
    x.iter().map(|t| f64::from(u8::from(*t))).collect()
}

/// By places, for these rows: whether each is there, and its numbers. Of nobody's row nothing is
/// asked.
fn by_places(rows: &[Option<usize>], window: usize) -> [Vec<f64>; 2] {
    let (mut there, mut seen) = (vec![], vec![]);
    for row in rows {
        let at = row.and_then(stands);
        for p in 0..window {
            let place = at.map(|(r, own)| (r, (own + 1 + p).checked_sub(window)));
            there.push(place.map_or(f64::NAN, |(_, p)| f64::from(u8::from(p.is_some()))));
            seen.extend(match place {
                Some((r, Some(p))) => kept(r, p, PAGE),
                _ => vec![f64::NAN; WIDE],
            });
        }
    }
    [there, seen]
}

#[test]
fn the_last_positions_of_every_row_are_read() {
    let rows: Vec<Option<usize>> = (0..ROWS).map(Some).collect();
    let shape = [POOL as u64, PAGE as u64, WIDE as u64];
    // The windows of 6 and 3 are no whole number of pages. Behind a page given back a window of 3
    // is all there.
    for (name, window, element, gone) in [
        ("raw", 8, U32, false),
        ("part", 6, U16, false),
        ("itself", 1, U8, false),
        ("given-back", 3, U32, true),
    ] {
        let mut inputs = if gone {
            tables_of_a_window().to_vec()
        } else {
            tables().to_vec()
        };
        inputs.push(pool(element, &shape));
        let wanted = by_places(&rows, window);
        on_one_chip(
            &format!("read-places-{name}"),
            &inputs,
            &wanted,
            0.0,
            |b, v| {
                let of = requests(v);
                let at = stand(b, of, ROWS as u64)?;
                let places = last_places(b, of, at, (window as u64, PAGE as u64))?;
                let seen = at_lines(b, v[v.len() - 1], places.line, WIDE as u64)?;
                Ok(vec![places.there, seen])
            },
        );
    }
}

/// For a list of rows alone, such as those that close a block; -1 behind the last.
#[test]
fn the_last_positions_of_some_rows_are_read() {
    let which = [Some(0), Some(3), Some(6), Some(8), None];
    let mut inputs = tables().to_vec();
    inputs.push(pool(U32, &[POOL as u64, PAGE as u64, WIDE as u64]));
    let numbers: Vec<i32> = which.iter().map(|w| w.map_or(-1, |w| w as i32)).collect();
    inputs.push(given(I32, &[which.len() as u64], words(&numbers)));
    let wanted = by_places(&which, 8);
    on_one_chip("read-places-listed", &inputs, &wanted, 0.0, |b, v| {
        let of = requests(v);
        let at = stand(b, of, ROWS as u64)?;
        let at = stand_at(b, at, v[4])?;
        let places = last_places(b, of, at, (8, PAGE as u64))?;
        Ok(vec![
            places.there,
            at_lines(b, v[3], places.line, WIDE as u64)?,
        ])
    });
}

/// Groups of `many` rows from these on, and which of their rows count: those of the first one's
/// request. An unused group has none.
fn groups(first: &[Option<usize>], many: usize) -> (Vec<i32>, Vec<bool>) {
    let (mut rows, mut counts) = (vec![], vec![]);
    for f in first {
        for i in 0..many {
            let row = (f.unwrap_or(0) + i).min(ROWS - 1);
            let of = |t| stands(t).map(|s| s.0);
            rows.push(row as i32);
            counts.push(f.is_some_and(|f| of(f).is_some() && of(row) == of(f)));
        }
    }
    (rows, counts)
}

/// What rows see of whole pages, and the numbers of the places that some row of the group sees.
fn by_pages(sees: &[Vec<Vec<bool>>], held: &[Vec<Option<Vec<f64>>>]) -> [Vec<f64>; 2] {
    let mut numbers = vec![];
    for (sees, held) in sees.iter().zip(held) {
        for (k, held) in held.iter().enumerate() {
            let seen = sees.iter().any(|row| row[k]);
            assert!(!seen || held.is_some(), "a place that is seen is one");
            numbers.extend(match held {
                Some(n) if seen => n.clone(),
                _ => vec![f64::NAN; WIDE],
            });
        }
    }
    [truths(&sees.concat().concat()), numbers]
}

#[test]
fn rows_of_one_request_read_their_pages_together() {
    let used = [Some(1), Some(5), Some(7), None];
    let each: Vec<Option<usize>> = (0..9).map(Some).collect();
    let one = [POOL as u64, PAGE as u64, WIDE as u64];
    // Two positions in a line of the array.
    let two = [POOL as u64, 2, 2 * WIDE as u64];
    for (name, first, many, window, shape, gone) in [
        ("groups", &used[..], 4, 6, one, false),
        // Each row for itself: every place of a page may be the row's.
        ("alone", &each[..], 1, 4, two, false),
        ("across", &used[..], 4, 1, two, false),
        ("given-back", &used[..], 4, 3, one, true),
    ] {
        let (rows, counts) = groups(first, many);
        // From anywhere in a page on.
        let pages = (window + many - 1 + PAGE - 1).div_ceil(PAGE);
        let (mut sees, mut held) = (vec![], vec![]);
        for (g, f) in first.iter().enumerate() {
            let (r, own) = f.and_then(stands).unwrap_or((0, 0));
            let from = (own + 1).saturating_sub(window) / PAGE;
            let place = |k: usize| from * PAGE + k;
            let one = |i: usize| -> Vec<bool> {
                let at = g * many + i;
                let own = stands(rows[at] as usize).map(|s| s.1);
                let read = |p: usize| own.is_some_and(|o| p <= o && o < p + window);
                (0..pages * PAGE)
                    .map(|k| counts[at] && read(place(k)))
                    .collect()
            };
            sees.push((0..many).map(one).collect::<Vec<_>>());
            let number = |k| (place(k) < HELD[r].1).then(|| kept(r, place(k), PAGE));
            held.push((0..pages * PAGE).map(number).collect());
        }
        let laid = [first.len() as u64, many as u64];
        let mut inputs = if gone {
            tables_of_a_window().to_vec()
        } else {
            tables().to_vec()
        };
        inputs.push(pool(U8, &shape));
        inputs.push(given(I32, &laid, words(&rows)));
        inputs.push(given(Bool, &laid, truths(&counts)));
        let wanted = by_pages(&sees, &held);
        on_one_chip(
            &format!("read-pages-{name}"),
            &inputs,
            &wanted,
            0.0,
            |b, v| {
                let of = requests(v);
                let all = stand(b, of, ROWS as u64)?;
                let rows = stand_at(b, all, v[4])?;
                let line = b.slice(v[4], 1, 0, 1)?;
                let line = b.reshape(line, &laid[..1])?;
                let head = stand_at(b, all, line)?;
                let sizes = (window as u64, PAGE as u64);
                let reach = pages_in_reach(b, of, head, (rows.own, v[5]), sizes)?;
                assert_eq!(b.shape(reach.pages)[1], pages as u64, "{name}: pages");
                let seen = whole_pages(b, v[3], reach.pages, (PAGE as u64, WIDE as u64))?;
                Ok(vec![reach.sees, seen])
            },
        );
    }
}

/// Two entries a page. A row sees those that are closed, which no other row of its group need see.
#[test]
fn closed_entries_are_read_by_whole_pages() {
    let each = 2;
    let first = [Some(1), Some(7), None];
    let (rows, counts) = groups(&first, 3);
    let closed: Vec<i32> = rows
        .iter()
        .map(|t| stands(*t as usize).map_or(0, |s| (s.1 as i32 + 1) / 2))
        .collect();
    let of = [1, 2, 0];
    for (name, from, to) in [("first", 0, 2), ("next", 2, 4)] {
        let (mut sees, mut held) = (vec![], vec![]);
        for (g, r) in of.iter().enumerate() {
            let entry = |k| from * each + k;
            let one = |i: usize| -> Vec<bool> {
                let at = g * 3 + i;
                (0..(to - from) * each)
                    .map(|k| counts[at] && entry(k) < closed[at] as usize)
                    .collect()
            };
            sees.push((0..3).map(one).collect::<Vec<_>>());
            let number = |k| (LISTS[*r][entry(k) / each] >= 0).then(|| kept(*r, entry(k), each));
            held.push((0..(to - from) * each).map(number).collect());
        }
        let mut inputs = tables().to_vec();
        inputs.push(pool(U8, &[2 * POOL as u64, each as u64, WIDE as u64]));
        inputs.push(given(I32, &[3, 3], words(&closed)));
        inputs.push(given(Bool, &[3, 3], truths(&counts)));
        inputs.push(given(I32, &[3], words(&of.map(|r| r as i32))));
        let wanted = by_pages(&sees, &held);
        on_one_chip(
            &format!("read-entries-{name}"),
            &inputs,
            &wanted,
            0.0,
            |b, v| {
                let sizes = (from as u64, to as u64, each as u64);
                let reach = entries_in_reach(b, requests(v), v[6], (v[4], v[5]), sizes)?;
                let seen = whole_pages(b, v[3], reach.pages, (each as u64, WIDE as u64))?;
                Ok(vec![reach.sees, seen])
            },
        );
    }
}

#[test]
fn a_pool_that_does_not_fit_is_refused() {
    let refused = |element, shape: &[u64], wide| {
        let mut b = builder(
            1,
            &[
                given(element, shape, vec![]),
                given(I32, &[2, 3], vec![0.0; 6]),
            ],
        );
        let lines = at_lines(&mut b, Val(0), Val(1), wide).is_err();
        lines && whole_pages(&mut b, Val(0), Val(1), (4, wide)).is_err()
    };
    assert!(!refused(U8, &[2, 4, 3], 3));
    assert!(refused(Element::F32, &[2, 4, 3], 3), "floats");
    assert!(refused(U8, &[2, 4, 3], 5), "no whole positions");
    assert!(refused(U8, &[2, 4, 3], 0), "no numbers");
    // Two positions in a line are read by whole pages alone.
    let two = given(U16, &[2, 2, 6], vec![]);
    let mut b = builder(1, &[two, given(I32, &[2, 3], vec![0.0; 6])]);
    assert!(at_lines(&mut b, Val(0), Val(1), 3).is_err());
    assert!(whole_pages(&mut b, Val(0), Val(1), (4, 3)).is_ok());
    // Lists so long that a position on their last page is no i32.
    let many = [
        given(I32, &[2, 1 << 25], vec![]),
        given(I32, &[2, 1], vec![]),
    ];
    let counts = given(Bool, &[2, 1], vec![]);
    let mut b = builder(1, &[many[0].clone(), many[1].clone(), counts]);
    let of = Requests {
        starts: Val(1),
        lens: Val(1),
        lists: Val(0),
    };
    let first = b.reshape(Val(1), &[2]).expect("two rows");
    let first = Stand {
        request: first,
        own: first,
    };
    assert!(pages_in_reach(&mut b, of, first, (Val(1), Val(2)), (8, 128)).is_err());
    assert!(pages_in_reach(&mut b, of, first, (Val(1), Val(2)), (8, 32)).is_ok());
}

/// The reads at V4's own sizes, for the compiler of the real chips: the raw rows of the closing
/// ones by places, and the window by whole pages.
#[test]
fn the_reads_at_the_published_sizes() {
    let (requests_, listed) = (32, 1024);
    let table = |shape: &[u64]| given(I32, shape, vec![]);
    let tables = [
        table(&[requests_ + 1]),
        table(&[requests_]),
        table(&[requests_, listed]),
    ];
    // Rows, closing rows, their window, the numbers of a raw row, pages of its pool.
    for (rows, closing, window, wide) in [
        (32, 32, 8, 2560),
        (1024, 288, 8, 2560),
        (1024, 40, 128, 1024),
    ] {
        let mut inputs = tables.to_vec();
        inputs.push(given(U32, &[160, 128, wide], vec![]));
        inputs.push(table(&[closing]));
        let mut b = builder(1, &inputs);
        let of = requests(&[Val(0), Val(1), Val(2)]);
        let read = |b: &mut ModuleBuilder| {
            let at = stand(b, of, rows)?;
            let at = stand_at(b, at, Val(4))?;
            let places = last_places(b, of, at, (window, 128))?;
            Ok::<_, EmitError>(vec![places.there, at_lines(b, Val(3), places.line, wide)?])
        };
        let made = read(&mut b).expect("a text");
        write_text(
            &format!("size-read-places-{rows}-{window}"),
            &finish(b, made),
        );
    }
    // The window's coded rows and its turned numbers, two positions a line; and entries, 32 a page,
    // read as a window of 128 of them.
    for (name, rows, groups, many, element, pool, each, wide) in [
        ("32", 32, 32, 1, U8, [3200, 128, 512], 128, 512),
        ("1024", 1024, 6, 256, U8, [3200, 128, 512], 128, 512),
        ("turned-32", 32, 32, 1, U16, [3200, 64, 128], 128, 64),
        ("turned-1024", 1024, 6, 256, U16, [3200, 64, 128], 128, 64),
        ("entries-32", 32, 32, 1, U8, [6400, 32, 512], 32, 512),
        ("entries-turned-32", 32, 32, 1, U16, [6400, 16, 128], 32, 64),
    ] {
        let mut inputs = tables.to_vec();
        inputs.push(given(element, &pool, vec![]));
        inputs.push(table(&[groups, many]));
        inputs.push(given(Bool, &[groups, many], vec![]));
        let mut b = builder(1, &inputs);
        let of = requests(&[Val(0), Val(1), Val(2)]);
        let read = |b: &mut ModuleBuilder| {
            let all = stand(b, of, rows)?;
            let own = stand_at(b, all, Val(4))?.own;
            let line = b.slice(Val(4), 1, 0, 1)?;
            let line = b.reshape(line, &[groups])?;
            let head = stand_at(b, all, line)?;
            let reach = pages_in_reach(b, of, head, (own, Val(5)), (128, each))?;
            Ok::<_, EmitError>(vec![
                reach.sees,
                whole_pages(b, Val(3), reach.pages, (each, wide))?,
            ])
        };
        let made = read(&mut b).expect("a text");
        write_text(&format!("size-read-pages-{name}"), &finish(b, made));
    }
}

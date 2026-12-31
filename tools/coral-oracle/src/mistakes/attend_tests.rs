use super::super::{Items, Operands};
use super::{every, first_copy, first_tiles, not_rescaled, page_exchanged, parts_not_weighted};
use super::{softmax, Window, MISTAKES, PREFIX, UNIFIED};
use crate::oracle::{node, Members, Op, Term};

const HEADS: usize = 4;
const KV: usize = 2;
const DIM: usize = 4;
const WORDS: [u64; 8] = [1, HEADS as u64, KV as u64, DIM as u64, 1, 0, 0, 0];

/// `n` numbers in `[-1, 1)`, other ones for another `seed`.
fn numbers(seed: u64, n: usize) -> Vec<f64> {
    let one = |i: usize| {
        let h = (seed << 32 | i as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 29)) >> 44) as f64 / (1u64 << 19) as f64 - 1.0
    };
    (0..n).map(one).collect()
}

/// The bytes of some requests: a query a row, and a key and a value a position.
struct Request {
    q: Vec<Vec<f64>>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

/// `rows` rows at the end of `keys` positions.
fn request(seed: u64, rows: usize, keys: usize) -> Request {
    let of = |what: u64, n: usize, len: usize| {
        (0..n)
            .map(|i| numbers(seed << 20 | what << 16 | i as u64, len))
            .collect()
    };
    Request {
        q: of(0, rows, HEADS * DIM),
        k: of(1, keys, KV * DIM),
        v: of(2, keys, KV * DIM),
    }
}

fn members(of: &[Vec<f64>]) -> Members<'_> {
    Members(
        of.iter()
            .map(|x| Term {
                values: x,
                bounds: &[],
            })
            .collect(),
    )
}

/// Every row's operands: row `i` of a request sees all but the later rows' positions.
fn items(all: &[Request]) -> Vec<Operands<'_>> {
    let of = |r: &'_ Request| -> Vec<(usize, usize)> {
        (0..r.q.len())
            .map(|i| (i, r.k.len() - r.q.len() + i + 1))
            .collect()
    };
    all.iter()
        .flat_map(|r| {
            of(r).into_iter().map(move |(i, n)| {
                Operands(vec![
                    members(&r.q[i..=i]),
                    members(&r.k[..n]),
                    members(&r.v[..n]),
                ])
            })
        })
        .collect()
}

/// `m` without the members that `out` names.
fn without<'a>(m: &Members<'a>, out: impl Fn(usize) -> bool) -> Members<'a> {
    Members(
        m.0.iter()
            .enumerate()
            .filter(|(t, _)| !out(*t))
            .map(|(_, x)| *x)
            .collect(),
    )
}

/// Item `at` of `all`, every item judged.
fn asked<'a>(all: &'a [Operands<'a>], at: usize) -> Items<'a> {
    const NUMBERS: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    Items::new(all, &NUMBERS[..all.len()], at, &[]).expect("an item")
}

/// Mistake `name` in a kernel with tiles of 16 keys and four parts.
fn wrong(name: &str, all: &[Operands<'_>], at: usize) -> Result<Vec<f64>, String> {
    let every = every::<16, 4>();
    let m = every
        .iter()
        .find(|m| m.name == name)
        .expect("a mistake of the table");
    (m.wrong)(&WORDS, &asked(all, at))
}

fn right(operands: &[Members<'_>]) -> Vec<f64> {
    let (op, _) = Op::from_attributes("coral/attention", &WORDS).expect("the words");
    node(&op, operands).expect("the oracle").values
}

fn far(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The function that every mistake changes gives the oracle's values when nothing is changed.
#[test]
fn the_unchanged_attention_is_the_oracles() {
    for keys in [1, 5, 16, 17, 90] {
        let all = [request(3, 1, keys)];
        let all = items(&all);
        let w = Window::of(&WORDS, &all[0].0).expect("a window");
        let got = w.weighed(&softmax).expect("an attention");
        assert!(far(&got, &right(&all[0].0)) < 1e-12, "{keys} keys");
    }
}

/// Every mistake of every path changes the answer, in a window of 300 keys beside another request;
/// and the one that needs parts says that a kernel without them cannot show it.
#[test]
fn each_mistake_changes_the_answer_or_says_why_it_cannot() {
    let all = [request(1, 1, 300), request(2, 1, 40)];
    let all = items(&all);
    let want = right(&all[0].0);
    let paths = [
        (every::<16, 4>().to_vec(), 0),
        (every::<32, UNIFIED>().to_vec(), 1),
        (every::<32, PREFIX>().to_vec(), 1),
    ];
    for (list, unshown) in paths {
        let mut said = Vec::new();
        for m in &list {
            match (m.wrong)(&WORDS, &asked(&all, 0)) {
                Ok(got) => assert!(far(&got, &want) > 1e-4, "{}: {}", m.name, far(&got, &want)),
                Err(why) => said.push(format!("{}: {why}", m.name)),
            }
        }
        assert_eq!(said.len(), unshown, "{said:?}");
        assert!(said.iter().all(|s| s.starts_with("next-position-seen")
            || s.starts_with("parts-joined-without-weights")));
        let mut names: Vec<&str> = list.iter().map(|m| m.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), list.len(), "a name for each");
    }
    assert!(MISTAKES.len() <= 8, "a list stays short");
}

/// Every mistake of an attention with a scale of its own changes the answer behind a window;
/// without one, those of the window say so.
#[test]
fn each_mistake_of_a_scaled_attention_shows() {
    use super::super::attention_scaled::{MISTAKES as SCALED, MORE};
    let all = [request(1, 1, 60), request(2, 1, 40)];
    let all = items(&all);
    for (mask, window, unshown) in [(2, 20, 0), (1, 0, 3)] {
        let words = [
            1,
            HEADS as u64,
            KV as u64,
            DIM as u64,
            mask,
            window,
            0,
            0,
            9,
        ];
        let (op, _) = Op::from_attributes("coral/attention-scaled", &words).expect("the words");
        let want = node(&op, &all[0].0).expect("the oracle").values;
        let mut said = Vec::new();
        for m in SCALED.iter().chain(MORE) {
            match (m.wrong)(
                &words,
                &Items::new(&all, &[0, 1], 0, &want).expect("an item"),
            ) {
                Ok(got) => assert!(far(&got, &want) > 1e-4, "{}: {}", m.name, far(&got, &want)),
                Err(why) => said.push(format!("{}: {why}", m.name)),
            }
        }
        assert_eq!(said.len(), unshown, "{said:?}");
        assert!(said.iter().all(|s| s.starts_with("window-")), "{said:?}");
    }
}

/// The keys that the first copy of the arithmetic takes: every tile but the last of its part; for a
/// prompt's kernel, the groups of four tiles before the piece's own keys.
#[test]
fn the_first_copy_takes_every_tile_but_a_loops_last() {
    let runs = |first: Result<Vec<bool>, String>| -> Vec<(usize, usize)> {
        let first = first.expect("a first copy");
        let starts = (0..first.len()).filter(|&t| first[t] && (t == 0 || !first[t - 1]));
        starts
            .map(|t| (t, t + first[t..].iter().take_while(|x| **x).count()))
            .collect()
    };
    let one = |keys| [request(5, 1, keys)];
    let (long, short) = (one(90), one(32));
    let (long, short) = (items(&long), items(&short));
    let at = |all| asked(all, 0);
    // Parts of two tiles of 16: the third one has its second tile cut off at 90.
    assert_eq!(
        runs(first_copy::<16, 4>(&WORDS, &at(&long))),
        [(0, 16), (32, 48), (64, 80)]
    );
    assert_eq!(
        runs(first_copy::<32, UNIFIED>(&WORDS, &at(&long))),
        [(0, 64)]
    );
    assert!(first_copy::<32, UNIFIED>(&WORDS, &at(&short))
        .expect_err("one tile")
        .contains("last one"));
    assert!(first_copy::<16, 6>(&WORDS, &at(&long))
        .expect_err("a tile a part")
        .contains("last one"));
    // Three rows after 200 keys: seven tiles before them, four in a group. The last row sees them
    // all.
    let prompt = [request(6, 3, 203)];
    let prompt = items(&prompt);
    let last = asked(&prompt, 2);
    assert_eq!(runs(first_copy::<32, PREFIX>(&WORDS, &last)), [(0, 128)]);
    assert!(first_copy::<32, PREFIX>(&WORDS, &at(&long))
        .expect_err("89 keys before")
        .contains("last one"));
}

/// Another scale in the first copy alone is neither the right answer nor another scale everywhere,
/// and is the latter's in no tile but the last: with the right scale there it stays the oracle's
/// when the first copy's is right too.
#[test]
fn a_scale_wrong_in_the_first_copy_leaves_the_last_tile_right() {
    let all = [request(5, 1, 90)];
    let all = items(&all);
    let want = right(&all[0].0);
    let part = wrong("no-scale-in-the-first-tiles", &all, 0).expect("a first copy");
    let whole = wrong("no-scale", &all, 0).expect("a scale");
    assert!(far(&part, &want) > 1e-3 && far(&part, &whole) > 1e-3);
    // By hand: the scale 1 is the right one of a query twice as large (dim 4), so the first copy's
    // keys are twice as large.
    let doubled = |m: &Members<'_>, by: &[f64]| -> Vec<Vec<f64>> {
        m.0.iter()
            .zip(by)
            .map(|(x, by)| x.values.iter().map(|x| x * by).collect())
            .collect()
    };
    let by: Vec<f64> = (0..90)
        .map(|t| if t % 32 < 16 && t < 80 { 2.0 } else { 1.0 })
        .collect();
    let keys = doubled(&all[0].0[1], &by);
    assert!(
        far(
            &part,
            &right(&[all[0].0[0].clone(), members(&keys), all[0].0[2].clone()])
        ) < 1e-12
    );
    // In a window of one tile it is the only one.
    let short = [request(5, 1, 9)];
    let short = items(&short);
    let of = |name| wrong(name, &short, 0).expect("a tile");
    assert_eq!(of("no-scale-in-the-first-tiles"), of("no-scale"));
}

/// Four parts, each of two tiles, over 90 keys: the mistakes inside a part and between parts are
/// three different ones. With 6 parts each has one tile, so nothing can be lost inside a part.
#[test]
fn the_parts_of_a_split_pair_are_cut_in_whole_tiles() {
    let all = [request(5, 1, 90)];
    let all = items(&all);
    let (at, want) = (asked(&all, 0), right(&all[0].0));
    let first = first_tiles::<16, 4>(&WORDS, &at).expect("two tiles a part");
    // Keys 0..16, 32..48 and 64..80 are the first tiles.
    let keep = |m| without(m, |t| t % 32 >= 16);
    let kept = [all[0].0[0].clone(), keep(&all[0].0[1]), keep(&all[0].0[2])];
    assert!(far(&first, &right(&kept)) < 1e-12);
    let others = [
        not_rescaled::<16, 4>(&WORDS, &at),
        parts_not_weighted::<16, 4>(&WORDS, &at),
    ];
    assert!(others
        .into_iter()
        .chain([Ok(first)])
        .all(|got| far(&got.expect("two tiles a part"), &want) > 1e-3));
    assert!(first_tiles::<16, 6>(&WORDS, &at)
        .expect_err("a tile a part")
        .contains("last one"));
    assert!(not_rescaled::<16, 6>(&WORDS, &at)
        .expect_err("a tile a part")
        .contains("second tile"));
    assert!(parts_not_weighted::<16, UNIFIED>(&WORDS, &at)
        .expect_err("one part")
        .contains("one part"));
}

/// Two rows of one request: the first sees the second's position, which is the second row's own
/// window with the first's query. Beside another request a row sees that one's newest key.
#[test]
fn the_next_rows_key_is_the_position_after_or_another_requests() {
    let all = [request(7, 2, 20), request(8, 1, 21)];
    let all = items(&all);
    let got = wrong("next-rows-key-seen", &all, 0).expect("a later row");
    let longer = [
        all[0].0[0].clone(),
        all[1].0[1].clone(),
        all[1].0[2].clone(),
    ];
    assert!(far(&got, &right(&longer)) < 1e-12);
    let got = wrong("next-rows-key-seen", &all, 1).expect("another request");
    let with = |i: usize| {
        Members(
            all[1].0[i]
                .0
                .iter()
                .chain(all[2].0[i].0.last())
                .copied()
                .collect(),
        )
    };
    assert!(far(&got, &right(&[all[1].0[0].clone(), with(1), with(2)])) < 1e-12);
    assert!(wrong("next-rows-key-seen", &all[..1], 0)
        .expect_err("one row")
        .contains("no other row"));
}

/// Keys left out are the ones the name says, and a window that would keep none cannot show the
/// mistake.
#[test]
fn a_left_out_key_is_the_one_named() {
    let all = [request(9, 1, 40)];
    let all = items(&all);
    let but = |out: std::ops::Range<usize>| {
        let of = |m| without(m, |t| out.contains(&t));
        right(&[all[0].0[0].clone(), of(&all[0].0[1]), of(&all[0].0[2])])
    };
    for (name, out) in [
        ("first-key-left-out", 0..1),
        ("own-position-left-out", 39..40),
        ("middle-tile-left-out", 16..32),
        ("last-tile-left-out", 32..40),
    ] {
        assert!(
            far(&wrong(name, &all, 0).expect(name), &but(out)) < 1e-12,
            "{name}"
        );
    }
    let short = [request(9, 1, 1)];
    let short = items(&short);
    for name in [
        "own-position-left-out",
        "middle-tile-left-out",
        "last-tile-left-out",
    ] {
        assert!(wrong(name, &short, 0)
            .expect_err(name)
            .contains("keeps none"));
    }
}

/// A page read at another's place: the one before it, the one after for the first, and the next
/// request's in a window of one page.
#[test]
fn an_exchanged_page_takes_another_pages_keys_and_values() {
    let all = [request(11, 1, 40), request(12, 1, 9), request(13, 1, 12)];
    let all = items(&all);
    let with = |at: usize, place: std::ops::Range<usize>, from: usize, of: usize| {
        let swap = |i: usize| {
            let mut own = all[at].0[i].0.clone();
            for (n, t) in place
                .clone()
                .enumerate()
                .filter(|(n, _)| from + n < all[of].0[i].0.len())
            {
                own[t] = all[of].0[i].0[from + n];
            }
            Members(own)
        };
        right(&[all[at].0[0].clone(), swap(1), swap(2)])
    };
    let items = |at| asked(&all, at);
    assert!(
        far(
            &wrong("middle-page-exchanged", &all, 0).expect("three pages"),
            &with(0, 16..32, 0, 0)
        ) < 1e-12
    );
    assert!(
        far(
            &page_exchanged(&WORDS, &items(0), (0, 1)).expect("the first"),
            &with(0, 0..16, 16, 0)
        ) < 1e-12
    );
    assert!(
        far(
            &page_exchanged(&WORDS, &items(1), (1, 2)).expect("one page"),
            &with(1, 0..9, 0, 2)
        ) < 1e-12
    );
}

/// The loud head and the quiet one are found by their largest number, a head of zeros is neither,
/// and only the one found is changed. Where no head has a number the row cannot show it.
#[test]
fn one_head_is_larger_and_the_others_are_right() {
    let all = [request(15, 1, 20)];
    let all = items(&all);
    let of = |name: &str, right: &[f64]| {
        let m = MISTAKES.iter().find(|m| m.name == name).expect("a mistake");
        (m.wrong)(&WORDS, &Items::new(&all, &[0], 0, right).expect("an item"))
    };
    let (mut want, by) = ([0.0; HEADS * DIM], |x: f64| x * 1.05);
    (want[1], want[DIM + 2], want[3 * DIM], want[3 * DIM + 1]) = (2.0, -8.0, 0.5, 0.25);
    let mut loud = want;
    loud[DIM + 2] = by(-8.0);
    assert_eq!(
        of("loudest-head-a-twentieth-larger", &want).expect("a head"),
        loud
    );
    let mut quiet = want;
    (quiet[3 * DIM], quiet[3 * DIM + 1]) = (by(0.5), by(0.25));
    assert_eq!(
        of("quietest-head-a-twentieth-larger", &want).expect("a head"),
        quiet
    );
    assert_eq!(
        of("quietest-head-a-twentieth-larger", &[0.0; 16]),
        Err("every head's result is 0".into())
    );
    assert!(
        of("loudest-head-a-twentieth-larger", &want[1..]).is_err_and(|e| e.contains("15 numbers"))
    );
}

/// Heads: the two exchanged are 0 and 1; and a key head of its own a query head is not the head of
/// its group.
#[test]
fn heads_are_exchanged_and_key_heads_ungrouped() {
    let all = [request(15, 1, 20)];
    let all = items(&all);
    let want = right(&all[0].0);
    let got = wrong("two-heads-exchanged", &all, 0).expect("heads");
    let swapped = [&want[DIM..2 * DIM], &want[..DIM], &want[2 * DIM..]].concat();
    assert!(far(&got, &swapped) < 1e-12);
    let got = wrong("key-heads-not-shared-in-groups", &all, 0).expect("heads");
    // Heads 0 and 3 read key heads 0 and 1 either way.
    assert!(
        far(&got[..DIM], &want[..DIM]) < 1e-12 && far(&got[3 * DIM..], &want[3 * DIM..]) < 1e-12
    );
    assert!(far(&got[DIM..2 * DIM], &want[DIM..2 * DIM]) > 1e-3);
}

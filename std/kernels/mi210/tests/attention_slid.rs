//! **The windowed attention for tables whose old pages have left**: what its contracts ask of a
//! step and what they let the kernel read, on a step where a page that one request gave back is
//! another's now. `catalog/h5376.rs` and `catalog/picture.rs` serve them.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::paged::{PAGES, REQUESTS, ROWS, SLOTS};
use common::step::Step;
use coral_kernel_mi210::binaries::code::{
    UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32, UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32_M128,
    VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_ROWS_R32,
};
use coral_kernel_mi210::catalog::blocks::blocks;
use coral_kernel_mi210::contracts::paged::attention::{split_kv, uattn};
use coral_kernel_mi210::contracts::paged::attention_slid::{
    split_kv_rows_slid, split_kv_slid, uattn_slid,
};
use coral_kernel_mi210::pools::{pages_in_range32, HEADS_16_8, MOST_PAGES};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::*;
use std::collections::{BTreeMap, BTreeSet};

const WINDOW: i64 = 1024;
const PAGE: i64 = 16;
/// The entries of a request's row of the table.
const WIDTH: usize = HEADS_16_8.TABLE_ROW;

/// A contract with the numbers of its buffers by their names, its masked cells and its operation.
struct Text {
    contract: ContractWire,
    names: BTreeMap<u64, &'static str>,
    masked: Vec<ViewWire>,
    op: String,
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
            masked: row.masked().expect("its masked cells"),
            op: format!("{:?}", row.ops().expect("its operation")),
        }
    }};
}

fn whole() -> Text {
    text!(uattn_slid::variant(
        0,
        ROWS,
        16,
        REQUESTS,
        4,
        PAGES,
        pages_in_range32(&HEADS_16_8),
        SLOTS
    ))
}

/// [`whole`] in the build with 128 rows a block, 64 places of one request, at `rows` rows.
fn wide_at(rows: usize) -> Text {
    text!(uattn_slid::variant(
        2,
        ROWS,
        rows,
        REQUESTS,
        4,
        PAGES,
        pages_in_range32(&HEADS_16_8),
        SLOTS
    ))
}

fn wide() -> Text {
    wide_at(16)
}

fn pair() -> Text {
    text!(split_kv_slid::variant(
        0,
        ROWS,
        4,
        REQUESTS,
        PAGES,
        pages_in_range32(&HEADS_16_8),
        SLOTS
    ))
}

/// The pair for several rows a request.
fn pair_of_rows() -> Text {
    text!(split_kv_rows_slid::variant(
        0,
        ROWS,
        16,
        REQUESTS,
        4,
        PAGES,
        pages_in_range32(&HEADS_16_8),
        SLOTS
    ))
}

/// The words of a step that a request's rows say.
#[derive(Clone)]
struct Words {
    /// The live requests, and the pages of the pool.
    requests: usize,
    pages: i64,
    table: Vec<i64>,
    starts: Vec<i64>,
    lens: Vec<i64>,
    first: Vec<i64>,
    listed: Vec<i64>,
    low: Vec<i64>,
}

impl Words {
    /// Request 0 has 1,070 positions, `own` of them rows of this step. Its first two pages have
    /// left: the first is page 3 of the pool, which request 1 has now, with 2 positions and one
    /// row.
    fn new(own: i64) -> Words {
        Words::of(1070, own)
    }

    /// [`Words::new`] with `len` positions for request 0.
    fn of(len: i64, own: i64) -> Words {
        let last = |t: i64| if t < own { len - own + t } else { 1 };
        let mut table = vec![0; 4 * WIDTH];
        for p in 2..=(len - 1) / PAGE {
            table[p as usize - 2] = page_of(0, p);
        }
        table[WIDTH] = page_of(1, 0);
        Words {
            requests: 2,
            pages: 90,
            table,
            starts: [vec![0, own], vec![own + 1; 15]].concat(),
            lens: [vec![len, 2], vec![0; 14]].concat(),
            first: [vec![2, 0], vec![0; 14]].concat(),
            listed: [vec![len - 2 * PAGE, 2], vec![0; 14]].concat(),
            low: (0..=own).map(|t| (last(t) + 1 - WINDOW).max(0)).collect(),
        }
    }

    /// Four requests as long as any may be, `own` rows of each in this step, and `first` pages of
    /// each gone: with as many gone as a row's window allows, each word that a fact bounds is at
    /// its largest somewhere.
    fn longest(own: [i64; 4], first: [i64; 4]) -> Words {
        let long = HEADS_16_8.MAX_LEN as i64;
        let mut starts = vec![0];
        starts.extend(own.iter().scan(0, |at, n| {
            *at += n;
            Some(*at)
        }));
        Words {
            requests: 4,
            pages: 6000,
            table: vec![5999; 4 * WIDTH],
            starts,
            lens: vec![long; 4],
            first: first.to_vec(),
            listed: first.iter().map(|f| long - PAGE * f).collect(),
            low: own
                .iter()
                .flat_map(|n| (1..=*n).map(move |i| long - n + i - WINDOW))
                .collect(),
        }
    }

    /// The request of row `t`, and its own position.
    fn own(&self, t: i64) -> (usize, i64) {
        let r = usize::from(t >= self.starts[1]);
        (r, self.lens[r] - self.starts[r + 1] + t)
    }
}

/// The page of the pool that holds page `p` of a request: 3 was request 0's first and is request
/// 1's.
fn page_of(r: usize, p: i64) -> i64 {
    if r == 0 {
        assert!(p >= 2, "page {p} has left");
        80 - p
    } else {
        3
    }
}

impl Text {
    fn step(&self, w: &Words) -> Step {
        let words = |name: &str| match name {
            "table" => w.table.clone(),
            "starts" => w.starts.clone(),
            "lens" => w.lens.clone(),
            "first" => w.first.clone(),
            "listed" => w.listed.clone(),
            "low" => w.low.clone(),
            _ => vec![],
        };
        let live = w.starts[w.requests];
        Step {
            params: BTreeMap::from([
                (ROWS.0, live),
                (REQUESTS.0, w.requests as i64),
                (PAGES.0, w.pages),
                (SLOTS.0, 4),
            ]),
            words: self
                .names
                .iter()
                .map(|(b, name)| (*b, words(name)))
                .collect(),
        }
    }

    /// How many of its facts are false of the step.
    fn wrong(&self, w: &Words) -> usize {
        let step = self.step(w);
        let facts = self.contract.events.iter().flat_map(|e| &e.int_pre);
        facts.filter(|f| !step.holds(f)).count()
    }

    /// Each launch, a pointer by the name of its buffer. The lengths that the kernel takes are
    /// `lens` in the one contract and `listed` in the other.
    fn launches(&self) -> Vec<String> {
        let arg = |a: &ArgWire| match a {
            ArgWire::Ptr { buffer, offset } => {
                let name = self.names.get(&buffer.0).copied().unwrap_or("scratch");
                format!(
                    "{} + {offset:?}",
                    if name == "listed" { "lens" } else { name }
                )
            }
            other => format!("{other:?}"),
        };
        let launches = self.contract.events.iter().flat_map(|e| &e.launches);
        launches
            .map(|l| {
                format!(
                    "{:?} {:?} {:?}",
                    l.digest,
                    l.grid,
                    l.args.iter().map(arg).collect::<Vec<_>>()
                )
            })
            .collect()
    }
}

/// The kernels and what they are launched with are those of the contracts whose tables keep every
/// page, and so is the operation: only the words that the plan has to show differ.
#[test]
fn the_launches_and_the_operation_are_those_of_a_table_with_every_page() {
    let all = text!(uattn::variant(
        3, ROWS, 16, REQUESTS, 4, PAGES, MOST_PAGES, SLOTS
    ));
    let of_wide = |t: &Text| (t.op.clone(), format!("{:?}", t.contract.inputs));
    assert_eq!(of_wide(&wide()), of_wide(&whole()), "128 rows a block");
    let all_pair = text!(split_kv::variant(
        6,
        ROWS,
        4,
        REQUESTS,
        PAGES,
        MOST_PAGES,
        SLOTS,
        blocks(split_kv::LAUNCHES, 6, 4, 4)
    ));
    for (slid, all, launches) in [(whole(), all, 1), (pair(), all_pair, 2)] {
        assert_eq!(
            (slid.launches().len(), slid.launches()),
            (launches, all.launches())
        );
        assert_eq!(slid.op, all.op);
    }
}

#[test]
fn a_step_after_pages_have_left_holds_every_fact() {
    assert_eq!(whole().wrong(&Words::new(11)), 0);
    assert_eq!(wide().wrong(&Words::new(11)), 0);
    assert_eq!(pair_of_rows().wrong(&Words::new(11)), 0);
    assert_eq!(pair().wrong(&Words::new(1)), 0);
}

/// **Every word is at its largest in one step that holds every fact**, so one run on a card can
/// reach them all: a request that has every page, and one with as many pages gone as its window
/// allows. One page or one position more is refused.
#[test]
fn a_step_at_every_largest_word_holds_every_fact() {
    let most = (HEADS_16_8.MAX_LEN as i64 - WINDOW) / PAGE;
    assert_eq!(most, 8128);
    for (text, own) in [
        (whole(), [7, 7, 1, 1]),
        (wide(), [7, 7, 1, 1]),
        (pair_of_rows(), [7, 7, 1, 1]),
        (pair(), [1; 4]),
    ] {
        assert_eq!(text.wrong(&Words::longest(own, [0, 0, most, most])), 0);
        assert!(
            text.wrong(&Words::longest(own, [0, 0, most, most + 1])) > 0,
            "one page more"
        );
        let mut w = Words::longest(own, [0, 0, most, most]);
        *w.low.last_mut().expect("a row") += 1;
        assert!(text.wrong(&w) > 0, "one position more");
    }
}

/// What a plant does to the words.
type Plant = fn(&mut Words);

/// Planted: each word of the step off by a page or a position.
#[test]
fn a_wrong_word_is_refused() {
    let plants: [(&str, Plant); 9] = [
        ("a page more has left than its rows allow", |w| {
            (w.first[0], w.listed[0]) = (3, 1070 - 3 * PAGE)
        }),
        ("a page that left still counts", |w| w.first[0] = 1),
        ("the lengths count every position", |w| w.listed[0] = 1070),
        ("a length of one position more", |w| w.listed[0] += 1),
        ("a first page below 0", |w| {
            (w.first[1], w.listed[1]) = (-1, 2 + PAGE)
        }),
        ("a row that reads before its window", |w| w.low[0] -= 1),
        ("a row that leaves out a position of its window", |w| {
            w.low[0] += 1
        }),
        (
            "a row that leaves out a position though its request is short",
            |w| *w.low.last_mut().expect("a row") = 1,
        ),
        ("a row that reads before position 0", |w| {
            *w.low.last_mut().expect("a row") = -1
        }),
    ];
    for (text, own) in [
        (whole(), 11),
        (wide(), 11),
        (pair_of_rows(), 11),
        (pair(), 1),
    ] {
        for (what, plant) in plants {
            let mut w = Words::new(own);
            plant(&mut w);
            assert!(text.wrong(&w) > 0, "{what}, {own} rows");
        }
    }
    assert!(
        pair().wrong(&Words::new(2)) > 0,
        "the pair takes one row a request"
    );
}

/// Member `j` of a row is position `low + j` of its request, at that position's place in the pool,
/// and nowhere else. The page that request 0 gave back is in no port of its rows.
#[test]
fn a_member_is_its_position_on_a_page_that_the_request_still_has() {
    for (text, own) in [
        (whole(), 11),
        (wide(), 11),
        (pair_of_rows(), 11),
        (pair(), 1),
    ] {
        let w = Words::new(own);
        let step = text.step(&w);
        for t in 0..=own {
            let (r, last) = w.own(t);
            let low = w.low[t as usize];
            for (port, part) in text.contract.inputs[1..3]
                .iter()
                .zip([HEADS_16_8.K_AT, HEADS_16_8.V_AT])
            {
                assert_eq!(
                    step.value(&port.members, &[t, 0, 0, r as i64, 0, 0]),
                    last + 1 - low,
                    "row {t}"
                );
                for j in [0, 1, 7, 500, WINDOW - 2, WINDOW - 1] {
                    let there =
                        |at: &[i64]| port.view.guards.iter().all(|g| step.value(g, at) >= 0);
                    let points = (0..2).flat_map(|r| {
                        (0..70).flat_map(move |p| (0..PAGE).map(move |i| [t, j, 5, r, p, i]))
                    });
                    let cells: Vec<i64> = points
                        .filter(|at| there(at))
                        .map(|at| step.value(&port.view.cells[0].offset, &at))
                        .collect();
                    let position = low + j;
                    let row = |p: i64| {
                        page_of(r, p / PAGE) * HEADS_16_8.PAGE_BYTES as i64
                            + part as i64
                            + 2 * (p % PAGE * HEADS_16_8.KV as i64 + 5)
                    };
                    let want = if position <= last {
                        vec![row(position)]
                    } else {
                        vec![]
                    };
                    assert_eq!(cells, want, "row {t}, member {j}");
                }
            }
        }
    }
}

/// What the source says that the block of a row loads, in positions from the first page kept
/// (`compute_tile_loop_bounds` and the loop over the tiles, for a causal build with a window).
struct Loads {
    /// The entries of the table.
    entries: BTreeSet<i64>,
    /// The keys and values.
    cells: BTreeSet<i64>,
    /// The values that are not set to 0.
    kept: BTreeSet<i64>,
    /// The positions that have a weight for the row.
    seen: BTreeSet<i64>,
}

/// Row `q` of the `own` rows of a request with `listed` positions, in blocks of `block` rows and
/// tiles of `tile` positions.
fn loads(q: i64, own: i64, listed: i64, block: i64, tile: i64) -> Loads {
    let context = listed - own;
    let from = context + q / block * block;
    let most = (from + block).min(listed);
    let last_key = (from + block - 1).min(listed - 1);
    let start = (from - WINDOW + 1).div_euclid(tile).max(0);
    let end = (last_key / tile + 1).min((most + tile - 1) / tile);
    let tiles = start * tile..end * tile;
    let cells: BTreeSet<i64> = tiles.clone().filter(|i| *i < most).collect();
    Loads {
        entries: tiles.map(|i| i / PAGE).collect(),
        kept: cells
            .iter()
            .copied()
            .filter(|i| from - i < WINDOW)
            .collect(),
        seen: cells
            .iter()
            .copied()
            .filter(|i| *i <= context + q && context + q - i < WINDOW)
            .collect(),
        cells,
    }
}

/// A value that the kernel loads for a row, does not set to 0 and multiplies by 0 is among the
/// row's masked cells, and none of those is one of its members. All it loads is listed, so the page
/// that left is never among it; the entries of the table that it loads go one page past the last
/// one listed here, and stay in the request's row.
#[test]
fn what_the_kernel_loads_is_listed_and_what_it_multiplies_by_0_is_masked() {
    assert_eq!(pair().masked, vec![]);
    loads_are_listed(
        &whole(),
        &UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32,
        (8, 32),
        (1070, 11),
    );
    loads_are_listed(
        &pair_of_rows(),
        &VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_ROWS_R32,
        (8, 16),
        (1070, 11),
    );
    loads_are_listed(
        &wide(),
        &UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32_M128,
        (64, 32),
        (1070, 11),
    );
    // A whole block of 64 rows, and the first 36 of the next.
    loads_are_listed(
        &wide_at(128),
        &UATTN_BF16_QH16_KVH8_D128_P16_W1024_R32_M128,
        (64, 32),
        (1159, 100),
    );
}

/// `text` of build `b`, which has so many rows of a request in a block and positions in a tile, for
/// a request of `len` positions, `own` of them rows of the step.
fn loads_are_listed(text: &Text, b: &Binary, of: (i64, i64), (len, own): (i64, i64)) {
    let number = |name: &str| {
        b.consts
            .iter()
            .chain(b.tune)
            .find(|c| c.0 == name)
            .expect("a constant of the build")
            .1 as i64
    };
    let (block, tile) = (number("BLOCK_Q"), number("TILE_SIZE"));
    assert_eq!(((block, tile), WIDTH as i64 * PAGE % tile), (of, 0));
    let w = Words::of(len, own);
    let step = text.step(&w);
    let named = |view: &ViewWire, t: i64, r: usize| -> BTreeSet<i64> {
        let at = |i: i64| [t, i, 0, r as i64, i / PAGE, i % PAGE];
        (0..w.listed[r])
            .filter(|i| view.guards.iter().all(|g| step.value(g, &at(*i)) >= 0))
            .collect()
    };
    let (mut before, mut after) = (0, 0);
    for t in 0..=own {
        let (r, last) = w.own(t);
        let gone = w.first[r] * PAGE;
        let row = loads(
            t - w.starts[r],
            w.starts[r + 1] - w.starts[r],
            w.listed[r],
            block,
            tile,
        );
        let members: BTreeSet<i64> = (w.low[t as usize] - gone..=last - gone).collect();
        assert_eq!(row.seen, members, "row {t}");
        assert!(
            row.cells.iter().all(|i| (0..w.listed[r]).contains(i)),
            "row {t}"
        );
        assert!(
            row.entries.iter().all(|p| (0..WIDTH as i64).contains(p)),
            "row {t}"
        );
        let zero: BTreeSet<i64> = row.kept.difference(&row.seen).copied().collect();
        let masked: BTreeSet<i64> = text.masked.iter().flat_map(|v| named(v, t, r)).collect();
        assert!(zero.is_subset(&masked), "row {t}: {zero:?} in {masked:?}");
        assert!(masked.is_disjoint(&members), "row {t}");
        before += zero.iter().filter(|i| **i < last - gone).count();
        after += zero.iter().filter(|i| **i > last - gone).count();
        if t + 1 == own {
            let kept_pages = (w.listed[0] + PAGE - 1) / PAGE;
            // A tile of two pages reaches one entry further than the last page listed, one of a
            // page does not.
            assert_eq!(
                row.entries.contains(&kept_pages),
                tile > PAGE,
                "row {t}: the entry past the last page listed"
            );
        }
    }
    assert!(
        before > 0 && after > 0,
        "both kinds of masked cell are met: {before}, {after}"
    );
}

/// The pair takes one row a request, the first of its block: it multiplies no value by 0, and loads
/// none that is not listed.
#[test]
fn a_block_of_one_row_multiplies_no_value_by_0() {
    for listed in (1..80).chain(1000..1100) {
        let row = loads(0, 1, listed, 8, 32);
        assert_eq!(row.kept, row.seen, "{listed} positions");
        assert_eq!(
            row.seen,
            ((listed - WINDOW).max(0)..listed).collect(),
            "{listed} positions"
        );
        assert!(row.cells.iter().all(|i| *i < listed));
    }
}

/// The positions that the segments of the split pair cover for a request with `listed` positions
/// (`split_k_segment_layout`): all of them, or with `window` those of its last row's window, from a
/// tile's beginning on.
fn in_segments(listed: i64, tile: i64, window: bool) -> std::ops::Range<i64> {
    let base = if window {
        (listed - WINDOW).max(0) / tile
    } else {
        0
    };
    let tiles = (listed + tile - 1) / tile - base;
    let each = (tiles + 15) / 16;
    let segments = (tiles + each - 1) / each;
    base * tile..((base + segments * each) * tile).min(listed)
}

/// **Every row of a request finds its whole window in the segments of the build for several rows**,
/// for each number of rows and wherever the window begins in a tile. Planted: the build for one
/// row, whose segments are of the last row's window alone, leaves out positions of an earlier
/// row's.
#[test]
fn the_segments_hold_the_window_of_every_row() {
    let number = |b: &Binary, name: &str| {
        b.consts
            .iter()
            .chain(b.tune)
            .find(|c| c.0 == name)
            .expect("a constant")
            .1
    };
    let several = &VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_ROWS_R32;
    let one = &coral_kernel_mi210::binaries::code::VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024_R32;
    assert_eq!([several, one].map(|b| number(b, "WINDOW_SEGMENTS")), [0, 1]);
    let whole = |b: &Binary, listed: i64, own: i64| {
        let of = in_segments(
            listed,
            number(b, "TILE_SIZE") as i64,
            number(b, "WINDOW_SEGMENTS") == 1,
        );
        (0..own).all(|t| {
            let last = listed - own + t;
            of.start <= (last + 1 - WINDOW).max(0) && last < of.end
        })
    };
    let mut left_out = 0;
    for listed in (1..80).chain(1000..1200).chain(2080..2120) {
        assert!(whole(one, listed, 1), "{listed} positions, one row");
        for own in 1..=listed.min(48) {
            assert!(
                whole(several, listed, own),
                "{listed} positions, {own} rows"
            );
            left_out += usize::from(!whole(one, listed, own));
        }
    }
    assert!(
        left_out > 0,
        "no step in which the build for one row leaves a position out"
    );
}

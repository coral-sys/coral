//! DeepSeek-V4-Flash's attention for steps of prompts: its launches, the numbers of FlashMLA's
//! `SparseAttnFwdParams` and what the entries' count says, written here by hand from FlashMLA's
//! host code (`api/sparse_fwd.cpp`) and the kernels in front of it (`v4_unpack_pages.cu`,
//! `v4_four_places.cu`, `v4_four_chosen.cu`, `v4_unpack_rows.cu`).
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

use coral_kernel_h100::contracts::paged::prompt_attention::{
    prompt_chosen, prompt_chosen_at_once, prompt_entries,
};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use given::{given, Given};
use hand::ROWS;
use std::collections::BTreeSet;

/// The unpacked rows of the window: 128 pages of 128.
const WINDOW_ROWS: i64 = 128 * 128;

fn entries(rows: usize) -> Given {
    let p = ParamIxWire;
    given!(prompt_entries, 0, rows, p(1), 32, p(2), 9, p(3), 9, p(4)).expect("a contract")
}

/// The blocks of `rows` rows of 32 requests, four rows of one request a block.
fn blocks(rows: i64) -> i64 {
    rows / 4 + 32
}

fn chosen(rows: usize) -> Given {
    let p = ParamIxWire;
    if rows <= 1_024 {
        return given!(
            prompt_chosen_at_once,
            0,
            rows,
            p(1),
            32,
            p(2),
            9,
            p(3),
            9,
            p(4)
        )
        .expect("a contract");
    }
    given!(prompt_chosen, 0, rows, p(1), 32, p(2), 9, p(3), 9, p(4)).expect("a contract")
}

/// Launch `n` as its kernel, its blocks and what it waits for, and its slots as `name=what`.
fn launch(of: &Given, n: usize) -> (String, Vec<String>) {
    let line = &of.launches()[n];
    let (head, all) = line.split_once(": ").expect("a launch's slots");
    (
        head.to_string(),
        all.split(' ').map(str::to_string).collect(),
    )
}

fn has(of: &Given, n: usize, want: &[(&str, String)]) {
    let (head, have) = launch(of, n);
    for (name, what) in want {
        let w = format!("{name}={what}");
        assert!(have.contains(&w), "{head} has no `{w}`: {have:?}");
    }
}

fn n(v: i64) -> String {
    v.to_string()
}

/// The numbers of the attention's struct over the blocks of `piece` rows, `kept` unpacked rows and
/// a list of `columns`, in a step of `rows`: they are the same in all three contracts. The list has
/// a word more a block.
fn attends(of: &Given, at: usize, (piece, rows): (i64, i64), kept: i64, columns: i64) {
    let scale = 512f64.powf(-0.5);
    let bits = |x: f64| i64::from((x as f32).to_bits()).to_string();
    has(
        of,
        at,
        &[
            ("params.s_q", n(blocks(piece))),
            ("params.s_kv", n(kept)),
            ("params.h_q", n(4 * 16)),
            ("params.h_kv", n(1)),
            ("params.d_qk", n(512)),
            ("params.d_v", n(512)),
            ("params.topk", n(columns)),
            ("params.sm_scale", bits(scale)),
            (
                "params.sm_scale_div_log2",
                bits(scale * f64::from(std::f32::consts::LOG2_E)),
            ),
            ("params.q", "q".into()),
            ("params.kv", "kept".into()),
            ("params.indices", "list".into()),
            ("params.attn_sink", "sink".into()),
            ("params.topk_length", "counts".into()),
            // The rows of the two tensor maps stand where the kernel reads nothing.
            ("params.stride_q_s_q", n(rows)),
            ("tensor_map_q", "q".into()),
            ("tensor_map_o", "out".into()),
            ("params.stride_q_h_q", n(512)),
            ("params.stride_kv_s_kv", n(512)),
            ("params.stride_indices_s_q", n(columns + 1)),
            ("params.out", "out".into()),
            ("params.stride_out_s_q", n(64 * 512)),
            ("params.stride_out_h_q", n(512)),
            ("params.num_sm", n(132)),
        ],
    );
}

/// The pages of 32 texts of the longest length stand behind the window's rows, one entry a page.
#[test]
fn the_entries_stand_behind_the_window() {
    let (of, pages) = (entries(512), 32 * 4096);
    let heads: Vec<_> = (0..of.launches().len()).map(|n| launch(&of, n).0).collect();
    assert_eq!(heads.len(), 9, "{heads:?}");
    // The two that give each layer the tables, one block each.
    for (at, more) in [
        (7, [("low", "low"), ("listed", "listed")]),
        (8, [("starts", "starts"), ("lens", "lens")]),
    ] {
        assert!(
            heads[at].starts_with("v4_unpack_pages_i32 [1, 1, 1]"),
            "{}",
            heads[at]
        );
        has(&of, at, &more.map(|(name, what)| (name, what.to_string())));
    }
    assert!(
        heads[4].starts_with(&format!("v4_unpack_rows_bf16 [{}, 1, 1]", pages / 16)),
        "{}",
        heads[4]
    );
    // The window's pages, and their unpacking in each layer.
    has(
        &of,
        0,
        &[
            ("first", "first".into()),
            ("low", "low".into()),
            ("listed", "listed".into()),
        ],
    );
    has(
        &of,
        0,
        &[
            ("every", n(1)),
            ("each", n(128)),
            ("columns", n(128)),
            ("most", n(128)),
            ("requests", n(32)),
        ],
    );
    has(
        &of,
        2,
        &[
            ("closed", "closed".into()),
            ("every", n(128)),
            ("columns", n(4096)),
        ],
    );
    assert!(
        heads[3].starts_with(&format!("v4_four_places_i32 [{}, 1, 1]", blocks(512))),
        "{}",
        heads[3]
    );
    has(&of, 3, &[("window", n(128)), ("behind", n(WINDOW_ROWS))]);
    assert!(
        heads[5].starts_with(&format!("v4_unpack_rows_bf16 [{}, 1, 1]", WINDOW_ROWS / 16)),
        "{}",
        heads[5]
    );
    has(
        &of,
        5,
        &[
            ("pages", "taken".into()),
            ("rows", n(WINDOW_ROWS)),
            ("page_bytes", n(74_752)),
        ],
    );
    has(
        &of,
        1,
        &[("every", n(128)), ("each", n(1)), ("most", n(pages))],
    );
    // The window of four rows is 131 positions, and the whole in turns of 128 threads.
    has(
        &of,
        3,
        &[
            ("every", n(128)),
            ("rows_2", n(pages)),
            ("columns", n(4352)),
        ],
    );
    has(
        &of,
        4,
        &[
            ("pool", "pool_2".into()),
            ("closed", "closed".into()),
            ("pages", "taken_2".into()),
            ("behind", n(WINDOW_ROWS)),
        ],
    );
    attends(&of, 6, (512, 512), WINDOW_ROWS + pages, 4352);
}

/// The chosen entries stand behind the window's rows, with room for 512 of each of 1,024 rows, a
/// piece of the largest step. Where each request's begin is said once a step; the first launch of a
/// layer takes the choice and the count of closed blocks.
#[test]
fn the_chosen_entries_stand_behind_the_window() {
    for rows in [1_024, 2_048, 4_096] {
        let (of, places) = (chosen(rows), 1_024 * 512);
        let heads: Vec<_> = (0..of.launches().len()).map(|n| launch(&of, n).0).collect();
        let kernels: Vec<_> = heads
            .iter()
            .map(|h| h.split(" [").next().expect("a name"))
            .collect();
        let want = [
            "v4_unpack_pages_i32",
            "v4_index_rows_i32",
            "v4_unpacked_from_i32",
            "v4_unpack_chosen_bf16",
        ];
        let behind = [
            "v4_unpack_rows_bf16",
            "v4_four_chosen_i32",
            "flashmla_v4_prompt_four",
            "v4_unpack_pages_i32",
        ];
        // A step of 1,024 rows has room at once.
        let three_more = ["v4_unpack_chosen_bf16", "flashmla_v4_prompt_four"]
            .repeat(if rows == 1_024 { 0 } else { 3 });
        assert_eq!(
            kernels,
            [&want[..], &behind[..3], &three_more, &behind[3..]].concat()
        );
        assert!(
            heads[3].starts_with(&format!("v4_unpack_chosen_bf16 [{}, 1, 1]", places / 32)),
            "{}",
            heads[3]
        );
        has(
            &of,
            1,
            &[
                ("starts", "starts".into()),
                ("closed", "closed".into()),
                ("counts", "counts_2".into()),
                ("every", n(4)),
                ("columns", n(512)),
            ],
        );
        has(
            &of,
            2,
            &[
                ("starts", "starts".into()),
                ("closed", "closed".into()),
                ("from", "from_2".into()),
                ("columns", n(512)),
            ],
        );
        has(
            &of,
            3,
            &[
                ("pool", "pool_2".into()),
                ("table", "table_2".into()),
                ("choice", "choice".into()),
                ("from", "from_2".into()),
            ],
        );
        has(
            &of,
            3,
            &[
                ("rows", n(places)),
                ("each", n(32)),
                ("behind", n(WINDOW_ROWS)),
                ("columns", n(512)),
                ("table_row", n(4096)),
            ],
        );
        has(
            &of,
            5,
            &[
                ("from", "from".into()),
                ("from_2", "from_2".into()),
                ("closed", "closed".into()),
                ("counts", "counts_2".into()),
            ],
        );
        has(
            &of,
            5,
            &[
                ("window", n(128)),
                ("chosen", n(512)),
                ("behind", n(WINDOW_ROWS)),
                ("rows_2", n(places)),
            ],
        );
        let rows = rows as i64;
        attends(
            &of,
            6,
            (if rows == 1_024 { rows } else { rows / 4 }, rows),
            WINDOW_ROWS + places,
            2304,
        );
    }
}

/// **Four pieces, one behind the other**: each unpacks by its own row of words into the same
/// places, and attention over it goes by its own blocks of the list.
#[test]
fn a_piece_goes_over_its_own_rows() {
    let (rows, piece, places) = (2_048, 512, 1_024 * 512);
    let of = chosen(rows);
    let heads: Vec<_> = (0..of.launches().len()).map(|n| launch(&of, n).0).collect();
    let gather = format!("v4_unpack_chosen_bf16 [{}, 1, 1]", places / 32);
    let attend = format!("flashmla_v4_prompt_four [{}, 1, 1]", blocks(piece));
    // The first piece has the window's unpacking and the list between its two, which are of the
    // whole step.
    let (gathers, attends_at) = ([3, 7, 9, 11], [6, 8, 10, 12]);
    assert_eq!(heads.len(), 14, "{heads:?}");
    has(
        &of,
        2,
        &[
            ("piece", n(piece)),
            ("pieces", n(4)),
            ("places", n(places)),
            ("columns", n(512)),
        ],
    );
    assert!(
        heads[5].starts_with(&format!("v4_four_chosen_i32 [{}, 1, 1]", 4 * blocks(piece))),
        "{}",
        heads[5]
    );
    has(&of, 5, &[("piece_rows", n(piece)), ("rows_2", n(places))]);
    for k in 0..4 {
        let (g, a) = (gathers[k], attends_at[k]);
        assert!(
            heads[g].starts_with(&gather) && heads[a].starts_with(&attend),
            "{} and {}",
            heads[g],
            heads[a]
        );
        has(
            &of,
            g,
            &[
                ("from", "from_2".into()),
                ("out", "kept".into()),
                ("rows", n(places)),
                ("behind", n(WINDOW_ROWS)),
            ],
        );
        has(&of, g, &[("piece_rows", n(piece))]);
        // A number that is 0 is left out of the line.
        let which: Vec<_> = launch(&of, g)
            .1
            .into_iter()
            .filter(|a| a.starts_with("piece="))
            .collect();
        assert_eq!(
            which,
            if k == 0 {
                vec![]
            } else {
                vec![format!("piece={k}")]
            }
        );
        let waits = |at: usize, on: usize| {
            let after = heads[at]
                .split_once("after [")
                .expect("what it waits for")
                .1
                .trim_end_matches(']');
            assert!(
                after.split(", ").any(|w| w == on.to_string()),
                "{} does not wait for {on}",
                heads[at]
            );
        };
        waits(a, g);
        if k > 0 {
            waits(g, attends_at[k - 1]);
        }
        // Its blocks stand behind those of the pieces before; the rows that a block has are in the
        // word behind its list, so queries and results are the whole step's.
        let first = blocks(piece) * k as i64;
        let from = |name: &str, bytes: i64| {
            if first == 0 {
                name.to_string()
            } else {
                format!("{name}+{}", first * bytes)
            }
        };
        has(
            &of,
            a,
            &[
                ("params.s_q", n(blocks(piece))),
                ("params.s_kv", n(WINDOW_ROWS + places)),
                ("params.kv", "kept".into()),
                ("params.q", "q".into()),
                ("params.out", "out".into()),
                // A number a head, the same for all rows.
                ("params.attn_sink", "sink".into()),
                ("params.indices", from("list", 2305 * 4)),
                ("params.topk_length", from("counts", 4)),
            ],
        );
    }
}

/// The most pages of 128 on which `rows` rows of one request stand that read the last 128 positions
/// each, wherever the first of them lies: the arithmetic of `v4_unpack_pages.cu`, over every place
/// in a page.
fn pages_of(rows: i64) -> i64 {
    let taken = |low: i64| (low + rows + 127 - 1) / 128 - low / 128 + 1;
    (0..128).map(taken).max().expect("a place")
}

/// The most that a step of `rows` rows needs, over every way to deal them out to `requests`
/// requests.
fn most_pages(rows: usize, requests: usize) -> i64 {
    let of: Vec<i64> = (0..=rows)
        .map(|x| if x == 0 { 0 } else { pages_of(x as i64) })
        .collect();
    // How many pages the requests so far need at the most, by the rows that they have.
    let mut most = vec![i64::MIN / 2; rows + 1];
    most[0] = 0;
    for _ in 0..requests {
        most = (0..=rows)
            .map(|all| {
                (0..=all)
                    .map(|x| most[all - x] + of[x])
                    .max()
                    .expect("a share")
            })
            .collect();
    }
    most.into_iter().max().expect("a step")
}

/// **No step that a contract takes needs more pages of the window than it has places**: counted
/// over all steps of so many rows, by the kernel's own arithmetic. Two pages a request besides its
/// rows' own would be too few: three rows can stand on three pages.
#[test]
fn every_step_has_room_for_its_windows() {
    assert_eq!([1, 2, 3, 64, 130, 131].map(pages_of), [2, 2, 3, 3, 3, 4]);
    for (rows, requests) in [(512, 32), (1_024, 32), (2_048, 1), (2_048, 32), (4_096, 32)] {
        let need = most_pages(rows, requests);
        assert!(
            need <= rows.div_ceil(128) as i64 + 3 * requests as i64,
            "{rows} rows of {requests}: {need}"
        );
        for of in [entries(rows), chosen(rows)] {
            let places = launch(&of, 0)
                .1
                .iter()
                .find_map(|a| a.strip_prefix("most=")?.parse::<i64>().ok());
            assert!(
                places.is_some_and(|p| need <= p),
                "{rows} rows of {requests} need {need} pages, room for {places:?}"
            );
        }
    }
    assert!(
        most_pages(2_048, 32) > 2_048 / 128 + 2 * 32,
        "the step that found the fault"
    );
}

/// **A step for which there is no room is taken into no plan, and the largest one is**: pages of
/// the window for 4,096 rows of 32 requests, and 512 entries for each of 4,096 rows in four pieces.
/// The contract then asks a fact that holds for nobody.
#[test]
fn a_step_without_room_is_refused() {
    let p = ParamIxWire;
    let taken = |of: Result<Given, &'static str>| words::never(&of.expect("a contract")) == 0;
    for (rows, requests, room) in [
        (4_096, 32, true),
        (4_112, 32, false),
        (4_096, 33, false),
        (512, 41, true),
        (512, 42, false),
    ] {
        let of = given!(
            prompt_chosen,
            0,
            rows,
            p(1),
            requests,
            p(2),
            9,
            p(3),
            9,
            p(4)
        );
        assert_eq!(taken(of), room, "chosen: {rows} rows of {requests}");
    }
    // The entries of 128 of 32 of the longest texts and no more.
    for (requests, room) in [(32, true), (33, false)] {
        let of = given!(
            prompt_entries,
            0,
            512,
            p(1),
            requests,
            p(2),
            9,
            p(3),
            9,
            p(4)
        );
        assert_eq!(taken(of), room, "entries of {requests}");
    }
}

/// **A row reads every closed block and none that is open**: the plan verifier finds the two facts
/// by their words, in this order, as in `v4_window_attention.rs`. **Each piece of the attention
/// asks that the places it reads are rows that were unpacked.** The lists' launch says it once, for
/// all pieces, and before this only the first piece asked.
#[test]
fn every_piece_asks_the_range_of_its_places() {
    let of = chosen(2_048);
    let events = &of.contract.events;
    let lists = events.iter().position(|e| {
        e.int_post
            .iter()
            .any(|f| format!("{f:?}").contains(&format!("{:?}", BufferIxWire(of.buffer("list")))))
    });
    let maker = lists.expect("a launch that makes the lists");
    let kernel = |n: usize| launch(&of, n).0;
    let pieces: Vec<usize> = (0..events.len())
        .filter(|n| kernel(*n).starts_with("flashmla_v4_prompt_four"))
        .collect();
    assert_eq!(pieces.len(), 4, "{pieces:?}");
    // The three ranges, two sides each but the last: a place is no less than its reader's first by
    // the words of the condition. The counts' two stand twice at the lists' launch, once with what
    // the places name.
    let all_ask: BTreeSet<_> = events[maker]
        .int_post
        .iter()
        .filter(|f| pieces.iter().all(|n| events[*n].int_pre.contains(f)))
        .map(|f| format!("{f:?}"))
        .collect();
    assert_eq!(all_ask.len(), 5, "{all_ask:#?}");
}

#[test]
fn the_closed_blocks_are_said_in_the_plan_checks_words() {
    for (of, block) in [(chosen(512), 4), (entries(512), 128)] {
        let of_closed = |f: &AssertWire| match f {
            AssertWire::AllHold { conclusion: c, .. }
                if ["lens", "starts", "closed"]
                    .iter()
                    .all(|n| c.words.iter().any(|(_, w)| of.name(w.buffer.0) == *n))
                    && c.words.len() == 3 =>
            {
                let words = c
                    .words
                    .iter()
                    .map(|(by, w)| (*by, of.name(w.buffer.0), w.index.constant))
                    .collect::<Vec<_>>();
                Some((
                    c.linear.constant,
                    c.linear.terms.iter().map(|t| t.0).collect::<Vec<_>>(),
                    words,
                ))
            }
            _ => None,
        };
        let events = &of.contract.events;
        let mut said: Vec<_> = events
            .iter()
            .flat_map(|e| e.int_pre.iter().chain(&e.int_post))
            .filter_map(of_closed)
            .collect();
        said.sort();
        said.dedup();
        let whole = (
            1,
            vec![1],
            vec![(1, "lens", 0), (-1, "starts", 1), (-block, "closed", 0)],
        );
        let none_left = (
            block - 2,
            vec![-1],
            vec![(-1, "lens", 0), (1, "starts", 1), (block, "closed", 0)],
        );
        assert_eq!(said, [whole, none_left]);
    }
}

/// **The kernel stores through a map of 512 numbers, 64 heads and the step's rows.** The start
/// holds the whole map against what is declared as written, and asks for one view with a coordinate
/// for each of the three, each with its own step; the kernel stores the first 16 heads alone. Every
/// launch of the attention has it, also those of a step in pieces.
#[test]
fn the_box_that_is_written_is_a_view_of_its_own() {
    for (of, launches) in [
        (entries(2_048), 1),
        (chosen(1_024), 1),
        (chosen(2_048), 4),
        (chosen(4_096), 4),
    ] {
        let written = |e: &EventWire| {
            let to_out = |v: &&ViewWire| of.name(v.write_units[0].buffer.0) == "out";
            e.writes.iter().filter(to_out).cloned().collect::<Vec<_>>()
        };
        let all: Vec<_> = of
            .contract
            .events
            .iter()
            .map(written)
            .filter(|v| !v.is_empty())
            .collect();
        assert_eq!(all.len(), launches, "the launches of the attention");
        // Of the 64 heads that may be written the first 16 are a result, and no output speaks of
        // another.
        let results: Vec<_> = of
            .contract
            .outputs
            .iter()
            .filter(|o| of.name(o.view.cells[0].buffer.0) == "out")
            .collect();
        let last = |v: &ViewWire| {
            let far = v.bounds.iter().skip(1).enumerate().map(|(d, b)| {
                let by = |t: &&(i64, VarWire)| t.1 == VarWire::Dim(d as u64 + 1);
                v.cells[0]
                    .offset
                    .linear
                    .terms
                    .iter()
                    .filter(by)
                    .map(|t| t.0)
                    .sum::<i64>()
                    * (b.constant - 1)
            });
            v.cells[0].offset.linear.constant + far.sum::<i64>() + v.cells[0].width as i64
        };
        assert_eq!(
            results.iter().map(|o| last(&o.view)).max(),
            Some(16 * 1_024),
            "the bytes of a row that are a result"
        );
        for views in all {
            let step = |d: u64, by: i64| (by, VarWire::Dim(d));
            let map = hand::sum(0, &[step(0, 64 * 1_024), step(1, 1_024), step(2, 2)]);
            let whole = |v: &ViewWire| {
                let far: Vec<_> = v.bounds.iter().map(|b| b.constant).collect();
                v.guards.is_empty()
                    && v.write_units[0].offset.linear == map
                    && far[1..] == [64, 512]
            };
            assert_eq!(views.iter().filter(|v| whole(v)).count(), 1, "{views:?}");
        }
    }
}

//! The choice of DeepSeek-V4-Flash's index: its launches, written here by hand from
//! `v4_index_rows.cu`, `v4_part_entries.cu`, DeepGEMM's host code
//! (`csrc/jit_kernels/impls/sm90_fp8_mqa_logits.hpp:183-199`, `:213-239`), vLLM's
//! `nvidia/ops/fused_indexer_q_cutedsl.py` (`IndexerQFp8Kernel`) and `csrc/cooperative_topk.cu`
//! (`:60-102`), and what they read of a page.
//!
//! Not held: what the kernels compute.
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

use coral_kernel_h100::contracts::paged::index_choice::{index_choice, index_choice_many};
use coral_kernel_h100::pools::V4_INDEX_PAGES;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, offset, Given};
use hand::*;

/// Bytes from a page to the next.
const PAGE: i64 = 32 * (128 + 4);
/// The entries of the longest chat, and the pages of a request's row of the table.
const LONGEST: i64 = 524_288 / 4;
const TABLE_ROW: i64 = LONGEST / 32;

/// The part of the entries that these tests look at where they look at one, and how many pages of a
/// row it has.
const PART: usize = 1;
const SHARE: i64 = TABLE_ROW / 4;

/// What vLLM's kernel for the queries is given: each tensor's first byte and its steps, a row of 64
/// heads of 128 numbers, the heads' weights behind the raw rows of both entries in one row of
/// 2,624, and the factor of a weight behind it.
const QUERY: &str = "positions.ptr=pos q.ptr=q q.stride0=8192 q.stride1=128 cos_sin_cache.ptr=turns cos_sin_cache.stride0=64 weights.ptr=weight weights.stride0=2624 q_fp8.ptr=codes q_fp8.stride0=8192 q_fp8.stride1=128 weights_out.ptr=folded weights_out.stride0=64 scale=";

/// Row `nth` of the contract at `rows` rows over a pool of `pages` pages.
fn over(nth: usize, rows: usize, pages: usize) -> Result<Given, String> {
    given!(
        index_choice,
        nth,
        rows,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        pages,
        ParamIxWire(3)
    )
    .map_err(|e| format!("{e:?}"))
}

/// As vLLM picks the build of the best 512 (`cooperative_topk.cu:94-102`): eight blocks a row up to
/// 8 rows, four up to 33.
fn part_of(part: usize, rows: usize) -> Given {
    over(4 * usize::from(rows > 8) + part, rows, V4_INDEX_PAGES).expect("a contract")
}

fn of(rows: usize) -> Given {
    part_of(PART, rows)
}

#[test]
fn seven_launches_one_behind_the_other() {
    let bits = |x: f64| i64::from((x as f32).to_bits());
    let sizes = [(1usize, 8, 8), (8, 8, 8), (9, 4, 4), (32, 4, 4)];
    for (part, (rows, best, cluster)) in (0..4).flat_map(|part| sizes.map(|size| (part, size))) {
        // A word of 0 is not printed.
        let own = if part == 0 {
            String::new()
        } else {
            format!(" part={part}")
        };
        let hand = [
            format!("v4_index_rows_i32 [{rows}, 1, 1] after []: starts=starts lens=lens table=table closed=closed requests=32 table_row={TABLE_ROW} every=4 each=32 parts=1"),
            format!("v4_index_rows_i32 [{rows}, 1, 1] after [0]: starts=starts lens=lens table=table closed=asked counts=held pages=pages_of requests=32 table_row={TABLE_ROW} every=4 columns={} each=32 parts=4{own} least=1", 32 * SHARE),
            format!("v4_index_plan_r32 [1, 1, 1] after [0, 1]: batch_size={rows} next_n=1 is_context_lens_2d=1 num_next_n_atoms=1 context_lens=asked schedule_metadata=parts"),
            // vLLM's grid (`host_entrypoint`): 8 threads a head, 128 a block. The factor of a
            // weight: one over the root of a head's 128 numbers times one over that of the 64
            // heads.
            format!(
                "v4_index_query_h64_d128_c1_f32 [{}, 1, 1] after [0, 1, 2]: {QUERY}{}",
                4 * rows,
                bits(128f64.powf(-0.5) * 64f64.powf(-0.5))
            ),
            // The pool by two maps: the codes from a page's first byte, the scales from behind its
            // 32 entries.
            format!(
                "v4_index_score_h64_p32 [132, 1, 1] after [0, 1, 2, 3]: batch_size={rows} logits_stride={} block_table_stride={SHARE} context_lens=asked logits=scores \
                 block_table=pages_of schedule_meta=parts tensor_map_q=codes tensor_map_kv=pool tensor_map_kv_scales=pool+4096 tensor_map_weights=folded",
                32 * SHARE
            ),
            format!(
                "topk_cs{best}_k512_f32 [{rows}, {cluster}, 1] after [0, 1, 2, 3, 4]: params.input=scores params.output=places params.lengths=held params.tie_ws=ties params.num_rows={rows} \
                 params.stride={}",
                32 * SHARE
            ),
            // By the count of the whole row: what the part has not is a number that the row has
            // not.
            format!("v4_part_entries_f32 [{rows}, 1, 1] after [0, 1, 2, 3, 4, 5]: choice=places scores=scores closed=closed out=told stride={} each=32 parts=4{own} columns=512", 32 * SHARE),
        ];
        assert_eq!(part_of(part, rows).launches(), hand);
    }
}

/// A prompt's rows: the plan's larger build, and vLLM's kernel of one block a row for the best 512
/// (`persistent_topk.cuh:1081`), which gets the row's room as `max_len`. All else is as for words.
#[test]
fn a_prompts_rows_take_the_choice_of_one_block_a_row() {
    for (row, plan, rows) in [
        (PART, 2048, 33usize),
        (PART, 2048, 512),
        (PART, 2048, 1024),
        (PART, 2048, 2048),
        (4 + PART, 4096, 2049),
        (4 + PART, 4096, 4096),
    ] {
        let of = given!(
            index_choice_many,
            row,
            rows,
            ParamIxWire(1),
            32,
            ParamIxWire(2),
            V4_INDEX_PAGES,
            ParamIxWire(3)
        )
        .expect("a contract");
        let (all, few) = (
            of.launches(),
            over(4 + PART, 32, V4_INDEX_PAGES).expect("a contract"),
        );
        assert_eq!(
            all[2],
            format!("v4_index_plan_r{plan} [1, 1, 1] after [0, 1]: batch_size={rows} next_n=1 is_context_lens_2d=1 num_next_n_atoms=1 context_lens=asked schedule_metadata=parts")
        );
        assert_eq!(
            all[5],
            format!("topk_rows_k512_f32 [{rows}, 1, 1] after [0, 1, 2, 3, 4]: input=scores output=places lengths=held num_rows={rows} top_k=512 max_len={}", 32 * SHARE)
        );
        let mut rest = few.launches();
        // Four heads a thread, so a block a row. The same arguments as the other build's, word for
        // word.
        let query = rest[3].split_once(": ").expect("the queries' arguments").1;
        assert_eq!(
            all[3],
            format!("v4_index_query_h64_d128_c4_f32 [{rows}, 1, 1] after [0, 1, 2]: {query}")
        );
        for n in [0, 1, 4, 6] {
            assert_eq!(
                all[n],
                std::mem::take(&mut rest[n])
                    .replace("[32, ", &format!("[{rows}, "))
                    .replace("batch_size=32", &format!("batch_size={rows}"))
            );
        }
        assert_eq!(words::never(&of), 0, "{rows} rows");
        assert_eq!(of.values(), few.values());
        let (_, rest) = coral_plan_schema::once::cut(of.contract.clone(), 3)
            .expect("three launches that run once a step");
        assert_eq!(words::unasked(&of, &rest.events), Vec::<String>::new());
    }
    for (row, rows) in [(PART, 2049), (4 + PART, 4097)] {
        let more = given!(
            index_choice_many,
            row,
            rows,
            ParamIxWire(1),
            32,
            ParamIxWire(2),
            V4_INDEX_PAGES,
            ParamIxWire(3)
        );
        assert!(words::never(&more.expect("a contract")) > 0, "{rows} rows");
    }
}

/// The queries' last 64 numbers a head turned by the row's position, all of a head rounded with one
/// scale, against codes and scales of the entries.
#[test]
fn the_choice_is_the_graphs() {
    let [cos, sin] = [0, 32]
        .map(|at| format!("coral/slice[1 64 {at} 32](coral/lookup[1 524288 64](pos, turns))"));
    let turned =
        format!("coral/rotate-pairs[1 64 64 0](coral/slice[64 128 64 64](q), {cos}, {sin})");
    let whole = format!("coral/concat[64 64 64](coral/slice[64 128 0 64](q), {turned})");
    let query = format!("coral/quant-mx[8192 128 8 22]({whole})");
    for part in 0..4 {
        let said =
            format!("told = coral/block-choice-part[64 128 4 512 128 32 4 {part}]({query}, weight, pool, pool+4096)");
        assert_eq!(
            [part_of(part, 8).values(), part_of(part, 32).values()],
            [[said.clone()], [said]]
        );
    }
}

/// Entry `i` of a page by the two ports: 128 codes at `128 i`, one scale in f32 behind the 32
/// entries at `4 i`, and as many members as a chat can have entries.
#[test]
fn an_entry_is_read_where_it_is_written() {
    let of = of(8);
    let read = of
        .contract
        .inputs
        .iter()
        .map(|i| &i.view)
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool");
    let shape = |v: &ViewWire| {
        (
            v.bounds[1].constant,
            v.bounds[2].constant,
            v.cells[0].width,
            v.cells[0].offset.linear.constant,
        )
    };
    assert_eq!(
        read.map(shape).collect::<Vec<_>>(),
        [(LONGEST, 128, 1, 0), (LONGEST, 1, 4, PAGE - 128)]
    );
}

/// **The scorer reads page 0 behind the last page of every row** (`sm90_fp8_paged_mqa_logits.cuh`):
/// the contract says it whole. A fresh table holds zeros, so what it asks of a cell is 0 or more,
/// and never 1.
#[test]
fn the_load_of_page_0_is_declared() {
    let of = of(8);
    let scored = &of.contract.events[4];
    let fixed: Vec<_> = scored
        .reads
        .iter()
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool" && v.cells[0].offset.words.is_empty())
        .map(|v| {
            (
                offset(&v.cells[0].offset, &vec![0; v.bounds.len()]),
                v.bounds[2].constant * v.cells[0].width as i64,
            )
        })
        .collect();
    assert_eq!(fixed, [(0, PAGE)]);
    let least = |f: &&AssertWire| match f {
        AssertWire::AllHold {
            guards,
            conclusion: c,
            ..
        } => {
            guards.is_empty()
                && c.words.len() == 1
                && c.words[0].0 == 1
                && of.name(c.words[0].1.buffer.0) == "table"
        }
        _ => false,
    };
    let asked = of
        .contract
        .events
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter(least);
    let asked: Vec<i64> = asked
        .map(|f| {
            if let AssertWire::AllHold { conclusion: c, .. } = f {
                c.linear.constant
            } else {
                1
            }
        })
        .collect();
    assert!(
        !asked.is_empty() && asked.iter().all(|n| *n == 0),
        "a cell of the table is asked to be more than 0: {asked:?}"
    );
}

/// **The scorer finds pages by `pages_of` alone**, which it is given, and the launches of each
/// layer ask for every word by which one of them finds its bytes.
#[test]
fn the_pages_are_found_by_a_table_that_the_scorer_is_given() {
    let of = of(8);
    let (first, rest) = coral_plan_schema::once::cut(of.contract.clone(), 3)
        .expect("three launches that run once a step");
    assert_eq!(words::unasked(&of, &first.events), Vec::<String>::new());
    assert_eq!(words::unasked(&of, &rest.events), Vec::<String>::new());
    let scored = &rest.events[1];
    let by = scored
        .reads
        .iter()
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool");
    let by: Vec<_> = by
        .flat_map(|v| &v.cells[0].offset.words)
        .map(|(k, w)| (*k, of.name(w.buffer.0)))
        .collect();
    assert_eq!(by, [(PAGE, "pages_of")]);
    // Planted: nothing is said of the pages, and of all words that is the one that is named.
    let mut silent = scored.clone();
    silent.int_pre.retain(|f| !matches!(f, AssertWire::AllHold { rank: 1, conclusion: c, .. } if c.words.iter().any(|(_, w)| of.name(w.buffer.0) == "pages_of")));
    assert_eq!(
        words::unasked(&of, &[silent]),
        ["launch 0 finds its bytes by `pages_of`"]
    );
}

/// **A row is offered every closed block and none that is open**: the plan verifier finds the facts
/// by their words, in this order (`ends_facts_x` of plan-units), and refuses the reads of entries
/// where one has another.
#[test]
fn the_closed_blocks_are_said_in_the_plan_checks_words() {
    let of = of(8);
    let (_, rest) = coral_plan_schema::once::cut(of.contract.clone(), 3)
        .expect("three launches that run once a step");
    let of_closed = |f: &AssertWire| match f {
        AssertWire::AllHold { conclusion: c, .. }
            if c.words.len() == 3
                && c.words.iter().any(|(_, w)| of.name(w.buffer.0) == "closed") =>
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
    // The check looks for them at the first launch behind those that run once a step.
    let mut said: Vec<_> = rest.events[0]
        .int_pre
        .iter()
        .filter_map(of_closed)
        .collect();
    said.sort();
    said.dedup();
    let whole = (
        1,
        vec![1],
        vec![(1, "lens", 0), (-1, "starts", 1), (-4, "closed", 0)],
    );
    let none_left = (
        2,
        vec![-1],
        vec![(-1, "lens", 0), (1, "starts", 1), (4, "closed", 0)],
    );
    assert_eq!(said, [whole, none_left]);
    // And that the count is read, for each row that the launch has room for.
    let counted = |v: &&ViewWire| of.name(v.cells[0].buffer.0) == "closed";
    assert!(rest
        .events
        .iter()
        .flat_map(|e| &e.reads)
        .any(|v| counted(&v) && v.bounds[0].constant == 8));
}

/// The closed blocks, the part's pages and the plan are made once a step, the rest in each layer
/// that has an index.
#[test]
fn the_plan_is_made_once_a_step() {
    let variant = index_choice::variant(
        0,
        ROWS,
        8,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        V4_INDEX_PAGES,
        ParamIxWire(3),
    );
    assert_eq!(variant.expect("a row").once(), Ok(3));
}

/// Planted: more rows than the build is picked for, and a pool of another size than the maps end
/// at. Each such contract asks what holds for nobody, so no plan takes it.
#[test]
fn another_size_is_taken_into_no_plan() {
    for (nth, rows) in [(0, 1), (3, 8), (4, 32), (7, 32)] {
        assert_eq!(
            words::never(&over(nth, rows, V4_INDEX_PAGES).expect("a contract")),
            0,
            "row {nth} at {rows} rows"
        );
    }
    for (nth, rows, pages) in [
        (0, 9, V4_INDEX_PAGES),
        (4, 33, V4_INDEX_PAGES),
        (0, 8, V4_INDEX_PAGES + 1),
        (0, 8, V4_INDEX_PAGES - 1),
    ] {
        let of = over(nth, rows, pages).expect("a contract");
        assert!(
            words::never(&of) > 0,
            "row {nth} at {rows} rows over {pages} pages"
        );
    }
}

/// Planted, one at a time: scores a page apart, the whole row for a part of it, another part's
/// pages or numbers, a weight without the heads' root, the scales' map on the codes, a query that
/// is turned by nothing.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = of(8);
    let faults: [(usize, &str, ArgWire); 10] = [
        (0, "every", int(1)),
        (1, "parts", int(1)),
        (1, "part", int(2)),
        (3, "scale", int(0)),
        (3, "cos_sin_cache.stride0", int(32)),
        (4, "logits_stride", int(LONGEST)),
        (4, "tensor_map_kv_scales", pointer(good.buffer("pool"), 0)),
        (5, "params.lengths", pointer(good.buffer("closed"), 0)),
        (6, "part", int(0)),
        (6, "closed", pointer(good.buffer("held"), 0)),
    ];
    for (n, name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[n]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[n].launches[0].args[at] = arg;
        assert_ne!(bad.launches(), good.launches(), "{name}");
    }
}

/// **What is said of a part's pages**: page `p` of part `k` is page `4 p + k` of the request's row,
/// and entry `i` there is held where the row has seen the end of block `32 (4 p + k) + i`. The
/// launch that makes them says both, and each layer asks the first again. The numbers of the text
/// are read back here, so a part that is said to be another one, or to begin a page later, is seen.
#[test]
fn a_part_has_every_fourth_page_of_the_row() {
    for part in 0..4 {
        let of = part_of(part, 8);
        let shared = &of.contract.events[1];
        let by = |f: &AssertWire, name: &str| match f {
            AssertWire::AllHold { conclusion: c, .. } => c
                .words
                .iter()
                .find(|(_, w)| of.name(w.buffer.0) == name)
                .map(|(_, w)| w.index.clone()),
            _ => None,
        };
        // The fact ties entry `p` of the part's list to entry `q` of the request's row of the
        // table. The table's word is the row and `q`, with no number of its own: a session takes no
        // other form. That `q` is `4 p + k` its guards say, each of which holds from 0 on:
        // `q - 4 p - k`, and the same turned round.
        let factor =
            |l: &LinearWire, v: &VarWire| l.terms.iter().find(|t| t.1 == *v).map_or(0, |t| t.0);
        let one = |l: &LinearWire| {
            l.terms
                .iter()
                .find(|t| t.0 == 1)
                .expect("a coordinate that counts by one")
                .1
                .clone()
        };
        let pages = |f: &AssertWire| {
            let (list, table) = (by(f, "pages_of")?, by(f, "table")?);
            assert_eq!(
                (table.constant, table.terms.len()),
                (0, 2),
                "part {part}: {table:?}"
            );
            assert_eq!(
                (table.terms[0].0, table.terms[1].0),
                (TABLE_ROW, 1),
                "part {part}: {table:?}"
            );
            let (p, q) = (one(&list), one(&table));
            let AssertWire::AllHold { guards, .. } = f else {
                return None;
            };
            let ties = guards
                .iter()
                .map(|g| &g.linear)
                .filter(|l| factor(l, &q) != 0);
            let mut ties: Vec<_> = ties
                .map(|l| (factor(l, &q), factor(l, &p), l.constant, l.terms.len()))
                .collect();
            ties.sort();
            Some(ties)
        };
        let pages: Vec<_> = shared.int_post.iter().filter_map(pages).collect();
        let tied = vec![(-1, 4, part as i64, 2), (1, -4, -(part as i64), 2)];
        // From below and from above: the two numbers are the same.
        assert_eq!(pages, [tied.clone(), tied], "part {part}");
        // And the end of the block that a fact with `held` in it turns on, by the row's position: 4
        // (32 (4 p + k) + i) + 4, once as seen and once as not.
        let turns_on = |f: &AssertWire| match f {
            AssertWire::AllHold { guards, .. } if by(f, "held").is_some() => {
                let end = guards
                    .iter()
                    .find(|g| g.words.iter().any(|(_, w)| of.name(w.buffer.0) == "lens"))?;
                Some((
                    end.linear.constant.abs() - 128 * part as i64,
                    end.linear.terms.iter().map(|t| t.0.abs()).max(),
                ))
            }
            _ => None,
        };
        let mut ends: Vec<_> = shared.int_post.iter().filter_map(turns_on).collect();
        ends.sort();
        assert_eq!(ends, [(2, Some(512)), (3, Some(512))], "part {part}");
    }
}

/// **The contract asks that every row in use has a length of at least 1 for the scorer**: the
/// scorer's own launch asks it, in each layer, and the launch that writes the lengths once a step
/// says it. The last of those once a step asks it and says it again, for a plan carries to a later
/// unit what the last launch of a unit leaves. That a plan without it is refused is asked in
/// `v4_four_checked`.
#[test]
fn the_scorer_asks_for_a_length_of_at_least_1() {
    let of = of(8);
    let (first, rest) = coral_plan_schema::once::cut(of.contract.clone(), 3)
        .expect("three launches that run once a step");
    // A fact says that its number is 0 or more: here the length less 1.
    let least = |f: &&AssertWire| match f {
        AssertWire::AllHold {
            rank: 1,
            guards,
            conclusion: c,
            ..
        } if guards.is_empty() && c.words.len() == 1 => {
            (c.linear.constant, c.words[0].0) == (-1, 1)
                && of.name(c.words[0].1.buffer.0) == "asked"
        }
        _ => false,
    };
    let asked: Vec<_> = rest
        .events
        .iter()
        .map(|e| e.int_pre.iter().filter(least).count())
        .collect();
    assert_eq!(
        asked,
        [0, 1, 0, 0],
        "asked by the scorer, behind the queries' launch"
    );
    let said: Vec<_> = first
        .events
        .iter()
        .map(|e| e.int_post.iter().filter(least).count())
        .collect();
    assert_eq!(
        said,
        [0, 1, 1],
        "said by the launch that writes the lengths, and carried on by the plan's"
    );
}

/// By whose query the scorer scores each row of a step with the lengths `lens`, in entries, by the
/// kernels' own text: the plan shares runs of 256 entries out over 132 processors
/// (`sm90_paged_mqa_logits.cuh`, 104 to 143), the loader fetches the query of row `q + 1` as it
/// begins row `q`, and the products take the next fetched one when their row changes
/// (`sm90_fp8_paged_mqa_logits.cuh`, 193 to 202 and 260 to 267), while the scheduler steps over
/// rows of length 0 (248 to 254). A row and the queries that it was scored by.
fn scored_by(
    lens: &[usize],
) -> std::collections::BTreeMap<usize, std::collections::BTreeSet<usize>> {
    const SPLIT: usize = 256;
    const PROCESSORS: usize = 132;
    let runs: Vec<(usize, usize)> = lens
        .iter()
        .enumerate()
        .flat_map(|(q, n)| (0..n.div_ceil(SPLIT)).map(move |k| (q, k)))
        .collect();
    let (each, more) = (runs.len() / PROCESSORS, runs.len() % PROCESSORS);
    let from = |sm: usize| sm * each + sm.saturating_sub(PROCESSORS - more);
    let mut by = std::collections::BTreeMap::<usize, std::collections::BTreeSet<usize>>::new();
    for sm in 0..PROCESSORS {
        let mine = &runs[from(sm)..from(sm + 1)];
        // Where the next processor begins: a row with a run of its own in front of that is still
        // this one's.
        let end = runs.get(from(sm + 1)).copied().unwrap_or((lens.len(), 0));
        let here = |q: usize| q < end.0 || (q == end.0 && end.1 > 0);
        let Some(first) = mine.first() else { continue };
        let (mut fetched, mut taken, mut row) = (vec![first.0], 0, None);
        for (q, _) in mine {
            if row != Some(*q) {
                if here(q + 1) {
                    fetched.push(q + 1);
                }
                (row, taken) = (Some(*q), taken + 1);
            }
            by.entry(*q).or_default().insert(fetched[taken - 1]);
        }
    }
    by
}

/// **Rows without an entry on a GPU, between rows that have some, change nobody's query.** A step
/// of chats, a long one behind a short one, the short ones of a length that has no entry on cards 1
/// to 3: with the lengths that the contract gives the scorer each row is scored by its own query
/// alone, and the best 512 still go by the true count. Planted: with the true count for the scorer,
/// the row behind the gap has another's.
#[test]
fn a_row_behind_rows_without_entries_keeps_its_query() {
    // As `v4_index_rows.cu`: the entries of a row at `position` that lie on this part's pages.
    let held = |position: usize, part: usize| {
        let all = (position + 1) / 4;
        let (turns, left) = (all / 128, all % 128);
        turns * 32 + left.saturating_sub(part * 32).min(32)
    };
    // A chat's length and its rows in the step.
    let words = [
        (9_000usize, 1usize),
        (20, 1),
        (300, 1),
        (5_000, 1),
        (3, 1),
        (2_600, 1),
        (120, 1),
    ];
    let prompts = [
        (9_000, 1),
        (300, 200),
        (40_000, 1_000),
        (90, 60),
        (17, 17),
        (70_000, 700),
    ];
    let positions = |step: &[(usize, usize)]| -> Vec<usize> {
        step.iter().flat_map(|(n, r)| n - r..*n).collect()
    };
    let mut wrong = 0;
    for step in [positions(&words), positions(&prompts)] {
        for part in 0..4 {
            let of = part_of(part, 8);
            let launches = of.launches();
            let given = |n: usize, by: &str| launches[n].contains(by);
            assert!(
                given(1, "closed=asked counts=held") && given(1, " least=1"),
                "{}",
                launches[1]
            );
            assert!(
                given(2, "context_lens=asked")
                    && given(4, "context_lens=asked")
                    && given(5, "params.lengths=held")
            );
            let held: Vec<usize> = step.iter().map(|p| held(*p, part)).collect();
            let asked: Vec<usize> = held.iter().map(|n| (*n).max(1)).collect();
            let own = scored_by(&asked);
            assert_eq!(own.len(), step.len());
            assert!(
                own.iter().all(|(q, by)| by.iter().eq([q])),
                "card {part}: {own:?}"
            );
            wrong += scored_by(&held)
                .iter()
                .filter(|(q, by)| !by.iter().eq([*q]))
                .count();
        }
    }
    assert!(wrong > 0, "the planted fault is not seen");
    println!("{wrong} rows of two steps had another row's query by the true count");
}

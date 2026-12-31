//! The entry of DeepSeek-V4-Flash's index: the row of values and gates that it is made of, and its
//! two launches, written here by hand from vLLM's text, `save_partial_states.py` and
//! `_fused_kv_compress_norm_rope_insert_indexer_attn` of `fused_compress_quant_cache.py`
//! (`:715-887`), from `v4_block_list.cu`, and from the page as DeepGEMM's scorer reads it
//! (`apis/attention.hpp:242-255`): 32 entries of 128 codes, and behind them a scale in f32 for
//! each.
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

use coral_kernel_h100::contracts::paged::entry_rows::{entry_row, keep_raw_rows, split_entry_row};
use coral_kernel_h100::contracts::paged::index_entry::index_entry_row;
use coral_kernel_h100::pools::MOST_STEP_ROWS;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, offset, Given};
use hand::*;
use words::holds;

/// Bytes from a page of entries to the next.
const PAGE: i64 = 32 * (128 + 4);
/// Bytes of a kept row: 256 values and as many gates in f32.
const RAW: i64 = 2 * 256 * 4;

fn keep(rows: usize) -> Given {
    given!(
        keep_raw_rows,
        2,
        rows,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        9,
        ParamIxWire(3)
    )
    .expect("a contract")
}

fn of(rows: usize) -> Given {
    let more = (
        ParamIxWire(1),
        ParamIxWire(2),
        ParamIxWire(3),
        ParamIxWire(4),
    );
    given!(
        index_entry_row,
        0,
        rows,
        more.0,
        32,
        more.1,
        9,
        more.2,
        7,
        more.3
    )
    .expect("a contract")
}

/// The views of `name` in what the contract gives, or in what it takes, by the first byte of a page
/// or a row that they show.
fn views<'a>(of: &'a Given, name: &str, given: bool) -> Vec<&'a ViewWire> {
    let all: Vec<&ViewWire> = if given {
        of.contract.outputs.iter().map(|o| &o.view).collect()
    } else {
        of.contract.inputs.iter().map(|i| &i.view).collect()
    };
    let mut all: Vec<_> = all
        .into_iter()
        .filter(|v| of.name(v.cells[0].buffer.0) == name)
        .collect();
    all.sort_by_key(|v| v.cells[0].offset.linear.constant);
    all
}

#[test]
fn a_row_of_256_values_and_gates_is_kept() {
    let of = keep(8);
    let launch = "v4_partial_rows_r4_h256 [8, 1, 1] after []: kv_ptr=made kv_stride=2624 score_ptr=made+1024 score_stride=2624 ape_ptr=weights ape_stride=256 positions_ptr=pos \
                  state_cache_ptr=pool state_cache_stride0=65536 state_cache_stride1=512 slot_mapping_ptr=slots block_size=128";
    assert_eq!(of.launches(), [launch]);
    let gate = "coral/add[256 2 1](made+1024, coral/lookup-in-block[4 256](pos, weights))";
    assert_eq!(
        of.values(),
        [format!("pool = {gate}"), "pool = made".to_string()]
    );
    // Place `i` of page `p`: the values, and behind them the gates.
    let kept = views(&of, "pool", true);
    assert_eq!(
        kept.iter()
            .map(|v| v.bounds[2].constant)
            .collect::<Vec<_>>(),
        [256, 256]
    );
    for (v, part) in kept.iter().zip([0, 1024]) {
        for (e, p, i) in [(0, 0, 0), (255, 8, 127), (1, 3, 5)] {
            assert_eq!(
                offset(&v.cells[0].offset, &[0, 0, e, p, i]),
                RAW * (128 * p + i) + part + 4 * e
            );
        }
    }
}

#[test]
fn an_entry_is_made_by_two_launches_one_behind_the_other() {
    for rows in [1usize, 8, 32] {
        let of = of(rows);
        let list = format!(
            "v4_block_list_i32 [{rows}, 1, 1] after []: starts=starts lens=lens ends=ends cells=cells first=first slots=slots_2 low=low listed=listed requests=32 every=4 cells_row=4096"
        );
        // `:739`: the first list of slots is asked for its sign alone; the second says where the
        // entry goes.
        let make = format!(
            "v4_index_entry_r4_p32_s4224 [{rows}, 1, 1] after [0]: state_cache_ptr=raw state_cache_stride0=65536 state_cache_stride1=512 token_to_req_indices_ptr=cells \
             positions_ptr=pos slot_mapping_ptr=slots_2 block_table_ptr=table block_size=128 rms_norm_weight_ptr=weight rms_norm_eps={} cos_sin_cache_ptr=turns cos_sin_stride=64 \
             k_cache_ptr=pool kv_slot_mapping_ptr=ends kv_cache_block_size=32",
            1e-6f32.to_bits()
        );
        assert_eq!(of.launches(), [list, make]);
        assert_eq!(
            of.touches(0),
            [
                vec!["first", "lens", "listed", "low", "slots_2", "starts"],
                vec!["cells", "ends"]
            ]
        );
        let read = vec![
            "cells", "ends", "pos", "raw", "slots_2", "table", "turns", "weight",
        ];
        assert_eq!(of.touches(1), [read, vec!["pool"]]);
    }
}

/// The mean of the block and the one before, its norm, its last 64 numbers turned by the block's
/// first position, which is 3 before the row's own, and **all 128 rounded with one scale**.
#[test]
fn an_entry_is_two_values_with_one_scale() {
    let normed =
        "coral/rms-norm[1 128 1 1000000 0](coral/block-entry[4 1 128 0](raw, raw+1024), weight)";
    let [cos, sin] = [0, 32]
        .map(|at| format!("coral/slice[1 64 {at} 32](coral/lookup-back[524288 64 3](pos, turns))"));
    let turned =
        format!("coral/rotate-pairs[1 1 64 0](coral/slice[1 128 64 64]({normed}), {cos}, {sin})");
    let whole = format!("coral/concat[1 64 64](coral/slice[1 128 0 64]({normed}), {turned})");
    let hand =
        ["codes", "scales"].map(|part| format!("pool = coral/mx-{part}[128 128 8 22]({whole})"));
    assert_eq!(of(8).values(), hand);
}

/// Entry `i` of page `p`: code `e` at `128 i + e`, its scale behind the 32 entries of the page at
/// `4 i` (`:814-820`).
#[test]
fn an_entry_lies_as_the_scorer_reads_it() {
    let of = of(6);
    let kept = views(&of, "pool", true);
    assert_eq!(
        kept.iter()
            .map(|v| (v.bounds[2].constant, v.cells[0].width))
            .collect::<Vec<_>>(),
        [(128, 1), (1, 4)]
    );
    let byte =
        |v: &ViewWire, e: i64, p: i64, i: i64| offset(&v.cells[0].offset, &[0, 0, e, 0, p, i]);
    for (p, i) in [(0, 0), (0, 31), (3, 1), (6, 31)] {
        for e in [0, 127] {
            assert_eq!(byte(kept[0], e, p, i), PAGE * p + 128 * i + e);
        }
        assert_eq!(byte(kept[1], 0, p, i), PAGE * p + 128 * 32 + 4 * i);
    }
    // The launch writes the two and nothing else of a page.
    let written = &of.contract.events[1].writes;
    let mut size: Vec<_> = written
        .iter()
        .map(|v| v.bounds[2].constant * v.cells[0].width as i64)
        .collect();
    size.sort_unstable();
    assert_eq!(size, [4, 128]);
}

/// Eight members a row at most, the block's own and the one before: of each the values and, 1,024
/// bytes behind, the gates.
#[test]
fn an_entry_reads_its_block_and_the_one_before() {
    let of = of(8);
    let read = views(&of, "raw", false);
    let shape = |v: &&ViewWire| {
        (
            v.bounds[1].constant,
            v.bounds[2].constant,
            v.cells[0].offset.linear.constant,
        )
    };
    assert_eq!(
        read.iter().map(shape).collect::<Vec<_>>(),
        [(8, 256, 0), (8, 256, 1024)]
    );
}

/// **The two stores count the same positions**: one table of lengths names the kept rows, the
/// entry's place and the row's position. A second one would be the same table in every plan, and a
/// startup takes no two buffers of a kernel on one place.
#[test]
fn both_stores_are_named_by_the_lengths_of_the_step() {
    let of = of(8);
    let asked: Vec<_> = of.contract.events.iter().flat_map(|e| &e.int_pre).collect();
    let names = |f: &AssertWire| -> Vec<&'static str> {
        let AssertWire::AllHold {
            guards, conclusion, ..
        } = f
        else {
            return vec![];
        };
        guards
            .iter()
            .chain([conclusion])
            .flat_map(|a| &a.words)
            .map(|(_, w)| of.name(w.buffer.0))
            .collect()
    };
    for other in ["pos", "slots_2"] {
        assert!(
            asked
                .iter()
                .any(|f| names(f).contains(&"lens") && names(f).contains(&other)),
            "lens and {other}"
        );
    }
}

/// Every word by which a launch finds its bytes is asked for, and each slot of a row in use is -1
/// or more: the plan verifier refuses an entry without it.
#[test]
fn the_words_of_the_places_are_asked_for() {
    let of = of(8);
    assert_eq!(
        words::unasked(&of, &of.contract.events),
        Vec::<String>::new()
    );
    assert_eq!(words::never(&of), 0);
    let least = |f: &AssertWire| match f {
        AssertWire::AllHold {
            guards,
            conclusion: c,
            ..
        } if guards.is_empty() => match &c.words[..] {
            [(1, w)] if of.name(w.buffer.0) == "slots_2" => {
                c.linear.terms.is_empty() && c.linear.constant == 1
            }
            _ => false,
        },
        _ => false,
    };
    assert!(
        of.contract.events[0].int_pre.iter().any(least),
        "no fact says that a slot is -1 or more"
    );
}

/// More rows than any step has: such a contract asks what holds for nobody, at each of its two
/// launches, so no plan takes it.
#[test]
fn a_step_of_more_rows_than_any_has_is_taken_into_no_plan() {
    let more = [1, 2, 3, 4].map(ParamIxWire);
    let never = |rows| {
        let [a, b, c, d] = more;
        words::never(&given!(index_entry_row, 0, rows, a, 32, b, 9, c, 7, d).expect("a contract"))
    };
    assert_eq!([MOST_STEP_ROWS, MOST_STEP_ROWS + 1].map(never), [0, 2]);
}

/// Our small launch runs once a step, in front of the first entry, as that of the entries of
/// attention does: the same rows end a block in each layer.
#[test]
fn the_places_are_made_once_in_a_step() {
    let more = (
        ParamIxWire(1),
        ParamIxWire(2),
        ParamIxWire(3),
        ParamIxWire(4),
    );
    let variant = index_entry_row::variant(0, ROWS, 8, more.0, 32, more.1, 9, more.2, 7, more.3)
        .expect("a row");
    assert_eq!(variant.once(), Ok(1));
}

/// Whether a fact is a sum of words of `names` alone, one at the least.
fn about(of: &Given, fact: &AssertWire, names: &[&str]) -> bool {
    let AssertWire::AllHold {
        guards, conclusion, ..
    } = fact
    else {
        return false;
    };
    let mut said = guards
        .iter()
        .chain([conclusion])
        .flat_map(|a| &a.words)
        .map(|(_, w)| of.name(w.buffer.0))
        .peekable();
    said.peek().is_some() && said.all(|name| names.contains(&name))
}

/// **What the launch in front leaves is so of the words that the kernel writes.** On an H100 this
/// object, in this call, gave row `t` of request `r` the cell `r * 4096 - first[r]` and the entry
/// `slots / BLOCK` where that ends a block, in steps of 1 to 512 rows, with pages that had left and
/// without; here those words are put under the facts, for three requests of which two gave pages
/// back. Each wrong word breaks a fact, and the tables are ones that the launch may be given: they
/// hold what it asks of them.
#[test]
fn what_the_places_say_is_so_of_what_the_kernel_writes() {
    const LIVE: usize = 17;
    let more = [1, 2, 3, 4].map(ParamIxWire);
    let [a, b, c, d] = more;
    let of = [
        (4, 8, given!(entry_row, 0, 24, a, 32, b, 9, c, 7, d)),
        (
            128,
            128,
            given!(split_entry_row, 0, 24, a, 32, b, 9, c, 7, d),
        ),
        (4, 8, given!(index_entry_row, 0, 24, a, 32, b, 9, c, 7, d)),
    ];
    // Of each request the positions in front of the step, its rows, and the pool's page of the
    // first row and of the page behind it.
    let chats: [(i64, i64, [i64; 2]); 3] = [(295, 5, [3, 3]), (1021, 9, [5, 6]), (100, 3, [0, 0])];
    for (block, window, of) in of {
        let of = of.expect("a contract");
        let (mut starts, mut lens, mut first, mut listed) = (vec![0], vec![], vec![], vec![]);
        let (mut slots, mut low, mut request) = (vec![], vec![], vec![]);
        for (r, (had, now, pages)) in chats.into_iter().enumerate() {
            let begins = |p: i64| (p + 1 - window).max(0);
            starts.push(starts[r] + now);
            lens.push(had + now);
            first.push(begins(had) / 128);
            listed.push(had + now - 128 * first[r]);
            for p in had..had + now {
                low.push(begins(p));
                slots.push(128 * pages[usize::from(p / 128 > had / 128)] + p % 128);
                request.push(r);
            }
        }
        assert_eq!(
            (slots.len(), first.iter().filter(|n| **n > 0).count()),
            (LIVE, 2)
        );
        // A row that is stored nowhere.
        slots[1] = -1;
        let ends = |t: usize| {
            slots
                .get(t)
                .filter(|s| *s % block == block - 1)
                .map_or(-1, |s| s / block)
        };
        let cells = |t: usize| request.get(t).map_or(0, |r| 4096 * *r as i64 - first[*r]);
        let step = |wrong: Option<(&'static str, usize, i64)>| {
            let (starts, lens, first, listed) = (&starts, &lens, &first, &listed);
            let (low, slots) = (&low, &slots);
            move |name: &str, at: usize| {
                let right = match name {
                    "starts" => *starts.get(at).unwrap_or(&(LIVE as i64)),
                    "lens" => *lens.get(at).unwrap_or(&0),
                    "first" => *first.get(at).unwrap_or(&0),
                    "listed" => *listed.get(at).unwrap_or(&0),
                    "low" => low[at],
                    // Behind the live rows none is stored.
                    "slots_2" => *slots.get(at).unwrap_or(&-1),
                    "ends" => ends(at),
                    "cells" => cells(at),
                    _ => panic!("a fact about {name}"),
                };
                right
                    + wrong
                        .filter(|(of, t, _)| *of == name && *t == at)
                        .map_or(0, |w| w.2)
            }
        };
        // The requests, the pages of the two pools and the rows of the table, and at `ROWS` the
        // rows.
        let live = [0, 3, 9, 7, 32, 0, 0, LIVE as i64];
        let launch = &of.contract.events[0];
        let tables = ["starts", "lens", "first", "listed", "low", "slots_2"];
        let asked: Vec<_> = launch
            .int_pre
            .iter()
            .filter(|f| about(&of, f, &tables))
            .collect();
        assert!(
            asked.len() >= 10,
            "{} facts asked of the tables",
            asked.len()
        );
        for fact in asked {
            assert!(
                holds(&of, fact, &live, &step(None)),
                "the step is none that the launch may be given: {fact:?}"
            );
        }
        let broken = |wrong| {
            launch
                .int_post
                .iter()
                .filter(|f| !holds(&of, f, &live, &step(wrong)))
                .count()
        };
        assert!(!launch.int_post.is_empty());
        assert_eq!(broken(None), 0, "blocks of {block}");
        // The first row, one of the request whose pages left, the last one, and a row of no
        // request; the entry of position 1,023, which ends a block of either size.
        assert!(ends(7) >= 0);
        let wrong = [
            ("cells", 0, 1),
            ("cells", 7, -1),
            ("cells", 7, 4096),
            ("cells", 16, 1),
        ];
        for plant in wrong.into_iter().chain([
            ("ends", 7, 1),
            ("ends", 7, -1),
            ("ends", 1, 1),
            ("ends", 20, 1),
        ]) {
            assert!(
                broken(Some(plant)) > 0,
                "blocks of {block}: {plant:?} breaks no fact"
            );
        }
    }
}

/// Planted, one at a time: another page of kept rows, entries 64 a page, the norm without its
/// epsilon, the slots of positions for those of entries, the pages given back left out.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = of(8);
    let faults: [(usize, &str, ArgWire); 7] = [
        (1, "block_size", int(64)),
        (1, "state_cache_stride0", int(128 * 512 + 512)),
        (1, "kv_cache_block_size", int(64)),
        (1, "rms_norm_eps", int(0)),
        (1, "kv_slot_mapping_ptr", pointer(good.buffer("slots_2"), 0)),
        (0, "first", ArgWire::Null),
        (0, "every", int(128)),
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

/// Planted in the contract: the scale of the entry beside, and an entry that is turned by its last
/// position.
#[test]
fn a_contract_that_is_off_in_one_place_is_found() {
    let good = of(8);
    let mut beside = good.clone();
    let scale = |v: &ViewWire| v.cells[0].offset.linear.constant == 128 * 32;
    let views = beside.contract.outputs.iter_mut().map(|o| &mut o.view);
    let moved = views
        .filter(|v| scale(v))
        .map(|v| v.cells[0].offset.linear.constant += 4)
        .count();
    assert_eq!(moved, 1);
    let kept = self::views(&beside, "pool", true);
    assert_ne!(
        offset(&kept[1].cells[0].offset, &[0, 0, 0, 0, 3, 1]),
        PAGE * 3 + 128 * 32 + 4
    );
    let mut late = good.clone();
    let back = late
        .ops
        .iter_mut()
        .find(|o| o.0 == "coral/lookup-back")
        .expect("the angles");
    back.1[2] = Some(0);
    assert_ne!(late.values(), good.values());
}

/// The plan verifier lets a unit store beside rows in use only by a fact of the very launch that
/// writes, and none of these three is given the starts and lengths that the fact names. The launch
/// in front, which has them, writes no entry.
#[test]
fn the_launch_that_writes_an_entry_asks_that_no_row_in_use_is_written() {
    let more = [1, 2, 3, 4].map(ParamIxWire);
    let all = |rows| {
        let [a, b, c, d] = more;
        [
            given!(entry_row, 0, rows, a, 32, b, 9, c, 7, d),
            given!(split_entry_row, 0, rows, a, 32, b, 9, c, 7, d),
            given!(index_entry_row, 0, rows, a, 32, b, 9, c, 7, d),
        ]
        .map(|of| of.expect("a contract"))
    };
    for of in all(8) {
        let writes = |e: &&EventWire| {
            e.writes
                .iter()
                .flat_map(|v| &v.cells)
                .any(|c| of.name(c.buffer.0) == "pool")
        };
        let asked: Vec<_> = of.contract.events.iter().filter(writes).collect();
        assert_eq!(asked.len(), 1, "one launch writes the entry");
        assert!(
            asked[0]
                .int_pre
                .iter()
                .any(|f| matches!(f, AssertWire::Apart { .. })),
            "{:?}",
            of.launches()
        );
    }
}

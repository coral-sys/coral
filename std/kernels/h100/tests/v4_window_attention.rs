//! DeepSeek-V4-Flash's attention over the window on FlashMLA: its four launches, what is read of a
//! page and what the list says, written here by hand from FlashMLA's host code
//! (`api/sparse_decode.cpp`, `legacy/sm90/decode/sparse/splitkv_mla.cuh`), vLLM's call of it
//! (`models/deepseek_v4/nvidia/flashmla.py`) and `v4_block_list.cu`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::paged::window_attention::{entries_attention, window_attention};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use given::{given, Given};
use hand::*;

/// Bytes from a page to the next, as in `v4_kept_rows.rs`.
const PAGE: i64 = 128 * 584;

fn of(rows: usize) -> Given {
    given!(
        window_attention,
        0,
        rows,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        9,
        ParamIxWire(3)
    )
    .expect("a contract")
}

/// The slots of launch `n` as `name=what`, those with NULL and 0 left out.
fn slots(of: &Given, n: usize) -> Vec<String> {
    let line = &of.launches()[n];
    let (_, all) = line.split_once(": ").expect("a launch's slots");
    all.split(' ').map(str::to_string).collect()
}

#[test]
fn four_launches_as_flashmla_makes_them() {
    for rows in [1usize, 31] {
        let of = of(rows);
        let (r, all) = (rows as i64, of.launches());
        let heads = |build: &str, blocks: &str, after: &str| {
            format!("{build} [{blocks}] after [{after}]: ")
        };
        assert_eq!(all.len(), 4);
        assert!(
            all[0].starts_with(&heads("v4_block_list_i32", &format!("{r}, 1, 1"), "")),
            "{}",
            all[0]
        );
        assert!(
            all[1].starts_with(&heads("flashmla_v4_sched_window", "1, 1, 1", "0")),
            "{}",
            all[1]
        );
        assert!(
            all[2].starts_with(&heads("flashmla_v4_sparse_h64", "1, 1, 132", "0, 1")),
            "{}",
            all[2]
        );
        assert!(
            all[3].starts_with(&heads(
                "flashmla_combine_bf16_s160",
                &format!("{r}, 1, 8"),
                "0, 1, 2"
            )),
            "{}",
            all[3]
        );
        assert_eq!(
            slots(&of, 0),
            [
                "starts=starts",
                "lens=lens",
                "table=table",
                "list=list",
                "counts=counts",
                "first=first",
                "low=low",
                "listed=listed",
                "requests=32",
                "table_row=4096",
                "every=1",
                "each=128",
                "columns=128"
            ]
        );
        let has = |n: usize, want: &[String]| {
            let have = slots(&of, n);
            for w in want {
                assert!(have.contains(w), "launch {n} has no `{w}`: {have:?}");
            }
        };
        let p = |of: &[(&str, String)]| {
            of.iter()
                .map(|(n, v)| format!("params.{n}={v}"))
                .collect::<Vec<_>>()
        };
        let n = |v: i64| v.to_string();
        has(
            1,
            &p(&[
                ("b", n(r)),
                ("s_q", n(1)),
                ("block_size_topk", n(64)),
                ("fixed_overhead_num_blocks", n(5)),
                ("num_sm_parts", n(132)),
                ("topk", n(128)),
                ("topk_length", "counts".into()),
                ("tile_scheduler_metadata_ptr", "parts".into()),
                ("num_splits_ptr", "splits".into()),
            ]),
        );
        // The score's scale is 1 over the root of 512, and that times log2(e), each as the f32 that
        // the host code makes.
        let scale = 512f64.powf(-0.5);
        let bits = |x: f64| i64::from((x as f32).to_bits()).to_string();
        has(
            2,
            &p(&[
                ("b", n(r)),
                ("h_q", n(64)),
                ("d_qk", n(512)),
                ("sm_scale", bits(scale)),
                (
                    "sm_scale_div_log2",
                    bits(scale * f64::from(std::f32::consts::LOG2_E)),
                ),
                ("num_blocks", n(9)),
                ("page_block_size", n(128)),
                ("model_type", n(1)),
                ("q", "q".into()),
                ("kv", "pool".into()),
                ("indices", "list".into()),
                ("topk_length", "counts".into()),
                ("attn_sink", "sink".into()),
                ("out", "out".into()),
                ("stride_kv_block", n(PAGE)),
                ("stride_kv_row", n(584)),
                ("stride_indices_b", n(128)),
                ("stride_o_h_q", n(512)),
                ("stride_o_accum_split", n(64 * 512)),
                ("enable_split_kv", n(1)),
                ("tile_scheduler_metadata_ptr", "parts".into()),
            ]),
        );
        has(
            3,
            &p(&[
                ("h_q", n(64)),
                ("attn_sink", "sink".into()),
                ("out", "out".into()),
                ("o_accum", "part_out".into()),
            ]),
        );
        // The model has no second list here.
        assert!(!slots(&of, 2).iter().any(|s| s.contains("extra_kv")
            || s.contains("extra_topk")
            || s.contains("extra_indices")));
    }
}

#[test]
fn a_head_reads_its_window_and_its_sink() {
    let of = of(8);
    let q = "coral/attend-blocks[16 512 64 64 128 0 0 0](q, sink, ";
    let [value] = &of.values()[..] else {
        panic!("one value: {:?}", of.values())
    };
    assert!(value.starts_with(&format!("out = {q}")), "{value}");
    // Its rows by three views of the pages: 448 codes of a byte, 7 scales of a byte, 64 floats of
    // two.
    let kept: Vec<_> = of
        .contract
        .inputs
        .iter()
        .map(|i| &i.view)
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool")
        .collect();
    let shape: Vec<_> = kept
        .iter()
        .map(|v| (v.bounds[2].constant, v.cells[0].width))
        .collect();
    assert_eq!(shape, [(448, 1), (7, 1), (64, 2)]);
    let first: Vec<_> = kept
        .iter()
        .map(|v| v.cells[0].offset.linear.constant)
        .collect();
    assert_eq!(first, [0, 576 * 128, 448]);
}

/// The attention writes its result through a map of rows, of 64 heads and of 8 columns of 64
/// numbers. The start asks for a written view with these coordinates, each with its own step.
#[test]
fn the_box_that_is_written_is_a_view_of_its_own() {
    let of = of(8);
    let seen: Vec<_> = of.contract.events[2]
        .writes
        .iter()
        .filter(|v| of.name(v.write_units[0].buffer.0) == "out")
        .map(|v| {
            (
                v.bounds.iter().map(|b| b.constant).collect::<Vec<_>>(),
                v.write_units[0].offset.linear.clone(),
            )
        })
        .collect();
    let step = |d: u64, k: i64| (k, VarWire::Dim(d));
    assert_eq!(seen[0].0, [8, 1, 64 * 512]);
    assert_eq!(seen[1].0, [8, 64, 8, 64]);
    assert_eq!(
        seen[1].1,
        sum(
            0,
            &[step(0, 65_536), step(1, 1024), step(2, 128), step(3, 2)]
        )
    );
    assert_eq!(seen.len(), 2);
}

/// **The kernel loads row 127 of page 0 wherever a list names no row**: the contract says it, with
/// its scales. A new session's table is all zeros, so a page's number is asked to be 0 or more, and
/// no more than that. **Every other load goes by the list**, which the launch is given, and none by
/// the table, which it is not.
#[test]
fn the_load_of_page_0_is_declared() {
    let of = of(8);
    let reads = &of.contract.events[2].reads;
    let fixed: Vec<_> = reads
        .iter()
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool" && v.guards.is_empty())
        .map(|v| {
            (
                v.cells[0].offset.linear.constant,
                v.bounds[2].constant * v.cells[0].width as i64,
            )
        })
        .collect();
    assert_eq!(fixed, [(576 * 127, 576), (576 * 128 + 8 * 127, 8)]);
    let words = |v: &ViewWire| {
        let all = v
            .guards
            .iter()
            .chain(v.cells.iter().map(|c| &c.offset))
            .flat_map(|a| &a.words);
        all.map(|(_, w)| of.name(w.buffer.0).to_string())
            .collect::<Vec<_>>()
    };
    let by: Vec<_> = reads.iter().map(words).filter(|w| !w.is_empty()).collect();
    assert_eq!(by, [["list", "list"], ["list", "list"]]);
    let least = |f: &AssertWire| match f {
        AssertWire::AllHold { conclusion: c, .. } => match &c.words[..] {
            [(1, w)] if of.name(w.buffer.0) == "table" => Some(c.linear.constant),
            _ => None,
        },
        _ => None,
    };
    let asked: Vec<_> = of
        .contract
        .events
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter_map(least)
        .collect();
    assert!(
        !asked.is_empty() && asked.iter().all(|c| *c == 0),
        "{asked:?}"
    );
}

/// The list and the plan run in front of every attention, and each says what it leaves; the plan
/// asks for the counts' bounds, which the list leaves.
#[test]
fn the_list_and_the_plan_say_what_they_leave() {
    let variant = window_attention::variant(
        0,
        ROWS,
        8,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        9,
        ParamIxWire(3),
    )
    .expect("a row");
    assert_eq!(variant.once(), Ok(0));
    let of = of(8);
    let events = &of.contract.events;
    let left: Vec<_> = events.iter().map(|e| !e.int_post.is_empty()).collect();
    assert_eq!(left, [true, true, false, false]);
    let counts = |e: &EventWire| {
        let of = |f: &&AssertWire| matches!(f, AssertWire::AllHold { conclusion: c, .. } if c.words.iter().any(|(_, w)| of.name(w.buffer.0) == "counts"));
        e.int_pre.iter().filter(of).cloned().collect::<Vec<_>>()
    };
    let asked = counts(&events[1]);
    assert_eq!((counts(&events[0]).len(), asked.len()), (0, 2));
    assert!(asked.iter().all(|f| events[0].int_post.contains(f)));
    // The plan verifier takes an index word of a launch's views for written where a fact at that
    // launch, over one index and without a condition, speaks of its table's words from the first
    // on.
    for (n, e) in events.iter().enumerate() {
        let of_view = |v: &ViewWire| {
            let all = v
                .guards
                .iter()
                .chain(v.cells.iter().chain(&v.write_units).map(|c| &c.offset));
            all.flat_map(|a| &a.words)
                .map(|(_, w)| w.buffer.0)
                .collect::<Vec<_>>()
        };
        for word in e.reads.iter().chain(&e.writes).flat_map(of_view) {
            let first =
                |w: &WordWire| w.buffer.0 == word && w.index == sum(0, &[(1, VarWire::Dim(0))]);
            let said = |f: &AssertWire| matches!(f, AssertWire::AllHold { rank: 1, guards, conclusion: c, .. } if guards.is_empty() && c.words.iter().any(|(_, w)| first(w)));
            assert!(
                e.int_pre.iter().any(said),
                "launch {n} reads by `{}` and asks nothing of it",
                of.name(word)
            );
        }
    }
}

/// **A row reads every closed block and none that is open**: the plan verifier finds the two facts
/// by their words, in this order (`ends_facts_x` of plan-units), and refuses the reads of entries
/// where one has another. **What the plan says of each processor's share is what the attention and
/// the join ask**, word for word: the sums of a part go where it says. The attention asks the
/// counts too, by the list's own words.
#[test]
fn the_shares_are_asked_where_they_are_read() {
    let of = of(31);
    let events = &of.contract.events;
    let about = |facts: &[AssertWire], name: &str| -> Vec<AssertWire> {
        let id = format!("{:?}", BufferIxWire(of.buffer(name)));
        facts
            .iter()
            .filter(|f| format!("{f:?}").contains(&id))
            .cloned()
            .collect()
    };
    for (name, maker, readers, least) in [
        ("parts", 1, &[2, 3][..], 12),
        ("splits", 1, &[2, 3], 5),
        ("counts", 0, &[1, 2], 2),
    ] {
        let left = about(&events[maker].int_post, name);
        assert!(left.len() >= least, "{name}: {left:#?}");
        for n in readers {
            let asked = about(&events[*n].int_pre, name);
            assert!(
                !asked.is_empty() && asked.iter().all(|f| left.contains(f)),
                "launch {n}, {name}: {asked:#?}"
            );
            assert!(
                name == "counts" || asked.len() == left.len(),
                "launch {n} asks {} of {}",
                asked.len(),
                left.len()
            );
        }
    }
    // Nobody else is given them, so nobody asks.
    assert!(
        about(&events[0].int_pre, "parts").is_empty()
            && about(&events[1].int_pre, "splits").is_empty()
    );
}

#[test]
fn the_closed_blocks_are_said_in_the_plan_checks_words() {
    for (nth, block) in [(0, 4), (1, 128)] {
        let more = (
            ParamIxWire(1),
            ParamIxWire(2),
            ParamIxWire(3),
            ParamIxWire(4),
        );
        let of = given!(
            entries_attention,
            nth,
            8,
            more.0,
            32,
            more.1,
            9,
            more.2,
            9,
            more.3
        )
        .expect("a contract");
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

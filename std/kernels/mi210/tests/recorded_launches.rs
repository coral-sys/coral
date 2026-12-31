//! **The paged kernels' contracts and the rotary turn's against launches that were recorded**:
//! every one of these kernels in the frozen lowered programs of both Llama 3.1 8B plans, at each
//! class, on each rank, at the first and the last layer (`tests/data/*_launch_words.tsv`). The
//! contract's row of that build, at that class, gives the same grid, the same block and, slot by
//! slot, the same words: a number, a pointer into a buffer of the same bytes, a pointer into the
//! pool at the same byte.
//!
//! Two things differ by design. The recorded pool's pages hold the parts of 32 layers and the
//! server's one layer's, so a page's stride is 32 times ours. The recorded attention builds are
//! those without the marks on K and V (`_r32`), whose arguments are the same.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::paged::{at, over_the_pool, Maker, Paged, Steps, KV_WRITE, PAIR, PREFIX, ROTARY, UNIFIED};
use common::recorded::{numbers, recorded, slots, unlike, Recorded, Said, Word};
use common::slots::{check_slots, manifest, manifest_slots, unlisted_pointers};
use coral_plan_schema::data::*;
use std::collections::BTreeMap;

/// The layers of the recorded pool, whose parts of a page lie between two pages of one layer.
const LAYERS: i64 = 32;
/// The slots that hold the stride of a page, by the names of the builds.
const PAGE_STRIDES: [&str; 5] = [
    "block_stride",
    "stride_k_cache_0",
    "stride_v_cache_0",
    "stride_k_cache_bs",
    "stride_v_cache_bs",
];
/// The number of the pool among the recorded regions.
const POOL: u64 = 3;

/// The recorded launches of a contract, and how many there are.
const RECORDED: [(&str, Maker, usize); 5] = [
    // 17 one-GPU classes and 9 two-GPU classes on two ranks, two layers each.
    (
        include_str!("data/attention_launch_words.tsv"),
        UNIFIED,
        2 * (17 + 2 * 9),
    ),
    // 8 decode classes on two ranks: the decode at two layers, the reduce once.
    (
        include_str!("data/split_kv_launch_words.tsv"),
        PAIR,
        2 * 8 * (2 + 1),
    ),
    // 7 prompt classes on two ranks, two layers each.
    (include_str!("data/pfx_launch_words.tsv"), PREFIX, 7 * 2 * 2),
    // 17 one-GPU classes and 24 two-GPU classes on two ranks; the write at two layers, the turn
    // once for all.
    (
        include_str!("data/kv_write_launch_words.tsv"),
        KV_WRITE,
        2 * (17 + 2 * 24),
    ),
    (
        include_str!("data/rotary_launch_words.tsv"),
        ROTARY,
        17 + 2 * 24,
    ),
];

/// Whether slot `name` holds what was recorded. The layer's part of the pool starts at byte
/// `first`.
fn same(name: &str, said: Said, word: &Word, first: i64) -> bool {
    match (said, word) {
        (Said::Number { value, .. }, Word::Number(n)) if PAGE_STRIDES.contains(&name) => {
            value * LAYERS == *n
        }
        (
            Said::Pool { from: ours, .. },
            Word::Buffer {
                region: POOL, from, ..
            },
        ) => first + ours == *from,
        _ => word.is(said),
    }
}

/// What of a recorded launch the row of its build does not give, `change` made to the row first.
fn wrong(of: &Recorded, make: Maker, change: fn(&mut Paged)) -> Vec<String> {
    // Column `rows` counts the requests, column `tokens` the rows.
    let (requests, rows, layer) = (
        of.number("rows"),
        of.number("tokens"),
        of.number("variant") as i64,
    );
    let names =
        |b: &str| b == of.field("entry") || b.strip_suffix("_r32") == Some(of.field("entry"));
    let mut row = (0..)
        .map_while(|n| make(n, requests, rows))
        .find(|p| p.builds.iter().any(|b| names(b.entry)));
    let row = row
        .as_mut()
        .unwrap_or_else(|| panic!("no row of the build: {}", of.line));
    change(row);
    let (launch, build) = row
        .launches()
        .find(|(_, b)| names(b.entry))
        .expect("the launch");
    let bytes = |b| row.bytes(b);
    // The bytes of one layer's part of a page, by the stride that the launch gives in bf16 values.
    let ours = slots(build, launch, &bytes).unwrap_or_else(|why| panic!("{}: {why}", of.line));
    let stride = ours.iter().find(|(name, _)| PAGE_STRIDES.contains(name));
    let page = stride.map_or(0, |(_, s)| {
        if let Said::Number { value, .. } = s {
            2 * value
        } else {
            0
        }
    });
    let mut given = of.given("args");
    // vLLM's own count of blocks was recorded. A contract of its split pair has one more where that
    // is even (`contracts/paged/attention.rs`).
    if of.field("entry").starts_with("vua_decode_") {
        given.grid[0] += (given.grid[0] + 1) % 2;
    }
    unlike(build, launch, &bytes, &given, |name, said, word| {
        same(name, said, word, layer * page)
    })
}

#[test]
fn every_recorded_launch_is_the_contracts() {
    for (file, make, count) in RECORDED {
        let lines = recorded(file);
        assert_eq!(lines.len(), count);
        for of in lines {
            assert_eq!(
                wrong(&of, make, |_| ()),
                Vec::<String>::new(),
                "{}",
                of.line
            );
        }
    }
}

/// Planted: two unlike numbers side by side exchanged, every number one more, a wider grid, and
/// every pointer two bytes on, which is seen at each pointer. Each is seen in every launch.
#[test]
fn a_changed_launch_is_seen() {
    let changes: [fn(&mut Paged); 4] = [
        |p| {
            let number = |a: &ArgWire| match a {
                ArgWire::Scalar { value, .. } if value.linear.constant != 0 => {
                    Some(value.linear.constant)
                }
                _ => None,
            };
            for l in p.contract.events.iter_mut().flat_map(|e| &mut e.launches) {
                let unlike = |i: &usize| {
                    let two = [number(&l.args[i - 1]), number(&l.args[*i])];
                    two.iter().all(Option::is_some) && two[0] != two[1]
                };
                let i = (1..l.args.len())
                    .find(unlike)
                    .expect("two unlike numbers side by side");
                l.args.swap(i - 1, i);
            }
        },
        |p| {
            for a in p
                .contract
                .events
                .iter_mut()
                .flat_map(|e| &mut e.launches)
                .flat_map(|l| &mut l.args)
            {
                if let ArgWire::Scalar { value, .. } = a {
                    value.linear.constant += 1;
                }
            }
        },
        |p| {
            for l in p.contract.events.iter_mut().flat_map(|e| &mut e.launches) {
                l.grid[0].linear.constant += 1;
            }
        },
        |p| {
            for a in p
                .contract
                .events
                .iter_mut()
                .flat_map(|e| &mut e.launches)
                .flat_map(|l| &mut l.args)
            {
                if let ArgWire::Ptr { offset, .. } = a {
                    offset.linear.constant += 2;
                }
            }
        },
    ];
    for (file, make, _) in RECORDED {
        for of in recorded(file) {
            for (n, change) in changes.iter().enumerate() {
                assert!(
                    !wrong(&of, make, *change).is_empty(),
                    "change {n}: {}",
                    of.line
                );
            }
            let words = of.given("args").words;
            let pointers = words
                .iter()
                .filter(|w| matches!(w, Word::Buffer { .. }))
                .count();
            assert_eq!(wrong(&of, make, changes[3]).len(), pointers, "{}", of.line);
        }
    }
}

/// Every pointer of a launch is to a buffer that its event reads or writes, and the reduce waits
/// for its decode.
#[test]
fn every_pointer_is_in_the_events_views() {
    let rotary = ["ind_e15bcaed", "ind_e0025047"].into_iter().enumerate();
    let rotary = rotary.flat_map(|(n, name)| at(ROTARY, n, name, Steps::All));
    for of in over_the_pool().into_iter().chain(rotary) {
        for (i, e) in (0..).zip(&of.contract.events) {
            assert_eq!(unlisted_pointers(e), Vec::new(), "{}", of.name());
            assert_eq!(
                (e.launches.len(), &e.preds),
                (1, &(0..i).collect::<Vec<u64>>()),
                "{}",
                of.name()
            );
        }
    }
}

/// What launch `n` gives each slot: a number, or the buffer by its name in the contract, the byte
/// in it and its size.
fn told(of: &Paged, n: usize) -> BTreeMap<&'static str, String> {
    let (launch, build) = of.launches().nth(n).expect("the launch");
    let name = |buffer: u64| {
        of.buffers
            .iter()
            .find(|b| b.0 .0 == buffer)
            .expect("a buffer of the contract")
            .1
    };
    let say = |said: Said| match said {
        Said::Null => "null".to_string(),
        Said::Number { value, .. } => value.to_string(),
        Said::Buffer {
            buffer,
            from,
            bytes,
        } => format!("{} + {from} of {bytes}", name(buffer)),
        Said::Pool { buffer, from } => format!("{} + {from}", name(buffer)),
    };
    let all =
        slots(build, launch, &|b| of.bytes(b)).unwrap_or_else(|why| panic!("{}: {why}", of.name()));
    all.into_iter()
        .map(|(slot, said)| (slot, say(said)))
        .collect()
}

fn grid(of: &Paged, n: usize) -> Vec<i64> {
    numbers(&of.launches().nth(n).expect("the launch").0.grid).expect("a grid of numbers")
}

/// The bits of 1.0.
const ONE: i64 = 0x3F80_0000;

/// **The one-GPU pairs, which no record holds, launch with the unified kernel's words**: every slot
/// that both have is the same, but for the decode's output, which is null, since the reduce writes
/// it. The scales are 1, there is no soft cap, and the scratch holds a value a query head, a
/// segment and an element. The unified kernel's words are those of its own contract, with the
/// buffers' names, which a record does not have. `attention_launch_words.tsv` records that kernel
/// at each of these classes, 1 to 12 rows of as many requests, and
/// [`every_recorded_launch_is_the_contracts`] holds its contract to them.
#[test]
fn the_one_gpu_pairs_have_the_unified_kernels_words() {
    for (n, name, segments) in [
        (0, "vua_decode_bf16_qh32_g4_d128_p16_s32_r32", 32),
        (1, "vua_decode_bf16_qh32_g4_d128_p16_s16_r32", 16),
    ] {
        for pair in at(PAIR, n, name, Steps::OneEach) {
            let rows = pair.rows as i64;
            let unified = told(
                &UNIFIED(0, pair.rows, pair.rows).expect("the unified row"),
                0,
            );
            let values = rows * 32 * segments * 4;
            let own = BTreeMap::from([
                ("out_scale", ONE.to_string()),
                ("out_scale_inv", ONE.to_string()),
                ("softcap", "0".into()),
                (
                    "segm_output_ptr",
                    format!("partial + 0 of {}", values * 128),
                ),
                ("segm_max_ptr", format!("max + 0 of {values}")),
                ("segm_expsum_ptr", format!("sum + 0 of {values}")),
            ]);
            for launch in [0, 1] {
                for (slot, word) in told(&pair, launch) {
                    let known = own
                        .get(slot)
                        .or_else(|| unified.get(slot))
                        .unwrap_or_else(|| panic!("no word for {slot}"));
                    let want = if launch == 0 && slot == "output_ptr" {
                        "null"
                    } else {
                        known
                    };
                    assert_eq!(word, want, "{}, launch {launch}: {slot}", pair.name());
                }
            }
            assert_eq!(
                [grid(&pair, 0), grid(&pair, 1)],
                [
                    vec![(rows / 4 + rows) / 2 * 2 + 1, 8, segments],
                    vec![rows, 32, 1]
                ]
            );
        }
    }
}

/// **The one-GPU prefix kernel, which no record holds, launches with the unified kernel's words**,
/// slot by slot under its own names. `K` and `V`, which it never reads, are the query, and so are
/// their strides. The unified kernel's words are those of its own contract.
/// `attention_launch_words.tsv` records that kernel at each of these rows for 32 requests, and at 1
/// row of one request. So the two are compared at 32 requests, and at the one request that is
/// served.
#[test]
fn the_one_gpu_prefix_kernel_has_the_unified_kernels_words() {
    const SHARED: [(&str, &str); 26] = [
        ("Q", "query_ptr"),
        ("K", "query_ptr"),
        ("V", "query_ptr"),
        ("K_cache", "key_cache_ptr"),
        ("V_cache", "value_cache_ptr"),
        ("B_Loc", "block_tables_ptr"),
        ("sm_scale", "scale"),
        ("B_Start_Loc", "query_start_len_ptr"),
        ("B_Seqlen", "seq_lens_ptr"),
        ("Out", "output_ptr"),
        ("stride_b_loc_b", "block_table_stride"),
        ("stride_qbs", "query_stride_0"),
        ("stride_qh", "query_stride_1"),
        ("stride_kbs", "query_stride_0"),
        ("stride_kh", "query_stride_1"),
        ("stride_vbs", "query_stride_0"),
        ("stride_vh", "query_stride_1"),
        ("stride_obs", "output_stride_0"),
        ("stride_oh", "output_stride_1"),
        ("stride_k_cache_bs", "stride_k_cache_0"),
        ("stride_k_cache_h", "stride_k_cache_2"),
        ("stride_v_cache_bs", "stride_v_cache_0"),
        ("stride_v_cache_bl", "stride_v_cache_1"),
        ("stride_v_cache_h", "stride_v_cache_2"),
        ("global_scratch", "global_scratch"),
        ("profile_scratch", "profile_scratch"),
    ];
    let of_unified = BTreeMap::from(SHARED);
    // A key's elements stand in groups of 8.
    let null = || String::from("null");
    let own = [
        ("stride_k_cache_d", "8".into()),
        ("k_scale", null()),
        ("v_scale", null()),
        ("out_scale_inv", ONE.to_string()),
    ];
    let own = BTreeMap::from(own);
    let of_32 = |one: &Paged| PREFIX(0, 32, one.rows).expect("a row");
    let served = at(PREFIX, 0, "pfx_fwd_bf16_qh32_kvh8_d128_p16", Steps::All);
    let recorded: Vec<Paged> = served.iter().map(of_32).collect();
    for prefix in served.into_iter().chain(recorded) {
        let unified = told(
            &UNIFIED(0, prefix.requests, prefix.rows).expect("the unified row"),
            0,
        );
        for (slot, word) in told(&prefix, 0) {
            let want = own.get(slot).or_else(|| unified.get(of_unified.get(slot)?));
            assert_eq!(Some(&word), want, "{}: {slot}", prefix.name());
        }
        let blocks = (prefix.rows as i64 + 127) / 128;
        assert_eq!(
            grid(&prefix, 0),
            [prefix.requests as i64, 32, blocks],
            "{}",
            prefix.name()
        );
    }
}

/// A launch has an argument for each slot of its build's manifest, of the slot's kind and of its
/// width, which the records do not say. Planted: the first number of a launch in another width.
#[test]
fn every_launch_is_its_manifests() {
    let turns = (0..).map_while(|n| ROTARY(n, 1, 1));
    for of in over_the_pool().into_iter().chain(turns) {
        for (launch, build) in of.launches() {
            let manifest = manifest(build.entry);
            let slots = manifest_slots(&manifest);
            assert_eq!(
                check_slots(&launch.args, &slots),
                Ok(()),
                "{}: {}",
                of.name(),
                build.entry
            );
            let mut args = launch.args.clone();
            let at = args
                .iter()
                .position(|a| matches!(a, ArgWire::Scalar { .. }))
                .expect("a number");
            if let ArgWire::Scalar { width, .. } = &mut args[at] {
                *width = 12 - *width;
            }
            assert_eq!(
                check_slots(&args, &slots),
                Err(at),
                "{}: {}",
                of.name(),
                build.entry
            );
        }
    }
}

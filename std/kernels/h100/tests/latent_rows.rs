//! DeepSeek's latent attention for several rows a request (`latent_split`), FlashAttention-3's
//! causal build with 32 parts (`tests/flash_split.rs` has its join and the rows without a mask).
//! vLLM's host code makes the attention's arguments by formulas (`flash_fwd_launch_template.h`,
//! `mainloop_fwd_sm90_tma_gmma_ws.hpp`, `epilogue_fwd.hpp`, `tile_scheduler.hpp`). They stand here
//! once, [`host`], and are held against a struct that was recorded from that code, Qwen3.6's; no
//! such record exists of this build. Then the contract is held against them. What a row takes from
//! the cache is held against a small step worked out here.
//!
//! Not held: what the kernels do with them. Only a run on a card shows that.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::binaries::code;
use coral_kernel_h100::contracts::paged::attention::division;
use coral_kernel_h100::contracts::paged::latent_split::latent_split;
use coral_kernel_h100::pools::LATENT_16;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::*;
use hand::{PAGES, REQUESTS, ROWS, SLOTS};
use std::collections::BTreeMap;

const ATTENTION: &str = "fa3_fwd_hd64_vd512_bf16_paged_split_causal";
/// The sizes at which the contract is asked here: its variant with the build of the schedule, rows
/// and requests.
const CLASSES: [(usize, &str, usize, usize); 4] = [
    (8, "fa3_prepare_varlen_w1", 2, 1),
    (10, "fa3_prepare_varlen_w1", 8, 7),
    (13, "fa3_prepare_varlen_w1", 32, 31),
    (17, SCHEDULE, 128, 32),
];
/// The schedule's build of the last of [`CLASSES`].
const SCHEDULE: &str = "fa3_prepare_varlen_w2";
/// The variant for 16 rows.
const OF_16: usize = 11;

/// The contract at a class, and its buffers' names by number.
fn built(
    nth: usize,
    rows: usize,
    requests: usize,
) -> Result<(ContractWire, Vec<&'static str>), &'static str> {
    let variant = latent_split::variant(
        nth,
        ROWS,
        rows,
        REQUESTS,
        requests,
        PAGES,
        LATENT_16.MAX_PAGES,
        SLOTS,
    )?;
    let names: Vec<_> = variant.buffers()?.into_iter().map(|b| b.1).collect();
    Ok((variant.contract()?, names))
}

/// What a launch gives each parameter of its build `entry`: `x + bytes` for a pointer into buffer
/// `x`, else the number.
fn given(c: &ContractWire, names: &[&str], entry: &str) -> BTreeMap<String, String> {
    let build: &Binary = code::ALL
        .iter()
        .find(|b| b.entry == entry)
        .unwrap_or_else(|| panic!("no build {entry}"));
    let nth = if entry == ATTENTION { 2 } else { 0 };
    let args = &c.events[nth].launches[0].args;
    assert_eq!(args.len(), build.params.len(), "{entry}");
    let whole = |a: &AffineWire| {
        assert!(
            a.words.is_empty() && a.linear.terms.is_empty(),
            "{a:?} is no constant"
        );
        a.linear.constant
    };
    let said = |arg: &ArgWire| match arg {
        ArgWire::Null => "0".to_string(),
        ArgWire::Scalar { value, .. } => whole(value).to_string(),
        ArgWire::Ptr { buffer, offset } => {
            format!("{} + {}", names[buffer.0 as usize], whole(offset))
        }
    };
    build
        .params
        .iter()
        .map(|p| p.name.to_string())
        .zip(args.iter().map(said))
        .collect()
}

// ---------------------------------------------------------------- the attention's arguments

/// A step as vLLM's host code gets it: `Flash_fwd_params`, with the table of the rows' starts. A
/// stride is in values: from row to row, from head to head, and of the cache from page to page.
struct Call {
    rows: usize,
    requests: usize,
    /// The rows of the longest request.
    longest: usize,
    heads: usize,
    kv_heads: usize,
    /// Values of a head's query and key, and of its value.
    head: usize,
    value: usize,
    q: [usize; 2],
    /// The second query, which latent attention has.
    qv: [usize; 2],
    kv: [usize; 3],
    out: [usize; 2],
    page: usize,
    pages: usize,
    max_len: usize,
    splits: usize,
    /// The bits of the scale of the scores.
    scale: u32,
    /// The pointers that are not null.
    at: Vec<(&'static str, String)>,
}

/// The fields that the host code gives another number than 0.
fn host(c: &Call) -> BTreeMap<String, String> {
    let share = c.heads / c.kv_heads;
    let mut out: BTreeMap<String, String> =
        c.at.iter()
            .map(|(name, at)| (format!("params.{name}"), at.clone()))
            .collect();
    let mut put = |name: &str, values: &[(&str, usize)]| {
        out.extend(
            values
                .iter()
                .map(|(field, n)| (format!("params.{name}.{field}"), n.to_string())),
        );
    };
    // A tensor of rows, heads and values, and the same with the query heads of a key head as rows
    // (`PackGQA`).
    let tensor = |values: usize| [("0", c.rows), ("1", values), ("2", c.heads), ("3", 1)];
    let packed = |values: usize| {
        [
            ("0.0", share),
            ("0.1", c.rows),
            ("1", values),
            ("2", c.kv_heads),
            ("3", 1),
        ]
    };
    let strides = |[row, head]: [usize; 2]| [("0", row), ("2", head)];
    let packed_strides =
        |[row, head]: [usize; 2]| [("0.0", head), ("0.1", row), ("2", head * share)];
    put("mainloop.shape_Q", &tensor(c.head));
    put("mainloop.stride_Q", &strides(c.q));
    put("mainloop.shape_Q_packed", &packed(c.head));
    put("mainloop.stride_Q_packed", &packed_strides(c.q));
    put("mainloop.stride_Qv", &strides(c.qv));
    put("mainloop.shape_Qv_packed", &packed(c.value));
    put("mainloop.stride_Qv_packed", &packed_strides(c.qv));
    put(
        "mainloop.shape_K",
        &[
            ("0", c.page),
            ("1", c.head),
            ("2", c.kv_heads),
            ("3", c.pages),
        ],
    );
    for cache in ["mainloop.stride_K", "mainloop.stride_V"] {
        put(cache, &[("0", c.kv[0]), ("2", c.kv[1]), ("3", c.kv[2])]);
    }
    put(
        "mainloop.shape_K_new",
        &[("1", c.head), ("2", c.kv_heads), ("3", c.requests)],
    );
    put("mainloop.shape_rotary", &[("0", c.max_len)]);
    put(
        "mainloop.shape_pagetable",
        &[("0", c.requests), ("1", c.max_len / c.page)],
    );
    put("mainloop.stride_pagetable", &[("0", c.max_len / c.page)]);
    put("epilogue.shape_O", &tensor(c.value));
    put("epilogue.stride_O", &strides(c.out));
    put("epilogue.shape_O_packed", &packed(c.value));
    put("epilogue.stride_O_packed", &packed_strides(c.out));
    for shape in ["epilogue.shape_O", "epilogue.shape_O_packed"] {
        put(shape, &[("4", c.splits)]);
    }
    if c.splits > 1 {
        // vLLM lays the parts out head by head, not row by row.
        let part = [c.value, c.rows * c.value];
        put("epilogue.stride_O_partial", &strides(part));
        put("epilogue.stride_O_partial_packed", &packed_strides(part));
        for stride in [
            "epilogue.stride_O_partial",
            "epilogue.stride_O_partial_packed",
        ] {
            put(stride, &[("4", c.heads * c.rows * c.value)]);
        }
    }
    put(
        "epilogue.shape_LSE_packed",
        &[
            ("0.0", share),
            ("0.1", c.rows),
            ("1", c.kv_heads),
            ("2", 1),
            ("3", c.splits),
        ],
    );
    for (name, split) in [
        ("epilogue.stride_LSE", 0),
        ("epilogue.stride_LSE_partial", c.heads * c.rows),
    ] {
        put(name, &[("1", c.rows), ("3", split)]);
        put(
            &format!("{name}_packed"),
            &[("0.0", c.rows), ("1", c.rows * share), ("3", split)],
        );
    }
    let divisions = [
        ("mainloop.page_size_divmod", c.page),
        // Pages that are read without the copy engine have no tiles.
        ("mainloop.blockN_per_page_size_divmod", 1),
        ("mainloop.qhead_per_khead_divmod", share),
        ("epilogue.qhead_per_khead_divmod", share),
        ("scheduler.head_divmod", c.kv_heads),
        ("scheduler.nsplits_divmod", c.splits),
    ];
    for (name, by) in divisions {
        let [multiplier, shift] = division(by);
        put(
            name,
            &[
                ("divisor", by),
                ("multiplier", multiplier),
                ("shift_right", shift),
            ],
        );
    }
    let numbers = [
        ("headdim_v", c.value),
        ("softmax_scale_log2", c.scale as usize),
        ("window_size_left", c.max_len - 1),
    ];
    put(
        "mainloop",
        &[
            &numbers[..],
            &[("num_splits", c.splits), ("cp_world_size", 1)],
        ]
        .concat(),
    );
    put("hw_info", &[("sm_count", 132)]);
    let step = [
        ("num_head", c.kv_heads),
        ("num_batch", c.requests),
        ("qhead_per_khead", share),
        ("seqlen", c.longest),
    ];
    put("scheduler", &step);
    out
}

/// The parameters in which `is` is not what the host code gives for `c`. Every parameter counts:
/// one that [`host`] does not name is 0.
fn wrong_arguments(is: &BTreeMap<String, String>, c: &Call) -> Vec<String> {
    let want = host(c);
    let unknown: Vec<_> = want.keys().filter(|name| !is.contains_key(*name)).collect();
    assert!(unknown.is_empty(), "no field of the struct: {unknown:?}");
    let nothing = "0".to_string();
    let all = is
        .iter()
        .map(|(name, is)| (name, is, want.get(name).unwrap_or(&nothing)));
    all.filter(|(_, is, want)| is != want)
        .map(|(name, is, want)| format!("{name}: {is}, not {want}"))
        .collect()
}

/// A recorded launch of vLLM's: Qwen3.6 on one GPU, 4 requests with 64 rows, the longest of 61,
/// 4,096 pages of 16 positions, 32 splits.
fn recorded() -> (BTreeMap<String, String>, Call) {
    const ENTRY: &str = "fa3_fwd_hd256_bf16_paged_split_causal";
    let file = |name: &str| {
        let path = format!("{}/kernels/sm90-fa3/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    let golden = file("probe/params.golden.json");
    let one = golden
        .split("\"entry\": ")
        .find(|e| e.starts_with(&format!("\"{ENTRY}\"")))
        .expect("a recorded launch");
    let after = |key: &str| {
        one.split(&format!("\"{key}\":"))
            .nth(1)
            .unwrap_or_else(|| panic!("no {key}"))
            .trim_start()
    };
    let number = |key: &str| {
        after(key)
            .split([',', '}'])
            .next()
            .expect("a value")
            .parse::<u64>()
            .expect("a number")
    };
    let n = |key: &str| usize::try_from(number(key)).expect("a small number");
    let at =
        |field: &'static str, key: &str, bytes: u64| (field, (number(key) + bytes).to_string());
    let (rows, heads, head, page) = (
        n("total_q"),
        n("hq"),
        n("d"),
        n("max_seqlen_k") / n("width"),
    );
    let row = [heads * head, head];
    let kv_row = n("hkv") * head;
    let call = Call {
        rows,
        requests: n("b"),
        longest: n("max_seqlen_q"),
        heads,
        kv_heads: n("hkv"),
        head,
        value: head,
        q: row,
        qv: [0, 0],
        kv: [kv_row, head, page * kv_row],
        out: row,
        page,
        pages: n("num_pages"),
        max_len: n("max_seqlen_k"),
        splits: n("num_splits"),
        // The record has the scale as it was handed over; the host code takes the scores to base 2.
        scale: (f32::from_bits(number("softmax_scale_bits") as u32) * std::f32::consts::LOG2_E)
            .to_bits(),
        at: vec![
            at("mainloop.ptr_Q", "q", 0),
            at("mainloop.ptr_K", "k", 0),
            at("mainloop.ptr_V", "v", 0),
            at("mainloop.ptr_pagetable", "page_table", 0),
            at("mainloop.cu_seqlens_q", "cu_seqlens_q", 0),
            at("mainloop.seqused_k", "seqused_k", 0),
            at("epilogue.ptr_O", "out", 0),
            at("epilogue.ptr_O_partial", "oaccum", 0),
            at("epilogue.ptr_LSE", "lse", 0),
            at("epilogue.ptr_LSE_partial", "lseaccum", 0),
            at("epilogue.cu_seqlens", "cu_seqlens_q", 0),
            at("scheduler.cu_seqlens", "cu_seqlens_q", 0),
            // One buffer: the rows, the splits and the heads in the cache of each of 4 requests,
            // then the counter of tiles.
            at("scheduler.prepare_seqlen_q_ptr", "sched", 0),
            at("scheduler.num_splits_dynamic_ptr", "sched", 16),
            at("scheduler.num_nheads_in_l2_ptr", "sched", 32),
            at("scheduler.tile_count_semaphore", "sched", 48),
        ],
    };
    let hex = after("params_hex").trim_start_matches('"');
    let byte = |i: usize| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("a byte");
    let mut out = BTreeMap::new();
    for line in file(&format!("structs/{ENTRY}.fields"))
        .lines()
        .filter(|l| l.starts_with("field "))
    {
        let [_, _, from, kind, name, ..] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("{line}")
        };
        let from: usize = from.parse().expect("an offset");
        let wide = match kind {
            "ptr" | "i64" => 8,
            "i32" | "u32" | "f32" => 4,
            "bool" => 1,
            "tmap_unread" => continue,
            other => panic!("{other}: {line}"),
        };
        let value = (0..wide).fold(0u64, |n, i| n | u64::from(byte(from + i)) << (8 * i));
        out.insert(format!("params.{name}"), value.to_string());
    }
    (out, call)
}

/// The control of [`host`]: vLLM's own struct, all 186 fields; and with another number of rows the
/// fields that count rows.
#[test]
fn the_formulas_give_what_vllm_s_host_code_gave() {
    let (is, mut call) = recorded();
    assert_eq!(is.len(), 186, "every field of the struct");
    assert_eq!(wrong_arguments(&is, &call), [""; 0]);
    call.rows += 1;
    let wrong = wrong_arguments(&is, &call);
    assert!(
        wrong.contains(&"params.mainloop.shape_Q.0: 64, not 65".to_string()),
        "{wrong:?}"
    );
}

/// DeepSeek's step in vLLM's words: 16 heads over one key head, 64 values a query and key, 512 a
/// latent. A row of the queries has 192 values a head, of which the attention's own begin at the
/// 129th; a cell of the cache 576, the latent first.
fn deepseek(rows: usize, requests: usize) -> Call {
    let at =
        |field: &'static str, buffer: &str, bytes: usize| (field, format!("{buffer} + {bytes}"));
    Call {
        rows,
        requests,
        // vLLM gives the longest request's rows. We give all: no kernel reads it where it has the
        // starts.
        longest: rows,
        heads: 16,
        kv_heads: 1,
        head: 64,
        value: 512,
        q: [16 * 192, 192],
        qv: [16 * 512, 512],
        kv: [576, 576, 16 * 576],
        out: [16 * 512, 512],
        page: 16,
        pages: LATENT_16.MAX_PAGES,
        max_len: 163_840,
        splits: 32,
        scale: coral_kernel_h100::pools::latent_scale_log2(&LATENT_16).to_bits(),
        at: vec![
            at("mainloop.ptr_Q", "q", 256),
            at("mainloop.ptr_Qv", "absorbed", 0),
            at("mainloop.ptr_K", "pool", 1024),
            at("mainloop.ptr_V", "pool", 0),
            at("mainloop.ptr_pagetable", "table", 0),
            at("mainloop.cu_seqlens_q", "starts", 0),
            at("mainloop.seqused_k", "lens", 0),
            at("epilogue.ptr_O", "mixed", 0),
            at("epilogue.ptr_O_partial", "partial", 0),
            at("epilogue.ptr_LSE", "lse", 0),
            at("epilogue.ptr_LSE_partial", "sums", 0),
            at("epilogue.cu_seqlens", "starts", 0),
            at("scheduler.cu_seqlens", "starts", 0),
            at("scheduler.prepare_seqlen_q_ptr", "lengths", 0),
            at("scheduler.num_splits_dynamic_ptr", "splits", 0),
            at("scheduler.num_nheads_in_l2_ptr", "near", 0),
            at("scheduler.tile_count_semaphore", "counter", 0),
        ],
    }
}

#[test]
fn the_attention_gets_what_vllm_s_host_code_would_give() -> Result<(), &'static str> {
    for (nth, _, rows, requests) in CLASSES {
        let (c, names) = built(nth, rows, requests)?;
        let is = given(&c, &names, ATTENTION);
        assert_eq!(
            wrong_arguments(&is, &deepseek(rows, requests)),
            [""; 0],
            "{rows} rows"
        );
        let launch = &c.events[2].launches[0];
        let numbers =
            |all: &[AffineWire]| all.iter().map(|a| a.linear.constant).collect::<Vec<_>>();
        assert_eq!(
            (numbers(&launch.grid), numbers(&launch.block)),
            (vec![132, 1, 1], vec![384, 1, 1])
        );
        // The schedule, the queries on the latents' side, the attention, the join, the values: each
        // behind all before it.
        let order: Vec<_> = c.events.iter().map(|e| e.preds.clone()).collect();
        assert_eq!(
            order,
            [vec![], vec![0], vec![0, 1], vec![0, 1, 2], vec![0, 1, 2, 3]]
        );
    }
    Ok(())
}

/// The parameters of the schedule that differ from what its source asks for
/// (`flash_prepare_scheduler.cu`), each with ours and what it should be. The cache is counted as 32
/// MiB over 16 query heads, in tiles of 64 cells of 576 bf16: 28 and a rest. What is not named is
/// null or 0.
fn wrong_schedule(is: &BTreeMap<String, String>, rows: usize, requests: usize) -> Vec<String> {
    let want: BTreeMap<&str, String> = BTreeMap::from([
        ("seqlen_q_static", rows.to_string()),
        ("seqlen_k_static", "163840".into()),
        ("cu_seqlens_q", "starts + 0".into()),
        ("seqused_k", "lens + 0".into()),
        ("num_batch", requests.to_string()),
        ("num_head", "1".into()),
        ("qhead_per_khead", "16".into()),
        // vLLM has one part a core at every size; ours at some sizes two, as the contract says.
        ("num_sm", hand::cut_for(rows).to_string()),
        ("num_splits_static", "32".into()),
        ("blockm_divmod.divisor", "64".into()),
        ("blockm_divmod.multiplier", "2147483648".into()),
        ("blockm_divmod.shift_right", "5".into()),
        ("blockn_divmod.divisor", "64".into()),
        ("blockn_divmod.multiplier", "2147483648".into()),
        ("blockn_divmod.shift_right", "5".into()),
        ("tile_count_semaphore", "counter + 0".into()),
        ("prepare_seqlen_q_ptr", "lengths + 0".into()),
        ("num_splits_dynamic_ptr", "splits + 0".into()),
        ("num_nheads_in_l2_ptr", "near + 0".into()),
        ("is_causal", "1".into()),
        ("packgqa", "1".into()),
        ("max_kvblocks_in_l2", "28".into()),
    ]);
    assert!(
        want.keys().all(|name| is.contains_key(*name)),
        "each is a parameter of the build"
    );
    let nothing = "0".to_string();
    let all = is
        .iter()
        .map(|(name, is)| (name, is, want.get(name.as_str()).unwrap_or(&nothing)));
    all.filter(|(_, is, want)| is != want)
        .map(|(name, is, want)| format!("{name}: {is}, not {want}"))
        .collect()
}

#[test]
fn the_schedule_is_for_tiles_of_64_rows_and_64_keys() -> Result<(), &'static str> {
    for (nth, schedule, rows, requests) in CLASSES {
        let (c, names) = built(nth, rows, requests)?;
        assert_eq!(
            wrong_schedule(&given(&c, &names, schedule), rows, requests),
            [""; 0],
            "{rows} rows"
        );
    }
    Ok(())
}

/// Planted in the launches: the latent and the key of a cell exchanged; the splits read where the
/// rows of each request stand; a counter of tiles that nobody sets to 0; the starts left out, by
/// which row `t` would be request `t`'s; and a schedule without the causal mask.
#[test]
fn a_launch_with_another_word_is_named() -> Result<(), &'static str> {
    let (c, names) = built(17, 128, 32)?;
    let place = |entry: &str, name: &str| {
        let build = code::ALL
            .iter()
            .find(|b| b.entry == entry)
            .expect("a build");
        build
            .params
            .iter()
            .position(|p| p.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    };
    let attention = |change: &dyn Fn(&mut Vec<ArgWire>)| {
        let mut c = c.clone();
        change(&mut c.events[2].launches[0].args);
        wrong_arguments(&given(&c, &names, ATTENTION), &deepseek(128, 32))
    };
    let (keys, latents) = ("params.mainloop.ptr_K", "params.mainloop.ptr_V");
    assert_eq!(
        attention(&|a| a.swap(place(ATTENTION, keys), place(ATTENTION, latents))),
        [
            format!("{keys}: pool + 0, not pool + 1024"),
            format!("{latents}: pool + 1024, not pool + 0")
        ]
    );
    let (lengths, splits) = (
        "params.scheduler.prepare_seqlen_q_ptr",
        "params.scheduler.num_splits_dynamic_ptr",
    );
    assert_eq!(
        attention(&|a| a.swap(place(ATTENTION, lengths), place(ATTENTION, splits))),
        [
            format!("{splits}: lengths + 0, not splits + 0"),
            format!("{lengths}: splits + 0, not lengths + 0")
        ]
    );
    let starts = "params.mainloop.cu_seqlens_q";
    assert_eq!(
        attention(&|a| a[place(ATTENTION, starts)] = ArgWire::Null),
        [format!("{starts}: 0, not starts + 0")]
    );
    let schedule = |name: &str| {
        let mut c = c.clone();
        c.events[0].launches[0].args[place(SCHEDULE, name)] = ArgWire::Null;
        wrong_schedule(&given(&c, &names, SCHEDULE), 128, 32)
    };
    assert_eq!(
        schedule("tile_count_semaphore"),
        ["tile_count_semaphore: 0, not counter + 0"]
    );
    assert_eq!(schedule("is_causal"), ["is_causal: 0, not 1"]);
    Ok(())
}

// ---------------------------------------------------------------- what a row takes

/// A step of 4 live requests of 6, as (positions, rows). The second has no row and stands before
/// two that have some.
const STEP: [(i64, i64); 4] = [(70, 3), (100, 0), (65, 1), (130, 6)];
const LIVE_ROWS: i64 = 10;
/// Bytes of a cell and of a page of 16; and the table's row.
const CELL: i64 = 1152;
const PAGE_BYTES: i64 = 18_432;
const TABLE_ROW: i64 = 10_240;

/// The page of position `j` of request `r`: a page of its own for each request and each 16
/// positions.
fn page(r: i64, j: i64) -> i64 {
    100 + 20 * r + j / 16
}

/// Word `at` of a table of the step.
fn word(name: &str, at: i64) -> i64 {
    let of = |r: i64| {
        usize::try_from(r)
            .ok()
            .and_then(|r| STEP.get(r))
            .copied()
            .unwrap_or((0, 0))
    };
    match name {
        "lens" => of(at).0,
        "starts" => (0..at).map(|r| of(r).1).sum(),
        "table" => page(at / TABLE_ROW, at % TABLE_ROW * 16),
        other => panic!("no table {other}"),
    }
}

fn value(a: &AffineWire, at: &[i64], names: &[&str]) -> i64 {
    let of = |l: &LinearWire| {
        let term = |(by, x): &(i64, VarWire)| match x {
            VarWire::Dim(d) => by * at[*d as usize],
            VarWire::Param(p) if *p == ROWS => by * LIVE_ROWS,
            VarWire::Param(p) if *p == REQUESTS => by * STEP.len() as i64,
            other => panic!("{other:?}"),
        };
        l.constant + l.terms.iter().map(term).sum::<i64>()
    };
    of(&a.linear)
        + a.words
            .iter()
            .map(|(by, w)| by * word(names[w.buffer.0 as usize], of(&w.index)))
            .sum::<i64>()
}

/// The points at which `view` names a cell: row, position, request, and the first byte. The first
/// value of a row alone.
fn cells(view: &ViewWire, names: &[&str]) -> Vec<[i64; 4]> {
    let mut out = vec![];
    for (t, r) in (0..LIVE_ROWS).flat_map(|t| (0..STEP.len() as i64).map(move |r| (t, r))) {
        for j in 0..256 {
            let at = [t, j, 0, r, j / 16, j % 16];
            if view.guards.iter().all(|g| value(g, &at, names) >= 0) {
                out.push([t, j, r, value(&view.cells[0].offset, &at, names)]);
            }
        }
    }
    out
}

/// By hand: for row `t` of request `r`, whose own position is `own`, the positions
/// `of(own, positions)`, and where they stand.
fn right(from: i64, of: impl Fn(i64, i64) -> std::ops::Range<i64>) -> Vec<[i64; 4]> {
    let mut out = vec![];
    let mut t = 0;
    for (r, (held, rows)) in (0..).zip(STEP) {
        for own in held - rows..held {
            out.extend(
                of(own, held).map(|j| [t, j, r, PAGE_BYTES * page(r, j) + CELL * (j % 16) + from]),
            );
            t += 1;
        }
    }
    out
}

/// The views of the cache among the contract's inputs: the latents', then the keys'.
fn ports<'a>(c: &'a mut ContractWire, names: &[&str]) -> Vec<&'a mut ViewWire> {
    let mut all: Vec<_> = c.inputs.iter_mut().map(|i| &mut i.view).collect();
    all.retain(|v| names[v.cells[0].buffer.0 as usize] == "pool");
    all.sort_by_key(|v| v.cells[0].offset.linear.constant);
    all
}

/// The ports take the right cells, else the first that differs.
fn takes(c: &mut ContractWire, names: &[&str]) -> Result<(), String> {
    let ports = ports(c, names);
    assert_eq!(ports.len(), 2);
    for (view, from) in ports.iter().zip([0, 1024]) {
        let (is, want) = (cells(view, names), right(from, |own, _| 0..own + 1));
        if let Some(odd) = is
            .iter()
            .find(|x| !want.contains(x))
            .or(want.iter().find(|x| !is.contains(x)))
        {
            return Err(format!("from {from}: {odd:?}"));
        }
    }
    Ok(())
}

/// Every row its own request's positions up to its own. Planted: one position more; and the page of
/// the next request's row of the table.
#[test]
fn a_row_takes_its_own_requests_positions_up_to_its_own() -> Result<(), &'static str> {
    let (mut c, names) = built(OF_16, 16, 6)?;
    assert_eq!(takes(&mut c, &names), Ok(()));
    let mut further = c.clone();
    let of_the_row =
        |g: &&mut AffineWire| g.words.len() == 2 && g.linear.terms.contains(&(1, VarWire::Dim(0)));
    ports(&mut further, &names)[1]
        .guards
        .iter_mut()
        .filter(of_the_row)
        .for_each(|g| g.linear.constant += 1);
    assert_eq!(
        takes(&mut further, &names),
        Err(format!(
            "from 1024: [0, 68, 0, {}]",
            PAGE_BYTES * 104 + CELL * 4 + 1024
        ))
    );
    let mut neighbour = c.clone();
    ports(&mut neighbour, &names)[0].cells[0].offset.words[0]
        .1
        .index
        .constant += TABLE_ROW;
    assert_eq!(
        takes(&mut neighbour, &names),
        Err(format!("from 0: [0, 0, 0, {}]", PAGE_BYTES * 120))
    );
    Ok(())
}

/// How far behind its own position a row's tile loads, at most, by the bounds of the attention's
/// loop (`block.h`, `get_n_block_min_max`): 4 rows a tile, 64 keys. And the masked cells are the
/// latents that far behind, below the request's length.
#[test]
fn the_masked_cells_reach_as_far_as_a_tile_loads() -> Result<(), &'static str> {
    let up = |n: i64| (n + 63) / 64 * 64;
    let mut most = 0;
    for held in 1..260_i64 {
        for rows in 1..=held.min(130) {
            for t in 0..rows {
                // The tile's last row, by the kernel, also where the request has fewer; and the end
                // of its keys' tile, cut at the length.
                let last = t / 4 * 4 + 3;
                let loaded = up(held - rows + last + 1).min(up(held)).min(held);
                most = most.max(loaded - 1 - (held - rows + t));
            }
        }
    }
    assert_eq!(most, 66);
    let variant = latent_split::variant(
        OF_16,
        ROWS,
        16,
        REQUESTS,
        6,
        PAGES,
        LATENT_16.MAX_PAGES,
        SLOTS,
    )?;
    let names: Vec<_> = variant.buffers()?.into_iter().map(|b| b.1).collect();
    let [masked] = &variant.masked()?[..] else {
        panic!("one view")
    };
    assert_eq!(
        cells(masked, &names),
        right(0, |own, held| own + 1..held.min(own + most + 1))
    );
    Ok(())
}

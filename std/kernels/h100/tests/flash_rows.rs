//! Qwen3.6's attention for several rows a request, FlashAttention-3 at 256 values a head with one
//! split. The attention's arguments are held against a launch of vLLM's own whose struct was
//! recorded from its host code (`kernels/sm90-fa3/probe/params.golden.json`), those of the schedule
//! against numbers from `flash_prepare_scheduler.cu`, and the keys and values that a row takes
//! against a small step worked out here.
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
use coral_kernel_h100::contracts::paged::flash_rows::{flash_rows, M128};
use coral_kernel_h100::pools::{most_pages, HEADS_16_2};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::*;
use hand::{PAGES, REQUESTS, ROWS, SLOTS};
use std::collections::BTreeMap;

const FORWARD: &str = "fa3_fwd_hd256_bf16_paged_split_causal";
const SCHEDULE: &str = "fa3_prepare_varlen_w2";
/// The classes: 32 requests in so many rows.
const CLASSES: [usize; 2] = [512, 2048];
/// Bytes of a page of 64 positions: the keys of 2 heads of 256 bf16, then the values.
const PAGE: i64 = 64;
const PAGE_BYTES: i64 = 131_072;
const V_AT: i64 = 65_536;
const ROW_BYTES: i64 = 1024;
const TABLE_ROW: i64 = 4096;

/// The contract at a class, and its buffers' names by number.
fn built(rows: usize, requests: usize) -> Result<(ContractWire, Vec<&'static str>), &'static str> {
    let variant = flash_rows::variant(
        0,
        ROWS,
        rows,
        REQUESTS,
        requests,
        PAGES,
        most_pages(&HEADS_16_2),
        SLOTS,
    )?;
    let names: Vec<_> = variant.buffers()?.into_iter().map(|b| b.1).collect();
    Ok((variant.contract()?, names))
}

/// What launch `nth` gives each parameter of `entry`, by its name: `x + bytes` for a pointer into
/// buffer `x`, else the number.
fn given(
    c: &ContractWire,
    names: &[&str],
    nth: usize,
    entry: &str,
) -> BTreeMap<&'static str, String> {
    let build: &Binary = code::ALL
        .iter()
        .find(|b| b.entry == entry)
        .unwrap_or_else(|| panic!("no build {entry}"));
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
        .map(|p| p.name)
        .zip(args.iter().map(said))
        .collect()
}

// ---------------------------------------------------------------- the arguments

/// The recorded launch: 4 requests with 64 rows in all, the longest of 61; 4,096 pages of 16
/// positions, a table row of 2,048 words, up to 32,768 positions, 32 splits. The model is Qwen3.6
/// on one GPU, 16 query and 2 key heads. Each parameter by its name: a number, or a buffer's name
/// with the bytes from its start.
fn recorded() -> BTreeMap<String, String> {
    let at = |file: &str| {
        let path = format!("{}/kernels/sm90-fa3/{file}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    let golden = at("probe/params.golden.json");
    let one = golden
        .split("\"entry\": ")
        .find(|e| e.starts_with(&format!("\"{FORWARD}\"")))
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
    assert_eq!(
        [
            "b",
            "total_q",
            "max_seqlen_q",
            "max_seqlen_k",
            "num_pages",
            "width",
            "num_splits",
            "hq",
            "hkv",
            "d"
        ]
        .map(number),
        [4, 64, 61, 32_768, 4096, 2048, 32, 16, 2, 256]
    );
    let buffers = [
        "q",
        "k",
        "v",
        "out",
        "lse",
        "cu_seqlens_q",
        "seqused_k",
        "page_table",
        "sched",
        "oaccum",
        "lseaccum",
    ]
    .map(|name| (number(name), name));
    let hex = after("params_hex").trim_start_matches('"');
    let byte = |i: usize| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("a byte");
    let mut out = BTreeMap::new();
    for line in at(&format!("structs/{FORWARD}.fields"))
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
        let said = match buffers.iter().filter(|b| b.0 <= value).max() {
            Some((start, buffer)) if kind == "ptr" => format!("{buffer} + {}", value - start),
            _ => value.to_string(),
        };
        out.insert(format!("params.{name}"), said);
    }
    out
}

/// What a class of `rows` rows and 32 requests gives where the recorded step gave `was`: every
/// parameter that differs, with why.
fn ours(name: &str, was: &str, rows: usize) -> String {
    let short = name.trim_start_matches("params.");
    let count = |n: usize| n.to_string();
    match (short, was) {
        // The rows of the step.
        (
            "mainloop.shape_Q.0" | "mainloop.shape_Q_packed.0.1" | "mainloop.shape_Qv_packed.0.1",
            "64",
        ) => count(rows),
        (
            "epilogue.shape_O.0" | "epilogue.shape_O_packed.0.1" | "epilogue.shape_LSE_packed.0.1",
            "64",
        ) => count(rows),
        ("epilogue.stride_LSE.1" | "epilogue.stride_LSE_packed.0.0", "64") => count(rows),
        ("epilogue.stride_LSE_partial.1" | "epilogue.stride_LSE_partial_packed.0.0", "64") => {
            count(rows)
        }
        ("epilogue.stride_LSE_packed.1" | "epilogue.stride_LSE_partial_packed.1", "512") => {
            count(8 * rows)
        }
        ("epilogue.stride_LSE_partial.3" | "epilogue.stride_LSE_partial_packed.3", "1024") => {
            count(16 * rows)
        }
        // The rows of the longest request: we give all. No kernel reads it where it has the starts.
        ("scheduler.seqlen", "61") => count(rows),
        // The requests.
        ("mainloop.shape_K_new.3" | "mainloop.shape_pagetable.0" | "scheduler.num_batch", "4") => {
            count(32)
        }
        // The longest request: a window as long as any, which the causal build does not have, and
        // the table's row.
        ("mainloop.shape_rotary.0", "32768") => "262144".into(),
        ("mainloop.window_size_left", "32767") => "262143".into(),
        ("mainloop.shape_pagetable.1" | "mainloop.stride_pagetable.0", "2048") => "4096".into(),
        // Pages of 64 positions, not of 16; and from page to page the keys and the values, which
        // vLLM has in two buffers.
        ("mainloop.shape_K.0" | "mainloop.page_size_divmod.divisor", "16") => "64".into(),
        ("mainloop.page_size_divmod.shift_right", "3") => "5".into(),
        ("mainloop.stride_K.3" | "mainloop.stride_V.3", "8192") => "65536".into(),
        ("mainloop.shape_K.3", "4096") => most_pages(&HEADS_16_2).to_string(),
        // One split, so no parts.
        ("mainloop.num_splits" | "scheduler.nsplits_divmod.divisor", "32") => "1".into(),
        (
            "epilogue.shape_O.4" | "epilogue.shape_O_packed.4" | "epilogue.shape_LSE_packed.3",
            "32",
        ) => "1".into(),
        ("scheduler.nsplits_divmod.multiplier" | "scheduler.nsplits_divmod.shift_right", _) => {
            "0".into()
        }
        (part, _)
            if part.starts_with("epilogue.ptr_O_partial")
                || part.starts_with("epilogue.stride_O_partial") =>
        {
            "0".into()
        }
        ("epilogue.ptr_LSE_partial", _) => "0".into(),
        // The buffers, by our names.
        (_, "k + 0") => "kv + 0".into(),
        (_, "v + 0") => format!("kv + {V_AT}"),
        (_, "page_table + 0") => "table + 0".into(),
        (_, "seqused_k + 0") => "lens + 0".into(),
        (_, "cu_seqlens_q + 0") => "starts + 0".into(),
        // vLLM's schedule is one buffer: the rows, the splits and the heads in the cache of 4
        // requests, then the counter.
        (_, "sched + 0") => "lengths + 0".into(),
        (_, "sched + 16") => "splits + 0".into(),
        (_, "sched + 32") => "near + 0".into(),
        (_, "sched + 48") => "counter + 0".into(),
        _ => was.to_string(),
    }
}

/// The parameters of the attention that differ from vLLM's, each with ours and what it should be.
fn wrong_arguments(c: &ContractWire, names: &[&str], rows: usize) -> Vec<String> {
    let (mine, theirs) = (given(c, names, 1, FORWARD), recorded());
    let known: Vec<_> = mine.keys().filter(|n| theirs.contains_key(**n)).collect();
    assert_eq!(
        (known.len(), theirs.len()),
        (theirs.len(), 186),
        "every field of the struct"
    );
    let off = theirs
        .iter()
        .map(|(name, was)| (name, &mine[name.as_str()], ours(name, was, rows)));
    off.filter(|(_, is, should)| *is != should)
        .map(|(name, is, should)| format!("{name}: {is}, not {should}"))
        .collect()
}

#[test]
fn the_attention_gets_what_vllm_gives_it() -> Result<(), &'static str> {
    for rows in CLASSES {
        let (c, names) = built(rows, 32)?;
        assert_eq!(wrong_arguments(&c, &names, rows), [""; 0], "{rows} rows");
        let launch = &c.events[1].launches[0];
        let numbers =
            |all: &[AffineWire]| all.iter().map(|a| a.linear.constant).collect::<Vec<_>>();
        // A block for each core, of two groups of 128 threads and one of 128 that loads.
        assert_eq!(
            (numbers(&launch.grid), numbers(&launch.block)),
            (vec![132, 1, 1], vec![384, 1, 1])
        );
        assert_eq!(
            c.events[1].preds,
            [0],
            "the attention waits for its schedule"
        );
    }
    Ok(())
}

/// The parameters of the schedule that differ from what its source asks for at a class, each with
/// ours and what it should be. A warp takes 31 requests, so 32 need the build of two. 80 is no
/// power of two: the multiplier is 2^38 / 80, rounded up. The cache is counted as 32 MiB over 8
/// query heads, in tiles of 80 keys and values of 256 bf16: 51 and a rest. What is not named here
/// is null or 0.
fn wrong_schedule(c: &ContractWire, names: &[&str], rows: usize) -> Vec<String> {
    let want: BTreeMap<&str, String> = BTreeMap::from([
        ("seqlen_q_static", rows.to_string()),
        ("seqlen_k_static", "262144".into()),
        ("cu_seqlens_q", "starts + 0".into()),
        ("seqused_k", "lens + 0".into()),
        ("num_batch", "32".into()),
        ("num_head", "2".into()),
        ("qhead_per_khead", "8".into()),
        ("num_sm", "132".into()),
        ("num_splits_static", "1".into()),
        ("blockm_divmod.divisor", "128".into()),
        ("blockm_divmod.multiplier", "2147483648".into()),
        ("blockm_divmod.shift_right", "6".into()),
        ("blockn_divmod.divisor", "80".into()),
        ("blockn_divmod.multiplier", "3435973837".into()),
        ("blockn_divmod.shift_right", "6".into()),
        ("tile_count_semaphore", "counter + 0".into()),
        ("prepare_seqlen_q_ptr", "lengths + 0".into()),
        ("num_splits_dynamic_ptr", "splits + 0".into()),
        ("num_nheads_in_l2_ptr", "near + 0".into()),
        ("is_causal", "1".into()),
        ("packgqa", "1".into()),
        ("max_kvblocks_in_l2", "51".into()),
    ]);
    let is = given(c, names, 0, SCHEDULE);
    assert!(
        want.keys().all(|name| is.contains_key(name)),
        "each is a parameter of the build"
    );
    let nothing = "0".to_string();
    let all = is
        .into_iter()
        .map(|(name, is)| (name, is, want.get(name).unwrap_or(&nothing)));
    all.filter(|(_, is, should)| is != *should)
        .map(|(name, is, should)| format!("{name}: {is}, not {should}"))
        .collect()
}

#[test]
fn the_schedule_is_for_tiles_of_128_rows_and_80_keys() -> Result<(), &'static str> {
    for rows in CLASSES {
        let (c, names) = built(rows, 32)?;
        assert_eq!(wrong_schedule(&c, &names, rows), [""; 0], "{rows} rows");
        let launch = &c.events[0].launches[0];
        assert_eq!(
            (
                launch.grid[0].linear.constant,
                launch.block[0].linear.constant
            ),
            (1, 64)
        );
    }
    Ok(())
}

/// The kernels multiply, keep the upper 32 bits and shift. For every length that a request can
/// have, and up to a tile more, that is the division by 80; and the divisors that Llama's contract
/// gives keep their words.
#[test]
fn the_words_of_a_division_divide() {
    let [by, shift] = division(80);
    for n in 0..HEADS_16_2.MAX_LEN + 80 {
        assert_eq!((n * by) >> 32 >> shift, n / 80, "{n}");
    }
    assert_eq!(
        [1, 2, 8, 64, 128].map(division),
        [
            [0, 0],
            [1 << 31, 0],
            [1 << 31, 2],
            [1 << 31, 5],
            [1 << 31, 6]
        ]
    );
}

/// 62 requests are the most that the schedule's build of 64 threads plans: the last of each 32
/// serves none. A class with more has a contract that asks for what never holds, a number below 0
/// to be 0 or more, so the plan verifier refuses it.
#[test]
fn a_class_with_more_requests_than_the_schedule_plans_asks_the_impossible(
) -> Result<(), &'static str> {
    let impossible = |requests| -> Result<Vec<i64>, &'static str> {
        let c = built(512, requests)?.0;
        let below = |f: &AssertWire| match f {
            AssertWire::AllHold {
                bounds,
                conclusion: AffineWire { linear, words },
                ..
            } if bounds.is_empty()
                && words.is_empty()
                && linear.terms.is_empty()
                && linear.constant < 0 =>
            {
                Some(linear.constant)
            }
            _ => None,
        };
        Ok(c.events[0].int_pre.iter().filter_map(below).collect())
    };
    assert_eq!(
        (impossible(32)?, impossible(62)?, impossible(63)?),
        (vec![], vec![], vec![-1])
    );
    Ok(())
}

// ---------------------------------------------------------------- what a row takes

/// A step of 4 live requests of 6, as (positions, rows). The second has no row and stands before
/// two that have some.
const STEP: [(i64, i64); 4] = [(70, 3), (100, 0), (65, 1), (130, 4)];
const LIVE_ROWS: i64 = 8;

/// The page of position `j` of request `r`: a page of its own for each request and each 64
/// positions.
fn page(r: i64, j: i64) -> i64 {
    100 + 10 * r + j / PAGE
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
        "table" => page(at / TABLE_ROW, at % TABLE_ROW * PAGE),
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

/// The points at which `view` names a cell: row, position, request, and the cell's first byte. A
/// position fixes the page of the request and the row in it, which are coordinates of their own.
/// The first value of a row alone.
fn cells(view: &ViewWire, names: &[&str]) -> Vec<[i64; 4]> {
    let mut out = vec![];
    for t in 0..LIVE_ROWS {
        for r in 0..STEP.len() as i64 {
            for j in 0..256 {
                let at = [t, j, 0, r, j / PAGE, j % PAGE];
                if view.guards.iter().all(|g| value(g, &at, names) >= 0) {
                    out.push([t, j, r, value(&view.cells[0].offset, &at, names)]);
                }
            }
        }
    }
    out
}

/// What the rows of the step take from the pool, by hand: row `t` of request `r` its request's
/// positions up to its own.
fn right(from: i64) -> Vec<[i64; 4]> {
    let mut out = vec![];
    let mut t = 0;
    for (r, (held, rows)) in (0..).zip(STEP) {
        for own in held - rows..held {
            out.extend((0..=own).map(|j| {
                [
                    t,
                    j,
                    r,
                    PAGE_BYTES * page(r, j) + from + ROW_BYTES * (j % PAGE),
                ]
            }));
            t += 1;
        }
    }
    out
}

/// The port of the keys or the values takes the right cells, else the first that differs.
fn takes(c: &ContractWire, names: &[&str]) -> Result<(), String> {
    for (nth, from) in [(1, 0), (2, V_AT)] {
        let (is, should) = (cells(&c.inputs[nth].view, names), right(from));
        if let Some(odd) = is
            .iter()
            .find(|x| !should.contains(x))
            .or(should.iter().find(|x| !is.contains(x)))
        {
            return Err(format!("input {nth}: {odd:?}"));
        }
    }
    Ok(())
}

#[test]
fn a_row_takes_its_own_requests_positions_up_to_its_own() -> Result<(), String> {
    let (mut c, names) = built(16, 6)?;
    takes(&c, &names)?;
    // The control: the keys in the place of the values.
    c.inputs.swap(1, 2);
    assert!(takes(&c, &names).is_err());
    Ok(())
}

/// Planted in the contract: the page of the next request's row of the table; one position more than
/// the row's own; a row that counts to the request before the empty one as well.
#[test]
fn a_row_that_takes_another_cell_is_found() -> Result<(), &'static str> {
    let (c, names) = built(16, 6)?;
    let planted = |change: &dyn Fn(&mut ViewWire)| {
        let mut c = c.clone();
        change(&mut c.inputs[2].view);
        assert_ne!(
            c.inputs[2],
            built(16, 6).expect("the contract").0.inputs[2],
            "the plant changes nothing"
        );
        takes(&c, &names).expect_err("not found")
    };
    let neighbour = planted(&|v| v.cells[0].offset.words[0].1.index.constant += TABLE_ROW);
    assert_eq!(
        neighbour,
        format!("input 2: [0, 0, 0, {}]", PAGE_BYTES * page(1, 0) + V_AT)
    );
    // The guards in the text's order: the row is the request's (two), the position is not behind
    // the row's own.
    let is = |g: &AffineWire, words: usize, t: i64| {
        g.words.len() == words && g.linear.terms.contains(&(t, VarWire::Dim(0)))
    };
    let next_seen = planted(&|v| {
        v.guards
            .iter_mut()
            .filter(|g| is(g, 2, 1))
            .for_each(|g| g.linear.constant += 1);
    });
    assert_eq!(
        next_seen,
        format!(
            "input 2: [0, 68, 0, {}]",
            PAGE_BYTES * page(0, 68) + V_AT + ROW_BYTES * 4
        )
    );
    // `t <= starts[r + 1]`: row 3 is the third request's, and would be the first's and the empty
    // one's too.
    let two_requests = planted(&|v| {
        v.guards
            .iter_mut()
            .filter(|g| is(g, 1, -1))
            .for_each(|g| g.linear.constant += 1);
    });
    assert!(
        two_requests.starts_with("input 2: [3, 0, 0, "),
        "{two_requests}"
    );
    Ok(())
}

/// Whether the schedule is made for the step that the attention runs: as many requests, key heads
/// and query heads of a key head.
fn one_step(c: &ContractWire, names: &[&str]) -> Result<(), String> {
    let (first, second) = (given(c, names, 0, SCHEDULE), given(c, names, 1, FORWARD));
    for name in ["num_batch", "num_head", "qhead_per_khead"] {
        let (planned, run) = (
            &first[name],
            &second[format!("params.scheduler.{name}").as_str()],
        );
        if planned != run {
            return Err(format!("{name}: planned for {planned}, run with {run}"));
        }
    }
    Ok(())
}

/// Planted in the launches: keys and values exchanged; the splits read where the rows of each
/// request stand; a counter of tiles that nobody sets to 0, which the macro takes, since the
/// attention writes it too; and the schedule of a class with fewer requests, whose last ones would
/// get no tile.
#[test]
fn a_launch_with_another_word_is_named() -> Result<(), &'static str> {
    let (c, names) = built(512, 32)?;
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
    let exchanged = |one: &str, other: &str| {
        let mut c = c.clone();
        c.events[1].launches[0]
            .args
            .swap(place(FORWARD, one), place(FORWARD, other));
        wrong_arguments(&c, &names, 512)
    };
    let (keys, values) = ("params.mainloop.ptr_K", "params.mainloop.ptr_V");
    assert_eq!(
        exchanged(keys, values),
        [
            format!("{keys}: kv + 65536, not kv + 0"),
            format!("{values}: kv + 0, not kv + 65536")
        ]
    );
    let (lengths, splits) = (
        "params.scheduler.prepare_seqlen_q_ptr",
        "params.scheduler.num_splits_dynamic_ptr",
    );
    assert_eq!(
        exchanged(lengths, splits),
        [
            format!("{splits}: lengths + 0, not splits + 0"),
            format!("{lengths}: splits + 0, not lengths + 0")
        ]
    );
    let mut unset = c.clone();
    unset.events[0].launches[0].args[place(SCHEDULE, "tile_count_semaphore")] = ArgWire::Null;
    assert_eq!(
        wrong_schedule(&unset, &names, 512),
        ["tile_count_semaphore: 0, not counter + 0"]
    );
    for rows in CLASSES {
        let (c, names) = built(rows, 32)?;
        assert_eq!(one_step(&c, &names), Ok(()), "{rows} rows");
    }
    let mut other = c.clone();
    other.events[0] = built(512, 8)?.0.events[0].clone();
    assert_eq!(
        one_step(&other, &names),
        Err("num_batch: planned for 8, run with 32".into())
    );
    Ok(())
}

// ---------------------------------------------------------------- what is loaded and masked

/// How far behind its own position a row's tile loads keys, at most: by the bounds of the
/// attention's own loop (`block.h`, `get_n_block_min_max`), over every place of a row in its tile
/// of 16 and of its position in a tile of 80 keys.
#[test]
fn the_masked_cells_reach_as_far_as_a_tile_loads() -> Result<(), &'static str> {
    let up = |n: i64, by: i64| (n + by - 1) / by * by;
    let mut most = 0;
    for held in 1..260_i64 {
        for rows in 1..=held.min(130) {
            for t in 0..rows {
                // The tile's last row, by the kernel, also where the request has fewer; and the end
                // of its keys' tile, cut at the length.
                let last = t / 16 * 16 + 15;
                let loaded = up(held - rows + last + 1, 80).min(up(held, 80)).min(held);
                most = most.max(loaded - 1 - (held - rows + t));
            }
        }
    }
    assert_eq!(most, 94);
    assert_eq!(M128.BEHIND as i64, most + 1);
    let variant = flash_rows::variant(
        0,
        ROWS,
        16,
        REQUESTS,
        6,
        PAGES,
        most_pages(&HEADS_16_2),
        SLOTS,
    )?;
    let names: Vec<_> = variant.buffers()?.into_iter().map(|b| b.1).collect();
    let [masked] = &variant.masked()?[..] else {
        panic!("one view")
    };
    let mut want = vec![];
    let mut t = 0;
    for (r, (held, rows)) in (0..).zip(STEP) {
        for own in held - rows..held {
            let cell = |j: i64| PAGE_BYTES * page(r, j) + V_AT + ROW_BYTES * (j % PAGE);
            want.extend((own + 1..held.min(own + 95)).map(|j| [t, j, r, cell(j)]));
            t += 1;
        }
    }
    assert_eq!(cells(masked, &names), want);
    Ok(())
}

//! The attentions with the keys of a request in up to 32 parts: Llama's (`fa3_split`), a token of
//! one request, of each of 8 and of each of 32; Qwen3.6's by the same text, a token of each of 1 to
//! 32 requests, the last token and three draft tokens of each of 1 to 32, and 64, 96 and 512 rows
//! of prompts; and DeepSeek's (`latent_split`), a token of each of 1 to 32, and 2 to 128 rows with
//! draft tokens; its prompts in pieces (`latent_rows_long`) beside them.
//!
//! `tests/attention.rs` holds Llama's contract with one part, `fa3`, against one written by hand,
//! and `tests/latent_rows.rs` DeepSeek's rows with the mask against vLLM's formulas; Qwen3.6's with
//! one part is `flash_rows`. Here each contract with several parts is compared with the one of its
//! model with one part, DeepSeek's rows with the last one that has the mask: beside the parts they
//! say the same. What is said of the parts, and all that the join is given, stands here as formulas
//! from the host code (`flash_fwd_launch_template.h`, `flash_fwd_combine_launch_template.h`,
//! `flash_fwd_combine_kernel.h`). The formulas are held against vLLM's own launches with 32 parts,
//! whose structs were recorded from that code (`kernels/sm90-fa3/probe/params.golden.json`), and
//! the contract against the formulas.
//!
//! Not held: what the kernels do with the arguments. Only a run on a card shows that. The recorded
//! launches have heads of 256 numbers, as Qwen3.6's; none has 128 or 512.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::binaries::code;
use coral_kernel_h100::contracts::paged::attention::{division, fa3};
use coral_kernel_h100::contracts::paged::first_row::fa3_split_from;
use coral_kernel_h100::contracts::paged::flash_rows::flash_rows;
use coral_kernel_h100::contracts::paged::flash_split::{
    fa3_split, parts, EIGHT, MANY, ONE, PROMPT_PIECES_512, TOKENS_1, TOKENS_2, TOKENS_32, TOKENS_4,
    TOKENS_8,
};
use coral_kernel_h100::contracts::paged::kv_write::kv_write;
use coral_kernel_h100::contracts::paged::latent_rows_long::latent_rows_long;
use coral_kernel_h100::contracts::paged::latent_split::latent_split;
use coral_kernel_h100::pools::{most_pages, HEADS_16_16, HEADS_16_2, HEADS_32_8, LATENT_16};
use coral_kernel_contract_parts::paged::PagedKv;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use hand::{sizes, PAGES, REQUESTS, ROWS, SLOTS};
use std::collections::BTreeMap;

const JOIN: &str = "fa3_combine_bf16_k128_s32";
const PARTS: usize = 32;
/// The first row of DeepSeek's contract that is for several rows of a request.
const WITH_THE_MASK: usize = 8;
/// Its last row with the mask, which `tests/latent_rows.rs` holds against vLLM's formulas; asked at
/// the sizes of the others it says what they have to say.
const HELD: usize = 17;

/// A contract at a class, and its buffers' names by number.
struct Built {
    contract: ContractWire,
    names: Vec<&'static str>,
}

/// An attention with parts, and what differs between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    Llama,
    Qwen,
    DeepSeek,
}
use Of::{DeepSeek, Llama, Qwen};

impl Of {
    /// The schedule's build and the sizes of each row of the contract: rows, and requests.
    fn classes(self) -> &'static [(&'static str, usize, usize)] {
        const W1: &str = "fa3_prepare_varlen_w1";
        const W2: &str = "fa3_prepare_varlen_w2";
        match self {
            Llama => &[(W1, 1, 1), (W2, 32, 32), (W1, 8, 8)],
            Qwen => &[
                (W1, 1, 1),
                (W1, 2, 2),
                (W1, 3, 3),
                (W1, 4, 4),
                (W1, 7, 7),
                (W1, 8, 8),
                (W1, 16, 16),
                (W1, 24, 24),
                (W2, 32, 32),
                (W2, 64, 32),
                (W2, 96, 32),
                (W2, 512, 32),
                // The last token of each of 1, 2, 4, 8, 16, 24 and 32 requests and three draft
                // tokens.
                (W1, 4, 1),
                (W1, 8, 2),
                (W1, 16, 4),
                (W1, 32, 8),
                (W1, 64, 16),
                (W1, 96, 24),
                (W2, 128, 32),
            ],
            DeepSeek => &[
                (W1, 1, 1),
                (W1, 2, 2),
                (W1, 8, 8),
                (W2, 32, 32),
                (W1, 4, 4),
                (W1, 16, 16),
                (W1, 24, 24),
                (W1, 3, 3),
                // Those with draft tokens ([`WITH_THE_MASK`]).
                (W1, 2, 1),
                (W1, 4, 3),
                (W1, 8, 7),
                (W1, 16, 15),
                (W1, 24, 23),
                (W1, 32, 31),
                (W2, 48, 32),
                (W2, 64, 32),
                (W2, 96, 32),
                (W2, 128, 32),
            ],
        }
    }

    /// Whether the rows of the contract make their schedule once a step.
    fn once(self) -> bool {
        match self {
            Llama => false,
            Qwen | DeepSeek => true,
        }
    }

    /// The build of the attention with one part, and that of row `nth` with several.
    fn attention(self, nth: usize) -> [&'static str; 2] {
        match self {
            Llama => [
                "fa3_fwd_hd128_bf16_paged_causal_m64",
                "fa3_fwd_hd128_bf16_paged_split_causal_m64",
            ],
            // One build for both: vLLM tells it the number of parts.
            Qwen => ["fa3_fwd_hd256_bf16_paged_split_causal"; 2],
            // With draft tokens a row must not see those behind it: the mask, and one build for
            // both.
            DeepSeek if nth >= WITH_THE_MASK => ["fa3_fwd_hd64_vd512_bf16_paged_split_causal"; 2],
            // With a token of each request no row sees another's place, so the one with several has
            // no mask.
            DeepSeek => [
                "fa3_fwd_hd64_vd512_bf16_paged_split_causal",
                "fa3_fwd_hd64_vd512_bf16_paged_split_full",
            ],
        }
    }

    /// The places of the schedule, the attention and the join among the launches. DeepSeek's have a
    /// product behind the schedule and one behind the join.
    fn places(self) -> [usize; 3] {
        match self {
            Llama | Qwen => [0, 1, 2],
            DeepSeek => [0, 2, 3],
        }
    }

    /// The buffer that has the attention's result.
    fn result(self) -> &'static str {
        match self {
            Llama | Qwen => "out",
            DeepSeek => "mixed",
        }
    }

    /// Row `nth` of the contract with several parts, or (`split` false) what it is held against:
    /// the one with one part, for DeepSeek [`HELD`].
    fn built(self, split: bool, nth: usize) -> Built {
        let (schedule, rows, requests) = self.classes()[nth];
        let pages = match self {
            Llama => most_pages(&HEADS_32_8),
            Qwen => most_pages(&HEADS_16_2),
            DeepSeek => LATENT_16.MAX_PAGES,
        };
        macro_rules! built {
            ($contract:ident, $nth:expr) => {{
                let variant =
                    $contract::variant($nth, ROWS, rows, REQUESTS, requests, PAGES, pages, SLOTS)?;
                Built {
                    contract: variant.contract()?,
                    names: variant.buffers()?.into_iter().map(|b| b.1).collect(),
                }
            }};
        }
        let made = || {
            Ok::<_, &'static str>(match (self, split) {
                (Llama, true) => built!(fa3_split, nth),
                // It has one row for each build of the schedule.
                (Llama, false) => built!(fa3, usize::from(requests >= 32)),
                // Its rows stand behind Llama's three, and with one part it has one row, on the
                // schedule's build for many requests.
                (Qwen, true) => built!(fa3_split, 3 + nth),
                (Qwen, false) => built!(flash_rows, 0),
                (DeepSeek, true) => built!(latent_split, nth),
                (DeepSeek, false) => built!(latent_split, HELD),
            })
        };
        made().unwrap_or_else(|e| panic!("{self:?}, {rows} rows, {schedule}: {e}"))
    }
}

type Slots = BTreeMap<String, String>;

impl Built {
    /// What launch `nth` gives each parameter of `entry`, by its name: `x + bytes` for a pointer
    /// into buffer `x`, else the number.
    fn given(&self, nth: usize, entry: &str) -> Slots {
        let build = code::ALL
            .iter()
            .find(|b| b.entry == entry)
            .unwrap_or_else(|| panic!("no build {entry}"));
        let args = &self.contract.events[nth].launches[0].args;
        assert_eq!(args.len(), build.params.len(), "{entry}");
        let said = |arg: &ArgWire| match arg {
            ArgWire::Null => "0".to_string(),
            ArgWire::Scalar { value, .. } => whole(value).to_string(),
            ArgWire::Ptr { buffer, offset } => {
                format!("{} + {}", self.names[buffer.0 as usize], whole(offset))
            }
        };
        build
            .params
            .iter()
            .map(|p| p.name.to_string())
            .zip(args.iter().map(said))
            .collect()
    }

    /// Each of `parts` in words, with its buffers by their names: the two contracts number them
    /// differently. A list has no order.
    fn said<T: std::fmt::Debug>(&self, parts: &[T]) -> Vec<String> {
        let named = |part: &T| {
            let mut text = format!("{part:?}");
            for (n, name) in self.names.iter().enumerate() {
                text = text.replace(&format!("{:?}", BufferIxWire(n as u64)), name);
            }
            text
        };
        let mut all: Vec<_> = parts.iter().map(named).collect();
        all.sort();
        all
    }

    /// The buffers that launch `nth` reads and those that it writes.
    fn touches(&self, nth: usize) -> [Vec<&'static str>; 2] {
        let event = &self.contract.events[nth];
        [&event.reads, &event.writes].map(|views| {
            let cells = views.iter().flat_map(|v| &v.cells);
            let mut all: Vec<_> = cells.map(|c| self.names[c.buffer.0 as usize]).collect();
            all.sort_unstable();
            all.dedup();
            all
        })
    }
}

/// A number without a live count and without a word of memory.
fn whole(a: &AffineWire) -> i64 {
    assert!(
        a.words.is_empty() && a.linear.terms.is_empty(),
        "{a:?} is no constant"
    );
    a.linear.constant
}

// ---------------------------------------------------------------- the formulas of the host code

/// A step as the host code gets it.
#[derive(Clone, Copy, Debug)]
struct Step {
    requests: usize,
    rows: usize,
    /// The rows of the longest request, or as many as the caller says.
    longest: usize,
    heads: usize,
    kv_heads: usize,
    /// The numbers of a head's result.
    head: usize,
    /// The most parts of a request.
    parts: usize,
}

/// Ours: all rows are told as the longest request's.
fn ours(of: Of, nth: usize) -> Step {
    let (_, rows, requests) = of.classes()[nth];
    let (heads, kv_heads, head) = match of {
        Llama => (32, 8, 128),
        Qwen => (16, 2, 256),
        DeepSeek => (16, 1, 512),
    };
    Step {
        requests,
        rows,
        longest: rows,
        heads,
        kv_heads,
        head,
        parts: PARTS,
    }
}

fn fields(all: &[(&str, usize)]) -> impl Iterator<Item = (String, String)> {
    all.iter()
        .map(|(name, n)| (format!("params.{name}"), n.to_string()))
        .collect::<Vec<_>>()
        .into_iter()
}

/// The three words by which a kernel divides by `d`.
fn divides(name: &str, d: usize) -> impl Iterator<Item = (String, String)> {
    let [multiplier, shift] = division(d);
    let words = [
        ("divisor", d),
        ("multiplier", multiplier),
        ("shift_right", shift),
    ];
    words
        .map(|(word, n)| (format!("params.{name}.{word}"), n.to_string()))
        .into_iter()
}

fn points(all: &[(&str, &str)]) -> impl Iterator<Item = (String, String)> {
    all.iter()
        .map(|(name, at)| (format!("params.{name}"), format!("{at} + 0")))
        .collect::<Vec<_>>()
        .into_iter()
}

/// What the attention is told of the parts. A part's result is a row of `head` values for each row
/// and head; part behind part, in it head behind head. With the query heads of a key head as rows
/// (`PackGQA`), a row's number counts them first.
fn of_parts(s: &Step) -> Slots {
    let (row, head, part) = (s.head, s.rows * s.head, s.heads * s.rows * s.head);
    let (share, all) = (s.heads / s.kv_heads, s.heads * s.rows);
    let mut out: Slots = fields(&[
        ("mainloop.num_splits", s.parts),
        ("epilogue.shape_O.4", s.parts),
        ("epilogue.shape_O_packed.4", s.parts),
        ("epilogue.shape_LSE_packed.3", s.parts),
        ("epilogue.stride_O_partial.0", row),
        ("epilogue.stride_O_partial.2", head),
        ("epilogue.stride_O_partial.3", 0),
        ("epilogue.stride_O_partial.4", part),
        ("epilogue.stride_O_partial_packed.0.0", head),
        ("epilogue.stride_O_partial_packed.0.1", row),
        ("epilogue.stride_O_partial_packed.2", share * head),
        ("epilogue.stride_O_partial_packed.3", 0),
        ("epilogue.stride_O_partial_packed.4", part),
        ("epilogue.stride_LSE_partial.1", s.rows),
        ("epilogue.stride_LSE_partial.3", all),
        ("epilogue.stride_LSE_partial_packed.0.0", s.rows),
        ("epilogue.stride_LSE_partial_packed.1", share * s.rows),
        ("epilogue.stride_LSE_partial_packed.3", all),
    ])
    .collect();
    out.extend(divides("scheduler.nsplits_divmod", s.parts));
    out.extend(points(&[
        ("epilogue.ptr_O_partial", "partial"),
        ("epilogue.ptr_LSE_partial", "sums"),
        ("scheduler.num_splits_dynamic_ptr", "splits"),
    ]));
    out
}

/// The rows of a tile of the join, where a row and a head make one, and its values.
const TILE: (usize, usize) = (8, 128);

/// Whether the join counts through the requests to find a tile's: where more than half of the grid
/// with a layer for each request would be empty.
fn by_request(s: &Step) -> bool {
    2 * s.rows.div_ceil(TILE.0) < s.requests * s.longest.div_ceil(TILE.0)
}

/// All that the join is given, for a result in the buffer `result`.
fn of_join(s: &Step, result: &str) -> Slots {
    let (row, head, part) = (s.head, s.rows * s.head, s.heads * s.rows * s.head);
    let mut out: Slots = fields(&[
        ("b", s.requests),
        ("shape_O_partial.0", s.rows),
        ("shape_O_partial.1", s.head),
        ("shape_O_partial.2", s.parts),
        ("shape_O_partial.3", s.heads),
        ("shape_O_partial.4", 1),
        ("stride_O_partial.0", row),
        ("stride_O_partial.2", part),
        ("stride_O_partial.3", head),
        ("stride_O_partial.4", 0),
        ("shape_LSE_partial.0", s.rows),
        ("shape_LSE_partial.1", s.parts),
        ("shape_LSE_partial.2", s.heads),
        ("shape_LSE_partial.3", 1),
        ("stride_LSE_partial.1", s.heads * s.rows),
        ("stride_LSE_partial.2", s.rows),
        ("stride_LSE_partial.3", 0),
        ("stride_O.0", s.heads * s.head),
        ("stride_O.2", s.head),
        ("stride_O.3", 0),
        ("stride_LSE.1", s.rows),
        ("stride_LSE.2", 0),
        // No list of the rows that a request uses, and none of another order of the requests.
        ("seqused", 0),
        ("varlen_batch_idx_ptr", 0),
    ])
    .collect();
    out.extend(divides("seqlen_divmod", s.rows));
    out.extend(divides("head_divmod", s.heads));
    out.extend(points(&[
        ("ptr_O_partial", "partial"),
        ("ptr_LSE_partial", "sums"),
        ("ptr_O", result),
        ("ptr_LSE", "lse"),
        ("cu_seqlens", "starts"),
        ("num_splits_dynamic_ptr", "splits"),
        ("semaphore_to_reset", "counter"),
    ]));
    let scheduler = [
        ("b", s.requests.to_string()),
        ("num_heads", s.heads.to_string()),
        ("num_heads_kv", s.kv_heads.to_string()),
        ("pack_gqa", "1".into()),
        ("cu_seqlens_q", "starts + 0".into()),
        ("seqused_q", "0".into()),
        ("prepare_seqlen_q_ptr", "lengths + 0".into()),
        ("algo", usize::from(by_request(s)).to_string()),
    ];
    out.extend(scheduler.map(|(name, value)| (format!("params.scheduler_params.{name}"), value)));
    out
}

/// The blocks of the join: one for each tile, and by the count a tile to spare for each request.
fn grid_of_join(s: &Step) -> [i64; 3] {
    let wide = s.head.div_ceil(TILE.1);
    let blocks = if by_request(s) {
        [(s.rows * s.heads).div_ceil(TILE.0) + s.requests, wide, 1]
    } else {
        [(s.longest * s.heads).div_ceil(TILE.0), wide, s.requests]
    };
    blocks.map(|n| n as i64)
}

// ---------------------------------------------------------------- the recorded launches

/// A recorded launch: its step, its blocks, and each parameter by its name, a pointer as ours are
/// written.
struct Recorded {
    step: Step,
    grid: [i64; 3],
    slots: Slots,
}

fn file(name: &str) -> String {
    let path = format!("{}/kernels/sm90-fa3/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Every recorded launch of `entry` that was told 32 parts.
fn recorded(entry: &str) -> Vec<Recorded> {
    let golden = file("probe/params.golden.json");
    let layout = file(&format!("structs/{entry}.fields"));
    let of_entry = golden
        .split("\"entry\": ")
        .filter(|e| e.starts_with(&format!("\"{entry}\"")));
    let all = of_entry.map(|one| {
        let after = |key: &str| {
            one.split(&format!("\"{key}\":"))
                .nth(1)
                .unwrap_or_else(|| panic!("no {key}"))
                .trim()
        };
        let number = |key: &str| {
            after(key)
                .split([',', '}'])
                .next()
                .expect("a value")
                .trim()
                .parse::<u64>()
                .expect(key)
        };
        assert_eq!(number("num_splits"), PARTS as u64, "{entry}");
        let [requests, rows, longest, heads, kv_heads, head] =
            ["b", "total_q", "max_seqlen_q", "hq", "hkv", "d"].map(|key| number(key) as usize);
        let step = Step {
            requests,
            rows,
            longest,
            heads,
            kv_heads,
            head,
            parts: PARTS,
        };
        // vLLM's schedule is one buffer: two lists with room for a multiple of 4 requests, for the
        // attention with a mask a third one, then the counter. With heads of 256 a step of one row
        // a request runs without a mask; with ours of 128 it has one (`probe/params_probe.cu`,
        // `fill_params`).
        assert_eq!(head, 256, "{entry}");
        let list = 4 * requests.next_multiple_of(4) as u64;
        let mut schedule = vec![
            ("lengths", 0),
            ("splits", list),
            ("near", 2 * list),
            ("counter", 3 * list),
        ];
        if longest == 1 {
            schedule.remove(2);
            schedule[2].1 = 2 * list;
        }
        let buffers = [
            ("cu_seqlens_q", "starts"),
            ("out", "out"),
            ("lse", "lse"),
            ("oaccum", "partial"),
        ];
        let mut starts: Vec<(u64, &str)> = buffers
            .iter()
            .map(|(theirs, name)| (number(theirs), *name))
            .collect();
        starts.push((number("lseaccum"), "sums"));
        starts.extend(
            schedule
                .into_iter()
                .map(|(name, at)| (number("sched") + at, name)),
        );
        let hex = after("params_hex").trim_start_matches('"');
        let byte = |i: usize| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("a byte");
        let mut slots = Slots::new();
        for line in layout.lines().filter(|l| l.starts_with("field ")) {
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
            let place = starts.iter().find(|s| kind == "ptr" && s.0 == value);
            // The join's struct has a part of the name `params` itself.
            let name = if name.starts_with("params.") {
                name.to_string()
            } else {
                format!("params.{name}")
            };
            slots.insert(
                name,
                place.map_or(value.to_string(), |(_, buffer)| format!("{buffer} + 0")),
            );
        }
        let grid = after("grid")
            .trim_start_matches('[')
            .split(']')
            .next()
            .expect("three numbers");
        let grid: Vec<i64> = grid
            .split(',')
            .map(|n| n.trim().parse().expect("a number"))
            .collect();
        Recorded {
            step,
            grid: grid.try_into().expect("three numbers"),
            slots,
        }
    });
    all.collect()
}

/// The parameters whose value is not the one of `should`, each with both.
fn wrong(is: &Slots, should: &Slots) -> Vec<String> {
    let missing = "no such parameter".to_string();
    let all = should
        .iter()
        .map(|(name, value)| (name, is.get(name).unwrap_or(&missing), value));
    all.filter(|(_, is, should)| is != should)
        .map(|(name, is, should)| format!("{name}: {is}, not {should}"))
        .collect()
}

/// The formulas give what vLLM's host code gave: of the attention each field about the parts, of
/// the join every field and its blocks. Both ways to find a tile's request are among the launches,
/// and a number of rows that is no power of two.
#[test]
fn the_formulas_are_the_host_codes() {
    let split = recorded("fa3_fwd_hd256_bf16_paged_split_causal");
    assert!(split.len() >= 2, "{} launches", split.len());
    for r in &split {
        assert_eq!(wrong(&r.slots, &of_parts(&r.step)), [""; 0], "{:?}", r.step);
    }
    let joins = recorded(JOIN);
    for r in &joins {
        let should = of_join(&r.step, "out");
        assert_eq!(wrong(&r.slots, &should), [""; 0], "{:?}", r.step);
        assert_eq!(should.len(), r.slots.len(), "every field of the join");
        assert_eq!(r.grid, grid_of_join(&r.step), "{:?}", r.step);
    }
    let ways: Vec<bool> = joins.iter().map(|r| by_request(&r.step)).collect();
    assert!(ways.contains(&true) && ways.contains(&false), "{ways:?}");
    assert!(joins.iter().any(|r| !r.step.rows.is_power_of_two()));
}

// ---------------------------------------------------------------- the contract

/// The parameters of the three launches that are not what they should be: the first two as in the
/// contract with one part, but for the parts.
fn wrong_arguments(of: Of, nth: usize, split: &Built) -> Vec<String> {
    let (one, step) = (of.built(false, nth), ours(of, nth));
    let (schedule, [one_part, forward], [first, second, third]) =
        (of.classes()[nth].0, of.attention(nth), of.places());
    // Qwen3.6's with one part has the schedule's build for many requests alone: its parameters are
    // the other's.
    let mut planned = one.given(
        first,
        if of == Qwen {
            "fa3_prepare_varlen_w2"
        } else {
            schedule
        },
    );
    planned.insert("num_splits_static".into(), PARTS.to_string());
    planned.insert("num_splits_dynamic_ptr".into(), "splits + 0".into());
    if of == DeepSeek && nth < WITH_THE_MASK {
        planned.insert("is_causal".into(), "0".into());
    }
    if of == DeepSeek {
        planned.insert("num_sm".into(), hand::cut_for(step.rows).to_string());
    }
    let mut attended = one.given(second, one_part);
    let before = attended.len();
    attended.extend(of_parts(&step));
    assert_eq!(
        attended.len(),
        before,
        "each is a parameter of the attention"
    );
    [
        (first, schedule, planned),
        (second, forward, attended),
        (third, JOIN, of_join(&step, of.result())),
    ]
    .into_iter()
    .flat_map(|(launch, entry, should)| {
        let is = split.given(launch, entry);
        assert_eq!(is.len(), should.len(), "{entry}: every parameter");
        wrong(&is, &should)
    })
    .collect()
}

/// **The join's grid is the host code's for every step that can be**: each number of requests from
/// 1 to the 62 that the schedule takes, in steps of as many rows and of more, over heads of 128, of
/// 256 and, for DeepSeek, of 512 numbers. For 1 and 2 requests the grid has a layer for each, from
/// 3 on one alone. The contract's rows are asked one by one below; this asks the rule that a new
/// row takes its numbers from. Planted: with one layer for 2 requests the second one's rows would
/// have no tile, and the rule is seen to differ.
#[test]
fn the_grid_of_the_join_is_the_host_codes_for_every_number_of_requests() {
    let of_pool = |p: PagedKv| (p.HEADS, p.KV_HEADS, p.HEAD);
    // All heads of DeepSeek's share one set of keys.
    let latent = (LATENT_16.HEADS, 1, LATENT_16.LATENT);
    let pools = [HEADS_32_8, HEADS_16_16, HEADS_16_2];
    for (heads, kv_heads, head) in pools.map(of_pool).into_iter().chain([latent]) {
        for requests in 1..=62 {
            for rows in (requests..=128).chain([256, 512, 2_048]) {
                let p = parts(rows, requests, heads);
                let step = Step {
                    requests,
                    rows,
                    longest: rows,
                    heads,
                    kv_heads,
                    head,
                    parts: PARTS,
                };
                let tiles = (rows * heads).div_ceil(p.JOIN_ROWS) + p.BY_REQUEST * requests;
                let grid = [tiles, head.div_ceil(p.JOIN_VALUES), p.LAYERS].map(|n| n as i64);
                assert_eq!(
                    grid,
                    grid_of_join(&step),
                    "{requests} requests, {rows} rows, heads of {head}"
                );
                assert_eq!(
                    p.BY_REQUEST,
                    usize::from(by_request(&step)),
                    "{requests} requests, {rows} rows"
                );
                assert_eq!(
                    requests == 2,
                    p.LAYERS == 2,
                    "one layer is not enough for 2 requests, and for 2 alone"
                );
            }
        }
    }
}

/// Each class of each, with the blocks of its join.
const JOINS: [(Of, usize, [i64; 3]); 40] = [
    (Llama, 0, [4, 1, 1]),
    (Llama, 1, [160, 1, 1]),
    (Llama, 2, [40, 1, 1]),
    // Two blocks for the 256 values of a head.
    (Qwen, 0, [2, 2, 1]),
    // A layer for each of the two requests, which may have both rows.
    (Qwen, 1, [4, 2, 2]),
    (Qwen, 2, [9, 2, 1]),
    (Qwen, 3, [12, 2, 1]),
    (Qwen, 4, [21, 2, 1]),
    (Qwen, 5, [24, 2, 1]),
    (Qwen, 6, [48, 2, 1]),
    (Qwen, 7, [72, 2, 1]),
    (Qwen, 8, [96, 2, 1]),
    (Qwen, 9, [160, 2, 1]),
    (Qwen, 10, [224, 2, 1]),
    (Qwen, 11, [1056, 2, 1]),
    (Qwen, 12, [8, 2, 1]),
    (Qwen, 13, [16, 2, 2]),
    (Qwen, 14, [36, 2, 1]),
    (Qwen, 15, [72, 2, 1]),
    (Qwen, 16, [144, 2, 1]),
    (Qwen, 17, [216, 2, 1]),
    (Qwen, 18, [288, 2, 1]),
    (DeepSeek, 0, [2, 4, 1]),
    (DeepSeek, 1, [4, 4, 2]),
    (DeepSeek, 2, [24, 4, 1]),
    (DeepSeek, 3, [96, 4, 1]),
    (DeepSeek, 4, [12, 4, 1]),
    (DeepSeek, 5, [48, 4, 1]),
    (DeepSeek, 6, [72, 4, 1]),
    (DeepSeek, 7, [9, 4, 1]),
    (DeepSeek, 8, [4, 4, 1]),
    (DeepSeek, 9, [11, 4, 1]),
    (DeepSeek, 10, [23, 4, 1]),
    (DeepSeek, 11, [47, 4, 1]),
    (DeepSeek, 12, [71, 4, 1]),
    (DeepSeek, 13, [95, 4, 1]),
    (DeepSeek, 14, [128, 4, 1]),
    (DeepSeek, 15, [160, 4, 1]),
    (DeepSeek, 16, [224, 4, 1]),
    (DeepSeek, 17, [288, 4, 1]),
];

/// Every row of both contracts stands in [`Of::classes`] and in [`JOINS`], so that a new one is
/// asked here before any plan has it. Which rows make one schedule a step stands here too.
#[test]
fn every_row_of_the_contracts_is_asked() {
    let fa3 = |nth| {
        let row = fa3_split::variant(
            nth,
            ROWS,
            8,
            REQUESTS,
            8,
            PAGES,
            most_pages(&HEADS_32_8),
            SLOTS,
        )?;
        row.once()
    };
    let latent = |nth| {
        let row =
            latent_split::variant(nth, ROWS, 8, REQUESTS, 8, PAGES, LATENT_16.MAX_PAGES, SLOTS)?;
        row.once()
    };
    let all = [Llama, Qwen, DeepSeek]
        .into_iter()
        .flat_map(|of| (0..of.classes().len()).map(move |nth| (of, nth)));
    assert!(all.eq(JOINS.into_iter().map(|(of, nth, _)| (of, nth))));
    let (of_latent, of_fa3): (Vec<_>, Vec<_>) = JOINS.into_iter().partition(|j| j.0 == DeepSeek);
    let asked = |n: usize, row: &dyn Fn(usize) -> Result<usize, &'static str>| {
        assert_eq!(row(n), Err("the contract has no such variant"));
        (0..n).map(row).collect::<Result<Vec<_>, _>>()
    };
    let once = |all: &[(Of, usize, [i64; 3])]| {
        all.iter()
            .map(|(of, ..)| usize::from(of.once()))
            .collect::<Vec<_>>()
    };
    assert_eq!(asked(of_fa3.len(), &fa3), Ok(once(&of_fa3)));
    assert_eq!(asked(of_latent.len(), &latent), Ok(once(&of_latent)));
}

#[test]
fn each_launch_gets_what_vllm_gives_it() {
    for (of, nth, blocks) in JOINS {
        let split = of.built(true, nth);
        assert_eq!(
            wrong_arguments(of, nth, &split),
            [""; 0],
            "{of:?}, {:?}",
            ours(of, nth)
        );
        let (events, [first, second, third]) = (&split.contract.events, of.places());
        let numbers = |all: &[AffineWire]| all.iter().map(whole).collect::<Vec<_>>();
        assert_eq!(
            numbers(&events[third].launches[0].grid),
            blocks,
            "{of:?}, {nth}"
        );
        assert_eq!(blocks, grid_of_join(&ours(of, nth)));
        // Of each 32 threads of the schedule the last serves no request, so a build of 32 takes up
        // to 31.
        let threads = numbers(&events[first].launches[0].block)[0];
        assert!(
            ours(of, nth).requests as i64 <= threads - threads / 32,
            "{of:?}, {nth}: {threads} threads"
        );
        assert_eq!(numbers(&events[second].launches[0].grid), [132, 1, 1]);
        let threads = if of == Llama { 256 } else { 384 };
        assert_eq!(numbers(&events[second].launches[0].block), [threads, 1, 1]);
        assert_eq!(numbers(&events[third].launches[0].block), [256, 1, 1]);
        let after: Vec<_> = events.iter().map(|e| e.preds.clone()).collect();
        let all_before: Vec<Vec<u64>> =
            (0..events.len() as u64).map(|n| (0..n).collect()).collect();
        assert_eq!(
            after, all_before,
            "{of:?}: each launch waits for all before it"
        );
    }
}

/// The rows of [`fa3_split_from`] for DeepSeek-V2-Lite's drafter stand behind Qwen3.6's: how many
/// requests each is for, with a row of each, and the schedule's build.
const DRAFTER: (usize, [(usize, &str); 12]) = (
    19,
    [
        (1, "fa3_prepare_varlen_w1"),
        (2, "fa3_prepare_varlen_w1"),
        (3, "fa3_prepare_varlen_w1"),
        (4, "fa3_prepare_varlen_w1"),
        (8, "fa3_prepare_varlen_w1"),
        (16, "fa3_prepare_varlen_w1"),
        (24, "fa3_prepare_varlen_w1"),
        (32, "fa3_prepare_varlen_w2"),
        // Behind a step with draft tokens, which is for one request fewer than its rows.
        (7, "fa3_prepare_varlen_w1"),
        (15, "fa3_prepare_varlen_w1"),
        (23, "fa3_prepare_varlen_w1"),
        (31, "fa3_prepare_varlen_w1"),
    ],
);
const OF_THE_DRAFTER: &str = "fa3_fwd_hd128_bf16_paged_split_causal_m64";

/// Row `nth` of [`DRAFTER`], and its step.
fn drafter(nth: usize) -> Result<(Built, Step), &'static str> {
    let requests = DRAFTER.1[nth].0;
    let pages = most_pages(&HEADS_16_16);
    let row = fa3_split_from::variant(
        DRAFTER.0 + nth,
        ROWS,
        requests,
        REQUESTS,
        requests,
        PAGES,
        pages,
        SLOTS,
    )?;
    let names = row.buffers()?.into_iter().map(|b| b.1).collect();
    let step = Step {
        requests,
        rows: requests,
        longest: requests,
        heads: 16,
        kv_heads: 16,
        head: 128,
        parts: PARTS,
    };
    Ok((
        Built {
            contract: row.contract()?,
            names,
        },
        step,
    ))
}

/// The divisors that launch `nth` gives `entry` whose two words are not the host code's for them,
/// and how many it gives.
fn wrong_divisors(b: &Built, nth: usize, entry: &str) -> (usize, Vec<String>) {
    let given = b.given(nth, entry);
    let of = |name: &str| {
        given
            .get(name)
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or_else(|| panic!("no {name}"))
    };
    let all: Vec<_> = given
        .keys()
        .filter_map(|name| name.strip_suffix(".divisor"))
        .collect();
    let wrong = all.iter().filter_map(|name| {
        let d = of(&format!("{name}.divisor"));
        let is = [
            of(&format!("{name}.multiplier")),
            of(&format!("{name}.shift_right")),
        ];
        (is != division(d)).then(|| format!("{name}: {d} by {is:?}"))
    });
    (all.len(), wrong.collect())
}

/// **The drafter's attention gets what the host code gives it**, where each query head has a key
/// head of its own: the parts, all of the join with its blocks, the first rows at both launches,
/// and for each division the words of its divisor. Planted: the number of query heads of a key
/// head, which is 1, with the multiplier of a power of two above 1.
#[test]
fn the_drafters_rows_get_what_the_host_code_gives() -> Result<(), &'static str> {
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
    for (nth, (requests, schedule)) in DRAFTER.1.into_iter().enumerate() {
        let (split, step) = drafter(nth)?;
        let (planned, attended) = (split.given(0, schedule), split.given(1, OF_THE_DRAFTER));
        assert_eq!(
            wrong(&attended, &of_parts(&step)),
            [""; 0],
            "{requests} requests"
        );
        assert_eq!(
            wrong(&split.given(2, JOIN), &of_join(&step, "out")),
            [""; 0],
            "{requests} requests"
        );
        for (given, name) in [
            (&planned, "leftpad_k_ptr"),
            (&attended, "params.mainloop.leftpad_k"),
        ] {
            assert_eq!(given[name], "first_row + 0", "{requests} requests");
        }
        // A tile has a row of the step for each of its own, and the keys of a head are 2,048
        // numbers a position away from the next position's.
        let sizes = [
            ("params.mainloop.shape_Q_packed.0.0", 1),
            ("params.mainloop.shape_Q_packed.2", 16),
            ("params.mainloop.stride_Q_packed.2", 128),
            ("params.mainloop.shape_K.2", 16),
            ("params.mainloop.stride_K.0", 2_048),
            ("params.mainloop.stride_K.3", 65_536),
            ("params.mainloop.shape_pagetable.1", 10_240),
        ];
        for (name, n) in sizes {
            assert_eq!(attended[name], n.to_string(), "{name}");
        }
        let numbers = |all: &[AffineWire]| all.iter().map(whole).collect::<Vec<_>>();
        let events = &split.contract.events;
        assert_eq!(
            numbers(&events[2].launches[0].grid),
            grid_of_join(&step),
            "{requests} requests"
        );
        let threads = numbers(&events[0].launches[0].block)[0];
        assert!(
            requests as i64 <= threads - threads / 32,
            "{requests} requests: {threads} threads"
        );
        for (launch, entry) in [(0, schedule), (1, OF_THE_DRAFTER), (2, JOIN)] {
            let (found, wrong) = wrong_divisors(&split, launch, entry);
            assert!(
                found > 0 && wrong.is_empty(),
                "{entry}, {requests} requests: {wrong:?} of {found}"
            );
        }
    }
    let (mut planted, _) = drafter(0)?;
    let slot = place(
        OF_THE_DRAFTER,
        "params.mainloop.qhead_per_khead_divmod.multiplier",
    );
    let ArgWire::Scalar { value, .. } = &mut planted.contract.events[1].launches[0].args[slot]
    else {
        return Err("the multiplier is a number");
    };
    value.linear.constant = 1 << 31;
    let found = wrong_divisors(&planted, 1, OF_THE_DRAFTER).1;
    assert_eq!(
        found,
        ["params.mainloop.qhead_per_khead_divmod: 1 by [2147483648, 0]"]
    );
    Ok(())
}

/// Every division of the other rows has the words of its divisor too.
#[test]
fn every_divisor_has_the_words_of_the_host_code() {
    for (of, nth, _) in JOINS {
        let (split, [first, second, third]) = (of.built(true, nth), of.places());
        for (launch, entry) in [
            (first, of.classes()[nth].0),
            (second, of.attention(nth)[1]),
            (third, JOIN),
        ] {
            let (found, wrong) = wrong_divisors(&split, launch, entry);
            assert!(
                found > 0 && wrong.is_empty(),
                "{of:?}, {nth}, {entry}: {wrong:?} of {found}"
            );
        }
    }
}

/// **DeepSeek's rows without a mask say what the one with it says**: the same rows, keys and
/// latents, the same operators and results.
#[test]
fn without_the_mask_deepseek_s_says_the_same() {
    for nth in 0..WITH_THE_MASK {
        let (one, split) = (DeepSeek.built(false, nth), DeepSeek.built(true, nth));
        let (a, b) = (&one.contract, &split.contract);
        assert_eq!((&a.items, &a.body), (&b.items, &b.body));
        assert_eq!(one.said(&a.inputs), split.said(&b.inputs));
        assert_eq!(one.said(&a.outputs), split.said(&b.outputs));
        assert_eq!((a.events.len(), b.events.len()), (5, 5));
        // The join is given the attention's result, so that it may leave a row with one part as it
        // is; the last product takes what the join leaves.
        let [reads, writes] = split.touches(3);
        assert_eq!(
            reads,
            ["lengths", "mixed", "partial", "splits", "starts", "sums"]
        );
        assert_eq!(writes, ["counter", "lse", "mixed"]);
        assert!(split.touches(4)[0].contains(&"mixed"));
    }
}

/// What [`HELD`] gives each parameter of `entry` in launch `nth` for a step of `rows` rows. Its 32
/// parts of 2,048 rows are more than the build reaches, so the words for more than 1,024 rows are
/// carried on from those for 128 and 256: each is a number that grows evenly with the rows, or is
/// the same at both. Up to 1,024 rows the contract itself says them too.
fn held(rows: usize, nth: usize, entry: &str) -> Result<Slots, &'static str> {
    let at = |rows| -> Result<Slots, &'static str> {
        let variant = latent_split::variant(
            HELD,
            ROWS,
            rows,
            REQUESTS,
            32,
            PAGES,
            LATENT_16.MAX_PAGES,
            SLOTS,
        )?;
        let of = Built {
            contract: variant.contract()?,
            names: variant.buffers()?.into_iter().map(|b| b.1).collect(),
        };
        Ok(of.given(nth, entry))
    };
    let (few, twice) = (at(128)?, at(256)?);
    let on = few.iter().map(|(name, one)| {
        let two = &twice[name];
        let words = (one.parse::<i64>(), two.parse::<i64>());
        let (Ok(a), Ok(b)) = words else {
            assert_eq!(one, two, "{name}");
            return (name.clone(), one.clone());
        };
        assert_eq!((b - a) % 128, 0, "{name}");
        (
            name.clone(),
            (a + (b - a) / 128 * (rows as i64 - 128)).to_string(),
        )
    });
    let on: Slots = on.collect();
    if rows <= 1_024 {
        assert_eq!(on, at(rows)?, "{entry}: the words at {rows} rows");
    }
    Ok(on)
}

/// **DeepSeek's steps with prompts say the same of the parts beside the requests that go another
/// way**: the schedule, the packed attention and the join get what [`HELD`] and the host code's
/// formulas give for up to 32, 16, 8 or 4 parts, as many as one gigabyte holds, and all three the
/// rows of the packed requests alone (`packed`).
#[test]
fn the_prompt_steps_of_deepseek_join_the_packed_requests_alone() -> Result<(), &'static str> {
    let steps = [
        (256, 32),
        (512, 32),
        (768, 32),
        (1_024, 32),
        (1_536, 16),
        (2_048, 16),
        (4_096, 8),
        (8_192, 4),
        (16_384, 2),
    ];
    let of = |nth, rows| {
        latent_rows_long::variant(
            nth,
            ROWS,
            rows,
            REQUESTS,
            32,
            PAGES,
            LATENT_16.MAX_PAGES,
            SLOTS,
        )
    };
    assert_eq!(
        of(steps.len(), 16_384).err(),
        Some("the contract has no such variant"),
        "every variant is asked"
    );
    for (nth, (rows, most)) in steps.into_iter().enumerate() {
        let variant = of(nth, rows)?;
        let long = Built {
            contract: variant.contract()?,
            names: variant.buffers()?.into_iter().map(|b| b.1).collect(),
        };
        let step = Step {
            requests: 32,
            rows,
            longest: rows,
            heads: 16,
            kv_heads: 1,
            head: 512,
            parts: most,
        };
        assert!(
            most * 16 * rows * 512 * 4 <= 1 << 30,
            "{rows} rows: the parts take more than a gigabyte"
        );
        let packed = |all: &mut Slots, names: &[&str]| {
            for name in names {
                assert!(
                    all.insert((*name).into(), "packed + 0".into()).is_some(),
                    "{name}"
                );
            }
        };
        let (schedule, attention) = (
            "fa3_prepare_varlen_w2",
            "fa3_fwd_hd64_vd512_bf16_paged_split_causal",
        );
        let mut planned = held(rows, 0, schedule)?;
        planned.insert("num_splits_static".into(), most.to_string());
        // The steps with prompts are cut for the card's own, as vLLM's.
        planned.insert("num_sm".into(), "132".into());
        packed(&mut planned, &["seqused_q"]);
        let mut attended = held(rows, 2, attention)?;
        attended.extend(of_parts(&step));
        packed(
            &mut attended,
            &[
                "params.mainloop.seqused_q",
                "params.epilogue.seqused",
                "params.scheduler.seqused",
            ],
        );
        let mut joined = of_join(&step, "mixed");
        packed(
            &mut joined,
            &["params.seqused", "params.scheduler_params.seqused_q"],
        );
        for (launch, entry, should) in [
            (1, schedule, planned),
            (3, attention, attended),
            (4, JOIN, joined),
        ] {
            let is = long.given(launch, entry);
            assert_eq!(is.len(), should.len(), "{entry}: every parameter");
            assert_eq!(wrong(&is, &should), [""; 0], "{entry}, {rows} rows");
        }
        let grid: Vec<_> = long.contract.events[4].launches[0]
            .grid
            .iter()
            .map(whole)
            .collect();
        assert_eq!(grid, grid_of_join(&step), "{rows} rows");
        // The next product takes what the join leaves, and the join what the attention wrote
        // itself.
        assert!(
            long.touches(4).iter().all(|all| all.contains(&"mixed"))
                && long.touches(5)[0].contains(&"mixed")
        );
    }
    Ok(())
}

/// Whether `fact` reads no word and no size of the plan.
fn of_numbers_alone(fact: &AssertWire) -> bool {
    matches!(fact, AssertWire::AllHold { conclusion, .. } if conclusion.words.is_empty() && conclusion.linear.terms.is_empty())
}

/// What `a` alone says, and what `b` alone says.
fn apart(a: Vec<String>, b: Vec<String>) -> [Vec<String>; 2] {
    let only =
        |x: &[String], y: &[String]| x.iter().filter(|one| !y.contains(one)).cloned().collect();
    [only(&a, &b), only(&b, &a)]
}

/// **Beside the parts it says what the contract with one part says**: the same rows, keys and
/// values, the same operator, the same facts asked of the step's words, and of the first two
/// launches the same bytes read and written. More are the number of parts of each request, the
/// parts themselves and their sums.
#[test]
fn beside_the_parts_it_is_the_contract_with_one() {
    for (of, nth, _) in JOINS.into_iter().filter(|j| j.0 != DeepSeek) {
        let (one, split) = (of.built(false, nth), of.built(true, nth));
        let (a, b) = (&one.contract, &split.contract);
        assert_eq!((&a.items, &a.body), (&b.items, &b.body));
        assert_eq!(one.said(&a.inputs), split.said(&b.inputs));
        assert_eq!(one.said(&a.outputs), split.said(&b.outputs));
        assert_eq!((a.events.len(), b.events.len()), (2, 3));
        // Qwen3.6's with one part has the list of the parts too, since its attention takes their
        // number from there; Llama's is given none.
        let splits: &[&str] = if of == Llama { &["splits"] } else { &[] };
        let more: [[&[&str]; 2]; 2] = [[&[], splits], [splits, &["partial", "sums"]]];
        for (n, [reads, writes]) in more.into_iter().enumerate() {
            let (x, y) = (&a.events[n], &b.events[n]);
            // What is said of numbers alone is for which rows and requests each is:
            // `a_size_that_a_contract_is_not_for_asks_the_impossible` asks that.
            let [asked, too] = [&x.int_pre, &y.int_pre].map(|facts| {
                facts
                    .iter()
                    .filter(|f| !of_numbers_alone(f))
                    .cloned()
                    .collect::<Vec<_>>()
            });
            assert_eq!(
                apart(one.said(&asked), split.said(&too)),
                [vec![""; 0], vec![]],
                "{of:?}, {nth}, launch {n}"
            );
            // What the schedule leaves is said by `once!`, where it runs once a step:
            // `what_the_schedule_leaves` holds it. Llama's three say nothing of it.
            let more = if (of, n) == (Qwen, 0) {
                &[]
            } else {
                &y.int_post[..]
            };
            assert_eq!(
                one.said(&x.int_post),
                split.said(more),
                "{of:?}, launch {n}"
            );
            for (x, y, more) in [(&x.reads, &y.reads, reads), (&x.writes, &y.writes, writes)] {
                let (kept, new): (Vec<_>, Vec<_>) = y
                    .iter()
                    .cloned()
                    .partition(|v| !more.contains(&split.names[v.cells[0].buffer.0 as usize]));
                assert_eq!(one.said(x), split.said(&kept), "launch {n}");
                assert_eq!(new.len(), more.len(), "launch {n}: {more:?}");
            }
        }
        // The join is given the result, so that it may leave a row with one part as the attention
        // wrote it.
        let [reads, writes] = split.touches(2);
        assert_eq!(
            reads,
            ["lengths", "out", "partial", "splits", "starts", "sums"]
        );
        assert_eq!(writes, ["counter", "lse", "out"]);
        // It asks what the attention asks, but for what is said of the lists that it does not read,
        // the lengths and the block table with its slots.
        let (join, attention) = (
            split.said(&b.events[2].int_pre),
            split.said(&b.events[1].int_pre),
        );
        assert!(
            !join.is_empty() && join.iter().all(|fact| attention.contains(fact)),
            "{join:#?}"
        );
        let not_read = [
            "buffer: lens,".to_string(),
            "buffer: table,".to_string(),
            format!("{SLOTS:?}"),
        ];
        let left: Vec<_> = attention
            .iter()
            .filter(|fact| !join.contains(fact))
            .collect();
        assert!(
            left.iter()
                .all(|fact| not_read.iter().any(|x| fact.contains(x))),
            "{left:#?}"
        );
    }
}

/// Whether `fact` holds of the words that `word` gives, by a buffer's name and a place.
fn holds(split: &Built, fact: &AssertWire, word: &dyn Fn(&str, usize) -> i64) -> bool {
    let AssertWire::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = fact
    else {
        panic!("another kind of fact: {fact:?}")
    };
    let places = match &bounds[..] {
        [] => 1,
        [n] if n.terms.is_empty() => n.constant,
        _ => panic!("{bounds:?}"),
    };
    let linear = |l: &LinearWire, at: i64| {
        l.terms.iter().fold(l.constant, |sum, (by, x)| match x {
            VarWire::Dim(0) => sum + by * at,
            other => panic!("{other:?}"),
        })
    };
    let sum = |a: &AffineWire, at: i64| {
        a.words.iter().fold(linear(&a.linear, at), |sum, (by, w)| {
            sum + by
                * word(
                    split.names[w.buffer.0 as usize],
                    linear(&w.index, at) as usize,
                )
        })
    };
    (0..places).all(|at| guards.iter().any(|g| sum(g, at) < 0) || sum(conclusion, at) >= 0)
}

/// **What the one schedule of a step leaves**, by the words themselves, in steps with every request
/// live and with one that is not: a right schedule meets every fact, and each wrong one breaks
/// some. The last request of the step is looked at, so the facts speak of all of them.
#[test]
fn what_the_schedule_leaves() {
    for (of, nth, _) in JOINS.into_iter().filter(|(of, ..)| of.once()) {
        let (split, step) = (of.built(true, nth), ours(of, nth));
        let (rows, requests, most) = (step.rows, step.requests, step.kv_heads as i64);
        let share = (step.heads / step.kv_heads) as i64;
        let facts = &split.contract.events[of.places()[0]].int_post;
        for live in [requests, 1] {
            let starts = |r: usize| (r.min(live) * rows / requests) as i64;
            let last = requests - 1;
            let tables = |wrong: Option<(&'static str, i64)>| {
                move |name: &str, at: usize| {
                    let right = match name {
                        "starts" => starts(at),
                        "lengths" => share * (starts(at + 1) - starts(at)),
                        "splits" => (at as i64 * 7) % 32 + 1,
                        "near" => at as i64 % most + 1,
                        "counter" => 0,
                        _ => panic!("a fact about {name}"),
                    };
                    match wrong {
                        Some((of, by)) if of == name && (at == last || of == "counter") => match by
                        {
                            0 => 0,
                            1 | -1 => right + by,
                            most => most,
                        },
                        _ => right,
                    }
                }
            };
            assert!(
                !facts.is_empty() && facts.iter().all(|f| holds(&split, f, &tables(None))),
                "{of:?}: {requests} requests, {live} live"
            );
            let wrong = [
                ("splits", 0),
                ("splits", 33),
                ("near", 0),
                ("near", most + 1),
                ("counter", 1),
                ("counter", -1),
                ("lengths", 1),
                ("lengths", -1),
            ];
            for plant in wrong {
                let seen = facts
                    .iter()
                    .filter(|f| !holds(&split, f, &tables(Some(plant))))
                    .count();
                assert_eq!(
                    seen, 1,
                    "{of:?}, {plant:?}: {requests} requests, {live} live"
                );
            }
        }
    }
}

/// The facts of a schedule are there with one a step alone: a row with a schedule in each layer
/// says nothing behind it.
#[test]
fn a_schedule_in_each_layer_leaves_no_fact() {
    for (of, nth, _) in JOINS {
        let row = of.built(true, nth);
        let said = row.contract.events[of.places()[0]].int_post.len();
        assert_eq!(said > 0, of.once(), "{of:?}, row {nth}: {said} facts");
    }
}

/// The scratch of the parts has a place for each number of each part and no other: 32 parts of each
/// head, its numbers of 4 bytes and one sum a row. What the attention writes there is what the join
/// reads.
#[test]
fn the_parts_fill_their_scratch() {
    for (of, nth, _) in JOINS {
        let (split, step) = (of.built(true, nth), ours(of, nth));
        for (name, wide) in [("partial", step.head), ("sums", 1)] {
            let covered = |views: &[ViewWire]| {
                let found: Vec<_> = views
                    .iter()
                    .filter(|v| split.names[v.cells[0].buffer.0 as usize] == name)
                    .cloned()
                    .collect();
                let [view] = &found[..] else {
                    panic!("{} views of {name}", found.len())
                };
                assert!(
                    view.guards.is_empty() && view.cells.len() == 1 && view.cells[0].width == 4,
                    "{view:?}"
                );
                let offset = &view.cells[0].offset;
                assert!(
                    offset.words.is_empty() && offset.linear.constant == 0,
                    "{offset:?}"
                );
                let bound = |d: u64| view.bounds[d as usize].constant;
                let mut steps: Vec<(i64, i64)> = offset
                    .linear
                    .terms
                    .iter()
                    .map(|(by, x)| match x {
                        VarWire::Dim(d) => (*by, bound(*d)),
                        other => panic!("{other:?}"),
                    })
                    .collect();
                steps.sort_unstable();
                // Each step is as long as all that the smaller ones cover, so no place is left out
                // and none is met twice.
                steps.into_iter().fold(4, |covered, (by, n)| {
                    assert!(
                        n == 1 || by == covered,
                        "{name}: a step of {by} behind {covered} bytes"
                    );
                    if n == 1 {
                        covered
                    } else {
                        by * n
                    }
                })
            };
            let bytes = (4 * PARTS * step.heads * step.rows * wide) as i64;
            let (events, [_, second, third]) = (&split.contract.events, of.places());
            let both = [
                covered(&events[second].writes),
                covered(&events[third].reads),
            ];
            assert_eq!(both, [bytes; 2], "{of:?}: {name} at {} rows", step.rows);
        }
    }
}

/// Planted in the launches: the lists of rows and of parts exchanged at the join; the way from part
/// to part and from head to head exchanged there; the parts of a step with one row; the count
/// through the requests left out; and the schedule told one part.
#[test]
fn a_launch_with_another_word_is_named() {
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
    let after = |change: &dyn Fn(&mut Built)| {
        let mut split = Llama.built(true, 1);
        change(&mut split);
        wrong_arguments(Llama, 1, &split)
    };
    let exchanged = |launch: usize, entry: &str, one: &str, other: &str| {
        let (one, other) = (place(entry, one), place(entry, other));
        after(&|b| b.contract.events[launch].launches[0].args.swap(one, other))
    };
    let (lengths, splits) = (
        "params.scheduler_params.prepare_seqlen_q_ptr",
        "params.num_splits_dynamic_ptr",
    );
    assert_eq!(
        exchanged(2, JOIN, lengths, splits),
        [
            format!("{splits}: lengths + 0, not splits + 0"),
            format!("{lengths}: splits + 0, not lengths + 0")
        ]
    );
    let (part, head) = ("params.stride_O_partial.2", "params.stride_O_partial.3");
    assert_eq!(
        exchanged(2, JOIN, part, head),
        [
            format!("{part}: 4096, not 131072"),
            format!("{head}: 131072, not 4096")
        ]
    );
    let from = |launch: usize, entry: &str, name: &str, value: i64| {
        let slot = place(entry, name);
        after(&|b| {
            let ArgWire::Scalar { value: is, .. } =
                &mut b.contract.events[launch].launches[0].args[slot]
            else {
                panic!("{name} is a number")
            };
            is.linear.constant = value;
        })
    };
    let packed = "params.epilogue.stride_O_partial_packed.0.0";
    assert_eq!(
        from(1, Llama.attention(0)[1], packed, 128),
        [format!("{packed}: 128, not 4096")]
    );
    assert_eq!(
        from(2, JOIN, "params.scheduler_params.algo", 0),
        ["params.scheduler_params.algo: 0, not 1"]
    );
    assert_eq!(
        from(0, Llama.classes()[1].0, "num_splits_static", 1),
        ["num_splits_static: 1, not 32"]
    );
}

/// **The rules by which a plan takes a row of the contract say what its numbers say**: they are
/// those of every step at which the row is right, and at one request fewer or one row more they are
/// others. Up to how many requests is the schedule's build to say, a warp for 31 of them
/// (`kernels/sm90-fa3/README.md`), and no number here.
#[test]
fn a_row_is_right_where_its_numbers_are() {
    use coral_kernel_h100::places::{ONE_GPU_ATTENTION, SPLIT_ONCE};
    let llama = [
        ("fa3_prepare_varlen_w1_split", ONE, 1),
        ("fa3_prepare_varlen_w1_split_8", EIGHT, 31),
        ("fa3_prepare_varlen_w2_split", MANY, 62),
    ];
    let qwen = [
        ("fa3_prepare_varlen_w1.r1", TOKENS_1, 1),
        ("fa3_prepare_varlen_w1.r2", TOKENS_2, 2),
        ("fa3_prepare_varlen_w1.r4", TOKENS_4, 31),
        ("fa3_prepare_varlen_w1.r8", TOKENS_8, 31),
        ("fa3_prepare_varlen_w2.r32", TOKENS_32, 62),
        ("fa3_prepare_varlen_w2.r512", PROMPT_PIECES_512, 62),
    ];
    let asked = llama
        .iter()
        .map(|x| (x, &ONE_GPU_ATTENTION.kernels[..], HEADS_32_8.HEADS));
    for (&(name, has, most), kernels, heads) in asked.chain(
        qwen.iter()
            .map(|x| (x, &SPLIT_ONCE.kernels[..], HEADS_16_2.HEADS)),
    ) {
        let kernel = kernels
            .iter()
            .find(|k| k.name == name)
            .expect("a kernel of the family");
        let (requests, of) = (
            kernel.supported.requests,
            kernel.supported.tokens.0 as usize,
        );
        assert_eq!(
            (kernel.supported.tokens.1 as usize, requests.1),
            (of, most),
            "{name}: one number of rows"
        );
        for n in requests.0..=requests.1.min(of as u64) {
            assert_eq!(parts(of, n as usize, heads), has, "{name}: {n} requests");
        }
        let few = requests.0 as usize;
        assert_ne!(parts(of + 1, few, heads), has, "{name}: a row more");
        if few > 1 {
            assert_ne!(parts(of, few - 1, heads), has, "{name}: a request fewer");
        }
    }
}

/// The numbers below 0 that a contract asks to be 0 or more: it says so of sizes that it is not
/// for, and the plan verifier refuses it.
fn impossible(c: &ContractWire) -> usize {
    let never = |f: &&AssertWire| {
        matches!(f, AssertWire::AllHold { bounds, conclusion: AffineWire { linear, words }, .. }
            if bounds.is_empty() && words.is_empty() && linear.terms.is_empty() && linear.constant < 0)
    };
    c.events
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter(never)
        .count()
}

/// **An attention at a size that it is not for asks the impossible, and at each size beside it that
/// it is for it does not**: the parts' numbers are for one number of rows and for so many requests,
/// a schedule's build of 32 threads serves 31 requests and one of 64 serves 62.
#[test]
fn a_size_that_a_contract_is_not_for_asks_the_impossible() -> Result<(), &'static str> {
    macro_rules! asked {
        ($contract:ident, $nth:expr, $rows:expr, $requests:expr, $pages:expr) => {
            impossible(
                &$contract::variant($nth, ROWS, $rows, REQUESTS, $requests, PAGES, $pages, SLOTS)?
                    .contract()?,
            )
        };
    }
    // Llama's rows are for a token of 1, of 32 and of 8 requests; the fifth is Qwen3.6's for a
    // token of 2.
    for (nth, rows, requests, right) in [
        (0, 1, 1, true),
        (0, 2, 1, false),
        (0, 1, 2, false),
        (2, 8, 8, true),
        (2, 8, 3, true),
        (2, 8, 31, true),
        (2, 8, 32, false),
        (2, 8, 2, false),
        (2, 16, 8, false),
        (2, 7, 7, false),
        (1, 32, 32, true),
        (1, 32, 62, true),
        (1, 32, 63, false),
        (4, 2, 2, true),
        (4, 2, 1, false),
        (4, 2, 3, false),
    ] {
        let found = asked!(fa3_split, nth, rows, requests, 4096);
        assert_eq!(
            found == 0,
            right,
            "fa3_split, row {nth} at {rows} rows of {requests} requests: {found}"
        );
    }
    // A row a request: no fewer requests than rows.
    for (nth, rows, requests, right) in [
        (0, 1, 1, true),
        (0, 2, 1, false),
        (2, 8, 8, true),
        (2, 8, 9, true),
        (2, 8, 7, false),
        (2, 8, 2, false),
        (2, 16, 8, false),
        (3, 32, 32, true),
        (3, 32, 63, false),
        (1, 2, 1, false),
    ] {
        let found = asked!(latent_split, nth, rows, requests, 4096);
        assert_eq!(
            found == 0,
            right,
            "latent_split, row {nth} at {rows} rows of {requests} requests: {found}"
        );
    }
    for (nth, requests, right) in [(0, 31, true), (0, 32, false), (1, 62, true), (1, 63, false)] {
        let found = asked!(fa3, nth, 512, requests, 4096);
        assert_eq!(
            found == 0,
            right,
            "fa3, row {nth} for {requests} requests: {found}"
        );
    }
    assert_eq!(
        [
            asked!(latent_split, HELD, 128, 32, LATENT_16.MAX_PAGES),
            asked!(latent_split, HELD, 128, 32, LATENT_16.MAX_PAGES + 1)
        ],
        // Once a launch.
        [0, 5]
    );
    // Llama's pools have 16 positions a page, Qwen3.6's 64: the most pages go by the row.
    for (nth, pool) in [(0, HEADS_32_8), (1, HEADS_16_2)] {
        let of = |pages: usize| {
            Ok::<_, &'static str>(impossible(
                &kv_write::variant(nth, ROWS, 8, REQUESTS, 8, PAGES, pages, SLOTS)?.contract()?,
            ))
        };
        assert_eq!(
            (of(most_pages(&pool))?, of(most_pages(&pool) + 1)?),
            (0, 1),
            "row {nth}"
        );
    }
    Ok(())
}

/// Each kernel of the family with one schedule a step is the entry of its name, at the step size
/// that its rule gives it and at no other.
#[test]
fn each_kernel_with_one_schedule_is_the_entry_of_its_name() {
    let entries =
        coral_kernel_h100::catalog::by_vocab::vocab_248320::one_schedule_a_step(&sizes::QWEN36)
            .expect("no fault");
    let said: Vec<_> = entries
        .iter()
        .map(|e| {
            (
                e.id.clone(),
                e.covers.buckets.clone(),
                e.covers.parts.clone(),
            )
        })
        .collect();
    let family = coral_kernel_h100::places::SPLIT_ONCE;
    let of = |name| {
        sizes::QWEN36
            .iter()
            .copied()
            .filter(|c| family.at(*c) == Some(name))
            .collect::<Vec<_>>()
    };
    let want = family.kernels.map(|k| {
        (
            format!("coral.h100/{}", k.name),
            of(k.name),
            vec![coral_plan_schema::kernel::PartPatternWire::Whole],
        )
    });
    assert_eq!(said, want);
}

//! **Whole numbers that a launch of a served contract reads and no fact of its contract bounds.** A
//! kernel may make an address of such a word, and then nothing that the contract says keeps it in
//! its memory: the check of a plan holds the places that the contract's own views name, and a table
//! that a view reads as numbers is none. So it is asked word by word: of each table of whole
//! numbers that a launch is said to read, at the plan's smallest step and at its largest, which
//! words has a fact from below and from above.
//!
//! **An argument with an open word stands in [`READ`] with what its kernel does with it, read in
//! the kernel's text by a person.** A new one is red here until its contract bounds it or somebody
//! has read the kernel. Words that an earlier launch of the same contract left are those of limit
//! (8) of the trust assumption `kernel-contracts`, which names those contracts.
//!
//! Not seen: a table that a kernel reads though its contract does not say so, a word before every
//! pointer that the launch is given, a word whose bound is too loose, and an address in a tensor
//! map.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_oracle::judge::stored::Elem;
use coral_plan_analysis::args::{linear_at, RealArgs};
use coral_plan_ir::data::{
    kind_width, AffineData, ArgData, AssertData, ContractData, EventData, LinearData, PolicyData,
    VarData, ViewData,
};
use coral_test_plans::wrong_launches::{builds, Build};
use std::collections::{BTreeMap, BTreeSet};

use crate::served_plans::served;

/// The oracle's `Elem` has no format for these: numbers to calculate with.
const CODES: [&str; 2] = ["coral/fp8-e4m3", "coral/fp8-e4m3-blk"];

fn is_integer_codec(policy: &PolicyData, codec: u64) -> bool {
    let row = usize::try_from(codec)
        .ok()
        .and_then(|i| policy.codecs.get(i));
    row.is_none_or(|r| {
        !CODES.contains(&r.id.as_str())
            && Elem::of_codec(&r.id, &r.attributes).map_or(true, Elem::is_integer)
    })
}

/// The builds of the card of target `name`.
fn builds_of(name: &str) -> Vec<Build> {
    if name.starts_with("mi210") {
        use coral_kernel_mi210::binaries::{code, coll, matmul};
        builds(
            &[code::ALL, coll::ALL, matmul::ALL].concat(),
            coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS,
        )
    } else {
        use coral_kernel_h100::binaries::{code, coll, matmul, matmul_v4};
        builds(
            &[code::ALL, coll::ALL, matmul::ALL, matmul_v4::ALL].concat(),
            coral_kernel_h100::launch_digests::LAUNCH_DIGESTS,
        )
    }
}

/// Whether `l` reads coordinate `d`.
fn reads(l: &LinearData, d: usize) -> bool {
    l.stride_terms.iter().any(|(x, _)| *x == d as u64)
        || l.terms.iter().any(|(k, v)| {
            *k != 0
                && match v {
                    VarData::Dim(x) => *x == d as u64,
                    VarData::ItemDiv(_) | VarData::ItemMod(_) => d == 0,
                    VarData::Param(_) => false,
                }
        })
}

/// The most points of a box that are all taken; of a larger one the first and the last of each side
/// and some between.
const WHOLE: i64 = 1 << 13;

/// The points of the box `bounds` at `args`, those coordinates alone that `asked` names, the others
/// 0; and whether they are all.
fn points(
    args: &RealArgs,
    bounds: &[LinearData],
    asked: &dyn Fn(usize) -> bool,
) -> (Vec<Vec<i64>>, bool) {
    let sides: Vec<i64> = bounds
        .iter()
        .map(|b| linear_at(args, &vec![0; bounds.len()], b).unwrap_or(0))
        .collect();
    if sides.iter().any(|n| *n <= 0) {
        return (vec![], true);
    }
    let all = sides
        .iter()
        .enumerate()
        .filter(|(d, _)| asked(*d))
        .fold(1i64, |a, (_, n)| a.saturating_mul(*n));
    let whole = all <= WHOLE;
    let mut out = vec![vec![]];
    for (d, n) in sides.iter().enumerate() {
        let here: Vec<i64> = if !asked(d) {
            vec![0]
        } else if whole || *n <= 8 {
            (0..*n).collect()
        } else {
            let some = [0, 1, 2, 3, 7, 31, 63, *n / 2, *n - 2, *n - 1];
            some.into_iter()
                .filter(|x| (0..*n).contains(x))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        };
        out = out
            .iter()
            .flat_map(|pt: &Vec<i64>| {
                here.iter().map(move |x| {
                    let mut pt = pt.clone();
                    pt.push(*x);
                    pt
                })
            })
            .collect();
    }
    (out, whole)
}

/// Whether the guards without a word hold at `pt`; and whether there is one with a word.
fn holds(args: &RealArgs, guards: &[AffineData], pt: &[i64]) -> bool {
    guards
        .iter()
        .filter(|g| g.words.is_empty())
        .all(|g| linear_at(args, pt, &g.linear).is_some_and(|x| x >= 0))
}

/// What the facts of a launch say of one word.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Said {
    /// It is held from below, always.
    low: bool,
    /// From above.
    high: bool,
    /// From below where another word says so.
    low_if: bool,
    /// From above there.
    high_if: bool,
}

/// How a word stands.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum How {
    Bounded,
    BoundedIf,
    /// From above alone.
    AtMost,
    /// From below alone.
    AtLeast,
    /// Another word says which it is.
    ByAWord,
    Nothing,
}

impl Said {
    fn how(self) -> How {
        if self.low && self.high {
            How::Bounded
        } else if (self.low || self.low_if) && (self.high || self.high_if) {
            How::BoundedIf
        } else if self == Said::default() {
            How::Nothing
        } else if self.high || self.high_if {
            How::AtMost
        } else {
            How::AtLeast
        }
    }
}

/// **A fact of a large box**, whose words are not listed: which places it names is worked out from
/// its terms.
struct Family {
    buffer: u64,
    width: i64,
    constant: i64,
    /// How far a step of each coordinate goes, the farthest first, and how many steps there are.
    steps: Vec<(i64, i64, usize)>,
    guards: Vec<AffineData>,
    rank: usize,
    says: Said,
}

impl Family {
    /// Whether it speaks of the word at byte `at` of `buffer`.
    fn has(&self, args: &RealArgs, buffer: u64, at: i64) -> bool {
        if buffer != self.buffer || at % self.width != 0 {
            return false;
        }
        let (mut left, mut pt) = (at / self.width - self.constant, vec![0; self.rank]);
        for (by, n, d) in &self.steps {
            let x = (left / by).clamp(0, n - 1);
            pt[*d] = x;
            left -= by * x;
        }
        left == 0 && holds(args, &self.guards, &pt)
    }
}

impl Said {
    fn and(self, b: Said) -> Said {
        Said {
            low: self.low || b.low,
            high: self.high || b.high,
            low_if: self.low_if || b.low_if,
            high_if: self.high_if || b.high_if,
        }
    }
}

/// By buffer and byte what the facts of `e` say of the word there, and those over large boxes.
fn said(args: &RealArgs, e: &EventData) -> (BTreeMap<(u64, i64), Said>, Vec<Family>) {
    let (mut out, mut large): (BTreeMap<(u64, i64), Said>, Vec<Family>) = Default::default();
    for f in &e.int_pre {
        let AssertData::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = f
        else {
            continue;
        };
        let by_words = guards.iter().any(|g| !g.words.is_empty());
        for (k, w) in conclusion.words.iter().filter(|(k, _)| *k != 0) {
            let asked = |d: usize| {
                reads(&w.index, d)
                    || guards
                        .iter()
                        .filter(|g| g.words.is_empty())
                        .any(|g| reads(&g.linear, d))
            };
            let says = match (*k > 0, by_words) {
                (true, false) => Said {
                    low: true,
                    ..Said::default()
                },
                (true, true) => Said {
                    low_if: true,
                    ..Said::default()
                },
                (false, false) => Said {
                    high: true,
                    ..Said::default()
                },
                (false, true) => Said {
                    high_if: true,
                    ..Said::default()
                },
            };
            let width = i64::try_from(kind_width(&w.kind)).expect("a width");
            let (points, whole) = points(args, bounds, &asked);
            if !whole {
                let zero = vec![0; bounds.len()];
                let constant = linear_at(args, &zero, &w.index).unwrap_or(0);
                let mut steps: Vec<(i64, i64, usize)> = (0..bounds.len())
                    .filter(|d| reads(&w.index, *d))
                    .map(|d| {
                        let mut pt = zero.clone();
                        pt[d] = 1;
                        let by = linear_at(args, &pt, &w.index).unwrap_or(0) - constant;
                        (by, linear_at(args, &zero, &bounds[d]).unwrap_or(0), d)
                    })
                    .collect();
                assert!(
                    steps.iter().all(|x| x.0 > 0),
                    "a table that is read backwards"
                );
                steps.sort_unstable_by_key(|x| -x.0);
                large.push(Family {
                    buffer: w.buffer.0,
                    width,
                    constant,
                    steps,
                    guards: guards.clone(),
                    rank: bounds.len(),
                    says,
                });
                continue;
            }
            for pt in points {
                if !holds(args, guards, &pt) {
                    continue;
                }
                if let Some(at) = linear_at(args, &pt, &w.index) {
                    let of = out.entry((w.buffer.0, at * width)).or_default();
                    *of = of.and(says);
                }
            }
        }
    }
    (out, large)
}

/// The words that `v` reads, by buffer and byte; `None` in place of a byte that another word names.
fn words(args: &RealArgs, v: &ViewData) -> BTreeSet<(u64, Option<i64>)> {
    let mut out = BTreeSet::new();
    for pt in points(args, &v.bounds, &|_| true).0 {
        if !holds(args, &v.guards, &pt) {
            continue;
        }
        for c in &v.cells {
            let at = c
                .offset
                .words
                .is_empty()
                .then(|| linear_at(args, &pt, &c.offset.linear))
                .flatten();
            out.insert((c.buffer.0, at));
        }
    }
    out
}

/// By buffer the arguments of `e` that point into it: from which byte on, and the name of each.
fn arguments(
    args: &RealArgs,
    e: &EventData,
    builds: &[Build],
) -> BTreeMap<u64, Vec<(i64, String)>> {
    let mut out: BTreeMap<u64, Vec<(i64, String)>> = BTreeMap::new();
    for l in &e.launches {
        let build = builds.iter().find(|x| x.digest == l.digest);
        for (i, a) in l.args.iter().enumerate() {
            let ArgData::Ptr { buffer, offset } = a else {
                continue;
            };
            let from = linear_at(args, &[0], &offset.linear).unwrap_or(0);
            let name = build.map_or_else(
                || format!("launch of no build, argument {i}"),
                |x| format!("{}.{}", x.entry, x.params.get(i).copied().unwrap_or("?")),
            );
            out.entry(buffer.0).or_default().push((from, name));
        }
    }
    out
}

/// The name of the argument that points at byte `at` of a buffer or nearest before it; `None` where
/// each points behind it.
fn argument(of: Option<&Vec<(i64, String)>>, at: i64) -> Option<&str> {
    of.into_iter()
        .flatten()
        .filter(|(from, _)| *from <= at)
        .max_by_key(|(from, _)| *from)
        .map(|(_, name)| name.as_str())
}

/// The words of one table of one launch that no fact bounds always: how many there are of each
/// kind, and the first of them.
type Table = BTreeMap<How, (usize, i64)>;

/// What a kernel does with a word that is open.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Use {
    /// It tests or clamps the word before it reads or writes by it.
    Tested,
    /// It passes over the row whose word is open: nobody has that row.
    PassedOver,
    /// It compares it, calculates with it or hands it on, and makes no address of it.
    NoAddress,
    /// It only writes the table.
    Written,
    /// The last word of a record of eight, which holds nothing.
    Filler,
    /// The tensor maps of a processor: the trust assumption `h100-processor-slots`.
    ProcessorNotes,
}
use Use::{Filler, NoAddress, PassedOver, ProcessorNotes, Tested, Written};

/// **The arguments with open words**: how the build's name begins, the parameter, what the kernel
/// does, and one of the targets that need the row. Each was read in the kernel's own text.
const READ: &[(&str, &str, Use, &str)] = &[
    // The gathers give zeros for a number that names no row of their table.
    ("embed_gather_", "tok", Tested, "h100"),
    ("embed_rows_", "tok", Tested, "mi210-gemma3"),
    ("rope_rows_gather_", "positions", Tested, "h100"),
    (
        "draft_head_input_",
        "ids",
        Tested,
        "h100-deepseek-v2-drafter",
    ),
    ("ind_a35afd45", "in_ptr0", Tested, "mi210-gemma3-pictures"),
    // A slot below 0 stores nothing, and those of rows that nobody has are held to that.
    ("kv_write_", "slot_mapping_ptr", Tested, "mi210"),
    ("vllm_kv_write_", "slot_mapping", Tested, "h100"),
    ("ds_latent_in", "slot", Tested, "h100-deepseek-v2"),
    (
        "v4_entry_",
        "slot_mapping_ptr",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_entry_",
        "kv_slot_mapping_ptr",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_index_entry_",
        "slot_mapping_ptr",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_index_entry_",
        "kv_slot_mapping_ptr",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_partial_rows_",
        "slot_mapping_ptr",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_query_and_row_",
        "slot_mapping",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_block_list_i32",
        "slots",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_chosen_rows_i32",
        "choice",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_four_chosen_i32",
        "choice",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_unpack_chosen_bf16",
        "choice",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_live_choices_i32",
        "ids",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_picked_sum_bf16",
        "pick",
        Tested,
        "h100-deepseek4-drafts",
    ),
    (
        "uattn_",
        "mm_prefix_range_ptr",
        Tested,
        "mi210-gemma3-pictures",
    ),
    // The word that a step takes in, brought into the vocabulary by the kernel itself.
    ("ind_2e3ec014", "in_ptr2", Tested, "mi210-drafter"),
    ("ind_2e3ec014", "in_ptr3", Tested, "mi210-drafter"),
    // It has left the row by its slot before it reads this.
    (
        "v4_entry_",
        "token_to_req_indices_ptr",
        PassedOver,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_index_entry_",
        "token_to_req_indices_ptr",
        PassedOver,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_block_list_i32",
        "first",
        PassedOver,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_block_list_i32",
        "low",
        PassedOver,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_unpack_pages_i32",
        "first",
        PassedOver,
        "h100-deepseek4-drafts",
    ),
    (
        "v4_unpack_pages_i32",
        "low",
        PassedOver,
        "h100-deepseek4-drafts",
    ),
    // The last start alone is read, and that one is bounded.
    (
        "v4_live_choices_i32",
        "starts",
        PassedOver,
        "h100-deepseek4-drafts",
    ),
    // How many rows live, and how many entries there are: compared.
    ("moe_pick8_live_", "live", NoAddress, "h100-deepseek-v2"),
    ("moe_pick9_", "live", NoAddress, "h100-qwen36"),
    ("chosen_order_", "live", NoAddress, "h100-deepseek-v2"),
    (
        "fmoe_ep_",
        "num_tokens_post_padded_ptr",
        NoAddress,
        "h100-deepseek-v2",
    ),
    (
        "q36",
        "num_tokens_post_padded_ptr",
        NoAddress,
        "h100-qwen36",
    ),
    // Its rest by the length of a block.
    (
        "v4_partial_rows_",
        "positions_ptr",
        NoAddress,
        "h100-deepseek4-drafts",
    ),
    ("ds_latent_in", "pos", NoAddress, "h100-deepseek-v2"),
    ("sample_bf16", "pos", NoAddress, "h100"),
    ("sample_bf16", "words", NoAddress, "h100"),
    // A word in which the kernel sets a bit.
    ("embed_gather_", "err", NoAddress, "h100"),
    ("rope_rows_gather_", "err", NoAddress, "h100"),
    // It copies a card's list, number by number.
    (
        "v4_lists_join_i32",
        "list0",
        NoAddress,
        "h100-deepseek4-drafts",
    ),
    // The word behind the last request is how many rows are of a request: it is compared with a
    // row's place.
    (
        "v4_lists_unlike_i32",
        "starts",
        NoAddress,
        "h100-deepseek4-drafts",
    ),
    ("fi_rmsnorm_", "err", NoAddress, "h100-deepseek4-drafts"),
    // What is gathered, and handed on.
    ("ind_8936fe52", "in_ptr1", NoAddress, "mi210-drafter"),
    (
        "ind_d950b47b",
        "in_ptr0",
        NoAddress,
        "mi210-gemma3-pictures",
    ),
    (
        "nccl_all_gather_",
        "send",
        NoAddress,
        "h100-deepseek4-drafts",
    ),
    ("rccl_tree_all_gather_", "send", NoAddress, "mi210-drafter"),
    (
        "v4_table_rows_i32",
        "table",
        NoAddress,
        "h100-deepseek4-drafts",
    ),
    ("v4_fp4_", "B", NoAddress, "h100-deepseek4-drafts"),
    ("v4_fp4_", "BS", NoAddress, "h100-deepseek4-drafts"),
    (
        "conv_guess_states_",
        "front",
        Written,
        "h100-qwen36-fp8-mtp",
    ),
    ("conv_guess_states_", "seat", Written, "h100-qwen36-fp8-mtp"),
    ("gdn_guess_tables_", "asked", Written, "h100-qwen36-fp8-mtp"),
    (
        "gdn_guess_tables_",
        "places",
        Written,
        "h100-qwen36-fp8-mtp",
    ),
    (
        "flashmla_",
        "params.tile_scheduler_metadata_ptr",
        Filler,
        "h100-deepseek4-drafts",
    ),
    (
        "fi_gdn_prefill_",
        "g_tensormaps.ptr",
        ProcessorNotes,
        "h100-qwen36",
    ),
    (
        "fi_gdn_prefill_",
        "g_load_tensormaps.ptr",
        ProcessorNotes,
        "h100-qwen36",
    ),
];

/// The contracts whose launches leave each other open words though limit (8) does not name them,
/// for `docs/guarantee/50b-what-k-says.md` says that they state a range: `window_attention` for all
/// but the [`Use::Filler`] of a record, `prompt_entries` for where the pages begin of a request
/// that has rows. Its kernel reads the other ones of no request.
const STATED: [&str; 2] = ["window_attention", "prompt_entries.once"];

/// The names of limit (8), with the card of each.
fn limit_8() -> Result<BTreeSet<(String, String)>, String> {
    const FILE: &str = "../../trust/assumptions/kernel-contracts.md";
    const NAMES: &str = "**Limit (8), the served contracts with such numbers**, sorted:";
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let row = text.split_once(NAMES).ok_or("no limit (8)")?.1;
    let names = row.lines().filter_map(|l| {
        let (name, card) = l.strip_prefix("- `")?.split_once("`, ")?;
        Some((name.to_string(), card.to_string()))
    });
    Ok(names.collect())
}

/// A table of a launch: the argument that points at it, and whether an earlier launch of its
/// contract made it.
type Argument = (String, bool);

/// **The tables of `c` with words that no fact of it bounds**, at the parameters `ints`, by
/// argument. A table that no launch is given is none.
fn open_words(
    policy: &PolicyData,
    c: &ContractData,
    ints: Vec<i64>,
    builds: &[Build],
) -> BTreeMap<Argument, Table> {
    let args = RealArgs { ints, base: vec![] };
    let facts: Vec<_> = c.events.iter().map(|e| said(&args, e)).collect();
    let writes: Vec<BTreeSet<u64>> = c
        .events
        .iter()
        .map(|e| {
            e.writes
                .iter()
                .flat_map(|v| v.cells.iter().chain(&v.write_units))
                .map(|x| x.buffer.0)
                .collect()
        })
        .collect();
    // A fact that another launch asks holds here too, where no launch between the two writes the
    // table.
    let holds_at =
        |b: u64, i: usize, j: usize| writes[i.min(j)..i.max(j)].iter().all(|w| !w.contains(&b));
    let mut out: BTreeMap<Argument, Table> = BTreeMap::new();
    for (j, e) in c.events.iter().enumerate() {
        let given = arguments(&args, e, builds);
        let read: BTreeSet<_> = e
            .reads
            .iter()
            .filter(|v| is_integer_codec(policy, v.codec))
            .flat_map(|v| words(&args, v))
            .filter(|(b, _)| given.contains_key(b))
            .collect();
        // By buffer, argument and state the words, so that a name is made once.
        let mut all: BTreeMap<(u64, &str, How), (usize, i64)> = BTreeMap::new();
        for (b, at) in read {
            let how = match at {
                Some(at) => facts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| holds_at(b, *i, j))
                    .fold(Said::default(), |a, (_, (said, large))| {
                        large.iter().filter(|f| f.has(&args, b, at)).fold(
                            a.and(said.get(&(b, at)).copied().unwrap_or_default()),
                            |a, f| a.and(f.says),
                        )
                    })
                    .how(),
                None => How::ByAWord,
            };
            // A launch that is given the end of a table alone reaches no word before it.
            let Some(of) = argument(given.get(&b), at.unwrap_or(0)) else {
                continue;
            };
            if how > How::BoundedIf {
                let at = at.unwrap_or(-1);
                let one = all.entry((b, of, how)).or_insert((0, at));
                *one = (one.0 + 1, one.1.min(at));
            }
        }
        for ((b, of, how), (n, first)) in all {
            let made = writes[..j].iter().any(|w| w.contains(&b));
            let one = out
                .entry((of.to_string(), made))
                .or_default()
                .entry(how)
                .or_insert((0, first));
            *one = (one.0 + n, one.1.min(first));
        }
    }
    out
}

/// The place in [`READ`] of the argument `of`.
fn reason(of: &str) -> Option<usize> {
    let (build, param) = of.split_once('.')?;
    READ.iter()
        .position(|(b, p, ..)| build.starts_with(b) && *p == param)
}

/// What is wrong with the open words of a contract named `name` on `card`.
fn unread(
    name: &str,
    card: &str,
    open: &BTreeMap<Argument, Table>,
    limit: &BTreeSet<(String, String)>,
) -> Vec<String> {
    let named = limit.contains(&(name.to_string(), card.to_string())) || STATED.contains(&name);
    let known = |of: &str, made: bool| if made { named } else { reason(of).is_some() };
    open.iter()
        .filter(|((of, made), _)| !known(of, *made))
        .map(|((of, made), table)| {
            let left = if *made { ", left by an earlier launch" } else { "" };
            format!("{name} on the {card}: {of}{left}: words that no fact bounds, by kind how many and the first byte: {table:?}")
        })
        .collect()
}

/// What was found over the plans of a target.
#[derive(Default)]
struct Asked {
    /// Open words without a reason, a sentence each.
    wrong: BTreeSet<String>,
    /// The rows of [`READ`] that were needed.
    used: BTreeSet<usize>,
    /// How many contracts were asked.
    contracts: usize,
}

/// How many threads share the contracts of a plan.
const THREADS: usize = 4;

/// **Each contract of `target`, asked once**: the layers of a model have the same one over other
/// buffers. At the two ends of each frame under which a plan runs it.
fn ask(target: &str) -> Result<Asked, String> {
    let (builds, limit) = (builds_of(target), limit_8()?);
    let mut out = Asked::default();
    for p in &served(|t| t.name == target)? {
        let d = &p.deployment;
        let mut runs: Vec<BTreeSet<Vec<i64>>> = vec![BTreeSet::new(); d.contracts.len()];
        for q in &d.plans {
            let of = &q.frame.params;
            for u in &q.units {
                let at = usize::try_from(u.contract.0).expect("a contract's place");
                runs[at].insert(of.iter().map(|x| x.0).collect());
                runs[at].insert(of.iter().map(|x| x.1).collect());
            }
        }
        let (mut seen, mut asked) = (BTreeSet::new(), vec![]);
        for ((origin, c), ends) in p.built.origins.iter().zip(&d.contracts).zip(runs) {
            // Work of the host launches no kernel.
            let Some(o) = origin else { continue };
            let params: Vec<u64> = o.params.iter().map(|x| x.0).collect();
            let same = (
                o.name.clone(),
                o.variant,
                o.sizes.clone(),
                params,
                o.states_values,
            );
            if !seen.insert((same, ends.clone())) {
                continue;
            }
            asked.push((o, c, ends));
        }
        // Each contract is asked by itself, so four threads share them.
        let card = p.target.card.device_noun;
        let part = &|first: usize| {
            let mut out = Asked::default();
            for (o, c, ends) in asked.iter().skip(first).step_by(THREADS) {
                for ints in ends {
                    let open = open_words(&d.policy, c, ints.clone(), &builds);
                    let own = open.keys().filter(|(_, made)| !made);
                    out.used.extend(own.filter_map(|(of, _)| reason(of)));
                    out.wrong.extend(unread(&o.name, card, &open, &limit));
                }
            }
            out
        };
        let parts: Vec<Asked> = std::thread::scope(|s| {
            let all: Vec<_> = (0..THREADS).map(|n| s.spawn(move || part(n))).collect();
            all.into_iter()
                .map(|t| t.join().expect("no panic"))
                .collect()
        });
        for x in parts {
            out.used.extend(x.used);
            out.wrong.extend(x.wrong);
        }
        println!(
            "{}: {} contracts, {} that differ in more than their buffers",
            p.name(),
            d.contracts.len(),
            asked.len()
        );
        out.contracts += asked.len();
    }
    Ok(out)
}

/// The listed targets and those that were taken off the list for a while
/// ([`coral_cli::WITHDRAWN`]), which have a test each below.
const ALONE: [&str; 11] = [
    "mi210",
    "mi210-drafter",
    "mi210-gemma3",
    "mi210-gemma3-pictures",
    "h100",
    "h100-qwen36",
    "h100-deepseek-v2",
    "h100-deepseek-v2-drafter",
    "h100-qwen36-fp8",
    "h100-qwen36-fp8-mtp",
    "h100-deepseek4-drafts",
];

/// Asked of one target: no open word without a reason, and no row of [`READ`] left over that it is
/// to need: a build that is launched no more takes its reason with it.
fn all_read(target: &str) -> Result<(), String> {
    let of = ask(target)?;
    assert!(
        of.contracts > 0 && !of.used.is_empty(),
        "{target}: nothing was asked"
    );
    assert_eq!(of.wrong, BTreeSet::new(), "{target}");
    let over = (0..READ.len()).filter(|i| READ[*i].3 == target && !of.used.contains(i));
    let over: Vec<_> = over.map(|i| READ[i]).collect();
    assert_eq!(over, vec![], "rows that {target} does not need");
    Ok(())
}

/// **A listed target has its test here, and each row of [`READ`] names one of them.**
#[test]
fn every_listed_target_is_asked_and_every_reason_names_one() {
    let listed = coral_cli::SERVED.iter().chain(coral_cli::WITHDRAWN);
    let listed: BTreeSet<&str> = listed.map(|t| t.name()).collect();
    assert_eq!(listed, ALONE.into(), "give each listed target a test below");
    let nobodys = READ.iter().filter(|row| !ALONE.contains(&row.3));
    assert_eq!(nobodys.count(), 0, "rows that name no target");
}

/// **A contract that loses its facts of one table is found, by the table's argument**: Qwen3.6's
/// rule over a prompt without what it says of the units that it goes by. Taken away from one side,
/// from the other, and from both.
#[test]
fn a_table_without_its_facts_is_found() -> Result<(), String> {
    const TARGET: &str = "h100-qwen36";
    const RULE: &str = "gated_delta_prompt";
    const UNITS: &str = "fi_gdn_prefill_rows_bf16.g_state_indices.ptr";
    let (builds, limit) = (builds_of(TARGET), limit_8()?);
    let all = served(|t| t.name == TARGET)?;
    let d = &all.first().ok_or("no plans")?.deployment;
    let is_rule = |c: usize| {
        let origin = all[0].built.origins.get(c).and_then(Option::as_ref);
        origin.is_some_and(|o| o.name == RULE)
    };
    let (c, ints) = d
        .plans
        .iter()
        .find_map(|q| {
            let unit = q.units.iter().find(|u| is_rule(u.contract.0 as usize))?;
            let ints: Vec<i64> = q.frame.params.iter().map(|x| x.0).collect();
            Some((&d.contracts[unit.contract.0 as usize], ints))
        })
        .ok_or("no plan has the rule")?;
    let args = RealArgs {
        ints: ints.clone(),
        base: vec![],
    };
    let units = c
        .events
        .iter()
        .flat_map(|e| arguments(&args, e, &builds))
        .find(|(_, names)| names.iter().any(|(_, name)| name == UNITS))
        .ok_or("the rule is given no table of units")?
        .0;
    let without = |gone: &dyn Fn(i64) -> bool| {
        let mut c = c.clone();
        for e in &mut c.events {
            e.int_pre.retain(|f| match f {
                AssertData::AllHold { conclusion, .. } => !conclusion
                    .words
                    .iter()
                    .any(|(k, w)| w.buffer.0 == units && gone(*k)),
                _ => true,
            });
        }
        unread(
            RULE,
            "H100",
            &open_words(&d.policy, &c, ints.clone(), &builds),
            &limit,
        )
    };
    assert_eq!(without(&|_| false), Vec::<String>::new());
    let planted: [(&str, &dyn Fn(i64) -> bool); 3] = [
        ("AtMost", &|k| k > 0),
        ("AtLeast", &|k| k < 0),
        ("Nothing", &|_| true),
    ];
    for (which, gone) in planted {
        let said = without(gone);
        assert!(
            said.iter().any(|s| s.contains(UNITS) && s.contains(which)),
            "{which}: {said:?}"
        );
    }
    Ok(())
}

#[test]
fn mi210_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("mi210")
}

#[test]
fn mi210_drafter_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("mi210-drafter")
}

#[test]
fn mi210_gemma3_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("mi210-gemma3")
}

#[test]
fn mi210_gemma3_pictures_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("mi210-gemma3-pictures")
}

#[test]
fn h100_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("h100")
}

#[test]
fn h100_qwen36_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("h100-qwen36")
}

#[test]
fn h100_deepseek_v2_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("h100-deepseek-v2")
}

#[test]
fn h100_deepseek_v2_drafter_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("h100-deepseek-v2-drafter")
}

#[test]
fn h100_qwen36_fp8_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("h100-qwen36-fp8")
}

#[test]
fn h100_qwen36_fp8_mtp_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("h100-qwen36-fp8-mtp")
}

#[test]
fn h100_deepseek4_drafts_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("h100-deepseek4-drafts")
}

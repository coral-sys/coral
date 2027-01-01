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
use coral_plan_schema::origin::{DeclarationOriginWire, JoinOriginWire};
use coral_test_plans::wrong_launches::{builds, Build};
use std::collections::{BTreeMap, BTreeSet};

use crate::served_plans::{served, whole};

/// The oracle's `Elem` has no format for these: numbers to calculate with.
const CODES: [&str; 2] = ["coral/fp8-e4m3", "coral/fp8-e4m3-blk"];

/// Whole numbers between two bounds that the format itself says: a file with another one is refused
/// where its numbers are read, and no launch writes in them ([`open_words`] holds that). So each
/// word of such a weight is bounded from below and from above, whatever a contract says of it.
const WITHIN: [&str; 2] = ["coral/i64-within", "coral/u8-within"];

/// The id of the format `codec`.
fn format_of(policy: &PolicyData, codec: u64) -> Option<&str> {
    let row = policy.codecs.get(usize::try_from(codec).ok()?)?;
    Some(row.id.as_str())
}

fn is_integer_codec(policy: &PolicyData, codec: u64) -> bool {
    let row = usize::try_from(codec)
        .ok()
        .and_then(|i| policy.codecs.get(i));
    row.is_none_or(|r| {
        !CODES.contains(&r.id.as_str())
            && !WITHIN.contains(&r.id.as_str())
            && Elem::of_codec(&r.id, &r.attributes).map_or(true, Elem::is_integer)
    })
}

/// The builds of the card of target `name`.
fn builds_of(name: &str) -> Vec<Build> {
    if name.starts_with("tpu") {
        // A text has no names for its arguments: each goes by its place. The largest programs, of
        // a whole step, have 16,428; one of a single operator a few for each chip.
        let places: Vec<&str> = (0..16_640).map(|i| &*i.to_string().leak()).collect();
        let most = |entry: &str| {
            if entry.starts_with("merged_") {
                16_640
            } else {
                1_024
            }
        };
        let one = |(entry, digest): &(&'static str, &str)| Build {
            entry,
            params: places[..most(entry)].to_vec(),
            digest: (0..digest.len() / 2)
                .filter_map(|i| u8::from_str_radix(&digest[2 * i..2 * i + 2], 16).ok())
                .collect(),
        };
        coral_kernel_tpu::programs::DIGESTS
            .iter()
            .map(one)
            .collect()
    } else if name.starts_with("mi210") {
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
    /// From above, always, and by a number below 0.
    below_zero: bool,
}

/// How a word stands.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum How {
    Bounded,
    BoundedIf,
    /// From above alone, by a number below 0.
    BelowZero,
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
        } else if self.below_zero {
            How::BelowZero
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
            below_zero: self.below_zero || b.below_zero,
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
                    // The conclusion is that `linear + k * word` is 0 or more: with `k` below 0 and
                    // no other word, one below 0 for `linear` leaves the word no other number.
                    let rest = linear_at(args, &pt, &conclusion.linear);
                    let says = Said {
                        below_zero: says.high
                            && conclusion.words.len() == 1
                            && rest.is_some_and(|x| x < 0),
                        ..says
                    };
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

/// The format of plain bytes.
const PLAIN_BYTES: &str = "coral/u8";

/// **The programs of which every array of plain bytes was followed at once**, each with the name by
/// which [`READ`] has all of them: DeepSeek-V4-Flash's two steps for v6e, whose stores of rows and
/// whose weights are such arrays, over a thousand arguments a step.
const BYTES_OF: [(&str, &str); 2] = [
    ("merged_9b2cc48dec61.", "merged_9b2cc48dec61.bytes"),
    ("merged_3ef4c005ecbd.", "merged_3ef4c005ecbd.bytes"),
];

/// The name by which an argument is looked up that a launch reads as plain `bytes`, or in another
/// format.
fn by_kind(of: &str, bytes: bool) -> &str {
    let all = BYTES_OF
        .iter()
        .find(|(build, _)| bytes && of.starts_with(build));
    all.map_or(of, |x| x.1)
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
    /// It leaves out a write by a number below 0, and by no other: so each open word has to be
    /// below 0 by a fact of the contract, which [`unread`] asks.
    OutBelowZero,
    /// It compares it, calculates with it or hands it on, and makes no address of it.
    NoAddress,
    /// Four bits of it at the most are the row of tables of sixteen that the kernel has in its
    /// registers, and else it makes no address of it.
    FourBits,
    /// It only writes the table.
    Written,
    /// The last word of a record of eight, which holds nothing.
    Filler,
    /// The tensor maps of a processor: the trust assumption `h100-processor-slots`.
    ProcessorNotes,
}
use Use::{Filler, FourBits, NoAddress, OutBelowZero, PassedOver, ProcessorNotes, Tested, Written};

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
    // The programs of the TPU: a word is open where no request has its row, and an argument goes by
    // its place in the launch. Read in the seven texts,
    // each with its lines. A program has the name of its text's digest, so another text needs
    // another reading. Of the operations that take an index a gather clamps it into the array, and
    // a scatter leaves out a write to a place that is not there. The tokens and the positions: the
    // program asks the range and gives zeros for a number out of it.
    ("merged_742456447e05", "0", Tested, "tpu"),
    ("merged_742456447e05", "17", Tested, "tpu"),
    ("merged_aca3b89e04fb", "0", Tested, "tpu"),
    ("merged_aca3b89e04fb", "17", Tested, "tpu"),
    // Where a row's keys and values go in the pool: a scatter. The fact is `slots_of`
    // (std/kernels/tpu/src/contracts/ranks/parts/pages.rs).
    ("merged_742456447e05", "90", OutBelowZero, "tpu"),
    ("merged_aca3b89e04fb", "90", OutBelowZero, "tpu"),
    ("merged_ab3adbd8e8ef", "139", OutBelowZero, "tpu"),
    ("merged_9a68f901a69b", "139", OutBelowZero, "tpu"),
    // The settings and the positions of the sampler: it calculates with them.
    ("merged_3ee0057cc111", "83", NoAddress, "tpu"),
    ("merged_3ee0057cc111", "84", NoAddress, "tpu"),
    ("all8_picked_heads_sampled_", "17", NoAddress, "tpu"),
    ("all8_picked_heads_sampled_", "18", NoAddress, "tpu"),
    // The rows whose heads are asked for: the gather clamps. The result goes to a place that nobody
    // has.
    ("all8_picked_heads_sampled_", "0", Tested, "tpu"),
    // Llama's programs for v6e, twenty-three of the twenty-six texts: each argument of whole
    // numbers followed in every text to each operation that uses it. What stands between an
    // argument and the place that it names is the same in all eleven texts of steps but for the
    // names of the values and the number of rows. First the four steps that sample, then their
    // greedy ones, then the three with prompts. Those with prompts for at most 32 requests stand
    // behind all of them. The host's token: taken or not by a table that is only compared, then the
    // range is asked, as above.
    ("merged_c95a2f3a39a4", "0", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "0", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "0", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "0", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "0", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "0", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "0", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "0", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "0", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "0", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "0", Tested, "tpu-v6e"),
    // The picks that the step before left, and the arrays beside them on the chips 1 to 7: numbers,
    // of which chip 0's alone count, and which go through the range of a token like the host's. A
    // step of fewer rows than requests also hands on the picks of the others.
    ("merged_c95a2f3a39a4", "1", Tested, "tpu-v6e"),
    ("merged_c95a2f3a39a4", "2", Tested, "tpu-v6e"),
    ("merged_c95a2f3a39a4", "3", Tested, "tpu-v6e"),
    ("merged_c95a2f3a39a4", "4", Tested, "tpu-v6e"),
    ("merged_c95a2f3a39a4", "5", Tested, "tpu-v6e"),
    ("merged_c95a2f3a39a4", "6", Tested, "tpu-v6e"),
    ("merged_c95a2f3a39a4", "7", Tested, "tpu-v6e"),
    ("merged_c95a2f3a39a4", "8", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "1", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "2", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "3", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "4", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "5", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "6", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "7", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "8", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "1", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "2", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "3", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "4", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "5", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "6", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "7", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "8", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "1", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "2", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "3", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "4", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "5", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "6", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "7", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "8", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "1", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "2", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "3", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "4", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "5", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "6", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "7", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "8", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "1", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "2", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "3", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "4", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "5", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "6", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "7", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "8", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "1", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "2", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "3", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "4", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "5", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "6", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "7", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "8", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "1", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "2", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "3", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "4", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "5", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "6", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "7", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "8", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "1", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "2", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "3", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "4", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "5", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "6", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "7", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "8", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "1", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "2", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "3", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "4", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "5", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "6", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "7", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "8", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "1", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "2", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "3", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "4", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "5", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "6", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "7", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "8", Tested, "tpu-v6e"),
    // The positions: the range is asked, and zeros are given for a number out of it. The sampler
    // calculates with them.
    ("merged_c95a2f3a39a4", "19", Tested, "tpu-v6e"),
    ("merged_e3399f87d1f0", "19", Tested, "tpu-v6e"),
    ("merged_51e69d3668fd", "19", Tested, "tpu-v6e"),
    ("merged_2657895ed01d", "19", Tested, "tpu-v6e"),
    ("merged_20bb27b7b626", "19", Tested, "tpu-v6e"),
    ("merged_11812d0c008b", "19", Tested, "tpu-v6e"),
    ("merged_752ce4327c79", "19", Tested, "tpu-v6e"),
    ("merged_3b42b11f4d44", "19", Tested, "tpu-v6e"),
    ("merged_3962b1c23f1e", "19", Tested, "tpu-v6e"),
    ("merged_c6a936da90ad", "19", Tested, "tpu-v6e"),
    ("merged_82bde5eb7648", "19", Tested, "tpu-v6e"),
    // Where a row's keys and values go in the pool: a scatter by the larger of the place and -1,
    // and where that is -1 by -1 less the row's own number, so that no two rows name one place.
    ("merged_c95a2f3a39a4", "68", OutBelowZero, "tpu-v6e"),
    ("merged_e3399f87d1f0", "68", OutBelowZero, "tpu-v6e"),
    ("merged_51e69d3668fd", "68", OutBelowZero, "tpu-v6e"),
    ("merged_2657895ed01d", "68", OutBelowZero, "tpu-v6e"),
    ("merged_20bb27b7b626", "68", OutBelowZero, "tpu-v6e"),
    ("merged_11812d0c008b", "68", OutBelowZero, "tpu-v6e"),
    ("merged_752ce4327c79", "68", OutBelowZero, "tpu-v6e"),
    ("merged_3b42b11f4d44", "68", OutBelowZero, "tpu-v6e"),
    ("merged_3962b1c23f1e", "68", OutBelowZero, "tpu-v6e"),
    ("merged_c6a936da90ad", "68", OutBelowZero, "tpu-v6e"),
    ("merged_82bde5eb7648", "68", OutBelowZero, "tpu-v6e"),
    // The settings in a whole step: the sampler calculates with them, and no operation of a greedy
    // text uses them. The steps with prompts do not take them.
    ("merged_c95a2f3a39a4", "2608", NoAddress, "tpu-v6e"),
    ("merged_e3399f87d1f0", "2608", NoAddress, "tpu-v6e"),
    ("merged_51e69d3668fd", "2608", NoAddress, "tpu-v6e"),
    ("merged_2657895ed01d", "2608", NoAddress, "tpu-v6e"),
    ("merged_20bb27b7b626", "2608", NoAddress, "tpu-v6e"),
    ("merged_11812d0c008b", "2608", NoAddress, "tpu-v6e"),
    ("merged_752ce4327c79", "2608", NoAddress, "tpu-v6e"),
    ("merged_3b42b11f4d44", "2608", NoAddress, "tpu-v6e"),
    // The heads over picked rows, for 256 and for 32 picks: the gather of the rows clamps. The
    // sampling ones calculate with the settings and the positions, and no operation of the greedy
    // ones uses either. Gemma 3's eight texts of these names, for 64 picks out of 128 to 1,024
    // rows, were read too, and Qwen's fourteen, for 32 and for 256 picks out of 256 to 2,048: the
    // same holds of them, and of DeepSeek-V4's one, for 32 picks out of 1,024.
    ("all8_picked_heads_once_", "0", Tested, "tpu-v6e"),
    ("all8_picked_heads_once_", "17", NoAddress, "tpu-v6e"),
    ("all8_picked_heads_once_", "18", NoAddress, "tpu-v6e"),
    ("all8_picked_heads_greedy_", "0", Tested, "tpu-v6e"),
    ("all8_picked_heads_greedy_", "17", NoAddress, "tpu-v6e"),
    ("all8_picked_heads_greedy_", "18", NoAddress, "tpu-v6e"),
    // The three steps with prompts for at most 32 requests, whose attention kernel stores the rows
    // too. Their texts were read by two readers, each without the other's rows;
    // they are the same but for the number of rows. **No word here makes the address of a
    // write.** The kernel's calls alone write the pool, by the page lists, the lengths and the
    // first rows, which have no word that no fact bounds. The kernel tests none of these, and its
    // bounds checks are off, so the facts alone keep a write in the pool: every entry of every
    // list, to its end, is the number of a page, and a length fits its list, which keeps the entry
    // inside it. The place in the page is a remainder, and what is written there at most the rest
    // of the page. Behind a length no entry is written through, and requests without rows are never
    // visited.
    //
    // The host's token: the range is asked before the word is a row of the embedding.
    ("merged_300c02c6c43f", "0", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "0", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "0", Tested, "tpu-v6e"),
    // The picks that the step before left, on the chips 0 to 7: the same way through the same test,
    // and on the chips 1 to 7 a 0 is taken for what comes of it.
    ("merged_300c02c6c43f", "1", Tested, "tpu-v6e"),
    ("merged_300c02c6c43f", "2", Tested, "tpu-v6e"),
    ("merged_300c02c6c43f", "3", Tested, "tpu-v6e"),
    ("merged_300c02c6c43f", "4", Tested, "tpu-v6e"),
    ("merged_300c02c6c43f", "5", Tested, "tpu-v6e"),
    ("merged_300c02c6c43f", "6", Tested, "tpu-v6e"),
    ("merged_300c02c6c43f", "7", Tested, "tpu-v6e"),
    ("merged_300c02c6c43f", "8", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "1", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "2", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "3", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "4", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "5", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "6", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "7", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "8", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "1", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "2", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "3", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "4", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "5", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "6", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "7", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "8", Tested, "tpu-v6e"),
    // The positions: the word goes into the read of the angles as it is. The gather keeps it
    // inside, since it moves a start outside its array to the nearest one inside. The test comes
    // behind, and gives zeros for the row.
    ("merged_300c02c6c43f", "19", Tested, "tpu-v6e"),
    ("merged_2d96f82e695c", "19", Tested, "tpu-v6e"),
    ("merged_7cd40f84319c", "19", Tested, "tpu-v6e"),
    // The slots: the text does not use them.
    ("merged_300c02c6c43f", "68", NoAddress, "tpu-v6e"),
    ("merged_2d96f82e695c", "68", NoAddress, "tpu-v6e"),
    ("merged_7cd40f84319c", "68", NoAddress, "tpu-v6e"),
    // Gemma 3's eight merged programs of the text for v6e: every argument of
    // whole numbers followed in each of the eight texts to each operation that uses it. First the
    // steps of 32 and 64 rows, the one that samples before the greedy one, then those of 128 to
    // 1,024 rows, whose four texts differ in the number of rows alone. The host's token: taken or
    // not by a table that is only compared; a number out of the range of a token becomes 0, and
    // each chip gives zeros for a row that is not in its part of the table.
    ("merged_6284ff0f6649", "0", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "0", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "0", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "0", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "0", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "0", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "0", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "0", Tested, "tpu-gemma3"),
    // The picks that the step before left, on the chips 0 to 7: chip 0's alone count, and they go
    // through both tests of the host's token. The two steps of 32 rows also hand on the picks of
    // the requests that they have no row for.
    ("merged_6284ff0f6649", "1", Tested, "tpu-gemma3"),
    ("merged_6284ff0f6649", "2", Tested, "tpu-gemma3"),
    ("merged_6284ff0f6649", "3", Tested, "tpu-gemma3"),
    ("merged_6284ff0f6649", "4", Tested, "tpu-gemma3"),
    ("merged_6284ff0f6649", "5", Tested, "tpu-gemma3"),
    ("merged_6284ff0f6649", "6", Tested, "tpu-gemma3"),
    ("merged_6284ff0f6649", "7", Tested, "tpu-gemma3"),
    ("merged_6284ff0f6649", "8", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "1", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "2", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "3", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "4", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "5", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "6", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "7", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "8", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "1", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "2", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "3", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "4", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "5", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "6", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "7", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "8", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "1", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "2", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "3", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "4", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "5", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "6", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "7", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "8", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "1", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "2", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "3", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "4", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "5", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "6", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "7", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "8", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "1", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "2", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "3", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "4", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "5", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "6", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "7", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "8", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "1", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "2", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "3", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "4", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "5", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "6", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "7", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "8", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "1", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "2", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "3", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "4", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "5", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "6", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "7", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "8", Tested, "tpu-gemma3"),
    // The positions: every layer asks the range and gives zeros for a number out of it. The two
    // steps that sample also calculate with them.
    ("merged_6284ff0f6649", "67", Tested, "tpu-gemma3"),
    ("merged_117d57d028f9", "67", Tested, "tpu-gemma3"),
    ("merged_357b15020a32", "67", Tested, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "67", Tested, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "67", Tested, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "67", Tested, "tpu-gemma3"),
    ("merged_584908133cd9", "67", Tested, "tpu-gemma3"),
    ("merged_05492f11f314", "67", Tested, "tpu-gemma3"),
    // Where a row's keys and values go, in the pages of the window and in those of the whole text.
    // The steps of 32 and 64 rows: a scatter by the larger of the place and -1, and where that is
    // -1 by -1 less the row's own number, so that no two rows name one place.
    ("merged_6284ff0f6649", "84", OutBelowZero, "tpu-gemma3"),
    ("merged_6284ff0f6649", "656", OutBelowZero, "tpu-gemma3"),
    ("merged_117d57d028f9", "84", OutBelowZero, "tpu-gemma3"),
    ("merged_117d57d028f9", "656", OutBelowZero, "tpu-gemma3"),
    ("merged_357b15020a32", "84", OutBelowZero, "tpu-gemma3"),
    ("merged_357b15020a32", "656", OutBelowZero, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "84", OutBelowZero, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "656", OutBelowZero, "tpu-gemma3"),
    // The same tables in the steps of 128 to 1,024 rows: NO OPERATION USES THEM. There the call of
    // the attention stores the rows too, by the tables of pages, whose words have facts.
    ("merged_2bb2d45c0000", "84", NoAddress, "tpu-gemma3"),
    ("merged_2bb2d45c0000", "656", NoAddress, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "84", NoAddress, "tpu-gemma3"),
    ("merged_3151fe2a1ee5", "656", NoAddress, "tpu-gemma3"),
    ("merged_584908133cd9", "84", NoAddress, "tpu-gemma3"),
    ("merged_584908133cd9", "656", NoAddress, "tpu-gemma3"),
    ("merged_05492f11f314", "84", NoAddress, "tpu-gemma3"),
    ("merged_05492f11f314", "656", NoAddress, "tpu-gemma3"),
    // The settings: the sampler calculates with them, and no operation of a greedy text uses them.
    // The steps of 128 rows and more do not take them.
    ("merged_6284ff0f6649", "6996", NoAddress, "tpu-gemma3"),
    ("merged_117d57d028f9", "6996", NoAddress, "tpu-gemma3"),
    ("merged_357b15020a32", "6996", NoAddress, "tpu-gemma3"),
    ("merged_66dfd0d2690c", "6996", NoAddress, "tpu-gemma3"),
    // DeepSeek-V2-Lite's 14 steps for v6e, every argument of whole numbers followed in each text to
    // each operation that uses it: the four that sample, for 32 to 256 rows, the four greedy ones
    // of these sizes, and the six with longer prompts, for 512 to 2,048 rows. All have one way from
    // these words to what they read and write. The host's token: taken or not by a table that is
    // only compared; a number out of the range of a token becomes 0 before the embedding is read.
    ("merged_c0c6dda46c78", "0", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "0", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "0", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "0", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "0", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "0", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "0", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "0", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "0", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "0", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "0", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "0", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "0", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "0", Tested, "tpu-deepseek2"),
    // The picks that the step before left, on the chips 0 to 7: the same way through the same test.
    // On the chips 1 to 7 a 0 is then taken for what comes of them.
    ("merged_c0c6dda46c78", "1", Tested, "tpu-deepseek2"),
    ("merged_c0c6dda46c78", "2", Tested, "tpu-deepseek2"),
    ("merged_c0c6dda46c78", "3", Tested, "tpu-deepseek2"),
    ("merged_c0c6dda46c78", "4", Tested, "tpu-deepseek2"),
    ("merged_c0c6dda46c78", "5", Tested, "tpu-deepseek2"),
    ("merged_c0c6dda46c78", "6", Tested, "tpu-deepseek2"),
    ("merged_c0c6dda46c78", "7", Tested, "tpu-deepseek2"),
    ("merged_c0c6dda46c78", "8", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "1", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "2", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "3", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "4", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "5", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "6", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "7", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "8", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "1", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "2", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "3", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "4", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "5", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "6", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "7", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "8", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "1", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "2", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "3", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "4", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "5", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "6", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "7", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "8", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "1", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "2", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "3", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "4", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "5", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "6", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "7", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "8", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "1", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "2", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "3", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "4", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "5", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "6", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "7", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "8", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "1", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "2", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "3", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "4", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "5", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "6", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "7", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "8", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "1", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "2", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "3", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "4", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "5", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "6", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "7", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "8", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "1", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "2", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "3", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "4", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "5", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "6", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "7", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "8", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "1", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "2", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "3", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "4", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "5", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "6", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "7", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "8", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "1", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "2", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "3", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "4", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "5", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "6", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "7", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "8", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "1", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "2", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "3", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "4", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "5", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "6", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "7", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "8", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "1", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "2", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "3", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "4", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "5", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "6", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "7", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "8", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "1", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "2", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "3", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "4", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "5", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "6", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "7", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "8", Tested, "tpu-deepseek2"),
    // The positions: the gather of the angles takes a start outside of its table to the nearest one
    // inside, and the row gets zeros if its position is not one of the table's 131,072. A step that
    // samples also makes its random numbers of them, which are no address.
    ("merged_c0c6dda46c78", "12", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "12", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "12", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "12", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "12", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "12", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "12", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "12", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "12", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "12", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "12", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "12", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "12", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "12", Tested, "tpu-deepseek2"),
    // Where a row's latent and key go in the dealt pool, in each of the 27 layers. Each chip takes
    // the first place of its own part away and asks whether what is left is one of its 655,360
    // places. If not, it is -1. By half of the place, two rows to an entry, the entry is read,
    // where the gather stays inside, and written back; a row with -1 gets a number of its own below
    // 0 there, which the scatter leaves out.
    ("merged_c0c6dda46c78", "26", Tested, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "26", Tested, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "26", Tested, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "26", Tested, "tpu-deepseek2"),
    ("merged_8622ac30652c", "26", Tested, "tpu-deepseek2"),
    ("merged_16047e348b58", "26", Tested, "tpu-deepseek2"),
    ("merged_e90202573a1b", "26", Tested, "tpu-deepseek2"),
    ("merged_b38b61751d85", "26", Tested, "tpu-deepseek2"),
    ("merged_1e793259809e", "26", Tested, "tpu-deepseek2"),
    ("merged_91bff91e1e13", "26", Tested, "tpu-deepseek2"),
    ("merged_b18d102061e6", "26", Tested, "tpu-deepseek2"),
    ("merged_d7681accce86", "26", Tested, "tpu-deepseek2"),
    ("merged_529dceb2fb04", "26", Tested, "tpu-deepseek2"),
    ("merged_6c3f48f7ac95", "26", Tested, "tpu-deepseek2"),
    // The settings: the sampler calculates with them, and no operation of a greedy text uses them.
    // The steps with longer prompts do not take them.
    ("merged_c0c6dda46c78", "1912", NoAddress, "tpu-deepseek2"),
    ("merged_e4b13f576ec5", "1912", NoAddress, "tpu-deepseek2"),
    ("merged_ca0ffa84c85e", "1912", NoAddress, "tpu-deepseek2"),
    ("merged_f388b2be6f33", "1912", NoAddress, "tpu-deepseek2"),
    ("merged_8622ac30652c", "1912", NoAddress, "tpu-deepseek2"),
    ("merged_16047e348b58", "1912", NoAddress, "tpu-deepseek2"),
    ("merged_e90202573a1b", "1912", NoAddress, "tpu-deepseek2"),
    ("merged_b38b61751d85", "1912", NoAddress, "tpu-deepseek2"),
    // The heads over picked rows, 12 texts, for 256 and for 32 picks out of 512 to 2,048 rows: the
    // gather of the rows stays inside. The sampling ones calculate with the settings and the
    // positions; the greedy ones use neither.
    ("dealt8_picked_heads_once_", "0", Tested, "tpu-deepseek2"),
    (
        "dealt8_picked_heads_once_",
        "17",
        NoAddress,
        "tpu-deepseek2",
    ),
    (
        "dealt8_picked_heads_once_",
        "18",
        NoAddress,
        "tpu-deepseek2",
    ),
    ("dealt8_picked_heads_greedy_", "0", Tested, "tpu-deepseek2"),
    (
        "dealt8_picked_heads_greedy_",
        "17",
        NoAddress,
        "tpu-deepseek2",
    ),
    (
        "dealt8_picked_heads_greedy_",
        "18",
        NoAddress,
        "tpu-deepseek2",
    ),
    // Gemma 3 27B with pictures, 19 texts of v6e, read whole: each operation that
    // takes a place, and what its place hangs on. Each look-up by a word of these tables gives
    // zeros where the word is out of the range of the table it reads, by a test of that very word.
    // The tokens of the steps without a picture, all layers one program.
    ("merged_cc68d6540746", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_f824e29087d3", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_d90fcf3b3965", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_217ea57daca5", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_81b015429833", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_a8417a8bf72b", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_e21de4df4e5a", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_5a2a1cfa7d53", "0", Tested, "tpu-gemma3-pictures"),
    // The tokens of a step with a picture, its first program: looked up as a word, and less the
    // vocabulary's length as one of the picture's 256 rows. Each road has its own test.
    ("merged_effa30fbfb63", "0", Tested, "tpu-gemma3-pictures"),
    ("merged_f3922acf16ae", "0", Tested, "tpu-gemma3-pictures"),
    // The positions: every layer asks the range. The two steps of 32 and 64 rows that sample also
    // calculate with them.
    ("merged_cc68d6540746", "57", Tested, "tpu-gemma3-pictures"),
    ("merged_f824e29087d3", "57", Tested, "tpu-gemma3-pictures"),
    ("merged_d90fcf3b3965", "57", Tested, "tpu-gemma3-pictures"),
    ("merged_217ea57daca5", "57", Tested, "tpu-gemma3-pictures"),
    ("merged_81b015429833", "57", Tested, "tpu-gemma3-pictures"),
    ("merged_a8417a8bf72b", "57", Tested, "tpu-gemma3-pictures"),
    ("merged_e21de4df4e5a", "57", Tested, "tpu-gemma3-pictures"),
    ("merged_5a2a1cfa7d53", "57", Tested, "tpu-gemma3-pictures"),
    // The same in a step with a picture, a program a layer: the first layer's, and those of the
    // layers behind it.
    ("merged_effa30fbfb63", "73", Tested, "tpu-gemma3-pictures"),
    ("merged_f3922acf16ae", "73", Tested, "tpu-gemma3-pictures"),
    ("merged_026a85346100", "140", Tested, "tpu-gemma3-pictures"),
    ("merged_3ddf81c677c5", "140", Tested, "tpu-gemma3-pictures"),
    ("merged_7beedbf71299", "140", Tested, "tpu-gemma3-pictures"),
    ("merged_84a763c669c5", "140", Tested, "tpu-gemma3-pictures"),
    ("merged_ace0a70b6258", "140", Tested, "tpu-gemma3-pictures"),
    ("merged_c6720e0c3e05", "140", Tested, "tpu-gemma3-pictures"),
    // Where a row's keys and values go, in the window's pages (74) and in those of the whole text
    // (646): a scatter by the larger of the place and -1, and where that is -1 by -1 less the row's
    // own number, so that no two rows name one place. The whole text's pages are stored so in every
    // step, since no kernel that stores is made for a pool of 6,144.
    (
        "merged_cc68d6540746",
        "74",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_f824e29087d3",
        "74",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_d90fcf3b3965",
        "74",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_217ea57daca5",
        "74",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_cc68d6540746",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_f824e29087d3",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_d90fcf3b3965",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_217ea57daca5",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_81b015429833",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_a8417a8bf72b",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_e21de4df4e5a",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_5a2a1cfa7d53",
        "646",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    // The same scatter in a step with a picture.
    (
        "merged_effa30fbfb63",
        "98",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_f3922acf16ae",
        "98",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_026a85346100",
        "165",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_3ddf81c677c5",
        "165",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_7beedbf71299",
        "165",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_84a763c669c5",
        "165",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_ace0a70b6258",
        "165",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_c6720e0c3e05",
        "165",
        OutBelowZero,
        "tpu-gemma3-pictures",
    ),
    // The window's table in the steps of 128 to 1,024 rows: NO OPERATION USES IT. There the call of
    // the attention stores the rows too, by the tables of pages, whose words have facts.
    (
        "merged_81b015429833",
        "74",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_a8417a8bf72b",
        "74",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_e21de4df4e5a",
        "74",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_5a2a1cfa7d53",
        "74",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    // How far a row sees, in a step with a picture: handed to the attention's kernel alone. Its
    // four texts compare a row's word with the next one's, and the answer counts only where the
    // next row is live and of the same request.
    (
        "merged_026a85346100",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_0f594de6e2d2",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_3ddf81c677c5",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_7beedbf71299",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_84a763c669c5",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_ace0a70b6258",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_c00336b1da9a",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_c6720e0c3e05",
        "19",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    // The settings: the sampler calculates with them, and no operation of a greedy text uses them.
    (
        "merged_cc68d6540746",
        "6994",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_f824e29087d3",
        "6994",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_d90fcf3b3965",
        "6994",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    (
        "merged_217ea57daca5",
        "6994",
        NoAddress,
        "tpu-gemma3-pictures",
    ),
    // The encoder: the picture's bytes, which are made numbers and nothing else.
    ("merged_920da5384a23", "0", NoAddress, "tpu-gemma3-pictures"),
    // DeepSeek-V4-Flash's two steps for v6e, of 32 and of 1,024 rows, all 43 layers (the head of
    // the longer one is among `all8_picked_heads_once_`, above): each of these arguments was
    // followed through the whole text to every operation that its numbers come to. None of them but
    // the bytes reaches the experts' kernel.
    //
    // The bytes, all 277 arrays of a chip in each step: the codes and scales of kept rows and of
    // entries, and the codes and scales of weights. In the texts they are compared, made floats,
    // stored and given back, and no whole number made of one is an index. The scores calculated
    // from them rank the experts, and an expert's number there is a place of the sort
    // (`emit/experts/choice.rs`, `largest`), never a number made of a byte. Besides that the codes
    // of the experts' weights and their scales go into the experts' kernel
    // (`tools/tpubuild/kernels/fp4/chosen.py`, `unpack`): each half of a code, `& 0x0F`, is the row
    // of two tables of sixteen numbers in registers, a scale is added to the one's number, and the
    // other's is a mask laid over it. Which of the weights it fetches goes by the list of experts
    // and by no byte.
    ("merged_9b2cc48dec61", "bytes", FourBits, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "bytes", FourBits, "tpu-deepseek4"),
    //
    // The host's token, and the picks that the step before left on the chips 0 to 7: one of the two
    // is taken by a table that is only compared, and what is no token of the vocabulary is 0 before
    // the embedding, the choice of the named experts and all else read by it
    // (`emit/dense/moves.rs`, `feed_word`).
    ("merged_9b2cc48dec61", "0", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "1", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "2", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "3", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "4", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "5", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "6", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "7", Tested, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "8", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "0", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "1", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "2", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "3", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "4", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "5", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "6", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "7", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "8", Tested, "tpu-deepseek4"),
    // The rows' positions, by which the tables of angles and of a block's places are read. The
    // number is compared with the table's length before it is cut to 32 bits, and any other gives
    // zeros (`lookup`); or it is the position's remainder in a block (`lookup_in_block`); or the
    // position some places back, held inside the table (`lookup_back`). The pages of a row are
    // found by other tables. The step of 32 rows, whose head is in it, calculates with the
    // positions for the draw.
    ("merged_9b2cc48dec61", "115", Tested, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "115", Tested, "tpu-deepseek4"),
    // Where a row is stored: in the window's store, among the raw rows, and in the stores of the
    // closed blocks' entries. A number below 0 is -1 before it is cut to 32 bits, each such row
    // then has a negative number of its own, and a store to one is left out (`emit/rows.rs`,
    // `emit/row_lines.rs`, `emit/lying_rows.rs`). What an old line or page is read by is taken to
    // the nearest one inside. A number above the store is ruled out by the contract.
    ("merged_9b2cc48dec61", "140", OutBelowZero, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "776", OutBelowZero, "tpu-deepseek4"),
    ("merged_9b2cc48dec61", "804", OutBelowZero, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "140", OutBelowZero, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "779", OutBelowZero, "tpu-deepseek4"),
    ("merged_3ef4c005ecbd", "807", OutBelowZero, "tpu-deepseek4"),
    // The settings of the draw: compared, and calculated with. The longer step does not take them.
    ("merged_9b2cc48dec61", "16425", NoAddress, "tpu-deepseek4"),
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
    let written = c.events.iter().flat_map(|e| &e.writes);
    let mut written = written.filter_map(|v| format_of(policy, v.codec));
    assert!(
        written.all(|id| !WITHIN.contains(&id)),
        "a launch writes in a format that only the reader of a file checks"
    );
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
            .flat_map(|v| {
                let bytes = format_of(policy, v.codec) == Some(PLAIN_BYTES);
                words(&args, v)
                    .into_iter()
                    .map(move |(b, at)| (b, at, bytes))
            })
            .filter(|(b, ..)| given.contains_key(b))
            .collect();
        // By buffer, argument and state the words, so that a name is made once.
        let mut all: BTreeMap<(u64, &str, How), (usize, i64)> = BTreeMap::new();
        for (b, at, bytes) in read {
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
            let of = by_kind(of, bytes);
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
    let known = |of: &str, made: bool, table: &Table| {
        if made {
            return named;
        }
        let out =
            |i: usize| READ[i].2 != OutBelowZero || table.keys().all(|h| *h == How::BelowZero);
        reason(of).is_some_and(out)
    };
    open.iter()
        .filter(|((of, made), table)| !known(of, *made, table))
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
    /// How many tables of whole numbers they are said to read.
    tables: usize,
}

/// What a contract is of, but for its buffers: the declared kernel with its sizes, and of a merged
/// unit those of its parts in their order.
type Kernels = Vec<(String, u64, Vec<i64>, Vec<u64>, bool)>;

fn kernels_of(o: &DeclarationOriginWire) -> Kernels {
    let one = |o: &DeclarationOriginWire| {
        let params = o.params.iter().map(|x| x.0).collect();
        (
            o.name.clone(),
            o.variant,
            o.sizes.clone(),
            params,
            o.states_values,
        )
    };
    o.join.as_ref().map_or_else(
        || vec![one(o)],
        |j| j.parts.iter().map(|p| one(&p.origin)).collect(),
    )
}

/// The name that a sentence says: the declared kernel's, or that of the first part of a merged
/// unit.
fn named(o: &DeclarationOriginWire) -> String {
    let first = |j: &JoinOriginWire| {
        let first = j.parts.first().map_or("", |p| p.origin.name.as_str());
        format!("a unit of {} kernels from {first} on", j.parts.len())
    };
    o.join.as_ref().map_or_else(|| o.name.clone(), first)
}

/// How many threads share the contracts of a plan.
const THREADS: usize = 4;

/// The target that is asked with all layers of its model: DeepSeek-V4's programs on the mesh are of
/// whole steps, and there are none for fewer layers, so no reason of [`READ`] speaks of those.
const WITH_ALL_LAYERS: &str = "tpu-deepseek4";

/// **Each contract of `target`, asked once**: the layers of a model have the same one over other
/// buffers. At the two ends of each frame under which a plan runs it.
fn ask(target: &str) -> Result<Asked, String> {
    let (builds, limit) = (builds_of(target), limit_8()?);
    let mut out = Asked::default();
    let plans = match target {
        WITH_ALL_LAYERS => whole(target)?,
        _ => served(|t| t.name == target)?,
    };
    for p in &plans {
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
            if !seen.insert((kernels_of(o), ends.clone())) {
                continue;
            }
            let read = c.events.iter().flat_map(|e| &e.reads);
            out.tables += read
                .filter(|v| is_integer_codec(&d.policy, v.codec))
                .count();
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
                    out.wrong.extend(unread(&named(o), card, &open, &limit));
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
            "{}: {} contracts, {} that differ in more than their buffers, {} tables of whole numbers so far",
            p.name(),
            d.contracts.len(),
            asked.len(),
            out.tables
        );
        out.contracts += asked.len();
    }
    Ok(out)
}

/// The listed targets, those that were taken off the list for a while ([`coral_cli::WITHDRAWN`])
/// and those that are being built ([`coral_cli::UNFINISHED`]), which have a test each below.
const ALONE: [&str; 17] = [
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
    "tpu",
    "tpu-v6e",
    "tpu-gemma3",
    "tpu-deepseek2",
    "tpu-deepseek4",
    "tpu-gemma3-pictures",
];

/// Asked of one target: no open word without a reason, and no row of [`READ`] left over that it is
/// to need: a build that is launched no more takes its reason with it.
fn all_read(target: &str) -> Result<(), String> {
    let of = ask(target)?;
    assert!(
        of.contracts > 0 && of.tables > 0,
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
    let listed = listed.chain(coral_cli::UNFINISHED);
    let listed: BTreeSet<&str> = listed.map(|t| t.name()).collect();
    assert_eq!(listed, ALONE.into(), "give each listed target a test below");
    let nobodys = READ.iter().filter(|row| !ALONE.contains(&row.3));
    assert_eq!(nobodys.count(), 0, "rows that name no target");
}

/// **Only what a launch reads as plain bytes goes by the kind, and only of the programs that were
/// followed so**: a table of whole numbers of theirs, and the bytes of another build, go by their
/// argument, so each needs a row of its own.
#[test]
fn bytes_alone_go_by_their_kind() {
    for (build, name) in BYTES_OF {
        let table = format!("{build}115");
        assert_eq!(by_kind(&table, true), name);
        assert_eq!(by_kind(&table, false), table);
        assert!(reason(name).is_some_and(|i| READ[i].2 == FourBits));
        let other = format!("{build}10004");
        assert_eq!(reason(by_kind(&other, false)), None);
    }
    for other in [
        "v4_fp4_up_ix.B",
        "merged_c0c6dda46c78.10004",
        "launch of no build, argument 3",
    ] {
        assert_eq!(by_kind(other, true), other);
    }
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

/// **A weight's numbers are bounded by its format, and by nothing else here**: DeepSeek-V4's table
/// of named experts, which the card reads, and the scales of its experts' codes, which the host
/// reads as it makes the card's. Where one of the two formats says no bounds, its reader is found.
#[test]
fn a_weight_of_a_format_without_bounds_is_found() -> Result<(), String> {
    const TARGET: &str = "h100-deepseek4-drafts";
    let (builds, limit) = (builds_of(TARGET), limit_8()?);
    let all = served(|t| t.name == TARGET)?;
    let d = &all.first().ok_or("no plans")?.deployment;
    let without = |id: &str| {
        let mut policy = d.policy.clone();
        let of = policy.codecs.iter_mut().filter(|codec| codec.id == id);
        of.for_each(|codec| codec.id = format!("{id}-not"));
        policy
    };
    let of = |policy: &PolicyData| -> BTreeSet<String> {
        let plans = d.plans.iter().flat_map(|q| {
            let ints: Vec<i64> = q.frame.params.iter().map(|x| x.0).collect();
            q.units
                .iter()
                .map(move |u| (u.contract.0 as usize, ints.clone()))
        });
        let mut seen = BTreeSet::new();
        plans
            .filter(|(at, _)| seen.insert(*at))
            .filter(|(at, _)| {
                let read = d.contracts[*at].events.iter().flat_map(|e| &e.reads);
                let mut ids = read.filter_map(|v| format_of(&d.policy, v.codec));
                ids.any(|id| WITHIN.contains(&id))
            })
            .flat_map(|(at, ints)| {
                let open = open_words(policy, &d.contracts[at], ints, &builds);
                unread("a weight's reader", "H100", &open, &limit)
            })
            .collect()
    };
    assert_eq!(of(&d.policy), BTreeSet::new());
    // The host's work is no build of a card, so its argument goes by its place.
    let readers = ["v4_table_rows_i32.table", "launch of no build, argument 0"];
    for (id, reader) in WITHIN.into_iter().zip(readers) {
        let found = of(&without(id));
        assert!(
            found.iter().any(|s| s.contains(reader)),
            "{id}, {reader}: {found:?}"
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
fn tpu_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("tpu")
}

#[test]
fn tpu_gemma3_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("tpu-gemma3")
}

#[test]
fn tpu_deepseek2_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("tpu-deepseek2")
}

#[test]
fn tpu_gemma3_pictures_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("tpu-gemma3-pictures")
}

#[test]
fn tpu_v6e_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("tpu-v6e")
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

#[test]
fn tpu_deepseek4_reads_no_open_word_without_a_reason() -> Result<(), String> {
    all_read("tpu-deepseek4")
}

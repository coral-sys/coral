//! Helpers the tests share: the pins of the catalog's entries and what holds them ([`pins`],
//! [`pinned`]), launches that were recorded and how one is compared with a contract's
//! ([`recorded`]), a launch against its manifest and its event ([`slots`]), whether a fact holds of
//! a step ([`step`]), and the rows of the paged contracts ([`paged`]).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#![allow(dead_code, reason = "each test uses some of it")]
pub mod paged;
pub mod pinned;
pub mod pins;
pub mod recorded;
pub mod slots;
pub mod step;

/// The lists at width 4,096 with step sizes and a choice of these tests' own: a model's stand in
/// its engine, and one that moves there moves nothing here.
pub fn catalog() -> KernelCatalogWire {
    const ANY: BatchBucketRange = BatchBucketRange::ANY;
    const LARGE: BatchBucketRange = ANY.with_tokens(1_024, u64::MAX);
    const fn of(requests: u64, rows: u64) -> BatchBucketWire {
        BatchBucketWire {
            requests,
            tokens: rows,
        }
    }
    const ON_ONE: Chosen = H4096_ONE_GPU.chosen(KernelChoice {
        classes: &[
            of(1, 1),
            of(1, 2),
            of(2, 2),
            of(3, 4),
            of(4, 4),
            of(7, 8),
            of(8, 8),
            of(12, 12),
            of(15, 16),
            of(16, 16),
            of(24, 24),
            of(31, 32),
            of(32, 32),
            of(32, 48),
            of(32, 64),
            of(32, 96),
            of(32, 128),
            of(32, 192),
            of(32, 256),
            of(32, 384),
            of(32, 512),
            of(32, 768),
            of(32, 1_024),
            of(32, 1_536),
            of(32, 2_048),
            of(1, 384),
            of(1, 512),
            of(1, 768),
            of(1, 1_024),
            of(1, 1_536),
            of(1, 2_048),
        ],
        preferences: &[
            ("pair of 32", ANY.with_tokens(1, 1)),
            ("pair of 16", ANY.with_tokens(1, 12)),
            ("unified", BatchBucketRange::A_TOKEN_A_REQUEST),
            ("prefix", ANY.with_requests(1, 1).with_tokens(384, u64::MAX)),
            ("pair of several rows", ANY.with_tokens(1, 64)),
            ("unified, wide blocks", ANY.with_tokens(384, u64::MAX)),
            ("unified", ANY),
        ],
    });
    const ON_TWO: Chosen = H4096_TWO_GPUS.chosen(KernelChoice {
        classes: &[
            of(1, 1),
            of(1, 2),
            of(2, 2),
            of(3, 4),
            of(4, 4),
            of(7, 8),
            of(8, 8),
            of(12, 12),
            of(15, 16),
            of(16, 16),
            of(24, 24),
            of(31, 32),
            of(32, 32),
            of(32, 48),
            of(32, 64),
            of(32, 96),
            of(32, 128),
            of(32, 192),
            of(1, 256),
            of(32, 256),
            of(1, 384),
            of(32, 384),
            of(1, 512),
            of(32, 512),
            of(1, 768),
            of(32, 768),
            of(1, 1_024),
            of(32, 1_024),
            of(1, 1_536),
            of(32, 1_536),
            of(1, 2_048),
            of(32, 2_048),
            of(32, 2_432),
        ],
        preferences: &[
            ("prefix", ANY.with_requests(1, 1).with_tokens(256, 768)),
            ("pair of 64", ANY.with_tokens(1, 2)),
            ("pair of 32", ANY.with_tokens(1, 4)),
            ("pair of 16", ANY.with_tokens(1, 32)),
            ("pair of several rows, 64 segments", ANY.with_tokens(1, 8)),
            ("pair of several rows, 32 segments", ANY.with_tokens(1, 16)),
            ("pair of several rows", ANY.with_tokens(1, 96)),
            ("prompts by AMD's kernel", LARGE),
            (
                "decode_prefill_split",
                ANY.with_requests(2, u64::MAX).with_tokens(768, u64::MAX),
            ),
            ("unified, wide blocks", ANY.with_tokens(384, 512)),
            ("unified", ANY),
        ],
    });
    coral_kernel_mi210::catalog::catalog(&ON_ONE, &ON_TWO)
}

use coral_kernel_mi210::binaries::code::{PROMPTS_PARTED, STARTS_PARTED};
use coral_kernel_mi210::binaries::{code, coll, matmul};
use coral_kernel_mi210::declared::table_digest_of;
use coral_kernel_mi210::contracts::paged::attention::{mixed_ck, mixed_kv, split_kv};
use coral_kernel_mi210::catalog::{Chosen, H4096_ONE_GPU, H4096_TWO_GPUS};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::data::LaunchWire;
use coral_plan_schema::kernel::{BuiltWire, KernelCatalogWire, BatchBucketWire};
use pinned::Answer;

/// The build called `entry`: a code object, a call of the communication library or one of the
/// library's matmuls.
pub fn build(entry: &str) -> &'static Binary {
    let all = [code::ALL, coll::ALL, matmul::ALL]
        .into_iter()
        .flatten()
        .copied();
    all.into_iter()
        .find(|b| b.entry == entry)
        .unwrap_or_else(|| panic!("no build {entry}"))
}

/// **The manifest entry of each launch an entry's contract makes, in contract order**, from the
/// entry's id (`coral.mi210/<name>`): the name itself for a single launch (a 2-GPU copy's `.copy`
/// and a row form's `.rows` named as their kernel), the split-KV decode's reduce after it, and a
/// joint chain's `<first>+<second>` as its two entries.
#[must_use]
pub fn launch_names(entry_id: &str) -> Vec<&str> {
    let name = entry_id.strip_prefix("coral.mi210/").unwrap_or(entry_id);
    let name = name
        .strip_suffix(".copy")
        .or_else(|| name.strip_suffix(".rows"))
        .unwrap_or(name);
    // The contract's list has a row's decode and then its reduce, each a list of the one build that
    // the row takes.
    if let Some(pair) = split_kv::LAUNCHES
        .chunks(2)
        .find(|pair| pair[0][0].entry == name)
    {
        return pair.iter().map(|builds| builds[0].entry).collect();
    }
    // A step whose answers go apart: the kernel that parts the rows, the split pair, the unified
    // kernel. The contract has Llama's row alone.
    if name == STARTS_PARTED.entry {
        return mixed_kv::LAUNCHES
            .iter()
            .map(|builds| builds[0].entry)
            .collect();
    }
    // Of this contract's two rows Llama's is the first, six launches.
    if name == PROMPTS_PARTED.entry {
        return mixed_ck::LAUNCHES[..6]
            .iter()
            .map(|builds| builds[0].entry)
            .collect();
    }
    name.split('+').collect()
}

/// The launches of an answer of entry `id`, each with the name of its build. An event launches one
/// kernel, on one rank or on both.
pub fn launches<'a>(id: &'a str, built: &'a BuiltWire) -> Vec<(&'a str, &'a LaunchWire)> {
    let (names, events) = (launch_names(id), &built.contract.events);
    assert!(
        names.len() <= events.len(),
        "{id}: more kernels than events"
    );
    // What follows a joint call is an event for each rank, of one kernel.
    let named = events
        .iter()
        .enumerate()
        .map(|(n, e)| (names[n.min(names.len() - 1)], e));
    named
        .flat_map(|(name, e)| e.launches.iter().map(move |l| (name, l)))
        .collect()
}

/// The launches of build `name` that the answers `all` make at a class on a rank, each with its
/// answer.
pub fn launches_at<'a>(
    all: &'a [(&'static str, Answer)],
    class: BatchBucketWire,
    rank: u64,
    name: &str,
) -> Vec<(&'a LaunchWire, &'a BuiltWire)> {
    let there = all.iter().filter(|(_, a)| a.class == class);
    let made = there.flat_map(|(id, a)| {
        launches(id, &a.built)
            .into_iter()
            .map(move |(n, l)| (n, l, &a.built))
    });
    made.filter(|(n, l, _)| *n == name && l.rank == rank)
        .map(|(_, l, built)| (l, built))
        .collect()
}

/// **Every launch the entry `id` built carries the launch digest table's row of its own manifest
/// entry** (`launch_names`: one name a launch, in contract order). A builder that reads another
/// entry's row, or a stale digest, fails here.
pub fn assert_launch_digests(id: &str, built: &BuiltWire) {
    let names = launch_names(id);
    let launches: Vec<_> = built
        .contract
        .events
        .iter()
        .flat_map(|e| e.launches.iter())
        .collect();
    assert_eq!(
        launches.len(),
        names.len(),
        "{id}: {} launches, {} names",
        launches.len(),
        names.len()
    );
    for (l, name) in launches.iter().zip(&names) {
        let Some(want) = table_digest_of(name) else {
            panic!("{id}: {name} has no row of the launch digest table")
        };
        assert_eq!(
            l.digest,
            want.to_vec(),
            "{id}: the launch of {name} carries another digest"
        );
    }
}

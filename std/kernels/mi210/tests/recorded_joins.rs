//! **The calls that join two GPUs against launches that were recorded**: every all-reduce and
//! all-gather in the frozen lowered program of Llama 3.1 8B on two GPUs, at each class and on each
//! rank (`data/collective_launch_words.tsv`). The catalog's contract at that class makes the same
//! call: its grid, its block and, slot by slot, a buffer of the same bytes or the same number of 8
//! bytes. A record cannot tell the two ranks' buffers apart, whose bytes are the same: that each
//! rank passes its own is asked of the contract.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::pinned::all_answers;
use common::pins::ROWS;
use common::recorded::{bytes_of, names, recorded, unlike, Recorded, Said, Word};
use common::{build, launches_at};
use coral_plan_schema::binary::{BinaryCall, BinaryCollective};
use coral_plan_schema::data::{ArgWire, LaunchWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{BufferRoleWire, BuiltWire, BatchBucketWire};
use std::collections::BTreeMap;

const RECORDED: &str = include_str!("data/collective_launch_words.tsv");

/// The recorded program's classes, (requests, rows), by the number that a line has: the program was
/// cut for no draft tokens.
const CLASSES: [(u64, u64); 24] = [
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (12, 12),
    (16, 16),
    (24, 24),
    (32, 32),
    (32, 64),
    (32, 128),
    (1, 256),
    (32, 256),
    (1, 384),
    (32, 384),
    (1, 512),
    (32, 512),
    (1, 768),
    (32, 768),
    (1, 1024),
    (32, 1024),
    (1, 1536),
    (32, 1536),
    (1, 2048),
    (32, 2048),
];

/// Whether `entry` is a sum, by the table of the builds, which has it from the manifest. The other
/// calls here are gathers.
fn is_sum(entry: &str) -> bool {
    match build(entry).call {
        BinaryCall::Collective(BinaryCollective { code, .. }) if code < 2 => code == 0,
        other => panic!("{entry}: {other:?} is no sum and no gather"),
    }
}

/// What of a recorded launch the call `ours` of `built` does not give.
fn wrong(of: &Recorded, built: &BuiltWire, ours: &LaunchWire) -> Vec<String> {
    // The slot takes the rank's own buffer of this name.
    let own = |slot: &str, buffer: u64| {
        let name = match slot {
            "buffer" => "part",
            "send" => "shard",
            "recv" => "gathered",
            other => panic!("no slot {other}"),
        };
        let role = built.buffers.iter().find(|r| r.buffer.0 == buffer);
        role.is_some_and(|r| {
            r.role == format!("{name}_r{}", ours.rank) && r.rank == Some(ours.rank)
        })
    };
    let same = |slot: &str, said, word: &Word| {
        word.is(said)
            && match said {
                Said::Buffer { buffer, .. } => own(slot, buffer),
                Said::Number { width, .. } => width == 8,
                Said::Pool { .. } | Said::Null => false,
            }
    };
    unlike(
        build(of.field("entry")),
        ours,
        &bytes_of(&built.buffers),
        &of.given("args"),
        same,
    )
}

/// Runs `check` on each recorded line with the catalog's answer at its class and its call there.
fn each(mut check: impl FnMut(&Recorded, &BuiltWire, &LaunchWire)) {
    // The entries that make a call: the gather's are two, for the classes where every row emits and
    // for the others.
    let calls = ROWS.iter().filter(|e| e.id.starts_with("rccl_"));
    let all = all_answers(calls);
    let mut seen = BTreeMap::new();
    for of in recorded(RECORDED) {
        let (rank, class, name) = (of.number("rank"), of.number("class"), of.field("entry"));
        let (rows, steps) = CLASSES[class as usize];
        let ours = launches_at(
            &all,
            BatchBucketWire {
                requests: rows,
                tokens: steps,
            },
            rank,
            name,
        );
        let [(launch, built)] = ours[..] else {
            panic!("{}: {} calls of the catalog's", of.line, ours.len())
        };
        check(&of, built, launch);
        *seen.entry((rank, class, name)).or_insert(0) += 1;
    }
    // A layer has two sums and the head one gather, on each rank at each class.
    assert_eq!(seen.len(), 2 * 2 * CLASSES.len());
    assert!(
        seen.iter()
            .all(|((_, _, name), n)| *n == if is_sum(name) { 2 } else { 1 }),
        "{seen:?}"
    );
}

#[test]
fn every_recorded_call_is_the_catalogs() {
    each(|of, built, ours| {
        assert_eq!(wrong(of, built, ours), Vec::<String>::new(), "{}", of.line);
    });
}

/// A fault put into a call, and the slots that name it in a sum and in a gather.
type Fault = (
    fn(&BuiltWire, &mut LaunchWire),
    &'static [&'static str],
    &'static [&'static str],
);

/// Gives each pointer of `l` the other rank's buffer of the same name, which has as many bytes.
fn of_the_other_rank(built: &BuiltWire, l: &mut LaunchWire) {
    let other = |b: BufferIxWire| {
        let mine = built
            .buffers
            .iter()
            .find(|r| r.buffer == b)
            .expect("a buffer of the contract");
        let (name, _) = mine.role.rsplit_once("_r").expect("a buffer of one rank");
        let same = |r: &&BufferRoleWire| {
            r.rank != mine.rank && r.role.starts_with(name) && r.bytes == mine.bytes
        };
        built
            .buffers
            .iter()
            .find(same)
            .expect("the other rank's")
            .buffer
    };
    for a in &mut l.args {
        if let ArgWire::Ptr { buffer, .. } = a {
            *buffer = other(*buffer);
        }
    }
}

/// Planted: the first two slots exchanged, the other rank's buffers, a count one more, a count of 4
/// bytes, a wider grid. Each is named by its slot in every recorded call.
#[test]
fn a_changed_call_is_named_by_its_slot() {
    let changes: [Fault; 5] = [
        (
            |_, l| l.args.swap(0, 1),
            &["buffer", "count"],
            &["send", "recv"],
        ),
        (of_the_other_rank, &["buffer"], &["send", "recv"]),
        (
            |_, l| match l.args.last_mut() {
                Some(ArgWire::Scalar { value, .. }) => value.linear.constant += 1,
                other => panic!("the last slot is the count: {other:?}"),
            },
            &["count"],
            &["count"],
        ),
        (
            |_, l| match l.args.last_mut() {
                Some(ArgWire::Scalar { width, .. }) => *width = 4,
                other => panic!("the last slot is the count: {other:?}"),
            },
            &["count"],
            &["count"],
        ),
        (|_, l| l.grid[0].linear.constant += 1, &["grid"], &["grid"]),
    ];
    each(|of, built, ours| {
        for (change, sum, gather) in changes {
            let mut ours = ours.clone();
            change(built, &mut ours);
            let named = if is_sum(of.field("entry")) {
                sum
            } else {
                gather
            };
            assert_eq!(names(&wrong(of, built, &ours)), named, "{}", of.line);
        }
    });
}

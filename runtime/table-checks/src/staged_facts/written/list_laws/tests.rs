//! The facts that Qwen3.6's FP8 plan states of its convolution's list of blocks, with their own
//! numbers: each is one of the laws, and each change of one is not.
use super::{list_laws, ListLaws, StartsAt};
use crate::staged_facts::record_check::InboxPart;
use crate::staged_facts::record_uploads::BlockUpload;
use crate::staged_facts::record_write_runs::{ListWord, RunList, RunTable, RunsWritePlan};
use crate::staged_facts::written::guarded::is_guarded;
use crate::staged_facts::written::laws::is_fact;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData::I32;

/// Where the plan's tables lie, in words: the requests' starts, each block's run, each block's
/// number, and the begins.
const STARTS: i64 = 1408;
const RUN: i64 = 1472;
const BLOCK: i64 = 1792;
const BEGINS: i64 = 2112;
/// The requests and the places of its largest step.
const REQS: i64 = 32;
const PLACES: i64 = 288;

/// A sum: a constant, the weight of each coordinate, and each word with its weight, its place and
/// its coordinate.
type Said<'a> = (i64, &'a [(i64, u64)], &'a [(i64, i64, Option<u64>)]);

fn linear(c: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant: c,
        terms: dims.iter().map(|&(k, d)| (k, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

fn affine((c, dims, words): &Said<'_>) -> AffineData {
    let word = |at: i64, d: Option<u64>| WordData {
        buffer: BufferIx(1),
        index: linear(at, d.map(|d| (1, d)).as_slice()),
        kind: I32,
    };
    AffineData {
        linear: linear(*c, dims),
        words: words.iter().map(|&(k, at, d)| (k, word(at, d))).collect(),
    }
}

fn fact(bounds: &[i64], guards: &[Said<'_>], says: Said<'_>) -> AssertData {
    let bounds: Vec<_> = bounds.iter().map(|n| linear(*n, &[])).collect();
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: guards.iter().map(affine).collect(),
        conclusion: affine(&says),
    }
}

fn plan() -> RunsWritePlan {
    let table = |word, at: i64, n: i64, past| RunTable {
        list: 0,
        word,
        at: at as usize * 4,
        step: 4,
        kind: I32,
        n: n as u32,
        past,
        plus: None,
    };
    RunsWritePlan {
        lists: vec![RunList {
            runs: REQS as u32,
            block: 8,
            places: PLACES as u32,
        }],
        tables: vec![
            table(ListWord::Run, RUN, PLACES, -1),
            table(ListWord::Block, BLOCK, PLACES, -1),
            table(ListWord::Begins, BEGINS, REQS + 1, 0),
        ],
    }
}

fn laws(p: &RunsWritePlan) -> ListLaws {
    list_laws(
        p,
        &StartsAt {
            at: STARTS as usize * 4,
            kind: I32,
            requests: REQS as u32,
        },
    )
}

fn given(a: &AssertData, l: &ListLaws) -> bool {
    let u = BlockUpload {
        unit: 0,
        contract: 0,
        part: InboxPart {
            buffer: BufferIx(0),
            start: 0,
            end: 4096 * 4,
        },
        slot: BufferIx(2),
        dev: BufferIx(1),
        from: vec![],
        like: None,
    };
    l.plain.iter().any(|x| is_fact(a, x, &u)) || l.guarded.iter().any(|x| is_guarded(a, x, &u))
}

/// Guards: place `d1` holds a block of run `d0`.
const OWN: [Said<'static>; 2] = [
    (0, &[(1, 1)], &[(-1, BEGINS, Some(0))]),
    (-1, &[(-1, 1)], &[(1, BEGINS + 1, Some(0))]),
];
/// Guard: place `d0` comes after the last block.
const AFTER_LAST: [Said<'static>; 1] = [(0, &[(1, 0)], &[(-1, BEGINS + REQS, None)])];

#[test]
fn each_fact_of_the_plan_is_a_law() {
    let l = laws(&plan());
    let size_up: Said<'_> = (
        0,
        &[],
        &[
            (8, BEGINS + 1, Some(0)),
            (-8, BEGINS, Some(0)),
            (-1, STARTS + 1, Some(0)),
            (1, STARTS, Some(0)),
        ],
    );
    let size_down: Said<'_> = (
        7,
        &[],
        &[
            (1, STARTS + 1, Some(0)),
            (-1, STARTS, Some(0)),
            (-8, BEGINS + 1, Some(0)),
            (8, BEGINS, Some(0)),
        ],
    );
    let facts = [
        (
            "the first begin is 0 or less",
            fact(&[], &[], (0, &[], &[(-1, BEGINS, None)])),
        ),
        (
            "the first begin is 0 or more",
            fact(&[], &[], (0, &[], &[(1, BEGINS, None)])),
        ),
        (
            "the last block has a place",
            fact(&[], &[], (PLACES, &[], &[(-1, BEGINS + REQS, None)])),
        ),
        (
            "each run's blocks have a place",
            fact(
                &[REQS],
                &[],
                (
                    8 * PLACES,
                    &[],
                    &[
                        (-8, BEGINS, Some(0)),
                        (-1, STARTS + 1, Some(0)),
                        (1, STARTS, Some(0)),
                    ],
                ),
            ),
        ),
        ("a run has blocks enough", fact(&[REQS], &[], size_up)),
        ("a run has none too many", fact(&[REQS], &[], size_down)),
        (
            "a place holds its run at the most",
            fact(&[REQS, PLACES], &OWN, (0, &[(1, 0)], &[(-1, RUN, Some(1))])),
        ),
        (
            "a place holds its run at the least",
            fact(&[REQS, PLACES], &OWN, (0, &[(-1, 0)], &[(1, RUN, Some(1))])),
        ),
        (
            "a place holds its number at the most",
            fact(
                &[REQS, PLACES],
                &OWN,
                (0, &[(1, 1)], &[(-1, BLOCK, Some(1)), (-1, BEGINS, Some(0))]),
            ),
        ),
        (
            "a place holds its number at the least",
            fact(
                &[REQS, PLACES],
                &OWN,
                (0, &[(-1, 1)], &[(1, BLOCK, Some(1)), (1, BEGINS, Some(0))]),
            ),
        ),
        (
            "behind the last block there is no run",
            fact(&[PLACES], &AFTER_LAST, (-1, &[], &[(-1, RUN, Some(0))])),
        ),
        (
            "no run is below -1",
            fact(&[PLACES], &[], (1, &[], &[(1, RUN, Some(0))])),
        ),
        (
            "no number is below -1",
            fact(&[PLACES], &[], (1, &[], &[(1, BLOCK, Some(0))])),
        ),
    ];
    for (name, a) in &facts {
        assert!(given(a, &l), "{name}");
    }
}

#[test]
fn a_changed_fact_is_no_law() {
    let l = laws(&plan());
    let shifted: [Said<'_>; 2] = [OWN[0], (-1, &[(-1, 1)], &[(1, BEGINS + 2, Some(0))])];
    let size_of_nine: Said<'_> = (
        0,
        &[],
        &[
            (9, BEGINS + 1, Some(0)),
            (-9, BEGINS, Some(0)),
            (-1, STARTS + 1, Some(0)),
            (1, STARTS, Some(0)),
        ],
    );
    let too_few: Said<'_> = (
        6,
        &[],
        &[
            (1, STARTS + 1, Some(0)),
            (-1, STARTS, Some(0)),
            (-8, BEGINS + 1, Some(0)),
            (8, BEGINS, Some(0)),
        ],
    );
    let facts = [
        (
            "one place less",
            fact(&[], &[], (PLACES - 1, &[], &[(-1, BEGINS + REQS, None)])),
        ),
        ("blocks of nine rows", fact(&[REQS], &[], size_of_nine)),
        (
            "a run's last block is never in part",
            fact(&[REQS], &[], too_few),
        ),
        (
            "one run more",
            fact(
                &[REQS + 1, PLACES],
                &OWN,
                (0, &[(1, 0)], &[(-1, RUN, Some(1))]),
            ),
        ),
        (
            "the next run's end",
            fact(
                &[REQS, PLACES],
                &shifted,
                (0, &[(1, 0)], &[(-1, RUN, Some(1))]),
            ),
        ),
        (
            "without its guards",
            fact(&[REQS, PLACES], &[], (0, &[(1, 0)], &[(-1, RUN, Some(1))])),
        ),
        (
            "the run and the place changed about",
            fact(&[PLACES, REQS], &OWN, (0, &[(1, 0)], &[(-1, RUN, Some(1))])),
        ),
        (
            "the number counted over the whole list",
            fact(
                &[REQS, PLACES],
                &OWN,
                (0, &[(1, 1)], &[(-1, BLOCK, Some(1))]),
            ),
        ),
        (
            "the run's table for the number's",
            fact(
                &[REQS, PLACES],
                &OWN,
                (0, &[(1, 0)], &[(-1, BLOCK, Some(1))]),
            ),
        ),
        (
            "behind the last block there is -2",
            fact(&[PLACES], &AFTER_LAST, (-2, &[], &[(-1, RUN, Some(0))])),
        ),
        (
            "no run anywhere",
            fact(&[PLACES], &[], (-1, &[], &[(-1, RUN, Some(0))])),
        ),
        (
            "no run is below 0",
            fact(&[PLACES], &[], (0, &[], &[(1, RUN, Some(0))])),
        ),
    ];
    for (name, a) in &facts {
        assert!(!given(a, &l), "{name}");
    }
}

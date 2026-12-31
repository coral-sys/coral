//! The facts that the plan of the small Gemma model states of its windowed store, with the plan's
//! own numbers: each fact is one of the laws, and none is after a small change.
use super::{window_gives, window_laws, WindowPlan};
use crate::batch::{Batch, BatchEntry, OutputSteps};
use crate::staged_facts::record_check::{InboxPart, LentLists, BatchPages};
use crate::staged_facts::record_params::ParamNames;
use crate::staged_facts::record_uploads::BlockUpload;
use crate::staged_facts::record_window::WindowWritePlan;
use crate::staged_facts::record_writer::CellsWritePlan;
use crate::staged_facts::written::cell_laws::CellPlan;
use crate::staged_facts::written::guarded::{is_guarded, GuardedLaw};
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData::I32;
use vstd::prelude::Ghost;

/// Where the plan's tables lie, in words.
const LISTED: i64 = 320;
const STARTS: i64 = 384;
const LENS: i64 = 448;
const FIRST: i64 = 512;
const LOW: i64 = 576;
/// The parameters that count the batch tokens and the batched requests.
const STEPS: u64 = 1;
const REQUESTS_PARAM: u64 = 2;

/// A sum of words: a number, the factor of each coordinate, and for each word its factor, its place
/// and its coordinate.
type Said<'a> = (i64, &'a [(i64, u64)], &'a [(i64, i64, u64)]);

fn linear(c: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant: c,
        terms: dims.iter().map(|&(k, d)| (k, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

fn affine((c, dims, words): &Said<'_>) -> AffineData {
    let word = |at: i64, d: u64| WordData {
        buffer: BufferIx(1),
        index: linear(at, &[(1, d)]),
        kind: I32,
    };
    AffineData {
        linear: linear(*c, dims),
        words: words.iter().map(|&(k, at, d)| (k, word(at, d))).collect(),
    }
}

fn fact(bounds: &[u64], guards: &[Said<'_>], says: Said<'_>) -> AssertData {
    let bounds: Vec<_> = bounds
        .iter()
        .map(|p| LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(*p)))],
            stride_terms: vec![],
        })
        .collect();
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: guards.iter().map(affine).collect(),
        conclusion: affine(&says),
    }
}

/// A fact over all eight places of the class.
fn all_requests(says: Said<'_>) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(8, &[])],
        guards: vec![],
        conclusion: affine(&says),
    }
}

fn plan() -> WindowPlan {
    let w = CellsWritePlan {
        starts_at: STARTS as usize * 4,
        lens_at: LENS as usize * 4,
        slots_at: 0,
        kind: I32,
        slot_kind: I32,
        requests: 8,
        tokens: 8,
        cells: 4,
        first_at: Some(FIRST as usize * 4),
    };
    let names = ParamNames {
        steps: STEPS,
        batched_requests: REQUESTS_PARAM,
        picks: 3,
        prev: 4,
        input: 9,
        back: 9,
        buffer_part: 9,
        per_gpu_counts: (9, 0),
        each: 0,
    };
    WindowPlan {
        k: CellPlan {
            w,
            names,
            params: 5,
            pool: 0,
            most_steps: 8,
            most_len: 64,
            one_step: false,
        },
        first: FIRST as usize * 4,
        w: WindowWritePlan {
            store: 0,
            listed: (LISTED as usize * 4, I32),
            low: (LOW as usize * 4, I32),
            back: 3,
        },
        most_first: 15,
        most_listed: 64,
        most_low: 61,
    }
}

fn given(a: &AssertData, l: &[GuardedLaw]) -> bool {
    let part = InboxPart {
        buffer: BufferIx(0),
        start: 0,
        end: 1024 * 4,
    };
    let u = BlockUpload {
        unit: 0,
        contract: 0,
        part,
        slot: BufferIx(2),
        dev: BufferIx(1),
        from: vec![],
        like: None,
    };
    l.iter().any(|x| is_guarded(a, x, &u))
}

/// Batch token `d0` belongs to batched request `d1`.
const OWN: [Said<'static>; 2] = [
    (0, &[(1, 0)], &[(-1, STARTS, 1)]),
    (-1, &[(-1, 0)], &[(1, STARTS + 1, 1)]),
];
/// The same, and the token does not read from position 0 on.
const LATE: [Said<'static>; 3] = [OWN[0], OWN[1], (-1, &[], &[(1, LOW, 0)])];

/// **A store that keeps every page is listed from a request's first page on.** A plan may read such
/// a store through the word of the first listed page, with a window as long as the longest text.
/// That word is then 0. A batched request that lists from page 1 on is refused by its own numbers,
/// even if the plan's facts would let the word be 1. The other store here is read three positions
/// back, and takes that batched request.
#[test]
fn a_store_that_keeps_every_page_is_listed_from_page_0() {
    let window = plan();
    let whole = |most_first| WindowPlan {
        most_first,
        most_low: 0,
        w: WindowWritePlan {
            back: 64,
            ..plan().w
        },
        ..plan()
    };
    let request = BatchEntry {
        first: 1,
        count: 2,
        old: 20,
        gives: OutputSteps::last(2, true),
        way: None,
        chain: Ghost::assume_new(),
    };
    let batch = Batch {
        requests: vec![request],
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    let lists: [&[u32]; 2] = [&[0, 1, 2, 3, 4, 5], &[1, 2, 3, 4, 5]];
    let given = |p: &WindowPlan, first: u32| {
        let mut pages = BatchPages::whole(LentLists::new());
        pages.units.push_list(lists[first as usize]);
        pages.first = vec![first];
        window_gives(p, &pages, &batch)
    };
    assert_eq!((given(&window, 0), given(&window, 1)), (Ok(()), Ok(())));
    assert_eq!(
        (given(&whole(0), 0), given(&whole(0), 1)),
        (Ok(()), Err(Some(0)))
    );
    assert_eq!(
        given(&whole(15), 1),
        Err(Some(0)),
        "by the row's own places, not by the plan's number alone"
    );
}

#[test]
fn each_fact_of_the_plan_is_a_law() {
    let l = window_laws(&plan());
    let facts = [
        (
            "listed at the most",
            fact(
                &[REQUESTS_PARAM],
                &[],
                (0, &[], &[(-1, LISTED, 0), (1, LENS, 0), (-4, FIRST, 0)]),
            ),
        ),
        (
            "listed at the least",
            fact(
                &[REQUESTS_PARAM],
                &[],
                (0, &[], &[(1, LISTED, 0), (-1, LENS, 0), (4, FIRST, 0)]),
            ),
        ),
        (
            "older steps reach the first page",
            fact(
                &[REQUESTS_PARAM],
                &[],
                (
                    0,
                    &[],
                    &[
                        (1, LENS, 0),
                        (-1, STARTS + 1, 0),
                        (1, STARTS, 0),
                        (-4, FIRST, 0),
                    ],
                ),
            ),
        ),
        (
            "listed is never below 0, idle rows too",
            all_requests((0, &[], &[(1, LISTED, 0)])),
        ),
        (
            "nor over its room",
            all_requests((64, &[], &[(-1, LISTED, 0)])),
        ),
        (
            "the first page is none before 0",
            fact(&[REQUESTS_PARAM], &[], (0, &[], &[(1, FIRST, 0)])),
        ),
        (
            "the first page is one of the longest text's",
            fact(&[REQUESTS_PARAM], &[], (15, &[], &[(-1, FIRST, 0)])),
        ),
        (
            "the listed pages have room",
            fact(
                &[REQUESTS_PARAM],
                &[],
                (64, &[], &[(-1, LENS, 0), (4, FIRST, 0)]),
            ),
        ),
        (
            "a step reads from 0 on, or later",
            fact(&[STEPS], &[], (0, &[], &[(1, LOW, 0)])),
        ),
        (
            "and no later than this",
            fact(&[STEPS], &[], (61, &[], &[(-1, LOW, 0)])),
        ),
        (
            "not too late",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &LATE,
                (
                    -2,
                    &[(1, 0)],
                    &[(1, LENS, 1), (-1, STARTS + 1, 1), (-1, LOW, 0)],
                ),
            ),
        ),
        (
            "not too early",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &OWN,
                (
                    2,
                    &[(-1, 0)],
                    &[(-1, LENS, 1), (1, STARTS + 1, 1), (1, LOW, 0)],
                ),
            ),
        ),
        (
            "on a listed page",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &OWN,
                (0, &[], &[(1, LOW, 0), (-4, FIRST, 1)]),
            ),
        ),
    ];
    for (name, a) in &facts {
        assert!(given(a, &l), "{name}");
    }
}

#[test]
fn a_changed_fact_is_no_law() {
    let l = window_laws(&plan());
    let facts = [
        (
            "a window of four",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &LATE,
                (
                    -3,
                    &[(1, 0)],
                    &[(1, LENS, 1), (-1, STARTS + 1, 1), (-1, LOW, 0)],
                ),
            ),
        ),
        (
            "a window of two",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &OWN,
                (
                    1,
                    &[(-1, 0)],
                    &[(-1, LENS, 1), (1, STARTS + 1, 1), (1, LOW, 0)],
                ),
            ),
        ),
        (
            "too late, also for a step that reads from 0 on",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &OWN,
                (
                    -2,
                    &[(1, 0)],
                    &[(1, LENS, 1), (-1, STARTS + 1, 1), (-1, LOW, 0)],
                ),
            ),
        ),
        (
            "on a listed page of any row",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &[],
                (0, &[], &[(1, LOW, 0), (-4, FIRST, 1)]),
            ),
        ),
        (
            "pages of five cells",
            fact(
                &[STEPS, REQUESTS_PARAM],
                &OWN,
                (0, &[], &[(1, LOW, 0), (-5, FIRST, 1)]),
            ),
        ),
        (
            "listed over its room by one less",
            all_requests((63, &[], &[(-1, LISTED, 0)])),
        ),
        (
            "the first page of every row is 1 or more",
            all_requests((-1, &[], &[(1, FIRST, 0)])),
        ),
        (
            "one page fewer",
            fact(&[REQUESTS_PARAM], &[], (14, &[], &[(-1, FIRST, 0)])),
        ),
        (
            "room for one position less",
            fact(
                &[REQUESTS_PARAM],
                &[],
                (63, &[], &[(-1, LENS, 0), (4, FIRST, 0)]),
            ),
        ),
        (
            "the rows for the steps",
            fact(&[REQUESTS_PARAM], &[], (0, &[], &[(1, LOW, 0)])),
        ),
        (
            "listed without the pages that left",
            fact(
                &[REQUESTS_PARAM],
                &[],
                (0, &[], &[(-1, LISTED, 0), (1, LENS, 0)]),
            ),
        ),
        (
            "the row and the step changed about",
            fact(
                &[REQUESTS_PARAM, STEPS],
                &OWN,
                (0, &[], &[(1, LOW, 0), (-4, FIRST, 1)]),
            ),
        ),
    ];
    for (name, a) in &facts {
        assert!(!given(a, &l), "{name}");
    }
}

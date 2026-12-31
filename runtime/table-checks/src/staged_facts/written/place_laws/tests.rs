//! The facts that a contract states of a leaf of places, with their own numbers: each is a law of
//! the store that it names, and each change of one is not.
use super::{place_laws, PlacePlan};
use crate::staged_facts::record_check::InboxPart;
use crate::staged_facts::record_params::ParamNames;
use crate::staged_facts::record_uploads::BlockUpload;
use crate::staged_facts::record_writer::{CellsWritePlan, LeafWriteSpec};
use crate::staged_facts::written::cell_laws::CellPlan;
use crate::staged_facts::written::guarded::{is_guarded, GuardedLaw};
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;
use coral_spec::model::value::WordKindData::{I32, I64};

/// Where the tables lie, in words of four bytes: the starts and lengths of two stores, and the
/// places, whose own words have eight bytes.
const STARTS: i64 = 384;
const LENS: i64 = 448;
const STARTS_2: i64 = 512;
const LENS_2: i64 = 576;
const POS: i64 = 640;
/// The parameters that count the steps and the batched requests.
const STEPS: u64 = 1;
const REQUESTS_PARAM: u64 = 2;

/// A sum: a constant, the weight of each coordinate, and each word with its weight, its place and
/// its coordinate.
type Said<'a> = (i64, &'a [(i64, u64)], &'a [(i64, i64, u64)]);

/// The same as `Said`, with lists that it owns.
type Kept = (i64, Vec<(i64, u64)>, Vec<(i64, i64, u64)>);

fn linear(c: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant: c,
        terms: dims.iter().map(|&(k, d)| (k, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

fn affine((c, dims, words): &Said<'_>) -> AffineData {
    let word = |at: i64, d: u64| {
        let (at, kind): (i64, WordKindData) = if at >= POS {
            (POS / 2 + (at - POS), I64)
        } else {
            (at, I32)
        };
        WordData {
            buffer: BufferIx(1),
            index: linear(at, &[(1, d)]),
            kind,
        }
    };
    AffineData {
        linear: linear(*c, dims),
        words: words.iter().map(|&(k, at, d)| (k, word(at, d))).collect(),
    }
}

fn fact(bounds: &[u64], guards: &[Said<'_>], says: Said<'_>) -> AssertData {
    let bound = |p: &u64| LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(*p)))],
        stride_terms: vec![],
    };
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.iter().map(bound).collect(),
        guards: guards.iter().map(affine).collect(),
        conclusion: affine(&says),
    }
}

fn store(starts: i64, lens: i64) -> CellPlan {
    let w = CellsWritePlan {
        starts_at: starts as usize * 4,
        lens_at: lens as usize * 4,
        slots_at: 0,
        kind: I32,
        slot_kind: I32,
        requests: 8,
        tokens: 16,
        cells: 4,
        first_at: None,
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
    CellPlan {
        w,
        names,
        params: 5,
        pool: 0,
        most_steps: 8,
        most_len: 64,
        one_step: false,
    }
}

/// A leaf of one word of eight bytes a row.
fn leaf() -> LeafWriteSpec {
    LeafWriteSpec {
        fact_index: 0,
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        kind: I64,
        part_start: 0,
        base_off: POS as usize * 4,
        row_stride: 8,
        elem_stride: 8,
        elem_count: 1,
        picked_only: false,
        span_start: POS as usize * 4,
        span_end: POS as usize * 4 + 16 * 8,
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

/// Guards: batch token `d0` is a step of batched request `d1`, by the starts at `s`.
fn own(s: i64) -> [Kept; 2] {
    [
        (0, vec![(1, 0)], vec![(-1, s, 1)]),
        (-1, vec![(-1, 0)], vec![(1, s + 1, 1)]),
    ]
}

/// The tie of the leaf to the store with starts `s` and lengths `l`: not above and not below, moved
/// by `c`. The words are in the order of `entry_row`, the contract of a DeepSeek-V4 entry (`last <=
/// pos && pos <= last`, where `a <= b` is written `b - a`).
fn tie(s: i64, l: i64, c: i64) -> [AssertData; 2] {
    let g = own(s);
    let g: Vec<Said<'_>> = g
        .iter()
        .map(|(c, d, w)| (*c, d.as_slice(), w.as_slice()))
        .collect();
    [
        fact(
            &[STEPS, REQUESTS_PARAM],
            &g,
            (c, &[(1, 0)], &[(1, l, 1), (-1, s + 1, 1), (-1, POS, 0)]),
        ),
        fact(
            &[STEPS, REQUESTS_PARAM],
            &g,
            (-c, &[(-1, 0)], &[(1, POS, 0), (-1, l, 1), (1, s + 1, 1)]),
        ),
    ]
}

/// The laws of the leaf for each of the two stores.
fn laws() -> [Vec<GuardedLaw>; 2] {
    let s = leaf();
    [(STARTS, LENS), (STARTS_2, LENS_2)].map(|(a, b)| {
        place_laws(&PlacePlan {
            s: &s,
            k: store(a, b),
        })
    })
}

#[test]
fn a_place_is_tied_to_each_store_by_its_own_tables() {
    let [one, two] = laws();
    assert_eq!((one.len(), two.len()), (2, 2));
    for a in tie(STARTS, LENS, 0) {
        assert!(given(&a, &one), "the first store's tie is its law");
        assert!(
            !given(&a, &two),
            "the second store says nothing of the first one's tables"
        );
    }
    for a in tie(STARTS_2, LENS_2, 0) {
        assert!(
            given(&a, &two) && !given(&a, &one),
            "each store alone gives its own"
        );
    }
}

#[test]
fn a_changed_tie_is_no_law() {
    let all: Vec<GuardedLaw> = laws().into_iter().flatten().collect();
    // If a tie is off by some places, one half is weaker than the law and still holds; the other
    // must not.
    for off in [1, -1, 128, -128] {
        let [above, below] = tie(STARTS, LENS, off);
        assert!(
            !(given(&above, &all) && given(&below, &all)),
            "a position {off} off"
        );
        assert_eq!(given(&above, &all), off > 0, "not above, {off} off");
        assert_eq!(given(&below, &all), off < 0, "not below, {off} off");
    }
    for (name, s, l) in [
        (
            "the starts of the one with the lengths of the other",
            STARTS,
            LENS_2,
        ),
        ("and the other way", STARTS_2, LENS),
    ] {
        assert!(tie(s, l, 0).iter().all(|a| !given(a, &all)), "{name}");
    }
    let says: Said<'_> = (
        0,
        &[(1, 0)],
        &[(1, LENS, 1), (-1, STARTS + 1, 1), (-1, POS, 0)],
    );
    assert!(
        !given(&fact(&[STEPS, REQUESTS_PARAM], &[], says), &all),
        "of a row that the step is not of"
    );
    let g = own(STARTS);
    let g: Vec<Said<'_>> = g
        .iter()
        .map(|(c, d, w)| (*c, d.as_slice(), w.as_slice()))
        .collect();
    assert!(
        !given(&fact(&[REQUESTS_PARAM, STEPS], &g, says), &all),
        "the row and the step changed about"
    );
    let start: Said<'_> = (0, &[(1, 0)], &[(1, LENS, 1), (-1, STARTS, 1), (-1, POS, 0)]);
    assert!(
        !given(&fact(&[STEPS, REQUESTS_PARAM], &g, start), &all),
        "by the row's own start"
    );
}

/// A fact has its words in the order in which its contract writes them, and the laws have one order
/// for each half. A fact in another order would be evaluated at each step, and only the count of
/// evaluated facts would show it.
#[test]
fn the_order_of_the_words_counts() {
    let all: Vec<GuardedLaw> = laws().into_iter().flatten().collect();
    let g = own(STARTS);
    let g: Vec<Said<'_>> = g
        .iter()
        .map(|(c, d, w)| (*c, d.as_slice(), w.as_slice()))
        .collect();
    let last: Said<'_> = (
        0,
        &[(-1, 0)],
        &[(-1, LENS, 1), (1, STARTS + 1, 1), (1, POS, 0)],
    );
    assert!(
        !given(&fact(&[STEPS, REQUESTS_PARAM], &g, last), &all),
        "not below, with the position last"
    );
}

#[test]
fn a_leaf_of_another_form_has_no_laws() {
    let k = store(STARTS, LENS);
    let none = |s: LeafWriteSpec, why: &str| {
        assert!(place_laws(&PlacePlan { s: &s, k }).is_empty(), "{why}")
    };
    none(
        LeafWriteSpec {
            picked_only: true,
            ..leaf()
        },
        "it goes by the outputs",
    );
    none(
        LeafWriteSpec {
            elem_count: 3,
            row_stride: 24,
            ..leaf()
        },
        "three numbers a step, as a picture's places",
    );
    let s = leaf();
    assert!(
        place_laws(&PlacePlan {
            s: &s,
            k: CellPlan { params: 1, ..k }
        })
        .is_empty(),
        "no parameter counts the steps"
    );
}

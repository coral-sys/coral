//! Integer facts that follow from the parameter ranges (`SrcData::Args`). The frame has one
//! parameter, the live-token count `N`, with range `[0, tokens]`; unit 0 needs `0 <= N` and
//! `N <= 64`.
#![allow(
    clippy::expect_used,
    reason = "a helper of the tests stops where a test could not go on"
)]
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::int_args::{check_args_fact, CAUSE_EXIT_ARGS, CAUSE_NOT_ARGS_FACT};
use coral_plan_analysis::int_lists::collect_unit_writes;
use coral_plan_analysis::event_tiles::EventTiles;
use coral_plan_analysis::int_pass::check_int_fact_sources;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// `c + sum coef * var >= 0` over no point.
fn fact(c: i64, terms: Vec<(i64, VarData)>) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(LinearData {
            constant: c,
            terms,
            stride_terms: vec![],
        }),
    }
}

/// `0 <= N`.
fn n_at_least_0() -> AssertData {
    fact(0, vec![(1, VarData::Param(ParamIx(0)))])
}

/// `N <= 64`.
fn n_at_most_64() -> AssertData {
    fact(64, vec![(-1, VarData::Param(ParamIx(0)))])
}

/// One allocation of one 64-byte tile; `N` ranges over `[0, tokens]`.
fn frame(tokens: i64) -> FrameData {
    FrameData {
        params: vec![(0, tokens)],
        allocs: vec![AllocData {
            device: 0,
            tiles: vec![lin(64)],
        }],
        buffers: vec![BufferData {
            alloc: 0,
            first: 0,
            count: 1,
        }],
    }
}

fn holds(tokens: i64, f: &AssertData) -> bool {
    let mut steps = 0u64;
    check_args_fact(&frame(tokens), f, &mut steps)
}

#[test]
fn live_tokens_in_range_follow() {
    assert!(holds(64, &n_at_least_0()));
    assert!(holds(64, &n_at_most_64()));
}

/// One wider than the bound: `N <= 64` is false at `N = 65`.
#[test]
fn range_one_wider_does_not_follow() {
    assert!(!holds(65, &n_at_most_64()));
    assert!(holds(65, &n_at_least_0()));
}

/// A fact that reads a word, has a point, names a coordinate or no parameter of the frame, or has a
/// runtime-stride term is not decided.
#[test]
fn other_forms_do_not_follow() {
    let word = WordData {
        buffer: BufferIx(0),
        index: lin(0),
        kind: WordKindData::U32,
    };
    let reads = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(64),
            words: vec![(1, word)],
        },
    };
    assert!(!holds(64, &reads));
    let boxed = AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(4)],
        guards: vec![],
        conclusion: aff(lin(1)),
    };
    assert!(!holds(64, &boxed));
    assert!(!holds(64, &fact(64, vec![(1, VarData::Dim(0))])));
    assert!(!holds(64, &fact(64, vec![(1, VarData::Param(ParamIx(1)))])));
    let strided = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(LinearData {
            constant: 64,
            terms: vec![],
            stride_terms: vec![(0, 0)],
        }),
    };
    assert!(!holds(64, &strided));
}

/// The least corner overflows no integer: `i64::MAX * N` with `N <= i64::MAX` is refused only when
/// it is negative.
#[test]
fn extreme_coefficients() {
    let fr = FrameData {
        params: vec![(i64::MIN, i64::MAX)],
        ..frame(0)
    };
    let mut steps = 0u64;
    let big = fact(
        i64::MAX,
        vec![
            (i64::MAX, VarData::Param(ParamIx(0))),
            (i64::MAX, VarData::Param(ParamIx(0))),
        ],
    );
    assert!(!check_args_fact(&fr, &big, &mut steps));
    let pos = FrameData {
        params: vec![(0, i64::MAX)],
        ..frame(0)
    };
    assert!(check_args_fact(&pos, &big, &mut steps));
}

// ---------------------------------------------------------------- Through the reaching pass
fn contract(pre: Vec<AssertData>) -> ContractData {
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![],
            int_pre: pre,
            int_post: vec![],
        }],
        items: aff(lin(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn plan(
    tokens: i64,
    srcs: Vec<SrcData>,
    exit: Vec<AssertData>,
    exit_srcs: Vec<SrcData>,
) -> PlanData {
    let u = UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(lin(0)),
            item_index: aff(lin(0)),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![EventFactSourcesData { srcs }],
    };
    PlanData {
        units: vec![u],
        streams: 1,
        entry: vec![],
        exit,
        exit_srcs,
        frame: frame(tokens),
        captured: None,
        hints: vec![],
    }
}

fn run(p: &PlanData) -> Result<(), Refusal> {
    let ks = vec![contract(vec![n_at_least_0(), n_at_most_64()])];
    let mut steps = 0u64;
    let a = collect_unit_writes(p, &ks, &mut steps)?;
    let lists = EventTiles::of_plan(p, &ks, &mut steps).expect("the lists of the events");
    check_int_fact_sources(p, &ks, &a, 1, &lists, &mut steps)
}

fn refusal(cause: &'static str, unit: Option<UnitIx>, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: None,
        unit,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

#[test]
fn args_source_passes() {
    assert_eq!(
        run(&plan(
            64,
            vec![SrcData::Args, SrcData::Args],
            vec![],
            vec![]
        )),
        Ok(())
    );
}

/// The same plan with `N`'s range one wider: `N <= 64` is refused, fact 1 of event 0 of unit 0.
#[test]
fn args_source_one_wider_refused() {
    let p = plan(65, vec![SrcData::Args, SrcData::Args], vec![], vec![]);
    assert_eq!(
        run(&p),
        refusal(CAUSE_NOT_ARGS_FACT, Some(UnitIx(0)), vec![0, 1])
    );
}

/// An exit fact cannot name the parameter ranges (the core's exit sources are entry facts and
/// posts).
#[test]
fn args_exit_source_refused() {
    let p = plan(
        64,
        vec![SrcData::Args, SrcData::Args],
        vec![n_at_least_0()],
        vec![SrcData::Args],
    );
    assert_eq!(run(&p), refusal(CAUSE_EXIT_ARGS, None, vec![0]));
}

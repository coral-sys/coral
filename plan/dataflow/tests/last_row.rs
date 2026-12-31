//! Rule::ReachingDefs, the exit fact of a carried state: a kernel stores request `r`'s state row by
//! row, `(-2, t)` at `(t, 0, e, r)`, and leaves the one of the last row; the exit fact names it
//! `(-2, starts[r + 1] - 1)` at `(r, 0, e)`. The source's row is a word of the read, and the
//! piece's facts about `starts` say that it is a row of `r` (`values_word_coord`). The whole tiny
//! plan is checked (`check_value_sources`); each refusal changes one thing in the honest plan.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
use coral_plan_ir::each_part::Sequential;
use std::sync::Arc;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_dataflow::reach_reindex::*;
use coral_plan_dataflow::reindex_words_x::*;
use coral_plan_dataflow::values_facts::*;
use coral_plan_dataflow::values_pieces::CAUSE_GUARDS_NOT_LIVE;
use coral_plan_dataflow::values_src::*;
use coral_plan_dataflow::values_word_coord::CAUSE_LIFT_FORM;
use coral_spec::model::value::WordKindData;
use VarData::Dim as D;

/// The tables `starts` and `to`, and the states: four units of 8 elements.
const STARTS: u64 = 0;
const TO: u64 = 1;
const STATE: u64 = 2;

/// The contracts: the upload, the kernel, and one writer of each buffer.
const UPLOAD: u64 = 0;
const KERNEL: u64 = 1;
const WRITE_STARTS: u64 = 2;
const WRITE_TO: u64 = 3;
const WRITE_STATE: u64 = 4;

/// What makes an i32 word a coordinate that starts at 0.
const SHIFT: i64 = 1 << 31;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words: vec![],
    }
}

fn param(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

/// The request count, parameter 0.
fn requests() -> LinearData {
    lin(0, vec![(1, param(0))])
}

/// The row count, parameter 1.
fn rows() -> LinearData {
    lin(0, vec![(1, param(1))])
}

/// Word `D(d) + c` of `buf`.
fn word(buf: u64, d: u64, c: i64) -> WordData {
    WordData {
        buffer: BufferIx(buf),
        index: lin(c, vec![(1, D(d))]),
        kind: WordKindData::I32,
    }
}

/// `constant + terms + words`.
fn sum(constant: i64, terms: Vec<(i64, VarData)>, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words,
    }
}

/// Up to `s` requests and `n` rows.
fn frame(s: i64, n: i64) -> FrameData {
    let block = |bytes| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    let whole = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    FrameData {
        params: vec![(1, s), (1, n)],
        allocs: vec![block(64), block(64), block(128)],
        buffers: vec![whole(0), whole(1), whole(2)],
    }
}

fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, cell: CellData) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![cell.clone()],
        write_units: vec![cell],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// Element `D(2)` of the unit that `to` names for request `D(r) + c`.
fn state(r: u64, c: i64) -> CellData {
    CellData {
        buffer: BufferIx(STATE),
        offset: sum(0, vec![(4, D(2))], vec![(32, word(TO, r, c))]),
        width: 4,
    }
}

fn name(index: AffineData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(5),
            sub: 0,
        },
        group: aff(-2, vec![]),
        index,
        element: aff(0, vec![(1, D(2))]),
        pin: None,
    }
}

/// The exit fact's view: `(r, 0, e)`, with no guard.
fn left() -> ViewData {
    view(
        vec![requests(), lin(1, vec![]), lin(8, vec![])],
        vec![],
        state(0, 0),
    )
}

/// `constant + starts[r + c]`, the name's index at `(r, 0, e)`.
fn start(constant: i64, c: i64) -> AffineData {
    sum(constant, vec![], vec![(1, word(STARTS, 0, c))])
}

/// The last row of `t`'s request, then the pin: `t` is the last row, not before the request's
/// first, not after its last.
fn row_guards() -> Vec<AffineData> {
    vec![
        sum(1, vec![(1, D(0))], vec![(-1, word(STARTS, 3, 1))]),
        sum(0, vec![(1, D(0))], vec![(-1, word(STARTS, 3, 0))]),
        sum(-1, vec![(-1, D(0))], vec![(1, word(STARTS, 3, 1))]),
    ]
}

/// The kernel's output: `(t, 0, e, r)`.
fn stored() -> ViewData {
    view(
        vec![rows(), lin(1, vec![]), lin(8, vec![]), requests()],
        row_guards(),
        state(3, 0),
    )
}

/// `conclusion >= 0` for each request `d`.
fn fact(conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![requests()],
        guards: vec![],
        conclusion,
    }
}

/// What the upload leaves: `starts[r] >= 0`, `starts[r + 1] - starts[r] - 1 >= 0`,
/// `n - starts[r + 1] >= 0`, and `to[r]` in `0..4`.
fn facts() -> Vec<AssertData> {
    vec![
        fact(sum(0, vec![], vec![(1, word(STARTS, 0, 0))])),
        fact(sum(
            -1,
            vec![],
            vec![(1, word(STARTS, 0, 1)), (-1, word(STARTS, 0, 0))],
        )),
        fact(sum(0, vec![(1, param(1))], vec![(-1, word(STARTS, 0, 1))])),
        fact(sum(0, vec![], vec![(1, word(TO, 0, 0))])),
        fact(sum(3, vec![], vec![(-1, word(TO, 0, 0))])),
    ]
}

fn contract(writes: Vec<ViewData>, int_post: Vec<AssertData>) -> ContractData {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre: vec![],
        int_post,
    };
    ContractData {
        events: vec![event],
        items: aff(1, vec![]),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn contracts() -> Vec<ContractData> {
    let words = |buf, n| {
        let cell = CellData {
            buffer: BufferIx(buf),
            offset: aff(0, vec![(4, D(0))]),
            width: 4,
        };
        view(vec![lin(n, vec![])], vec![], cell)
    };
    let output = OutputData {
        view: stored(),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    // The kernel asks that `to` names units of the store, so its write stays in there.
    let mut kernel = ContractData {
        outputs: vec![output],
        ..contract(vec![stored()], vec![])
    };
    kernel.events[0].int_pre = facts().split_off(3);
    vec![
        contract(vec![words(STARTS, 16), words(TO, 16)], facts()),
        kernel,
        contract(vec![words(STARTS, 16)], vec![]),
        contract(vec![words(TO, 16)], vec![]),
        contract(vec![words(STATE, 32)], vec![]),
    ]
}

fn hints(hs: &[&[u64]]) -> Vec<MultipliersData> {
    hs.iter()
        .map(|h| MultipliersData {
            pairs: h.iter().map(|f| (1, *f)).collect(),
        })
        .collect()
}

/// Fact `f` at request `r + c`.
fn at(f: u64, c: i64) -> FactInstanceData {
    FactInstanceData {
        fact: f,
        map: ReindexData {
            sig: vec![lin(c, vec![(1, D(0))])],
            hints: hints(&[&[0], &[1]]),
        },
    }
}

/// The source's `(t, 0, e, r)` at the lifted read's `(r, 0, e, u)`: `t = u - SHIFT + c`.
fn row(c: i64) -> Vec<LinearData> {
    vec![
        lin(c - SHIFT, vec![(1, D(3))]),
        lin(0, vec![]),
        lin(0, vec![(1, D(2))]),
        lin(0, vec![(1, D(0))]),
    ]
}

/// The exit fact's one piece from the kernel's output. The lifted read's facts: 0 to 7 its box, 8
/// and 9 `u` is the word, 10 to 12 the three facts about `starts`.
fn piece(upload: u64, kernel: u64) -> PieceData {
    PieceData {
        src: ValSrcData::Out {
            unit: UnitIx(kernel),
            output: 0,
        },
        reindex: ReindexData {
            sig: row(-1),
            hints: hints(&[
                &[8, 10, 11],
                &[9, 12],
                &[],
                &[],
                &[4],
                &[5],
                &[0],
                &[1],
                &[8],
                &[8, 11],
                &[9],
            ]),
        },
        facts: (0..5)
            .map(|index| SrcData::Post {
                unit: upload,
                event: 0,
                index,
            })
            .collect(),
        live: vec![at(0, 0), at(1, 0), at(2, 0)],
        alias: vec![],
    }
}

fn unit(contract: u64, outputs: Vec<TargetData>) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0, vec![]),
            item_index: aff(0, vec![]),
            inputs: vec![],
            outputs,
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// The upload, `between`, the kernel, `after`; then the exit fact.
fn plan(between: &[u64], after: &[u64]) -> DeploymentData {
    let other = |k: &u64| unit(*k, vec![]);
    let mut units = vec![unit(UPLOAD, vec![])];
    units.extend(between.iter().map(other));
    let kernel = units.len() as u64;
    units.push(unit(KERNEL, vec![name(aff(0, vec![(1, D(0))]))]));
    units.extend(after.iter().map(other));
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: contracts(),
        plans: vec![PlanData {
            units,
            streams: 1,
            entry: vec![],
            exit: vec![AssertData::Stores {
                view: left(),
                target: name(start(-1, 1)),
            }],
            exit_srcs: vec![],
            frame: frame(4, 8),
            captured: None,
            hints: vec![ProofHint::Pieces {
                unit: None,
                port: 0,
                guards: vec![],
                pieces: vec![piece(0, kernel)],
            }],
        }],
    }
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    check_value_sources(
        d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut 0,
    )
}

fn failed(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

/// The honest plan with one change.
fn with(edit: impl Fn(&mut DeploymentData)) -> Result<(), Refusal> {
    let mut d = plan(&[], &[]);
    edit(&mut d);
    check(&d)
}

/// The honest plan with one change to the piece.
fn hinted(edit: impl Fn(&mut PieceData)) -> Result<(), Refusal> {
    with(|d| edit(the_piece(d)))
}

fn the_piece(d: &mut DeploymentData) -> &mut PieceData {
    let ProofHint::Pieces { pieces, .. } = &mut d.plans[0].hints[0];
    &mut pieces[0]
}

/// The exit fact names `index`, and the piece's row is `u - SHIFT + c`.
fn named(index: AffineData, c: i64) -> Result<(), Refusal> {
    with(|d| {
        d.plans[0].exit[0] = AssertData::Stores {
            view: left(),
            target: name(index.clone()),
        };
        the_piece(d).reindex.sig = row(c);
    })
}

/// The exit fact's view, changed.
fn viewed(edit: impl Fn(&mut ViewData)) -> Result<(), Refusal> {
    with(|d| {
        let mut v = left();
        edit(&mut v);
        d.plans[0].exit[0] = AssertData::Stores {
            view: v,
            target: name(start(-1, 1)),
        };
    })
}

#[test]
fn the_state_of_each_requests_last_row_is_the_kernels() {
    assert_eq!(check(&plan(&[], &[])), Ok(()));
}

#[test]
fn one_request_of_one_row_is_no_special_case() {
    assert_eq!(with(|d| d.plans[0].frame = frame(1, 1)), Ok(()));
    // Two rows, of one request or of two.
    assert_eq!(with(|d| d.plans[0].frame = frame(2, 2)), Ok(()));
}

#[test]
fn the_row_after_the_last_is_refused() {
    // `(-2, starts[r + 1])` is the next request's first row: no guard and no bound of the source
    // holds there.
    assert_eq!(named(start(0, 1), 0), failed(CAUSE_REINDEX_NEEDS, vec![0]));
    // The honest substitution under that name gives another name.
    assert_eq!(
        named(start(0, 1), -1),
        failed(CAUSE_REINDEX_TARGET, vec![0])
    );
}

#[test]
fn a_requests_first_row_is_not_its_last() {
    assert_eq!(named(start(0, 0), 0), failed(CAUSE_REINDEX_NEEDS, vec![0]));
    assert_eq!(
        named(start(-1, 0), -1),
        failed(CAUSE_REINDEX_NEEDS, vec![0])
    );
}

#[test]
fn the_unit_of_the_next_request_is_refused() {
    assert_eq!(
        viewed(|v| v.cells = vec![state(0, 1)]),
        failed(CAUSE_WORDS_UNMATCHED, vec![0])
    );
}

#[test]
fn each_fact_about_the_starts_is_needed() {
    // Another fact stands in the place of the one that is missing, so every number in the hint
    // names what it did.
    for (missing, other) in [(0, 1), (1, 2), (2, 1)] {
        assert_eq!(
            hinted(|p| p.live[missing] = at(other, 0)),
            failed(CAUSE_REINDEX_NEEDS, vec![0]),
            "{missing}"
        );
    }
}

#[test]
fn a_fact_that_is_not_carried_is_refused() {
    assert_eq!(
        hinted(|p| p.facts.truncate(2)),
        failed(CAUSE_READ_OUTSIDE, vec![])
    );
    // With the range of `to` still carried, the third live entry names no fact.
    let cut = |p: &mut PieceData| {
        let _ = p.facts.remove(2);
        p.live[2] = at(4, 0);
    };
    assert_eq!(hinted(cut), failed(CAUSE_LIFT_FORM, vec![0]));
}

#[test]
fn a_fact_about_the_next_request_is_no_guard() {
    // Given at `r + 1`, it stands not among the guards, and the numbers after it name nothing.
    for f in 0..3 {
        assert_eq!(
            hinted(|p| p.live[f] = at(f as u64, 1)),
            failed(CAUSE_REINDEX_NEEDS, vec![0]),
            "{f}"
        );
    }
    // Stated of `r + 1` and given at `r`, it is a guard, and says what it says: no more.
    let next = |d: &mut DeploymentData| {
        let words = vec![(1, word(STARTS, 0, 2)), (-1, word(STARTS, 0, 1))];
        d.contracts[UPLOAD as usize].events[0].int_post[1] = fact(sum(-1, vec![], words));
    };
    assert_eq!(with(next), failed(CAUSE_REINDEX_NEEDS, vec![0]));
}

#[test]
fn a_fact_with_a_guard_of_its_own_is_no_guard() {
    let guarded = |d: &mut DeploymentData| {
        let post = &mut d.contracts[UPLOAD as usize].events[0].int_post[1];
        let AssertData::AllHold { guards, .. } = post else {
            unreachable!()
        };
        *guards = vec![sum(-100, vec![], vec![(1, word(STARTS, 0, 0))])];
    };
    assert_eq!(with(guarded), failed(CAUSE_REINDEX_NEEDS, vec![0]));
}

#[test]
fn a_fact_that_does_not_reach_every_request_is_refused() {
    // The fact holds for the requests below `s - 1` alone.
    let short = |d: &mut DeploymentData| {
        let post = &mut d.contracts[UPLOAD as usize].events[0].int_post[1];
        let AssertData::AllHold { bounds, .. } = post else {
            unreachable!()
        };
        bounds[0].constant = -1;
    };
    assert_eq!(with(short), failed(CAUSE_LIFT_FORM, vec![0]));
}

#[test]
fn a_table_overwritten_after_the_upload_is_refused() {
    // Values: the piece, its first fact that reads the table, the writing unit and its event.
    for (writer, f) in [(WRITE_STARTS, 0), (WRITE_TO, 3)] {
        let refused = |u| failed(CAUSE_FACT_WRITER, vec![0, f, u, 0]);
        assert_eq!(check(&plan(&[writer], &[])), refused(1));
        assert_eq!(check(&plan(&[], &[writer])), refused(2));
    }
}

#[test]
fn a_state_overwritten_after_the_kernel_is_refused() {
    assert_eq!(
        check(&plan(&[], &[WRITE_STATE])),
        failed(CAUSE_WRITER_BETWEEN, vec![2, 0])
    );
    assert_eq!(check(&plan(&[WRITE_STATE], &[])), Ok(()));
}

/// The kernel says of its output what holds under `guards` alone.
fn says(d: &mut DeploymentData, guards: Vec<AffineData>) {
    d.contracts[KERNEL as usize].outputs[0].view.guards = guards;
}

#[test]
fn a_source_that_speaks_of_every_row_speaks_of_the_last() {
    // Without the guard `t` is the last row, the output says more: that the unit holds each row's
    // state. The exit fact follows from that. Whether a kernel may say so is judged at its unit,
    // not here.
    let more = |d: &mut DeploymentData| {
        says(d, row_guards().split_off(1));
        let _ = the_piece(d).reindex.hints.remove(8);
    };
    assert_eq!(with(more), Ok(()));
}

#[test]
fn a_pin_in_the_sources_name_changes_nothing() {
    // The contract macro writes the output's pin into its name: the last two guards, and how many
    // requests there are. At a point of the view the pinned coordinate is the point's own, so the
    // check reads no pin.
    let pinned = |d: &mut DeploymentData| {
        let pin = PinData {
            guards: row_guards().split_off(1),
            count: requests(),
        };
        d.plans[0].units[1].binding.outputs[0].pin = Some(pin);
    };
    assert_eq!(with(pinned), Ok(()));
    let next_row = |d: &mut DeploymentData| {
        pinned(d);
        d.plans[0].exit[0] = AssertData::Stores {
            view: left(),
            target: name(start(0, 1)),
        };
        the_piece(d).reindex.sig = row(0);
    };
    assert_eq!(with(next_row), failed(CAUSE_REINDEX_NEEDS, vec![0]));
}

#[test]
fn a_source_that_speaks_of_the_row_before_the_last_is_refused() {
    let before = |d: &mut DeploymentData| {
        let mut guards = row_guards();
        guards[2].linear.constant = -2;
        says(d, guards);
    };
    assert_eq!(with(before), failed(CAUSE_REINDEX_NEEDS, vec![0]));
}

/// A source with no guard over every value of an i32 word, under the shifted name: the substitution
/// is `u` itself, and nothing of the box or the guards needs a fact.
fn unguarded(d: &mut DeploymentData) {
    let wide = lin(1 << 32, vec![]);
    let output = &mut d.contracts[KERNEL as usize].outputs[0].view;
    output.guards.clear();
    output.bounds[0] = wide;
    d.plans[0].units[1].binding.outputs[0] = name(aff(-SHIFT - 1, vec![(1, D(0))]));
    let p = the_piece(d);
    p.reindex.sig[0] = lin(0, vec![(1, D(3))]);
    p.reindex.hints = hints(&[&[6], &[7], &[], &[], &[4], &[5], &[0], &[1]]);
}

#[test]
fn a_word_of_no_carried_fact_has_no_value_shown() {
    assert_eq!(with(unguarded), Ok(()));
    let no_fact = |d: &mut DeploymentData| {
        unguarded(d);
        the_piece(d).live = vec![at(0, 0)];
    };
    assert_eq!(with(no_fact), failed(CAUSE_GUARDS_NOT_LIVE, vec![0]));
}

#[test]
fn a_read_whose_name_is_not_one_word_is_not_lifted() {
    let twice = |k| sum(-1, vec![], vec![(k, word(STARTS, 0, 1))]);
    assert_eq!(named(twice(2), -1), failed(CAUSE_LIFT_FORM, vec![0]));
    let two = sum(
        -1,
        vec![],
        vec![(1, word(STARTS, 0, 1)), (1, word(STARTS, 0, 0))],
    );
    assert_eq!(named(two, -1), failed(CAUSE_LIFT_FORM, vec![0]));
    assert_eq!(
        named(aff(-1, vec![(1, D(0))]), -1),
        failed(CAUSE_LIFT_FORM, vec![0])
    );
    // Nothing else of the read may name the new coordinate.
    assert_eq!(
        viewed(|v| v.cells[0].offset.linear.terms.push((4, D(3)))),
        failed(CAUSE_LIFT_FORM, vec![0])
    );
}

#[test]
fn a_substitution_that_names_the_reads_own_coordinates_asks_for_no_lift() {
    // The refusal is the word reindex's, not the lift's.
    let own = |p: &mut PieceData| p.reindex.sig[0] = lin(0, vec![(1, D(0))]);
    assert_eq!(hinted(own), failed(CAUSE_WORDS_UNMATCHED, vec![0]));
}

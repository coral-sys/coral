//! Rule::Contract, the outputs (`check_outputs`): each refusal names what failed, and each way in
//! which a cell of an output may lie in a write (the write's form, other names, one run) takes what
//! it should and no byte more.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_devices::outputs::*;
use coral_spec::model::value::WordKindData;

/// The buffer that the kernel writes.
const OUT: BufferIx = BufferIx(1);
/// The live rows.
const LIVE: ParamIx = ParamIx(0);
/// The rows that the launch was captured at, and the elements of a row.
const ROWS: i64 = 16;
const WIDTH: i64 = 4096;

fn linear(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn number(n: i64) -> LinearData {
    linear(n, &[])
}

fn live() -> LinearData {
    linear(0, &[(1, VarData::Param(LIVE))])
}

fn affine(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// Two bytes at `first + 2 * WIDTH * row + 2 * element` of `buffer`.
fn cell(buffer: BufferIx, first: i64) -> CellData {
    let offset = affine(linear(
        first,
        &[(2 * WIDTH, VarData::Dim(0)), (2, VarData::Dim(2))],
    ));
    CellData {
        buffer,
        offset,
        width: 2,
    }
}

/// `[rows, 1, width]` elements of the kernel's buffer; `written`: as what the event writes.
fn view(rows: LinearData, width: LinearData, written: bool) -> ViewData {
    let cells = vec![cell(OUT, 0)];
    ViewData {
        rank: 3,
        bounds: vec![rows, number(1), width],
        guards: vec![],
        write_units: if written { cells.clone() } else { vec![] },
        cells,
        codec: 0,
        lane: number(0),
    }
}

/// `n - l >= 0`.
fn at_most(l: ParamIx, n: i64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: affine(linear(n, &[(-1, VarData::Param(l))])),
    }
}

/// Row `d0` is not row 3.
fn guard(sign: i64) -> AffineData {
    affine(linear(-3 * sign, &[(sign, VarData::Dim(0))]))
}

fn launch(device: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![0; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }
}

/// A kernel that writes `ROWS` rows and says that its live rows hold its result.
fn kernel() -> ContractData {
    let event = EventData {
        launches: vec![launch(0)],
        preds: vec![],
        reads: vec![],
        writes: vec![view(number(ROWS), number(WIDTH), true)],
        int_pre: vec![at_most(LIVE, ROWS)],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: affine(live()),
        inputs: vec![],
        body: vec![BodyNodeData {
            op: 0,
            args: vec![],
            len: affine(number(WIDTH)),
        }],
        outputs: vec![OutputData {
            view: view(live(), number(WIDTH), false),
            source: OperandData::Body(0),
            live: vec![],
            pin: None,
        }],
    }
}

fn device(kind: DeviceKindData) -> DeviceData {
    DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    }
}

/// The verdict on unit 0 of plan 1, which runs contract 1, on a GPU and a host; `ranges` are that
/// plan's parameters. Every other unit passes.
fn verdict_in(k: ContractData, ranges: &[(i64, i64)]) -> Result<(), Refusal> {
    let unit = |c: u64| UnitData {
        contract: ContractIx(c),
        binding: BindingData {
            body_nodes: vec![],
            item_group: affine(number(0)),
            item_index: affine(number(0)),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let plan = |units: Vec<UnitData>, ranges: &[(i64, i64)]| PlanData {
        units,
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: ranges.to_vec(),
            allocs: vec![],
            buffers: vec![],
        },
        captured: None,
        hints: vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let d = DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Device {
                backend: "hip:gfx90a".into(),
            }),
            device(DeviceKindData::Host),
        ],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: hist,
        },
        cert: vec![],
        contracts: vec![kernel(), k],
        plans: vec![
            plan(vec![unit(0)], &[(0, ROWS)]),
            plan(vec![unit(1)], ranges),
        ],
    };
    check_outputs(&d, &mut 0)
}

/// With at most `most` live rows.
fn verdict_at(k: ContractData, most: i64) -> Result<(), Refusal> {
    verdict_in(k, &[(0, most), (0, ROWS)])
}

/// In a plan whose range allows more live rows than the event writes, so that a fact has to bound
/// them.
fn verdict(k: ContractData) -> Result<(), Refusal> {
    verdict_at(k, ROWS + 1)
}

fn refused(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(1),
        unit: Some(UnitIx(0)),
        contract: Some(ContractIx(1)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Contract,
        cause,
        site,
        values,
    })
}

/// `kernel()` after `change`.
fn changed(change: impl Fn(&mut ContractData)) -> Result<(), Refusal> {
    let mut k = kernel();
    change(&mut k);
    verdict(k)
}

#[test]
fn a_kernel_s_live_rows_lie_in_what_it_writes() {
    assert_eq!(verdict(kernel()), Ok(()));
    assert_eq!(
        changed(|k| k.outputs[0].view.bounds[0] = number(ROWS)),
        Ok(()),
        "every row that it writes"
    );
    assert_eq!(
        changed(|k| k.events[0].writes[0].bounds[0] = live()),
        Ok(()),
        "a kernel that writes the live rows alone, with no fact needed"
    );
    assert_eq!(changed(|k| k.outputs.clear()), Ok(()), "no output");
}

#[test]
fn an_output_of_other_bytes_is_refused() {
    let other = refused(CAUSE_OUTPUT_CELLS, vec![0]);
    assert_eq!(
        changed(|k| k.outputs[0].view.cells[0] = cell(OUT, 2)),
        other,
        "two bytes further"
    );
    assert_eq!(
        changed(|k| k.outputs[0].view.cells[0] = cell(BufferIx(2), 0)),
        other,
        "the same places of another buffer"
    );
    assert_eq!(
        changed(|k| k.outputs[0].view.cells[0].width = 4),
        other,
        "wider cells"
    );
    assert_eq!(
        changed(|k| k.events[0].writes.clear()),
        other,
        "an event that writes nothing"
    );
    assert_eq!(
        changed(|k| k.events[0].writes[0].write_units.clear()),
        other,
        "a view with no write unit is only read"
    );
}

#[test]
fn an_output_that_reaches_further_than_the_write_is_refused() {
    let bound = |b: i64| refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, b]);
    assert_eq!(
        changed(|k| k.outputs[0].view.bounds[2] = number(WIDTH + 1)),
        bound(2),
        "one element more"
    );
    assert_eq!(
        changed(|k| k.outputs[0].view.bounds[0] = number(ROWS + 1)),
        bound(0),
        "one row more"
    );
    assert_eq!(
        changed(|k| k.outputs[0].view.bounds.swap(0, 2)),
        bound(0),
        "two bounds swapped"
    );
    assert_eq!(
        changed(|k| k.events[0].int_pre.clear()),
        bound(0),
        "nothing bounds the live rows"
    );
    assert_eq!(
        changed(|k| k.events[0].int_pre = vec![at_most(LIVE, ROWS + 1)]),
        bound(0),
        "a fact that allows one row more"
    );
    assert_eq!(
        changed(|k| k.events[0].int_pre = vec![at_most(ParamIx(1), ROWS)]),
        bound(0),
        "a fact about another number"
    );
}

#[test]
fn an_output_with_points_that_are_not_written_is_refused() {
    let guarded = |out: Vec<AffineData>, write: Vec<AffineData>| {
        changed(|k| {
            k.outputs[0].view.guards = out.clone();
            k.events[0].writes[0].guards = write.clone();
        })
    };
    assert_eq!(
        guarded(vec![guard(1)], vec![]),
        Ok(()),
        "an output of fewer points"
    );
    assert_eq!(
        guarded(vec![guard(-1), guard(1)], vec![guard(1)]),
        Ok(()),
        "the write's guard among the output's"
    );
    assert_eq!(
        guarded(vec![], vec![guard(1)]),
        refused(CAUSE_OUTPUT_GUARD, vec![0, 0, 0, 0]),
        "one guard fewer than the write"
    );
    assert_eq!(
        guarded(vec![guard(1)], vec![guard(1), guard(-1)]),
        refused(CAUSE_OUTPUT_GUARD, vec![0, 0, 0, 1]),
        "another guard"
    );
}

/// The plan's range bounds the live rows as well as a fact does, and a parameter that the plan does
/// not have is bounded by neither.
#[test]
fn the_range_of_the_plan_bounds_the_live_rows() {
    let mut k = kernel();
    k.events[0].int_pre.clear();
    assert_eq!(verdict_at(k.clone(), ROWS), Ok(()));
    assert_eq!(
        verdict_at(k.clone(), ROWS + 1),
        refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0])
    );
    k.outputs[0].view.bounds[0] = linear(0, &[(1, VarData::Param(ParamIx(7)))]);
    assert_eq!(
        verdict_at(k, ROWS),
        refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0])
    );
}

/// The output may lie in any event's write, and a fact at any event's start bounds the rows: it is
/// one of a parameter, which no event changes.
#[test]
fn any_event_may_write_the_output() {
    let two = |own: bool, other: bool| {
        changed(|k| {
            let mut first = k.events[0].clone();
            first.writes[0].write_units[0] = cell(BufferIx(3), 0);
            if !own {
                k.events[0].int_pre.clear();
            }
            if !other {
                first.int_pre.clear();
            }
            k.events.insert(0, first);
        })
    };
    assert_eq!(two(true, false), Ok(()));
    assert_eq!(
        two(false, true),
        Ok(()),
        "the first event's fact bounds the rows of the second"
    );
    assert_eq!(
        two(false, false),
        refused(CAUSE_OUTPUT_BOUND, vec![0, 1, 0, 0]),
        "nothing bounds them"
    );
}

/// No kind of contract is left out: work of a host that computes is asked like a kernel, and so is
/// a kind that nobody knows yet.
#[test]
fn work_of_a_host_that_computes_is_asked_too() {
    let host = |k: &mut ContractData| k.events[0].launches = vec![launch(1)];
    assert_eq!(changed(host), Ok(()));
    let far = |k: &mut ContractData| {
        host(k);
        k.outputs[0].view.cells[0] = cell(OUT, 2);
    };
    assert_eq!(changed(far), refused(CAUSE_OUTPUT_CELLS, vec![0]));
}

/// The statement says nothing of a contract whose start facts can never hold together, and the
/// check draws nothing from them: the parameter keeps its range in the plan, whatever the order of
/// the facts.
#[test]
fn nothing_is_drawn_from_facts_that_never_hold_together() {
    let both = |k: &mut ContractData| k.events[0].int_pre.extend([at_most(LIVE, -1), at_least(0)]);
    assert_eq!(changed(both), refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0]));
    let far = |k: &mut ContractData| {
        both(k);
        k.outputs[0].view.cells[0] = cell(OUT, 2);
    };
    assert_eq!(
        changed(far),
        refused(CAUSE_OUTPUT_CELLS, vec![0]),
        "other bytes"
    );
    let more = |k: &mut ContractData| {
        both(k);
        k.outputs[0].view.bounds[0] = number(ROWS + 1);
    };
    assert_eq!(
        changed(more),
        refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0]),
        "one row more"
    );

    // Two events, one row written: `<= 1` at the start of one and `>= 3` at the start of the other.
    for facts in [
        [at_most(LIVE, 1), at_least(3)],
        [at_least(3), at_most(LIVE, 1)],
    ] {
        let mut k = one(rows(number(1), 2, 8, 0), rows(live(), 2, 8, 0), vec![]);
        let other = EventData {
            writes: vec![],
            ..k.events[0].clone()
        };
        k.events.push(other);
        for (e, f) in k.events.iter_mut().zip(facts) {
            e.int_pre = vec![f];
        }
        assert_eq!(
            verdict_in(k, &[(1, 4)]),
            refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0])
        );
    }
}

// ---------------------------------------------------------------- Small views, for the ways that
// do not go by the write's form
fn dim(k: i64, d: u64) -> (i64, VarData) {
    (k, VarData::Dim(d))
}

/// `l >= n`.
fn at_least(n: i64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: affine(linear(-n, &[(1, VarData::Param(LIVE))])),
    }
}

fn sized(width: u64, first: i64, terms: &[(i64, VarData)]) -> CellData {
    CellData {
        buffer: OUT,
        offset: affine(linear(first, terms)),
        width,
    }
}

/// A view that stores what it names.
fn of(bounds: Vec<LinearData>, cells: Vec<CellData>) -> ViewData {
    let rank = bounds.len() as u64;
    ViewData {
        rank,
        bounds,
        guards: vec![],
        write_units: cells.clone(),
        cells,
        codec: 0,
        lane: number(0),
    }
}

/// `n` numbers of 4 bytes side by side, from byte `first` on.
fn block(n: LinearData, first: i64) -> ViewData {
    of(vec![n], vec![sized(4, first, &[dim(4, 0)])])
}

/// `n` rows of `count` such numbers, one row `stride` bytes after the other.
fn rows(n: LinearData, count: i64, stride: i64, first: i64) -> ViewData {
    of(
        vec![n, number(1), number(count)],
        vec![sized(4, first, &[dim(stride, 0), dim(4, 2)])],
    )
}

/// One event that writes `write`, and the output `out`.
fn one(write: ViewData, out: ViewData, facts: Vec<AssertData>) -> ContractData {
    let mut k = kernel();
    k.events[0].writes = vec![write];
    k.events[0].int_pre = facts;
    k.outputs[0].view = out;
    k
}

fn unseen() -> Result<(), Refusal> {
    refused(CAUSE_OUTPUT_CELLS, vec![0])
}

/// Rows without a gap lie in one block, if it is as long as the most rows that the plan and the
/// facts allow.
#[test]
fn rows_side_by_side_lie_in_one_block() {
    let logits = || rows(live(), 2, 8, 0);
    let asked = |write: ViewData, most: i64, facts: Vec<AssertData>| {
        verdict_in(one(write, logits(), facts), &[(1, most)])
    };
    assert_eq!(
        asked(block(number(2), 0), 1, vec![]),
        Ok(()),
        "one row, by the plan's range"
    );
    assert_eq!(
        asked(block(number(2), 0), 2, vec![at_most(LIVE, 1), at_least(1)]),
        Ok(()),
        "one row, by the facts"
    );
    assert_eq!(asked(block(number(4), 0), 2, vec![]), Ok(()), "two rows");
    assert_eq!(
        asked(block(linear(0, &[(2, VarData::Param(LIVE))]), 0), 3, vec![]),
        Ok(()),
        "as long as the live rows"
    );
    let pick = one(
        of(vec![number(1)], vec![sized(8, 0, &[dim(8, 0)])]),
        of(
            vec![live(), number(1), number(1)],
            vec![sized(8, 0, &[dim(8, 0), dim(8, 2)])],
        ),
        vec![],
    );
    assert_eq!(
        verdict_in(pick, &[(1, 1)]),
        Ok(()),
        "one number of eight bytes"
    );

    assert_eq!(
        asked(block(number(2), 0), 2, vec![]),
        unseen(),
        "row 1 is not written"
    );
    assert_eq!(
        asked(block(number(2), 0), 2, vec![at_most(LIVE, 2)]),
        unseen(),
        "a fact that allows row 1"
    );
    assert_eq!(
        asked(block(number(1), 0), 1, vec![]),
        unseen(),
        "one number short"
    );
    assert_eq!(
        asked(block(number(2), 4), 1, vec![]),
        unseen(),
        "one number later"
    );
    let mut other = block(number(2), 0);
    other.write_units[0].buffer = BufferIx(2);
    assert_eq!(asked(other, 1, vec![]), unseen(), "another buffer");
    let gap = of(vec![number(2)], vec![sized(4, 0, &[dim(8, 0)])]);
    assert_eq!(asked(gap, 1, vec![]), unseen(), "a gap after each number");
    let empty = of(vec![number(2)], vec![sized(0, 0, &[dim(0, 0)])]);
    assert_eq!(asked(empty, 1, vec![]), unseen(), "numbers of no bytes");
    let mut guarded = block(number(2), 0);
    guarded.guards = vec![guard(1)];
    assert_eq!(asked(guarded, 1, vec![]), unseen(), "a block with a guard");
    assert_eq!(
        verdict_in(
            one(block(number(2), 0), rows(live(), 2, 8, 1), vec![]),
            &[(1, 1)]
        ),
        unseen(),
        "an output one byte later"
    );
    assert_eq!(
        verdict_in(
            one(block(number(i64::MAX), 0), rows(number(1), 2, 8, 0), vec![]),
            &[(1, 1)]
        ),
        unseen(),
        "a block whose length passes an i64"
    );
    let mut steps = of(vec![number(2)], vec![sized(4, 0, &[])]);
    steps.cells[0].offset.linear.stride_terms = vec![(0, 0)];
    assert_eq!(
        verdict_in(one(block(number(8), 0), steps, vec![]), &[(1, 1)]),
        unseen(),
        "a step that a parameter gives"
    );
}

/// A write stores its units. A cell that the view names beside them is not written.
#[test]
fn a_cell_that_is_no_write_unit_is_not_written() {
    let mut write = of(
        vec![number(2)],
        vec![sized(4, 0, &[dim(4, 0)]), sized(4, 8, &[dim(4, 0)])],
    );
    write.write_units.truncate(1);
    let asked = |first: i64| {
        verdict_in(
            one(write.clone(), block(number(2), first), vec![]),
            &[(1, 1)],
        )
    };
    assert_eq!(asked(0), Ok(()));
    assert_eq!(asked(8), unseen());
}

/// Each cell of an output is asked, not the first alone.
#[test]
fn every_cell_of_the_output_is_asked() {
    let pair = |second: i64| {
        of(
            vec![number(2)],
            vec![sized(4, 0, &[dim(4, 0)]), sized(4, second, &[dim(4, 0)])],
        )
    };
    let asked = |second: i64| verdict_in(one(block(number(4), 0), pair(second), vec![]), &[(1, 1)]);
    assert_eq!(asked(8), Ok(()));
    assert_eq!(
        asked(12),
        unseen(),
        "the second cell ends one number after the block"
    );
}

/// An output of one point: no bound of it is read where it has none.
#[test]
fn an_output_without_coordinates_is_asked() {
    let out = |first: i64, terms: &[(i64, VarData)]| of(vec![], vec![sized(4, first, terms)]);
    assert_eq!(
        verdict_in(one(block(number(2), 0), out(4, &[]), vec![]), &[(1, 1)]),
        Ok(())
    );
    assert_eq!(
        verdict_in(one(block(number(2), 0), out(8, &[]), vec![]), &[(1, 1)]),
        unseen()
    );
    assert_eq!(
        verdict_in(
            one(rows(number(2), 2, 8, 0), out(0, &[dim(8, 0)]), vec![]),
            &[(1, 1)]
        ),
        unseen(),
        "a cell that reads a coordinate which its view does not have"
    );
}

/// `p + i64::MIN >= 0` holds for no `p`, and its end has no negative in an i64: it narrows nothing.
#[test]
fn a_fact_at_the_end_of_the_numbers_narrows_nothing() {
    let conclusion = affine(linear(i64::MIN, &[(1, VarData::Param(LIVE))]));
    let never = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    };
    let asked = |most: i64| {
        verdict_in(
            one(
                block(number(2), 0),
                rows(live(), 2, 8, 0),
                vec![never.clone()],
            ),
            &[(0, most)],
        )
    };
    assert_eq!(asked(1), Ok(()), "by the plan's range");
    assert_eq!(asked(2), unseen(), "nothing is drawn from it");
}

/// A bound that reads a parameter is compared over the parameter's range, on either side.
#[test]
fn one_row_lies_in_the_live_rows_where_there_is_one() {
    let asked = |least: i64| {
        verdict_in(
            one(rows(live(), 2, 8, 0), rows(number(1), 2, 8, 0), vec![]),
            &[(least, 3)],
        )
    };
    assert_eq!(asked(1), Ok(()));
    assert_eq!(asked(0), refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0]));
}

/// The quantizer of the FP8 blocks: `ROWS` rows of four codes in groups of two, and a scale a
/// group. An output names a code and the scale beside it, of which one write stores the code and
/// another the scale, under another coordinate. `row` and `next`: the steps between scales, by row
/// and by group.
fn quantizer(row: i64, next: i64, live_rows: &LinearData) -> ContractData {
    const ROWS: i64 = 3;
    let scales = BufferIx(2);
    let guards = || {
        vec![
            affine(linear(0, &[dim(1, 2), dim(-2, 3)])),
            affine(linear(1, &[dim(2, 3), dim(-1, 2)])),
        ]
    };
    let scale = |d: u64| CellData {
        buffer: scales,
        ..sized(4, 0, &[dim(4 * row, 0), dim(4 * next, d)])
    };
    let codes = |n: LinearData| {
        let code = sized(1, 0, &[dim(4, 0), dim(1, 2)]);
        let mut v = of(
            vec![n, number(1), number(4), number(2)],
            vec![code, scale(3)],
        );
        v.guards = guards();
        v.write_units.truncate(1);
        v
    };
    let groups = |n: LinearData| of(vec![n, number(1), number(2)], vec![scale(2)]);
    let mut k = one(
        codes(number(ROWS)),
        codes(live_rows.clone()),
        vec![at_most(LIVE, ROWS), at_least(0)],
    );
    k.events[0].writes.push(groups(number(ROWS)));
    let second = OutputData {
        view: groups(live_rows.clone()),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    };
    k.outputs.push(second);
    k
}

#[test]
fn a_scale_beside_a_code_is_found_under_another_name() {
    for (row, next) in [(2, 1), (1, 4)] {
        assert_eq!(
            verdict_in(quantizer(row, next, &live()), &[(0, 3)]),
            Ok(()),
            "steps {row} and {next}"
        );
        assert_eq!(
            verdict_in(quantizer(row, next, &number(4)), &[(0, 3)]),
            refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0]),
            "one row more than it writes"
        );
        let mut wider = quantizer(row, next, &live());
        wider.outputs[0].view.bounds[3] = number(3);
        wider.events[0].writes[0].bounds[3] = number(3);
        assert_eq!(
            verdict_in(wider, &[(0, 3)]),
            unseen(),
            "one group more than there are scales"
        );
        let mut steps = quantizer(row, next, &live());
        steps.outputs[0].view.cells[1].offset.linear.terms[1].0 += 4;
        assert_eq!(
            verdict_in(steps, &[(0, 3)]),
            unseen(),
            "other steps between the scales"
        );
    }
}

/// Where the write's point is not the output's, a bound that reads a coordinate is no bound to
/// compare by its text.
#[test]
fn a_bound_that_reads_a_coordinate_is_compared_at_one_point_alone() {
    let up_to = |d: u64| linear(0, &[dim(1, d)]);
    let line = |bounds: Vec<LinearData>| of(bounds, vec![sized(4, 0, &[dim(4, 1)])]);
    let asked = |write: ViewData, out: ViewData| verdict_in(one(write, out, vec![]), &[(1, 1)]);
    assert_eq!(
        asked(
            line(vec![number(3), up_to(0)]),
            line(vec![number(3), up_to(0)])
        ),
        Ok(()),
        "one form, one point"
    );
    assert_eq!(
        asked(
            line(vec![number(1), up_to(0)]),
            line(vec![number(3), up_to(0)])
        ),
        refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0]),
        "the write's own coordinate 0 is 0 alone, so it writes nothing"
    );
    let two =
        |bounds: Vec<LinearData>, d: u64| of(bounds, vec![sized(4, 0, &[dim(4, d), dim(8, 1)])]);
    assert_eq!(
        asked(
            two(vec![number(3), up_to(0)], 0),
            two(vec![number(3), up_to(0), number(1)], 2)
        ),
        unseen(),
        "the bound reads another coordinate of the output"
    );
}

/// A view whose rank is not its number of bounds has no point, so it writes nothing.
#[test]
fn a_write_with_another_rank_than_bounds_writes_nothing() {
    let mut write = rows(number(3), 2, 8, 0);
    write.rank = 2;
    let out = of(
        vec![number(3), number(1), number(2), number(2)],
        vec![sized(4, 0, &[dim(8, 0), dim(4, 2)])],
    );
    assert_eq!(verdict_in(one(write, out, vec![]), &[(1, 1)]), unseen());
}

/// `k` times number `index` of the words in `buffer`.
fn word(k: i64, buffer: u64, kind: WordKindData, index: LinearData) -> (i64, WordData) {
    (
        k,
        WordData {
            buffer: BufferIx(buffer),
            index,
            kind,
        },
    )
}

/// Rows that an index word picks pass by the write's form, and under other names. An output that
/// splits such a row is refused, though the write covers it.
#[test]
fn rows_that_a_word_picks() {
    let picked = |bounds: Vec<LinearData>, terms: &[(i64, VarData)], row: u64| {
        let mut c = sized(4, 0, terms);
        c.offset.words = vec![word(24, 5, WordKindData::U32, linear(0, &[dim(1, row)]))];
        of(bounds, vec![c])
    };
    let whole = || picked(vec![live(), number(1), number(6)], &[dim(4, 2)], 0);
    assert_eq!(verdict_in(one(whole(), whole(), vec![]), &[(0, 3)]), Ok(()));
    let last = picked(vec![number(6), live()], &[dim(4, 0)], 1);
    assert_eq!(
        verdict_in(one(whole(), last, vec![]), &[(0, 3)]),
        Ok(()),
        "the row's coordinate last"
    );
    let split = picked(
        vec![live(), number(1), number(3), number(2)],
        &[dim(4, 2), dim(12, 3)],
        0,
    );
    assert_eq!(verdict_in(one(whole(), split, vec![]), &[(0, 3)]), unseen());
}

/// The live requests, beside the live rows.
const REQUESTS: ParamIx = ParamIx(1);
/// The most rows and requests of the plan, and the numbers of one state.
const RUN_ROWS: i64 = 512;
const RUNS: i64 = 32;
const STATE: i64 = 6;
/// The word buffers that name the state's row before the step and after it.
const FROM: u64 = 5;
const TO: u64 = 6;

/// A kernel that takes runs of rows, as Qwen3.6's recurrent layers do for a prompt in chunks.
/// Request `r` leaves its state in row `to[r]` of the store. The write counts requests at its
/// coordinate 0. The output counts rows there and the requests at coordinate 3, and only the last
/// row of a run is one of its points. `width`: the bytes of a number.
fn runs(width: i64) -> ContractData {
    let requests = || linear(0, &[(1, VarData::Param(REQUESTS))]);
    let state = |row: u64| {
        let mut c = sized(width as u64, 0, &[dim(width, 2)]);
        c.offset.words = vec![word(
            width * STATE,
            TO,
            WordKindData::I32,
            linear(0, &[dim(1, row)]),
        )];
        c
    };
    let mut out = of(
        vec![live(), number(1), number(STATE), requests()],
        vec![state(3)],
    );
    out.write_units.clear();
    // starts[r + 1] <= t + 1
    let mut last = affine(linear(1, &[dim(1, 0)]));
    last.words = vec![word(-1, 7, WordKindData::I32, linear(1, &[dim(1, 3)]))];
    out.guards = vec![last];
    one(
        of(vec![requests(), number(1), number(STATE)], vec![state(0)]),
        out,
        vec![],
    )
}

/// The verdict on `runs(4)` after `change`.
fn runs_changed(change: impl Fn(&mut ContractData)) -> Result<(), Refusal> {
    let mut k = runs(4);
    change(&mut k);
    verdict_in(k, &[(1, RUN_ROWS), (1, RUNS)])
}

fn out_word(k: &mut ContractData) -> &mut (i64, WordData) {
    &mut k.outputs[0].view.cells[0].offset.words[0]
}

fn write_word(k: &mut ContractData) -> &mut (i64, WordData) {
    &mut k.events[0].writes[0].write_units[0].offset.words[0]
}

/// The convolution's state has numbers of 2 bytes, that of the gated delta rule numbers of 4.
#[test]
fn a_state_in_the_row_that_a_word_names_is_found_under_another_name() {
    for width in [2, 4] {
        assert_eq!(
            verdict_in(runs(width), &[(1, RUN_ROWS), (1, RUNS)]),
            Ok(()),
            "numbers of {width} bytes"
        );
        assert_eq!(
            verdict_in(runs(width), &[(0, RUN_ROWS), (0, RUNS)]),
            Ok(()),
            "no row need be live"
        );
    }
}

/// What is wrong, and the change that makes it so.
type Fault = (&'static str, fn(&mut ContractData));

/// One fault each: the output's word is another number than the write's.
#[test]
fn a_state_in_another_row_is_refused() {
    let faults: [Fault; 12] = [
        ("to[r + 1] for to[r]", |k| out_word(k).1.index.constant = 1),
        ("from for to", |k| out_word(k).1.buffer = BufferIx(FROM)),
        ("a word of another kind", |k| {
            out_word(k).1.kind = WordKindData::U32
        }),
        ("rows twice as far apart", |k| out_word(k).0 *= 2),
        ("every second word", |k| out_word(k).1.index.terms[0].0 = 2),
        ("the row counted as a request", |k| {
            out_word(k).1.index.terms[0].1 = VarData::Dim(0)
        }),
        ("the write's word at the number's coordinate", |k| {
            write_word(k).1.index.terms[0].1 = VarData::Dim(2)
        }),
        ("the write's word at the coordinate of one value", |k| {
            write_word(k).1.index.terms[0].1 = VarData::Dim(1)
        }),
        ("a word more", |k| {
            let more = out_word(k).clone();
            k.outputs[0].view.cells[0].offset.words.push(more);
        }),
        ("no word", |k| {
            k.outputs[0].view.cells[0].offset.words.clear()
        }),
        ("another number of the state", |k| {
            k.outputs[0].view.cells[0].offset.linear.constant = 4
        }),
        ("the store's neighbour", |k| {
            k.outputs[0].view.cells[0].buffer = BufferIx(2)
        }),
    ];
    for (name, change) in faults {
        assert_eq!(runs_changed(change), unseen(), "{name}");
    }
}

/// The write has to have a point for each request and each number that the output has.
#[test]
fn a_state_that_is_not_written_whole_is_refused() {
    let faults: [Fault; 5] = [
        ("one request alone is written", |k| {
            k.events[0].writes[0].bounds[0] = number(1)
        }),
        ("one request fewer is written", |k| {
            k.events[0].writes[0].bounds[0].constant = -1
        }),
        ("as many requests as live rows are put out", |k| {
            k.outputs[0].view.bounds[3] = live()
        }),
        ("one number fewer is written", |k| {
            k.events[0].writes[0].bounds[2] = number(STATE - 1)
        }),
        ("the write has a guard", |k| {
            k.events[0].writes[0].guards = vec![guard(1)]
        }),
    ];
    for (name, change) in faults {
        assert_eq!(runs_changed(change), unseen(), "{name}");
    }
    assert_eq!(
        runs_changed(|k| k.events[0].writes[0].bounds[0] = number(RUNS)),
        Ok(()),
        "all requests that the plan may have are written"
    );
}

/// An index with a stride term, or a coordinate divided, is not compared under other names. One
/// with several terms is, in any order.
#[test]
fn the_index_of_a_word_is_a_sum_of_steps() {
    let both = |term: (i64, VarData)| {
        runs_changed(|k| {
            out_word(k).1.index.terms.push(term.clone());
            write_word(k).1.index.terms.push(term.clone());
        })
    };
    assert_eq!(both((1, VarData::ItemDiv(2))), unseen(), "an item divided");
    assert_eq!(
        both((1, VarData::ItemMod(2))),
        unseen(),
        "what is left of it"
    );
    let stride = |k: &mut ContractData| {
        out_word(k).1.index.stride_terms = vec![(3, 0)];
        write_word(k).1.index.stride_terms = vec![(0, 0)];
    };
    assert_eq!(
        runs_changed(stride),
        unseen(),
        "a step that a parameter gives"
    );
    let p = || (8, VarData::Param(REQUESTS));
    let turned = |k: &mut ContractData| {
        out_word(k).1.index.terms.insert(0, p());
        write_word(k).1.index.terms.push(p());
    };
    assert_eq!(
        runs_changed(turned),
        Ok(()),
        "a parameter's term in another place"
    );
}

/// Two words: each has to be the write's at its own coordinate, and the two share the names.
#[test]
fn every_word_of_a_cell_is_asked() {
    let two = |second: u64| {
        runs_changed(|k| {
            let mut w = write_word(k).clone();
            w.1.buffer = BufferIx(8);
            k.events[0].writes[0].write_units[0].offset.words.push(w);
            let mut o = out_word(k).clone();
            o.1.buffer = BufferIx(8);
            o.1.index.terms[0].1 = VarData::Dim(second);
            k.outputs[0].view.cells[0].offset.words.push(o);
        })
    };
    assert_eq!(two(3), Ok(()));
    assert_eq!(
        two(1),
        unseen(),
        "the second word of another request than the first"
    );
}

/// The word buffer that says where each request's rows start, and the most rows a request has in a
/// step over proposed tokens.
const STARTS: u64 = 7;
const STEP: i64 = 4;

/// `constant + sum of terms + sum of k * starts[d + next]`, for each `(k, next)` of `starts` and
/// the requests' coordinate `d`.
fn by_starts(constant: i64, terms: &[(i64, VarData)], d: u64, starts: &[(i64, i64)]) -> AffineData {
    let mut a = affine(linear(constant, terms));
    a.words = starts
        .iter()
        .map(|(k, next)| word(*k, STARTS, WordKindData::I32, linear(*next, &[dim(1, d)])))
        .collect();
    a
}

/// A kernel that keeps the state after every row of a run, as Qwen3.6's recurrent layers do over
/// proposed tokens. Request `r` leaves the state after its row `j` in row `to[4 r + j]` of the
/// store, if it has a row `j`. The four writes count requests at coordinate 0. Output `j` counts
/// rows there and requests at coordinate 3, and its one point of a request is row `starts[r] + j`.
/// `width`: the bytes of a number.
fn states_per_row(width: i64) -> ContractData {
    let requests = || linear(0, &[(1, VarData::Param(REQUESTS))]);
    let state = |j: i64, d: u64| {
        let mut c = sized(width as u64, 0, &[dim(width, 2)]);
        c.offset.words = vec![word(
            width * STATE,
            TO,
            WordKindData::I32,
            linear(j, &[dim(STEP, d)]),
        )];
        c
    };
    let write = |j: i64| {
        let mut w = of(
            vec![requests(), number(1), number(STATE)],
            vec![state(j, 0)],
        );
        w.guards = vec![by_starts(-j - 1, &[], 0, &[(1, 1), (-1, 0)])];
        w
    };
    let out = |j: i64| {
        let mut o = of(
            vec![live(), number(1), number(STATE), requests()],
            vec![state(j, 3)],
        );
        o.write_units.clear();
        o.guards = vec![
            by_starts(-j, &[dim(1, 0)], 3, &[(-1, 0)]),
            by_starts(j, &[dim(-1, 0)], 3, &[(1, 0)]),
            by_starts(0, &[dim(1, 0)], 3, &[(-1, 0)]),
            by_starts(-1, &[dim(-1, 0)], 3, &[(1, 1)]),
        ];
        o
    };
    let mut k = one(write(0), out(0), vec![]);
    k.events[0].writes.extend((1..STEP).map(write));
    let more = (1..STEP).map(|j| OutputData {
        view: out(j),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    });
    k.outputs.extend(more);
    k
}

/// The verdict on `states_per_row(4)` after `change`.
fn states_per_row_changed(change: impl Fn(&mut ContractData)) -> Result<(), Refusal> {
    let mut k = states_per_row(4);
    change(&mut k);
    verdict_in(k, &[(1, RUN_ROWS), (1, RUNS)])
}

/// The guard of write `j`.
fn write_guard(k: &mut ContractData, j: usize) -> &mut AffineData {
    &mut k.events[0].writes[j].guards[0]
}

/// The refusal of output `j`.
fn unseen_at(j: i64) -> Result<(), Refusal> {
    refused(CAUSE_OUTPUT_CELLS, vec![j])
}

/// The write asks that the request has a row `j`. The output says it by two guards: its row is
/// `starts[r] + j`, and the run ends after it.
#[test]
fn a_state_after_each_row_is_written_where_the_request_has_the_row() {
    for width in [2, 4] {
        assert_eq!(
            verdict_in(states_per_row(width), &[(1, RUN_ROWS), (1, RUNS)]),
            Ok(()),
            "numbers of {width} bytes"
        );
        assert_eq!(
            verdict_in(states_per_row(width), &[(0, RUN_ROWS), (0, RUNS)]),
            Ok(()),
            "no row need be live"
        );
    }
}

/// How the guards are written down says nothing: the words of the write's guard and the output's
/// guards stand in any order.
#[test]
fn the_guards_of_a_state_stand_in_any_order() {
    let turned = states_per_row_changed(|k| (0..4).for_each(|j| write_guard(k, j).words.reverse()));
    assert_eq!(turned, Ok(()), "the words of the write's guard");
    let turned =
        states_per_row_changed(|k| k.outputs.iter_mut().for_each(|o| o.view.guards.reverse()));
    assert_eq!(turned, Ok(()), "the output's guards");
}

/// A guard of the write that is one of the output's under another name follows from it alone.
#[test]
fn a_guard_that_the_output_has_under_another_name() {
    // starts[r + 1] - starts[r] >= 1, read by the write at coordinate 0 and by the output at
    // coordinate 3.
    let some = |d: u64| by_starts(-1, &[], d, &[(1, 1), (-1, 0)]);
    let asked = |d: u64| {
        runs_changed(|k| {
            k.events[0].writes[0].guards = vec![some(0)];
            k.outputs[0].view.guards.push(some(d));
        })
    };
    assert_eq!(asked(3), Ok(()));
    assert_eq!(asked(0), unseen(), "a fact about another request");
}

/// The sum of one guard of the output with itself is a sum of two, and it holds: twice what is 0 or
/// more. Its words stand twice, and are not added.
#[test]
fn a_guard_of_the_output_taken_twice() {
    let once = [(1, 1), (-1, 0)];
    let asked = |constant: i64, words: &[(i64, i64)]| {
        runs_changed(|k| {
            k.events[0].writes[0].guards = vec![by_starts(constant, &[], 0, words)];
            k.outputs[0].view.guards = vec![by_starts(-1, &[], 3, &once)];
        })
    };
    assert_eq!(asked(-2, &[once, once].concat()), Ok(()));
    assert_eq!(
        asked(-1, &[once, once].concat()),
        unseen(),
        "a constant that is not the two added, though it holds"
    );
    assert_eq!(asked(-3, &[once, once].concat()), unseen(), "one row more");
    assert_eq!(
        asked(-2, &[(2, 1), (-2, 0)]),
        unseen(),
        "the same number, its words written as one each"
    );
    assert_eq!(
        asked(-3, &[once, once, once].concat()),
        unseen(),
        "three times"
    );
}

/// What is wrong, the first output that is refused for it, and the change that makes it so.
type GuardFault = (&'static str, i64, fn(&mut ContractData));

/// One fault each: a guard of a write that the output's guards do not give.
#[test]
fn a_guard_that_does_not_follow_is_refused() {
    let faults: [GuardFault; 13] = [
        ("the guard of row j + 1 at output j", 1, |k| {
            write_guard(k, 1).linear.constant -= 1
        }),
        ("the guard over starts[r + 2]", 0, |k| {
            write_guard(k, 0).words[0].1.index.constant = 2
        }),
        ("a guard with a word of another buffer", 2, |k| {
            write_guard(k, 2).words[1].1.buffer = BufferIx(FROM)
        }),
        ("a guard with a word of another kind", 2, |k| {
            write_guard(k, 2).words[1].1.kind = WordKindData::U32
        }),
        ("a guard more, which does not follow", 3, |k| {
            let more = by_starts(-STEP - 1, &[], 0, &[(1, 1), (-1, 0)]);
            k.events[0].writes[3].guards.push(more);
        }),
        ("the same guard first, before the right one", 3, |k| {
            let more = by_starts(-STEP - 1, &[], 0, &[(1, 1), (-1, 0)]);
            k.events[0].writes[3].guards.insert(0, more);
        }),
        (
            "the output does not say that the run ends behind its row",
            1,
            |k| {
                k.outputs[1].view.guards.remove(3);
            },
        ),
        (
            "the output does not say that its row is j or later",
            1,
            |k| {
                k.outputs[1].view.guards.remove(0);
            },
        ),
        ("the start taken twice", 0, |k| {
            write_guard(k, 0).words[1].0 = -2
        }),
        ("a word less", 0, |k| {
            write_guard(k, 0).words.pop();
        }),
        ("a word more", 0, |k| {
            let more = write_guard(k, 0).words[0].clone();
            write_guard(k, 0).words.push(more);
        }),
        ("a coordinate that the cell gives no name", 0, |k| {
            write_guard(k, 0).linear.terms.push(dim(1, 1));
            k.outputs[0].view.guards[3].linear.terms.push(dim(1, 1));
        }),
        ("the guard of the number for that of the request", 0, |k| {
            write_guard(k, 0)
                .words
                .iter_mut()
                .for_each(|w| w.1.index.terms[0].1 = VarData::Dim(2));
        }),
    ];
    for (name, at, change) in faults {
        assert_eq!(states_per_row_changed(change), unseen_at(at), "{name}");
    }
}

/// The sum is over whole numbers as they are: a constant past the end of an i64, a stride term or
/// an item divided gives none.
#[test]
fn guards_whose_sum_is_not_a_number_are_not_added() {
    let far = states_per_row_changed(|k| {
        write_guard(k, 0).linear.constant = i64::MAX;
        k.outputs[0].view.guards[0].linear.constant = i64::MIN;
        k.outputs[0].view.guards[2].linear.constant = i64::MIN;
    });
    assert_eq!(far, unseen_at(0), "i64::MIN and -1 do not wrap round");
    let stride =
        states_per_row_changed(|k| k.outputs[0].view.guards[3].linear.stride_terms = vec![(0, 0)]);
    assert_eq!(stride, unseen_at(0), "a step that a parameter gives");
    let divided = states_per_row_changed(|k| {
        write_guard(k, 0)
            .linear
            .terms
            .push((1, VarData::ItemDiv(2)));
        k.outputs[0].view.guards[3]
            .linear
            .terms
            .push((1, VarData::ItemDiv(2)));
    });
    assert_eq!(divided, unseen_at(0), "an item divided");
}

/// Rows of which each begins where the one before it ends fill one run, whatever the output calls
/// its bytes.
#[test]
fn rows_without_a_gap_fill_one_run() {
    let block_of = |n: i64| block(number(n), 0);
    let asked = |write: ViewData, out: ViewData, most: i64| {
        verdict_in(one(write, out, vec![]), &[(1, most)])
    };
    assert_eq!(
        asked(rows(live(), 2, 8, 0), block_of(2), 1),
        Ok(()),
        "one row, put out as one block"
    );
    assert_eq!(
        asked(rows(number(2), 2, 8, 0), block_of(4), 1),
        Ok(()),
        "two rows"
    );
    let flat = of(
        vec![number(1), number(2)],
        vec![sized(4, 0, &[dim(8, 0), dim(4, 1)])],
    );
    assert_eq!(
        asked(flat, block_of(2), 1),
        Ok(()),
        "a row at two coordinates"
    );
    let swapped = || {
        of(
            vec![number(2), number(1), number(2)],
            vec![sized(4, 0, &[dim(4, 2), dim(8, 0)])],
        )
    };
    assert_eq!(
        asked(swapped(), block_of(4), 1),
        Ok(()),
        "the number's term before the row's"
    );
    let long = || of(vec![number(2)], vec![sized(8, 0, &[dim(8, 0)])]);
    assert_eq!(
        asked(rows(number(2), 2, 8, 0), long(), 1),
        Ok(()),
        "numbers of 8 bytes, each written as two words of 4"
    );

    assert_eq!(
        asked(rows(number(2), 2, 8, 0), block_of(5), 1),
        unseen(),
        "one number more than two rows"
    );
    assert_eq!(
        asked(rows(number(2), 2, 12, 0), block_of(4), 1),
        unseen(),
        "rows with a gap"
    );
    assert_eq!(
        asked(rows(number(2), 2, 4, 0), block_of(4), 1),
        unseen(),
        "rows that lie on each other"
    );
    assert_eq!(
        asked(rows(live(), 2, 8, 0), block_of(4), 2),
        unseen(),
        "a second row that may not be there"
    );
    let none = of(
        vec![number(2), number(0), number(2)],
        vec![sized(4, 0, &[dim(8, 0), dim(4, 2)])],
    );
    assert_eq!(
        asked(none, block_of(4), 1),
        unseen(),
        "a coordinate without a value, so nothing is written"
    );
    let twice = of(vec![number(2)], vec![sized(4, 0, &[dim(8, 0), dim(4, 0)])]);
    assert_eq!(
        asked(twice, block_of(4), 1),
        unseen(),
        "one coordinate that counts the rows and the numbers"
    );
    let mut other = rows(number(2), 2, 8, 0);
    other.write_units[0].buffer = BufferIx(2);
    assert_eq!(asked(other, block_of(4), 1), unseen(), "another buffer");
}

/// The order of an offset's terms says nothing of the place.
#[test]
fn the_terms_of_an_offset_stand_in_any_order() {
    let rows_with_a_gap = |terms: &[(i64, VarData)]| {
        of(
            vec![number(2), number(1), number(2)],
            vec![sized(4, 0, terms)],
        )
    };
    let asked = |write: &[(i64, VarData)], out: &[(i64, VarData)]| {
        verdict_in(
            one(rows_with_a_gap(write), rows_with_a_gap(out), vec![]),
            &[(1, 1)],
        )
    };
    assert_eq!(
        asked(&[dim(12, 0), dim(4, 2)], &[dim(4, 2), dim(12, 0)]),
        Ok(())
    );
    assert_eq!(
        asked(&[dim(4, 2), dim(12, 0)], &[dim(12, 0), dim(4, 2)]),
        Ok(())
    );
    let p = (4, VarData::Param(LIVE));
    assert_eq!(
        asked(
            &[dim(12, 0), dim(4, 2), p.clone()],
            &[p.clone(), dim(4, 2), dim(12, 0)]
        ),
        Ok(()),
        "a parameter's too"
    );
    assert_eq!(
        asked(&[dim(12, 0), dim(4, 2)], &[dim(4, 0), dim(12, 2)]),
        Ok(()),
        "both coordinates have two values"
    );
    assert_eq!(
        asked(&[dim(12, 0), dim(4, 2)], &[dim(8, 0), dim(4, 2)]),
        unseen(),
        "another step"
    );
    assert_eq!(
        asked(&[dim(12, 0), dim(4, 2)], &[dim(12, 0), p]),
        unseen(),
        "a parameter for a coordinate"
    );
    assert_eq!(
        asked(&[dim(12, 0), dim(4, 2)], &[dim(12, 0), dim(4, 0)]),
        Ok(()),
        "a diagonal of what is written"
    );
    assert_eq!(
        asked(&[dim(12, 0), dim(4, 0)], &[dim(12, 0), dim(4, 2)]),
        unseen(),
        "only the diagonal is written"
    );
}

/// The views of contracts that a kernel can keep and that pass: each by its name, what is written,
/// what is put out, and the range of the live rows.
fn right_contracts_that_pass() -> Vec<(&'static str, ViewData, ViewData, (i64, i64))> {
    let grid = |bounds: &[i64], width: u64, terms: &[(i64, VarData)]| {
        of(
            bounds.iter().map(|n| number(*n)).collect(),
            vec![sized(width, 0, terms)],
        )
    };
    let one_a_row = |n: LinearData| {
        of(
            vec![n, number(1), number(1)],
            vec![sized(8, 0, &[dim(8, 0), dim(8, 2)])],
        )
    };
    let long = |n: LinearData| of(vec![n], vec![sized(8, 0, &[dim(8, 0)])]);
    let two_rows = || rows(number(2), 2, 8, 0);
    let cube = || grid(&[2, 3, 4], 4, &[dim(48, 0), dim(16, 1), dim(4, 2)]);
    let p = || (96, VarData::Param(LIVE));
    let far = |bounds: &[i64], terms: &[(i64, VarData)]| grid(bounds, 4, &[&[p()], terms].concat());
    vec![
        (
            "one live row, put out as one block",
            rows(live(), 2, 8, 0),
            block(number(2), 0),
            (1, 1),
        ),
        (
            "two rows, put out as one block",
            two_rows(),
            block(number(4), 0),
            (1, 1),
        ),
        (
            "a row at two coordinates",
            grid(&[1, 2], 4, &[dim(8, 0), dim(4, 1)]),
            block(number(2), 0),
            (1, 1),
        ),
        ("rows as they are written", two_rows(), two_rows(), (1, 1)),
        (
            "rows, written as one block",
            block(number(4), 0),
            two_rows(),
            (1, 1),
        ),
        (
            "numbers of 8 bytes written as two words of 4",
            two_rows(),
            long(number(2)),
            (1, 1),
        ),
        (
            "the same, written as one block",
            block(number(4), 0),
            long(number(2)),
            (1, 1),
        ),
        (
            "one number a row, put out as a block of the live rows",
            one_a_row(live()),
            long(live()),
            (1, 3),
        ),
        (
            "one row of one number",
            one_a_row(live()),
            long(number(1)),
            (1, 1),
        ),
        (
            "two rows of one number",
            one_a_row(number(2)),
            long(number(2)),
            (1, 3),
        ),
        (
            "one number a row, put out so",
            one_a_row(live()),
            one_a_row(live()),
            (1, 3),
        ),
        (
            "rows, heads and numbers, put out as one block",
            cube(),
            block(number(24), 0),
            (1, 3),
        ),
        (
            "the same, put out as two rows of 12",
            cube(),
            grid(&[2, 12], 4, &[dim(48, 0), dim(4, 1)]),
            (1, 3),
        ),
        (
            "rows from a place that a parameter gives",
            far(&[2, 1, 2], &[dim(8, 0), dim(4, 2)]),
            far(&[4], &[dim(4, 0)]),
            (1, 3),
        ),
        (
            "rows with a gap, as they are written",
            rows(live(), 2, 12, 0),
            rows(live(), 2, 12, 0),
            (0, 3),
        ),
    ]
}

/// Every order of `0..n`.
fn orders(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![vec![]];
    }
    let less = orders(n - 1);
    let with = |at: usize, o: &Vec<usize>| [&o[..at], &[n - 1], &o[at..]].concat();
    less.iter()
        .flat_map(|o| (0..n).map(move |at| with(at, o)))
        .collect()
}

/// `v` with its coordinate `i` as number `dims[i]`, in every order of the coordinates, and each
/// time its offsets' terms in every order.
fn turned(v: &ViewData) -> Vec<ViewData> {
    let one = |dims: &Vec<usize>, terms: &Vec<usize>| {
        let mut t = v.clone();
        for (i, b) in v.bounds.iter().enumerate() {
            t.bounds[dims[i]] = b.clone();
        }
        for c in t.cells.iter_mut().chain(&mut t.write_units) {
            let was = c.offset.linear.terms.clone();
            c.offset.linear.terms = terms.iter().map(|i| was[*i].clone()).collect();
            for (_, x) in &mut c.offset.linear.terms {
                if let VarData::Dim(e) = x {
                    *e = dims[*e as usize] as u64;
                }
            }
        }
        t
    };
    let terms = orders(v.cells[0].offset.linear.terms.len());
    orders(v.bounds.len())
        .iter()
        .flat_map(|d| terms.iter().map(|t| one(d, t)).collect::<Vec<_>>())
        .collect()
}

/// The order of the coordinates and of the terms says nothing of the bytes: each contract passes in
/// every order of the write's and of the output's.
#[test]
fn right_contracts_pass_in_every_order() {
    let mut asked = 0;
    for (name, write, out, range) in right_contracts_that_pass() {
        for w in turned(&write) {
            for o in turned(&out) {
                let r = verdict_in(one(w.clone(), o.clone(), vec![]), &[range]);
                let terms = |v: &ViewData| {
                    v.cells[0]
                        .offset
                        .linear
                        .terms
                        .iter()
                        .map(|(k, x)| (*k, matches!(x, VarData::Dim(_))))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    r,
                    Ok(()),
                    "{name}: written {:?}, put out {:?}",
                    terms(&w),
                    terms(&o)
                );
                asked += 1;
            }
        }
    }
    println!("{asked} contracts");
}

/// Contracts that a kernel can keep and that the check refuses all the same. No served contract is
/// one of them. The day one passes, its line here and in the head of `outputs.rs` goes.
#[test]
fn right_contracts_that_are_refused() {
    let written = ParamIx(1);
    let all = |k: i64| linear(0, &[(k, VarData::Param(written))]);
    let conclusion = affine(linear(
        0,
        &[(1, VarData::Param(written)), (-1, VarData::Param(LIVE))],
    ));
    let below = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    };
    let both = [(0, 4), (0, 4)];
    assert_eq!(
        verdict_in(
            one(
                rows(all(1), 2, 8, 0),
                rows(live(), 2, 8, 0),
                vec![below.clone()]
            ),
            &both
        ),
        refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0]),
        "the live rows are at most the written ones, by a fact about the two"
    );
    assert_eq!(
        verdict_in(
            one(block(all(2), 0), rows(live(), 2, 8, 0), vec![below]),
            &both
        ),
        unseen(),
        "the same, written as one block"
    );
    let mut always = rows(number(2), 2, 8, 0);
    always.guards = vec![affine(linear(0, &[dim(1, 0)]))];
    assert_eq!(
        verdict_in(one(always, rows(number(2), 2, 8, 0), vec![]), &[(1, 1)]),
        refused(CAUSE_OUTPUT_GUARD, vec![0, 0, 0, 0]),
        "a guard that always holds"
    );
    let mut halves = one(rows(number(1), 2, 8, 0), rows(number(2), 2, 8, 0), vec![]);
    halves.events[0].writes.push(rows(number(1), 2, 8, 8));
    assert_eq!(
        verdict_in(halves, &[(1, 1)]),
        refused(CAUSE_OUTPUT_BOUND, vec![0, 0, 0, 0]),
        "two rows, each by a write of its own"
    );
    let cell = || vec![sized(4, 0, &[dim(8, 0), dim(4, 1)])];
    let more = of(vec![live(), number(2), live()], cell());
    assert_eq!(
        verdict_in(
            one(more, of(vec![live(), number(2)], cell()), vec![]),
            &[(0, 2)]
        ),
        unseen(),
        "a coordinate more, which has no value only where there is no row"
    );
}

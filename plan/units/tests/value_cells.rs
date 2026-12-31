//! Rule::Contract, the cells of values: where a code and a scale may share a byte, the refusal
//! names the plan, the unit and its contract, whether it is an input, an output or a stored fact,
//! and the two cells.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::value_cells::*;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// Eight codes from byte `codes` of buffer 0 on; with `scale`, one scale of 4 bytes for all of them
/// at that byte.
fn view(codes: i64, scale: Option<i64>) -> ViewData {
    let cell = |offset, width| CellData {
        buffer: BufferIx(0),
        offset: aff(offset),
        width,
    };
    let code = || cell(lin(codes, vec![(1, VarData::Dim(2))]), 1);
    ViewData {
        rank: 3,
        bounds: vec![lin(1, vec![]), lin(1, vec![]), lin(8, vec![])],
        guards: vec![],
        cells: std::iter::once(code())
            .chain(scale.map(|at| cell(lin(at, vec![]), 4)))
            .collect(),
        write_units: vec![code()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn target() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(lin(0, vec![])),
        index: aff(lin(0, vec![])),
        element: aff(lin(0, vec![(1, VarData::Dim(2))])),
        pin: None,
    }
}

fn contract(inputs: Vec<ViewData>, outputs: Vec<ViewData>) -> ContractData {
    let port = |view| PortData {
        view,
        members: aff(lin(1, vec![])),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = |view| OutputData {
        view,
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    };
    ContractData {
        events: vec![],
        items: aff(lin(1, vec![])),
        inputs: inputs.into_iter().map(port).collect(),
        body: vec![],
        outputs: outputs.into_iter().map(output).collect(),
    }
}

/// The verdict on two plans with one buffer of 64 bytes. Plan 0 has a unit without values; unit 1
/// of plan 1 has these inputs and outputs, and plan 1 these facts on entry and on exit.
fn verdict(values: [Vec<ViewData>; 4]) -> Result<(), Refusal> {
    let [inputs, outputs, entry, exit] = values;
    let unit = |contract| UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(lin(0, vec![])),
            item_index: aff(lin(0, vec![])),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let facts = |views: Vec<ViewData>| {
        views
            .into_iter()
            .map(|view| AssertData::Stores {
                view,
                target: target(),
            })
            .collect()
    };
    let plan = |units, entry, exit| PlanData {
        units,
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![AllocData {
                device: 0,
                tiles: vec![lin(64, vec![])],
            }],
            buffers: vec![BufferData {
                alloc: 0,
                first: 0,
                count: 1,
            }],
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
        devices: vec![],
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
        contracts: vec![contract(vec![], vec![]), contract(inputs, outputs)],
        plans: vec![
            plan(vec![unit(0)], vec![], vec![]),
            plan(vec![unit(0), unit(1)], facts(entry), facts(exit)),
        ],
    };
    check_value_cells(&d, &mut 0)
}

/// The site of plan 1's unit 1.
fn unit() -> Site {
    Site {
        plan: Some(1),
        unit: Some(UnitIx(1)),
        contract: Some(ContractIx(1)),
        ..Site::none()
    }
}

#[test]
fn a_scale_on_a_code_is_refused_by_its_place() {
    let good = || view(0, Some(8));
    // The scale's last byte is the first code's, and its first byte the last code's.
    for bad in [view(3, Some(0)), view(0, Some(7)), view(0, Some(0))] {
        let refused = |site: Site, values: Vec<i64>| {
            Err(Refusal::Failed {
                rule: Rule::Contract,
                cause: CAUSE_CELLS_MEET,
                site,
                values,
            })
        };
        let plan = || Site {
            plan: Some(1),
            ..Site::none()
        };
        let two = |v: &ViewData| vec![view(0, None), v.clone()];
        assert_eq!(
            verdict([two(&bad), vec![], vec![], vec![]]),
            refused(unit(), vec![0, 1, 0, 1]),
            "an input"
        );
        assert_eq!(
            verdict([vec![], vec![bad.clone()], vec![], vec![]]),
            refused(unit(), vec![1, 0, 0, 1]),
            "an output"
        );
        assert_eq!(
            verdict([vec![], vec![], two(&bad), vec![]]),
            refused(plan(), vec![2, 1, 0, 1]),
            "on entry"
        );
        assert_eq!(
            verdict([vec![], vec![], vec![], two(&bad)]),
            refused(plan(), vec![3, 1, 0, 1]),
            "on exit"
        );
    }
    assert_eq!(
        verdict([vec![good()], vec![good()], vec![good()], vec![good()]]),
        Ok(())
    );
}

#[test]
fn a_scale_on_another_output_is_refused() {
    let refused = |values: Vec<i64>| {
        Err(Refusal::Failed {
            rule: Rule::Contract,
            cause: CAUSE_OUTPUTS_MEET,
            site: unit(),
            values,
        })
    };
    let outputs = |views| verdict([vec![], views, vec![], vec![]]);
    // The second output's scale on the first one's codes, and the first one's scale on the third
    // one's codes.
    assert_eq!(
        outputs(vec![view(0, None), view(16, Some(4))]),
        refused(vec![0, 1, 0, 1])
    );
    assert_eq!(
        outputs(vec![view(0, Some(24)), view(8, None), view(20, None)]),
        refused(vec![0, 2, 1, 0])
    );
    assert_eq!(outputs(vec![view(0, Some(8)), view(16, Some(24))]), Ok(()));
    // Two outputs of one cell each are the write units' matter, not this rule's.
    assert_eq!(outputs(vec![view(0, None), view(0, None)]), Ok(()));
}

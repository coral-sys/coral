//! One plan that copies a page of 64 positions, where the unit's items and the plan's entry fact
//! use the same two parameters: once correct, and then with one thing wrong each time.
use super::check_olds;
use coral_graph_ir::data::{GraphData, PaddingSpecData, NodeIdData};
use coral_plan_ir::data::{
    AffineData, AssertData, BindingData, ContractData, DeploymentData, FrameData, LinearData,
    PlanData, PolicyData, TargetData, UnitData, VarData, ViewData,
};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{ContractIx, ParamIx, StreamIx};

/// The parameters for the batched request, for the page's first position, and for another position.
const ROW: u64 = 0;
const FIRST: u64 = 1;
const OTHER: u64 = 2;
/// The positions in a page.
const ROWS: i64 = 64;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn term(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: linear(constant, terms),
        words: vec![],
    }
}

fn param(p: u64) -> (i64, VarData) {
    (1, VarData::Param(ParamIx(p)))
}

/// Position `first + c + i` for item `i`.
fn from(first: u64, c: i64) -> AffineData {
    term(c, vec![param(first), (1, VarData::Dim(0))])
}

/// A value of `rows` positions of batched request `row`, from `index` on.
fn fact(row: u64, index: AffineData, rows: LinearData) -> AssertData {
    let view = ViewData {
        rank: 3,
        bounds: vec![rows, linear(1, vec![]), linear(2, vec![])],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: linear(0, vec![]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: term(0, vec![param(row)]),
        index,
        element: term(0, vec![(1, VarData::Dim(2))]),
        pin: None,
    };
    AssertData::Stores { view, target }
}

/// The fact about the page.
fn page() -> AssertData {
    fact(ROW, from(FIRST, 0), linear(ROWS, vec![]))
}

fn unit(contract: u64, group: AffineData, index: AffineData) -> UnitData {
    let binding = BindingData {
        body_nodes: vec![],
        item_group: group,
        item_index: index,
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(contract),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// A unit that counts positions of batched request `row`.
fn olds(row: u64, index: AffineData) -> UnitData {
    unit(0, term(0, vec![param(row)]), index)
}

/// One plan with these units and entry facts, and one contract of `items` items.
fn plan(items: AffineData, units: Vec<UnitData>, entry: Vec<AssertData>) -> DeploymentData {
    let frame = FrameData {
        params: vec![(0, 0), (0, 4096), (0, 4096)],
        allocs: vec![],
        buffers: vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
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
            padding: hist,
        },
        cert: vec![],
        contracts: vec![ContractData {
            events: vec![],
            items,
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }],
        plans: vec![PlanData {
            units,
            streams: 1,
            entry,
            exit: vec![],
            exit_srcs: vec![],
            frame,
            captured: None,
            hints: vec![],
        }],
    }
}

/// The check's answer for unit `u` of `items` items, where the page's fact is present.
fn beside_page(items: i64, u: UnitData) -> Result<(), usize> {
    check_olds(&plan(term(items, vec![]), vec![u], vec![page()]), 0)
}

#[test]
fn the_page_that_the_plan_reads_counts_its_units() {
    assert_eq!(beside_page(ROWS, olds(ROW, from(FIRST, 0))), Ok(()));
    assert_eq!(beside_page(1, olds(ROW, from(FIRST, 0))), Ok(()));
}

#[test]
fn positions_from_another_number_are_refused() {
    assert_eq!(beside_page(ROWS, olds(ROW, from(OTHER, 0))), Err(0));
    assert_eq!(beside_page(ROWS, olds(ROW, from(FIRST, 1))), Err(0));
}

#[test]
fn positions_of_another_row_are_refused() {
    assert_eq!(beside_page(ROWS, olds(OTHER, from(FIRST, 0))), Err(0));
}

#[test]
fn a_row_that_can_be_negative_is_refused() {
    let mut d = plan(
        term(ROWS, vec![]),
        vec![olds(ROW, from(FIRST, 0))],
        vec![page()],
    );
    d.plans[0].frame.params[0] = (-1, 0);
    assert_eq!(check_olds(&d, 0), Err(0));
    d.plans[0].frame.params.clear();
    assert_eq!(check_olds(&d, 0), Err(0));
}

#[test]
fn more_items_than_the_page_has_rows_are_refused() {
    assert_eq!(beside_page(ROWS + 1, olds(ROW, from(FIRST, 0))), Err(0));
}

#[test]
fn a_fact_without_a_row_counts_nothing() {
    let none = fact(ROW, from(FIRST, 0), linear(0, vec![]));
    assert_eq!(
        check_olds(
            &plan(term(0, vec![]), vec![olds(ROW, from(FIRST, 0))], vec![none]),
            0
        ),
        Err(0)
    );
}

#[test]
fn counts_that_are_no_numbers_are_refused() {
    let u = || vec![olds(ROW, from(FIRST, 0))];
    assert_eq!(
        check_olds(&plan(term(1, vec![param(OTHER)]), u(), vec![page()]), 0),
        Err(0)
    );
    let open = fact(ROW, from(FIRST, 0), linear(ROWS, vec![param(OTHER)]));
    assert_eq!(
        check_olds(&plan(term(1, vec![]), u(), vec![open]), 0),
        Err(0)
    );
}

#[test]
fn a_plan_without_the_fact_or_the_contract_is_refused() {
    let u = || olds(ROW, from(FIRST, 0));
    assert_eq!(
        check_olds(&plan(term(1, vec![]), vec![u()], vec![]), 0),
        Err(0)
    );
    assert_eq!(
        beside_page(1, unit(1, u().binding.item_group, u().binding.item_index)),
        Err(0)
    );
}

#[test]
fn the_unit_that_nothing_counts_is_named_and_others_need_no_fact() {
    let still = unit(0, term(0, vec![]), term(0, vec![]));
    assert_eq!(
        check_olds(&plan(term(1, vec![]), vec![still.clone()], vec![]), 0),
        Ok(())
    );
    let units = vec![still, olds(ROW, from(FIRST, 0)), olds(ROW, from(OTHER, 0))];
    assert_eq!(
        check_olds(&plan(term(ROWS, vec![]), units.clone(), vec![page()]), 0),
        Err(2)
    );
    let both = vec![page(), fact(ROW, from(OTHER, 0), linear(ROWS, vec![]))];
    assert_eq!(
        check_olds(&plan(term(ROWS, vec![]), units, both), 0),
        Ok(())
    );
}

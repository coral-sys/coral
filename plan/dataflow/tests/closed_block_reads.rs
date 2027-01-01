//! **Every row that a read of closed blocks takes is one that the plan keeps**
//! (`check_closed_blocks`): the plan names the output that stores the blocks which a record closes
//! itself, and it is the port's. Each plan where it is not is refused by the part that fails, at
//! the reading unit. Then the same two units on written-out records: each point of the read whose
//! block closes in the record has one point of the write, at one address, of the token row at that
//! place.
//!
//! The plan is written out here: a unit that computes a value and keeps it once in `k` places, and
//! one that reads the closed blocks, over the row tables of one block; pages of 16 places.
#![allow(
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_units::key_forms::check_by_blocks;
use coral_plan_units::page_out::SLOT_TWICE;
use coral_plan_units::unit_packed_out::PACKED_LEAST;
use coral_plan_dataflow::closed_block_reads::*;
use coral_plan_dataflow::fact_spans::build_card_spans;
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;
use coral_spec::model::value::WordKindData;
use VarData::{Dim, Param};

const PLACES: i64 = 16;
const PAGES: i64 = 10;
const ELEMS: i64 = 2;
/// Bytes of an element, a row and a page, and where the value starts in a page.
const WIDTH: i64 = 2;
const ROW: i64 = 4;
const PAGE: i64 = 128;
const BASE: i64 = 32;
/// Pages a request, requests and token rows of a record.
const LISTED: i64 = 4;
const REQUESTS: i64 = 4;
const ROWS: i64 = 12;

const POOL: u64 = 0;
/// The block: starts from i32 word 0, lengths from word 8, and the slots of two stores from i64
/// words 8 and 20.
const BLOCK: u64 = 1;
const LENS: i64 = 8;
const SLOTS: [i64; 2] = [8, 20];
/// The page tables of the two stores, and how many blocks are closed at each token row.
const TABLES: [u64; 2] = [2, 3];
const CLOSED: u64 = 4;
/// Where a unit of its own leaves the value for the write that copies it.
const FRAME: u64 = 5;
/// A pool that no store has.
const OTHER: u64 = 6;
/// The block of another GPU, which writes the same value into its own pool.
const FIRST_BLOCK: u64 = 7;
const N: ParamIx = ParamIx(0);
const S: ParamIx = ParamIx(1);

fn lin(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn aff(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn word(buffer: u64, at: i64, d: VarData, kind: WordKindData) -> WordData {
    WordData {
        buffer: BufferIx(buffer),
        index: lin(at, &[(1, d)]),
        kind,
    }
}

fn starts(more: i64, d: u64) -> WordData {
    word(BLOCK, more, Dim(d), WordKindData::I32)
}

fn length(d: u64) -> WordData {
    word(BLOCK, LENS, Dim(d), WordKindData::I32)
}

fn closed() -> WordData {
    word(CLOSED, 0, Dim(0), WordKindData::I32)
}

fn all_hold(
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    conclusion: AffineData,
) -> AssertData {
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

fn rows() -> LinearData {
    lin(0, &[(1, Param(N))])
}

fn requests() -> LinearData {
    lin(0, &[(1, Param(S))])
}

fn named(node: u64, group: AffineData, index: LinearData, pin: Option<PinData>) -> TargetData {
    let element = aff(lin(0, &[(1, Dim(2))]), vec![]);
    TargetData {
        node: NodeIdData {
            base: NodeIx(node),
            sub: 0,
        },
        group,
        index: aff(index, vec![]),
        element,
        pin,
    }
}

fn event(reads: Vec<ViewData>, writes: Vec<ViewData>, int_pre: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    }
}

/// The cell of the value in a page: `BASE + PAGE page + ROW row + WIDTH element`, the page by a
/// coordinate or by a word.
fn cell(terms: &[(i64, VarData)], page: Option<WordData>) -> CellData {
    let words = page.map(|w| (PAGE, w)).into_iter().collect();
    CellData {
        buffer: BufferIx(POOL),
        offset: aff(lin(BASE, terms), words),
        width: WIDTH as u64,
    }
}

fn view(
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    cells: Vec<CellData>,
    write_units: Vec<CellData>,
) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells,
        write_units,
        codec: 0,
        lane: lin(0, &[]),
    }
}

/// The unit that computes node 7 and keeps it once in `k` places, by the slots of store `e`.
fn write(k: i64, e: usize) -> (ContractData, BindingData) {
    write_in(k, e, POOL, BLOCK)
}

/// The same into `pool`, by the slots that stand in `block`.
fn write_in(k: i64, e: usize, pool: u64, block: u64) -> (ContractData, BindingData) {
    let at = SLOTS[e];
    let r = PLACES / k;
    let slot = || word(block, at, Dim(0), WordKindData::I64);
    let term = |c: i64, z: i64, w: i64| aff(lin(c, &[(z, Dim(3))]), vec![(w, slot())]);
    let stored = || aff(lin(0, &[]), vec![(1, slot())]);
    let split = |c, s: i64| {
        let terms = if s > 0 {
            [(r, Dim(4)), (1, Dim(5)), (-1, Dim(3))]
        } else {
            [(1, Dim(3)), (-r, Dim(4)), (-1, Dim(5))]
        };
        aff(lin(c, &terms), vec![])
    };
    let guards = vec![
        stored(),
        term(1, -k, 1),
        term(k, -k, 1),
        term(-1, k, -1),
        split(1, 1),
        split(-1, -1),
    ];
    let one = || CellData {
        buffer: BufferIx(pool),
        ..cell(&[(PAGE, Dim(4)), (ROW, Dim(5)), (WIDTH, Dim(2))], None)
    };
    let bounds = vec![
        rows(),
        lin(1, &[]),
        lin(ELEMS, &[]),
        lin(1 + r * PAGES, &[]),
        lin(PAGES, &[]),
        lin(r, &[]),
    ];
    let v = view(bounds, guards, vec![one()], vec![one()]);
    let pin = PinData {
        guards: v.guards[2..4].to_vec(),
        count: v.bounds[3].clone(),
    };
    let slots = CellData {
        buffer: BufferIx(block),
        offset: aff(lin(8 * at, &[(8, Dim(0))]), vec![]),
        width: 8,
    };
    let facts = vec![
        all_hold(
            vec![rows()],
            vec![stored()],
            aff(lin(PLACES * PAGES - 1, &[]), vec![(-1, slot())]),
        ),
        all_hold(vec![rows()], vec![], aff(lin(1, &[]), vec![(1, slot())])),
        AssertData::Distinct {
            rank: 1,
            bounds: vec![rows()],
            guards: vec![stored()],
            value: stored(),
        },
    ];
    let reads = view(
        vec![rows(), lin(1, &[]), lin(1, &[])],
        vec![],
        vec![slots],
        vec![],
    );
    let own = || (aff(lin(-2, &[]), vec![]), lin(0, &[(1, Dim(0))]));
    let output = OutputData {
        live: v.guards[..2].to_vec(),
        source: OperandData::Body(0),
        pin: Some(pin.clone()),
        view: v.clone(),
    };
    let body = BodyNodeData {
        op: 0,
        args: vec![],
        len: aff(lin(ELEMS, &[]), vec![]),
    };
    (
        ContractData {
            events: vec![event(vec![reads], vec![v], facts)],
            items: aff(rows(), vec![]),
            inputs: vec![],
            body: vec![body],
            outputs: vec![output],
        },
        BindingData {
            body_nodes: vec![NodeIdData {
                base: NodeIx(7),
                sub: 0,
            }],
            item_group: own().0,
            item_index: aff(own().1, vec![]),
            inputs: vec![],
            outputs: vec![named(7, own().0, own().1, Some(pin))],
        },
    )
}

/// The unit that reads node 7's closed blocks of `k` places in the pages of store `e`.
fn read(k: i64, e: usize) -> (ContractData, BindingData) {
    let r = PLACES / k;
    let holds = |d: u64| {
        vec![
            aff(lin(0, &[(1, Dim(0))]), vec![(-1, starts(0, d))]),
            aff(lin(-1, &[(-1, Dim(0))]), vec![(1, starts(1, d))]),
        ]
    };
    let pin = || PinData {
        guards: holds(3),
        count: requests(),
    };
    let mut guards = holds(3);
    guards.push(aff(lin(-1, &[(-1, Dim(1))]), vec![(1, closed())]));
    guards.push(aff(
        lin(0, &[(1, Dim(1)), (-r, Dim(4)), (-1, Dim(5))]),
        vec![],
    ));
    guards.push(aff(
        lin(0, &[(-1, Dim(1)), (r, Dim(4)), (1, Dim(5))]),
        vec![],
    ));
    let page = WordData {
        buffer: BufferIx(TABLES[e]),
        index: lin(0, &[(LISTED, Dim(3)), (1, Dim(4))]),
        kind: WordKindData::I32,
    };
    let bounds = vec![
        rows(),
        lin(LISTED * r, &[]),
        lin(ELEMS, &[]),
        requests(),
        lin(LISTED, &[]),
        lin(r, &[]),
    ];
    let v = view(
        bounds,
        guards,
        vec![cell(&[(ROW, Dim(5)), (WIDTH, Dim(2))], Some(page))],
        vec![],
    );
    let (cap, zero) = (|| lin(REQUESTS, &[]), || lin(0, &[]));
    let bare = |at: LinearData| WordData {
        buffer: BufferIx(BLOCK),
        index: at,
        kind: WordKindData::I32,
    };
    let facts = vec![
        all_hold(
            vec![cap()],
            vec![],
            aff(zero(), vec![(1, starts(1, 0)), (-1, starts(0, 0))]),
        ),
        all_hold(vec![], vec![], aff(zero(), vec![(-1, bare(lin(0, &[])))])),
        all_hold(
            vec![],
            vec![],
            aff(
                lin(0, &[(-1, Param(N))]),
                vec![(1, bare(lin(0, &[(1, Param(S))])))],
            ),
        ),
        all_hold(
            vec![cap()],
            vec![],
            aff(lin(PLACES * LISTED, &[]), vec![(-1, length(0))]),
        ),
        all_hold(
            vec![requests()],
            vec![],
            aff(
                zero(),
                vec![(1, length(0)), (-1, starts(1, 0)), (1, starts(0, 0))],
            ),
        ),
        all_hold(vec![rows()], vec![], aff(zero(), vec![(1, closed())])),
        all_hold(
            vec![rows(), requests()],
            holds(1),
            aff(
                lin(1, &[(1, Dim(0))]),
                vec![(1, length(1)), (-1, starts(1, 1)), (-k, closed())],
            ),
        ),
        all_hold(
            vec![rows(), requests()],
            holds(1),
            aff(
                lin(k - 2, &[(-1, Dim(0))]),
                vec![(-1, length(1)), (1, starts(1, 1)), (k, closed())],
            ),
        ),
    ];
    let own = || (aff(lin(-2, &[]), vec![]), lin(0, &[(1, Dim(0))]));
    let port = PortData {
        view: v.clone(),
        members: aff(zero(), vec![(1, closed())]),
        zero: vec![],
        mirror: None,
        pin: Some(pin()),
    };
    let member = named(
        7,
        aff(lin(0, &[(1, Dim(3))]), vec![]),
        lin(k - 1, &[(k, Dim(1))]),
        Some(pin()),
    );
    (
        ContractData {
            events: vec![event(vec![v], vec![], facts)],
            items: aff(rows(), vec![]),
            inputs: vec![port],
            body: vec![],
            outputs: vec![],
        },
        BindingData {
            body_nodes: vec![],
            item_group: own().0,
            item_index: aff(own().1, vec![]),
            inputs: vec![member],
            outputs: vec![],
        },
    )
}

/// The entry fact that keeps the value in the pages of store `e`: row `j` of a request, of place
/// `k j + k-1`.
fn kept(k: i64, e: usize) -> AssertData {
    let r = PLACES / k;
    let page = WordData {
        buffer: BufferIx(TABLES[e]),
        index: lin(0, &[(LISTED, Dim(2)), (1, Dim(3))]),
        kind: WordKindData::I32,
    };
    let guards = vec![
        aff(
            lin(-k, &[(-k, Dim(0))]),
            vec![(1, length(2)), (-1, starts(1, 2)), (1, starts(0, 2))],
        ),
        aff(lin(0, &[(1, Dim(0)), (-r, Dim(3)), (-1, Dim(4))]), vec![]),
        aff(lin(0, &[(-1, Dim(0)), (r, Dim(3)), (1, Dim(4))]), vec![]),
    ];
    let bounds = vec![
        lin(LISTED * r, &[]),
        lin(ELEMS, &[]),
        requests(),
        lin(LISTED, &[]),
        lin(r, &[]),
    ];
    let one = |d: u64| aff(lin(0, &[(1, Dim(d))]), vec![]);
    AssertData::Stores {
        view: view(
            bounds,
            guards,
            vec![cell(&[(ROW, Dim(4)), (WIDTH, Dim(1))], Some(page))],
            vec![],
        ),
        target: TargetData {
            node: NodeIdData {
                base: NodeIx(7),
                sub: 0,
            },
            group: one(2),
            index: aff(lin(k - 1, &[(k, Dim(0))]), vec![]),
            element: one(1),
            pin: None,
        },
    }
}

/// The row that names `by` as the source of the blocks which port `on.1` of unit `on.0` reads and
/// the record closes. It has no certificate: nothing here looks at one.
fn row(on: (usize, usize), by: ValSrcData) -> ProofHint {
    let piece = |src| PieceData {
        src,
        reindex: ReindexData {
            sig: vec![],
            hints: vec![],
        },
        facts: vec![],
        live: vec![],
        alias: vec![],
    };
    ProofHint::Pieces {
        unit: Some(UnitIx(on.0 as u64)),
        port: on.1 as u64,
        guards: vec![aff(lin(0, &[]), vec![])],
        pieces: vec![piece(ValSrcData::Entry(0)), piece(by)],
    }
}

fn output(unit: usize, output: u64) -> ValSrcData {
    ValSrcData::Out {
        unit: UnitIx(unit as u64),
        output,
    }
}

/// A row for each read of closed blocks, as a builder looks for its source: the nearest unit before
/// it that has an output, else one after it.
fn named_rows(d: &DeploymentData) -> Vec<ProofHint> {
    let units = &d.plans[0].units;
    let stores = |u: &usize| !units[*u].binding.outputs.is_empty();
    let mut rows = vec![];
    for (u, x) in units.iter().enumerate() {
        for (p, _) in x
            .binding
            .inputs
            .iter()
            .enumerate()
            .filter(|(_, t)| check_by_blocks(&t.index))
        {
            let by = (0..u)
                .rev()
                .find(stores)
                .or_else(|| (u..units.len()).find(stores));
            rows.extend(by.map(|by| row((u, p), output(by, 0))));
        }
    }
    rows
}

/// One plan of `units`.
fn plan(units: Vec<(ContractData, BindingData)>, entry: Vec<AssertData>) -> DeploymentData {
    let alloc = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, &[])],
    };
    let sizes = [
        PAGES * PAGE,
        512,
        4 * LISTED * REQUESTS,
        4 * LISTED * REQUESTS,
        4 * ROWS,
        WIDTH * ELEMS * ROWS,
        PAGES * PAGE,
        512,
    ];
    let mut d = nothing();
    let mut listed = Vec::new();
    for (c, (contract, binding)) in units.into_iter().enumerate() {
        d.contracts.push(contract);
        listed.push(UnitData {
            contract: ContractIx(c as u64),
            binding,
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        });
    }
    d.plans = vec![PlanData {
        units: listed,
        streams: 1,
        entry,
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(0, ROWS), (0, REQUESTS)],
            allocs: sizes.iter().map(|&n| alloc(n)).collect(),
            buffers: (0..sizes.len() as u64)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    }];
    d.plans[0].hints = named_rows(&d);
    d
}

fn nothing() -> DeploymentData {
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
        contracts: vec![],
        plans: vec![],
    }
}

/// The check's answer, the same whether it builds the plans' spans itself or has them from its
/// caller.
fn asked(d: &DeploymentData) -> Result<(), Refusal> {
    let own = check_closed_blocks(d, &[], &mut 0);
    let spans = |q| Some(build_card_spans(d, q, &mut 0));
    let known: Vec<_> = (0..d.plans.len()).map(spans).collect();
    assert_eq!(check_closed_blocks(d, &known, &mut 0), own);
    own
}

/// The read at port 0 of unit `unit` is refused. `values`: the unit and the output that the plan
/// names, or the unit and the event that store in between.
fn refused(unit: u64, cause: &'static str, values: &[i64]) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(unit)),
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: values.to_vec(),
    })
}

#[test]
fn a_write_before_the_read_is_found_in_its_store() {
    for k in [2, 4, 8, 16] {
        for e in [0, 1] {
            let d = plan(vec![write(k, e), read(k, e)], vec![kept(k, e)]);
            assert_eq!(asked(&d), Ok(()), "k = {k}, store {e}");
        }
    }
}

#[test]
fn a_read_before_the_write_is_refused() {
    let d = plan(vec![read(4, 0), write(4, 0)], vec![kept(4, 0)]);
    assert_eq!(asked(&d), refused(0, CAUSE_CLOSED_LATE, &[1, 0]));
    let d = plan(vec![read(4, 0)], vec![kept(4, 0)]);
    assert_eq!(asked(&d), refused(0, CAUSE_CLOSED_UNNAMED, &[]));
}

/// The read as an operand's port has it that goes on with the unit's own rows: the rows from before
/// the record alone, as many as word `before[r]` says, ended by `len[r] - T[r + 1] + T[r]`.
fn read_older(k: i64, e: usize) -> (ContractData, BindingData) {
    let (mut contract, binding) = read(k, e);
    let port = &mut contract.inputs[0];
    let sum = || vec![(1, length(3)), (-1, starts(1, 3)), (1, starts(0, 3))];
    port.view.guards[2] = aff(lin(-k, &[(-k, Dim(1))]), sum());
    let before = word(CLOSED, 0, Dim(3), WordKindData::I32);
    port.members = aff(lin(0, &[]), vec![(1, before)]);
    contract.events[0].reads = vec![port.view.clone()];
    (contract, binding)
}

/// One unit that has the port of `reads` and stores the value itself, as a plan's one unit does
/// that runs the whole step.
fn whole_step(reads: (ContractData, BindingData), k: i64) -> (ContractData, BindingData) {
    let (mut contract, mut binding) = write(k, 0);
    contract.inputs = reads.0.inputs;
    binding.inputs = reads.1.inputs;
    contract.events.extend(reads.0.events);
    (contract, binding)
}

/// **One unit reads the older blocks and stores those that the record closes**: no earlier unit
/// stores them, and the port shows none of them. The same unit with a port that shows them too is
/// refused, since it would read what it stores itself.
#[test]
fn a_unit_that_runs_the_whole_step_reads_the_older_blocks_alone() {
    for k in [2, 4, 8, 16] {
        let older = plan(vec![whole_step(read_older(k, 0), k)], vec![kept(k, 0)]);
        assert_eq!(asked(&older), Ok(()), "k = {k}");
        let all = plan(vec![whole_step(read(k, 0), k)], vec![kept(k, 0)]);
        assert_eq!(
            asked(&all),
            refused(0, CAUSE_CLOSED_LATE, &[0, 0]),
            "k = {k}"
        );
    }
}

/// The older blocks are asked for as ever: without the entry fact that keeps them in a store, and
/// with one of another length of block, the port is refused.
#[test]
fn older_blocks_that_no_store_keeps_are_refused() {
    let d = plan(vec![whole_step(read_older(4, 0), 4)], vec![]);
    assert_eq!(asked(&d), refused(0, CAUSE_CLOSED_NO_STORE, &[]));
    let d = plan(vec![whole_step(read_older(4, 0), 4)], vec![kept(8, 0)]);
    assert_eq!(asked(&d), refused(0, CAUSE_CLOSED_NO_STORE, &[]));
}

/// A guard that lets one row more through than there are old ones makes the port none of these.
#[test]
fn a_guard_with_another_number_is_no_older_read() {
    let (mut contract, binding) = read_older(4, 0);
    contract.inputs[0].view.guards[2].linear.constant += 1;
    let d = plan(vec![whole_step((contract, binding), 4)], vec![kept(4, 0)]);
    assert_eq!(asked(&d), refused(0, CAUSE_CLOSED_LATE, &[0, 0]));
}

/// The plan of a write and a read is right, and only its hints change: a row that names no output,
/// or another one, is refused, though the right output stands there.
#[test]
fn a_plan_that_names_no_output_or_another_is_refused() {
    let says = |rows: Vec<ProofHint>| {
        let mut d = plan(vec![write(4, 1), write(4, 0), read(4, 0)], vec![kept(4, 0)]);
        d.plans[0].hints = rows;
        asked(&d)
    };
    let of = |by| row((2, 0), by);
    assert_eq!(says(vec![of(output(1, 0))]), Ok(()));
    let none = refused(2, CAUSE_CLOSED_UNNAMED, &[]);
    assert_eq!(says(vec![]), none, "no row");
    assert_eq!(
        says(vec![row((1, 0), output(1, 0)), row((2, 1), output(1, 0))]),
        none,
        "rows of other ports"
    );
    assert_eq!(says(vec![of(ValSrcData::Entry(0))]), none, "an entry fact");
    let mut one = of(output(1, 0));
    let ProofHint::Pieces { pieces, .. } = &mut one;
    pieces.truncate(1);
    assert_eq!(says(vec![one]), none, "one piece");
    // The reader's own, that of no unit, and no output of the unit.
    for (unit, out) in [(2, 0), (9, 0), (1, 1)] {
        let late = refused(2, CAUSE_CLOSED_LATE, &[unit as i64, out as i64]);
        assert_eq!(
            says(vec![of(output(unit, out))]),
            late,
            "output {out} of unit {unit}"
        );
    }
    // Of two rows for the port each has to be right. The other write may be written over by the one
    // after it.
    let other = refused(2, CAUSE_WRITER_BETWEEN, &[1, 0]);
    assert_eq!(says(vec![of(output(0, 0))]), other, "another output");
    assert_eq!(
        says(vec![of(output(1, 0)), of(output(0, 0))]),
        other,
        "two rows"
    );
}

/// An older row is one that an entry fact keeps: without the fact, or by one of the other store's
/// pages, the read is refused, though a unit stores the new ones.
#[test]
fn a_read_without_the_fact_of_its_store_is_refused() {
    for entry in [vec![], vec![kept(4, 1)], vec![kept(8, 0)]] {
        let d = plan(vec![write(4, 0), read(4, 0)], entry);
        assert_eq!(asked(&d), refused(1, CAUSE_CLOSED_NO_STORE, &[]));
    }
}

#[test]
fn a_write_of_another_cadence_is_refused() {
    for other in [2, 8, 16] {
        let d = plan(vec![write(other, 0), read(4, 0)], vec![kept(4, 0)]);
        assert_eq!(
            asked(&d),
            refused(1, CAUSE_CLOSED_CELLS, &[0, 0]),
            "a write once in {other} places"
        );
    }
}

/// The plan of a write of the step's token rows and a read of one GPU's, `change`d: the rows from 2
/// on, as many as the third parameter says, and an entry fact that they are rows of the step.
fn read_by_a_gpu(change: fn(&mut DeploymentData)) -> Result<(), Refusal> {
    let own = || lin(0, &[(1, Param(ParamIx(2)))]);
    let (mut k, mut b) = read(4, 0);
    k.items = aff(own(), vec![]);
    let v = &mut k.inputs[0].view;
    v.bounds[0] = own();
    v.guards[0].linear.constant += 2;
    v.guards[1].linear.constant -= 2;
    b.item_index.linear.constant = 2;
    let mut d = plan(vec![write(4, 0), (k, b)], vec![kept(4, 0)]);
    let p = &mut d.plans[0];
    p.frame.params.push((0, ROWS - 2));
    let rows = lin(-2, &[(1, Param(N)), (-1, Param(ParamIx(2)))]);
    p.entry.push(all_hold(vec![], vec![], aff(rows, vec![])));
    change(&mut d);
    asked(&d)
}

/// Where GPUs share a step's token rows, the unit that writes has all of them and one that reads
/// its own.
#[test]
fn a_gpus_rows_are_among_those_that_a_unit_wrote() {
    assert_eq!(read_by_a_gpu(|_| ()), Ok(()));
    type Lie = fn(&mut DeploymentData);
    let lies: [(&str, Lie); 5] = [
        ("each second row of the step", |d| {
            d.plans[0].units[1].binding.item_index.linear.terms[0].0 = 2;
        }),
        ("rows of another group", |d| {
            d.plans[0].units[1].binding.item_group = aff(lin(0, &[]), vec![]);
        }),
        ("a number of rows of its own", |d| {
            d.contracts[1].items = aff(lin(4, &[]), vec![]);
        }),
        ("a fact that allows one row more", |d| {
            let AssertData::AllHold { conclusion, .. } = &mut d.plans[0].entry[1] else {
                unreachable!("a fact over all")
            };
            conclusion.linear.constant += 1;
        }),
        ("no fact", |d| drop(d.plans[0].entry.pop())),
    ];
    for (what, lie) in lies {
        assert_eq!(
            read_by_a_gpu(lie),
            refused(1, CAUSE_CLOSED_ITEMS, &[0, 0]),
            "{what}"
        );
    }
}

/// The plan of a unit that GPUs 0 and 1 run, an event each, and of a read of what GPU 1 kept: each
/// GPU keeps the value in a pool of its own by the slots in its own block, and its event asks the
/// facts of those slots. `change`d: the unit's events.
fn kept_by_two_gpus(change: fn(&mut Vec<EventData>)) -> Result<(), Refusal> {
    let (mut k, mut b) = write_in(4, 0, OTHER, FIRST_BLOCK);
    let (second, bound) = write(4, 0);
    k.events.extend(second.events);
    k.outputs.extend(second.outputs);
    b.outputs.extend(bound.outputs);
    for (e, device) in k.events.iter_mut().zip([0, 1]) {
        e.launches = vec![LaunchData {
            kernel: 0,
            rank: 0,
            device,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args: vec![],
            comm: None,
        }];
    }
    change(&mut k.events);
    let mut d = plan(vec![(k, b), read(4, 0)], vec![kept(4, 0)]);
    for (a, buffer) in d.plans[0].frame.allocs.iter_mut().zip(0..) {
        a.device = u64::from(![OTHER, FIRST_BLOCK].contains(&buffer));
    }
    d.plans[0].hints = vec![row((1, 0), output(0, 1))];
    asked(&d)
}

/// What GPU 1 needs of its slots is asked at its own event, which is not the unit's first. It holds
/// where the unit starts as long as that event is the first on its GPU.
#[test]
fn a_later_gpus_slots_are_told_at_its_own_first_event() {
    assert_eq!(kept_by_two_gpus(|_| ()), Ok(()));
    type Lie = fn(&mut Vec<EventData>);
    let lies: [(&str, Lie); 3] = [
        ("nobody asks them", |es| es[1].int_pre.clear()),
        ("GPU 1's second event asks them", |es| {
            let again = es[1].clone();
            es[1].int_pre.clear();
            es.push(again);
        }),
        ("GPU 1's event asks those of GPU 0's block", |es| {
            es[1].int_pre = es[0].int_pre.clone();
        }),
    ];
    for (what, lie) in lies {
        assert_eq!(
            kept_by_two_gpus(lie),
            refused(1, PACKED_LEAST, &[0, 1]),
            "{what}"
        );
    }
}

/// By whose slots the output stores is not asked here: a plan does not say which of its tables is
/// which store's, so the session's startup asks it (the engine's `names::step_write`).
#[test]
fn a_write_by_another_stores_slots_is_left_to_startup() {
    for e in [0, 1] {
        let d = plan(vec![write(4, 1 - e), read(4, e)], vec![kept(4, e)]);
        assert_eq!(asked(&d), Ok(()), "the pages of store {e}");
    }
}

/// One change of the write or of its name.
type Change = fn(&mut ContractData, &mut BindingData);
type Changed = (&'static str, Change, &'static str);

#[test]
fn another_place_another_value_or_a_copy_is_refused() {
    let base: Change = |k, _| {
        let v = &mut k.outputs[0].view;
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset.linear.constant += ROW;
        }
        k.events[0].writes[0] = k.outputs[0].view.clone();
    };
    let no_differ: Change = |k, _| {
        k.events[0].int_pre.pop();
    };
    let changes: [Changed; 6] = [
        ("one row on in each page", base, CAUSE_CLOSED_CELLS),
        (
            "the output named as another node",
            |_, b| b.outputs[0].node.base = NodeIx(8),
            CAUSE_CLOSED_NAME,
        ),
        (
            "another node computed",
            |_, b| b.body_nodes[0].base = NodeIx(8),
            CAUSE_CLOSED_SOURCE,
        ),
        (
            "a copy of a port not there",
            |k, _| k.outputs[0].source = OperandData::Input(0),
            CAUSE_CLOSED_SOURCE,
        ),
        (
            "items that are no token rows",
            |_, b| b.item_group.linear.constant = -1,
            CAUSE_CLOSED_UNCOMPUTED,
        ),
        ("no fact that the slots differ", no_differ, SLOT_TWICE),
    ];
    for (what, change, cause) in changes {
        let mut w = write(4, 0);
        change(&mut w.0, &mut w.1);
        let d = plan(vec![w, read(4, 0)], vec![kept(4, 0)]);
        assert_eq!(asked(&d), refused(1, cause, &[0, 0]), "{what}");
    }
}

/// A unit that computes node 7 for each token row, and the write of `write(k, e)` that copies what
/// it left.
fn copied(k: i64, e: usize) -> [(ContractData, BindingData); 2] {
    let (mut kept, mut bound) = write(k, e);
    let own = || (aff(lin(-2, &[]), vec![]), lin(0, &[(1, Dim(0))]));
    let leaves = |c: &mut ContractData| {
        c.events = vec![event(vec![], vec![], vec![])];
        c.outputs.clear();
    };
    let (mut computes, mut computed) = write(k, e);
    leaves(&mut computes);
    computed.outputs.clear();
    let place = CellData {
        buffer: BufferIx(FRAME),
        offset: aff(lin(0, &[(WIDTH * ELEMS, Dim(0)), (WIDTH, Dim(2))]), vec![]),
        width: WIDTH as u64,
    };
    let from = view(
        vec![rows(), lin(1, &[]), lin(ELEMS, &[])],
        vec![],
        vec![place],
        vec![],
    );
    kept.inputs = vec![PortData {
        view: from,
        members: aff(lin(1, &[]), vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    }];
    kept.outputs[0].source = OperandData::Input(0);
    kept.body.clear();
    bound.body_nodes.clear();
    bound.inputs = vec![named(7, own().0, own().1, None)];
    [(computes, computed), (kept, bound)]
}

/// The plan that computes, copies into the pages and reads, after a change of its two first units.
fn copying(k: i64, change: impl Fn(&mut [(ContractData, BindingData); 2])) -> Result<(), Refusal> {
    let mut two = copied(k, 0);
    change(&mut two);
    let [computes, keeps] = two;
    asked(&plan(vec![computes, keeps, read(k, 0)], vec![kept(k, 0)]))
}

/// A plan's page write is often a unit of its own, which copies what a unit before it computed.
#[test]
fn a_write_that_copies_the_value_is_found() {
    for k in [2, 4, 8, 16] {
        assert_eq!(copying(k, |_| ()), Ok(()), "k = {k}");
    }
}

/// One change of the unit that computes and of the one that copies.
type OfTwo = fn(&mut [(ContractData, BindingData); 2]);

/// A copy that reads before the unit which computes has ended is not judged here but by the plan
/// verifier, of the value: `CAUSE_NODE_LATER` (`nodes_order.rs`) where that unit stands at or after
/// the reader, `CAUSE_NO_SOURCE` (`values_src.rs`) where no earlier unit left the value in the
/// port's cells.
#[test]
fn a_copy_of_another_value_or_of_none_is_refused() {
    let port: [(&str, OfTwo); 4] = [
        ("the port names another node", |u| {
            u[1].1.inputs[0].node.base = NodeIx(8)
        }),
        ("the port names another row", |u| {
            u[1].1.inputs[0].index.linear.constant = 1
        }),
        ("the port names the step before the row's", |u| {
            u[1].1.inputs[0].group.linear.constant = -3
        }),
        ("the port names a request", |u| {
            u[1].1.inputs[0].group = aff(lin(0, &[(1, Dim(0))]), vec![])
        }),
    ];
    for (what, change) in port {
        assert_eq!(
            copying(4, change),
            refused(2, CAUSE_CLOSED_SOURCE, &[1, 0]),
            "{what}"
        );
    }
    let computed: [(&str, OfTwo); 2] = [
        ("nobody computes the node", |u| {
            u[0].1.body_nodes[0].base = NodeIx(8)
        }),
        ("it is computed for fewer rows", |u| {
            u[0].0.items.linear.constant = -1
        }),
    ];
    for (what, change) in computed {
        assert_eq!(
            copying(4, change),
            refused(2, CAUSE_CLOSED_UNCOMPUTED, &[1, 0]),
            "{what}"
        );
    }
    // The computing unit and the reader have as many items as before, and the unit that copies has
    // fewer.
    assert_eq!(
        copying(4, |u| u[1].0.items.linear.constant = -1),
        refused(2, CAUSE_CLOSED_ITEMS, &[1, 0])
    );
    // The unit that computes stands after the one that copies.
    let [computes, keeps] = copied(4, 0);
    let d = plan(vec![keeps, computes, read(4, 0)], vec![kept(4, 0)]);
    assert_eq!(asked(&d), refused(2, CAUSE_CLOSED_UNCOMPUTED, &[0, 0]));
}

/// A unit that computes nothing and stores into `buffer` where the write of store 0 does.
fn stores_again(k: i64, buffer: u64) -> (ContractData, BindingData) {
    let (mut c, mut b) = write(k, 0);
    for x in &mut c.events[0].writes {
        for cell in x.cells.iter_mut().chain(&mut x.write_units) {
            cell.buffer = BufferIx(buffer);
        }
    }
    c.outputs.clear();
    c.body.clear();
    b.outputs.clear();
    b.body_nodes.clear();
    (c, b)
}

/// Whatever a unit between the write and the read stores in the row, the plan is refused; over a
/// pool of its own the same unit is no harm.
#[test]
fn a_unit_that_stores_behind_the_write_is_refused() {
    for k in [2, 4, 8, 16] {
        let units = |buffer| vec![write(k, 0), stores_again(k, buffer), read(k, 0)];
        let d = plan(units(POOL), vec![kept(k, 0)]);
        assert_eq!(
            asked(&d),
            refused(2, CAUSE_WRITER_BETWEEN, &[1, 0]),
            "k = {k}"
        );
        let d = plan(units(OTHER), vec![kept(k, 0)]);
        assert_eq!(asked(&d), Ok(()), "k = {k}, another pool");
    }
}

// ---------------------------------------------------------------- Written-out records
/// The tables of a record: for each request how many places it had and how many token rows it has,
/// and the pages that it lists.
struct Record {
    words: Vec<((u64, bool, i64), i64)>,
    /// The request and the place of each token row.
    steps: Vec<(i64, i64)>,
    args: [i64; 2],
}

fn record(k: i64, rows: &[(i64, i64)], pages: &[&[i64]]) -> Record {
    let (mut words, mut steps, mut start) = (vec![((BLOCK, false, 0), 0)], Vec::new(), 0);
    for (s, (&(old, count), list)) in (0i64..).zip(rows.iter().zip(pages)) {
        for x in old..old + count {
            let t = steps.len() as i64;
            words.push((
                (BLOCK, true, SLOTS[0] + t),
                list[(x / PLACES) as usize] * PLACES + x % PLACES,
            ));
            words.push(((CLOSED, false, t), (x + 1) / k));
            steps.push((s, x));
        }
        start += count;
        words.push(((BLOCK, false, s + 1), start));
        words.push(((BLOCK, false, LENS + s), old + count));
        // After its own pages the request's row of the table keeps old words.
        words.extend((0..LISTED).map(|q| {
            (
                (TABLES[0], false, LISTED * s + q),
                list.get(q as usize).copied().unwrap_or(0),
            )
        }));
    }
    Record {
        words,
        args: [steps.len() as i64, rows.len() as i64],
        steps,
    }
}

impl Record {
    fn sum(&self, l: &LinearData, pt: &[i64]) -> i64 {
        l.constant
            + l.terms
                .iter()
                .map(|(c, v)| match v {
                    Dim(d) => c * pt[*d as usize],
                    Param(p) => c * self.args[p.0 as usize],
                    _ => panic!("a coordinate or a parameter"),
                })
                .sum::<i64>()
    }

    fn value(&self, a: &AffineData, pt: &[i64]) -> i64 {
        let read = |w: &WordData| {
            let at = (
                w.buffer.0,
                matches!(w.kind, WordKindData::I64),
                self.sum(&w.index, pt),
            );
            self.words
                .iter()
                .find(|x| x.0 == at)
                .unwrap_or_else(|| panic!("no word {at:?}"))
                .1
        };
        self.sum(&a.linear, pt) + a.words.iter().map(|(c, w)| c * read(w)).sum::<i64>()
    }

    /// Every point of the view, with the place of its cell in the pool.
    fn points(&self, v: &ViewData) -> Vec<(Vec<i64>, i64)> {
        let mut box_ = vec![vec![]];
        for b in &v.bounds {
            let n = self.sum(b, &[]);
            box_ = box_
                .into_iter()
                .flat_map(|p: Vec<i64>| (0..n).map(move |x| [&p[..], &[x]].concat()))
                .collect();
        }
        box_.retain(|p| v.guards.iter().all(|g| self.value(g, p) >= 0));
        box_.into_iter()
            .map(|p| (p.clone(), self.value(&v.cells[0].offset, &p)))
            .collect()
    }

    /// How many points of the read are of a place that is new, each found to have its one writer.
    fn new_points(&self, k: i64, old: &[(i64, i64)]) -> usize {
        let (stored, loaded) = (
            self.points(&write(k, 0).0.outputs[0].view),
            self.points(&read(k, 0).0.inputs[0].view),
        );
        let mut new = 0;
        for (pt, at) in loaded {
            let (s, x) = (pt[3], k * pt[1] + k - 1);
            let by: Vec<_> = stored.iter().filter(|w| w.1 == at).collect();
            if x < old[s as usize].0 {
                assert!(
                    by.is_empty(),
                    "place {x} of request {s} is older than the record"
                );
                continue;
            }
            assert_eq!(by.len(), 1, "place {x} of request {s}");
            assert_eq!(
                (self.steps[by[0].0[0] as usize], by[0].0[2]),
                ((s, x), pt[2]),
                "its token row and element"
            );
            assert!(
                by[0].0[0] <= pt[0],
                "written by the row that reads it or one before"
            );
            new += 1;
        }
        new
    }
}

/// Rows of a record as `(places before, token rows)`, its pages, and how many (row, block) pairs of
/// the read are of a block that closes in it.
type Case<'a> = (i64, &'a [(i64, i64)], &'a [&'a [i64]], usize);

#[test]
fn each_new_block_is_read_where_its_token_row_wrote_it() {
    let cases: [Case<'_>; 6] = [
        // Places 6, 7 and 8 of one request: the rows at 7 and 8 read the block that ends at 7.
        (4, &[(6, 3)], &[&[5]], 2),
        // Two requests close a block in one step.
        (4, &[(7, 1), (3, 1)], &[&[5], &[2]], 2),
        // A row that closes nothing beside one that does.
        (4, &[(5, 1), (7, 1)], &[&[5], &[2]], 1),
        // A block that began before the record, over a page's edge: places 14 to 17.
        (4, &[(14, 4)], &[&[5, 9]], 3),
        // One row a page; then a record in which nothing closes.
        (16, &[(15, 2), (4, 3)], &[&[5, 1], &[2]], 2),
        (4, &[(4, 2)], &[&[5]], 0),
    ];
    for (k, rows, pages, blocks) in cases {
        assert_eq!(
            record(k, rows, pages).new_points(k, rows),
            blocks * ELEMS as usize,
            "k = {k}, rows {rows:?}"
        );
    }
}

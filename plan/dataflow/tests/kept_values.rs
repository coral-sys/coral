//! The kind of auxiliary inputs of requests (`KeptValues`) on a small deployment of two cards: plan
//! 0 makes a value on each card in the unit that a number of its record says, plan 1 reads both in
//! the unit that a row's word names, plan 2 has nothing to do with them. Each refusal is of a
//! deployment with one thing about the value wrong.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
#![allow(clippy::panic, reason = "a test fails by panicking")]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::key_forms::{EdgeCount, KeyParts};
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::kept_values_check::{
    CAUSE_VALUE_HOST, CAUSE_VALUE_LEFT, CAUSE_VALUE_PART, CAUSE_VALUE_READ, CAUSE_VALUE_ROOM,
    CAUSE_VALUE_UNMADE, CAUSE_VALUE_WRITE,
};
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::kept_values_kind::{made_kind_x, reads_value_tables_x, ValueUnitTables};
use coral_plan_dataflow::stores::StoreSpec;
use coral_spec::model::value::WordKindData;

/// The buffers: the kept values of card 1 and of card 2, the words of the rows, a kernel's scratch,
/// and the kept values of a second kind.
const KEPT: [u64; 2] = [0, 1];
const WORDS: u64 = 2;
const SCRATCH: u64 = 3;
const SECOND: u64 = 4;
/// Numbers of a value, the bytes of a unit, and the units.
const NUMBERS: i64 = 6;
const UNIT: i64 = 4 * NUMBERS;
const UNITS: i64 = 4;
/// Rows of the class.
const ROWS: i64 = 4;
/// The parameters: the rows, the values that a record makes, the unit, and another number of the
/// same range.
const LIVE: u64 = 0;
const MADE: u64 = 1;
const DEVICE_UNIT: u64 = 2;
const OTHER: u64 = 3;
/// The plans.
const MAKER: usize = 0;
const READER: usize = 1;
const APART: usize = 2;
/// The group of the names of the first kind.
const GROUP: i64 = -5;

const PARTS: KeyParts = KeyParts {
    token_count_param: LIVE,
    picks: 9,
    load: 0,
    chain: 0,
    back: EdgeCount { edge: 0, count: 9 },
    past: EdgeCount { edge: 0, count: 9 },
    feed: 0,
    prev: 9,
    value: 1,
    per_gpu_counts: (0, 0),
};

fn lin(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    let terms = terms
        .iter()
        .map(|&(by, dim)| (by, VarData::Dim(dim)))
        .collect();
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn param(by: i64, p: u64) -> (i64, VarData) {
    (by, VarData::Param(ParamIx(p)))
}

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// `c + by * w`, for the word `w` of the row in the table that starts at word `at`.
fn word(c: i64, by: i64, at: i64) -> AffineData {
    let w = WordData {
        buffer: BufferIx(WORDS),
        index: lin(at, &[(1, 0)]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(c, &[]),
        words: vec![(by, w)],
    }
}

fn view(first: LinearData, guards: Vec<AffineData>, cell: CellData) -> ViewData {
    ViewData {
        rank: 2,
        bounds: vec![first, lin(NUMBERS, &[])],
        guards,
        cells: vec![cell.clone()],
        write_units: vec![cell],
        codec: 0,
        lane: lin(0, &[]),
    }
}

/// Copy `sub` of node `node` under the key `(group, index)`.
fn target(node: (u64, u64), group: i64, index: AffineData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(node.0),
            sub: node.1,
        },
        group: plain(lin(group, &[])),
        index,
        element: plain(lin(0, &[(1, 1)])),
        pin: None,
    }
}

/// The value in buffer `b`, of each row that has one, in the unit that the row's word names.
fn read(b: u64, group: i64) -> AssertData {
    let mut offset = word(0, UNIT, 0);
    offset.linear = lin(0, &[(4, 1)]);
    let live = LinearData {
        constant: 0,
        terms: vec![param(1, LIVE)],
        stride_terms: vec![],
    };
    let cell = CellData {
        buffer: BufferIx(b),
        offset,
        width: 4,
    };
    AssertData::Stores {
        view: view(live, vec![word(-1, 1, ROWS)], cell),
        target: target((0, b), group, word(0, 1, 0)),
    }
}

/// Element `(1)` of value `(0)` of the record, in the unit that parameter `device_unit` says.
fn place(b: u64, device_unit: u64, step: &[(i64, u64)]) -> CellData {
    let mut linear = lin(0, step);
    linear.terms.push((4, VarData::Dim(1)));
    linear.terms.push(param(UNIT, device_unit));
    CellData {
        buffer: BufferIx(b),
        offset: plain(linear),
        width: 4,
    }
}

/// What the maker says at its end of the value in buffer `b`.
fn left(b: u64, device_unit: u64) -> AssertData {
    AssertData::Stores {
        view: view(lin(1, &[]), vec![], place(b, device_unit, &[])),
        target: target((0, b), -2, plain(lin(0, &[(1, 0)]))),
    }
}

/// The write of the kernel that makes it. It counts the record's values, as each kernel does.
fn store(b: u64, device_unit: u64) -> ViewData {
    let made = LinearData {
        constant: 0,
        terms: vec![param(1, MADE)],
        stride_terms: vec![],
    };
    view(made, vec![], place(b, device_unit, &[(UNIT, 0)]))
}

/// 32 bytes from the start of `buffer`.
fn bytes(buffer: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buffer),
        offset: plain(lin(0, &[(4, 0)])),
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(8, &[])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, &[]),
    }
}

fn contract(writes: Vec<ViewData>) -> ContractData {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: plain(lin(1, &[])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(k: u64) -> UnitData {
    let none = || plain(lin(0, &[]));
    let binding = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(k),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// Contracts 0 and 1 make the value on a card, with a scratch beside it; contract 2 writes the
/// scratch alone.
fn deployment() -> DeploymentData {
    let alloc = |device, tile| AllocData {
        device,
        tiles: vec![lin(tile, &[])],
    };
    let kept = || alloc(1, UNITS * UNIT);
    let frame = || FrameData {
        params: vec![(1, ROWS), (1, 1), (0, UNITS - 1), (0, UNITS - 1)],
        allocs: vec![
            kept(),
            alloc(2, UNITS * UNIT),
            alloc(1, 32),
            alloc(1, 32),
            kept(),
        ],
        buffers: (0..5)
            .map(|alloc| BufferData {
                alloc,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let plan = |units, entry, exit| PlanData {
        units,
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: frame(),
        captured: None,
        hints: vec![],
    };
    let card = || DeviceKindData::Device {
        backend: "cpu".into(),
    };
    let makes = |b| contract(vec![bytes(SCRATCH), store(b, DEVICE_UNIT)]);
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: card(),
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: card(),
                ordinal: 1,
            },
        ],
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
        contracts: vec![
            makes(KEPT[0]),
            makes(KEPT[1]),
            contract(vec![bytes(SCRATCH)]),
        ],
        plans: vec![
            plan(
                vec![unit(0), unit(1)],
                vec![],
                KEPT.map(|b| left(b, DEVICE_UNIT)).to_vec(),
            ),
            plan(vec![unit(2)], KEPT.map(|b| read(b, GROUP)).to_vec(), vec![]),
            plan(vec![unit(2)], vec![], vec![]),
        ],
    }
}

/// The view and the name of a fact.
fn of(a: &mut AssertData) -> (&mut ViewData, &mut TargetData) {
    match a {
        AssertData::Stores { view, target } => (view, target),
        _ => panic!("no stored value"),
    }
}

/// The write into the store on card `card`.
fn write(d: &mut DeploymentData, card: usize) -> &mut ViewData {
    &mut d.contracts[card].events[0].writes[1]
}

/// The refusal for `cause` at plan `plan` of the deployment with `change`.
fn refused(cause: &'static str, plan: usize, change: impl Fn(&mut DeploymentData)) {
    let mut d = deployment();
    change(&mut d);
    match KeptValues::check(&d, &PARTS, &mut 0) {
        Err(Refusal::Failed {
            rule,
            cause: c,
            site,
            ..
        }) => {
            assert_eq!(
                (rule, c, site.plan),
                (Rule::ReachingDefs, cause, Some(plan as u64))
            );
        }
        r => panic!("{cause}: {r:?}"),
    }
}

/// The deployment with `change` passes.
fn taken(change: impl Fn(&mut DeploymentData)) {
    let mut d = deployment();
    change(&mut d);
    assert_eq!(KeptValues::check(&d, &PARTS, &mut 0), Ok(()));
}

#[test]
fn a_value_made_on_both_cards_in_the_unit_of_one_number_passes() {
    taken(|_| ());
    // A reader of one card more, as another class of the prompt plan is.
    taken(|d| d.plans[APART].entry = vec![read(KEPT[0], GROUP)]);
}

/// A model without such a value pays for a look at its entry facts.
#[test]
fn a_deployment_without_a_value_costs_its_entry_facts() {
    let mut d = deployment();
    d.plans[READER].entry.clear();
    let mut steps = 0;
    assert_eq!(KeptValues::check(&d, &PARTS, &mut steps), Ok(()));
    assert_eq!(steps, 0);
}

/// **A unit that no word of the row names, or another name than the unit's.**
#[test]
fn a_read_of_a_unit_that_no_word_names_is_refused() {
    let read = |change: fn(&mut ViewData, &mut TargetData)| {
        refused(CAUSE_VALUE_READ, READER, |d| {
            let (v, t) = of(&mut d.plans[READER].entry[0]);
            change(v, t);
        });
    };
    // Always unit 0; the unit of another row's word; the name of another word; one unit on; half a
    // unit on.
    read(|v, _| v.cells[0].offset.words.clear());
    read(|v, _| v.cells[0].offset.words[0].1.index.constant = 1);
    read(|_, t| t.index = word(0, 1, 1));
    read(|_, t| t.index = word(1, 1, 0));
    read(|v, _| v.cells[0].offset.linear.constant = UNIT / 2);
    // Rows without a value are not told apart, and the box counts other things than rows.
    read(|v, _| v.guards.clear());
    read(|v, _| v.bounds[0].terms = vec![param(1, MADE)]);
}

/// **The range of the unit's word beside the first guard**, as a kernel's port says it of a word
/// that it reads through: it is of that word, and in that order.
#[test]
fn a_read_may_say_the_range_of_its_unit() {
    let of_unit = |c, by| word(c, by, 0);
    let with = |d: &mut DeploymentData, more: Vec<AffineData>| {
        for a in &mut d.plans[READER].entry {
            of(a).0.guards.extend(more.clone());
        }
    };
    taken(|d| with(d, vec![of_unit(0, 1), of_unit(UNITS - 1, -1)]));
    let tables = ValueUnitTables {
        kind: 0,
        has: TableAt {
            buf: WORDS,
            at: ROWS,
        },
        unit: TableAt { buf: WORDS, at: 0 },
        rows: ROWS as u32,
    };
    let mut d = deployment();
    with(&mut d, vec![of_unit(0, 1), of_unit(UNITS - 1, -1)]);
    assert_eq!(reads_value_tables_x(&d, READER, &Some(tables)), Ok(()));
    // One end alone; the other end first; the range of another row's word; from 1 on; the word
    // twice.
    let wrong =
        |more: Vec<AffineData>| refused(CAUSE_VALUE_READ, READER, |d| with(d, more.clone()));
    wrong(vec![of_unit(0, 1)]);
    wrong(vec![of_unit(UNITS - 1, -1), of_unit(0, 1)]);
    wrong(vec![word(0, 1, 1), of_unit(UNITS - 1, -1)]);
    wrong(vec![of_unit(0, 1), word(UNITS - 1, -1, 1)]);
    wrong(vec![of_unit(-1, 1), of_unit(UNITS - 1, -1)]);
    // The range of the first guard's word.
    wrong(vec![word(0, 1, ROWS), word(UNITS - 1, -1, ROWS)]);
    wrong(vec![of_unit(0, 1), of_unit(UNITS - 1, -2)]);
}

#[test]
fn a_value_in_host_memory_is_refused() {
    refused(CAUSE_VALUE_HOST, READER, |d| {
        d.plans
            .iter_mut()
            .for_each(|p| p.frame.allocs[0].device = 0)
    });
}

/// **A plan that writes a neighbour's unit**, wherever its fact says that the value is.
#[test]
fn a_write_into_another_unit_is_refused() {
    let wrong =
        |change: fn(&mut ViewData)| refused(CAUSE_VALUE_WRITE, MAKER, |d| change(write(d, 0)));
    // One unit on, one element on, always unit 0, the unit of another number, half a unit a number.
    wrong(|v| v.write_units[0].offset.linear.constant = UNIT);
    wrong(|v| v.write_units[0].offset.linear.constant = 4);
    wrong(|v| v.write_units[0].offset.linear.terms.truncate(2));
    wrong(|v| v.write_units[0].offset.linear.terms[2] = param(UNIT, OTHER));
    wrong(|v| v.write_units[0].offset.linear.terms[2] = param(UNIT / 2, DEVICE_UNIT));
    // One element more than a unit has, and a second value after the first.
    wrong(|v| v.bounds[1].constant = NUMBERS + 1);
    wrong(|v| v.bounds[0].constant = 1);
    // A second write after a right one.
    refused(CAUSE_VALUE_WRITE, MAKER, |d| {
        d.contracts[0].events[0].writes.push(store(KEPT[0], OTHER))
    });
}

/// **A value that is left in no unit, or not whole, or that the plan says of another step.**
#[test]
fn a_plan_that_does_not_say_the_value_is_refused() {
    refused(CAUSE_VALUE_LEFT, MAKER, |d| d.plans[MAKER].exit.clear());
    let said = |change: fn(&mut ViewData, &mut TargetData)| {
        refused(CAUSE_VALUE_LEFT, MAKER, |d| {
            let (v, t) = of(&mut d.plans[MAKER].exit[0]);
            change(v, t);
        });
    };
    said(|v, _| v.bounds[1].constant = NUMBERS / 2);
    said(|v, _| v.guards.push(word(-1, 1, ROWS)));
    said(|v, _| v.cells[0].offset.linear.terms[1] = param(UNIT / 2, DEVICE_UNIT));
    said(|_, t| t.index.linear.constant = 1);
    said(|_, t| t.group.linear.constant = -1);
    // Said twice, in two units.
    refused(CAUSE_VALUE_LEFT, MAKER, |d| {
        d.plans[MAKER].exit.push(left(KEPT[0], OTHER))
    });
}

/// **A number that may say a unit which the store does not have**, and one that the plan does not
/// have.
#[test]
fn a_number_behind_the_last_unit_is_refused() {
    refused(CAUSE_VALUE_ROOM, MAKER, |d| {
        d.plans[MAKER].frame.params[DEVICE_UNIT as usize].1 = UNITS
    });
    refused(CAUSE_VALUE_ROOM, MAKER, |d| {
        d.plans[MAKER].frame.params[DEVICE_UNIT as usize].0 = -1
    });
    refused(CAUSE_VALUE_ROOM, MAKER, |d| {
        of(&mut d.plans[MAKER].exit[0]).0.cells[0]
            .offset
            .linear
            .terms[1] = param(UNIT, 9);
    });
}

/// **Whose values a plan makes**, which the session holds against the kind that it notes.
#[test]
fn a_plan_makes_the_values_of_one_kind() {
    let mut d = deployment();
    assert_eq!(
        [MAKER, READER, APART].map(|p| made_kind_x(&d, p)),
        [Ok(Some(0)), Ok(None), Ok(None)]
    );
    // A second kind; a value that no plan reads, which nobody would notice; and a plan of two
    // kinds.
    d.plans[READER].entry.push(read(SECOND, GROUP - 1));
    d.plans[APART].exit = vec![left(SECOND, OTHER)];
    assert_eq!(
        [MAKER, APART].map(|p| made_kind_x(&d, p)),
        [Ok(Some(0)), Ok(Some(1))]
    );
    d.plans[APART].exit = vec![left(SCRATCH, DEVICE_UNIT)];
    assert_eq!(made_kind_x(&d, APART), Ok(None));
    d.plans[MAKER].exit.push(left(SECOND, DEVICE_UNIT));
    assert_eq!(made_kind_x(&d, MAKER), Err(2));
}

/// **A plan that serves and writes over the kept values.**
#[test]
fn a_plan_that_writes_over_a_value_is_refused() {
    refused(CAUSE_VALUE_LEFT, APART, |d| {
        d.contracts.push(contract(vec![bytes(KEPT[0])]));
        d.plans[APART].units.push(unit(3));
    });
}

#[test]
fn a_value_that_no_plan_makes_is_refused() {
    refused(CAUSE_VALUE_UNMADE, READER, |d| {
        d.plans[MAKER].units.clear();
        d.plans[MAKER].exit.clear();
    });
}

/// **One card's half of a value.** Each entry fact alone has a plan that makes it and every other
/// leaves it alone; and yet a row on card 2 would read, in a unit that card 1 has filled anew, the
/// value of another request.
#[test]
fn a_value_made_on_one_card_alone_is_refused() {
    refused(CAUSE_VALUE_PART, MAKER, |d| {
        d.plans[MAKER].units.truncate(1);
        d.plans[MAKER].exit.truncate(1);
        d.plans[APART].units = vec![unit(1)];
        d.plans[APART].exit = vec![left(KEPT[1], DEVICE_UNIT)];
    });
}

/// **The two cards in the units of two numbers**: whoever keeps count of the units knows of one.
#[test]
fn a_value_in_the_units_of_two_numbers_is_refused() {
    refused(CAUSE_VALUE_PART, MAKER, |d| {
        *write(d, 1) = store(KEPT[1], OTHER);
        d.plans[MAKER].exit[1] = left(KEPT[1], OTHER);
    });
}

/// A second kind has a plan of its own, and leaves the first kind's store alone.
#[test]
fn a_second_kind_has_a_plan_of_its_own() {
    let second = |d: &mut DeploymentData| {
        d.plans[READER].entry.push(read(SECOND, GROUP - 1));
        d.contracts.push(contract(vec![store(SECOND, OTHER)]));
        d.plans[APART].units = vec![unit(3)];
        d.plans[APART].exit = vec![left(SECOND, OTHER)];
    };
    taken(second);
    // Of one kind they would be two halves.
    refused(CAUSE_VALUE_PART, MAKER, |d| {
        second(d);
        d.plans[READER].entry[2] = read(SECOND, GROUP);
    });
}

/// **A plan's facts read the tables that the session fills**: a unit out of another column, or a
/// kind that the rows are not told of, is found at the fact.
#[test]
fn a_fact_that_reads_another_table_is_found() {
    let at = |at| TableAt { buf: WORDS, at };
    let tables = |kind, has, unit| {
        Some(ValueUnitTables {
            kind,
            has: at(has),
            unit: at(unit),
            rows: ROWS as u32,
        })
    };
    let mut d = deployment();
    assert_eq!(
        reads_value_tables_x(&d, READER, &tables(0, ROWS, 0)),
        Ok(())
    );
    assert_eq!(reads_value_tables_x(&d, MAKER, &None), Ok(()));
    for other in [
        tables(0, ROWS, 1),
        tables(0, 0, 0),
        tables(1, ROWS, 0),
        None,
    ] {
        assert_eq!(reads_value_tables_x(&d, READER, &other), Err(0));
    }
    // A table with a word less than the record may have rows.
    let short = tables(0, ROWS, 0).map(|t| ValueUnitTables {
        rows: ROWS as u32 - 1,
        ..t
    });
    assert_eq!(reads_value_tables_x(&d, READER, &short), Err(0));
    // The second card's fact alone takes its unit elsewhere.
    of(&mut d.plans[READER].entry[1]).0.cells[0].offset.words[0]
        .1
        .index
        .constant = 1;
    assert_eq!(
        reads_value_tables_x(&d, READER, &tables(0, ROWS, 0)),
        Err(1)
    );
}

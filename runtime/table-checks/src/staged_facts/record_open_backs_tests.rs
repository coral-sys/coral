//! One unit whose port reads the step before each batch token, counted by the word `has` of a
//! store: once as it should be, and then with one thing about it wrong.
use super::{check_unit, PreviousStepFault, RefusedPreviousStep};
use crate::staged_facts::record_states::{StoreTableSet, StoreCopy, StoreTables};
use coral_collections::ragged::Ragged;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;

const I32: WordKindData = WordKindData::I32;

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn number(c: i64) -> AffineData {
    AffineData {
        linear: lin(c),
        words: vec![],
    }
}

/// Entry `t` of the table at word `at` of buffer `buf`, for batch token `t`.
fn word(buf: u64, at: i64, kind: WordKindData) -> AffineData {
    let index = LinearData {
        constant: at,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: vec![],
    };
    AffineData {
        linear: lin(0),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(buf),
                index,
                kind,
            },
        )],
    }
}

/// The words of a class of 4 batched requests in buffer `buf`.
fn at(buf: u64) -> StoreTableSet {
    let table = |at| TableAt { buf, at };
    StoreTableSet {
        from: table(0),
        to: table(4),
        has: table(8),
        cell: None,
        kind: I32,
        has_kind: I32,
        requests: 4,
        keeps: 1,
        cut: None,
    }
}

/// A store whose words lie in inbox 5.
fn store() -> StoreTables {
    StoreTables {
        inbox: at(5),
        live: 0,
        starts: None,
        pieces: false,
    }
}

/// A copy of them in buffer `buf` of a GPU, uploaded by unit `unit`.
fn copy(buf: u64, unit: u32) -> StoreCopy {
    StoreCopy {
        at: at(buf),
        upload: (unit, 0),
    }
}

/// What a test can change: the contract, the keys of its two ports, the plan's stores and the
/// copies of each and the unit's number.
struct Case {
    k: ContractData,
    b: BindingData,
    recurrent_states: Vec<Option<StoreTables>>,
    copies: Vec<Vec<StoreCopy>>,
    unit: usize,
}

/// Checks the unit after the upload. Port 0 reads its own row's step. Port 1 reads the step before,
/// by the word `has` of the second store in the list; the plan does not have the first store.
fn case(change: impl FnOnce(&mut Case)) -> Result<(), (usize, PreviousStepFault)> {
    let view = || ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    };
    let port = |members| PortData {
        view: view(),
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let key = |group| TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: number(group),
        index: number(0),
        element: number(0),
        pin: None,
    };
    let mut c = Case {
        k: ContractData {
            events: vec![],
            items: number(1),
            inputs: vec![port(number(1)), port(word(7, 8, I32))],
            body: vec![],
            outputs: vec![],
        },
        b: BindingData {
            body_nodes: vec![],
            item_group: number(-2),
            item_index: number(0),
            inputs: vec![key(-2), key(-3)],
            outputs: vec![],
        },
        recurrent_states: vec![None, Some(store())],
        copies: vec![vec![], vec![copy(7, 2)]],
        unit: 3,
    };
    change(&mut c);
    let mut copies = Ragged::new();
    c.copies.iter().for_each(|of| copies.push_row(of));
    check_unit(&c.k, &c.b, &c.recurrent_states, &copies, c.unit).map_err(
        |RefusedPreviousStep { unit, port, why }| {
            assert_eq!(unit, c.unit);
            (port, why)
        },
    )
}

#[test]
fn a_port_that_goes_by_a_stores_word_passes() {
    assert_eq!(case(|_| {}), Ok(()));
    let another = |c: &mut Case| {
        c.recurrent_states.push(Some(store()));
        c.copies.push(vec![copy(9, 2)]);
    };
    assert_eq!(case(another), Ok(()), "another store beside it");
    let no_such_port = |c: &mut Case| {
        c.b.inputs.truncate(1);
        c.recurrent_states.clear();
        c.copies.clear();
    };
    assert_eq!(
        case(no_such_port),
        Ok(()),
        "a plan that reads no step before asks for no store"
    );
}

#[test]
fn a_port_that_counts_by_another_table_is_refused_and_not_passed_over() {
    let table = Err((1, PreviousStepFault::Table));
    assert_eq!(
        case(|c| c.k.inputs[1].members = word(5, 8, I32)),
        table,
        "the inbox, which the kernel does not read"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members = word(7, 0, I32)),
        table,
        "the word `from`"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members = word(7, 8, WordKindData::U8)),
        table,
        "bytes of the same table"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members = number(1)),
        table,
        "every row, also one without a step before"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members.words[0].0 = 2),
        table,
        "twice the word"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members.linear.constant = 1),
        table,
        "one more than the word"
    );
    let no_store = |c: &mut Case| (c.recurrent_states[1], c.copies[1]) = (None, vec![]);
    assert_eq!(case(no_store), table, "the plan does not have the store");
    assert_eq!(
        case(|c| c.k.inputs.truncate(1)),
        table,
        "a key without a port"
    );
}

/// The same term, read at the row that the contract pins, is another row's word.
#[test]
fn a_pinned_port_is_refused() {
    let pin = PinData {
        guards: vec![],
        count: lin(1),
    };
    assert_eq!(
        case(|c| c.k.inputs[1].pin = Some(pin)),
        Err((1, PreviousStepFault::Pin))
    );
}

/// If the key is pinned too, the port reads the step before a request's piece, which the session's
/// startup checks (`names::pieces_read_by_tables`).
#[test]
fn a_port_with_a_pinned_key_is_not_asked_here() {
    let pinned = |c: &mut Case| {
        let pin = PinData {
            guards: vec![],
            count: lin(1),
        };
        c.k.inputs[1].pin = Some(pin.clone());
        c.b.inputs[1].pin = Some(pin);
        c.recurrent_states.clear();
        c.copies.clear();
    };
    assert_eq!(case(pinned), Ok(()));
}

#[test]
fn a_port_before_the_upload_or_of_rows_of_several_steps_is_refused() {
    assert_eq!(
        case(|c| c.unit = 2),
        Err((1, PreviousStepFault::Upload)),
        "the upload's own unit"
    );
    assert_eq!(
        case(|c| c.unit = 1),
        Err((1, PreviousStepFault::Upload)),
        "the words of the record before"
    );
    let starts = Some((TableAt { buf: 5, at: 12 }, I32));
    let several = |c: &mut Case| c.recurrent_states[1] = Some(StoreTables { starts, ..store() });
    assert_eq!(case(several), Err((1, PreviousStepFault::Starts)));
}

/// Two GPUs, each with a copy of the store's words: unit 2 uploads buffer 7 and unit 4 uploads
/// buffer 8. A port may read either copy, after that copy's own upload.
#[test]
fn a_port_goes_by_the_copy_that_it_reads_and_waits_for_that_ones_upload() {
    let on_two = |unit, buf| {
        case(|c| {
            c.copies[1].push(copy(8, 4));
            c.k.inputs[1].members = word(buf, 8, I32);
            c.unit = unit;
        })
    };
    assert_eq!(
        (on_two(3, 7), on_two(5, 7), on_two(5, 8)),
        (Ok(()), Ok(()), Ok(()))
    );
    assert_eq!(
        on_two(3, 8),
        Err((1, PreviousStepFault::Upload)),
        "the second GPU's copy still has the record before's words"
    );
    assert_eq!(
        on_two(5, 9),
        Err((1, PreviousStepFault::Table)),
        "a third buffer, which nobody checked"
    );
}

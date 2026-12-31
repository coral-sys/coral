//! Tests of one unit with a port that takes the step before its request's piece, by the tables of a
//! store: once correct, and then with one thing wrong each time.
use super::{check_unit, PieceCause, PieceRefused};
use coral_runtime_table_checks::staged_facts::record_states::{StoreTableSet, StoreCopy, StoreTables};
use coral_collections::ragged::Ragged;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_ir::plugin::links::Links;
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;

const I32: WordKindData = WordKindData::I32;
/// The parameter that counts the batched requests, and the one that counts the batch tokens.
const ROWS: u64 = 0;
const TOKENS: u64 = 1;
/// Where two of the store's tables start: `has`, and the table of each request's first batch token.
const HAS: i64 = 8;
const STARTS: i64 = 12;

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

fn entry(buf: u64, at: i64, dim: u64) -> WordData {
    let index = LinearData {
        constant: at,
        terms: vec![(1, VarData::Dim(dim))],
        stride_terms: vec![],
    };
    WordData {
        buffer: BufferIx(buf),
        index,
        kind: I32,
    }
}

/// Entry `r` of the table at word `at` of buffer `buf`, for the pinned request `r`.
fn word(buf: u64, at: i64) -> AffineData {
    AffineData {
        linear: lin(0),
        words: vec![(1, entry(buf, at, 3))],
    }
}

/// `k + c * t`, plus `s` times entry `r` of the table at `at`.
fn guard(k: i64, c: i64, s: i64, buf: u64, at: i64) -> AffineData {
    let linear = LinearData {
        constant: k,
        terms: vec![(c, VarData::Dim(0))],
        stride_terms: vec![],
    };
    AffineData {
        linear,
        words: vec![(s, entry(buf, at, 3))],
    }
}

fn count(p: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    }
}

/// The request that batch token `t` belongs to: `t - starts[r]` and `starts[r + 1] - t - 1` are at
/// least 0.
fn pin(buf: u64) -> PinData {
    PinData {
        guards: vec![
            guard(0, 1, -1, buf, STARTS),
            guard(-1, -1, 1, buf, STARTS + 1),
        ],
        count: count(ROWS),
    }
}

/// The tables of a store in buffer `buf`, with 4 rows each.
fn at(buf: u64) -> StoreTableSet {
    let table = |at| TableAt { buf, at };
    StoreTableSet {
        from: table(0),
        to: table(4),
        has: table(HAS),
        cell: None,
        kind: I32,
        has_kind: I32,
        requests: 4,
        keeps: 1,
        cut: None,
    }
}

/// A store whose tables lie in inbox 5.
fn store() -> StoreTables {
    StoreTables {
        inbox: at(5),
        live: ROWS,
        starts: Some((TableAt { buf: 5, at: STARTS }, I32)),
        pieces: false,
    }
}

/// A copy of these tables in buffer `buf` of a GPU, which unit `unit` uploads.
fn copy(buf: u64, unit: u32) -> StoreCopy {
    StoreCopy {
        at: at(buf),
        upload: (unit, 0),
    }
}

fn links() -> Links {
    let node = NodeIx(0);
    Links {
        across: 3,
        within: 3,
        kept: vec![],
        input_edge: 3,
        input_node: node,
        input_first: true,
        input_stage: 0,
        first_stage: 0,
        stage: 0,
        fed: true,
        feed: None,
        output: node,
        leaves: vec![],
        load_edge: 1,
        load_stage: 0,
        aux_input_kinds: Vec::new(),
    }
}

/// What a test may change: the contract, the keys of its two ports, the plan's stores and the
/// copies of each, the rule's links, and the unit's index.
struct Case {
    k: ContractData,
    b: BindingData,
    recurrent_states: Vec<Option<StoreTables>>,
    copies: Vec<Vec<StoreCopy>>,
    l: Links,
    unit: usize,
}

impl Case {
    /// Inserts one more store, with one copy, at index `g`.
    fn insert(&mut self, g: usize, copy: StoreCopy) {
        self.recurrent_states.insert(g, Some(store()));
        self.copies.insert(g, vec![copy]);
    }

    /// Changes the pin of the port in the contract and in the key, in the same way.
    fn pins(&mut self, change: impl Fn(&mut PinData)) {
        change(self.k.inputs[1].pin.as_mut().expect("the contract's pin"));
        change(self.b.inputs[1].pin.as_mut().expect("the key's pin"));
    }
}

/// The check of a unit after the upload. Port 0 takes the step of its own batch token, and port 1
/// the step before the piece, by the second store in the list. The plan does not have the first
/// store.
fn case(change: impl FnOnce(&mut Case)) -> Result<(), (usize, PieceCause)> {
    let view = || ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    };
    let port = |members, pin| PortData {
        view: view(),
        members,
        zero: vec![],
        mirror: None,
        pin,
    };
    let key = |group, index, pin| TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: number(group),
        index,
        element: number(0),
        pin,
    };
    let mut c = Case {
        k: ContractData {
            events: vec![],
            items: number(1),
            inputs: vec![port(number(1), None), port(word(7, HAS), Some(pin(7)))],
            body: vec![],
            outputs: vec![],
        },
        b: BindingData {
            body_nodes: vec![],
            item_group: number(-2),
            item_index: number(0),
            inputs: vec![
                key(-2, number(0), None),
                key(-3, word(7, STARTS), Some(pin(7))),
            ],
            outputs: vec![],
        },
        recurrent_states: vec![None, Some(store())],
        copies: vec![vec![], vec![copy(7, 2)]],
        l: links(),
        unit: 3,
    };
    change(&mut c);
    let mut copies = Ragged::new();
    c.copies.iter().for_each(|of| copies.push_row(of));
    check_unit(&c.k, &c.b, &c.l, &c.recurrent_states, &copies, c.unit).map_err(
        |PieceRefused { unit, port, why }| {
            assert_eq!(unit, c.unit);
            (port, why)
        },
    )
}

fn refused(why: PieceCause) -> Result<(), (usize, PieceCause)> {
    Err((1, why))
}

#[test]
fn a_port_that_goes_by_a_stores_tables_passes() {
    assert_eq!(case(|_| {}), Ok(()));
    assert_eq!(
        case(|c| c.insert(1, copy(9, 2))),
        Ok(()),
        "another store ahead of it"
    );
    // Two stores share one table of starts, and the port counts by the word of the second.
    let shared = |c: &mut Case| {
        let mut first = copy(7, 2);
        first.at.has.at = 20;
        c.insert(1, first);
    };
    assert_eq!(case(shared), Ok(()), "the starts of two stores");
    // Another check covers a port without a pin (`record_open_backs`), and a port with another key.
    assert_eq!(case(|c| c.b.inputs[1].pin = None), Ok(()));
    let chain = |c: &mut Case| {
        c.b.inputs[1].group = AffineData {
            linear: LinearData {
                terms: vec![(1, VarData::Dim(3))],
                ..lin(0)
            },
            words: vec![],
        };
        c.recurrent_states.clear();
        c.copies.clear();
        c.l.across = 0;
    };
    assert_eq!(case(chain), Ok(()));
}

#[test]
fn an_index_that_is_not_the_first_row_of_the_piece_is_refused() {
    let table = refused(PieceCause::Table);
    assert_eq!(
        case(|c| c.b.inputs[1].index = word(7, STARTS + 1)),
        table,
        "the first row of the next request's piece"
    );
    assert_eq!(
        case(|c| c.b.inputs[1].index = word(5, STARTS)),
        table,
        "the inbox, which the kernel does not read"
    );
    assert_eq!(
        case(|c| c.b.inputs[1].index = word(7, HAS)),
        table,
        "another table of the store"
    );
    assert_eq!(
        case(|c| c.b.inputs[1].index.words[0].1.index.terms[0].1 = VarData::Dim(0)),
        table,
        "at the token row, not at its request"
    );
    assert_eq!(
        case(|c| c.b.inputs[1].index.linear.constant = -1),
        table,
        "one row before the piece"
    );
    let no_store = |c: &mut Case| (c.recurrent_states[1], c.copies[1]) = (None, vec![]);
    assert_eq!(case(no_store), table, "the plan does not have the store");
    let single = |c: &mut Case| {
        c.recurrent_states[1] = Some(StoreTables {
            starts: None,
            ..store()
        })
    };
    assert_eq!(
        case(single),
        table,
        "a store whose rows run one step each has no table of starts"
    );
    assert_eq!(
        case(|c| c.k.inputs.truncate(1)),
        table,
        "a key without a port"
    );
}

#[test]
fn a_count_that_is_not_the_requests_own_word_is_refused() {
    let wrong = refused(PieceCause::Count);
    let other = |c: &mut Case| {
        c.insert(2, copy(9, 2));
        c.k.inputs[1].members = word(9, HAS);
    };
    assert_eq!(case(other), wrong, "the word of another store");
    assert_eq!(
        case(|c| c.k.inputs[1].members = word(7, HAS + 1)),
        wrong,
        "the word of the next request"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members.words[0].1.index.terms[0].1 = VarData::Dim(0)),
        wrong,
        "the word at the token row's number"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members = word(7, 0)),
        wrong,
        "the word `from`"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members = word(5, HAS)),
        wrong,
        "the inbox"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].members = number(1)),
        wrong,
        "every request, also one without a step before"
    );
}

#[test]
fn a_pin_that_is_not_the_token_rows_own_request_is_refused() {
    let wrong = refused(PieceCause::Pin);
    assert_eq!(
        case(|c| c.k.inputs[1].pin = None),
        wrong,
        "the contract pins no request"
    );
    assert_eq!(
        case(|c| c.k.inputs[1].pin = Some(pin(9))),
        wrong,
        "the contract pins another one"
    );
    assert_eq!(
        case(|c| c.pins(|p| p.guards.truncate(1))),
        wrong,
        "each request that starts at or before the row"
    );
    assert_eq!(
        case(|c| c.pins(|p| p.guards.swap(0, 1))),
        wrong,
        "the guards in another order"
    );
    assert_eq!(
        case(|c| c.pins(|p| *p = pin(5))),
        wrong,
        "by the starts of the inbox"
    );
    assert_eq!(
        case(|c| c.pins(|p| p.guards[1].linear.constant = 0)),
        wrong,
        "the next request's first row too"
    );
}

#[test]
fn a_range_that_is_not_the_batch_rows_is_refused() {
    let wrong = refused(PieceCause::Range);
    assert_eq!(
        case(|c| c.pins(|p| p.count = count(TOKENS))),
        wrong,
        "the token rows"
    );
    assert_eq!(
        case(|c| c.pins(|p| p.count = lin(4))),
        wrong,
        "the rows of the class, live or not"
    );
    assert_eq!(
        case(|c| c.pins(|p| p.count.constant = -1)),
        wrong,
        "all requests but the last"
    );
}

#[test]
fn a_port_before_the_upload_of_the_store_is_refused() {
    let wrong = refused(PieceCause::Upload);
    assert_eq!(case(|c| c.unit = 2), wrong, "the upload's own unit");
    assert_eq!(
        case(|c| c.unit = 1),
        wrong,
        "the tables of the record before"
    );
}

#[test]
fn a_rule_that_goes_back_along_another_edge_is_refused() {
    assert_eq!(case(|c| c.l.across = 4), refused(PieceCause::Edge));
}

/// Two GPUs, each with a copy of the store's tables: unit 2 uploads buffer 7, and unit 4 uploads
/// buffer 8. A port must take all three tables from one copy, after the upload of that copy.
#[test]
fn a_port_goes_by_one_copy_whole_and_waits_for_its_upload() {
    let on_two = |unit, starts, has| {
        case(|c| {
            c.copies[1].push(copy(8, 4));
            c.b.inputs[1].index = word(starts, STARTS);
            c.b.inputs[1].pin = Some(pin(starts));
            c.k.inputs[1].pin = Some(pin(starts));
            c.k.inputs[1].members = word(has, HAS);
            c.unit = unit;
        })
    };
    assert_eq!(
        (on_two(3, 7, 7), on_two(5, 7, 7), on_two(5, 8, 8)),
        (Ok(()), Ok(()), Ok(()))
    );
    assert_eq!(
        on_two(3, 8, 8),
        refused(PieceCause::Upload),
        "the second GPU's copy is not there yet"
    );
    assert_eq!(
        on_two(5, 8, 7),
        refused(PieceCause::Count),
        "the starts of one GPU and the word of the other"
    );
}

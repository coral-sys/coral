//! Rule::ReachingDefs, a word inside a name: the entry fact names request `r`'s state
//! `(-3, starts[r])` by the word in the inbox, a chunk's port names it by the word's copy on the
//! GPU, and the piece's alias says that the two words are equal. The whole tiny plan is checked
//! (`check_value_sources`); each refusal changes one thing in the honest plan.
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
use coral_plan_dataflow::nodes_order::{check_nodes_ordered, CAUSE_NODE_LATER};
use coral_plan_dataflow::reach_reindex::*;
use coral_plan_dataflow::reindex_words_x::*;
use coral_plan_dataflow::values_facts::*;
use coral_plan_dataflow::values_src::*;
use coral_spec::model::value::WordKindData;
use VarData::Dim as D;

/// The GPU's copy of `starts`, the inbox it comes from, and the states.
const TABLE: u64 = 0;
const INBOX: u64 = 1;
const STATE: u64 = 2;

/// The contracts: the copy, the chunk's reader, one writer of each block, and the unit that stores
/// the new states.
const COPY: u64 = 0;
const READ: u64 = 1;
const WRITE_INBOX: u64 = 2;
const WRITE_TABLE: u64 = 3;
const WRITE_STATE: u64 = 4;
const STORE: u64 = 5;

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

/// The request count, parameter 0 (1 to 4).
fn requests() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(0)))])
}

/// `constant + coef * starts[at]`, with the word in `buf`.
fn start(constant: i64, coef: i64, buf: u64, at: LinearData) -> AffineData {
    AffineData {
        linear: lin(constant, vec![]),
        words: vec![(
            coef,
            WordData {
                buffer: BufferIx(buf),
                index: at,
                kind: WordKindData::I32,
            },
        )],
    }
}

/// Coordinate `d` plus `c`.
fn dim(d: u64, c: i64) -> LinearData {
    lin(c, vec![(1, D(d))])
}

fn frame() -> FrameData {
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
        params: vec![(1, 4)],
        allocs: vec![block(64), block(64), block(128)],
        buffers: vec![whole(0), whole(1), whole(2)],
    }
}

fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, buf: u64, cell: LinearData) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buf),
        offset: AffineData {
            linear: cell.clone(),
            words: vec![],
        },
        width: 4,
    };
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The states, one of 8 elements a request: `(r, e)`.
fn states() -> ViewData {
    view(
        vec![requests(), lin(8, vec![])],
        vec![],
        STATE,
        lin(0, vec![(32, D(0)), (4, D(1))]),
    )
}

fn name(group: i64, index: AffineData, element: u64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(5),
            sub: 0,
        },
        group: aff(group, vec![]),
        index,
        element: aff(0, vec![(1, D(element))]),
        pin: None,
    }
}

/// The entry fact's name: the step before request `r`'s piece, by the inbox's word.
fn entry_name() -> TargetData {
    name(-3, start(0, 1, INBOX, dim(0, 0)), 1)
}

/// The pin of the chunk's port: request `r` has row `t` where `starts[r] <= t < starts[r + 1]`.
fn pin() -> PinData {
    let mut from = start(0, -1, TABLE, dim(3, 0));
    let mut to = start(-1, 1, TABLE, dim(3, 1));
    from.linear.terms = vec![(1, D(0))];
    to.linear.terms = vec![(-1, D(0))];
    PinData {
        guards: vec![from, to],
        count: requests(),
    }
}

/// The chunk's port `old`: `(t, j, e, r)` over 8 rows, where the pin's guards hold.
fn port() -> ViewData {
    let bounds = vec![lin(8, vec![]), lin(1, vec![]), lin(8, vec![]), requests()];
    view(
        bounds,
        pin().guards,
        STATE,
        lin(0, vec![(32, D(3)), (4, D(2))]),
    )
}

/// The port's name: the entry fact's, by the copy's word at the pinned request.
fn port_name() -> TargetData {
    TargetData {
        pin: Some(pin()),
        ..name(-3, start(0, 1, TABLE, dim(3, 0)), 2)
    }
}

/// "Word `d` of `x` is not below word `d` of `y`", for 16 words: one half of the copy's fact.
fn half(x: u64, y: u64) -> AssertData {
    let mut conclusion = start(0, 1, x, dim(0, 0));
    conclusion.words.extend(start(0, -1, y, dim(0, 0)).words);
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(16, vec![])],
        guards: vec![],
        conclusion,
    }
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
    let words = |buf| view(vec![lin(16, vec![])], vec![], buf, lin(0, vec![(4, D(0))]));
    let input = PortData {
        view: port(),
        members: aff(1, vec![]),
        zero: vec![],
        mirror: None,
        pin: Some(pin()),
    };
    let output = OutputData {
        view: states(),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    vec![
        contract(
            vec![words(TABLE)],
            vec![half(TABLE, INBOX), half(INBOX, TABLE)],
        ),
        ContractData {
            inputs: vec![input],
            ..contract(vec![], vec![])
        },
        contract(vec![words(INBOX)], vec![]),
        contract(vec![words(TABLE)], vec![]),
        contract(vec![states()], vec![]),
        ContractData {
            outputs: vec![output],
            ..contract(vec![states()], vec![])
        },
    ]
}

fn hints(hs: Vec<Vec<(i64, u64)>>) -> Vec<MultipliersData> {
    hs.into_iter()
        .map(|pairs| MultipliersData { pairs })
        .collect()
}

/// The two halves of the copy's fact, posted by unit `copy`.
fn copied(copy: u64) -> Vec<SrcData> {
    (0..2)
        .map(|index| SrcData::Post {
            unit: copy,
            event: 0,
            index,
        })
        .collect()
}

/// `starts[r]` in the table is `starts[r]` in the inbox: `r < 4` over the port's box (facts 6 and 7
/// are `r`'s box, fact 9 is `4 - S >= 0`).
fn alias() -> EqualBlockWordData {
    EqualBlockWordData {
        index: dim(3, 0),
        bound: 4,
        hints: hints(vec![vec![(1, 6)], vec![(1, 7), (1, 9)]]),
        pairs: vec![(0, 1)],
    }
}

/// The port's one piece from the entry fact: `(r, e)` is `(D3, D2)`; the copy's fact holds the
/// words of the guards.
fn port_piece(copy: u64) -> PieceData {
    let live = |c| FactInstanceData {
        fact: 0,
        map: ReindexData {
            sig: vec![dim(3, c)],
            hints: hints(vec![vec![(1, 6)], vec![(1, 7), (1, 9)]]),
        },
    };
    PieceData {
        src: ValSrcData::Entry(0),
        reindex: ReindexData {
            sig: vec![dim(3, 0), dim(2, 0)],
            hints: hints(vec![vec![(1, 6)], vec![(1, 7)], vec![(1, 4)], vec![(1, 5)]]),
        },
        facts: copied(copy),
        live: vec![live(0), live(1)],
        alias: vec![alias()],
    }
}

fn unit(contract: u64, inputs: Vec<TargetData>, outputs: Vec<TargetData>) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0, vec![]),
            item_index: aff(0, vec![]),
            inputs,
            outputs,
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

fn plan(
    units: Vec<UnitData>,
    exit: Vec<AssertData>,
    row: (Option<u64>, PieceData),
) -> DeploymentData {
    let (reader, piece) = row;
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
            entry: vec![AssertData::Stores {
                view: states(),
                target: entry_name(),
            }],
            exit,
            exit_srcs: vec![],
            frame: frame(),
            captured: None,
            hints: vec![ProofHint::Pieces {
                unit: reader.map(UnitIx),
                port: 0,
                guards: vec![],
                pieces: vec![piece],
            }],
        }],
    }
}

/// The plan that runs `before`, the copy, `between`, and the chunk's reader with the name `read`
/// and its piece `piece`.
fn chunk(
    before: &[u64],
    between: &[u64],
    read: TargetData,
    piece: impl Fn(&mut PieceData),
) -> DeploymentData {
    let mut units: Vec<UnitData> = before
        .iter()
        .chain(&[COPY])
        .chain(between)
        .map(|k| unit(*k, vec![], vec![]))
        .collect();
    let reader = units.len() as u64;
    units.push(unit(READ, vec![read], vec![]));
    let mut found = port_piece(before.len() as u64);
    piece(&mut found);
    plan(units, vec![], (Some(reader), found))
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    check_value_sources(
        d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut 0,
    )
}

fn failed(unit: Option<u64>, cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: unit.map(UnitIx),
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

/// The honest plan with the port's name `read`.
fn named(read: TargetData) -> Result<(), Refusal> {
    check(&chunk(&[], &[], read, |_| {}))
}

#[test]
fn a_port_that_names_the_state_by_the_copys_word_reads_the_entry_fact() {
    assert_eq!(named(port_name()), Ok(()));
}

#[test]
fn two_words_that_no_alias_joins_are_not_one() {
    assert_eq!(
        check(&chunk(&[], &[], port_name(), |p| p.alias.clear())),
        failed(Some(1), CAUSE_WORDS_NAME, vec![0])
    );
}

#[test]
fn an_alias_between_words_that_are_not_shown_equal_is_refused() {
    // One half of the copy's fact twice: the table's word is not below the inbox's, and nothing
    // more.
    let half = |p: &mut PieceData| p.alias[0].pairs = vec![(0, 0)];
    assert_eq!(
        check(&chunk(&[], &[], port_name(), half)),
        failed(Some(1), CAUSE_WORDS_ALIAS, vec![0])
    );
}

#[test]
fn the_word_of_the_next_request_is_refused() {
    let mut read = port_name();
    read.index = start(0, 1, TABLE, dim(3, 1));
    assert_eq!(named(read), failed(Some(1), CAUSE_WORDS_NAME, vec![0]));
}

#[test]
fn the_word_of_another_request_than_the_cells_is_refused() {
    // The cell is request `r`'s, the name's word is that of the request numbered as the row.
    let mut read = port_name();
    read.index = start(0, 1, TABLE, dim(0, 0));
    assert_eq!(named(read), failed(Some(1), CAUSE_WORDS_NAME, vec![0]));
}

#[test]
fn another_group_with_the_same_word_is_refused() {
    let mut read = port_name();
    read.group = aff(-2, vec![]);
    assert_eq!(named(read), failed(Some(1), CAUSE_REINDEX_TARGET, vec![0]));
}

#[test]
fn the_row_after_the_words_is_refused() {
    let mut read = port_name();
    read.index = start(1, 1, TABLE, dim(3, 0));
    assert_eq!(named(read), failed(Some(1), CAUSE_REINDEX_TARGET, vec![0]));
}

#[test]
fn a_name_with_one_word_more_is_refused() {
    let mut read = port_name();
    read.element.words = start(0, 0, TABLE, dim(3, 0)).words;
    assert_eq!(named(read), failed(Some(1), CAUSE_WORDS_NAME, vec![0]));
}

#[test]
fn a_copy_overwritten_before_the_reader_joins_no_words() {
    // Values: the piece, its fact, the writing unit and its event.
    let d = |k| chunk(&[], &[k], port_name(), |_| {});
    assert_eq!(
        check(&d(WRITE_TABLE)),
        failed(Some(2), CAUSE_FACT_WRITER, vec![0, 0, 1, 0])
    );
    assert_eq!(
        check(&d(WRITE_INBOX)),
        failed(Some(2), CAUSE_FACT_WRITER, vec![0, 0, 1, 0])
    );
}

#[test]
fn an_inbox_word_overwritten_before_the_copy_names_another_state() {
    // The copy's fact holds at the reader, but the entry fact named its state by the word that
    // stood there before.
    let d = chunk(&[WRITE_INBOX], &[], port_name(), |_| {});
    assert_eq!(check(&d), failed(Some(2), CAUSE_WRITER_BETWEEN, vec![0, 0]));
}

#[test]
fn a_state_overwritten_before_the_reader_is_refused() {
    let d = chunk(&[], &[WRITE_STATE], port_name(), |_| {});
    assert_eq!(check(&d), failed(Some(2), CAUSE_WRITER_BETWEEN, vec![1, 0]));
}

/// The same writer with so many facts that the question whether it meets the read is given up: it
/// is refused as before, and the refusal says that there is a limit to look at.
#[test]
fn a_question_that_is_given_up_is_refused_in_words_of_its_own() {
    let mut d = chunk(&[], &[WRITE_STATE], port_name(), |_| {});
    let asked = &mut d.contracts[usize::try_from(WRITE_STATE).expect("a place")].events[0].int_pre;
    // Each names a word of its own, and so makes the question an unknown longer.
    asked.extend((0..300).map(|at| AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: start(0, 1, TABLE, lin(at, vec![])),
    }));
    assert_eq!(
        check(&d),
        failed(Some(2), CAUSE_BETWEEN_GIVEN_UP, vec![1, 0])
    );
}

/// The last step of request `r`'s piece, by the word in `buf`.
fn last(buf: u64) -> TargetData {
    name(-2, start(-1, 1, buf, dim(0, 1)), 1)
}

/// The copy, then the unit that stores the new states by the copy's words; the exit fact names them
/// by the inbox's.
fn stored(exit: TargetData) -> Result<(), Refusal> {
    let row = PieceData {
        src: ValSrcData::Out {
            unit: UnitIx(1),
            output: 0,
        },
        reindex: ReindexData {
            sig: vec![dim(0, 0), dim(1, 0)],
            hints: hints(vec![vec![(1, 0)], vec![(1, 1)], vec![(1, 2)], vec![(1, 3)]]),
        },
        facts: copied(0),
        live: vec![],
        // `r + 1 < 5`: facts 0 and 1 are `r`'s box, fact 5 is `4 - S >= 0`. The chain goes from the
        // inbox to the table.
        alias: vec![EqualBlockWordData {
            index: dim(0, 1),
            bound: 5,
            hints: hints(vec![vec![(1, 0)], vec![(1, 1), (1, 5)]]),
            pairs: vec![(1, 0)],
        }],
    };
    let units = vec![
        unit(COPY, vec![], vec![]),
        unit(STORE, vec![], vec![last(TABLE)]),
    ];
    check(&plan(
        units,
        vec![AssertData::Stores {
            view: states(),
            target: exit,
        }],
        (None, row),
    ))
}

#[test]
fn an_exit_fact_whose_name_alone_reads_a_word_has_its_source() {
    assert_eq!(stored(last(INBOX)), Ok(()));
}

#[test]
fn an_exit_fact_that_names_the_next_requests_last_step_is_refused() {
    assert_eq!(
        stored(name(-2, start(-1, 1, INBOX, dim(0, 2)), 1)),
        failed(None, CAUSE_WORDS_ALIAS, vec![0])
    );
}

/// What the order check says of the honest plan when unit `maker` computes the state's node anew:
/// the reader itself, or a later unit. `edit` puts one fault in.
fn ordered(
    d: DeploymentData,
    maker: usize,
    edit: impl Fn(&mut DeploymentData),
) -> Result<(), Refusal> {
    let mut d = d;
    let k = d.plans[0].units[maker].contract.0 as usize;
    d.contracts[k].body = vec![BodyNodeData {
        op: 0,
        args: vec![],
        len: aff(8, vec![]),
    }];
    d.plans[0].units[maker].binding.body_nodes = vec![NodeIdData {
        base: NodeIx(5),
        sub: 0,
    }];
    edit(&mut d);
    check_nodes_ordered(
        &d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut 0,
    )
}

/// The chunk with a unit after it that stores the new states.
fn then_stored(before: &[u64], between: &[u64], piece: impl Fn(&mut PieceData)) -> DeploymentData {
    let mut d = chunk(before, between, port_name(), piece);
    d.plans[0]
        .units
        .push(unit(STORE, vec![], vec![last(TABLE)]));
    d
}

#[test]
fn a_pinned_port_named_by_a_word_comes_before_a_later_unit_of_its_node() {
    assert_eq!(ordered(then_stored(&[], &[], |_| {}), 2, |_| {}), Ok(()));
}

#[test]
fn the_unit_that_reads_the_old_state_may_write_the_new_one_over_it() {
    // The port is read at the unit's start; what the unit writes counts for the units after it.
    let writes =
        |d: &mut DeploymentData| d.contracts[READ as usize].events[0].writes = vec![states()];
    let d = || chunk(&[], &[], port_name(), |_| {});
    assert_eq!(ordered(d(), 1, writes), Ok(()));
    let mut written = d();
    writes(&mut written);
    assert_eq!(check(&written), Ok(()));
}

#[test]
fn a_pinned_port_without_a_hint_is_not_from_the_entry() {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(1)),
        contract: Some(ContractIx(READ)),
        buffer: None,
        port: Some(0),
        node: None,
    };
    let refused = Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_NODE_LATER,
        site,
        values: vec![2, 0],
    };
    assert_eq!(
        ordered(then_stored(&[], &[], |_| {}), 2, |d| d.plans[0]
            .hints
            .clear()),
        Err(refused)
    );
}

#[test]
fn a_unit_before_the_reader_that_writes_the_state_or_its_names_word_makes_it_no_entry_read() {
    let state = then_stored(&[], &[WRITE_STATE], |_| {});
    assert_eq!(
        ordered(state, 3, |_| {}),
        failed(Some(2), CAUSE_WRITER_BETWEEN, vec![1, 0])
    );
    let inbox = then_stored(&[WRITE_INBOX], &[], |_| {});
    assert_eq!(
        ordered(inbox, 3, |_| {}),
        failed(Some(2), CAUSE_WRITER_BETWEEN, vec![0, 0])
    );
    let table = then_stored(&[], &[WRITE_TABLE], |_| {});
    assert_eq!(
        ordered(table, 3, |_| {}),
        failed(Some(2), CAUSE_FACT_WRITER, vec![0, 0, 1, 0])
    );
}

#[test]
fn an_entry_fact_that_names_the_state_by_the_last_records_word_is_refused() {
    // At the record's start the GPU's copy still holds the starts of the record before; the copy
    // writes over them.
    let by_the_table = |d: &mut DeploymentData| {
        d.plans[0].entry[0] = AssertData::Stores {
            view: states(),
            target: name(-3, start(0, 1, TABLE, dim(0, 0)), 1),
        };
    };
    let refused = || failed(Some(1), CAUSE_WRITER_BETWEEN, vec![0, 0]);
    assert_eq!(
        ordered(then_stored(&[], &[], |_| {}), 2, by_the_table),
        refused()
    );
    let mut d = chunk(&[], &[], port_name(), |_| {});
    by_the_table(&mut d);
    assert_eq!(check(&d), refused());
}

#[test]
fn a_port_named_by_another_requests_start_is_not_from_the_entry() {
    let next = |d: &mut DeploymentData| {
        d.plans[0].units[1].binding.inputs[0].index = start(0, 1, TABLE, dim(3, 1))
    };
    let d = then_stored(&[], &[], |_| {});
    assert_eq!(
        ordered(d, 2, next),
        failed(Some(1), CAUSE_WORDS_NAME, vec![0])
    );
}

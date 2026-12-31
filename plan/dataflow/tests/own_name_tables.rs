//! `check_name_link` where each GPU has a copy of the step's tables of its own: one unit whose
//! items are all tokens of the step shows the link between a token's two names in the first GPU's
//! table, and the second GPU's reads ask it in theirs. Next to the honest plan stand those where
//! the second table is not the first one's twin where the link is asked, and those where no unit
//! names every token.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_rewrites::derived::{ExpansionNodes, NodesData};
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::fact_spans::build_card_spans;
use coral_plan_dataflow::own_name_end::check_name_link;
use coral_plan_dataflow::reach_values::NameLinkData;
use coral_plan_dataflow::values_index::{build_index, WriterIndex};
use coral_plan_dataflow::values_pieces::ReadAt;
use coral_spec::model::value::WordKindData;
use std::sync::Arc;
use VarData::{Dim, Param};

/// The pool of kept rows, the step's block of tables, a second such block, and what each of two
/// GPUs copied of the first.
const POOL: u64 = 0;
const BLOCK: u64 = 1;
const OTHER_BLOCK: u64 = 2;
const TABLES: [u64; 2] = [3, 4];
/// A second buffer of the second GPU.
const SECOND_TABLE: u64 = 5;

/// A block of tables, in 32-bit words: two lengths, four pages for each request, three starts, and
/// a word that no link reads.
const LENS_AT: i64 = 0;
const PAGES_AT: i64 = 2;
const STARTS_AT: i64 = 10;
const WORDS: i64 = 14;
/// The words up to the last start.
const READ_WORDS: i64 = 13;

/// How many tokens and how many requests the step has.
const TOKENS: ParamIx = ParamIx(0);
const REQUESTS: ParamIx = ParamIx(1);
const MOST_REQUESTS: i64 = 2;
/// Positions a page, pages a request, and both together.
const PER_PAGE: i64 = 4;
const PAGES: i64 = 4;
const LONGEST: i64 = PER_PAGE * PAGES;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn number(c: i64) -> AffineData {
    aff(lin(c, vec![]), vec![])
}

fn coordinate(d: u64) -> AffineData {
    aff(lin(0, vec![(1, Dim(d))]), vec![])
}

/// The 32-bit word `at + x` of `table`, `x` the coordinate `d`.
fn word(table: u64, at: i64, d: u64) -> WordData {
    WordData {
        buffer: BufferIx(table),
        index: lin(at, vec![(1, Dim(d))]),
        kind: WordKindData::I32,
    }
}

/// Where a link or a read finds the starts and the lengths: a buffer for each.
#[derive(Clone, Copy)]
struct Tables {
    starts: u64,
    lens: u64,
}

/// Both in one buffer.
fn in_one(table: u64) -> Tables {
    Tables {
        starts: table,
        lens: table,
    }
}

// ---------------------------------------------------------------- The link
/// Token `t` of request `s` is `(-2, t)` and `(s, t + lens[s] - starts[s + 1])`.
fn link(t: Tables) -> NameLinkData {
    let live = |p| lin(0, vec![(1, Param(p))]);
    let start = |more| word(t.starts, STARTS_AT + more, 1);
    NameLinkData {
        bounds: vec![live(TOKENS), live(REQUESTS)],
        guards: vec![
            aff(lin(0, vec![(1, Dim(0))]), vec![(-1, start(0))]),
            aff(lin(-1, vec![(-1, Dim(0))]), vec![(1, start(1))]),
        ],
        from: (number(-2), coordinate(0)),
        to: (
            coordinate(1),
            aff(
                lin(0, vec![(1, Dim(0))]),
                vec![(1, word(t.lens, LENS_AT, 1)), (-1, start(1))],
            ),
        ),
    }
}

// ---------------------------------------------------------------- The units
fn unit_of(events: Vec<EventData>) -> ContractData {
    ContractData {
        events,
        items: number(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn event(writes: Vec<ViewData>, int_pre: Vec<AssertData>, int_post: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre,
        int_post,
    }
}

/// Words `at` to `at + words` of buffer `to`.
fn words_of(to: u64, at: i64, words: i64) -> ViewData {
    let cells = || {
        vec![CellData {
            buffer: BufferIx(to),
            offset: aff(lin(4 * at, vec![(4, Dim(0))]), vec![]),
            width: 4,
        }]
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(words, vec![])],
        guards: vec![],
        cells: cells(),
        write_units: cells(),
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn each(bound: LinearData, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    }
}

fn once(conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// The unit that copies a block of tables from `from` to `to`, and leaves that the first `said`
/// words are the same.
fn copy(to: u64, from: u64, said: i64) -> ContractData {
    let at_least = |x, y| {
        each(
            lin(said, vec![]),
            aff(
                lin(0, vec![]),
                vec![(1, word(x, 0, 0)), (-1, word(y, 0, 0))],
            ),
        )
    };
    unit_of(vec![event(
        vec![words_of(to, 0, WORDS)],
        vec![],
        vec![at_least(to, from), at_least(from, to)],
    )])
}

/// A unit that writes the two lengths of `table`, and says nothing of them.
fn new_lens(table: u64) -> ContractData {
    unit_of(vec![event(
        vec![words_of(table, LENS_AT, MOST_REQUESTS)],
        vec![],
        vec![],
    )])
}

/// A unit that reads and writes no table: where it starts the link is asked.
fn idle() -> ContractData {
    unit_of(vec![event(vec![], vec![], vec![])])
}

/// The token's request, by the starts.
fn pin(t: Tables) -> PinData {
    PinData {
        guards: vec![
            aff(
                lin(0, vec![(1, Dim(0))]),
                vec![(-1, word(t.starts, STARTS_AT, 3))],
            ),
            aff(
                lin(-1, vec![(-1, Dim(0))]),
                vec![(1, word(t.starts, STARTS_AT + 1, 3))],
            ),
        ],
        count: lin(0, vec![(1, Param(REQUESTS))]),
    }
}

/// `more + t + lens[s] - starts[s + 1]`, and the terms beside.
fn up_to_token(t: Tables, more: i64, beside: Vec<(i64, VarData)>) -> AffineData {
    let mut terms = vec![(1, Dim(0))];
    terms.extend(beside);
    aff(
        lin(more, terms),
        vec![
            (1, word(t.lens, LENS_AT, 3)),
            (-1, word(t.starts, STARTS_AT + 1, 3)),
        ],
    )
}

/// **The unit that shows the link**: attention over all tokens of the step, by the tables `t`. Each
/// token reads the kept rows of its request up to its own.
fn attention(t: Tables) -> ContractData {
    let page = WordData {
        buffer: BufferIx(t.lens),
        index: lin(PAGES_AT, vec![(PAGES, Dim(3)), (1, Dim(4))]),
        kind: WordKindData::I32,
    };
    let mut guards = pin(t).guards;
    guards.extend([
        up_to_token(t, 0, vec![(-1, Dim(1))]),
        aff(
            lin(0, vec![(1, Dim(1)), (-PER_PAGE, Dim(4)), (-1, Dim(5))]),
            vec![],
        ),
        aff(
            lin(0, vec![(-1, Dim(1)), (PER_PAGE, Dim(4)), (1, Dim(5))]),
            vec![],
        ),
    ]);
    let all_tokens = || lin(0, vec![(1, Param(TOKENS))]);
    let live = || lin(0, vec![(1, Param(REQUESTS))]);
    let view = ViewData {
        rank: 6,
        bounds: vec![
            all_tokens(),
            lin(LONGEST, vec![]),
            lin(2, vec![]),
            live(),
            lin(PAGES, vec![]),
            lin(PER_PAGE, vec![]),
        ],
        guards,
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset: aff(lin(0, vec![(4, Dim(5)), (2, Dim(2))]), vec![(16, page)]),
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    };
    let start = |more| word(t.starts, STARTS_AT + more, 0);
    let len = || word(t.lens, LENS_AT, 0);
    let one = |index| WordData {
        buffer: BufferIx(t.starts),
        index,
        kind: WordKindData::I32,
    };
    let facts = vec![
        each(
            lin(MOST_REQUESTS, vec![]),
            aff(lin(0, vec![]), vec![(1, start(1)), (-1, start(0))]),
        ),
        once(aff(lin(0, vec![]), vec![(-1, one(lin(STARTS_AT, vec![])))])),
        once(aff(
            lin(0, vec![(-1, Param(TOKENS))]),
            vec![(1, one(lin(STARTS_AT, vec![(1, Param(REQUESTS))])))],
        )),
        each(
            lin(MOST_REQUESTS, vec![]),
            aff(lin(LONGEST, vec![]), vec![(-1, len())]),
        ),
        each(
            live(),
            aff(
                lin(0, vec![]),
                vec![(1, len()), (-1, start(1)), (1, start(0))],
            ),
        ),
    ];
    ContractData {
        items: aff(all_tokens(), vec![]),
        inputs: vec![PortData {
            view,
            members: up_to_token(t, 1, vec![]),
            zero: vec![],
            mirror: None,
            pin: Some(pin(t)),
        }],
        body: vec![BodyNodeData {
            op: 0,
            args: vec![OperandData::Input(0)],
            len: number(2),
        }],
        ..unit_of(vec![event(vec![], facts, vec![])])
    }
}

// ---------------------------------------------------------------- The plan
fn node() -> NodeIdData {
    NodeIdData {
        base: NodeIx(0),
        sub: 0,
    }
}

/// The names of an attention unit's items, tokens `first` on, and of what it reads by the tables
/// `t`; none of another unit.
fn binding(k: &ContractData, t: Tables, first: i64) -> BindingData {
    let reads = !k.inputs.is_empty();
    BindingData {
        body_nodes: if reads { vec![node()] } else { vec![] },
        item_group: number(-2),
        item_index: aff(lin(first, vec![(1, Dim(0))]), vec![]),
        inputs: if reads {
            vec![TargetData {
                node: node(),
                group: coordinate(3),
                index: coordinate(1),
                element: coordinate(2),
                pin: Some(pin(t)),
            }]
        } else {
            vec![]
        },
        outputs: vec![],
    }
}

/// A plan of the units `contracts`, one behind the other. Attention reads by `t` and names its
/// items from token `first` on.
fn plan(contracts: Vec<ContractData>, t: Tables, first: i64) -> DeploymentData {
    let units = contracts
        .iter()
        .zip(0..)
        .map(|(k, contract)| UnitData {
            contract: ContractIx(contract),
            binding: binding(k, t, first),
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        })
        .collect();
    let buffers = 0..=SECOND_TABLE;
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
        plans: vec![PlanData {
            units,
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![(1, 8), (1, MOST_REQUESTS)],
                allocs: buffers
                    .clone()
                    .map(|_| AllocData {
                        device: 0,
                        tiles: vec![lin(256, vec![])],
                    })
                    .collect(),
                buffers: buffers
                    .map(|alloc| BufferData {
                        alloc,
                        first: 0,
                        count: 1,
                    })
                    .collect(),
            },
            captured: None,
            hints: vec![],
        }],
        contracts,
    }
}

/// Whether the check shows the link `l` before unit `c` of the plan, or at its end if `c` is the
/// number of units.
fn is_shown(d: &DeploymentData, c: usize, l: &NameLinkData) -> bool {
    asked(d, c, l, &None).0
}

/// The same with the plan's index, which keeps what was asked of a link, and the steps that the
/// check took.
fn asked(
    d: &DeploymentData,
    c: usize,
    l: &NameLinkData,
    index: &Option<WriterIndex>,
) -> (bool, u64) {
    let mut steps = 0;
    let ns = NodesData {
        expansions: vec![ExpansionNodes {
            subs: vec![Some(NodeData {
                op: 0,
                inputs: vec![InputData {
                    source: node(),
                    edge: 0,
                    lo: 0,
                    hi: None,
                    pick: PickData::Each,
                }],
            })],
        }],
    };
    let read = ReadAt {
        q: 0,
        c,
        at: (None, 0),
        ns: &ns,
        spans: &build_card_spans(d, 0, &mut 0),
    };
    let shown = check_name_link(d, &read, l, index, &mut steps);
    (shown, steps)
}

fn index_of(d: &DeploymentData) -> Option<WriterIndex> {
    let index = build_index(d, 0, &Arc::new(SharedAnswers::new()), &mut 0);
    assert!(index.is_some());
    index
}

/// The unit that shows the link, the unit behind it, and the plan's end, in [`served`].
const SHOWS: usize = 2;
const READS: usize = 3;
const END: usize = 4;

/// Both GPUs' tables from one block, attention by the tables of GPU `shown`, and a unit behind it.
fn served(shown: usize) -> Vec<ContractData> {
    vec![
        copy(TABLES[0], BLOCK, WORDS),
        copy(TABLES[1], BLOCK, WORDS),
        attention(in_one(TABLES[shown])),
        idle(),
    ]
}

/// Whether the link in the second GPU's table is shown before unit `c`, if attention reads by the
/// first one's.
fn second_is_shown(units: Vec<ContractData>, c: usize) -> bool {
    is_shown(
        &plan(units, in_one(TABLES[0]), 0),
        c,
        &link(in_one(TABLES[1])),
    )
}

// ---------------------------------------------------------------- Honest
#[test]
fn a_link_shown_in_one_gpus_table_holds_in_the_others() {
    for (shown, by) in TABLES.into_iter().enumerate() {
        let d = plan(served(shown), in_one(by), 0);
        for c in [SHOWS, READS, END] {
            for (card, table) in TABLES.into_iter().enumerate() {
                assert!(
                    is_shown(&d, c, &link(in_one(table))),
                    "shown by GPU {shown}, asked by GPU {card} before unit {c}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------- The second table is another one
#[test]
fn a_table_from_another_block_has_no_link() {
    let mut units = served(0);
    units[1] = copy(TABLES[1], OTHER_BLOCK, WORDS);
    for c in [READS, END] {
        assert!(!second_is_shown(units.clone(), c), "before unit {c}");
    }
}

/// The table came from the one block, and the second GPU's lengths were written again before
/// attention: the starts are still the same.
#[test]
fn lengths_of_its_own_have_no_link() {
    let mut units = served(0);
    units.insert(SHOWS, new_lens(TABLES[1]));
    assert!(!second_is_shown(units, END + 1));
}

/// The lengths are written again behind the unit that shows the link: it holds up to there and no
/// longer.
#[test]
fn lengths_written_again_end_the_link() {
    let mut units = served(0);
    units.insert(READS, new_lens(TABLES[1]));
    assert!(
        second_is_shown(units.clone(), READS),
        "where they are written"
    );
    for c in [READS + 1, END + 1] {
        assert!(!second_is_shown(units.clone(), c), "before unit {c}");
    }
    // The first GPU's, by which attention read: nothing shows the link behind it, in neither table.
    let mut units = served(0);
    units.insert(READS, new_lens(TABLES[0]));
    let d = plan(units, in_one(TABLES[0]), 0);
    for table in TABLES {
        assert!(
            !is_shown(&d, END + 1, &link(in_one(table))),
            "buffer {table}"
        );
    }
}

#[test]
fn a_table_has_no_link_before_its_copy() {
    assert!(!second_is_shown(served(0), 1));
}

/// The link reads the start behind the last request, so a copy that is known up to the word before
/// it says too little; one that is known up to there says enough.
#[test]
fn each_word_of_the_link_is_one_of_the_copied() {
    for card in 0..2 {
        for (said, shown) in [(READ_WORDS, true), (READ_WORDS - 1, false)] {
            let mut units = served(0);
            units[card] = copy(TABLES[card], BLOCK, said);
            assert_eq!(
                second_is_shown(units, END),
                shown,
                "GPU {card}, {said} words"
            );
        }
    }
}

/// The limit of the check: it puts over one buffer, so a GPU whose starts and lengths lie in two
/// has no link by this way, though both came from the one block.
#[test]
fn starts_and_lengths_in_two_buffers_have_no_link() {
    let mut units = served(0);
    units.insert(SHOWS, copy(SECOND_TABLE, BLOCK, WORDS));
    let d = plan(units, in_one(TABLES[0]), 0);
    let end = END + 1;
    for t in [
        Tables {
            starts: TABLES[1],
            lens: SECOND_TABLE,
        },
        Tables {
            starts: SECOND_TABLE,
            lens: TABLES[1],
        },
    ] {
        assert!(!is_shown(&d, end, &link(t)));
    }
    assert!(is_shown(&d, end, &link(in_one(SECOND_TABLE))));
}

/// The copies' facts speak of 32-bit words.
#[test]
fn a_link_by_words_of_64_bits_is_not_shown() {
    let mut l = link(in_one(TABLES[1]));
    let d = plan(served(0), in_one(TABLES[0]), 0);
    assert!(is_shown(&d, END, &l));
    l.to.1.words[0].1.kind = WordKindData::I64;
    assert!(!is_shown(&d, END, &l));
}

// ---------------------------------------------------------------- No unit names every token
#[test]
fn a_plan_without_a_unit_over_all_tokens_shows_no_link() {
    let mut units = served(0);
    units[SHOWS] = idle();
    let without = plan(units, in_one(TABLES[0]), 0);
    // Attention names its items from the second token on, as a GPU does that has a part of them.
    let part = plan(served(0), in_one(TABLES[0]), 1);
    for (what, d) in [("none", without), ("a part of the tokens", part)] {
        for table in TABLES {
            assert!(!is_shown(&d, END, &link(in_one(table))), "{what}");
        }
    }
}

// ---------------------------------------------------------------- Asked again
/// The index keeps the answers of a plan. Attention reads by the first GPU's table, and the second
/// GPU's lengths are written again behind it. So one link holds everywhere; one holds up to there,
/// and in the first GPU's table alone; and one never. In either order, each question has the answer
/// that it has without an index, the second time too.
#[test]
fn a_link_that_is_asked_again_has_the_same_answer() {
    let mut units = served(0);
    units.insert(READS, new_lens(TABLES[1]));
    let d = plan(units, in_one(TABLES[0]), 0);
    let end = END + 1;
    let questions = [
        (TABLES[0], READS, true),
        (TABLES[0], end, true),
        (TABLES[1], end, false),
        (TABLES[1], READS, true),
        (TABLES[1], READS + 1, false),
        (SECOND_TABLE, READS, false),
        (SECOND_TABLE, end, false),
    ];
    for back in [false, true] {
        let index = index_of(&d);
        let mut order: Vec<_> = questions.iter().chain(&questions).collect();
        if back {
            order.reverse();
        }
        for (i, &(table, c, holds)) in order.into_iter().enumerate() {
            let l = link(in_one(table));
            assert_eq!(
                (asked(&d, c, &l, &index).0, is_shown(&d, c, &l)),
                (holds, holds),
                "question {i}, back {back}: buffer {table} before unit {c}"
            );
        }
    }
}

/// The second time it is the kept answer: a yes and a no each take fewer steps.
#[test]
fn a_link_is_looked_for_once_a_plan() {
    for (from, holds) in [(BLOCK, true), (OTHER_BLOCK, false)] {
        let mut units = served(0);
        units[1] = copy(TABLES[1], from, WORDS);
        let d = plan(units, in_one(TABLES[0]), 0);
        let index = index_of(&d);
        let l = link(in_one(TABLES[1]));
        let (first, again) = (asked(&d, END, &l, &index), asked(&d, END, &l, &index));
        assert_eq!((first.0, again.0), (holds, holds));
        assert!(
            again.1 < first.1,
            "from block {from}: {} steps, then {}",
            first.1,
            again.1
        );
    }
}

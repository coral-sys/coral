//! `check_name_link` where each GPU has a copy of the step's tables of its own: one unit whose
//! items are all tokens of the step shows the link between a token's two names in the first GPU's
//! table, and the second GPU's reads ask it in theirs. Next to the honest plan stand those where
//! the second table is not the first one's twin where the link is asked, and those where no unit
//! names every token.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_rewrites::derived::{ExpansionNodes, NodesData};
use coral_graph_rewrites::places::Places;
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
            subs: Places::of(
                vec![Some(NodeData {
                    op: 0,
                    inputs: vec![InputData {
                        source: node(),
                        edge: 0,
                        lo: 0,
                        hi: None,
                        pick: PickData::Each,
                    }],
                })],
                None,
            ),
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

// ---------------------------------------------------------------- A unit that stores the step's
// tokens itself
/// The positions of the request from before the step, `lens[s] - starts[s + 1] + starts[s]`, `more`
/// than that, and the terms beside.
fn before_the_step(t: Tables, more: i64, beside: Vec<(i64, VarData)>) -> AffineData {
    let mut a = up_to_token(t, more, vec![]);
    a.linear.terms = beside;
    a.words.push((1, word(t.starts, STARTS_AT, 3)));
    a
}

/// [`attention`] whose port ends before the step; its argument goes on from there with the unit's
/// own values, `count` members in all.
fn goes_on(t: Tables, count: AffineData) -> ContractData {
    let mut k = attention(t);
    let port = &mut k.inputs[0];
    port.view.guards[2] = before_the_step(t, -1, vec![(-1, Dim(1))]);
    port.members = before_the_step(t, 0, vec![]);
    k.body[0].args = vec![OperandData::Extended {
        init: 0,
        body: 0,
        count,
        own: OwnItemsData::up_to_reader(),
    }];
    k
}

/// Whether the link is shown before the unit `k`, which stands behind the two copies, before the
/// unit behind it, and at the plan's end; `change` is made to the unit first.
fn own_is_shown(k: ContractData, change: fn(&mut BindingData)) -> [bool; 3] {
    let t = in_one(TABLES[0]);
    let mut units = served(0);
    units[SHOWS] = k;
    let mut d = plan(units, t, 0);
    change(&mut d.plans[0].units[SHOWS].binding);
    [SHOWS, READS, END].map(|c| is_shown(&d, c, &link(t)))
}

#[test]
fn an_operand_that_goes_on_up_to_the_token_shows_the_link() {
    let t = in_one(TABLES[0]);
    let k = || goes_on(t, up_to_token(t, 1, vec![]));
    assert_eq!(own_is_shown(k(), |_| ()), [true; 3]);
    let mut units = served(0);
    units[SHOWS] = k();
    assert!(second_is_shown(units, END), "in the other GPU's table");
}

/// One member short, the last one is the step before the token's own.
#[test]
fn an_operand_with_another_count_shows_no_link() {
    let t = in_one(TABLES[0]);
    for more in [0, 2] {
        let k = goes_on(t, up_to_token(t, more, vec![]));
        assert_eq!(own_is_shown(k, |_| ()), [false; 3], "{more}");
    }
}

#[test]
fn an_operand_whose_port_names_another_request_shows_no_link() {
    let t = in_one(TABLES[0]);
    let k = || goes_on(t, up_to_token(t, 1, vec![]));
    let changes: [fn(&mut BindingData); 3] = [
        |b| b.inputs[0].group.linear.constant = 1,
        |b| b.inputs[0].index.linear.constant = 1,
        |b| b.item_index.linear.constant = 1,
    ];
    for (i, change) in changes.into_iter().enumerate() {
        assert_eq!(own_is_shown(k(), change), [false; 3], "change {i}");
    }
}

/// The operand reads a port that ends before the step, exactly there; and a port that ends there is
/// no whole read by itself.
#[test]
fn an_operand_goes_on_from_the_length_before_the_step_alone() {
    let t = in_one(TABLES[0]);
    let count = || up_to_token(t, 1, vec![]);
    let mut today = attention(t);
    today.body[0].args = goes_on(t, count()).body[0].args.clone();
    assert_eq!(own_is_shown(today, |_| ()), [false; 3], "today's port");
    for more in [-1, 1] {
        let mut k = goes_on(t, count());
        k.inputs[0].members = before_the_step(t, more, vec![]);
        assert_eq!(own_is_shown(k, |_| ()), [false; 3], "{more} more");
    }
    let mut alone = goes_on(t, count());
    alone.body[0].args = vec![OperandData::Input(0)];
    assert_eq!(own_is_shown(alone, |_| ()), [false; 3], "no operand");
}

// ---------------------------------------------------------------- The same behind a window
/// The step's other tables, behind the block: the first position that each token reads, the first
/// page that each request still lists, and how many positions it lists.
const LOW_AT: i64 = 16;
const FIRST_AT: i64 = 26;
const LISTED_AT: i64 = 30;
/// The most members of a token.
const WINDOW: i64 = 6;

/// `sum`, less the first position that the token reads.
fn from_low(t: Tables, sum: AffineData) -> AffineData {
    let mut a = sum;
    a.words.push((-1, word(t.lens, LOW_AT, 0)));
    a
}

/// What a read through a window asks of its tables, beside the facts of [`attention`].
fn window_facts(t: Tables) -> Vec<AssertData> {
    let live = |p| lin(0, vec![(1, Param(p))]);
    let start = |more| word(t.starts, STARTS_AT + more, 1);
    let (low, first) = (|| word(t.lens, LOW_AT, 0), |d| word(t.lens, FIRST_AT, d));
    let len = |d| word(t.lens, LENS_AT, d);
    let of_token = |more: Vec<AffineData>, conclusion| {
        let mut guards = vec![
            aff(lin(0, vec![(1, Dim(0))]), vec![(-1, start(0))]),
            aff(lin(-1, vec![(-1, Dim(0))]), vec![(1, start(1))]),
        ];
        guards.extend(more);
        AssertData::AllHold {
            rank: 2,
            bounds: vec![live(TOKENS), live(REQUESTS)],
            guards,
            conclusion,
        }
    };
    let kept = |linear, k: i64| aff(linear, vec![(k, len(1)), (-k, start(1)), (-k, low())]);
    vec![
        each(live(REQUESTS), aff(lin(0, vec![]), vec![(1, first(0))])),
        each(live(TOKENS), aff(lin(0, vec![]), vec![(1, low())])),
        each(
            live(REQUESTS),
            aff(
                lin(LONGEST, vec![]),
                vec![(-1, len(0)), (PER_PAGE, first(0))],
            ),
        ),
        each(
            live(REQUESTS),
            aff(
                lin(0, vec![]),
                vec![
                    (1, word(t.lens, LISTED_AT, 0)),
                    (-1, len(0)),
                    (PER_PAGE, first(0)),
                ],
            ),
        ),
        of_token(
            vec![],
            aff(lin(0, vec![]), vec![(1, low()), (-PER_PAGE, first(1))]),
        ),
        of_token(vec![], kept(lin(WINDOW - 1, vec![(-1, Dim(0))]), -1)),
        of_token(
            vec![aff(lin(-1, vec![]), vec![(1, low())])],
            kept(lin(1 - WINDOW, vec![(1, Dim(0))]), 1),
        ),
    ]
}

/// [`goes_on`] behind a window: the port has the positions from the first one that the token reads
/// up to the step, and the argument goes on from there to the token's own.
fn goes_on_in_window(t: Tables) -> ContractData {
    let mut k = goes_on(t, from_low(t, up_to_token(t, 1, vec![])));
    k.events[0].int_pre.extend(window_facts(t));
    let port = &mut k.inputs[0];
    port.members = from_low(t, before_the_step(t, 0, vec![]));
    port.view.bounds[1] = lin(WINDOW, vec![]);
    let g = &mut port.view.guards;
    g[2] = from_low(t, before_the_step(t, -1, vec![(-1, Dim(1))]));
    for (at, k) in [(3, 1), (4, -1)] {
        g[at].words = vec![
            (k, word(t.lens, LOW_AT, 0)),
            (-k * PER_PAGE, word(t.lens, FIRST_AT, 3)),
        ];
    }
    g.push(aff(
        lin(-1, vec![(-PER_PAGE, Dim(4)), (-1, Dim(5))]),
        vec![(1, word(t.lens, LISTED_AT, 3))],
    ));
    k
}

/// Member `j` is the position `j` behind the first one that the token reads.
fn named_from_low(b: &mut BindingData) {
    let low = word(TABLES[0], LOW_AT, 0);
    b.inputs[0].index.words = vec![(1, low)];
}

#[test]
fn an_operand_that_goes_on_through_a_window_shows_the_link() {
    let k = goes_on_in_window(in_one(TABLES[0]));
    assert_eq!(own_is_shown(k, named_from_low), [true; 3]);
}

/// One change of the unit, and what it says.
type Told = (&'static str, fn(&mut ContractData));

/// Each differs from the honest unit in one thing.
#[test]
fn an_operand_that_goes_on_through_another_window_shows_no_link() {
    let t = in_one(TABLES[0]);
    let changes: [Told; 12] = [
        ("the first position not taken away", |k| {
            k.inputs[0].members.words.pop();
        }),
        ("the request's first token twice", |k| {
            k.inputs[0].members.words[2].0 = 2
        }),
        ("the first position of the token before, in the port", |k| {
            k.inputs[0].members.words[3].1.index.constant -= 1
        }),
        ("the first position of the token before, in both", |k| {
            k.inputs[0].members.words[3].1.index.constant -= 1;
            count_of_all(k).words[2].1.index.constant -= 1;
        }),
        (
            "the first position of the token before, in the guard",
            |k| k.inputs[0].view.guards[2].words[3].1.index.constant -= 1,
        ),
        ("the first position not taken away in the guard", |k| {
            k.inputs[0].view.guards[2].words.pop();
        }),
        ("the first position not taken away in either", |k| {
            k.inputs[0].members.words.pop();
            k.inputs[0].view.guards[2].words.pop();
        }),
        ("one member less", |k| count_of_all(k).linear.constant = 0),
        ("one member more", |k| count_of_all(k).linear.constant = 2),
        ("the first position not in the count", |k| {
            count_of_all(k).words.pop();
        }),
        ("a window that moved and is not full", |k| {
            k.events[0].int_pre.pop();
        }),
        ("the port alone", |k| {
            k.body[0].args = vec![OperandData::Input(0)]
        }),
    ];
    for (what, change) in changes {
        let mut k = goes_on_in_window(t);
        change(&mut k);
        assert_eq!(own_is_shown(k, named_from_low), [false; 3], "{what}");
    }
    let k = || goes_on_in_window(t);
    assert_eq!(
        own_is_shown(k(), |_| ()),
        [false; 3],
        "the member's number alone"
    );
    let before: fn(&mut BindingData) = |b| {
        named_from_low(b);
        b.inputs[0].index.words[0].1.index.constant -= 1;
    };
    assert_eq!(
        own_is_shown(k(), before),
        [false; 3],
        "the name of the token before"
    );
}

/// The first of the host's words for how many positions of its window a token has from before the
/// step: none, where the window begins in the step.
const HAD_AT: i64 = 40;

/// [`goes_on_in_window`] whose port counts by the host's word.
fn goes_on_past_window(t: Tables) -> ContractData {
    let mut k = goes_on_in_window(t);
    k.inputs[0].members = aff(lin(0, vec![]), vec![(1, word(t.lens, HAD_AT, 0))]);
    k
}

/// The operand's count is held against the port's guard, whatever the port counts by.
#[test]
fn an_operand_goes_on_from_a_port_that_counts_by_the_hosts_word() {
    let t = in_one(TABLES[0]);
    assert_eq!(
        own_is_shown(goes_on_past_window(t), named_from_low),
        [true; 3]
    );
    let changes: [Told; 8] = [
        ("the word twice", |k| k.inputs[0].members.words[0].0 = 2),
        ("one more than the word", |k| {
            k.inputs[0].members.linear.constant = 1
        }),
        ("the word and the token's number", |k| {
            k.inputs[0].members.linear.terms = vec![(1, Dim(0))]
        }),
        ("no word", |k| k.inputs[0].members.words.clear()),
        (
            "the first position of the token before, in the guard",
            |k| k.inputs[0].view.guards[2].words[3].1.index.constant -= 1,
        ),
        ("a guard that ends at the token", |k| {
            k.inputs[0].view.guards[2]
                .linear
                .terms
                .insert(0, (1, Dim(0)));
            k.inputs[0].view.guards[2].words.remove(2);
        }),
        ("one member less", |k| count_of_all(k).linear.constant = 0),
        ("the operand counts by the word too", |k| {
            *count_of_all(k) = k.inputs[0].members.clone()
        }),
    ];
    for (what, change) in changes {
        let mut k = goes_on_past_window(t);
        change(&mut k);
        assert_eq!(own_is_shown(k, named_from_low), [false; 3], "{what}");
    }
}

/// The count of the operand that goes on.
fn count_of_all(k: &mut ContractData) -> &mut AffineData {
    match &mut k.body[0].args[0] {
        OperandData::Extended { count, .. } => count,
        _ => unreachable!("the argument goes on from the port"),
    }
}

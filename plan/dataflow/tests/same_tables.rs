//! `check_same_words`: the tables of two GPUs are one table where both were copied, slot by slot,
//! from one block of the step and nobody wrote either since. Next to the honest plan stand those
//! with one table that is not.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::card_rows::same_tables::{check_same_words, find_same_facts};
use coral_plan_dataflow::fact_spans::build_card_spans;
use coral_spec::model::value::WordKindData;

/// The step's block, a second block, and a slot and a table for each of two GPUs.
const BLOCK: u64 = 0;
const OTHER_BLOCK: u64 = 1;
const SLOTS: [u64; 2] = [2, 3];
const TABLES: [u64; 2] = [4, 5];
/// The words of each buffer.
const WORDS: u64 = 16;
/// The place from which the reading port compares its tables.
const FROM: i64 = 3;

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

/// Each of the first `words` words of `x` is at least that of `y`.
fn at_least(x: u64, y: u64, words: u64) -> AssertData {
    let word = |buffer| WordData {
        buffer: BufferIx(buffer),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(words as i64, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word(x)), (-1, word(y))],
        },
    }
}

/// The unit that copies the words of `from` to `to`, and leaves that the first `said` are the same.
fn copy(to: u64, from: u64, said: u64) -> ContractData {
    let cells = || {
        vec![CellData {
            buffer: BufferIx(to),
            offset: aff(lin(0, vec![(4, VarData::Dim(0))])),
            width: 4,
        }]
    };
    let written = ViewData {
        rank: 1,
        bounds: vec![lin(WORDS as i64, vec![])],
        guards: vec![],
        cells: cells(),
        write_units: cells(),
        codec: 0,
        lane: lin(0, vec![]),
    };
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![written],
            int_pre: vec![],
            int_post: vec![at_least(to, from, said), at_least(from, to, said)],
        }],
        items: aff(lin(0, vec![])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// A plan whose units are `contracts`, one behind the other.
fn plan(contracts: Vec<ContractData>) -> DeploymentData {
    let units = (0..contracts.len() as u64).map(|contract| UnitData {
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
    });
    let buffers = 0..=TABLES[1];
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
            units: units.collect(),
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: buffers
                    .clone()
                    .map(|_| AllocData {
                        device: 0,
                        tiles: vec![lin(4 * WORDS as i64, vec![])],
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

/// Both tables by way of their slots, from the blocks `from`.
fn filled(from: [u64; 2]) -> Vec<ContractData> {
    (0..2)
        .flat_map(|card| {
            [
                copy(SLOTS[card], from[card], WORDS),
                copy(TABLES[card], SLOTS[card], WORDS),
            ]
        })
        .collect()
}

/// Whether the two GPUs' tables have the same first `words` words behind all units of the plan.
fn same(contracts: Vec<ContractData>, words: u64) -> bool {
    let d = plan(contracts);
    let end = d.plans[0].units.len();
    let spans = build_card_spans(&d, 0, &mut 0);
    check_same_words(&d, 0, end, (TABLES[0], TABLES[1]), words, &spans, &mut 0)
}

#[test]
fn tables_from_one_block_are_the_same() {
    assert!(same(filled([BLOCK, BLOCK]), WORDS));
    assert!(same(filled([BLOCK, BLOCK]), 1));
}

#[test]
fn a_table_from_another_block_is_not() {
    assert!(!same(filled([BLOCK, OTHER_BLOCK]), WORDS));
    assert!(!same(filled([BLOCK, OTHER_BLOCK]), 1));
}

/// The upload runs before the fill of its slot: what it copied is from the step before.
#[test]
fn a_table_from_a_slot_of_the_step_before_is_not() {
    let mut units = filled([BLOCK, BLOCK]);
    units.swap(2, 3);
    assert!(!same(units, WORDS));
}

#[test]
fn a_table_that_was_written_since_is_not() {
    for written in [TABLES[1], TABLES[0], SLOTS[1], BLOCK] {
        let mut units = filled([BLOCK, BLOCK]);
        let mut late = copy(written, OTHER_BLOCK, WORDS);
        late.events[0].int_post = vec![];
        units.push(late);
        assert!(!same(units, WORDS), "buffer {written}");
    }
}

/// The two slots were filled from one block, but the block was another one by then.
#[test]
fn a_block_that_was_written_between_two_fills_is_not_one_block() {
    let mut units = filled([BLOCK, BLOCK]);
    let mut again = copy(BLOCK, OTHER_BLOCK, WORDS);
    again.events[0].int_post = vec![];
    units.insert(2, again);
    assert!(!same(units, WORDS));
}

/// One link says less than all words: those behind its length are not known.
#[test]
fn words_past_a_link_are_not_known() {
    let links = [
        (SLOTS[0], BLOCK),
        (TABLES[0], SLOTS[0]),
        (SLOTS[1], BLOCK),
        (TABLES[1], SLOTS[1]),
    ];
    for (short, (to, from)) in links.into_iter().enumerate() {
        let mut units = filled([BLOCK, BLOCK]);
        units[short] = copy(to, from, WORDS - 1);
        assert!(!same(units, WORDS), "link {short}");
    }
    let mut units = filled([BLOCK, BLOCK]);
    units[3] = copy(TABLES[1], SLOTS[1], WORDS - 1);
    assert!(same(units, WORDS - 1));
}

/// A copy that leaves only one half, or nothing, is no link.
#[test]
fn half_a_link_is_none() {
    for left in 0..2 {
        let mut units = filled([BLOCK, BLOCK]);
        units[3].events[0].int_post.truncate(left);
        assert!(!same(units, WORDS), "{left} facts");
    }
    assert!(!same(vec![], WORDS));
    assert!(!same(filled([BLOCK, BLOCK]), 0), "no word is asked");
}

/// A read that has a copy on the second GPU: the copy's guards compare its table with the first
/// GPU's at place `3 + r`, both ways.
fn reader(compared: [u64; 2]) -> ContractData {
    let mut k = copy(TABLES[0], TABLES[0], 1);
    k.events[0].writes = vec![];
    k.events[0].int_post = vec![];
    let word = |buffer| WordData {
        buffer: BufferIx(buffer),
        index: lin(FROM, vec![(1, VarData::Dim(1))]),
        kind: WordKindData::I32,
    };
    let [a, b] = compared;
    let guards = [(a, b), (b, a)]
        .into_iter()
        .map(|(x, y)| AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word(x)), (-1, word(y))],
        })
        .collect();
    let port = |mirror, guards| PortData {
        view: ViewData {
            rank: 2,
            bounds: vec![lin(1, vec![]), lin(4, vec![])],
            guards,
            cells: vec![],
            write_units: vec![],
            codec: 0,
            lane: lin(0, vec![]),
        },
        members: aff(lin(1, vec![])),
        zero: vec![],
        mirror,
        pin: None,
    };
    k.inputs = vec![port(None, vec![]), port(Some(0), guards)];
    k
}

/// The two tables of a fact, the place from which it speaks of their words, and of how many.
type Known = (u64, u64, i64, i64);

/// What the read may start with: the pairs of tables and the words that its facts speak of, or the
/// pair that is not one.
fn known_at_read(mut units: Vec<ContractData>) -> Result<Vec<Known>, (u64, u64)> {
    let u = units.len();
    units.push(reader([TABLES[1], TABLES[0]]));
    let d = plan(units);
    let spans = build_card_spans(&d, 0, &mut 0);
    let facts = find_same_facts(&d, 0, u, &spans, &mut 0)?;
    Ok(facts
        .iter()
        .filter_map(|f| match f {
            AssertData::AllHold {
                bounds, conclusion, ..
            } => Some((
                conclusion.words[0].1.buffer.0,
                conclusion.words[1].1.buffer.0,
                conclusion.words[0].1.index.constant,
                bounds[0].constant,
            )),
            _ => None,
        })
        .collect())
}

#[test]
fn a_read_starts_with_the_tables_that_its_own_guards_compare() {
    let (a, b, words) = (TABLES[1], TABLES[0], WORDS as i64);
    assert_eq!(
        known_at_read(filled([BLOCK, BLOCK])),
        Ok(vec![(a, b, FROM, words - FROM), (b, a, FROM, words - FROM)])
    );
    assert_eq!(known_at_read(filled([BLOCK, OTHER_BLOCK])), Err((a, b)));
    assert_eq!(known_at_read(vec![]), Err((a, b)));
}

/// A plan may print the two words of a guard in either order.
#[test]
fn the_order_of_a_guards_words_is_no_matter() {
    let mut units = filled([BLOCK, BLOCK]);
    let u = units.len();
    let mut read = reader([TABLES[1], TABLES[0]]);
    for g in &mut read.inputs[1].view.guards {
        g.words.reverse();
    }
    units.push(read);
    let d = plan(units);
    let spans = build_card_spans(&d, 0, &mut 0);
    let facts = find_same_facts(&d, 0, u, &spans, &mut 0);
    assert_eq!(facts.map(|f| f.len()), Ok(2));
}

/// One table came a word short: the facts end with it, so a port that reads the last word of the
/// block finds none for it.
#[test]
fn the_facts_end_with_the_shorter_copy() {
    let (a, b, short) = (TABLES[1], TABLES[0], WORDS as i64 - 1);
    for card in 0..2 {
        let mut units = filled([BLOCK, BLOCK]);
        units[2 * card + 1] = copy(TABLES[card], SLOTS[card], WORDS - 1);
        assert_eq!(
            known_at_read(units),
            Ok(vec![(a, b, FROM, short - FROM), (b, a, FROM, short - FROM)])
        );
    }
}

/// A port that compares two places of its tables: two facts from each. One that compares a word
/// behind the shorter copy is refused by the pair.
#[test]
fn the_facts_start_where_the_port_reads() {
    let (a, b, words) = (TABLES[1], TABLES[0], WORDS as i64);
    let asked = |other: i64| -> Result<Vec<i64>, (u64, u64)> {
        let mut units = filled([BLOCK, BLOCK]);
        let u = units.len();
        let mut read = reader([a, b]);
        let guards = &mut read.inputs[1].view.guards;
        let mut more = guards.clone();
        for w in more.iter_mut().flat_map(|g| &mut g.words) {
            w.1.index.constant = other;
        }
        guards.extend(more);
        units.push(read);
        let d = plan(units);
        let spans = build_card_spans(&d, 0, &mut 0);
        let facts = find_same_facts(&d, 0, u, &spans, &mut 0)?;
        Ok(facts
            .iter()
            .map(|f| match f {
                AssertData::AllHold { conclusion, .. } => conclusion.words[0].1.index.constant,
                _ => -1,
            })
            .collect())
    };
    assert_eq!(asked(1), Ok(vec![FROM, FROM, 1, 1]));
    assert_eq!(asked(FROM), Ok(vec![FROM, FROM]));
    assert_eq!(asked(words - 1), Ok(vec![FROM, FROM, words - 1, words - 1]));
    assert_eq!(asked(words), Err((a, b)));
}

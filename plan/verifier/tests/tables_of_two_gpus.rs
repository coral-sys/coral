//! `more_asked`, the tables of two GPUs: a unit whose mirrored port compares them may be asked by
//! the facts that they are equal, where uploads filled both from one block of the step. Those facts
//! never count for the words of a pin. Tables from two blocks refuse the plan by a cause of its
//! own, with the two buffers.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::static_bindings::MoreFacts;
use coral_plan_verifier::more_asked::{AskedOfUnits, TABLES_APART};
use coral_spec::model::value::WordKindData;

/// The step's block, another block, and the table of each GPU.
const BLOCK: u64 = 0;
const OTHER_BLOCK: u64 = 1;
const TABLES: [u64; 2] = [2, 3];
/// The words of each buffer.
const WORDS: i64 = 16;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn free(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// `x[at + dim] - y[at + dim]`.
fn difference(x: u64, y: u64, at: i64, dim: u64) -> AffineData {
    let word = |buffer| WordData {
        buffer: BufferIx(buffer),
        index: lin(at, vec![(1, VarData::Dim(dim))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, word(x)), (-1, word(y))],
    }
}

/// Each of the first `words` words of `x` is at least that of `y`.
fn at_least(x: u64, y: u64, words: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(words, vec![])],
        guards: vec![],
        conclusion: difference(x, y, 0, 0),
    }
}

fn view(rank: u64, cells: Vec<CellData>, guards: Vec<AffineData>) -> ViewData {
    ViewData {
        rank,
        bounds: vec![lin(WORDS, vec![]); rank as usize],
        guards,
        cells: cells.clone(),
        write_units: cells,
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn contract(
    writes: Vec<ViewData>,
    int_post: Vec<AssertData>,
    inputs: Vec<PortData>,
) -> ContractData {
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes,
            int_pre: vec![],
            int_post,
        }],
        items: free(lin(0, vec![])),
        inputs,
        body: vec![],
        outputs: vec![],
    }
}

/// The unit that copies `from` to `to` and leaves that the first `said` words are the same.
fn upload(to: u64, from: u64, said: i64) -> ContractData {
    let cell = CellData {
        buffer: BufferIx(to),
        offset: free(lin(0, vec![(4, VarData::Dim(0))])),
        width: 4,
    };
    let left = vec![at_least(to, from, said), at_least(from, to, said)];
    contract(vec![view(1, vec![cell], vec![])], left, vec![])
}

/// The unit that reads by the first GPU's table, with a pinned mirror on the second whose guards
/// say that the two tables have one word.
fn reader() -> ContractData {
    let [b, a] = TABLES;
    let same = vec![difference(a, b, 0, 1), difference(b, a, 0, 1)];
    let port = |mirror, guards| PortData {
        view: view(2, vec![], guards),
        members: free(lin(1, vec![])),
        zero: vec![],
        mirror,
        pin: Some(PinData {
            guards: vec![],
            count: lin(1, vec![]),
        }),
    };
    contract(
        vec![],
        vec![],
        vec![port(None, vec![]), port(Some(0), same)],
    )
}

/// A plan whose units are `contracts`, one behind the other.
fn plan(contracts: Vec<ContractData>) -> DeploymentData {
    let number = || free(lin(0, vec![]));
    let units = (0..contracts.len() as u64).map(|c| UnitData {
        contract: ContractIx(c),
        binding: BindingData {
            body_nodes: vec![],
            item_group: number(),
            item_index: number(),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    });
    let buffers = 0..=TABLES[1];
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(4 * WORDS, vec![])],
    };
    let buffer = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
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
                allocs: buffers.clone().map(alloc).collect(),
                buffers: buffers.map(buffer).collect(),
            },
            captured: None,
            hints: vec![],
        }],
        contracts,
    }
}

/// How many words each fact speaks of, and how many facts count for a pin's words, of what the
/// reader may be asked by behind `uploads`.
fn asked(uploads: Vec<ContractData>) -> Result<Option<(Vec<i64>, usize)>, Refusal> {
    let u = uploads.len();
    let mut contracts = uploads;
    contracts.push(reader());
    let d = plan(contracts);
    let more = AskedOfUnits::of_deployment(&d, &Sequential, &mut 0)?.more(0, u, &mut 0)?;
    Ok(more.map(|y| {
        let words = y.k.events[0].int_pre.iter().map(|f| match f {
            AssertData::AllHold { bounds, .. } => bounds[0].constant,
            _ => 0,
        });
        (words.collect(), y.known.len())
    }))
}

#[test]
fn tables_from_one_block_are_equal_and_know_no_pin() {
    let both = vec![
        upload(TABLES[0], BLOCK, WORDS),
        upload(TABLES[1], BLOCK, WORDS),
    ];
    assert_eq!(asked(both), Ok(Some((vec![WORDS, WORDS], 0))));
}

#[test]
fn tables_from_two_blocks_are_refused_by_name() {
    let refused = |u| {
        Err(Refusal::Failed {
            rule: Rule::Bindings,
            cause: TABLES_APART,
            site: Site {
                plan: Some(0),
                unit: Some(UnitIx(u)),
                contract: Some(ContractIx(u)),
                ..Site::none()
            },
            values: vec![TABLES[1] as i64, TABLES[0] as i64],
        })
    };
    let two = vec![
        upload(TABLES[0], BLOCK, WORDS),
        upload(TABLES[1], OTHER_BLOCK, WORDS),
    ];
    assert_eq!(asked(two), refused(2));
    // One table that no unit fills, and none.
    assert_eq!(asked(vec![upload(TABLES[0], BLOCK, WORDS)]), refused(1));
    assert_eq!(asked(vec![]), refused(0));
}

#[test]
fn an_upload_that_is_a_word_short_speaks_of_no_more() {
    // So a port that may load the last word finds no fact for it.
    for short in 0..2 {
        let words = |card| if card == short { WORDS - 1 } else { WORDS };
        let both = (0..2).map(|c| upload(TABLES[c], BLOCK, words(c))).collect();
        assert_eq!(asked(both), Ok(Some((vec![WORDS - 1; 2], 0))));
    }
}

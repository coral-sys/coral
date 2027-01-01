//! **What an item reads, gives and goes by** (tests/graph_order/items.rs), of a contract made up
//! for it: a state for each request, as a recurrent kernel keeps one, whose place and whose life
//! are said by words of the request, while the points of a state lie along a coordinate before the
//! request's.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/qualify/decide.rs"]
#[allow(dead_code, reason = "tested in qualify_decide")]
mod decide;
#[path = "graph_order/fills.rs"]
#[allow(dead_code, reason = "tested in engine_fills.rs")]
mod fills;
#[path = "graph_order/engine/index.rs"]
mod index;
#[path = "graph_order/items.rs"]
mod items;
#[path = "graph_order/engine/memory.rs"]
#[allow(dead_code, reason = "tested in engine_memory.rs")]
mod memory;
#[path = "graph_order/engine/own.rs"]
#[allow(
    dead_code,
    reason = "how a graph is sent is tested in qualify_graph.rs"
)]
mod own;
#[path = "graph_order/engine/ranges.rs"]
#[allow(dead_code, reason = "tested in engine_ranges.rs")]
mod ranges;
#[path = "graph_order/engine/reading.rs"]
#[allow(dead_code, reason = "tested in engine_words.rs")]
mod reading;
#[path = "graph_order/engine/seen.rs"]
mod seen;
#[path = "graph_order/engine/unit.rs"]
#[allow(dead_code, reason = "the rest of a unit is for a card")]
mod unit;
#[path = "graph_order/watched.rs"]
#[allow(dead_code, reason = "tested in engine_neighbours.rs")]
mod watched;
#[path = "graph_order/engine/words.rs"]
#[allow(dead_code, reason = "tested in engine_words.rs")]
mod words;
mod engine {
    pub(crate) use super::{memory, own, ranges, seen, unit};
}
mod qualify {
    pub(crate) use super::decide;
}

use coral_oracle::views::{same_for_every_item, view_bytes, BufRange, Units};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::args::{affine_at, linear_at, DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_oracle::questions::{PortSide, IndexWordUse, IndexWords};
use coral_spec::model::value::WordKindData;
use items::{blocks_of, items_of, Asked};
use own::Ran;
use ranges::{both, joined, joined_strips, without, Span};
use seen::Blind;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use coral_tester_facts::int_facts::ints_ok;
use unit::{still_holds, still_lies, At, Turn, Unit};
use watched::{Beside, Items};

/// Rows 0 to 2 are the first request's, row 3 the second's. A table has room for one request more.
const ROWS: i64 = 4;
const STARTS: [i32; 4] = [0, 3, 4, 4];
const FROM: [i32; 3] = [2, 5, 0];
const HAS: [i32; 3] = [1, 1, 0];
const TO: [i32; 3] = [1, 4, 0];
/// Numbers of a row and of a state: more than a table has words.
const WIDE: i64 = 8;

/// The buffers, each in an allocation of its own, and their bytes. The tables are uploaded; a pick
/// for each row was made by an earlier unit, and a word by an earlier launch of this one.
const X: u64 = 0;
const STATES: u64 = 1;
const BIAS: u64 = 2;
const OUT: u64 = 3;
const TABLES: [(u64, &[i32]); 4] = [
    (STARTS_AT, &STARTS),
    (FROM_AT, &FROM),
    (HAS_AT, &HAS),
    (TO_AT, &TO),
];
const STARTS_AT: u64 = 4;
const FROM_AT: u64 = 5;
const HAS_AT: u64 = 6;
const TO_AT: u64 = 7;
const PICKS: u64 = 8;
const MADE: u64 = 9;

/// Whether the contract takes picks, and with what fact about them.
#[derive(Clone, Copy, PartialEq)]
enum Picks {
    None,
    /// By itself: it is asked with another pick.
    Bounded,
    /// Beside a word that the unit makes on its way: asked between its two launches alone.
    Tied,
}

fn size(b: u64) -> u64 {
    let row = 4 * WIDE.unsigned_abs();
    match b {
        STATES => 6 * row,
        X | BIAS | OUT => ROWS.unsigned_abs() * row,
        PICKS => 4 * ROWS.unsigned_abs(),
        MADE => 4,
        _ => TABLES[usize::try_from(b - 4).expect("a table")].1.len() as u64 * 4,
    }
}

fn first(b: u64) -> u64 {
    0x1_0000 * (b + 1)
}

fn line(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.iter().map(|t| (t.0, VarData::Dim(t.1))).collect(),
        stride_terms: vec![],
    }
}

/// The word of table `buffer` at `index`.
fn word(buffer: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(buffer),
        index,
        kind: WordKindData::I32,
    }
}

/// `linear` and words, each so many times.
fn affine(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

/// Row `d0` is one of request `d3`: `starts[r] <= t` and `t < starts[r + 1]`.
fn own() -> Vec<AffineData> {
    let starts = |more| word(STARTS_AT, line(more, &[(1, 3)]));
    vec![
        affine(line(0, &[(1, 0)]), vec![(-1, starts(0))]),
        affine(line(-1, &[(-1, 0)]), vec![(1, starts(1))]),
    ]
}

fn view(bounds: &[i64], guards: Vec<AffineData>, buffer: u64, offset: AffineData) -> ViewData {
    let cell = |offset| CellData {
        buffer: BufferIx(buffer),
        offset,
        width: 4,
    };
    ViewData {
        rank: bounds.len() as u64,
        bounds: bounds.iter().map(|b| line(*b, &[])).collect(),
        guards,
        cells: vec![cell(offset)],
        write_units: vec![],
        codec: 0,
        lane: line(0, &[]),
    }
}

/// The contract: a row, the state of the row's request, and a row of numbers by the row's place in
/// its request; the state of the request's last row and a row go out.
fn contract(live: AffineData, picks: Picks) -> ContractData {
    let state = |table: u64, mut guards: Vec<AffineData>, more: Option<AffineData>| {
        guards.extend(more);
        let at = affine(
            line(0, &[(4, 2)]),
            vec![(4 * WIDE, word(table, line(0, &[(1, 3)])))],
        );
        view(&[ROWS, 1, WIDE, 2], guards, STATES, at)
    };
    let has = affine(line(-1, &[]), vec![(1, word(HAS_AT, line(0, &[(1, 3)])))]);
    let rows = |b| {
        view(
            &[ROWS, 1, WIDE],
            vec![],
            b,
            affine(line(0, &[(4 * WIDE, 0), (4, 2)]), vec![]),
        )
    };
    let place = vec![(-4 * WIDE, word(STARTS_AT, line(0, &[(1, 3)])))];
    let bias = view(
        &[ROWS, 1, WIDE, 2],
        own(),
        BIAS,
        affine(line(0, &[(4 * WIDE, 0), (4, 2)]), place),
    );
    let pin = || {
        Some(PinData {
            guards: own(),
            count: line(2, &[]),
        })
    };
    let port = |view, pin| PortData {
        view,
        members: affine(line(1, &[]), vec![]),
        zero: vec![],
        mirror: None,
        pin,
    };
    let mut inputs = vec![
        port(rows(X), None),
        port(state(FROM_AT, own(), Some(has)), pin()),
        port(bias, pin()),
    ];
    let source = || OperandData::Body(0);
    let outputs = vec![
        OutputData {
            view: state(TO_AT, own(), None),
            source: source(),
            live: vec![live],
            pin: pin(),
        },
        OutputData {
            view: rows(OUT),
            source: source(),
            live: vec![],
            pin: None,
        },
    ];
    // Row t goes on from the one before it where that one is of the same request.
    let cont = affine(
        line(-1, &[(1, 0)]),
        vec![(-1, word(STARTS_AT, line(0, &[(1, 3)])))],
    );
    let args = vec![
        OperandData::Carry {
            init: 1,
            body: 0,
            cont,
        },
        OperandData::Input(0),
        OperandData::Input(2),
    ];
    let body = vec![BodyNodeData {
        op: 0,
        args,
        len: affine(line(WIDE, &[]), vec![]),
    }];
    let mut int_pre = vec![];
    if picks != Picks::None {
        let mut all = view(
            &[ROWS, 1],
            vec![],
            PICKS,
            affine(line(0, &[(4, 0)]), vec![]),
        );
        all.codec = 1;
        inputs.push(port(all, None));
        // 0 <= pick, or the pick is no less than the word that the first launch makes.
        let mut words = vec![(1, word(PICKS, line(0, &[(1, 0)])))];
        words.extend((picks == Picks::Tied).then(|| (-1, word(MADE, line(0, &[])))));
        let conclusion = affine(line(0, &[]), words);
        int_pre.push(AssertData::AllHold {
            rank: 1,
            bounds: vec![line(ROWS, &[])],
            guards: vec![],
            conclusion,
        });
    }
    let event = |reads, writes, int_pre| EventData {
        launches: vec![],
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    };
    let made = view(&[1], vec![], MADE, affine(line(0, &[]), vec![]));
    let reads = inputs.iter().map(|p: &PortData| p.view.clone()).collect();
    let writes = outputs
        .iter()
        .map(|o: &OutputData| o.view.clone())
        .collect();
    let events = vec![
        event(vec![], vec![made], vec![]),
        event(reads, writes, int_pre),
    ];
    ContractData {
        events,
        items: affine(line(ROWS, &[]), vec![]),
        inputs,
        body,
        outputs,
    }
}

/// `starts[r + 1] <= t + 1`: the row is the last of its request.
fn last() -> AffineData {
    affine(
        line(1, &[(1, 0)]),
        vec![(-1, word(STARTS_AT, line(1, &[(1, 3)])))],
    )
}

fn deployment(contract: ContractData) -> DeploymentData {
    let row = |id: &str| RegisteredSpec {
        id: id.into(),
        attributes: vec![],
    };
    let policy = PolicyData {
        ops: [
            "coral/conv-shift",
            "coral/gated-delta-read",
            "coral/rms-norm",
            "coral/gated-silu",
            "coral/gated-gelu-tanh",
        ]
        .map(row)
        .to_vec(),
        codecs: vec![row("coral/f32"), row("coral/i32")],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let none = || affine(line(0, &[]), vec![]);
    let binding = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let all = 0..=MADE;
    let alloc = |b| AllocData {
        device: 0,
        tiles: vec![line(i64::try_from(size(b)).expect("small"), &[])],
    };
    let frame = FrameData {
        params: vec![],
        allocs: all.clone().map(alloc).collect(),
        buffers: all
            .map(|b| BufferData {
                alloc: b,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let g1 = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: hist,
    };
    DeploymentData {
        policy,
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![contract],
        plans: vec![plan],
    }
}

fn whole(b: u64) -> Span {
    Span {
        gpu: 0,
        at: first(b),
        bytes: size(b),
    }
}

/// Has `f` look at the contract's one unit, with the step's uploads and `more` in its memory.
fn at_unit<T>(c: ContractData, more: &[(u64, &[i32])], f: impl FnOnce(&At<'_>, &Unit) -> T) -> T {
    at_unit_of("coral/conv-shift", c, more, f)
}

/// The same where the contract's one operator is `op`.
fn at_unit_of<T>(
    op: &str,
    c: ContractData,
    more: &[(u64, &[i32])],
    f: impl FnOnce(&At<'_>, &Unit) -> T,
) -> T {
    let mut d = deployment(c);
    d.policy.ops[0].id = op.into();
    let d = Arc::new(d);
    let base = (0..=MADE)
        .map(|b| DeviceAddr {
            device: 0,
            offset: first(b),
        })
        .collect();
    let args = RealArgs {
        ints: vec![2, ROWS],
        base,
    };
    let mut mem = ByteMemory::empty();
    for (b, words) in TABLES.iter().chain(more) {
        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mem.replace(
            DeviceAddr {
                device: 0,
                offset: first(*b),
            },
            bytes,
        );
    }
    let uploads: Vec<Span> = TABLES.iter().map(|t| whole(t.0)).collect();
    let storage: Vec<Span> = [X, STATES, BIAS, OUT, PICKS, MADE].map(whole).to_vec();
    let at = At {
        d: &d,
        plan: 0,
        args: &args,
        mem: &mem,
        uploads: &uploads,
        members: &uploads,
        storage: &storage,
        first_row: 0,
    };
    let unit = Unit::of(&at, 0, vec![(0, 0)]).expect("a unit");
    f(&at, &unit)
}

/// The tables that a run showed no launch of `unit` to go by: all that they are not given.
fn shown(at: &At<'_>, unit: &Unit) -> Blind {
    Blind::by_run(&unit.not_given(at), || Ok(None))
        .expect("a run")
        .0
}

/// What the items of the contract read, give and go by.
fn asked(live: AffineData, picks: Picks) -> Result<Items, String> {
    at_unit(contract(live, picks), &[], items_at)
}

fn items_at(at: &At<'_>, unit: &Unit) -> Result<Items, String> {
    let items = items_of(at, &[0..3, 3..4], &[], unit)?;
    let words: Vec<Span> = items.words.iter().flatten().map(|x| x.0).collect();
    // Beside the unit's tables the step uploaded a word that no launch of it has a pointer to.
    let nobodys = without(
        &joined([&unit.tables[..], &[AWAY, NEXT]].concat()),
        &joined(words),
    );
    items.with_idle(at, unit, &nobodys, &[whole(STATES)])
}

/// A state that is nobody's in this step.
const NEXT: Span = Span {
    gpu: 0,
    at: 0x2_0000,
    bytes: 32,
};
/// A word in no buffer.
const AWAY: Span = Span {
    gpu: 0,
    at: 0x500,
    bytes: 4,
};

/// **The place of a third request in each table is nobody's**, and what lies in no buffer of the
/// contract is told apart.
#[test]
fn entries_that_no_item_goes_by_are_found() {
    let items = asked(last(), Picks::None).expect("the items");
    let entries: Vec<Vec<Span>> = items.idle.iter().map(|t| t.entries.clone()).collect();
    assert_eq!(
        entries,
        [STARTS_AT, FROM_AT, HAS_AT, TO_AT]
            .map(|b| vec![entry(b, if b == STARTS_AT { 3 } else { 2 })])
    );
    // Each by what the first row goes by it for.
    let word = |of, kind, word| IndexWords { of, kind, word };
    let (state, new) = (PortSide::Input(1), PortSide::Output(0));
    let names = [
        word(state, IndexWordUse::Guard, 0),
        word(state, IndexWordUse::Index, 0),
        word(state, IndexWordUse::Guard, 2),
        word(new, IndexWordUse::Index, 0),
    ];
    assert_eq!(items.idle.iter().map(|t| t.name).collect::<Vec<_>>(), names);
    assert!(
        items
            .idle
            .iter()
            .all(|t| t.width == 4 && t.of.iter().all(|of| !of.is_empty())),
        "{:?}",
        items.idle
    );
    // A state is in the pool: a number stands there in both runs.
    assert_eq!(items.nameless, [(AWAY, [0xff, 0x7b]), (NEXT, [0x7b, 0])]);
}

/// **What is left of an uploaded table is told apart, with the items' words there**: a table of
/// which no item has a word, and the last entry of one whose words have two widths, where nobody
/// knows where an entry begins. Of the other tables nothing is left.
#[test]
fn what_is_no_entry_of_an_uploaded_table_is_found() {
    at_unit(contract(last(), Picks::None), &[], |at, unit| {
        let mut items = items_of(at, &[0..3, 3..4], &[], unit).expect("the items");
        let of = |b: u64, x: &Span| both(&[*x], &[whole(b)]) == [*x];
        for words in &mut items.words {
            words.retain(|w| !of(FROM_AT, &w.0));
            words
                .iter_mut()
                .filter(|w| w.0 == entry(HAS_AT, 0))
                .for_each(|w| w.0.bytes = 8);
        }
        let words = joined(items.words.iter().flatten().map(|x| x.0).collect());
        let items = items
            .with_idle(at, unit, &without(&unit.tables, &words), &[whole(STATES)])
            .expect("the entries");
        let live = vec![Span {
            bytes: 8,
            ..entry(HAS_AT, 0)
        }];
        assert_eq!(
            items.beside,
            [
                Beside {
                    entries: vec![whole(FROM_AT)],
                    live: vec![]
                },
                Beside {
                    entries: vec![entry(HAS_AT, 2)],
                    live
                }
            ]
        );
        assert_eq!(items.idle.len(), 2, "{:?}", items.idle);
    });
    assert_eq!(asked(last(), Picks::None).expect("the items").beside, []);
}

/// **A port that every item reads is walked for the words of its points alone**: one that has none
/// may have more points than a walk may take, as the weights of many experts do, and its bytes are
/// everybody's all the same. The word by which another one goes is everybody's too.
#[test]
fn a_port_that_every_item_reads_is_walked_for_its_words_alone() {
    let with = |v: ViewData| {
        let mut c = contract(last(), Picks::None);
        c.events[1].reads.push(v.clone());
        c.inputs.push(PortData {
            view: v,
            members: affine(line(1, &[]), vec![]),
            zero: vec![],
            mirror: None,
            pin: None,
        });
        assert!(same_for_every_item(&c.inputs[3]));
        at_unit(c, &[], |at, unit| items_of(at, &[0..3, 3..4], &[], unit))
            .expect("the items")
            .of_all
    };
    let first_row = [Span {
        bytes: 4 * WIDE.unsigned_abs(),
        ..whole(BIAS)
    }];
    // 2^28 points, all in one row.
    let numbers = view(
        &[ROWS, 1 << 14, 1 << 14, WIDE],
        vec![],
        BIAS,
        affine(line(0, &[(4, 3)]), vec![]),
    );
    assert_eq!(with(numbers), first_row);
    // The row that the second word of the table names: it is 3.
    let place = affine(
        line(-12 * WIDE, &[(4, 1)]),
        vec![(4 * WIDE, word(STARTS_AT, line(1, &[])))],
    );
    let of_all = with(view(&[ROWS, WIDE], vec![], BIAS, place));
    assert_eq!(
        of_all,
        joined([&first_row[..], &[entry(STARTS_AT, 1)]].concat())
    );
}

/// **The rows of a request go together in every attention**, DeepSeek's too: a row there rightly
/// follows the rows of its request before it, and watched by itself it would be told as a fault.
#[test]
fn the_rows_of_a_request_that_attend_go_together() {
    // The items are the step's rows where the contract counts them by the second parameter, and
    // only there it is known whose each one is.
    let request = |op: &str| {
        let mut c = contract(last(), Picks::None);
        c.items.linear = LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(1)))],
            stride_terms: vec![],
        };
        at_unit_of(op, c, &[], items_at).expect("the items").request
    };
    for op in [
        "coral/attention",
        "coral/attention-scaled",
        "coral/mla-attend-latent",
    ] {
        assert_eq!(request(op), Some(vec![0, 0, 0, 1]), "{op}");
    }
    assert_eq!(request("coral/conv-shift"), None);
}

/// The contract with the result of a second operator for its rows' output, which reads the state
/// after the first one, where `live` says which rows store a state.
fn read_apart(live: AffineData) -> ContractData {
    let mut c = contract(live, Picks::None);
    let args = vec![OperandData::Body(0), OperandData::Input(0)];
    c.body.push(BodyNodeData {
        op: 1,
        args,
        len: affine(line(WIDE, &[]), vec![]),
    });
    c.outputs[1].source = OperandData::Body(1);
    c
}

/// **A row of a delta rule may be spoiled by the rest of its block, and none that stores a state**:
/// the last row of each request does. Where each row stores one, as after each draft token, none
/// may be. No row of another operator may: a convolution's rows keep their bits beside every
/// number.
#[test]
fn the_rows_of_a_delta_rule_go_in_blocks() {
    let until = |op: &str, c| at_unit_of(op, c, &[], items_at).expect("the items").until;
    assert_eq!(until("coral/gated-delta", read_apart(last())), [3, 3, 3, 4]);
    assert_eq!(
        until(
            "coral/gated-delta",
            read_apart(affine(line(0, &[]), vec![]))
        ),
        [0; 0],
        "each stores a state"
    );
    assert_eq!(
        until("coral/conv-shift", contract(last(), Picks::None)),
        [0; 0]
    );
    assert_eq!(
        until("coral/gated-delta", contract(last(), Picks::None)),
        [0; 0],
        "the result is the state's operator's"
    );
}

/// `c` with the rows' output behind more operators, each on what the one before it gives and on
/// `beside`.
fn behind(mut c: ContractData, ops: &[u64], beside: &OperandData) -> ContractData {
    for op in ops {
        let args = vec![OperandData::Body(c.body.len() as u64 - 1), beside.clone()];
        c.body.push(BodyNodeData {
            op: *op,
            args,
            len: affine(line(WIDE, &[]), vec![]),
        });
    }
    c.outputs[1].source = OperandData::Body(c.body.len() as u64 - 1);
    c
}

/// **A delta rule's row goes in blocks behind a norm and a gate too**, which make a row from its
/// own numbers: a unit that joins them gives no other output. Planted, each held to every bit: an
/// operator that is not known to work row by row; a gate that takes a result of the state's
/// operator besides; rows that each store a state.
#[test]
fn a_delta_rule_behind_a_norm_and_a_gate_goes_in_blocks() {
    let until = |c| {
        at_unit_of("coral/gated-delta", c, &[], items_at)
            .expect("the items")
            .until
    };
    let (norm, silu, gelu) = (2, 3, 4);
    let input = OperandData::Input(0);
    let joined = |live, ops: &[u64]| behind(read_apart(live), ops, &input);
    assert_eq!(until(joined(last(), &[norm, silu])), [3, 3, 3, 4]);
    assert_eq!(until(joined(last(), &[norm])), [3, 3, 3, 4]);
    assert_eq!(until(joined(last(), &[norm, gelu])), [0; 0], "not named");
    assert_eq!(
        until(joined(last(), &[gelu, silu])),
        [0; 0],
        "nor on the way"
    );
    let besides = behind(read_apart(last()), &[norm, silu], &OperandData::Body(0));
    assert_eq!(until(besides), [0; 0], "the state goes into it");
    let each = affine(line(0, &[]), vec![]);
    assert_eq!(
        until(joined(each, &[norm, silu])),
        [0; 0],
        "each stores a state"
    );
}

/// **A block has 64 rows from the first one of its run on**, whatever row of the step that is.
#[test]
fn a_block_ends_after_64_rows_of_its_run() {
    let on: Vec<bool> = (0..200).map(|i| i != 0 && i != 7 && i != 180).collect();
    let until = blocks_of(&on, &(0..200).map(|i| i != 9).collect::<Vec<_>>());
    let at = |i: usize| until[i];
    assert_eq!(
        [
            at(0),
            at(6),
            at(7),
            at(70),
            at(71),
            at(134),
            at(135),
            at(179)
        ],
        [7, 7, 71, 71, 135, 135, 180, 180]
    );
    assert_eq!(
        [at(9), at(180), at(199)],
        [10, 200, 200],
        "row 9 stores a state"
    );
}

/// Entry `i` of a table.
fn entry(b: u64, i: usize) -> Span {
    Span {
        gpu: 0,
        at: first(b) + 4 * i as u64,
        bytes: 4,
    }
}

/// Row `i` of a buffer of rows.
fn row(b: u64, i: usize) -> Span {
    let bytes = 4 * WIDE.unsigned_abs();
    Span {
        gpu: 0,
        at: first(b) + bytes * i as u64,
        bytes,
    }
}

/// **An item goes by the words of its own request alone**, though the numbers of a state are a run
/// of points: no entry of another request, and none after the table. Each reads its row, its
/// request's state and its own row of the other numbers.
#[test]
fn a_row_goes_by_its_own_requests_words() {
    let items = asked(last(), Picks::None).expect("the items");
    for (t, r) in [(0, 0), (1, 0), (2, 0), (3, 1)] {
        let words: BTreeSet<Span> = items.words[t].iter().map(|w| w.0).collect();
        let want = [
            entry(STARTS_AT, r),
            entry(STARTS_AT, r + 1),
            entry(FROM_AT, r),
            entry(HAS_AT, r),
            entry(TO_AT, r),
        ];
        assert_eq!(words, BTreeSet::from(want), "row {t}");
        // Each place of the contract has one of them.
        assert!(
            items.words[t].iter().all(|w| w.1 .1 == 0),
            "row {t}: {:?}",
            items.words[t]
        );
        let state = |table: [i32; 3]| usize::try_from(table[r]).expect("a state");
        let start = usize::try_from(STARTS[r]).expect("a row");
        assert_eq!(
            items.reads[t]
                .iter()
                .flat_map(|x| x.each())
                .collect::<Vec<_>>(),
            [row(X, t), row(STATES, state(FROM)), row(BIAS, t - start)],
            "row {t} reads"
        );
        let gives: Vec<Span> = items.gives[t].iter().map(|x| x.0).collect();
        assert_eq!(
            gives,
            [row(STATES, state(TO)), row(OUT, t)],
            "row {t} gives"
        );
    }
    assert_eq!(items.on, [false, true, true, false]);
    let of = |of, kind, word| IndexWords { of, kind, word };
    let places: BTreeSet<IndexWords> = items.words[3].iter().map(|w| w.1 .0).collect();
    let (state, bias, new) = (PortSide::Input(1), PortSide::Input(2), PortSide::Output(0));
    let guards = |side, n: usize| (0..n).map(move |w| of(side, IndexWordUse::Guard, w));
    let index = [state, bias, new].map(|side| of(side, IndexWordUse::Index, 0));
    // The view's own guards, those of its pin once more, and what says that a state is a last
    // row's.
    let want = guards(state, 5)
        .chain(guards(bias, 4))
        .chain(guards(new, 5))
        .chain(index)
        .collect();
    assert_eq!(places, want);
}

/// **A table that no launch gets is no neighbour's way in**: with pointers to the starts and to the
/// written states alone, an item goes by its words there and by no other, and the entries after the
/// last request are asked of these two. The other tables' bytes are everybody's, so no run changes
/// them and none is told as passed over. Planted: a pointer to one of them more, and its words are
/// asked.
#[test]
fn a_table_that_no_launch_sees_is_not_asked() {
    let tables = |given: &[u64]| {
        let mut c = contract(last(), Picks::None);
        let pointer = |b: &u64| ArgData::Ptr {
            buffer: BufferIx(*b),
            offset: affine(line(0, &[]), vec![]),
        };
        let launch = LaunchData {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args: given.iter().map(pointer).collect(),
            comm: None,
        };
        c.events[1].launches = vec![launch];
        at_unit(c, &[], |at, unit| {
            let all = items_of(at, &[0..3, 3..4], &[], unit).expect("the items");
            let (reads, gives) = (all.reads.clone(), all.gives.clone());
            // Before a run asked whether a launch goes by one of the others, nothing is left out.
            let (words, all) = (all.words.clone(), all.of_seen_tables(&Blind::none()));
            assert!(all.words == words, "nobody asked yet");
            let seen = all.of_seen_tables(&shown(at, unit));
            assert!(
                seen.reads == reads && seen.gives == gives,
                "what an item reads and gives is as it was"
            );
            let words: Vec<Span> = seen.words.iter().flatten().map(|x| x.0).collect();
            let nobodys = without(&unit.tables, &joined(words.clone()));
            let seen = seen
                .with_idle(at, unit, &nobodys, &[whole(STATES)])
                .expect("the entries");
            let of = |b: u64, x: &Span| both(&[*x], &[whole(b)]) == [*x];
            let by: Vec<u64> = TABLES
                .map(|t| t.0)
                .into_iter()
                .filter(|b| words.iter().any(|x| of(*b, x)))
                .collect();
            let idle: Vec<u64> = TABLES
                .map(|t| t.0)
                .into_iter()
                .filter(|b| seen.idle.iter().any(|t| of(*b, &t.entries[0])))
                .collect();
            // Of the bytes of tables that no item goes by, none is without a name.
            let entries = seen
                .idle
                .iter()
                .flat_map(|t| t.entries.clone())
                .chain(seen.of_all.iter().copied())
                .collect();
            assert_eq!(without(&nobodys, &joined(entries)), [], "{given:?}");
            (by, idle)
        })
    };
    assert_eq!(
        tables(&[STARTS_AT, TO_AT]),
        (vec![STARTS_AT, TO_AT], vec![STARTS_AT, TO_AT])
    );
    assert_eq!(
        tables(&[STARTS_AT, FROM_AT, TO_AT]).0,
        [STARTS_AT, FROM_AT, TO_AT]
    );
    assert_eq!(tables(&[]), (vec![], vec![]));
}

/// A word that is another one for each number of a run is no word of its first point: the check
/// does not begin.
#[test]
fn a_word_that_moves_along_a_run_is_refused() {
    let by_element = affine(line(1, &[]), vec![(1, word(STARTS_AT, line(0, &[(1, 2)])))]);
    let why = asked(by_element, Picks::None).expect_err("a word by element");
    assert!(why.ends_with(items::MOVES_ALONG), "{why}");
}

/// An operand that takes values of several items of the launch has no question here: the check does
/// not begin.
#[test]
fn an_extended_operand_is_refused() {
    let mut c = contract(last(), Picks::None);
    let OperandData::Carry { init, body, cont } = c.body[0].args[0].clone() else {
        panic!("the state goes on")
    };
    c.body[0].args[0] = OperandData::Extended {
        init,
        body,
        count: cont,
        own: OwnItemsData::up_to_reader(),
    };
    let why = at_unit(c, &[], items_at).expect_err("an extended operand");
    assert_eq!(why, unit::EXTENDED);
}

/// **A pick that an earlier unit made is a word like an uploaded one**, unless a fact ties it to a
/// word that nobody can see from outside: then it is told as left alone.
#[test]
fn a_made_pick_is_changed_where_its_fact_can_be_asked() {
    let pick = |i| {
        (
            entry(PICKS, i),
            (
                IndexWords {
                    of: PortSide::Input(3),
                    kind: IndexWordUse::Cell,
                    word: 0,
                },
                0,
            ),
        )
    };
    let free = asked(last(), Picks::Bounded).expect("the items");
    assert!(
        (0..4).all(|t| free.words[t].contains(&pick(t))),
        "{:?}",
        free.words
    );
    assert!(free.left.is_empty(), "{:?}", free.left);
    let tied = asked(last(), Picks::Tied).expect("the items");
    assert!(
        (0..4).all(|t| !tied.words[t].contains(&pick(t))),
        "{:?}",
        tied.words
    );
    let left: Vec<Span> = tied.left.values().flatten().copied().collect();
    assert_eq!(left, [0, 1, 2, 3].map(|i| entry(PICKS, i)));
}

/// **A fact over a word that the unit makes itself is asked before the event that needs it**, with
/// the word as it stands there: one that breaks it is refused, and so is a word that nobody read.
#[test]
fn a_fact_over_a_word_of_the_units_own_is_asked_between_its_launches() {
    let picks: &[i32] = &[3, 5, 4, 3];
    let ask = |more: &[(u64, &[i32])]| {
        at_unit(contract(last(), Picks::Tied), more, |at, u| {
            assert_eq!(
                (u.on_its_way, u.ask(at), u.own_events()),
                (1, Ok(0), BTreeSet::from([1]))
            );
            assert_eq!(u.ask_own(at, 0), Ok(0), "the first event has no fact");
            u.ask_own(at, 1)
        })
    };
    assert_eq!(ask(&[(PICKS, picks), (MADE, &[3])]), Ok(1));
    let why = ask(&[(PICKS, picks), (MADE, &[4])]).expect_err("a pick is less than the word");
    assert!(
        why.starts_with("unit 0: entry fact 0 of event 1, over its own words: "),
        "{why}"
    );
    ask(&[(PICKS, picks)]).expect_err("the word was not read");
    // Control: a fact over an earlier unit's picks alone is none of these.
    at_unit(
        contract(last(), Picks::Bounded),
        &[(PICKS, picks)],
        |at, u| {
            assert_eq!((u.ask(at), u.own_events()), (Ok(1), BTreeSet::new()));
        },
    );
}

/// **A fact over words that the unit makes itself refuses no other word of a table before the
/// launches**: the word that it speaks of is not there yet, whatever the table holds. It did: then
/// no word of any table was changed, and the check of six contracts said that it found no fault.
/// The facts over the step's own words refuse as before, and one that ties such a word to the
/// unit's own is asked between the launches.
#[test]
fn a_fact_over_an_own_word_lets_another_word_in() {
    let lands = |picks: Picks, own: &[i64], words: &[i32]| {
        let mut c = contract(last(), picks);
        // Each number of `own` less than the word that the first launch makes, or as large.
        c.events[1].int_pre.extend(own.iter().map(|n| {
            let conclusion = affine(line(-n, &[]), vec![(1, word(MADE, line(0, &[])))]);
            AssertData::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![],
                conclusion,
            }
        }));
        let args = [X, STATES, BIAS, OUT, PICKS, MADE];
        let args = args
            .map(|b| ArgData::Ptr {
                buffer: BufferIx(b),
                offset: affine(line(0, &[]), vec![]),
            })
            .to_vec();
        let (kernel, rank, device, digest, grid, block) = (0, 0, 0, vec![], vec![], vec![]);
        c.events[1].launches = vec![LaunchData {
            kernel,
            rank,
            device,
            digest,
            grid,
            block,
            peer: None,
            args,
            comm: None,
        }];
        at_unit(c, &[(PICKS, words)], |at, u| {
            // The short way, by the facts that hold over the step's own words, says the same.
            let mut stood = ByteMemory::empty();
            for (b, words) in TABLES.iter().chain(&[(PICKS, &[3, 5, 4, 3][..])]) {
                let place = DeviceAddr {
                    device: 0,
                    offset: first(*b),
                };
                stood.replace(place, words.iter().flat_map(|w| w.to_le_bytes()).collect());
            }
            let hold = u.holding(&At { mem: &stood, ..*at }, None);
            let changed = [Span {
                bytes: 4 * words.len() as u64,
                ..entry(PICKS, 0)
            }];
            let all = u.lands(at, None);
            assert_eq!(u.lands(at, Some((&hold, &changed))), all);
            // The facts that hold with the new words are told the same in both ways.
            let now = u.holding(at, Some((&hold, &changed)));
            assert_eq!(now, u.holding(at, None));
            assert_eq!(all.is_none(), now.len() < hold.len(), "{hold:?} {now:?}");
            all.is_some()
        })
    };
    for own in [&[][..], &[0], &[0, 3]] {
        assert!(
            lands(Picks::Bounded, own, &[3, 5, 4, 3]),
            "the step's own words, {own:?}"
        );
        assert!(
            lands(Picks::Bounded, own, &[3, 2, 4, 3]),
            "another pick, {own:?}"
        );
        assert!(
            !lands(Picks::Bounded, own, &[3, -1, 4, 3]),
            "a pick below 0, {own:?}"
        );
    }
    assert!(
        lands(Picks::Tied, &[], &[3, 2, 4, 3]),
        "a pick that a fact ties to the unit's own word"
    );
}

/// **A fact is asked after every launch of the events before it and in front of its own event's**,
/// on each GPU, and nothing is launched after one that does not hold; a copy, the host's read and
/// another GPU's launch are no calls of the graph.
#[test]
fn a_fact_is_asked_in_front_of_the_event_that_needs_it() {
    let mut c = contract(last(), Picks::Tied);
    let launch = |device, peer, args: usize| LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: (0..args)
            .map(|_| ArgData::Scalar {
                value: affine(line(0, &[]), vec![]),
                width: 4,
            })
            .collect(),
        comm: None,
    };
    c.events[0].launches = vec![
        launch(0, None, 1),
        launch(0, Some(1), 1),
        launch(1, None, 1),
        launch(0, None, 2),
    ];
    c.events[1].launches = vec![launch(0, None, 0), launch(0, None, 3)];
    let of = |row| {
        unit::calls_on(&c, row)
            .iter()
            .map(|x| (x.0, x.1.args.len()))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (of(0), of(1), of(2)),
        (vec![(0, 1), (0, 2), (1, 3)], vec![(0, 1)], vec![])
    );

    // Two GPUs, three events; the second and the third go by words that the unit wrote.
    let of = [vec![0, 0, 1, 2], vec![0, 2]];
    let calls = || {
        vec![
            vec![(0, "a"), (1, "b"), (2, "c"), (3, "d")],
            vec![(0, "x"), (1, "y")],
        ]
    };
    let run = |left, breaks: Option<usize>| {
        let mut did = vec![];
        let whole = unit::in_turn(&BTreeSet::from([1, 2]), left, &of, &mut |turn| {
            let holds = !matches!(&turn, Turn::Ask(e) if Some(*e) == breaks);
            did.push(match turn {
                Turn::Launch(calls) => calls
                    .into_iter()
                    .map(|c| c.into_iter().map(|x| x.1).collect::<String>())
                    .collect::<Vec<_>>()
                    .join("|"),
                Turn::Ask(event) => format!("?{event}"),
            });
            Ok(if holds {
                Ran::Whole
            } else {
                Ran::Stopped("it breaks".into())
            })
        });
        (whole, did.join(" "))
    };
    assert_eq!(
        run(calls(), None),
        (Ok(Ran::Whole), "ab|x ?1 c| ?2 d|y".into())
    );
    let stopped = || Ok(Ran::Stopped("it breaks".into()));
    assert_eq!(run(calls(), Some(1)), (stopped(), "ab|x ?1".into()));
    assert_eq!(run(calls(), Some(2)), (stopped(), "ab|x ?1 c| ?2".into()));
    // With the launch left out that writes the words they are asked all the same.
    let mut less = calls();
    less[0].remove(1);
    assert_eq!(run(less, None), (Ok(Ran::Whole), "a|x ?1 c| ?2 d|y".into()));
}

/// **A launch works in place where its one pointer is to what it writes**, and only there: beside a
/// table, as of the first rows of each request, a moved pointer lets it into another request's
/// rows; and one that reads what it does not write takes another row by it.
#[test]
fn a_launch_works_in_place_by_one_pointer_alone() {
    let row = || {
        view(
            &[ROWS],
            vec![],
            X,
            affine(line(0, &[(4 * WIDE, 0)]), vec![]),
        )
    };
    let event = |writes| EventData {
        writes,
        ..contract(last(), Picks::None).events.swap_remove(0)
    };
    let pointer = |b: u64| ArgData::Ptr {
        buffer: BufferIx(b),
        offset: affine(line(0, &[]), vec![]),
    };
    let number = || ArgData::Scalar {
        value: affine(line(ROWS, &[]), vec![]),
        width: 8,
    };
    let launch = |args| LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args,
        comm: None,
    };
    let in_place = |writes, args| unit::works_in_place(&event(writes), &launch(args));
    assert!(
        in_place(vec![row()], vec![pointer(X), number(), number()]),
        "a scale of the rows"
    );
    assert!(
        !in_place(vec![row()], vec![pointer(X), number(), pointer(STARTS_AT)]),
        "a sum along each request"
    );
    assert!(
        !in_place(vec![row()], vec![pointer(X), pointer(X)]),
        "two pointers to one buffer"
    );
    assert!(
        !in_place(vec![row()], vec![pointer(BIAS), number()]),
        "it writes elsewhere"
    );
    assert!(!in_place(vec![], vec![pointer(X)]), "it writes nothing");
    assert!(!in_place(vec![row()], vec![number()]), "it has no pointer");
}

/// **Two buffers of words that lie side by side are read each by itself**, so that a check may move
/// one of them alone; and a fact is asked after a launch that writes any word of its buffer, not
/// the first alone, a table that the step uploaded among them.
#[test]
fn each_buffer_of_words_is_read_by_itself() {
    let d = Arc::new(deployment(contract(last(), Picks::Tied)));
    // The word that the first launch makes begins where the picks end.
    let made = Span {
        gpu: 0,
        at: whole(PICKS).end(),
        bytes: 4,
    };
    let base = |b| DeviceAddr {
        device: 0,
        offset: if b == MADE { made.at } else { first(b) },
    };
    let args = RealArgs {
        ints: vec![],
        base: (0..=MADE).map(base).collect(),
    };
    let mut mem = ByteMemory::empty();
    for (b, words) in TABLES {
        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mem.replace(
            DeviceAddr {
                device: 0,
                offset: first(b),
            },
            bytes,
        );
    }
    let uploads: Vec<Span> = TABLES.iter().map(|t| whole(t.0)).collect();
    let storage: Vec<Span> = [X, STATES, BIAS, OUT, PICKS]
        .map(whole)
        .into_iter()
        .chain([made])
        .collect();
    let at = At {
        d: &d,
        plan: 0,
        args: &args,
        mem: &mem,
        uploads: &uploads,
        members: &uploads,
        storage: &storage,
        first_row: 0,
    };
    let u = Unit::of(&at, 0, vec![(0, 0)]).expect("a unit");
    assert_eq!(
        u.made_or_own,
        [Span {
            bytes: size(PICKS) + 4,
            ..whole(PICKS)
        }],
        "they do touch"
    );
    assert_eq!(u.own_words(&at, 1), [whole(PICKS), made]);

    // The first launch writes the last pick alone.
    let mut c = contract(last(), Picks::Bounded);
    let last_pick = view(
        &[1],
        vec![],
        PICKS,
        affine(line(4 * (ROWS - 1), &[]), vec![]),
    );
    c.events[0].writes.push(last_pick);
    at_unit(c, &[(PICKS, &[3, 5, 4, 3])], |at, u| {
        assert_eq!(
            (u.own_events(), u.ask_own(at, 1)),
            (BTreeSet::from([1]), Ok(1))
        );
    });
    // The same for a word of a table that the step uploaded, with a fact over it alone.
    let mut c = contract(last(), Picks::None);
    c.events[0]
        .writes
        .push(view(&[1], vec![], HAS_AT, affine(line(4, &[]), vec![])));
    let conclusion = affine(line(0, &[]), vec![(1, word(HAS_AT, line(0, &[(1, 0)])))]);
    c.events[1].int_pre = vec![AssertData::AllHold {
        rank: 1,
        bounds: vec![line(3, &[])],
        guards: vec![],
        conclusion,
    }];
    at_unit(c, &[], |at, u| {
        assert_eq!(
            (u.own_events(), u.own_words(at, 1), u.ask_own(at, 1)),
            (BTreeSet::from([1]), vec![whole(HAS_AT)], Ok(1))
        );
    });
}

/// **Words that another unit makes for the launches alone are asked in the unit's turn**, though no
/// port reads them, and though a later launch of the unit writes them; and a fact about what the
/// unit's own launch wrote before is none of these.
#[test]
fn words_made_for_the_launches_alone_are_the_units() {
    // 1 <= word, of each word of a table that no port has.
    let schedule = |at: usize| {
        let mut c = contract(last(), Picks::None);
        let table = view(&[ROWS], vec![], PICKS, affine(line(0, &[(4, 0)]), vec![]));
        let conclusion = affine(line(-1, &[]), vec![(1, word(PICKS, line(0, &[(1, 0)])))]);
        c.events[at].reads.push(table.clone());
        c.events[at].int_pre = vec![AssertData::AllHold {
            rank: 1,
            bounds: vec![line(ROWS, &[])],
            guards: vec![],
            conclusion,
        }];
        (c, table)
    };
    let of = |c, words: &[i32]| {
        at_unit(c, &[(PICKS, words)], |at, u| {
            assert!(
                u.tables
                    .iter()
                    .any(|x| x.at <= whole(PICKS).at && whole(PICKS).end() <= x.end()),
                "never filled"
            );
            (
                u.made.clone(),
                u.for_launches.clone(),
                u.ask(at),
                u.own_events(),
            )
        })
    };
    let there = |ask, own| (vec![whole(PICKS)], vec![whole(PICKS)], ask, own);
    assert_eq!(
        of(schedule(1).0, &[1, 2, 32, 1]),
        there(Ok(1), BTreeSet::new())
    );
    let why = of(schedule(1).0, &[1, 2, 0, 1])
        .2
        .expect_err("a word below its bound");
    assert!(why.contains(unit::BREAKS), "{why}");
    // As a counter that the first launch goes by and the last one sets back.
    let (mut back, table) = schedule(0);
    back.events[1].writes.push(table);
    assert_eq!(of(back, &[1, 2, 32, 1]), there(Ok(1), BTreeSet::new()));
    // Control: the first launch writes them, and the second goes by them.
    let (mut own, table) = schedule(1);
    own.events[0].writes.push(table);
    at_unit(own, &[(PICKS, &[1, 2, 32, 1])], |at, u| {
        assert_eq!(
            (u.for_launches.clone(), u.ask(at), u.on_its_way),
            (vec![], Ok(0), 1)
        );
        assert_eq!(u.own_events(), BTreeSet::from([1]));
    });
}

/// **Words that a fact ties to each other are told**: none of them may move alone, or what they may
/// be has holes, so nobody can say that no other schedule is allowed. A bound on one word is none
/// of these, though a table of the step stands in it too.
#[test]
fn words_that_a_fact_ties_are_not_laid_one_by_one() {
    let pick = |more: i64| word(PICKS, line(more, &[(1, 0)]));
    let bounds = || vec![line(ROWS - 1, &[])];
    let holds = |guards, words| AssertData::AllHold {
        rank: 1,
        bounds: bounds(),
        guards,
        conclusion: affine(line(0, &[]), words),
    };
    let family = |b: u64| FamilyData {
        rank: 1,
        bounds: bounds(),
        guards: vec![],
        value: affine(line(0, &[]), vec![(1, word(b, line(0, &[(1, 0)])))]),
    };
    let one = || vec![(1, pick(0))];
    let distinct = AssertData::Distinct {
        rank: 1,
        bounds: bounds(),
        guards: vec![],
        value: affine(line(0, &[]), one()),
    };
    for (what, fact, tied) in [
        ("a bound", holds(vec![], one()), false),
        (
            "a bound by a table of the step",
            holds(
                vec![],
                vec![(1, pick(0)), (1, word(STARTS_AT, line(0, &[(1, 0)])))],
            ),
            false,
        ),
        (
            "a list that rises",
            holds(vec![], vec![(1, pick(1)), (-1, pick(0))]),
            true,
        ),
        (
            "a fact by a guard",
            holds(
                vec![affine(line(0, &[]), one())],
                vec![(1, word(STARTS_AT, line(0, &[(1, 0)])))],
            ),
            true,
        ),
        ("no two alike", distinct, true),
        (
            "places apart",
            AssertData::Apart {
                left: family(PICKS),
                right: family(STARTS_AT),
            },
            true,
        ),
    ] {
        let mut c = contract(last(), Picks::None);
        c.events[1].reads.push(view(
            &[ROWS],
            vec![],
            PICKS,
            affine(line(0, &[(4, 0)]), vec![]),
        ));
        c.events[1].int_pre = vec![holds(vec![], one()), fact];
        at_unit(c, &[(PICKS, &[0, 1, 2, 3])], |at, u| {
            assert_eq!(u.for_launches, [whole(PICKS)], "{what}");
            // No item goes by one of them, so they have the question of their own, and no other.
            let items = items_of(at, &[0..3, 3..4], &[], u).expect("the items");
            let items = items
                .with_idle(at, u, &[AWAY, whole(PICKS)], &[])
                .expect("sorted");
            assert_eq!(
                (items.schedule, items.nameless.len()),
                (vec![whole(PICKS)], 1),
                "{what}"
            );
            assert_eq!(u.tied(at, whole(PICKS)).is_some(), tied, "{what}");
        });
    }
}

/// **Each kind of bound on a whole number is broken by one of the bytes that the control lays**: a
/// sampler's fact allows -1 and -2, its refusals, and one about picks -1 for none.
#[test]
fn the_controls_bytes_break_each_bound() {
    let broken = |bounds: &[(i64, i64)], bytes: &[u8]| {
        let mut c = contract(last(), Picks::None);
        // times * word + more >= 0
        let fact = |(times, more): &(i64, i64)| {
            let conclusion = affine(
                line(*more, &[]),
                vec![(*times, word(PICKS, line(0, &[(1, 0)])))],
            );
            AssertData::AllHold {
                rank: 1,
                bounds: vec![line(ROWS, &[])],
                guards: vec![],
                conclusion,
            }
        };
        c.events[1].int_pre = bounds.iter().map(fact).collect();
        bytes.iter().any(|b| {
            let word = i32::from_le_bytes([*b; 4]);
            at_unit(c.clone(), &[(PICKS, &[word; 4])], |at, u| {
                u.ask(at).is_err()
            })
        })
    };
    for (what, bound) in [
        ("0 <= word", (1, 0)),
        ("-1 <= word", (1, 1)),
        ("-2 <= word", (1, 2)),
        ("word <= 248319", (-1, 248_319)),
        ("word <= -1", (-1, -1)),
    ] {
        assert!(
            broken(&[bound], &unit::BROKEN_BYTES),
            "{what} holds for each"
        );
    }
    // With the first two alone a sampler's bound is not broken, and the control would call a right
    // kernel's check blind.
    assert!(!broken(&[(1, 2)], &unit::BROKEN_BYTES[..2]));
}

/// **A fact that a table never falls is broken by numbers that fall**, of four bytes and of eight.
/// Control: numbers that are all alike, as behind each of the other ways, keep it.
#[test]
fn a_table_that_may_not_fall_is_broken_by_numbers_that_fall() {
    let bytes =
        |of: &dyn Fn(u64) -> u8| (0x7f00_1000_u64..0x7f00_1040).map(of).collect::<Vec<u8>>();
    let rises = |b: &[u8], wide: usize| {
        let all: Vec<i64> = if wide == 4 {
            b.chunks(4)
                .map(|x| i32::from_le_bytes(x.try_into().unwrap()).into())
                .collect()
        } else {
            b.chunks(8)
                .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        all.windows(2).any(|x| x[0] <= x[1])
    };
    for wide in [4, 8] {
        assert!(!rises(&bytes(&unit::falling), wide), "{wide} bytes");
        assert!(
            unit::BROKEN_BYTES
                .iter()
                .all(|byte| rises(&bytes(&|_| *byte), wide)),
            "{wide} bytes, all alike"
        );
    }
}

/// **A fact over a word that stands before the unit too is asked again after the launch that writes
/// it anew**: what was there first says nothing of what the later launch reads.
#[test]
fn a_word_written_again_is_asked_again() {
    let mut c = contract(last(), Picks::Bounded);
    let picks = c.inputs.last().expect("the picks").view.clone();
    c.events[0].writes.push(picks);
    at_unit(c, &[(PICKS, &[3, 5, 4, 3])], |at, u| {
        assert_eq!(
            (u.on_its_way, u.ask(at), u.own_events()),
            (0, Ok(1), BTreeSet::from([1]))
        );
        assert_eq!(
            (u.own_words(at, 1), u.ask_own(at, 1)),
            (vec![whole(PICKS)], Ok(1))
        );
    });
}

/// **A unit that is run for others and not asked is made without what it reads**: its facts, its
/// results and what it may write are those of the whole one, and a view that it reads by is not
/// looked at, however large. A contract without ports is made whole.
#[test]
fn a_unit_that_is_only_run_is_made_without_what_it_reads() {
    let c = contract(last(), Picks::Tied);
    at_unit(c.clone(), &[(PICKS, &[3, 5, 4, 3])], |at, u| {
        let run = Unit::to_pass(at, 0, vec![(0, 0)]).expect("a unit to run");
        assert!(run.to_pass && !u.to_pass && !u.input(0).is_empty() && run.input(0).is_empty());
        assert_eq!(
            (run.results(), &run.classes.may_write),
            (u.results(), &u.classes.may_write)
        );
        assert_eq!(
            (&run.made, &run.late, run.on_its_way, &run.calls),
            (&u.made, &u.late, u.on_its_way, &u.calls)
        );
        assert_eq!(
            (run.own_events(), &run.written_over),
            (u.own_events(), &u.written_over)
        );
        assert_eq!(
            (run.ask(at), run.ask_own(at, 1)),
            (u.ask(at), u.ask_own(at, 1))
        );
        // A view that leaves its buffer: nobody can make the unit whole, and to run it is as
        // before.
        let mut d = (**at.d).clone();
        d.contracts[0].inputs[0].view.cells[0]
            .offset
            .linear
            .constant += 1 << 40;
        let d = Arc::new(d);
        let far = At { d: &d, ..*at };
        assert!(Unit::of(&far, 0, vec![(0, 0)]).is_err());
        assert_eq!(
            Unit::to_pass(&far, 0, vec![(0, 0)])
                .expect("a unit to run")
                .results(),
            u.results()
        );
    });
    let mut none = c;
    (none.inputs, none.outputs, none.body) = (vec![], vec![], vec![]);
    at_unit(none, &[(PICKS, &[3, 5, 4, 3])], |at, u| {
        let run = Unit::to_pass(at, 0, vec![(0, 0)]).expect("a unit to run");
        assert!(!run.to_pass && run.read() == u.read() && run.made == u.made);
    });
}

/// **What a unit reads by words that a kernel makes is known once they stand, and not before**: by
/// a guard over a word of its own first launch, as the lists of DeepSeek-V4's attention, or over an
/// earlier unit's picks. Without the words it is made to be run alone, and says that its views go
/// by them; with other words it reads other rows. A unit whose views go by the step's tables says
/// no such thing.
#[test]
fn a_unit_that_reads_by_made_words_is_made_in_its_turn() {
    // Row `t` of the first port is read where `t` is less than the word of the unit's own; and
    // where the row's pick is 4 at the least.
    let own_word = affine(line(-1, &[(-1, 0)]), vec![(1, word(MADE, line(0, &[])))]);
    let pick = affine(line(-4, &[]), vec![(1, word(PICKS, line(0, &[(1, 0)])))]);
    let picks: &[i32] = &[4, 0, 9, 0];
    let rows = |all: &[usize]| joined(all.iter().map(|i| row(X, *i)).collect());
    let nothing = || {
        let mut mem = ByteMemory::empty();
        for (b, words) in &TABLES {
            let at = DeviceAddr {
                device: 0,
                offset: first(*b),
            };
            mem.replace(at, words.iter().flat_map(|w| w.to_le_bytes()).collect());
        }
        mem
    };
    for (guard, own, words, reads) in [
        (&own_word, true, (MADE, &[2][..]), rows(&[0, 1])),
        (&own_word, true, (MADE, &[3][..]), rows(&[0, 1, 2])),
        (&pick, false, (PICKS, picks), rows(&[0, 2])),
    ] {
        let mut c = contract(last(), if own { Picks::None } else { Picks::Bounded });
        c.inputs[0].view.guards.push(guard.clone());
        c.events[1].reads[0].guards.push(guard.clone());
        at_unit(c, &[words], |at, u| {
            assert_eq!(joined(u.input(0).to_vec()), reads);
            let mem = nothing();
            let before = At { mem: &mem, ..*at };
            assert!(Unit::of(&before, 0, vec![(0, 0)]).is_err());
            let run = Unit::to_pass(&before, 0, vec![(0, 0)]).expect("a unit to run");
            assert!(run.views_go_by_made_words());
            assert_eq!(run.views_go_by_own_words(), own);
            assert_eq!(run.classes.may_write, u.classes.may_write);
        });
    }
    at_unit(
        contract(last(), Picks::Bounded),
        &[(PICKS, picks)],
        |_, u| {
            assert!(!u.views_go_by_made_words() && !u.views_go_by_own_words());
        },
    );
}

/// **What a port that never has a member lies on is no input**: a launch that reads it reads what
/// no contract names, whose bytes each run of the memory check sets otherwise. Beside it the same
/// port with a member, which names them.
#[test]
fn a_port_that_never_has_a_member_names_no_bytes() {
    let picks = || {
        let mut all = view(
            &[ROWS, 1],
            vec![],
            PICKS,
            affine(line(0, &[(4, 0)]), vec![]),
        );
        all.codec = 1;
        all
    };
    for (members, named) in [(0, false), (1, true)] {
        let mut c = contract(last(), Picks::None);
        let members = affine(line(members, &[]), vec![]);
        c.inputs.push(PortData {
            view: picks(),
            members,
            zero: vec![],
            mirror: None,
            pin: None,
        });
        c.events[1].reads.push(picks());
        at_unit(c, &[(PICKS, &[3, 5, 4, 3])], |at, u| {
            let (is, not): (&[Span], &[Span]) = if named {
                (&[whole(PICKS)], &[])
            } else {
                (&[], &[whole(PICKS)])
            };
            assert_eq!(joined(u.input(3).to_vec()), is);
            assert_eq!(both(&u.classes.unnamed, &[whole(PICKS)]), not);
            let items = items_at(at, u).expect("the items");
            let read = joined_strips(items.reads.concat()).expect("its strips");
            assert_eq!(both(&read, &[whole(PICKS)]), is);
        });
    }
}

/// **Each fact has its edge asked by the word that its launch goes by**: one over a word of the
/// unit's own between the launches, with what the first of them wrote there, and never by what
/// stood there before.
#[test]
fn the_edge_of_a_fact_over_an_own_word_is_asked_between_the_launches() {
    let picks: &[i32] = &[3, 5, 4, 3];
    let mut c = contract(last(), Picks::Tied);
    // Beside it a fact over the picks alone, which an earlier unit made.
    let conclusion = affine(line(-3, &[]), vec![(1, word(PICKS, line(0, &[(1, 0)])))]);
    c.events[1].int_pre.push(AssertData::AllHold {
        rank: 1,
        bounds: vec![line(ROWS, &[])],
        guards: vec![],
        conclusion,
    });
    let of = |x: Vec<(String, bool)>| {
        x.into_iter()
            .map(|(name, edge)| (name[..name.find(':').expect("a name")].to_string(), edge))
            .collect::<Vec<_>>()
    };
    let name = |k: usize| format!("entry fact {k} of event 1 at its edge");
    for (made, edge) in [(3, true), (2, false)] {
        at_unit(c.clone(), &[(PICKS, picks), (MADE, &[made])], |at, u| {
            assert_eq!(
                of(u.edges(at, &Blind::none())),
                [(name(1), true)],
                "before the unit the own word is not there"
            );
            assert_eq!(of(u.own_edges(at, &Blind::none(), 1)), [(name(0), edge)]);
            assert_eq!(u.own_edges(at, &Blind::none(), 0), []);
        });
    }
}

/// **A fact that no point of the step has at its edge gets a word that would have it there**, one
/// of the numbers that it is told, and only where the fact's guards hold.
#[test]
fn a_word_is_found_that_brings_a_fact_to_its_edge() {
    let picks: &[i32] = &[3, 5, 4, 3];
    let pick = |by: i64| (by, word(PICKS, line(0, &[(1, 0)])));
    let holds = |constant: i64, by: i64, guards: Vec<AffineData>| AssertData::AllHold {
        rank: 1,
        bounds: vec![line(ROWS, &[])],
        guards,
        conclusion: affine(line(constant, &[]), vec![pick(by)]),
    };
    at_unit(contract(last(), Picks::Tied), &[(PICKS, picks)], |at, _| {
        let (all, second) = (
            whole(PICKS),
            Span {
                bytes: 4,
                at: first(PICKS) + 4,
                gpu: 0,
            },
        );
        let found = |f: &AssertData, values: Span| -> Vec<(u64, i32)> {
            let number = |b: Vec<u8>| i32::from_le_bytes(b.try_into().expect("4 bytes"));
            let found = seen::to_edge(at, f, &[values]).into_iter();
            let one = |(x, n, b): seen::Numbered| {
                let laid = number(b);
                assert_eq!(n, i64::from(laid), "the number that a log says");
                ((x.at - first(PICKS)) / 4, laid)
            };
            found.map(one).collect()
        };
        assert_eq!(
            found(&holds(7, -1, vec![]), all),
            [(0, 7), (1, 7), (2, 7), (3, 7)],
            "at most 7"
        );
        assert_eq!(
            found(&holds(0, 1, vec![]), all),
            [(0, 0), (1, 0), (2, 0), (3, 0)],
            "at least 0"
        );
        assert_eq!(
            found(&holds(7, -1, vec![]), second),
            [(1, 7)],
            "one of the numbers alone"
        );
        let from_4 = affine(line(-4, &[]), vec![pick(1)]);
        assert_eq!(
            found(&holds(7, -1, vec![from_4]), all),
            [(1, 7), (2, 7)],
            "where the guard holds"
        );
        assert_eq!(
            found(&holds(11, -2, vec![]), all),
            [],
            "twice a number is not 11"
        );
        assert_eq!(
            found(&holds(1 << 40, -1, vec![]), all),
            [],
            "no number of 32 bits"
        );
        assert_eq!(
            found(&holds(7, -1, vec![]), whole(X)),
            [],
            "none of these numbers"
        );
        // A box without a point, and numbers of other kinds: one above the largest with a sign is
        // said as what it is.
        let of = |kind, most: i64, rows: i64| {
            let word = WordData {
                kind,
                ..word(PICKS, line(0, &[(1, 0)]))
            };
            let conclusion = affine(line(most, &[]), vec![(-1, word)]);
            let f = AssertData::AllHold {
                rank: 1,
                bounds: vec![line(rows, &[])],
                guards: vec![],
                conclusion,
            };
            seen::to_edge(at, &f, &[all])
                .into_iter()
                .map(|x| (x.1, x.2))
                .collect::<Vec<_>>()
        };
        assert_eq!(of(WordKindData::I32, 7, 0), []);
        let above = 0xffff_fff0_u32;
        assert_eq!(
            of(WordKindData::U32, above.into(), 1),
            [(above.into(), above.to_le_bytes().to_vec())]
        );
        assert_eq!(
            of(WordKindData::I32, above.into(), 1),
            [],
            "no number with a sign in 32 bits"
        );
        assert_eq!(
            of(WordKindData::U64, i64::MAX, 1),
            [(i64::MAX, i64::MAX.to_le_bytes().to_vec())]
        );
    });
}

/// Gives a launch a number by value.
type Give = fn(&mut LaunchData, AffineData);

/// **A number is laid by hand only where the unit is asked the same with it**: every entry fact
/// holds, also one whose buffer no launch has a pointer to; its launches write where they did; it
/// reads what it did, but for what no check fills; what a launch is given by value is what it was;
/// and what a buffer is said to store stands where it did.
#[test]
fn a_unit_with_another_number_is_asked_the_same_or_the_number_is_not_laid() {
    let picks: [i32; 4] = [3, 5, 4, 3];
    let takes_all = |c: ContractData, other: [i32; 4], still: &[Span]| {
        at_unit(c, &[(PICKS, &picks)], |at, u| {
            let mut mem = ByteMemory::empty();
            for (b, words) in TABLES.iter().chain(&[(PICKS, &other[..])]) {
                let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                mem.replace(
                    DeviceAddr {
                        device: 0,
                        offset: first(*b),
                    },
                    bytes,
                );
            }
            u.is_asked_with(&At { mem: &mem, ..*at }, at, still)
        })
    };
    let takes = |c: ContractData, first: i32, still: &[Span]| takes_all(c, [first, 5, 4, 3], still);
    let plain = || contract(last(), Picks::Bounded);
    let pick = |by: i64| (by, word(PICKS, line(0, &[(1, 0)])));
    assert_eq!([3, 0, 1 << 20].map(|x| takes(plain(), x, &[])), [true; 3]);
    assert!(!takes(plain(), -1, &[]), "its own bound breaks");
    // At most 5, as the table of the states says, to which nothing here has a pointer.
    let with = |f: AssertData| {
        let mut c = plain();
        c.events[1].int_pre.push(f);
        c
    };
    let has = (4, word(HAS_AT, line(0, &[])));
    let conclusion = affine(line(1, &[]), vec![pick(-1), has]);
    let tied = || AssertData::AllHold {
        rank: 1,
        bounds: vec![line(ROWS, &[])],
        guards: vec![],
        conclusion: conclusion.clone(),
    };
    assert_eq!([5, 6].map(|x| takes(with(tied()), x, &[])), [true, false]);
    // A row that is there from pick 4 on: rows 1 and 2 are, and row 0 with another pick.
    let from_4 = |v: &mut ViewData| v.guards.push(affine(line(-4, &[]), vec![pick(1)]));
    let written = || {
        let mut c = plain();
        from_4(&mut c.outputs[1].view);
        c.events[1].writes[1] = c.outputs[1].view.clone();
        c
    };
    assert_eq!(
        [0, 4].map(|x| takes(written(), x, &[whole(OUT)])),
        [true, false],
        "it would write another row"
    );
    let read = || {
        let mut c = plain();
        from_4(&mut c.inputs[0].view);
        c.events[1].reads[0] = c.inputs[0].view.clone();
        c
    };
    assert_eq!(
        [0, 4].map(|x| takes(read(), x, &[])),
        [true, false],
        "it would read a row that a check fills"
    );
    assert!(takes(read(), 4, &[whole(X)]), "and one that no check fills");
    // Row 1 is read no more: a check would leave it as it is, for the step reads it, and not see a
    // kernel that still does.
    assert!(
        !takes_all(read(), [3, 0, 4, 3], &[]),
        "it would read a row less"
    );
    assert!(takes_all(read(), [3, 0, 4, 3], &[whole(X)]));
    // What the events read and no port names: the rows of another table of states.
    let unnamed = || {
        let mut c = plain();
        let mut view = view(
            &[ROWS, 1, WIDE],
            vec![],
            STATES,
            affine(line(0, &[(4 * WIDE, 0), (4, 2)]), vec![]),
        );
        from_4(&mut view);
        c.events[1].reads.push(view);
        c
    };
    assert_eq!(
        [0, 4].map(|x| takes(unnamed(), x, &[whole(X)])),
        [true, false],
        "a row that no port names"
    );
    // As many items as the first pick says.
    let mut counted = plain();
    counted.items = affine(line(1, &[]), vec![(1, word(PICKS, line(0, &[])))]);
    assert_eq!(
        [3, 0].map(|x| takes(counted.clone(), x, &[])),
        [true, false],
        "another count of items"
    );
    // A number that a launch is given by value is that of the step's own call: it may hang on
    // another word, and not on this one.
    let gives: [(&str, Give); 4] = [
        ("grid", |l, x| l.grid = vec![x]),
        ("block", |l, x| l.block = vec![x]),
        ("scalar", |l, x| {
            l.args = vec![ArgData::Scalar { value: x, width: 4 }]
        }),
        ("place", |l, x| {
            l.args = vec![ArgData::Ptr {
                buffer: BufferIx(X),
                offset: x,
            }]
        }),
    ];
    for (what, give) in gives {
        let by = |table: u64| {
            let mut launch = LaunchData {
                kernel: 0,
                rank: 0,
                device: 0,
                digest: vec![],
                grid: vec![],
                block: vec![],
                peer: None,
                args: vec![],
                comm: None,
            };
            give(
                &mut launch,
                affine(line(0, &[]), vec![(1, word(table, line(0, &[])))]),
            );
            let mut c = plain();
            c.events[1].launches = vec![launch];
            c
        };
        assert_eq!(
            [3, 0].map(|x| takes(by(PICKS), x, &[])),
            [true, false],
            "its {what} is the pick"
        );
        assert!(takes(by(HAS_AT), 0, &[]), "its {what} is another word");
        assert!(
            !takes(by(MADE), 0, &[]),
            "its {what} is a word that nobody has yet"
        );
    }
    // The same rows as the place of a stored result: where it is moved, nobody says what stands
    // there.
    let stored = |x| {
        let mut view = plain().inputs[0].view.clone();
        from_4(&mut view);
        let node = NodeIdData {
            base: NodeIx(0),
            sub: 0,
        };
        let by = |d| affine(line(0, &[(1, d)]), vec![]);
        let target = TargetData {
            node,
            group: affine(line(0, &[]), vec![]),
            index: by(0),
            element: by(2),
            pin: None,
        };
        takes(with(AssertData::Stores { view, target }), x, &[whole(X)])
    };
    assert_eq!(
        [0, 4].map(stored),
        [true, false],
        "another place of a result"
    );
}

/// **A fact is a question for a unit's launches only where one of them sees a word of it.** The
/// tables of a served plan lie in one buffer, so it is told by the bytes: a table is seen where a
/// pointer goes into it, a launch is given a word of it, or an event touches it. And a fact without
/// a point in any step of the plan is none, while one that has none in this step alone stays open.
#[test]
fn an_edge_is_asked_where_a_launch_sees_a_word_of_the_fact() {
    // Three tables of three words side by side, in one buffer that has room for them.
    let words: [i32; 9] = [4, 1, 1, 0, 1, 1, 3, 1, 1];
    let table = |n: u64| Span {
        gpu: 0,
        at: first(STATES) + 12 * n,
        bytes: 12,
    };
    let at_word = |by: i64, table: i64| (by, word(STATES, line(3 * table, &[(1, 0)])));
    let holds = |bound: LinearData, more: i64, words: Vec<(i64, WordData)>| AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion: affine(line(more, &[]), words),
    };
    let after = LinearData {
        constant: 3,
        terms: vec![(-1, VarData::Param(ParamIx(0)))],
        stride_terms: vec![],
    };
    let facts = vec![
        holds(line(3, &[]), 4, vec![at_word(-1, 0)]),
        holds(line(3, &[]), 5, vec![at_word(-1, 2)]),
        // Over the first table and the third.
        holds(line(3, &[]), 1, vec![at_word(1, 0), at_word(-1, 2)]),
        holds(line(3, &[]), 0, vec![at_word(1, 1)]),
        // Over what stands after the live entries of the first.
        holds(after.clone(), 0, vec![at_word(1, 0)]),
        // The same of the third, and of a word of the second: in a step without a point its words
        // are nowhere, and the plan's other steps say where they are. It names no word of 8 bytes
        // in the second one then.
        holds(
            after,
            5,
            vec![
                at_word(-1, 2),
                (
                    0,
                    WordData {
                        kind: WordKindData::I64,
                        ..word(STATES, line(2, &[]))
                    },
                ),
            ],
        ),
    ];
    let edges = |params: (i64, i64), args: Vec<ArgData>, touched: Option<u64>, members: &[Span]| {
        let mut c = contract(last(), Picks::None);
        (c.inputs, c.outputs, c.body) = (vec![], vec![], vec![]);
        let launch = LaunchData {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args,
            comm: None,
        };
        let reads = touched.map(|n| {
            view(
                &[1],
                vec![],
                STATES,
                affine(line(12 * n.cast_signed(), &[]), vec![]),
            )
        });
        (c.events[1].reads, c.events[1].writes) = (reads.into_iter().collect(), vec![]);
        (c.events[1].launches, c.events[1].int_pre) = (vec![launch], facts.clone());
        let mut d = deployment(c);
        d.plans[0].frame.params = vec![params];
        let base = (0..=MADE)
            .map(|b| DeviceAddr {
                device: 0,
                offset: first(b),
            })
            .collect();
        let args = RealArgs {
            ints: vec![3],
            base,
        };
        let mut mem = ByteMemory::empty();
        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mem.replace(
            DeviceAddr {
                device: 0,
                offset: first(STATES),
            },
            bytes,
        );
        let uploads = joined(vec![table(0), table(1), table(2)]);
        let (d, storage) = (Arc::new(d), [whole(MADE)]);
        let at = At {
            d: &d,
            plan: 0,
            args: &args,
            mem: &mem,
            uploads: &uploads,
            members,
            storage: &storage,
            first_row: 0,
        };
        let u = Unit::of(&at, 0, vec![(0, 0)]).expect("a unit");
        assert!(
            members.iter().all(|m| seen::width(&at, m) == Some(4)),
            "a word's bytes, by the facts"
        );
        let asked = facts.len() - if params.0 == params.1 { 2 } else { 0 };
        assert_eq!(
            u.edges(&at, &Blind::none()).len(),
            asked,
            "each is a question until a run has asked for the others"
        );
        // A run in which something was odd shows nothing.
        let odd = Blind::by_run(&u.not_given(&at), || Ok(Some("another result".into())));
        assert!(odd.expect("a run").0.tables().is_empty());
        let blind = shown(&at, &u);
        assert!(
            blind.within(&u.not_given(&at)) && (blind.tables().is_empty() || !blind.within(&[]))
        );
        let number = |name: &str| {
            name["entry fact ".len()..]
                .split(' ')
                .next()
                .and_then(|n| n.parse().ok())
        };
        let all = u
            .edges(&at, &blind)
            .into_iter()
            .map(|(name, edge)| (number(&name).expect("a number"), edge));
        let unseen = members.iter().map(|m| blind.has(m)).collect::<Vec<_>>();
        (all.collect::<Vec<(usize, bool)>>(), unseen)
    };
    let pointer = |n: i64| ArgData::Ptr {
        buffer: BufferIx(STATES),
        offset: affine(line(12 * n, &[]), vec![]),
    };
    let value = |n: i64| ArgData::Scalar {
        value: affine(line(0, &[]), vec![(1, word(STATES, line(3 * n, &[])))]),
        width: 4,
    };
    let of = |args, touched| edges((1, 3), args, touched, &[table(0), table(1), table(2)]);
    assert_eq!(of(vec![], None), (vec![], vec![true; 3]));
    // The first table by a pointer: the fact over it and the third is asked, and the one over its
    // rows after the live ones is open, since other steps have some. That of the third is no
    // question.
    assert_eq!(
        of(vec![pointer(0)], None),
        (
            vec![(0, true), (2, false), (4, false)],
            vec![false, true, true]
        )
    );
    // A word by value, and bytes that an event reads. No launch goes by the first table then, so
    // what stands after its live entries is no question.
    assert_eq!(
        of(vec![value(1)], None),
        (vec![(3, true), (5, false)], vec![true, false, true])
    );
    assert_eq!(
        of(vec![], Some(2)),
        (
            vec![(1, false), (2, false), (5, false)],
            vec![true, true, false]
        )
    );
    // A pointer to where the first table ends is one into the second: that one counts as given
    // though nothing of it may be read, so its facts stay questions, and no run of other words
    // closes them.
    assert_eq!(
        of(vec![pointer(1)], None),
        (vec![(3, true), (5, false)], vec![true, false, true])
    );
    // Two tables by pointers, whatever the order in which the step names its tables: the last one
    // may lie before the first.
    let both = |members: &[Span]| edges((1, 3), vec![pointer(2), pointer(0)], None, members);
    let (asked, unseen) = both(&[table(0), table(1), table(2)]);
    assert_eq!(unseen, [false, true, false]);
    assert_eq!(both(&[table(2), table(1), table(0)]), (asked, unseen));
    // A plan whose steps all have three entries has none after them.
    let of = |params, members: &[Span]| edges(params, vec![pointer(0)], None, members).0;
    assert_eq!(
        of((3, 3), &[table(0), table(1), table(2)]),
        [(0, true), (2, false)]
    );
    // Words that no named table holds are never called unseen.
    assert_eq!(
        of((3, 3), &[]),
        [(0, true), (1, false), (2, false), (3, true)]
    );
    assert_eq!(
        of((3, 3), &[table(0), table(1)]),
        [(0, true), (1, false), (2, false)]
    );
}

/// **A fact over the entries after the live ones is the same in a full step as in one that is not
/// full**: such as the two that hold those of a table at 0, one from above and one from below.
/// Where no launch is given the table both steps say so in the same words; where one is, by a
/// pointer, by a word's value or by bytes that its event reads, both keep it as a question. So they
/// do where the run with other words showed something, as for a kernel that reaches the table by
/// the words of another one, and where the plan's steps are too many to look at.
#[test]
fn a_fact_after_the_live_entries_is_the_same_in_a_full_step() {
    let words: [i32; 6] = [1, 1, 0, 1, 1, 0];
    let table = |n: u64| Span {
        gpu: 0,
        at: first(STATES) + 12 * n,
        bytes: 12,
    };
    let live = |by: i64| (by, VarData::Param(ParamIx(0)));
    // After the live entries of table `n`, in both: from the first of them on.
    let after = |n: i64, times: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![LinearData {
            constant: 3,
            terms: vec![live(-1)],
            stride_terms: vec![],
        }],
        guards: vec![],
        conclusion: affine(
            line(0, &[]),
            vec![(
                times,
                word(
                    STATES,
                    LinearData {
                        constant: 3 * n,
                        terms: vec![live(1), (1, VarData::Dim(0))],
                        stride_terms: vec![],
                    },
                ),
            )],
        ),
    };
    // One over all entries of each table says how wide a word is.
    let all = |n: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![line(3, &[])],
        guards: vec![],
        conclusion: affine(
            line(1, &[]),
            vec![(-1, word(STATES, line(3 * n, &[(1, 0)])))],
        ),
    };
    let facts = vec![all(0), all(1), after(1, 1), after(1, -1)];
    let asked = |live: i64, most: i64, args: Vec<ArgData>, touched: bool, odd: bool| {
        let mut c = contract(last(), Picks::None);
        (c.inputs, c.outputs, c.body) = (vec![], vec![], vec![]);
        let launch = LaunchData {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args,
            comm: None,
        };
        let reads = view(&[1], vec![], STATES, affine(line(12, &[]), vec![]));
        (c.events[1].reads, c.events[1].writes) =
            (if touched { vec![reads] } else { vec![] }, vec![]);
        (c.events[1].launches, c.events[1].int_pre) = (vec![launch], facts.clone());
        let mut d = deployment(c);
        d.plans[0].frame.params = vec![(1, most)];
        let base = (0..=MADE)
            .map(|b| DeviceAddr {
                device: 0,
                offset: first(b),
            })
            .collect();
        let args = RealArgs {
            ints: vec![live],
            base,
        };
        let mut mem = ByteMemory::empty();
        mem.replace(
            DeviceAddr {
                device: 0,
                offset: first(STATES),
            },
            words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        );
        let (d, uploads, members) = (
            Arc::new(d),
            joined(vec![table(0), table(1)]),
            [table(0), table(1)],
        );
        let storage = [whole(MADE)];
        let at = At {
            d: &d,
            plan: 0,
            args: &args,
            mem: &mem,
            uploads: &uploads,
            members: &members,
            storage: &storage,
            first_row: 0,
        };
        let u = Unit::of(&at, 0, vec![(0, 0)]).expect("a unit");
        let blind = Blind::by_run(&u.not_given(&at), || {
            Ok(odd.then(|| "another result".into()))
        })
        .expect("a run")
        .0;
        let open: Vec<String> = u
            .edges(&at, &blind)
            .into_iter()
            .map(|x| x.0.split(" at its").next().unwrap_or("").into())
            .collect();
        (u.unseen(&at, &blind), open)
    };
    let names = |of: &[usize]| {
        of.iter()
            .map(|k| format!("fact {k} of event 1"))
            .collect::<Vec<_>>()
    };
    let facts = |of: &[usize]| {
        of.iter()
            .map(|k| format!("entry fact {k} of event 1"))
            .collect::<Vec<_>>()
    };
    let pointer = |n: i64| ArgData::Ptr {
        buffer: BufferIx(STATES),
        offset: affine(line(12 * n, &[]), vec![]),
    };
    let value = || ArgData::Scalar {
        value: affine(line(0, &[]), vec![(1, word(STATES, line(3, &[])))]),
        width: 4,
    };
    // Two live entries of three, and all of them: the same lines.
    for live in [2, 3] {
        let first = asked(live, 3, vec![pointer(0)], false, false);
        assert_eq!(
            first,
            (names(&[1, 2, 3]), facts(&[0])),
            "{live} live: no launch is given the second table"
        );
        for (what, args, touched, odd) in [
            (
                "a pointer to it",
                vec![pointer(0), pointer(1)],
                false,
                false,
            ),
            (
                "a word of it by its value",
                vec![pointer(0), value()],
                false,
                false,
            ),
            ("bytes that the event reads", vec![pointer(0)], true, false),
            (
                "another result with other words there",
                vec![pointer(0)],
                false,
                true,
            ),
        ] {
            let kept = asked(live, 3, args, touched, odd);
            assert_eq!(kept, (vec![], facts(&[0, 1, 2, 3])), "{live} live: {what}");
        }
    }
    // Of too many steps nobody looks at the places: the full step keeps it, as nothing says that it
    // need not.
    let many = asked(3, 1 << 14, vec![pointer(0)], false, false);
    assert_eq!(many, (names(&[1]), facts(&[0, 2, 3])));
}

/// **Another request's count is a word to ask by, though a fact ties it to that request's length**,
/// once a run has shown that no launch goes by the length: beside another count that fact breaks,
/// and no launch could tell. Every fact over words that a launch does go by still has to hold: a
/// count past the pages of a request's row is refused, and so is every other count where a launch
/// is given the lengths or nobody has asked.
#[test]
fn a_fact_that_hangs_on_a_table_no_launch_goes_by_lets_another_word_in() {
    // How many pages each of three requests lists, and its length, side by side in one buffer. A
    // row has 4 pages.
    let table = |n: u64| Span {
        gpu: 0,
        at: first(STATES) + 12 * n,
        bytes: 12,
    };
    let at_word = |by: i64, table: i64| (by, word(STATES, line(3 * table, &[(1, 0)])));
    let holds = |more: i64, words: Vec<(i64, WordData)>| AssertData::AllHold {
        rank: 1,
        bounds: vec![line(3, &[])],
        guards: vec![],
        conclusion: affine(line(more, &[]), words),
    };
    let facts = vec![
        // The count is the length.
        holds(0, vec![at_word(1, 0), at_word(-1, 1)]),
        holds(0, vec![at_word(-1, 0), at_word(1, 1)]),
        // And no more than the row has.
        holds(4, vec![at_word(-1, 0)]),
    ];
    let pointer = |n: i64| ArgData::Ptr {
        buffer: BufferIx(STATES),
        offset: affine(line(12 * n, &[]), vec![]),
    };
    // Whether the unit may be asked with the counts `counts` in place of 2, 3 and 1: by the facts
    // alone, and by what a run of its launches showed.
    let takes = |args: Vec<ArgData>, counts: [i32; 3]| {
        let mut c = contract(last(), Picks::None);
        (c.inputs, c.outputs, c.body) = (vec![], vec![], vec![]);
        (c.events[1].reads, c.events[1].writes, c.events[1].int_pre) =
            (vec![], vec![], facts.clone());
        c.events[1].launches = vec![LaunchData {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args,
            comm: None,
        }];
        let mut d = deployment(c);
        d.plans[0].frame.params = vec![(3, 3)];
        let base = (0..=MADE)
            .map(|b| DeviceAddr {
                device: 0,
                offset: first(b),
            })
            .collect();
        let args = RealArgs {
            ints: vec![3],
            base,
        };
        let memory = |counts: [i32; 3]| {
            let mut mem = ByteMemory::empty();
            let bytes = counts
                .iter()
                .chain(&[2, 3, 1])
                .flat_map(|w| w.to_le_bytes())
                .collect();
            mem.replace(
                DeviceAddr {
                    device: 0,
                    offset: first(STATES),
                },
                bytes,
            );
            mem
        };
        let (uploads, members) = (joined(vec![table(0), table(1)]), [table(0), table(1)]);
        let (d, storage, own, other) = (
            Arc::new(d),
            [whole(MADE)],
            memory([2, 3, 1]),
            memory(counts),
        );
        let at = |mem| At {
            d: &d,
            plan: 0,
            args: &args,
            mem,
            uploads: &uploads,
            members: &members,
            storage: &storage,
            first_row: 0,
        };
        let u = Unit::of(&at(&own), 0, vec![(0, 0)]).expect("the step's own words");
        let blind = shown(&at(&own), &u);
        assert!(Unit::but_for(&at(&own), 0, vec![(0, 0)], &blind, &[table(0)], None).is_ok());
        let by = |blind: &Blind| {
            Unit::but_for(&at(&other), 0, vec![(0, 0)], blind, &[table(0)], None).is_ok()
        };
        assert_eq!(
            Unit::of(&at(&other), 0, vec![(0, 0)]).is_ok(),
            by(&Blind::none()),
            "without a run nothing is let go"
        );
        [by(&Blind::none()), by(&blind)]
    };
    let counts = || vec![pointer(0)];
    assert_eq!(takes(counts(), [2, 3, 1]), [true; 2], "the step's own");
    assert_eq!(
        takes(counts(), [2, 3, 2]),
        [false, true],
        "the last request has the count of the first"
    );
    assert_eq!(
        takes(counts(), [2, 3, 5]),
        [false; 2],
        "past the row's pages: a right kernel would leave them too"
    );
    assert_eq!(
        takes(vec![pointer(0), pointer(1)], [2, 3, 2]),
        [false; 2],
        "a launch is given the lengths"
    );
}

/// Four tables side by side in one buffer: how many places each row lists, its length, one word
/// more a row, and the last of its places, which no view names. Its launch is given all but the
/// lengths.
fn side(table: u64) -> Span {
    Span {
        gpu: 0,
        at: first(STATES) + 4 * ROWS.unsigned_abs() * table,
        bytes: 4 * ROWS.unsigned_abs(),
    }
}

/// The word of the table `table` for the row `by` rows on.
fn side_word(times: i64, table: i64, by: i64) -> (i64, WordData) {
    (times, word(STATES, line(ROWS * table + by, &[(1, 0)])))
}

const COUNTS: [i32; 4] = [2, 3, 1, 5];

fn side_words() -> Vec<u8> {
    COUNTS
        .iter()
        .chain(&COUNTS)
        .chain(&[1; 4])
        .chain(&COUNTS.map(|n| n - 1))
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// A row goes out: its own numbers, and as many of its kept ones as its count says. A row is a
/// request, and `facts` are the entry facts.
fn counted(facts: Vec<AssertData>) -> ContractData {
    let mut c = contract(last(), Picks::None);
    let rows = |b| {
        view(
            &[ROWS, 1, WIDE],
            vec![],
            b,
            affine(line(0, &[(4 * WIDE, 0), (4, 2)]), vec![]),
        )
    };
    // Place d2 is one of row d0's: d2 < count[d0].
    let mut kept = rows(BIAS);
    kept.guards = vec![affine(line(-1, &[(-1, 2)]), vec![side_word(1, 0, 0)])];
    let port = |view| PortData {
        view,
        members: affine(line(1, &[]), vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let (ins, out) = ([rows(X), kept], rows(OUT));
    c.inputs = ins.iter().cloned().map(port).collect();
    c.outputs = vec![OutputData {
        view: out.clone(),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    }];
    c.body = vec![BodyNodeData {
        op: 0,
        args: vec![OperandData::Input(0), OperandData::Input(1)],
        len: affine(line(WIDE, &[]), vec![]),
    }];
    c.events.remove(0);
    let e = &mut c.events[0];
    (e.reads, e.writes, e.int_pre) = (ins.to_vec(), vec![out], facts);
    let pointer = |b: u64, by: i64| ArgData::Ptr {
        buffer: BufferIx(b),
        offset: affine(line(by, &[]), vec![]),
    };
    e.launches = vec![LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: [
            (X, 0),
            (BIAS, 0),
            (OUT, 0),
            (STATES, 0),
            (STATES, 8 * ROWS),
            (STATES, 12 * ROWS),
        ]
        .map(|(b, by)| pointer(b, by))
        .to_vec(),
        comm: None,
    }];
    c
}

/// For all rows but `less`: `more` and the words are no less than 0, where the guards are.
fn bound(less: i64, guards: Vec<AffineData>, more: i64, words: Vec<(i64, WordData)>) -> AssertData {
    let conclusion = affine(line(more, &[]), words);
    AssertData::AllHold {
        rank: 1,
        bounds: vec![line(ROWS - less, &[])],
        guards,
        conclusion,
    }
}

/// The count of each row is its length, and no more than there are places.
fn count_is_the_length() -> Vec<AssertData> {
    let tied = |n: i64| bound(0, vec![], 0, vec![side_word(n, 0, 0), side_word(-n, 1, 0)]);
    vec![
        tied(1),
        tied(-1),
        bound(0, vec![], 0, vec![side_word(1, 0, 0)]),
        bound(0, vec![], WIDE, vec![side_word(-1, 0, 0)]),
    ]
}

/// Has `f` look at the unit of [`counted`] in its step.
fn at_counted<T>(facts: Vec<AssertData>, f: impl FnOnce(&At<'_>, &Unit) -> T) -> T {
    let d = Arc::new(deployment(counted(facts)));
    let base = (0..=MADE)
        .map(|b| DeviceAddr {
            device: 0,
            offset: first(b),
        })
        .collect();
    let args = RealArgs { ints: vec![], base };
    let mut mem = ByteMemory::empty();
    mem.replace(
        DeviceAddr {
            device: 0,
            offset: first(STATES),
        },
        side_words(),
    );
    let members = [side(0), side(1), side(2), side(3)];
    let uploads = joined(members.to_vec());
    let storage = [X, BIAS, OUT, MADE].map(whole);
    let at = At {
        d: &d,
        plan: 0,
        args: &args,
        mem: &mem,
        uploads: &uploads,
        members: &members,
        storage: &storage,
        first_row: 0,
    };
    let unit = Unit::of(&at, 0, vec![(0, 0)]).expect("a unit");
    f(&at, &unit)
}

/// **A fact is let go where it ties the changed word to words that no launch goes by, and says
/// nothing else.** One that a launch may rest on stays: with a word more that it does go by, in the
/// conclusion or in a guard, with a guard alone over the unseen words, of another table than the
/// changed one, and that places lie apart.
#[test]
fn a_fact_that_a_launch_may_rest_on_stays() {
    let (count, len, more) = (
        |n| side_word(n, 0, 0),
        |n| side_word(n, 1, 0),
        |n| side_word(n, 2, 0),
    );
    let over = |w: (i64, WordData)| affine(line(-1, &[]), vec![w]);
    let family = |guard: (i64, WordData), value: (i64, WordData)| FamilyData {
        rank: 1,
        bounds: vec![line(ROWS, &[])],
        guards: vec![over(guard)],
        value: affine(line(0, &[]), vec![value]),
    };
    let cases = [
        (
            "the count is no less than the length",
            bound(0, vec![], 0, vec![count(1), len(-1)]),
            true,
        ),
        (
            "a length alone holds the bound up",
            bound(0, vec![over(len(1))], 0, vec![count(1), len(-1)]),
            true,
        ),
        (
            "where there is a length the count is small",
            bound(0, vec![over(len(1))], WIDE, vec![count(-1)]),
            false,
        ),
        (
            "where there is a count it is the length",
            bound(0, vec![over(count(1))], 0, vec![count(1), len(-1)]),
            false,
        ),
        (
            "where there is another word",
            bound(0, vec![over(more(1))], 0, vec![count(1), len(-1)]),
            false,
        ),
        (
            "a count and the next one in a length",
            bound(1, vec![], 9, vec![count(-1), side_word(-1, 0, 1), len(1)]),
            false,
        ),
        (
            "a count and a word that is seen",
            bound(0, vec![], 9, vec![count(-1), more(-1), len(1)]),
            false,
        ),
        (
            "the other word is the length",
            bound(0, vec![], 9, vec![more(1), len(-1)]),
            false,
        ),
        (
            "the count alone",
            bound(0, vec![], WIDE, vec![count(-1)]),
            false,
        ),
        (
            "the length alone",
            bound(0, vec![], WIDE, vec![len(-1)]),
            false,
        ),
        (
            "places by the counts are apart where there is a length",
            AssertData::Apart {
                left: family(len(1), count(1)),
                right: family(len(1), more(1)),
            },
            false,
        ),
        (
            "no two counts are the same where there is a length",
            AssertData::Distinct {
                rank: 1,
                bounds: vec![line(ROWS, &[])],
                guards: vec![over(len(1))],
                value: affine(line(0, &[]), vec![count(1), len(-1)]),
            },
            false,
        ),
    ];
    at_counted(count_is_the_length(), |at, unit| {
        let blind = shown(at, unit);
        assert_eq!(
            blind.tables(),
            [side(1)],
            "the lengths are given to no launch"
        );
        for (name, fact, goes) in cases {
            let of = |blind: &Blind, changed: &[Span]| seen::hangs_on(at, &fact, blind, changed);
            assert_eq!(of(&blind, &[entry(STATES, 1)]), goes, "{name}");
            assert!(
                !of(&Blind::none(), &[entry(STATES, 1)]),
                "{name}: without a run nothing is let go"
            );
            assert!(!of(&blind, &[]), "{name}: no word is changed");
        }
    });
}

/// The kernel of [`counted`] on host memory, asked as the engine asks one on a card: which words it
/// may take and what its items read under them say [`Asked::takes`] and [`Asked::keeps`].
struct Counting<'a> {
    at: &'a At<'a>,
    asked: Asked<'a>,
    bytes: Vec<u8>,
    kernel: Kernel,
}

/// What the kernel adds to a row, beside its kept numbers up to its count.
#[derive(Clone, Copy, PartialEq)]
enum Kernel {
    /// Nothing.
    Right,
    /// The next row's count.
    NextCount,
    /// The last of its kept numbers once more, by its place in the list that no view names.
    Last,
    /// The last kept number of the next row, by the next row's place there.
    NextRowsLast,
    /// A kept number of its own, at the next row's place.
    LastByNext,
}

fn places(x: &Span) -> std::ops::Range<usize> {
    let [from, to] = [x.at, x.end()].map(|x| usize::try_from(x).expect("small"));
    from..to
}

impl Counting<'_> {
    fn four(&self, b: u64, i: i64) -> [u8; 4] {
        self.bytes[places(&entry(b, usize::try_from(i).expect("a place")))]
            .try_into()
            .expect("four")
    }

    /// The step's words with `words` over them, and where those lie.
    fn under(&self, words: &[watched::Piece]) -> (ByteMemory, Vec<Span>) {
        let mut mem = ByteMemory::empty();
        for (x, bytes) in [(entry(STATES, 0), side_words())].iter().chain(words) {
            mem.replace(
                DeviceAddr {
                    device: 0,
                    offset: x.at,
                },
                bytes.clone(),
            );
        }
        (mem, words.iter().map(|x| x.0).collect())
    }
}

impl watched::Unit for Counting<'_> {
    fn put(&mut self, x: &[watched::Piece]) -> Result<(), String> {
        x.iter()
            .for_each(|(s, b)| self.bytes[places(s)].copy_from_slice(b));
        Ok(())
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<watched::Piece>, String> {
        Ok(x.iter()
            .map(|s| (*s, self.bytes[places(s)].to_vec()))
            .collect())
    }

    fn run(&mut self, _: bool) -> Result<Ran, String> {
        for t in 0..ROWS {
            let count = |h: &Self, t: i64| i32::from_le_bytes(h.four(STATES, t % ROWS));
            let number = |h: &Self, b: u64, i: i64| f32::from_le_bytes(h.four(b, WIDE * t + i));
            let mut more: f32 = (0..WIDE)
                .filter(|i| *i < i64::from(count(self, t)))
                .map(|i| number(self, BIAS, i))
                .sum();
            let last = |h: &Self, t: i64| {
                i64::from(i32::from_le_bytes(h.four(STATES, 3 * ROWS + t % ROWS)))
            };
            more += match self.kernel {
                Kernel::Right => 0.0,
                Kernel::NextCount => count(self, t + 1) as f32,
                Kernel::Last => number(self, BIAS, last(self, t)),
                Kernel::NextRowsLast => {
                    number(self, BIAS, WIDE * ((t + 1) % ROWS - t) + last(self, t + 1))
                }
                Kernel::LastByNext => number(self, BIAS, last(self, t + 1)),
            };
            for i in 0..WIDE {
                let y = number(self, X, i) + more;
                let at = entry(OUT, usize::try_from(WIDE * t + i).expect("a place"));
                self.bytes[places(&at)].copy_from_slice(&y.to_le_bytes());
            }
        }
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        false
    }

    fn takes(&self, words: &[watched::Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        let (mem, changed) = self.under(words);
        let at = At {
            mem: &mem,
            ..*self.at
        };
        // The points that read a changed word say what all of them say.
        let [said, whole] = [Some(&changed[..]), None].map(|over| {
            let unit = self.asked.takes(&at, &changed, over);
            unit.map(|_| ()).map_err(|x| x.0)
        });
        assert_eq!(said, whole, "{changed:?}");
        Ok(said)
    }

    /// By the facts alone, which is what [`Asked::takes`] says of them too.
    fn facts(&self, words: &[watched::Piece]) -> Result<bool, String> {
        let (mem, changed) = self.under(words);
        let hold = self.asked.facts_hold(
            &At {
                mem: &mem,
                ..*self.at
            },
            &changed,
            Some(&changed),
        );
        assert_eq!(
            hold,
            self.takes(words, false)? != Err(watched::FACT),
            "{changed:?}"
        );
        Ok(hold)
    }

    /// The second words over the first, with which the facts hold: asked of the second alone, which
    /// says what [`watched::Unit::facts`] says of both.
    fn facts_with(
        &self,
        taken: &[watched::Piece],
        more: &[watched::Piece],
    ) -> Result<bool, String> {
        assert!(self.facts(taken)?, "{taken:?}");
        let all = [taken, more].concat();
        let (mem, changed) = self.under(&all);
        let at = At {
            mem: &mem,
            ..*self.at
        };
        let over: Vec<Span> = more.iter().map(|x| x.0).collect();
        let of_items = self.asked.by_table(&at, changed);
        let hold = self.asked.facts_hold_with(&at, &of_items, &over);
        assert_eq!(hold, self.facts(&all)?, "{taken:?} {more:?}");
        Ok(hold)
    }

    fn keeps(&self, words: &[watched::Piece], reading: &[bool]) -> Result<(), &'static str> {
        let (mem, changed) = self.under(words);
        let at = At {
            mem: &mem,
            ..*self.at
        };
        let unit = self
            .asked
            .takes(&at, &changed, Some(&changed))
            .map_err(|_| watched::NO_ITEMS)?;
        let said = self.asked.keeps(&at, &unit, reading);
        // The items worked out anew say the same.
        assert_eq!(
            said,
            Asked {
                after: None,
                ..self.asked
            }
            .keeps(&at, &unit, reading),
            "{changed:?}"
        );
        said
    }
}

/// What the neighbours' check says of `kernel` in the step of [`counted`] with `facts`: with the
/// tables that a `run` showed no launch to go by, and with `idle` also of the words that no item
/// goes by.
fn told_of(facts: Vec<AssertData>, run: bool, idle: bool, kernel: Kernel) -> decide::Found {
    at_counted(facts, |at, unit| {
        let blind = if run { shown(at, unit) } else { Blind::none() };
        let rows = [0..1, 1..2, 2..3, 3..4];
        let mut items = items_of(at, &rows, &[], unit)
            .expect("the items")
            .of_seen_tables(&blind);
        let words = joined(items.words.iter().flatten().map(|x| x.0).collect());
        let nobodys = if idle {
            without(&unit.tables, &words)
        } else {
            vec![]
        };
        items = items.with_idle(at, unit, &nobodys, &[]).expect("sorted");
        let reads: Vec<Span> = items
            .reads
            .iter()
            .flatten()
            .flat_map(|x| x.each())
            .collect();
        let read = [&reads[..], &words, &items.of_all, &nobodys].concat();
        let after = at.after_items(unit.contract(), unit.items);
        assert!(after.is_some(), "each word of this step is known");
        let after = after.as_ref();
        let asked = Asked {
            u: unit,
            items: &items,
            words: &words,
            blind: &blind,
            after,
            rows: &rows,
            weights: &[],
        };
        let end = usize::try_from(first(MADE + 1)).expect("small");
        let mut h = Counting {
            at,
            asked,
            bytes: vec![0; end],
            kernel,
        };
        for (b, i) in [X, BIAS]
            .into_iter()
            .flat_map(|b| (0..ROWS * WIDE).map(move |i| (b, i)))
        {
            let number = 0.5 + i as f32 + b as f32;
            h.bytes[places(&entry(b, usize::try_from(i).expect("a place")))]
                .copy_from_slice(&number.to_le_bytes());
        }
        let words = side_words();
        h.bytes[places(&Span {
            bytes: words.len() as u64,
            ..entry(STATES, 0)
        })]
        .copy_from_slice(&words);
        assert_eq!(watched::Unit::run(&mut h, false), Ok(Ran::Whole));
        let said = watched::ask(&mut h, &items, &joined(read), &nobodys, &[whole(OUT)])
            .expect("the check runs");
        let decide::Answer::Asked(found) = said else {
            panic!("{said:?}")
        };
        assert!(found.compared > 0, "{found:?}");
        found
    })
}

/// **A kernel that takes the next request's count is told, though the entry facts tie each count to
/// a length.** A run showed that no launch goes by the lengths, so the count of another request is
/// laid there; without that run it is not, and the question stays open. So it does where a fact
/// ties the count to a word that a launch does go by. This is the neighbours' check itself, with a
/// real unit, its facts, and its items under the changed words.
#[test]
fn another_requests_count_is_asked_where_its_length_is_seen_by_nobody() {
    let answer = |facts: Vec<AssertData>, run: bool, wrong: bool| {
        let found = told_of(
            facts,
            run,
            false,
            if wrong {
                Kernel::NextCount
            } else {
                Kernel::Right
            },
        );
        let open = found
            .open
            .iter()
            .any(|x| x.starts_with("whole numbers of input 1, guard word 0, entries 0 to 0"));
        (found.faults.is_empty(), open)
    };
    let facts = count_is_the_length;
    assert_eq!(
        answer(facts(), true, false),
        (true, false),
        "a right kernel is clean, and its count is asked"
    );
    assert_eq!(
        answer(facts(), true, true),
        (false, false),
        "a wrong one is told"
    );
    assert_eq!(
        answer(facts(), false, true),
        (true, true),
        "without a run it stays open"
    );
    let with = |more: Vec<AssertData>| [more, facts()].concat();
    let seen = with(vec![bound(
        0,
        vec![],
        0,
        vec![side_word(5, 2, 0), side_word(-1, 0, 0)],
    )]);
    assert_eq!(
        answer(seen, true, true),
        (false, false),
        "a bound by a word that a launch goes by admits them"
    );
    let tied = |n: i64| {
        bound(
            0,
            vec![],
            -1,
            vec![side_word(n, 0, 0), side_word(-n, 1, 0), side_word(1, 2, 0)],
        )
    };
    assert_eq!(
        answer(with(vec![tied(1), tied(-1)]), true, true),
        (true, true),
        "a tie with such a word in it stays"
    );
    // Why a unit takes no such words is told by its kind: only a fact that breaks is called one.
    at_counted(facts(), |at, unit| {
        let items = Items::default();
        let asked = Asked {
            u: unit,
            items: &items,
            words: &[],
            blind: &Blind::none(),
            after: None,
            rows: &[],
            weights: &[],
        };
        let kind = |at: &At<'_>| asked.takes(at, &[], None).err().map(|x| x.0);
        assert_eq!(kind(at), None, "the step's own words");
        let mut mem = ByteMemory::empty();
        mem.replace(
            DeviceAddr {
                device: 0,
                offset: first(STATES),
            },
            vec![0x7f; side_words().len()],
        );
        assert_eq!(kind(&At { mem: &mem, ..*at }), Some(watched::FACT));
        assert_eq!(
            kind(&At {
                uploads: &[],
                ..*at
            }),
            Some(watched::NOT_KNOWN),
            "facts over words that no table has"
        );
    });
}

/// **A word that no view names keeps the facts that tie it to a table which no launch is given**,
/// as the number of a block within its request in a convolution over runs: the launch is given
/// these numbers, and not where each request's blocks begin. A right kernel goes by them, so
/// another legal word there would be called its fault. The count beside them, by which the items
/// go, is asked without such a fact all the same.
#[test]
fn a_word_that_no_view_names_keeps_its_facts() {
    // last[t] == len[t] - 1.
    let tied = |n: i64| bound(0, vec![], n, vec![side_word(n, 3, 0), side_word(-n, 1, 0)]);
    let facts = || [count_is_the_length(), vec![tied(1), tied(-1)]].concat();
    let left = format!(
        "entries that no item goes by, in the table of input 1, guard word 0: {}, 16 bytes",
        watched::FACT
    );
    let clean = |kernel, why: &str| {
        assert_eq!(
            told_of(facts(), true, true, kernel).faults,
            Vec::<String>::new(),
            "{why}"
        )
    };
    clean(Kernel::Last, "a right kernel goes by its own row's place");
    clean(Kernel::Right, "one that does not go by it");
    let told = |kernel| {
        let found = told_of(facts(), true, true, kernel);
        assert!(
            found.open.contains(&left),
            "nobody could ask these: {:?}",
            found.open
        );
        assert!(
            !found
                .open
                .iter()
                .any(|x| x.starts_with("whole numbers of input 1")),
            "a count was asked: {found:?}"
        );
        found.faults
    };
    let next = told(Kernel::NextRowsLast);
    assert!(
        next.iter()
            .any(|x| x.contains("follows what other items read")),
        "it reads the next row: {next:?}"
    );
    // It stays within its own row, by a word that is legal there alone: only the values say that it
    // is wrong, and the question that is open keeps the line away.
    assert_eq!(told(Kernel::LastByNext), Vec::<String>::new());
    // Without such a fact nothing holds the words, and a kernel that goes by them is told.
    let free = told_of(count_is_the_length(), true, true, Kernel::Last);
    assert!(
        free.faults
            .iter()
            .any(|x| x.contains("follows an entry of a table that no item goes by")),
        "{free:?}"
    );
}

/// **Which words a graph went by can be asked after it is told**: those of an event whose words a
/// launch of it or a later one writes over are gone then, and so is a table beside them in the
/// fact.
#[test]
fn words_that_a_later_launch_writes_over_are_told() {
    let over = |write: Option<(usize, u64)>| {
        let mut c = contract(last(), Picks::Tied);
        if let Some((event, b)) = write {
            let all = view(&[1], vec![], b, affine(line(0, &[]), vec![]));
            c.events.push(EventData {
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                ..c.events[1].clone()
            });
            c.events[event].writes.push(all);
        }
        at_unit(c, &[(PICKS, &[3, 5, 4, 3]), (MADE, &[3])], |_, u| {
            assert_eq!(
                u.beside_own(None),
                BTreeSet::from([PICKS, MADE]),
                "both words of the fact"
            );
            assert_eq!(
                (u.beside_own(Some(0)), u.own_events()),
                (BTreeSet::new(), BTreeSet::from([1]))
            );
            u.written_over.clone()
        })
    };
    assert_eq!(over(None), BTreeSet::new());
    for (event, b) in [(1, MADE), (2, MADE), (2, PICKS)] {
        assert_eq!(
            over(Some((event, b))),
            BTreeSet::from([1]),
            "event {event} writes buffer {b}"
        );
    }
    assert_eq!(over(Some((2, OUT))), BTreeSet::new());
}

/// **Which events go by words of the unit's own hangs on the tables that stand**: under those of
/// another step a launch may write a word that it leaves alone under these. So the unit is asked as
/// it is under each.
#[test]
fn the_units_own_words_are_those_under_the_tables_that_stand() {
    // The first launch writes the picks of a request with a state alone, as the table says it.
    let mut c = contract(last(), Picks::Bounded);
    let has = affine(line(-1, &[]), vec![(1, word(HAS_AT, line(0, &[])))]);
    c.events[0]
        .writes
        .push(view(&[1], vec![has], PICKS, affine(line(0, &[]), vec![])));
    let own = |has: i32| {
        at_unit(
            c.clone(),
            &[(PICKS, &[3, 5, 4, 3]), (HAS_AT, &[has, 1, 1])],
            |_, u| {
                (
                    u.own_events(),
                    both(&u.classes.may_write, &[whole(PICKS)]).len(),
                )
            },
        )
    };
    assert_eq!(
        (own(0), own(1)),
        ((BTreeSet::new(), 0), (BTreeSet::from([1]), 1))
    );
}

/// **The bytes of a view are the same by the walk that joins them as it goes as by that of each
/// piece**, once and again from memory: of a weight whose blocks have a scale each, of a view that
/// every item shares, and of one whose index words may be others in the next step.
#[test]
fn the_bytes_of_a_view_are_worked_out_once() {
    let _alone = alone();
    // Rows of 8 codes in blocks of 4, and after all codes a scale of 4 bytes a block.
    let cell = |constant, terms: &[(i64, u64)], width| CellData {
        buffer: BufferIx(BIAS),
        offset: affine(line(constant, terms), vec![]),
        width,
    };
    let weight = |rows: i64| ViewData {
        cells: vec![
            cell(0, &[(8, 1), (4, 2), (1, 3)], 1),
            cell(64, &[(8, 1), (4, 2)], 4),
        ],
        ..view(
            &[ROWS, rows, 2, 4],
            vec![],
            BIAS,
            affine(line(0, &[]), vec![]),
        )
    };
    let state = contract(last(), Picks::None).inputs[1].view.clone();
    let rows = contract(last(), Picks::None).inputs[0].view.clone();
    at_unit(contract(last(), Picks::None), &[], |at, _| {
        for (what, v, item_0) in [
            ("a weight", weight(3), true),
            ("a larger one", weight(5), true),
            ("rows", rows, false),
            ("states", state.clone(), false),
        ] {
            let pieces: Vec<Span> = at
                .runs(&v, item_0)
                .expect("the pieces")
                .into_iter()
                .map(|r| r.1)
                .collect();
            for time in ["once", "again"] {
                let found = at.lying(&v, Units::Cells, item_0).expect("the bytes");
                assert_eq!(found, joined(pieces.clone()), "{what} {time}");
            }
        }
        // A shape is walked once, wherever it lies.
        let walked = || unit::WALKED.get();
        let elsewhere = |rows: i64| {
            let mut v = weight(rows);
            v.cells.iter_mut().for_each(|c| c.buffer = BufferIx(X));
            v
        };
        let ask = |v: &ViewData| at.lying(v, Units::Cells, true).expect("the bytes");
        let was = walked();
        for v in [weight(6), weight(6), elsewhere(6), elsewhere(6)] {
            ask(&v);
        }
        assert_eq!(walked() - was, 1, "one shape is walked once");
        // Another word in the table, and the state is another one.
        let was = at.lying(&state, Units::Cells, false).expect("the states");
        let mut mem = ByteMemory::empty();
        for (b, words) in TABLES {
            // Words of this test alone: what is known is known to the whole process, and the walks
            // are counted.
            let words: Vec<i32> = if b == FROM_AT {
                vec![4, 3, 1]
            } else {
                words.to_vec()
            };
            let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            mem.replace(
                DeviceAddr {
                    device: 0,
                    offset: first(b),
                },
                bytes,
            );
        }
        let other = At {
            mem: &mem,
            d: at.d,
            args: at.args,
            uploads: at.uploads,
            storage: at.storage,
            ..*at
        };
        let before = walked();
        assert_ne!(
            was,
            other
                .lying(&state, Units::Cells, false)
                .expect("the states")
        );
        assert_eq!(walked() - before, 1, "another table is another walk");
        // Both are known from here on, each by its own table.
        assert_eq!(
            was,
            at.lying(&state, Units::Cells, false).expect("the states")
        );
        let runs = other
            .runs(&state, false)
            .expect("the pieces")
            .into_iter()
            .map(|r| r.1)
            .collect();
        assert_eq!(
            other
                .lying(&state, Units::Cells, false)
                .expect("the states"),
            joined(runs)
        );
        assert_eq!(walked() - before, 1, "each table is walked once");
    });
}

/// The tests that count walks, and the one that has more views walked than the store holds, go one
/// after the other: the store is the process's.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// **A try with another word that no item goes by costs no walk.** The neighbours' check lays other
/// words where no item goes by one, one after the other: a page table of 320 rows has a quarter of
/// a million of them, and the walk of a long chat takes as long as all its positions. Here the
/// second request has no state, so nobody goes by the place that the table says, and the third is
/// none of the step's. The unit is the same with any word there; with another place for the first
/// request, whose state is read, it is walked again.
#[test]
fn a_word_that_no_item_goes_by_costs_no_walk() {
    let _alone = alone();
    at_unit(
        contract(last(), Picks::None),
        &[(HAS_AT, &[1, 0, 0])],
        |at, unit| {
            let items = items_at(at, unit).expect("the items");
            let blind = shown(at, unit);
            let words = joined(items.words.iter().flatten().map(|x| x.0).collect());
            let asked = Asked {
                u: unit,
                items: &items,
                words: &words,
                blind: &blind,
                after: None,
                rows: &[0..3, 3..4],
                weights: &[],
            };
            // What the unit reads with these places, and how many views were walked for it.
            let reads = |from: [i32; 3], changed: usize| {
                let mut mem = ByteMemory::empty();
                for (b, words) in TABLES {
                    let words = match b {
                        FROM_AT => from.to_vec(),
                        HAS_AT => vec![1, 0, 0],
                        _ => words.to_vec(),
                    };
                    let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    mem.replace(
                        DeviceAddr {
                            device: 0,
                            offset: first(b),
                        },
                        bytes,
                    );
                }
                let was = unit::WALKED.get();
                let unit = asked
                    .takes(&At { mem: &mem, ..*at }, &[entry(FROM_AT, changed)], None)
                    .map_err(|x| x.0);
                (
                    unit.expect("the facts hold").input(1).to_vec(),
                    unit::WALKED.get() - was,
                )
            };
            let (own, _) = reads(FROM, 1);
            for k in 0..8 {
                // One past the last state too: nobody goes there.
                for (from, changed) in [([FROM[0], k, FROM[2]], 1), ([FROM[0], FROM[1], k], 2)] {
                    assert_eq!(
                        reads(from, changed),
                        (own.clone(), 0),
                        "{from:?}: what is read, and the walks for it"
                    );
                }
            }
            let (other, walks) = reads([3, FROM[1], FROM[2]], 0);
            assert!(
                other != own && walks > 0,
                "the first request's own place: {walks} walks"
            );
        },
    );
}

/// **The items are worked out anew where a word that they go by is another, and only there**: every
/// word of every table becomes every small number, one at a time, and what is said of the items is
/// what working them out says, for each of the watched rows. The second request has no state, so
/// nobody goes by its place; the third is none of the step's; and the last start is read by one
/// thing alone, whether a row goes on from the one before it. A word that nobody reads costs no
/// work.
#[test]
fn items_are_worked_out_anew_for_a_word_that_they_go_by() {
    let _alone = alone();
    let mut c = contract(last(), Picks::None);
    // starts[r + 2] <= t: the row goes on by a start that no view and no pin has.
    let goes_on = affine(
        line(0, &[(1, 0)]),
        vec![(-1, word(STARTS_AT, line(2, &[(1, 3)])))],
    );
    let OperandData::Carry { cont, .. } = &mut c.body[0].args[0] else {
        panic!("the state goes on")
    };
    *cont = goes_on;
    at_unit(c, &[(HAS_AT, &[1, 0, 0])], |at, unit| {
        // The unit has no launches, so by a run they are given no table: then no item is said to go
        // by a word. And as if they were given all.
        for (blind, given) in [(shown(at, unit), false), (Blind::none(), true)] {
            let items = items_of(at, &[0..3, 3..4], &[], unit)
                .expect("the items")
                .of_seen_tables(&blind);
            let words = joined(items.words.iter().flatten().map(|x| x.0).collect());
            let after = at
                .after_items(unit.contract(), unit.items)
                .expect("each word is known");
            let asked = Asked {
                u: unit,
                items: &items,
                words: &words,
                blind: &blind,
                after: Some(&after),
                rows: &[0..3, 3..4],
                weights: &[],
            };
            let own = |b: u64| match b {
                HAS_AT => vec![1, 0, 0],
                _ => TABLES
                    .iter()
                    .find(|t| t.0 == b)
                    .expect("a table")
                    .1
                    .to_vec(),
            };
            let nobodys = [(FROM_AT, 1), (FROM_AT, 2), (HAS_AT, 2), (TO_AT, 2)];
            // `quick`: words that some item goes by, and none that is watched.
            let (mut moves, mut none, mut keeps, mut quick) = (0, 0, 0, 0);
            for (b, k) in TABLES.iter().flat_map(|t| (0..t.1.len()).map(|k| (t.0, k))) {
                for new in (0..6).filter(|n| *n != own(b)[k]) {
                    let mut mem = ByteMemory::empty();
                    for (table, _) in TABLES {
                        let mut words = own(table);
                        if table == b {
                            words[k] = new;
                        }
                        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        mem.replace(
                            DeviceAddr {
                                device: 0,
                                offset: first(table),
                            },
                            bytes,
                        );
                    }
                    let at = At { mem: &mem, ..*at };
                    let Ok(unit) = asked.takes(&at, &[entry(b, k)], None) else {
                        continue;
                    };
                    for reading in [
                        [true; 4],
                        [true, true, true, false],
                        [false, false, false, true],
                        [false; 4],
                    ] {
                        let was = items::WORKED_OUT.get();
                        let said = asked.keeps(&at, &unit, &reading);
                        let times = items::WORKED_OUT.get() - was;
                        let right = Asked {
                            after: None,
                            ..asked
                        }
                        .keeps(&at, &unit, &reading);
                        assert_eq!(
                            said, right,
                            "table {b}, entry {k} is {new}, rows {reading:?}"
                        );
                        let nobodys = nobodys.contains(&(b, k));
                        assert!(times <= usize::from(!nobodys), "table {b}, entry {k}");
                        quick += usize::from(times == 0 && !nobodys);
                        match right {
                            Ok(()) => keeps += 1,
                            Err(watched::MOVES) => moves += 1,
                            Err(_) => none += 1,
                        }
                    }
                }
            }
            assert!(
            moves > 20 && none > 0 && keeps > 50 && (quick > 0) == given,
            "{moves} moved, {none} without items, {keeps} the same, {quick} of them at once, tables given: {given}"
        );
        }
    });
}

/// **What is known of a view is what a walk under the same words gives**, whichever word was
/// changed since: random pages after random lengths, and a word after the other becomes another
/// one, one that nobody reads as one that says how far a row reads, a page that lies past the
/// buffer, and what stood there before. No walk is made for a word that no point goes by, by a
/// count over the points themselves.
#[test]
fn a_view_under_other_words_is_as_a_walk_of_its_own_gives_it() {
    let _alone = alone();
    let (all_seeds, mut unread, mut read, mut refused, mut needless) =
        (seeds(400), 0, 0, 0, vec![]);
    for seed in all_seeds.clone() {
        let mut state = seed.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let mut below = |n: i64| {
            // SplitMix64.
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = state;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((x ^ (x >> 31)) % n.unsigned_abs()).cast_signed()
        };
        // Position d1 of row d0 lies on page d2 at d3. The row reads from its first to before its
        // last one, which two tables in one buffer say.
        let (rows, pages, cells) = (1 + below(6), 1 + below(4), 1 + below(3));
        let (first_of, last_of) = (
            word(HAS_AT, line(rows, &[(1, 0)])),
            word(HAS_AT, line(0, &[(1, 0)])),
        );
        let mut guards = vec![affine(line(-1, &[(-1, 1)]), vec![(1, last_of)])];
        if below(2) == 0 {
            guards.push(affine(line(0, &[(1, 1)]), vec![(-1, first_of)]));
        }
        for sign in [1, -1] {
            guards.push(affine(
                line(0, &[(cells * sign, 2), (sign, 3), (-sign, 1)]),
                vec![],
            ));
        }
        // The place of a page's word may go by the step's own number, and a word may have 8 bytes.
        let (by_the_step, wide) = (seed % 5 == 1, seed % 3 == 1);
        let mut page = word(STARTS_AT, line(0, &[(1, 2), (pages, 0)]));
        if by_the_step {
            (page.index.terms, page.index.stride_terms) =
                (line(0, &[(pages, 0)]).terms, vec![(2, 0)]);
        }
        if wide {
            page.kind = WordKindData::I64;
        }
        let mut v = view(
            &[rows, pages * cells, pages, cells],
            guards,
            X,
            affine(line(0, &[(4, 3)]), vec![(4 * cells, page.clone())]),
        );
        v.write_units = vec![CellData {
            width: 8,
            ..v.cells[0].clone()
        }];
        let mut d = deployment(contract(last(), Picks::None));
        for (b, bytes) in [(X, 4096), (STARTS_AT, 512), (HAS_AT, 256)] {
            d.plans[0].frame.allocs[to_usize(b.cast_signed())].tiles = vec![line(bytes, &[])];
        }
        let d = Arc::new(d);
        let base = (0..=MADE)
            .map(|b| DeviceAddr {
                device: 0,
                offset: first(b),
            })
            .collect();
        let args = RealArgs {
            ints: vec![1],
            base,
        };
        let mut words: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
        words.insert(STARTS_AT, (0..64).map(|_| small(below(64))).collect());
        words.insert(
            HAS_AT,
            (0..64)
                .map(|i| {
                    small(if i < rows {
                        below(pages * cells + 2)
                    } else {
                        below(3)
                    })
                })
                .collect(),
        );
        let units = [Units::Cells, Units::WriteUnits, Units::Words][to_usize(below(3))];
        let item_0 = below(4) == 0;
        // Which words the points of the view go by, and what the last change was.
        let (mut by, mut was) = (BTreeSet::new(), None);
        for step in 0..12 {
            let changed = (step > 0).then(|| {
                if let Some(back) = was.take_if(|_| below(4) == 0) {
                    return back;
                }
                let (b, i) = if below(3) == 0 {
                    (HAS_AT, to_usize(below(2 * rows)))
                } else {
                    (STARTS_AT, to_usize(below(rows * pages)))
                };
                let new = match b {
                    HAS_AT => small(below(pages * cells + 2)),
                    // Past the buffer now and then.
                    _ => small(if below(6) == 0 { 2000 } else { below(64) }),
                };
                (b, i, new)
            });
            if let Some((b, i, new)) = changed {
                let old = std::mem::replace(&mut words.get_mut(&b).expect("a table")[i], new);
                was = Some((b, i, old));
            }
            let mut mem = ByteMemory::empty();
            for (b, words) in &words {
                let bytes = if wide && *b == STARTS_AT {
                    words
                        .iter()
                        .flat_map(|w| i64::from(*w).to_le_bytes())
                        .collect()
                } else {
                    words.iter().flat_map(|w| w.to_le_bytes()).collect()
                };
                mem.replace(
                    DeviceAddr {
                        device: 0,
                        offset: first(*b),
                    },
                    bytes,
                );
            }
            let at = At {
                d: &d,
                plan: 0,
                args: &args,
                mem: &mem,
                uploads: &[],
                members: &[],
                storage: &[],
                first_row: 0,
            };
            let mut one = v.clone();
            if item_0 {
                one.bounds[0] = line(1, &[]);
            }
            let place = |r: BufRange| Span {
                gpu: 0,
                at: first(r.buffer.0) + r.start,
                bytes: r.end - r.start,
            };
            let own = view_bytes(&d.plans[0].frame, &one, &args, &mem, units).ok();
            let own = own.map(|found| joined(found.into_iter().map(place).collect()));
            let before = unit::WALKED.get();
            let found = at.lying(&v, units, item_0).ok();
            let walks = unit::WALKED.get() - before;
            assert_eq!(
                found, own,
                "seed {seed}, step {step}: {units:?}, after {changed:?}"
            );
            refused += usize::from(own.is_none());
            // A walk that is refused is not kept, so the next one may be made.
            let goes_by = changed.is_none_or(|(b, i, _)| by.contains(&(b, i)));
            (read, unread) = (read + usize::from(goes_by), unread + usize::from(!goes_by));
            // Of a word whose place nobody can say in bytes all of the box count as read, so a walk
            // may be one too many there.
            if !goes_by && walks > 0 && !by_the_step {
                needless.push(format!(
                    "seed {seed}, step {step}: {units:?}, after {changed:?}"
                ));
            }
            // By the points: each guard's words, whether it holds or not, and the page of each
            // point where all hold.
            by.clear();
            if own.is_none() {
                by.extend((0..64).flat_map(|i| [(STARTS_AT, i), (HAS_AT, i)]));
                continue;
            }
            let rows = if item_0 { 1 } else { rows };
            by.extend((0..64).map(|i| (HAS_AT, i)));
            for n in 0..rows * pages * cells * pages * cells {
                let x = [
                    n / (pages * cells * pages * cells),
                    n / (pages * cells) % (pages * cells),
                    n / cells % pages,
                    n % cells,
                ];
                if v.guards
                    .iter()
                    .all(|g| affine_at(&mem, &args, &x, g).expect("a value") >= 0)
                {
                    by.insert((
                        STARTS_AT,
                        to_usize(linear_at(&args, &x, &page.index).expect("a place")),
                    ));
                }
            }
        }
    }
    assert!(
        needless.is_empty(),
        "{} walks for {unread} words that no point goes by, first {}",
        needless.len(),
        needless[0]
    );
    let enough = [unread, read, refused].iter().all(|n| *n > 100);
    assert!(
        all_seeds.end - all_seeds.start < 400 || enough,
        "{unread} unread, {read} read, {refused} refused"
    );
}

fn small(x: i64) -> i32 {
    i32::try_from(x).expect("small")
}

/// A view, which of its bytes, for the first item alone or not, and the step's numbers.
type Case = (ViewData, (Units, bool), Vec<i64>);

/// **What is found in memory was found for the very same view**: each of these differs from the
/// first of its list in one thing alone that its bytes hang on, and each is asked while the first
/// stands in memory. It has the bytes, or the refusal, that a walk of its own gives, and they are
/// not the first one's.
#[test]
fn bytes_from_memory_are_those_of_the_very_view() {
    let cell = |buffer, constant, width| CellData {
        buffer: BufferIx(buffer),
        offset: affine(line(constant, &[(4, 0)]), vec![]),
        width,
    };
    // Four numbers, but for those that the guard shuts out: `d0 <= most`.
    let up_to = |most| affine(line(most, &[(-1, 0)]), vec![]);
    let plain = || ViewData {
        cells: vec![cell(BIAS, 0, 4)],
        ..view(&[4], vec![up_to(2)], BIAS, up_to(0))
    };
    // The step's first number, so many times.
    let number = |by| (by, VarData::Param(ParamIx(0)));
    let with = |f: &dyn Fn(&mut ViewData)| {
        let mut v = plain();
        f(&mut v);
        v
    };
    let stride = with(&|v| v.cells[0].offset.linear.stride_terms = vec![(0, 0)]);
    // The same along a coordinate after the item, where a run of numbers is one step of the walk.
    let row = LinearData {
        stride_terms: vec![(1, 0)],
        ..line(0, &[(32, 0), (4, 1)])
    };
    let run = view(&[2, 4], vec![], BIAS, affine(row, vec![]));
    let from = with(&|v| v.cells[0].offset.linear.terms.push(number(4)));
    let guard = with(&|v| v.guards[0].linear.terms.push(number(1)));
    let bound = with(&|v| {
        (v.bounds, v.guards) = (
            vec![LinearData {
                terms: vec![number(1)],
                ..line(0, &[])
            }],
            vec![],
        )
    });
    let two = |x, y| with(&|v| v.cells = vec![cell(x, 0, 4), cell(y, 64, 4)]);
    let three = |x| with(&|v| v.cells = vec![cell(BIAS, 0, 4), cell(x, 32, 4), cell(X, 64, 4)]);
    let units = with(&|v| v.write_units = vec![cell(BIAS, 32, 4)]);
    let open = |bounds: &[i64], guards: usize| ViewData {
        cells: vec![cell(BIAS, 0, 4)],
        ..view(
            bounds,
            vec![affine(line(0, &[]), vec![]); guards],
            BIAS,
            up_to(0),
        )
    };
    let of_item = |var: VarData| {
        let mut v = open(&[3], 0);
        v.cells[0].offset.linear.terms = vec![(4, var)];
        v
    };
    // Its sum is past 64 bits on the way, and would not be with the constant and the step's number
    // put together first.
    let far = with(&|v| {
        v.cells[0].offset.linear.constant = -i64::MAX;
        v.cells[0].offset.linear.terms.push(number(1));
    });
    let state = contract(last(), Picks::None).inputs[1].view.clone();
    let (all, first_item) = ((Units::Cells, false), (Units::Cells, true));
    // The first of each list stands in memory as the others are asked.
    let lists: Vec<(&str, Vec<Case>)> = vec![
        (
            "a number of the step as a stride",
            vec![(stride.clone(), all, vec![4]), (stride, all, vec![8])],
        ),
        (
            "a number of the step as the stride of a run",
            vec![(run.clone(), all, vec![0]), (run, all, vec![4])],
        ),
        (
            "a number of the step in an offset",
            vec![(from.clone(), all, vec![1]), (from.clone(), all, vec![2])],
        ),
        (
            "a number that the step does not have",
            vec![(from.clone(), all, vec![1]), (from, all, vec![])],
        ),
        (
            "a number of the step in a guard",
            vec![(guard.clone(), all, vec![0]), (guard, all, vec![-1])],
        ),
        (
            "a number of the step as a bound",
            vec![(bound.clone(), all, vec![1]), (bound, all, vec![2])],
        ),
        (
            "a sum past 64 bits",
            vec![(plain(), all, vec![i64::MAX]), (far, all, vec![i64::MAX])],
        ),
        (
            "a guard's constant",
            vec![
                (plain(), all, vec![]),
                (with(&|v| v.guards = vec![up_to(1)]), all, vec![]),
            ],
        ),
        (
            "no guard",
            vec![
                (plain(), all, vec![]),
                (with(&|v| v.guards = vec![]), all, vec![]),
            ],
        ),
        (
            "a guard in the place of a bound",
            vec![
                (open(&[4, 0], 0), all, vec![]),
                (open(&[4], 1), all, vec![]),
            ],
        ),
        (
            "a cell's width",
            vec![
                (plain(), all, vec![]),
                (with(&|v| v.cells[0].width = 2), all, vec![]),
            ],
        ),
        (
            "a cell's place",
            vec![
                (plain(), all, vec![]),
                (with(&|v| v.cells = vec![cell(BIAS, 16, 4)]), all, vec![]),
            ],
        ),
        (
            "what an offset makes of the item",
            vec![
                (of_item(VarData::ItemDiv(3)), all, vec![]),
                (of_item(VarData::ItemMod(3)), all, vec![]),
            ],
        ),
        (
            "another buffer",
            vec![
                (plain(), all, vec![]),
                (with(&|v| v.cells = vec![cell(X, 0, 4)]), all, vec![]),
            ],
        ),
        (
            "two buffers",
            vec![
                (two(BIAS, BIAS), all, vec![]),
                (two(BIAS, X), all, vec![]),
                (two(X, BIAS), all, vec![]),
            ],
        ),
        (
            "which of two buffers",
            vec![(three(BIAS), all, vec![]), (three(X), all, vec![])],
        ),
        (
            "the write units",
            vec![
                (units.clone(), all, vec![]),
                (units, (Units::WriteUnits, false), vec![]),
            ],
        ),
        (
            "the index words",
            vec![
                (state.clone(), all, vec![]),
                (state, (Units::Words, false), vec![]),
            ],
        ),
        (
            "the first item alone",
            vec![(plain(), all, vec![]), (plain(), first_item, vec![])],
        ),
        (
            "a buffer that is too short",
            vec![
                (with(&|v| v.guards = vec![]), all, vec![]),
                (
                    with(&|v| (v.guards, v.cells) = (vec![], vec![cell(HAS_AT, 0, 4)])),
                    all,
                    vec![],
                ),
            ],
        ),
        (
            "a rank that is not its bounds'",
            vec![(plain(), all, vec![]), (with(&|v| v.rank = 2), all, vec![])],
        ),
    ];
    // How long a walk is allowed to be hangs on both, the cells and the write units: a view in
    // blocks of 128 is walked by its blocks where it has a code and a scale, whichever of them are
    // asked.
    let split = |by: i64| affine(line(0, &[(by, 2), (-128 * by, 3), (-by, 4)]), vec![]);
    let blocks = ViewData {
        cells: vec![cell(BIAS, 0, 1), cell(BIAS, 0, 4)],
        ..view(
            &[1, 1, 100_000_000, 781_250, 128],
            vec![split(1), split(-1)],
            BIAS,
            up_to(0),
        )
    };
    let walked = |at: &At<'_>, v: &ViewData, (units, item_0): (Units, bool)| {
        let one = ViewData {
            bounds: if item_0 {
                vec![line(1, &[])]
            } else {
                v.bounds.clone()
            },
            ..v.clone()
        };
        let place = |r: BufRange| Span {
            gpu: 0,
            at: first(r.buffer.0) + r.start,
            bytes: r.end - r.start,
        };
        let found = view_bytes(&at.d.plans[0].frame, &one, at.args, at.mem, units).ok()?;
        Some(joined(found.into_iter().map(place).collect()))
    };
    at_unit(contract(last(), Picks::None), &[], |at, _| {
        for (what, list) in lists {
            let mut found = vec![];
            for (v, how, ints) in list {
                let args = RealArgs {
                    ints,
                    base: at.args.base.clone(),
                };
                let at = At {
                    args: &args,
                    d: at.d,
                    mem: at.mem,
                    uploads: at.uploads,
                    storage: at.storage,
                    ..*at
                };
                let right = walked(&at, &v, how);
                assert_eq!(at.lying(&v, how.0, how.1).ok(), right, "{what}");
                assert!(
                    !found.contains(&right),
                    "{what}: the same bytes, so nothing is asked"
                );
                found.push(right);
            }
            assert!(found[0].is_some(), "{what}");
        }
        let units = (Units::WriteUnits, false);
        assert_eq!(walked(at, &blocks, units), Some(vec![]));
        assert_eq!(at.lying(&blocks, units.0, units.1), Ok(vec![]));
    });
}

/// The seeds that a random test goes through: `CORAL_RANDOM_SEEDS=FROM..TO` for others, so also for
/// one alone.
fn seeds(most: u64) -> std::ops::Range<u64> {
    let Ok(text) = std::env::var("CORAL_RANDOM_SEEDS") else {
        return 0..most;
    };
    let ends = text
        .split_once("..")
        .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
    let (from, to) = ends.expect("CORAL_RANDOM_SEEDS=FROM..TO");
    from..to
}

/// **The index words of a unit, and those of its longest row, are those of each of its points**:
/// random rows over kept positions, whose pages go by a table, and of which one in the middle may
/// be the longest. `d0` is the row, `d1` the position, `step_graph_after` its page and `d3` its
/// place there; each of up to three guards bounds the position by the row.
#[test]
fn a_random_units_index_words_are_those_of_its_points() {
    let (all_seeds, mut red, mut middle) = (seeds(3000), vec![], 0);
    for seed in all_seeds.clone() {
        let mut state = seed.wrapping_mul(0xA076_1D64_78BD_642F);
        let mut below = |n: i64| {
            // SplitMix64.
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = state;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((x ^ (x >> 31)) % n.unsigned_abs()).cast_signed()
        };
        let (rows, pages, cells) = (1 + below(10), 1 + below(4), 1 + below(3));
        let mut guards: Vec<AffineData> = (0..1 + below(3))
            .map(|_| affine(line(below(10), &[(below(5) - 2, 0), (-1, 1)]), vec![]))
            .collect();
        for sign in [1, -1] {
            guards.push(affine(
                line(0, &[(cells * sign, 2), (sign, 3), (-sign, 1)]),
                vec![],
            ));
        }
        // The table is STARTS_AT's in a frame of its own: 64 words, no two alike.
        let page = word(
            STARTS_AT,
            line(below(8), &[(1, 2), (if below(3) == 0 { 4 } else { 0 }, 0)]),
        );
        let place = affine(line(0, &[(4, 3)]), vec![(4 * cells, page.clone())]);
        let v = view(&[rows, pages * cells, pages, cells], guards, X, place);
        let window = (below(3) == 0).then(|| to_usize(1 + below(6)));
        let port = PortData {
            view: v.clone(),
            members: affine(line(1, &[]), vec![]),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let c = ContractData {
            events: vec![],
            items: affine(line(rows, &[]), vec![]),
            inputs: vec![port],
            body: vec![],
            outputs: vec![],
        };
        let mut d = deployment(contract(last(), Picks::None));
        d.plans[0].frame.allocs[to_usize(X.cast_signed())].tiles = vec![line(4096, &[])];
        d.plans[0].frame.allocs[to_usize(STARTS_AT.cast_signed())].tiles = vec![line(256, &[])];
        let d = Arc::new(d);
        let base = (0..=MADE)
            .map(|b| DeviceAddr {
                device: 0,
                offset: first(b),
            })
            .collect();
        let args = RealArgs { ints: vec![], base };
        let mut mem = ByteMemory::empty();
        let table: Vec<u8> = (0..64i32)
            .flat_map(|w| (w * 5 % 64).to_le_bytes())
            .collect();
        mem.replace(
            DeviceAddr {
                device: 0,
                offset: first(STARTS_AT),
            },
            table,
        );
        let at = At {
            d: &d,
            plan: 0,
            args: &args,
            mem: &mem,
            uploads: &[],
            members: &[],
            storage: &[],
            first_row: 0,
        };
        // Each point of the box where every guard holds.
        let value = |a: &AffineData, x: &[i64]| affine_at(&mem, &args, x, a).expect("a value");
        let mut points: Vec<Vec<i64>> = vec![];
        for n in 0..rows * pages * cells * pages * cells {
            let x = [
                n / (pages * cells * pages * cells),
                n / (pages * cells) % (pages * cells),
                n / cells % pages,
                n % cells,
            ];
            if v.guards.iter().all(|g| value(g, &x) >= 0) {
                points.push(x.to_vec());
            }
        }
        let each =
            |f: words::OnPoint<'_, Vec<i64>>| points.iter().try_for_each(|x| f(x[0], x[1], x));
        let (mut all, mut longest) = (BTreeSet::new(), BTreeSet::new());
        words::weighing(&each, window, &mut |long, x| {
            let i = linear_at(&args, x, &page.index)
                .expect("a place")
                .unsigned_abs();
            let w = Span {
                gpu: 0,
                at: first(STARTS_AT) + 4 * i,
                bytes: 4,
            };
            all.insert(w);
            if long {
                longest.insert(w);
            }
            Ok(())
        })
        .expect("the points");
        let windows = window.map(|w| (0, w)).into_iter().collect();
        let found = index::index_words(&at, &c, &windows)
            .expect("the words")
            .remove(&STARTS_AT)
            .unwrap_or_default();
        let last = |row: i64| points.iter().filter(|x| x[0] == row).map(|x| x[1]).max();
        let most = (0..rows).filter_map(last).max();
        middle += usize::from(most.is_some() && last(0) < most && last(rows - 1) < most);
        for (what, found, right) in [
            ("all of them", found.words, all),
            ("the longest row's", found.longest, longest),
        ] {
            if found != right {
                red.push(format!(
                    "{what} at seed {seed}: {} words, and its points go by {}",
                    found.len(),
                    right.len()
                ));
            }
        }
    }
    assert!(
        red.is_empty(),
        "{} times of the seeds {all_seeds:?}, first {}",
        red.len(),
        red[0]
    );
    assert!(
        all_seeds.end - all_seeds.start < 3000 || middle > 100,
        "the longest row is in the middle {middle} times"
    );
}

fn to_usize(x: i64) -> usize {
    usize::try_from(x).expect("a number of a thing")
}

/// **A bound asked at the points that read a changed word says what it says at all of its points**,
/// for each word of the step's tables with numbers that break some facts and keep others, alone and
/// with the word behind it, and for the whole table. A change that no fact reads leaves each as it
/// was, and a change of all that a bound reads is asked of the whole.
#[test]
fn a_bound_is_asked_where_a_changed_word_is_read() {
    // Beside those of each row by itself one with a guard, that speaks of the next row's word too.
    let from_2 = affine(line(-2, &[]), vec![side_word(1, 1, 0)]);
    let next = bound(1, vec![from_2], -1, vec![side_word(1, 0, 1)]);
    // And those of the 20 places of a row's page: the number goes up or down along them; a guard
    // lets the first six in alone; and the place is the word's own.
    let along = |by: i64, more: i64, guards: Vec<AffineData>, index: u64| AssertData::AllHold {
        rank: 2,
        bounds: [ROWS, if index == 0 { 20 } else { ROWS }]
            .map(|n| line(n, &[]))
            .to_vec(),
        guards,
        conclusion: affine(
            line(more, &[(by, 1)]),
            vec![(1, word(STATES, line(0, &[(1, index)])))],
        ),
    };
    let first_six = affine(line(5, &[(-1, 1)]), vec![]);
    let pages = vec![
        along(-1, 19, vec![], 0),
        along(1, 0, vec![], 0),
        along(-1, 5, vec![first_six], 0),
        along(-1, 3, vec![], 1),
    ];
    let facts = || [count_is_the_length(), vec![next.clone()], pages.clone()].concat();
    let (mut held, mut broke, mut left, mut unread) = (0, 0, 0, 0);
    let mut of_pages = [[0; 2]; 4];
    at_counted(facts(), |at, _| {
        let words = side_words();
        for k in 0..words.len() / 4 {
            for new in [-1000, -1, 0, 1, 2, 3, 1000] {
                for n in [1, 2, words.len() / 4]
                    .into_iter()
                    .filter(|n| k + n <= words.len() / 4)
                {
                    let mut now = words.clone();
                    let new = i32::to_le_bytes(new);
                    now[4 * k..4 * (k + n)].copy_from_slice(&new.repeat(n));
                    let mut mem = ByteMemory::empty();
                    let place = DeviceAddr {
                        device: 0,
                        offset: first(STATES),
                    };
                    mem.replace(place, now);
                    let at = At { mem: &mem, ..*at };
                    let one = entry(STATES, k);
                    let over = [Span {
                        bytes: 4 * n as u64,
                        ..one
                    }];
                    for (place, f) in facts().into_iter().enumerate() {
                        let whole = ints_ok(std::slice::from_ref(&f), &mem, at.args).is_ok();
                        // One whose changed words it reads at as many points as it has is left to
                        // the whole.
                        let Some(said) = still_holds(&at, &f, &over) else {
                            left += 1;
                            continue;
                        };
                        assert_eq!(said, whole, "word {k} and {n}, {}", unit::fact_text(&f));
                        if let Some(p) = place.checked_sub(facts().len() - pages.len()) {
                            of_pages[p][usize::from(whole)] += 1;
                        }
                        held += usize::from(whole);
                        broke += usize::from(!whole);
                    }
                }
            }
        }
        for f in facts()
            .iter()
            .filter(|f| matches!(f, AssertData::AllHold { .. }))
        {
            assert_eq!(still_holds(at, f, &[whole(X)]), Some(true));
            unread += 1;
        }
    });
    assert!(
        held > 100 && broke > 20 && left > 0 && unread > 0,
        "{held} {broke} {left} {unread}"
    );
    assert!(of_pages.iter().flatten().all(|n| *n > 0), "{of_pages:?}");
}

/// **The one value of a pinned coordinate is worked out from the bounds that are lines along it**,
/// and is what a look at every value finds: none, one or several. A pool has some hundred thousand
/// entries, and a step 4,096 rows that each look for their own, so nobody waits for a look at all
/// of them.
#[test]
fn a_pinned_number_is_found_by_its_bounds() {
    at_counted(vec![], |at, _| {
        // `by * z + word(t) + more >= 0`, the word at the row or at the pinned coordinate itself.
        let guard = |by: i64, times: i64, more: i64, place: u64| {
            affine(
                line(more, &[(by, 3)]),
                vec![(times, word(STATES, line(0, &[(1, place)])))],
            )
        };
        let pin = |count: i64, guards: Vec<AffineData>| PinData {
            guards,
            count: line(count, &[]),
        };
        let every = |p: &PinData, item: usize, count: i64| {
            let holds = |q: &i64| {
                let x = [item as i64, 0, 0, *q];
                let of = |g: &AffineData| affine_at(at.mem, at.args, &x, g);
                p.guards.iter().all(|g| of(g).is_some_and(|x| x >= 0))
            };
            (0..count).filter(holds).collect::<Vec<i64>>()
        };
        let mut found = [0; 3];
        for (block, wide) in [(1, 0), (4, 3), (4, 2), (4, 7), (3, 2)] {
            for more in [-9, -1, 0, 1, 5, 40] {
                for place in [0, 3] {
                    // The block `z` in which the word lies: `block * z <= word + more + wide`, and
                    // not below it.
                    let p = pin(
                        12,
                        vec![
                            guard(-block, 1, more + wide, place),
                            guard(block, -1, -more, 0),
                        ],
                    );
                    for item in 0..4 {
                        let all = every(&p, item, 12);
                        found[all.len().min(2)] += 1;
                        let said = unit::point_of(at, Some(&p), item).ok();
                        let one = (all.len() == 1).then(|| vec![item as i64, 0, 0, all[0]]);
                        assert_eq!(
                            said, one,
                            "{block} {wide} {more} {place}, item {item}: {all:?}"
                        );
                    }
                }
            }
        }
        assert!(found.iter().all(|n| *n > 5), "{found:?}");
        // Nobody could look at each of these.
        let p = pin(
            1 << 60,
            vec![guard(-1, 1, 1 << 59, 0), guard(1, -1, -(1 << 59), 0)],
        );
        let own = i64::from(i32::from_le_bytes(
            side_words()[..4].try_into().expect("four"),
        ));
        assert_eq!(
            unit::point_of(at, Some(&p), 0),
            Ok(vec![0, 0, 0, (1 << 59) + own])
        );
    });
}

/// **A view of many points whose guards go by no word**: each position of two slots, on the page
/// that a table names for it, as a kernel that is given a whole pool says it. It names 8,192
/// positions of each slot on eight pages of 1,024, and goes by 16 words. Its bytes are those of a
/// walk of their own after any word is another one, and with the words that it had before it is not
/// walked again.
#[test]
fn a_view_of_every_position_goes_by_its_table() {
    let same_place = |by: i64| {
        let mut l = line(0, &[]);
        l.terms = vec![
            (by, VarData::Dim(1)),
            (-1024 * by, VarData::Dim(3)),
            (-by, VarData::Dim(4)),
        ];
        affine(l, vec![])
    };
    let mut page = line(0, &[]);
    page.terms = vec![(8, VarData::Dim(0)), (1, VarData::Dim(3))];
    at_counted(vec![], |at, unit| {
        let v = ViewData {
            rank: 5,
            bounds: [2, 8192, 1, 8, 1024].map(|n| line(n, &[])).to_vec(),
            guards: vec![same_place(1), same_place(-1)],
            cells: vec![CellData {
                buffer: BufferIx(X),
                offset: affine(line(0, &[]), vec![(4, word(STATES, page.clone()))]),
                width: 4,
            }],
            write_units: vec![],
            ..unit.contract().inputs[0].view.clone()
        };
        let own = side_words();
        let mut walks = 0;
        for k in 0..own.len() / 4 {
            for new in [0, 6, 7] {
                for words in [Some(new), None] {
                    let mut now = own.clone();
                    if let Some(new) = words {
                        now[4 * k..4 * (k + 1)].copy_from_slice(&i32::to_le_bytes(new));
                    }
                    let mut mem = ByteMemory::empty();
                    let place = DeviceAddr {
                        device: 0,
                        offset: first(STATES),
                    };
                    mem.replace(place, now);
                    let at = At { mem: &mem, ..*at };
                    let was = unit::WALKED.get();
                    let found = at.lying(&v, Units::Cells, false).expect("its bytes");
                    walks += unit::WALKED.get() - was;
                    let all = at.runs(&v, false).expect("its cells");
                    assert_eq!(
                        found,
                        joined(all.into_iter().map(|r| r.1).collect()),
                        "word {k} is {words:?}"
                    );
                }
            }
        }
        // Once by the step's own words, and once for each other word.
        assert!(walks <= 1 + 3 * own.len() / 4, "{walks}");
        // Whether it stays in its buffer is said by the points that read the other words, as a walk
        // of all says it.
        let (mut stay, mut leave) = (0, 0);
        for k in 0..own.len() / 4 {
            for new in [-1_000_000, -1, 0, 7, 1_000_000] {
                for n in [1, 2].into_iter().filter(|n| k + n <= own.len() / 4) {
                    let mut now = own.clone();
                    now[4 * k..4 * (k + n)].copy_from_slice(&i32::to_le_bytes(new).repeat(n));
                    let mut mem = ByteMemory::empty();
                    let place = DeviceAddr {
                        device: 0,
                        offset: first(STATES),
                    };
                    mem.replace(place, now);
                    let at = At { mem: &mem, ..*at };
                    let over = [Span {
                        bytes: 4 * n as u64,
                        ..entry(STATES, k)
                    }];
                    let whole = at.runs(&v, false).is_ok();
                    // Two words at the ends of two rows are read all over the box, which is left to
                    // a walk of all.
                    let Some(said) = still_lies(&at, &v, &over) else {
                        assert_eq!(n, 2, "word {k}: one word is not read everywhere");
                        continue;
                    };
                    assert_eq!(said, whole, "word {k}, {n}: {new}");
                    stay += usize::from(whole);
                    leave += usize::from(!whole);
                }
            }
        }
        assert!(stay > 20 && leave > 20, "{stay} {leave}");
    });
}

//! A scatter by a word of a list (`out_exact`). A made-up unit passes: each token stores its state
//! at the slot that a list names. Each planted fault is refused at its own rule, by name.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_plan_units::owned_cells::STORED_ELSEWHERE;
use coral_plan_units::one_output::*;
use coral_plan_units::unit::*;
use coral_plan_units::one_output::NOT_SHOWN;
use coral_spec::model::value::WordKindData;

/// The tokens a batch may have, the elements of a value, and the slots.
const TOKENS: i64 = 8;
const LEN: i64 = 64;
const SLOTS: i64 = 12;
/// Bytes of a value.
const WIDE: i64 = 4 * LEN;
/// Parameter: the batch's tokens, 1 to `TOKENS`.
const N: u64 = 0;
/// Buffers: the tokens that the unit reads, the states, the list of slots; and a second list and
/// state.
const INPUT: u64 = 0;
const STATES: u64 = 1;
const SLOT: u64 = 2;
const OTHER_LIST: u64 = 3;
const SPARE: u64 = 4;

fn dim(d: u64) -> VarData {
    VarData::Dim(d)
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn c(constant: i64) -> LinearData {
    lin(constant, vec![])
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn tokens() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(N)))])
}

/// Entry `i` of a list, for item `i`.
fn entry(list: u64) -> WordData {
    WordData {
        buffer: BufferIx(list),
        index: lin(0, vec![(1, dim(0))]),
        kind: WordKindData::I32,
    }
}

/// `linear + k * list[i]`.
fn with(linear: LinearData, k: i64, list: u64) -> AffineData {
    AffineData {
        linear,
        words: vec![(k, entry(list))],
    }
}

/// `0 <= list[i] <= last` for every token: two facts.
fn range(list: u64, last: i64) -> Vec<AssertData> {
    let fact = |conclusion| AssertData::AllHold {
        rank: 1,
        bounds: vec![c(TOKENS)],
        guards: vec![],
        conclusion,
    };
    vec![fact(with(c(0), 1, list)), fact(with(c(last), -1, list))]
}

/// `last - list[i] >= 0`.
fn up_to(last: i64, list: u64) -> AffineData {
    with(c(last), -1, list)
}

/// The entries of `list` that are slots are pairwise distinct.
fn distinct(list: u64) -> AssertData {
    let guards = vec![up_to(SLOTS - 1, list)];
    AssertData::Distinct {
        rank: 1,
        bounds: vec![c(TOKENS)],
        guards,
        value: with(c(0), 1, list),
    }
}

/// The list of slots names slots, or holds the mark `SLOTS`.
fn slots() -> Vec<AssertData> {
    range(SLOT, SLOTS)
}

/// One value of `LEN` floats an item, at `offset` in `buffer`; stored if `write`.
fn view(buffer: u64, offset: AffineData, write: bool) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset,
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![tokens(), c(1), c(LEN)],
        guards: vec![],
        write_units: if write { vec![cell.clone()] } else { vec![] },
        cells: vec![cell],
        codec: 0,
        lane: c(0),
    }
}

/// Values token after token.
fn by_item() -> AffineData {
    aff(lin(0, vec![(WIDE, dim(0)), (4, dim(2))]))
}

/// Values at the places that a list names.
fn by_word(list: u64) -> AffineData {
    with(lin(0, vec![(4, dim(2))]), WIDE, list)
}

fn target(base: u64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        group: aff(c(-2)),
        index: aff(lin(0, vec![(1, dim(0))])),
        element: aff(lin(0, vec![(1, dim(2))])),
        pin: None,
    }
}

struct Case {
    nodes: NodesData,
    kinds: Vec<OpKindData>,
    lens: LensData,
    frame: FrameData,
    k: ContractData,
    b: BindingData,
}

/// Node 1 is computed for each token from node 0, and stored at the token's slot; a token whose
/// list entry is the mark is not stored.
fn case() -> Case {
    let input = InputData {
        source: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    let node = |op, inputs| ExpansionNodes {
        subs: Places::of(vec![Some(NodeData { op, inputs })], None),
    };
    let launch = LaunchData {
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
    let int_pre = [slots(), vec![distinct(SLOT)]].concat();
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre,
        int_post: vec![],
    };
    let tiles = vec![
        c(TOKENS * WIDE),
        c(SLOTS * WIDE),
        c(4 * TOKENS),
        c(4 * TOKENS),
        c(SLOTS * WIDE),
    ];
    let live = vec![up_to(SLOTS - 1, SLOT)];
    let states = ViewData {
        guards: live.clone(),
        ..view(STATES, by_word(SLOT), true)
    };
    Case {
        nodes: NodesData {
            expansions: vec![node(0, vec![]), node(1, vec![input])],
        },
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        lens: LensData {
            expansion_lens: (0..2)
                .map(|_| ExpansionLens {
                    subs: Places::of(vec![LEN as u64], 0),
                })
                .collect(),
        },
        frame: FrameData {
            params: vec![(1, TOKENS)],
            allocs: vec![AllocData { device: 0, tiles }],
            buffers: (0..5)
                .map(|b| BufferData {
                    alloc: 0,
                    first: b,
                    count: 1,
                })
                .collect(),
        },
        k: ContractData {
            events: vec![event],
            items: aff(tokens()),
            inputs: vec![PortData {
                view: view(INPUT, by_item(), false),
                members: aff(c(1)),
                zero: vec![],
                mirror: None,
                pin: None,
            }],
            body: vec![BodyNodeData {
                op: 1,
                args: vec![OperandData::Input(0)],
                len: aff(c(LEN)),
            }],
            outputs: vec![OutputData {
                view: states,
                source: OperandData::Body(0),
                live,
                pin: None,
            }],
        },
        b: BindingData {
            body_nodes: vec![NodeIdData {
                base: NodeIx(1),
                sub: 0,
            }],
            item_group: aff(c(-2)),
            item_index: aff(lin(0, vec![(1, dim(0))])),
            inputs: vec![target(0)],
            outputs: vec![target(1)],
        },
    }
}

/// One change of the unit.
type Edit = fn(&mut Case);

/// The unit after `edit`.
fn run(edit: impl FnOnce(&mut Case)) -> Result<(), Refusal> {
    let mut x = case();
    edit(&mut x);
    let t = UnitTables {
        nodes: &x.nodes,
        kinds: &x.kinds,
        lens: &x.lens,
        frame: &x.frame,
    };
    check_unit(
        &t,
        &x.k,
        &x.b,
        Site::none(),
        &mut StartAnswers::new(),
        &mut 0,
    )
}

/// The unit whose first event states `facts` in place of its own.
fn check_facts(facts: Vec<Vec<AssertData>>) -> Result<(), Refusal> {
    run(|x| x.k.events[0].int_pre = facts.concat())
}

fn failed(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    Err(Refusal::Failed {
        rule: Rule::Bindings,
        cause,
        site: Site::none(),
        values,
    })
}

fn output(cause: &'static str) -> Result<(), Refusal> {
    failed(cause, vec![0])
}

#[test]
fn a_scatter_by_slot_passes() {
    assert_eq!(run(|_| {}), Ok(()));
    // Every token has a slot, and every token is stored.
    let all = |x: &mut Case| {
        let every = AssertData::Distinct {
            rank: 1,
            bounds: vec![tokens()],
            guards: vec![],
            value: with(c(0), 1, SLOT),
        };
        x.k.events[0].int_pre = [range(SLOT, SLOTS - 1), vec![every]].concat();
        x.k.outputs[0].view.guards.clear();
        x.k.outputs[0].live.clear();
    };
    assert_eq!(run(all), Ok(()));
}

/// The list is read at the unit's entry, where the first event starts: a fact that a later event
/// starts from, or that an event leaves, does not count.
#[test]
fn a_fact_of_a_later_event_does_not_count() {
    let later = |x: &mut Case| {
        let mut second = x.k.events[0].clone();
        second.preds = vec![0];
        x.k.events[0].int_pre = slots();
        x.k.events.push(second);
    };
    assert_eq!(run(later), output(ELEMENTS_MEET));
    let left = |x: &mut Case| {
        later(x);
        x.k.events[0].int_post = vec![distinct(SLOT)];
    };
    assert_eq!(run(left), output(ELEMENTS_MEET));
}

#[test]
fn a_scatter_loads_no_list_that_its_unit_writes() {
    let writes = |list: u64| {
        run(|x| {
            let cell = CellData {
                buffer: BufferIx(list),
                offset: aff(lin(0, vec![(4, dim(0))])),
                width: 4,
            };
            let mut v = view(list, by_item(), false);
            v.rank = 1;
            v.bounds.truncate(1);
            v.cells.clear();
            v.write_units = vec![cell];
            x.k.events[0].writes.push(v);
        })
    };
    assert_eq!(writes(SLOT), output(OUT_WORD_WRITTEN));
    assert_eq!(writes(OTHER_LIST), Ok(()));
}

#[test]
fn a_scatter_without_the_distinct_fact_is_refused() {
    assert_eq!(check_facts(vec![slots()]), output(ELEMENTS_MEET));
    // The fact is about another list.
    assert_eq!(
        check_facts(vec![
            slots(),
            range(OTHER_LIST, SLOTS),
            vec![distinct(OTHER_LIST)]
        ]),
        output(ELEMENTS_MEET)
    );
    // It speaks of the first tokens alone.
    let short = |x: &mut Case| {
        if let Some(AssertData::Distinct { bounds, .. }) = x.k.events[0].int_pre.last_mut() {
            bounds[0] = c(TOKENS - 1);
        }
    };
    assert_eq!(run(short), output(ELEMENTS_MEET));
    // It speaks of the tokens whose slot is not the last one, and the last slot may be there twice.
    let but_last = |x: &mut Case| {
        if let Some(AssertData::Distinct { guards, .. }) = x.k.events[0].int_pre.last_mut() {
            guards[0] = up_to(SLOTS - 2, SLOT);
        }
    };
    assert_eq!(run(but_last), output(ELEMENTS_MEET));
}

/// The places of the list are different, and two of them still meet: a slot is one element shorter
/// than a value.
#[test]
fn two_slots_with_one_place_are_refused() {
    let short = |x: &mut Case| {
        let v = &mut x.k.outputs[0].view;
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset.words[0].0 = WIDE - 4;
        }
    };
    assert_eq!(run(short), output(ELEMENTS_MEET));
}

#[test]
fn the_mark_of_an_unused_place_is_no_slot() {
    // No guard: a token with the mark is stored past the last slot.
    let open = |x: &mut Case| {
        x.k.outputs[0].view.guards.clear();
        x.k.outputs[0].live.clear();
    };
    assert_eq!(run(open), output(OUT_OFFSET));
    // A guard that lets the mark through.
    let wide = |x: &mut Case| {
        x.k.outputs[0].view.guards = vec![up_to(SLOTS, SLOT)];
        x.k.outputs[0].live = vec![up_to(SLOTS, SLOT)];
    };
    assert_eq!(run(wide), output(OUT_OFFSET));
    // A guard on another list.
    let other = |x: &mut Case| {
        x.k.events[0].int_pre.extend(range(OTHER_LIST, SLOTS));
        x.k.outputs[0].view.guards = vec![up_to(SLOTS - 1, OTHER_LIST)];
        x.k.outputs[0].live = vec![up_to(SLOTS - 1, OTHER_LIST)];
    };
    assert_eq!(run(other), output(OUT_OFFSET));
}

/// The mark is -1, a number below the first slot: the view's own guard keeps it out.
#[test]
fn a_mark_below_the_first_slot_is_no_slot() {
    let marked = |guards: Vec<AffineData>| {
        run(|x| {
            let fact = |conclusion| AssertData::AllHold {
                rank: 1,
                bounds: vec![c(TOKENS)],
                guards: vec![],
                conclusion,
            };
            let used = vec![with(c(0), 1, SLOT)];
            let differ = AssertData::Distinct {
                rank: 1,
                bounds: vec![c(TOKENS)],
                guards: used,
                value: with(c(0), 1, SLOT),
            };
            x.k.events[0].int_pre = vec![
                fact(with(c(1), 1, SLOT)),
                fact(up_to(SLOTS - 1, SLOT)),
                differ,
            ];
            x.k.events[0].int_pre.extend(range(OTHER_LIST, SLOTS));
            x.k.outputs[0].view.guards = guards.clone();
            x.k.outputs[0].live = guards;
        })
    };
    assert_eq!(marked(vec![with(c(0), 1, SLOT)]), Ok(()));
    // No guard, one that lets the mark through, and one on another list.
    assert_eq!(marked(vec![]), output(OUT_OFFSET));
    assert_eq!(marked(vec![with(c(1), 1, SLOT)]), output(OUT_OFFSET));
    assert_eq!(marked(vec![with(c(0), 1, OTHER_LIST)]), output(OUT_OFFSET));
}

/// A token that the contract counts as stored, and that a guard drops.
#[test]
fn a_token_that_counts_and_is_not_stored_is_refused() {
    assert_eq!(run(|x| x.k.outputs[0].live.clear()), output(NOT_SHOWN));
    // Another live term than the guard.
    assert_eq!(
        run(|x| x.k.outputs[0].live = vec![up_to(SLOTS, SLOT)]),
        output(LIVE_NOT_FIRST)
    );
    // A second guard, on the token's number: refused, and given by a fact it passes.
    let half = || aff(lin(TOKENS / 2, vec![(-1, dim(0))]));
    assert_eq!(
        run(|x| x.k.outputs[0].view.guards.push(half())),
        output(NOT_SHOWN)
    );
    let given = |x: &mut Case| {
        x.k.outputs[0].view.guards.push(half());
        x.k.events[0].int_pre.push(AssertData::AllHold {
            rank: 1,
            bounds: vec![tokens()],
            guards: vec![],
            conclusion: half(),
        });
    };
    assert_eq!(run(given), Ok(()));
}

#[test]
fn a_scatter_in_another_form_is_refused() {
    let table: [(&str, Edit, &str); 4] = [
        (
            "two members",
            |x| x.k.outputs[0].view.bounds[1] = c(2),
            NOT_SHOWN,
        ),
        (
            "two words",
            |x| {
                x.k.outputs[0].view.write_units[0]
                    .offset
                    .words
                    .push((1, entry(SLOT)))
            },
            STORED_ELSEWHERE,
        ),
        (
            "the item in the offset",
            |x| {
                x.k.outputs[0].view.write_units[0]
                    .offset
                    .linear
                    .terms
                    .push((0, dim(0)))
            },
            STORED_ELSEWHERE,
        ),
        (
            "another length",
            |x| x.k.outputs[0].view.bounds[2] = c(LEN - 1),
            OUT_LENGTH,
        ),
    ];
    for (what, edit, cause) in table {
        assert_eq!(run(edit), output(cause), "{what}");
    }
}

/// A second output beside the scatter: apart in another tile, refused in the scatter's own.
#[test]
fn a_scatter_beside_another_output_keeps_its_tile() {
    let two = |buffer: u64| {
        run(|x| {
            let v = view(buffer, by_item(), true);
            x.k.outputs.push(OutputData {
                view: v,
                source: OperandData::Body(0),
                live: vec![],
                pin: None,
            });
            x.b.outputs.push(target(1));
        })
    };
    assert_eq!(two(SPARE), Ok(()));
    assert_eq!(two(STATES), failed(OUTPUTS_TOUCH, vec![0, 1]));
}

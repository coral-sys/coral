//! The kind of recurrent states (`check_states_and_copies`) on one small plan: it uploads the
//! words of its
//! batched requests, then a kernel writes each row's state over the old one. Each refusal is of a
//! plan with one thing about the state wrong.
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
use coral_plan_dataflow::page_copies::position_by_param_only_x;
use coral_graph_ir::plugin::list::Cons;
use coral_plan_dataflow::states_by_rows::{find_state_by_position, StateByPosition};
use coral_plan_dataflow::recurrent_state_copies::{state_by_params_x, CAUSE_COPY_STATE};
use coral_plan_dataflow::kept_states::{
    check_states_and_copies, copies_of_plan_x, words_of_plan_x, CAUSE_STATE_HOST, CAUSE_STATE_LEFT,
    CAUSE_STATE_PART, CAUSE_STATE_READ, CAUSE_STATE_WRITE, KeptStates,
};
use coral_spec::model::value::WordKindData;

/// The buffers: the states, the words where they are staged, the kernel's copy of them, and one
/// that no state is in.
const STATES: u64 = 0;
const INBOX: u64 = 1;
const COPY: u64 = 2;
const OTHER: u64 = 3;
/// Numbers of a state, and the bytes of a unit.
const NUMBERS: i64 = 6;
const UNIT: i64 = 4 * NUMBERS;
/// Rows of the class, and where `has` begins after the units' words.
const ROWS: i64 = 4;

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

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// Word `at + row` of `buffer`.
fn word(buffer: u64, at: i64) -> WordData {
    WordData {
        buffer: BufferIx(buffer),
        index: lin(at, &[(1, 0)]),
        kind: WordKindData::I32,
    }
}

/// The numbers of each live row's state, in the unit that the row's word in `words` names.
fn view(words: u64, guards: Vec<AffineData>) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(STATES),
        offset: AffineData {
            linear: lin(0, &[(4, 1)]),
            words: vec![(UNIT, word(words, 0))],
        },
        width: 4,
    };
    let rows = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(0)))],
        stride_terms: vec![],
    };
    ViewData {
        rank: 2,
        bounds: vec![rows, lin(NUMBERS, &[])],
        guards,
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, &[]),
    }
}

/// Node 0's value at the step that the key `(group, row)` names.
fn target(group: i64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: plain(lin(group, &[])),
        index: plain(lin(0, &[(1, 0)])),
        element: plain(lin(0, &[(1, 1)])),
        pin: None,
    }
}

/// The state before, of each row that has one.
fn before() -> AssertData {
    let has = AffineData {
        linear: lin(-1, &[]),
        words: vec![(1, word(INBOX, ROWS))],
    };
    AssertData::Stores {
        view: view(INBOX, vec![has]),
        target: target(-3),
    }
}

/// The state after the record, of each row.
fn after() -> AssertData {
    AssertData::Stores {
        view: view(COPY, vec![]),
        target: target(-2),
    }
}

/// A write of 32 bytes from the start of `buffer`.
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

/// `0 <= word at + row <= 4` of the kernel's copy, for each live row: the units of the buffer.
fn units_inside(at: i64) -> Vec<AssertData> {
    let each = |constant, by| AssertData::AllHold {
        rank: 1,
        bounds: vec![view(COPY, vec![]).bounds[0].clone()],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(constant, &[]),
            words: vec![(by, word(COPY, at))],
        },
    };
    vec![each(0, 1), each(4, -1)]
}

/// The kernel that writes each row's state into the unit that word `at + row` of its copy names.
fn step(at: i64) -> ContractData {
    let mut write = view(COPY, vec![]);
    write.write_units[0].offset.words[0].1.index.constant = at;
    let mut k = contract(write);
    k.events[0].int_pre = units_inside(at);
    k
}

fn contract(write: ViewData) -> ContractData {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![write],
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

/// Plan 0 uploads the words and writes the states; plan 1 writes elsewhere.
fn deployment() -> DeploymentData {
    let alloc = |device, tile| AllocData {
        device,
        tiles: vec![lin(tile, &[])],
    };
    let frame = || FrameData {
        params: vec![(1, ROWS)],
        allocs: vec![alloc(1, 5 * UNIT), alloc(0, 32), alloc(1, 32), alloc(1, 32)],
        buffers: (0..4)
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
                kind: DeviceKindData::Device {
                    backend: "cpu".into(),
                },
                ordinal: 0,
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
        contracts: vec![contract(bytes(COPY)), step(0), contract(bytes(OTHER))],
        plans: vec![
            plan(vec![unit(0), unit(1)], vec![before()], vec![after()]),
            plan(vec![unit(2)], vec![], vec![]),
        ],
    }
}

/// The view of the plan's fact.
fn of(a: &mut AssertData) -> &mut ViewData {
    match a {
        AssertData::Stores { view, .. } => view,
        _ => panic!("no stored value"),
    }
}

/// The refusal at plan 0 for `cause`, whatever numbers it names, of the deployment with `change`.
fn refused(cause: &'static str, plan: u64, change: impl Fn(&mut DeploymentData)) {
    let mut d = deployment();
    change(&mut d);
    match check_states_and_copies(&d, &mut 0) {
        Err(Refusal::Failed {
            rule,
            cause: c,
            site,
            ..
        }) => {
            assert_eq!(
                (rule, c, site.plan),
                (Rule::ReachingDefs, cause, Some(plan))
            );
        }
        r => panic!("{cause}: {r:?}"),
    }
}

#[test]
fn a_plan_that_writes_each_rows_state_in_place_passes() {
    assert_eq!(check_states_and_copies(&deployment(), &mut 0), Ok(()));
}

/// A model without a state pays for a look at its entry facts, not for its events.
#[test]
fn a_deployment_without_a_state_costs_its_entry_facts() {
    let mut d = deployment();
    d.plans[0].entry.clear();
    let mut steps = 0;
    assert_eq!(check_states_and_copies(&d, &mut steps), Ok(()));
    assert_eq!(steps, 0);
}

#[test]
fn an_entry_fact_that_does_not_read_the_rows_own_state_is_refused() {
    refused(CAUSE_STATE_READ, 0, |d| {
        of(&mut d.plans[0].entry[0]).guards.clear()
    });
    refused(CAUSE_STATE_READ, 0, |d| {
        of(&mut d.plans[0].entry[0]).cells[0].offset.linear.constant = 4
    });
}

#[test]
fn a_state_in_host_memory_is_refused() {
    refused(CAUSE_STATE_HOST, 0, |d| {
        d.plans
            .iter_mut()
            .for_each(|p| p.frame.allocs[STATES as usize].device = 0)
    });
}

/// Another value said in its place, half of the state, and the same said twice. Where a plan says
/// nothing at its end, it has no words for the state, and what it reads is refused.
#[test]
fn a_plan_that_does_not_say_the_new_state_once_is_refused() {
    refused(CAUSE_STATE_READ, 0, |d| d.plans[0].exit.clear());
    refused(CAUSE_STATE_LEFT, 0, |d| match &mut d.plans[0].exit[0] {
        AssertData::Stores { target, .. } => target.node.base = NodeIx(1),
        _ => panic!("no stored value"),
    });
    refused(CAUSE_STATE_LEFT, 0, |d| {
        of(&mut d.plans[0].exit[0]).bounds[1].constant = NUMBERS / 2
    });
    // Two facts about one state say that a row leaves two, so the kernel that writes one is refused
    // first.
    refused(CAUSE_STATE_WRITE, 0, |d| d.plans[0].exit.push(after()));
}

/// The first value of a state that no row of its record names, where a library lists the states.
fn by_position(change: impl Fn(&mut DeploymentData)) -> Option<StateByPosition> {
    let mut d = deployment();
    change(&mut d);
    find_state_by_position::<Cons<KeptStates, ()>>(&d, &mut 0)
}

/// A plan of rounds may leave a state's value under a row alone. Under a position of a request,
/// another plan's reader would take it for a step of the request's chain. A value of another node
/// is none of the states, and a library without states asks nothing.
#[test]
fn a_state_that_a_plan_leaves_under_a_position_is_found() {
    let left = |node: u64, group: AffineData| {
        let mut a = after();
        if let AssertData::Stores { target, .. } = &mut a {
            target.node.base = NodeIx(node);
            target.group = group;
        }
        a
    };
    let last = deployment().plans.len() - 1;
    let found = Some(StateByPosition {
        plan: last,
        fact: 0,
        left: true,
    });
    assert_eq!(by_position(|_| ()), None);
    assert_eq!(
        by_position(|d| d.plans[last].exit = vec![left(0, plain(lin(-4, &[])))]),
        None
    );
    // The request itself, and one that a coordinate of the point says.
    assert_eq!(
        by_position(|d| d.plans[last].exit = vec![left(0, plain(lin(0, &[])))]),
        found
    );
    assert_eq!(
        by_position(|d| d.plans[last].exit = vec![left(0, plain(lin(-9, &[(1, 0)])))]),
        found
    );
    assert_eq!(
        by_position(|d| d.plans[last].exit = vec![left(1, plain(lin(0, &[])))]),
        None
    );
    let mut d = deployment();
    d.plans[last].exit = vec![left(0, plain(lin(0, &[])))];
    assert_eq!(find_state_by_position::<()>(&d, &mut 0), None);
}

/// Where the row starts begin, after the units' words and `has`: one word a row, and one more.
const STARTS: i64 = 2 * ROWS;

/// The name of row `r`'s step: `by` steps from the word at `STARTS + at + r` of `buffer`.
fn by_starts(a: &mut AssertData, buffer: u64, at: i64, by: i64) {
    match a {
        AssertData::Stores { target, .. } => {
            target.index = AffineData {
                linear: lin(by, &[]),
                words: vec![(1, word(buffer, STARTS + at))],
            };
        }
        _ => panic!("no stored value"),
    }
}

/// The plan's rows run several steps: the state before a row's first token row, and the one after
/// its last, by the table of row starts.
fn in_chunks(d: &mut DeploymentData) {
    by_starts(&mut d.plans[0].entry[0], INBOX, 0, 0);
    by_starts(&mut d.plans[0].exit[0], COPY, 1, -1);
}

#[test]
fn a_plan_whose_rows_run_several_steps_passes() {
    let mut d = deployment();
    in_chunks(&mut d);
    assert_eq!(check_states_and_copies(&d, &mut 0), Ok(()));
    // The table is the inbox's, at its place.
    let w = words_of_plan_x(&d, 0).expect("the store's words");
    assert_eq!(w.starts.map(|(t, _)| (t.buf, t.at)), Some((INBOX, STARTS)));
}

/// The end named by the inbox's table, by the row's first step, by another table, and as if each
/// row ran one step; and the start as if it did.
#[test]
fn a_plan_that_names_another_step_at_its_end_is_refused() {
    let wrong = |change: fn(&mut DeploymentData)| {
        refused(CAUSE_STATE_LEFT, 0, |d| {
            in_chunks(d);
            change(d);
        });
    };
    wrong(|d| by_starts(&mut d.plans[0].exit[0], INBOX, 1, -1));
    wrong(|d| by_starts(&mut d.plans[0].exit[0], COPY, 0, 0));
    wrong(|d| by_starts(&mut d.plans[0].exit[0], COPY, 2, -1));
    wrong(|d| d.plans[0].exit[0] = after());
    wrong(|d| d.plans[0].entry[0] = before());
}

/// Another row's unit, before the words are there, and another plan's write that says nothing.
#[test]
fn a_write_that_the_rows_words_do_not_name_is_refused() {
    refused(CAUSE_STATE_WRITE, 0, |d| d.contracts[1] = step(1));
    refused(CAUSE_STATE_WRITE, 0, |d| d.plans[0].units.swap(0, 1));
    refused(CAUSE_STATE_WRITE, 1, |d| {
        d.contracts[2].events[0].writes[0].write_units[0].buffer = BufferIx(STATES)
    });
}

/// States that a batched request leaves, one after each of its steps: so many words of the new
/// units a row.
const KEEPS: i64 = 4;
/// Where the old units, `has` and the row starts begin after those words.
const FROM: i64 = KEEPS * ROWS;
const HAS: i64 = FROM + ROWS;
const FIRST: i64 = HAS + ROWS;

/// Word `KEEPS * row + at` of the kernel's copy.
fn unit_of(at: i64) -> WordData {
    WordData {
        index: lin(at, &[(KEEPS, 0)]),
        ..word(COPY, 0)
    }
}

/// The row runs a step `j`: its number of steps, less `j` and one more.
fn runs(j: i64) -> AffineData {
    AffineData {
        linear: lin(-j - 1, &[]),
        words: vec![(1, word(COPY, FIRST + 1)), (-1, word(COPY, FIRST))],
    }
}

/// The state after step `j` of each row that runs one, in the unit that word `j` of the row names.
fn after_step(j: i64) -> AssertData {
    let mut v = view(COPY, vec![runs(j)]);
    v.cells[0].offset.words[0].1 = unit_of(j);
    let index = AffineData {
        linear: lin(j, &[]),
        words: vec![(1, word(COPY, FIRST))],
    };
    AssertData::Stores {
        view: v,
        target: TargetData {
            index,
            ..target(-2)
        },
    }
}

/// The plan's rows leave the state after each of at most `KEEPS` steps, and its kernel writes them
/// by as many words.
fn at_each_step() -> DeploymentData {
    let mut d = deployment();
    for p in &mut d.plans {
        for a in [INBOX, COPY] {
            p.frame.allocs[a as usize].tiles[0].constant = 4 * (FIRST + ROWS + 1);
        }
    }
    let has = AffineData {
        linear: lin(-1, &[]),
        words: vec![(1, word(INBOX, HAS))],
    };
    let mut v = view(INBOX, vec![has]);
    v.cells[0].offset.words[0].1 = word(INBOX, FROM);
    let index = AffineData {
        linear: lin(0, &[]),
        words: vec![(1, word(INBOX, FIRST))],
    };
    d.plans[0].entry[0] = AssertData::Stores {
        view: v,
        target: TargetData {
            index,
            ..target(-3)
        },
    };
    d.plans[0].exit = (0..KEEPS).map(after_step).collect();
    let e = &mut d.contracts[1].events[0];
    // The bounds are of every word of the table, since a check of a view asks them entry by entry.
    e.int_pre = units_inside(0);
    for a in &mut e.int_pre {
        match a {
            AssertData::AllHold { bounds, .. } => bounds[0].terms[0].0 = KEEPS,
            _ => panic!("no bound"),
        }
    }
    e.writes.clear();
    for j in 0..KEEPS {
        let mut write = view(COPY, vec![runs(j)]);
        write.write_units[0].offset.words[0].1 = unit_of(j);
        e.writes.push(write);
    }
    d
}

#[test]
fn a_plan_that_leaves_the_state_after_each_step_passes() {
    let d = at_each_step();
    assert_eq!(check_states_and_copies(&d, &mut 0), Ok(()));
    let w = words_of_plan_x(&d, 0).expect("the store's words");
    assert_eq!((w.keeps, w.from.at, w.to.at), (KEEPS as u32, FROM, 0));
    // The kernel may list its writes in any order.
    let mut back = at_each_step();
    back.contracts[1].events[0].writes.reverse();
    assert_eq!(check_states_and_copies(&back, &mut 0), Ok(()));
    // A plan that leaves one state says so by its one fact.
    let w = words_of_plan_x(&deployment(), 0).expect("the store's words");
    assert_eq!(w.keeps, 1);
}

/// The view and the name of the plan's exit fact `j`.
fn left(d: &mut DeploymentData, j: usize) -> (&mut ViewData, &mut TargetData) {
    match &mut d.plans[0].exit[j] {
        AssertData::Stores { view, target } => (view, target),
        _ => panic!("no stored value"),
    }
}

/// Each with one thing wrong: a fact that names the step behind its own, the unit of another step,
/// one without its guard (a row with fewer steps has word 0 there), one of the row's last step (as
/// where one state is kept), two facts in another order, one said twice, the words of the units
/// side by side; and a kernel that writes one state more than the facts say, over the state before,
/// or for a row that runs no such step.
#[test]
fn a_plan_that_says_a_step_of_a_row_wrong_is_refused() {
    let wrong = |cause, change: fn(&mut DeploymentData)| {
        let mut d = at_each_step();
        change(&mut d);
        refused(cause, 0, |x| *x = d.clone());
    };
    wrong(CAUSE_STATE_LEFT, |d| left(d, 1).1.index.linear.constant = 2);
    wrong(CAUSE_STATE_LEFT, |d| {
        left(d, 1).0.cells[0].offset.words[0].1 = unit_of(2)
    });
    wrong(CAUSE_STATE_LEFT, |d| left(d, 1).0.guards.clear());
    wrong(CAUSE_STATE_LEFT, |d| {
        by_starts(&mut d.plans[0].exit[3], COPY, FIRST - STARTS + 1, -1)
    });
    // The first fact says where the words begin, so with two exchanged the writes are at other
    // places.
    wrong(CAUSE_STATE_WRITE, |d| d.plans[0].exit.swap(0, 1));
    wrong(CAUSE_STATE_LEFT, |d| d.plans[0].exit.swap(1, 2));
    wrong(CAUSE_STATE_LEFT, |d| d.plans[0].exit[3] = after_step(2));
    wrong(CAUSE_STATE_LEFT, |d| {
        left(d, 1).0.cells[0].offset.words[0].1 = word(COPY, 1)
    });
    wrong(CAUSE_STATE_WRITE, |d| d.plans[0].exit.truncate(3));
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[2].guards.clear()
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[2].guards[0].linear.constant = -2
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[2].write_units[0]
            .offset
            .words[0]
            .1 = unit_of(1)
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[2].write_units[0]
            .offset
            .words[0]
            .1 = word(COPY, FROM)
    });
    // The same lie in the write and at the plan's end: the unit of the state before is another
    // request's to read too.
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[2].write_units[0]
            .offset
            .words[0]
            .1 = word(COPY, FROM);
        left(d, 2).0.cells[0].offset.words[0].1 = word(COPY, FROM);
    });
}

/// The second GPU's copy of the words, and its half of the state.
const COPY1: u64 = 4;
const STATES1: u64 = 5;

/// The fact or the write of the second half: the same words, in the second copy.
fn on_gpu_1(v: &mut ViewData) {
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.buffer = BufferIx(STATES1);
        for (_, w) in &mut c.offset.words {
            if w.buffer == BufferIx(COPY) {
                w.buffer = BufferIx(COPY1);
            }
        }
    }
}

/// The plan on two GPUs: the host's words go up twice, and each half of the state, node 0 and node
/// 1, is written by its own GPU's copy.
fn on_two_gpus() -> DeploymentData {
    let mut d = deployment();
    for p in &mut d.plans {
        let (copy, states) = (
            p.frame.allocs[COPY as usize].clone(),
            p.frame.allocs[STATES as usize].clone(),
        );
        p.frame.allocs.extend([copy, states]);
        p.frame.buffers.extend((4..6).map(|alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        }));
    }
    let half = |mut a: AssertData| {
        on_gpu_1(of(&mut a));
        if let AssertData::Stores { target, .. } = &mut a {
            target.node.base = NodeIx(1);
        }
        a
    };
    let (upload, mut kernel) = (contract(bytes(COPY1)), step(0));
    on_gpu_1(&mut kernel.events[0].writes[0]);
    for a in &mut kernel.events[0].int_pre {
        if let AssertData::AllHold { conclusion, .. } = a {
            conclusion.words[0].1.buffer = BufferIx(COPY1);
        }
    }
    d.contracts.extend([upload, kernel]);
    let p = &mut d.plans[0];
    p.units = vec![unit(0), unit(3), unit(1), unit(4)];
    p.entry.push(half(before()));
    p.exit.push(half(after()));
    d
}

#[test]
fn a_plan_on_two_gpus_goes_by_the_copy_of_each() {
    let d = on_two_gpus();
    assert_eq!(check_states_and_copies(&d, &mut 0), Ok(()));
    let copies: Vec<_> = copies_of_plan_x(&d, 0)
        .iter()
        .map(|c| (c.buf, c.upload))
        .collect();
    assert_eq!(copies, [(COPY, (0, 0)), (COPY1, (1, 0))]);
}

/// The second half written by the first GPU's copy, or said by it; written after the first upload
/// and before its own; and its copy sent by nobody.
#[test]
fn a_state_that_goes_by_another_gpus_copy_is_refused() {
    let wrong = |cause, change: fn(&mut DeploymentData)| {
        refused(cause, 0, |d| {
            *d = on_two_gpus();
            change(d);
        });
    };
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[4].events[0].writes[0].write_units[0]
            .offset
            .words[0]
            .1
            .buffer = BufferIx(COPY);
        d.contracts[4].events[0].int_pre = units_inside(0);
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        of(&mut d.plans[0].exit[1]).cells[0].offset.words[0]
            .1
            .buffer = BufferIx(COPY)
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        d.plans[0].units = vec![unit(0), unit(4), unit(3), unit(1)]
    });
    wrong(CAUSE_STATE_LEFT, |d| {
        d.plans[0].units = vec![unit(0), unit(1), unit(4)]
    });
}

/// The parameters of a record that copies a state: its unit, the request's batched request and the
/// step at which it stands.
const DEVICE_UNIT: u64 = 1;
const ROW: u64 = 2;
const STEP: u64 = 3;

/// The state that a copy reads: whole, in the unit that the record's number says.
fn copied() -> AssertData {
    let param = |p| (1, VarData::Param(ParamIx(p)));
    let by = |terms| {
        plain(LinearData {
            constant: 0,
            terms,
            stride_terms: vec![],
        })
    };
    let mut v = view(COPY, vec![]);
    v.bounds[0] = lin(1, &[]);
    v.write_units.clear();
    v.cells[0].offset.words.clear();
    v.cells[0]
        .offset
        .linear
        .terms
        .push((UNIT, VarData::Param(ParamIx(DEVICE_UNIT))));
    let t = TargetData {
        group: by(vec![param(ROW)]),
        index: by(vec![param(STEP), (1, VarData::Dim(0))]),
        ..target(0)
    };
    AssertData::Stores { view: v, target: t }
}

/// [`deployment`], whose second plan copies a state and writes elsewhere, with `change` in what it
/// says of the state.
fn with_a_copy(change: impl Fn(&mut ViewData, &mut TargetData)) -> DeploymentData {
    let mut d = deployment();
    let mut a = copied();
    if let AssertData::Stores { view, target } = &mut a {
        change(view, target);
    }
    d.plans[1].frame.params.extend([(0, 4), (0, 0), (0, 100)]);
    d.plans[1].entry.push(a);
    d
}

fn copy_refused(d: &DeploymentData, what: &str) {
    match check_states_and_copies(d, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            values,
        }) => {
            assert_eq!(
                (cause, site.plan, values),
                (CAUSE_COPY_STATE, Some(1), vec![0]),
                "{what}"
            );
        }
        r => panic!("{what}: {r:?}"),
    }
}

#[test]
fn a_plan_that_copies_a_whole_state_passes() {
    let d = with_a_copy(|_, _| {});
    assert_eq!(check_states_and_copies(&d, &mut 0), Ok(()));
    assert_eq!(check_states_and_copies(&deployment(), &mut 0), Ok(()));
}

/// **Each thing about the copied state that is not the state's own is refused by its cause.**
#[test]
fn a_copy_of_something_else_is_refused() {
    type Change = fn(&mut ViewData, &mut TargetData);
    let changes: [(&str, Change); 9] = [
        ("half of the state", |v, _| {
            v.bounds[1].constant = NUMBERS / 2
        }),
        ("a guard", |v, _| v.guards.push(plain(lin(0, &[])))),
        ("a place one number on", |v, _| {
            v.cells[0].offset.linear.constant = 4
        }),
        ("units of another length", |v, _| {
            v.cells[0].offset.linear.terms[1].0 = UNIT / 2
        }),
        ("another buffer", |v, _| v.cells[0].buffer = BufferIx(OTHER)),
        ("another value", |_, t| t.node.base = NodeIx(1)),
        ("its numbers one on", |_, t| t.element.linear.constant = 1),
        ("another format", |v, _| v.codec = 1),
        ("a step that no number says", |_, t| {
            t.index.linear.terms.remove(0);
        }),
    ];
    for (what, change) in changes {
        copy_refused(&with_a_copy(change), what);
    }
    // Always the first unit: no number says its place, so it is taken for a value in the host's
    // memory.
    let mut first = copied();
    of(&mut first).cells[0].offset.linear.terms.pop();
    assert!(position_by_param_only_x(&first) && !state_by_params_x(&first));
    // No plan that serves reads a state.
    let mut d = with_a_copy(|_, _| {});
    d.plans[0].entry.clear();
    copy_refused(&d, "no state");
    // The copy's plan has another buffer there.
    let mut d = with_a_copy(|_, _| {});
    d.plans[1].frame.allocs[STATES as usize].tiles[0].constant += UNIT;
    restore_refused(&d, CAUSE_STATE_LEFT, "a store of another length");
}

/// The block that a copy back writes: the bytes of a unit, at the unit that the record's number
/// says.
fn restored_state() -> ViewData {
    let mut place = lin(0, &[(1, 0)]);
    place
        .terms
        .push((UNIT, VarData::Param(ParamIx(DEVICE_UNIT))));
    let cell = || CellData {
        buffer: BufferIx(STATES),
        offset: plain(place.clone()),
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(UNIT, &[])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, &[]),
    }
}

/// [`deployment`], whose second plan restores a state: it writes `write`, and says the state with
/// `change` at its end.
fn with_a_state_restored(
    write: ViewData,
    change: impl Fn(&mut ViewData, &mut TargetData),
) -> DeploymentData {
    let mut d = with_a_copy(change);
    let p = &mut d.plans[1];
    p.exit.append(&mut p.entry);
    d.contracts[2] = contract(write);
    d
}

/// The cause for which plan 1 is refused.
fn restore_refused(d: &DeploymentData, cause: &'static str, what: &str) {
    match check_states_and_copies(d, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause: c,
            site,
            ..
        }) => {
            assert_eq!((c, site.plan), (cause, Some(1)), "{what}")
        }
        r => panic!("{what}: {r:?}"),
    }
}

#[test]
fn a_restored_state_is_taken() {
    assert_eq!(
        check_states_and_copies(&with_a_state_restored(restored_state(), |_, _| {}), &mut 0),
        Ok(())
    );
}

/// A change of a write, and what it is.
type Wrong = (&'static str, fn(&mut ViewData));

/// **A state back is written where the plan's fact says, and said whole.** That it is written whole
/// is `verify_plan`'s to ask: the fact needs a source for each number (`tiny/moves.rs` of
/// coral-test-plans, a state one number short).
#[test]
fn a_wrong_restored_state_is_refused() {
    let writes: [Wrong; 4] = [
        ("a unit further than the fact", |w| {
            w.write_units[0].offset.linear.constant = UNIT
        }),
        ("the unit of another number", |w| {
            w.write_units[0].offset.linear.terms[1].1 = VarData::Param(ParamIx(ROW))
        }),
        ("always the first unit", |w| {
            w.write_units[0].offset.linear.terms.truncate(1)
        }),
        ("a number more", |w| w.bounds[0].constant = UNIT + 4),
    ];
    for (what, change) in writes {
        let mut w = restored_state();
        change(&mut w);
        restore_refused(
            &with_a_state_restored(w, |_, _| {}),
            CAUSE_STATE_WRITE,
            what,
        );
    }
    // Two writes, and one of them a unit further.
    let mut d = with_a_state_restored(restored_state(), |_, _| {});
    let mut w = restored_state();
    w.write_units[0].offset.linear.constant = UNIT;
    d.contracts.push(contract(w));
    d.plans[1].units.push(unit(3));
    restore_refused(&d, CAUSE_STATE_WRITE, "two writes");
    // A write that no fact speaks of.
    let mut d = with_a_state_restored(restored_state(), |_, _| {});
    d.plans[1].exit.clear();
    restore_refused(&d, CAUSE_STATE_WRITE, "no fact");
    type Change = fn(&mut ViewData, &mut TargetData);
    let facts: [(&str, Change); 5] = [
        ("half of the state", |v, _| {
            v.bounds[1].constant = NUMBERS / 2
        }),
        ("a place one number on", |v, _| {
            v.cells[0].offset.linear.constant = 4
        }),
        ("another value", |_, t| t.node.base = NodeIx(1)),
        ("its numbers one on", |_, t| t.element.linear.constant = 1),
        ("another format", |v, _| v.codec = 1),
    ];
    for (what, change) in facts {
        restore_refused(
            &with_a_state_restored(restored_state(), change),
            CAUSE_STATE_LEFT,
            what,
        );
    }
}

/// Two states of the model in buffers of their own; the second plan restores both, with `change` in
/// what it says of the second one.
fn both_restored(change: impl Fn(&mut ViewData, &mut TargetData)) -> DeploymentData {
    let mut d = on_two_gpus();
    let mut second = copied();
    if let AssertData::Stores { view, target } = &mut second {
        view.cells[0].buffer = BufferIx(STATES1);
        target.node.base = NodeIx(1);
        change(view, target);
    }
    let mut w = restored_state();
    w.cells[0].buffer = BufferIx(STATES1);
    w.write_units[0].buffer = BufferIx(STATES1);
    let k = d.contracts.len() as u64;
    d.contracts
        .extend([contract(restored_state()), contract(w)]);
    let p = &mut d.plans[1];
    p.frame.params.extend([(0, 4), (0, 0), (0, 100)]);
    p.units = vec![unit(k), unit(k + 1)];
    p.exit = vec![copied(), second];
    d
}

/// **The model's states are restored together**: all of them, and as one step's.
#[test]
fn a_state_restored_for_some_layers_is_refused() {
    assert_eq!(
        check_states_and_copies(&both_restored(|_, _| {}), &mut 0),
        Ok(())
    );
    // One left out, its copy and its fact: the second, or the first.
    for out in [1, 0] {
        let mut d = both_restored(|_, _| {});
        d.plans[1].units.remove(out);
        d.plans[1].exit.remove(out);
        restore_refused(&d, CAUSE_STATE_WRITE, "one state");
    }
    // The second one as another step's, and of another request.
    let of = |p| (1, VarData::Param(ParamIx(p)));
    restore_refused(
        &both_restored(|_, t| t.index.linear.terms[0] = of(DEVICE_UNIT)),
        CAUSE_STATE_PART,
        "another step",
    );
    restore_refused(
        &both_restored(|_, t| t.group.linear.terms[0] = of(STEP)),
        CAUSE_STATE_PART,
        "another request",
    );
}

/// Two states a row, one on the way: where the old units, `has`, the row starts and the table that
/// names the row on the way begin, after both parts of the new units' words.
const W_FROM: i64 = 2 * ROWS;
const W_HAS: i64 = W_FROM + ROWS;
const W_FIRST: i64 = W_HAS + ROWS;
const W_CUT: i64 = W_FIRST + ROWS + 1;

/// The row leaves a state on the way: the table's next entry lies after its first step.
fn on_way() -> AffineData {
    AffineData {
        linear: lin(-1, &[]),
        words: vec![(1, word(COPY, W_CUT + 1)), (-1, word(COPY, W_FIRST))],
    }
}

/// The word of the unit for that state is not 0.
fn unit_named() -> AffineData {
    AffineData {
        linear: lin(-1, &[]),
        words: vec![(1, word(COPY, 0))],
    }
}

/// The state in front of the step that entry `r + 1` of the table at `at` names, in the unit that
/// the word at `unit` names.
fn after_front(guards: Vec<AffineData>, unit: i64, at: i64) -> AssertData {
    let mut v = view(COPY, guards);
    v.cells[0].offset.words[0].1 = word(COPY, unit);
    let index = AffineData {
        linear: lin(-1, &[]),
        words: vec![(1, word(COPY, at + 1))],
    };
    AssertData::Stores {
        view: v,
        target: TargetData {
            index,
            ..target(-2)
        },
    }
}

/// The plan's rows leave a state on the way and the one after their last step, and its kernel
/// writes both.
fn with_mid_prompt_state() -> DeploymentData {
    let mut d = deployment();
    for p in &mut d.plans {
        for a in [INBOX, COPY] {
            p.frame.allocs[a as usize].tiles[0].constant = 4 * (W_CUT + ROWS + 1);
        }
    }
    let has = AffineData {
        linear: lin(-1, &[]),
        words: vec![(1, word(INBOX, W_HAS))],
    };
    let mut v = view(INBOX, vec![has]);
    v.cells[0].offset.words[0].1 = word(INBOX, W_FROM);
    let index = AffineData {
        linear: lin(0, &[]),
        words: vec![(1, word(INBOX, W_FIRST))],
    };
    d.plans[0].entry[0] = AssertData::Stores {
        view: v,
        target: TargetData {
            index,
            ..target(-3)
        },
    };
    d.plans[0].exit = vec![
        after_front(vec![unit_named(), on_way()], 0, W_CUT),
        after_front(vec![], ROWS, W_FIRST),
    ];
    let e = &mut d.contracts[1].events[0];
    e.int_pre = [units_inside(0), units_inside(ROWS)].concat();
    e.writes.clear();
    for (guards, unit) in [(vec![unit_named()], 0), (vec![], ROWS)] {
        let mut write = view(COPY, guards);
        write.write_units[0].offset.words[0].1 = word(COPY, unit);
        e.writes.push(write);
    }
    d
}

#[test]
fn a_plan_that_leaves_a_state_on_the_way_passes() {
    let d = with_mid_prompt_state();
    assert_eq!(check_states_and_copies(&d, &mut 0), Ok(()));
    let w = words_of_plan_x(&d, 0).expect("the store's words");
    assert_eq!((w.keeps, w.from.at, w.to.at), (2, W_FROM, 0));
    assert_eq!(w.cut.map(|(t, _)| (t.buf, t.at)), Some((INBOX, W_CUT)));
    let w = words_of_plan_x(&at_each_step(), 0).expect("the store's words");
    assert!(w.cut.is_none());
}

/// Each with one thing wrong: a fact without its guard, one that names the step before, the last
/// one's by the table on the way, both in one unit, two exchanged, one alone, one said twice; and a
/// kernel that writes the state on the way for every row, or the last one over it.
#[test]
fn a_plan_that_says_a_state_on_the_way_wrong_is_refused() {
    let wrong = |cause, change: fn(&mut DeploymentData)| {
        let mut d = with_mid_prompt_state();
        change(&mut d);
        refused(cause, 0, |x| *x = d.clone());
    };
    wrong(CAUSE_STATE_WRITE, |d| left(d, 0).0.guards.clear());
    wrong(CAUSE_STATE_LEFT, |d| {
        left(d, 0).1.index.linear.constant = -2
    });
    wrong(CAUSE_STATE_LEFT, |d| {
        left(d, 0).0.guards[0].linear.constant = -2
    });
    wrong(CAUSE_STATE_LEFT, |d| {
        left(d, 0).0.guards[1].linear.constant = -2
    });
    wrong(CAUSE_STATE_WRITE, |d| left(d, 0).0.guards.truncate(1));
    wrong(CAUSE_STATE_LEFT, |d| {
        d.plans[0].exit[1] = after_front(vec![], ROWS, W_CUT)
    });
    wrong(CAUSE_STATE_LEFT, |d| {
        d.plans[0].exit[1] = after_front(vec![], 0, W_FIRST)
    });
    wrong(CAUSE_STATE_WRITE, |d| d.plans[0].exit.swap(0, 1));
    wrong(CAUSE_STATE_WRITE, |d| d.plans[0].exit.truncate(1));
    wrong(CAUSE_STATE_LEFT, |d| {
        d.plans[0].exit.push(after_front(vec![], ROWS, W_FIRST))
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[0].guards.clear()
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[0].guards = vec![on_way()]
    });
    wrong(CAUSE_STATE_WRITE, |d| {
        d.contracts[1].events[0].writes[1].write_units[0]
            .offset
            .words[0]
            .1 = word(COPY, 0);
    });
}

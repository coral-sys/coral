//! Scratch (`check_reads_filled`): what a launch finds in a buffer was put there by it, by a launch
//! of its kernel that it waits for, by a unit before it or by what the plan's entry says. Each
//! honest use passes, and each way to find what nobody wrote is refused with its unit and buffer.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_dataflow::filled_first::{check_reads_filled, not_waited, nothing_filled};
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// The buffers: memory of the host, the kernel's input, its scratch and its output.
const HOST: u64 = 0;
const INPUT: u64 = 1;
const SCRATCH: u64 = 2;
const OUTPUT: u64 = 3;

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

/// The first word of buffer `b`.
fn word(b: u64) -> AffineData {
    let word = WordData {
        buffer: BufferIx(b),
        index: lin(0),
        kind: WordKindData::U32,
    };
    AffineData {
        linear: lin(0),
        words: vec![(1, word)],
    }
}

fn cell(b: u64, offset: AffineData) -> CellData {
    CellData {
        buffer: BufferIx(b),
        offset,
        width: 4,
    }
}

fn view(cells: Vec<CellData>, write_units: Vec<CellData>) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![lin(2)],
        guards: vec![],
        cells,
        write_units,
        codec: 0,
        lane: lin(0),
    }
}

/// A read of buffer `b`.
fn read(b: u64) -> ViewData {
    view(vec![cell(b, number(0))], vec![])
}

/// A write of buffer `b`.
fn write(b: u64) -> ViewData {
    view(vec![cell(b, number(0))], vec![cell(b, number(0))])
}

/// A fact about the first word of buffer `b`, asked where that of buffer `guard` allows it.
fn fact(b: u64, guard: Option<u64>) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(2)],
        guards: guard.into_iter().map(word).collect(),
        conclusion: word(b),
    }
}

/// An entry fact: a value lies in buffer `b`.
fn stored(b: u64) -> AssertData {
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: number(0),
        index: number(0),
        element: number(0),
        pin: None,
    };
    AssertData::Stores {
        view: read(b),
        target,
    }
}

/// An event of one launch on `device`, which waits for `preds`.
fn event(
    (device, peer): (u64, Option<u64>),
    preds: Vec<u64>,
    reads: Vec<ViewData>,
    writes: Vec<ViewData>,
) -> EventData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    };
    EventData {
        launches: vec![launch],
        preds,
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

/// A launch of a kernel on the GPU.
fn launch(preds: Vec<u64>, reads: Vec<ViewData>, writes: Vec<ViewData>) -> EventData {
    event((1, None), preds, reads, writes)
}

/// `e`, which leaves a fact about buffer `b`.
fn leaving(mut e: EventData, b: u64) -> EventData {
    e.int_post.push(fact(b, None));
    e
}

/// A plan of the units `units`, one contract each: its entry facts and the events of each unit.
type Of = (Vec<AssertData>, Vec<Vec<EventData>>);

fn deployment(plans: Vec<Of>) -> DeploymentData {
    let mut contracts = vec![];
    let mut all = vec![];
    for (entry, units) in plans {
        let mut made = vec![];
        for events in units {
            made.push(UnitData {
                contract: ContractIx(contracts.len() as u64),
                binding: BindingData {
                    body_nodes: vec![],
                    item_group: number(0),
                    item_index: number(0),
                    inputs: vec![],
                    outputs: vec![],
                },
                stream: StreamIx(0),
                waits: vec![],
                int_srcs: vec![],
            });
            contracts.push(ContractData {
                events,
                items: number(1),
                inputs: vec![],
                body: vec![],
                outputs: vec![],
            });
        }
        let alloc = |device| AllocData {
            device,
            tiles: vec![lin(64)],
        };
        let buffer = |alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        };
        all.push(PlanData {
            units: made,
            streams: 1,
            entry,
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![alloc(0), alloc(1), alloc(1), alloc(1)],
                buffers: (0..4).map(buffer).collect(),
            },
            captured: None,
            hints: vec![],
        });
    }
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let backend = "cpu".to_string();
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Host),
            device(DeviceKindData::Device { backend }),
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
        contracts,
        plans: all,
    }
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    let mut steps = 0;
    assert_eq!(check_input_bounds(d, &mut steps), Ok(()), "the plan's form");
    check_reads_filled(d, &mut steps)
}

/// One plan passes.
fn passes(plan: Of) {
    assert_eq!(check(&deployment(vec![plan])), Ok(()));
}

/// The check refuses event `values[0]` of contract `contract`, unit `unit` of plan `plan`, by
/// buffer `buffer`.
fn refused(
    (plan, unit, contract): (u64, u64, u64),
    buffer: u64,
    cause: &'static str,
    values: Vec<i64>,
) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(plan),
        unit: Some(UnitIx(unit)),
        contract: Some(ContractIx(contract)),
        buffer: Some(BufferIx(buffer)),
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

/// Event `event` of the first unit finds something in the scratch that nothing put there.
fn finds_old_bytes(plan: Of, event: i64) {
    assert_eq!(
        check(&deployment(vec![plan])),
        refused((0, 0, 0), SCRATCH, nothing_filled(), vec![event])
    );
}

// ---------------------------------------------------------------- Honest uses
#[test]
fn an_earlier_launch_writes_the_scratch_and_the_reader_waits_for_it() {
    let first = leaving(
        launch(vec![], vec![read(INPUT)], vec![write(SCRATCH)]),
        SCRATCH,
    );
    let mut second = launch(vec![0], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    second.int_pre.push(fact(SCRATCH, None));
    passes((vec![stored(INPUT)], vec![vec![first, second]]));
}

#[test]
fn a_launch_writes_and_reads_its_own_scratch() {
    let one = launch(
        vec![],
        vec![read(INPUT), read(SCRATCH)],
        vec![write(SCRATCH), write(OUTPUT)],
    );
    passes((vec![stored(INPUT)], vec![vec![one]]));
}

#[test]
fn what_the_entry_says_is_filled() {
    // A stored value, such as a weight or kept state, and a table of which the entry knows words.
    let one = || launch(vec![], vec![read(INPUT)], vec![write(OUTPUT)]);
    passes((vec![stored(INPUT)], vec![vec![one()]]));
    passes((vec![fact(INPUT, None)], vec![vec![one()]]));
}

#[test]
fn a_unit_before_it_fills_the_buffer() {
    let first = launch(vec![], vec![read(INPUT)], vec![write(SCRATCH)]);
    let second = launch(vec![], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    passes((vec![stored(INPUT)], vec![vec![first], vec![second]]));
}

#[test]
fn the_host_fills_its_slot_and_a_copy_sends_it() {
    // The host lays what the engine gave it, which no fact names, and the copy takes it from there.
    let fill = event((0, None), vec![], vec![read(HOST)], vec![write(HOST)]);
    let copy = event((1, Some(0)), vec![], vec![read(HOST)], vec![write(INPUT)]);
    let kernel = launch(vec![], vec![read(INPUT)], vec![write(OUTPUT)]);
    passes((vec![], vec![vec![fill], vec![copy], vec![kernel]]));
}

#[test]
fn a_copy_takes_home_what_filled_buffers_make_up() {
    // The scratch holds the input and the output, one tile each, and one copy takes the whole.
    let d = |writes_both: bool| {
        let mut made = vec![write(INPUT)];
        if writes_both {
            made.push(write(OUTPUT));
        }
        let copy = event((1, Some(0)), vec![], vec![read(SCRATCH)], vec![write(HOST)]);
        let units = vec![vec![launch(vec![], vec![], made)], vec![copy]];
        let mut d = deployment(vec![(vec![], units)]);
        let f = &mut d.plans[0].frame;
        f.allocs[1].tiles.push(lin(64));
        for (b, first, count) in [(INPUT, 0, 1), (OUTPUT, 1, 1), (SCRATCH, 0, 2)] {
            f.buffers[b as usize] = BufferData {
                alloc: 1,
                first,
                count,
            };
        }
        d
    };
    assert_eq!(check(&d(true)), Ok(()));
    let missing = refused((0, 1, 1), SCRATCH, nothing_filled(), vec![0]);
    assert_eq!(check(&d(false)), missing);
    // A kernel is asked by the buffer's own number.
    let mut by_a_kernel = d(true);
    by_a_kernel.contracts[1].events[0].launches[0].peer = None;
    assert_eq!(check(&by_a_kernel), missing);
}

#[test]
fn a_plan_that_only_proposes_finds_what_another_plan_left() {
    // Nothing in the second plan fills the input: the first one, a load or a step, stores there.
    let left = |b| (vec![], vec![vec![launch(vec![], vec![], vec![write(b)])]]);
    let guesses = || {
        let one = launch(vec![], vec![read(INPUT)], vec![write(OUTPUT)]);
        (vec![], vec![vec![one]])
    };
    assert_eq!(check(&deployment(vec![left(INPUT), guesses()])), Ok(()));
    let missing = |contract| refused((1, 0, contract), INPUT, nothing_filled(), vec![0]);
    // No plan stores there.
    assert_eq!(
        check(&deployment(vec![left(SCRATCH), guesses()])),
        missing(1)
    );
    // The other plan has another buffer under the number.
    let mut moved = deployment(vec![left(INPUT), guesses()]);
    moved.plans[0].frame.buffers[INPUT as usize].alloc = 2;
    assert_eq!(check(&moved), missing(1));
    // Another plan uses a part of that memory for something else.
    let mut in_turns = deployment(vec![left(INPUT), guesses(), left(SCRATCH)]);
    in_turns.plans[2].frame.buffers[SCRATCH as usize].alloc = 1;
    in_turns.plans[2].frame.allocs[1].tiles.push(lin(64));
    in_turns.plans[2].frame.buffers[SCRATCH as usize].count = 2;
    assert_eq!(check(&in_turns), missing(1));
    // It goes by a word of what was left, or leaves a fact of one: nobody vouched for it.
    let mut by_word = deployment(vec![left(INPUT), guesses()]);
    by_word.contracts[1].events[0].reads[0]
        .guards
        .push(word(INPUT));
    assert_eq!(check(&by_word), missing(1));
    let mut vouches = deployment(vec![left(INPUT), guesses()]);
    vouches.contracts[1].events[0]
        .int_post
        .push(fact(INPUT, None));
    assert_eq!(check(&vouches), missing(1));
    // The plan says a value, so its entry has to say what lies there.
    let mut says = deployment(vec![left(INPUT), guesses()]);
    says.plans[1].entry.push(stored(OUTPUT));
    assert_eq!(check(&says), missing(1));
}

/// A call that starts on two GPUs.
fn collective(reads: Vec<ViewData>, writes: Vec<ViewData>) -> EventData {
    let mut e = launch(vec![], reads, writes);
    e.launches[0].comm = Some(0);
    e.launches.push(e.launches[0].clone());
    e
}

#[test]
fn a_collective_takes_a_buffer_of_a_gpu_that_has_nothing_to_send() {
    let call = collective(vec![read(INPUT), read(SCRATCH)], vec![write(OUTPUT)]);
    passes((vec![stored(INPUT)], vec![vec![call]]));
}

// ---------------------------------------------------------------- Old bytes
#[test]
fn a_collective_that_sends_old_bytes_alone_is_refused() {
    let call = collective(vec![read(SCRATCH)], vec![write(OUTPUT)]);
    finds_old_bytes((vec![stored(INPUT)], vec![vec![call]]), 0);
}

#[test]
fn a_call_on_two_gpus_without_a_communicator_is_no_collective() {
    let mut call = collective(vec![read(INPUT), read(SCRATCH)], vec![write(OUTPUT)]);
    call.launches[1].comm = None;
    finds_old_bytes((vec![stored(INPUT)], vec![vec![call]]), 0);
}

#[test]
fn a_store_of_its_own_comes_too_late_for_what_a_launch_starts_with() {
    // It writes the scratch, and asks a fact of it or goes by a word of it before that.
    let writes = || vec![write(SCRATCH), write(OUTPUT)];
    let mut asks = launch(vec![], vec![read(INPUT)], writes());
    asks.int_pre.push(fact(SCRATCH, None));
    let mut guarded = launch(vec![], vec![read(INPUT)], writes());
    guarded.reads[0].guards.push(word(SCRATCH));
    for one in [asks, guarded] {
        finds_old_bytes((vec![stored(INPUT)], vec![vec![one]]), 0);
    }
    // What it leaves is of the words that it wrote.
    let leaves = leaving(launch(vec![], vec![read(INPUT)], writes()), SCRATCH);
    passes((vec![stored(INPUT)], vec![vec![leaves]]));
}

#[test]
fn an_input_of_a_collective_has_to_be_filled() {
    let call = collective(vec![read(INPUT), read(SCRATCH)], vec![write(OUTPUT)]);
    let mut d = deployment(vec![(vec![stored(INPUT)], vec![vec![call]])]);
    d.contracts[0].inputs.push(PortData {
        view: read(SCRATCH),
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    });
    assert_eq!(
        check(&d),
        refused((0, 0, 0), SCRATCH, nothing_filled(), vec![0])
    );
}

#[test]
fn of_a_kernels_own_buffer_the_declaration_is_asked() {
    // The launch reads scratch that nobody wrote. A contract with its inputs takes it from nobody.
    let one = launch(
        vec![],
        vec![read(INPUT), read(SCRATCH)],
        vec![write(OUTPUT)],
    );
    let mut d = deployment(vec![(vec![stored(INPUT)], vec![vec![one]])]);
    let old = refused((0, 0, 0), SCRATCH, nothing_filled(), vec![0]);
    assert_eq!(check(&d), old, "nothing says what the kernel's inputs are");
    let input = |b| PortData {
        view: read(b),
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    d.contracts[0].inputs.push(input(INPUT));
    assert_eq!(check(&d), Ok(()));
    d.contracts[0].inputs.push(input(SCRATCH));
    assert_eq!(check(&d), old);
}

#[test]
fn what_a_contract_takes_from_outside_no_launch_of_it_fills() {
    let taken = |d: &DeploymentData, event| {
        assert_eq!(
            check(d),
            refused((0, 0, 0), SCRATCH, nothing_filled(), vec![event])
        );
    };
    // An input that the launch itself writes, or one in front of it.
    let first = || launch(vec![], vec![read(INPUT)], vec![write(SCRATCH)]);
    let adds = launch(vec![], vec![read(SCRATCH)], vec![write(SCRATCH)]);
    let reads = || launch(vec![0], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    for (events, event) in [(vec![adds], 0), (vec![first(), reads()], 1)] {
        let mut d = deployment(vec![(vec![stored(INPUT)], vec![events])]);
        assert_eq!(check(&d), Ok(()));
        d.contracts[0].inputs.push(PortData {
            view: read(SCRATCH),
            members: number(1),
            zero: vec![],
            mirror: None,
            pin: None,
        });
        taken(&d, event);
    }
    // The second launch asks a fact that no launch in front of it leaves.
    let mut asks = reads();
    asks.int_pre.push(fact(SCRATCH, Some(INPUT)));
    let d = deployment(vec![(vec![stored(INPUT)], vec![vec![first(), asks]])]);
    taken(&d, 1);
}

/// **A limit.** The kernel takes its input from outside and stores into the same buffer. Where the
/// plan states no value, its contract does not say that the buffer is an input, and what stood
/// there is not asked. Where the plan states the value, it is.
#[test]
fn without_a_value_an_input_that_its_launch_also_writes_is_not_asked() {
    let one = launch(vec![], vec![read(SCRATCH)], vec![write(SCRATCH)]);
    let mut d = deployment(vec![(vec![], vec![vec![one]])]);
    assert_eq!(check(&d), Ok(()));
    d.contracts[0].inputs.push(PortData {
        view: read(SCRATCH),
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    });
    assert_eq!(
        check(&d),
        refused((0, 0, 0), SCRATCH, nothing_filled(), vec![0])
    );
}

#[test]
fn a_collective_that_goes_by_old_words_is_refused() {
    let call = || collective(vec![read(INPUT), read(SCRATCH)], vec![write(OUTPUT)]);
    let mut by_guard = call();
    by_guard.reads[0].guards.push(word(SCRATCH));
    let mut by_fact = call();
    by_fact.int_pre.push(fact(SCRATCH, None));
    for one in [by_guard, by_fact, leaving(call(), SCRATCH)] {
        finds_old_bytes((vec![stored(INPUT)], vec![vec![one]]), 0);
    }
}

#[test]
fn a_launch_that_vouches_for_old_bytes_is_refused() {
    // It reads the scratch, writes nothing, and says what every byte is: 0 to 255. The launch
    // behind it asks for that fact and goes by the words.
    let first = leaving(launch(vec![], vec![read(SCRATCH)], vec![]), SCRATCH);
    let mut second = launch(vec![0], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    second.int_pre.push(fact(SCRATCH, None));
    finds_old_bytes((vec![stored(INPUT)], vec![vec![first, second]]), 0);
}

#[test]
fn a_launch_that_says_what_it_did_not_read_is_refused() {
    // It names the scratch in the fact that it leaves, and in no view.
    let one = leaving(
        launch(vec![], vec![read(INPUT)], vec![write(OUTPUT)]),
        SCRATCH,
    );
    finds_old_bytes((vec![stored(INPUT)], vec![vec![one]]), 0);
    // Or in one that it asks.
    let mut one = launch(vec![], vec![read(INPUT)], vec![write(OUTPUT)]);
    one.int_pre.push(fact(SCRATCH, None));
    finds_old_bytes((vec![stored(INPUT)], vec![vec![one]]), 0);
}

#[test]
fn a_view_that_goes_by_an_old_word_is_refused() {
    let guarded = |mut v: ViewData| {
        v.guards.push(word(SCRATCH));
        v
    };
    let placed = |b| view(vec![cell(b, word(SCRATCH))], vec![]);
    let put = view(
        vec![cell(OUTPUT, number(0))],
        vec![cell(OUTPUT, word(SCRATCH))],
    );
    for (reads, writes) in [
        (vec![guarded(read(INPUT))], vec![write(OUTPUT)]),
        (vec![placed(INPUT)], vec![write(OUTPUT)]),
        (vec![read(INPUT)], vec![guarded(write(OUTPUT))]),
        (vec![read(INPUT)], vec![put]),
    ] {
        let one = launch(vec![], reads, writes);
        finds_old_bytes((vec![stored(INPUT)], vec![vec![one]]), 0);
    }
}

#[test]
fn a_write_that_comes_too_late_fills_nothing() {
    // A later launch of the kernel, and a later unit: what they wrote is of the step before.
    let reader = || launch(vec![], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    let writer = || launch(vec![], vec![read(INPUT)], vec![write(SCRATCH)]);
    finds_old_bytes((vec![stored(INPUT)], vec![vec![reader(), writer()]]), 0);
    finds_old_bytes(
        (vec![stored(INPUT)], vec![vec![reader()], vec![writer()]]),
        0,
    );
}

#[test]
fn an_entry_fact_that_can_say_nothing_fills_nothing() {
    // The scratch stands in its guard, behind a guard, or over a count that is 0 or can be.
    let over = |bound: LinearData| match fact(SCRATCH, None) {
        AssertData::AllHold {
            rank,
            guards,
            conclusion,
            ..
        } => AssertData::AllHold {
            rank,
            bounds: vec![bound],
            guards,
            conclusion,
        },
        other => other,
    };
    let counted = LinearData {
        terms: vec![(1, VarData::Param(ParamIx(0)))],
        ..lin(0)
    };
    for said in [
        fact(INPUT, Some(SCRATCH)),
        fact(SCRATCH, Some(INPUT)),
        over(lin(0)),
        over(counted),
    ] {
        let one = launch(vec![], vec![read(SCRATCH)], vec![write(OUTPUT)]);
        let mut d = deployment(vec![(vec![stored(INPUT), said], vec![vec![one]])]);
        d.plans[0].frame.params = vec![(0, 8)];
        let refusal = refused((0, 0, 0), SCRATCH, nothing_filled(), vec![0]);
        assert_eq!(check(&d), refusal);
    }
    // A table has as many rows as there are places for requests, and there is always one.
    let one = launch(vec![], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    let table = over(LinearData {
        terms: vec![(4096, VarData::Param(ParamIx(0)))],
        ..lin(0)
    });
    let mut d = deployment(vec![(vec![table], vec![vec![one]])]);
    d.plans[0].frame.params = vec![(8, 8)];
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn a_write_view_that_stores_nothing_there_fills_nothing() {
    // Its cells name the scratch and its write units the output.
    let aside = view(
        vec![cell(SCRATCH, number(0))],
        vec![cell(OUTPUT, number(0))],
    );
    let one = launch(vec![], vec![read(SCRATCH)], vec![aside]);
    finds_old_bytes((vec![stored(INPUT)], vec![vec![one]]), 0);
}

#[test]
fn a_copy_of_old_bytes_is_refused() {
    // A copy is no work of the host's own, whichever of the two it runs on.
    for (at, of) in [((1, Some(0)), SCRATCH), ((0, Some(1)), HOST)] {
        let copy = event(at, vec![], vec![read(of)], vec![write(OUTPUT)]);
        assert_eq!(
            check(&deployment(vec![(vec![], vec![vec![copy]])])),
            refused((0, 0, 0), of, nothing_filled(), vec![0])
        );
    }
}

#[test]
fn a_reader_that_does_not_wait_is_refused() {
    let first = launch(vec![], vec![read(INPUT)], vec![write(SCRATCH)]);
    let second = launch(vec![], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    assert_eq!(
        check(&deployment(vec![(
            vec![stored(INPUT)],
            vec![vec![first, second]]
        )])),
        refused((0, 0, 0), SCRATCH, not_waited(), vec![1, 0])
    );
}

#[test]
fn every_unit_of_every_plan_is_asked() {
    let good = || launch(vec![], vec![read(INPUT)], vec![write(OUTPUT)]);
    let bad = launch(vec![], vec![read(SCRATCH)], vec![write(OUTPUT)]);
    let plans = vec![
        (vec![stored(INPUT)], vec![vec![good()]]),
        (vec![stored(INPUT)], vec![vec![good()], vec![good(), bad]]),
    ];
    assert_eq!(
        check(&deployment(plans)),
        refused((1, 1, 2), SCRATCH, nothing_filled(), vec![1])
    );
}

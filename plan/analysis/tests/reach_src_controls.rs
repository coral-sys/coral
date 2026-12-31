//! Negative controls of the integer reaching-definitions pass: one plan per refusal, each refused
//! with its cause. The base plan passes: unit 0 posts a table fact `T[i] <= 10` (table in buffer
//! 0), unit 1 reads it.
//!
//! Not covered here: "the frame's tiles cannot be numbered" (`collect_unit_writes` and
//! `check_int_fact_sources`). It guards a `usize` overflow of the total tile count, which no plan
//! held in memory can reach.
#![allow(
    clippy::expect_used,
    reason = "a helper of the tests stops where a test could not go on"
)]
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::each_part::{CheckExecutor, Sequential, Threaded};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::hb::check_order_rule;
use coral_plan_analysis::int_lists::collect_unit_writes;
use coral_plan_analysis::int_pass::{
    check_int_fact_sources, FEATURE_OWN_WRITE, CAUSE_OWN_OVERWRITE, CAUSE_POST_NOT_MEET,
    CAUSE_POST_NOT_ORDERED, CAUSE_POST_NO_EVENT,
};
use coral_plan_analysis::order::Access;
use coral_plan_analysis::event_tiles::{list_events, EventTiles, CAUSE_UNLISTED_PLAN};
use coral_plan_analysis::reach_sound;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

/// `check_reaching_src` with the lists of `d`'s events made for it, as a start makes them.
fn check_reaching_src<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> Result<(), Refusal> {
    let lists = list_events(d, hands, steps)?;
    reach_sound::check_reaching_src(d, &lists, hands, steps)
}

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn dim(k: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(k))],
        stride_terms: vec![],
    }
}

fn aff(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// `T[i] <= c` for `i < 4`, `T` the u32 table in buffer `b`.
fn fact(b: u64, c: i64) -> AssertData {
    fact_n(b, c, 1, 4)
}

/// `T[i] <= c` for `i < n` with rank `rank` (well formed when `rank` is 1).
fn fact_n(b: u64, c: i64, rank: u64, n: i64) -> AssertData {
    AssertData::AllHold {
        rank,
        bounds: vec![lin(n)],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(c),
            words: vec![(
                -1,
                WordData {
                    buffer: BufferIx(b),
                    index: dim(0),
                    kind: WordKindData::U32,
                },
            )],
        },
    }
}

fn cell(b: u64) -> CellData {
    CellData {
        buffer: BufferIx(b),
        offset: aff(dim(0)),
        width: 1,
    }
}

/// A plain write of 16 bytes of buffer `b`.
fn writes(b: u64) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![lin(16)],
        guards: vec![],
        cells: vec![cell(b)],
        write_units: vec![cell(b)],
        codec: 0,
        lane: lin(0),
    }
}

/// A write whose offset loads a page number from buffer 0, which no fact bounds.
fn paged_writes(b: u64) -> ViewData {
    let off = AffineData {
        linear: dim(0),
        words: vec![(
            16,
            WordData {
                buffer: BufferIx(0),
                index: lin(0),
                kind: WordKindData::U32,
            },
        )],
    };
    let c = CellData {
        buffer: BufferIx(b),
        offset: off,
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(16)],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(b),
            offset: aff(dim(0)),
            width: 1,
        }],
        write_units: vec![c],
        codec: 0,
        lane: lin(0),
    }
}

/// A launch on `device`; a copy names its other device `peer`.
fn launch_on(device: u64, peer: Option<u64>) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![0; 32],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    }
}

/// An event of one kernel launch on device 0.
fn ev(w: Vec<ViewData>, pre: Vec<AssertData>, post: Vec<AssertData>, preds: Vec<u64>) -> EventData {
    EventData {
        launches: vec![launch_on(0, None)],
        preds,
        reads: vec![],
        writes: w,
        int_pre: pre,
        int_post: post,
    }
}

fn contract(events: Vec<EventData>) -> ContractData {
    ContractData {
        events,
        items: aff(lin(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(k: u64, stream: u64, waits: Vec<u64>, srcs: Vec<Vec<SrcData>>) -> UnitData {
    UnitData {
        contract: ContractIx(k),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(lin(0)),
            item_index: aff(lin(0)),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(stream),
        waits: waits.into_iter().map(UnitIx).collect(),
        int_srcs: srcs
            .into_iter()
            .map(|s| EventFactSourcesData { srcs: s })
            .collect(),
    }
}

/// One allocation of four 64-byte tiles; buffer `t` is tile `t`.
fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![AllocData {
            device: 0,
            tiles: vec![lin(64), lin(64), lin(64), lin(64)],
        }],
        buffers: (0..4)
            .map(|t| BufferData {
                alloc: 0,
                first: t,
                count: 1,
            })
            .collect(),
    }
}

fn plan(
    units: Vec<UnitData>,
    entry: Vec<AssertData>,
    exit: Vec<AssertData>,
    exit_srcs: Vec<SrcData>,
) -> PlanData {
    PlanData {
        units,
        streams: 2,
        entry,
        exit,
        exit_srcs,
        frame: frame(),
        captured: None,
        hints: vec![],
    }
}

fn post(unit: u64, event: u64) -> SrcData {
    SrcData::Post {
        unit,
        event,
        index: 0,
    }
}

/// Unit 0 posts `T <= 10` and writes buffer 1.
fn source() -> ContractData {
    contract(vec![ev(vec![writes(1)], vec![], vec![fact(0, 10)], vec![])])
}

/// Unit 1 reads `T <= 10` and writes buffer 2.
fn reader() -> ContractData {
    contract(vec![ev(vec![writes(2)], vec![fact(0, 10)], vec![], vec![])])
}

fn run(p: &PlanData, ks: &Vec<ContractData>, ns: usize) -> Result<(), Refusal> {
    let mut steps = 0u64;
    let a = collect_unit_writes(p, ks, &mut steps)?;
    let lists = EventTiles::of_plan(p, ks, &mut steps).expect("the lists of the events");
    check_int_fact_sources(p, ks, &a, ns, &lists, &mut steps)
}

/// The cause of a reaching-definitions refusal; any other outcome is named, so the comparison with
/// the expected cause fails with it.
fn cause_of(r: Result<(), Refusal>) -> &'static str {
    match r {
        Err(Refusal::Failed { rule, cause, .. }) => {
            if rule == Rule::ReachingDefs {
                cause
            } else {
                "<refused by another rule>"
            }
        }
        // The feature is read (not `_`) so the refusal-causes lint sees the whole refusal; tests
        // that expect an `Unsupported` assert the whole value instead.
        Err(Refusal::Unsupported(feature)) => {
            if feature.is_empty() {
                "<unsupported, unnamed>"
            } else {
                "<unsupported>"
            }
        }
        Err(_) => "<not yet checked, or refused by a library>",
        Ok(()) => "<passed>",
    }
}

/// A plan whose reader (unit 1) holds precondition `f` instead of `T <= 10`.
fn reader_with(f: AssertData) -> (PlanData, Vec<ContractData>) {
    let r = contract(vec![ev(vec![writes(2)], vec![f], vec![], vec![])]);
    (
        plan(base_units(), vec![], vec![], vec![]),
        vec![source(), r],
    )
}

fn base_units() -> Vec<UnitData> {
    vec![
        unit(0, 0, vec![], vec![vec![]]),
        unit(1, 0, vec![], vec![vec![post(0, 0)]]),
    ]
}

#[test]
fn base_plan_passes() {
    let p = plan(base_units(), vec![], vec![], vec![]);
    assert!(run(&p, &vec![source(), reader()], 1).is_ok());
}

// ---------------------------------------------------------------- collect_unit_writes
#[test]
fn lists_write_at_unbounded_word() {
    let k = contract(vec![ev(vec![paged_writes(1)], vec![], vec![], vec![])]);
    let p = plan(
        vec![unit(0, 0, vec![], vec![vec![]])],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![k], 1)),
        "an event writes at a place that a word names, and no fact or guard keeps the word in range"
    );
}

#[test]
fn lists_write_outside_frame() {
    let k = contract(vec![ev(vec![writes(9)], vec![], vec![], vec![])]);
    let p = plan(
        vec![unit(0, 0, vec![], vec![vec![]])],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![k], 1)),
        "an event writes a view outside the frame's buffers"
    );
}

// ---------------------------------------------------------------- check_int_fact_sources: plan
// level
fn no_access(n: usize) -> Vec<Access> {
    (0..n)
        .map(|_| Access {
            reads: vec![],
            writes: vec![],
        })
        .collect()
}

#[test]
fn pass_write_tile_outside_frame() {
    let p = plan(base_units(), vec![], vec![], vec![]);
    let mut a = no_access(2);
    a[0].writes = vec![99];
    let mut steps = 0u64;
    let ks = vec![source(), reader()];
    let lists = EventTiles::of_plan(&p, &ks, &mut steps).expect("the lists of the events");
    let r = check_int_fact_sources(&p, &ks, &a, 1, &lists, &mut steps);
    assert_eq!(cause_of(r), "a unit lists a write tile outside the frame");
}

#[test]
fn pass_exit_sources_mismatch() {
    let p = plan(base_units(), vec![], vec![fact(0, 10)], vec![]);
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader()], 1)),
        "the plan's exit sources do not match its exit facts"
    );
}

// ---------------------------------------------------------------- check_unit
#[test]
fn unit_source_slots_per_event() {
    let p = plan(
        vec![unit(0, 0, vec![], vec![vec![]]), unit(1, 0, vec![], vec![])],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader()], 1)),
        "the unit's source slots do not match its contract's events"
    );
}

#[test]
fn unit_source_slots_per_fact() {
    let p = plan(
        vec![
            unit(0, 0, vec![], vec![vec![]]),
            unit(1, 0, vec![], vec![vec![]]),
        ],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader()], 1)),
        "an event's source slots do not match its int_pre facts"
    );
}

// ---------------------------------------------------------------- check_fact
#[test]
fn fact_reads_outside_frame() {
    let r = contract(vec![ev(vec![writes(2)], vec![fact(9, 10)], vec![], vec![])]);
    let p = plan(base_units(), vec![], vec![], vec![]);
    assert_eq!(
        cause_of(run(&p, &vec![source(), r], 1)),
        "an integer fact reads a buffer outside the frame"
    );
}

#[test]
fn fact_indexes_past_buffer_end() {
    // 17 u32 entries are 68 bytes; buffer 0 holds 64.
    let (p, ks) = reader_with(fact_n(0, 10, 1, 17));
    assert_eq!(
        cause_of(run(&p, &ks, 1)),
        "an integer fact indexes past the end of its buffer"
    );
}

#[test]
fn fact_rank_differs_from_bounds() {
    let (p, ks) = reader_with(fact_n(0, 10, 2, 4));
    assert_eq!(
        cause_of(run(&p, &ks, 1)),
        "an integer fact's rank differs from its bound count"
    );
}

#[test]
fn fact_stores_precondition() {
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(lin(0)),
        index: aff(lin(0)),
        element: aff(lin(0)),
        pin: None,
    };
    let (p, ks) = reader_with(AssertData::Stores {
        view: writes(0),
        target,
    });
    assert_eq!(
        cause_of(run(&p, &ks, 1)),
        "an integer precondition is a Stores fact"
    );
}

#[test]
fn fact_earlier_event_writes_table() {
    let r = contract(vec![
        ev(vec![writes(0)], vec![], vec![], vec![]),
        ev(vec![writes(2)], vec![fact(0, 10)], vec![], vec![]),
    ]);
    let p = plan(
        vec![
            unit(0, 0, vec![], vec![vec![]]),
            unit(1, 0, vec![], vec![vec![], vec![post(0, 0)]]),
        ],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        run(&p, &vec![source(), r], 1),
        Err(Refusal::Unsupported(FEATURE_OWN_WRITE))
    );
}

/// The reader has three events, and event `at` writes the table that the facts of the last one
/// read.
#[test]
fn any_earlier_event_that_writes_the_table_is_refused() {
    for (at, refused) in [(0, true), (1, true), (2, false)] {
        let events = (0..3)
            .map(|j| {
                let pre = if j == 2 { vec![fact(0, 10)] } else { vec![] };
                ev(
                    vec![writes(if j == at { 0 } else { 2 })],
                    pre,
                    vec![],
                    vec![],
                )
            })
            .collect();
        let p = plan(
            vec![
                unit(0, 0, vec![], vec![vec![]]),
                unit(1, 0, vec![], vec![vec![], vec![], vec![post(0, 0)]]),
            ],
            vec![],
            vec![],
            vec![],
        );
        let said = run(&p, &vec![source(), contract(events)], 1);
        let want = if refused {
            Err(Refusal::Unsupported(FEATURE_OWN_WRITE))
        } else {
            Ok(())
        };
        assert_eq!(said, want, "event {at}");
    }
}

#[test]
fn fact_entry_source_differs() {
    let p = plan(
        vec![
            unit(0, 0, vec![], vec![vec![]]),
            unit(1, 0, vec![], vec![vec![SrcData::Entry(0)]]),
        ],
        vec![fact(0, 11)],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader()], 1)),
        "the fact's entry source is not this fact"
    );
}

#[test]
fn fact_entry_source_overwritten() {
    let w = contract(vec![ev(vec![writes(0)], vec![], vec![], vec![])]);
    let p = plan(
        vec![
            unit(0, 0, vec![], vec![vec![]]),
            unit(1, 0, vec![], vec![vec![SrcData::Entry(0)]]),
        ],
        vec![fact(0, 10)],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![w, reader()], 1)),
        "a unit before the reader may write the fact's tiles after the plan's entry"
    );
}

#[test]
fn fact_post_source_not_earlier() {
    let p = plan(
        vec![
            unit(1, 0, vec![], vec![vec![post(1, 0)]]),
            unit(0, 0, vec![], vec![vec![]]),
        ],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader()], 1)),
        "the fact's post source is not an earlier unit"
    );
}

#[test]
fn fact_post_source_unordered() {
    let p = plan(
        vec![
            unit(0, 0, vec![], vec![vec![]]),
            unit(1, 1, vec![], vec![vec![post(0, 0)]]),
        ],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader()], 2)),
        "the fact's post source is not ordered before the reader"
    );
}

/// Two units: the first posts `T <= 10` in its event 0 and then runs an event that writes buffer
/// `late`, with `preds`; the second reads the fact.
fn source_then_event(late: u64, preds: Vec<u64>) -> Result<(), Refusal> {
    let s = contract(vec![
        ev(vec![writes(1)], vec![], vec![fact(0, 10)], vec![]),
        ev(vec![writes(late)], vec![], vec![], preds),
    ]);
    let units = vec![
        unit(0, 0, vec![], vec![vec![], vec![]]),
        unit(1, 0, vec![], vec![vec![post(0, 0)]]),
    ];
    run(&plan(units, vec![], vec![], vec![]), &vec![s, reader()], 1)
}

#[test]
fn fact_post_source_before_a_quiet_event_passes() {
    assert_eq!(cause_of(source_then_event(3, vec![])), "<passed>");
}

/// The later event of the source's unit runs before the reader's unit, ordered after the source or
/// not.
#[test]
fn fact_source_unit_later_event_writes() {
    for preds in [vec![], vec![0]] {
        assert_eq!(
            cause_of(source_then_event(0, preds)),
            "another event of the source unit may write the fact's tiles after it"
        );
    }
}

#[test]
fn fact_post_source_names_no_event() {
    let units = vec![
        unit(0, 0, vec![], vec![vec![]]),
        unit(1, 0, vec![], vec![vec![post(0, 1)]]),
    ];
    let p = plan(units, vec![], vec![], vec![]);
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader()], 1)),
        CAUSE_POST_NO_EVENT
    );
}

/// The base plan with the source's and the reader's one launch replaced by `src` and `rd`.
fn launched(src: LaunchData, rd: LaunchData) -> (PlanData, Vec<ContractData>) {
    let (mut s, mut r) = (source(), reader());
    s.events[0].launches = vec![src];
    r.events[0].launches = vec![rd];
    (plan(base_units(), vec![], vec![], vec![]), vec![s, r])
}

#[test]
fn fact_post_source_on_another_device_refused() {
    // Two kernels on GPUs 0 and 1: neither may touch the other's device.
    let (p, ks) = launched(launch_on(0, None), launch_on(1, None));
    assert_eq!(cause_of(run(&p, &ks, 1)), CAUSE_POST_NOT_MEET);
}

#[test]
fn fact_post_source_uploads_sharing_the_host_refused() {
    // Two uploads from the host (device 0) to GPUs 1 and 2 share only the host as a peer, where
    // neither runs.
    let (p, ks) = launched(launch_on(1, Some(0)), launch_on(2, Some(0)));
    assert_eq!(cause_of(run(&p, &ks, 1)), CAUSE_POST_NOT_MEET);
}

#[test]
fn fact_post_source_met_through_a_peer_passes() {
    // A kernel on GPU 0, then a copy on GPU 1 whose peer is GPU 0; and the other way round.
    let (p, ks) = launched(launch_on(0, None), launch_on(1, Some(0)));
    assert_eq!(cause_of(run(&p, &ks, 1)), "<passed>");
    let (p, ks) = launched(launch_on(1, Some(0)), launch_on(0, None));
    assert_eq!(cause_of(run(&p, &ks, 1)), "<passed>");
}

#[test]
fn fact_post_source_differs() {
    let s = contract(vec![ev(vec![writes(1)], vec![], vec![fact(0, 11)], vec![])]);
    let p = plan(base_units(), vec![], vec![], vec![]);
    assert_eq!(
        cause_of(run(&p, &vec![s, reader()], 1)),
        "the fact's post source int_post is not this fact"
    );
}

#[test]
fn fact_source_unit_other_event_writes() {
    let s = contract(vec![
        ev(vec![writes(0)], vec![], vec![], vec![]),
        ev(vec![writes(1)], vec![], vec![fact(0, 10)], vec![]),
    ]);
    let p = plan(
        vec![
            unit(0, 0, vec![], vec![vec![], vec![]]),
            unit(1, 0, vec![], vec![vec![post(0, 1)]]),
        ],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(
        cause_of(run(&p, &vec![s, reader()], 1)),
        "another event of the source unit may write the fact's tiles after it"
    );
}

#[test]
fn fact_unordered_writer_between() {
    let w = contract(vec![ev(vec![writes(0)], vec![], vec![], vec![])]);
    let units = vec![
        unit(0, 0, vec![], vec![vec![]]),
        unit(2, 1, vec![], vec![vec![]]),
        unit(1, 0, vec![1], vec![vec![post(0, 0)]]),
    ];
    let p = plan(units, vec![], vec![], vec![]);
    assert_eq!(
        cause_of(run(&p, &vec![source(), reader(), w], 2)),
        "a unit not ordered before the source may write the fact's tiles"
    );
}

// ---------------------------------------------------------------- Several facts in one buffer: the
// second look, by bytes
/// Signed 32-bit word `at` of buffer 0 is at least 0.
fn count_is_there(at: i64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(0),
        index: lin(at),
        kind: WordKindData::I32,
    };
    let conclusion = AffineData {
        linear: lin(0),
        words: vec![(1, word)],
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// One write of `width` bytes at byte `at` of buffer 0.
fn write_at(at: AffineData, width: u64) -> ViewData {
    let c = || CellData {
        buffer: BufferIx(0),
        offset: at.clone(),
        width,
    };
    ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![c()],
        write_units: vec![c()],
        codec: 0,
        lane: lin(0),
    }
}

/// The unit that leaves count `at`: it writes that word and says that it is there.
fn counts(at: i64) -> EventData {
    ev(
        vec![write_at(aff(lin(4 * at)), 4)],
        vec![],
        vec![count_is_there(at)],
        vec![],
    )
}

/// `n` counts from word 2 on, side by side in one buffer, each by a unit of its own, and a last
/// unit that reads all of them; `between` runs behind the first count.
fn counted(n: u64, between: Option<EventData>) -> Result<(), Refusal> {
    let first = 1 + u64::from(between.is_some());
    let mut events = vec![counts(2)];
    events.extend(between);
    events.extend((1..n).map(|k| counts(2 + k as i64)));
    let giver = |k: u64| if k == 0 { 0 } else { first + k - 1 };
    let all = (0..n).map(|k| count_is_there(2 + k as i64)).collect();
    let mut units: Vec<UnitData> = (0..events.len() as u64)
        .map(|k| unit(k, 0, vec![], vec![vec![]]))
        .collect();
    units.push(unit(
        events.len() as u64,
        0,
        vec![],
        vec![(0..n).map(|k| post(giver(k), 0)).collect()],
    ));
    events.push(ev(vec![writes(1)], all, vec![], vec![]));
    let ks: Vec<_> = events.into_iter().map(|e| contract(vec![e])).collect();
    let mut p = plan(units, vec![], vec![], vec![]);
    p.frame.params = vec![(0, 3)];
    run(&p, &ks, 1)
}

const OVERWRITTEN: &str = "a unit not ordered before the source may write the fact's tiles";

/// **Counts side by side in one buffer keep their facts**, though each is written behind the fact
/// of the one before it, in the same tile.
#[test]
fn a_write_beside_the_word_keeps_its_fact() {
    for n in [1, 2, 5, 14] {
        assert_eq!(cause_of(counted(n, None)), "<passed>", "{n} counts");
    }
    // Up to the word's first byte, and from the byte behind its last on.
    for (at, width) in [(0, 8), (28, 36)] {
        let beside = ev(vec![write_at(aff(lin(at)), width)], vec![], vec![], vec![]);
        assert_eq!(
            cause_of(counted(1, Some(beside))),
            "<passed>",
            "{width} bytes at {at}"
        );
    }
}

/// A write that meets the word in one byte, or whose place a parameter moves onto it, ends the
/// fact; so does one whose place a word in memory names, and one that may leave the buffer.
#[test]
fn a_write_that_may_meet_the_word_ends_its_fact() {
    let by = |at: AffineData, width| {
        cause_of(counted(
            1,
            Some(ev(vec![write_at(at, width)], vec![], vec![], vec![])),
        ))
    };
    assert_eq!(by(aff(lin(11)), 1), OVERWRITTEN, "its last byte");
    assert_eq!(by(aff(lin(0)), 9), OVERWRITTEN, "its first byte");
    let param = |by, from| LinearData {
        constant: from,
        terms: vec![(by, VarData::Param(ParamIx(0)))],
        stride_terms: vec![],
    };
    assert_eq!(
        by(aff(param(4, 0)), 4),
        OVERWRITTEN,
        "word 2 where the parameter is 2"
    );
    assert_eq!(by(aff(param(4, 12)), 4), "<passed>", "words 3 to 6");
    // A place behind the word, to which 4 times a word in memory is added: that word may be
    // anything, and an earlier rule says so by its own name.
    let at_word = "an event writes at a place that a word names, and no fact or guard keeps the word in range";
    let named = WordData {
        buffer: BufferIx(1),
        index: lin(0),
        kind: WordKindData::I32,
    };
    assert_eq!(
        by(
            AffineData {
                linear: lin(12),
                words: vec![(4, named)]
            },
            4
        ),
        at_word,
        "a word names the place"
    );
    assert_eq!(
        by(aff(lin(12)), 52),
        "<passed>",
        "up to the buffer's last byte"
    );
    assert_eq!(
        by(aff(lin(12)), 53),
        "an event writes a view outside the frame's buffers",
        "a byte behind the buffer's last"
    );
    // Two writes, of which one meets it.
    let both = ev(
        vec![write_at(aff(lin(0)), 4), write_at(aff(lin(8)), 4)],
        vec![],
        vec![],
        vec![],
    );
    assert_eq!(cause_of(counted(1, Some(both))), OVERWRITTEN);
}

// ---------------------------------------------------------------- A source in the reader's own
// unit
/// A plan of one unit; `srcs` holds each event's sources.
fn one_unit(events: Vec<EventData>, srcs: Vec<Vec<SrcData>>) -> (PlanData, Vec<ContractData>) {
    (
        plan(vec![unit(0, 0, vec![], srcs)], vec![], vec![], vec![]),
        vec![contract(events)],
    )
}

/// A fused expert unit: the router writes each token's experts (buffer 0) and bounds them; the
/// align step reads that fact, writes the sorted token list (buffer 1) and bounds it; the product
/// and the combine step read the list. Each event's `preds` hold every event before it.
fn expert_events() -> Vec<EventData> {
    vec![
        ev(vec![writes(0)], vec![], vec![fact(0, 10)], vec![]),
        ev(
            vec![writes(1)],
            vec![fact(0, 10)],
            vec![fact(1, 10)],
            vec![0],
        ),
        ev(vec![writes(2)], vec![fact(1, 10)], vec![], vec![0, 1]),
        ev(vec![writes(3)], vec![fact(1, 10)], vec![], vec![0, 1, 2]),
    ]
}

/// The expert unit's outcome with `events`: the align step's fact from the router, the last two
/// from the align step.
fn run_experts(events: Vec<EventData>) -> Result<(), Refusal> {
    let (p, ks) = one_unit(
        events,
        vec![vec![], vec![post(0, 0)], vec![post(0, 1)], vec![post(0, 1)]],
    );
    run(&p, &ks, 1)
}

/// Asserts a refusal by `cause` of fact 0 of event `event` in unit 0.
fn assert_own_refused(r: Result<(), Refusal>, cause: &'static str, event: i64) {
    let at = match &r {
        Err(Refusal::Failed {
            rule,
            cause,
            site,
            values,
        }) => Some((*rule, *cause, site.unit, values.clone())),
        _ => None,
    };
    assert_eq!(
        at,
        Some((Rule::ReachingDefs, cause, Some(UnitIx(0)), vec![event, 0])),
        "{}",
        cause_of(r)
    );
}

#[test]
fn own_unit_of_four_events_passes() {
    assert_eq!(cause_of(run_experts(expert_events())), "<passed>");
    let (p, ks) = one_unit(
        expert_events(),
        vec![vec![], vec![post(0, 0)], vec![post(0, 1)], vec![post(0, 1)]],
    );
    let mut steps = 0u64;
    assert!(check_reaching_src(&deployment(ks, vec![p]), &Sequential, &mut steps).is_ok());
}

/// Control: the product does not list the align step, so it may read the list before it is written.
#[test]
fn own_source_not_a_pred_refused() {
    let mut es = expert_events();
    es[2].preds = vec![0];
    assert_own_refused(run_experts(es), CAUSE_POST_NOT_ORDERED, 2);
}

/// Control: the product lists the align step and runs on another GPU, so the plan orders the two
/// nowhere and the fact has no source there, in one unit as between two. A copy from the align
/// step's GPU meets it and may take the fact.
#[test]
fn own_source_on_another_device_refused() {
    let mut es = expert_events();
    es[2].launches = vec![launch_on(1, None)];
    assert_own_refused(run_experts(es.clone()), CAUSE_POST_NOT_MEET, 2);
    es[2].launches = vec![launch_on(1, Some(0))];
    assert_eq!(cause_of(run_experts(es)), "<passed>");
}

/// Control: the product, between the align step and the combine step, writes the list too.
#[test]
fn own_event_between_overwrites_refused() {
    let mut es = expert_events();
    es[2].writes.push(writes(1));
    assert_own_refused(run_experts(es), CAUSE_OWN_OVERWRITE, 3);
}

/// Event 0 writes the table, event 1 (with `preds`) posts its fact, event 2 reads it after both.
fn writer_first(preds: Vec<u64>) -> Result<(), Refusal> {
    let events = vec![
        ev(vec![writes(0)], vec![], vec![], vec![]),
        ev(vec![writes(1)], vec![], vec![fact(0, 10)], preds),
        ev(vec![writes(2)], vec![fact(0, 10)], vec![], vec![0, 1]),
    ];
    let (p, ks) = one_unit(events, vec![vec![], vec![], vec![post(0, 1)]]);
    run(&p, &ks, 1)
}

/// Control: an event listed before the source, but not among its preds, may run after it.
#[test]
fn own_event_before_source_overwrites_refused() {
    assert_eq!(cause_of(writer_first(vec![0])), "<passed>");
    assert_own_refused(writer_first(vec![]), CAUSE_OWN_OVERWRITE, 2);
}

/// Event 0 posts the table's fact, event 1 reads it, event 2 (with `preds`) writes the table.
fn writer_last(preds: Vec<u64>) -> Result<(), Refusal> {
    let events = vec![
        ev(vec![writes(1)], vec![], vec![fact(0, 10)], vec![]),
        ev(vec![writes(2)], vec![fact(0, 10)], vec![], vec![0]),
        ev(vec![writes(0)], vec![], vec![], preds),
    ];
    let (p, ks) = one_unit(events, vec![vec![], vec![post(0, 0)], vec![]]);
    run(&p, &ks, 1)
}

/// Control: an event listed after the reader, but not ordered after it, may run before it.
#[test]
fn own_event_after_reader_overwrites_refused() {
    assert_eq!(cause_of(writer_last(vec![0, 1])), "<passed>");
    assert_own_refused(writer_last(vec![0]), CAUSE_OWN_OVERWRITE, 1);
}

/// `preds` that are not closed: the reader lists the source, and not the event that the source
/// lists. The pass reads the direct lists alone and has no refusal for it; rule `Order`, which runs
/// before it, refuses the contract.
#[test]
fn own_unit_with_open_preds_is_refused_by_order() {
    let outcome = |preds: Vec<u64>| {
        let mut es = expert_events();
        es[2].preds = preds;
        let (p, ks) = one_unit(
            es,
            vec![vec![], vec![post(0, 0)], vec![post(0, 1)], vec![post(0, 1)]],
        );
        assert_eq!(cause_of(run(&p, &ks, 1)), "<passed>");
        match check_order_rule(&deployment(ks, vec![p]), &mut 0) {
            Err(Refusal::Failed {
                rule: Rule::Order,
                cause,
                ..
            }) => cause,
            r => cause_of(r),
        }
    };
    assert_eq!(outcome(vec![0, 1]), "<passed>");
    assert_eq!(
        outcome(vec![1]),
        "an event's predecessor has a predecessor the event does not list"
    );
}

/// What a unit asks at its start, the facts of its first event, is no event's of its own: it comes
/// from an earlier unit or from the plan's entry. So a fact on how many members a row has, which
/// the first event states, was left by a unit that ended before.
#[test]
fn a_first_event_takes_no_fact_of_its_own_unit() {
    let outcome = |preds: Vec<u64>| {
        let events = vec![
            ev(vec![writes(2)], vec![fact(0, 10)], vec![], preds),
            ev(vec![writes(1)], vec![], vec![fact(0, 10)], vec![]),
        ];
        let (p, ks) = one_unit(events, vec![vec![post(0, 1)], vec![]]);
        let passed = cause_of(run(&p, &ks, 1));
        let order = match check_order_rule(&deployment(ks, vec![p]), &mut 0) {
            Err(Refusal::Failed {
                rule: Rule::Order,
                cause,
                ..
            }) => cause,
            r => cause_of(r),
        };
        (passed, order)
    };
    assert_eq!(outcome(vec![]), (CAUSE_POST_NOT_ORDERED, "<passed>"));
    // Were the source among the first event's predecessors, the order would refuse the contract.
    assert_eq!(
        outcome(vec![1]).1,
        "an event's predecessor is not an earlier event"
    );
}

/// The reader may write the table it reads: its fact is needed at its start.
#[test]
fn own_reader_overwrites_passes() {
    let mut es = expert_events();
    es[3].writes.push(writes(1));
    assert_eq!(cause_of(run_experts(es)), "<passed>");
}

#[test]
fn own_source_not_before_reader_refused() {
    // The reader's own event, then a later one.
    for from in [2, 3] {
        let mut es = expert_events();
        es[from as usize].int_post.push(fact(1, 10));
        let (p, ks) = one_unit(
            es,
            vec![
                vec![],
                vec![post(0, 0)],
                vec![post(0, from)],
                vec![post(0, 1)],
            ],
        );
        assert_own_refused(run(&p, &ks, 1), CAUSE_POST_NOT_ORDERED, 2);
    }
}

#[test]
fn own_source_names_no_event() {
    let (p, ks) = one_unit(
        expert_events(),
        vec![vec![], vec![post(0, 4)], vec![post(0, 1)], vec![post(0, 1)]],
    );
    assert_own_refused(run(&p, &ks, 1), CAUSE_POST_NO_EVENT, 1);
}

#[test]
fn own_source_differs() {
    let mut es = expert_events();
    es[2].int_pre = vec![fact(1, 9)];
    assert_own_refused(
        run_experts(es),
        "the fact's post source int_post is not this fact",
        2,
    );
}

/// Another unit writes the list: it must be ordered before the expert unit.
#[test]
fn own_source_other_unit_overwrites() {
    let w = contract(vec![ev(vec![writes(1)], vec![], vec![], vec![])]);
    let srcs = || vec![vec![], vec![post(1, 0)], vec![post(1, 1)], vec![post(1, 1)]];
    let outcome = |waits: Vec<u64>| {
        let p = plan(
            vec![unit(1, 1, vec![], vec![vec![]]), unit(0, 0, waits, srcs())],
            vec![],
            vec![],
            vec![],
        );
        cause_of(run(&p, &vec![contract(expert_events()), w.clone()], 2))
    };
    assert_eq!(outcome(vec![0]), "<passed>");
    assert_eq!(
        outcome(vec![]),
        "a unit not ordered before the source may write the fact's tiles"
    );
}

// ---------------------------------------------------------------- check_exit
fn one_source() -> Vec<UnitData> {
    vec![unit(0, 0, vec![], vec![vec![]])]
}

#[test]
fn exit_base_passes() {
    let p = plan(one_source(), vec![], vec![fact(0, 10)], vec![post(0, 0)]);
    assert!(run(&p, &vec![source()], 1).is_ok());
}

#[test]
fn exit_reads_outside_frame() {
    let p = plan(one_source(), vec![], vec![fact(9, 10)], vec![post(0, 0)]);
    assert_eq!(
        cause_of(run(&p, &vec![source()], 1)),
        "an exit fact reads a buffer outside the frame"
    );
}

#[test]
fn exit_indexes_past_buffer_end() {
    let p = plan(
        one_source(),
        vec![],
        vec![fact_n(0, 10, 1, 17)],
        vec![post(0, 0)],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source()], 1)),
        "an exit fact indexes past the end of its buffer"
    );
}

#[test]
fn exit_rank_differs_from_bounds() {
    let p = plan(
        one_source(),
        vec![],
        vec![fact_n(0, 10, 2, 4)],
        vec![post(0, 0)],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source()], 1)),
        "an exit fact's rank differs from its bound count"
    );
}

#[test]
fn exit_entry_source_differs() {
    let p = plan(
        one_source(),
        vec![fact(0, 11)],
        vec![fact(0, 10)],
        vec![SrcData::Entry(0)],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source()], 1)),
        "the exit fact's entry source is not this fact"
    );
}

#[test]
fn exit_entry_source_overwritten() {
    let w = contract(vec![ev(vec![writes(0)], vec![], vec![], vec![])]);
    let p = plan(
        one_source(),
        vec![fact(0, 10)],
        vec![fact(0, 10)],
        vec![SrcData::Entry(0)],
    );
    assert_eq!(
        cause_of(run(&p, &vec![w], 1)),
        "a unit of the plan may write the exit fact's tiles after the plan's entry"
    );
}

#[test]
fn exit_post_source_not_a_unit() {
    let p = plan(one_source(), vec![], vec![fact(0, 10)], vec![post(7, 0)]);
    assert_eq!(
        cause_of(run(&p, &vec![source()], 1)),
        "the exit fact's post source is not a unit of the plan"
    );
}

/// One unit posts `T <= 10` in its event 0; its event 1 (with `preds`) writes buffer `late`; the
/// plan's exit states the fact.
fn exit_after_event(late: u64, preds: Vec<u64>) -> Result<(), Refusal> {
    let s = contract(vec![
        ev(vec![writes(1)], vec![], vec![fact(0, 10)], vec![]),
        ev(vec![writes(late)], vec![], vec![], preds),
    ]);
    let p = plan(
        vec![unit(0, 0, vec![], vec![vec![], vec![]])],
        vec![],
        vec![fact(0, 10)],
        vec![post(0, 0)],
    );
    run(&p, &vec![s], 1)
}

#[test]
fn exit_post_source_before_a_quiet_event_passes() {
    assert_eq!(cause_of(exit_after_event(3, vec![])), "<passed>");
}

#[test]
fn exit_source_unit_later_event_writes() {
    for preds in [vec![], vec![0]] {
        assert_eq!(
            cause_of(exit_after_event(0, preds)),
            "another event of the source unit may write the exit fact's tiles after it"
        );
    }
}

#[test]
fn exit_post_source_names_no_event() {
    let p = plan(one_source(), vec![], vec![fact(0, 10)], vec![post(0, 1)]);
    assert_eq!(cause_of(run(&p, &vec![source()], 1)), CAUSE_POST_NO_EVENT);
}

#[test]
fn exit_post_source_differs() {
    let s = contract(vec![ev(vec![writes(1)], vec![], vec![fact(0, 11)], vec![])]);
    let p = plan(one_source(), vec![], vec![fact(0, 10)], vec![post(0, 0)]);
    assert_eq!(
        cause_of(run(&p, &vec![s], 1)),
        "the exit fact's post source int_post is not this fact"
    );
}

#[test]
fn exit_source_unit_other_event_writes() {
    let s = contract(vec![
        ev(vec![writes(0)], vec![], vec![], vec![]),
        ev(vec![writes(1)], vec![], vec![fact(0, 10)], vec![]),
    ]);
    let p = plan(
        vec![unit(0, 0, vec![], vec![vec![], vec![]])],
        vec![],
        vec![fact(0, 10)],
        vec![post(0, 1)],
    );
    assert_eq!(
        cause_of(run(&p, &vec![s], 1)),
        "another event of the source unit may write the exit fact's tiles after it"
    );
}

#[test]
fn exit_unordered_writer() {
    let w = contract(vec![ev(vec![writes(0)], vec![], vec![], vec![])]);
    let p = plan(
        vec![
            unit(0, 0, vec![], vec![vec![]]),
            unit(1, 1, vec![], vec![vec![]]),
        ],
        vec![],
        vec![fact(0, 10)],
        vec![post(0, 0)],
    );
    assert_eq!(
        cause_of(run(&p, &vec![source(), w], 2)),
        "a unit not ordered before the source may write the exit fact's tiles"
    );
}

// ---------------------------------------------------------------- Linear cost
/// Unit 0 posts the fact; every later unit reads it and writes buffer 1 (one stream).
fn chain(n: usize) -> (PlanData, Vec<ContractData>) {
    let mut units = vec![unit(0, 0, vec![], vec![vec![]])];
    for _ in 1..n {
        units.push(unit(1, 0, vec![], vec![vec![post(0, 0)]]));
    }
    let r = contract(vec![ev(vec![writes(1)], vec![fact(0, 10)], vec![], vec![])]);
    (plan(units, vec![], vec![], vec![]), vec![source(), r])
}

/// The pass's steps on the chain of `n` units, if it passes.
fn steps_of(n: usize) -> Option<u64> {
    let (p, ks) = chain(n);
    let mut steps = 0u64;
    let a = collect_unit_writes(&p, &ks, &mut steps).ok()?;
    let lists = EventTiles::of_plan(&p, &ks, &mut steps)?;
    check_int_fact_sources(&p, &ks, &a, 1, &lists, &mut steps).ok()?;
    Some(steps)
}

#[test]
fn steps_grow_linearly_in_units() {
    let (Some(s1), Some(s2), Some(s3)) = (steps_of(10), steps_of(100), steps_of(1000)) else {
        panic!("every chain must pass");
    };
    // Steps per added unit, from 10 to 100 units and from 100 to 1,000 units, may differ by at most
    // 10%.
    let small = (s2 - s1) as f64 / 90.0;
    let large = (s3 - s2) as f64 / 900.0;
    assert!(small > 0.0);
    assert!(
        large <= small * 1.10,
        "steps per unit grew: {} -> {} ({} {} {})",
        small,
        large,
        s1,
        s2,
        s3
    );
}

/// The steps of a unit whose first event has a hundred facts and whose second has `n`.
fn steps_of_facts(n: usize) -> Option<u64> {
    let facts = |n: usize| vec![fact(0, 10); n];
    let r = contract(vec![
        ev(vec![writes(1)], facts(100), vec![], vec![]),
        ev(vec![writes(2)], facts(n), vec![], vec![]),
    ]);
    let srcs = vec![vec![post(0, 0); 100], vec![post(0, 0); n]];
    let units = vec![unit(0, 0, vec![], vec![vec![]]), unit(1, 0, vec![], srcs)];
    let (p, ks) = (plan(units, vec![], vec![], vec![]), vec![source(), r]);
    let mut steps = 0u64;
    let a = collect_unit_writes(&p, &ks, &mut steps).ok()?;
    let lists = EventTiles::of_plan(&p, &ks, &mut steps)?;
    check_int_fact_sources(&p, &ks, &a, 1, &lists, &mut steps).ok()?;
    Some(steps)
}

/// What an earlier event writes is listed once, and not for each fact of a later one.
#[test]
fn a_fact_does_not_list_the_earlier_events_anew() {
    let (Some(one), Some(hundred)) = (steps_of_facts(1), steps_of_facts(100)) else {
        panic!("the plan passes");
    };
    assert!(
        hundred <= 3 * one,
        "steps {one} with one fact, {hundred} with a hundred"
    );
}

// ---------------------------------------------------------------- check_reaching_src: every plan
// of a deployment
fn deployment(contracts: Vec<ContractData>, plans: Vec<PlanData>) -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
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
        contracts,
        plans,
    }
}

/// The refusal's cause and plan.
fn plan_cause_of(d: &DeploymentData) -> (&'static str, Option<u64>) {
    let mut steps = 0u64;
    match check_reaching_src(d, &Sequential, &mut steps) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            ..
        }) => (cause, site.plan),
        r => (cause_of(r), None),
    }
}

fn base_plan() -> PlanData {
    plan(base_units(), vec![], vec![], vec![])
}

#[test]
fn reach_src_base_passes() {
    let d = deployment(vec![source(), reader()], vec![base_plan(), base_plan()]);
    let mut steps = 0u64;
    assert!(check_reaching_src(&d, &Sequential, &mut steps).is_ok());
}

#[test]
fn reach_src_wait_on_later_unit() {
    let p = plan(
        vec![
            unit(0, 0, vec![1], vec![vec![]]),
            unit(1, 0, vec![], vec![vec![post(0, 0)]]),
        ],
        vec![],
        vec![],
        vec![],
    );
    let d = deployment(vec![source(), reader()], vec![base_plan(), p]);
    assert_eq!(
        plan_cause_of(&d),
        ("a unit waits for a later unit", Some(1))
    );
}

#[test]
fn reach_src_pass_refusal_names_plan() {
    let s = contract(vec![ev(vec![writes(1)], vec![], vec![fact(0, 11)], vec![])]);
    let d = deployment(
        vec![source(), reader(), s],
        vec![
            base_plan(),
            plan(
                vec![
                    unit(2, 0, vec![], vec![vec![]]),
                    unit(1, 0, vec![], vec![vec![post(0, 0)]]),
                ],
                vec![],
                vec![],
                vec![],
            ),
        ],
    );
    assert_eq!(
        plan_cause_of(&d),
        ("the fact's post source int_post is not this fact", Some(1))
    );
}

// ---------------------------------------------------------------- A list that one launch makes for
// several units
const TABLE_WRITTEN: &str = "a unit not ordered before the source may write the fact's tiles";
const ANOTHER_TABLE: &str = "the fact's post source int_post is not this fact";
const NO_LIST: &str = "the fact's entry source is not this fact";

/// `list[i] == table[i]`, one half of it, for `i < 4`: the list in buffer 3, the table in buffer
/// `table`. A unit that is given the list alone names the table by this fact (core `events_ask`).
fn made_from(table: u64) -> AssertData {
    let word = |b, k| {
        (
            k,
            WordData {
                buffer: BufferIx(b),
                index: dim(0),
                kind: WordKindData::U32,
            },
        )
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(4)],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0),
            words: vec![word(3, 1), word(table, -1)],
        },
    }
}

/// Unit 0 makes the list from table `made`; unit 1 writes buffer `between`; units 1 and 2 ask for
/// the list that was made from table 0, by `src`.
fn listed_once(made: u64, between: u64, src: &dyn Fn() -> SrcData) -> Result<(), Refusal> {
    let list = contract(vec![ev(
        vec![writes(3)],
        vec![],
        vec![made_from(made)],
        vec![],
    )]);
    let layer = |b| {
        contract(vec![ev(
            vec![writes(b)],
            vec![made_from(0)],
            vec![],
            vec![],
        )])
    };
    let units = vec![
        unit(0, 0, vec![], vec![vec![]]),
        unit(1, 0, vec![], vec![vec![src()]]),
        unit(2, 0, vec![], vec![vec![src()]]),
    ];
    run(
        &plan(units, vec![], vec![], vec![]),
        &vec![list, layer(between), layer(1)],
        1,
    )
}

/// **Two layers behind one list, the first one's own write between them**, pass. A table written
/// since, a list made from another table and a list that nobody made are each refused.
#[test]
fn a_list_made_once_stands_for_its_table() {
    let made = || post(0, 0);
    assert_eq!(cause_of(listed_once(0, 1, &made)), "<passed>");
    assert_eq!(cause_of(listed_once(0, 0, &made)), TABLE_WRITTEN);
    assert_eq!(cause_of(listed_once(0, 3, &made)), TABLE_WRITTEN);
    assert_eq!(cause_of(listed_once(2, 1, &made)), ANOTHER_TABLE);
    assert_eq!(cause_of(listed_once(0, 1, &|| SrcData::Entry(0))), NO_LIST);
}

// ---------------------------------------------------------------- The lists that a start makes
// once
/// An event that names a word outside its buffer has no lists, and it alone; whoever asks what it
/// touches is told so.
#[test]
fn an_event_that_cannot_be_listed_is_named_and_the_others_are_listed() {
    let mut outside = writes(1);
    outside.write_units[0].buffer = BufferIx(99);
    let ks = vec![
        source(),
        contract(vec![
            ev(vec![writes(1)], vec![], vec![], vec![]),
            ev(vec![outside], vec![], vec![], vec![0]),
            ev(vec![writes(2)], vec![], vec![], vec![1]),
        ]),
    ];
    let units = vec![
        unit(0, 0, vec![], vec![vec![]]),
        unit(1, 0, vec![], vec![vec![], vec![], vec![]]),
    ];
    let p = plan(units, vec![], vec![], vec![]);
    let lists = EventTiles::of_plan(&p, &ks, &mut 0).expect("the lists of the others");
    assert_eq!(lists.first_unlisted(), Some((1, 1)));
    let writes_of = |u, j| {
        lists
            .get((u, j), Ghost::assume_new(), Ghost::assume_new())
            .map(|a| a.writes.clone())
    };
    let of_the_source = writes_of(0, 0).expect("the source's lists");
    assert_eq!(of_the_source.len(), 1);
    assert_eq!(writes_of(1, 0), Some(of_the_source.clone()));
    assert_eq!(writes_of(1, 1), None);
    assert_ne!(writes_of(1, 2), Some(of_the_source));
    assert!(writes_of(1, 2).is_some());
}

/// The first plan that has no lists at all is named, on one thread and on several.
#[test]
fn a_plan_with_a_unit_of_no_contract_has_no_lists() {
    let good = plan(base_units(), vec![], vec![], vec![]);
    let mut bad = good.clone();
    bad.units[1].contract = ContractIx(7);
    let d: &'static DeploymentData = Box::leak(Box::new(deployment(
        vec![source(), reader()],
        vec![good.clone(), bad.clone(), good, bad],
    )));
    let refused = |r: Result<_, Refusal>| match r {
        Err(Refusal::Failed {
            rule, cause, site, ..
        }) => (rule, cause, site.plan),
        Err(e) => panic!("another refusal: {e:?}"),
        Ok(_) => panic!("a plan without lists passed"),
    };
    let first = (Rule::Conflicts, CAUSE_UNLISTED_PLAN, Some(1));
    assert_eq!(refused(list_events(d, &Sequential, &mut 0)), first);
    for most in [2, 6] {
        assert_eq!(refused(list_events(d, &Threaded { most }, &mut 0)), first);
    }
}

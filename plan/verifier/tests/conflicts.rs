//! The conflict check (`conflict_seal::check_plan_conflicts`, the half of rule `Conflicts` about
//! unordered events) passes plans whose clashing accesses are ordered, and refuses, by cause, every
//! unordered clash: between units, inside a kernel, on a table only an integer fact reads, and on a
//! page pool.
#![allow(
    clippy::expect_used,
    reason = "a helper of the tests stops where a test could not go on"
)]
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::bounds::CAUSE_NO_CONTRACT;
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::each_part::{CheckExecutor, Sequential, Threaded};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::conflict_seal::*;
use coral_plan_verifier::conflicts_ordered;
use coral_plan_ir::data::*;
use coral_plan_analysis::event_tiles::{list_events, EventTiles};
use coral_plan_analysis::order::Clash;
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx, UnitIx};
use coral_spec::model::value::WordKindData;

/// `check_conflicts` with the lists of `d`'s events made for it, as a start makes them.
fn check_conflicts<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> Result<(), Refusal> {
    let lists = list_events(d, hands, steps)?;
    conflicts_ordered::check_conflicts(d, &lists, hands, steps)
}

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// Eight floats of buffer `b`, from byte `at`.
fn view(b: u64, at: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(lin(at, vec![(4, VarData::Dim(0))])),
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(8, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// `own[i] >= 0` for the eight words of buffer `b`.
fn fact(b: u64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(b),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::U32,
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(8, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word)],
        },
    }
}

fn event(preds: &[u64], reads: &[u64], writes: &[u64], pre: &[u64], post: &[u64]) -> EventData {
    EventData {
        launches: vec![],
        preds: preds.to_vec(),
        reads: reads.iter().map(|b| view(*b, 0)).collect(),
        writes: writes.iter().map(|b| view(*b, 0)).collect(),
        int_pre: pre.iter().map(|b| fact(*b)).collect(),
        int_post: post.iter().map(|b| fact(*b)).collect(),
    }
}

/// A unit as (stream, waits, its contract's events).
type UnitSpec<'a> = (u64, &'a [u64], Vec<EventData>);

/// One unit a contract, from contract `first` on; four buffers of 32 bytes, a tile each (buffer `b`
/// is tile `b`).
fn plan_of(units: Vec<UnitSpec>, first: u64) -> (PlanData, Vec<ContractData>) {
    let buf = |first| BufferData {
        alloc: 0,
        first,
        count: 1,
    };
    let frame = FrameData {
        params: vec![],
        allocs: vec![AllocData {
            device: 0,
            tiles: (0..4).map(|_| lin(32, vec![])).collect(),
        }],
        buffers: (0..4).map(buf).collect(),
    };
    let bind = || BindingData {
        body_nodes: vec![],
        item_group: aff(lin(0, vec![])),
        item_index: aff(lin(0, vec![])),
        inputs: vec![],
        outputs: vec![],
    };
    let us = units
        .iter()
        .enumerate()
        .map(|(i, u)| UnitData {
            contract: ContractIx(first + i as u64),
            binding: bind(),
            stream: StreamIx(u.0),
            waits: u.1.iter().map(|w| UnitIx(*w)).collect(),
            int_srcs: vec![],
        })
        .collect();
    let cs = units
        .into_iter()
        .map(|u| ContractData {
            events: u.2,
            items: aff(lin(1, vec![])),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        })
        .collect();
    let p = PlanData {
        units: us,
        streams: 2,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    (p, cs)
}

/// The conflict check of `plan_of`, with only the first `keep` contracts listed. `None` passes; a
/// refusal gives its cause, unit and clash.
fn refusal_listing(
    units: Vec<UnitSpec>,
    keep: usize,
) -> Option<(&'static str, Option<u64>, Option<Clash>)> {
    let (p, mut cs) = plan_of(units, 0);
    let lists = EventTiles::of_plan(&p, &cs, &mut 0).expect("the lists of the events");
    cs.truncate(keep);
    check_plan_conflicts(&p, &cs, &lists, &mut 0)
        .err()
        .map(|e| (e.cause, e.unit, e.clash))
}

/// `refusal_listing`'s cause alone.
fn run_listing(units: Vec<UnitSpec>, keep: usize) -> Option<&'static str> {
    refusal_listing(units, keep).map(|r| r.0)
}

/// One unit a contract; four buffers of 32 bytes, a tile each. `None` passes, `Some(cause)`
/// refuses.
fn run(units: Vec<UnitSpec>) -> Option<&'static str> {
    run_listing(units, usize::MAX)
}

const KERNEL: &str =
    "two events of one kernel touch one tile, one of them writing it, and neither lists the other";

#[test]
fn ordered_plans_pass() {
    // A writer and its reader joined by a wait; two units on different buffers; a two-event kernel
    // in order.
    assert_eq!(
        run(vec![
            (0, &[], vec![event(&[], &[], &[0], &[], &[])]),
            (1, &[0], vec![event(&[], &[0], &[1], &[], &[])])
        ]),
        None
    );
    assert_eq!(
        run(vec![
            (0, &[], vec![event(&[], &[0], &[1], &[], &[])]),
            (1, &[], vec![event(&[], &[0], &[2], &[], &[])])
        ]),
        None
    );
    assert_eq!(
        run(vec![(
            0,
            &[],
            vec![
                event(&[], &[], &[0], &[], &[]),
                event(&[0], &[0], &[1], &[], &[])
            ]
        )]),
        None
    );
}

#[test]
fn unordered_units_that_clash_are_refused() {
    // No wait between a writer and its reader, and between two writers.
    assert_eq!(
        run(vec![
            (0, &[], vec![event(&[], &[], &[0], &[], &[])]),
            (1, &[], vec![event(&[], &[0], &[1], &[], &[])])
        ]),
        Some(UNORDERED_UNITS)
    );
    assert_eq!(
        run(vec![
            (0, &[], vec![event(&[], &[], &[0], &[], &[])]),
            (1, &[], vec![event(&[], &[], &[0], &[], &[])])
        ]),
        Some(UNORDERED_UNITS)
    );
}

/// What a unit may leave unordered: a write view's cell says how the stored element decodes, and no
/// byte moves through it. So `buffer_writers_ordered` speaks of the buffers an event loads or
/// stores (`event_accesses`), not of all it touches.
#[test]
fn a_write_views_cell_beside_its_store_needs_no_order() {
    let mut beside = event(&[], &[], &[1], &[], &[]);
    beside.writes[0].cells = view(0, 0).cells;
    assert_eq!(
        run(vec![
            (0, &[], vec![event(&[], &[], &[0], &[], &[])]),
            (1, &[], vec![beside])
        ]),
        None
    );
}

#[test]
fn an_unordered_clash_names_both_units_and_the_tile() {
    // Unit 2 reads tile 1, which unit 0 wrote, with no wait; unit 1 (between them, on tile 3) is
    // ordered before unit 2.
    let units = vec![
        (0, &[][..], vec![event(&[], &[], &[1], &[], &[])]),
        (1, &[][..], vec![event(&[], &[], &[3], &[], &[])]),
        (1, &[1][..], vec![event(&[], &[1], &[2], &[], &[])]),
    ];
    assert_eq!(
        refusal_listing(units, usize::MAX),
        Some((
            UNORDERED_UNITS,
            Some(2),
            Some(Clash {
                later: 2,
                earlier: 0,
                tile: 1
            })
        ))
    );
}

#[test]
fn a_table_only_a_fact_reads_is_protected() {
    // A table read only by an integer fact, before the launch (int_pre) and after it (int_post),
    // written by an unordered unit.
    assert_eq!(
        run(vec![
            (0, &[], vec![event(&[], &[], &[3], &[], &[])]),
            (1, &[], vec![event(&[], &[], &[1], &[3], &[])])
        ]),
        Some(UNORDERED_UNITS)
    );
    assert_eq!(
        run(vec![
            (0, &[], vec![event(&[], &[], &[3], &[], &[])]),
            (1, &[], vec![event(&[], &[], &[1], &[], &[3])])
        ]),
        Some(UNORDERED_UNITS)
    );
}

/// **A page table that is written on another queue while a unit goes by a list made from it.** Unit
/// 0 makes the list, buffer 3, from the table, buffer 0; the last unit is given the list alone, and
/// only the fact that it asks for names the table. No launch of that unit reads the table, and
/// nothing orders the two, so this check has to refuse the write; behind the unit it passes.
#[test]
fn a_table_written_beside_the_unit_that_goes_by_its_list_is_refused() {
    let tied = || {
        let AssertData::AllHold {
            rank,
            bounds,
            guards,
            mut conclusion,
        } = fact(3)
        else {
            unreachable!()
        };
        let AssertData::AllHold {
            conclusion: table, ..
        } = fact(0)
        else {
            unreachable!()
        };
        conclusion.words.extend(table.words);
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        }
    };
    let list = || {
        let mut e = event(&[], &[0], &[3], &[], &[]);
        e.int_post = vec![tied()];
        e
    };
    let layer = || {
        let mut e = event(&[], &[3], &[1], &[], &[]);
        e.int_pre = vec![tied()];
        e
    };
    let upload = || event(&[], &[], &[0], &[], &[]);
    let beside = vec![
        (0, &[][..], vec![list()]),
        (1, &[0][..], vec![upload()]),
        (0, &[0][..], vec![layer()]),
    ];
    assert_eq!(
        refusal_listing(beside, usize::MAX),
        Some((
            UNORDERED_UNITS,
            Some(2),
            Some(Clash {
                later: 2,
                earlier: 1,
                tile: 0
            })
        ))
    );
    let behind = vec![
        (0, &[][..], vec![list()]),
        (0, &[0][..], vec![layer()]),
        (1, &[0, 1][..], vec![upload()]),
    ];
    assert_eq!(refusal_listing(behind, usize::MAX), None);
}

/// A count that a kernel wrote stands in the facts of the unit that reads by it, and maybe in its
/// declared reads. A second writer of it on another stream, which counts anew for another layer, is
/// refused beside the read whether the read is declared or not, and passes once it waits for it.
#[test]
fn a_count_written_anew_beside_its_reader_is_refused() {
    let count = || event(&[], &[], &[3], &[], &[3]);
    for reads in [&[0][..], &[0, 3]] {
        let read = || event(&[], reads, &[1], &[3], &[]);
        assert_eq!(
            run(vec![
                (0, &[], vec![count()]),
                (0, &[], vec![read()]),
                (1, &[0], vec![count()])
            ]),
            Some(UNORDERED_UNITS)
        );
        assert_eq!(
            run(vec![
                (0, &[], vec![count()]),
                (0, &[], vec![read()]),
                (1, &[1], vec![count()])
            ]),
            None
        );
    }
}

#[test]
fn an_unordered_kernel_is_refused() {
    assert_eq!(
        run(vec![(
            0,
            &[],
            vec![
                event(&[], &[], &[0], &[], &[]),
                event(&[], &[0], &[1], &[], &[])
            ]
        )]),
        Some(KERNEL)
    );
}

#[test]
fn malformed_plans_are_refused() {
    let mut late = event(&[], &[], &[0], &[], &[]);
    late.writes[0] = view(0, 4);
    assert_eq!(
        run(vec![(0, &[], vec![late])]),
        Some("an event names a view, word or fact outside its buffer")
    );
    assert_eq!(
        run(vec![(0, &[1], vec![]), (1, &[], vec![])]),
        Some("a unit waits for a later unit")
    );
    assert_eq!(
        run(vec![(2, &[], vec![]), (0, &[], vec![])]),
        Some("a unit's stream is not below the plan's stream count")
    );
}

#[test]
fn a_unit_with_no_listed_contract_is_refused() {
    assert_eq!(
        run_listing(vec![(0, &[], vec![]), (1, &[], vec![])], 1),
        Some(CAUSE_NO_CONTRACT)
    );
}

/// Eight plans on threads, the second and the seventh with two unordered writers of one tile behind
/// their other units. One of the two has many more units, so its thread ends last. The refusal is
/// that of the second plan all the same, as it is when the plans are asked one behind the other.
#[test]
fn the_first_wrong_plan_is_named_however_the_threads_end() {
    for longer in [1, 6] {
        let mut d = no_plans();
        for q in 0..8 {
            let first = d.contracts.len() as u64;
            let mut units: Vec<UnitSpec> = (0..if q == longer { 600 } else { 2 })
                .map(|_| (0, &[][..], vec![event(&[], &[], &[3], &[], &[])]))
                .collect();
            if q == 1 || q == 6 {
                units.push((0, &[], vec![event(&[], &[], &[0], &[], &[])]));
                units.push((1, &[], vec![event(&[], &[], &[0], &[], &[])]));
            }
            let (p, cs) = plan_of(units, first);
            d.plans.push(p);
            d.contracts.extend(cs);
        }
        let d: &'static DeploymentData = Box::leak(Box::new(d));
        let one_by_one = check_conflicts(d, &Sequential, &mut 0);
        let Err(Refusal::Failed {
            rule, cause, site, ..
        }) = &one_by_one
        else {
            panic!("two plans are wrong")
        };
        assert_eq!(
            (*rule, *cause, site.plan),
            (Rule::Conflicts, UNORDERED_UNITS, Some(1))
        );
        for most in [2, 6, 16] {
            for _ in 0..8 {
                assert_eq!(check_conflicts(d, &Threaded { most }, &mut 0), one_by_one);
            }
        }
    }
}

/// A deployment with no plan and no contract.
fn no_plans() -> DeploymentData {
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
        contracts: vec![],
        plans: vec![],
    }
}

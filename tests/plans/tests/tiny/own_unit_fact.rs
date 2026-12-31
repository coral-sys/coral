//! `verify_plan`, whole, on a unit of two events whose second needs an integer fact that the first
//! leaves, as a fused expert unit has: it accepts the plan, and refuses it when the second event
//! does not list the first.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::tiny::model;
use coral_test_plans::tiny::paged::{build_paged, Linked};
use coral_test_plans::tiny::plan::DEVICE;
use coral_spec::model::value::WordKindData;

/// `constant + times * i`, `i` the first coordinate.
fn linear(constant: i64, times: i64) -> LinearData {
    let terms = if times == 0 {
        vec![]
    } else {
        vec![(times, VarData::Dim(0))]
    };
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

/// The four words of buffer `b`, read or written.
fn list(b: u64, written: bool) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: plain(linear(0, 4)),
        width: 4,
    };
    let write_units = if written { vec![cell()] } else { vec![] };
    ViewData {
        rank: 1,
        bounds: vec![linear(4, 0)],
        guards: vec![],
        cells: vec![cell()],
        write_units,
        codec: 0,
        lane: linear(0, 0),
    }
}

/// `list[i] >= 0` for the four words of buffer `b`.
fn bounded(b: u64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(b),
        index: linear(0, 1),
        kind: WordKindData::U32,
    };
    let conclusion = AffineData {
        linear: linear(0, 0),
        words: vec![(1, word)],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(4, 0)],
        guards: vec![],
        conclusion,
    }
}

/// The unit of the first plan that is changed. Not every unit can be: rule `Bindings` looks for the
/// facts that some units need in the unit's first event, where the added event stands.
const UNIT: usize = 4;

/// Unit `UNIT` gets an event before its kernel: it writes a list to a new buffer and bounds its
/// words. The kernel reads the list, needs the bound, and lists `preds`.
fn two_events(preds: Vec<u64>) -> DeploymentData {
    let mut d = build_paged().expect("plans").deployment;
    let p = &mut d.plans[0];
    let u = &mut p.units[UNIT];
    let mut k = d.contracts[u.contract.0 as usize].clone();
    let (alloc, b) = (p.frame.allocs.len() as u64, p.frame.buffers.len() as u64);
    p.frame.allocs.push(AllocData {
        device: DEVICE,
        tiles: vec![linear(256, 0)],
    });
    p.frame.buffers.push(BufferData {
        alloc,
        first: 0,
        count: 1,
    });
    let pointer = ArgData::Ptr {
        buffer: BufferIx(b),
        offset: plain(linear(0, 0)),
    };
    let own = &mut k.events[0];
    let launch = LaunchData {
        args: vec![pointer.clone()],
        ..own.launches[0].clone()
    };
    own.preds = preds;
    own.reads.push(list(b, false));
    own.launches[0].args.push(pointer);
    own.int_pre.push(bounded(b));
    let first = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![],
        writes: vec![list(b, true)],
        int_pre: vec![],
        int_post: vec![bounded(b)],
    };
    k.events.insert(0, first);
    u.contract = ContractIx(d.contracts.len() as u64);
    u.int_srcs[0].srcs.push(SrcData::Post {
        unit: UNIT as u64,
        event: 0,
        index: 0,
    });
    u.int_srcs.insert(0, EventFactSourcesData { srcs: vec![] });
    d.contracts.push(k);
    d
}

fn refusal(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<Linked>(&model_of(model().expect("model").data), d).err()
}

#[test]
fn a_fact_from_the_units_first_event_is_accepted() {
    assert_eq!(refusal(&two_events(vec![0])), None);
}

/// Rule `Conflicts`, which runs before `ReachingDefs`, sees the same fault first: the list is
/// written and read unordered.
#[test]
fn the_same_unit_without_the_order_is_refused() {
    let refused = refusal(&two_events(vec![]));
    assert!(
        matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::Conflicts,
                ..
            })
        ),
        "{refused:?}"
    );
}

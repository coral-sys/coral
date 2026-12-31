//! What a half may not be: small contracts by hand, and what is wrong with them.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use super::super::roles::roles_of;
use super::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::ids::BufferIxWire;

const TABLE: u64 = 0;
const VALUE: u64 = 1;
const OTHER: u64 = 2;

fn linear(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn number(constant: i64) -> AffineData {
    AffineData {
        linear: linear(constant),
        words: vec![],
    }
}

fn view(b: u64) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![linear(1)],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(b),
            offset: number(0),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0),
    }
}

/// An event with `launches` launches, that waits for `preds`.
fn event(launches: u64, preds: &[u64], reads: &[u64], writes: &[u64]) -> EventData {
    let launch = |kernel| LaunchData {
        kernel,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    EventData {
        launches: (0..launches).map(launch).collect(),
        preds: preds.to_vec(),
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: writes.iter().map(|b| view(*b)).collect(),
        int_pre: vec![],
        int_post: vec![],
    }
}

fn contract(events: Vec<EventData>) -> ContractData {
    let output = OutputData {
        view: view(VALUE),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    ContractData {
        events,
        items: number(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![output],
    }
}

/// Two first events make the table, and two later ones read it: the last waits for the first of all
/// and for the one before it.
fn whole() -> ContractData {
    contract(vec![
        event(1, &[], &[], &[TABLE]),
        event(2, &[0], &[TABLE], &[TABLE]),
        event(1, &[1], &[TABLE], &[VALUE]),
        event(1, &[0, 2], &[TABLE], &[VALUE]),
    ])
}

fn cut_at(n: usize, first: usize, rest: usize) -> Option<(ContractData, ContractData)> {
    let some = |n| contract((0..n).map(|_| event(0, &[9], &[], &[OTHER])).collect());
    halves_of(whole(), n, some(first), some(rest)).map(|(_, a, b)| (a, b))
}

/// **An event of the rest waits for the ones of its own half, by their places there**, and nothing
/// that the proposal says of an event but its facts is taken.
#[test]
fn a_later_event_waits_by_its_new_place() {
    let (first, rest) = cut_at(2, 2, 2).expect("a cut");
    let waits = |c: &ContractData| c.events.iter().map(|e| e.preds.clone()).collect::<Vec<_>>();
    assert_eq!(waits(&first), [vec![], vec![0]]);
    assert_eq!(waits(&rest), [vec![], vec![0]]);
    let launches = |c: &ContractData| c.events.iter().map(|e| e.launches.len()).sum::<usize>();
    assert_eq!((launches(&first), launches(&rest)), (3, 2));
    assert!(first.outputs.is_empty() && rest.outputs.len() == 1);
}

/// **Planted: a proposal with an event too few, too many, or cut at another place, and one without
/// a side.**
#[test]
fn a_proposal_of_another_cut_is_refused() {
    for (n, first, rest) in [(2, 1, 2), (2, 2, 3), (2, 1, 3), (0, 0, 4), (4, 4, 0)] {
        assert!(cut_at(n, first, rest).is_none(), "{n}: {first} and {rest}");
    }
}

/// **Each launch keeps its build**: they are shared out where the launches of the first half end,
/// not its events. Planted: fewer builds than launches.
#[test]
fn builds_are_shared_out_by_launches() {
    let (first, _) = cut_at(2, 2, 2).expect("a cut");
    let all = vec!["a", "b", "c", "d", "e"];
    let of = |alone| builds_of(&first.events, &all, alone).expect("the builds");
    assert_eq!((of(true), of(false)), (vec!["a", "b", "c"], vec!["d", "e"]));
    assert!(builds_of(&first.events, &vec!["a", "b"], true).is_none());
}

/// **A masked view that no launch reads stays with the rest**, and one that both halves read is in
/// both.
#[test]
fn a_masked_view_is_in_a_half() {
    let (first, rest) = cut_at(2, 2, 2).expect("a cut");
    let masked = |b: u64| ViewWire {
        rank: 1,
        bounds: vec![],
        guards: vec![],
        cells: vec![CellWire {
            buffer: BufferIxWire(b),
            offset: coral_plan_schema::contract_data::AffineWire {
                linear: coral_plan_schema::contract_data::LinearWire {
                    constant: 0,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![],
            },
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: coral_plan_schema::contract_data::LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
    };
    let all = vec![masked(TABLE), masked(OTHER)];
    let of = |alone| masked_of(all.clone(), &first, &rest, alone);
    assert_eq!((of(true), of(false)), (vec![masked(TABLE)], all.clone()));
}

/// **The table that a first launch makes is scratch no more.** Planted: it was none in the text; a
/// first launch writes a buffer of a value, or one without a name.
#[test]
fn what_a_first_launch_writes_is_scratch_no_more() {
    use BinaryUse::{Read, Scratch, Write};
    let (first, rest) = cut_at(2, 2, 2).expect("a cut");
    let text = vec![Scratch, Write, Scratch];
    let of = |alone| roles_of(&first, &rest, text.clone(), alone);
    assert_eq!(of(true), Some(vec![Write, Write, Scratch]));
    assert_eq!(of(false), Some(vec![Read, Write, Scratch]));
    assert_eq!(
        roles_of(&first, &rest, vec![Read, Write, Scratch], false),
        None
    );
    assert_eq!(roles_of(&first, &rest, vec![], false), None);
    let mut odd = first.clone();
    odd.events[0].writes.push(view(VALUE));
    assert_eq!(roles_of(&odd, &rest, vec![Scratch; 3], false), None);
    let mut over = rest.clone();
    over.events[0].writes.push(view(TABLE));
    assert_eq!(
        roles_of(&first, &over, text, false),
        Some(vec![BinaryUse::Both, Write, Scratch])
    );
}

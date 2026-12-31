//! `start_facts`: which facts of a unit's later events hold where the unit starts. Those of an
//! event that is the first on its cards; none of an event on a card that an event before it may
//! touch, be it by a launch or as a copy's peer.
use coral_plan_analysis::start_facts::later_facts;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData;

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The first word of buffer `b` is 0 or more.
fn fact(b: u64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(b),
        index: lin(0),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0),
            words: vec![(1, word)],
        },
    }
}

/// A launch on card `device`; a copy, if it names a peer.
fn on(device: u64, peer: Option<u64>) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    }
}

/// An event with these launches that asks a fact of each of the buffers `asks`.
fn event(launches: Vec<LaunchData>, asks: &[u64]) -> EventData {
    EventData {
        launches,
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: asks.iter().map(|b| fact(*b)).collect(),
        int_post: vec![],
    }
}

/// The buffers that the listed facts of a unit with these events speak of; the greatest number for
/// a fact of another form.
fn listed(events: Vec<EventData>) -> Vec<u64> {
    let k = ContractData {
        events,
        items: AffineData {
            linear: lin(0),
            words: vec![],
        },
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    later_facts(&k, &mut 0)
        .iter()
        .map(|a| match a {
            AssertData::AllHold { conclusion, .. } => conclusion.words[0].1.buffer.0,
            _ => u64::MAX,
        })
        .collect()
}

#[test]
fn a_unit_of_one_event_has_none() {
    assert_eq!(listed(vec![event(vec![on(0, None)], &[1, 2])]), vec![]);
}

#[test]
fn each_card_brings_its_own_facts() {
    let four = (0..4)
        .map(|c| event(vec![on(c, None)], &[10 * c, 10 * c + 1]))
        .collect();
    assert_eq!(listed(four), vec![10, 11, 20, 21, 30, 31]);
}

#[test]
fn a_card_that_an_event_before_may_touch_brings_none() {
    // Card 1's second event may ask what its first one made true.
    let again = |last| {
        listed(vec![
            event(vec![on(0, None)], &[0]),
            event(vec![on(1, None)], &[1]),
            event(vec![on(last, None)], &[2]),
        ])
    };
    assert_eq!(again(1), vec![1]);
    assert_eq!(again(0), vec![1]);
    assert_eq!(again(2), vec![1, 2]);
    // One of a call's several cards is enough.
    let all = vec![
        event(vec![on(0, None)], &[0]),
        event(vec![on(1, None), on(0, None)], &[1]),
    ];
    assert_eq!(listed(all), vec![]);
}

#[test]
fn copies_that_meet_at_the_host_bring_none() {
    // The first may have written on the host what the second speaks of.
    let copies = |hosts: (u64, u64)| {
        listed(vec![
            event(vec![on(0, Some(hosts.0))], &[0]),
            event(vec![on(1, Some(hosts.1))], &[1]),
        ])
    };
    assert_eq!(copies((8, 8)), vec![]);
    assert_eq!(copies((8, 9)), vec![1]);
    // And a copy into a card counts as the card's own event.
    let into = vec![
        event(vec![on(0, Some(1))], &[0]),
        event(vec![on(1, None)], &[1]),
    ];
    assert_eq!(listed(into), vec![]);
}

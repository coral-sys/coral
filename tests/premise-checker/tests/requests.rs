//! The request premises on a small run: two clients of a token rule, the second reading the first
//! one's first page; each premise holds of it, and each planted failure is refused by the premise
//! it breaks and by no other.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test target: helpers fail the test loudly"
)]
use coral_collections::ragged::Ragged;
use coral_premise_checker::batches::{LaidBatch, LeafSeen, RecordSeen, RowSeen};
use coral_premise_checker::requests::{
    evaluate_requests, AcceptedSeen, ClientSeen, DeliveredSeen, LeafPlaces, RequestRun, StepSeen,
};
use std::collections::BTreeMap;

const INPUT: u64 = 10;
const PLACE: u64 = 11;
const OWN: u64 = 12;

fn word(x: u8) -> Vec<u8> {
    vec![x, 0, 0, 0]
}

/// One batched request: its request, the parent and position of its first step, its rows, and
/// whether the engine fed them.
type Part<'a> = (u64, Option<usize>, usize, &'a [u8], bool);

/// Adds a record of these rows.
fn record(run: &mut RequestRun, next: &mut usize, parts: &[Part]) {
    let (mut rows, mut steps, mut block) = (vec![], vec![], vec![]);
    for &(req, parent, at, words, fed) in parts {
        for (i, w) in words.iter().enumerate() {
            let parent = if i == 0 { parent } else { Some(*next - 1) };
            steps.push(StepSeen {
                number: *next,
                parent,
                req,
                position: at + i,
                fed: fed.then(|| word(*w)),
            });
            *next += 1;
            block.extend(word(*w));
        }
        let places: Ragged<u8> = (at..at + words.len())
            .map(|p| (p as i64).to_le_bytes().to_vec())
            .collect();
        rows.push(RowSeen {
            before: at as u64,
            steps: words.len(),
            leaves: vec![
                LeafSeen {
                    node: INPUT,
                    values: words.iter().map(|w| word(*w)).collect(),
                },
                LeafSeen {
                    node: PLACE,
                    values: places,
                },
                LeafSeen {
                    node: OWN,
                    values: words.iter().map(|_| vec![req as u8; 4]).collect(),
                },
            ],
            ..RowSeen::default()
        });
    }
    let laid = run.batches.len();
    let batch = LaidBatch {
        plan: 0,
        rows,
        block: block.clone(),
    };
    run.batches.push(batch.clone());
    run.accepted.push(AcceptedSeen { batch: laid, steps });
    run.records.push(RecordSeen {
        batch: Some(batch),
        uploads: Ragged::from_rows(&[&block]),
        laid: Some(laid),
        ..RecordSeen::default()
    });
}

fn given(req: u64, step: usize, x: u8) -> DeliveredSeen {
    // An output is a wider integer than a row.
    DeliveredSeen {
        req,
        step,
        bytes: [word(x), vec![0; 4]].concat(),
        finished: true,
    }
}

/// Request 1 sends 5, 6, 7; request 2 sends 5, 6, 9 and reads request 1's first two steps. Steps: 1
/// 2 3 are request 1's input, 4 the end of request 2's; 5 and 6 take in what each was given.
fn good() -> RequestRun {
    let client = |q: u8, rows: &[u8], got: &[u8]| ClientSeen {
        input: rows.iter().map(|w| word(*w)).collect(),
        settings: Some(vec![q; 4]),
        got: got
            .iter()
            .map(|x| [word(*x), vec![0; 4]].concat())
            .collect(),
    };
    let mut run = RequestRun {
        clients: BTreeMap::from([
            (1, client(1, &[5, 6, 7], &[20, 21])),
            (2, client(2, &[5, 6, 9], &[30, 31])),
        ]),
        leaves: LeafPlaces {
            input: INPUT,
            place: Some(PLACE),
            request: Some(OWN),
            in_block: BTreeMap::from([(0, 0)]),
            input_first: true,
        },
        delivered: vec![
            given(1, 3, 20),
            given(2, 4, 30),
            given(1, 5, 21),
            given(2, 6, 31),
        ],
        ..RequestRun::default()
    };
    let mut next = 1;
    record(&mut run, &mut next, &[(1, None, 0, &[5, 6, 7], false)]);
    record(&mut run, &mut next, &[(2, Some(2), 2, &[9], false)]);
    record(
        &mut run,
        &mut next,
        &[(1, Some(3), 3, &[20], true), (2, Some(4), 3, &[30], true)],
    );
    run
}

fn failed(change: impl FnOnce(&mut RequestRun)) -> Vec<&'static str> {
    let mut run = good();
    change(&mut run);
    evaluate_requests(&run)
        .into_iter()
        .filter(|(_, r)| r.is_err())
        .map(|(n, _)| n)
        .collect()
}

#[test]
fn a_run_with_a_shared_page_meets_every_request_premise() {
    assert_eq!(failed(|_| {}), [""; 0]);
    let n = good().seen();
    assert_eq!(
        (
            n.requests,
            n.client,
            n.fed,
            n.bare,
            n.shared,
            n.delivered,
            n.short
        ),
        (2, 4, 2, 0, 2, 4, 0)
    );
}

/// The value handed over for one step's leaf, changed.
fn leaf(run: &mut RequestRun, batch: usize, row: usize, node: u64, to: Vec<u8>) {
    let l = run.batches[batch].rows[row]
        .leaves
        .iter_mut()
        .find(|l| l.node == node)
        .expect("the leaf");
    l.values = std::iter::once(&to[..])
        .chain(l.values.iter().skip(1))
        .collect();
}

#[test]
fn another_row_than_the_client_s_breaks_run_agrees() {
    assert_eq!(
        failed(|r| leaf(r, 1, 0, INPUT, word(8))),
        ["run_matches_log_inputs"]
    );
}

#[test]
fn a_fed_row_that_was_not_given_breaks_fed_at_input() {
    // Both the table and the batch say 22: the client was given 20.
    let other = |r: &mut RequestRun| {
        r.accepted[2].steps[0].fed = Some(word(22));
        leaf(r, 2, 0, INPUT, word(22));
        let x = &mut r.records[2];
        let block = [&word(22)[..], &x.uploads.row(0)[4..]].concat();
        x.uploads = Ragged::from_rows(&[&block]);
        x.batch.as_mut().expect("a batch").block = block;
    };
    assert_eq!(failed(other), ["fed_at_input"]);
}

#[test]
fn other_bytes_uploaded_than_the_rows_break_arrivals_hold() {
    let swapped = |r: &mut RequestRun| {
        let x = &mut r.records[2];
        let block = &mut x.batch.as_mut().expect("a batch").block;
        block.rotate_left(4);
        x.uploads = Ragged::from_rows(&[block]);
    };
    assert_eq!(failed(swapped), ["arrivals_hold"]);
}

#[test]
fn a_wrong_position_or_another_request_s_settings_break_leaves_ok() {
    assert_eq!(
        failed(|r| leaf(r, 1, 0, PLACE, 3i64.to_le_bytes().to_vec())),
        ["leaves_ok"]
    );
    assert_eq!(failed(|r| leaf(r, 2, 0, OWN, vec![2; 4])), ["leaves_ok"]);
}

#[test]
fn a_chain_through_another_request_s_row_breaks_request_map_ok() {
    // The two rows that request 2 goes on from are not both its own input's.
    let other = |r: &mut RequestRun| {
        r.clients.get_mut(&2).expect("client 2").input = [5, 4, 9].map(word).iter().collect()
    };
    assert_eq!(failed(other), ["request_map_ok"]);
    // Request 2 goes on from what request 1 was given.
    let after = |r: &mut RequestRun| r.accepted[2].steps[1].parent = Some(3);
    assert!(failed(after).contains(&"request_map_ok"));
}

#[test]
fn an_output_given_to_another_request_breaks_steps_owned() {
    let crossed = |r: &mut RequestRun| {
        (r.delivered[2].step, r.delivered[3].step) = (6, 5);
    };
    assert_eq!(failed(crossed), ["steps_owned"]);
    // The clients' streams were crossed: each request's outputs are its own steps', and its client
    // got the other's.
    let streams = |r: &mut RequestRun| {
        let one = r.clients[&1].got.clone();
        let two = std::mem::replace(&mut r.clients.get_mut(&2).expect("client 2").got, one);
        r.clients.get_mut(&1).expect("client 1").got = two;
    };
    assert_eq!(failed(streams), ["steps_owned"]);
}

#[test]
fn a_rule_that_streams_its_last_output_gives_that_one() {
    let last = |r: &mut RequestRun| {
        r.streams_last = true;
        r.clients
            .values_mut()
            .for_each(|c| c.got = c.got.iter().skip(1).collect());
    };
    assert_eq!(failed(last), [""; 0]);
    // The client got the first output in place of the last.
    let first = |r: &mut RequestRun| {
        r.streams_last = true;
        r.clients
            .values_mut()
            .for_each(|c| c.got = c.got.iter().take(1).collect());
    };
    assert_eq!(failed(first), ["steps_owned"]);
}

#[test]
fn an_output_given_before_its_record_finished_breaks_delivered_upto() {
    assert_eq!(
        failed(|r| r.delivered[1].finished = false),
        ["delivered_upto"]
    );
}

//! The mirrors: each core definition is the one copied (its digest), and each copy holds on a run
//! that meets it and fails on one that breaks exactly its clause.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test target: helpers fail the test loudly"
)]
use coral_premise_checker::batches::BATCH_MIRRORS;
use coral_premise_checker::mirrors::{
    evaluate, seen_upto_count, CopyCall, Digest, GraphEvent, LaunchCall, NamedFrame, PackedFrame,
    PremiseRun, RecordCalls, ReplayCall, Report, SeenDone, SlotUse, UploadCall, MIRRORS,
};
use coral_premise_checker::requests::REQUEST_MIRRORS;
use coral_premise_checker::works::WORK_MIRRORS;
use coral_premise_checker::recording::{CallSpan, Occurrence};
use coral_premise_checker::run::{LogEntry, Logs, LaneOrder};
use std::collections::BTreeMap;

/// The core files the mirrors copy from, read at compile time.
fn core_file(file: &str) -> &'static str {
    match file {
        "core/spec/src/execution/run/submit.rs" => {
            include_str!("../../../core/spec/src/execution/run/submit.rs")
        }
        "core/theorems/src/execution/run.rs" => {
            include_str!("../../../core/theorems/src/execution/run.rs")
        }
        "core/spec/src/execution/run.rs" => include_str!("../../../core/spec/src/execution/run.rs"),
        "core/spec/src/execution/run/submit/slots.rs" => {
            include_str!("../../../core/spec/src/execution/run/submit/slots.rs")
        }
        "core/spec/src/execution/plan_verifier.rs" => {
            include_str!("../../../core/spec/src/execution/plan_verifier.rs")
        }
        "plan/devices/src/host_static/uses/one_writer.rs" => {
            include_str!("../../../plan/devices/src/host_static/uses/one_writer.rs")
        }
        "runtime/runner/src/runner/record/edges_logged.rs" => {
            include_str!("../../../runtime/runner/src/runner/record/edges_logged.rs")
        }
        "runtime/runner/src/runner/record/replayed.rs" => {
            include_str!("../../../runtime/runner/src/runner/record/replayed.rs")
        }
        "runtime/execution/src/session/records_seen.rs" => {
            include_str!("../../../runtime/execution/src/session/records_seen.rs")
        }
        "runtime/execution/src/session/step_records.rs" => {
            include_str!("../../../runtime/execution/src/session/step_records.rs")
        }
        "runtime/session-tables/src/lineage/requests.rs" => {
            include_str!("../../../runtime/session-tables/src/lineage/requests.rs")
        }
        "runtime/execution/src/session/fed_ingress.rs" => {
            include_str!("../../../runtime/execution/src/session/fed_ingress.rs")
        }
        "runtime/plugin/src/plugin/request_map.rs" => {
            include_str!("../../../runtime/plugin/src/plugin/request_map.rs")
        }
        "runtime/plugin/src/plugin/step_rule.rs" => {
            include_str!("../../../runtime/plugin/src/plugin/step_rule.rs")
        }
        "runtime/execution/src/session/premises.rs" => {
            include_str!("../../../runtime/execution/src/session/premises.rs")
        }
        "runtime/runner/src/runner/record/logged_all.rs" => {
            include_str!("../../../runtime/runner/src/runner/record/logged_all.rs")
        }
        "runtime/runner/src/runner/record/listed/one_owner.rs" => {
            include_str!("../../../runtime/runner/src/runner/record/listed/one_owner.rs")
        }
        "runtime/execution/src/session/sources.rs" => {
            include_str!("../../../runtime/execution/src/session/sources.rs")
        }
        "runtime/execution/src/session/names.rs" => {
            include_str!("../../../runtime/execution/src/session/names.rs")
        }
        _ => panic!("{file}: add it to core_file"),
    }
}

/// The text of `name`'s definition in `file`: from `pub open spec fn name` to the first line that
/// is `}`.
fn definition(file: &str, name: &str) -> String {
    let lines: Vec<&str> = core_file(file).lines().collect();
    let start = lines
        .iter()
        .position(|l| {
            ["pub open spec fn ", "pub closed spec fn ", "pub spec fn "]
                .iter()
                .any(|p| {
                    l.starts_with(&format!("{p}{name}(")) || l.starts_with(&format!("{p}{name}<"))
                })
        })
        .unwrap_or_else(|| panic!("{name} in {file}"));
    let end = start
        + lines[start..]
            .iter()
            .position(|l| *l == "}")
            .expect("its closing brace");
    lines[start..=end].join("\n")
}

fn fnv(t: &str) -> u64 {
    t.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A changed core definition fails here: look at its copy again, then record the new digest. A
/// definition that is only in an open pull request has none yet.
#[test]
fn definitions_are_the_copied_ones() {
    let runs = MIRRORS.iter().map(|m| (m.name, m.file, m.digest));
    let works = WORK_MIRRORS.iter().map(|m| (m.name, m.file, m.digest));
    let batches = BATCH_MIRRORS.iter().map(|m| (m.name, m.file, m.digest));
    let requests = REQUEST_MIRRORS.iter().map(|m| (m.name, m.file, m.digest));
    for (name, file, digest) in runs.chain(works).chain(batches).chain(requests) {
        match digest {
            Digest::Main(want) => {
                let d = fnv(&definition(file, name));
                assert_eq!(
                    d, want,
                    "{name} in {file} changed (now {d:#x}); look at its copy"
                );
            }
            Digest::Pull(from) => println!("{name}: copied from {from}, no digest compared"),
        }
    }
}

fn at(k: u64, unit: u32) -> Occurrence {
    Occurrence { k, unit, local: 0 }
}

fn entry(a: Occurrence, stream: u32, waits: &[(Occurrence, u64)]) -> LogEntry {
    LogEntry {
        at: vec![a],
        stream,
        waits: waits.to_vec(),
        maybe: false,
        call: 0,
        staged: None,
    }
}

/// Device 1 (a GPU) runs units 0, 1, 2 of record 1 on stream 0, unit 2 waiting on unit 0's ticket;
/// device 0 is the host.
fn good() -> PremiseRun {
    let log = vec![
        entry(at(1, 0), 0, &[]),
        entry(at(1, 1), 0, &[]),
        entry(at(1, 2), 0, &[(at(1, 0), 1)]),
    ];
    PremiseRun {
        logs: Logs {
            logs: BTreeMap::from([(1, log), (0, vec![])]),
            ..Logs::default()
        },
        hosts: vec![0],
        given: vec![CallSpan {
            device: 1,
            base: 0x1_0000,
            len: 0x1000,
        }],
        // A device buffer at the allocation's start and one 256 bytes in; a host buffer anywhere.
        frames: vec![PackedFrame {
            bases: vec![(0, 1, 0x1_0000), (1, 1, 0x1_0100), (2, 0, 0x7)],
        }],
        // An upload from a slot (call 0, ticket 1), its completion seen (call 1), the slot uploaded
        // again (call 2); a read-back into another slot (call 3).
        host_uses: vec![
            use_of(0, 0x1000, false),
            use_of(2, 0x1000, false),
            use_of(3, 0x2000, false),
        ],
        seen_done: vec![SeenDone {
            device: 1,
            seen: 1,
            of: (0, 0),
        }],
        records: vec![],
        streams: vec![],
        waited: vec![],
        saws: vec![],
        uploads: vec![],
        replays: vec![],
        launches: vec![],
        copies: vec![],
        cut: None,
        read_elsewhere: false,
        copies_one_way: false,
    }
}

fn use_of(call: usize, base: u64, writes: bool) -> SlotUse {
    SlotUse {
        device: 1,
        call,
        stream: 0,
        span: CallSpan {
            device: 0,
            base,
            len: 64,
        },
        writes,
    }
}

/// Premise `name` fails on `r`, and for the reason that `says` names.
fn fails(r: &PremiseRun, name: &str, says: &str) {
    let failed = evaluate(r).failed;
    let why = failed
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, why)| why.as_str());
    assert!(
        why.is_some_and(|w| w.contains(says)),
        "{name} should say {says:?}: {failed:?}"
    );
}

fn verdict(r: &PremiseRun, name: &str) -> bool {
    evaluate(r).held.contains(&name)
}

#[test]
fn every_mirror_holds_on_a_run_that_meets_it() {
    let report = evaluate(&good());
    assert_eq!(report.failed, vec![]);
    println!("{}", report.line());
}

#[test]
fn an_occurrence_logged_twice_breaks_at_most_once() {
    let mut r = good();
    let log = r.logs.logs.get_mut(&1).expect("device 1");
    log.push(entry(at(1, 1), 1, &[]));
    fails(&r, "submissions_at_most_once", "at entries 1 and 3");
}

#[test]
fn a_log_going_back_breaks_logs_ordered() {
    let mut r = good();
    r.logs.logs.get_mut(&1).expect("device 1").swap(0, 1);
    fails(&r, "logs_ordered", "device 1: entry 0 Occ");
}

#[test]
fn a_wait_on_a_later_part_breaks_fences_forward() {
    let mut r = good();
    r.logs.logs.get_mut(&1).expect("device 1")[0]
        .waits
        .push((at(1, 2), 1));
    fails(&r, "fences_forward", "device wait Occ");
}

#[test]
fn a_device_wait_on_a_host_part_breaks_waits_named() {
    let mut r = good();
    r.logs.logs.insert(0, vec![entry(at(1, 3), 0, &[])]);
    r.logs
        .logs
        .get_mut(&1)
        .expect("device 1")
        .push(entry(at(1, 4), 0, &[(at(1, 3), 0)]));
    fails(&r, "waits_named", "waits on the device for host row 0");
}

#[test]
fn a_wait_on_an_unlogged_part_breaks_waits_named() {
    let mut r = good();
    r.logs.logs.get_mut(&1).expect("device 1")[2].waits = vec![(at(1, 9), 1)];
    fails(&r, "waits_named", "of device 1, not logged");
}

#[test]
fn a_device_base_off_by_128_breaks_buffers_given() {
    let mut r = good();
    r.frames[0].bases[1].2 += 128;
    fails(
        &r,
        "buffers_aligned_in_allocations",
        "buffer 1 on device 1 at 0x10180, not 256-aligned",
    );
}

#[test]
fn a_device_base_past_its_allocation_breaks_buffers_given() {
    let mut r = good();
    r.frames[0].bases[1].2 = 0x1_1000;
    fails(
        &r,
        "buffers_aligned_in_allocations",
        "buffer 1 on device 1 at 0x11000, in no allocation given",
    );
}

#[test]
fn a_slot_uploaded_again_before_its_completion_was_seen_breaks_slots_kept() {
    let mut r = good();
    r.seen_done.clear();
    fails(
        &r,
        "slots_kept",
        "call 2 is an upload from host bytes 0x1000+64 that call 0",
    );
}

#[test]
fn a_read_back_into_an_uploaded_slot_before_its_completion_breaks_slots_kept() {
    let mut r = good();
    // The slot's second upload goes: it would break the premise first.
    r.host_uses = vec![use_of(0, 0x1000, false), use_of(3, 0x1020, true)];
    // The upload's completion is seen only after the read-back was submitted.
    r.seen_done = vec![SeenDone {
        device: 1,
        seen: 5,
        of: (0, 0),
    }];
    fails(
        &r,
        "slots_kept",
        "call 3 is a read-back into host bytes 0x1020+64 that call 0",
    );
}

#[test]
fn a_later_completion_on_the_stream_stands_in_for_the_uploads_own() {
    let mut r = good();
    // Seen: the completion of call 1 on stream 0, after the upload (call 0) on that stream.
    r.seen_done = vec![SeenDone {
        device: 1,
        seen: 1,
        of: (1, 0),
    }];
    assert!(verdict(&r, "slots_kept"));
    // On another stream it does not.
    r.seen_done = vec![SeenDone {
        device: 1,
        seen: 1,
        of: (1, 1),
    }];
    fails(
        &r,
        "slots_kept",
        "call 2 is an upload from host bytes 0x1000+64 that call 0",
    );
}

#[test]
fn two_read_backs_into_one_slot_are_not_slots_kept_business() {
    let mut r = good();
    r.host_uses = vec![use_of(0, 0x1000, true), use_of(2, 0x1000, true)];
    r.seen_done.clear();
    assert!(verdict(&r, "slots_kept"));
}

/// Two records on one device: record 0 is call 0 (an upload from a slot on stream 0), record 1 is
/// call 2 (a read-back into the same slot on stream 1).
fn two_streams() -> PremiseRun {
    let mut r = good();
    r.host_uses = vec![
        use_of(0, 0x1000, false),
        SlotUse {
            stream: 1,
            ..use_of(2, 0x1000, true)
        },
    ];
    r.seen_done = vec![];
    r.records = vec![
        RecordCalls {
            device: 1,
            plan: 0,
            calls: (0, 2),
        },
        RecordCalls {
            device: 1,
            plan: 0,
            calls: (2, 3),
        },
    ];
    r.streams = vec![(1, 0, 0), (1, 2, 1)];
    r
}

#[test]
fn a_read_back_on_another_stream_with_nothing_between_breaks_host_buffers_ordered() {
    fails(
        &two_streams(),
        "host_buffers_ordered",
        "call 2 (stream 1) and call 0 (stream 0, an earlier record)",
    );
}

/// The record that the recording ends inside is a record of its own: its uses are after the whole
/// ones'.
#[test]
fn the_record_cut_short_is_judged_too() {
    let mut r = two_streams();
    r.records.pop();
    r.records[0].calls.1 = 3;
    assert!(verdict(&r, "host_buffers_ordered"), "one record");
    r.cut = Some((1, 2));
    fails(
        &r,
        "host_buffers_ordered",
        "call 2 (stream 1) and call 0 (stream 0, an earlier record)",
    );
    // Two read-backs of the record cut short into one slot.
    r.host_uses = vec![
        use_of(0, 0x2000, true),
        use_of(2, 0x1000, true),
        use_of(3, 0x1000, true),
    ];
    fails(
        &r,
        "host_buffer_one_writer",
        "record 1: read-backs at calls 2 and 3 both write",
    );
}

#[test]
fn a_copy_outside_every_allocation_breaks_buffers_given() {
    let mut r = good();
    let at = CallSpan {
        device: 1,
        base: 0x1_0fe0,
        len: 64,
    };
    r.copies = vec![CopyCall {
        device: 1,
        call: 5,
        at,
        record: None,
        buffer: None,
    }];
    fails(
        &r,
        "buffers_aligned_in_allocations",
        "the copy at call 5 is at 0x10fe0+64 on device 1, in no allocation given",
    );
}

#[test]
fn a_wait_or_a_seen_completion_orders_two_records_host_bytes() {
    let mut r = two_streams();
    r.waited = vec![(1, (2, 1), (0, 0))];
    assert!(verdict(&r, "host_buffers_ordered"));
    let mut r = two_streams();
    r.seen_done = vec![SeenDone {
        device: 1,
        seen: 1,
        of: (0, 0),
    }];
    assert!(verdict(&r, "host_buffers_ordered"));
}

#[test]
fn two_uses_in_one_record_are_not_host_buffers_ordered_business() {
    let mut r = two_streams();
    r.records = vec![RecordCalls {
        device: 1,
        plan: 0,
        calls: (0, 3),
    }];
    assert!(verdict(&r, "host_buffers_ordered"));
}

#[test]
fn a_record_seen_complete_after_one_never_seen_breaks_records_complete() {
    let mut r = two_streams();
    // Stream 1's record 1 was seen complete; stream 0's record 0 never was.
    r.seen_done = vec![SeenDone {
        device: 1,
        seen: 3,
        of: (2, 1),
    }];
    r.waited = vec![(1, (2, 1), (0, 0))];
    fails(
        &r,
        "invocations_complete",
        "record 0 (plan 0) was never seen complete, and record 1 after it was",
    );
}

#[test]
fn two_read_backs_into_one_slot_in_one_record_break_host_buffer_one_writer() {
    let mut r = two_streams();
    r.host_uses[0].writes = true;
    r.records = vec![RecordCalls {
        device: 1,
        plan: 0,
        calls: (0, 3),
    }];
    fails(
        &r,
        "host_buffer_one_writer",
        "read-backs at calls 0 and 2 both write host bytes 0x1000+64",
    );
    // In two records they are another premise's business (host_buffers_ordered).
    let mut r = two_streams();
    r.host_uses[0].writes = true;
    assert!(verdict(&r, "host_buffer_one_writer"));
}

#[test]
fn a_read_back_into_an_upload_s_source_in_one_record_breaks_writes_miss() {
    let mut r = two_streams();
    r.records = vec![RecordCalls {
        device: 1,
        plan: 0,
        calls: (0, 3),
    }];
    fails(
        &r,
        "writes_disjoint_from_fact",
        "the upload and the read-back at calls 0 and 2 meet",
    );
    // In two records they are another premise's business too: it is asked of no record then, and
    // does not hold.
    let report = evaluate(&two_streams());
    assert!(
        report
            .failed
            .iter()
            .all(|f| f.0 != "writes_disjoint_from_fact")
            && !report.held.contains(&"writes_disjoint_from_fact")
    );
}

#[test]
fn staged_bytes_of_another_length_than_the_copy_break_uploads_staged() {
    let mut r = two_streams();
    r.uploads = vec![UploadCall {
        device: 1,
        call: 2,
        staged: 64,
        writes: 64,
    }];
    assert!(verdict(&r, "uploads_staged"));
    r.uploads[0].staged = 60;
    fails(
        &r,
        "uploads_staged",
        "60 staged bytes for a copy that writes 64",
    );
}

/// Two records of two launches each, as their plan lists them, each record with its own frame.
fn launched() -> PremiseRun {
    let one = |call: usize, record: u64, print: u64| LaunchCall {
        device: 1,
        call,
        record: Some(record),
        frame: record as usize,
        got: vec![(7, 1, print)],
        want: Some(vec![(7, 1, print)]),
        named: NamedFrame {
            places: vec![(0, 1, 0x1_0000)],
            values: vec![],
        },
        ..LaunchCall::default()
    };
    PremiseRun {
        launches: vec![one(0, 0, 5), one(1, 0, 6), one(2, 1, 5), one(3, 1, 6)],
        ..two_streams()
    }
}

#[test]
fn a_launch_that_is_not_the_plan_s_breaks_run_is_built() {
    assert!(verdict(&launched(), "run_is_built"));
    let mut r = launched();
    r.launches[3].got[0].2 = 5;
    fails(
        &r,
        "run_is_built",
        "record 1: the launch at call 3 was packed as [(7, 1, 5)]",
    );
    // A launch where the plan lists none, as in a record cut short that was given another plan's
    // event.
    let mut r = launched();
    r.launches[3].want = None;
    fails(&r, "run_is_built", "the plan's event lists None");
}

/// Record 1 of [`launched`] replayed: graph 1, captured by pack calls 10 and 11 from the launches
/// the plan lists.
fn replayed() -> PremiseRun {
    let mut r = launched();
    // The first record's completion was seen before the second used its slot.
    r.seen_done = vec![SeenDone {
        device: 1,
        seen: 1,
        of: (0, 0),
    }];
    let frame = NamedFrame {
        places: vec![(0, 1, 0x1_0000)],
        values: vec![],
    };
    let event = |packed, print| GraphEvent {
        packed,
        launches: vec![(7, 1, print)],
        frame: frame.clone(),
    };
    for (part, l) in r.launches[2..].iter_mut().enumerate() {
        (l.call, l.part, l.replay, l.named) = (2, part, true, frame.clone());
    }
    r.replays = vec![ReplayCall {
        device: 1,
        call: 2,
        graph: 1,
        packed: vec![10, 11],
        captured: Some(vec![event(10, 5), event(11, 6)]),
        want: Some([[(7, 1, 5)], [(7, 1, 6)]].into_iter().collect()),
    }];
    r
}

/// Why the replay rule refuses `r`: `replay_ok` and `replays_match` say the same.
fn refused(r: &PremiseRun) -> String {
    let failed = evaluate(r).failed;
    let why = |name: &str| {
        failed
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, why)| why.clone())
    };
    assert_eq!(why("replay_ok"), why("replays_match"));
    why("replay_ok").expect("the replay is refused")
}

#[test]
fn a_replay_of_the_plan_s_launches_holds() {
    let report = evaluate(&replayed());
    assert_eq!(report.failed, vec![]);
    assert!(["replay_ok", "replays_match", "run_is_built"]
        .iter()
        .all(|n| report.held.contains(n)));
    // What no call shows is named beside the verdict.
    assert!(report
        .not_evaluated
        .iter()
        .any(|(n, what)| *n == "replay_ok" && what.contains("the vendor's graph")));
}

#[test]
fn a_wrong_replay_is_refused_by_its_own_clause() {
    let with = |change: fn(&mut ReplayCall)| {
        let mut r = replayed();
        change(&mut r.replays[0]);
        refused(&r)
    };
    let events = |r: &mut ReplayCall, change: fn(&mut Vec<GraphEvent>)| {
        change(r.captured.as_mut().expect("captured"))
    };
    let none = with(|r| r.captured = None);
    assert_eq!(
        none,
        "device 1: call 2 replays graph 1, which no capture before it gave"
    );
    let another = with(|r| r.packed = vec![20, 21]);
    assert!(
        another
            .ends_with("with the events of pack calls [20, 21], and it was captured from [10, 11]"),
        "{another}"
    );
    let mut r = replayed();
    events(&mut r.replays[0], |e| e[1].launches[0].2 = 9);
    assert!(
        refused(&r).contains("whose event 1 is [(7, 1, 9)], and the plan lists [(7, 1, 6)] there")
    );
    let mut r = replayed();
    events(&mut r.replays[0], |e| _ = e.pop());
    r.replays[0].packed.pop();
    assert!(refused(&r).ends_with("which holds 1 events, and the plan lists 2 there"));
    let mut r = replayed();
    events(&mut r.replays[0], |e| e[1].frame.places[0].2 += 0x100);
    assert!(refused(&r).contains(
        "captured with two frames: buffer 0 is at 0x10000 on device 1 by 10 and at 0x10100"
    ));
}

/// Without a record no plan says what the launches should be: the rule is not evaluated, unless the
/// replay is wrong by itself.
#[test]
fn a_replay_in_no_record_is_not_evaluated() {
    let calls = PremiseRun {
        logs: Logs {
            order: LaneOrder::Calls,
            ..Logs::default()
        },
        ..PremiseRun::default()
    };
    for (name, mut r) in [("not cut", good()), ("numbered by the calls", calls)] {
        assert!(
            verdict(&r, "replay_ok"),
            "{name}: a run without a replay has none that is wrong"
        );
        r.replays = replayed().replays;
        r.replays[0].want = None;
        let report = evaluate(&r);
        for rule in ["replay_ok", "replays_match"] {
            assert!(
                report.skipped.iter().any(|(n, _)| *n == rule) && !report.held.contains(&rule),
                "{name}: {rule}"
            );
        }
        r.replays[0].captured = None;
        assert!(
            refused(&r).contains("which no capture before it gave"),
            "{name}"
        );
    }
}

/// A graph's buffers are where its record has them: another launch's, or a copy's with a host.
#[test]
fn a_graph_captured_at_another_place_than_its_record_s_breaks_run_is_built() {
    let built = |r: &PremiseRun| {
        let failed = evaluate(r).failed;
        assert!(
            failed.iter().all(|(n, _)| *n == "run_is_built"),
            "{failed:?}"
        );
        failed.first().map(|(_, why)| why.clone())
    };
    let mut r = replayed();
    let copy = |base| CopyCall {
        device: 1,
        call: 9,
        at: CallSpan {
            device: 1,
            base,
            len: 64,
        },
        record: Some(1),
        buffer: Some(0),
    };
    r.copies = vec![copy(0x1_0000)];
    assert_eq!(built(&r), None);
    r.copies = vec![copy(0x1_0200)];
    let why =
        "record 1 has two frames: buffer 0 is at 0x10200 on device 1 by 9 and at 0x10000 on device 1 by 2 (calls)";
    assert_eq!(built(&r).as_deref(), Some(why));
}

/// A premise says of how many records it was asked; one asked of none is an error by its name,
/// unless the run is one that has nothing of the kind.
#[test]
fn a_premise_asked_of_no_record_is_an_error() {
    let of = |r: &Report, name: &str| r.asked.iter().find(|a| a.0 == name).map(|a| a.1);
    let r = replayed();
    let report = evaluate(&r);
    assert_eq!(
        (
            of(&report, "replay_ok"),
            of(&report, "logs_ordered"),
            report.records
        ),
        (Some(1), Some(2), 2)
    );
    assert!(
        report.asked_line().contains("replay_ok 1 and not 1"),
        "{}",
        report.asked_line()
    );
    let none = |r: &PremiseRun| evaluate(r).asked_none;
    // No submission of it waits. That is right for work on one stream, and it has two.
    let waits = |r: &PremiseRun| {
        none(r)
            .iter()
            .find(|x| x.0 == "waits_named")
            .map(|x| x.1.is_some())
    };
    assert_eq!(waits(&r), Some(false));
    let mut one = replayed();
    one.streams.iter_mut().for_each(|s| s.2 = 0);
    assert_eq!(waits(&one), Some(true));
    // No read-back on this device: right only if the plans have another device read back.
    one.host_uses.iter_mut().for_each(|u| u.writes = false);
    let back = |r: &PremiseRun| {
        none(r)
            .iter()
            .filter(|x| x.1.is_some())
            .map(|x| x.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(back(&one), ["waits_named"]);
    // No record of it copies both ways: right if no plan of its records does.
    one.copies_one_way = true;
    assert_eq!(back(&one), ["waits_named", "writes_disjoint_from_fact"]);
    one.copies_one_way = false;
    one.read_elsewhere = true;
    assert_eq!(
        back(&one),
        [
            "waits_named",
            "host_buffers_ordered",
            "host_buffer_one_writer",
            "writes_disjoint_from_fact"
        ]
    );
    assert!(
        none(&launched())
            .iter()
            .any(|(n, why)| *n == "replay_ok" && why.is_some()),
        "no replay, none asked"
    );
    // The frames hidden: the two premises that read them hold, for nothing.
    let mut hidden = replayed();
    hidden
        .launches
        .iter_mut()
        .for_each(|l| l.named = NamedFrame::default());
    let report = evaluate(&hidden);
    assert!(
        ["buffers_aligned_in_allocations", "run_is_built"]
            .iter()
            .all(|n| !report.held.contains(n)),
        "asked nothing, held nothing"
    );
    assert!(report
        .failed
        .iter()
        .all(|f| f.0 != "buffers_aligned_in_allocations" && f.0 != "run_is_built"));
    let why = report.expect_asked().expect_err("asked of none");
    assert!(
        why.contains("the run's 2 records: ") && why.contains("buffers_aligned_in_allocations, "),
        "{why}"
    );
    assert!(why.contains("run_is_built"), "{why}");
    // Nothing seen complete, nothing seen: the premises about it say nothing.
    let mut unseen = replayed();
    (unseen.seen_done, unseen.saws) = (vec![], vec![(1, 9)]);
    let why = evaluate(&unseen).expect_asked().expect_err("asked of none");
    assert!(why.contains("invocations_complete, seen_upto"), "{why}");
    // A run without a record is no run to judge.
    assert!(evaluate(&good())
        .expect_asked()
        .is_err_and(|e| e.starts_with("the run has no whole record")));
}

#[test]
fn two_frames_in_one_record_break_run_is_built() {
    let mut r = launched();
    r.launches[1].frame = 1;
    fails(
        &r,
        "run_is_built",
        "record 0: the launches at calls 0 and 1 have two frames",
    );
}

/// Both records' completions were seen, and a saw call came after each.
fn saw_both() -> PremiseRun {
    let mut r = two_streams();
    r.seen_done = vec![
        SeenDone {
            device: 1,
            seen: 1,
            of: (0, 0),
        },
        SeenDone {
            device: 1,
            seen: 3,
            of: (2, 1),
        },
    ];
    r.saws = vec![(1, 1), (1, 3)];
    r
}

#[test]
fn a_record_the_session_saw_after_one_it_never_saw_breaks_seen_upto() {
    assert!(verdict(&saw_both(), "seen_upto"));
    assert_eq!(seen_upto_count(&saw_both()), 2);
    let mut r = saw_both();
    r.seen_done.remove(0);
    fails(
        &r,
        "seen_upto",
        "record 0 (plan 0) was never seen by the session, and record 1 after it was",
    );
    // Without a saw call the session saw no record: it is not evaluated, never held.
    let mut r = saw_both();
    r.saws.clear();
    assert!(
        evaluate(&r).skipped.iter().any(|(n, _)| *n == "seen_upto") && !verdict(&r, "seen_upto")
    );
    assert_eq!(seen_upto_count(&r), 0);
}

#[test]
fn logs_numbered_by_calls_leave_the_order_premises_not_evaluated() {
    let mut r = good();
    r.logs.order = LaneOrder::Calls;
    r.logs.logs.get_mut(&1).expect("device 1").swap(0, 1);
    let report = evaluate(&r);
    let skipped: Vec<&str> = report.skipped.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        skipped,
        [
            "submissions_at_most_once",
            "logs_ordered",
            "fences_forward",
            "host_buffers_ordered",
            "host_buffer_one_writer",
            "writes_disjoint_from_fact",
            "uploads_staged",
            "invocations_complete",
            "seen_upto",
            "run_is_built"
        ]
    );
    assert!(!report.held.contains(&"logs_ordered") && report.failed.is_empty());
}

#[test]
fn an_expected_failure_that_holds_is_an_error() {
    let report = evaluate(&good());
    assert!(report.expect_failing(&["logs_ordered"]).is_err());
    assert!(report.expect_failing(&[]).is_ok());
}

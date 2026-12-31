//! Two devices' runs of one session against each other: a record of two plans, a record packed with
//! two frames and a device that lacks records are refused; a record counts as seen only when every
//! device's part of it was.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test target: helpers fail the test loudly"
)]
use coral_premise_checker::judge::{join, JudgedRun};
use coral_premise_checker::matching::Matched;
use coral_premise_checker::mirrors::{LaunchCall, PremiseRun, RecordCalls, Report, SeenDone};
use coral_premise_checker::recording::{BackendCall, Ended, NamedParts, Recording, SubmitCall, Work};

/// A device's run: record `k` is one launch of plan `plans[k]`, seen complete and logged by a saw
/// call if `k < seen`.
fn device(device: u64, plans: &[usize], seen: usize) -> JudgedRun {
    let (mut recording, mut matched, mut run) = (
        Recording::default(),
        Matched::default(),
        PremiseRun::default(),
    );
    for (k, plan) in plans.iter().enumerate() {
        let at = 4 * k;
        // The frame has every device's buffers.
        recording.calls.push(BackendCall::Pack {
            bases: vec![(0, 1, 0x100 * k as u64), (1, 2, 0x100 * k as u64)],
            params: vec![(0, k as i64)],
            launches: vec![],
            names: NamedParts::default(),
            ok: true,
        });
        recording.calls.push(BackendCall::Submit(SubmitCall {
            at: vec![],
            stream: 0,
            work: Work::Launch { packed: at },
            waits: vec![],
            record: true,
            ticket: Some(k as u64),
            ended: Ended::Ok,
        }));
        recording.calls.push(BackendCall::HostWait {
            ticket: k as u64,
            done: true,
        });
        recording.calls.push(BackendCall::Saw);
        matched.records.push((*plan, at + 1, at + 5));
        run.records.push(RecordCalls {
            device,
            plan: *plan,
            calls: (at + 1, at + 5),
        });
        run.streams.push((device, at + 1, 0));
        run.launches.push(LaunchCall {
            device,
            call: at + 1,
            record: Some(k as u64),
            ..LaunchCall::default()
        });
        if k < seen {
            run.seen_done.push(SeenDone {
                device,
                seen: at + 2,
                of: (at + 1, 0),
            });
            run.saws.push((device, at + 3));
        }
    }
    JudgedRun {
        device,
        recording,
        matched,
        run,
        report: Report::default(),
        lines: vec![],
    }
}

#[test]
fn a_record_counts_as_seen_once_every_device_s_part_was() {
    let n = join(&[device(1, &[0, 1, 1], 3), device(2, &[0, 1, 1], 2)]).expect("one session");
    assert_eq!((n.records, n.seen, n.complete, n.frames), (3, 2, 2, 3));
}

#[test]
fn a_record_of_two_plans_is_refused() {
    let e = join(&[device(1, &[0, 1, 1], 3), device(2, &[0, 1, 2], 3)]).expect_err("two plans");
    assert_eq!(
        e,
        "record 2 is of plan 1 on device 1 and of plan 2 on device 2"
    );
}

#[test]
fn a_record_packed_with_two_frames_is_refused() {
    let mut other = device(2, &[0, 1, 1], 3);
    let Some(BackendCall::Pack { params, .. }) = other.recording.calls.get_mut(4) else {
        panic!("record 1's pack")
    };
    params[0].1 = 7;
    let e = join(&[device(1, &[0, 1, 1], 3), other]).expect_err("two frames");
    assert_eq!(
        e,
        "record 1 was packed with two frames: parameter 0 is 1 by 1 and 7 by 2 (devices)"
    );
}

/// One device launched the record by itself and the other replayed it: the frames are compared all
/// the same.
#[test]
fn a_replayed_record_s_frame_is_compared_with_the_other_device_s_launches() {
    let replayed = |base: u64| {
        let mut r = device(2, &[0, 1, 1], 3);
        let Some(BackendCall::Submit(s)) = r.recording.calls.get_mut(5) else {
            panic!("record 1's launch")
        };
        s.work = Work::Replay {
            graph: 1,
            packed: [4].into(),
        };
        r.run.launches[1].replay = true;
        let Some(BackendCall::Pack { bases, params, .. }) = r.recording.calls.get_mut(4) else {
            panic!("its pack")
        };
        // Packed ahead: no parameter.
        (bases[1].2, *params) = (base, vec![]);
        join(&[device(1, &[0, 1, 1], 3), r])
    };
    assert_eq!(replayed(0x100).expect("one frame").frames, 3);
    let e = replayed(0x300).expect_err("two frames");
    assert_eq!(e, "record 1 was packed with two frames: buffer 1 is at 0x100 on device 2 by 1 and at 0x300 on device 2 by 2 (devices)");
}

#[test]
fn a_device_that_lacks_two_records_is_refused() {
    let short = |n: usize| join(&[device(1, &[0, 1, 1], 3), device(2, &[0, 1, 1][..n], n)]);
    // One missing: the run ended inside it.
    assert_eq!(short(2).expect("one session").records, 2);
    assert_eq!(
        short(1).expect_err("two missing"),
        "device 1 has 3 records and device 2 has 1"
    );
}

/// Three devices, the first between the two others: each of those is one record from the first, and
/// two from each other.
#[test]
fn two_later_devices_that_differ_by_two_records_are_refused() {
    let run = |d: u64, n: usize| device(d, &[0, 1, 1][..n], n);
    let e = join(&[run(1, 2), run(2, 3), run(3, 1)]).expect_err("two missing");
    assert_eq!(e, "device 2 has 3 records and device 3 has 1");
}

/// The first device is the short one: the plans of a record that it lacks are compared between the
/// others.
#[test]
fn a_record_that_the_first_device_lacks_is_compared_between_the_others() {
    let run = |d: u64, plans: &[usize]| device(d, plans, plans.len());
    let e =
        join(&[run(1, &[0, 1]), run(2, &[0, 1, 1]), run(3, &[0, 1, 2])]).expect_err("two plans");
    assert_eq!(
        e,
        "record 2 is of plan 1 on device 2 and of plan 2 on device 3"
    );
}

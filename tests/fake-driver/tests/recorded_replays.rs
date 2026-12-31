//! **The premise checker on runs that replay captured graphs** (`coral-premise-checker`): the small
//! Llama of `support/two_gpus` on one and two fake GPUs, each GPU's backend behind the recorder,
//! and each recording judged against the plans. Compiled only with `--cfg coral_fake_driver`.
//!
//! - Replayed and launch by launch, every premise gets the same verdict, with several records on
//!   the way.
//! - A run that a fault ends inside a replay, in slots that earlier records used, is judged up to
//!   there.
//! - The controls: a recording changed by hand is refused, each change by the premise it breaks.
//!   Each premise of the judge has one but `waits_named`, which no run of the engine runner asks:
//!   `submit_record` waits on no ticket.
//!
//! It proves nothing, and it shows nothing about the vendor's graph: only what our calls gave it.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_hip::HipBackend;
use coral_fake_driver::{all_without_loader_variables, fake_device_beside};
use coral_ffi_fakes::faults;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_premise_checker::judge::{
    frame_fits, join, judge_on, kept_homes_once, own_bytes, rebuilt, JudgedRun,
};
use coral_premise_checker::matching::named;
use coral_premise_checker::places::copies_placed;
use coral_premise_checker::mirrors::{evaluate, PremiseRun, ReplayCall, Report};
use coral_premise_checker::recording::{
    BackendCall, CallSpan, LaidOut, NamedParts, Recording, SubmitCall, Work as Sent,
};
use coral_runtime_plugin::plugin::backend::{DeviceStream, DeviceGraph, PackIn, InvocationFrame, Waits};
use recorder::{Inject, Recorder};
use std::collections::BTreeSet;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use two_gpus::run::{How, Laid, Part, Run, Stopped, Work, FLIGHT};
use two_gpus::{small_on, Small};
use vstd::prelude::{Ghost, Tracked};

#[path = "../../premise-checker/tests/support/recorder.rs"]
mod recorder;
mod support;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static ONE: LazyLock<Small> =
    LazyLock::new(|| small_on(1).unwrap_or_else(|e| panic!("the model on one GPU: {e}")));
static TWO: LazyLock<Small> =
    LazyLock::new(|| small_on(2).unwrap_or_else(|e| panic!("the model on two GPUs: {e}")));

/// The fake's records, its faults and the sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        faults::clear();
        body();
    }
}

type Recorded = Run<'static, Recorder<HipBackend>>;

/// The run of `small` behind a recorder a GPU, and their recordings. `fail` gives the last GPU's
/// recorder a fault to answer.
fn open(
    small: &'static Small,
    how: How,
    fail: Option<(usize, Inject)>,
) -> (Recorded, Vec<Arc<Mutex<Recording>>>) {
    let mut recs = vec![];
    let run = Run::open_in(small, how, |b| {
        let (r, rec) = Recorder::new(b);
        recs.push(rec);
        match fail.filter(|_| recs.len() == small.gpus().len()) {
            Some((n, how)) => r.fail_at(n, how),
            None => r,
        }
    });
    (run.unwrap_or_else(|e| panic!("{how:?}: {e}")), recs)
}

/// The recordings so far, each with what the run laid out for its records.
fn copies(run: &Recorded, recs: &[Arc<Mutex<Recording>>]) -> Vec<Recording> {
    let laid = |x: &Laid| LaidOut {
        plan: x.plan,
        params: Some(x.params.clone()),
        parts: x.parts.clone(),
    };
    let copy = |r: &Arc<Mutex<Recording>>| {
        let mut rec = r.lock().unwrap_or_else(PoisonError::into_inner).clone();
        rec.laid = run.laid().iter().map(laid).collect();
        rec
    };
    recs.iter().map(copy).collect()
}

/// A record of `n` requests with one row each at place `at`, each on a page of its own.
fn decode(run: &mut Recorded, n: u32, at: u32) -> Result<u64, Stopped> {
    let pages: Vec<[u32; 1]> = (0..n).map(|r| [r + 1]).collect();
    let parts: Vec<Part<'_>> = pages
        .iter()
        .map(|p| Part {
            pages: p,
            start: at,
            tokens: &[7],
        })
        .collect();
    run.submit(&Work::Serve { parts: &parts }).map(|s| s.record)
}

/// Table updates, a prompt and single rows with as many records of one plan on the way as may be,
/// twice, so that the second time every slot is used again.
fn scenario(run: &mut Recorded) -> Result<(), Stopped> {
    let prompt: Vec<u32> = (0..20).collect();
    for round in 0..2 {
        run.submit(&Work::Table {
            first: 0,
            rows: &[&[1, 2], &[3, 4]],
        })?;
        run.submit(&Work::Serve {
            parts: &[Part {
                pages: &[1, 2],
                start: 0,
                tokens: &prompt,
            }],
        })?;
        let sent = (3..)
            .take(FLIGHT)
            .map(|at| decode(run, 4, at + round))
            .collect::<Result<Vec<_>, _>>()?;
        while run.wait()?.is_some() {}
        for record in sent {
            run.read(record).unwrap_or_else(|e| panic!("{e}"));
        }
    }
    Ok(())
}

/// GPU `gpu`'s recording, judged.
fn judged(small: &Small, gpu: usize, rec: Recording, whole: bool) -> Result<JudgedRun, String> {
    judge_on(
        &format!("GPU {gpu}"),
        small.gpus()[gpu],
        rec,
        small.data(),
        Some(&small.plans().built),
        whole,
    )
}

/// Every GPU's recording of the whole scenario, judged; made once for each number of GPUs and each
/// way.
static ONE_EAGER: LazyLock<Vec<JudgedRun>> = LazyLock::new(|| recorded(&ONE, How::Eager));
static ONE_REPLAYED: LazyLock<Vec<JudgedRun>> = LazyLock::new(|| recorded(&ONE, How::Replay));
static TWO_EAGER: LazyLock<Vec<JudgedRun>> = LazyLock::new(|| recorded(&TWO, How::Eager));
static TWO_REPLAYED: LazyLock<Vec<JudgedRun>> = LazyLock::new(|| recorded(&TWO, How::Replay));

/// Runs the scenario to its end on `small`: every GPU's recording, judged, and what they say
/// together.
fn recorded(small: &'static Small, how: How) -> Vec<JudgedRun> {
    let (mut run, recs) = open(small, how, None);
    scenario(&mut run).unwrap_or_else(|e| panic!("{how:?}: {e:?}"));
    let recs = copies(&run, &recs);
    run.close()
        .unwrap_or_else(|f| panic!("{how:?}: the close: {f:?}"));
    let judge =
        |(gpu, rec)| judged(small, gpu, rec, true).unwrap_or_else(|e| panic!("{how:?}: {e}"));
    let runs: Vec<JudgedRun> = recs.into_iter().enumerate().map(judge).collect();
    runs.iter()
        .flat_map(|r| &r.lines)
        .for_each(|l| println!("{how:?}: {l}"));
    let all = join(&runs).unwrap_or_else(|e| panic!("{how:?}: {e}"));
    assert_eq!(
        (all.records, all.seen, all.complete),
        (25, 25, 25),
        "record 0, and twelve a round"
    );
    runs
}

/// The premises that held, that failed and that were not evaluated.
fn verdicts(r: &Report) -> [Vec<&'static str>; 3] {
    let names = |v: &[(&'static str, &'static str)]| v.iter().map(|x| x.0).collect();
    [
        r.held.clone(),
        r.failed.iter().map(|x| x.0).collect(),
        names(&r.skipped),
    ]
}

/// Replayed, a GPU's launches are the ones it is given launch by launch, and every premise has the
/// same verdict. `with_homes`: the records whose frame has kept homes in it.
fn the_same_verdicts(eager: &[JudgedRun], replayed: &[JudgedRun], with_homes: usize) {
    assert_eq!(eager.len(), replayed.len());
    for (e, r) in eager.iter().zip(replayed) {
        // The replay's own premises are asked of a replayed run alone.
        let but_replays = |r: &Report| {
            verdicts(r).map(|names| {
                names
                    .into_iter()
                    .filter(|n| !n.starts_with("replay"))
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(but_replays(&e.report), but_replays(&r.report));
        assert_eq!(verdicts(&r.report)[1], [""; 0]);
        assert!(["replay_ok", "replays_match", "run_is_built"]
            .iter()
            .all(|n| r.report.held.contains(n)));
        assert_eq!(
            (
                e.run.replays.len(),
                r.run.launches.iter().filter(|l| !l.replay).count()
            ),
            (0, 0)
        );
        let launches = |j: &JudgedRun| {
            j.run
                .launches
                .iter()
                .map(|l| (l.record, l.got.clone()))
                .collect::<Vec<_>>()
        };
        // Of as many records too: only the replay's own premises have nothing to ask of launches
        // one by one.
        let asked = |j: &JudgedRun| {
            j.report
                .asked
                .iter()
                .filter(|a| !a.0.starts_with("replay"))
                .copied()
                .collect::<Vec<_>>()
        };
        assert_eq!(asked(e), asked(r));
        // Work on one stream waits on no ticket, and rank 0's GPU alone reads back.
        let copies = if r.device == 1 {
            vec![]
        } else {
            vec![
                "host_buffers_ordered",
                "host_buffer_one_writer",
                "writes_disjoint_from_fact",
            ]
        };
        let none = |j: &JudgedRun| j.report.asked_none.iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(none(r), [vec!["waits_named"], copies.clone()].concat());
        assert_eq!(
            none(e),
            [
                vec!["waits_named"],
                copies,
                vec!["replays_match", "replay_ok"]
            ]
            .concat()
        );
        // The two table updates are copies alone, so their records have no frame with kept homes.
        // The load has one only where a kernel stores weights a second time, and every other record
        // has one. Every record but the load, whose bytes are the weights, has its own bytes laid
        // out.
        let ends = [
            ("one home for each kept allocation", with_homes),
            ("a copy lands where its buffer is", 25),
            ("a record uploads the bytes laid out for it", 24),
        ];
        assert_eq!(asked(r)[asked(r).len() - 3..], ends);
        assert!(
            !r.run.replays.is_empty() && launches(e) == launches(r),
            "GPU row {}",
            e.device
        );
    }
}

#[test]
fn on_one_gpu_a_replayed_run_has_the_verdicts_of_its_launches() {
    alone(
        "on_one_gpu_a_replayed_run_has_the_verdicts_of_its_launches",
        || the_same_verdicts(&ONE_EAGER, &ONE_REPLAYED, 22),
    );
}

#[test]
fn on_two_gpus_a_replayed_run_has_the_verdicts_of_its_launches() {
    alone(
        "on_two_gpus_a_replayed_run_has_the_verdicts_of_its_launches",
        || the_same_verdicts(&TWO_EAGER, &TWO_REPLAYED, 23),
    );
}

/// The submissions of `rec` with their calls.
fn submits(rec: &Recording) -> impl Iterator<Item = (usize, &SubmitCall)> {
    rec.calls.iter().enumerate().filter_map(|(i, c)| match c {
        BackendCall::Submit(s) => Some((i, s)),
        _ => None,
    })
}

/// The calls of record `k`'s submissions that `is` picks.
fn calls_of(j: &JudgedRun, k: usize, is: fn(&Sent) -> bool) -> Vec<usize> {
    let (_, lo, hi) = j.matched.records[k];
    submits(&j.recording)
        .filter(|(i, s)| (lo..hi).contains(i) && is(&s.work))
        .map(|(i, _)| i)
        .collect()
}

/// The record that fails: of the second round, so that every slot it uses was an earlier record's.
const FAILS: usize = 20;

/// The last GPU's recorder answers a replay of record [`FAILS`] with a fault: the run stops there,
/// and what every GPU was given up to there meets the premises that the whole run meets.
fn a_fault_inside_a_replay(small: &'static Small, whole: &[JudgedRun]) {
    let last = whole.last().expect("a GPU");
    let replay = calls_of(last, FAILS, |w| matches!(w, Sent::Replay { .. }))[0];
    let nth = submits(&last.recording)
        .take_while(|(i, _)| *i <= replay)
        .count();
    for (how, more) in [(Inject::Refused, 0), (Inject::HandedOver, 1)] {
        // A run that gives its GPUs up keeps them claimed, so it has fake GPUs of its own.
        let recs = std::thread::scope(|s| {
            let run = s.spawn(|| {
                let (mut run, recs) = open(small, How::Replay, Some((nth, how)));
                let stopped = scenario(&mut run).expect_err("the recorder's fault");
                assert_eq!(
                    (stopped.call, stopped.record),
                    ("submit_record", FAILS as u64),
                    "{stopped:?}"
                );
                let recs = copies(&run, &recs);
                println!(
                    "{how:?}: the close after it: {:?}",
                    run.close().map_err(|f| f.kind)
                );
                recs
            });
            run.join()
                .unwrap_or_else(|why| std::panic::resume_unwind(why))
        });
        let judge =
            |(gpu, rec)| judged(small, gpu, rec, false).unwrap_or_else(|e| panic!("{how:?}: {e}"));
        let runs: Vec<JudgedRun> = recs.into_iter().enumerate().map(judge).collect();
        runs.iter()
            .flat_map(|r| &r.lines)
            .for_each(|l| println!("{how:?}: {l}"));
        for (r, w) in runs.iter().zip(whole) {
            assert_eq!(
                verdicts(&r.report),
                verdicts(&w.report),
                "{how:?}: GPU row {}",
                r.device
            );
        }
        let failed = runs.last().expect("a GPU");
        // Its first call. A GPU whose part ends with the replay has its part whole once that was
        // handed over.
        let begun = failed
            .matched
            .partial
            .as_ref()
            .filter(|p| p.k == FAILS as u64)
            .map(|p| p.first);
        let first = begun
            .or(failed.matched.records.get(FAILS).map(|r| r.1))
            .expect("the record that failed");
        assert_eq!(
            failed
                .run
                .replays
                .iter()
                .filter(|r| r.call >= first)
                .count(),
            more,
            "{how:?}"
        );
        // Its uploads' slots are ones that an earlier record used.
        let uses = |own: bool| {
            failed
                .run
                .host_uses
                .iter()
                .filter(move |u| (u.call >= first) == own)
        };
        assert!(
            uses(true).count() > 0 && uses(true).all(|u| uses(false).any(|v| v.span == u.span)),
            "{how:?}"
        );
        assert_eq!(
            join(&runs)
                .unwrap_or_else(|e| panic!("{how:?}: {e}"))
                .records,
            FAILS,
            "{how:?}"
        );
    }
}

#[test]
fn a_run_of_one_gpu_that_ends_inside_a_replay_is_judged_up_to_there() {
    alone(
        "a_run_of_one_gpu_that_ends_inside_a_replay_is_judged_up_to_there",
        || a_fault_inside_a_replay(&ONE, &ONE_REPLAYED),
    );
}

#[test]
fn a_run_of_two_gpus_that_ends_inside_a_replay_is_judged_up_to_there() {
    alone(
        "a_run_of_two_gpus_that_ends_inside_a_replay_is_judged_up_to_there",
        || a_fault_inside_a_replay(&TWO, &TWO_REPLAYED),
    );
}

/// Another place for a buffer that several events of the replayed graph name and `is` picks: that
/// of another buffer, where the plan's frame still fits the memory given. The last pack call that
/// names it, the buffer, and its new address.
fn another_place(
    j: &JudgedRun,
    plan: usize,
    of: &ReplayCall,
    is: &dyn Fn(u64) -> bool,
) -> Option<(usize, u64, u64)> {
    let events = of.captured.as_ref()?;
    let named = |b: u64| {
        events
            .iter()
            .filter(|e| e.frame.places.iter().any(|p| p.0 == b))
            .count()
    };
    let last = events
        .iter()
        .rev()
        .flat_map(|e| e.frame.places.iter().map(|p| (e.packed, p.0, p.2)));
    for (pack, b, at) in last.filter(|x| named(x.1) > 1 && is(x.1)) {
        let Some(BackendCall::Pack { bases, params, .. }) = j.recording.calls.get(pack) else {
            continue;
        };
        for (_, _, to) in bases.iter().filter(|x| x.1 == j.device && x.2 != at) {
            let mut moved = bases.clone();
            moved
                .iter_mut()
                .filter(|x| x.0 == b)
                .for_each(|x| x.2 = *to);
            if frame_fits(ONE.data(), j.device, &j.run.given, plan, &moved, params) {
                return Some((pack, b, *to));
            }
        }
    }
    None
}

/// The good recording `of` changed by hand: the judge refuses it, and says each of `says`.
fn refused_run(of: &JudgedRun, what: &str, change: &dyn Fn(&mut Recording), says: &[&str]) {
    let mut rec = of.recording.clone();
    change(&mut rec);
    let why = judged(&ONE, 0, rec, true)
        .err()
        .unwrap_or_else(|| panic!("{what}: it was not refused"));
    println!("{what}: {}", why.chars().take(400).collect::<String>());
    assert!(says.iter().all(|s| why.contains(s)), "{what}: {why}");
}

/// The submission at `call`.
fn submission(rec: &mut Recording, call: usize) -> &mut SubmitCall {
    match rec.calls.get_mut(call) {
        Some(BackendCall::Submit(s)) => s,
        c => panic!("call {call} is no submission: {c:?}"),
    }
}

/// Takes back that the host saw the tickets that `which` picks.
fn unseen(rec: &mut Recording, which: &dyn Fn(u64) -> bool) {
    for c in &mut rec.calls {
        match c {
            BackendCall::HostWait { ticket, done } | BackendCall::HostQuery { ticket, done }
                if which(*ticket) =>
            {
                *done = false;
            }
            // Giving a ticket back needs its completion, so that call goes too: ticket 0 is
            // nobody's.
            BackendCall::Recycle { ticket } if which(*ticket) => *ticket = 0,
            _ => {}
        }
    }
}

/// **The controls of the premises that are not about replays**, each on the real recording and
/// refused by its own premise.
#[test]
fn each_other_premise_is_refused_by_its_own_words_in_a_real_recording() {
    alone(
        "each_other_premise_is_refused_by_its_own_words_in_a_real_recording",
        || {
            let good = ONE_REPLAYED.first().expect("a GPU");
            let refused = |what: &str, change: &dyn Fn(&mut Recording), says: &[&str]| {
                refused_run(good, what, change, says)
            };
            let copies = |k: usize| {
                let one = |is: fn(&Sent) -> bool| calls_of(good, k, is)[0];
                (
                    one(|w| matches!(w, Sent::Upload { .. })),
                    one(|w| matches!(w, Sent::Read { .. })),
                )
            };
            let (upload, read) = copies(5);

            // A buffer of the GPU half a unit off, in a pack call of the graph that does not name
            // it, where it still lies in the memory given. None of the pool: a layer has a whole
            // allocation there.
            let plan = good.matched.records[5].0;
            let replay = good
                .run
                .replays
                .iter()
                .find(|r| r.call > upload)
                .expect("a replay");
            let odd = replay.captured.iter().flatten().find_map(|e| {
                let (bases, params) = good.recording.frame(e.packed)?;
                let named = |b: u64| e.frame.places.iter().any(|p| p.0 == b);
                let moved = |b: u64, by: i64| -> Vec<_> {
                    bases
                        .iter()
                        .map(|x| {
                            if x.0 == b {
                                (x.0, x.1, x.2.wrapping_add_signed(by))
                            } else {
                                *x
                            }
                        })
                        .collect()
                };
                let mut all = bases
                    .iter()
                    .filter(|x| x.1 == 1 && !named(x.0))
                    .flat_map(|x| [(x.0, 128), (x.0, -128)]);
                let fits = |&(b, by): &(u64, i64)| {
                    frame_fits(ONE.data(), 1, &good.run.given, plan, &moved(b, by), params)
                };
                all.find(fits).map(|(b, by)| (e.packed, b, by))
            });
            let (pack, buffer, by) =
                odd.expect("a buffer smaller than its memory that the event does not name");
            let off = |rec: &mut Recording| {
                let Some(BackendCall::Pack { bases, .. }) = rec.calls.get_mut(pack) else {
                    panic!("a pack")
                };
                bases
                    .iter_mut()
                    .filter(|x| x.0 == buffer)
                    .for_each(|x| x.2 = x.2.wrapping_add_signed(by));
            };
            refused(
                "a base off by 128",
                &off,
                &["buffers_aligned_in_allocations failed", "not 256-aligned"],
            );

            refused(
                "no completion seen",
                &|rec| unseen(rec, &|_| true),
                &["slots_kept failed", "was seen before it"],
            );

            // The records from 13 on, which use the first round's slots again, on another stream,
            // and nothing seen between.
            let from = good.matched.records[13].1;
            let streams = |rec: &mut Recording| {
                unseen(rec, &|_| true);
                for c in &mut rec.calls[from..] {
                    if let BackendCall::Submit(s) = c {
                        s.stream = 1;
                    }
                }
            };
            refused(
                "two streams, nothing between",
                &streams,
                &[
                    "host_buffers_ordered failed",
                    "an earlier record) touch host",
                ],
            );

            let shared = |rec: &mut Recording| {
                let Sent::Read { slot: back, .. } = submission(rec, read).work.clone() else {
                    panic!("a read-back")
                };
                let Sent::Upload { slot, .. } = &mut submission(rec, upload).work else {
                    panic!("an upload")
                };
                slot.base = back.base;
            };
            refused(
                "an upload out of the outbox",
                &shared,
                &[
                    "writes_disjoint_from_fact failed",
                    "the upload and the read-back at calls",
                ],
            );

            let short = |rec: &mut Recording| {
                let Sent::Upload { bytes, .. } = &mut submission(rec, upload).work else {
                    panic!("an upload")
                };
                bytes.pop();
            };
            refused(
                "a staged byte missing",
                &short,
                &[
                    "uploads_staged failed",
                    "staged bytes for a copy that writes",
                ],
            );

            // Record 5 alone on a stream, never seen, while later records were.
            let (_, lo, hi) = good.matched.records[5];
            let tickets: BTreeSet<u64> = submits(&good.recording)
                .filter(|(i, _)| (lo..hi).contains(i))
                .filter_map(|(_, s)| s.ticket)
                .collect();
            let alone = |rec: &mut Recording| {
                unseen(rec, &|t| tickets.contains(&t));
                for c in &mut rec.calls[lo..hi] {
                    if let BackendCall::Submit(s) = c {
                        s.stream = 1;
                    }
                }
            };
            let says = [
                "invocations_complete failed: record 5 ",
                "seen_upto failed: record 5 ",
                "never seen",
            ];
            refused("a record never seen", &alone, &says);
        },
    );
}

/// **The controls of the premises that the plans' order makes true**: a recording that is cut into
/// records has the plan's occurrences and copies, so an edit before the cut fits no plan and is
/// refused there. So these change the real recording after the cut, and the run is rebuilt as the
/// judge rebuilds it.
#[test]
fn each_premise_about_the_order_is_refused_in_a_real_recording_once_it_is_cut() {
    alone(
        "each_premise_about_the_order_is_refused_in_a_real_recording_once_it_is_cut",
        || {
            let good = ONE_REPLAYED.first().expect("a GPU");
            let failed = |change: &dyn Fn(&mut Recording)| {
                let mut cut = named(&good.recording, &good.matched);
                change(&mut cut);
                evaluate(&rebuilt(ONE.data(), good.device, &cut, &good.matched).expect("the run"))
                    .failed
            };
            assert_eq!(failed(&|_| ()), [], "the recording as it is");
            let refused = |premise: &str, says: &str, change: &dyn Fn(&mut Recording)| {
                let all = failed(change);
                let why = all
                    .iter()
                    .find(|(n, _)| *n == premise)
                    .map(|(_, why)| why.as_str());
                println!("{premise}: {why:?}");
                assert!(
                    why.is_some_and(|w| w.contains(says)),
                    "{premise} should say {says:?}: {all:?}"
                );
            };
            let upload = calls_of(good, 5, |w| matches!(w, Sent::Upload { .. }))[0];
            let read = calls_of(good, 5, |w| matches!(w, Sent::Read { .. }))[0];

            // The read-back is said to be the upload's occurrence.
            refused("submissions_at_most_once", "at entries", &|rec| {
                submission(rec, read).at = submission(rec, upload).at.clone();
            });
            // Each has the other's: what is handed over first on the stream is the later one.
            refused("fences_forward", "stream 0 fence", &|rec| {
                let (first, last) = (
                    submission(rec, upload).at.clone(),
                    submission(rec, read).at.clone(),
                );
                (submission(rec, upload).at, submission(rec, read).at) = (last, first);
            });
            // The upload is a second read-back into the record's outbox.
            let twice = |rec: &mut Recording| {
                submission(rec, upload).work = submission(rec, read).work.clone()
            };
            refused("host_buffer_one_writer", "both write host bytes", &twice);
            // Before the cut, the same edit fits no plan.
            refused_run(
                good,
                "a second read-back before the cut",
                &twice,
                &["logs_ordered: ", "fit no plan's events"],
            );
        },
    );
}

/// Two records of one plan on the way at once, each with the other's bytes: every count and every
/// place is right.
#[test]
fn a_record_with_another_record_s_bytes_is_refused() {
    alone("a_record_with_another_record_s_bytes_is_refused", || {
        let good = ONE_REPLAYED.first().expect("a GPU");
        let [a, b] = [5, 6].map(|k| calls_of(good, k, |w| matches!(w, Sent::Upload { .. })));
        assert_eq!(
            (good.matched.records[5].0, a.len()),
            (good.matched.records[6].0, b.len())
        );
        let swapped = |rec: &mut Recording| {
            for (a, b) in a.iter().zip(&b) {
                let bytes = |rec: &mut Recording, call: usize| match &mut submission(rec, call).work
                {
                    Sent::Upload { bytes, .. } => std::mem::take(bytes),
                    w => panic!("an upload: {w:?}"),
                };
                let (x, y) = (bytes(rec, *a), bytes(rec, *b));
                assert_eq!(x.len(), y.len());
                for (call, new) in [(*a, y), (*b, x)] {
                    if let Sent::Upload { bytes, .. } = &mut submission(rec, call).work {
                        *bytes = new;
                    }
                }
            }
        };
        let says = [
            "a record uploads the bytes laid out for it: record 5: ",
            "not laid out for it; records [",
            "6",
        ];
        refused_run(good, "two records' uploads swapped", &swapped, &says);
        // A record is asked if it uploads something: without record 5's uploads, one record less.
        let whole = own_bytes(&good.recording, &good.matched);
        let mut less = good.recording.clone();
        a.iter()
            .for_each(|call| less.calls[*call] = BackendCall::Saw);
        assert_eq!((whole, own_bytes(&less, &good.matched)), (Ok(24), Ok(23)));
        // A recording that keeps no bytes laid out is not asked, and says so.
        let mut bare = good.recording.clone();
        bare.laid.clear();
        let bare = judged(&ONE, 0, bare, true).unwrap_or_else(|e| panic!("{e}"));
        let none = |(n, why): &(&str, Option<&str>)| {
            *n == "a record uploads the bytes laid out for it" && why.is_some()
        };
        assert!(bare.report.asked_none.iter().any(none));
    });
}

/// **Where an upload lands when its record launches nothing**: an update of the block table, and
/// the load. No launch of the record shows its frame; the other records' do.
#[test]
fn an_upload_to_another_place_is_refused_when_its_record_launches_nothing() {
    alone(
        "an_upload_to_another_place_is_refused_when_its_record_launches_nothing",
        || {
            let good = ONE_REPLAYED.first().expect("a GPU");
            const SAYS: &str = "a copy lands where its buffer is: record ";
            // Record 1 writes the first two rows of the table.
            let PlanRole::Update { rows, .. } = ONE.plans().plans[good.matched.records[1].0].role
            else {
                panic!("an update")
            };
            assert!(calls_of(good, 1, |w| matches!(
                w,
                Sent::Replay { .. } | Sent::Launch { .. }
            ))
            .is_empty());
            let update = calls_of(good, 1, |w| matches!(w, Sent::Upload { .. }))[0];
            let moved = |call: usize, by: u64| {
                move |rec: &mut Recording| match &mut submission(rec, call).work {
                    Sent::Upload { dst, .. } => dst.base += by,
                    w => panic!("an upload: {w:?}"),
                }
            };
            let places = |call: usize| match &submission(&mut good.recording.clone(), call).work {
                Sent::Upload { dst, .. } => *dst,
                w => panic!("an upload: {w:?}"),
            };
            let row = places(update).len / rows;
            assert!(rows == 2 && row > 4, "two rows of {row} bytes");

            refused_run(
                good,
                "an update 256 bytes on",
                &moved(update, 256),
                &[SAYS, "1: the copy at call", "has that place at"],
            );
            // The table row of another request.
            refused_run(
                good,
                "an update one row on",
                &moved(update, row),
                &[SAYS, "1: the copy at call", "has that place at"],
            );
            // Two weights of one size, each in the other's place: all of it is memory that the GPU
            // gave.
            let load: Vec<(usize, CallSpan)> =
                calls_of(good, 0, |w| matches!(w, Sent::Upload { .. }))
                    .into_iter()
                    .map(|c| (c, places(c)))
                    .collect();
            let pair = |(n, a): (usize, &(usize, CallSpan))| {
                load[n + 1..]
                    .iter()
                    .find(|b| b.1.len == a.1.len && b.1.base != a.1.base)
                    .map(|b| (*a, *b))
            };
            let ((a, at_a), (b, at_b)) = load
                .iter()
                .enumerate()
                .find_map(pair)
                .expect("two weights of one size");
            let swapped = |rec: &mut Recording| {
                for (call, to) in [(a, at_b), (b, at_a)] {
                    if let Sent::Upload { dst, .. } = &mut submission(rec, call).work {
                        *dst = to;
                    }
                }
            };
            refused_run(
                good,
                "two weights swapped",
                &swapped,
                &[SAYS, "0: the copy at call", "has that place at"],
            );

            // Nobody kept the parameters: an update that starts inside a row is refused all the
            // same, and which row it writes is not asked, by name.
            let unkept = |change: &dyn Fn(&mut Recording)| {
                without_params(good, change).map(|j| {
                    let says = |x: &&(&str, &str)| {
                        x.0 == "a copy lands where its buffer is" && x.1.contains("which row")
                    };
                    j.report.not_evaluated.iter().filter(says).count()
                })
            };
            assert_eq!(unkept(&|_| ()), Ok(1));
            assert_eq!(
                unkept(&moved(update, row)),
                Ok(1),
                "another row: not seen, and said so"
            );
            for by in [4, row / 2] {
                let why = unkept(&moved(update, by)).expect_err("no row of the table starts there");
                assert!(
                    why.contains(SAYS) && why.contains("can name starts there"),
                    "{by}: {why}"
                );
            }

            // The parameter that the record is said to have: another row than the one written, and
            // none of the table's.
            for (first, says) in [
                (row / 4, "has that place at"),
                (31 * row / 4, "and the plan takes 0 to"),
            ] {
                let said = |rec: &mut Recording| {
                    let params = rec.laid[1].params.as_mut().expect("kept");
                    assert_eq!(params[1], 0, "the update starts at row 0");
                    params[1] = i64::try_from(first).expect("a word");
                };
                refused_run(
                    good,
                    "an update with another first word",
                    &said,
                    &[SAYS, "1: the copy at call", says],
                );
            }

            // One graph has the table at another place than the other records' frames: which of
            // them the updates should follow, nobody can say, so it is refused and not left out.
            let call = calls_of(good, 5, |w| matches!(w, Sent::Replay { .. }))[0];
            let graph = good
                .run
                .replays
                .iter()
                .find(|r| r.call == call)
                .expect("a replay");
            let plans = &ONE.plans().built.plans;
            let name = &ONE.plans().built.stores[0].table;
            let homes = &plans[good.matched.records[5].0].homes;
            let table = |b: u64| {
                homes
                    .iter()
                    .any(|(_, h, x)| x.0 == b && matches!(h, Home::Shared(r) if r == name))
            };
            let (_, buffer, to) = another_place(good, good.matched.records[5].0, graph, &table)
                .expect("a table that events name");
            let two = |rec: &mut Recording| {
                for p in &graph.packed {
                    let Some(BackendCall::Pack { bases, .. }) = rec.calls.get_mut(*p) else {
                        panic!("a pack")
                    };
                    bases
                        .iter_mut()
                        .filter(|x| x.0 == buffer)
                        .for_each(|x| x.2 = to);
                }
            };
            refused_run(
                good,
                "the table at two places",
                &two,
                &[SAYS, &format!("Shared({name:?}) of rank 0 at two places")],
            );

            // No frame shows the table: the load and the two updates cannot be compared, the other
            // records can, and the run is refused.
            let hidden = |rec: &mut Recording| {
                for c in &mut rec.calls {
                    if let BackendCall::Pack { bases, names, .. } = c {
                        bases.retain(|x| x.0 != buffer);
                        names.buffers.retain(|x| *x != buffer);
                    }
                }
            };
            let says = [
                "a copy lands where its buffer is: asked of 22 of 25 records",
                "no launch shows where",
                "Shared(",
            ];
            refused_run(good, "a table that no launch shows", &hidden, &says);

            // An update past the table's end, as its parameter says: the plan does not take that
            // parameter.
            let mut past = good.recording.clone();
            past.laid[1].params.as_mut().expect("kept")[1] =
                i64::try_from(31 * row / 4).expect("a word");
            moved(update, 31 * row)(&mut past);
            let why = copies_placed(
                ONE.data(),
                &ONE.plans().built,
                good.device,
                &past,
                &good.matched,
            )
            .expect_err("past the end");
            assert!(
                why.contains("its parameter 1 is ") && why.contains("and the plan takes 0 to "),
                "{why}"
            );

            // Records 0 and 1 only upload. That excuses `writes_disjoint_from_fact` once their
            // plans were read, and not before.
            let mut two = good.matched.clone();
            two.records.truncate(2);
            let cut = named(&good.recording, &good.matched);
            let read = rebuilt(ONE.data(), good.device, &cut, &two).expect("the run");
            let mut unread =
                PremiseRun::of(&[(good.device, &cut)], read.hosts.clone()).expect("the run");
            unread.records.clone_from(&read.records);
            let excused = |r: &PremiseRun| {
                let none = evaluate(r).asked_none;
                none.iter()
                    .find(|x| x.0 == "writes_disjoint_from_fact")
                    .map(|x| x.1.is_some())
            };
            assert_eq!(
                (excused(&read), excused(&unread)),
                (Some(true), Some(false))
            );
            let why = evaluate(&unread)
                .expect_asked()
                .expect_err("no plan was read");
            assert!(
                why.starts_with("asked of none of the run's 2 records: ")
                    && why.contains("writes_disjoint_from_fact"),
                "{why}"
            );

            // The run ends before a record shows where the table is: nothing says it, and nothing
            // is held.
            let mut only = good.matched.clone();
            only.records.truncate(2);
            only.occurrences.retain(|(_, o)| o.k < 2);
            let n = copies_placed(
                ONE.data(),
                &ONE.plans().built,
                good.device,
                &good.recording,
                &only,
            )
            .expect("no place");
            assert!(n.asked == 0 && !n.unnamed.is_empty(), "{n:?}");
        },
    );
}

/// GPU 0's recording without the records' parameters and changed by `change`, judged.
fn without_params(of: &JudgedRun, change: &dyn Fn(&mut Recording)) -> Result<JudgedRun, String> {
    let mut rec = of.recording.clone();
    rec.laid.iter_mut().for_each(|l| l.params = None);
    change(&mut rec);
    judged(&ONE, 0, rec, true)
}

/// **The controls of what two GPUs' recordings say together**, each on the real recordings of one
/// run.
#[test]
fn two_gpus_that_do_not_agree_are_refused() {
    alone("two_gpus_that_do_not_agree_are_refused", || {
        let [one, two] = &TWO_REPLAYED[..] else {
            panic!("two GPUs")
        };
        let plan = two.matched.records[5].0;
        let call = calls_of(two, 5, |w| matches!(w, Sent::Replay { .. }))[0];
        let graph = two
            .run
            .replays
            .iter()
            .find(|r| r.call == call)
            .expect("a replay")
            .packed
            .clone();
        let edit = |change: &dyn Fn(&mut (u64, u64, u64))| {
            let mut rec = two.recording.clone();
            for p in &graph {
                let Some(BackendCall::Pack { bases, .. }) = rec.calls.get_mut(*p) else {
                    panic!("a pack")
                };
                bases.iter_mut().for_each(change);
            }
            rec
        };
        let again =
            |rec: &Recording| judged(&TWO, 0, rec.clone(), true).unwrap_or_else(|e| panic!("{e}"));
        let good = again(&one.recording);

        // GPU 2 packed its graph with a buffer of GPU 1 elsewhere. No launch of its own names it,
        // so alone it is right.
        let homes = &TWO.plans().built.plans[plan].homes;
        let of_one =
            |x: &(u64, u64, u64)| x.1 == one.device && homes.iter().all(|(_, _, b)| b.0 != x.0);
        let (bases, _) = two.recording.frame(graph[0]).expect("a frame");
        let kept = |h: &Home| !matches!(h, Home::Pool(_) | Home::Value(..));
        let of_plan = |x: &&(u64, u64, u64)| {
            x.1 == one.device && homes.iter().any(|(_, h, b)| b.0 == x.0 && kept(h)) || of_one(x)
        };
        let buffer = bases
            .iter()
            .find(of_plan)
            .map(|x| x.0)
            .expect("a buffer of GPU 1 that no record keeps");
        let moved = edit(&|x| x.2 += if x.0 == buffer { 0x100 } else { 0 });
        let moved = judged(&TWO, 1, moved, true).unwrap_or_else(|e| panic!("GPU 2 alone: {e}"));
        let why = join(&[good, moved]).expect_err("two frames");
        println!("join, a buffer elsewhere: {why}");
        let says = format!("was packed with two frames: buffer {buffer} is at ");
        assert!(
            why.starts_with("record ") && why.contains(&says) && why.ends_with("by 2 (devices)"),
            "{why}"
        );

        // GPU 2's recording ends three records early.
        let mut short = two.recording.clone();
        short.calls.truncate(two.matched.records[22].1);
        let short = judged(&TWO, 1, short, false).unwrap_or_else(|e| panic!("GPU 2 alone: {e}"));
        let why = join(&[again(&one.recording), short]).expect_err("records missing");
        assert_eq!(why, "device 1 has 25 records and device 2 has 22");

        // The pages of one rank are on the other GPU in one graph.
        let pages = |x: &(u64, u64, u64)| {
            homes
                .iter()
                .any(|(_, h, b)| b.0 == x.0 && matches!(h, Home::Pool(_)))
        };
        let moved = edit(&|x| {
            if pages(x) && x.1 == two.device {
                x.1 = one.device
            }
        });
        let why = kept_homes_once(&TWO.plans().built, &moved, &two.matched)
            .expect_err("a home on two GPUs");
        println!("a home that moves: {why}");
        assert!(
            why.starts_with("kept home Pool(")
                && why.contains("on device 2, record")
                && why.ends_with("on device 1")
        );
    });
}

/// **The controls**: a good recording changed by hand in one place is refused, by the premise that
/// the change breaks and in its words.
#[test]
fn a_wrong_replay_in_a_real_recording_is_refused() {
    alone("a_wrong_replay_in_a_real_recording_is_refused", || {
        let good = ONE_REPLAYED.first().expect("a GPU");
        let refused = |what: &str, change: &dyn Fn(&mut Recording), says: &[&str]| {
            refused_run(good, what, change, says)
        };
        // Record 2 runs a prompt and record 5 single rows, so their plans differ.
        let replay_of = |k: usize| {
            let call = calls_of(good, k, |w| matches!(w, Sent::Replay { .. }))[0];
            good.run
                .replays
                .iter()
                .find(|r| r.call == call)
                .expect("a replay")
        };
        let (prompt, rows) = (replay_of(2), replay_of(5));
        assert_ne!((prompt.graph, &prompt.want), (rows.graph, &rows.want));
        let replay = |rec: &mut Recording, call: usize, to: (u64, &[usize])| {
            let Some(BackendCall::Submit(s)) = rec.calls.get_mut(call) else {
                panic!("a submission")
            };
            s.work = Sent::Replay {
                graph: to.0,
                packed: to.1.into(),
            };
        };

        let another = |rec: &mut Recording| replay(rec, rows.call, (prompt.graph, &prompt.packed));
        refused(
            "another plan's graph",
            &another,
            &[
                "replays_match failed",
                "replay_ok failed",
                "whose event",
                "and the plan lists",
            ],
        );

        let short = |rec: &mut Recording| {
            let n = rows.packed.len() - 1;
            for c in &mut rec.calls {
                match c {
                    BackendCall::Capture {
                        graph: Some(g),
                        packed,
                    } if *g == rows.graph => *packed = packed[..n].into(),
                    BackendCall::Submit(SubmitCall {
                        work: Sent::Replay { graph, packed },
                        ..
                    }) if *graph == rows.graph => {
                        *packed = packed[..n].into();
                    }
                    _ => {}
                }
            }
        };
        let (has, lists) = (rows.packed.len() - 1, rows.packed.len());
        let says = format!("which holds {has} events, and the plan lists {lists} there");
        refused(
            "a launch missing from a graph",
            &short,
            &["replays_match failed", "replay_ok failed", &says],
        );

        let plan = good.matched.records[5].0;
        let (pack, buffer, to) =
            another_place(good, plan, rows, &|_| true).expect("a buffer that two events name");
        let moved = |rec: &mut Recording| {
            let Some(BackendCall::Pack { bases, .. }) = rec.calls.get_mut(pack) else {
                panic!("a pack")
            };
            bases
                .iter_mut()
                .filter(|x| x.0 == buffer)
                .for_each(|x| x.2 = to);
        };
        let says = format!("captured with two frames: buffer {buffer} is at ");
        refused(
            "two frames in one graph",
            &moved,
            &["replays_match failed", "replay_ok failed", &says],
        );

        // The whole graph with one page buffer where another is: its own frame is one, and no copy
        // shows that buffer. Only the records of the other plans have it elsewhere.
        let homes = &ONE.plans().built.plans[plan].homes;
        let pool = |b: u64| {
            homes
                .iter()
                .any(|(_, h, x)| x.0 == b && matches!(h, Home::Pool(_)))
        };
        let (_, buffer, to) =
            another_place(good, plan, rows, &pool).expect("a page buffer that two events name");
        let away = |rec: &mut Recording| {
            for p in rows.packed.iter() {
                let Some(BackendCall::Pack { bases, .. }) = rec.calls.get_mut(*p) else {
                    panic!("a pack")
                };
                bases
                    .iter_mut()
                    .filter(|x| x.0 == buffer)
                    .for_each(|x| x.2 = to);
            }
        };
        refused(
            "a kept buffer elsewhere in one graph",
            &away,
            &["one home for each kept allocation: kept home Pool("],
        );

        // A run whose frames nobody sees: the launches name what no frame has, and if they say
        // nothing of it either, the premises about frames are asked nothing.
        let bare = |rec: &mut Recording, names_too: bool| {
            for c in &mut rec.calls {
                if let BackendCall::Pack { bases, names, .. } = c {
                    bases.clear();
                    if names_too {
                        *names = NamedParts::default();
                    }
                }
            }
        };
        refused(
            "frames without their buffers",
            &|rec| bare(rec, false),
            &["names buffer", "which its frame does not have"],
        );
        let hidden = |rec: &mut Recording| bare(rec, true);
        let says =
            "asked of none of the run's 25 records: buffers_aligned_in_allocations, run_is_built, one home for each kept allocation";
        refused("a replayed run whose frames are hidden", &hidden, &[says]);

        let upload = calls_of(good, 5, |w| matches!(w, Sent::Upload { .. }))[0];
        assert!(upload < rows.call, "the record uploads first");
        let early = |rec: &mut Recording| rec.calls.swap(upload, rows.call);
        refused(
            "a replay before its record's upload",
            &early,
            &["logs_ordered: ", "fit no plan's events", "a replay's "],
        );

        let number = |rec: &mut Recording| replay(rec, rows.call, (prompt.graph, &rows.packed));
        refused(
            "another graph's number",
            &number,
            &[
                "replays_match failed",
                "replay_ok failed",
                "and it was captured from",
            ],
        );
        let unknown = |rec: &mut Recording| replay(rec, rows.call, (u64::MAX, &rows.packed));
        refused(
            "a graph nobody captured",
            &unknown,
            &[
                "replays_match failed",
                "replay_ok failed",
                "which no capture before it gave",
            ],
        );

        // A serving record's copies show where it has a buffer, so an upload elsewhere is seen. The
        // load and the two table updates copy into the middle of one.
        let hidden = good
            .run
            .copies
            .iter()
            .filter(|c| c.buffer.is_none())
            .map(|c| c.record);
        assert_eq!(
            hidden.collect::<BTreeSet<_>>(),
            BTreeSet::from([Some(0), Some(1), Some(13)])
        );
        let elsewhere = |rec: &mut Recording| {
            let Some(BackendCall::Submit(s)) = rec.calls.get_mut(upload) else {
                panic!("a submission")
            };
            let Sent::Upload { dst, .. } = &mut s.work else {
                panic!("an upload")
            };
            dst.base += 0x100;
        };
        refused(
            "an upload where the graph does not read",
            &elsewhere,
            &["run_is_built failed", "has two frames: buffer"],
        );
    });
}

/// A packed event or a graph belongs to the recorder that made it: its numbers are of that
/// recording. Another one refuses it.
#[test]
fn another_recorder_s_graph_is_refused_by_name() {
    alone("another_recorder_s_graph_is_refused_by_name", || {
        let gpu = |n| {
            let dev = fake_device_beside(n, |_| {}).unwrap_or_else(|e| panic!("{e}"));
            Recorder::new(support::opened_alone(dev, 0, 1).unwrap_or_else(|e| panic!("{e}"))).0
        };
        let (mut a, mut b) = (gpu(0), gpu(1));
        let frame = InvocationFrame {
            bases: vec![],
            params: vec![],
        };
        let op = a
            .pack(&PackIn {
                launches: &[],
                frame: &frame,
            })
            .expect("packed");
        let (graph, _) = a
            .capture(&[&op], coral_fake_driver::one_after_the_other(1).as_ref())
            .expect("captured");
        let none = || Waits {
            device: &[],
            host: Tracked::assume_new(),
            sid: Ghost::assume_new(),
        };
        assert!(
            a.replay(0, &graph, Ghost::assume_new(), &none(), false)
                .is_ok(),
            "its own recorder takes it"
        );
        let said = |f: &mut dyn FnMut()| {
            let why =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("refused");
            why.downcast_ref::<String>().expect("a message").clone()
        };
        let replayed = said(&mut || _ = b.replay(0, &graph, Ghost::assume_new(), &none(), false));
        assert_eq!(
            replayed,
            "device 0: a replay of a graph of another recorder"
        );
        let captured =
            said(&mut || _ = b.capture(&[&op], coral_fake_driver::one_after_the_other(1).as_ref()));
        assert_eq!(
            captured,
            "device 0: a capture of an event of another recorder"
        );
        assert!(a.destroy_graph(graph).is_ok());
    });
}

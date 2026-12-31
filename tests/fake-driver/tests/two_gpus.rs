//! **A small Llama on two fake GPUs, its tokens followed to the host** (`support/two_gpus`): the
//! plan verifier takes the plans, both GPUs open through `OpenedDevices::open`, and records run
//! through the engine runner, call by call and as replayed graphs. The fake sampler leaves a token
//! of its own for each rank, step and row, so the host's tokens say where each came from. Compiled
//! only with `--cfg coral_fake_driver`.
//!
//! What it shows: which calls our code makes, and that every row of the host has rank 0's token of
//! that step and row; a wrong token is refused by whose it is. And that a launch, a wait, a drain
//! or a graph's destroy that fails on one GPU is told by its name. It shows nothing about a kernel,
//! a weight or a token.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_fake_driver::{all_without_loader_variables, says, told, Says};
use two_gpus::pick::{self, check_tokens, whose, token, Misplaced, Mistake, STEPS};
use two_gpus::run::{How, Part, Run, Sent, Stopped, Work, FLIGHT, UPDATES};
use two_gpus::{small, small_on, widths::VOCAB, Linked, Small};
use coral_backend_hip::HipBackend;
use coral_ffi_fakes::bodies::write;
use coral_ffi_fakes::faults::{self, Call as Fault};
use coral_ffi_fakes::rccl::unpaired_waits;
use coral_ffi_fakes::recorder::{misread_next, take_calls, Call};
use coral_plan_ir::data::{ContractData, DeploymentData};
use coral_plan_devices::declared::{no_origin, not_as_declared};
use coral_test_plans::made_up;
use std::collections::BTreeSet;
use std::sync::{LazyLock, Mutex, PoisonError};

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static SMALL: LazyLock<Small> =
    LazyLock::new(|| small().unwrap_or_else(|e| panic!("the small model: {e}")));

/// The fake's records, its faults and the sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        faults::clear();
        body();
        assert_eq!(faults::left(), [], "a planted fault that no call met");
    }
}

/// Runs `body` on a thread of its own, which has fake GPUs of its own: a run that gives its GPUs up
/// keeps them claimed.
fn on_other_gpus(body: impl FnOnce() + Send) {
    std::thread::scope(|s| {
        s.spawn(body)
            .join()
            .unwrap_or_else(|why| std::panic::resume_unwind(why))
    });
}

fn open(how: How) -> Run<'static, HipBackend> {
    opened(&SMALL, how)
}

fn opened(small: &Small, how: How) -> Run<'_, HipBackend> {
    let run = Run::open(small, how).unwrap_or_else(|e| panic!("{how:?}: {e}"));
    let _startup_calls = take_calls();
    run
}

/// Submits a record of `n` requests with one row each, at place `at`, each on a page of its own.
fn decode(run: &mut Run<'_, HipBackend>, n: u32, at: u32) -> Result<Sent, Stopped> {
    let pages: Vec<[u32; 1]> = (0..n).map(|r| [r + 1]).collect();
    let parts: Vec<Part<'_>> = pages
        .iter()
        .map(|p| Part {
            pages: p,
            start: at,
            tokens: &[7],
        })
        .collect();
    run.submit(&Work::Serve { parts: &parts })
}

/// The oldest record, waited for, or the vendor's code for the fault.
fn waited(run: &mut Run<'_, HipBackend>) -> Result<Option<u64>, Option<Says>> {
    run.wait().map_err(|e| e.fault.map(|f| told(&f)))
}

/// The run closed, or the vendor's code for the fault.
fn closed(run: Run<'_, HipBackend>) -> Result<(), Says> {
    run.close().map_err(|f| told(&f))
}

/// Submits a record of `n` requests with one row each, waits for it and reads it.
fn tokens(run: &mut Run<'_, HipBackend>, n: u32, at: u32) -> (u64, Vec<i64>) {
    let sent = decode(run, n, at).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(waited(run), Ok(Some(sent.record)));
    (
        sent.step.expect("a serving record"),
        run.read(sent.record).expect("its tokens"),
    )
}

#[test]
fn each_rank_step_and_row_has_a_token_of_its_own() {
    let mut seen = BTreeSet::new();
    for (rank, step, row) in
        (0..2).flat_map(|k| (0..STEPS).flat_map(move |s| (0..32).map(move |r| (k, s, r))))
    {
        let w = token(rank, step, row);
        assert!(
            w > 0 && w < VOCAB as i64,
            "a token of the vocabulary, not 0: {w}"
        );
        assert!(seen.insert(w), "{w} twice");
        assert_eq!(whose(w), Some((rank, step, row)));
    }
    assert_eq!(
        (whose(0), whose(-2), whose(token(1, STEPS - 1, 31) + 1)),
        (None, None, None)
    );
}

/// Table updates of every length, each on the way together with a record: one row a request, one
/// prompt, two prompts at once.
fn every_length_between_records(run: &mut Run<'_, HipBackend>) {
    let prompt: Vec<u32> = (0..20).collect();
    for (i, n) in (0..).zip(UPDATES) {
        let pages: Vec<Vec<u32>> = (0..n).map(|r| vec![2 * r + 1, 2 * r + 2]).collect();
        let rows: Vec<&[u32]> = pages.iter().map(Vec::as_slice).collect();
        let table = run
            .submit(&Work::Table {
                first: 32 - n,
                rows: &rows,
            })
            .unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(table.step, None);
        let parts: Vec<Part<'_>> = match i % 3 {
            0 => rows
                .iter()
                .map(|p| Part {
                    pages: p,
                    start: 3 + i,
                    tokens: &[7],
                })
                .collect(),
            1 => vec![Part {
                pages: rows[0],
                start: 0,
                tokens: &prompt,
            }],
            _ => rows[..2]
                .iter()
                .map(|p| Part {
                    pages: p,
                    start: 2,
                    tokens: &prompt,
                })
                .collect(),
        };
        let sent = run
            .submit(&Work::Serve { parts: &parts })
            .unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(
            (sent.record, run.in_flight()),
            (table.record + 1, 2),
            "the records in order"
        );
        assert_eq!(
            [waited(run), waited(run), waited(run)],
            [Ok(Some(table.record)), Ok(Some(sent.record)), Ok(None)]
        );
        let got = run.read(sent.record).expect("its tokens");
        let step = sent.step.expect("a serving record");
        assert_eq!(
            (got.len(), check_tokens(step, &got)),
            (parts.len(), Ok(())),
            "{n} rows of the table"
        );
    }
}

/// As many records of one plan on the way as may be, each with an outbox of its own: no token of
/// one lands on another's.
fn many_records_in_flight(run: &mut Run<'_, HipBackend>) {
    let sent: Vec<Sent> = (3..)
        .take(FLIGHT)
        .map(|at| decode(run, 4, at).unwrap_or_else(|e| panic!("{e:?}")))
        .collect();
    let more = decode(run, 4, 12);
    assert!(
        matches!(
            &more,
            Err(Stopped {
                call: "slots",
                fault: None,
                ..
            })
        ),
        "{more:?}"
    );
    for s in &sent {
        assert_eq!(waited(run), Ok(Some(s.record)));
    }
    for s in sent.into_iter().rev() {
        assert_eq!(
            check_tokens(
                s.step.expect("a step"),
                &run.read(s.record).expect("tokens")
            ),
            Ok(())
        );
    }
}

/// **The controls**: a planted mistake puts another token before the host, and the check that the
/// good records pass refuses it, saying whose token it is: rank 1's, the step's before, another
/// row's.
fn wrong_tokens_are_refused(run: &mut Run<'_, HipBackend>) {
    let (first, good) = tokens(run, 4, 3);
    assert_eq!(check_tokens(first, &good), Ok(()));
    let refused = |(step, got): (u64, Vec<i64>), whose| {
        assert_eq!(
            check_tokens(step, &got),
            Err(Misplaced {
                row: 0,
                got: got[0],
                whose: Some(whose)
            })
        );
    };
    let out = pick::last_out(0).expect("the sampler ran");
    assert_eq!(pick::last_out(1), None, "the sampler runs on GPU 0 alone");
    // So GPU 1's tokens are put into its memory here, where its last collective wrote: no kernel or
    // collective of the fake writes there.
    let there = take_calls().iter().rev().find_map(|c| match c {
        Call::Coll(x) if x.comm.rank == 1 => Some(x.recv),
        _ => None,
    });
    let there = there.expect("a collective of rank 1");
    let theirs: Vec<u8> = (0..4)
        .flat_map(|row| token(1, first + 1, row).to_le_bytes())
        .collect();
    write(1, there, &theirs).expect("they lie in GPU 1's memory");
    misread_next(out, there);
    refused(tokens(run, 4, 4), (1, first + 1, 0));
    pick::plant(0, Mistake::KeepsTheLast);
    refused(tokens(run, 4, 5), (0, first + 1, 0));
    pick::plant(0, Mistake::SwapsRows);
    refused(tokens(run, 4, 6), (0, first + 3, 1));
    let (step, good) = tokens(run, 4, 7);
    assert_eq!(
        check_tokens(step, &good),
        Ok(()),
        "nothing is left of the mistakes"
    );
}

fn every_row_of_the_host_has_its_token(how: How) {
    let mut run = open(how);
    every_length_between_records(&mut run);
    many_records_in_flight(&mut run);
    wrong_tokens_are_refused(&mut run);
    let calls = take_calls();
    let graphs = calls
        .iter()
        .filter(|c| matches!(c, Call::GraphLaunch(..)))
        .count();
    assert_eq!(
        graphs > 0,
        how == How::Replay,
        "{graphs} graphs were launched"
    );
    let ranks = [0, 1].map(|r| {
        calls
            .iter()
            .filter(|c| matches!(c, Call::Coll(x) if x.comm.rank == r))
            .count()
    });
    assert!(
        ranks[0] > 0 && ranks[0] == ranks[1],
        "collectives by rank: {ranks:?}"
    );
    assert_eq!(unpaired_waits(), [] as [String; 0]);
    assert_eq!(closed(run), Ok(()));
}

#[test]
fn call_by_call_every_row_of_the_host_has_its_token() {
    alone("call_by_call_every_row_of_the_host_has_its_token", || {
        every_row_of_the_host_has_its_token(How::Eager)
    });
}

#[test]
fn replayed_every_row_of_the_host_has_its_token() {
    alone("replayed_every_row_of_the_host_has_its_token", || {
        every_row_of_the_host_has_its_token(How::Replay)
    });
}

/// The same model on one GPU, whose tokens are rank 0's.
#[test]
fn on_one_gpu_every_row_of_the_host_has_its_token() {
    alone("on_one_gpu_every_row_of_the_host_has_its_token", || {
        let small = small_on(1).unwrap_or_else(|e| panic!("the small model on one GPU: {e}"));
        let mut run = opened(&small, How::Replay);
        every_length_between_records(&mut run);
        many_records_in_flight(&mut run);
        let calls = take_calls();
        assert!(
            !calls.iter().any(|c| matches!(c, Call::Coll(_))),
            "one GPU has nobody to exchange with"
        );
        assert_eq!(closed(run), Ok(()));
    });
}

/// After a good startup, the same model is refused with a unit less in its load plan, taken with
/// that unit back, and refused where one of its contracts has no origin, and where none has.
#[test]
fn a_changed_model_is_checked_anew_after_a_good_startup() {
    alone(
        "a_changed_model_is_checked_anew_after_a_good_startup",
        || {
            let small = small_on(1).unwrap_or_else(|e| panic!("the small model on one GPU: {e}"));
            assert_eq!(closed(opened(&small, How::Eager)), Ok(()));
            // The load plan without its last unit, and with it again. The origins are made anew for
            // both, so it is the plan verifier that refuses.
            let mut unit = None;
            let other = small
                .changed(|d, load| unit = d.plans[load].units.pop())
                .expect("origins");
            let why = other
                .verified()
                .err()
                .expect("a load plan that does not do all it states");
            assert!(why.starts_with("the plan verifier:"), "{why}");
            let small = other
                .changed(|d, load| d.plans[load].units.extend(unit))
                .expect("origins");
            assert_eq!(small.verified().err(), None, "the right plans again");
            let whole = small.origins().to_vec();
            let mut one_less = whole.clone();
            *one_less.iter_mut().find(|o| o.is_some()).expect("a kernel") = None;
            let small =
                [one_less, vec![None; whole.len()]]
                    .into_iter()
                    .fold(small, |small, origins| {
                        let small = small.with_origins(origins);
                        let why = small
                            .verified()
                            .err()
                            .expect("a contract that nothing names");
                        assert!(
                            why.starts_with("the plan verifier:") && why.contains(no_origin()),
                            "{why}"
                        );
                        small
                    });
            assert_eq!(
                small.with_origins(whole).verified().err(),
                None,
                "every origin again"
            );
        },
    );
}

/// **A collective whose two halves are exchanged is not the declared one**: with the rank of GPU
/// 0's half at GPU 1 and the other way around each contract with a collective is refused, though
/// its origin still names it. Control: the deployment as it was.
#[test]
fn a_collective_with_its_ranks_exchanged_is_not_the_declared_one() {
    let small = small_on(2).unwrap_or_else(|e| panic!("the small model on two GPUs: {e}"));
    assert_eq!(small.verified().err(), None, "as it was declared");
    let origins = small.origins().to_vec();
    let of_two = |d: &DeploymentData| {
        let joins = |c: &ContractData| {
            c.events
                .iter()
                .flat_map(|e| &e.launches)
                .any(|l| l.comm.is_some())
        };
        d.contracts
            .iter()
            .enumerate()
            .filter(|(_, c)| joins(c))
            .map(|(at, _)| at)
            .collect::<Vec<_>>()
    };
    let all = of_two(small.data());
    assert!(!all.is_empty(), "the plans for two GPUs have a collective");
    for at in all {
        let mut d = small.data().clone();
        let events = d.contracts[at].events.iter_mut();
        events
            .flat_map(|e| &mut e.launches)
            .filter(|l| l.comm.is_some())
            .for_each(|l| l.rank = 1 - l.rank);
        let why = made_up::undeclared::<Linked>(&d, origins.clone());
        assert_eq!(why, Some(not_as_declared()), "contract {at}");
    }
}

/// GPU 1 refuses a record's launch after GPU 0 took its part: the submission stops with GPU 1's
/// fault, and the run still closes.
#[test]
fn a_launch_refused_on_gpu_1_after_gpu_0_took_its_part_stops_the_run() {
    alone(
        "a_launch_refused_on_gpu_1_after_gpu_0_took_its_part_stops_the_run",
        || {
            for (how, call) in [
                (How::Eager, Fault::Launch),
                (How::Replay, Fault::GraphLaunch),
            ] {
                let mut run = open(how);
                tokens(&mut run, 4, 3);
                let _before = take_calls();
                faults::fail(1, call, 0);
                let stopped = decode(&mut run, 4, 4).expect_err("GPU 1 refused");
                assert_eq!(
                    (stopped.call, stopped.fault.as_ref().map(told)),
                    ("submit_record", Some(says(faults::FAILED))),
                    "{stopped:?}"
                );
                let streams: BTreeSet<u64> = take_calls()
                    .iter()
                    .filter_map(|c| match c {
                        Call::Launch { stream, .. } => Some(*stream),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    streams.len(),
                    1,
                    "{how:?}: GPU 0 alone has launches of the record"
                );
                assert_eq!(closed(run), Ok(()), "{how:?}");
            }
        },
    );
}

#[test]
fn a_failed_wait_on_the_only_record_stops_the_run() {
    alone("a_failed_wait_on_the_only_record_stops_the_run", || {
        for gpu in [0, 1] {
            let mut run = open(How::Eager);
            let sent = decode(&mut run, 4, 3).unwrap_or_else(|e| panic!("{e:?}"));
            faults::fail(gpu, Fault::EventWait, 0);
            let stopped = run.wait().expect_err("the wait failed");
            assert_eq!((stopped.record, stopped.call), (sent.record, "observe"));
            assert_eq!(stopped.fault.as_ref().map(told), Some(says(faults::FAILED)));
            assert!(
                run.in_flight() == 1 && run.read(sent.record).is_err(),
                "its tokens stay out of reach"
            );
            assert_eq!(closed(run), Ok(()));
        }
    });
}

#[test]
fn a_failed_drain_of_gpu_1_gives_both_gpus_up() {
    alone("a_failed_drain_of_gpu_1_gives_both_gpus_up", || {
        on_other_gpus(|| {
            let mut run = open(How::Replay);
            tokens(&mut run, 4, 3);
            faults::fail(1, Fault::StreamWait, 0);
            assert_eq!(closed(run), Err(says(faults::FAILED)));
        });
    });
}

/// Every graph of GPU 0 may be gone when GPU 1 keeps one: the close says so, and no communicator
/// ended.
#[test]
fn a_graph_that_gpu_1_does_not_destroy_fails_the_close() {
    alone(
        "a_graph_that_gpu_1_does_not_destroy_fails_the_close",
        || {
            on_other_gpus(|| {
                let mut run = open(How::Replay);
                tokens(&mut run, 4, 3);
                faults::fail(1, Fault::GraphDestroy, 0);
                assert_eq!(closed(run), Err(says(faults::FAILED)));
            });
        },
    );
}

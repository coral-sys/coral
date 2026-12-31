//! **Steps that take their token on the GPU**, on one and two fake GPUs (`support/two_gpus`, on
//! plans with `TokenModel::fed`): records run through the engine runner, call by call and as
//! replayed graphs, and each GPU's join reads the entry of the kept picks that the record names,
//! where the record before left it. On two GPUs only rank 0 samples, so rank 1 finds rank 0's
//! token. The fake sampler's tokens say whose they are, the fake RCCL moves the bytes of the
//! gather, and the fake join does what its source says. Compiled only with
//! `--cfg coral_fake_driver`.
//!
//! What it shows: that the plans and the engine keep the picks in one place on each GPU from one
//! record to the next, whatever the two records' classes and whatever runs between them. It shows
//! nothing about RCCL or a GPU. The session's own startup opens the plans; the run says itself
//! which row takes which entry, and the engine's writer puts that into the record's block.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_hip::HipBackend;
use coral_driver_hip::RCCL_INT32;
use coral_fake_driver::{all_without_loader_variables, told};
use coral_ffi_fakes::rccl::{mismatches, move_gathers, plant_gather, unpaired_waits, GatherFault};
use coral_ffi_fakes::recorder::take_calls;
use coral_op_dense::feed_token::FEED_FILLER;
use two_gpus::feed::{taken, Took};
use two_gpus::pick::{self, check_tokens, token, Mistake};
use two_gpus::run::{How, Part, Run, Work};
use two_gpus::small_that_feeds;
use std::sync::{Mutex, PoisonError};

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// No element type of RCCL's: no gather has it.
const NO_TYPE: i32 = -1;
/// The fakes are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// A row of the test's records: a request's prompt of 20 tokens, a token the host gives, or an
/// entry of the last picks.
#[derive(Clone, Copy, Debug)]
enum Row {
    Prompt,
    Host(u32),
    Entry(u32),
}

/// Submits a record of `rows`, one request each, and gives its step.
fn submit(run: &mut Run<'_, HipBackend>, rows: &[Row]) -> u64 {
    let prompt: Vec<u32> = (0..20).collect();
    let tokens: Vec<Vec<u32>> = rows
        .iter()
        .map(|r| match r {
            Row::Prompt => prompt.clone(),
            Row::Host(w) => vec![*w],
            Row::Entry(_) => vec![FEED_FILLER],
        })
        .collect();
    let pages: Vec<[u32; 2]> = (0..)
        .zip(rows)
        .map(|(r, _)| [2 * r + 1, 2 * r + 2])
        .collect();
    let parts: Vec<Part<'_>> = pages
        .iter()
        .zip(&tokens)
        .map(|(p, w)| Part {
            pages: p,
            start: 0,
            tokens: w,
        })
        .collect();
    let fed: Vec<Option<u32>> = rows
        .iter()
        .map(|r| {
            if let Row::Entry(e) = r {
                Some(*e)
            } else {
                None
            }
        })
        .collect();
    let sent = run
        .submit(&Work::Fed {
            parts: &parts,
            fed: &fed,
        })
        .unwrap_or_else(|e| panic!("{rows:?}: {e:?}"));
    sent.step.expect("a record of requests")
}

/// What the join must have taken on each GPU for a record of `rows` whose picks before are `picks`:
/// the first rows of its class.
fn wanted(rows: &[Row], picks: impl Fn(u32) -> i64) -> Vec<Took> {
    let each = rows.iter().flat_map(|r| match r {
        Row::Prompt => (0..20).map(Took::Leaf).collect(),
        Row::Host(w) => vec![Took::Leaf(i64::from(*w))],
        Row::Entry(e) => vec![Took::Pick(u64::from(*e), picks(*e))],
    });
    each.collect()
}

/// The launches of the join since the last look were one a GPU, and each took `want`.
fn check_taken(gpus: usize, want: &[Took], what: &str) {
    let took = taken();
    assert_eq!(
        took.iter().map(|(gpu, _)| *gpu).collect::<Vec<_>>(),
        (0..).take(gpus).collect::<Vec<i32>>(),
        "{what}"
    );
    for (gpu, rows) in &took {
        assert_eq!(&rows[..want.len()], want, "{what}, GPU {gpu}");
        assert!(
            rows[want.len()..].iter().all(|x| *x == Took::Leaf(0)),
            "{what}, GPU {gpu}: a row of no request"
        );
    }
}

/// The tokens of rank 0's sampler at `step`.
fn picks_of(step: u64) -> impl Fn(u32) -> i64 {
    move |entry| token(0, step, u64::from(entry))
}

fn every_fed_row_has_its_token(gpus: usize, how: How) {
    let small = small_that_feeds(gpus).unwrap_or_else(|e| panic!("{gpus} GPUs: {e}"));
    let mut run = Run::open(&small, how).unwrap_or_else(|e| panic!("{how:?}: {e}"));
    let _before = (take_calls(), taken());
    if gpus == 2 {
        // The test before may have asked for the gathers' bytes.
        move_gathers(NO_TYPE);
        without_the_gathers_bytes(&mut run);
        move_gathers(RCCL_INT32);
    }

    // Each record reads the picks of the one before it, in another order, from another class and
    // with the host's rows between.
    let records: [&[Row]; 7] = [
        &[Row::Prompt, Row::Prompt, Row::Prompt],
        &[Row::Entry(2), Row::Entry(0), Row::Entry(1)],
        &[Row::Host(7), Row::Entry(2), Row::Host(9), Row::Entry(0)],
        &[Row::Entry(3)],
        &[Row::Entry(0), Row::Prompt],
        &[Row::Entry(1), Row::Entry(1)],
        &[Row::Host(5)],
    ];
    for (i, rows) in records.iter().enumerate() {
        let what = format!("{how:?}, record {i}");
        let step = submit(&mut run, rows);
        let record = run
            .wait()
            .unwrap_or_else(|e| panic!("{e:?}"))
            .expect("a record");
        let picks = |e| {
            if step == 0 {
                panic!("no picks yet")
            } else {
                picks_of(step - 1)(e)
            }
        };
        check_taken(gpus, &wanted(rows, picks), &what);
        assert_eq!(
            check_tokens(step, &run.read(record).expect("the host's tokens")),
            Ok(()),
            "{what}"
        );
        assert_eq!(mismatches(&take_calls()), [] as [String; 0], "{what}");
    }

    nothing_between_moves_the_picks(&mut run, gpus);
    a_chain_in_flight(&mut run, gpus);
    a_wrong_pick_shows_on_every_gpu(&mut run, gpus);
    if gpus == 2 {
        a_wrong_gather_shows_on_its_gpu(&mut run);
    }
    assert_eq!(unpaired_waits(), [] as [String; 0]);
    assert_eq!(run.close().map_err(|f| told(&f)), Ok(()));
}

/// Control: while the fake RCCL moves no bytes, no GPU's join finds a sampled token. Rank 0 joins
/// from the gathered tokens too.
fn without_the_gathers_bytes(run: &mut Run<'_, HipBackend>) {
    let step = submit(run, &[Row::Prompt, Row::Prompt]);
    let _before = taken();
    let rows = [Row::Entry(1), Row::Entry(0)];
    submit(run, &rows);
    let (took, tokens) = (taken(), wanted(&rows, picks_of(step)));
    assert_eq!(took.len(), 2);
    for (gpu, rows) in &took {
        assert!(
            rows.iter()
                .zip(&tokens)
                .take(2)
                .all(|(got, want)| got != want),
            "GPU {gpu}: {:?}",
            &rows[..2]
        );
    }
    land(run);
    let _mine = take_calls();
}

/// Waits for every record on the way and reads its tokens, which gives its slots back.
fn land(run: &mut Run<'_, HipBackend>) {
    while let Some(record) = run.wait().unwrap_or_else(|e| panic!("{e:?}")) {
        // A table update has none.
        drop(run.read(record).ok());
    }
}

/// An update of the block table samples nothing: the record after it reads the picks from before
/// it.
fn nothing_between_moves_the_picks(run: &mut Run<'_, HipBackend>, gpus: usize) {
    let step = submit(run, &[Row::Host(3), Row::Host(4)]);
    run.submit(&Work::Table {
        first: 0,
        rows: &[&[1, 2]],
    })
    .unwrap_or_else(|e| panic!("{e:?}"));
    let _before = taken();
    let rows = [Row::Entry(1), Row::Entry(0)];
    submit(run, &rows);
    check_taken(gpus, &wanted(&rows, picks_of(step)), "after a table update");
    land(run);
}

/// Six records go out before the host has waited for any: each reads what the one before it left,
/// not what the host knows.
fn a_chain_in_flight(run: &mut Run<'_, HipBackend>, gpus: usize) {
    let mut step = submit(run, &[Row::Prompt, Row::Prompt]);
    let _before = taken();
    for i in 0..5 {
        let rows = [Row::Entry(i % 2), Row::Entry(1 - i % 2)];
        let next = submit(run, &rows);
        check_taken(
            gpus,
            &wanted(&rows, picks_of(step)),
            &format!("record {i} on the way"),
        );
        step = next;
    }
    assert_eq!(run.in_flight(), 6);
    land(run);
}

/// Control: a sampler that writes nothing, and one that swaps two rows, show in what every GPU's
/// join takes. On one GPU the sampler's buffer is the kept one, so the tokens of the step before
/// are still there; on two it is another, which later units use, and the gather sends what they
/// left.
fn a_wrong_pick_shows_on_every_gpu(run: &mut Run<'_, HipBackend>, gpus: usize) {
    let host = [Row::Host(1), Row::Host(2)];
    let rows = [Row::Entry(0), Row::Entry(1)];
    let mut planted = |mistake| {
        submit(run, &host);
        pick::plant(0, mistake);
        let step = submit(run, &host);
        let _before = taken();
        submit(run, &rows);
        let took = taken();
        land(run);
        assert_eq!(took.len(), gpus, "{mistake:?}");
        let first: Vec<Vec<Took>> = took.iter().map(|(_, rows)| rows[..2].to_vec()).collect();
        assert!(
            first
                .iter()
                .all(|x| *x == first[0] && *x != wanted(&rows, picks_of(step))),
            "{mistake:?}: {first:?}"
        );
        (step, first[0].clone())
    };
    let (step, took) = planted(Mistake::SwapsRows);
    assert_eq!(took, wanted(&rows, |e| picks_of(step)(1 - e)));
    let (step, took) = planted(Mistake::KeepsTheLast);
    assert_eq!(
        took == wanted(&rows, picks_of(step - 1)),
        gpus == 1,
        "{took:?}"
    );
}

/// Controls: a gather that leaves one GPU its old tokens, one that exchanges the ranks' parts, and
/// one that brings the tokens of the step before. Each shows in what the join takes, on the GPU
/// that it concerns and on no other: the two GPUs' tokens are compared one by one.
fn a_wrong_gather_shows_on_its_gpu(run: &mut Run<'_, HipBackend>) {
    let host = [Row::Host(1), Row::Host(2)];
    let rows = [Row::Entry(0), Row::Entry(1)];
    let faults = [
        (GatherFault::KeepsOld(0), [false, true]),
        (GatherFault::KeepsOld(1), [true, false]),
        (GatherFault::RanksExchanged, [false, false]),
        (GatherFault::TheOneBefore, [false, false]),
    ];
    for (fault, right) in faults {
        submit(run, &host);
        plant_gather(fault);
        let step = submit(run, &host);
        let _before = taken();
        submit(run, &rows);
        let took = taken();
        land(run);
        let (now, old) = (
            wanted(&rows, picks_of(step)),
            wanted(&rows, picks_of(step - 1)),
        );
        assert_eq!(took.len(), 2, "{fault:?}");
        for ((gpu, rows), right) in took.iter().zip(right) {
            assert_eq!(
                rows[..2] == now,
                right,
                "{fault:?}, GPU {gpu}: {:?}",
                &rows[..2]
            );
            // What the wrong ones took: the step before's tokens, but where the other rank's part
            // is, which holds no sampler's.
            let is_old = !right && fault != GatherFault::RanksExchanged;
            assert_eq!(
                rows[..2] == old,
                is_old,
                "{fault:?}, GPU {gpu}: {:?}",
                &rows[..2]
            );
        }
    }
}

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        body();
    }
}

#[test]
fn on_one_gpu_call_by_call() {
    alone("on_one_gpu_call_by_call", || {
        every_fed_row_has_its_token(1, How::Eager)
    });
}

#[test]
fn on_one_gpu_replayed() {
    alone("on_one_gpu_replayed", || {
        every_fed_row_has_its_token(1, How::Replay)
    });
}

#[test]
fn on_two_gpus_call_by_call() {
    alone("on_two_gpus_call_by_call", || {
        every_fed_row_has_its_token(2, How::Eager)
    });
}

#[test]
fn on_two_gpus_replayed() {
    alone("on_two_gpus_replayed", || {
        every_fed_row_has_its_token(2, How::Replay)
    });
}

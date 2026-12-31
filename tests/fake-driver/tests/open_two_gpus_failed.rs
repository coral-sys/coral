//! **The MI210's startup on two fake GPUs when a GPU, the collective library or a join fails** (the
//! rest is in `open_two_gpus.rs`). A refusal once a GPU is open closes it and says so, and the
//! right config then opens again. Two exceptions stay claimed: a GPU that does not close, and GPU 0
//! after the refused join, which is still in the vendor's call then.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_runtime_plugin::plugin::backend::DRIVER_FAILED;
use coral_backend_gpu::backend::{refusal, REFUSED_DRAIN_UNFINISHED};
use coral_backend_gpu::device::comm::JOIN_LIMIT;
use coral_fake_driver::fake_collectives_edited;
use coral_ffi_fakes::faults;
use coral_ffi_fakes::rccl::{set_joins, waiting_joins, Join};
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_device_mi210::pins::RCCL;
use coral_plan_schema::open::OpenRefusedWire;
use coral_runtime_requests::FaultWire;
use startup::{alone, open_with_refusal, opens_again, Case, GOOD};
use std::sync::mpsc;
use std::time::Duration;

#[path = "support/open_two_gpus.rs"]
mod startup;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The device memory that `calls` allocated, and what they freed of it, each in the order of the
/// calls.
fn memory(calls: &[Call]) -> (Vec<u64>, Vec<u64>) {
    let made: Vec<u64> = calls
        .iter()
        .filter_map(|c| {
            if let Call::Malloc(at, _) = c {
                Some(*at)
            } else {
                None
            }
        })
        .collect();
    let freed = calls.iter().filter_map(|c| {
        if let Call::Free(at) = c {
            Some(*at)
        } else {
            None
        }
    });
    (made.clone(), freed.filter(|at| made.contains(at)).collect())
}

/// Every step after GPU 0 is open, refused: GPU 1 does not open; the collective library does not;
/// it gives no id for the group. The refusal says of each open GPU that it was closed, its memory
/// was freed once, and both GPUs open again.
#[test]
fn a_refusal_after_gpu_0_is_open_gives_both_gpus_back() {
    alone("a_refusal_after_gpu_0_is_open_gives_both_gpus_back", || {
        let steps = [
            (Case { lost: Some(0), ..GOOD }, "GPU 0 did not open: it is lost", vec![]),
            (Case { lost: Some(1), ..GOOD }, "GPU 1 did not open: it is lost; GPU 0 was closed", vec![0]),
            (
                Case { collectives: |_, _| Err("no library".into()), ..GOOD },
                "no library; GPU 0 was closed; GPU 1 was closed",
                vec![0, 1],
            ),
            (
                Case { collectives: |_, _| fake_collectives_edited(RCCL, |e| e.get_unique_id = no_id), ..GOOD },
                "the collective library gave no id for the group; GPU 0 was closed; GPU 1 was closed",
                vec![0, 1],
            ),
        ];
        for (case, want, opened) in steps {
            let _before = take_calls();
            let (refused, gpus) = open_with_refusal(case);
            let (made, freed) = memory(&take_calls());
            assert_eq!((made.len(), &freed), (opened.len(), &made), "{want}");
            let (why, closed) = refused.map_or((None, Ok(())), |(why, closed)| (Some(why), closed));
            assert_eq!(closed, Ok(()), "{want}: every GPU came to rest");
            assert!(
                matches!(&why, Some(OpenRefusedWire::Device { why }) if why == want),
                "{want}: {why:?}"
            );
            assert_eq!(gpus, opened, "{want}");
        }
        opens_again();
    });
}

/// An RCCL that gives no id.
unsafe extern "C" fn no_id(_: *mut coral_driver_ffi::coll_lib::UniqueId) -> std::ffi::c_int {
    1
}

/// **A GPU that does not close is held, and the refusal says so after its own reason**: the wait
/// for GPU 0 fails after the collective library was refused, or takes its whole limit after GPU 1
/// was. Nothing of GPU 0 is freed, and GPU 1, if it was open, is closed all the same. Each on a
/// thread of its own, which has fake GPUs of its own.
#[test]
fn a_gpu_that_does_not_close_after_a_refusal_is_held_and_named() {
    alone(
        "a_gpu_that_does_not_close_after_a_refusal_is_held_and_named",
        || {
            let refused = |case: Case, code: Option<i32>| {
                let _before = take_calls();
                let (why, gpus) = std::thread::spawn(|| open_with_refusal(case))
                    .join()
                    .unwrap_or_else(|_| panic!("startup panicked"));
                let Some((OpenRefusedWire::Device { why }, closed)) = why else {
                    panic!("{why:?}")
                };
                let Err(FaultWire::Device { cause: Some(cause) }) = closed else {
                    panic!("GPU 0 is held: {closed:?}")
                };
                assert_eq!(
                    (cause.device, cause.code),
                    (Some(0), code),
                    "GPU 0's own fault"
                );
                let (made, freed) = memory(&take_calls());
                assert_eq!(
                    (made.len(), freed.as_slice()),
                    (gpus.len(), &made[1..]),
                    "all but GPU 0's memory is freed"
                );
                why
            };
            let held = |why: &str| {
                format!("; GPU 0 did not close: {why}, and is held until the process ends")
            };
            faults::fail(0, faults::Call::StreamWait, 0);
            let why = refused(
                Case {
                    collectives: |_, _| Err("no library".into()),
                    ..GOOD
                },
                Some(faults::FAILED),
            );
            assert_eq!(
                why,
                format!(
                    "no library{}; GPU 1 was closed",
                    held(&format!("{DRIVER_FAILED}, code {}", faults::FAILED))
                )
            );
            // The limit is ours, so there is no code of the driver.
            let ours = refusal(REFUSED_DRAIN_UNFINISHED)
                .expect("a refusal of the backend")
                .1;
            let why = refused(
                Case {
                    lost: Some(1),
                    stuck: Some(Duration::from_millis(100)),
                    ..GOOD
                },
                None,
            );
            assert_eq!(why, format!("GPU 1 did not open: it is lost{}", held(ours)));
        },
    );
}

/// **A GPU whose own startup failed once its runtime was open is held too, when it did not come to
/// rest**: the refusal says so, with the driver's code, and GPU 0 is closed all the same. Control:
/// `a_refusal_after_gpu_0_is_open_gives_both_gpus_back`, where the lost GPU was never open.
#[test]
fn a_gpu_whose_own_initialization_left_it_running_is_held() {
    alone(
        "a_gpu_whose_own_initialization_left_it_running_is_held",
        || {
            for lost in [0, 1] {
                let (refused, gpus) = open_with_refusal(Case {
                    lost: Some(lost),
                    held: Some(faults::FAILED),
                    ..GOOD
                });
                let Some((OpenRefusedWire::Device { why }, closed)) = refused else {
                    panic!("{refused:?}")
                };
                let Err(FaultWire::Device { cause: Some(cause) }) = closed else {
                    panic!("GPU {lost} is held: {closed:?}")
                };
                assert_eq!(
                    (cause.device, cause.code),
                    (u32::try_from(lost).ok(), Some(faults::FAILED)),
                    "its own fault"
                );
                let others = if lost == 1 { "; GPU 0 was closed" } else { "" };
                assert_eq!(
                    (why, gpus.len()),
                    (
                        format!("GPU {lost} did not open: it is lost{others}"),
                        usize::from(lost == 1)
                    )
                );
                opens_again();
            }
        },
    );
}

/// How long startup with a refused join may take: far more than it needs, and less than
/// [`JOIN_LIMIT`], so a GPU 0 that nobody wakes is a failure and not a slow pass.
const WITHIN: Duration = Duration::from_secs(60);

/// GPU 1's join is refused while GPU 0 waits in the vendor's call for it, as RCCL's joins wait:
/// startup comes back with rank 1's own code, though GPU 0's call never returns, and names GPU 0's
/// place as held. On a thread of its own, which has fake GPUs of its own: GPU 0 is given up and
/// stays claimed.
#[test]
fn a_join_refused_on_gpu_1_is_a_refusal_and_not_a_hang() {
    alone(
        "a_join_refused_on_gpu_1_is_a_refusal_and_not_a_hang",
        || {
            assert!(WITHIN < JOIN_LIMIT);
            set_joins(&[Join::Waits, Join::Refused(Duration::from_secs(5))]);
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || tx.send(open_with_refusal(GOOD)).is_ok());
            let (why, gpus) = rx
                .recv_timeout(WITHIN)
                .unwrap_or_else(|_| panic!("still waiting after {WITHIN:?}"));
            let Some((OpenRefusedWire::Startup { why, numbers }, closed)) = &why else {
                panic!("{why:?}")
            };
            assert!(closed.is_err(), "GPU 0 is held: {closed:?}");
            assert_eq!(
            (why.as_str(), numbers.as_slice()),
            (
                "the vendor's call failed: place, code, and each place whose device is held until the process ends (GPU 0)",
                &[1, faults::FAILED.into(), 0][..]
            )
        );
            assert_eq!(gpus, [0, 1]);
            assert_eq!(waiting_joins(), 1, "GPU 0 is still in the vendor's call");
        },
    );
}

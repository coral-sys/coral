//! **The MI210's startup on the fake GPU** (`coral_fake_driver::startup`): the one-GPU plans of a
//! small Llama 3.1 with a whole checkpoint of zeros (`coral_fake_driver::small`), on stand-in files
//! under pins of their own (`coral_fake_driver::stand_in`), with the plans' own contracts on the
//! target's list. The right config opens and closes, twice, and the GPU is free again after a call
//! that panicked, a session that lost its state and a missing kernel. The refusals before a device
//! opens are in `open_mi210_refused.rs`. What it shows is our code's checks and their order,
//! nothing about a kernel or a weight.
#![cfg(coral_fake_driver)]
use coral_fake_driver::stand_in::copy_of;
use coral_fake_driver::startup::open_on_fake;
use coral_fake_driver::without_loader_variables;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire};
use coral_runtime_requests::FaultWire;
use startup::{files, gpu, open, OBJECTS, RIGHT};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[path = "support/open_mi210.rs"]
mod startup;

#[test]
fn the_right_config_opens_and_closes_and_opens_again() -> Result<(), String> {
    if !without_loader_variables("the_right_config_opens_and_closes_and_opens_again")? {
        return Ok(());
    }
    let _held = gpu();
    // The second one finds the GPU free: the first close gave it back.
    for _ in 0..2 {
        let (why, opened) = open(|_, _| ())?;
        assert!(why.is_none(), "{why:?}");
        assert_eq!(opened, 1);
    }
    Ok(())
}

/// **A call that panics while it holds the open target loses it, and the GPU is free again**: the
/// stack that unwinds drops the target, whose devices wait for their streams and then free. No call
/// of the session itself can be made to panic from outside, so this holds the whole session as each
/// of its calls holds the target. Control: while it is held, a second open is refused.
#[test]
#[allow(clippy::panic, reason = "the planted panic")]
fn a_call_that_panics_loses_the_target_and_gives_the_gpu_back() -> Result<(), String> {
    if !without_loader_variables("a_call_that_panics_loses_the_target_and_gives_the_gpu_back")? {
        return Ok(());
    }
    let _held = gpu();
    let (c, by) = RIGHT.as_ref().map_err(Clone::clone)?;
    let opened = open_on_fake(c.clone(), copy_of(by), |ordinal, kernels, matrix| {
        coral_fake_driver::register_kernels(kernels);
        coral_fake_driver::fake_device(ordinal, matrix)
    });
    let mut state = Some(opened.map_err(|why| format!("{why:?}"))?);
    let (why, _) = open(|_, _| ())?;
    assert!(
        matches!(why, Some(OpenRefusedWire::Device { .. })),
        "control: the GPU is held: {why:?}"
    );
    let call = catch_unwind(AssertUnwindSafe(|| {
        let _taken = state.take();
        panic!("planted")
    }));
    assert!(
        call.is_err() && state.is_none(),
        "nothing is left for a later call"
    );
    let (why, opened) = open(|_, _| ())?;
    assert!(
        why.is_none() && opened == 1,
        "the GPU is free again: {why:?}"
    );
    Ok(())
}

/// A session whose call panicked, as the unwinding leaves it: every later call is refused, twice
/// too, and the GPU is free.
#[test]
fn a_session_without_its_state_refuses_every_call() -> Result<(), String> {
    if !without_loader_variables("a_session_without_its_state_refuses_every_call")? {
        return Ok(());
    }
    let _held = gpu();
    let (c, by) = RIGHT.as_ref().map_err(Clone::clone)?;
    let opened = open_on_fake(c.clone(), copy_of(by), |ordinal, kernels, matrix| {
        coral_fake_driver::register_kernels(kernels);
        coral_fake_driver::fake_device(ordinal, matrix)
    });
    let mut s = opened.map_err(|why| format!("{why:?}"))?;
    assert!(
        s.broken().is_none() && s.opened_with().is_some(),
        "control: it has its state"
    );
    s.lose_the_state();
    assert_eq!(s.broken(), Some(FaultWire::Panicked));
    assert_eq!((s.opened_with(), s.opened_with()), (None, None));
    assert_eq!(s.broken(), Some(FaultWire::Panicked));
    assert_eq!(s.close().err(), Some(FaultWire::Panicked));
    assert!(open(|_, _| ())?.0.is_none(), "the GPU is free again");
    Ok(())
}

/// A missing code object is found by the plan's first launch that needs it, before a device opens:
/// the right config opens after it.
#[test]
fn a_launch_whose_object_is_missing_is_refused() -> Result<(), String> {
    if !without_loader_variables("a_launch_whose_object_is_missing_is_refused")? {
        return Ok(());
    }
    let _held = gpu();
    let one_less = |c: &mut OpenConfig| drop(files(c, OBJECTS).pop());
    for (n, edit) in [one_less as fn(&mut OpenConfig), |c| {
        files(c, OBJECTS).clear()
    }]
    .into_iter()
    .enumerate()
    {
        let (why, opened) = open(|c, _| edit(c))?;
        let none = "a launch: no file that was opened has the code of a launch (plan ";
        let named = matches!(&why, Some(OpenRefusedWire::Files { group, why }) if group == "kernel manifests" && why.starts_with(none));
        assert!(named, "case {n}: {why:?}");
        assert_eq!(opened, 0, "case {n}");
    }
    assert!(open(|_, _| ())?.0.is_none());
    Ok(())
}

//! **The hardware probe `replay_cost` on two fake GPUs that take time** (compiled only with
//! `--cfg coral_fake_driver`): its measurement
//! (`tests/hardware/simt-capture/src/replay_cost/cost.rs`) must find what is planted in the fake's
//! launch call. The call costs the host 160 us when a collective is in the graph, the graph starts
//! only when the call returns, and the call waits for nothing, for a free GPU, or for the event
//! after its upload. A step sent ahead hides the cost in the first case, never in the second, and
//! in the third only without an upload and that event.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_gpu::pack::{kernel_args, Slot};
use coral_fake_driver::{fake_collectives, fake_device_with, without_loader_variables};
use coral_driver_ffi::Handle;
use coral_ffi_fakes::gpu_time::{self, Blocks, Takes};
use coral_ffi_fakes::graph::register_params_on;
use cost::{line, median, or, Cell, Clock, Found, Launch, Plan, Rig, Shape};
use std::ffi::c_int;
use std::time::Duration;

#[path = "../../hardware/simt-capture/src/replay_cost/cost.rs"]
#[allow(
    dead_code,
    reason = "the fake moves no bytes, so what checks them is not called here"
)]
mod cost;

/// What things take, in microseconds: a graph, the call that launches one, an upload, the host's
/// other work of a step, and what is planted before every second step.
const GRAPH: u64 = 4000;
const CALL: u64 = 160;
const COPY: u64 = 5;
const HOST: u64 = 300;
const PLANT: u64 = 200;
const SHAPE: Shape = Shape {
    name: "30 kernels, 6 collectives",
    kernels: 30,
    collectives: 6,
    gpus: 2,
};
const BARE: Shape = Shape {
    name: "30 kernels",
    kernels: 30,
    collectives: 0,
    gpus: 2,
};
const SYMBOL: &str = "coral_fake_norm";

const ALONE: Cell = Cell {
    first: 0,
    ahead: false,
    events: true,
};
const AHEAD: Cell = Cell {
    ahead: true,
    ..ALONE
};
const NO_EVENT: Cell = Cell {
    events: false,
    ..AHEAD
};

/// The kernel's three 8-byte parameters (HIP gives no parameter info; the fake runtime takes it
/// from here).
unsafe extern "C" fn three_words(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i >= 3 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (8 * i, 8) };
    0
}

/// The fake GPU's clock, which only the calls move: the times are the same on every machine.
struct Fake;

impl Clock for Fake {
    fn now(&self) -> Duration {
        gpu_time::now()
    }
    fn work(&self, d: Duration) {
        gpu_time::work(d);
    }
}

fn measured(rig: &mut Rig, blocks: Blocks, s: &Shape, cells: &[Cell]) -> Vec<Found> {
    let us = Duration::from_micros;
    gpu_time::set(Some(Takes {
        graph: us(GRAPH),
        call: us(CALL),
        blocks,
        copy: us(COPY),
    }));
    let plan = Plan {
        steps: 40,
        host: us(HOST),
        plant: us(PLANT),
    };
    let found = rig
        .measure(s, cells, &plan, &Fake)
        .unwrap_or_else(|e| panic!("{blocks:?}: {e}"));
    for (c, f) in cells.iter().zip(&found) {
        println!("{blocks:?} | {}", line(s, c, f));
    }
    found
}

/// The middle of `v` is `want` microseconds, but for the rounding of the vendor's `float`
/// milliseconds.
fn is(what: &str, v: &[f64], want: u64) {
    let got = median(v);
    assert!(
        (got - want as f64).abs() < 0.5,
        "{what}: {got} us, not {want}"
    );
}

#[test]
fn what_is_planted_in_the_launch_is_found() {
    if !without_loader_variables("what_is_planted_in_the_launch_is_found")
        .unwrap_or_else(|e| panic!("{e}"))
    {
        return;
    }
    let devs = [0, 1].map(|gpu| {
        register_params_on(gpu, SYMBOL, &[8, 8, 8]);
        fake_device_with(gpu, |syms| syms.func_get_param_info = Some(three_words))
            .expect("a fake GPU")
    });
    let kernel = |dev: &mut coral_backend_hip::HipGpu, at: [u64; 3]| {
        let code = b"a fake norm\0";
        let id = or(
            "a load",
            dev.load(
                code,
                &coral_tcb::digest::sha256(code),
                c"coral_fake_norm",
                [1; 3],
                0,
            ),
        )?;
        Ok(Launch {
            id,
            args: or("the arguments", kernel_args(&at.map(Slot::Ptr), &[8, 8, 8]))?,
            grid: [1; 3],
        })
    };
    let mut rig = Rig::join(
        devs.into(),
        fake_collectives().expect("the fake RCCL"),
        1,
        &kernel,
    )
    .expect("a rig");

    // The call queues. Alone both calls cost the host, the second GPU's launch waits for the
    // first's, and each graph starts only when its call returns, which the events count as the
    // graph's time: only the time after a running step tells the graph's own.
    let swapped = Cell { first: 1, ..ALONE };
    let found = measured(
        &mut rig,
        Blocks::Never,
        &SHAPE,
        &[ALONE, swapped, AHEAD, NO_EVENT],
    );
    let [alone, other, ahead, bare] = found.as_slice() else {
        panic!("four cells")
    };
    for (f, first, second) in [(alone, 0, 1), (other, 1, 0)] {
        for t in &f.plain {
            is("a call alone", &t.call, CALL);
            is("a step alone", &t.period, HOST + 2 * CALL + GRAPH);
        }
        is("the first launch waits for none", &f.plain[first].pause, 0);
        is(
            "the second launch waits for the first call",
            &f.plain[second].pause,
            CALL - COPY,
        );
        is(
            "the hidden start is in the graph's time",
            &f.plain[second].graph,
            CALL + GRAPH,
        );
        is("the gap is the host's work", &f.plain[second].gap, HOST);
        is(
            "what is planted shows in the gap",
            &f.planted[second].gap,
            HOST + PLANT,
        );
    }
    for t in ahead.plain.iter().chain(&ahead.planted) {
        is("a call ahead", &t.call, CALL);
        is("no gap behind a running step, planted or not", &t.gap, 0);
        is("no pause either", &t.pause, 0);
        is("the graph's own time", &t.graph, GRAPH);
        is("a step ahead", &t.period, COPY + GRAPH);
    }
    for t in &bare.plain {
        is(
            "a step ahead without an upload and its events",
            &t.period,
            GRAPH,
        );
    }
    assert!(
        [ahead, bare]
            .iter()
            .all(|f| f.sent > 0 && f.sent_while_busy == f.sent),
        "the step before always still ran"
    );

    // Control: without a collective the call costs nothing.
    let found = measured(&mut rig, Blocks::Never, &BARE, &[ALONE]);
    for t in &found[0].plain {
        is("a call with no collective", &t.call, 0);
        is("a step with no collective", &t.period, HOST + COPY + GRAPH);
    }

    // The call waits until the GPU is free: a step sent ahead pays for its call, with an upload and
    // its event before it and without.
    for (f, copy) in measured(&mut rig, Blocks::ForTheGpu, &SHAPE, &[AHEAD, NO_EVENT])
        .iter()
        .zip([COPY, 0])
    {
        assert_eq!(
            f.sent_while_busy, 0,
            "no step still ran after the last call"
        );
        for t in &f.plain {
            is(
                "a step whose call waits for the GPU",
                &t.period,
                copy + CALL + GRAPH,
            );
        }
    }

    // The call waits for the event after its upload: the same, but not without the two.
    let found = measured(&mut rig, Blocks::ForItsEvent, &SHAPE, &[AHEAD, NO_EVENT]);
    for (with, without) in found[0].plain.iter().zip(&found[1].plain) {
        is(
            "a step whose call waits for its event",
            &with.period,
            COPY + CALL + GRAPH,
        );
        is("a step with no such event", &without.period, GRAPH);
    }
    assert!(found[0].sent_while_busy == 0 && found[1].sent_while_busy == found[1].sent);

    gpu_time::set(None);
    rig.close().expect("the close");
}

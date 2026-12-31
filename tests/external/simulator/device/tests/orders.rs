//! **The order of work.** Six steps on two queues, all handed over before the host waits for any;
//! the seed picks the order in which they run. Whatever it picks, the value read back is the one
//! that plain Rust computes. The orders seen are held against a list that this file makes from the
//! waits by itself. Without the one wait between the queues the same program goes wrong under some
//! seed.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_plugin::plugin::backend::{DeviceCollective, DeviceStream, Drained, PackIn, Waits};
use external_simulator::backend::{Packed, Ticket, Whole};
use external_simulator::kernels::{AFFINE, SUM};
use external_simulator::machine::Machine;
use external_simulator::session::{frame, launch, row_of, session, Arg, Session};
use external_simulator_client::tokens::nothing_seen;
use external_simulator_client::{one_after_other, settle, Work};
use std::collections::BTreeSet;
use vstd::prelude::Ghost;

const LEFT: [u32; 4] = [1, 2, 3, u32::MAX];
const RIGHT: [u32; 4] = [10, 20, 30, 40];
const SEEDS: u64 = 200;

/// Each step's queue and the step that it names in a wait: upload 0 and launch 3 on queue 0; upload
/// 1, launch 2, the sum 4 and the readback 5 on queue 1.
const STEPS: [(u32, Option<usize>); 6] = [
    (0, None),
    (1, None),
    (1, None),
    (0, None),
    (1, Some(3)),
    (1, None),
];

/// Every order of the steps in which each comes after the earlier ones of its queue and after the
/// one it waits for. `wait`: whether the sum's wait counts.
fn allowed(wait: bool) -> BTreeSet<Vec<usize>> {
    fn grow(so_far: &mut Vec<usize>, wait: bool, all: &mut BTreeSet<Vec<usize>>) {
        if so_far.len() == STEPS.len() {
            all.insert(so_far.clone());
        }
        for (next, (queue, after)) in STEPS.into_iter().enumerate() {
            let earlier = (0..next)
                .filter(|i| STEPS[*i].0 == queue)
                .chain(after.filter(|_| wait));
            if !so_far.contains(&next) && earlier.into_iter().all(|i| so_far.contains(&i)) {
                so_far.push(next);
                grow(so_far, wait, all);
                so_far.pop();
            }
        }
    }
    let mut all = BTreeSet::new();
    grow(&mut vec![], wait, &mut all);
    all
}

fn after<'t>(device: &'t [&'t Ticket]) -> Waits<'t, Whole> {
    Waits {
        device,
        host: nothing_seen(),
        sid: Ghost::assume_new(),
    }
}

/// The program's three launches: `left * 3 + 7`, `right * 5 + 1`, and the sum of the two results.
/// Buffers: left, right, the two results, the sum.
fn packed(s: &mut Session) -> [Packed; 3] {
    let f = frame(&s.buffers);
    let row = row_of(0);
    let n = Arg::Word(4);
    let affine = |from, to, times, plus| {
        launch(
            row,
            &AFFINE,
            &[
                Arg::At(from, 0),
                Arg::At(to, 0),
                Arg::Word(4),
                Arg::Word(times),
                Arg::Word(plus),
            ],
        )
    };
    let sum = launch(row, &SUM, &[Arg::At(2, 0), Arg::At(3, 0), Arg::At(4, 0), n]);
    [affine(0, 2, 3, 7), affine(1, 3, 5, 1), sum].map(|l| {
        let x = PackIn {
            launches: &[l],
            frame: &f,
        };
        s.devices[0].pack(&x).expect("a good launch")
    })
}

/// Runs the program once: the words read back, and the order in which the steps ran.
fn run(seed: u64, wait: bool) -> (Vec<u32>, Vec<usize>) {
    let machine = Machine::of(1, seed);
    let mut s = session(&machine, 1, &[(0, 4); 5], &[(0, 4); 3]);
    let [scaled, moved, sum] = packed(&mut s);
    let (back, right, left) = (
        s.slots.pop().expect("a slot"),
        s.slots.pop().expect("a slot"),
        s.slots.pop().expect("a slot"),
    );
    let (left, right) = (s.fill(0, left, &LEFT), s.fill(0, right, &RIGHT));
    let b = &mut s.devices[0];
    let mut tickets = vec![
        b.upload(0, Ghost::assume_new(), left, &s.buffers[0], &after(&[]))
            .map_err(|e| e.0)
            .expect("step 0"),
        b.upload(1, Ghost::assume_new(), right, &s.buffers[1], &after(&[]))
            .map_err(|e| e.0)
            .expect("step 1"),
        b.launch(1, Ghost::assume_new(), &moved, &after(&[]), true)
            .expect("step 2")
            .expect("a ticket"),
    ];
    let first = Work {
        queue: 0,
        at: Ghost::assume_new(),
        op: &scaled,
    };
    let second = Work {
        queue: 1,
        at: Ghost::assume_new(),
        op: &sum,
    };
    if wait {
        let (x, y) = one_after_other(b, first, second)
            .map_err(|e| e.0)
            .expect("steps 3 and 4");
        tickets.extend([x, y]);
    } else {
        for w in [first, second] {
            tickets.push(
                b.launch(w.queue, w.at, w.op, &after(&[]), true)
                    .expect("a launch")
                    .expect("a ticket"),
            );
        }
    }
    let read = b
        .read_into(1, Ghost::assume_new(), &s.buffers[4], back, &after(&[]))
        .map_err(|e| e.0)
        .expect("step 5");
    assert_eq!(
        (machine.handed_over(), machine.ran().len()),
        (6, 0),
        "nothing runs before the host waits"
    );
    let back = settle(b, read)
        .map_err(|e| e.0)
        .expect("the readback ended")
        .expect("its slot");
    for t in tickets {
        assert!(settle(b, t).is_ok(), "work that was handed over ends");
    }
    let words = s.read(0, back);
    let order = machine.ran();
    s.close().expect("the device comes to rest");
    (words, order)
}

/// What the program means, in plain Rust.
fn expected() -> Vec<u32> {
    let sum = |(l, r): (&u32, &u32)| {
        l.wrapping_mul(3)
            .wrapping_add(7)
            .wrapping_add(r.wrapping_mul(5).wrapping_add(1))
    };
    LEFT.iter().zip(&RIGHT).map(sum).collect()
}

#[test]
fn every_allowed_order_comes_and_gives_one_value() {
    let mut seen = BTreeSet::new();
    for seed in 0..SEEDS {
        let (words, order) = run(seed, true);
        assert_eq!(words, expected(), "seed {seed}, order {order:?}");
        seen.insert(order);
    }
    println!("{} orders seen: {seen:?}", seen.len());
    assert!(
        seen.len() > 1,
        "a device that always runs in one order shows nothing"
    );
    assert_eq!(
        seen,
        allowed(true),
        "the orders that the queues and the wait allow, and no other"
    );
}

/// **A demonstration, no refusal**: the device does what it is told. With the wait left out the sum
/// may run before one of its inputs is there. Then the readback has another value.
#[test]
fn without_the_wait_some_order_gives_another_value() {
    let early: Vec<u32> = RIGHT
        .iter()
        .map(|r| r.wrapping_mul(5).wrapping_add(1))
        .collect();
    assert_ne!(
        early,
        expected(),
        "the launch that is late writes other words than the zeros before it"
    );
    let (mut wrong, mut seen) = (0, BTreeSet::new());
    for seed in 0..SEEDS {
        let (words, order) = run(seed, false);
        let place = |step| {
            order
                .iter()
                .position(|s| *s == step)
                .expect("every step ran")
        };
        let sum_first = place(4) < place(3);
        assert_eq!(
            words,
            if sum_first { early.clone() } else { expected() },
            "seed {seed}, order {order:?}"
        );
        wrong += usize::from(sum_first);
        seen.insert(order);
    }
    println!(
        "without the wait: {wrong} of {SEEDS} runs read another value, {} orders seen",
        seen.len()
    );
    assert!(wrong > 0, "no seed showed the missing wait");
    assert!(seen.is_subset(&allowed(false)) && !seen.is_subset(&allowed(true)));
}

/// The host asks and does not wait: work that was handed over is still pending, and a later
/// question finds it done.
#[test]
fn work_is_pending_until_the_device_ran_it() {
    let mut s = session(&Machine::of(1, 0), 1, &[(0, 4); 5], &[]);
    let [scaled, ..] = packed(&mut s);
    let b = &mut s.devices[0];
    let first = b
        .launch(0, Ghost::assume_new(), &scaled, &after(&[]), true)
        .expect("a launch")
        .expect("a ticket");
    let second = b
        .launch(0, Ghost::assume_new(), &scaled, &after(&[]), true)
        .expect("a launch")
        .expect("a ticket");
    assert!(
        b.host_query(&second).expect("a query").is_none(),
        "one step ran, and it was the first"
    );
    assert!(b.host_query(&second).expect("a query").is_some());
    assert!(settle(b, first).is_ok() && settle(b, second).is_ok());
    s.close().expect("the device comes to rest");
}

/// **The end of a handle with work that nobody waited for**: `drain`, `close` and Coral's own close
/// come back when all of it has run. `abandon` waits for nothing: all of it is still pending.
#[test]
fn a_drain_and_a_close_run_what_is_pending_and_abandon_does_not() {
    let after_the_end = |end: fn(Session)| {
        let machine = Machine::of(1, 3);
        let mut s = session(&machine, 1, &[(0, 4); 5], &[]);
        let work = packed(&mut s);
        for (queue, op) in work.iter().enumerate() {
            let t = s.devices[0].launch(queue as u32, Ghost::assume_new(), op, &after(&[]), true);
            // The ticket goes unused: nobody can wait for this launch any more.
            drop(t.expect("a launch").expect("a ticket"));
        }
        assert_eq!(
            (machine.handed_over(), machine.ran().len()),
            (3, 0),
            "all three are pending"
        );
        end(s);
        machine.ran().len()
    };
    let drained =
        after_the_end(|mut s| assert_eq!(s.devices[0].drain().expect("a drain"), Drained::Clean));
    assert_eq!(drained, 3, "a drain");
    let closed = after_the_end(|mut s| s.devices.remove(0).close().expect("a close"));
    assert_eq!(closed, 3, "the handle's own close");
    let ended = after_the_end(|s| s.close().expect("a close"));
    assert_eq!(ended, 3, "Coral's own close of the session");
    let given_up = after_the_end(|mut s| {
        assert!(
            s.devices[0].abort_comm().is_ok(),
            "`abandon` takes a handle that has ended"
        );
        s.devices.remove(0).abandon();
    });
    assert_eq!(given_up, 0, "`abandon` waits for nothing");
}

/// Two devices of one session: a launch on one waits for a launch on the other.
#[test]
fn a_wait_across_two_devices_is_kept() {
    let orders = |wait: bool| -> BTreeSet<Vec<usize>> {
        let one = |seed| {
            let machine = Machine::of(2, seed);
            let mut s = session(&machine, 2, &[(0, 4), (0, 4), (1, 4), (1, 4)], &[]);
            let f = frame(&s.buffers);
            let on = |device: usize, from: u64| {
                let args = [
                    Arg::At(from, 0),
                    Arg::At(from + 1, 0),
                    Arg::Word(4),
                    Arg::Word(1),
                    Arg::Word(1),
                ];
                launch(row_of(device), &AFFINE, &args)
            };
            let x = PackIn {
                launches: &[on(0, 0), on(1, 2)],
                frame: &f,
            };
            let (there, here) = s.devices.split_at_mut(1);
            let (there, here) = (&mut there[0], &mut here[0]);
            let (p, q) = (
                there.pack(&x).expect("its own launch"),
                here.pack(&x).expect("its own launch"),
            );
            let t = there
                .launch(0, Ghost::assume_new(), &p, &after(&[]), true)
                .expect("a launch")
                .expect("a ticket");
            let tickets = [&t];
            let w = if wait { after(&tickets) } else { after(&[]) };
            let u = here
                .launch(0, Ghost::assume_new(), &q, &w, true)
                .expect("a launch")
                .expect("a ticket");
            assert!(settle(here, u).is_ok() && settle(there, t).is_ok());
            s.close().expect("both devices come to rest");
            machine.ran()
        };
        (0..SEEDS).map(one).collect()
    };
    assert_eq!(orders(true), BTreeSet::from([vec![0, 1]]));
    assert_eq!(
        orders(false),
        BTreeSet::from([vec![0, 1], vec![1, 0]]),
        "control: without the wait either may be first"
    );
}

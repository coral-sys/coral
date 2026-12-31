//! **Copies between the host and the GPU go to the driver together, and nothing can tell**
//! (`std/backends/gpu/src/device/gathered.rs`; compiled only with `--cfg coral_fake_driver`, on the
//! recording fake vendor, whose one call for many copies takes the last piece first): one call and
//! one event for a run of copies, before anything else that the driver is handed or asked; the
//! bytes are those of copies made one after the other; and a list that did not go is never told as
//! done.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_hip::HipGpu;
use coral_backend_gpu::backend::REFUSED_GIVEN_UP;
use coral_backend_gpu::device::{HostSlot, Ticket};
use coral_fake_driver::{fake_device_beside, fake_device_with};
use coral_driver_ffi::{CoreSyms, Handle, RawAddr};
use coral_ffi_fakes::recorder::{fail_next, take_calls, Call};
use std::ffi::c_int;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The recorder's list of calls is the process's, so one test runs at a time.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The most pieces of a list (`gathered.rs`).
const MOST: usize = 1_280;

const PIECE: usize = 32 << 10;

/// A GPU with `pieces` pieces of memory, and as many on the host.
struct Desk {
    gpu: HipGpu,
    base: u64,
    host: HostSlot,
}

impl Desk {
    fn new(ordinal: i32, pieces: usize, edit: fn(&mut CoreSyms)) -> Desk {
        let mut gpu = fake_device_beside(ordinal, edit).expect("a fake device");
        let base = gpu.alloc(pieces * PIECE).expect("memory");
        let host = gpu.alloc_host(pieces * PIECE).expect("a host slot");
        Desk { gpu, base, host }
    }

    fn near(&self, i: usize) -> RawAddr {
        RawAddr::Device(self.base + (i * PIECE) as u64)
    }

    fn far(&self, i: usize) -> RawAddr {
        RawAddr::MappedHost(self.host.addr() + (i * PIECE) as u64)
    }

    fn fill(&mut self, i: usize, with: u8) {
        self.gpu
            .write_host(&self.host, i * PIECE, &vec![with; PIECE])
            .expect("a write");
    }

    fn first_of(&self, i: usize) -> u8 {
        let mut one = [0];
        self.gpu
            .read_host(&self.host, i * PIECE, &mut one)
            .expect("a read");
        one[0]
    }

    fn up(&mut self, from: usize, to: usize) -> Ticket {
        let piece = (self.near(to), self.far(from), PIECE);
        self.gpu
            .copy(0, &[piece], true)
            .expect("a copy")
            .expect("its ticket")
    }

    fn down(&mut self, from: usize, to: usize) -> Ticket {
        let piece = (self.far(to), self.near(from), PIECE);
        self.gpu
            .copy(0, &[piece], true)
            .expect("a copy")
            .expect("its ticket")
    }

    /// A copy on the GPU: a call that is no copy between it and the host.
    fn other(&mut self) {
        let pair = (self.near(0), self.near(1), 256);
        self.gpu.copy(0, &[pair], false).expect("another call");
    }
}

/// The calls, a word each: how many pieces a batch had, and the events.
fn told(calls: &[Call]) -> String {
    let word = |c: &Call| match c {
        Call::Copy { len, .. } if *len == PIECE => Some("piece".to_string()),
        Call::Copy { .. } => Some("other".to_string()),
        Call::CopyBatch(n, _) => Some(format!("batch {n}")),
        Call::EventRecord(..) => Some("event".to_string()),
        Call::EventSync(_) => Some("wait".to_string()),
        Call::EventQuery { .. } => Some("ask".to_string()),
        _ => None,
    };
    let mut words: Vec<String> = calls.iter().filter_map(word).collect();
    words.dedup();
    words.join(", ")
}

#[test]
fn copies_go_together_before_the_next_call() {
    let _alone = alone();
    let mut d = Desk::new(0, 40, |_| {});
    take_calls();
    let tickets: Vec<Ticket> = (0..20).map(|i| d.up(i, 39 - i)).collect();
    assert_eq!(told(&take_calls()), "", "they wait");
    d.other();
    assert_eq!(told(&take_calls()), "piece, batch 20, event, other");
    for t in &tickets {
        assert_eq!(d.gpu.query(t), Ok(true));
    }
    assert_eq!(told(&take_calls()), "ask");
}

/// A list never waits for a call that does not come: whoever asks a ticket, an earlier one too, has
/// it go first.
#[test]
fn a_question_sends_them() {
    let _alone = alone();
    let mut d = Desk::new(0, 8, |_| {});
    let early = d.up(0, 0);
    d.other();
    for (how, want) in [
        ("query", "piece, batch 2, event, ask"),
        ("wait", "piece, batch 2, event, wait"),
    ] {
        let (_a, b) = (d.up(1, 1), d.up(2, 2));
        take_calls();
        match how {
            "query" => assert_eq!(d.gpu.query(&early), Ok(true)),
            _ => assert_eq!(d.gpu.wait(&b), Ok(())),
        }
        assert_eq!(told(&take_calls()), want, "{how}");
    }
    let (_a, b) = (d.up(1, 1), d.up(2, 2));
    take_calls();
    d.gpu.wait_device(0, &b).expect("a wait of its own stream");
    assert_eq!(
        told(&take_calls()),
        "",
        "its own stream has them in order anyway"
    );
    d.gpu
        .wait_device(1, &b)
        .expect("a wait of the other stream");
    assert_eq!(told(&take_calls()), "piece, batch 2, event");
    let _c = (d.up(1, 1), d.up(2, 2));
    take_calls();
    d.gpu.drain().expect("a drain");
    assert!(
        told(&take_calls()).starts_with("piece, batch 2, event"),
        "a drain sends them"
    );
}

/// A place that a page leaves and another one comes to, and one that two pages come to: the last
/// one's bytes stand there.
#[test]
fn the_bytes_are_those_of_copies_one_by_one() {
    let _alone = alone();
    let mut d = Desk::new(0, 8, |_| {});
    d.fill(0, 7);
    d.fill(1, 9);
    d.up(0, 0);
    take_calls();
    // Out to place 4 of the host, another in at the same place of the GPU, and that one out to the
    // place that the first came to.
    let _t = (
        d.down(0, 4),
        d.down(1, 5),
        d.up(1, 0),
        d.up(1, 1),
        d.down(0, 5),
        d.down(1, 6),
    );
    let last = d.down(1, 7);
    d.gpu.wait(&last).expect("a wait");
    assert_eq!([4, 5, 6, 7].map(|i| d.first_of(i)), [7, 9, 9, 9]);
    assert_eq!(
        told(&take_calls()),
        "piece, event, piece, batch 2, event, piece, batch 2, event, piece, batch 3, event, wait"
    );

    let _t = (d.up(0, 3), d.up(1, 3));
    let out = d.down(3, 7);
    d.gpu.wait(&out).expect("a wait");
    assert_eq!(d.first_of(7), 9, "of two to one place the later stands");
    assert_eq!(
        told(&take_calls()),
        "piece, event, piece, event, wait",
        "one by one, in their order"
    );
}

/// A step's words go home at once, behind what waits.
#[test]
fn a_small_copy_home_does_not_wait() {
    let _alone = alone();
    let mut d = Desk::new(0, 8, |_| {});
    let _t = (d.up(0, 0), d.up(1, 1));
    take_calls();
    let words = (d.far(7), d.near(7), 4096);
    d.gpu
        .copy(0, &[words], true)
        .expect("a copy")
        .expect("its ticket");
    assert_eq!(told(&take_calls()), "piece, batch 2, event, other, event");
}

#[test]
fn a_long_list_goes_in_parts() {
    let _alone = alone();
    let mut d = Desk::new(0, MOST + 3, |_| {});
    take_calls();
    let begun = std::time::Instant::now();
    let tickets: Vec<Ticket> = (0..MOST + 3).map(|i| d.up(i, i)).collect();
    let took = begun.elapsed();
    d.gpu
        .wait(tickets.last().expect("a ticket"))
        .expect("a wait");
    let calls = take_calls();
    let batches = calls.iter().filter_map(|c| {
        if let Call::CopyBatch(n, _) = c {
            Some(*n)
        } else {
            None
        }
    });
    assert_eq!(batches.collect::<Vec<_>>(), [MOST, 3]);
    let events = calls
        .iter()
        .filter(|c| matches!(c, Call::EventRecord(..)))
        .count();
    println!(
        "{} pieces: {took:?} to gather with the first call, {events} events",
        tickets.len()
    );
    assert_eq!(events, 2);
}

/// A slot of an event is free once each of its tickets came back, and none can come back before the
/// event is recorded.
#[test]
fn a_slot_is_free_with_its_last_ticket() {
    let _alone = alone();
    let mut d = Desk::new(0, 8, |_| {});
    let events = |calls: &[Call]| -> Vec<u64> {
        calls
            .iter()
            .filter_map(|c| {
                if let Call::EventRecord(e, _) = c {
                    Some(*e)
                } else {
                    None
                }
            })
            .collect()
    };
    let (a, b) = (d.up(0, 0), d.up(1, 1));
    let a = d
        .gpu
        .recycle(a)
        .expect_err("a ticket whose event is not recorded came back");
    take_calls();
    d.gpu.wait(&b).expect("a wait");
    let shared = events(&take_calls());
    d.gpu.recycle(a).expect("the first comes back");
    let _c = d.up(2, 2);
    d.other();
    let next = events(&take_calls());
    assert!(
        shared.len() == 1 && next.len() == 1 && next != shared,
        "a slot with a ticket out was used again: {shared:?} {next:?}"
    );
    d.gpu.recycle(b).expect("the last comes back");
    let _d = d.up(3, 3);
    d.other();
    assert_eq!(events(&take_calls()), shared, "the slot is used again");
}

unsafe extern "C" fn no_event(_: Handle, _: Handle) -> c_int {
    999
}

/// Tickets were given before the driver was asked: when it says no, none of them is ever told as
/// done, nor any other of the GPU.
#[test]
fn a_list_that_did_not_go_ends_the_gpu() {
    let _alone = alone();
    let mut d = Desk::new(0, 8, |_| {});
    let early = d.up(0, 0);
    d.gpu.wait(&early).expect("a wait");
    let (a, b) = (d.up(1, 1), d.up(2, 2));
    fail_next(998);
    let pair = (d.near(0), d.near(1), 256);
    assert_eq!(
        d.gpu
            .copy(0, &[pair], false)
            .expect_err("a call behind a failed list")
            .err
            .code(),
        998
    );
    let given_up = |code: u32| code.cast_signed() == REFUSED_GIVEN_UP;
    for t in [&a, &b, &early] {
        assert!(
            d.gpu.query(t).is_err_and(|e| given_up(e.code())),
            "a question"
        );
        assert!(d.gpu.wait(t).is_err_and(|e| given_up(e.code())), "a wait");
    }
    assert!(
        d.gpu
            .elapsed(&early, &early)
            .is_err_and(|e| given_up(e.code())),
        "the time of an earlier copy"
    );
    assert!(d.gpu.recycle(a).is_err(), "its slot is not used again");
    assert!(
        d.gpu.recycle(early).is_err(),
        "nor is the slot of a copy that was done before"
    );
    assert!(
        d.gpu
            .copy(0, &[pair], false)
            .is_err_and(|e| given_up(e.err.code())),
        "a later call"
    );

    // The copies went and their event did not.
    let mut d = Desk::new(1, 8, |s| s.event_record = no_event);
    let a = d.up(1, 1);
    assert!(d.gpu.query(&a).is_err_and(|e| e.code() == 999));
    assert!(
        d.gpu.query(&a).is_err_and(|e| given_up(e.code())),
        "asked again"
    );
}

/// Without the call for many copies the pieces go one by one, still with one event.
#[test]
fn a_driver_without_the_call_takes_them_one_by_one() {
    let _alone = alone();
    let mut gpu = fake_device_with(0, |s| s.memcpy_batch = None).expect("a fake device");
    let base = gpu.alloc(4 * PIECE).expect("memory");
    let host = gpu.alloc_host(4 * PIECE).expect("a host slot");
    let mut d = Desk { gpu, base, host };
    let _t = (d.up(0, 0), d.up(1, 1));
    take_calls();
    d.other();
    assert_eq!(told(&take_calls()), "piece, event, other");
}

//! **The judge of the transfer to the host's memory and back, and every fault that it has to
//! name**, on the pretend driver's own copies, events and memory, without a server (compiled only
//! with `--cfg coral_fake_driver`). `fake_serve_h100_fp8.rs` asks the same of the server, by the
//! same two files: `support/kept_places.rs`, which sees and spoils the copies, and
//! `support/kept_judged.rs`, which names what went wrong.
//!
//! Here a small stand-in of a session keeps three places a chat, brute force ([`Small`]): a chat's
//! tokens are written, it rests, its pages and states go out, its places are given to another chat,
//! which writes over them, it comes back to other places and takes its next token. Each fault is a
//! run of this program by itself, since the card and its fault are the process's.
#![cfg(coral_fake_driver)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a run of this program tells its judgement"
)]

#[path = "support/kept_judged.rs"]
mod kept_judged;
#[path = "support/kept_places.rs"]
#[allow(dead_code, reason = "what a server alone asks")]
mod kept_places;

use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::bodies::{read, write};
use coral_ffi_fakes::cuda::recording_syms;
use kept_judged::{judge, Showed, FAILED, HALF, NOTHING, NO_LAST_PAGE, NO_PAGE, NO_STATE, SOURCE};
use kept_places::{
    edit, goes_on_from, keep_lines, lines, more, over_at, plant, read_row, step, takes, write_row,
    written, writer, Kind, Said, CHANGED, COPY, EVERY_ROW, GIVEN, NEVER, NO_OLDER_ROW, PLANTS,
    ROWS, TWICE,
};
use std::ffi::c_void;
use std::process::Command;
use std::ptr::null_mut;
use std::time::Instant;

/// The tokens of a chat before it rests: whole pages. Behind them it takes one token more.
const REST: usize = 3 * ROWS;
/// The chats, and the places of each kind on the card: those of one chat and one chat more.
const CHATS: usize = 3;
const PAGES: u32 = 8;
const STATES: u32 = 4;
/// The stream of the steps and of the copies.
const STREAM: Handle = 7 as Handle;

fn text(chat: usize) -> Vec<i32> {
    (0..REST + 1)
        .map(|k| 1 + ((chat * 113 + k * 3) % 800) as i32)
        .collect()
}

/// The places of a chat on the card.
#[derive(Clone, Debug)]
struct Has {
    pages: Vec<u32>,
    state: u32,
}

/// The card's stores, one place in the host's memory for each chat's page and state, and what a
/// session does with them.
struct Small {
    syms: CoreSyms,
    /// Keys and values, the memory, the convolution.
    stores: [u64; 3],
    host: Vec<[u64; 5]>,
    event: Handle,
}

const KINDS: [Kind; 3] = Kind::ALL;

impl Small {
    fn new() -> Self {
        let mut syms = recording_syms();
        edit(&mut syms);
        let device = |len: u64| {
            let mut p: Handle = null_mut();
            // SAFETY: one pointer is written.
            assert_eq!(unsafe { (syms.malloc)(&mut p, len as usize) }, 0);
            p as u64
        };
        let stores = [
            (Kind::Page, PAGES),
            (Kind::Memory, STATES),
            (Kind::Convolution, STATES),
        ]
        .map(|(k, n)| device(k.bytes() * u64::from(n)));
        let host = |len: u64| {
            let mut p: Handle = null_mut();
            // SAFETY: one pointer is written.
            assert_eq!(unsafe { (syms.host_alloc)(&mut p, len as usize, 0) }, 0);
            p as u64
        };
        let home = |_| {
            [
                Kind::Page,
                Kind::Page,
                Kind::Page,
                Kind::Memory,
                Kind::Convolution,
            ]
            .map(|k| host(k.bytes()))
        };
        let mut event: Handle = null_mut();
        // SAFETY: one pointer is written.
        assert_eq!(unsafe { (syms.event_create_with_flags)(&mut event, 0) }, 0);
        Small {
            host: (0..CHATS).map(home).collect(),
            syms,
            stores,
            event,
        }
    }

    fn sides(&self) -> [u64; 2] {
        [self.stores[0], self.stores[0] + Kind::Page.bytes() / 2]
    }

    fn state_at(&self, kind: usize, place: u32) -> u64 {
        self.stores[kind] + KINDS[kind].bytes() * u64::from(place)
    }

    /// One step in which the chat takes in `tokens` tokens of its text after `before`, as the
    /// kernels' bodies say it.
    fn takes(&self, chat: usize, has: &Has, before: usize, tokens: usize) {
        step();
        let all = text(chat);
        let own = &all[before..before + tokens];
        for (kind, k) in KINDS.iter().enumerate().skip(1) {
            let at = self.state_at(kind, has.state);
            let mut said: Said = (0, 0);
            if before > 0 {
                let by = writer(*k, self.stores[kind], has.state);
                let b = read(0, at, 16).expect("a state");
                let one = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("8 bytes"));
                said = (one(&b[..8]), one(&b[8..]));
                goes_on_from(*k, 0, (0, has.state as i32), &by, said);
                kept_places::goes_on_in(*k, self.stores[kind], has.state);
            } else {
                written(*k, self.stores[kind], has.state);
            }
            let after = own.iter().fold(said, |s, w| more(s, *w));
            write(
                0,
                at,
                &[after.0.to_le_bytes(), after.1.to_le_bytes()].concat(),
            )
            .expect("a state");
        }
        for (part, page) in has.pages.iter().enumerate().take(before.div_ceil(ROWS)) {
            let by = writer(Kind::Page, self.stores[0], *page);
            let rows = part * ROWS..before.min((part + 1) * ROWS);
            let token = |at: usize| {
                read_row(
                    0,
                    self.sides(),
                    u64::from(*page) * ROWS as u64 + (at % ROWS) as u64,
                    at,
                )
                .expect("a row")
            };
            goes_on_from(
                Kind::Page,
                0,
                (part, *page as i32),
                &by,
                rows.map(token).fold((0, 0), more),
            );
        }
        for (at, token) in own.iter().enumerate().map(|(i, w)| (before + i, w)) {
            let slot = u64::from(has.pages[at / ROWS]) * ROWS as u64 + (at % ROWS) as u64;
            write_row(0, self.sides(), slot, *token, at as i64).expect("a row");
        }
        takes(0, before, own.iter().fold((0, 0), |s, w| more(s, *w)));
    }

    /// The chat's three pages and its states, `back` or away, in one transfer.
    fn moves(&self, chat: usize, has: &Has, back: bool) {
        let on_device: Vec<(u64, Kind)> = has.pages[..3]
            .iter()
            .map(|p| {
                (
                    self.stores[0] + Kind::Page.bytes() * u64::from(*p),
                    Kind::Page,
                )
            })
            .chain((1..3).map(|k| (self.state_at(k, has.state), KINDS[k])))
            .collect();
        let copy = self.syms.memcpy;
        for ((on_device, kind), in_host) in on_device.into_iter().zip(self.host[chat]) {
            let (dst, src, way) = if back {
                (on_device, in_host, 1)
            } else {
                (in_host, on_device, 2)
            };
            // SAFETY: both sides are live allocations of this length.
            assert_eq!(
                unsafe {
                    copy(
                        dst as Handle,
                        src as *const c_void,
                        kind.bytes() as usize,
                        way,
                        STREAM,
                    )
                },
                0
            );
        }
        // SAFETY: a live event and a stream's handle.
        assert_eq!(unsafe { (self.syms.event_record)(self.event, STREAM) }, 0);
    }

    fn waits(&self) {
        // SAFETY: a live event.
        assert_eq!(unsafe { (self.syms.event_synchronize)(self.event) }, 0);
    }
}

/// How a run goes: as it should; or this stand-in gives a place on that a copy has.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Goes {
    Right,
    /// A copy back is called off, and its places are another chat's before its end was heard.
    GivenTooEarly,
    /// The same, and it waits for the end that the driver tells it.
    CalledOff,
    /// The copy back fails, and the chat stops there, as it has to; or its next step runs all the
    /// same.
    Stops,
    RunsAfterFailure,
}

/// Three chats in the places of two. Chat 0 rests and goes out, chat 1 writes over its places, chat
/// 0 comes back elsewhere.
fn run(goes: Goes) -> Result<Showed, String> {
    keep_lines();
    let s = Small::new();
    let first = Has {
        pages: vec![0, 1, 2, 3],
        state: 0,
    };
    let other = Has {
        pages: vec![4, 5, 6, 7],
        state: 1,
    };
    s.takes(0, &first, 0, REST);
    s.takes(2, &other, 0, REST);
    // Both go out, so that there is another chat's page in the host's memory too.
    let asked = Instant::now();
    s.moves(0, &first, false);
    // By the end that the card gave the transfer of five copies: this process may be held up here
    // until they are over.
    assert!(over_at(s.event) >= asked + 5 * COPY, "a copy takes time");
    s.waits();
    s.moves(2, &other, false);
    s.waits();
    // Another chat has all the places, and writes over them.
    s.takes(1, &first, 0, REST);
    s.takes(1, &other, 0, REST);
    if matches!(goes, Goes::GivenTooEarly | Goes::CalledOff) {
        s.moves(2, &first, true);
        if goes == Goes::CalledOff {
            s.waits();
        }
        s.takes(1, &first, 0, REST);
    }
    s.moves(0, &other, true);
    if goes == Goes::Stops {
        // SAFETY: a live event.
        assert_eq!(
            unsafe { (s.syms.event_synchronize)(s.event) },
            719,
            "the driver says that the copy failed"
        );
        return judge(&lines(), &(0..CHATS).map(text).collect::<Vec<_>>());
    }
    if goes == Goes::RunsAfterFailure {
        s.takes(0, &other, REST, 1);
        return judge(&lines(), &(0..CHATS).map(text).collect::<Vec<_>>());
    }
    // The next step stands behind the copy on the queue and waits for nothing.
    s.takes(0, &other, REST, 1);
    s.waits();
    // What a late end would have written over is read once more.
    s.takes(1, &first, REST, 1);
    let texts: Vec<Vec<i32>> = (0..CHATS).map(text).collect();
    judge(&lines(), &texts)
}

/// Which run this process makes, for the tests below.
const RUN: &str = "CORAL_FAR_JUDGED_RUN";

/// The run of a process of its own, if it is one.
#[test]
fn one_run() {
    let Ok(which) = std::env::var(RUN) else {
        return;
    };
    let goes = match which.as_str() {
        "right" => Goes::Right,
        "given" => Goes::GivenTooEarly,
        "called-off" => Goes::CalledOff,
        "end-told-early" => {
            plant(&which).expect("a fault");
            Goes::CalledOff
        }
        "copy-fails" | "stops" => {
            plant("copy-fails").expect("a fault");
            if which == "stops" {
                Goes::Stops
            } else {
                Goes::RunsAfterFailure
            }
        }
        fault => {
            plant(fault).expect("a fault");
            Goes::Right
        }
    };
    println!("JUDGED {:?}", run(goes));
}

/// What the run `which` came to, in a process of its own.
fn judged(which: &str) -> String {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "one_run", "--nocapture"])
        .env(RUN, which)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = said
        .lines()
        .find_map(|l| l.split_once("JUDGED ").map(|(_, j)| j.to_string()));
    let line = line.unwrap_or_else(|| {
        panic!(
            "no judgement of {which}: {said}{}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    println!("{which}: {}", &line[..line.len().min(400)]);
    line
}

/// **A chat goes out and comes back, and its next step reads its own bytes**: five places each way,
/// all of which held another chat's before. A copy that was called off and waited for harms nobody.
#[test]
fn a_chat_that_came_back_goes_on_from_its_own_bytes() {
    let right = judged("right");
    assert_eq!(
        right,
        "Ok(Showed { rows: 2, away: 10, back: 5, came_back: 1, words: 1 })"
    );
    let off = judged("called-off");
    assert_eq!(
        off,
        "Ok(Showed { rows: 2, away: 10, back: 10, came_back: 1, words: 1 })"
    );
}

/// **A copy that fails gives nobody a slot**: the driver says so at its event, and who stops there
/// reads nothing of it.
#[test]
fn who_stops_after_a_copy_that_failed_reads_nothing_of_it() {
    assert!(judged("stops").starts_with("Ok(Showed { rows: 0, away: 10, back: 5, came_back: 0"));
}

/// **Every fault is red by its own name.**
#[test]
fn every_fault_has_its_own_name() {
    let all = [
        ("wrong-source", SOURCE),
        ("target-twice", TWICE),
        ("nothing-back", NOTHING),
        ("no-memory-back", NO_STATE),
        ("no-convolution-back", NO_STATE),
        ("no-last-page-back", NO_LAST_PAGE),
        ("no-page-back", NO_PAGE),
        ("end-told-early", GIVEN),
        ("copy-fails", FAILED),
        ("never-filled", NEVER),
        ("filled-between", CHANGED),
        ("given", GIVEN),
    ];
    for (which, name) in all {
        let said = judged(which);
        assert!(
            said.starts_with(&format!("Err(\"{name}")),
            "{which} is to be red as `{name}`: {said}"
        );
    }
    // `given` is this file's own fault, of its stand-in. The list's first fault spoils a state that
    // is kept on the card, which only a server has. Those in `elsewhere` are asked of a server
    // alone, since this stand-in has none of what they spoil: a copy out that fails ends a server
    // (`kept_transfers`), and a draft model's pass needs one (`restored_drafts`).
    let elsewhere = ["copy-out-fails", EVERY_ROW, NO_OLDER_ROW];
    assert!(
        elsewhere.iter().all(|p| PLANTS.contains(p)),
        "a fault that is gone: {elsewhere:?}"
    );
    let copies: Vec<&str> = PLANTS
        .into_iter()
        .skip(1)
        .filter(|p| !elsewhere.contains(p))
        .collect();
    assert!(
        copies
            .iter()
            .all(|p| all.iter().any(|(which, _)| which == p)),
        "a fault that nobody asked: {copies:?}"
    );
    assert!(HALF.starts_with("half a restore"));
}

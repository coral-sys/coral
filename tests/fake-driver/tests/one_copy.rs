//! **A slot for one copy goes to the device through the ring, whole, and its memory goes back**
//! (`Gpu::copy_once`; compiled only with `--cfg coral_fake_driver`, on the recording fake vendor,
//! whose copies run at once: that no piece is written under a copy is the ring's own test,
//! `std/drivers/ffi/src/tests/one_copy.rs`). First of the device alone, then of a slot that the
//! arena gave, filled by a host unit as a load fills it.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use std::sync::Mutex;

use coral_backend_hip::HipBackend;
use coral_backend_gpu::backend::{SimtSlot, REFUSED_BARE_UPLOAD, REFUSED_ONE_COPY};
use coral_fake_driver::{fake_device_with, says, told};
use coral_driver_ffi::{HostPages, RawAddr};
use coral_ffi_fakes::recorder::{event_flags, is_host_allocation, take_calls, Call};
use coral_kernel_host::contract::HostSliceUnit;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_kernel_host::slice::HostSlice;
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::arena::StartupArena;
use coral_runtime_plugin::plugin::backend::{DeviceMemory, DeviceStream, FaultKind, Waits};
use coral_runtime_plugin::plugin::host::HostCall;
use support::device_table::all;
use support::{opened, ready};
use vstd::prelude::{Ghost, Tracked};

mod support;

/// The tests read one list of recorded calls, so they take turns.
static TURN: Mutex<()> = Mutex::new(());

const PIECE: usize = 16 << 20;
/// Two whole pieces and a short one.
const LEN: usize = 2 * PIECE + 4099;

/// Each copy's bytes and source of `calls`, each with whether an event was recorded right behind
/// it.
fn copies(calls: &[Call]) -> Vec<(usize, u64, bool)> {
    let calls: Vec<_> = calls
        .iter()
        .filter(|c| !matches!(c, Call::Upload { .. }))
        .collect();
    let fenced = |i: usize| matches!(calls.get(i + 1), Some(Call::EventRecord(e, _)) if event_flags(*e) == Some(0));
    let of = |(i, c): (usize, &&Call)| match c {
        Call::Copy { len, src, .. } => Some((*len, *src, fenced(i))),
        _ => None,
    };
    calls.iter().enumerate().filter_map(of).collect()
}

#[test]
fn a_slot_for_one_copy_goes_through_the_ring_and_a_part_of_one_goes_nowhere() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut dev = fake_device_with(0, |_| {}).expect("a fake device");
    let to = RawAddr::Device(dev.alloc(LEN).expect("memory"));
    let back = dev.alloc_host_mem(LEN).expect("a pinned slot");
    let mut from = HostPages::new(LEN).expect("addresses");
    let at = RawAddr::MappedHost(from.addr());
    let bytes = |seed: usize| {
        (0..LEN)
            .map(|i| ((i * 31) ^ (i >> 9) ^ seed).to_le_bytes()[0])
            .collect::<Vec<u8>>()
    };
    from.bytes_mut().copy_from_slice(&bytes(0));
    let _startup_calls = take_calls();

    // Refused before any call, the bytes as they were: a part of it, a copy into it, two pairs,
    // another host address, no event.
    let other = RawAddr::MappedHost(back.dev_addr());
    let wrong: [(&[_], bool, i32); 5] = [
        (&[(to, at, LEN - 1)], true, REFUSED_ONE_COPY),
        (&[(at, to, LEN)], true, REFUSED_ONE_COPY),
        (&[(to, at, LEN), (to, at, LEN)], true, REFUSED_ONE_COPY),
        (&[(to, other, LEN)], true, REFUSED_ONE_COPY),
        (&[(to, at, LEN)], false, REFUSED_BARE_UPLOAD),
    ];
    for (i, (pairs, record, why)) in wrong.into_iter().enumerate() {
        let f = dev
            .copy_once(0, pairs, &mut from, record)
            .expect_err("it went out");
        assert_eq!(
            (f.err.code().cast_signed(), f.enqueued),
            (why, 0),
            "case {i}"
        );
    }
    assert!(
        take_calls().is_empty() && from.bytes() == bytes(0),
        "a refusal asks the GPU for nothing and keeps the bytes"
    );

    // Seven uploads, more than the ring holds: each whole on the device, in pieces with an event
    // each, and the ticket's own event last.
    let mut sources = std::collections::BTreeSet::new();
    for seed in 0..7 {
        from.bytes_mut().copy_from_slice(&bytes(seed));
        let t = dev
            .copy_once(0, &[(to, at, LEN)], &mut from, true)
            .expect("an upload")
            .expect("its ticket");
        let calls = take_calls();
        let sent = copies(&calls);
        assert_eq!(
            sent.iter().map(|c| (c.0, c.2)).collect::<Vec<_>>(),
            [(PIECE, true), (PIECE, true), (4099, true)]
        );
        assert!(
            matches!(
                calls.as_slice(),
                [.., Call::EventRecord(..), Call::EventRecord(..)]
            ),
            "the ticket's event last"
        );
        sources.extend(sent.iter().map(|c| c.1));
        assert!(from.bytes().iter().all(|b| *b == 0), "its memory went back");
        dev.wait(&t).expect("done");
        dev.recycle(t).expect("its own ticket");
        dev.copy(0, &[(other, to, LEN)], false)
            .expect("back to the host");
        assert!(
            back.to_vec(0, LEN).expect("its bytes") == bytes(seed),
            "upload {seed}: the device holds other bytes"
        );
        let _read_back = take_calls();
    }
    assert_eq!(sources.len(), 16, "one ring of sixteen pieces");

    // The ring's memory goes back while the device is open, but for the block that it shares with
    // the pinned slot and the one that is still cut; a second end finds none, and a later upload
    // makes a new one.
    let freed = |calls: Vec<Call>| {
        calls
            .iter()
            .filter(|c| matches!(c, Call::HostFree(_)))
            .count()
    };
    dev.end_ring();
    assert_eq!(
        freed(take_calls()),
        3,
        "the blocks of 64 MiB that are the ring's alone and full"
    );
    dev.end_ring();
    assert!(take_calls().is_empty());
    dev.copy_once(0, &[(to, at, LEN)], &mut from, true)
        .expect("an upload")
        .expect("its ticket");
}

/// **A slot for one copy that the arena gave**: nothing is pinned for it, it can be filled and
/// uploaded again and again, each time whole, a readback into it is refused with the slot handed
/// back, and a free ends the ring too. The slot beside it, made as every other, is pinned.
#[test]
fn a_load_fills_and_uploads_a_slot_for_one_copy_as_often_as_it_likes() {
    const HOST: u64 = 1;
    const N: u64 = 5000;
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let gpu = ready(fake_device_with(0, |_| {}).expect("a fake device"), None);
    let p = opened(vec![(0, gpu)], HOST, HOST + 1).expect("opened");
    let arena = StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        u64::MAX,
        Ghost::assume_new(),
    )
    .expect("an arena");
    let (arena, x) = arena.buffer(0, N, 0).expect("a buffer");
    let (arena, mut slot) = arena.slot(0, HOST, N, true).expect("a slot for one copy");
    let (arena, pinned) = arena.slot(0, HOST, N, false).expect("a pinned slot");
    let mut g = arena.freeze(false).expect("closed");
    let ([mut b], mut side) = (all(g.devs), g.hosts.pop().expect("the home's side"));
    let at = |s: &SimtSlot| <HipBackend as DeviceMemory>::slot_range(s).base_addr();
    let host = at(&slot);
    assert!(
        !is_host_allocation(host) && is_host_allocation(at(&pinned)),
        "nothing is pinned for the one, the other is"
    );

    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    for seed in 1..4u8 {
        let bytes: Vec<u8> = (0..N).map(|i| (i * 7).to_le_bytes()[0] ^ seed).collect();
        let from = g.names.name(HOST, &bytes, N).expect("a name");
        let call = HostCall {
            at: Ghost::assume_new(),
            from,
            args: Ghost::assume_new(),
            dones: Tracked::assume_new(),
        };
        let unit = HostSliceUnit {
            slice: HostSlice::copy(bytes.len(), 1),
            op: None,
            kernel: 0,
            rank: 0,
            host: HOST,
            codec: 0,
            out_codec: 0,
            digest: [0; 32],
            src: (BufferIx(0), 0),
            dst: (BufferIx(0), 0),
            more: vec![],
        };
        slot = side
            .run_host_unit(&b, &HostSliceKernel, &unit, call, slot)
            .1;
        let _so_far = take_calls();
        let (f, back) = b
            .read_into(0, Ghost::assume_new(), &x, slot, &none)
            .err()
            .expect("a readback into it");
        assert!(
            matches!(f.kind, FaultKind::NotEnqueued) && told(&f) == says(REFUSED_ONE_COPY),
            "{f:?}"
        );
        assert!(
            take_calls().is_empty(),
            "the refusal asked the GPU for nothing"
        );
        let slot_again = back.expect("the slot comes back");
        let t = b
            .upload(0, Ghost::assume_new(), slot_again, &x, &none)
            .map_err(|(f, _)| f)
            .expect("an upload");
        let calls = take_calls();
        assert!(
            calls.contains(&Call::Upload {
                dst: x.base_addr(),
                bytes
            }),
            "upload {seed}: its bytes, whole"
        );
        assert!(b.host_wait(&t).is_ok());
        slot = b
            .recycle_event(t, Tracked::assume_new())
            .expect("the ticket held the slot");
        assert_eq!(at(&slot), host, "the same addresses throughout");
    }
    b.free_slot(slot);
    let freed = take_calls()
        .iter()
        .filter(|c| matches!(c, Call::HostFree(_)))
        .count();
    assert_eq!(freed, 3, "the blocks that are the ring's alone and full");
    b.free_slot(pinned);
}
/// **An upload that waits in the GPU's list goes before one through the ring**: both write the same
/// memory, so the later one's bytes stay. The driver sees the one that waited, its event, then the
/// ring's pieces, each with its own; and one that is asked for behind the ring goes behind it.
/// Planted: a `copy_once` that leaves in the list what waits there.
#[test]
fn an_upload_that_waits_goes_before_the_ring() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut dev = fake_device_with(0, |_| {}).expect("a fake device");
    let to = RawAddr::Device(dev.alloc(LEN).expect("memory"));
    let [mut first, mut last, back] =
        [(); 3].map(|()| dev.alloc_host_mem(LEN).expect("a pinned slot"));
    let mut once = HostPages::new(LEN).expect("addresses");
    first.write(0, &vec![1; LEN]);
    once.bytes_mut().fill(2);
    last.write(0, &[3]);
    let [a, b, c] = [first.dev_addr(), last.dev_addr(), back.dev_addr()].map(RawAddr::MappedHost);
    let _startup_calls = take_calls();

    let waits = dev
        .copy(0, &[(to, a, LEN)], true)
        .expect("an upload")
        .expect("its ticket");
    assert!(take_calls().is_empty(), "control: it waits");
    let ring = dev.copy_once(
        0,
        &[(to, RawAddr::MappedHost(once.addr()), LEN)],
        &mut once,
        true,
    );
    let ring = ring.expect("an upload").expect("its ticket");
    let sent = copies(&take_calls());
    assert_eq!(
        sent.iter().map(|x| (x.0, x.2)).collect::<Vec<_>>(),
        [(LEN, true), (PIECE, true), (PIECE, true), (4099, true)]
    );
    assert_eq!(
        sent[0].1,
        first.dev_addr(),
        "the one that waited is the first"
    );

    let behind = dev
        .copy(0, &[(to, b, 1)], true)
        .expect("an upload")
        .expect("its ticket");
    assert!(take_calls().is_empty(), "control: it waits");
    for t in [waits, ring, behind] {
        dev.wait(&t).expect("done");
        dev.recycle(t).expect("its own ticket");
    }
    dev.copy(0, &[(c, to, LEN)], false)
        .expect("back to the host");
    let held = back.to_vec(0, LEN).expect("its bytes");
    assert!(
        held[0] == 3 && held[1..].iter().all(|x| *x == 2),
        "the bytes of the uploads in their order"
    );
}

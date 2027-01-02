//! A call that does nothing is refused by name (`EMPTY`); the same call with one item runs. A
//! negative scalar is passed as its two's complement at its width. A packed op of another handle is
//! refused; allocations are aligned and apart; drain may be called again. A replay of a captured
//! graph does what its launches one by one do, faults included, and a graph of another handle is
//! refused. Copies to another device, of another length or with another handle's slot are refused,
//! a freed slot's block is given again, and the startup arena refuses memory that could meet or
//! pass its bound.
use super::host_tests::{filled, session};
use super::*;
use coral_collections::ragged::Ragged;
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelTable, OutOfRange};
use coral_runtime_plugin::plugin::arena::{ArenaRefused, StartupArena};
use coral_runtime_plugin::plugin::resolve::CommunicatorPlace;
use coral_runtime_submission::registration::SessionAuthority;
use super::test_open::device_table::{all, given, open_table, sealed, token_rows};
use super::test_open::{open_at, open_numbered, open_one, open_two, ranges};

verus! {

/// No waits, in the handle's session.
fn no_waits<'t>(b: &CpuBackend) -> Waits<'t, CpuBackend> {
    Waits { device: &[], host: Tracked(Seq::tracked_empty()), sid: Ghost(b.view().sid) }
}

/// An empty tracked readback witness for a fresh test slot.
fn no_came() -> Tracked<Option<CamePoint>> {
    Tracked(None)
}

} // verus!
fn handle() -> CpuBackend {
    open_one(ranges(0))
}

fn call(grid: [u32; 3], block: [u32; 3]) -> Call {
    Call {
        digest: [0; 32],
        grid,
        block,
        args: Vec::new(),
    }
}

#[test]
fn a_zero_grid_or_block_dimension_is_empty() {
    assert!(!has_empty(&[
        call([1, 1, 1], [1, 1, 1]),
        call([4, 2, 1], [64, 1, 1])
    ]));
    for axis in 0..3 {
        let mut zero = [1, 1, 1];
        zero[axis] = 0;
        assert!(
            has_empty(&[call([1, 1, 1], [1, 1, 1]), call(zero, [1, 1, 1])]),
            "grid axis {axis}"
        );
        assert!(has_empty(&[call([1, 1, 1], zero)]), "block axis {axis}");
    }
}

#[test]
fn a_copy_of_zero_bytes_is_refused_by_name() {
    let (mut b, mut side, mut names, [dst], [slot, one, back]) = session([1], [1, 1, 1]);
    let none = DevRange::new(dst.device_id(), dst.base_addr(), 0);
    // The arena gives no slot of no byte: this one is cut down to none.
    let empty = DevRange::new(1, CpuBackend::slot_range(&slot).base_addr(), 0);
    let slot = CpuSlot {
        range: empty,
        bytes: Vec::new(),
        ..slot
    };
    let w = no_waits(&b);
    let slot = match b.upload(0, Ghost::assume_new(), slot, &none, &w) {
        Err((f, Some(s))) => {
            assert_eq!(
                (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
                (EMPTY, true)
            );
            s
        }
        _ => panic!("an upload of zero bytes ran"),
    };
    match b.read_into(0, Ghost::assume_new(), &none, slot, &w) {
        Err((f, Some(_))) => assert_eq!(
            (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
            (EMPTY, true)
        ),
        _ => panic!("a readback of zero bytes ran"),
    }
    // The same copies of one byte run.
    let one = filled(&b, (&mut side, &mut names), one, &[7]);
    assert!(b.upload(0, Ghost::assume_new(), one, &dst, &w).is_ok());
    match b.read_into(0, Ghost::assume_new(), &dst, back, &w) {
        Ok(t) => assert_eq!(t.slot.map(|s| s.bytes), Some(vec![7])),
        Err(_) => panic!("a readback of one byte was refused"),
    }
}

#[test]
fn a_negative_scalar_is_its_twos_complement_at_its_width() {
    let word = |v: i128, w: u64| scalar_arg(v, w).map(|a| (a.kind, a.word, a.width));
    assert_eq!(word(-1, 4), Some((ArgKind::Negative, 0xffff_ffff, 4)));
    assert_eq!(word(-1, 8), Some((ArgKind::Negative, u64::MAX, 8)));
    assert_eq!(
        word(-0x8000_0000, 4),
        Some((ArgKind::Negative, 0x8000_0000, 4))
    );
    assert_eq!(
        word(i64::MIN as i128, 8),
        Some((ArgKind::Negative, 0x8000_0000_0000_0000, 8))
    );
    assert_eq!(word(7, 4), Some((ArgKind::Scalar, 7, 4)));
    assert_eq!(
        word(0xffff_ffff, 4),
        Some((ArgKind::Scalar, 0xffff_ffff, 4))
    );
    // One below each range, one above the 4-byte range, and a width other than 4 or 8: refused.
    assert_eq!(word(-0x8000_0001, 4), None);
    assert_eq!(word(i64::MIN as i128 - 1, 8), None);
    assert_eq!(word(0x1_0000_0000, 4), None);
    assert_eq!(word(1, 2), None);
}

/// This device runs no collective: the same call without a communicator fits.
#[test]
fn a_launch_that_names_a_communicator_does_not_fit() {
    let named = |comm: Option<CommunicatorPlace>| ResolvedCall {
        code: vec![0; 32],
        words: Vec::new(),
        grid: vec![1; 3],
        block: vec![1; 3],
        comm,
    };
    assert!(call_of(&named(None), 0).is_some());
    assert!(call_of(
        &named(Some(CommunicatorPlace {
            comm: 0,
            rank: 0,
            world: 1
        })),
        0
    )
    .is_none());
}

#[test]
fn a_packed_op_of_another_handle_is_refused_by_name() {
    let mut b = handle();
    let w = no_waits(&b);
    let theirs = CpuPacked {
        calls: Vec::new(),
        dev_id: 0,
        number: 7,
        sid: Ghost::assume_new(),
    };
    match b.launch(0, Ghost::assume_new(), &theirs, &w, true) {
        Err(f) => assert_eq!(
            (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
            (OTHER_HANDLE, true)
        ),
        Ok(_) => panic!("another handle's packed op ran"),
    }
    let other_device = CpuPacked {
        calls: Vec::new(),
        dev_id: 3,
        number: 0,
        sid: Ghost::assume_new(),
    };
    assert!(
        matches!(b.launch(0, Ghost::assume_new(), &other_device, &w, true), Err(f) if f.reason == OTHER_HANDLE)
    );
}

#[test]
fn allocations_are_aligned_and_apart_and_drain_may_be_called_again() {
    let (mut b, _, _, [x, y], []) = session([10, 300], []);
    assert_eq!((x.base_addr() % 256, y.base_addr() % 256), (0, 0));
    assert!(x.base_addr() + 10 <= y.base_addr() || y.base_addr() + 300 <= x.base_addr());
    assert!(b.drain().is_ok());
    assert!(b.drain().is_ok());
}

#[test]
fn slots_on_two_rows_never_share_an_offset() {
    let p = open_at(&[Some("cpu"), None, None], 1, vec![(0, ranges(0))]).expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[],
        &[(0, 1, 100), (0, 2, 100)],
    )
    .unwrap();
    let [home, reader] = all(g.slots);
    let (h, r) = (
        CpuBackend::slot_range(&home),
        CpuBackend::slot_range(&reader),
    );
    assert_eq!((h.device_id(), r.device_id()), (1, 2));
    assert!(
        h.base_addr() + 100 <= r.base_addr() || r.base_addr() + 100 <= h.base_addr(),
        "two rows' slots share bytes"
    );
}

#[test]
fn two_devices_opened_on_apart_spans_allocate_apart() {
    let [x, y] = all(open_two(&[(0, 64), (1, 64)], &[]).buffers);
    assert!(
        x.base_addr() + 64 <= y.base_addr() || y.base_addr() + 64 <= x.base_addr(),
        "two devices share an address"
    );
    assert!(
        (0x10000..0x11000).contains(&x.base_addr()) && (0x20000..0x21000).contains(&y.base_addr())
    );
}

#[test]
fn a_slot_of_another_handle_is_refused_by_name() {
    let g = open_two(&[(1, 4), (0, 4)], &[(0, 1, 4), (0, 1, 4)]);
    let ([mut a, mut b], [mut side], mut names) = (all(g.devs), all(g.sides), g.names);
    let ([dst, own], [theirs, mine]) = (all(g.buffers), all(g.slots));
    let w = no_waits(&b);
    let theirs = match b.upload(0, Ghost::assume_new(), theirs, &dst, &w) {
        Err((f, Some(s))) => {
            assert_eq!(
                (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
                (OTHER_HANDLE, true)
            );
            s
        }
        _ => panic!("another handle's slot was uploaded"),
    };
    match b.read_into(0, Ghost::assume_new(), &dst, theirs, &w) {
        Err((f, Some(_))) => assert_eq!(f.reason, OTHER_HANDLE),
        _ => panic!("another handle's slot took a readback"),
    }
    // The same calls on the handle that made the slot run.
    let wa = no_waits(&a);
    let mine = filled(&a, (&mut side, &mut names), mine, &[1, 2, 3, 4]);
    assert!(a.upload(0, Ghost::assume_new(), mine, &own, &wa).is_ok());
}

/// The four bytes at `at` of the handle's device, read back through the slot in `back`.
fn device_bytes(b: &mut CpuBackend, back: &mut Option<CpuSlot>, at: &DevRange) -> Vec<u8> {
    let w = no_waits(b);
    match b.read_into(0, Ghost::assume_new(), at, back.take().unwrap(), &w) {
        Ok(t) => *back = t.slot,
        Err((f, _)) => panic!("the readback was refused: {f:?}"),
    }
    back.as_ref().unwrap().bytes.clone()
}

/// `r`'s addresses on row `row`.
fn on_row(r: &DevRange, row: u64) -> DevRange {
    DevRange::new(row, r.base_addr(), r.length())
}

#[test]
fn an_upload_to_another_device_is_refused_by_name() {
    let (mut b, mut side, mut names, [dst], [slot, back]) = session([4], [4, 4]);
    let mut back = Some(back);
    let slot = filled(&b, (&mut side, &mut names), slot, &[1, 2, 3, 4]);
    let w = no_waits(&b);
    let slot = match b.upload(0, Ghost::assume_new(), slot, &on_row(&dst, 3), &w) {
        Err((f, Some(s))) => {
            assert_eq!(
                (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
                (OTHER_ROW, true)
            );
            s
        }
        _ => panic!("a slot was uploaded to another device"),
    };
    assert_eq!(
        device_bytes(&mut b, &mut back, &dst),
        [0; 4],
        "the refused upload stored bytes"
    );
    // The slot came back unchanged, and the same upload to the handle's own device runs.
    assert!(b.upload(0, Ghost::assume_new(), slot, &dst, &w).is_ok());
    assert_eq!(device_bytes(&mut b, &mut back, &dst), [1, 2, 3, 4]);
}

#[test]
fn a_ticket_of_another_handle_is_refused_by_name() {
    let g = open_two(&[(0, 4)], &[(0, 1, 4)]);
    let ([mut a, mut b], [dst], [slot]) = (all(g.devs), all(g.buffers), all(g.slots));
    let w = no_waits(&a);
    let t = a
        .upload(0, Ghost::assume_new(), slot, &dst, &w)
        .ok()
        .unwrap();
    let refused =
        |f: Fault| (f.reason, matches!(f.kind, FaultKind::NotEnqueued)) == (OTHER_HANDLE, true);
    assert!(
        b.host_wait(&t).is_err_and(refused),
        "another handle's ticket was waited for"
    );
    assert!(
        b.host_query(&t).is_err_and(refused),
        "another handle's ticket was asked about"
    );
    assert!(
        a.host_wait(&t).is_ok() && a.host_query(&t).is_ok_and(|d| d.is_some()),
        "control: its own handle"
    );
}

#[test]
fn a_readback_of_another_device_is_refused_by_name() {
    let (mut b, mut side, mut names, [src], [slot]) = session([4], [4]);
    let slot = filled(&b, (&mut side, &mut names), slot, &[1, 2, 3, 4]);
    let w = no_waits(&b);
    let slot = match b.read_into(0, Ghost::assume_new(), &on_row(&src, 3), slot, &w) {
        Err((f, Some(s))) => {
            assert_eq!(
                (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
                (OTHER_ROW, true)
            );
            s
        }
        _ => panic!("another device's bytes were read back"),
    };
    assert_eq!(
        slot.bytes,
        [1, 2, 3, 4],
        "the refused readback changed the slot"
    );
    assert!(b.read_into(0, Ghost::assume_new(), &src, slot, &w).is_ok());
}

#[test]
fn an_upload_to_a_range_of_another_length_is_refused_by_name() {
    let (mut b, mut side, mut names, [dst], [slot, back]) = session([4], [4, 4]);
    let mut back = Some(back);
    let mut slot = filled(&b, (&mut side, &mut names), slot, &[1, 2, 3, 4]);
    let w = no_waits(&b);
    for len in [3, 5] {
        let other = DevRange::new(dst.device_id(), dst.base_addr(), len);
        slot = match b.upload(0, Ghost::assume_new(), slot, &other, &w) {
            Err((f, Some(s))) => {
                assert_eq!(
                    (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
                    (OTHER_LENGTH, true),
                    "{len} bytes"
                );
                s
            }
            _ => panic!("4 bytes were uploaded to a range of {len}"),
        };
        assert_eq!(
            device_bytes(&mut b, &mut back, &dst),
            [0; 4],
            "the refused upload stored bytes"
        );
    }
    assert!(b.upload(0, Ghost::assume_new(), slot, &dst, &w).is_ok());
}

#[test]
fn a_readback_into_a_slot_of_another_length_is_refused_by_name() {
    let (mut b, mut side, mut names, [src], [slot]) = session([4], [4]);
    let mut slot = filled(&b, (&mut side, &mut names), slot, &[1, 2, 3, 4]);
    let w = no_waits(&b);
    for len in [3, 5] {
        let other = DevRange::new(src.device_id(), src.base_addr(), len);
        slot = match b.read_into(0, Ghost::assume_new(), &other, slot, &w) {
            Err((f, Some(s))) => {
                assert_eq!(
                    (f.reason, matches!(f.kind, FaultKind::NotEnqueued)),
                    (OTHER_LENGTH, true),
                    "{len} bytes"
                );
                s
            }
            _ => panic!("{len} bytes were read into a slot of 4"),
        };
        assert_eq!(
            slot.bytes,
            [1, 2, 3, 4],
            "the refused readback changed the slot"
        );
    }
    assert!(b.read_into(0, Ghost::assume_new(), &src, slot, &w).is_ok());
}

/// The slot of `len` bytes on row `host` that the handle would give next. No arena is open once a
/// slot was freed, so this asks the handle's blocks, where `alloc_slot` takes its addresses.
fn next_slot(b: &mut CpuBackend, host: u64, len: u64) -> Option<CpuSlot> {
    let range = b.slots.take(host, len)?;
    let bytes = vec![0; len as usize];
    Some(CpuSlot {
        range,
        device: b.device,
        bytes,
        holds: Ghost::assume_new(),
        came: no_came(),
        dev_id: b.dev_id,
        number: b.number,
        sid: b.sid,
        came_loc: Ghost::assume_new(),
        one_copy: Ghost::assume_new(),
    })
}

/// Many more slots than the span holds, freed as they go: each comes back at an address given
/// before.
#[test]
fn a_freed_slot_is_given_again_and_the_span_never_runs_out() {
    let (mut b, mut side, mut names, [], [kept]) = session([], [300]);
    let mut first = None;
    for round in 0..1000u32 {
        let s = next_slot(&mut b, 1, 300).unwrap();
        let s = filled(&b, (&mut side, &mut names), s, &[7; 300]);
        let at = CpuBackend::slot_range(&s).base_addr();
        assert_eq!(
            *first.get_or_insert(at),
            at,
            "round {round} took a new block"
        );
        assert_ne!(
            at,
            CpuBackend::slot_range(&kept).base_addr(),
            "a held slot was given twice"
        );
        b.free_slot(s);
    }
}

/// No two held slots share a byte, whatever was freed between; slots freed in any order all come
/// back.
#[test]
fn held_slots_never_meet_and_all_freed_blocks_come_back() {
    let mut b = handle();
    // The span is 0x1000 bytes: 16 units of 256. A slot of no bytes takes one.
    let lens = [0u64, 1, 256, 257, 512, 700, 0, 1000];
    let bases = |v: &[CpuSlot]| {
        v.iter()
            .map(|s| CpuBackend::slot_range(s).base_addr())
            .collect::<Vec<_>>()
    };
    let mut held: Vec<CpuSlot> = lens
        .iter()
        .map(|&n| next_slot(&mut b, 1, n).unwrap())
        .collect();
    let mut before = bases(&held);
    for turn in 0..lens.len() {
        while !held.is_empty() {
            let s = held.remove((turn * 3) % held.len());
            b.free_slot(s);
        }
        held = lens
            .iter()
            .map(|&n| next_slot(&mut b, 1, n).unwrap())
            .collect();
        let mut spans: Vec<(u64, u64)> = bases(&held).into_iter().zip(lens).collect();
        spans.sort_unstable();
        assert!(
            spans
                .windows(2)
                .all(|w| w[0].0 < w[1].0 && w[0].0 + w[0].1 <= w[1].0),
            "two held slots meet: {spans:?}"
        );
        let mut now = bases(&held);
        now.sort_unstable();
        before.sort_unstable();
        assert_eq!(now, before, "turn {turn} took a new block");
    }
}

/// A freed block never changes its row or its size in units of 256 bytes: with the span full,
/// another row or size is refused.
#[test]
fn a_freed_block_comes_back_only_on_its_row_and_size() {
    let open = || {
        open_one(CpuRanges {
            host_size: 0x200,
            ..ranges(0)
        })
    };
    for (host, len, fits) in [
        (1, 512, true),
        (1, 400, true),
        (2, 512, false),
        (1, 100, false),
    ] {
        let mut b = open();
        let s = next_slot(&mut b, 1, 512).unwrap();
        b.free_slot(s);
        match next_slot(&mut b, host, len) {
            Some(s) => {
                assert!(
                    fits && CpuBackend::slot_range(&s).base_addr() == 0x1000,
                    "row {host}, {len} bytes was given"
                )
            }
            None => assert!(!fits, "row {host}, {len} bytes was refused"),
        }
    }
}

/// A range that is not exactly a slot's (another row or length, or a start inside the block) gives
/// no block back: a held slot is not given twice.
#[test]
fn freeing_a_range_that_is_no_slot_of_the_handle_frees_nothing() {
    let mut b = handle();
    let held = next_slot(&mut b, 1, 512).unwrap();
    let at = CpuBackend::slot_range(&held).base_addr();
    // Another row, another length, and a first byte inside the block.
    for (host, base, len) in [(2, at, 512), (1, at, 511), (1, at + 256, 256), (1, 0, 512)] {
        b.slots.give_back(&DevRange::new(host, base, len));
        assert_ne!(
            CpuBackend::slot_range(&next_slot(&mut b, 1, 512).unwrap()).base_addr(),
            at,
            "a held slot was given twice"
        );
    }
}

/// Two handles on the same host range: freeing the other's slot frees no block of this handle, so
/// the next slot is not given a live address. Control: this handle's own slot at that address does
/// come back.
#[test]
fn freeing_another_handles_slot_frees_no_block() {
    // A session each: the two handles of the first case are on one device row.
    let open = |number: u64, dev: u64| {
        open_numbered(
            number,
            dev,
            CpuRanges {
                dev_first: 0x10000 * (number + 1),
                ..ranges(0)
            },
        )
    };
    let at = |s: &CpuSlot| CpuBackend::slot_range(s).base_addr();
    // The other handle has another number, or another device.
    for (number, dev) in [(1, 0), (0, 2)] {
        let (mut a, mut b) = (open(0, 0), open(number, dev));
        let live = next_slot(&mut a, 1, 300).unwrap();
        let theirs = next_slot(&mut b, 1, 300).unwrap();
        assert_eq!(
            at(&live),
            at(&theirs),
            "the two handles give the same addresses"
        );
        a.free_slot(theirs);
        let next = next_slot(&mut a, 1, 300).unwrap();
        assert_ne!(at(&next), at(&live), "a live address was given again");
        let was = at(&live);
        a.free_slot(live);
        assert_eq!(
            at(&next_slot(&mut a, 1, 300).unwrap()),
            was,
            "control: the handle's own slot comes back"
        );
    }
}

/// A slot has one holder. `here` is one candidate for a type without `Clone` and two, so ambiguous,
/// for one with it: a slot that derives `Clone` (or `Copy`) does not compile here.
const _: fn() = || {
    trait NoClone<A> {
        fn here() {}
    }
    impl<T: ?Sized> NoClone<()> for T {}
    impl<T: Clone> NoClone<u8> for T {}
    <CpuSlot as NoClone<_>>::here();
};

/// An arena over two handles whose host memory starts at `first`, each 4 KiB, that may pin `limit`
/// bytes.
fn arena(first: [u64; 2], limit: u64) -> StartupArena<CpuBackend> {
    let at = |(i, host_first): (u64, u64)| {
        (
            i,
            CpuRanges {
                host_first,
                ..ranges(i)
            },
        )
    };
    let p = open_at(
        &[Some("cpu"), Some("cpu"), None, None],
        2,
        (0..).zip(first).map(at).collect(),
    )
    .expect("opened");
    StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        limit,
        Ghost::assume_new(),
    )
    .unwrap()
}

/// Two handles give the same offsets: the second slot is refused by name, on the first one's host
/// row and on another. Control: handles whose memory lies apart are both served.
#[test]
fn the_arena_refuses_host_memory_that_another_handle_gave() {
    for row in [2, 3] {
        let (a, first) = arena([0x1000, 0x1000], 0x1000)
            .slot(0, 2, 300, false)
            .unwrap();
        let at = CpuBackend::slot_range(&first).base_addr();
        match a.slot(1, row, 300, false) {
            Err((ArenaRefused::RangesMeet { base, len }, _)) => assert_eq!((base, len), (at, 300)),
            other => panic!(
                "row {row}: {}",
                if other.is_ok() {
                    "a live address was given again"
                } else {
                    "another refusal"
                }
            ),
        }
        let (a, _first) = arena([0x1000, 0x4000], 0x1000)
            .slot(0, 2, 300, false)
            .unwrap();
        assert!(a.slot(1, row, 300, false).is_ok(), "control: memory apart");
    }
}

/// What the arena gave ends below every name, a device buffer too. Refused by name: a slot of no
/// byte, and a session without a device. Memory close to the last number still freezes while a
/// number is left.
#[test]
fn the_names_begin_above_all_memory_of_the_arena() {
    let (a, slot) = arena([0x1000, 0x40000], 0x1000)
        .slot(1, 2, 300, false)
        .unwrap();
    let (a, buffer) = a.buffer(1, 700, 0).unwrap();
    let ends = [CpuBackend::slot_range(&slot), buffer].map(|r| r.base_addr() + r.length());
    assert!(
        ends[0] > ends[1],
        "the slot of the second handle is the highest"
    );
    let mut names = a.freeze(false).unwrap().names;
    assert!(names.name(2, &[1], 1).unwrap().at().base_addr() > ends[0]);
    let (a, buffer) = arena([0x1000, 0x4000], 0x1000).buffer(1, 700, 0).unwrap();
    let mut names = a.freeze(false).unwrap().names;
    assert!(
        names.name(2, &[1], 1).unwrap().at().base_addr() > buffer.base_addr() + buffer.length()
    );
    assert!(matches!(
        arena([0x1000, 0x4000], 512).slot(0, 2, 0, false),
        Err((ArenaRefused::Empty, _))
    ));
    let p = open_at(&[Some("cpu"), None], 1, vec![(0, ranges(0))]).expect("opened");
    let none = StartupArena::<CpuBackend>::new(
        p.session,
        (vec![], sealed(vec![])),
        p.hosts,
        0,
        Ghost::assume_new(),
    );
    assert!(matches!(none, Err((ArenaRefused::NoDevice, _))));
    let top = arena([0x1000, u64::MAX - 0x1000], 0x1000)
        .slot(1, 2, 0x1000 - 256, false)
        .unwrap()
        .0;
    assert!(top.freeze(false).is_ok(), "control: a number is left");
    // A device buffer that ends at the last address (a slot takes whole units, so none can): the
    // names begin above the end of what is given, so none is left.
    let top = (
        1,
        CpuRanges {
            dev_first: u64::MAX - 0x1000,
            ..ranges(1)
        },
    );
    let p = open_at(
        &[Some("cpu"), Some("cpu"), None, None],
        2,
        vec![(0, ranges(0)), top],
    )
    .expect("opened");
    let full = StartupArena::<CpuBackend>::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        0x1000,
        Ghost::assume_new(),
    )
    .unwrap();
    let (full, last) = full.buffer(1, 0xfff, 0).unwrap();
    assert_eq!(
        last.base_addr() + last.length(),
        u64::MAX,
        "the planted buffer ends at the last address"
    );
    assert!(
        matches!(
            full.freeze(false),
            Err((ArenaRefused::NoAddressLeft { .. }, _))
        ),
        "no number is above the buffer"
    );
}

/// An arena made without one of the session's handles or sides is refused, naming its row: a name
/// could meet that memory. Control: with all of them it opens.
#[test]
fn the_arena_refuses_a_handle_held_back() {
    let open = |dev: bool, side: bool| {
        let two = vec![(0, ranges(0)), (2, ranges(1))];
        let mut p = open_at(&[Some("cpu"), None, Some("cpu")], 1, two).expect("opened");
        let mut rows = token_rows(p.comms);
        let _kept = (
            dev.then(|| (p.devs.pop(), rows.pop())),
            side.then(|| p.hosts.pop()),
        );
        StartupArena::new(
            p.session,
            (p.devs, sealed(rows)),
            p.hosts,
            0,
            Ghost::assume_new(),
        )
        .err()
    };
    assert!(matches!(
        open(true, false),
        Some((ArenaRefused::HeldBack { device_id: 2 }, _))
    ));
    assert!(matches!(
        open(false, true),
        Some((ArenaRefused::HeldBack { device_id: 1 }, _))
    ));
    assert!(
        open(false, false).is_none(),
        "control: every handle and side"
    );
}

/// Handles and sides that are not the session's rows are refused by name; the strangers come from a
/// second device initialization. Control: the session's own.
#[test]
fn the_arena_refuses_handles_and_sides_of_other_rows() {
    let first = || {
        let two = vec![(0, ranges(0)), (2, ranges(1))];
        open_at(&[Some("cpu"), None, Some("cpu")], 1, two).expect("opened")
    };
    let made = |session, opened, hosts| {
        StartupArena::new(session, opened, hosts, 0, Ghost::assume_new()).err()
    };
    // A device at row 0 and hosts at rows 1 to 3.
    let stranger =
        || open_at(&[Some("cpu"), None, None, None], 1, vec![(0, ranges(2))]).expect("opened");
    let (mut p, mut q) = (first(), stranger());
    p.devs.push(q.devs.remove(0));
    let mut rows = token_rows(p.comms);
    rows.push(token_rows(q.comms).remove(0));
    assert!(matches!(
        made(p.session, (p.devs, sealed(rows)), p.hosts),
        Some((ArenaRefused::SameDevice { device_id: 0 }, _))
    ));
    // Its host at row 2 beside the session's device there.
    let (mut p, mut q) = (first(), stranger());
    p.hosts.push(q.hosts.remove(1));
    assert!(matches!(
        made(p.session, (p.devs, p.comms), p.hosts),
        Some((ArenaRefused::SameDevice { device_id: 2 }, _))
    ));
    let (mut p, mut q) = (first(), stranger());
    p.hosts.push(q.hosts.remove(2));
    assert!(matches!(
        made(p.session, (p.devs, p.comms), p.hosts),
        Some((
            ArenaRefused::UnregisteredHandle {
                given: 4,
                registered: 3
            },
            _
        ))
    ));
    let (none, p) = (SessionAuthority::open().close(), first());
    assert!(matches!(
        made(none, (p.devs, p.comms), p.hosts),
        Some((ArenaRefused::NoneRegistered, _))
    ));
    let p = first();
    assert!(
        made(p.session, (p.devs, p.comms), p.hosts).is_none(),
        "control: the session's own"
    );
}

/// What does not fit the bound is refused with the numbers, before a byte is pinned; what just fits
/// is given. A slot for one copy is not pinned: a full bound gives it, however long, and it leaves
/// the pinned ones as much room as before.
#[test]
fn the_arena_refuses_more_than_its_bound() {
    let a = || arena([0x1000, 0x4000], 512);
    let over = |r| {
        matches!(
            r,
            Err((
                ArenaRefused::TooLarge {
                    needed: 513,
                    limit: 512
                },
                Ok(_)
            ))
        )
    };
    assert!(over(a().room_for(&[300, 213])));
    let first = || {
        a().room_for(&[300, 212])
            .unwrap()
            .slot(0, 2, 300, false)
            .unwrap()
    };
    assert!(over(first().0.room_for(&[213])));
    let (a, _first) = first();
    let (a, _passes) = a.slot(1, 2, 600, true).unwrap();
    let (a, _second) = a.slot(1, 2, 212, false).unwrap();
    let (a, _passes_too) = a.slot(0, 2, 1, true).unwrap();
    assert!(matches!(
        a.slot(1, 2, 1, false),
        Err((ArenaRefused::PastLimit { asked: 1, left: 0 }, _))
    ));
}

const INC: [u8; 32] = [1; 32];
const COPY: [u8; 32] = [2; 32];

/// Adds 1 to each of the 4 bytes at its one pointer.
fn inc(
    _: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let v: Vec<u8> = mem.read(args[0].word, 4)?.iter().map(|b| b + 1).collect();
    mem.write(args[0].word, &v)
}

/// Copies the 4 bytes at its first pointer to its second.
fn copy(
    _: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let v = mem.read(args[0].word, 4)?;
    mem.write(args[1].word, &v)
}

/// The kernel `digest` over the pointers `at`.
fn over(digest: [u8; 32], at: &[u64]) -> Call {
    let args = at
        .iter()
        .map(|a| KernelArg {
            kind: ArgKind::Ptr,
            word: *a,
            width: 8,
        })
        .collect();
    Call {
        digest,
        grid: [1; 3],
        block: [1; 3],
        args,
    }
}

/// A handle that runs `inc` and `copy`, two buffers of 4 zero bytes and a slot to read them back
/// through.
fn with_kernels() -> (CpuBackend, [DevRange; 2], Option<CpuSlot>) {
    let table = KernelTable::new(vec![(INC, inc as CpuKernel), (COPY, copy as CpuKernel)])
        .expect("two digests");
    let opener = CpuOpener {
        number: 0,
        table,
        ranges: ranges(0),
    };
    let p = open_table(
        &[Some("cpu"), None],
        vec![AtDevice {
            device_id: 0,
            home: 1,
            opener,
        }],
    )
    .expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 4), (0, 4)],
        &[(0, 1, 4)],
    )
    .unwrap();
    let ([b], [back]) = (all(g.devs), all(g.slots));
    (b, all(g.buffers), Some(back))
}

/// `calls` packed by `b`.
fn packed(b: &CpuBackend, calls: Vec<Call>) -> CpuPacked {
    CpuPacked {
        calls,
        dev_id: b.dev_id,
        number: b.number,
        sid: b.sid,
    }
}

/// `ops` captured as one graph by `b`, which must take them.
fn captured(b: &mut CpuBackend, ops: &[CpuPacked]) -> CpuGraph {
    let needs = Ragged::from_rows(&vec![&[][..]; ops.len()]);
    b.capture(&ops.iter().collect::<Vec<_>>(), needs.as_ref())
        .unwrap_or_else(|f| panic!("the capture was refused: {f:?}"))
        .0
}

/// Runs `ops` on `b`, one launch each until one fails, or all as one replay.
fn run(b: &mut CpuBackend, ops: &[CpuPacked], as_graph: bool) -> Result<(), Fault> {
    let w = no_waits(b);
    if as_graph {
        let g = captured(b, ops);
        return b
            .replay(0, &g, Ghost::assume_new(), &w, true)
            .map(|t| assert!(t.is_some(), "no ticket"));
    }
    ops.iter()
        .try_for_each(|op| b.launch(0, Ghost::assume_new(), op, &w, true).map(|_| ()))
}

#[test]
fn a_replay_leaves_the_bytes_its_launches_leave_one_by_one() {
    // `copy` reads what the `inc` before it wrote, in the same op, and the last `inc` what `copy`
    // wrote, in the op before. Any other order of the three leaves other bytes.
    let left = |as_graph: bool| {
        let (mut b, [x, y], mut back) = with_kernels();
        let (px, py) = (x.base_addr(), y.base_addr());
        let ops = [
            packed(&b, vec![over(INC, &[px]), over(COPY, &[px, py])]),
            packed(&b, vec![over(INC, &[py])]),
        ];
        run(&mut b, &ops, as_graph).expect("runs");
        (
            device_bytes(&mut b, &mut back, &x),
            device_bytes(&mut b, &mut back, &y),
        )
    };
    assert_eq!(
        left(false),
        (vec![1; 4], vec![2; 4]),
        "control: the launches one by one"
    );
    assert_eq!(left(true), left(false));
}

#[test]
fn a_capture_runs_nothing_and_each_replay_runs_the_graph_once() {
    let (mut b, [x, _], mut back) = with_kernels();
    let w = no_waits(&b);
    let ops = [packed(&b, vec![over(INC, &[x.base_addr()])])];
    let g = captured(&mut b, &ops);
    assert_eq!(
        device_bytes(&mut b, &mut back, &x),
        [0; 4],
        "the capture ran a call"
    );
    for n in 1..=2 {
        let t = b
            .replay(0, &g, Ghost::assume_new(), &w, n == 1)
            .expect("runs");
        assert_eq!(t.is_some(), n == 1, "a ticket exactly when asked for");
        assert_eq!(device_bytes(&mut b, &mut back, &x), [n; 4]);
    }
    // A graph of no op runs nothing, and still gives its ticket.
    let none = captured(&mut b, &[]);
    assert!(b
        .replay(0, &none, Ghost::assume_new(), &w, true)
        .expect("runs")
        .is_some());
    assert_eq!(device_bytes(&mut b, &mut back, &x), [2; 4]);
    assert!(
        b.drain().is_ok()
            && b.destroy_graph(g).is_ok()
            && b.destroy_graph(none).is_ok()
            && b.usable
    );
    // A destroyed graph's id is not given again.
    assert_eq!(b.next_graph, 2);
    captured(&mut b, &ops);
    assert_eq!(b.next_graph, 3);
}

#[test]
fn a_fault_inside_a_graph_ends_as_a_launchs_does() {
    // The second of three calls faults: the first ran, the third did not, and the handle ends. An
    // unknown kernel is found before the first call runs: nothing ran and the handle goes on.
    let cases = [
        (INC, OUT_OF_RANGE, false, [1; 4]),
        ([9; 32], UNKNOWN_KERNEL, true, [0; 4]),
    ];
    for (digest, code, goes_on, left) in cases {
        for as_graph in [false, true] {
            let (mut b, [x, _], mut back) = with_kernels();
            let px = x.base_addr();
            let ops = [packed(
                &b,
                vec![
                    over(INC, &[px]),
                    over(digest, &[u64::MAX - 8]),
                    over(INC, &[px]),
                ],
            )];
            let f = run(&mut b, &ops, as_graph).expect_err("a call faults");
            let got = (f.reason, matches!(f.kind, FaultKind::NotEnqueued), b.usable);
            assert_eq!(got, (code, goes_on, goes_on), "as a graph: {as_graph}");
            assert_eq!(
                device_bytes(&mut b, &mut back, &x),
                left,
                "as a graph: {as_graph}"
            );
        }
    }
}

#[test]
fn a_graph_of_another_handle_is_refused_by_name() {
    let refused =
        |f: Fault| (f.reason, matches!(f.kind, FaultKind::NotEnqueued)) == (OTHER_HANDLE, true);
    let (mut b, [x, _], mut back) = with_kernels();
    let w = no_waits(&b);
    let ops = [packed(&b, vec![over(INC, &[x.base_addr()])])];
    // Another device of the session, and another handle of the same row (a session of its own).
    for (row, number) in [(3, b.number), (b.dev_id, 7)] {
        let theirs = CpuGraph {
            dev_id: row,
            number,
            ..captured(&mut b, &ops)
        };
        assert!(
            b.replay(0, &theirs, Ghost::assume_new(), &w, true)
                .is_err_and(refused),
            "row {row}, handle {number}"
        );
        assert!(b.usable, "the refused replay ended the handle");
        assert_eq!(
            device_bytes(&mut b, &mut back, &x),
            [0; 4],
            "the refused graph ran"
        );
    }
    let own = captured(&mut b, &ops);
    assert!(
        b.replay(0, &own, Ghost::assume_new(), &w, true).is_ok(),
        "control: its own graph"
    );
    // A destroy of another handle's graph, and a capture that holds one pack of another handle
    // beside one of its own.
    for (row, number) in [(3, 0), (0, 7)] {
        let (mut b, ..) = with_kernels();
        let theirs = CpuGraph {
            dev_id: row,
            number,
            ..captured(&mut b, &[])
        };
        assert!(
            b.destroy_graph(theirs).is_err_and(refused) && !b.usable,
            "row {row}, handle {number}"
        );
        let (mut b, [x, _], _) = with_kernels();
        let own = packed(&b, vec![over(INC, &[x.base_addr()])]);
        let theirs = CpuPacked {
            calls: Vec::new(),
            dev_id: row,
            number,
            sid: b.sid,
        };
        assert!(
            b.capture(&[&own, &theirs], Ragged::from_rows(&[&[], &[]]).as_ref())
                .is_err_and(refused)
                && !b.usable,
            "row {row}, handle {number}"
        );
    }
}

//! One call for copies at an even distance (`DriverRuntime::copy_batch`, `checks::rows`), and the
//! buffers that stand so (`DriverRuntime::malloc_row`): which calls the driver gets, held against
//! the list by a judge that names a fault.
use super::*;
use crate::RawAddr::{Device, MappedHost};
use crate::{Copy3d, Copy3dSide, TakenCopy};
use std::cell::RefCell;

const PIECE: usize = 0x1_0000;
/// The stores of a page: how many, and the pieces in each.
const LAYERS: usize = 10;
const PAGES: usize = 6;
const STORE: usize = PAGES * PIECE;
const HOST: u64 = 0x7000_0000_0000;

/// One range each way of a call: target, source, bytes.
type Moved = (u64, u64, usize);
/// What a call moves: one copy, or the slices of a copy in three dimensions.
#[derive(Debug, Clone, PartialEq)]
enum Went {
    One(Moved),
    Rows(Copy3d),
}
thread_local! {
    static WENT: RefCell<Vec<Went>> = const { RefCell::new(Vec::new()) };
    /// Where the next `malloc` lies, and how many frees there were.
    static NEXT: std::cell::Cell<(u64, usize)> = const { std::cell::Cell::new((0x10_0000_0000, 0)) };
}

unsafe extern "C" fn one(d: Handle, s: *const c_void, n: usize, _: c_int, _: Handle) -> c_int {
    WENT.with_borrow_mut(|w| w.push(Went::One((d as u64, s as u64, n))));
    0
}
unsafe extern "C" fn rows(c: *const Copy3d, _: Handle) -> c_int {
    // SAFETY: the runtime passes a live record.
    WENT.with_borrow_mut(|w| w.push(Went::Rows(unsafe { *c })));
    0
}
/// Allocations stand side by side, as those of a driver may.
unsafe extern "C" fn next(p: *mut Handle, len: usize) -> c_int {
    let (at, freed) = NEXT.get();
    NEXT.set((at + len as u64, freed));
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *p = at as Handle };
    0
}
unsafe extern "C" fn freed(_: Handle) -> c_int {
    let (at, n) = NEXT.get();
    NEXT.set((at, n + 1));
    0
}

fn runtime(with_rows: bool) -> DriverRuntime {
    let mut syms = fake();
    (syms.malloc, syms.free) = (next, freed);
    syms.memcpy = one;
    syms.memcpy_3d = with_rows.then_some(rows);
    // SAFETY: the fake vendor's table; device 0.
    unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap()
}

/// Two blocks of the host's memory, side by side, each held as the driver's and cut into pieces,
/// `cut` in the first.
fn host(rt: &DriverRuntime, cut: usize) {
    let live = &rt.device_free().live;
    live.hold_whole(MappedHost(HOST), cut * PIECE);
    live.hold_whole(MappedHost(HOST + (cut * PIECE) as u64), 100 * PIECE);
    for i in 0..cut + 100 {
        live.hold(MappedHost(HOST + (i * PIECE) as u64), PIECE);
    }
}

/// The pieces of page `page` of the stores that begin at `stores`, from or to place `place` of the
/// host.
fn page(rt: &DriverRuntime, stores: &[u64], page: usize, place: usize, up: bool) -> Vec<TakenCopy> {
    let piece = |(layer, store): (usize, &u64)| {
        let near = Device(store + (page * PIECE) as u64);
        let far = MappedHost(HOST + ((place * LAYERS + layer) * PIECE) as u64);
        let (to, from) = if up { (near, far) } else { (far, near) };
        rt.piece(to, from, PIECE).unwrap()
    };
    stores.iter().enumerate().map(piece).collect()
}

/// The ranges that the call moves, by cuda.h's own formula.
fn moved(w: &Went) -> Vec<Moved> {
    let first = |s: &Copy3dSide| if s.kind == 1 { s.host as u64 } else { s.device };
    match w {
        Went::One(m) => vec![*m],
        Went::Rows(c) => (0..c.depth)
            .map(|z| {
                let at = |s: &Copy3dSide| first(s) + (z * s.height * s.pitch) as u64;
                (at(&c.dst), at(&c.src), c.width)
            })
            .collect(),
    }
}

/// **What is wrong with the calls `went` for the list `want`**, by its name. `border`: where one
/// block of the host's memory ends and the next begins.
fn judge(want: &[TakenCopy], went: &[Went], border: u64) -> Result<(), &'static str> {
    let want: Vec<Moved> = want
        .iter()
        .map(|p| (p.dst.parts().0, p.src.parts().0, p.n))
        .collect();
    let got: Vec<Moved> = went.iter().flat_map(moved).collect();
    let over = |w: &Went| {
        let far = |&(d, s, _): &Moved| if d >= HOST { d } else { s };
        let of = moved(w);
        of.iter().any(|m| far(m) < border) && of.iter().any(|m| far(m) >= border)
    };
    if got.len() > want.len() {
        return Err("a slice too many");
    }
    if got.len() < want.len() {
        return Err("a slice left out");
    }
    if went.iter().any(over) {
        return Err("a call over the border of two blocks");
    }
    if got == want {
        return Ok(());
    }
    let sorted = |v: &[Moved], of: fn(&Moved) -> u64| {
        let mut v: Vec<u64> = v.iter().map(of).collect();
        v.sort_unstable();
        v
    };
    let same = |of: fn(&Moved) -> u64| sorted(&got, of) == sorted(&want, of);
    Err(if same(|m| m.0) && same(|m| m.1) {
        "two stores swapped"
    } else {
        "a wrong distance"
    })
}

/// Sends `list` and gives the calls that the driver got.
fn send(rt: &mut DriverRuntime, list: &[TakenCopy]) -> Vec<Went> {
    WENT.take();
    rt.copy_batch(1, list).unwrap();
    WENT.take()
}

fn addresses(stores: &[DeviceBuffer]) -> Vec<u64> {
    stores.iter().map(DeviceBuffer::addr).collect()
}

/// **The pieces of a page go by one call, up and down, and each slice is its piece.** Three pages
/// in one list are three calls. Control: without the driver's call, or with stores that are
/// allocations of their own, a call a piece.
#[test]
fn a_page_goes_by_one_call() {
    for (with_rows, in_a_row, calls) in [(true, true, 3), (true, false, 30), (false, true, 30)] {
        let mut rt = runtime(with_rows);
        host(&rt, 60);
        let stores = if in_a_row {
            rt.malloc_row(STORE, LAYERS).unwrap()
        } else {
            (0..LAYERS).map(|_| rt.malloc(STORE).unwrap()).collect()
        };
        let at = addresses(&stores);
        for up in [true, false] {
            let list = [(4, 0), (1, 1), (5, 2)].map(|(p, place)| page(&rt, &at, p, place, up));
            let list = list.concat();
            let went = send(&mut rt, &list);
            assert_eq!(judge(&list, &went, HOST + 60 * PIECE as u64), Ok(()));
            assert_eq!(went.len(), calls, "in a row: {in_a_row}, up: {up}");
        }
    }
}

/// **Each fault that a call could have is named, and the call without it is right.**
#[test]
fn a_planted_fault_is_named() {
    let mut rt = runtime(true);
    host(&rt, 60);
    let stores = rt.malloc_row(STORE, LAYERS).unwrap();
    let list = page(&rt, &addresses(&stores), 3, 2, true);
    let went = send(&mut rt, &list);
    let border = HOST + 60 * PIECE as u64;
    assert_eq!(judge(&list, &went, border), Ok(()), "without a fault");
    let [Went::Rows(call)] = went[..] else {
        panic!("not one call: {went:?}")
    };
    let planted = |with: &dyn Fn(&mut Copy3d)| {
        let mut c = call;
        with(&mut c);
        judge(&list, &[Went::Rows(c)], border)
    };
    assert_eq!(planted(&|c| c.depth += 1), Err("a slice too many"));
    assert_eq!(planted(&|c| c.depth -= 1), Err("a slice left out"));
    assert_eq!(planted(&|c| c.dst.height += 1), Err("a wrong distance"));
    assert_eq!(planted(&|c| c.src.pitch *= 2), Err("a wrong distance"));
    let mut swapped: Vec<Went> = moved(&went[0]).into_iter().map(Went::One).collect();
    let [Went::One(a), .., Went::One(b)] = &mut swapped[..] else {
        panic!("ten slices")
    };
    std::mem::swap(&mut a.0, &mut b.0);
    assert_eq!(judge(&list, &swapped, border), Err("two stores swapped"));
    let inside = HOST + 25 * PIECE as u64;
    let over = "a call over the border of two blocks";
    assert_eq!(judge(&list, &went, inside), Err(over));
}

/// **Copies that are not the slices of one call are taken apart, never sent wrong.** Each list
/// differs from a page in one thing, and each is judged right; how many calls it takes says that
/// the thing was seen.
#[test]
fn what_does_not_lie_even_goes_piece_by_piece() {
    let mut rt = runtime(true);
    // The first block ends inside place 2: after 25 pieces.
    host(&rt, 25);
    let stores = rt.malloc_row(STORE, LAYERS).unwrap();
    let at = addresses(&stores);
    let border = HOST + 25 * PIECE as u64;
    let good = page(&rt, &at, 3, 1, true);
    let mut swapped = at.clone();
    swapped.swap(4, 5);
    let mut shorter = good.clone();
    shorter[4] = rt.piece(good[4].dst, good[4].src, PIECE / 2).unwrap();
    let mut both_ways = good.clone();
    both_ways[9] = page(&rt, &at, 4, 0, false)[9];
    let twice = [good[0], good[0]].to_vec();
    let one_block = [good[0], page(&rt, &at, 3, 1, true)[1]].to_vec();
    for (list, calls, why) in [
        (good.clone(), 1, "a page"),
        (
            page(&rt, &at, 3, 2, true),
            2,
            "a page over the border of two blocks",
        ),
        (page(&rt, &swapped, 3, 1, true), 4, "two stores swapped"),
        (shorter, 3, "a shorter piece"),
        (both_ways, 2, "one that goes the other way"),
        (twice, 2, "one copy twice"),
        (one_block, 1, "two pieces of a page"),
        (good[..1].to_vec(), 1, "one piece"),
    ] {
        let went = send(&mut rt, &list);
        assert_eq!(judge(&list, &went, border), Ok(()), "{why}");
        assert_eq!(went.len(), calls, "{why}: {went:?}");
    }
}

/// **Only the stores that were laid for it take the call, and only at the sizes that a card was
/// asked for.** Copies at one distance in a buffer of any other kind, as a step's uploads may lie,
/// go one by one, and so do pieces of another size. Control: the same list in a row, at the least
/// and at the greatest size, is one call.
#[test]
fn only_laid_stores_and_asked_sizes_take_the_call() {
    use crate::checks::rows::{LEAST, WIDEST};
    let mut rt = runtime(true);
    let (from, room) = (HOST + (1 << 40), 8 * WIDEST);
    let live = &rt.device_free().live;
    live.hold_whole(MappedHost(from), room);
    live.hold(MappedHost(from), room);
    let laid = rt.malloc_row(2 * room, 1).unwrap().remove(0);
    let other = rt.malloc(2 * room).unwrap();
    for (buffer, n, calls) in [
        (&laid, LEAST, 1),
        (&laid, WIDEST, 1),
        (&laid, 256, 4),
        (&laid, LEAST - 256, 4),
        (&laid, WIDEST + 256, 4),
        (&other, 256, 4),
        (&other, LEAST, 4),
        (&other, WIDEST, 4),
    ] {
        let piece = |i: usize| {
            let to = Device(buffer.addr() + (i * 2 * n) as u64);
            rt.piece(to, MappedHost(from + (i * n) as u64), n).unwrap()
        };
        let list: Vec<TakenCopy> = (0..4).map(piece).collect();
        let went = send(&mut rt, &list);
        assert_eq!(judge(&list, &went, 0), Ok(()), "{n} bytes");
        assert_eq!(went.len(), calls, "{n} bytes: {went:?}");
    }
}

/// **The buffers of a row are buffers of their own**: a copy from one into the next is refused,
/// though the driver gave them as one. The driver gets them back once, as the runtime closes.
/// Control: the bytes of one are taken.
#[test]
fn a_copy_over_two_buffers_of_a_row_is_refused() {
    let rt = runtime(true);
    host(&rt, 60);
    let mut stores = rt.malloc_row(PIECE, 3).unwrap();
    let at = addresses(&stores);
    let take = |to: u64| rt.piece(Device(to), MappedHost(HOST), PIECE).is_ok();
    assert_eq!(at, [at[0], at[0] + PIECE as u64, at[0] + 2 * PIECE as u64]);
    assert!(at.iter().all(|&a| take(a)), "each by itself");
    assert!(!take(at[0] + 1), "from the first into the second");
    drop(stores.remove(0));
    assert!(
        !take(at[0]) && take(at[1]),
        "the first is gone, the others stay"
    );
    drop(stores);
    assert_eq!(NEXT.get().1, 0, "kept until the runtime closes");
    drop(rt);
    assert_eq!(NEXT.get().1, 1, "given back once");
}

/// More bytes than an address can count are refused, and nothing is asked of the driver.
#[test]
fn a_row_past_every_address_is_refused() {
    let rt = runtime(true);
    let before = NEXT.get();
    assert!(rt.malloc_row(usize::MAX / 2, 3).is_err());
    assert_eq!(NEXT.get(), before);
}

/// The record that the driver reads has the size and the places of cuda.h's `CUDA_MEMCPY3D` on 64
/// bits.
#[test]
fn the_record_is_laid_as_cuda_h_has_it() {
    use std::mem::{offset_of, size_of};
    assert_eq!((size_of::<Copy3dSide>(), size_of::<Copy3d>()), (88, 200));
    let side = [
        offset_of!(Copy3dSide, kind),
        offset_of!(Copy3dSide, host),
        offset_of!(Copy3dSide, device),
        offset_of!(Copy3dSide, array),
        offset_of!(Copy3dSide, reserved),
        offset_of!(Copy3dSide, pitch),
        offset_of!(Copy3dSide, height),
    ];
    assert_eq!(side, [32, 40, 48, 56, 64, 72, 80]);
    let whole = [
        offset_of!(Copy3d, dst),
        offset_of!(Copy3d, width),
        offset_of!(Copy3d, height),
        offset_of!(Copy3d, depth),
    ];
    assert_eq!(whole, [88, 176, 184, 192]);
}

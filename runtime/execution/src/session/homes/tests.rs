//! A record's arguments for a plan of two parameters, three allocations and four buffers: where
//! each buffer starts, and each refusal by name.
use crate::session::homes::fixed::{frame_at, keep_bases, offsets_at_open, StartupBases};
use super::{
    check_allocation_ranges, check_host_memory, check_ranges, frame_of, FrameFault,
    AllocationRangeKind, AllocationRange,
};
use coral_plan_ir::data::{AllocData, BufferData, FrameData, LinearData, VarData};
use coral_plan_ir::ids::ParamIx;
use vstd::prelude::Ghost;

/// `c` bytes, plus `k` for each unit of parameter `p`.
fn tile(c: i64, k: i64, p: u64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![(k, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    }
}

/// Parameter 0 is 1 to 8 rows, parameter 1 is 0 to 3. On device 1, allocation 0 is 64 bytes per row
/// plus 32, and allocation 1 is 100 bytes. On device 0, allocation 2 is 16 bytes.
fn frame() -> FrameData {
    let on = |device, tiles| AllocData { device, tiles };
    let buffer = |alloc, first, count| BufferData {
        alloc,
        first,
        count,
    };
    FrameData {
        params: vec![(1, 8), (0, 3)],
        allocs: vec![
            on(1, vec![tile(0, 64, 0), tile(32, 0, 0)]),
            on(1, vec![tile(100, 0, 0)]),
            on(0, vec![tile(16, 0, 0)]),
        ],
        // The rows, what follows them, both together, and the host's buffer.
        buffers: vec![
            buffer(0, 0, 1),
            buffer(0, 1, 1),
            buffer(0, 0, 2),
            buffer(2, 0, 1),
        ],
    }
}

fn home(device: u64, first: u64, size: u64) -> AllocationRange {
    AllocationRange {
        device,
        first,
        size,
        kind: AllocationRangeKind::Memory,
    }
}

/// Homes of the largest sizes, two of them adjacent on device 1. The list also has a home of
/// another plan.
fn homes() -> Vec<AllocationRange> {
    vec![
        home(1, 1900, 100),
        home(0, 1950, 16),
        home(1, 2000, 544),
        home(1, 3000, 10),
    ]
}

const AT: [usize; 3] = [2, 0, 1];

/// What the slots of these homes begin at multiples of.
const GRAIN: u64 = 4096;

fn bases(ints: &[i64]) -> Result<Vec<(u64, u64, u64)>, FrameFault> {
    let (f, hs) = (frame(), homes());
    check_ranges(&hs, GRAIN)?;
    check_allocation_ranges(&f, &hs, &AT)?;
    frame_of(&f, &hs, &AT, ints).map(|x| x.bases)
}

#[test]
fn a_buffer_starts_after_the_tiles_before_it() {
    let at = |rows: u64| {
        vec![
            (0, 1, 2000),
            (1, 1, 2000 + 64 * rows),
            (2, 1, 2000),
            (3, 0, 1950),
        ]
    };
    assert_eq!(bases(&[1, 0]), Ok(at(1)));
    assert_eq!(bases(&[8, 3]), Ok(at(8)));
    // More integers than the plan has parameters: the third belongs to none of them.
    assert_eq!(bases(&[8, 3, 99]), Err(FrameFault::Param(2)));
}

#[test]
fn a_parameter_outside_its_range_is_refused_by_its_number() {
    assert_eq!(bases(&[9, 0]), Err(FrameFault::Param(0)));
    assert_eq!(bases(&[0, 0]), Err(FrameFault::Param(0)));
    assert_eq!(bases(&[1, -1]), Err(FrameFault::Param(1)));
    assert_eq!(bases(&[1]), Err(FrameFault::Param(1)));
}

#[test]
fn an_allocation_larger_than_its_home_is_refused() {
    let (f, mut hs) = (frame(), homes());
    // One byte short of 8 rows: 7 rows fit, 8 do not.
    hs[2].size = 543;
    let rows = |n| frame_of(&f, &hs, &AT, &[n, 0]).map(|x| x.bases.len());
    assert_eq!(rows(7), Ok(4));
    assert_eq!(rows(8), Err(FrameFault::Outgrown(0)));
}

#[test]
fn a_tile_or_a_buffer_the_frame_cannot_have_is_refused() {
    let hs = homes();
    let with = |change: &dyn Fn(&mut FrameData)| {
        let mut f = frame();
        change(&mut f);
        frame_of(&f, &hs, &AT, &[1, 0]).map(|x| x.bases.len())
    };
    assert_eq!(
        with(&|f| f.allocs[1].tiles[0] = tile(-1, 0, 0)),
        Err(FrameFault::Tile(1))
    );
    assert_eq!(
        with(&|f| f.allocs[1].tiles[0] = tile(0, 1, 7)),
        Err(FrameFault::Tile(1)),
        "a parameter nobody gives"
    );
    assert_eq!(
        with(&|f| f.allocs[1].tiles[0] = tile(i64::MAX, i64::MAX, 0)),
        Err(FrameFault::Tile(1)),
        "past a word"
    );
    assert_eq!(
        with(&|f| f.buffers[1].count = 2),
        Err(FrameFault::Buffer(1))
    );
    assert_eq!(
        with(&|f| f.buffers[3].alloc = 3),
        Err(FrameFault::Buffer(3))
    );
}

#[test]
fn homes_that_do_not_fit_the_plan_are_refused_at_open() {
    let check = |hs: &[AllocationRange], at: &[usize]| check_allocation_ranges(&frame(), hs, at);
    assert_eq!(check(&homes(), &AT), Ok(()));
    // An allocation without a home, one past the list, one on another device, and one past the last
    // address.
    assert_eq!(check(&homes(), &AT[..2]), Err(FrameFault::Home(2)));
    assert_eq!(check(&homes(), &[2, 4, 1]), Err(FrameFault::Home(1)));
    assert_eq!(check(&homes(), &[2, 1, 1]), Err(FrameFault::Home(1)));
    let mut far = homes();
    far[0].first = u64::MAX - 99;
    assert_eq!(check(&far, &AT), Err(FrameFault::Home(1)));
    assert_eq!(
        check(&homes(), &[2, 2, 1]),
        Err(FrameFault::SharedRange(0, 1))
    );
}

#[test]
fn homes_that_share_a_byte_are_refused_whichever_plans_use_them() {
    // Two adjacent homes on one device pass, and so does one address on two devices. Then one home
    // starts on the last byte of another.
    assert_eq!(check_ranges(&homes(), GRAIN), Ok(()));
    let moved = |i: usize, first: u64| {
        let mut hs = homes();
        hs[i].first = first;
        check_ranges(&hs, GRAIN)
    };
    assert_eq!(moved(0, 1901), Err(FrameFault::RangesOverlap(0, 2)));
    assert_eq!(moved(3, 2543), Err(FrameFault::RangesOverlap(2, 3)));
    assert_eq!(moved(3, 2544), Ok(()));
    // Inside another home, and past the last address.
    assert_eq!(moved(3, 2100), Err(FrameFault::RangesOverlap(2, 3)));
    assert_eq!(moved(3, u64::MAX - 9), Err(FrameFault::RangesOverlap(3, 3)));
}

/// `frame()` for a plan that always has 8 rows, like a pool's pages.
fn one_size() -> FrameData {
    let mut f = frame();
    f.params[0] = (8, 8);
    f
}

/// A record's bases and parameters, or the refusal.
type Frame = Result<(Vec<(u64, u64, u64)>, Vec<(u64, i64)>), FrameFault>;

fn both(
    f: &FrameData,
    hs: &[AllocationRange],
    of: (&[u64], &StartupBases),
    ints: &[i64],
) -> (Frame, Frame) {
    let x =
        frame_at(f, hs, &AT, of.0, of.1, ints, Ghost::assume_new()).map(|x| (x.bases, x.params));
    (x, frame_of(f, hs, &AT, ints).map(|x| (x.bases, x.params)))
}

#[test]
fn a_plan_of_one_size_has_its_offsets_at_open() {
    let (f, mut hs) = (one_size(), homes());
    // The host's buffer is in an inbox.
    hs[1].kind = AllocationRangeKind::Inbox;
    let os = offsets_at_open(&f, &hs, &AT).expect("every size is one number");
    assert_eq!(os, [0, 512, 0, 0]);
    let kept = keep_bases(&f, &hs, &AT, &os).expect("the plan's least parameters");
    assert_eq!(
        (&kept.bases[..], &kept.moved[..]),
        (
            &[(0, 1, 2000), (1, 1, 2512), (2, 1, 2000), (3, 0, 1950)][..],
            &[3][..]
        )
    );
    // Every record of the plan, and the refused ones, with the same refusal by both ways.
    for ints in [&[8, 0][..], &[8, 3], &[8, 2, 99], &[7, 0], &[8, 4], &[8]] {
        let (quick, slow) = both(&f, &hs, (&os, &kept), ints);
        assert_eq!(quick, slow, "{ints:?}");
    }
    assert_eq!(
        both(&f, &hs, (&os, &kept), &[8, 4]).0,
        Err(FrameFault::Param(1))
    );
    // The plan has two parameters, so a third value belongs to none.
    assert_eq!(
        both(&f, &hs, (&os, &kept), &[8, 2, 99]).0,
        Err(FrameFault::Param(2))
    );
    // A home gets another address, as an inbox does with each new name: the offsets are still
    // right.
    hs[1].first = 1 << 40;
    let (quick, slow) = both(&f, &hs, (&os, &kept), &[8, 1]);
    assert_eq!(quick, slow);
    assert_eq!(quick.map(|(b, _)| b[3]), Ok((3, 0, 1 << 40)));
}

#[test]
fn a_plan_without_one_size_that_fits_is_refused_at_open() {
    let hs = homes();
    // The rows are 1 to 8, so allocation 0 has no single size.
    assert_eq!(
        offsets_at_open(&frame(), &hs, &AT),
        Err(FrameFault::Varies(0))
    );
    // A parameter with an empty range, an allocation larger than its home, and a buffer without its
    // tiles.
    let mut none = one_size();
    none.params[1] = (3, 0);
    assert_eq!(offsets_at_open(&none, &hs, &AT), Err(FrameFault::Param(1)));
    let mut small = homes();
    small[2].size = 543;
    assert_eq!(
        offsets_at_open(&one_size(), &small, &AT),
        Err(FrameFault::Outgrown(0))
    );
    let mut lacks = one_size();
    lacks.buffers[1].count = 2;
    assert_eq!(
        offsets_at_open(&lacks, &hs, &AT),
        Err(FrameFault::Buffer(1))
    );
}

/// Each home is first compared with joined spans of homes. A home that lies where a span was
/// rounded up to the end of a page overlaps no other home and is accepted. One byte more and it
/// overlaps the next home, which the refusal names. A home on another device overlaps neither.
#[test]
fn a_home_between_two_of_one_span_is_held_against_each() {
    let between = |size: u64| [home(0, 4096, 1), home(0, 8192, 5), home(3, 4097, size)];
    for one in [
        check_host_memory(&between(4095), GRAIN),
        check_ranges(&between(4095), GRAIN),
        check_ranges(&between(4096), GRAIN),
    ] {
        assert_eq!(one, Ok(()));
    }
    assert_eq!(
        check_host_memory(&between(4096), GRAIN),
        Err(FrameFault::RangesOverlap(1, 2))
    );
    let here = |size: u64| [home(0, 4096, 1), home(0, 8192, 5), home(0, 4097, size)];
    assert_eq!(
        (
            check_ranges(&here(4095), GRAIN),
            check_ranges(&here(4096), GRAIN)
        ),
        (Ok(()), Err(FrameFault::RangesOverlap(1, 2)))
    );
}

#[test]
fn host_rows_are_names_of_one_memory() {
    // Homes on two hosts at adjacent addresses; then the second starts one byte lower, which
    // only the check of the shared host memory refuses.
    let rows = |second: u64| [home(0, 4096, 256), home(7, second, 64)];
    assert_eq!(check_host_memory(&rows(4352), GRAIN), Ok(()));
    assert_eq!(
        check_host_memory(&rows(4351), GRAIN),
        Err(FrameFault::RangesOverlap(0, 1))
    );
    assert_eq!(check_ranges(&rows(4351), GRAIN), Ok(()));
    // The same addresses on two devices; and an overlap on one device, which both checks refuse.
    assert_eq!(
        check_host_memory(&rows(4096), GRAIN),
        Err(FrameFault::RangesOverlap(0, 1))
    );
    let one = [home(0, 4096, 256), home(0, 4351, 64)];
    assert_eq!(
        (check_host_memory(&one, GRAIN), check_ranges(&one, GRAIN)),
        (
            Err(FrameFault::RangesOverlap(0, 1)),
            Err(FrameFault::RangesOverlap(0, 1))
        )
    );
}

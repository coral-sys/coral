use super::*;

const HOST: u64 = 0;

fn number(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// A frame whose buffer `i` is the whole of allocation `i`, with the given device and size.
fn frame(of: &[(u64, i64)]) -> FrameWire {
    let allocs = of
        .iter()
        .map(|(device, n)| AllocWire {
            device: *device,
            tiles: vec![number(*n)],
        })
        .collect();
    let buffers = (0..of.len() as u64)
        .map(|alloc| BufferWire {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    FrameWire {
        params: vec![],
        allocs,
        buffers,
    }
}

/// The allocations that move in `frames`, the first of which loads the weights: buffers 1 and up.
fn moved(frames: &[FrameWire]) -> Vec<u64> {
    let all: Vec<&FrameWire> = frames.iter().collect();
    movable(
        &all,
        all[0],
        1..frames[0].buffers.len() as u64,
        |d| d != HOST,
        &(1_000..=9_000),
    )
    .into_iter()
    .collect()
}

/// The device, the allocation, the first byte and the size of each buffer.
fn places(f: &FrameWire) -> Vec<(u64, u64, i64, i64)> {
    let sum = |t: &[LinearWire]| t.iter().map(|t| t.constant).sum::<i64>();
    let of = |b: &BufferWire| {
        let a = &f.allocs[b.alloc as usize];
        let (first, count) = (b.first as usize, b.count as usize);
        (
            a.device,
            b.alloc,
            sum(&a.tiles[..first]),
            sum(&a.tiles[first..first + count]),
        )
    };
    f.buffers.iter().map(of).collect()
}

/// A table, four weights on two GPUs that are in the range of sizes, one that is too small, one
/// that is too large, and one in the host's memory.
const WEIGHTS: [(u64, i64); 8] = [
    (1, 4_096),
    (1, 1_000),
    (2, 5_120),
    (1, 8_448),
    (2, 9_000),
    (1, 999),
    (2, 9_001),
    (HOST, 5_120),
];

#[test]
fn the_weights_of_a_range_of_sizes_share_one_allocation_a_card() {
    let load = frame(&WEIGHTS);
    let step = frame(&[&WEIGHTS[..], &[(1, 5_120), (2, 64)]].concat());
    let all = moved(&[load.clone(), step.clone()]);
    assert_eq!(all, [1, 2, 3, 4]);
    let (load, step) = (
        beside(&load, &all.iter().copied().collect()),
        beside(&step, &all.into_iter().collect()),
    );
    // Each weight that moved is on its GPU, with its size rounded up to whole tiles, right after
    // the one before it. The rest is unchanged.
    let want = [
        (1, 0, 0, 4_096),
        (1, 1, 0, 1_024),
        (2, 2, 0, 5_120),
        (1, 1, 1_024, 8_448),
        (2, 2, 5_120, 9_216),
        (1, 3, 0, 999),
        (2, 4, 0, 9_001),
        (HOST, 5, 0, 5_120),
        (1, 6, 0, 5_120),
        (2, 7, 0, 64),
    ];
    assert_eq!(
        (places(&load), places(&step)),
        (want[..8].to_vec(), want.to_vec())
    );
    // What outlives a plan invocation is one buffer of one allocation in every plan.
    assert_eq!(
        (&load.buffers[..], &load.allocs[..]),
        (&step.buffers[..8], &step.allocs[..6])
    );
}

/// A weight that some plan has elsewhere, cut differently or together with another buffer stays,
/// and the others still move.
#[test]
fn a_weight_that_is_not_the_same_everywhere_stays() {
    let load = frame(&WEIGHTS);
    let changed = |change: fn(&mut FrameWire)| {
        let mut step = frame(&WEIGHTS);
        change(&mut step);
        moved(&[load.clone(), step])
    };
    assert_eq!(changed(|_| ()), [1, 2, 3, 4]);
    assert_eq!(
        changed(|f| f.allocs[2].tiles[0].constant = 5_376),
        [1, 3, 4],
        "longer in a step"
    );
    assert_eq!(
        changed(|f| f.allocs[2].tiles = vec![number(2_560), number(2_560)]),
        [1, 3, 4],
        "in two tiles"
    );
    assert_eq!(
        changed(|f| f.buffers.push(BufferWire {
            alloc: 3,
            first: 0,
            count: 1
        })),
        [1, 2, 4],
        "with two names"
    );
    assert_eq!(
        changed(|f| f.buffers.swap(1, 3)),
        [2, 4],
        "two that changed places"
    );
    assert_eq!(
        changed(|f| f.buffers.truncate(4)),
        [1, 2, 3],
        "a plan without the last ones"
    );
}

/// With no weight in the range, every frame stays exactly as it was.
#[test]
fn without_a_weight_of_the_range_nothing_changes() {
    let f = frame(&[(1, 4_096), (1, 999), (2, 9_001)]);
    assert_eq!(moved(std::slice::from_ref(&f)), []);
    assert_eq!(beside(&f, &BTreeSet::new()), f);
}

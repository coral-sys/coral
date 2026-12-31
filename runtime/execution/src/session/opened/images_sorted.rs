//! **The arrays of the load plan, sorted by where they lie**, so that `check_images` compares
//! neighbours and not every pair: a large model has tens of thousands of weights.
//!
//! An array is the run of tiles of its buffer (`ArrayRun`). In the sorted list each run ends before
//! the next one starts (`goes_before`). This relation is transitive, so it holds for every pair,
//! and it implies that the two runs are apart and belong to two buffers.
//!
//! Nothing is proved about the sorting itself: `check_images` compares all neighbours, so a wrong
//! order could only cause a refusal. What is proved is that the list is as long as the list of
//! facts and that each entry is the run of one of them. Entries that go before one another belong
//! to different facts, so the list has all of them (`lemma_runs_apart`).
use super::OpenFault;
use coral_runtime_runner::loader::entry::ArrayLayout;
use coral_plan_ir::data::FrameData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {super::images_apart, coral_plan_ir::place::tiles_apart, coral_spec::execution::memory::BufferId};

verus! {

/// Where the array of one entry fact lies: tiles `first..first + count` of allocation `alloc`.
#[derive(Clone, Copy)]
pub(super) struct ArrayRun {
    /// The allocation.
    pub(super) alloc: u64,
    /// The first tile.
    pub(super) first: u64,
    /// How many tiles.
    pub(super) count: u64,
    /// The buffer.
    pub(super) buffer: u64,
    /// The index of the entry fact.
    pub(super) fact: usize,
}

/// `x` is the run of the buffer of fact `x.fact`.
pub(super) closed spec fn run_of(
    f: FrameData,
    found: Seq<(usize, ArrayLayout)>,
    x: ArrayRun,
) -> bool {
    &&& x.fact < found.len() && found[x.fact as int].1.buffer == x.buffer
    &&& x.buffer < f.buffers@.len()
    &&& ({
        let b = f.buffers@[x.buffer as int];
        x.alloc == b.alloc && x.first == b.first && x.count == b.count
    })
}

/// Each entry is the run of a fact.
pub(super) closed spec fn runs_of(
    f: FrameData,
    found: Seq<(usize, ArrayLayout)>,
    runs: Seq<ArrayRun>,
) -> bool {
    forall|k: int| 0 <= k < runs.len() ==> run_of(f, found, #[trigger] runs[k])
}

/// `x` lies in an earlier allocation than `y`, or ends before `y` starts. Two runs that start at
/// the same tile are told apart by their lengths or, if both are empty, by their buffers. So no run
/// goes before another of the same buffer.
#[verifier::opaque]
pub(super) open spec fn goes_before(x: ArrayRun, y: ArrayRun) -> bool {
    x.alloc < y.alloc || (x.alloc == y.alloc && x.first + x.count <= y.first && (x.first < y.first
        || x.count < y.count || x.buffer < y.buffer))
}

/// If the first `j` runs of a list go before one another, and run `j - 1` goes before run `j`, then
/// the first `j + 1` runs do too.
pub(super) proof fn lemma_next_run(runs: Seq<ArrayRun>, j: int)
    requires
        0 < j < runs.len(),
        forall|a: int, b: int|
            0 <= a < b < j ==> goes_before(#[trigger] runs[a], #[trigger] runs[b]),
        goes_before(runs[j - 1], runs[j]),
    ensures
        forall|a: int, b: int|
            0 <= a < b < j + 1 ==> goes_before(#[trigger] runs[a], #[trigger] runs[b]),
{
    reveal(goes_before);
    assert forall|a: int, b: int| 0 <= a < b < j + 1 implies goes_before(
        #[trigger] runs[a],
        #[trigger] runs[b],
    ) by {
        if b == j && a < j - 1 {
            assert(goes_before(runs[a], runs[j - 1]));
        }
    }
}

/// Two facts whose runs go before one another have different buffers, on tiles that are apart.
proof fn lemma_before_apart(
    f: FrameData,
    found: Seq<(usize, ArrayLayout)>,
    x: ArrayRun,
    y: ArrayRun,
)
    requires
        run_of(f, found, x),
        run_of(f, found, y),
        goes_before(x, y) || goes_before(y, x),
    ensures
        x.buffer != y.buffer && x.fact != y.fact,
        tiles_apart(f.den(), BufferId(x.buffer as nat), BufferId(y.buffer as nat)),
{
    reveal(goes_before);
    reveal(FrameData::den);
    assert(f.den().buffers[BufferId(x.buffer as nat)] == f.buffers@[x.buffer as int].den());
    assert(f.den().buffers[BufferId(y.buffer as nat)] == f.buffers@[y.buffer as int].den());
}

/// If the runs belong to different facts and there are as many runs as facts, one of them belongs
/// to fact `i`.
proof fn lemma_every_fact(
    f: FrameData,
    found: Seq<(usize, ArrayLayout)>,
    runs: Seq<ArrayRun>,
    i: int,
) -> (a: int)
    requires
        runs_of(f, found, runs),
        runs.len() == found.len(),
        forall|a: int, b: int|
            0 <= a < b < runs.len() ==> (#[trigger] runs[a]).fact != (#[trigger] runs[b]).fact,
        0 <= i < found.len(),
    ensures
        0 <= a < runs.len() && runs[a].fact == i,
{
    let facts = runs.map_values(|x: ArrayRun| x.fact as int);
    let all = vstd::set_lib::set_int_range(0, found.len() as int);
    facts.unique_seq_to_set();
    vstd::set_lib::lemma_int_range(0, found.len() as int);
    assert forall|v: int| facts.to_set().contains(v) implies all.contains(v) by {
        let a = choose|a: int| 0 <= a < facts.len() && facts[a] == v;
        assert(run_of(f, found, runs[a]));
    }
    vstd::set_lib::lemma_subset_equality(facts.to_set(), all);
    assert(facts.to_set().contains(i));
    choose|a: int| 0 <= a < facts.len() && facts[a] == i
}

/// **If the runs are in order and there are as many as facts, any two facts are apart.**
pub(super) proof fn lemma_runs_apart(
    f: FrameData,
    found: Seq<(usize, ArrayLayout)>,
    runs: Seq<ArrayRun>,
)
    requires
        runs_of(f, found, runs),
        runs.len() == found.len(),
        forall|a: int, b: int|
            0 <= a < b < runs.len() ==> goes_before(#[trigger] runs[a], #[trigger] runs[b]),
    ensures
        images_apart(f, found),
{
    reveal(images_apart);
    assert forall|a: int, b: int| 0 <= a < b < runs.len() implies (#[trigger] runs[a]).fact != (
    #[trigger] runs[b]).fact by {
        lemma_before_apart(f, found, runs[a], runs[b]);
    }
    assert forall|i: int, j: int| 0 <= i < j < found.len() implies (#[trigger] found[i]).1.buffer
        != (#[trigger] found[j]).1.buffer && tiles_apart(
        f.den(),
        BufferId(found[i].1.buffer as nat),
        BufferId(found[j].1.buffer as nat),
    ) by {
        let a = lemma_every_fact(f, found, runs, i);
        let b = lemma_every_fact(f, found, runs, j);
        assert(run_of(f, found, runs[a]) && run_of(f, found, runs[b]));
        lemma_before_apart(f, found, runs[a], runs[b]);
    }
}

/// The run of each fact, in the order of the facts. A buffer that the frame does not have is
/// refused, with the fact and another one.
fn runs_as_found(f: &FrameData, found: &[(usize, ArrayLayout)]) -> (r: Result<
    Vec<ArrayRun>,
    OpenFault,
>)
    ensures
        r matches Ok(runs) ==> runs@.len() == found@.len() && runs_of(*f, found@, runs@),
{
    let mut runs: Vec<ArrayRun> = Vec::with_capacity(found.len());
    let mut i: usize = 0;
    while i < found.len()
        invariant
            i <= found@.len(),
            runs@.len() == i,
            runs_of(*f, found@, runs@),
        decreases found@.len() - i,
    {
        let buffer = found[i].1.buffer;
        if buffer >= f.buffers.len() as u64 {
            return Err(
                if i == 0 {
                    OpenFault::Shared(0, 1)
                } else {
                    OpenFault::Shared(0, i)
                },
            );
        }
        let b = &f.buffers[buffer as usize];
        runs.push(ArrayRun { alloc: b.alloc, first: b.first, count: b.count, buffer, fact: i });
        i += 1;
    }
    Ok(runs)
}

/// Whether `x` comes no later than `y`: by allocation, first tile, length and buffer. It has no
/// contract.
fn in_order(x: &ArrayRun, y: &ArrayRun) -> bool {
    if x.alloc != y.alloc {
        x.alloc < y.alloc
    } else if x.first != y.first {
        x.first < y.first
    } else if x.count != y.count {
        x.count < y.count
    } else {
        x.buffer <= y.buffer
    }
}

/// Merges each two neighbouring stretches of `from`. Each stretch has `w` entries and is in order.
fn merged(
    from: &[ArrayRun],
    w: usize,
    Ghost(of): Ghost<(FrameData, Seq<(usize, ArrayLayout)>)>,
) -> (r: Vec<ArrayRun>)
    requires
        w > 0,
        runs_of(of.0, of.1, from@),
    ensures
        r@.len() == from@.len(),
        runs_of(of.0, of.1, r@),
{
    let n = from.len();
    let mut r: Vec<ArrayRun> = Vec::with_capacity(n);
    let mut lo: usize = 0;
    while lo < n
        invariant
            w > 0,
            lo <= n == from@.len(),
            r@.len() == lo,
            runs_of(of.0, of.1, from@),
            runs_of(of.0, of.1, r@),
        decreases n - lo,
    {
        let mid = if w < n - lo {
            lo + w
        } else {
            n
        };
        let hi = if w < n - mid {
            mid + w
        } else {
            n
        };
        let (mut i, mut j) = (lo, mid);
        while i < mid || j < hi
            invariant
                lo <= i <= mid <= j <= hi <= n == from@.len(),
                r@.len() == i + (j - mid),
                runs_of(of.0, of.1, from@),
                runs_of(of.0, of.1, r@),
            decreases (mid - i) + (hi - j),
        {
            if j >= hi || (i < mid && in_order(&from[i], &from[j])) {
                r.push(from[i]);
                i += 1;
            } else {
                r.push(from[j]);
                j += 1;
            }
        }
        lo = hi;
    }
    r
}

/// **The run of each fact, sorted** by `in_order` with a merge sort. A buffer that the frame does
/// not have is refused.
pub(super) fn runs_sorted(f: &FrameData, found: &[(usize, ArrayLayout)]) -> (r: Result<
    Vec<ArrayRun>,
    OpenFault,
>)
    ensures
        r matches Ok(runs) ==> runs@.len() == found@.len() && runs_of(*f, found@, runs@),
{
    let mut runs = runs_as_found(f, found)?;
    let n = runs.len();
    let mut w: usize = 1;
    while w < n
        invariant
            w > 0,
            n == runs@.len() == found@.len(),
            runs_of(*f, found@, runs@),
        decreases n - w,
    {
        runs = merged(runs.as_slice(), w, Ghost((*f, found@)));
        w =
        if w < n - w {
            w + w
        } else {
            n
        };
    }
    Ok(runs)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::check_images;
    use super::*;
    use coral_plan_ir::data::BufferData;
    use coral_plan_ir::facts::check_tiles_apart;

    /// Numbers that look random and are the same in every run: the upper bits of a linear
    /// congruential generator.
    struct Numbers(u64);

    impl Numbers {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }

        fn shuffle<T>(&mut self, xs: &mut [T]) {
            for i in (1..xs.len()).rev() {
                xs.swap(i, self.below(i as u64 + 1) as usize);
            }
        }
    }

    fn frame(runs: &[(u64, u64, u64)]) -> FrameData {
        let buffers = runs
            .iter()
            .map(|&(alloc, first, count)| BufferData {
                alloc,
                first,
                count,
            })
            .collect();
        FrameData {
            params: vec![],
            allocs: vec![],
            buffers,
        }
    }

    fn arrays(buffers: &[u64]) -> Vec<(usize, ArrayLayout)> {
        let layout = |buffer| ArrayLayout {
            buffer,
            width: 1,
            count: 1,
            codec: 0,
            key: (0, 0),
            scales: None,
        };
        buffers.iter().map(|&b| (0, layout(b))).collect()
    }

    /// Whether two arrays may share bytes: the rule for a pair.
    fn shared(f: &FrameData, x: u64, y: u64) -> bool {
        x == y || !check_tiles_apart(f, x, y)
    }

    /// Applies the rule for a pair to every pair.
    fn some_pair_shares(f: &FrameData, buffers: &[u64]) -> bool {
        (0..buffers.len()).any(|j| (0..j).any(|i| shared(f, buffers[i], buffers[j])))
    }

    /// Small frames whose runs often touch, overlap, contain one another or are empty, some of them
    /// at the largest tile numbers. Some lists name a buffer twice, or one that does not exist.
    /// Comparing neighbours must give the same answer as comparing every pair, and a refusal must
    /// name a pair that shares bytes.
    #[test]
    fn neighbours_say_what_every_pair_says() {
        let mut r = Numbers(7);
        let (mut taken, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let runs: Vec<_> = (0..1 + r.below(8))
                .map(|_| {
                    let first = if r.below(12) == 0 {
                        u64::MAX - r.below(3)
                    } else {
                        r.below(16)
                    };
                    (r.below(3), first, r.below(4))
                })
                .collect();
            let mut buffers: Vec<u64> = (0..runs.len() as u64).collect();
            r.shuffle(&mut buffers);
            buffers.truncate(r.below(7) as usize);
            if r.below(8) == 0 {
                buffers.push(r.below(runs.len() as u64 + 2));
            }
            let f = frame(&runs);
            match check_images(&f, &arrays(&buffers)) {
                Ok(()) => {
                    assert!(
                        !some_pair_shares(&f, &buffers),
                        "taken: {runs:?} {buffers:?}"
                    );
                    taken += usize::from(buffers.len() > 1);
                }
                Err(OpenFault::Shared(i, j)) => {
                    assert!(
                        i < j && shared(&f, buffers[i], buffers[j]),
                        "named {i} {j}: {runs:?} {buffers:?}"
                    );
                    refused += 1;
                }
                Err(e) => panic!("another cause: {e:?}"),
            }
        }
        assert!(
            taken > 2_000 && refused > 2_000,
            "both answers were met: {taken} taken, {refused} refused"
        );
    }

    /// As many arrays as a large model has weights, in a random order: accepted if they are apart,
    /// and a single overlap is found.
    #[test]
    fn one_overlap_among_many_arrays_is_found() {
        let n = 63_863;
        let mut runs: Vec<_> = (0..n).map(|b| (b % 5, b / 5 * 3, 3)).collect();
        let mut buffers: Vec<u64> = (0..n).collect();
        Numbers(11).shuffle(&mut buffers);
        assert_eq!(check_images(&frame(&runs), &arrays(&buffers)), Ok(()));
        // Buffer 40,000 reaches one tile into buffer 40,005, the next one of its allocation.
        runs[40_000].2 = 4;
        let at = |b: u64| {
            buffers
                .iter()
                .position(|&x| x == b)
                .expect("every buffer is there")
        };
        let (x, y) = (at(40_000), at(40_005));
        assert_eq!(
            check_images(&frame(&runs), &arrays(&buffers)),
            Err(OpenFault::Shared(x.min(y), x.max(y)))
        );
    }
}

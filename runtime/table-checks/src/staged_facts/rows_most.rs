//! **The sizes of a step's batch** ([`BatchNumbers`]): how many batched requests, steps and outputs
//! it has, the most and the fewest steps of a batched request, and the longest text. The checks of
//! a plan's tables, facts and parameters need only these.
//!
//! The code that makes the batch counts them as it adds each batched request
//! ([`BatchNumbers::add`]) and hands them on with it. That they are the batch's (`most_of`) is
//! proved there, so nobody walks over the batch for them again.
#[cfg(verus_keep_ghost)]
use super::{record_cells::tokens_before, record_picks::output_count_before};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use crate::batch::BatchEntry;
#[cfg(verus_keep_ghost)]
use crate::frame_names::{first_token_index, BatchedRequest};
use vstd::prelude::*;

verus! {

/// The sizes of one batch.
#[derive(Clone, Copy, Debug)]
pub struct BatchNumbers {
    /// How many batched requests there are.
    pub requests: usize,
    /// How many steps they run together.
    pub steps: usize,
    /// How many outputs they give together.
    pub outputs: usize,
    /// The most steps of a batched request.
    pub count: usize,
    /// The fewest steps of a batched request; `usize::MAX` in an empty batch.
    pub least: usize,
    /// The length of the longest text after the record.
    pub end: u64,
}

/// `m` are the sizes of `batch`.
#[verifier::opaque]
pub open spec fn most_of(m: BatchNumbers, batch: Batch) -> bool {
    let n = batch.requests@.len() as int;
    &&& m.requests == n && m.steps == tokens_before(batch, n) && m.outputs == output_count_before(
        batch,
        n,
    )
    &&& forall|s: int|
        0 <= s < n ==> m.least <= (#[trigger] batch.requests@[s]).count <= m.count
            && batch.requests@[s].old + batch.requests@[s].count <= m.end
}

/// The entries in the form that the record's names are computed from.
// verus-lint: allow(no-new-open-spec): one map, which who makes a batch builds
pub open spec fn dens_of(e: Seq<BatchEntry>) -> Seq<BatchedRequest> {
    e.map_values(|x: BatchEntry| x.den())
}

/// How many outputs the first `n` entries give.
pub closed spec fn outputs_in(e: Seq<BatchEntry>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        outputs_in(e, n - 1) + e[n - 1].emit_count()
    }
}

/// `m` are the sizes of the entries `e`, except for how many entries there are. More entries may
/// follow. The code that makes a batch keeps this true with each entry ([`BatchNumbers::add`]).
#[verifier::opaque]
pub closed spec fn most_in(m: BatchNumbers, e: Seq<BatchEntry>) -> bool {
    let n = e.len() as int;
    &&& m.steps == first_token_index(dens_of(e), n) && m.outputs == outputs_in(e, n) && m.outputs
        <= m.steps
    &&& forall|s: int|
        0 <= s < n ==> m.least <= (#[trigger] e[s]).count <= m.count && e[s].old + e[s].count
            <= m.end
}

/// The sums over the first `n` entries do not change when an entry is added after them.
proof fn lemma_first_in(a: Seq<BatchEntry>, x: BatchEntry, n: int)
    requires
        0 <= n <= a.len(),
    ensures
        outputs_in(a.push(x), n) == outputs_in(a, n) && first_token_index(dens_of(a.push(x)), n)
            == first_token_index(dens_of(a), n),
    decreases n,
{
    if n > 0 {
        lemma_first_in(a, x, n - 1);
        assert(a.push(x)[n - 1] == a[n - 1]);
        assert(dens_of(a.push(x))[n - 1] == dens_of(a)[n - 1]);
    }
}

/// **The sizes of all entries are the batch's**, once the number of entries is filled in.
pub proof fn lemma_most_of(m: BatchNumbers, batch: Batch, n: usize)
    requires
        most_in(m, batch.requests@) && n == batch.requests@.len(),
    ensures
        most_of(BatchNumbers { requests: n, ..m }, batch),
{
    reveal(most_in);
    reveal(most_of);
    batch.lemma_batch();
    assert forall|s: int| 0 <= s < batch.requests@.len() implies #[trigger] batch.den()[s]
        == dens_of(batch.requests@)[s] by {
        batch.requests@[s].lemma_den();
    }
    assert(batch.den() =~= dens_of(batch.requests@));
    lemma_outputs_of(batch, batch.requests@.len() as int);
}

/// The two ways to count outputs are one.
proof fn lemma_outputs_of(batch: Batch, n: int)
    ensures
        output_count_before(batch, n) == outputs_in(batch.requests@, n),
    decreases n,
{
    if n > 0 {
        lemma_outputs_of(batch, n - 1);
    }
}

/// The steps that `m` counts are the token index at which the next batched request would start.
pub proof fn lemma_most_steps(m: BatchNumbers, e: Seq<BatchEntry>)
    requires
        most_in(m, e),
    ensures
        m.steps == first_token_index(dens_of(e), e.len() as int),
{
    reveal(most_in);
}

impl BatchNumbers {
    /// The sizes of an empty batch.
    pub fn none() -> (m: BatchNumbers)
        ensures
            most_in(m, Seq::empty()),
    {
        proof {
            reveal(most_in);
        }
        BatchNumbers { requests: 0, steps: 0, outputs: 0, count: 0, least: usize::MAX, end: 0 }
    }

    /// Adds one entry. An entry that runs no step counts too.
    pub fn add(&mut self, request: &BatchEntry, Ghost(e): Ghost<Seq<BatchEntry>>)
        requires
            most_in(*old(self), e) && request.outputs_inside(),
            old(self).steps + request.count <= usize::MAX && request.old + request.count
                <= u64::MAX,
        ensures
            most_in(*final(self), e.push(*request)),
    {
        proof {
            reveal(most_in);
            lemma_first_in(e, *request, e.len() as int);
            request.lemma_den();
            assert(dens_of(e.push(*request))[e.len() as int] == request.den());
        }
        let end = request.old as u64 + request.count as u64;
        self.steps += request.count;
        self.outputs += request.outputs().1;
        if request.count > self.count {
            self.count = request.count;
        }
        if request.count < self.least {
            self.least = request.count;
        }
        if end > self.end {
            self.end = end;
        }
        assert forall|s: int| 0 <= s < e.len() + 1 implies self.least <= (#[trigger] e.push(
            *request,
        )[s]).count <= self.count && e.push(*request)[s].old + e.push(*request)[s].count
            <= self.end by {
            if s < e.len() {
                assert(e.push(*request)[s] == e[s]);
            }
        }
    }
}

} // verus!
/// The sizes of a test's batch, counted as in the code that makes a batch.
#[cfg(test)]
pub(crate) fn counted(requests: &[BatchEntry]) -> BatchNumbers {
    let mut most = BatchNumbers {
        requests: requests.len(),
        ..BatchNumbers::none()
    };
    requests
        .iter()
        .for_each(|r| most.add(r, Ghost::assume_new()));
    most
}

#[cfg(test)]
mod tests {
    use super::counted;
    use crate::batch::{BatchEntry, OutputSteps};
    use vstd::prelude::Ghost;

    fn entry(count: usize, old: usize) -> BatchEntry {
        let gives = OutputSteps::last(count, count > 0);
        BatchEntry {
            first: 1,
            count,
            old,
            gives,
            way: None,
            chain: Ghost::assume_new(),
        }
    }

    #[test]
    fn a_row_that_sits_out_is_a_row_of_no_step() {
        let most = |requests: &[BatchEntry]| {
            let m = counted(requests);
            (m.requests, m.steps, m.outputs, m.count, m.least, m.end)
        };
        assert_eq!(
            most(&[entry(2, 40), entry(0, 0), entry(1, 9)]),
            (3, 3, 2, 2, 0, 42)
        );
        assert_eq!(most(&[entry(2, 40), entry(1, 90)]), (2, 3, 2, 2, 1, 91));
        assert_eq!(most(&[]), (0, 0, 0, 0, usize::MAX, 0));
    }
}

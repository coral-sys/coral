//! Where the tensors of each weight source are.
use coral_collections::ragged::Ragged;
use vstd::prelude::*;

verus! {

/// **The places of each source's tensors**, in the source's order: a file's number and the tensor's
/// number in it. One flat list with a start a source.
pub struct SourceTensorPlaces {
    lists: Ragged<(usize, usize)>,
}

impl SourceTensorPlaces {
    /// The number of sources.
    pub closed spec fn len(&self) -> nat {
        self.lists@.len()
    }

    /// The places of source `i`.
    pub closed spec fn of(&self, i: int) -> Seq<(usize, usize)> {
        self.lists@[i]
    }

    /// No source.
    pub(crate) fn new() -> (r: Self)
        ensures
            r.len() == 0,
    {
        SourceTensorPlaces { lists: Ragged::new() }
    }

    /// One more source, whose tensors are at `at`.
    pub(crate) fn push(&mut self, at: Vec<(usize, usize)>)
        ensures
            final(self).len() == old(self).len() + 1,
            final(self).of(old(self).len() as int) == at@,
            forall|i: int|
                0 <= i < old(self).len() ==> #[trigger] final(self).of(i) == old(self).of(i),
    {
        self.lists.append_row(at);
    }

    /// The number of sources.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.len(),
    {
        self.lists.rows()
    }

    /// The places of source `i`.
    pub fn list(&self, i: usize) -> (at: &[(usize, usize)])
        requires
            i < self.len(),
        ensures
            at@ == self.of(i as int),
    {
        self.lists.row(i)
    }
}

} // verus!

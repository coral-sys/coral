//! **A batched request that is overwritten from record to record** ([`UpcomingBatchedRequest`]):
//! its content changes, and its lists keep their memory. It names steps, an output and proposed
//! tokens, and no page: the pages are its request slot's. It says nothing of the session's state; a
//! submission looks its names up.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "contracts: plain cargo strips what reads them"
    )
)]
use super::names::*;
use super::*;
use vstd::prelude::*;

verus! {

/// **A batched request of a record to come**, whose lists keep their memory from one record to the
/// next ([`UpcomingBatchedRequest::set`]).
pub struct UpcomingBatchedRequest {
    request: NamedBatchedRequest,
}

impl UpcomingBatchedRequest {
    /// **The batched request that a record takes with it.**
    pub closed spec fn row(&self) -> NamedBatchedRequest {
        self.request
    }

    /// For a request slot that ran nothing yet: it says nothing, and every record overwrites it.
    pub(super) fn blank() -> (a: Self) {
        UpcomingBatchedRequest {
            request: NamedBatchedRequest {
                batch_index: 0,
                parents: Vec::new(),
                take: InputSource::Parent,
                proposed_tokens: Vec::new(),
                marks: Vec::new(),
            },
        }
    }

    /// The row with another token.
    fn with_input_source(self, take: InputSource) -> (a: Self)
        ensures
            a.row() == (NamedBatchedRequest { take, ..self.row() }),
    {
        UpcomingBatchedRequest { request: NamedBatchedRequest { take, ..self.request } }
    }

    /// **The row of the next record**: its lists are written over where they lie. Its parents are
    /// what `parents.1` makes of each of `parents.0`.
    pub fn set<P: Copy, F: Fn(P) -> (u64, StepName)>(
        &mut self,
        batch_index: u32,
        parents: (&[P], F),
        take: InputSource,
        proposed_tokens: &[u32],
        marks: &[u32],
    )
        requires
            forall|p: P| #[trigger] parents.1.requires((p,)),
        ensures
            final(self).row().batch_index == batch_index && final(self).row().take == take,
            final(self).row().proposed_tokens@ == proposed_tokens@ && final(self).row().marks@
                == marks@,
            final(self).row().parents@.len() == parents.0@.len(),
            forall|k: int|
                0 <= k < parents.0@.len() ==> parents.1.ensures(
                    (parents.0@[k],),
                    #[trigger] final(self).row().parents@[k],
                ),
    {
        self.request.batch_index = batch_index;
        self.request.take = take;
        // The lists leave the row while they are written.
        let (mut p, mut g, mut m) = (Vec::new(), Vec::new(), Vec::new());
        core::mem::swap(&mut self.request.parents, &mut p);
        core::mem::swap(&mut self.request.proposed_tokens, &mut g);
        core::mem::swap(&mut self.request.marks, &mut m);
        self.request.parents = written(p, parents.0, parents.1);
        self.request.proposed_tokens = copied(g, proposed_tokens);
        self.request.marks = copied(m, marks);
    }

    /// The row, lent.
    pub(super) fn lent(&self) -> (r: &NamedBatchedRequest)
        ensures
            *r == self.row(),
    {
        &self.request
    }

    /// The row takes in `take`, whatever it said before. Nothing else of it changes.
    pub(super) fn set_input_source(&mut self, take: InputSource)
        ensures
            final(self).row() == (NamedBatchedRequest { take, ..old(self).row() }),
    {
        self.request.take = take;
    }
}

/// What `f` makes of each of `from`, in the memory of the list `had`, where that is enough.
fn written<A: Copy, B, F: Fn(A) -> B>(had: Vec<B>, from: &[A], f: F) -> (v: Vec<B>)
    requires
        forall|a: A| #[trigger] f.requires((a,)),
    ensures
        v@.len() == from@.len(),
        forall|k: int| 0 <= k < from@.len() ==> f.ensures((from@[k],), #[trigger] v@[k]),
{
    let mut v = had;
    v.clear();
    let mut i: usize = 0;
    while i < from.len()
        invariant
            i <= from@.len() && v@.len() == i,
            forall|a: A| #[trigger] f.requires((a,)),
            forall|k: int| 0 <= k < i ==> f.ensures((from@[k],), #[trigger] v@[k]),
        decreases from@.len() - i,
    {
        v.push(f(from[i]));
        i += 1;
    }
    v
}

/// The numbers `from`, in the memory of the list `had`, where that is enough.
fn copied(had: Vec<u32>, from: &[u32]) -> (v: Vec<u32>)
    ensures
        v@ == from@,
{
    let mut v = had;
    v.clear();
    v.extend_from_slice(from);
    assert(v@ =~= from@);
    v
}

/// The rows that a submission names.
pub(super) open spec fn asked(requests: Seq<&NamedBatchedRequest>) -> Seq<NamedBatchedRequest> {
    requests.map_values(|r: &NamedBatchedRequest| *r)
}

/// Rows of a list, each lent.
pub(super) fn rows_named(of: &[NamedBatchedRequest]) -> (r: Vec<&NamedBatchedRequest>)
    ensures
        asked(r@) == of@,
{
    let mut out: Vec<&NamedBatchedRequest> = Vec::with_capacity(of.len());
    let mut i: usize = 0;
    while i < of.len()
        invariant
            i <= of@.len() && out@.len() == i,
            forall|j: int| 0 <= j < i ==> *(#[trigger] out@[j]) == of@[j],
        decreases of@.len() - i,
    {
        out.push(&of[i]);
        i += 1;
    }
    assert(asked(out@) =~= of@);
    out
}

/// The rows as they are submitted.
// verus-lint: allow(no-new-open-spec): it is part of the promise of a public call
pub open spec fn rows_of(requests: Seq<UpcomingBatchedRequest>) -> Seq<NamedBatchedRequest> {
    requests.map_values(|a: UpcomingBatchedRequest| a.row())
}

} // verus!

//! **The sizes of the session's stores of pages** (`EngineHandle::owned_sizes`), computed once at
//! startup so that no step allocates a list of them. They go with what the page owner promises
//! about a step's batched requests (`coral_runtime_table_checks::staged_facts::owned_rows`).
use super::rows::ChainStore;
use super::{EngineHandle, OpList, StepRule};
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedPages;
use vstd::prelude::*;

verus! {

/// `o` has the sizes of `stores`. Old pages leave only a store that is read through a window.
#[verifier::opaque]
pub(super) open(super) spec fn sizes_are(o: Seq<OwnedPages>, stores: Seq<ChainStore>) -> bool {
    o.len() == stores.len() && forall|e: int|
        0 <= e < o.len() ==> (#[trigger] o[e]).cells == stores[e].size && o[e].pages
            == stores[e].units && o[e].pages_may_leave == (stores[e].window is Some)
}

/// Computes the sizes of `stores` (`sizes_are`).
pub(super) fn sizes_of(stores: &[ChainStore]) -> (o: Vec<OwnedPages>)
    ensures
        sizes_are(o@, stores@),
{
    let mut o: Vec<OwnedPages> = Vec::with_capacity(stores.len());
    proof {
        reveal(sizes_are);
    }
    while o.len() < stores.len()
        invariant
            o@.len() <= stores@.len() && sizes_are(o@, stores@.take(o@.len() as int)),
        decreases stores@.len() - o@.len(),
    {
        let s = &stores[o.len()];
        let ghost n = o@.len() as int;
        o.push(OwnedPages { cells: s.size, pages: s.units, pages_may_leave: s.window.is_some() });
        assert(stores@.take(n + 1) =~= stores@.take(n).push(stores@[n]));
        proof {
            reveal(sizes_are);
        }
    }
    assert(stores@.take(o@.len() as int) =~= stores@);
    o
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// The sizes of the stores of pages, in the order of the block tables.
    pub fn owned_sizes(&self) -> (o: &[OwnedPages])
        requires
            self.inv(),
        ensures
            o@.len() == self.chain_stores().len(),
            forall|e: int|
                0 <= e < o@.len() ==> (#[trigger] o@[e]).cells == self.chain_stores()[e].size
                    && o@[e].pages == self.chain_stores()[e].units && o@[e].pages_may_leave == (
                self.pages().back(self.chain_stores()[e].store.0 as int) is Some),
    {
        proof {
            self.lemma_old_pages();
            reveal(sizes_are);
        }
        self.owned.as_slice()
    }
}

} // verus!

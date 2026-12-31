//! What the clause about the records' bytes reads, taken from the session's parts
//! (`ghost_written_records`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// What the clause about the records' bytes reads.
    pub(crate) open spec fn ghost_written_records(self) -> Written<K::Unit> {
        let p = self.path;
        Written {
            raw: p.opened.1.raw,
            lists: p.lists,
            opened: p.opened.0.spec_plans(),
            kinds: self.kinds,
            tables: p.tables,
            took: self.took,
            next: p.next,
            taken: self.handle.taken(),
            stopped: self.stopped,
            step_graph: self.handle.steps().step_graph(),
            edge: self.links().input_edge,
            chain: chain_of(self.handle),
            gave: self.own_gave,
        }
    }
}

} // verus!

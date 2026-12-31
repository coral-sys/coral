//! What the producer's premises read of a session (`producer_session_parts`), part by part.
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
    /// Its parts.
    pub proof fn lemma_producer_session_parts(self)
        ensures
            self.producer_session_parts() == (SessionParts::<'static, B, K> {
                sides: self.path.sides,
                slots: self.path.free,
                host: self.path.host,
                lists: self.path.lists,
                kinds: self.kinds,
                steps: self.handle.steps(),
                links: R::links(self.startup.rule.words()),
                fixed_at_startup: FixedAtStartup {
                    devices: devices_of(self.path.sides.devices()),
                    plan: self.startup.plan,
                    weights: self.startup.weights,
                    sem: sem_of(self.startup.pe),
                },
                loaded_weights: self.path.load,
                opened: self.path.opened,
                homes: self.path.homes,
                placed: self.path.placed,
                uses: (self.staging_touches(), self.last_staging_uses()),
                emitted: self.own.ghost_readouts().emitted,
            }),
    {
        self.own.lemma_reads();
    }
}

} // verus!

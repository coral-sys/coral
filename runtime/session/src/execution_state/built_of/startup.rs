//! **What verified startup gives** (`steps::lines::startup_facts`), over its parts: the accepted
//! deployment, the rule, what the plans were opened to and from, and the checkpoint.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use {crate::execution_state::steps::lines::startup_facts};

verus! {

/// **At a session's own startup it is `startup_facts`**: a line that is added there and not here
/// fails this.
proof fn lemma_startup_is<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>)
    ensures
        ({
            let o = s.path.startup();
            startup_facts(s, ck) == startup_right::<L, R, F, K::Unit>(
                o.served(),
                o.step_rule(),
                (
                    o.spec_opened_plans().spec_checked_checkpoint(),
                    o.spec_opened_plans().spec_uses_copy_stream(),
                    o.spec_opened_plans().spec_plans(),
                ),
                o.opened_from(),
                ck,
            )
        }),
{
    reveal(startup_facts);
    reveal(startup_right);
}

} // verus!

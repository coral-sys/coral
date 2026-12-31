//! **A path whose copies go to the copy stream has one GPU** (`lemma_copies_on_one`). Verified
//! startup uses the copy stream only for a deployment with one GPU
//! (`opened_plans::copy_stream_eligible`), and the path has exactly one handle for each of its
//! GPUs.
//!
//! So the one end that the path lends to a record belongs to the GPU on which the record runs, and
//! the record comes after everything that ended there.
#[cfg(verus_keep_ghost)]
use {
    crate::session::{
        opened_ok::lemma_opened_copies,
        opened_plans::copy_stream_eligible::{copy_stream_eligible, one_gpu},
        path::{
            groups::{lemma_state, path_state},
            view::PathView,
        },
    },
    coral_runtime_runner::runner::{record::between::lemma_runs_on, sides::Sides},
    coral_runtime_plugin::plugin::backend::{is_device, Backend, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
};
use vstd::prelude::*;

verus! {

/// If the deployment has one GPU, there is one handle.
pub proof fn lemma_one_handle<B: Backend>(d: Deployment, s: Sides<B>)
    requires
        one_gpu(d) && s.inv() && s.devices().len() >= 1,
        forall|i: int|
            0 <= i < s.devices().len() ==> is_device(d, (#[trigger] s.devices()[i]).view().device),
    ensures
        s.devices().len() == 1,
{
    reveal(one_gpu);
    s.lemma_owners_apart();
    if s.devices().len() > 1 {
        let (a, b) = (s.devices()[0], s.devices()[1]);
        assert(is_device(d, a.view().device) && is_device(d, b.view().device));
        assert(a.view().device == b.view().device);
    }
}

/// **A path whose copies go to the copy stream has one GPU.**
pub proof fn lemma_copies_on_one<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && p.opened.0.spec_uses_copy_stream(),
    ensures
        p.sides.devices().len() == 1,
{
    lemma_state(p, d);
    lemma_runs_on(p.sides, d);
    lemma_opened_copies::<B, K>(p.opened.0, p.opened.1, p.host.0);
    reveal(copy_stream_eligible);
    lemma_one_handle(d, p.sides);
}

} // verus!

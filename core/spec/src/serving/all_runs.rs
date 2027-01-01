//! **What a server's caller has of its clients**, of one (`answered_by_any`) and of all together
//! (`all_answered_by_any`): that what a client read is its answer, in every run that the trace can
//! be and by every measure of what is an acceptable result that fits. A run whose devices, hosts
//! and kernels did not do what the assumptions say of them is left out.
//!
//! `theorem_clients_answered` (coral-theorems, `serving::response::any`) proves the second and
//! `theorem_client_answered` the first from the release claim, the claim by every measure
//! (`crate::serving::any_relation`) and what verified startup found of the graph.
#[cfg(verus_keep_ghost)]
use crate::serving::any_relation::{Accepts, fits, judged_by};
#[cfg(verus_keep_ghost)]
use crate::model::eval::Env;
#[cfg(verus_keep_ghost)]
use crate::serving::response::{all_clients_on, one_client};
#[cfg(verus_keep_ghost)]
use crate::serving::session::{ItemV, one_word_place};
#[cfg(verus_keep_ghost)]
use crate::execution::session::{SessionTrace, kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use crate::serving::request::{ReqId, Served};
use vstd::prelude::*;

verus! {

/// The items `items`, which the client of `q` read, are its answer so far, in every run that the
/// trace can be and of which the assumptions about devices, hosts and kernels hold.
#[verifier::opaque]
pub open spec fn is_answer_so_far(t: SessionTrace, q: ReqId, items: Seq<ItemV>) -> bool {
    forall|w: Served| #[trigger]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> one_client(
            t,
            w,
            q,
            items,
        )
}

/// **What one client read is its answer so far**, by what the served library takes for an
/// acceptable result and by every other measure that fits. So whoever takes one that refuses a
/// result, such as that of a wrong mask, has the words computed from it left out, whatever the
/// library itself accepts. Which relations fit, and what a client has, is read at the one place
/// where steps take a token on the device; the first clause says that there is one.
#[verifier::opaque]
pub open spec fn answered_by_any(t: SessionTrace, q: ReqId, items: Seq<ItemV>) -> bool {
    &&& one_word_place(t.opened)
    &&& is_answer_so_far(t, q, items) && forall|rel: Accepts| #[trigger]
        fits(t, rel) ==> is_answer_so_far(judged_by(t, rel), q, items)
}

/// In each such run what all clients read lies on one valuation of it (`all_clients_on`).
#[verifier::opaque]
pub open spec fn all_answered(t: SessionTrace) -> bool {
    forall|w: Served| #[trigger]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> exists|
            env: Env,
        | #[trigger]
            all_clients_on(t, w, env)
}

/// **All clients have their answers on one valuation in common**, by the served measure and by
/// every other that fits. The valuation may be another one for each run and for each measure, and
/// it is one of the trace at a moment: a later trace has one of its own, on which the earlier words
/// lie too, since it tells them. As in `answered_by_any`, the first clause is that there is one
/// place where steps take a token on the device.
#[verifier::opaque]
pub open spec fn all_answered_by_any(t: SessionTrace) -> bool {
    &&& one_word_place(t.opened)
    &&& all_answered(t) && forall|rel: Accepts| #[trigger]
        fits(t, rel) ==> all_answered(judged_by(t, rel))
}

} // verus!

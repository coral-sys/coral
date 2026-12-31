//! **Whose values the plan of each record makes** (`lemma_record_makes`): of a record that is noted
//! as one that computes a value, those of the kind that it is noted for and of no other; of every
//! other record, none. So the units of a store hold what the session's own list says of them
//! (`names::values_before`), which changes by records of the first sort alone.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::{items::record_kind, value_at},
    opened_ok::{lemma_value_made, opened_ok},
};
use coral_runtime_execution::session::{opened_ok::OpenCtx, opened_plans::OpenedPlans};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_values_kind::makes_alone;
use vstd::prelude::*;

verus! {

/// The kind of the value that a record computes, if it computes one.
// verus-lint: allow(no-new-open-spec): one match, for whoever reads the stores of values
pub(crate) open spec fn made_as(kind: SubmittedAs) -> Option<u64> {
    match kind {
        SubmittedAs::Values(b) => Some(value_at(b).0 as u64),
        _ => None,
    }
}

/// **The plan of record `q` makes values of the kind that the record is noted for, and of no
/// other.** `x`: a session's records, whose plans opened as `o`; each is of the kind that its plan
/// opened to.
pub(crate) proof fn lemma_record_makes<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    x: Written<K::Unit>,
    q: int,
)
    requires
        opened_ok::<B, K>(o, c, k) && x.raw == c.raw && x.opened == o.spec_plans(),
        written_right(x) && 0 <= q < x.kinds.len() && x.lists.2[q].plan < x.opened.len(),
        record_kind(x.kinds[q]) == x.opened[x.lists.2[q].plan as int].spec_plan_invocation_kind(),
    ensures
        makes_alone(x.raw, x.lists.2[q].plan as int, made_as(x.kinds[q])),
        x.kinds[q] matches SubmittedAs::Values(b) ==> value_at(b).0 <= u64::MAX,
{
    let (kind, p) = (x.kinds[q], x.lists.2[q].plan as int);
    lemma_value_made::<B, K>(o, c, k, p);
    if kind is Values {
        reveal(written_right);
        assert(record_written(x, q));
        reveal(record_written);
    }
}

} // verus!

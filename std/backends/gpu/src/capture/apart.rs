//! **What never runs side by side on a GPU, whatever its bytes** ([`first_overlap`]). The plan
//! orders two launches where they share memory. Two rules more are the backend's own, since the
//! plan does not know what is a library's:
//!
//! - *The library calls of a graph run one after the other*, on one GPU: a vendor's library may
//!   keep a state of its own from one call to the next, which no contract names.
//! - *Nothing runs beside a sum over the GPUs*, or another collective: what comes before it ends
//!   before it starts, and what comes later starts behind it.
//!
//! `lay` lays the ops so and promises nothing. The order that it gives is asked here before
//! anything is recorded, and the vendor's read-back is held against that same order
//! (`kept::keeps`).
//!
//! The question is asked of neighbours alone, for what ends before another starts ends before all
//! that starts behind that one: each op is compared once with the last collective, and once with
//! the next.
use crate::capture::lay::OpSize;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::device_order::{before, lemma_before_through};
use coral_runtime_plugin::device_order::LaneOrder;
use vstd::prelude::*;

verus! {

/// Ops `a` and `b` must not run at one time.
// verus-lint: allow(no-new-open-spec): the two rules, which the capture's own statement repeats of its calls
pub open spec fn must_not_overlap(sizes: Seq<OpSize>, a: int, b: int) -> bool {
    sizes[a].library && sizes[b].library || sizes[a].sum || sizes[b].sum
}

/// **The order `order` puts the one before the other, of any two ops that must not run at one
/// time**: the earlier in the list.
pub closed spec fn ordered_where_required(sizes: Seq<OpSize>, order: &LaneOrder) -> bool {
    ordered_to(sizes, order, sizes.len() as int)
}

/// So it is of the first `n`.
spec fn ordered_to(sizes: Seq<OpSize>, order: &LaneOrder, n: int) -> bool {
    forall|a: int, b: int|
        0 <= a < b < n && #[trigger] must_not_overlap(sizes, a, b) ==> before(order.view(), a, b)
}

/// What it says of two ops.
pub proof fn lemma_ordered_where_required(sizes: Seq<OpSize>, order: &LaneOrder)
    requires
        ordered_where_required(sizes, order),
    ensures
        forall|a: int, b: int|
            0 <= a < b < sizes.len() && #[trigger] must_not_overlap(sizes, a, b) ==> before(
                order.view(),
                a,
                b,
            ),
{
}

/// `last` is the last of the first `n` ops for which `of` holds.
spec fn is_last(of: spec_fn(int) -> bool, n: int, last: Option<usize>) -> bool {
    match last {
        Some(k) => k < n && of(k as int) && forall|a: int| k < a < n ==> !#[trigger] of(a),
        None => forall|a: int| 0 <= a < n ==> !#[trigger] of(a),
    }
}

/// One op more: it comes behind the last library call if it is one, behind the last collective, and
/// if it is a collective behind all since.
proof fn lemma_one_more(
    sizes: Seq<OpSize>,
    order: &LaneOrder,
    j: int,
    library: Option<usize>,
    sum: Option<usize>,
)
    requires
        0 <= j < sizes.len() && ordered_to(sizes, order, j),
        is_last(|a: int| sizes[a].library, j, library),
        is_last(|a: int| sizes[a].sum, j, sum),
        sizes[j].library && library is Some ==> before(order.view(), library->0 as int, j),
        sum is Some ==> before(order.view(), sum->0 as int, j),
        sizes[j].sum ==> forall|a: int|
            0 <= a < j && (sum is None || sum->0 < a) ==> #[trigger] before(order.view(), a, j),
    ensures
        ordered_to(sizes, order, j + 1),
{
    let l = order.view();
    let (lib, col) = (|a: int| sizes[a].library, |a: int| sizes[a].sum);
    assert forall|a: int, b: int|
        0 <= a < b < j + 1 && #[trigger] must_not_overlap(sizes, a, b) implies before(l, a, b) by {
        if b == j {
            if sizes[a].sum || sizes[j].sum {
                assert(col(a) == sizes[a].sum);
                if let Some(s) = sum {
                    if a < s {
                        assert(must_not_overlap(sizes, a, s as int));
                        lemma_before_through(l, a, s as int, j);
                    }
                }
            } else {
                assert(lib(a));
                let p = library->0;
                if a < p {
                    assert(must_not_overlap(sizes, a, p as int));
                    lemma_before_through(l, a, p as int, j);
                }
            }
        }
    }
}

/// **The first two ops that `order` lets run at one time although they must not**, or none.
pub fn first_overlap(sizes: &[OpSize], order: &LaneOrder) -> (r: Option<(usize, usize)>)
    requires
        order.wf() && order.view().len() == sizes@.len(),
    ensures
        r is None ==> ordered_where_required(sizes@, order),
{
    let mut library: Option<usize> = None;
    let mut sum: Option<usize> = None;
    let mut j: usize = 0;
    while j < sizes.len()
        invariant
            j <= sizes@.len() && order.wf() && order.view().len() == sizes@.len(),
            ordered_to(sizes@, order, j as int),
            is_last(|a: int| sizes@[a].library, j as int, library),
            is_last(|a: int| sizes@[a].sum, j as int, sum),
        decreases sizes@.len() - j,
    {
        let (lib, col) = (sizes[j].library, sizes[j].sum);
        if let Some(s) = sum {
            if !order.is_before(s, j) {
                return Some((s, j));
            }
        }
        if let Some(p) = library {
            if lib && !order.is_before(p, j) {
                return Some((p, j));
            }
        }
        if col {
            let mut i: usize = match sum {
                Some(s) => s + 1,
                None => 0,
            };
            while i < j
                invariant
                    j < sizes@.len() && order.wf() && order.view().len() == sizes@.len(),
                    i <= j,
                    forall|a: int|
                        0 <= a < i && (sum is None || sum->0 < a) ==> #[trigger] before(
                            order.view(),
                            a,
                            j as int,
                        ),
                decreases j - i,
            {
                if !order.is_before(i, j) {
                    return Some((i, j));
                }
                i += 1;
            }
        }
        proof {
            lemma_one_more(sizes@, order, j as int, library, sum);
        }
        if lib {
            library = Some(j);
        }
        if col {
            sum = Some(j);
        }
        j += 1;
    }
    None
}

} // verus!
#[cfg(test)]
#[path = "apart_tests.rs"]
mod tests;
